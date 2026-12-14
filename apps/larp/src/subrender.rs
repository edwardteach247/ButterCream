//! More recording threads than the title's build has: eight, or what
//! `LARP_SUBRENDER_WORKERS` asks (6 to 8; 5 leaves the title as it is).
//!
//! The title records its parallel render phases on five threads, a count
//! compiled into it: its per-thread data are static arrays of five (by the
//! index byte in the thread's TLS block) or six (by index + flag, the
//! render thread first), addressed from some four thousand instructions,
//! and a setter called off those threads changes all six elements with
//! code written out six times. What is done about each, before the title
//! runs (the arrays first, the count last):
//!
//! 1. Every such array is moved to memory near the image with room behind
//!    it, and every instruction that addresses it is aimed there
//!    (`larp_loader::move_data`, which finds them itself and refuses on
//!    a count the build's table does not give). The first elements stay as
//!    they are laid out, so the title's code for its own five is unchanged.
//! 2. An added thread gets an index byte the build never used
//!    (`larp_game::subrender`, `added`), so its elements lie in that
//!    room, and the title's indexed code serves it as written.
//! 3. The setters that change "all six" are detoured to a thunk that runs
//!    each again for every added element (`larp_loader`, `replay`), from
//!    the first start of the recording threads on.
//! 4. What the title counts or encodes by thread: the count itself, the
//!    index byte a thread is given, the waiter's tag in a task's budget
//!    word (the thread's number, so it stays in four bits), the ranks that
//!    have a page reservation, and the mask of slots its contexts take in
//!    the textures' state records (a byte: eight threads at most). A record
//!    has two pointers for each of five such slots; an added thread's are
//!    kept here, by the record's address (`track_cell`).
//! 5. Arrays inside objects (the particle manager's, the async queue's
//!    events, the render-phase objects' viewports): the object is made
//!    longer and the added elements lie behind its end, or the array is
//!    used at its end. Where the title builds or rewrites an array element
//!    by element, with code written out for five, the added elements are
//!    done right after its last (`larp_loader::call_after`): the same
//!    call, or a copy of the last element where the title makes them alike.
//!
//! Async compute is turned off by the title's own switch: each recording
//! thread would have a second context for it, and the title has twelve
//! track slots for all its contexts (the render thread's and five threads'
//! two each are eleven).
//!
//! After the arrays are moved, a step that fails leaves the title's count
//! at five: the moved arrays alone change nothing it does.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_game::subrender::{Act, By, Fill, Subrender, Table};

/// The build's recording threads, and the elements it has by slot.
const BUILT: usize = 5;

struct Live {
    table: &'static Subrender,
    base: usize,
    /// Where each of the table's arrays is now.
    homes: Vec<usize>,
    /// The index bytes of the threads added.
    added: &'static [u8],
}

static LIVE: OnceLock<Live> = OnceLock::new();

/// The element of an added thread (its number among the added ones, its
/// index byte) in an array addressed by `by`.
fn element(by: By, k: usize, index: u8) -> usize {
    match by {
        By::Slot => index as usize + 1,
        By::Worker => index as usize,
        By::Thread | By::Rank => BUILT + k,
    }
}

/// The elements the build has in an array, and the elements it gets.
fn elements(by: By, highest: u8) -> (usize, usize) {
    match by {
        By::Slot => (BUILT + 1, highest as usize + 2),
        By::Worker => (BUILT, highest as usize + 1),
        By::Thread | By::Rank => (BUILT, 16),
    }
}

/// The bytes a moved array gets: every row where it is, and the last one
/// as long as the highest element needs.
fn room(t: &Table, highest: u8) -> usize {
    let (built, all) = elements(t.by, highest);
    t.len - built * t.stride + all * t.stride
}

impl Live {
    /// Calls `each` with the address of every added thread's element in
    /// every row of array `i`, and of the build's last element in that row.
    fn added_elements(&self, i: usize, mut each: impl FnMut(usize, usize)) {
        let t = &self.table.tables[i];
        let (built, _) = elements(t.by, 0);
        for &row in t.rows {
            let first = self.homes[i] + row;
            for (k, &index) in self.added.iter().enumerate() {
                each(first + element(t.by, k, index) * t.stride, first + (built - 1) * t.stride);
            }
        }
    }
}

/// Fast multiply-mix hasher for pointer/tuple keys in `TRACK` and `SHADOW_VIEWS`
/// (replaces SipHash `RandomState` which showed 0.43% CPU in ETW under `track_cell`).
#[derive(Default)]
struct SubrenderHasher(u64);

impl std::hash::Hasher for SubrenderHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0 ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }
}

type FastSubMap<K, V> =
    std::collections::HashMap<K, V, std::hash::BuildHasherDefault<SubrenderHasher>>;

#[repr(align(64))]
struct PaddedShard<T>(std::sync::RwLock<Option<T>>);

/// The pointers a texture's state record would hold for the queue slots
/// behind the build's five (two for each: `first_use_rec`, `worker_xrec`),
/// by the record's address. Sharded 32 ways with cache-line padding so
/// concurrent subrender recording threads never contend on a shared `RwLock`.
const SUBRENDER_SHARDS: usize = 32;
type TrackMap = FastSubMap<usize, &'static [std::sync::atomic::AtomicU64; 6]>;
static TRACK: [PaddedShard<TrackMap>; SUBRENDER_SHARDS] =
    [const { PaddedShard(std::sync::RwLock::new(None)) }; SUBRENDER_SHARDS];

/// Direct-mapped per-thread cache for `track_cell` / `track_made` (64 KiB/thread
/// across the 3 added subrender threads = 192 KiB total). Safe without invalidation
/// because every `entry -> &'static [AtomicU64; 6]` mapping in `TRACK` is `Box::leak`'d
/// eternally (`track_made` only zeroes the 6 atomics in-place).
const TRACK_TLS_SIZE: usize = 4096;
const SHADOW_TLS_SIZE: usize = 128;

thread_local! {
    static TRACK_TLS: std::cell::UnsafeCell<[(usize, *const [std::sync::atomic::AtomicU64; 6]); TRACK_TLS_SIZE]> =
        const { std::cell::UnsafeCell::new([(0, std::ptr::null()); TRACK_TLS_SIZE]) };
    static SHADOW_TLS: std::cell::UnsafeCell<[((usize, usize, usize), usize); SHADOW_TLS_SIZE]> =
        const { std::cell::UnsafeCell::new([((0, 0, 0), 0); SHADOW_TLS_SIZE]) };
}

#[inline]
fn track_shard(entry: usize) -> &'static std::sync::RwLock<Option<TrackMap>> {
    &TRACK[((entry >> 4) ^ (entry >> 11)) & (SUBRENDER_SHARDS - 1)].0
}

#[inline]
fn track_tls_slot(entry: usize) -> usize {
    ((entry >> 4) ^ (entry >> 14)) & (TRACK_TLS_SIZE - 1)
}

#[cold]
#[inline(never)]
fn track_cells_slow(entry: usize) -> *const [std::sync::atomic::AtomicU64; 6] {
    let shard = track_shard(entry);
    let cells: &'static [std::sync::atomic::AtomicU64; 6] =
        if let Some(cells) = shard.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&entry).copied()) {
            cells
        } else {
            let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
            *map.get_or_insert_with(Default::default)
                .entry(entry)
                .or_insert_with(|| Box::leak(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; 6])))
        };
    let ptr: *const [std::sync::atomic::AtomicU64; 6] = cells;
    if entry != 0 {
        let idx = track_tls_slot(entry);
        TRACK_TLS.with(|tls| {
            // SAFETY: thread-local cache accessed only synchronously on this thread, never re-entered.
            unsafe { (*tls.get())[idx] = (entry, ptr) };
        });
    }
    ptr
}

/// Where record `entry` keeps pointer `kind` (0, 1) of queue slot `slot`
/// (5 to 7).
extern "C" fn track_cell(entry: usize, slot: usize, kind: usize) -> *const std::sync::atomic::AtomicU64 {
    let at = ((slot - BUILT) * 2 + kind).min(5);
    if entry != 0 {
        let idx = track_tls_slot(entry);
        let hit = TRACK_TLS.with(|tls| {
            // SAFETY: thread-local cache accessed only synchronously on this thread.
            let (k, ptr) = unsafe { (*tls.get())[idx] };
            (k == entry).then_some(ptr)
        });
        if let Some(ptr) = hit {
            // SAFETY: `ptr` points to a `Box::leak`'d `[AtomicU64; 6]`.
            return unsafe { &(*ptr)[at] };
        }
    }
    let ptr = track_cells_slow(entry);
    // SAFETY: `ptr` points to a `Box::leak`'d `[AtomicU64; 6]`.
    unsafe { &(*ptr)[at] }
}

/// After the title cleared a record it just allocated (`entry`).
fn track_made(entry: usize, _: usize) {
    if entry != 0 {
        let idx = track_tls_slot(entry);
        let hit = TRACK_TLS.with(|tls| {
            // SAFETY: thread-local cache accessed only synchronously on this thread.
            let (k, ptr) = unsafe { (*tls.get())[idx] };
            (k == entry).then_some(ptr)
        });
        if let Some(ptr) = hit {
            // SAFETY: `ptr` points to a `Box::leak`'d `[AtomicU64; 6]`.
            for cell in unsafe { &*ptr }.iter() {
                cell.store(0, Ordering::Relaxed);
            }
            return;
        }
    }
    let shard = track_shard(entry);
    if let Some(cells) = shard.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&entry).copied()) {
        if entry != 0 {
            let idx = track_tls_slot(entry);
            let ptr: *const [std::sync::atomic::AtomicU64; 6] = cells;
            TRACK_TLS.with(|tls| {
                // SAFETY: thread-local cache accessed only synchronously on this thread.
                unsafe { (*tls.get())[idx] = (entry, ptr) };
            });
        }
        for cell in cells.iter() {
            cell.store(0, Ordering::Relaxed);
        }
    }
}

/// A view as the title keeps it (`rage_tex_view`): the texture at +8, the
/// range of its last transition at +0x12, its descriptor at +0x18.
#[repr(C, align(16))]
struct View([u8; 32]);

/// An added thread's views of the shadow maps' depth targets, by the row,
/// the thread and the target (sharded 32 ways with cache-line padding).
type ShadowViewMap = FastSubMap<(usize, usize, usize), usize>;
static SHADOW_VIEWS: [PaddedShard<ShadowViewMap>; SUBRENDER_SHARDS] =
    [const { PaddedShard(std::sync::RwLock::new(None)) }; SUBRENDER_SHARDS];

/// The view of target `index` of the row at `row` for the thread whose
/// index byte is `scaled / 16`. The title's five views of a target differ
/// in nothing but the range each thread writes before it uses its own
/// (they have one descriptor), and a use begins and ends within one call
/// on one thread: an added thread's is a copy of the first thread's, taken
/// again at every use so that it follows the title's making the views anew.
extern "C" fn shadow_view(row: usize, scaled: usize, index: usize) -> usize {
    let key = (row, scaled >> 4, index);
    let tls_idx = ((row >> 4) ^ (scaled >> 4) ^ index.wrapping_mul(31)) & (SHADOW_TLS_SIZE - 1);
    let view = SHADOW_TLS
        .with(|tls| {
            // SAFETY: thread-local cache accessed only synchronously on this thread.
            let (k, v) = unsafe { (*tls.get())[tls_idx] };
            (v != 0 && k == key).then_some(v)
        })
        .unwrap_or_else(|| {
            let shard = &SHADOW_VIEWS[((row >> 4) ^ (scaled >> 4) ^ index) & (SUBRENDER_SHARDS - 1)].0;
            let known = shard.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&key).copied());
            let v = known.unwrap_or_else(|| {
                let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
                *map.get_or_insert_with(Default::default)
                    .entry(key)
                    .or_insert_with(|| Box::leak(Box::new(View([0; 32]))) as *mut View as usize)
            });
            SHADOW_TLS.with(|tls| {
                // SAFETY: thread-local cache accessed only synchronously on this thread.
                unsafe { (*tls.get())[tls_idx] = (key, v) };
            });
            v
        });
    unsafe {
        let first = *((*(row as *const usize) + index * 8) as *const usize);
        std::ptr::copy_nonoverlapping(first as *const u8, view as *mut u8, 32);
    }
    view
}

unsafe extern "C" {
    fn larp_shadow_view_r12();
    fn larp_shadow_view_r15();
    fn larp_track_load_first();
    fn larp_track_store_first();
    fn larp_track_clear_second();
    fn larp_track_load_second();
    fn larp_track_store_second();
    fn larp_track_clear_first();
    fn larp_track_inline_load_first();
    fn larp_track_inline_store_first();
    fn larp_track_inline_clear_second();
    fn larp_track_inline_load_second();
    fn larp_track_inline_store_second();
    fn larp_track_inline_clear_first();
}

/// Phase 19A: Default ON (`LARP_INLINE_TRACK_SLOTS=0` falls back to legacy
/// `larp_track_cell` + 6-YMM saves + `TRACK` map). Grows `tex_alloc_state_track`
/// allocations by `+0x40` B so slots `5..=7` live inline at `[rec + word[rec+0x82] - 0x40]`.
fn inline_track_slots_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_INLINE_TRACK_SLOTS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// `cmove rbx, rdx; add rbx, 0x40; mov rdx, rbx; ret` — preserves entry ZF from
/// `test sil, 0x60` at `0x48_D868`, adds 64-byte tail for slots `5..=7`
/// (`first_use_rec` at `tail+0x00..0x18`, `worker_xrec` at `tail+0x18..0x30`),
/// which `memset` immediately zeroes and `[r15 + 0x82]` records verbatim.
const TRACK_ALLOC_SIZE_STUB: &[u8] = &[
    0x48, 0x0F, 0x44, 0xDA, // cmove rbx, rdx
    0x48, 0x83, 0xC3, 0x40, // add rbx, 0x40
    0x48, 0x89, 0xDA,       // mov rdx, rbx
    0xC3,                   // ret
];

// One routine for each of the six instructions (`track_slots`), called in
// its place: the instruction itself for a slot below five, else the same
// on the cell `track_cell` gives. `larp_track_cell` takes the record,
// the slot and the kind on the stack, returns the cell in rax and keeps
// every other register and the flags; the two that clear keep the flags
// themselves, the others stand before a `test` or a `cmp`.
std::arch::global_asm!(
    "
    .globl larp_track_cell
larp_track_cell:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0xE0]
    and rsp, -32
    vmovdqu [rsp + 0x20], ymm0
    vmovdqu [rsp + 0x40], ymm1
    vmovdqu [rsp + 0x60], ymm2
    vmovdqu [rsp + 0x80], ymm3
    vmovdqu [rsp + 0xA0], ymm4
    vmovdqu [rsp + 0xC0], ymm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {cell}
    vmovdqu ymm0, [rsp + 0x20]
    vmovdqu ymm1, [rsp + 0x40]
    vmovdqu ymm2, [rsp + 0x60]
    vmovdqu ymm3, [rsp + 0x80]
    vmovdqu ymm4, [rsp + 0xA0]
    vmovdqu ymm5, [rsp + 0xC0]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl larp_shadow_view
larp_shadow_view:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0xE0]
    and rsp, -32
    vmovdqu [rsp + 0x20], ymm0
    vmovdqu [rsp + 0x40], ymm1
    vmovdqu [rsp + 0x60], ymm2
    vmovdqu [rsp + 0x80], ymm3
    vmovdqu [rsp + 0xA0], ymm4
    vmovdqu [rsp + 0xC0], ymm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {view}
    vmovdqu ymm0, [rsp + 0x20]
    vmovdqu ymm1, [rsp + 0x40]
    vmovdqu ymm2, [rsp + 0x60]
    vmovdqu ymm3, [rsp + 0x80]
    vmovdqu ymm4, [rsp + 0xA0]
    vmovdqu ymm5, [rsp + 0xC0]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl larp_shadow_view_r12
larp_shadow_view_r12:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r12, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call larp_shadow_view
    lea rsp, [rsp + 24]
    mov r12, rax
    popfq
    ret

    .globl larp_shadow_view_r15
larp_shadow_view_r15:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r15, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call larp_shadow_view
    lea rsp, [rsp + 24]
    mov r15, rax
    popfq
    ret

    .globl larp_track_load_first
larp_track_load_first:
    cmp edi, 5
    jae 1f
    mov r12, [r13 + rdi*8]
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov r12, [rax]
    pop rax
    ret

    .globl larp_track_store_first
larp_track_store_first:
    cmp edi, 5
    jae 1f
    mov [r13 + rdi*8], r12
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov [rax], r12
    pop rax
    ret

    .globl larp_track_clear_second
larp_track_clear_second:
    pushfq
    cmp edi, 5
    jae 1f
    mov qword ptr [r13 + rdi*8 + 0x28], 0
    popfq
    ret
1:  push rax
    push r13
    push rdi
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret

    .globl larp_track_load_second
larp_track_load_second:
    cmp r12d, 5
    jae 1f
    mov rbx, [r14 + r12*8 + 0x28]
    ret
1:  push rax
    push r14
    push r12
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov rbx, [rax]
    pop rax
    ret

    .globl larp_track_store_second
larp_track_store_second:
    cmp r12d, 5
    jae 1f
    mov [r14 + r12*8 + 0x28], rbx
    ret
1:  push rax
    push r14
    push r12
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov [rax], rbx
    pop rax
    ret

    .globl larp_track_clear_first
larp_track_clear_first:
    pushfq
    cmp r12d, 5
    jae 1f
    mov qword ptr [r14 + r12*8], 0
    popfq
    ret
1:  push rax
    push r14
    push r12
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret

    .globl larp_track_inline_load_first
larp_track_inline_load_first:
    cmp edi, 5
    jae 1f
    mov r12, [r13 + rdi*8]
    ret
1:  movzx r12d, word ptr [r13 + 0x82]
    lea r12, [r13 + r12 - 0x68]
    mov r12, [r12 + rdi*8]
    ret

    .globl larp_track_inline_store_first
larp_track_inline_store_first:
    cmp edi, 5
    jae 1f
    mov [r13 + rdi*8], r12
    ret
1:  push rax
    movzx eax, word ptr [r13 + 0x82]
    lea rax, [r13 + rax - 0x68]
    mov [rax + rdi*8], r12
    pop rax
    ret

    .globl larp_track_inline_clear_second
larp_track_inline_clear_second:
    pushfq
    cmp edi, 5
    jae 1f
    mov qword ptr [r13 + rdi*8 + 0x28], 0
    popfq
    ret
1:  push rax
    movzx eax, word ptr [r13 + 0x82]
    lea rax, [r13 + rax - 0x50]
    mov qword ptr [rax + rdi*8], 0
    pop rax
    popfq
    ret

    .globl larp_track_inline_load_second
larp_track_inline_load_second:
    cmp r12d, 5
    jae 1f
    mov rbx, [r14 + r12*8 + 0x28]
    ret
1:  movzx ebx, word ptr [r14 + 0x82]
    lea rbx, [r14 + rbx - 0x50]
    mov rbx, [rbx + r12*8]
    ret

    .globl larp_track_inline_store_second
larp_track_inline_store_second:
    cmp r12d, 5
    jae 1f
    mov [r14 + r12*8 + 0x28], rbx
    ret
1:  push rax
    movzx eax, word ptr [r14 + 0x82]
    lea rax, [r14 + rax - 0x50]
    mov [rax + r12*8], rbx
    pop rax
    ret

    .globl larp_track_inline_clear_first
larp_track_inline_clear_first:
    pushfq
    cmp r12d, 5
    jae 1f
    mov qword ptr [r14 + r12*8], 0
    popfq
    ret
1:  push rax
    movzx eax, word ptr [r14 + 0x82]
    lea rax, [r14 + rax - 0x68]
    mov qword ptr [rax + r12*8], 0
    pop rax
    popfq
    ret
    ",
    cell = sym track_cell,
    view = sym shadow_view,
);

/// `frame_run_render_phases` as it was.
static RUN_PHASES: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_run_render_phases(list)`, whose first call makes the
/// recording threads: before that call, the added threads' elements of the
/// arrays marked so become copies of the build's last one (which no thread
/// has had for its own yet), their wait semaphores are made, and the
/// setters start to run for them too.
extern "system" fn run_phases(list: usize, b: usize, c: usize, d: usize) -> u64 {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        let Some(live) = LIVE.get() else { return };
        let s = live.table;
        for (i, t) in s.tables.iter().enumerate() {
            if t.fill == Fill::Copy {
                // SAFETY: elements of an array of ours, `stride` long each;
                // no thread has an added element's index yet.
                live.added_elements(i, |element, last| unsafe {
                    std::ptr::copy_nonoverlapping(last as *const u8, element as *mut u8, t.stride);
                    for &at in t.fix {
                        let pointer = (element + at) as *mut usize;
                        if let Some(inside) = pointer.read().checked_sub(last).filter(|&inside| inside < t.stride) {
                            pointer.write(element + inside);
                        }
                    }
                });
            }
        }
        // SAFETY: the title's own maker of these semaphores, on its render
        // thread; the table of handles is ours, 16 long.
        let create: extern "system" fn(u32) -> usize = unsafe { std::mem::transmute(live.base + s.semaphore_create) };
        live.added_elements(s.wait_semaphores, |element, _| unsafe { (element as *mut usize).write(create(0)) });
        larp_loader::replay_for(live.added);
    });
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RUN_PHASES.load(Ordering::Acquire)) };
    crate::subrender_lpt::on_run_phases_enter(list);
    let result = original(list, b, c, d);
    crate::subrender_lpt::on_run_phases_exit();
    result
}

/// Ensures `frame_run_render_phases` is detoured so `subrender_lpt` phase
/// splits work even when `LARP_SUBRENDER_WORKERS=5` keeps stock worker count.
pub(crate) fn ensure_run_phases_detour(s: &'static Subrender, base: usize) -> bool {
    if RUN_PHASES.load(Ordering::Acquire) != 0 {
        return true;
    }
    let end = unsafe { larp_loader::function_ends(base, &[s.run_phases as u32]) }[0];
    let Some(end) = end else {
        return false;
    };
    unsafe {
        larp_loader::detour_found(
            base + s.run_phases,
            base + end as usize,
            run_phases as *const () as usize,
            &RUN_PHASES,
        )
        .is_ok()
    }
}

/// The function of `reset` as it was.
static RESET: AtomicUsize = AtomicUsize::new(0);

/// In place of the function that sets every element of an array to -1: the
/// function, then the same for the added threads' elements.
extern "system" fn reset(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RESET.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    if let Some(live) = LIVE.get() {
        let i = live.table.reset.1;
        let stride = live.table.tables[i].stride;
        // SAFETY: elements of an array of ours.
        live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, stride) });
    }
    result
}

/// After call `k` of `built`, whose rcx was `first`: the same for each
/// added thread's element, which lies as far behind the build's last as
/// its index says.
fn built(first: usize, k: usize) {
    let Some(live) = LIVE.get() else { return };
    let built = &live.table.built[k];
    let (count, _) = elements(built.by, 0);
    let rel = i32::from_le_bytes([built.call.bytes[1], built.call.bytes[2], built.call.bytes[3], built.call.bytes[4]]);
    let callee = (live.base + built.call.rva + 5).wrapping_add_signed(rel as isize);
    for &row in built.rows {
        let last = first.wrapping_add_signed(row);
        for (k, &index) in live.added.iter().enumerate() {
            let added = match built.into {
                Some(table) => live.homes[table] + element(built.by, k, index) * built.stride,
                None => last + (element(built.by, k, index) - (count - 1)) * built.stride,
            };
            // SAFETY: an element of an array of ours, or of an object the
            // title allocated as long as `grown` says; the function is the
            // one the title's call names, which takes the element only.
            unsafe {
                match built.act {
                    Act::Call => {
                        let call: extern "system" fn(usize) -> usize = std::mem::transmute(callee);
                        call(added);
                    }
                    Act::Copy => std::ptr::copy_nonoverlapping(last as *const u8, added as *mut u8, built.stride),
                }
            }
        }
    }
}

/// The functions that make and that refresh the slots' viewports, as they
/// were.
static VIEWPORTS_CREATE: AtomicUsize = AtomicUsize::new(0);
static VIEWPORTS_REFRESH: AtomicUsize = AtomicUsize::new(0);

/// The added threads' viewports of the table of seven: allocated if the
/// build's last is and they are not, and its bytes.
fn slot_viewports() {
    let Some(live) = LIVE.get() else { return };
    let v = &live.table.slot_viewports;
    let table = live.homes[v.table] as *mut usize;
    // SAFETY: the table of ours, as long as the highest index needs; the
    // title's allocator, on a thread of the title's.
    unsafe {
        let last = table.add(BUILT + 1).read();
        if last == 0 {
            return;
        }
        let allocate: extern "system" fn(usize) -> usize = std::mem::transmute(live.base + v.allocate);
        for &index in live.added {
            // A thread's slot, and the one after it.
            for entry in [index as usize + 1, index as usize + 2] {
                let mut viewport = table.add(entry).read();
                if viewport == 0 {
                    viewport = allocate(v.size);
                    if viewport == 0 {
                        continue;
                    }
                }
                std::ptr::copy_nonoverlapping(last as *const u8, viewport as *mut u8, v.size);
                table.add(entry).write(viewport);
            }
        }
    }
}

extern "system" fn viewports_create(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_CREATE.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

extern "system" fn viewports_refresh(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_REFRESH.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

/// The particle manager's three arrays at its end: (offset, bytes, fill).
fn particle_arrays(s: &Subrender) -> ([(usize, usize, u8); 3], usize) {
    let all = *s.added.iter().max().unwrap_or(&0) as usize + 1;
    let mut at = s.particles.size;
    let arrays = s.particles.arrays.map(|(_, stride, fill)| {
        let array = (at, all * stride, fill);
        at += (all * stride).next_multiple_of(8);
        array
    });
    (arrays, at.next_multiple_of(16))
}

/// The particle manager's constructor as it was.
static PARTICLES: AtomicUsize = AtomicUsize::new(0);

/// In place of the particle manager's constructor: the constructor, then
/// the arrays at the object's end filled as it fills the build's.
extern "system" fn particles(this: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> usize = unsafe { std::mem::transmute(PARTICLES.load(Ordering::Acquire)) };
    let result = original(this, b, c, d);
    if let Some(live) = LIVE.get() {
        for (at, bytes, fill) in particle_arrays(live.table).0 {
            // SAFETY: the object is allocated as long as these arrays need.
            unsafe { std::ptr::write_bytes((this + at) as *mut u8, fill, bytes) };
        }
    }
    result
}

/// The async queue's length with an event for every slot.
fn async_queue_size(s: &Subrender) -> usize {
    (s.async_queue.events_at + (*s.added.iter().max().unwrap_or(&0) as usize + 2) * 8).next_multiple_of(16)
}

/// In place of the call of the async queue's constructor: the call, then
/// an event for every slot behind the build's six.
extern "system" fn async_queue(this: usize, b: usize, c: usize, d: usize) -> usize {
    let Some(live) = LIVE.get() else { return 0 };
    let q = &live.table.async_queue;
    let rel = i32::from_le_bytes([q.construct.bytes[1], q.construct.bytes[2], q.construct.bytes[3], q.construct.bytes[4]]);
    let target = (live.base + q.construct.rva + 5).wrapping_add_signed(rel as isize);
    // SAFETY: the constructor the title's call names, and its own maker of
    // these events; the object is allocated as long as the events need.
    unsafe {
        let constructor: extern "system" fn(usize, usize, usize, usize) -> usize = std::mem::transmute(target);
        let result = constructor(this, b, c, d);
        let create: extern "system" fn() -> usize = std::mem::transmute(live.base + q.event_create);
        for slot in BUILT + 1..(async_queue_size(live.table) - q.events_at) / 8 {
            ((this + q.events_at + slot * 8) as *mut usize).write(create());
        }
        result
    }
}

/// `mov byte [rax + flag], 1` as the title has it, then the index byte:
/// the thread's number (sil) for the build's five, an added one's from
/// `added`, which are consecutive.
fn index_store_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.index_store.old.to_vec();
    stub.extend([0x40, 0x80, 0xFE, BUILT as u8, 0x72, 0x04]); // cmp sil, 5; jb +4
    stub.extend([0x40, 0x80, 0xC6, s.added[0] - BUILT as u8]); // add sil, first - 5
    stub.extend([0x40, 0x88, 0xB0]); // mov [rax + index], sil
    stub.extend((s.index_at as u32).to_le_bytes());
    stub.push(0xC3);
    stub
}

/// `movzx r10d, byte [rax + index]` as the title has it, then the
/// thread's number from an added thread's index byte.
fn tag_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.tag_index.old.to_vec();
    stub.extend([0x41, 0x80, 0xFA, s.added[0], 0x72, 0x04]); // cmp r10b, first; jb +4
    stub.extend([0x41, 0x83, 0xEA, s.added[0] - BUILT as u8]); // sub r10d, first - 5
    stub.push(0xC3);
    stub
}

/// Returns true on Intel Core Ultra processors (Arrow Lake / Lunar Lake / Meteor Lake),
/// where 8-worker subrender expansion can starve P-core scheduling unless the user overrides
/// `LARP_SUBRENDER_WORKERS` explicitly.
fn is_intel_core_ultra() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0004 {
            return false;
        }
        let mut bytes = [0u8; 48];
        for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004].into_iter().enumerate() {
            let r = std::arch::x86_64::__cpuid(leaf);
            bytes[i * 16..i * 16 + 4].copy_from_slice(&r.eax.to_le_bytes());
            bytes[i * 16 + 4..i * 16 + 8].copy_from_slice(&r.ebx.to_le_bytes());
            bytes[i * 16 + 8..i * 16 + 12].copy_from_slice(&r.ecx.to_le_bytes());
            bytes[i * 16 + 12..i * 16 + 16].copy_from_slice(&r.edx.to_le_bytes());
        }
        let brand = String::from_utf8_lossy(&bytes);
        brand.contains("Core(TM) Ultra")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The recording threads to run, if more than the build's: what
/// `LARP_SUBRENDER_WORKERS` asks for, else `Pool::Recording` capped to `most`
/// (Stage 3.4: 8-P-core Intel Core Ultra CPUs now scale up cleanly alongside
/// `placement.rs`'s fixed 8-core P-core affinity binding).
fn asked(most: usize) -> Option<usize> {
    let text = std::env::var("LARP_SUBRENDER_WORKERS").ok();
    let trimmed = text.as_deref().map(str::trim).unwrap_or("");
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        let auto = larp_hle::cpus::threads(larp_hle::cpus::Pool::Recording).min(most);
        if is_intel_core_ultra() {
            tracing::info!(
                workers = auto,
                "recording threads: Intel Core Ultra detected; using P-core bound count {auto} (override with LARP_SUBRENDER_WORKERS)"
            );
        }
        return (auto > BUILT).then_some(auto);
    }
    match trimmed.parse::<usize>() {
        Ok(n) if n == BUILT => None,
        Ok(n) if (BUILT + 1..=most).contains(&n) => Some(n),
        _ => {
            tracing::warn!("recording threads: LARP_SUBRENDER_WORKERS={trimmed} is not {BUILT} to {most}; the title keeps its {BUILT}");
            None
        }
    }
}

/// Gives the title in the image at `base` the recording threads
/// [`asked`] says, if it is a build we have the table
/// for. Call before any other hook is placed (a detour's moved
/// instructions would keep an address this aims elsewhere) and before the
/// title runs.
pub fn recording_threads(blake3_hex: &str, base: usize) -> usize {
    let Some(s) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.subrender) else {
        tracing::warn!("hook: none for this build (recording threads); the title keeps its {BUILT}");
        return BUILT;
    };
    // Eight at most: a recording thread's context takes a bit of a byte.
    let Some(threads) = asked((BUILT + s.added.len().min(larp_loader::MAX_ADDED)).min(8)) else {
        return BUILT;
    };
    let added = &s.added[..threads - BUILT];
    let Some(tls) = larp_loader::title_tls_index() else {
        tracing::warn!("recording threads: the title's TLS index is not known; the title keeps its {BUILT}");
        return BUILT;
    };
    let highest = *s.added.iter().max().unwrap_or(&0);

    // 1. The arrays.
    let moved: Vec<larp_loader::Moved> = s
        .tables
        .iter()
        .map(|t| larp_loader::Moved { rva: t.rva as u32, len: t.len as u32, room: room(t, highest) as u32, sites: t.sites, extra: t.extra, fields: t.fields })
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`; no title code has run and no hook is placed.
    let homes = match unsafe { larp_loader::move_data(base, &moved) } {
        Ok(homes) => homes,
        Err(e) => {
            tracing::warn!("recording threads: the title's arrays not moved: {e}; the title keeps its {BUILT}");
            return BUILT;
        }
    };
    let sites: u32 = s.tables.iter().map(|t| t.sites).sum();
    tracing::debug!("hook: recording threads: {} arrays moved, {sites} instructions aimed at them", s.tables.len());
    let live = LIVE.get_or_init(|| Live { table: s, base, homes, added });
    for (i, t) in s.tables.iter().enumerate() {
        if t.fill == Fill::Ones {
            // SAFETY: elements of an array of ours.
            live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, t.stride) });
        }
    }

    match place(s, base, tls, threads) {
        Ok(replayed) => {
            tracing::info!(
                inline_track_slots = inline_track_slots_enabled(),
                "recording threads: {threads} (index bytes {added:?} for the added ones), {replayed} setters reach each; async compute off"
            );
            threads
        }
        Err(e) => {
            tracing::warn!("recording threads: {e}; the title keeps its {BUILT}");
            BUILT
        }
    }
}

/// Steps 3 to 5, the count last: with any of them missing the title keeps
/// its five threads.
fn place(s: &'static Subrender, base: usize, tls: u32, threads: usize) -> Result<usize, String> {
    // SAFETY (every call below): the table is for this exact image (its
    // hash), mapped at `base`; each patch compares the bytes it replaces,
    // each detour decodes the function it is placed in, and no title code
    // runs yet.
    let patch = |what: &str, rva: usize, old: &[u8], new: &[u8]| unsafe {
        larp_loader::patch(base + rva, old, new).map_err(|e| format!("{what} at title+{rva:#x} not patched: {e}"))
    };
    let ends = |starts: &[usize]| -> Result<Vec<(usize, usize)>, String> {
        let rvas: Vec<u32> = starts.iter().map(|&f| f as u32).collect();
        unsafe { larp_loader::function_ends(base, &rvas) }
            .iter()
            .zip(starts)
            .map(|(end, &start)| end.map(|end| (base + start, base + end as usize)).ok_or(format!("title+{start:#x} is no function of the image")))
            .collect()
    };
    let detour = |what: &str, rva: usize, hook: usize, original: &AtomicUsize| -> Result<(), String> {
        let (start, end) = ends(&[rva])?[0];
        unsafe { larp_loader::detour_found(start, end, hook, original) }.map_err(|e| format!("{what} at title+{rva:#x} not placed: {e}"))
    };
    let with_last = |site: &larp_game::subrender::Site, last: &[u8]| -> Vec<u8> {
        let mut new = site.old.to_vec();
        let at = new.len() - last.len();
        new[at..].copy_from_slice(last);
        new
    };

    // 3. The setters.
    larp_loader::replay_bytes(tls, s.flag_at, s.index_at);
    let dirty = LIVE.get().map_or(0, |live| live.homes[s.dirty_words]);
    larp_loader::replay_dirty(std::array::from_fn(|row| dirty + s.tables[s.dirty_words].rows[row]));
    let starts: Vec<usize> = s.replay.iter().map(|&(start, _)| start).collect();
    let functions: Vec<(usize, usize, u32)> = ends(&starts)?.iter().zip(s.replay).map(|(&(start, end), &(_, dirty))| (start, end, dirty)).collect();
    let failed = unsafe { larp_loader::replay_install(&functions) };
    if let Some((at, e)) = failed.first() {
        return Err(format!("{} of {} setters not detoured, the first at {at:#x}: {e}", failed.len(), s.replay.len()));
    }

    // 5. Arrays inside objects, and elements the title constructs.
    let p = &s.particles;
    let (arrays, size) = particle_arrays(s);
    patch("the particle manager's size", p.alloc.rva, p.alloc.old, &with_last(&p.alloc, &(size as u32).to_le_bytes()))?;
    patch("the particle manager's size", p.free.rva, p.free.old, &with_last(&p.free, &(size as u32).to_le_bytes()))?;
    detour("the particle manager's constructor", p.constructor, particles as *const () as usize, &PARTICLES)?;
    for &(rva, array) in p.uses {
        patch("a particle array's offset", rva, &(p.arrays[array].0 as u32).to_le_bytes(), &(arrays[array].0 as u32).to_le_bytes())?;
    }
    let q = &s.async_queue;
    let size = (async_queue_size(s) as u32).to_le_bytes();
    patch("the async queue's size", q.alloc.rva, q.alloc.old, &with_last(&q.alloc, &size))?;
    patch("the async queue's size", q.free.rva, q.free.old, &with_last(&q.free, &size))?;
    unsafe { larp_loader::call_site(base + q.construct.rva, &q.construct.bytes, async_queue as *const () as usize) }
        .map_err(|e| format!("the async queue's constructor call not replaced: {e}"))?;
    for (k, b) in s.built.iter().enumerate() {
        unsafe { larp_loader::call_after(base + b.call.rva, &b.call.bytes, built, k) }
            .map_err(|e| format!("the call at title+{:#x} not replaced: {e}", b.call.rva))?;
    }
    for (site, size) in s.grown {
        patch("an object's size", site.rva, site.old, &with_last(site, &size.to_le_bytes()))?;
    }
    detour("the slot viewports' maker", s.slot_viewports.create, viewports_create as *const () as usize, &VIEWPORTS_CREATE)?;
    detour("the slot viewports' refresh", s.slot_viewports.refresh, viewports_refresh as *const () as usize, &VIEWPORTS_REFRESH)?;
    detour("the reset of an array", s.reset.0, reset as *const () as usize, &RESET)?;

    // 4. Counted or encoded by thread.
    unsafe { larp_loader::call_stub(base + s.tag_index.rva, s.tag_index.old, &tag_stub(s)) }
        .map_err(|e| format!("the waiter's tag at title+{:#x} not patched: {e}", s.tag_index.rva))?;
    unsafe { larp_loader::call_stub(base + s.index_store.rva, s.index_store.old, &index_store_stub(s)) }
        .map_err(|e| format!("the index byte's store at title+{:#x} not patched: {e}", s.index_store.rva))?;
    // Every rank the table of ours has an entry for; the title fills as
    // many as it has threads and the rest stay 0, which is what a rank
    // without an entry gets.
    for bound in &s.rank_bounds {
        patch("a rank bound", bound.rva, bound.old, &with_last(bound, &[(BUILT + s.added.len() - 1) as u8]))?;
    }
    let inline_track = inline_track_slots_enabled();
    let routines: [unsafe extern "C" fn(); 6] = if inline_track {
        [
            larp_track_inline_load_first,
            larp_track_inline_store_first,
            larp_track_inline_clear_second,
            larp_track_inline_load_second,
            larp_track_inline_store_second,
            larp_track_inline_clear_first,
        ]
    } else {
        [
            larp_track_load_first,
            larp_track_store_first,
            larp_track_clear_second,
            larp_track_load_second,
            larp_track_store_second,
            larp_track_clear_first,
        ]
    };
    if inline_track {
        unsafe { larp_loader::call_stub(base + s.track_alloc.rva, s.track_alloc.old, TRACK_ALLOC_SIZE_STUB) }
            .map_err(|e| format!("state track tail growth at title+{:#x} not patched: {e}", s.track_alloc.rva))?;
    }
    for (site, routine) in s.track_slots.iter().zip(routines) {
        // `jmp [rip]` and the routine's address: the title's call of the
        // stub goes on into the routine, which returns to the title.
        let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
        stub.extend((routine as usize as u64).to_le_bytes());
        unsafe { larp_loader::call_stub(base + site.rva, site.old, &stub) }
            .map_err(|e| format!("a state record's slot at title+{:#x} not patched: {e}", site.rva))?;
    }
    let views: [unsafe extern "C" fn(); 2] = [larp_shadow_view_r12, larp_shadow_view_r15];
    for (site, routine) in s.shadow_views.iter().zip(views) {
        let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
        stub.extend((routine as usize as u64).to_le_bytes());
        unsafe { larp_loader::call_stub(base + site.rva, site.old, &stub) }
            .map_err(|e| format!("a shadow map's view at title+{:#x} not patched: {e}", site.rva))?;
    }
    if !inline_track {
        unsafe { larp_loader::call_after(base + s.track_made.rva, &s.track_made.bytes, track_made, 0) }
            .map_err(|e| format!("the state record's clearing at title+{:#x} not replaced: {e}", s.track_made.rva))?;
    }
    patch("the contexts' slot mask", s.context_slots.rva, s.context_slots.old, &with_last(&s.context_slots, &[((1u32 << threads) - 1) as u8]))?;
    detour("frame_run_render_phases", s.run_phases, run_phases as *const () as usize, &RUN_PHASES)?;
    patch("async compute's switch", s.async_compute.rva, s.async_compute.old, &with_last(&s.async_compute, &[0]))?;
    patch("the count", s.count.rva, s.count.old, &with_last(&s.count, &(threads as u32).to_le_bytes()))?;
    Ok(s.replay.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_cell_tls_and_track_made_share_static_cells() {
        let entry = 0x7FFF_1234_5670usize;
        let c0 = track_cell(entry, 5, 0);
        let c0_hit = track_cell(entry, 5, 0);
        let c5 = track_cell(entry, 7, 1);
        assert_eq!(c0, c0_hit);
        assert_ne!(c0, c5);
        unsafe {
            (*c0).store(0xDEAD_BEEF, Ordering::Relaxed);
            (*c5).store(0xCAFE_BABE, Ordering::Relaxed);
        }
        // Cross-thread lookup must resolve the exact same leaked cells.
        let other_c0 = std::thread::spawn(move || track_cell(entry, 5, 0) as usize).join().unwrap();
        assert_eq!(other_c0, c0 as usize);
        // `track_made` zeroes all 6 cells in place (visible via both TLS and shard).
        track_made(entry, 0);
        unsafe {
            assert_eq!((*c0).load(Ordering::Relaxed), 0);
            assert_eq!((*c5).load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn inline_track_slots_tail_offsets_match_allocated_tail() {
        // Synthetic texture state-track record: 0x90 base + 0x40 inline tail = 0xD0 bytes.
        let mut rec = [0u64; 0xD0 / 8];
        let base = rec.as_mut_ptr().cast::<u8>();
        unsafe {
            *(base.add(0x82).cast::<u16>()) = 0xD0;
            // Verify slots 0..8 store/load/clear for both first_use_rec and worker_xrec without clobbering neighbors.
            for slot in 0usize..8 {
                let v1 = 0x1111_0000_0000_0000u64 | (slot as u64);
                let v2 = 0x2222_0000_0000_0000u64 | (slot as u64);
                std::arch::asm!(
                    "call {store_first}",
                    in("r13") base,
                    in("rdi") slot,
                    in("r12") v1,
                    store_first = sym larp_track_inline_store_first,
                    clobber_abi("C"),
                );
                let mut got1: u64;
                std::arch::asm!(
                    "call {load_first}",
                    in("r13") base,
                    in("rdi") slot,
                    out("r12") got1,
                    load_first = sym larp_track_inline_load_first,
                    clobber_abi("C"),
                );
                assert_eq!(got1, v1, "first_use_rec mismatch at slot {slot}");

                // `rbx` is reserved by LLVM, so wrap via `push rbx; mov rbx, ...; pop rbx`.
                let got2: u64;
                std::arch::asm!(
                    "push rbx",
                    "mov rbx, rcx",
                    "call {store_second}",
                    "xor ebx, ebx",
                    "call {load_second}",
                    "mov rax, rbx",
                    "pop rbx",
                    in("r14") base,
                    in("r12") slot,
                    in("rcx") v2,
                    out("rax") got2,
                    store_second = sym larp_track_inline_store_second,
                    load_second = sym larp_track_inline_load_second,
                    clobber_abi("C"),
                );
                assert_eq!(got2, v2, "worker_xrec mismatch at slot {slot}");
            }
            // Clear slot 6 second and slot 7 first, verifying flags preserved and adjacent slots untouched.
            std::arch::asm!(
                "call {clear_second}",
                in("r13") base,
                in("rdi") 6usize,
                clear_second = sym larp_track_inline_clear_second,
                clobber_abi("C"),
            );
            std::arch::asm!(
                "call {clear_first}",
                in("r14") base,
                in("r12") 7usize,
                clear_first = sym larp_track_inline_clear_first,
                clobber_abi("C"),
            );
            assert_eq!(*(base.add(0x82).cast::<u16>()), 0xD0);
            // Tail starts at 0x90: first[5..8] at 0x90,0x98,0xA0; second[5..8] at 0xA8,0xB0,0xB8.
            assert_eq!(*(base.add(0x90).cast::<u64>()), 0x1111_0000_0000_0005);
            assert_eq!(*(base.add(0x98).cast::<u64>()), 0x1111_0000_0000_0006);
            assert_eq!(*(base.add(0xA0).cast::<u64>()), 0);
            assert_eq!(*(base.add(0xA8).cast::<u64>()), 0x2222_0000_0000_0005);
            assert_eq!(*(base.add(0xB0).cast::<u64>()), 0);
            assert_eq!(*(base.add(0xB8).cast::<u64>()), 0x2222_0000_0000_0007);
        }
    }
}
