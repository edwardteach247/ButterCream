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
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use larp_game::subrender::{Act, Built, By, Fill, Site, Subrender, Table};

#[path = "subrender_beside.rs"]
pub(crate) mod beside;

/// Maximum context slots supported by widened `CONTEXT_SLOT_MASK` + `+0x130` inline `track_slots`
/// (24 slots = render thread + up to 11 workers × 2 contexts when Guest Async Compute is enabled).
const MAX_TRACK_SLOTS: usize = 24;
const EXTRA_TRACK_SLOTS: usize = MAX_TRACK_SLOTS - BUILT; // 19 slots (5..=23)

/// 32-bit lock-free replacement for RAGE's 8-bit `context_slots` mask (`title+0x75DDB7C`),
/// unlocking >8 recording threads and simultaneous Guest Async Compute (`LARP_GUEST_ASYNC_COMPUTE=1`).
static CONTEXT_SLOT_MASK: AtomicU32 = AtomicU32::new(0x1F);

/// Allocates the lowest available context slot index (`0..31`) or `u32::MAX` (`-1`) if exhausted.
extern "system" fn alloc_context_slot() -> u32 {
    let mut cur = CONTEXT_SLOT_MASK.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return u32::MAX;
        }
        let bit = cur & cur.wrapping_neg();
        let next = cur ^ bit;
        match CONTEXT_SLOT_MASK.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return bit.trailing_zeros(),
            Err(actual) => cur = actual,
        }
    }
}

/// Returns a context slot index (`0..31`) back to `CONTEXT_SLOT_MASK` (replaces `title+0x2483AB0`).
extern "system" fn free_context_slot(slot: i32) {
    if (0..32).contains(&slot) {
        CONTEXT_SLOT_MASK.fetch_or(1u32 << (slot as u32), Ordering::AcqRel);
    }
}

/// Returns `(relocated_wait_semaphores_table_addr, added_first_index_byte)` when
/// `subrender::recording_threads` has relocated `wait_semaphores`, allowing
/// `larp-recomp`'s `D3D12_WaitGfxFlushSyncSignal` (`+0x37a50`) to coexist cleanly.
/// Returns `(relocated_wait_semaphores_table_addr, added_index_bytes)` once
/// `subrender::recording_threads` has relocated `wait_semaphores`, allowing
/// `larp-recomp`'s `D3D12_WaitGfxFlushSyncSignal` (`+0x37a50`) to coexist cleanly
/// across non-consecutive multi-block index tables (`V3-2.7`).
pub fn wait_semaphores_info() -> Option<(usize, &'static [u8])> {
    let live = LIVE.get()?;
    let table_addr = live.homes[live.table.wait_semaphores];
    Some((table_addr, live.table.added))
}

/// Opt-in toggle (`LARP_GUEST_ASYNC_COMPUTE=1`) allowing RAGE's guest async compute
/// queue to remain active alongside `w > 5` recording threads (default OFF while
/// Wave D.1 lockstep elimination is pending; ready for Wave D.1 A/B testing).
fn guest_async_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_GUEST_ASYNC_COMPUTE")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        )
    })
}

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
/// behind the build's five (`5..=15`, two for each: `first_use_rec`, `worker_xrec`),
/// by the record's address. Sharded 32 ways with cache-line padding so
/// concurrent subrender recording threads never contend on a shared `RwLock`.
const SUBRENDER_SHARDS: usize = 32;
type TrackMap = FastSubMap<usize, &'static [std::sync::atomic::AtomicU64; EXTRA_TRACK_SLOTS * 2]>;
static TRACK: [PaddedShard<TrackMap>; SUBRENDER_SHARDS] =
    [const { PaddedShard(std::sync::RwLock::new(None)) }; SUBRENDER_SHARDS];

/// Direct-mapped per-thread cache for `track_cell` / `track_made`. Safe without
/// invalidation because every `entry -> &'static [AtomicU64; 22]` mapping in `TRACK`
/// is `Box::leak`'d eternally (`track_made` only zeroes the atomics in-place).
const TRACK_TLS_SIZE: usize = 4096;
const SHADOW_TLS_SIZE: usize = 128;

thread_local! {
    static TRACK_TLS: std::cell::UnsafeCell<[(usize, *const [std::sync::atomic::AtomicU64; EXTRA_TRACK_SLOTS * 2]); TRACK_TLS_SIZE]> =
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
fn track_cells_slow(entry: usize) -> *const [std::sync::atomic::AtomicU64; EXTRA_TRACK_SLOTS * 2] {
    let shard = track_shard(entry);
    let cells: &'static [std::sync::atomic::AtomicU64; EXTRA_TRACK_SLOTS * 2] =
        if let Some(cells) = shard.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&entry).copied()) {
            cells
        } else {
            let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
            *map.get_or_insert_with(Default::default)
                .entry(entry)
                .or_insert_with(|| Box::leak(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; EXTRA_TRACK_SLOTS * 2])))
        };
    let ptr: *const [std::sync::atomic::AtomicU64; EXTRA_TRACK_SLOTS * 2] = cells;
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
/// (`5..=15`).
extern "C" fn track_cell(entry: usize, slot: usize, kind: usize) -> *const std::sync::atomic::AtomicU64 {
    let at = ((slot - BUILT) * 2 + kind).min(EXTRA_TRACK_SLOTS * 2 - 1);
    if entry != 0 {
        let idx = track_tls_slot(entry);
        let hit = TRACK_TLS.with(|tls| {
            // SAFETY: thread-local cache accessed only synchronously on this thread.
            let (k, ptr) = unsafe { (*tls.get())[idx] };
            (k == entry).then_some(ptr)
        });
        if let Some(ptr) = hit {
            // SAFETY: `ptr` points to a `Box::leak`'d `[AtomicU64; 22]`.
            return unsafe { &(*ptr)[at] };
        }
    }
    let ptr = track_cells_slow(entry);
    // SAFETY: `ptr` points to a `Box::leak`'d `[AtomicU64; 22]`.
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
            // SAFETY: `ptr` points to a `Box::leak`'d `[AtomicU64; 22]`.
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
            let ptr: *const [std::sync::atomic::AtomicU64; EXTRA_TRACK_SLOTS * 2] = cells;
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
    fn larp_alloc_context_slot_trampoline();
}

/// Phase 19A + Wave C.2: Default ON (`LARP_INLINE_TRACK_SLOTS=0` falls back to
/// `larp_track_cell` + `TRACK` map). Grows `tex_alloc_state_track` allocations by
/// `+0xC0` B (192 B) so slots `5..=15` (11 extra context slots -> 16 total) live
/// inline at `[rec + word[rec+0x82] - 0xC0]`.
fn inline_track_slots_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_INLINE_TRACK_SLOTS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// `cmove rbx, rdx; add rbx, 0x130; mov rdx, rbx; ret` — preserves entry ZF from
/// `test sil, 0x60` at `0x48_D868`, adds 304-byte tail for slots `5..=23`
/// (`first_use_rec[5..24]` at `tail+0x00..0x98`, `worker_xrec[5..24]` at
/// `tail+0x98..0x130`), which `memset` immediately zeroes and `[r15 + 0x82]` records verbatim.
const TRACK_ALLOC_SIZE_STUB: &[u8] = &[
    0x48, 0x0F, 0x44, 0xDA,             // cmove rbx, rdx
    0x48, 0x81, 0xC3, 0x30, 0x01, 0x00, 0x00, // add rbx, 0x130
    0x48, 0x89, 0xDA,                   // mov rdx, rbx
    0xC3,                               // ret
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
    lea r12, [r13 + r12 - 0x158]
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
    lea rax, [r13 + rax - 0x158]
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
    lea rax, [r13 + rax - 0xC0]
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
    lea rbx, [r14 + rbx - 0xC0]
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
    lea rax, [r14 + rax - 0xC0]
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
    lea rax, [r14 + rax - 0x158]
    mov qword ptr [rax + r12*8], 0
    pop rax
    popfq
    ret

    .globl larp_alloc_context_slot_trampoline
larp_alloc_context_slot_trampoline:
    push r9
    push r10
    push r11
    push rbp
    mov rbp, rsp
    and rsp, -16
    sub rsp, 0x20
    call {alloc_slot}
    mov rsp, rbp
    pop rbp
    pop r11
    pop r10
    pop r9
    ret
    ",
    cell = sym track_cell,
    view = sym shadow_view,
    alloc_slot = sym alloc_context_slot,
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

/// `mov byte [rax + flag], 1` as the title has it, then maps logical thread
/// number `sil` (`0..15`) to its collision-free TLS index byte:
/// - `0..5`   -> `sil` (`0..5`, built-in)
/// - `5..10`  -> `sil + (added[0] - 5)` (block 1: `21..=25`)
/// - `10..15` -> `sil + (added[5] - 10)` (block 2: `40..=44`, `V3-2.7`)
fn index_store_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.index_store.old.to_vec();
    let d1 = s.added[0] - BUILT as u8;
    if s.added.len() > 5 {
        let d2 = s.added[5] - (BUILT as u8 + 5);
        // cmp sil, 5; jb +16 (to store)
        stub.extend([0x40, 0x80, 0xFE, BUILT as u8, 0x72, 16]);
        // cmp sil, 10; jb +6 (to block1)
        stub.extend([0x40, 0x80, 0xFE, (BUILT + 5) as u8, 0x72, 6]);
        // add sil, d2; jmp +4 (to store)
        stub.extend([0x40, 0x80, 0xC6, d2, 0xEB, 4]);
        // block1: add sil, d1
        stub.extend([0x40, 0x80, 0xC6, d1]);
    } else {
        stub.extend([0x40, 0x80, 0xFE, BUILT as u8, 0x72, 0x04]); // cmp sil, 5; jb +4
        stub.extend([0x40, 0x80, 0xC6, d1]); // add sil, first - 5
    }
    stub.extend([0x40, 0x88, 0xB0]); // mov [rax + index], sil
    stub.extend((s.index_at as u32).to_le_bytes());
    stub.push(0xC3);
    stub
}

/// `movzx r10d, byte [rax + index]` as the title has it, then maps the
/// collision-free TLS index byte back to logical thread number `0..15`
/// (fits natively in the 4-bit waiter tag `1..=15` with zero overflow).
fn tag_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.tag_index.old.to_vec();
    let d1 = s.added[0] - BUILT as u8;
    if s.added.len() > 5 {
        let b2 = s.added[5];
        let d2 = b2 - (BUILT as u8 + 5);
        // cmp r10b, added[0]; jb +16 (to ret)
        stub.extend([0x41, 0x80, 0xFA, s.added[0], 0x72, 16]);
        // cmp r10b, added[5]; jb +6 (to block1)
        stub.extend([0x41, 0x80, 0xFA, b2, 0x72, 6]);
        // sub r10d, d2; jmp +4 (to ret)
        stub.extend([0x41, 0x83, 0xEA, d2, 0xEB, 4]);
        // block1: sub r10d, d1
        stub.extend([0x41, 0x83, 0xEA, d1]);
    } else {
        stub.extend([0x41, 0x80, 0xFA, s.added[0], 0x72, 0x04]); // cmp r10b, first; jb +4
        stub.extend([0x41, 0x83, 0xEA, d1]); // sub r10d, first - 5
    }
    stub.push(0xC3);
    stub
}

/// Returns true on Intel Core Ultra processors (Arrow Lake / Lunar Lake / Meteor Lake).
/// Used only for logging the detected CPU in [`asked`]; does not cap or alter the
/// worker count (override explicitly via `LARP_SUBRENDER_WORKERS`).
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

/// Default hard safety cap on recording workers (`GH #3` + `V5-D5`):
/// retail `1.0.2.1` has an unpatched 16-bit context-slot mask at
/// `title+0x75E7EB8 = 0x0FFF` (`title+0x75E_7EB8`, 12 slots `0..=11`, referenced at
/// `title+0x247116e` across 473 sites and backed by `title+0xa943ac0`). Keeping
/// `<= 10` workers (`10 + 1 render = 11 <= 12`) leaves 1 spare slot and keeps
/// 8C/16T hosts safe from oversubscription.
const SAFE_MAX_RECORDING_WORKERS: usize = 10;
const CTX_MASK16_DATA_RVA: usize = 0x75E_7EB8;
const CTX_MASK16_INIT_RVA: usize = 0x247_116E;
const STOCK_CTX_MASK16: u16 = 0x0FFF;

/// Opt-in flag (`LARP_SUBRENDER_WIDE_SLOTS=1`, default OFF) permitting `> 10`
/// recording workers ONLY on `>= 24` fast-logical-thread CPUs (12C/24T / 16C/32T)
/// AND only after live byte verification confirms `title+0x75E7EB8` has been widened
/// beyond stock `0x0FFF` (strictly fail-closed to `10` on stock retail `1.0.2.1`).
fn parse_wide_slots_opt_in(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn wide_slots_opt_in() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_wide_slots_opt_in(std::env::var("LARP_SUBRENDER_WIDE_SLOTS").ok().as_deref()))
}

/// Probes retail `1.0.2.1`'s secondary 16-bit context-slot mask (`title+0x75E7EB8`)
/// and reference site (`title+0x247116e`) in the mapped image at `base`.
/// Returns `Some(mask16)` if both addresses are readable committed image memory.
fn probe_secondary_context_mask(base: usize, run_phases_rva: usize) -> Option<u16> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery};
    if base == 0 || run_phases_rva != 0x43C_38A0 {
        return None;
    }
    let readable = |addr: usize, len: usize| -> bool {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: read-only address-space metadata query.
        let ok = unsafe {
            VirtualQuery(
                addr as *const std::ffi::c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if ok == 0 || mbi.State != MEM_COMMIT || (mbi.Protect & PAGE_NOACCESS) != 0 {
            return false;
        }
        let end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        addr.checked_add(len).is_some_and(|need| need <= end)
    };
    let mask_addr = base.checked_add(CTX_MASK16_DATA_RVA)?;
    let init_addr = base.checked_add(CTX_MASK16_INIT_RVA)?;
    if !readable(mask_addr, 2) || !readable(init_addr, 4) {
        return None;
    }
    // SAFETY: `VirtualQuery` verified `[mask_addr, mask_addr + 2)` is committed and readable.
    Some(unsafe { (mask_addr as *const u16).read_unaligned() })
}

/// Computes the fail-closed recording worker upper bound:
/// - Always `<= SAFE_MAX_RECORDING_WORKERS` (`10`) by default or on `< 24` P-core threads (including 8C/16T).
/// - Even with `LARP_SUBRENDER_WIDE_SLOTS=1` on 12C/24T or 16C/32T (`fast_logical >= 24`),
///   stays fail-closed at `10` whenever `title+0x75E7EB8` holds stock `0x0FFF` (12 slots) or is unverified,
///   because `title+0xa943ac0` backing capacity and its 473 references only hold 12 slots on stock retail `1.0.2.1`.
fn effective_recording_worker_cap(
    table_cap: usize,
    fast_logical: usize,
    wide_slots_requested: bool,
    probed_mask16: Option<u16>,
) -> usize {
    let base_cap = table_cap.min(MAX_TRACK_SLOTS - 1);
    if !wide_slots_requested || fast_logical < 24 {
        return base_cap.min(SAFE_MAX_RECORDING_WORKERS);
    }
    match probed_mask16 {
        Some(mask) if mask != STOCK_CTX_MASK16 && mask.count_ones() > 12 => {
            let mask_workers = (mask.count_ones() as usize).saturating_sub(1);
            base_cap.min(mask_workers)
        }
        _ => base_cap.min(SAFE_MAX_RECORDING_WORKERS),
    }
}

/// Gives the title in the image at `base` the recording threads
/// [`asked`] says, if it is a build we have the table
/// for. Call before any other hook is placed (a detour's moved
/// instructions would keep an address this aims elsewhere) and before the
/// title runs. On error the image may be partially patched and must not run (`#6860`).
pub fn recording_threads(blake3_hex: &str, base: usize) -> Result<usize, String> {
    let Some(s) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.subrender) else {
        tracing::warn!("hook: none for this build (recording threads); the title keeps its {BUILT}");
        return Ok(BUILT);
    };
    let table_cap = BUILT + s.added.len().min(larp_loader::MAX_ADDED);
    let lifted_cap = crate::poolfix::lifted_recorder_cap();
    let wide_req = wide_slots_opt_in() || lifted_cap.is_some();
    let fast_logical = larp_hle::cpus::fast_logical();
    let probed_mask16 = if lifted_cap.is_some() {
        Some(0xFFFF)
    } else if wide_req {
        probe_secondary_context_mask(base, s.run_phases)
    } else {
        None
    };
    let max_workers = if let Some(cap) = lifted_cap {
        table_cap.min(MAX_TRACK_SLOTS - 1).min(cap)
    } else {
        effective_recording_worker_cap(table_cap, fast_logical, wide_req, probed_mask16)
    };
    if wide_req && max_workers <= SAFE_MAX_RECORDING_WORKERS {
        tracing::warn!(
            fast_logical,
            mask16 = probed_mask16.map(|m| format!("{m:#06x}")),
            "recording threads: LARP_SUBRENDER_WIDE_SLOTS=1 kept fail-closed at {SAFE_MAX_RECORDING_WORKERS} \
             (requires >=24 fast logical CPUs and title+0x75E7EB8/title+0xa943ac0 widened beyond stock 0x0FFF)"
        );
    }
    let Some(threads) = asked(max_workers) else {
        return Ok(BUILT);
    };
    let added = &s.added[..threads - BUILT];
    let Some(tls) = larp_loader::title_tls_index() else {
        tracing::warn!("recording threads: the title's TLS index is not known; the title keeps its {BUILT}");
        return Ok(BUILT);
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
        // Earlier sections may already point at the moved arrays (`#6860`).
        Err(e @ larp_loader::MoveError::Protect(_)) => return Err(incomplete_installation(e)),
        Err(e) => {
            tracing::warn!("recording threads: the title's arrays not moved: {e}; the title keeps its {BUILT}");
            return Ok(BUILT);
        }
    };
    let sites: u32 = s.tables.iter().map(|t| t.sites).sum();
    tracing::debug!("hook: recording threads: {} arrays moved, {sites} instructions aimed at them", s.tables.len());
    let live = Live { table: s, base, homes, added };
    for (i, t) in s.tables.iter().enumerate() {
        if t.fill == Fill::Ones {
            // SAFETY: elements of an array of ours.
            live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, t.stride) });
        }
    }

    install_live(&LIVE, live, |live| place(live, tls))?;
    let replayed = s.replay.len();
    tracing::info!(
        inline_track_slots = inline_track_slots_enabled(),
        guest_async_compute = guest_async_compute_enabled(),
        "recording threads: {threads} (index bytes {added:?} for the added ones), {replayed} setters reach each; async compute {}",
        if guest_async_compute_enabled() { "ON (LARP_GUEST_ASYNC_COMPUTE=1)" } else { "off" }
    );
    Ok(threads)
}

fn incomplete_installation(error: impl std::fmt::Display) -> String {
    format!("recording threads: {error}. Installation incomplete. Restart with LARP_SUBRENDER_WORKERS={BUILT}.")
}

// Publish the callback state only after every patch, including the final thread count, succeeds (`#6860`).
fn install_live(
    published: &OnceLock<Live>,
    live: Live,
    place: impl FnOnce(&Live) -> Result<(), String>,
) -> Result<(), String> {
    place(&live).map_err(incomplete_installation)?;
    published
        .set(live)
        .map_err(|_| "recording threads: callback state already installed. Restart the application.".to_owned())
}

// Grow every allocation and sized free before installing `built` copy hooks (`#6860`).
fn place_viewports(
    s: &Subrender,
    mut grow: impl FnMut(&Site, u32) -> Result<(), String>,
    mut hook: impl FnMut(usize, &Built) -> Result<(), String>,
) -> Result<(), String> {
    for (site, size) in s.grown {
        grow(site, *size)?;
    }
    for (k, b) in s.built.iter().enumerate() {
        hook(k, b)?;
    }
    Ok(())
}

/// Steps 3 to 5, the count last. Individual patches cannot undo earlier ones.
fn place(live: &Live, tls: u32) -> Result<(), String> {
    let s = live.table;
    let base = live.base;
    let threads = BUILT + live.added.len();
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
    let with_last = |site: &Site, last: &[u8]| -> Vec<u8> {
        let mut new = site.old.to_vec();
        let at = new.len() - last.len();
        new[at..].copy_from_slice(last);
        new
    };

    // 3. The setters.
    larp_loader::replay_bytes(tls, s.flag_at, s.index_at);
    let dirty = live.homes[s.dirty_words];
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
    place_viewports(
        s,
        |site, size| patch("an object's size", site.rva, site.old, &with_last(site, &size.to_le_bytes())),
        |k, b| {
            unsafe { larp_loader::call_after(base + b.call.rva, &b.call.bytes, built, k) }
                .map_err(|e| format!("the call at title+{:#x} not replaced: {e}", b.call.rva))
        },
    )?;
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
    // Wave C.2 (Wall V2-2): Replace the 8-bit `context_slots` mask (`title+0x75DDB7C`)
    // alloc (`0x583_645C..0x583_648D`) & free (`0x248_3AB0..0x248_3AC7`) with our
    // 32-bit `CONTEXT_SLOT_MASK` so >8 workers & Guest Async Compute never run out of slots.
    const CTX_ALLOC_RVA: usize = 0x583_645C;
    const CTX_ALLOC_OLD: [u8; 49] = [
        0x8A, 0x0D, 0x1A, 0x77, 0xDA, 0x01,
        0x89, 0xCA,
        0x41, 0x89, 0xC8,
        0x89, 0xC8,
        0xF6, 0xDA,
        0x20, 0xCA,
        0x41, 0x28, 0xD0,
        0xF0, 0x44, 0x0F, 0xB0, 0x05, 0x03, 0x77, 0xDA, 0x01,
        0x38, 0xC1,
        0x89, 0xC1,
        0x75, 0xE3,
        0x0F, 0xB6, 0xC2,
        0xF3, 0x0F, 0xBD, 0xC8,
        0xB8, 0x1F, 0x00, 0x00, 0x00,
        0x29, 0xC8,
    ];
    const CTX_FREE_RVA: usize = 0x248_3AB0;
    const CTX_FREE_OLD: [u8; 23] = [
        0x83, 0xF9, 0xFF,
        0x74, 0x11,
        0xB8, 0x01, 0x00, 0x00, 0x00,
        0xC4, 0xE2, 0x71, 0xF7, 0xC0,
        0xF0, 0x08, 0x05, 0xB6, 0xA0, 0x15, 0x05,
        0xC3,
    ];
    let keep_async_legacy = guest_async_compute_enabled();
    let beside_may = beside::requested_kinds(s.beside.all_kinds, s.beside.good_kinds);
    let keep_async = keep_async_legacy || beside_may.is_some();
    let slot_count = if keep_async {
        (1 + threads * 2).min(MAX_TRACK_SLOTS)
    } else {
        (1 + threads).min(MAX_TRACK_SLOTS)
    };
    let wide_mask = (1u32 << slot_count).wrapping_sub(1);
    let mut wide_ctx_ok = false;
    if s.run_phases == 0x43C_38A0 {
        let mut alloc_patch = [0x90u8; 49];
        alloc_patch[0..2].copy_from_slice(&[0x48, 0xB8]); // mov rax, imm64
        alloc_patch[2..10].copy_from_slice(&(larp_alloc_context_slot_trampoline as *const () as usize as u64).to_le_bytes());
        alloc_patch[10..12].copy_from_slice(&[0xFF, 0xD0]); // call rax
        alloc_patch[12..14].copy_from_slice(&[0xEB, 0x23]); // jmp +35 -> +0x583_648D

        let mut free_patch = [0xCCu8; 23];
        free_patch[0..2].copy_from_slice(&[0x48, 0xB8]); // mov rax, imm64
        free_patch[2..10].copy_from_slice(&(free_context_slot as *const () as usize as u64).to_le_bytes());
        free_patch[10..12].copy_from_slice(&[0xFF, 0xE0]); // jmp rax

        let alloc_res = unsafe { larp_loader::patch(base + CTX_ALLOC_RVA, &CTX_ALLOC_OLD, &alloc_patch) };
        let free_res = unsafe { larp_loader::patch(base + CTX_FREE_RVA, &CTX_FREE_OLD, &free_patch) };
        if alloc_res.is_ok() && free_res.is_ok() {
            CONTEXT_SLOT_MASK.store(wide_mask, Ordering::Release);
            wide_ctx_ok = true;
            tracing::info!(
                slots = slot_count,
                mask = format_args!("{wide_mask:#x}"),
                "recording threads: widened context_slots mask to 24-slot AtomicU32"
            );
        } else {
            tracing::warn!(
                ?alloc_res,
                ?free_res,
                "recording threads: widened context_slots patch skipped; falling back to 8-bit mask"
            );
        }
    }
    if !wide_ctx_ok {
        if threads > 8 {
            return Err(format!("requested {threads} recording threads but widened context_slots failed"));
        }
        patch("the contexts' slot mask", s.context_slots.rva, s.context_slots.old, &with_last(&s.context_slots, &[((1u32 << threads) - 1) as u8]))?;
    }
    detour("frame_run_render_phases", s.run_phases, run_phases as *const () as usize, &RUN_PHASES)?;
    let mut beside_ok = false;
    if let Some(may) = beside_may {
        if wide_ctx_ok {
            // SAFETY: title is mapped at `base` and no worker threads run yet.
            match unsafe { beside::install(&s.beside, base, threads, may) } {
                Ok(contexts) => {
                    beside_ok = true;
                    tracing::info!(
                        beside_ring_widened = beside::COUNT,
                        contexts,
                        threads,
                        "recording threads: LARP_GUEST_ASYNC_BESIDE active"
                    );
                }
                Err(why) => {
                    tracing::warn!(
                        error = %why,
                        "recording threads: LARP_GUEST_ASYNC_BESIDE skipped; falling back"
                    );
                }
            }
        } else {
            tracing::warn!(
                "recording threads: LARP_GUEST_ASYNC_BESIDE requires widened context_slots; skipped"
            );
        }
    }
    if !(keep_async_legacy || beside_ok) || !wide_ctx_ok {
        patch("async compute's switch", s.async_compute.rva, s.async_compute.old, &with_last(&s.async_compute, &[0]))?;
    }
    patch("the count", s.count.rva, s.count.old, &with_last(&s.count, &(threads as u32).to_le_bytes()))?;
    Ok(())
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
        // Synthetic texture state-track record: 0x90 base + 0x130 inline tail = 0x1C0 bytes (24 slots!).
        let mut rec = [0u64; 0x1C0 / 8];
        let base = rec.as_mut_ptr().cast::<u8>();
        unsafe {
            *(base.add(0x82).cast::<u16>()) = 0x1C0;
            // Verify all 24 slots (0..24) store/load/clear for both first_use_rec and worker_xrec without clobbering neighbors.
            for slot in 0usize..24 {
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
            // Clear slot 6 second and slot 15 first, verifying flags preserved and adjacent slots untouched.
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
                in("r12") 15usize,
                clear_first = sym larp_track_inline_clear_first,
                clobber_abi("C"),
            );
            assert_eq!(*(base.add(0x82).cast::<u16>()), 0x1C0);
            // Tail starts at 0x90: first[5..24] at 0x90..0x128; second[5..24] at 0x128..0x1C0.
            assert_eq!(*(base.add(0x90).cast::<u64>()), 0x1111_0000_0000_0005);
            assert_eq!(*(base.add(0xD8).cast::<u64>()), 0x1111_0000_0000_000E);
            assert_eq!(*(base.add(0xE0).cast::<u64>()), 0); // slot 15 first cleared
            assert_eq!(*(base.add(0x120).cast::<u64>()), 0x1111_0000_0000_0017); // slot 23 first
            assert_eq!(*(base.add(0x128).cast::<u64>()), 0x2222_0000_0000_0005);
            assert_eq!(*(base.add(0x130).cast::<u64>()), 0); // slot 6 second cleared
            assert_eq!(*(base.add(0x1B8).cast::<u64>()), 0x2222_0000_0000_0017); // slot 23 second
        }
    }

    #[test]
    fn context_slot_mask_alloc_and_free_24_slots() {
        CONTEXT_SLOT_MASK.store(0x00FF_FFFF, Ordering::Release);
        for expected in 0u32..24 {
            assert_eq!(alloc_context_slot(), expected);
        }
        assert_eq!(alloc_context_slot(), u32::MAX);
        free_context_slot(21);
        free_context_slot(3);
        assert_eq!(alloc_context_slot(), 3);
        assert_eq!(alloc_context_slot(), 21);
        assert_eq!(alloc_context_slot(), u32::MAX);
        CONTEXT_SLOT_MASK.store(0x1F, Ordering::Release);
    }

    #[test]
    fn wide_slots_gate_stays_fail_closed_on_8c16t_and_stock_0fff_mask() {
        assert!(!parse_wide_slots_opt_in(None));
        assert!(!parse_wide_slots_opt_in(Some("0")));
        assert!(parse_wide_slots_opt_in(Some("1")));
        assert!(parse_wide_slots_opt_in(Some("on")));

        // Default OFF always caps at 10 regardless of core count or mask.
        assert_eq!(effective_recording_worker_cap(15, 16, false, Some(0xFFFF)), 10);
        assert_eq!(effective_recording_worker_cap(15, 32, false, Some(0xFFFF)), 10);
        // 8C/16T (<24 fast logical) stays capped at 10 even when requested.
        assert_eq!(effective_recording_worker_cap(15, 16, true, Some(0xFFFF)), 10);
        // 16C/32T with stock unpatched `0x0FFF` (12 slots) or unverified stays fail-closed at 10.
        assert_eq!(effective_recording_worker_cap(15, 32, true, None), 10);
        assert_eq!(effective_recording_worker_cap(15, 32, true, Some(STOCK_CTX_MASK16)), 10);
        // 16C/32T with byte-verified widened 16-slot mask (`0xFFFF`) unlocks up to `min(table_cap, 15)`.
        assert_eq!(effective_recording_worker_cap(15, 32, true, Some(0xFFFF)), 15);
        assert_eq!(effective_recording_worker_cap(14, 24, true, Some(0xFFFF)), 14);
    }
}
