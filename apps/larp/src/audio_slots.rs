// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from 119-tempo (commit 041ab6e, mhbzr), GPL-3.0-or-later.
// Original 2-slot bottleneck finding from larp-more-better 0.9.0 (8f4174a).

//! Uncaps the retail `1.0.2.1` 2-slot audio command handoff (`~107 FPS`
//! semaphore ceiling) by buffering up to [`MOST`] filled slots (`8` total
//! with the title's own two).
//!
//! Each audio client hands a frame's commands to the mixer in one of two
//! slots, and the mixer takes a slot only after [`MIXES`] mixes (`16–21 ms`,
//! avg `18.7 ms`) have ended since it was filled. Above `~107 FPS`, the game
//! thread stalls `5–12 ms` waiting on the slot semaphore.
//!
//! When the slot about to be waited on is still full, [`keep`] copies its
//! commands, clears the slot, and releases its semaphore. The mixer runs kept
//! commands in FIFO order before checking the live slots once their three
//! mixes have ended ([`run_kept`]), holding [`QUEUE`] across both `run_kept`
//! and the original `take` so a slot is taken in exactly one place. Past
//! [`MOST`] kept slots, the title waits as before.
//!
//! Default-ON, single-path, zero new environment flags. All retail RVAs and
//! byte masks live in `larp_titledb::rvadb::w26::audio_slots`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use larp_loader::larp_titledb::rvadb::w26::{RETAIL_1_0_2_1_BLAKE3, audio_slots as spec};

/// Maximum buffered slots' commands (`8` total including the title's two).
const MOST: usize = 6;
/// Mixes that must end between a slot's filling and its taking (retail value).
const MIXES: u32 = 3;

/// A client's slot (two consecutive 40-byte slots at the start of a client).
#[repr(C)]
struct Slot {
    header: usize,
    commands: usize,
    capacity: u32,
    _owned: u32,
    /// Bytes of `commands` currently populated.
    used: AtomicU32,
    _most_used: u32,
    _name: u32,
}

/// Shared title/mixer synchronization header for a slot.
#[repr(C)]
struct Header {
    /// Semaphore handle released when the slot becomes reusable.
    free: usize,
    _lock: [u32; 8],
    /// `1` from filling until taking.
    full: AtomicU8,
    /// Mixer's ended-mix count when the slot was filled.
    mixes: AtomicU32,
    /// Monotonic slot sequence number for this client.
    number: AtomicU32,
}

/// Retail command-walk cursor passed to `next_command`.
#[repr(C)]
struct Walk {
    slot: *const Slot,
    at: u32,
    seen: u32,
    _kept: u32,
}

/// Resolved retail functions and client-table pointer.
struct Title {
    clients: usize,
    next: unsafe extern "system" fn(*mut Walk) -> usize,
    run: unsafe extern "system" fn(usize, usize),
    release: unsafe extern "system" fn(usize, u32) -> u64,
}

/// A full slot's commands buffered ahead of the mixer taking them.
struct Kept {
    client: usize,
    /// 16-byte-aligned copy matching the slot buffer alignment.
    commands: Vec<u128>,
    used: u32,
    mixes: u32,
    number: u32,
}

#[derive(Default)]
struct Queue {
    kept: VecDeque<Kept>,
    /// Recycled command buffers to avoid per-frame allocations.
    spare: Vec<Vec<u128>>,
    count: u64,
}

static TITLE: OnceLock<Title> = OnceLock::new();
static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    kept: VecDeque::new(),
    spare: Vec::new(),
    count: 0,
});
static WAIT_ORIG: AtomicUsize = AtomicUsize::new(0);
static TAKE_ORIG: AtomicUsize = AtomicUsize::new(0);

/// Stage 0 counters for buffered-slot activity.
static KEPT_SLOTS: AtomicU64 = AtomicU64::new(0);
static RAN_SLOTS: AtomicU64 = AtomicU64::new(0);
static STALL_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static MAX_DEPTH: AtomicU64 = AtomicU64::new(0);

fn queue() -> MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn is_due(ended: u32, mixes_when_filled: u32) -> bool {
    // Wrap-safe comparison matching `ended >= mixes_when_filled + MIXES`.
    (ended.wrapping_sub(mixes_when_filled.wrapping_add(MIXES)) as i32) >= 0
}

#[inline]
fn bounds_ok(image_size: usize) -> bool {
    if image_size == 0 {
        return false;
    }
    let covers = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|end| end <= image_size);
    covers(spec::WAIT_RVA, spec::WAIT_ENTRY.len())
        && covers(spec::TAKE_RVA, spec::TAKE_ENTRY.len())
        && covers(spec::CLIENTS_RVA, size_of::<usize>())
        && covers(spec::NEXT_COMMAND_RVA, 1)
        && covers(spec::RUN_COMMAND_RVA, 1)
        && covers(spec::RELEASE_RVA, 1)
}

/// Copies the commands of `client`'s next-to-fill slot if it is still full,
/// marks it free, and releases its semaphore so the upcoming wait returns at once.
///
/// # Safety
/// `title` must describe the live retail image (or a matching synthetic layout
/// in tests), `client` must be a valid client index or negative, and only the
/// client's slot-filling thread calls this.
unsafe fn keep(title: &Title, client: i32, lock_queue: impl FnOnce() -> MutexGuard<'static, Queue>) {
    let Ok(client_idx) = usize::try_from(client) else {
        return;
    };
    // SAFETY: title-owned table/slot layout while `full & 1 == 1`. Holding
    // `QUEUE` excludes `taking`, so either this path or the mixer takes the slot.
    unsafe {
        let clients = *(title.clients as *const usize);
        if clients == 0 {
            return;
        }
        let client_ptr = *((clients + 8 * client_idx) as *const usize);
        if client_ptr == 0 {
            return;
        }
        let filling = *((client_ptr + spec::CLIENT_FILLING_OFF) as *const u32) as usize;
        if filling >= 2 {
            return;
        }
        let slot = &*((client_ptr + filling * size_of::<Slot>()) as *const Slot);
        let Some(header) = (slot.header as *const Header).as_ref() else {
            return;
        };
        if header.full.load(Ordering::Acquire) & 1 == 0 {
            return;
        }
        let mut q = lock_queue();
        // Re-check under the queue lock in case the mixer just drained the slot.
        if header.full.load(Ordering::Acquire) & 1 == 0 {
            return;
        }
        if q.kept.len() >= MOST {
            STALL_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let used = slot.used.load(Ordering::Acquire).min(slot.capacity);
        if used > 0 && slot.commands == 0 {
            return;
        }
        let mut commands = q.spare.pop().unwrap_or_default();
        commands.clear();
        commands.resize((used as usize).div_ceil(16), 0);
        if used > 0 {
            std::ptr::copy_nonoverlapping(
                slot.commands as *const u8,
                commands.as_mut_ptr().cast::<u8>(),
                used as usize,
            );
        }
        q.kept.push_back(Kept {
            client: client_ptr,
            commands,
            used,
            mixes: header.mixes.load(Ordering::Relaxed),
            number: header.number.load(Ordering::Relaxed),
        });
        q.count += 1;
        let depth = q.kept.len() as u64;
        MAX_DEPTH.fetch_max(depth, Ordering::Relaxed);
        let total = KEPT_SLOTS.fetch_add(1, Ordering::Relaxed) + 1;
        if total.is_power_of_two() {
            tracing::info!(
                kept_slots = total,
                queue_depth = depth,
                "audio_slots: buffered full slot commands ahead of mixer (power-of-two Stage 0 log)"
            );
        }
        slot.used.store(0, Ordering::Relaxed);
        header.full.store(0, Ordering::Release);
        if header.free != 0 {
            let _ = (title.release)(header.free, 1);
        }
    }
}

/// Runs buffered command sets whose three mixes have ended, oldest first.
///
/// # Safety
/// `title` describes the running title and `mixer` is its live mixer on the
/// mixer thread. Caller holds the queue lock across `run_kept` and original `take`.
unsafe fn run_kept(title: &Title, mixer: usize, q: &mut Queue) {
    // SAFETY: mixer-owned `mixes_ended` counter read on the mixer thread.
    let ended = unsafe { *((mixer + spec::MIXES_ENDED_OFF) as *const u32) };
    while q.kept.front().is_some_and(|k| is_due(ended, k.mixes)) {
        let Some(kept) = q.kept.pop_front() else {
            return;
        };
        let slot = Slot {
            header: 0,
            commands: kept.commands.as_ptr() as usize,
            capacity: kept.used,
            _owned: 0,
            used: AtomicU32::new(kept.used),
            _most_used: 0,
            _name: 0,
        };
        let mut walk = Walk {
            slot: &slot,
            at: 0,
            seen: 0,
            _kept: 0,
        };
        // SAFETY: title functions invoked on the mixer thread; `slot` and
        // `kept.commands` outlive the command walk loop.
        unsafe {
            *((kept.client + spec::CLIENT_TAKEN_OFF) as *mut u32) = kept.number;
            loop {
                let command = (title.next)(&mut walk);
                if command == 0 {
                    break;
                }
                (title.run)(mixer, command);
            }
        }
        RAN_SLOTS.fetch_add(1, Ordering::Relaxed);
        q.spare.push(kept.commands);
    }
}

/// Detour ahead of the title's wait for its next audio command slot.
extern "system" fn waiting(client: i32) -> u64 {
    if let Some(title) = TITLE.get() {
        // SAFETY: title's slot-filling thread call into wait.
        unsafe { keep(title, client, queue) };
    }
    // SAFETY: trampoline to original wait installed before this detour became reachable.
    let original: extern "system" fn(i32) -> u64 =
        unsafe { std::mem::transmute(WAIT_ORIG.load(Ordering::Acquire)) };
    original(client)
}

/// Detour ahead of the mixer's per-mix slot drain. Keeps `QUEUE` locked across
/// `run_kept` and `original(mixer)` so each slot is consumed in exactly one place.
extern "system" fn taking(mixer: usize) -> u64 {
    let mut q = queue();
    if let Some(title) = TITLE.get() {
        // SAFETY: mixer thread call into take.
        unsafe { run_kept(title, mixer, &mut q) };
    }
    // SAFETY: trampoline to original take installed before this detour became reachable.
    let original: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(TAKE_ORIG.load(Ordering::Acquire)) };
    original(mixer)
}

/// # Safety
/// `base` points to the verified retail `1.0.2.1` image.
unsafe fn resolve_title(base: usize) -> Title {
    // SAFETY: caller verified build hash and `bounds_ok(image_size)`.
    unsafe {
        Title {
            clients: base.wrapping_add(spec::CLIENTS_RVA),
            next: std::mem::transmute::<usize, unsafe extern "system" fn(*mut Walk) -> usize>(
                base.wrapping_add(spec::NEXT_COMMAND_RVA),
            ),
            run: std::mem::transmute::<usize, unsafe extern "system" fn(usize, usize)>(
                base.wrapping_add(spec::RUN_COMMAND_RVA),
            ),
            release: std::mem::transmute::<usize, unsafe extern "system" fn(usize, u32) -> u64>(
                base.wrapping_add(spec::RELEASE_RVA),
            ),
        }
    }
}

/// Installs the default-ON `audio_slots` detours (`take` strictly before `wait`)
/// on verified retail `1.0.2.1` images before title threads start.
pub fn install(blake3_hex: &str, base: usize, image_size: usize) {
    const WITHOUT: &str =
        "game thread waits on the retail 2-slot audio mixer ceiling (~107 FPS)";
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_1_0_2_1_BLAKE3) {
        tracing::debug!("audio_slots: unsupported build; {WITHOUT}");
        return;
    }
    if base == 0 || !bounds_ok(image_size) {
        tracing::warn!(
            image_size,
            "audio_slots: image bounds check failed; {WITHOUT}"
        );
        return;
    }
    // SAFETY: build hash and image bounds verified above; no title thread runs yet.
    let title = unsafe { resolve_title(base) };
    let _ = TITLE.set(title);

    // Install `take` strictly before `wait`: if `wait` fails, nothing is ever
    // buffered that would not be drained.
    for (what, rva, entry, rip_rel, hook, original) in [
        (
            "take",
            spec::TAKE_RVA,
            spec::TAKE_ENTRY,
            spec::TAKE_RIP_RELATIVE,
            taking as *const () as usize,
            &TAKE_ORIG,
        ),
        (
            "wait",
            spec::WAIT_RVA,
            spec::WAIT_ENTRY,
            spec::WAIT_RIP_RELATIVE,
            waiting as *const () as usize,
            &WAIT_ORIG,
        ),
    ] {
        // SAFETY: exact entry bytes verified inside `larp_loader::detour`,
        // `rip_rel` matches `w26::audio_slots`, and no title thread runs yet.
        let placed = unsafe {
            larp_loader::detour(base.wrapping_add(rva), entry, rip_rel, hook, original)
        };
        if let Err(e) = placed {
            tracing::warn!(
                site = what,
                rva = format_args!("{rva:#x}"),
                error = %e,
                "audio_slots: detour failed; {WITHOUT}"
            );
            return;
        }
    }
    tracing::info!(
        most = MOST,
        mixes = MIXES,
        take_rva = format_args!("{:#x}", spec::TAKE_RVA),
        wait_rva = format_args!("{:#x}", spec::WAIT_RVA),
        "audio_slots: uncap retail 2-slot audio mixer ceiling (6 buffered slots, 8 total)"
    );
}

/// Logs buffered-slot summary statistics at process exit when active.
pub fn at_exit() {
    let kept = KEPT_SLOTS.load(Ordering::Relaxed);
    let ran = RAN_SLOTS.load(Ordering::Relaxed);
    let fallbacks = STALL_FALLBACKS.load(Ordering::Relaxed);
    let max_depth = MAX_DEPTH.load(Ordering::Relaxed);
    if kept > 0 || fallbacks > 0 {
        tracing::info!(
            kept_slots = kept,
            ran_slots = ran,
            max_depth,
            stall_fallbacks = fallbacks,
            "audio_slots: shutdown summary"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static RUN_LOG: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    static FREED: AtomicU32 = AtomicU32::new(0);

    unsafe extern "system" fn test_next(walk: *mut Walk) -> usize {
        unsafe {
            let walk = &mut *walk;
            let slot = &*walk.slot;
            if walk.at >= slot.used.load(Ordering::Relaxed) {
                return 0;
            }
            walk.at += 4;
            slot.commands + walk.at as usize - 4
        }
    }

    unsafe extern "system" fn test_run(_: usize, command: usize) {
        RUN_LOG
            .lock()
            .unwrap()
            .push(unsafe { *(command as *const u32) });
    }

    unsafe extern "system" fn test_release(_: usize, count: u32) -> u64 {
        FREED.fetch_add(count, Ordering::Relaxed).into()
    }

    struct Client {
        words: Box<[u64; 0xD8 / 8]>,
        headers: Box<[Header; 2]>,
        memory: Box<[[u32; 16]; 2]>,
        table: Box<[usize; 1]>,
    }

    impl Client {
        fn new() -> Box<Client> {
            let header = || Header {
                free: 1,
                _lock: [0; 8],
                full: AtomicU8::new(0),
                mixes: AtomicU32::new(0),
                number: AtomicU32::new(0),
            };
            let mut c = Box::new(Client {
                words: Box::new([0; 0xD8 / 8]),
                headers: Box::new([header(), header()]),
                memory: Box::new([[0; 16]; 2]),
                table: Box::new([0]),
            });
            c.table[0] = c.words.as_ptr() as usize;
            for i in 0..2 {
                let slot = Slot {
                    header: &raw const c.headers[i] as usize,
                    commands: c.memory[i].as_ptr() as usize,
                    capacity: 64,
                    _owned: 0,
                    used: AtomicU32::new(0),
                    _most_used: 0,
                    _name: 0,
                };
                unsafe { c.words.as_mut_ptr().cast::<Slot>().add(i).write(slot) };
            }
            c
        }

        fn fill(&mut self, i: usize, commands: &[u32], mixes: u32, number: u32, next: u64) {
            self.memory[i][..commands.len()].copy_from_slice(commands);
            let slot = unsafe { &*self.words.as_ptr().cast::<Slot>().add(i) };
            slot.used
                .store(4 * commands.len() as u32, Ordering::Relaxed);
            self.headers[i].mixes.store(mixes, Ordering::Relaxed);
            self.headers[i].number.store(number, Ordering::Relaxed);
            self.headers[i].full.store(1, Ordering::Release);
            self.words[spec::CLIENT_FILLING_OFF / 8] = next;
        }

        fn taken(&self) -> u32 {
            unsafe {
                *self
                    .words
                    .as_ptr()
                    .cast::<u8>()
                    .add(spec::CLIENT_TAKEN_OFF)
                    .cast::<u32>()
            }
        }
    }

    #[test]
    fn full_slot_is_kept_and_run_in_order_after_three_mixes() {
        static KEPT: Mutex<Queue> = Mutex::new(Queue {
            kept: VecDeque::new(),
            spare: Vec::new(),
            count: 0,
        });
        RUN_LOG.lock().unwrap().clear();
        FREED.store(0, Ordering::Relaxed);

        let lock = || KEPT.lock().unwrap();
        let mut client = Client::new();
        let title = Title {
            clients: &raw const client.table as usize,
            next: test_next,
            run: test_run,
            release: test_release,
        };
        let mut mixer = vec![0u32; spec::MIXES_ENDED_OFF / 4 + 1];
        let mixer_at = mixer.as_ptr() as usize;

        // Empty or negative client index: no-op.
        unsafe { keep(&title, 0, lock) };
        unsafe { keep(&title, -1, lock) };
        assert_eq!(lock().kept.len(), 0);

        client.fill(0, &[1, 2, 3], 10, 7, 1);
        client.fill(1, &[4, 5], 11, 8, 0);
        unsafe { keep(&title, 0, lock) };
        assert_eq!((lock().kept.len(), FREED.load(Ordering::Relaxed)), (1, 1));
        assert_eq!(client.headers[0].full.load(Ordering::Relaxed), 0);

        client.fill(0, &[6], 11, 9, 1);
        unsafe { keep(&title, 0, lock) };
        assert_eq!((lock().kept.len(), FREED.load(Ordering::Relaxed)), (2, 2));

        for (ended, ran, taken) in [
            (12, &[][..], 0),
            (13, &[1, 2, 3][..], 7),
            (14, &[1, 2, 3, 4, 5][..], 8),
        ] {
            mixer[spec::MIXES_ENDED_OFF / 4] = ended;
            unsafe { run_kept(&title, mixer_at, &mut lock()) };
            assert_eq!(*RUN_LOG.lock().unwrap(), ran);
            assert_eq!(client.taken(), taken);
        }

        // At MOST kept slots, the next full slot stays full so the title waits.
        for n in 0..MOST as u32 + 1 {
            client.fill(1, &[n], 20, n, 1);
            unsafe { keep(&title, 0, lock) };
        }
        assert_eq!(lock().kept.len(), MOST);
        assert_eq!(client.headers[1].full.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn mix_counter_wraparound_triggers_at_exact_three_mixes() {
        let filled = u32::MAX - 1;
        assert!(!is_due(filled, filled));
        assert!(!is_due(u32::MAX, filled));
        assert!(!is_due(0, filled));
        assert!(is_due(1, filled));
        assert!(is_due(2, filled));
    }

    #[test]
    fn null_table_null_client_and_zero_used_commands_are_safe() {
        static KEPT: Mutex<Queue> = Mutex::new(Queue {
            kept: VecDeque::new(),
            spare: Vec::new(),
            count: 0,
        });
        let lock = || KEPT.lock().unwrap();

        unsafe extern "system" fn noop_release(_: usize, _: u32) -> u64 {
            0
        }

        let null_table: usize = 0;
        let title_null_table = Title {
            clients: &raw const null_table as usize,
            next: test_next,
            run: test_run,
            release: noop_release,
        };
        unsafe { keep(&title_null_table, 0, lock) };
        assert!(lock().kept.is_empty());

        let mut client = Client::new();
        let saved_ptr = client.table[0];
        client.table[0] = 0;
        let title = Title {
            clients: &raw const client.table as usize,
            next: test_next,
            run: test_run,
            release: noop_release,
        };
        unsafe { keep(&title, 0, lock) };
        assert!(lock().kept.is_empty());

        // Zero-length command slot must keep cleanly without dereferencing commands ptr.
        client.table[0] = saved_ptr;
        client.fill(0, &[], 5, 42, 0);
        unsafe {
            let slot = &mut *client.words.as_mut_ptr().cast::<Slot>();
            slot.commands = 0;
            keep(&title, 0, lock);
        }
        assert_eq!(lock().kept.len(), 1);
        assert_eq!(lock().kept[0].used, 0);
    }

    #[test]
    fn unsupported_build_and_short_image_fail_closed() {
        assert!(!bounds_ok(0));
        assert!(!bounds_ok(spec::CLIENTS_RVA));
        assert!(bounds_ok(spec::CLIENTS_RVA + size_of::<usize>()));
        install("0000", 0, 0);
        install(RETAIL_1_0_2_1_BLAKE3, 0, spec::CLIENTS_RVA + 8);
    }
}
