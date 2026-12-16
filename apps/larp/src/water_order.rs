//! `LARP_WATER_DISTURBER_ORDER=1` (off by default; read once at start):
//! keeps the title's render-side water disturbers in the generation they
//! were made for, so foam and ripples on small water bodies stop dropping out
//! and doubling from frame to frame (`49-sousa-larp dfd9733` PR #31,
//! PixelFoundry2932). Build 1.0.2.1 only; any other image, or any byte below
//! that differs, installs nothing.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

const HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_WATER_DISTURBER_ORDER";

const MANAGERS: [usize; 2] = [0xa4dc080, 0xa6fc7e0];
const LOCK: usize = 0x40;
const SELECTOR: usize = 0x9d310;
const BANKS: [usize; 2] = [0x2d2f0, 0x65300];
const RECORD: usize = 0xb0;
pub(crate) const SET_CAP: usize = 128;

const PASS_FN: usize = 0x2623bd0;
const SUBMIT_FN: usize = 0x8e0b50;
const APPEND_FN: usize = 0xed0890;
const ROTATE_FN: usize = 0x395990;
const SWAP_FN: usize = 0x8de430;
const LOCK_FN: usize = 0x4b40;
const UNLOCK_FN: usize = 0x4d9dab0;

const PASS_SITE: (usize, [u8; 5]) = (0xa8de37, [0xe8, 0x94, 0x5d, 0xb9, 0x01]);
const SUBMIT_SITES: [(usize, [u8; 5]); 3] = [
    (0xaa453b, [0xe8, 0x10, 0xc6, 0xe3, 0xff]),
    (0xaa49ed, [0xe8, 0x5e, 0xc1, 0xe3, 0xff]),
    (0xaa4b0a, [0xe8, 0x41, 0xc0, 0xe3, 0xff]),
];
const SWAP_SITE: (usize, [u8; 5]) = (0x8de424, [0xe8, 0x07, 0x00, 0x00, 0x00]);
const ROUTE_TAIL: (usize, [u8; 5]) = (0xed06aa, [0xe9, 0xe1, 0x01, 0x00, 0x00]);
const ROTATE_TAIL: (usize, [u8; 5]) = (0x395984, [0xe9, 0x07, 0x00, 0x00, 0x00]);

const VERIFY: &[(usize, &[u8])] = &[
    (0x395980, &[0x48, 0x8b, 0x49, 0x38]),
    (
        0x395990,
        &[
            0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x48, 0x83, 0xc1, 0x40,
        ],
    ),
    (0x3959b2, &[0x48, 0x8d, 0xbe, 0x60, 0x07, 0x22, 0x00]),
    (0x3959e0, &[0x8b, 0x81, 0x10, 0xd3, 0x09, 0x00]),
    (0x395a15, &[0x48, 0x69, 0xc0, 0x10, 0x80, 0x03, 0x00]),
    (
        0x395a1c,
        &[
            0x48, 0xc7, 0x84, 0x06, 0xf0, 0xd2, 0x02, 0x00, 0x00, 0x04, 0x00, 0x00,
        ],
    ),
    (
        0x395a30,
        &[
            0x89, 0xc8, 0xc1, 0xe9, 0x1f, 0x01, 0xc1, 0x83, 0xe1, 0xfe, 0x29, 0xc8, 0xc3,
        ],
    ),
    (0xed08fb, &[0x48, 0x8d, 0x71, 0x40]),
    (0xed0921, &[0x42, 0x8b, 0x84, 0x37, 0xf4, 0xd2, 0x02, 0x00]),
    (
        0xed0a40,
        &[
            0x8b, 0x48, 0x04, 0x8d, 0x51, 0x01, 0x48, 0x69, 0xc9, 0xe0, 0x00, 0x00, 0x00, 0x89,
            0x50, 0x04,
        ],
    ),
    (LOCK_FN, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53]),
    (UNLOCK_FN, &[0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a]),
];

fn switch_enabled() -> bool {
    std::env::var(SWITCH).ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    Now,
    Defer,
    Native(Why),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Why {
    Unsynced,
    Stalled,
    Overflow,
    Extra,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rotated {
    Idle,
    Replay,
    Stale,
    Foreign,
}

#[derive(Debug, Default)]
pub(crate) struct Ledger {
    rotations: u64,
    rotated_at: u64,
    owner: u64,
    waiting: Option<(u64, u64)>,
    selectors: [u32; 2],
}

impl Ledger {
    pub(crate) fn pass_end(&mut self, pass: u64, began: u64, swaps: u64, overflow: bool) -> End {
        if self.rotations == 0 {
            return End::Native(Why::Unsynced);
        }
        if swaps >= self.rotated_at.saturating_add(2) {
            self.waiting = None;
            self.owner = 0;
            return End::Native(Why::Stalled);
        }
        if overflow {
            if self.owner == 0 {
                self.owner = pass;
            }
            return End::Native(Why::Overflow);
        }
        let early = self.rotated_at < began;
        if !early && (self.owner == 0 || self.owner == pass) {
            self.owner = pass;
            return End::Now;
        }
        if self.waiting.is_none() {
            self.waiting = Some((pass, began));
            return End::Defer;
        }
        End::Native(Why::Extra)
    }

    pub(crate) fn rotated(&mut self, swaps: u64, selectors: [u32; 2]) -> Rotated {
        let first = self.rotations == 0;
        let alternated =
            selectors[0] == self.selectors[0] ^ 1 && selectors[1] == self.selectors[1] ^ 1;
        self.rotations += 1;
        self.rotated_at = swaps;
        self.selectors = selectors;
        self.owner = 0;
        let waiting = self.waiting.take();
        if !first && !alternated {
            return if waiting.is_some() {
                Rotated::Foreign
            } else {
                Rotated::Idle
            };
        }
        match waiting {
            None => Rotated::Idle,
            Some((_, began)) if swaps > began.saturating_add(1) => Rotated::Stale,
            Some((pass, _)) => {
                self.owner = pass;
                Rotated::Replay
            }
        }
    }
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum Count {
    Sets,
    Records,
    Now,
    Deferred,
    Replayed,
    Unsynced,
    Stalled,
    Overflow,
    Extra,
    Stale,
    Foreign,
    Rejected,
    Len,
}

const NAMES: [&str; Count::Len as usize] = [
    "sets",
    "records",
    "now",
    "deferred",
    "replayed",
    "unsynced",
    "stalled",
    "overflow",
    "extra",
    "stale",
    "foreign",
    "title_rejected",
];

static COUNTS: [AtomicU64; Count::Len as usize] =
    [const { AtomicU64::new(0) }; Count::Len as usize];

fn bump(c: Count, n: u64) {
    COUNTS[c as usize].fetch_add(n, Relaxed);
}

static BASE: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static PASSES: AtomicU64 = AtomicU64::new(0);
static SWAPS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Record([u8; RECORD]);

struct Set {
    pass: u64,
    began: u64,
    n: usize,
    overflow: bool,
    manager: [u8; SET_CAP],
    records: [Record; SET_CAP],
}

impl Set {
    fn new() -> Box<Self> {
        Box::new(Self {
            pass: 0,
            began: 0,
            n: 0,
            overflow: false,
            manager: [0; SET_CAP],
            records: [Record([0; RECORD]); SET_CAP],
        })
    }
}

thread_local! {
    static STAGE: UnsafeCell<Option<Box<Set>>> = const { UnsafeCell::new(None) };
    static OPEN: Cell<bool> = const { Cell::new(false) };
    static INPUT: Cell<usize> = const { Cell::new(0) };
}

struct Shared {
    ledger: UnsafeCell<Ledger>,
    spare: UnsafeCell<Option<Box<Set>>>,
}

// SAFETY: accessed only while owning both guest manager locks and guarded by `BUSY`.
unsafe impl Sync for Shared {}

static SHARED: Shared = Shared {
    ledger: UnsafeCell::new(Ledger {
        rotations: 0,
        rotated_at: 0,
        owner: 0,
        waiting: None,
        selectors: [0; 2],
    }),
    spare: UnsafeCell::new(None),
};
static BUSY: AtomicBool = AtomicBool::new(false);

fn base() -> usize {
    BASE.load(Relaxed) as usize
}

fn manager(i: usize) -> usize {
    base() + MANAGERS[i]
}

fn read_u32(addr: usize) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

fn read_u64(addr: usize) -> u64 {
    unsafe { (addr as *const u64).read_volatile() }
}

fn selector(m: usize) -> u32 {
    read_u32(m + SELECTOR)
}

fn write_count(m: usize) -> u32 {
    read_u32(m + BANKS[(selector(m) & 1) as usize] + 4)
}

fn call1(rva: usize, a: usize) -> usize {
    unsafe {
        std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> usize>(base() + rva)(a)
    }
}

fn append(m: usize, record: usize) -> usize {
    unsafe {
        std::mem::transmute::<usize, unsafe extern "system" fn(usize, usize) -> usize>(
            base() + APPEND_FN,
        )(m, record)
    }
}

fn guest_id() -> u32 {
    let direct = unsafe { larp_loader::current_title_tls_block() };
    let tls = if direct != 0 {
        direct
    } else if let Some(idx) = larp_loader::title_tls_index() {
        let table: *const usize;
        unsafe {
            std::arch::asm!(
                "mov {}, gs:[0x58]",
                out(reg) table,
                options(nostack, readonly, preserves_flags)
            );
            if table.is_null() {
                0
            } else {
                *table.add(idx as usize)
            }
        }
    } else {
        0
    };
    if tls == 0 {
        0
    } else {
        read_u32(tls + 0x1454)
    }
}

fn owns(m: usize, id: u32) -> bool {
    id != 0 && (read_u64(m + LOCK) >> 32) as u32 == id
}

fn commit(set: &Set) {
    for i in 0..set.n {
        let m = manager(set.manager[i] as usize);
        let before = write_count(m);
        let _ = append(m, set.records[i].0.as_ptr() as usize);
        if write_count(m) == before {
            bump(Count::Rejected, 1);
        }
    }
    bump(Count::Records, set.n as u64);
}

fn with_shared<R>(id: u32, f: impl FnOnce(&mut Ledger, &mut Option<Box<Set>>) -> R) -> Option<R> {
    if !owns(manager(0), id) || !owns(manager(1), id) || BUSY.swap(true, Acquire) {
        if ACTIVE.swap(false, AcqRel) {
            tracing::warn!(
                "water order: the title's lock protocol is not as verified; off for this run"
            );
        }
        return None;
    }
    let r = unsafe { f(&mut *SHARED.ledger.get(), &mut *SHARED.spare.get()) };
    BUSY.store(false, Release);
    Some(r)
}

extern "system" fn pass(arg: usize) -> usize {
    if !ACTIVE.load(Relaxed) || OPEN.get() {
        return call1(PASS_FN, arg);
    }
    let id = PASSES.fetch_add(1, Relaxed) + 1;
    let began = SWAPS.load(Acquire);
    STAGE.with(|s| {
        let s = unsafe { &mut *s.get() };
        let set = s.get_or_insert_with(Set::new);
        set.pass = id;
        set.began = began;
        set.n = 0;
        set.overflow = false;
    });
    OPEN.set(true);
    let result = call1(PASS_FN, arg);
    OPEN.set(false);
    STAGE.with(|s| {
        let slot = unsafe { &mut *s.get() };
        if slot.as_ref().is_some_and(|set| set.n != 0) {
            end(slot);
        }
    });
    result
}

fn end(slot: &mut Option<Box<Set>>) {
    let (a, b) = (manager(0), manager(1));
    call1(LOCK_FN, a + LOCK);
    call1(LOCK_FN, b + LOCK);
    let swaps = SWAPS.load(Acquire);
    let done = with_shared(guest_id(), |ledger, spare| {
        let Some((pass, began, overflow)) = slot.as_ref().map(|s| (s.pass, s.began, s.overflow))
        else {
            return;
        };
        let e = if ACTIVE.load(Relaxed) {
            ledger.pass_end(pass, began, swaps, overflow)
        } else {
            End::Native(Why::Unsynced)
        };
        if e == End::Defer {
            std::mem::swap(slot, spare);
            bump(Count::Deferred, 1);
            return;
        }
        if let Some(set) = slot.as_ref() {
            commit(set);
        }
        bump(
            match e {
                End::Now => Count::Now,
                End::Native(Why::Unsynced) | End::Defer => Count::Unsynced,
                End::Native(Why::Stalled) => Count::Stalled,
                End::Native(Why::Overflow) => Count::Overflow,
                End::Native(Why::Extra) => Count::Extra,
            },
            1,
        );
    });
    if done.is_none()
        && let Some(set) = slot.as_ref()
    {
        commit(set);
    }
    bump(Count::Sets, 1);
    call1(UNLOCK_FN, b + LOCK);
    call1(UNLOCK_FN, a + LOCK);
}

extern "system" fn submit(record: usize) -> usize {
    let outer = INPUT.replace(record);
    let r = call1(SUBMIT_FN, record);
    INPUT.set(outer);
    r
}

extern "system" fn route(m: usize, record: usize) -> usize {
    if record != 0 && OPEN.get() && INPUT.get() == record && ACTIVE.load(Relaxed) {
        let which = if m == manager(0) {
            Some(0u8)
        } else if m == manager(1) {
            Some(1)
        } else {
            None
        };
        if let Some(which) = which {
            let staged = STAGE.with(|s| {
                let Some(set) = (unsafe { &mut *s.get() }).as_mut() else {
                    return false;
                };
                if set.n == SET_CAP {
                    set.overflow = true;
                    return false;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        record as *const u8,
                        set.records[set.n].0.as_mut_ptr(),
                        RECORD,
                    );
                }
                set.manager[set.n] = which;
                set.n += 1;
                true
            });
            if staged {
                return 0;
            }
        }
    }
    append(m, record)
}

extern "system" fn rotate(a: usize) -> usize {
    let r = call1(ROTATE_FN, a);
    if ACTIVE.load(Relaxed) && a == manager(0) {
        let swaps = SWAPS.load(Acquire);
        let selectors = [selector(manager(0)), selector(manager(1))];
        let _ = with_shared(guest_id(), |ledger, spare| {
            match ledger.rotated(swaps, selectors) {
                Rotated::Replay => {
                    if let Some(set) = spare.as_ref() {
                        commit(set);
                        bump(Count::Replayed, 1);
                    }
                }
                Rotated::Stale => bump(Count::Stale, 1),
                Rotated::Foreign => bump(Count::Foreign, 1),
                Rotated::Idle => {}
            }
        });
    }
    r
}

extern "system" fn swap(arg: usize) -> usize {
    let r = call1(SWAP_FN, arg);
    let n = SWAPS.fetch_add(1, Release) + 1;
    if n.is_multiple_of(150) {
        log_counts();
    }
    r
}

static LOGGED: AtomicU64 = AtomicU64::new(u64::MAX);

fn log_counts() {
    let sets = COUNTS[Count::Sets as usize].load(Relaxed);
    if LOGGED.swap(sets, Relaxed) == sets {
        return;
    }
    let mut line = String::from("water order:");
    for (name, c) in NAMES.iter().zip(&COUNTS) {
        line.push_str(&format!(" {name} {}", c.load(Relaxed)));
    }
    line.push_str(if ACTIVE.load(Relaxed) {
        " active 1"
    } else {
        " active 0"
    });
    tracing::info!("{line}");
}

/// Installs the hooks when `LARP_WATER_DISTURBER_ORDER=1` and the image is the
/// verified 1.0.2.1 build. Nothing is written otherwise.
///
/// # Safety
/// The title image is mapped at `image_base` and none of its code runs yet.
pub unsafe fn install(hash: &str, image_base: usize) -> anyhow::Result<()> {
    if !switch_enabled() {
        return Ok(());
    }
    if hash != HASH {
        tracing::info!("water order: not this build; {SWITCH} ignored");
        return Ok(());
    }
    for (rva, expected) in VERIFY {
        let got =
            unsafe { std::slice::from_raw_parts((image_base + rva) as *const u8, expected.len()) };
        if got != *expected {
            tracing::warn!(
                "water order: the title's code at {rva:#x} is not as verified; {SWITCH} ignored"
            );
            return Ok(());
        }
    }
    BASE.store(image_base as u64, Relaxed);
    let b = image_base;
    let placed = unsafe {
        (|| -> Result<(), larp_loader::DetourError> {
            larp_loader::call_site(b + PASS_SITE.0, &PASS_SITE.1, pass as *const () as usize)?;
            for (site, bytes) in SUBMIT_SITES {
                larp_loader::call_site(b + site, &bytes, submit as *const () as usize)?;
            }
            larp_loader::call_site(b + SWAP_SITE.0, &SWAP_SITE.1, swap as *const () as usize)?;
            larp_loader::replace(b + ROUTE_TAIL.0, &ROUTE_TAIL.1, route as *const () as usize)?;
            larp_loader::replace(
                b + ROTATE_TAIL.0,
                &ROTATE_TAIL.1,
                rotate as *const () as usize,
            )
        })()
    };
    if let Err(e) = placed {
        tracing::warn!("water order: a hook could not be placed ({e:?}); {SWITCH} ignored");
        return Ok(());
    }
    ACTIVE.store(true, Release);
    tracing::info!(
        "water order ({SWITCH}=1): render-side water disturbers kept in their generation"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synced() -> Ledger {
        let mut l = Ledger::default();
        assert_eq!(l.rotated(1, [1, 1]), Rotated::Idle);
        l
    }

    #[test]
    fn before_the_first_rotation_the_title_path_is_kept() {
        let mut l = Ledger::default();
        assert_eq!(l.pass_end(1, 0, 0, false), End::Native(Why::Unsynced));
    }

    #[test]
    fn every_early_late_history_gives_one_set_per_generation() {
        const FRAMES: u32 = 12;
        for history in 0u32..(1 << FRAMES) {
            let mut l = Ledger::default();
            let mut sel = 0u32;
            let mut gens: Vec<Vec<u64>> = vec![Vec::new()];
            let mut waiting: Option<u64> = None;
            for f in 0..FRAMES as u64 {
                let swaps = f + 1;
                let pass = f + 1;
                let early = history & (1 << f) != 0;
                let run_pass =
                    |l: &mut Ledger, gens: &mut Vec<Vec<u64>>, waiting: &mut Option<u64>| match l
                        .pass_end(pass, swaps, swaps, false)
                    {
                        End::Defer => *waiting = Some(pass),
                        _ => gens.last_mut().unwrap().push(pass),
                    };
                if early {
                    run_pass(&mut l, &mut gens, &mut waiting);
                }
                sel ^= 1;
                gens.push(Vec::new());
                match l.rotated(swaps, [sel, sel]) {
                    Rotated::Replay => gens.last_mut().unwrap().push(waiting.take().unwrap()),
                    Rotated::Idle => {}
                    other => panic!("history {history:#b}: unexpected {other:?}"),
                }
                if !early {
                    run_pass(&mut l, &mut gens, &mut waiting);
                }
            }
            let closed = &gens[2..gens.len() - 1];
            let mut last = 0;
            for (i, g) in closed.iter().enumerate() {
                assert_eq!(g.len(), 1, "history {history:#b}: generation {} holds {g:?}", i + 2);
                assert!(g[0] > last, "history {history:#b}: order broken at {g:?}");
                last = g[0];
            }
        }
    }

    #[test]
    fn foreign_stale_and_overflow_cases() {
        let mut l = synced();
        assert_eq!(l.pass_end(1, 1, 1, false), End::Now);
        assert_eq!(l.pass_end(2, 1, 1, false), End::Defer);
        assert_eq!(l.pass_end(3, 1, 1, false), End::Native(Why::Extra));
        assert_eq!(l.rotated(3, [0, 0]), Rotated::Stale);
        assert_eq!(l.pass_end(4, 3, 3, true), End::Native(Why::Overflow));
        assert_eq!(l.pass_end(5, 3, 3, false), End::Defer);
        assert_eq!(l.rotated(3, [0, 0]), Rotated::Foreign);
    }
}
