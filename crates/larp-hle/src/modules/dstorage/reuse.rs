//! A worker's request buffers kept between its requests. Each request used
//! to allocate its own: the compressed source read from the file, the
//! bounce buffer a plain file read goes through, and the BCPack decoder's
//! records. A load asks for hundreds of MB a second of them (ALFRED
//! measured some 650 MB/s during a save's load), each a fresh allocation
//! whose pages the system zeroes on first touch.
//!
//! - Each worker keeps one of each ([`Set`]) in a thread-local, checked out
//!   for a request ([`Kept::start`]) and put back at its end (not while
//!   unwinding). A request inside another on the same thread gets none.
//! - All kept bytes count against one budget ([`BUDGET`]), a relaxed
//!   atomic: no lock on a request's path. A buffer that would pass it, or
//!   is larger than [`CAP`], is allocated fresh for the request, as before,
//!   and the kept one stays as it was.
//! - A buffer grows in [`STEP`]s; the old one is freed before the new one
//!   is made.
//! - A worker gives its set back when it has had no work for [`IDLE`]
//!   (`super::work`), and at a request with the switch off.
//! - A consumer reads only the bytes this request wrote: a source or bounce
//!   buffer is read in full or the request fails (`super::read_into`), and
//!   the decoder empties and zeroes its records to the length itself
//!   (`bcpack::unpack_in`). Nothing reads a kept buffer past that.
//!
//! `LARP_DSTORAGE_REUSE=0` (or `off`): every request allocates its own, as
//! before. (From ALFRED's `victory-hle` `dstorage/reuse.rs`, where it is
//! `VICTORY_DSTORAGE_REUSE=1`, off by default; its per-buffer counts and
//! in-run A/B switch are not carried, and larp keeps the bounce buffer in
//! the place of ALFRED's page-list buffer, which larp has no use for.)

use std::cell::Cell;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

/// The most bytes all workers keep together across reusable source/bounce/records buffers.
pub(super) const BUDGET: usize = 160 << 20;

/// The largest buffer kept; a larger request allocates its own.
pub(super) const CAP: usize = 16 << 20;

/// Kept buffers grow in steps of this.
pub(super) const STEP: usize = 64 << 10;

/// How long a worker goes without work before it gives its buffers back.
pub(super) const IDLE: Duration = Duration::from_secs(15);

/// Whether the workers keep buffers: unless `LARP_DSTORAGE_REUSE` is `0`
/// (or `off`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked(std::env::var("LARP_DSTORAGE_REUSE").ok().as_deref());
        tracing::info!(
            on,
            budget_mib = BUDGET >> 20,
            cap_mib = CAP >> 20,
            "dstorage: the workers keep their source, bounce and records buffers between requests (LARP_DSTORAGE_REUSE=0: not)"
        );
        on
    })
}

fn asked(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// What the kept buffers may hold together, and hold now.
pub(super) struct Budget {
    held: AtomicUsize,
    limit: AtomicUsize,
    cap: usize,
}

impl Budget {
    pub(super) const fn new(limit: usize, cap: usize) -> Budget {
        Budget { held: AtomicUsize::new(0), limit: AtomicUsize::new(limit), cap }
    }

    #[cfg(test)]
    pub(super) fn held(&self) -> usize {
        self.held.load(Relaxed)
    }

    #[cfg(test)]
    pub(super) fn limit(&self) -> usize {
        self.limit.load(Relaxed)
    }

    #[cfg(test)]
    pub(super) fn set_limit(&self, new_limit: usize) {
        self.limit.store(new_limit.min(BUDGET), Relaxed);
    }

    pub(super) fn over_limit(&self) -> bool {
        self.held.load(Relaxed) > self.limit.load(Relaxed)
    }

    /// Reserves `bytes`, never past the limit; `false` (nothing reserved)
    /// if it would pass it.
    fn reserve(&self, bytes: usize) -> bool {
        let limit = self.limit.load(Relaxed);
        let mut held = self.held.load(Relaxed);
        loop {
            if held + bytes > limit {
                return false;
            }
            match self.held.compare_exchange_weak(held, held + bytes, Relaxed, Relaxed) {
                Ok(_) => return true,
                Err(now) => held = now,
            }
        }
    }

    fn release(&self, bytes: usize) {
        if bytes != 0 {
            self.held.fetch_sub(bytes, Relaxed);
        }
    }
}

/// Computes the scaled reuse-buffer budget (`W14C-7a`, `LARP_DSTORAGE_COMMIT_SCALE`).
pub(super) fn effective_budget_limit(
    base: usize,
    ram_gib: Option<u64>,
    headroom_gib: Option<u64>,
    scale_on: bool,
) -> usize {
    if !scale_on {
        return base;
    }
    if let Some(h) = headroom_gib {
        if h < 2 {
            return base.min(32 << 20);
        }
        if h < 4 {
            return base.min(64 << 20);
        }
    }
    if matches!(ram_gib, Some(..=16)) {
        return base.min(96 << 20);
    }
    base
}

/// Updates the global reuse-buffer ceiling from host RAM / commit headroom.
pub(super) fn update_budget_for_host(ram_gib: Option<u64>, headroom_gib: Option<u64>, scale_on: bool) {
    let target = effective_budget_limit(BUDGET, ram_gib, headroom_gib, scale_on);
    let prev = ALL.limit.swap(target, Relaxed);
    if prev != target {
        tracing::info!(
            prev_mib = prev >> 20,
            new_mib = target >> 20,
            ram_gib = ?ram_gib,
            headroom_gib = ?headroom_gib,
            "dstorage: scaled worker reuse buffer budget for host RAM/commit headroom (LARP_DSTORAGE_COMMIT_SCALE=0 disables)"
        );
    }
}

/// The budget of every worker's kept buffers.
static ALL: Budget = Budget::new(BUDGET, CAP);

/// A worker's kept buffers. The source's and the bounce buffer's length is
/// what each holds, a request using the front of it; the records hold
/// `records_held` (their capacity: the decoder sets their length). All of
/// it is in its budget.
pub(super) struct Set {
    budget: &'static Budget,
    source: Vec<u8>,
    bounce: Vec<u8>,
    records: Vec<u8>,
    records_held: usize,
}

impl Set {
    fn new(budget: &'static Budget) -> Set {
        Set { budget, source: Vec::new(), bounce: Vec::new(), records: Vec::new(), records_held: 0 }
    }

    fn held(&self) -> usize {
        self.source.len() + self.bounce.len() + self.records_held
    }
}

impl Drop for Set {
    fn drop(&mut self) {
        self.budget.release(self.held());
    }
}

thread_local! {
    /// This worker's set, between its requests.
    static KEPT: Cell<Option<Box<Set>>> = const { Cell::new(None) };
    /// Whether a request on this thread has the set checked out.
    static OUT: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread keeps any bytes now (an idle worker then waits for
/// work until its deadline, [`IDLE`]).
pub(super) fn holding() -> bool {
    KEPT.try_with(|k| {
        let set = k.take();
        let holds = set.as_ref().is_some_and(|s| s.held() > 0);
        k.set(set);
        holds
    })
    .unwrap_or(false)
}

/// Gives this thread's set back.
pub(super) fn hand_back() {
    let _ = KEPT.try_with(|k| drop(k.take()));
}

/// A request's hold on its worker's set: checked out at its start, put
/// back at its end unless the thread is unwinding (then dropped, its bytes
/// given back).
pub(super) struct Kept {
    set: Option<Box<Set>>,
    /// This one checked the set out ([`OUT`]).
    out: bool,
}

impl Kept {
    /// For a request: this worker's set (or a new, empty one) while the
    /// switch is on; none with it off, and a set this thread keeps is
    /// dropped.
    pub(super) fn start() -> Kept {
        Kept::start_in(on(), &ALL)
    }

    pub(super) fn start_in(on: bool, budget: &'static Budget) -> Kept {
        if !on || budget.over_limit() {
            hand_back();
            if !on {
                return Kept { set: None, out: false };
            }
        }
        if OUT.try_with(|o| o.replace(true)).unwrap_or(true) {
            return Kept { set: None, out: false };
        }
        let set = KEPT
            .try_with(Cell::take)
            .ok()
            .flatten()
            .unwrap_or_else(|| Box::new(Set::new(budget)));
        Kept { set: Some(set), out: true }
    }

    /// The source, bounce and records slots for the request.
    pub(super) fn slots(&mut self) -> (Slot<'_>, Slot<'_>, Records<'_>) {
        match self.set.as_deref_mut() {
            Some(Set { budget, source, bounce, records, records_held }) => (
                Slot { kept: Some((source, budget)) },
                Slot { kept: Some((bounce, budget)) },
                Records { kept: Some((records, records_held, budget)) },
            ),
            None => (Slot::fresh(), Slot::fresh(), Records { kept: None }),
        }
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        if !self.out {
            return;
        }
        let _ = OUT.try_with(|o| o.set(false));
        let Some(set) = self.set.take() else {
            return;
        };
        if std::thread::panicking() {
            return;
        }
        // (A thread being torn down drops it instead.)
        let _ = KEPT.try_with(move |k| k.set(Some(set)));
    }
}

/// One kind of buffer for a request: the worker's kept one, or none.
pub(super) struct Slot<'a> {
    kept: Option<(&'a mut Vec<u8>, &'a &'static Budget)>,
}

impl Slot<'_> {
    /// A slot with nothing kept: every buffer fresh.
    pub(super) fn fresh() -> Slot<'static> {
        Slot { kept: None }
    }

    /// Tries to borrow `len` bytes from the worker's kept buffer (growing
    /// geometrically once non-empty, within the cap and budget), returning
    /// `None` if reuse is disabled, `len > cap`, or the budget is full.
    /// Callers with an uninit-capable consumer (e.g. `inflate_owned`) can use
    /// `None` to allocate without pre-zeroing.
    pub(super) fn try_get_kept(&mut self, len: usize) -> Option<&mut [u8]> {
        let (kept, budget) = self.kept.as_mut()?;
        if len <= kept.len() {
            return Some(&mut kept[..len]);
        }
        if len > budget.cap {
            return None;
        }
        let needed = len.next_multiple_of(STEP);
        let grown = if kept.is_empty() {
            needed
        } else {
            needed.max(kept.len().saturating_mul(2)).min(budget.cap)
        };
        let want = if budget.reserve(grown - kept.len()) {
            grown
        } else if grown > needed && budget.reserve(needed - kept.len()) {
            needed
        } else {
            return None;
        };
        // The old one is freed before the new one is made: never both.
        let prev_len = kept.len();
        **kept = Vec::new();
        let mut next = Vec::new();
        if next.try_reserve_exact(want).is_err() {
            budget.release(want);
            return None;
        }
        next.resize(want, 0);
        let _ = prev_len;
        **kept = next;
        Some(&mut kept[..len])
    }

    /// Fallible buffer checkout returning `Err(())` on host OOM instead of aborting.
    pub(super) fn try_get(&mut self, len: usize) -> Result<Buf<'_>, ()> {
        if let Some(bytes) = self.try_get_kept(len) {
            return Ok(Buf::Kept(bytes));
        }
        let mut fresh = Vec::new();
        fresh.try_reserve_exact(len).map_err(|_| ())?;
        fresh.resize(len, 0);
        Ok(Buf::Fresh(fresh))
    }

    /// A buffer of exactly `len` bytes for the request: the front of the
    /// kept one (grown first if it is short, within the cap and the
    /// budget), else a fresh one, as before. A kept one's bytes are older
    /// requests'; its writer fills all of it or the request fails.
    #[cfg(test)]
    pub(super) fn get(&mut self, len: usize) -> Buf<'_> {
        match self.try_get_kept(len) {
            Some(bytes) => Buf::Kept(bytes),
            None => Buf::Fresh(vec![0; len]),
        }
    }
}

/// The BCPack decoder's records for a request: the worker's kept buffer
/// and the bytes it holds, or none.
pub(super) struct Records<'a> {
    kept: Option<(&'a mut Vec<u8>, &'a mut usize, &'a &'static Budget)>,
}

impl Records<'_> {
    /// The kept buffer for a decode whose records take `len` bytes, with
    /// room for them (grown geometrically once non-empty, within the cap and
    /// budget); `None`: the decoder allocates its own, as before. The decoder
    /// empties and zeroes it to `len` itself (`bcpack::unpack_in`).
    pub(super) fn get(&mut self, len: usize) -> Option<&mut Vec<u8>> {
        let (kept, held, budget) = self.kept.as_mut()?;
        if len <= **held {
            return Some(&mut **kept);
        }
        if len > budget.cap {
            return None;
        }
        let needed = len.next_multiple_of(STEP);
        let grown = if **held == 0 {
            needed
        } else {
            needed.max((**held).saturating_mul(2)).min(budget.cap)
        };
        let want = if budget.reserve(grown - **held) {
            grown
        } else if grown > needed && budget.reserve(needed - **held) {
            needed
        } else {
            return None;
        };
        **kept = Vec::new();
        **kept = Vec::with_capacity(want);
        **held = want;
        Some(&mut **kept)
    }
}

/// A request's buffer: the front of a kept one, or its own.
pub(super) enum Buf<'a> {
    Kept(&'a mut [u8]),
    Fresh(Vec<u8>),
}

impl Deref for Buf<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Buf::Kept(bytes) => bytes,
            Buf::Fresh(bytes) => bytes,
        }
    }
}

impl DerefMut for Buf<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Buf::Kept(bytes) => bytes,
            Buf::Fresh(bytes) => bytes,
        }
    }
}

/// A compressed request's source as the decoders read it: the title's
/// memory, a buffer read from the file (kept or fresh), or zlib's output.
pub(super) enum Source<'a> {
    Title(&'a [u8]),
    Read(Buf<'a>),
    Inflated(Buf<'a>, usize),
}

impl Deref for Source<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Source::Title(bytes) => bytes,
            Source::Read(buf) => buf,
            Source::Inflated(buf, len) => &buf[..*len],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(limit: usize, cap: usize) -> &'static Budget {
        Box::leak(Box::new(Budget::new(limit, cap)))
    }

    /// Runs `f` on a thread of its own: each test's kept set is its own.
    fn alone(f: impl FnOnce() + Send + 'static) {
        std::thread::spawn(f).join().unwrap();
    }

    #[test]
    fn reuse_unless_switched_off() {
        assert!(asked(None));
        assert!(asked(Some("1")));
        assert!(!asked(Some("0")));
        assert!(!asked(Some(" off ")));
    }

    #[test]
    fn commit_scale_tightens_reuse_budget_on_16gb_or_low_headroom() {
        assert_eq!(effective_budget_limit(BUDGET, Some(32), Some(16), true), 160 << 20);
        assert_eq!(effective_budget_limit(BUDGET, Some(16), Some(12), true), 96 << 20);
        assert_eq!(effective_budget_limit(BUDGET, Some(32), Some(3), true), 64 << 20);
        assert_eq!(effective_budget_limit(BUDGET, Some(32), Some(1), true), 32 << 20);
        assert_eq!(effective_budget_limit(BUDGET, Some(16), Some(1), false), 160 << 20);
        let b = budget(1 << 20, 1 << 20);
        b.set_limit(512 << 10);
        assert_eq!(b.limit(), 512 << 10);
    }

    /// A buffer grows in steps within the budget, is the same memory for
    /// the next request, and is handed out at the request's length.
    #[test]
    fn a_kept_buffer_is_reused_at_the_requests_length() {
        alone(|| {
            let b = budget(1 << 20, 1 << 20);
            let first = {
                let mut kept = Kept::start_in(true, b);
                let (mut source, ..) = kept.slots();
                let mut buf = source.get(1000);
                assert!(matches!(buf, Buf::Kept(_)));
                assert_eq!(buf.len(), 1000);
                buf[999] = 7;
                buf.as_ptr()
            };
            assert_eq!(b.held(), STEP);
            assert!(holding());
            let mut kept = Kept::start_in(true, b);
            let (mut source, ..) = kept.slots();
            let buf = source.get(500);
            assert_eq!(buf.as_ptr(), first, "the same memory");
            assert_eq!(buf.len(), 500);
            drop(kept);
            hand_back();
            assert_eq!(b.held(), 0, "given back");
            assert!(!holding());
        });
    }

    /// Over the cap, or past the budget: fresh, and the kept one unchanged.
    #[test]
    fn over_the_cap_or_the_budget_is_fresh() {
        alone(|| {
            let b = budget(2 * STEP, STEP);
            let mut kept = Kept::start_in(true, b);
            let (mut source, mut bounce, mut records) = kept.slots();
            assert!(matches!(source.get(STEP + 1), Buf::Fresh(v) if v.len() == STEP + 1));
            assert!(matches!(source.get(STEP), Buf::Kept(_)));
            assert!(matches!(bounce.get(10), Buf::Kept(_)));
            assert_eq!(b.held(), 2 * STEP);
            // The budget is full: the records are the decoder's own.
            assert!(records.get(10).is_none());
            assert_eq!(b.held(), 2 * STEP);
            drop(kept);
            hand_back();
            assert_eq!(b.held(), 0);
        });
    }

    /// The records slot hands out a buffer with room for the decode, which
    /// the decoder fills itself.
    #[test]
    fn records_have_room_for_the_decode() {
        alone(|| {
            let b = budget(1 << 20, 1 << 20);
            let mut kept = Kept::start_in(true, b);
            let (_, _, mut records) = kept.slots();
            let r = records.get(3000).expect("kept");
            assert!(r.capacity() >= 3000);
            assert_eq!(b.held(), STEP);
            drop(kept);
            hand_back();
            assert_eq!(b.held(), 0);
        });
    }

    /// Off: every buffer fresh, and a set the thread kept is given back. A
    /// request inside another gets none.
    #[test]
    fn off_or_nested_is_fresh() {
        alone(|| {
            let b = budget(1 << 20, 1 << 20);
            {
                let mut kept = Kept::start_in(true, b);
                let (mut source, ..) = kept.slots();
                assert!(matches!(source.get(100), Buf::Kept(_)));
                let mut inner = Kept::start_in(true, b);
                let (mut inner_source, ..) = inner.slots();
                assert!(matches!(inner_source.get(100), Buf::Fresh(_)), "nested");
            }
            assert_eq!(b.held(), STEP);
            let mut off = Kept::start_in(false, b);
            assert_eq!(b.held(), 0, "switched off: given back");
            let (mut source, _, mut records) = off.slots();
            assert!(matches!(source.get(100), Buf::Fresh(_)));
            assert!(records.get(100).is_none());
        });
    }

    #[test]
    fn geometric_growth_and_budget_fallback_avoid_step_churn() {
        alone(|| {
            // Budget fits 3*STEP (not 4*STEP): 1*STEP -> 2*STEP doubles, then asking for
            // 2*STEP+1 falls back from 4*STEP to exact 3*STEP instead of failing.
            let b = budget(3 * STEP, 4 * STEP);
            let mut kept = Kept::start_in(true, b);
            let (mut source, ..) = kept.slots();
            assert_eq!(source.try_get_kept(1000).unwrap().len(), 1000);
            assert_eq!(b.held(), STEP);
            let grown_ptr = source.try_get_kept(STEP + 1).unwrap().as_ptr();
            assert_eq!(b.held(), 2 * STEP);
            // Subsequent request within 2*STEP reuses the exact same allocation.
            assert_eq!(source.try_get_kept(2 * STEP).unwrap().as_ptr(), grown_ptr);
            // Next request exceeds 2*STEP; doubling (4*STEP) exceeds budget (3*STEP),
            // so it falls back cleanly to exact 3*STEP.
            assert_eq!(source.try_get_kept(2 * STEP + 1).unwrap().len(), 2 * STEP + 1);
            assert_eq!(b.held(), 3 * STEP);
            // Exceeding budget returns None so callers can use uninit fresh allocation.
            assert!(source.try_get_kept(3 * STEP + 1).is_none());
            drop(kept);
            hand_back();
            assert_eq!(b.held(), 0);
        });
    }
}
