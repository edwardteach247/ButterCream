//! [`super::decode`], faster, with the same bytes out: [`unpack`].
//!
//! The lanes stage is serial by the format (one schedule interleaves every
//! lane's bytes, and which lane takes the next one depends on every lane's
//! state); it runs a round's lanes at once where the processor allows
//! ([`super::wide`]). The blocks stage is two: resolving each block's
//! references against the blocks before it (serial: a block refers to any
//! of the last 256), then packing the resolved values into BC bits, block
//! by block apart. A stream's blocks are resolved a chunk at a time into
//! one of two buffers; while the next chunk resolves, the last one is
//! packed by a [`Pool`]'s helpers (and by this thread when it has resolved
//! its own: no thread waits while there is packing to do).
//!
//! What a failure leaves is what [`super::decode`] leaves: nothing at all
//! when the lanes fail (they all run before the first block is written),
//! every block before the failing one when a block fails.
//!
//! From ALFRED's `victory-formats` `bcpack/fast.rs`, adapted: BC2 is left
//! out, as larp's decoder leaves it out; bytes after the stream are ignored,
//! as [`super::decode`] ignores them; ALFRED's allocation count
//! (`chunks_len`) is not carried.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::*;

/// Blocks resolved into one buffer before they are handed out for packing.
const CHUNK: usize = 4096;
/// Blocks a thread packs at a time.
const PIECE: usize = 256;

/// Helper threads that pack resolved blocks, shared by every decode that
/// is given the pool: a fixed number, each running `setup` first (the
/// runtime lowers their priority there, below the title's threads).
pub struct Pool {
    shared: Arc<Shared>,
    threads: usize,
}

struct Shared {
    queue: Mutex<Queue>,
    work: Condvar,
    /// Pieces the helpers ran (not the threads that handed them out).
    helped: std::sync::atomic::AtomicU64,
}

struct Queue {
    jobs: VecDeque<Arc<Job>>,
    closing: bool,
}

/// A chunk's packing: `pieces` calls of `work`, taken one at a time by
/// whoever comes (helpers, and the thread that handed it out). Uses an atomic
/// completion counter so workers never contend on a mutex until the final piece.
struct Job {
    work: Box<dyn Fn(usize) + Send + Sync>,
    pieces: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    wait_lock: Mutex<()>,
    finished: Condvar,
    panicked: AtomicBool,
}

impl Job {
    /// Takes and runs one piece; false when none is left to take.
    fn help(&self) -> bool {
        let piece = self.next.fetch_add(1, Ordering::Relaxed);
        if piece >= self.pieces {
            return false;
        }
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(piece))).is_err() {
            self.panicked.store(true, Ordering::Relaxed);
        }
        if self.done.fetch_add(1, Ordering::AcqRel) + 1 == self.pieces {
            let _g = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.finished.notify_all();
        }
        true
    }

    fn taken(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.pieces
    }
}

impl Pool {
    /// A pool of `threads` helpers (0: every decode packs on its own thread).
    pub fn new(threads: usize, name: &str, setup: fn()) -> Pool {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue {
                jobs: VecDeque::new(),
                closing: false,
            }),
            work: Condvar::new(),
            helped: std::sync::atomic::AtomicU64::new(0),
        });
        let threads = (0..threads)
            .filter(|i| {
                let shared = shared.clone();
                std::thread::Builder::new()
                    .name(format!("{name} {i}"))
                    .spawn(move || {
                        setup();
                        helper(&shared);
                    })
                    .is_ok()
            })
            .count();
        Pool { shared, threads }
    }

    /// The helpers that started.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Pieces of work the helpers ran since the pool started (the threads
    /// that handed work out run the rest).
    pub fn helped(&self) -> u64 {
        self.shared.helped.load(Ordering::Relaxed)
    }

    /// Runs `work(0)` to `work(pieces - 1)` on the helpers and this thread,
    /// and returns once all have run. Panics if one did.
    pub fn run(&self, pieces: usize, work: impl Fn(usize) + Send + Sync + 'static) {
        self.submit(pieces, Box::new(work)).finish();
    }

    /// Hands out `pieces` calls of `work`. The returned [`Pending`] helps
    /// and waits for them when finished or dropped.
    fn submit(&self, pieces: usize, work: Box<dyn Fn(usize) + Send + Sync>) -> Pending {
        let job = Arc::new(Job {
            work,
            pieces,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            wait_lock: Mutex::new(()),
            finished: Condvar::new(),
            panicked: AtomicBool::new(false),
        });
        if self.threads > 0 {
            let mut queue = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.jobs.push_back(job.clone());
            drop(queue);
            self.shared.work.notify_all();
        }
        Pending { job, waited: false }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .closing = true;
        self.shared.work.notify_all();
    }
}

fn helper(shared: &Shared) {
    let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        while queue.jobs.front().is_some_and(|j| j.taken()) {
            queue.jobs.pop_front();
        }
        if let Some(job) = queue.jobs.front().cloned() {
            drop(queue);
            while job.help() {
                shared.helped.fetch_add(1, Ordering::Relaxed);
            }
            queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if queue.closing {
            return;
        }
        queue = shared.work.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// A job handed out: finishing (or dropping) it takes what pieces are left
/// on this thread, then waits for those the helpers took.
struct Pending {
    job: Arc<Job>,
    waited: bool,
}

impl Pending {
    fn finish(mut self) {
        self.waited = true;
        assert!(!self.wait(), "BCPack: a block failed to pack");
    }

    /// Waits for the job; an error, not a panic, if a piece panicked, so a
    /// failed pack fails its request instead of unwinding the caller.
    fn finish_packed(mut self) -> Result<(), Error> {
        self.waited = true;
        if self.wait() { Err(Error("a block failed to pack (a helper panicked)")) } else { Ok(()) }
    }

    fn wait(&self) -> bool {
        while self.job.help() {}
        if self.job.done.load(Ordering::Acquire) < self.job.pieces {
            let mut g = self.job.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
            while self.job.done.load(Ordering::Acquire) < self.job.pieces {
                g = self
                    .job
                    .finished
                    .wait(g)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        self.job.panicked.load(Ordering::Relaxed)
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        // Unwinding past a chunk in flight: its buffers must outlive it.
        if !self.waited {
            self.wait();
        }
    }
}

/// A buffer's address, for a job's pieces (which touch disjoint parts).
#[derive(Clone, Copy)]
struct At<T>(*mut T);
// SAFETY: see `blocks`: each piece reads its own values and writes its own
// blocks, and the buffers outlive the job.
unsafe impl<T> Send for At<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for At<T> {}

impl<T> At<T> {
    /// The address `k` elements on (a method: a closure then takes the
    /// whole `At`, not its pointer).
    fn add(self, k: usize) -> *mut T {
        self.0.wrapping_add(k)
    }
}

/// The chunk buffers [`blocks`] fills by turns while helpers pack the other.
const CHUNK_BUFFERS: usize = 2;

/// Whether BC number `bc`'s blocks are handed to helpers to pack: BC6H and
/// BC7. BC1-BC5 blocks pack in a few nanoseconds: handing chunks out costs
/// more than it saves (BC1 181 MB/s alone, 132 with four helpers).
fn helped(bc: u8) -> bool {
    matches!(bc, 6 | 7)
}

/// The pool [`blocks`] hands `count` blocks to: one with threads, for more
/// than half a chunk of blocks; `None`, all on the calling thread, with no
/// chunk buffers.
fn chunk_pool(pool: Option<&Pool>, count: usize) -> Option<&Pool> {
    pool.filter(|p| p.threads() > 0 && count > CHUNK / 2)
}

/// Resolves every block in order and packs them, `block` bytes each, into
/// `dst`: one after another without helpers, else as the module says.
/// Gives the bytes written from the start of `dst`: the blocks packed,
/// counted as they are handed to `pack`, times `block`.
fn blocks<
    V: Copy + Default + Send + Sync + 'static,
    P: Fn(&V, &mut [u8]) + Clone + Send + Sync + 'static,
>(
    records: &[u8],
    stride: usize,
    dst: &mut [u8],
    block: usize,
    mut resolve: impl FnMut(usize, &[u8]) -> Result<V, Error>,
    pack: P,
    pool: Option<&Pool>,
) -> Result<usize, Error> {
    let count = dst.len() / block;
    let mut packed = 0usize;
    let Some(pool) = chunk_pool(pool, count) else {
        for (i, (s, out)) in records
            .chunks_exact(stride)
            .zip(dst.chunks_exact_mut(block))
            .enumerate()
        {
            pack(&resolve(i, s)?, out);
            packed += 1;
        }
        return Ok(packed * block);
    };
    let mut buffers: [Vec<V>; CHUNK_BUFFERS] = std::array::from_fn(|_| vec![V::default(); CHUNK]);
    // From here on `dst` is written through this only.
    let dst = At(dst.as_mut_ptr());
    let mut pending: Option<Pending> = None;
    let mut result = Ok(());
    let mut first = 0;
    for which in (0..2).cycle() {
        if first >= count {
            break;
        }
        let n = CHUNK.min(count - first);
        // The other buffer may be packing; this one is free (its job
        // finished before the other's was handed out).
        let values = &mut buffers[which][..n];
        let mut made = 0usize;
        for (k, v) in values.iter_mut().enumerate() {
            let i = first + k;
            match resolve(i, &records[i * stride..][..stride]) {
                Ok(r) => *v = r,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
            made += 1;
        }
        if let Some(p) = pending.take() {
            if let Err(e) = p.finish_packed() {
                result = Err(e);
                break;
            }
        }
        let values = At(buffers[which].as_mut_ptr());
        // Block `first` on, inside `dst` (`first` < `count`).
        let out = At(dst.add(first * block));
        let pack_piece = pack.clone();
        pending = Some(pool.submit(
            made.div_ceil(PIECE),
            Box::new(move |piece| {
                let from = piece * PIECE;
                let to = (from + PIECE).min(made);
                for k in from..to {
                    // SAFETY: value `k` of this chunk's buffer and its block
                    // in `dst`: no other piece touches them, nothing else
                    // writes the buffer or reads the blocks until the job
                    // has finished (`Pending`), and both outlive it.
                    let (v, out) = unsafe {
                        (
                            &*values.add(k),
                            std::slice::from_raw_parts_mut(out.add(k * block), block),
                        )
                    };
                    pack_piece(v, out);
                }
            }),
        ));
        // Each of the `made` is packed by the job, finished below.
        packed += made;
        first += n;
        if result.is_err() {
            break;
        }
    }
    if let Some(p) = pending.take() {
        if let Err(e) = p.finish_packed() {
            result = result.and(Err(e));
        }
    }
    result.map(|()| packed * block)
}

/// Unpacks as [`decode`] does, into the same bytes (and on a failure, the
/// same of them), faster: see the module. `pool`: helpers for the packing
/// of BC6H and BC7 blocks (`None`: all on this thread). Gives the bytes
/// written, as [`decode`] does.
pub fn unpack(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &Tables,
    pool: Option<&Pool>,
) -> Result<usize, Error> {
    unpack_with(bc, src, dst, tables, pool, true)
}

/// [`unpack`], its records (one per block, [`records_len`] bytes) in
/// `records` when given: a caller's buffer kept between calls. It is extended
/// with zeroes only when shorter than the needed length (never re-zeroed on
/// reuse): all three lane decoders (`wide::lanes`, `avx2::lanes`, and scalar
/// `lanes`) overwrite every byte of `0..len` before returning `Ok`, and `Err`
/// returns before any block is read or `dst` is touched. `None`: as [`unpack`].
pub fn unpack_in(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &Tables,
    pool: Option<&Pool>,
    records: Option<&mut Vec<u8>>,
) -> Result<usize, Error> {
    unpack_into(bc, src, dst, tables, pool, LaneMode::Auto, records)
}

/// [`unpack`]; `wide`: the lanes a round at once where the processor
/// allows (AVX-512 -> AVX2 -> scalar), else always one at a time (the tests take both).
pub(super) fn unpack_with(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &Tables,
    pool: Option<&Pool>,
    wide: bool,
) -> Result<usize, Error> {
    unpack_into(bc, src, dst, tables, pool, if wide { LaneMode::Auto } else { LaneMode::Scalar }, None)
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn unpack_avx2(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &Tables,
    pool: Option<&Pool>,
) -> Result<usize, Error> {
    unpack_into(bc, src, dst, tables, pool, LaneMode::Avx2, None)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneMode {
    Scalar,
    #[cfg(all(test, target_arch = "x86_64"))]
    Avx2,
    Auto,
}

/// [`unpack_with`], its records in `scratch` when given ([`unpack_in`]).
fn unpack_into(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &Tables,
    pool: Option<&Pool>,
    mode: LaneMode,
    scratch: Option<&mut Vec<u8>>,
) -> Result<usize, Error> {
    let (block, widths, per) = layout(bc)?;
    let Some(len) = records_len(bc, dst.len()) else {
        return Err(Error("destination is not a whole number of blocks"));
    };
    let count = dst.len() / block;
    let stride = widths.len() * per;
    let mut own;
    // Grow with zeroes only when shorter than `len` so reused buffers avoid a
    // full per-decode memset (up to ~32 MiB on 4K BC7). Note: `avx2::lanes`
    // performs unmasked `_mm_loadu_si128`/`_mm256_loadu_si256` blend-stores and
    // all lane decoders take `&mut [u8]`, so newly grown memory stays initialized
    // while already-initialized bytes are reused without clearing (every byte in
    // `0..len` is overwritten on `Ok`; adapted from `18-larpcity-neo` `344631a`).
    let records: &mut [u8] = match scratch {
        Some(kept) => {
            if kept.len() < len {
                kept.resize(len, 0);
            }
            &mut kept[..len]
        }
        None => {
            own = vec![0u8; len];
            &mut own
        }
    };
    #[cfg(target_arch = "x86_64")]
    let simd_lanes = match mode {
        LaneMode::Auto => super::wide::lanes(tables, widths, per, count, src, &mut *records)
            .or_else(|| super::avx2::lanes(tables, widths, per, count, src, &mut *records)),
        #[cfg(test)]
        LaneMode::Avx2 => super::avx2::lanes_unchecked(tables, widths, per, count, src, &mut *records),
        LaneMode::Scalar => None,
    };
    #[cfg(not(target_arch = "x86_64"))]
    let simd_lanes: Option<Result<usize, Error>> = {
        let _ = mode;
        None
    };
    // The bytes the lanes took are not needed: bytes after the stream are
    // ignored, as `decode` ignores them.
    match simd_lanes {
        Some(result) => result?,
        None => {
            let mut next = src.iter().copied();
            lanes(tables, widths, per, count, |_| next.next(), &mut *records)?
        }
    };
    let t = tables;
    let pool = pool.filter(|_| helped(bc));
    #[cfg(target_arch = "x86_64")]
    let use_sse = super::simd_pack::on();
    #[cfg(not(target_arch = "x86_64"))]
    let use_sse = false;
    match bc {
        1 => {
            #[cfg(target_arch = "x86_64")]
            if use_sse {
                return blocks(
                    records,
                    stride,
                    dst,
                    block,
                    plain_sse_resolver(t, 1),
                    super::simd_pack::bc1_pack,
                    pool,
                );
            }
            blocks(
                records,
                stride,
                dst,
                block,
                Plains::new(t, &t.bc1, &BC1, bc1_residual).resolver(),
                bc1_pack,
                pool,
            )
        }
        3 => {
            #[cfg(target_arch = "x86_64")]
            if use_sse {
                return blocks(
                    records,
                    stride,
                    dst,
                    block,
                    plain_sse_resolver(t, 3),
                    super::simd_pack::bc3_pack,
                    pool,
                );
            }
            blocks(
                records,
                stride,
                dst,
                block,
                Plains::new(t, &t.bc3, &BC3, bc3_residual).resolver(),
                bc3_pack,
                pool,
            )
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            if use_sse {
                return blocks(
                    records,
                    stride,
                    dst,
                    block,
                    plain_sse_resolver(t, 4),
                    super::simd_pack::bc4_pack,
                    pool,
                );
            }
            blocks(
                records,
                stride,
                dst,
                block,
                Plains::new(t, &t.bc4, &BC4, bc4_residual).resolver(),
                bc4_pack,
                pool,
            )
        }
        5 => {
            #[cfg(target_arch = "x86_64")]
            if use_sse {
                return blocks(
                    records,
                    stride,
                    dst,
                    block,
                    plain_sse_resolver(t, 5),
                    super::simd_pack::bc5_pack,
                    pool,
                );
            }
            blocks(
                records,
                stride,
                dst,
                block,
                Plains::new(t, &t.bc5, &BC5, bc5_residual).resolver(),
                bc5_pack,
                pool,
            )
        }
        6 => {
            #[cfg(target_arch = "x86_64")]
            if use_sse {
                return blocks(
                    records,
                    stride,
                    dst,
                    block,
                    bc6_resolver(&t.bc6, true),
                    super::simd_pack::bc6_pack,
                    pool,
                );
            }
            blocks(
                records,
                stride,
                dst,
                block,
                bc6_resolver(&t.bc6, false),
                bc6_pack,
                pool,
            )
        }
        _ => {
            #[cfg(target_arch = "x86_64")]
            if super::bc7_fast::on() {
                let controls = super::bc7_fast::controls(t);
                return blocks(
                    records,
                    stride,
                    dst,
                    block,
                    super::bc7_fast::resolver(t),
                    move |v: &super::bc7_fast::Resolved, out: &mut [u8]| {
                        super::bc7_fast::pack_block(&controls, v, out);
                    },
                    pool,
                );
            }
            #[cfg(target_arch = "x86_64")]
            if use_sse {
                return blocks(
                    records,
                    stride,
                    dst,
                    block,
                    bc7_resolver(t, true),
                    |v: &Bc7Value, out: &mut [u8]| super::simd_pack::bc7_pack(&v.ep, &v.ix, v.prec, out),
                    pool,
                );
            }
            blocks(
                records,
                stride,
                dst,
                block,
                bc7_resolver(t, false),
                |v: &Bc7Value, out: &mut [u8]| bc7_pack(&v.ep, &v.ix, v.prec, out),
                pool,
            )
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn zz_add(v: u8, bits: u32, r: u8) -> u8 {
    let mask = ((1u16 << bits) - 1) as u8;
    super::zz(v, bits).wrapping_add(r) & mask
}

#[cfg(target_arch = "x86_64")]
const BC1_EP_BITS: [u32; 6] = [5, 6, 5, 5, 6, 5];
#[cfg(target_arch = "x86_64")]
const BC3_EP_SPEC: [(usize, u32); 8] = [
    (14, 5),
    (16, 6),
    (18, 5),
    (15, 5),
    (17, 6),
    (19, 5),
    (4, 8),
    (5, 8),
];

#[cfg(target_arch = "x86_64")]
fn plain_sse_resolver(t: &Tables, bc: u8) -> impl FnMut(usize, &[u8]) -> Result<Plain, Error> + '_ {
    let (dictionary, paired): (&[Plain], bool) = match bc {
        1 => (&t.bc1, BC1.paired),
        3 => (&t.bc3, BC3.paired),
        4 => (&t.bc4, BC4.paired),
        _ => (&t.bc5, BC5.paired),
    };
    let mut history = vec![Plain::default(); HISTORY];
    let zero = Plain::default();
    move |i, s| {
        let (ep_ref, ix_ref) = references(s, paired);
        let r = pick(i, ep_ref, &history, dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?;
        let rx = pick(i, ix_ref, &history, dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?;
        let mut v = Plain::default();
        // SAFETY: `simd_pack::on()` checked SSE4.1+SSSE3 before constructing this resolver,
        // and `s` has at least the format's record stride (12/24/12/24 bytes).
        unsafe {
            match bc {
                1 => {
                    for k in 0..6 {
                        v.ep[k] = zz_add(s[2 + k], BC1_EP_BITS[k], r.ep[k]);
                    }
                    super::simd_pack::quads_add(
                        &t.rank1,
                        s.as_ptr().add(8),
                        rx.ix.as_ptr(),
                        v.ix.as_mut_ptr(),
                    );
                }
                3 => {
                    for (k, &(at, bits)) in BC3_EP_SPEC.iter().enumerate() {
                        v.ep[k] = zz_add(s[at], bits, r.ep[k]);
                    }
                    super::simd_pack::pairs_add(
                        &t.rank3a,
                        s.as_ptr().add(6),
                        rx.ix.as_ptr(),
                        v.ix.as_mut_ptr(),
                    );
                    super::simd_pack::quads_add(
                        &t.rank3c,
                        s.as_ptr().add(20),
                        rx.ix.as_ptr().add(16),
                        v.ix.as_mut_ptr().add(16),
                    );
                }
                4 => {
                    v.ep[0] = zz_add(s[2], 8, r.ep[0]);
                    v.ep[1] = zz_add(s[3], 8, r.ep[1]);
                    super::simd_pack::pairs_add(
                        &t.rank4,
                        s.as_ptr().add(4),
                        rx.ix.as_ptr(),
                        v.ix.as_mut_ptr(),
                    );
                }
                _ => {
                    for k in 0..4 {
                        v.ep[k] = zz_add(s[4 + k], 8, r.ep[k]);
                    }
                    super::simd_pack::pairs_add(
                        &t.rank5,
                        s.as_ptr().add(8),
                        rx.ix.as_ptr(),
                        v.ix.as_mut_ptr(),
                    );
                    super::simd_pack::pairs_add(
                        &t.rank5,
                        s.as_ptr().add(16),
                        rx.ix.as_ptr().add(16),
                        v.ix.as_mut_ptr().add(16),
                    );
                }
            }
        }
        history[i % HISTORY] = v;
        Ok(v)
    }
}

// Resolving: [`super::plain`], [`super::bc6`] and [`super::bc7`] up to
// their packing, block by block.

struct Plains<'a, R> {
    t: &'a Tables,
    dictionary: &'a [Plain],
    paired: bool,
    /// Each element's width as a mask: the sums then vectorise.
    mask: Plain,
    residual: R,
    history: Vec<Plain>,
}

impl<'a, R: Fn(&Tables, &[u8]) -> Plain> Plains<'a, R> {
    fn new(t: &'a Tables, dictionary: &'a [Plain], w: &'static Widths, residual: R) -> Self {
        Plains {
            t,
            dictionary,
            paired: w.paired,
            mask: Plain {
                ep: w.ep.map(|bits| ((1u16 << bits) - 1) as u8),
                ix: w.ix.map(|bits| (1u8 << bits) - 1),
            },
            residual,
            history: vec![Plain::default(); HISTORY],
        }
    }

    fn resolver(mut self) -> impl FnMut(usize, &[u8]) -> Result<Plain, Error> + use<'a, R> {
        move |i, s| self.resolve(i, s)
    }

    fn resolve(&mut self, i: usize, s: &[u8]) -> Result<Plain, Error> {
        let zero = Plain::default();
        let (ep_ref, ix_ref) = references(s, self.paired);
        let ep_ref = pick(i, ep_ref, &self.history, self.dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?
            .ep;
        let ix_ref = pick(i, ix_ref, &self.history, self.dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?
            .ix;
        let mut v = (self.residual)(self.t, s);
        for k in 0..8 {
            v.ep[k] = v.ep[k].wrapping_add(ep_ref[k]) & self.mask.ep[k];
        }
        for k in 0..32 {
            v.ix[k] = v.ix[k].wrapping_add(ix_ref[k]) & self.mask.ix[k];
        }
        self.history[i % HISTORY] = v;
        Ok(v)
    }
}

/// A BC7 block resolved: what [`bc7_pack`] takes.
#[derive(Clone, Copy, Default)]
struct Bc7Value {
    ep: Bc7Ep,
    ix: Bc7Ix,
    prec: [u8; 4],
}

fn bc7_resolver(t: &Tables, use_sse: bool) -> impl FnMut(usize, &[u8]) -> Result<Bc7Value, Error> + '_ {
    let mut history = vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
    let zero = (Bc7Ep::default(), Bc7Ix::default());
    move |i, s| {
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [
                s[20],
                s[21],
                if3(s[10]),
                if3(s[11]),
                if3(s[18]),
                if3(s[19]),
                0,
                0,
            ],
        ];
        let r = &pick(i, ep_ref, &history, &t.bc7, &zero)
            .ok_or(Error("reference past dictionary"))?
            .0;
        let mut ep = Bc7Ep {
            ctrl,
            ..Default::default()
        };
        // Rows the reference lacks build on its first row.
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let columns = if prec[3] > 0 { 8 } else { 6 };
        for c in 0..columns {
            let p = prec[c / 2];
            if p == 0 {
                continue;
            }
            let mask = 0xffffu16 << (16 - p);
            for (row, st) in stored.iter().enumerate().take(subsets) {
                let v = st[c];
                let residual =
                    (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << (16 - p);
                let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                ep.rows[row][c] = base.wrapping_add(residual);
            }
        }
        let bits = BC7_INDEX[mode];
        let rx = &pick(i, ix_ref, &history, &t.bc7, &zero)
            .ok_or(Error("reference past dictionary"))?
            .1;
        let mut ix = Bc7Ix {
            bits,
            ..Default::default()
        };
        for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
            if bits[set] == 0 {
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if use_sse {
                let bytes = [
                    s[offsets[0]],
                    s[offsets[0] + 1],
                    s[offsets[1]],
                    s[offsets[1] + 1],
                    s[offsets[2]],
                    s[offsets[2] + 1],
                    s[offsets[3]],
                    s[offsets[3] + 1],
                ];
                // SAFETY: caller verified `simd_pack::on()` (SSE4.1+SSSE3).
                unsafe {
                    super::simd_pack::index_residuals(
                        bytes.as_ptr(),
                        bits[set],
                        rx.ix[set].as_ptr(),
                        rx.bits[set],
                        ix.ix[set].as_mut_ptr(),
                    );
                }
                continue;
            }
            let _ = use_sse;
            for (k, o) in offsets.into_iter().enumerate() {
                for (b, &byte) in s[o..o + 2].iter().enumerate() {
                    let pair = nibbles(byte, k < 3);
                    for (h, &v) in pair.iter().enumerate() {
                        let p = 4 * k + 2 * b + h;
                        ix.ix[set][p] = add_index(v, bits[set], rx.ix[set][p], rx.bits[set]);
                    }
                }
            }
        }
        history[i % HISTORY] = (ep, ix);
        Ok(Bc7Value { ep, ix, prec })
    }
}

/// A BC6H block resolved: its endpoints, indices and mode, and partition.
#[derive(Clone, Copy, Default)]
pub(super) struct Bc6Value {
    pub(super) ep: Bc6Ep,
    pub(super) ix: Bc6Ix,
    pub(super) part: u8,
}

fn bc6_resolver(
    dictionary: &[(Bc6Ep, Bc6Ix)],
    use_sse: bool,
) -> impl FnMut(usize, &[u8]) -> Result<Bc6Value, Error> + '_ {
    let mut history = vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
    let zero = (
        Bc6Ep::default(),
        Bc6Ix {
            mode: 11,
            ..Default::default()
        },
    );
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let wide = |a: u8, b: u8| {
        let mut x = u32::from(a) | u32::from(b) << 16;
        x = (x | x << 4) & 0x0f0f_0f0f;
        x = (x | x << 2) & 0x3333_3333;
        x = (x | x << 1) & 0x5555_5555;
        (x | x >> 15) as u16
    };
    move |i, s| {
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
        } else {
            (e0, e1)
        };
        let r = &pick(i, ep_ref, &history, dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?
            .0;
        let mut ep = Bc6Ep::default();
        // Endpoint 0 at the base precision, the others per channel; the
        // reference is cut by the mask after the sum.
        let mask = |sh: u32| 0xffffu16 << sh;
        for ((e, &r), res) in ep.e[0].iter_mut().zip(&r.e[0]).zip(e0) {
            *e = r.wrapping_add(res << shift[0]) & mask(shift[0]);
        }
        for (k, res) in [e1, e2, e3]
            .iter()
            .enumerate()
            .take(if two { 3 } else { 1 })
        {
            for c in 0..3 {
                ep.e[k + 1][c] =
                    r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let rx = &pick(i, ix_ref, &history, dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?
            .1;
        let bits = bc6_index_bits(mode);
        let mut ix = Bc6Ix {
            mode,
            ..Default::default()
        };
        #[cfg(target_arch = "x86_64")]
        if use_sse {
            // SAFETY: caller verified `simd_pack::on()` (SSE4.1+SSSE3).
            unsafe {
                super::simd_pack::index_residuals(
                    s[22..30].as_ptr(),
                    bits,
                    rx.ix.as_ptr(),
                    bc6_index_bits(rx.mode),
                    ix.ix.as_mut_ptr(),
                );
            }
        } else {
            for k in 0..8 {
                for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                    let p = 2 * k + h;
                    ix.ix[p] = add_index(v, bits, rx.ix[p], bc6_index_bits(rx.mode));
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = use_sse;
            for k in 0..8 {
                for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                    let p = 2 * k + h;
                    ix.ix[p] = add_index(v, bits, rx.ix[p], bc6_index_bits(rx.mode));
                }
            }
        }
        history[i % HISTORY] = (ep, ix);
        Ok(Bc6Value {
            ep,
            ix,
            part: s[31] & 31,
        })
    }
}

/// [`super::bc6`]'s packing of a resolved block.
fn bc6_pack(v: &Bc6Value, block: &mut [u8]) {
    let (ep, ix, mode) = (&v.ep, &v.ix, v.ix.mode);
    let two = mode < 11;
    let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
    let bits = bc6_index_bits(mode);
    // Fields: the working value has its top bit flipped.
    let field = |k: usize, c: usize| {
        let sh = if k == 0 { shift[0] } else { shift[1 + c] };
        u64::from((ep.e[k][c] ^ 0x8000) >> sh)
    };
    let mut w = Bits::default();
    let (code, n) = BC6_CODE[usize::from(mode)];
    w.put(code, n);
    let part = v.part;
    for run in BC6_LAYOUT[usize::from(mode)] {
        if run.ch == 3 {
            w.put(part.into(), 5);
        } else {
            w.put(
                field(run.ep.into(), run.ch.into()) >> run.first,
                run.len.into(),
            );
        }
    }
    let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
    for (p, &v) in ix.ix.iter().enumerate() {
        let short = p == 0 || p == usize::from(anchor);
        let v = (v as u16).wrapping_add(1 << (bits - 1));
        w.put(v.into(), u32::from(bits) - u32::from(short));
    }
    block.copy_from_slice(&w.v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A piece that panics on a helper (or on the thread that waits) makes
    /// the job's wait an error, so the request fails instead of the caller
    /// unwinding (and a storage request never being answered).
    #[test]
    fn a_panicking_piece_is_an_error_not_a_panic() {
        let pool = Pool::new(2, "bcpack test", || {});
        let pending = pool.submit(
            8,
            Box::new(|piece| {
                if piece == 5 {
                    panic!("a pack that goes wrong");
                }
            }),
        );
        assert!(pending.finish_packed().is_err());
        let fine = pool.submit(8, Box::new(|_| {}));
        assert!(fine.finish_packed().is_ok(), "the pool still works");
    }

    #[test]
    fn unpack_in_reuses_kept_buffer_without_rezeroing_and_matches_unpack() {
        let t = synth::uniform_tables();
        let (src, _) = synth::stream(&t, 1, 16, 0x1181);
        let len = records_len(1, 16 * 8).unwrap();
        let mut kept = vec![0x5Au8; len + 32];
        let mut dst = vec![0u8; 16 * 8];
        // A failing decode on empty input returns before reading records and does not zero the buffer.
        assert!(unpack_in(1, &[], &mut dst, &t, None, Some(&mut kept)).is_err());
        assert!(kept[len..].iter().all(|&b| b == 0x5A));
        assert_eq!(kept[0], 0x5A);

        let mut want = vec![0u8; 16 * 8];
        let expected = unpack(1, &src, &mut want, &t, None).unwrap();
        for mode in [
            LaneMode::Scalar,
            #[cfg(target_arch = "x86_64")]
            LaneMode::Avx2,
            LaneMode::Auto,
        ] {
            kept.fill(0xA5);
            dst.fill(0);
            let got = unpack_into(1, &src, &mut dst, &t, None, mode, Some(&mut kept)).unwrap();
            assert_eq!(got, expected);
            assert_eq!(dst, want);
            assert!(kept[len..].iter().all(|&b| b == 0xA5));
        }
    }
}
