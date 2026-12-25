use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const BATCHES: usize = 0;
pub const DRAWS_BATCHED: usize = 1;
pub const CALLS_SAVED: usize = 2;
pub const SOLO_RUNS: usize = 3;
pub const FALLBACK_SIG: usize = 4;
pub const FALLBACK_TABLE: usize = 5;
pub const SKIP_PRIOR_WRITE: usize = 6;
pub const SKIP_OTHER: usize = 7;
pub const INLINE_BATCHES: usize = 8;
pub const INLINE_DRAWS: usize = 9;
pub const VBV_IBV_BATCHES: usize = 10;
pub const LEN: usize = 11;

static C: [AtomicU64; LEN] = [const { AtomicU64::new(0) }; LEN];
static LAST_FRAME: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn add(i: usize, n: u64) {
    C[i].fetch_add(n, Relaxed);
}

pub fn maybe_report() {
    let f = crate::frame::current();
    let prev = LAST_FRAME.load(Relaxed);
    if f < prev + 250 {
        return;
    }
    if LAST_FRAME.compare_exchange(prev, f, Relaxed, Relaxed).is_err() {
        return;
    }
    let v: [u64; LEN] = std::array::from_fn(|i| C[i].load(Relaxed));
    if v[BATCHES] == 0 && v[SOLO_RUNS] == 0 && v[SKIP_PRIOR_WRITE] == 0 && v[SKIP_OTHER] == 0 {
        return;
    }
    let avg_batch = if v[BATCHES] > 0 {
        (v[DRAWS_BATCHED] as f64) / (v[BATCHES] as f64)
    } else {
        0.0
    };
    tracing::info!(
        "mdei (LARP_MDEI=1) frame={f}: batches={} draws_batched={} (avg={:.1}/batch) calls_saved={} inline_batches={} inline_draws={} vbv_ibv_batches={} solo={} table_roll_breaks={} sig_fallbacks={} skip_prior_write={} skip_other={}",
        v[BATCHES], v[DRAWS_BATCHED], avg_batch, v[CALLS_SAVED], v[INLINE_BATCHES], v[INLINE_DRAWS], v[VBV_IBV_BATCHES], v[SOLO_RUNS], v[FALLBACK_TABLE], v[FALLBACK_SIG], v[SKIP_PRIOR_WRITE], v[SKIP_OTHER]
    );
}
