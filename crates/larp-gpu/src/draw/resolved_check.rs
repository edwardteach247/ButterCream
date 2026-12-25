use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::descriptor::host::drawstat;
use crate::shadow::Shadow;

/// A kept answer (`kept`: copy, address, bytes) against the one found
/// now (`fresh`), for `asker`, kept by `cache` with the count of
/// changes at `stamp`: a memo's (`range` none: any change since empties
/// it), or a staged view's, the count up to which no change told met
/// its `range`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compare(
    asker: &str,
    cache: &str,
    address: u64,
    len: u64,
    stamp: u64,
    range: Option<(u64, u64)>,
    kept: Option<(&Arc<Shadow>, u64, u64)>,
    fresh: Option<(&Arc<Shadow>, u64, u64)>,
) {
    drawstat::add(drawstat::CHECK_COMPARED, 1);
    let same = match (kept, fresh) {
        (Some(k), Some(f)) => Arc::ptr_eq(k.0, f.0) && k.1 == f.1 && k.2 == f.2,
        (None, None) => true,
        _ => false,
    };
    if same {
        return;
    }
    // A change told since the stamp that could account for it: the
    // kept answer may be one a change on another thread replaced
    // meanwhile. None: a change of the answer was not told (the
    // premise of the kept answers).
    let now = crate::descriptor::stage::seq();
    let told = match range {
        Some(range) => crate::descriptor::stage::met_since(stamp, range),
        None => now != stamp,
    };
    drawstat::add(if told { drawstat::CHECK_DIFFERENT_TOLD } else { drawstat::CHECK_DIFFERENT }, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        let copy = |c: Option<(&Arc<Shadow>, u64, u64)>| match c {
            Some((s, a, l)) => {
                let (start, bytes) = s.span();
                format!("copy {} of {start:#x}+{bytes:#x} ({}), read {a:#x}+{l:#x}", s.id(), s.placement())
            }
            None => "none".into(),
        };
        tracing::warn!(
            address = format_args!("{address:#x}"),
            len,
            stamp,
            now,
            told,
            "bind path check: {cache} kept for {asker} another host copy than a find gives now: kept {}, found {} \
             (the first 16 are said)",
            copy(kept),
            copy(fresh),
        );
    }
}
