//! Empirical `Act::Poison` discard-zero classifier, opt-in class whitelist,
//! interval/exit telemetry, and non-overlapping `(heap/resource, start, end)`
//! clear-batch grouping (W10B-3).
//!
//! Adapted from `PengVIn` (`rad:z2K8fticzSEZb5PF9YDFk2GHY3V3b`,
//! `crates/pengvin-gpu/src/d3d12x/discard_zero.rs` and `discard_classes.txt`,
//! GPL-3.0-or-later; verified outside `L1-pengvin/THIRD-PARTY.md`'s `Hufflez`
//! carve-out `57ef5d039`).
//!
//! GNU GPL v3 §7(b) attribution notices (GPL-3.0-or-later):
//! - Includes Atlas Package (Atlas, Mid-Layer, Loom) — GPL-3.0-or-later
//! - Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! - Delusion Native Trial (9.6)
//!
//! # Default Behavior
//! `LARP_DISCARD_WHITELIST` and `LARP_DAG_OVERWRITE_ELIDE` default **on**
//! (`=0` burn-in kill-switches); `LARP_DISCARD_POISON` and
//! `LARP_DISCARD_CLASSIFY` default **off**:
//! - `LARP_DISCARD_POISON` (default `none`): `1`/`on`/`true`/`yes`/`all`,
//!   `skipped` (PengVIn `need=0` rows), `need` (PengVIn `need=1` rows), or
//!   comma-separated row IDs/ranges (e.g. `13`, `3,7,20-40`). Auto-enables
//!   class telemetry logging.
//! - `LARP_DISCARD_CLASSIFY` (default `0`): `1`/`on`/`true`/`yes` logs per-class
//!   discard summaries and full `(format, extent/divisor, depth, mips, layers,
//!   layout_after)` tables periodically and on process exit.
//! - `LARP_DISCARD_WHITELIST` (default `1`, `=0` burn-in kill-switch): skips
//!   zeroing for PengVIn's `need=0` rows whose clear color is zero (`row 209`
//!   `R16_FLOAT` `32x16x64` 3D `UAV` and absolute `0..=166` rows resolve even
//!   when `render == (0, 0)` / native); row 13 (`DXGI_FORMAT_R11G11B10_FLOAT`
//!   half-res reflection radiance), unknown classes, relative rows with unknown
//!   sizes, and non-zero clear colors remain zeroed.
//! - `LARP_DAG_OVERWRITE_ELIDE` (default `1`, `=0` burn-in kill-switch,
//!   `V5-D3`): enables DAG pass-liveness full-RT overwrite clear elision for
//!   classes proven to be completely overwritten before any read with zero
//!   partial/alias failures (single-sample, zero clear color only; never
//!   overrides `LARP_DISCARD_POISON`).

use std::cell::RefCell;
use std::fmt;
use std::ops::{Range, RangeInclusive};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
use windows::core::Interface;

use crate::host::FastMap;
use crate::resource::HostTexture;

/// Backing span `(space, start, end)` for parallel clear batching and
/// RenderGraph alias-safe `SYNC_SPLIT` hoisting, or `None` when unknown
/// (conservatively treated as overlapping every other span).
pub(crate) type Span = Option<(u64, u64, u64)>;

/// Namespace bit separating dedicated committed `ID3D12Resource` pointers from
/// shared `poolheap` `ID3D12Heap` pointers (user-mode Win64 pointers leave bit 63 clear).
pub(crate) const COMMITTED_SPACE_BIT: u64 = 1u64 << 63;

/// Span for a dedicated committed texture (never aliased with another resource):
/// distinct resources are always disjoint; contiguous single-slice or full-mip
/// subresource ranges on the same resource get exact `[first, end)` subresource
/// indices, while non-contiguous multi-slice partial mip ranges conservatively
/// span `[0, total_subresources)`.
pub(crate) fn committed_span(res_raw: u64, total_mips: u32, total_slices: u32, sub: [u32; 6]) -> Span {
    if res_raw == 0 {
        return None;
    }
    let total_mips = total_mips.max(1);
    let total_slices = total_slices.max(1);
    let (mips, first_slice, slice_count) = super::clear_subresource_bounds(sub, total_mips, total_slices);
    let space = res_raw | COMMITTED_SPACE_BIT;
    if slice_count == 1 || (mips.start == 0 && mips.end == total_mips) {
        let start = u64::from(first_slice) * u64::from(total_mips) + u64::from(mips.start);
        let count = u64::from(mips.end.saturating_sub(mips.start)) * u64::from(slice_count);
        Some((space, start, start.saturating_add(count)))
    } else {
        Some((space, 0, u64::from(total_mips) * u64::from(total_slices)))
    }
}

/// Exact byte-range span for a `poolheap`-placed texture `(heap_raw, start, end)`.
/// Disjoint sub-allocations inside the same 128 MiB alias slab do not `meet`,
/// while overlapping or touching-misordered ranges collide accurately.
#[inline]
pub(crate) fn pooled_exact_span(heap_raw: usize, start: u64, end: u64) -> Span {
    (heap_raw != 0 && start < end).then_some(((heap_raw as u64) & !COMMITTED_SPACE_BIT, start, end))
}

/// Conservative slab-wide span for a `poolheap`-placed texture whose exact
/// `(offset, size)` placement span is unavailable: distinct `ID3D12Heap`s remain
/// disjoint while two resources on the same heap conservatively overlap `[0, u64::MAX)`.
pub(crate) fn pooled_span(heap_raw: Option<usize>) -> Span {
    heap_raw.filter(|&h| h != 0).map(|h| ((h as u64) & !COMMITTED_SPACE_BIT, 0, u64::MAX))
}

/// Computes the backing `(heap/resource, start, end)` span of `host_tex` for
/// subresource range `sub`, preferring exact zero-COM `poolheap::span_of`
/// placement ranges over slab-wide `heap_of` fallback.
pub(crate) fn resource_span(host_tex: &HostTexture, sub: [u32; 6]) -> Span {
    if !host_tex.aliased() {
        let (_, _, _, _, mips, slices) = host_tex.desc_meta();
        committed_span(host_tex.texture.as_raw() as u64, mips, slices, sub)
    } else if let Some((heap_raw, start, end)) = crate::poolheap::span_of(&host_tex.texture) {
        pooled_exact_span(heap_raw, start, end)
    } else {
        pooled_span(crate::poolheap::heap_of(&host_tex.texture))
    }
}

/// Zero-COM-call resource-level backing span for RenderGraph dependency checks:
/// committed resources get their own disjoint namespace, pooled resources get
/// their exact `poolheap::span_of` byte span, and untracked aliased resources
/// fail closed (`None`) without issuing `GetPrivateData`.
#[inline]
pub(crate) fn fast_resource_backing_span(host_tex: &HostTexture) -> Span {
    let raw = host_tex.texture.as_raw() as u64;
    if raw == 0 {
        return None;
    }
    if !host_tex.aliased() {
        Some((raw | COMMITTED_SPACE_BIT, 0, u64::MAX))
    } else if let Some((heap_raw, start, end)) = crate::poolheap::span_of(&host_tex.texture) {
        pooled_exact_span(heap_raw, start, end)
    } else {
        None
    }
}

/// Zero-COM-call lookup of an already-tracked `poolheap` placement span from a
/// live raw `ID3D12Resource` pointer (`None` if untracked or null, failing closed).
#[inline]
pub(crate) fn pooled_span_from_raw(res_raw: *mut core::ffi::c_void) -> Span {
    if (res_raw as usize) < 0x10000 {
        return None;
    }
    // SAFETY: `poolheap::span_of` only reads `Interface::as_raw()` without
    // dereferencing any COM vtable slot, and `from_raw_borrowed` never touches refcounts.
    let borrowed = unsafe { windows::Win32::Graphics::Direct3D12::ID3D12Resource::from_raw_borrowed(&res_raw) }?;
    let (heap_raw, start, end) = crate::poolheap::span_of(borrowed)?;
    pooled_exact_span(heap_raw, start, end)
}

/// Whether two spans may share backing bytes: unknown spans (`None`) always may;
/// known spans meet iff they share `space` and their half-open ranges overlap.
#[inline]
pub(crate) fn meet(a: Span, b: Span) -> bool {
    match (a, b) {
        (Some((sa, a0, a1)), Some((sb, b0, b1))) => sa == sb && a0 < b1 && b0 < a1,
        _ => true,
    }
}

/// Splits `0..n` into order-preserving contiguous runs whose members do not
/// `meet` each other: a member opens a new run when it meets any earlier member
/// of the current run. Reuses `out`'s allocation.
pub(crate) fn runs_apart_into(n: usize, meets: impl Fn(usize, usize) -> bool, out: &mut Vec<Range<usize>>) {
    out.clear();
    let mut start = 0;
    for k in 1..=n {
        if k == n || (start..k).any(|j| meets(j, k)) {
            out.push(start..k);
            start = k;
        }
    }
}

#[cfg(test)]
pub(crate) fn runs_apart(n: usize, meets: impl Fn(usize, usize) -> bool) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    runs_apart_into(n, meets, &mut out);
    out
}

/// What identifies "the same texture" across frames and runs (never its address).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Class {
    pub(crate) format: u32,
    pub(crate) extent: (u32, u32, u32),
    pub(crate) mips: u32,
    pub(crate) layers: u32,
    pub(crate) layout_after: u32,
}

/// The divisors a side of a table row may be of the render or output size; anything else is absolute.
const DIVISORS: [u32; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Round {
    /// Exact division at the tallied size: both floor and ceil match elsewhere.
    Either,
    Floor,
    Ceil,
}

/// One side (width or height) of a class-table row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    Render(u32, Round),
    Output(u32, Round),
    Absolute(u32),
}

impl Side {
    fn parse(text: &str) -> Option<Self> {
        let (round, inner) = if let Some(rest) = text.strip_prefix("floor(") {
            (Round::Floor, rest.strip_suffix(')')?)
        } else if let Some(rest) = text.strip_prefix("ceil(") {
            (Round::Ceil, rest.strip_suffix(')')?)
        } else {
            (Round::Either, text)
        };
        let (base, k) = inner.split_once('/').map_or((inner, Some(1)), |(b, k)| (b, k.parse().ok()));
        let k: u32 = k.filter(|k| DIVISORS.contains(k))?;
        match base {
            "r" => Some(Self::Render(k, round)),
            "o" => Some(Self::Output(k, round)),
            n if round == Round::Either && k == 1 => n.parse().ok().map(Self::Absolute),
            _ => None,
        }
    }

    /// The one or two lengths this side represents at render side `r` and output side `o` (0 = unknown).
    fn at(self, r: u32, o: u32) -> [Option<u32>; 2] {
        let of = |base: u32, k: u32, round: Round| {
            if base == 0 {
                return [None, None];
            }
            let (floor, ceil) = (base / k, base.div_ceil(k));
            match round {
                Round::Either if floor != ceil => [Some(floor), Some(ceil)],
                Round::Either | Round::Floor => [Some(floor), None],
                Round::Ceil => [Some(ceil), None],
            }
        };
        match self {
            Self::Render(k, round) => of(r, k, round),
            Self::Output(k, round) => of(o, k, round),
            Self::Absolute(n) => [Some(n), None],
        }
    }

    /// Expresses `length` as a share of `base` when it matches a divisor in [`DIVISORS`].
    fn share(length: u32, base: u32, render: bool) -> Option<Self> {
        if base == 0 {
            return None;
        }
        DIVISORS.iter().find_map(|&k| {
            let (floor, ceil) = (base / k, base.div_ceil(k));
            let round = if floor == ceil && length == floor {
                Round::Either
            } else if length == floor {
                Round::Floor
            } else if length == ceil {
                Round::Ceil
            } else {
                return None;
            };
            Some(if render { Self::Render(k, round) } else { Self::Output(k, round) })
        })
    }
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (base, k, round) = match *self {
            Self::Absolute(n) => return write!(f, "{n}"),
            Self::Render(k, round) => ("r", k, round),
            Self::Output(k, round) => ("o", k, round),
        };
        let inner = if k == 1 { base.to_owned() } else { format!("{base}/{k}") };
        match round {
            Round::Either => f.write_str(&inner),
            Round::Floor => write!(f, "floor({inner})"),
            Round::Ceil => write!(f, "ceil({inner})"),
        }
    }
}

/// Applies the table's rule for an extent at `(render, output)`: both sides
/// shares of render, else both of output, else both absolute.
fn describe((width, height): (u32, u32), render: (u32, u32), output: (u32, u32)) -> (Side, Side) {
    for (base, is_render) in [(render, true), (output, false)] {
        if let (Some(w), Some(h)) = (Side::share(width, base.0, is_render), Side::share(height, base.1, is_render)) {
            return (w, h);
        }
    }
    (Side::Absolute(width), Side::Absolute(height))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Row {
    id: u32,
    need: bool,
    format: u32,
    width: Side,
    height: Side,
    depth: u32,
    mips: u32,
    layers: u32,
    layout_after: u32,
}

/// Parses `id need dxgi width height depth mips layers layout_after ...` rows;
/// `#` comment lines and blank/malformed lines are skipped.
fn rows_from(text: &str) -> Vec<Row> {
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            Some(Row {
                id: f.first()?.parse().ok()?,
                need: *f.get(1)? != "0",
                format: f.get(2)?.parse().ok()?,
                width: Side::parse(f.get(3)?)?,
                height: Side::parse(f.get(4)?)?,
                depth: f.get(5)?.parse().ok()?,
                mips: f.get(6)?.parse().ok()?,
                layers: f.get(7)?.parse().ok()?,
                layout_after: u32::from_str_radix(f.get(8)?.trim_start_matches("0x"), 16).ok()?,
            })
        })
        .collect()
}

const PERFORMANCE: ((u32, u32), (u32, u32)) = ((1920, 1080), (3840, 2160));
const PERFORMANCE_ROWS: RangeInclusive<u32> = 167..=245;
/// Fixed-size `PERFORMANCE_ROWS` verified safe/required at all render sizes
/// (`row 209`: `R16_FLOAT` `32x16x64` 3D `UAV` — zeroing it caused pure `#000000`
/// explosion smoke spheres on RDNA2 `17:30` `1706x960` native, cured by skipping).
const VERIFIED_ALL_SIZES_ROWS: &[u32] = &[209];

#[inline]
fn is_absolute_row(row: &Row) -> bool {
    matches!((row.width, row.height), (Side::Absolute(_), Side::Absolute(_)))
}

fn built_in() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| rows_from(include_str!("discard_classes.txt")))
}

type Resolved = FastMap<Class, (u32, bool)>;

/// Resolves `rows` at `(render, output)`. Any `need = true` row wins over a
/// `need = false` row colliding on the same `Class`, regardless of row order.
/// When any size side is `0` (e.g. `upscaler=off` native), only absolute-extent
/// rows (no `r`/`o` factor) resolve so relative classes remain conservatively zeroed.
fn resolve(rows: &[Row], render: (u32, u32), output: (u32, u32)) -> Resolved {
    let mut out: Resolved = FastMap::default();
    let sizes_known = render.0 > 0 && render.1 > 0 && output.0 > 0 && output.1 > 0;
    out.reserve(rows.len());
    for row in rows {
        if !sizes_known && !is_absolute_row(row) {
            continue;
        }
        if PERFORMANCE_ROWS.contains(&row.id)
            && !row.need
            && !VERIFIED_ALL_SIZES_ROWS.contains(&row.id)
            && (render, output) != PERFORMANCE
        {
            continue;
        }
        for w in row.width.at(render.0, output.0).into_iter().flatten() {
            for h in row.height.at(render.1, output.1).into_iter().flatten() {
                let class = Class {
                    format: row.format,
                    extent: (w, h, row.depth),
                    mips: row.mips,
                    layers: row.layers,
                    layout_after: row.layout_after,
                };
                let held = out.entry(class).or_insert((row.id, row.need));
                if row.need && !held.1 {
                    *held = (row.id, true);
                }
            }
        }
    }
    out
}

/// Action taken for one aliased/discarded texture clear or zero-copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum Act {
    Zero,
    /// Cleared with [`POISON`] so any texel read before the title writes it shows visibly.
    Poison,
    /// Skipped (only possible when `LARP_DISCARD_WHITELIST=1` and row has `need = 0`,
    /// or when opt-in `LARP_DAG_OVERWRITE_ELIDE=1` has a monotonic DAG full-RT overwrite proof).
    Skip,
}

/// Loud, finite poison value (clamps to `1.0` in UNORM, raw float bits `0x4580_0000` in copy-fill).
pub(crate) const POISON: f32 = 4096.0;

/// Selector parsed from `LARP_DISCARD_POISON`.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(crate) enum DiscardPoison {
    #[default]
    None,
    /// Classes marked `need = 1` in `discard_classes.txt`.
    Need,
    /// Classes marked `need = 0` in `discard_classes.txt` (what the whitelist would skip).
    Skipped,
    /// Every aliased/discarded texture clear/copy.
    All,
    /// Specific inclusive row ID ranges from `discard_classes.txt` (e.g. `3,7,20-40`).
    Ids(Vec<(u32, u32)>),
}

impl DiscardPoison {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "0" | "off" | "false" | "no" | "none" => Some(Self::None),
            "1" | "on" | "true" | "yes" | "all" => Some(Self::All),
            "need" => Some(Self::Need),
            "skipped" => Some(Self::Skipped),
            _ => {
                let mut ranges = Vec::new();
                for part in s.split(',') {
                    let tok = part.trim();
                    if tok.is_empty() {
                        return None;
                    }
                    let (lo, hi) = if let Some((a, b)) = tok.split_once('-') {
                        let lo: u32 = a.trim().parse().ok()?;
                        let hi: u32 = b.trim().parse().ok()?;
                        if lo > hi {
                            return None;
                        }
                        (lo, hi)
                    } else {
                        let id: u32 = tok.parse().ok()?;
                        (id, id)
                    };
                    ranges.push((lo, hi));
                }
                (!ranges.is_empty()).then_some(Self::Ids(ranges))
            }
        }
    }
}

/// Decides the discard action for a texture matching table row `at` (`None` = unlisted).
/// With `whitelist = false, poison = None`, always returns [`Act::Zero`].
#[inline(always)]
pub(crate) fn decide(whitelist: bool, at: Option<(u32, bool)>, poison: &DiscardPoison, non_zero_clear: bool) -> Act {
    let listed_skip = at.is_some_and(|(_, need)| !need);
    let skipped = whitelist && listed_skip && !non_zero_clear;
    let poisoned = match poison {
        DiscardPoison::None => false,
        DiscardPoison::All => true,
        DiscardPoison::Need => at.is_some_and(|(_, need)| need),
        DiscardPoison::Skipped => listed_skip,
        DiscardPoison::Ids(ranges) => at.is_some_and(|(id, _)| ranges.iter().any(|&(lo, hi)| lo <= id && id <= hi)),
    };
    if poisoned {
        Act::Poison
    } else if skipped {
        Act::Skip
    } else {
        Act::Zero
    }
}

/// True for dual-plane DXGI depth+stencil formats (including typeless parents)
/// where a single-plane discard/overwrite leaves the sibling plane undefined
/// under Ampere HiZ/stencil compression.
#[inline(always)]
pub(crate) const fn is_depth_stencil_with_stencil(dxgi_fmt: u32) -> bool {
    matches!(dxgi_fmt, 19 | 20 | 44 | 45)
}

/// True iff subresource selector `sub` (`[first_mip, num_mips, first_slice, num_slices,
/// first_plane, num_planes]`) covers every plane of `dxgi_fmt`.
#[inline(always)]
pub(crate) const fn sub_covers_all_planes(dxgi_fmt: u32, sub: [u32; 6]) -> bool {
    if !is_depth_stencil_with_stencil(dxgi_fmt) {
        return true;
    }
    if sub[1] == 0 && sub[0] == u32::MAX {
        return true;
    }
    sub[4] == 0 && sub[5] >= 2
}

/// Decides the discard action for a texture matching table row `at` (`None` = unlisted),
/// combining `LARP_DISCARD_POISON`, `LARP_DISCARD_WHITELIST` (default ON), and
/// `LARP_DAG_OVERWRITE_ELIDE` (`V5-D3`, default ON).
///
/// Precedence (fail-closed):
/// 1. `Poison` always wins when matched.
/// 2. `Whitelist` skips PengVIn `need = 0` rows with zero clear color (`LARP_DISCARD_WHITELIST=0` disables).
/// 3. DAG full-RT overwrite elision (`dag_elide && dag_proven`) skips ONLY
///    single-sample (`samples <= 1`), zero-clear-color (`!non_zero_clear`),
///    full-plane (`full_plane_coverage`) acquisitions.
/// 4. Otherwise returns [`Act::Zero`], keeping DCC/HiZ fast-clear intact.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decide_with_dag_guarded(
    whitelist: bool,
    dag_elide: bool,
    dag_proven: bool,
    at: Option<(u32, bool)>,
    poison: &DiscardPoison,
    non_zero_clear: bool,
    samples: u32,
    full_plane_coverage: bool,
) -> Act {
    let base = decide(whitelist, at, poison, non_zero_clear);
    // Never elide a PengVIn `need = 1` row (e.g. row 13 R11G11B10_FLOAT half-res
    // reflection radiance) empirically proven to be read before full overwrite.
    let pengvin_needs_zero = matches!(at, Some((_, true)));
    if base == Act::Zero
        && !pengvin_needs_zero
        && dag_elide
        && dag_proven
        && !non_zero_clear
        && samples <= 1
        && full_plane_coverage
    {
        Act::Skip
    } else {
        base
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
pub(crate) fn decide_with_dag(
    whitelist: bool,
    dag_elide: bool,
    dag_proven: bool,
    at: Option<(u32, bool)>,
    poison: &DiscardPoison,
    non_zero_clear: bool,
    samples: u32,
) -> Act {
    decide_with_dag_guarded(whitelist, dag_elide, dag_proven, at, poison, non_zero_clear, samples, true)
}

/// Number of consecutive verified full-RT overwrite DAG proofs with zero failures
/// required before a [`Class`] becomes eligible for opt-in `LARP_DAG_OVERWRITE_ELIDE=1`.
pub(crate) const DAG_PROOF_CONFIRM_COUNT: u32 = 3;

const MAX_DAG_CLASSES: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DagClassState {
    Unproven(u32),
    Proven,
    Tainted,
}

/// Monotonic fail-closed per-[`Class`] full-RT overwrite liveness proof cache (`V5-D3`).
///
/// A class transitions `Unproven(1..N) -> Proven` only after
/// [`DAG_PROOF_CONFIRM_COUNT`] verified full-overwrite DAG proofs with zero failures.
/// Any single partial write, intervening read, overlapping alias conflict, MSAA/non-zero
/// clear, or escaping acquisition permanently transitions the class to `Tainted` so
/// it is never elided for the remainder of the session.
#[derive(Default)]
pub(crate) struct DagOverwriteLedger {
    classes: FastMap<Class, DagClassState>,
    proven_count: usize,
    tainted_count: usize,
}

impl DagOverwriteLedger {
    /// Records one DAG pass-liveness verdict for `class`. Returns `true` iff
    /// `class` is currently `Proven`.
    pub(crate) fn note(&mut self, class: Class, proven_full_overwrite: bool) -> bool {
        if !proven_full_overwrite {
            if let Some(prev) = self.classes.get_mut(&class) {
                if *prev == DagClassState::Tainted {
                    return false;
                }
                if *prev == DagClassState::Proven {
                    self.proven_count = self.proven_count.saturating_sub(1);
                }
                *prev = DagClassState::Tainted;
                self.tainted_count += 1;
            } else if self.classes.len() < MAX_DAG_CLASSES {
                self.classes.insert(class, DagClassState::Tainted);
                self.tainted_count += 1;
            }
            return false;
        }
        match self.classes.get_mut(&class) {
            Some(DagClassState::Tainted) => false,
            Some(DagClassState::Proven) => true,
            Some(DagClassState::Unproven(n)) => {
                *n = n.saturating_add(1);
                if *n >= DAG_PROOF_CONFIRM_COUNT {
                    *self.classes.get_mut(&class).unwrap() = DagClassState::Proven;
                    self.proven_count += 1;
                    true
                } else {
                    false
                }
            }
            None => {
                if self.classes.len() >= MAX_DAG_CLASSES {
                    return false;
                }
                if DAG_PROOF_CONFIRM_COUNT <= 1 {
                    self.classes.insert(class, DagClassState::Proven);
                    self.proven_count += 1;
                    true
                } else {
                    self.classes.insert(class, DagClassState::Unproven(1));
                    false
                }
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_proven(&self, class: &Class) -> bool {
        matches!(self.classes.get(class), Some(DagClassState::Proven))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn has_proven(&self) -> bool {
        self.proven_count > 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn tainted_count(&self) -> usize {
        self.tainted_count
    }
}

#[derive(Default)]
struct DagLedgerShared {
    ledger: DagOverwriteLedger,
    snapshot: Option<Arc<FastMap<Class, DagClassState>>>,
}

static DAG_LEDGER_GEN: AtomicU64 = AtomicU64::new(0);
static DAG_LEDGER_PROVEN: AtomicU64 = AtomicU64::new(0);
static DAG_LEDGER_TAINTED: AtomicU64 = AtomicU64::new(0);
static DAG_LEDGER: Mutex<Option<DagLedgerShared>> = Mutex::new(None);

thread_local! {
    static CACHE: RefCell<GlobalTlsCache> = const { RefCell::new(GlobalTlsCache(TlsCache::new())) };
}

/// Feeds a DAG pass-liveness full-RT overwrite proof verdict into the process-wide
/// monotonic fail-closed ledger (`V5-D3`). Any `false` verdict permanently taints `class`.
pub(crate) fn note_dag_rt_overwrite(class: Class, proven_full_overwrite: bool) {
    // Lock-free steady-state exit once TLS snapshot already observes the terminal
    // or matching state (`Tainted` absorbs all verdicts; `Proven` absorbs `true`).
    let cached = CACHE.with(|cell| cell.borrow_mut().0.dag_state(&class));
    if matches!(cached, Some(DagClassState::Tainted))
        || (proven_full_overwrite && matches!(cached, Some(DagClassState::Proven)))
    {
        return;
    }
    let mut guard = DAG_LEDGER.lock().unwrap_or_else(|e| e.into_inner());
    let shared = guard.get_or_insert_with(DagLedgerShared::default);
    let prev = shared.ledger.classes.get(&class).copied();
    shared.ledger.note(class, proven_full_overwrite);
    let next = shared.ledger.classes.get(&class).copied();
    if prev != next && matches!(next, Some(DagClassState::Proven | DagClassState::Tainted)) {
        shared.snapshot = Some(Arc::new(shared.ledger.classes.clone()));
        DAG_LEDGER_PROVEN.store(shared.ledger.proven_count as u64, Ordering::Relaxed);
        DAG_LEDGER_TAINTED.store(shared.ledger.tainted_count as u64, Ordering::Relaxed);
        DAG_LEDGER_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Lock-free TLS snapshot query: returns `true` iff `class` is monotonically `Proven`.
#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_dag_proven_overwrite(class: &Class) -> bool {
    if DAG_LEDGER_GEN.load(Ordering::Acquire) == 0 {
        return false;
    }
    CACHE.with(|cell| matches!(cell.borrow_mut().0.dag_state(class), Some(DagClassState::Proven)))
}

/// Lock-free TLS snapshot query: returns `true` iff `class` is permanently `Tainted`.
#[inline(always)]
pub(crate) fn is_dag_tainted(class: &Class) -> bool {
    if DAG_LEDGER_GEN.load(Ordering::Acquire) == 0 {
        return false;
    }
    CACHE.with(|cell| matches!(cell.borrow_mut().0.dag_state(class), Some(DagClassState::Tainted)))
}

struct Config {
    poison: DiscardPoison,
    classify: bool,
    whitelist: bool,
}

static STATE: AtomicU8 = AtomicU8::new(0); // 0 = uninit, 2 = initialized (DAG elide baked ON)
static CONFIG: OnceLock<Config> = OnceLock::new();

fn parse_default_on_val(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[cold]
#[inline(never)]
fn init_config() -> &'static Config {
    CONFIG.get_or_init(|| {
        let env_on = |name: &str| {
            std::env::var(name).is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
            })
        };
        let poison = match std::env::var("LARP_DISCARD_POISON").ok() {
            Some(raw) => match DiscardPoison::parse(&raw) {
                Some(p) => p,
                None => {
                    tracing::warn!(
                        value = %raw,
                        "discard_zero: invalid LARP_DISCARD_POISON (expected none/all/1/skipped/need or id ranges like 3,7,20-40); ignoring"
                    );
                    DiscardPoison::None
                }
            },
            None => DiscardPoison::None,
        };
        let classify = env_on("LARP_DISCARD_CLASSIFY") || poison != DiscardPoison::None;
        let whitelist = parse_default_on_val(std::env::var("LARP_DISCARD_WHITELIST").ok().as_deref());
        // FN2-MEM.5 Pt 2 (`V5-D3`): DAG full-RT overwrite elision baked ON
        // (`LARP_DAG_OVERWRITE_ELIDE` retired in NS3-4.4).
        tracing::info!(
            poison = ?poison,
            classify,
            whitelist,
            rows = built_in().len(),
            "discard_zero: active (LARP_DISCARD_POISON / LARP_DISCARD_CLASSIFY / LARP_DISCARD_WHITELIST; DAG overwrite elide baked ON)"
        );
        STATE.store(2, Ordering::Release);
        Config { poison, classify, whitelist }
    })
}

/// Fast-path gate: always `true` (1 relaxed load after init) since DAG overwrite elision is baked ON.
#[inline(always)]
pub(crate) fn active() -> bool {
    if STATE.load(Ordering::Relaxed) == 2 {
        return true;
    }
    let _ = init_config();
    true
}

/// Baked-in ON (`NS3-4.4` retired `LARP_DAG_OVERWRITE_ELIDE` burn-in switch).
#[inline(always)]
pub(crate) const fn dag_overwrite_elide_enabled() -> bool {
    true
}

#[inline(always)]
fn config() -> &'static Config {
    CONFIG.get().unwrap_or_else(init_config)
}

fn pack(render: (u32, u32), output: (u32, u32)) -> u64 {
    let sides = [render.0, render.1, output.0, output.1];
    if sides.iter().any(|&v| v == 0 || v > 0xffff) || render.0 > output.0 || render.1 > output.1 {
        return 0;
    }
    sides.iter().fold(0, |packed, &v| (packed << 16) | u64::from(v))
}

fn unpack(v: u64) -> ((u32, u32), (u32, u32)) {
    let s = |shift: u32| ((v >> shift) & 0xffff) as u32;
    ((s(48), s(32)), (s(16), s(0)))
}

struct Extents {
    sizes: AtomicU64,
    display_output: AtomicU64,
    resolved: Mutex<Option<(u64, Arc<Resolved>)>>,
}

impl Extents {
    const fn new() -> Self {
        Self {
            sizes: AtomicU64::new(0),
            display_output: AtomicU64::new(0),
            resolved: Mutex::new(None),
        }
    }

    fn publish(&self, render: (u32, u32), output: (u32, u32)) -> u64 {
        let key = pack(render, output);
        if self.sizes.load(Ordering::Relaxed) != key {
            self.sizes.store(key, Ordering::Relaxed);
        }
        if output.0 > 0 && output.1 > 0 && output.0 <= 0xffff && output.1 <= 0xffff {
            let out_key = (u64::from(output.0) << 16) | u64::from(output.1);
            if self.display_output.load(Ordering::Relaxed) != out_key {
                self.display_output.store(out_key, Ordering::Relaxed);
            }
        }
        key
    }

    fn sizes(&self) -> ((u32, u32), (u32, u32)) {
        let (r, o) = unpack(self.sizes.load(Ordering::Relaxed));
        if o != (0, 0) {
            return (r, o);
        }
        let d = self.display_output.load(Ordering::Relaxed);
        (r, (((d >> 16) & 0xffff) as u32, (d & 0xffff) as u32))
    }

    #[cfg(test)]
    fn resolved(&self) -> Arc<Resolved> {
        self.resolved_for(self.sizes.load(Ordering::Relaxed))
    }

    fn resolved_for(&self, key: u64) -> Arc<Resolved> {
        let mut held = self.resolved.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, map)) = held.as_ref()
            && *at == key
        {
            return map.clone();
        }
        let (render, output) = unpack(key);
        let map = Arc::new(resolve(built_in(), render, output));
        let need: Vec<String> = map
            .iter()
            .filter(|(_, (_, need))| *need)
            .map(|(c, (id, _))| format!("{id}: dxgi {} {}x{}", c.format, c.extent.0, c.extent.1))
            .collect();
        tracing::info!(
            render = ?render,
            output = ?output,
            rows = built_in().len(),
            classes = map.len(),
            need = ?need,
            "discard_zero: resolved class table at title sizes (unlisted classes remain zeroed)"
        );
        *held = Some((key, map.clone()));
        map
    }
}

static TITLE: Extents = Extents::new();

/// Queries current `(render, output)` extents lock-free from upscaler/output state.
/// Returns `render = (0, 0)` when the active render size is not explicitly known
/// (e.g. title-managed dynamic resolution) so `LARP_DISCARD_WHITELIST` stays
/// conservative and never skips an unverified extent.
fn current_sizes() -> ((u32, u32), (u32, u32)) {
    let (_, [rw, rh, uw, uh], _) = crate::dlss::perf_scaling();
    if rw > 0 && rh > 0 && uw > 0 && uh > 0 {
        return ((rw, rh), (uw, uh));
    }
    let output = crate::output_mode::selected()
        .or_else(|| crate::host::shown_client_size().map(|[w, h]| (w, h)))
        .unwrap_or((0, 0));
    if output.0 == 0 || output.1 == 0 {
        return ((0, 0), (0, 0));
    }
    if let Some(((rw, rh), (ow, oh))) = crate::dlss::own_sizes(output.0 as i32, output.1 as i32)
        && rw > 0
        && rh > 0
        && ow > 0
        && oh > 0
    {
        return ((rw as u32, rh as u32), (ow as u32, oh as u32));
    }
    if crate::dlss::answers() {
        let (rw, rh) = crate::dlss::render_size(output.0 as i32, output.1 as i32);
        if rw > 0 && rh > 0 {
            return ((rw as u32, rh as u32), output);
        }
    }
    ((0, 0), output)
}

/// Per-thread cache holding the resolved class table for the current frame
/// epoch plus local classification counters (`[zero, poison, skip, unlisted]`)
/// flushed on frame rollover / thread exit so the hot path performs zero `Arc`
/// refcount RMWs, zero `current_sizes()` / `GetClientRect` calls, and zero
/// shared-cache-line `AtomicU64::fetch_add`s per barrier.
struct TlsCache {
    frame: u64,
    key: u64,
    resolved: Option<Arc<Resolved>>,
    dag_gen: u64,
    dag_snapshot: Option<Arc<FastMap<Class, DagClassState>>>,
    counts: [u64; 5],
}

impl TlsCache {
    const fn new() -> Self {
        Self { frame: u64::MAX, key: 0, resolved: None, dag_gen: 0, dag_snapshot: None, counts: [0; 5] }
    }

    #[cold]
    #[inline(never)]
    fn refresh_dag(&mut self) {
        let guard = DAG_LEDGER.lock().unwrap_or_else(|e| e.into_inner());
        self.dag_snapshot = guard.as_ref().and_then(|s| s.snapshot.clone());
        // Read generation while holding `DAG_LEDGER` so `dag_gen` strictly matches `dag_snapshot`.
        self.dag_gen = DAG_LEDGER_GEN.load(Ordering::Relaxed);
    }

    #[inline(always)]
    fn dag_state(&mut self, class: &Class) -> Option<DagClassState> {
        let ledger_gen = DAG_LEDGER_GEN.load(Ordering::Acquire);
        if ledger_gen == 0 {
            return None;
        }
        if ledger_gen != self.dag_gen {
            self.refresh_dag();
        }
        self.dag_snapshot.as_ref().and_then(|map| map.get(class).copied())
    }

    #[cold]
    #[inline(never)]
    fn refresh(&mut self, frame: u64, extents: &Extents, fetch_sizes: impl FnOnce() -> ((u32, u32), (u32, u32))) {
        let (render, output) = fetch_sizes();
        let key = extents.publish(render, output);
        self.frame = frame;
        if self.key != key || self.resolved.is_none() {
            self.key = key;
            self.resolved = Some(extents.resolved_for(key));
        }
    }

    #[inline(always)]
    fn record_local(&mut self, act: Act, unlisted: bool, dag_elided: bool) {
        let idx = match act {
            Act::Zero => 0,
            Act::Poison => 1,
            Act::Skip => 2,
        };
        self.counts[idx] += 1;
        if unlisted {
            self.counts[3] += 1;
        }
        if dag_elided {
            self.counts[4] += 1;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn classify_cached_with_dag(
        &mut self,
        class: &Class,
        whitelist: bool,
        dag_elide: bool,
        dag_proven: bool,
        poison: &DiscardPoison,
        non_zero_clear: bool,
        samples: u32,
        full_plane_coverage: bool,
    ) -> (u64, Option<(u32, bool)>, Act) {
        let row = self.resolved.as_ref().and_then(|map| map.get(class).copied());
        let base = decide(whitelist, row, poison, non_zero_clear);
        let act = decide_with_dag_guarded(
            whitelist,
            dag_elide,
            dag_proven,
            row,
            poison,
            non_zero_clear,
            samples,
            full_plane_coverage,
        );
        self.record_local(act, row.is_none(), base == Act::Zero && act == Act::Skip);
        (self.key, row, act)
    }

    #[cfg(test)]
    #[inline(always)]
    fn classify_cached(
        &mut self,
        class: &Class,
        whitelist: bool,
        poison: &DiscardPoison,
        non_zero_clear: bool,
    ) -> (u64, Option<(u32, bool)>, Act) {
        self.classify_cached_with_dag(class, whitelist, false, false, poison, non_zero_clear, 1, true)
    }

    #[cfg(test)]
    fn lookup_and_decide(
        &mut self,
        frame: u64,
        extents: &Extents,
        fetch_sizes: impl FnOnce() -> ((u32, u32), (u32, u32)),
        class: &Class,
        whitelist: bool,
        poison: &DiscardPoison,
        non_zero_clear: bool,
    ) -> (u64, Option<(u32, bool)>, Act) {
        if frame == 0 || self.frame != frame {
            self.refresh(frame, extents, fetch_sizes);
        }
        self.classify_cached(class, whitelist, poison, non_zero_clear)
    }

    #[cfg(test)]
    fn take_counts(&mut self) -> [u64; 4] {
        let [z, p, s, u, _] = std::mem::take(&mut self.counts);
        [z, p, s, u]
    }
}

#[cold]
#[inline(never)]
fn flush_global_counts(counts: &mut [u64; 5]) {
    let [z, p, s, u, d] = std::mem::take(counts);
    if z != 0 {
        CNT_ZERO.fetch_add(z, Ordering::Relaxed);
    }
    if p != 0 {
        CNT_POISON.fetch_add(p, Ordering::Relaxed);
    }
    if s != 0 {
        CNT_SKIP.fetch_add(s, Ordering::Relaxed);
    }
    if u != 0 {
        CNT_UNLISTED.fetch_add(u, Ordering::Relaxed);
    }
    if d != 0 {
        CNT_DAG_ELIDED.fetch_add(d, Ordering::Relaxed);
    }
}

struct GlobalTlsCache(TlsCache);

impl Drop for GlobalTlsCache {
    fn drop(&mut self) {
        flush_global_counts(&mut self.0.counts);
    }
}

#[inline(always)]
fn class_from_meta(
    format: u32,
    dimension: i32,
    width: u32,
    height: u32,
    depth_or_array: u16,
    mips: u32,
    layout_after: u32,
) -> Class {
    let (depth, layers) = if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
        (u32::from(depth_or_array).max(1), 1)
    } else {
        (1, u32::from(depth_or_array).max(1))
    };
    Class {
        format,
        extent: (width, height.max(1), depth),
        mips: mips.max(1),
        layers,
        layout_after,
    }
}

/// Estimated bytes of one mip level with `block`x`block` blocks of `element` bytes each.
fn level_bytes((w, h, depth): (u32, u32, u32), block: u64, element: u64) -> u64 {
    u64::from(w).div_ceil(block) * u64::from(h).div_ceil(block) * u64::from(depth) * element
}

fn texel_bytes(class: Class, samples: u32, sub: [u32; 6]) -> u64 {
    let Some((element, block)) = crate::resource::element(class.format) else {
        return 0;
    };
    let (mips, _, slice_count) = super::clear_subresource_bounds(sub, class.mips, class.layers);
    let block = block.max(1);
    mips.map(|mip| {
        let w = (class.extent.0 >> mip.min(31)).max(1);
        let h = (class.extent.1 >> mip.min(31)).max(1);
        let d = (class.extent.2 >> mip.min(31)).max(1);
        level_bytes((w, h, d), block, element) * u64::from(slice_count) * u64::from(samples.max(1))
    })
    .sum()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    class: Class,
    act: Act,
    row: Option<(u32, bool)>,
    by_copy: bool,
}

struct Tally {
    sizes: u64,
    since: u64,
    last: u64,
    last_summary: Instant,
    last_classes: Instant,
    dirty: bool,
    keys: FastMap<Key, (u64, u64)>,
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);
static ATEXIT_REG: Once = Once::new();

static CNT_ZERO: AtomicU64 = AtomicU64::new(0);
static CNT_POISON: AtomicU64 = AtomicU64::new(0);
static CNT_SKIP: AtomicU64 = AtomicU64::new(0);
static CNT_UNLISTED: AtomicU64 = AtomicU64::new(0);
static CNT_DAG_ELIDED: AtomicU64 = AtomicU64::new(0);
static CNT_BATCH_ITEMS: AtomicU64 = AtomicU64::new(0);
static CNT_BATCH_RUNS: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" {
    fn atexit(func: extern "C" fn()) -> core::ffi::c_int;
}

extern "C" fn flush_at_exit() {
    // Non-blocking `try_lock` so process exit can never deadlock on a held tally mutex.
    if let Ok(mut guard) = TALLY.try_lock()
        && let Some(t) = guard.as_mut()
        && t.dirty
    {
        let now = crate::frame::current().max(t.last);
        t.dirty = false;
        write(t, now, true, "exit");
    }
}

#[cold]
#[inline(never)]
fn record_classify(
    class: Class,
    samples: u32,
    sub: [u32; 6],
    key: u64,
    row: Option<(u32, bool)>,
    act: Act,
    by_copy: bool,
) {
    ATEXIT_REG.call_once(|| {
        // SAFETY: `flush_at_exit` is a plain C-ABI function that uses only `try_lock`.
        unsafe { atexit(flush_at_exit) };
    });
    let now_frame = crate::frame::current();
    let bytes = texel_bytes(class, samples, sub);
    let mut guard = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|t| t.sizes != key) {
        if let Some(prev) = guard.as_mut()
            && prev.dirty
        {
            prev.dirty = false;
            write(prev, now_frame.max(prev.last), true, "resize");
        }
        *guard = None;
    }
    let t = guard.get_or_insert_with(|| {
        let now = Instant::now();
        Tally {
            sizes: key,
            since: now_frame,
            last: now_frame,
            last_summary: now,
            last_classes: now,
            dirty: false,
            keys: FastMap::default(),
        }
    });
    t.last = now_frame;
    t.dirty = true;
    let entry = t.keys.entry(Key { class, act, row, by_copy }).or_default();
    entry.0 += 1;
    entry.1 = entry.1.saturating_add(bytes);
}

/// Returns `true` iff a discard acquisition is eligible to use cross-texture
/// `DAG_LEDGER` full-overwrite elision (`BNT-151`: aliased/pooled resources
/// are excluded because `Class` cannot distinguish different aliased siblings
/// or partial-write passes sharing `(format, extent, mips, layers, layout)`).
#[inline(always)]
pub(crate) const fn dag_elide_eligible(
    dag_elide: bool,
    full_plane_coverage: bool,
    aliased_or_pooled: bool,
    class_proven: bool,
) -> bool {
    dag_elide && full_plane_coverage && !aliased_or_pooled && class_proven
}

/// Builds the [`Class`] signature for `host_tex` transitioning into `layout_after`.
#[inline(always)]
pub(crate) fn class_of(host_tex: &HostTexture, layout_after: u32) -> Class {
    let (_, format, dimension, _, mips, _) = host_tex.desc_meta();
    let (width, height, depth_or_array) = host_tex.desc_extent();
    class_from_meta(format as u32, dimension, width, height, depth_or_array, mips, layout_after)
}

/// Classifies one aliased/discarded texture clear or zero-copy and records
/// telemetry when `LARP_DISCARD_CLASSIFY=1` or `LARP_DISCARD_POISON` is active.
/// Callers should gate on [`active`] so the default path pays 1 relaxed load.
#[inline]
pub(crate) fn classify_and_record(
    host_tex: &HostTexture,
    sub: [u32; 6],
    layout_after: u32,
    non_zero_clear: bool,
    by_copy: bool,
) -> Act {
    if !active() {
        return Act::Zero;
    }
    let cfg = config();
    let (_, format, dimension, samples, mips, _) = host_tex.desc_meta();
    let (width, height, depth_or_array) = host_tex.desc_extent();
    let class = class_from_meta(format as u32, dimension, width, height, depth_or_array, mips, layout_after);
    let full_plane_coverage = sub_covers_all_planes(format as u32, sub);
    let frame = crate::frame::current();
    let dag_elide = dag_overwrite_elide_enabled();
    let eff_samples = samples.max(1);
    let (key, row, act) = CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if frame == 0 || cache.0.frame != frame {
            flush_global_counts(&mut cache.0.counts);
            cache.0.refresh(frame, &TITLE, current_sizes);
        }
        let dag_proven = dag_elide_eligible(
            dag_elide,
            full_plane_coverage,
            host_tex.aliased() || host_tex.in_alias_pool(),
            matches!(cache.0.dag_state(&class), Some(DagClassState::Proven)),
        );
        cache.0.classify_cached_with_dag(
            &class,
            cfg.whitelist,
            dag_elide,
            dag_proven,
            &cfg.poison,
            non_zero_clear,
            eff_samples,
            full_plane_coverage,
        )
    });
    if cfg.classify {
        record_classify(class, eff_samples, sub, key, row, act, by_copy);
    }
    act
}

/// Notes one parallel clear/copy batch split (only records when [`active`]).
#[inline]
pub(crate) fn note_batch(items: usize, runs: usize) {
    if active() {
        CNT_BATCH_ITEMS.fetch_add(items as u64, Ordering::Relaxed);
        CNT_BATCH_RUNS.fetch_add(runs as u64, Ordering::Relaxed);
    }
}

/// Periodic telemetry hook invoked from `loom::second` (~every 5 s, even when Loom is off).
pub(crate) fn poll(frames: f64) {
    if !active() {
        return;
    }
    let cfg = config();
    if cfg.classify {
        const SUMMARY_EVERY: Duration = Duration::from_secs(15);
        const CLASSES_EVERY: Duration = Duration::from_secs(30);
        let mut guard = TALLY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = guard.as_mut()
            && t.dirty
        {
            let now = Instant::now();
            if now.duration_since(t.last_summary) >= SUMMARY_EVERY {
                let dump_classes = now.duration_since(t.last_classes) >= CLASSES_EVERY;
                t.last_summary = now;
                if dump_classes {
                    t.last_classes = now;
                }
                t.dirty = !dump_classes;
                let frame = crate::frame::current().max(t.last);
                write(t, frame, dump_classes, "interval");
            }
        }
        return;
    }
    // Whitelist-only periodic 30 s summary (zero mutex on hot path).
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static FRAMES: Mutex<f64> = Mutex::new(0.0);
    let total = {
        let mut f = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        *f += frames;
        *f
    };
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let t = last.get_or_insert_with(Instant::now);
        if t.elapsed() < Duration::from_secs(30) {
            return;
        }
        *t = Instant::now();
    }
    *FRAMES.lock().unwrap_or_else(|e| e.into_inner()) = 0.0;
    let f = total.max(1.0);
    let z = CNT_ZERO.swap(0, Ordering::Relaxed) as f64 / f;
    let s = CNT_SKIP.swap(0, Ordering::Relaxed) as f64 / f;
    let u = CNT_UNLISTED.swap(0, Ordering::Relaxed) as f64 / f;
    let d = CNT_DAG_ELIDED.swap(0, Ordering::Relaxed) as f64 / f;
    let bi = CNT_BATCH_ITEMS.swap(0, Ordering::Relaxed) as f64 / f;
    let br = CNT_BATCH_RUNS.swap(0, Ordering::Relaxed) as f64 / f;
    let dag_proven = DAG_LEDGER_PROVEN.load(Ordering::Relaxed);
    let dag_tainted = DAG_LEDGER_TAINTED.load(Ordering::Relaxed);
    if z + s > 0.0 {
        let (render, output) = TITLE.sizes();
        tracing::info!(
            "discard_zero whitelist/dag (30 s, render {}x{} output {}x{}): skipped {s:.1}/f (dag_elided {d:.1}/f, dag_proven={dag_proven}, dag_tainted={dag_tainted}), zeroed {z:.1}/f (unlisted {u:.1}/f); batched {bi:.1} items into {br:.1} parallel runs/f",
            render.0,
            render.1,
            output.0,
            output.1,
        );
    }
}

fn write(t: &Tally, now: u64, classes: bool, reason: &str) {
    let frames = now.saturating_sub(t.since).max(1) as f64;
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64 / frames;
    let per = |n: u64| n as f64 / frames;
    let sum = |keep: &dyn Fn(&Key) -> bool| {
        t.keys
            .iter()
            .filter(|(k, _)| keep(k))
            .fold((0u64, 0u64), |a, (_, v)| (a.0 + v.0, a.1 + v.1))
    };
    let all = sum(&|_| true);
    let skipped = sum(&|k| k.act == Act::Skip);
    let poisoned = sum(&|k| k.act == Act::Poison);
    let copied = sum(&|k| k.by_copy);
    let unlisted = sum(&|k| k.row.is_none());
    let (render, output) = TITLE.sizes();
    let batch_items = CNT_BATCH_ITEMS.load(Ordering::Relaxed);
    let batch_runs = CNT_BATCH_RUNS.load(Ordering::Relaxed);
    tracing::info!(
        "discard_zero tally ({reason}): frames {}..{now} render {}x{} output {}x{}: {:.1}/f ({:.1} MiB/f) across {} keys; skipped {:.1}/f ({:.1} MiB/f), poisoned {:.1}/f ({:.1} MiB/f), zeroed {:.1}/f ({:.1} MiB/f), by_copy {:.1}/f, unlisted {:.1}/f ({:.1} MiB/f); multi-clear batching: {batch_items} items -> {batch_runs} runs",
        t.since,
        render.0,
        render.1,
        output.0,
        output.1,
        per(all.0),
        mib(all.1),
        t.keys.len(),
        per(skipped.0),
        mib(skipped.1),
        per(poisoned.0),
        mib(poisoned.1),
        per(all.0 - skipped.0 - poisoned.0),
        mib(all.1 - skipped.1 - poisoned.1),
        per(copied.0),
        per(unlisted.0),
        mib(unlisted.1),
    );
    if !classes {
        return;
    }
    let mut keys: Vec<(&Key, &(u64, u64))> = t.keys.iter().collect();
    keys.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.1));
    for (k, (n, bytes)) in keys {
        let c = &k.class;
        let (w, h) = describe((c.extent.0, c.extent.1), render, output);
        let row = k
            .row
            .map_or_else(|| "none".to_owned(), |(id, need)| format!("{id} need {}", u8::from(need)));
        tracing::info!(
            "discard_zero class: row {row}, {:?}{}, dxgi {} {}x{}x{} ({w} x {h}), {} mips, {} layers, layout_after {:#x}: {:.3}/f, {:.3} MiB/f",
            k.act,
            if k.by_copy { " (copy)" } else { "" },
            c.format,
            c.extent.0,
            c.extent.1,
            c.extent.2,
            c.mips,
            c.layers,
            c.layout_after,
            per(*n),
            mib(*bytes),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barriers::WHOLE;

    const BALANCED: ((u32, u32), (u32, u32)) = ((2258, 1270), (3840, 2160));
    const QUALITY: ((u32, u32), (u32, u32)) = ((2560, 1440), (3840, 2160));
    const RDNA2_1440P_FSR: ((u32, u32), (u32, u32)) = ((1488, 832), (2560, 1440));
    const RDNA2_1440P_FSR_ROWS: RangeInclusive<u32> = 246..=251;

    fn class(format: u32, (w, h): (u32, u32), mips: u32, layout_after: u32) -> Class {
        Class { format, extent: (w, h, 1), mips, layers: 1, layout_after }
    }

    fn radiance(render: (u32, u32)) -> Class {
        class(26, (render.0 / 2, render.1 / 2), 1, 0x3)
    }

    #[test]
    fn discard_table_parses_roundtrips_and_has_single_need_row() {
        let text = include_str!("discard_classes.txt");
        let rows = rows_from(text);
        let lines = text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')).count();
        assert_eq!(rows.len(), lines, "every non-comment row parses");
        assert_eq!(rows.len(), 252);
        for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split('\t').collect();
            let row = rows_from(line)[0];
            let (render, output) = if PERFORMANCE_ROWS.contains(&row.id) {
                PERFORMANCE
            } else if RDNA2_1440P_FSR_ROWS.contains(&row.id) {
                RDNA2_1440P_FSR
            } else {
                BALANCED
            };
            let tallied: Vec<u32> = f[9].split('x').map(|v| v.parse().unwrap()).collect();
            assert_eq!((row.width, row.height), describe((tallied[0], tallied[1]), render, output), "row {}", row.id);
            let back = resolve(&[row], render, output);
            let want = Class {
                format: row.format,
                extent: (tallied[0], tallied[1], tallied[2]),
                mips: row.mips,
                layers: row.layers,
                layout_after: row.layout_after,
            };
            assert!(back.contains_key(&want), "row {} resolves back to tallied extent", row.id);
        }
        let need_rows: Vec<_> = rows.iter().filter(|r| r.need).collect();
        assert_eq!(need_rows.len(), 1);
        assert_eq!((need_rows[0].id, need_rows[0].format, need_rows[0].layout_after), (13, 26, 0x3));
    }

    #[test]
    fn discard_sides_and_need_precedence() {
        for (text, (r, o), want) in [
            ("r/2", (2258, 3840), vec![1129]),
            ("r/2", (2257, 3840), vec![1128, 1129]),
            ("ceil(r/4)", (2258, 3840), vec![565]),
            ("floor(r/4)", (2258, 3840), vec![564]),
            ("floor(o/32)", (1270, 2160), vec![67]),
            ("o", (1270, 2160), vec![2160]),
            ("2048", (1270, 2160), vec![2048]),
            ("r/2", (0, 2160), vec![]),
        ] {
            let side = Side::parse(text).expect(text);
            assert_eq!(side.to_string(), text);
            assert_eq!(side.at(r, o).into_iter().flatten().collect::<Vec<_>>(), want);
        }
        for bad in ["r/3", "ceil(17)", "x/2", "r/2)", "ceil(r/2", ""] {
            assert_eq!(Side::parse(bad), None);
        }

        // At 1920x1080 -> 3840x2160, row 13 (r/2, need=1) collides with row 61 (o/4, need=0).
        let map = resolve(built_in(), PERFORMANCE.0, PERFORMANCE.1);
        assert_eq!(map.get(&radiance(PERFORMANCE.0)), Some(&(13, true)));
        let mut rev = built_in().to_vec();
        rev.reverse();
        assert_eq!(resolve(&rev, PERFORMANCE.0, PERFORMANCE.1).get(&radiance(PERFORMANCE.0)), Some(&(13, true)));
        assert_eq!(resolve(built_in(), QUALITY.0, QUALITY.1).get(&class(26, QUALITY.0, 1, 0x3)), Some(&(2, false)));
        // Unknown render or output keeps only absolute-extent `need=0` rows (incl. row 209)
        // and never resolves `r`/`o`-relative rows or unverified `PERFORMANCE_ROWS`.
        let row209 = Class { format: 54, extent: (32, 16, 64), mips: 1, layers: 1, layout_after: 0x3 };
        let row167 = Class { format: 62, extent: (4096, 4608, 1), mips: 1, layers: 1, layout_after: 0x3 };
        let zero_r = resolve(built_in(), (0, 0), QUALITY.1);
        assert_eq!(zero_r.get(&row209), Some(&(209, false)));
        assert_eq!(zero_r.get(&row167), None);
        assert_eq!(zero_r.get(&class(26, QUALITY.0, 1, 0x3)), None);
        assert_eq!(zero_r.get(&radiance(QUALITY.0)), None);
        let zero_o = resolve(built_in(), QUALITY.0, (0, 0));
        assert_eq!(zero_o.get(&row209), Some(&(209, false)));
        assert_eq!(zero_o.get(&row167), None);
        assert_eq!(resolve(built_in(), QUALITY.0, QUALITY.1).get(&row209), Some(&(209, false)));
        // Rows 246..=251 (`71.34 MiB/f` verified under `POISON="246-251"`):
        // fixed-size 247/249/250/251 resolve even when `render=(0,0)`, while `r x r`
        // rows 246/248 stay conservatively zeroed until render size is known.
        let row246_1440 = class(28, RDNA2_1440P_FSR.0, 1, 0x2);
        let row247 = class(62, (2048, 2432), 1, 0x3);
        let row248_1440 = class(61, RDNA2_1440P_FSR.0, 1, 0x2);
        let row249 = Class { format: 28, extent: (256, 256, 16), mips: 1, layers: 1, layout_after: 0x3 };
        let row250 = Class { format: 49, extent: (1024, 1024, 1), mips: 6, layers: 1, layout_after: 0x2 };
        let row251 = class(10, (280, 156), 1, 0x3);
        assert_eq!(zero_r.get(&row246_1440), None);
        assert_eq!(zero_r.get(&row248_1440), None);
        assert_eq!(zero_r.get(&row247), Some(&(247, false)));
        assert_eq!(zero_r.get(&row249), Some(&(249, false)));
        assert_eq!(zero_r.get(&row250), Some(&(250, false)));
        assert_eq!(zero_r.get(&row251), Some(&(251, false)));
        let fsr1440 = resolve(built_in(), RDNA2_1440P_FSR.0, RDNA2_1440P_FSR.1);
        assert_eq!(fsr1440.get(&row246_1440), Some(&(246, false)));
        assert_eq!(fsr1440.get(&row248_1440), Some(&(248, false)));
        assert_eq!(fsr1440.get(&row247), Some(&(247, false)));
        assert_eq!(fsr1440.get(&row249), Some(&(249, false)));
        assert_eq!(fsr1440.get(&row250), Some(&(250, false)));
        assert_eq!(fsr1440.get(&row251), Some(&(251, false)));
        let qmap = resolve(built_in(), QUALITY.0, QUALITY.1);
        assert_eq!(qmap.get(&class(28, QUALITY.0, 1, 0x2)), Some(&(246, false)));
        assert_eq!(qmap.get(&class(61, QUALITY.0, 1, 0x2)), Some(&(248, false)));
        assert!(parse_default_on_val(None));
        assert!(parse_default_on_val(Some("1")));
        assert!(!parse_default_on_val(Some("0")));
        assert!(!parse_default_on_val(Some("off")));
    }

    #[test]
    fn discard_decide_defaults_conservative_and_parses_poison() {
        let skip_row = Some((2, false));
        let need_row = Some((13, true));
        let ids = DiscardPoison::Ids(vec![(2, 2)]);
        // Default (whitelist=false, poison=None) never skips.
        for row in [None, skip_row, need_row] {
            for nz in [false, true] {
                assert_eq!(decide(false, row, &DiscardPoison::None, nz), Act::Zero);
            }
        }
        // Whitelist (opt-in) skips only need=0 with zero clear color; keeps need=1, unknown, non-zero clear zeroed.
        assert_eq!(decide(true, skip_row, &DiscardPoison::None, false), Act::Skip);
        assert_eq!(decide(true, skip_row, &DiscardPoison::None, true), Act::Zero);
        assert_eq!(decide(true, need_row, &DiscardPoison::None, false), Act::Zero);
        assert_eq!(decide(true, None, &DiscardPoison::None, false), Act::Zero);
        // Poison overrides skip and zero according to selector.
        assert_eq!(decide(false, None, &DiscardPoison::All, false), Act::Poison);
        assert_eq!(decide(true, skip_row, &DiscardPoison::All, false), Act::Poison);
        assert_eq!(decide(false, skip_row, &DiscardPoison::Skipped, false), Act::Poison);
        assert_eq!(decide(false, need_row, &DiscardPoison::Skipped, false), Act::Zero);
        assert_eq!(decide(false, need_row, &DiscardPoison::Need, false), Act::Poison);
        assert_eq!(decide(true, skip_row, &ids, false), Act::Poison);
        assert_eq!(decide(true, need_row, &ids, false), Act::Zero);

        assert_eq!(DiscardPoison::parse("none"), Some(DiscardPoison::None));
        assert_eq!(DiscardPoison::parse("0"), Some(DiscardPoison::None));
        assert_eq!(DiscardPoison::parse("1"), Some(DiscardPoison::All));
        assert_eq!(DiscardPoison::parse("all"), Some(DiscardPoison::All));
        assert_eq!(DiscardPoison::parse("skipped"), Some(DiscardPoison::Skipped));
        assert_eq!(DiscardPoison::parse("need"), Some(DiscardPoison::Need));
        assert_eq!(DiscardPoison::parse("13"), Some(DiscardPoison::Ids(vec![(13, 13)])));
        assert_eq!(DiscardPoison::parse("3, 7, 20-40"), Some(DiscardPoison::Ids(vec![(3, 3), (7, 7), (20, 40)])));
        assert_eq!(DiscardPoison::parse("40-20"), None);
        assert_eq!(DiscardPoison::parse("x"), None);
        assert_eq!(DiscardPoison::parse("3,"), None);
    }

    #[test]
    fn discard_parallel_batching_groups_disjoint_and_orders_overlapping() {
        // Disjoint and touching intervals on the same heap/resource emit in a single parallel batch.
        let disjoint: &[Span] = &[
            Some((1, 0, 4096)),
            Some((1, 4096, 8192)),
            Some((1, 16384, 20480)),
            Some((2, 0, 4096)),
        ];
        assert_eq!(runs_apart(disjoint.len(), |j, k| meet(disjoint[j], disjoint[k])), vec![0..4]);

        // Overlapping intervals stay ordered in separate batches while disjoint tails share a batch.
        let overlapping: &[Span] = &[
            Some((1, 0, 4096)),
            Some((1, 2048, 6144)),
            Some((1, 6144, 8192)),
            None,
            Some((2, 0, 4096)),
            Some((1, 8192, 12288)),
        ];
        let runs = runs_apart(overlapping.len(), |j, k| meet(overlapping[j], overlapping[k]));
        assert_eq!(runs, vec![0..1, 1..3, 3..4, 4..6]);
        for r in &runs {
            for j in r.clone() {
                for k in j + 1..r.end {
                    assert!(!meet(overlapping[j], overlapping[k]), "{j} and {k} share bytes");
                }
            }
        }
        assert_eq!(runs_apart(0, |_, _| true), Vec::<Range<usize>>::new());

        // Committed vs pooled namespaces never collide, and disjoint mips on one committed resource batch together.
        let c_mip0 = committed_span(0x1000, 4, 2, [0, 1, 0, 1, 0, 1]);
        let c_mip1 = committed_span(0x1000, 4, 2, [1, 1, 0, 1, 0, 1]);
        let c_whole = committed_span(0x1000, 4, 2, WHOLE);
        let c_other = committed_span(0x2000, 4, 2, WHOLE);
        let p_heap0 = pooled_span(Some(0x1000));
        let p_heap1 = pooled_span(Some(0x2000));
        assert!(!meet(c_mip0, c_mip1));
        assert!(meet(c_mip0, c_whole));
        assert!(!meet(c_whole, c_other));
        assert!(!meet(c_whole, p_heap0));
        assert!(!meet(p_heap0, p_heap1));
        assert!(meet(p_heap0, pooled_span(Some(0x1000))));
        assert!(meet(p_heap0, pooled_span(None)));

        // Non-contiguous multi-slice partial-mip range conservatively covers whole resource.
        let non_contig = committed_span(0x1000, 4, 2, [0, 1, 0, 2, 0, 1]);
        assert!(meet(non_contig, committed_span(0x1000, 4, 2, [3, 1, 1, 1, 0, 1])));

        // `level_bytes` handles block-compressed and 3D formats.
        assert_eq!(level_bytes((5, 5, 1), 4, 16), 64);
        assert_eq!(level_bytes((2, 2, 3), 1, 4), 48);
    }

    #[test]
    fn discard_extents_pack_unpack_and_reclassify() {
        let ext = Extents::new();
        let row209 = Class { format: 54, extent: (32, 16, 64), mips: 1, layers: 1, layout_after: 0x3 };
        assert_eq!(ext.resolved().get(&row209), Some(&(209, false)));
        assert_eq!(ext.resolved().get(&radiance(QUALITY.0)), None);
        ext.publish(QUALITY.0, QUALITY.1);
        assert_eq!(ext.sizes(), QUALITY);
        assert!(ext.resolved().get(&class(26, QUALITY.0, 1, 0x3)).is_some_and(|&(_, need)| !need));
        assert!(ext.resolved().get(&radiance(QUALITY.0)).is_some_and(|&(_, need)| need));
        assert_eq!(ext.resolved().get(&row209), Some(&(209, false)));
        // Invalid render > output resets relative entries (keeping only absolute rows).
        ext.publish((4096, 1440), QUALITY.1);
        assert_eq!(ext.resolved().get(&radiance(QUALITY.0)), None);
        assert_eq!(ext.resolved().get(&row209), Some(&(209, false)));
        assert_eq!(unpack(pack(BALANCED.0, BALANCED.1)), BALANCED);
    }

    #[test]
    fn discard_cached_meta_and_tls_cache_update_on_size_change() {
        use std::cell::Cell;
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;

        let c2d = class_from_meta(26, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 2560, 1440, 6, 4, 0x3);
        assert_eq!(c2d, Class { format: 26, extent: (2560, 1440, 1), mips: 4, layers: 6, layout_after: 0x3 });
        let c3d = class_from_meta(26, D3D12_RESOURCE_DIMENSION_TEXTURE3D.0, 128, 0, 16, 0, 0x5);
        assert_eq!(c3d, Class { format: 26, extent: (128, 1, 16), mips: 1, layers: 1, layout_after: 0x5 });

        let ext = Extents::new();
        let mut cache = TlsCache::new();
        let fetches = Cell::new(0u32);
        let size = Cell::new(QUALITY);
        let fetch = || {
            fetches.set(fetches.get() + 1);
            size.get()
        };

        let q_cls = class(26, QUALITY.0, 1, 0x3);
        let q_rad = radiance(QUALITY.0);
        let b_cls = class(26, BALANCED.0, 1, 0x3);

        // Frame 1: resolves QUALITY once and reuses it across subsequent barriers in the same frame.
        let (_, r1, a1) = cache.lookup_and_decide(1, &ext, fetch, &q_cls, true, &DiscardPoison::None, false);
        assert_eq!((r1, a1), (Some((2, false)), Act::Skip));
        let ptr_q = Arc::as_ptr(cache.resolved.as_ref().unwrap());
        let (_, r2, a2) = cache.lookup_and_decide(1, &ext, fetch, &q_rad, true, &DiscardPoison::None, false);
        assert_eq!((r2, a2), (Some((13, true)), Act::Zero));
        assert_eq!(fetches.get(), 1, "same frame must not re-query sizes");

        // Frame 2 with unchanged sizes: re-queries sizes once, retains identical Arc<Resolved> without re-resolving.
        let (_, r3, a3) = cache.lookup_and_decide(2, &ext, fetch, &b_cls, true, &DiscardPoison::None, false);
        assert_eq!((r3, a3), (None, Act::Zero));
        assert_eq!(fetches.get(), 2);
        assert_eq!(Arc::as_ptr(cache.resolved.as_ref().unwrap()), ptr_q);

        // Frame 3 with resized BALANCED extents: refreshes Resolved and updates classification cleanly.
        size.set(BALANCED);
        let (_, r4, a4) = cache.lookup_and_decide(3, &ext, fetch, &b_cls, true, &DiscardPoison::None, false);
        assert_eq!((r4, a4), (Some((2, false)), Act::Skip));
        assert_ne!(Arc::as_ptr(cache.resolved.as_ref().unwrap()), ptr_q);
        let (_, r5, a5) = cache.lookup_and_decide(3, &ext, fetch, &q_cls, true, &DiscardPoison::None, false);
        assert_eq!((r5, a5), (None, Act::Zero));

        // Frame 4 with unknown (0, 0) render size: keeps absolute-only resolved table
        // so row 209 (32x16x64 R16_FLOAT UAV) still skips while relative classes stay Act::Zero.
        size.set(((0, 0), QUALITY.1));
        let row209 = Class { format: 54, extent: (32, 16, 64), mips: 1, layers: 1, layout_after: 0x3 };
        let (_, r6, a6) = cache.lookup_and_decide(4, &ext, fetch, &b_cls, true, &DiscardPoison::None, false);
        assert_eq!((r6, a6), (None, Act::Zero));
        assert!(cache.resolved.is_some());
        let ptr_zero = Arc::as_ptr(cache.resolved.as_ref().unwrap());
        let (_, r7, a7) = cache.lookup_and_decide(4, &ext, fetch, &row209, true, &DiscardPoison::None, false);
        assert_eq!((r7, a7), (Some((209, false)), Act::Skip));
        // Frame 5 still at (0, 0): retains the cached absolute-only Arc without re-resolving.
        let (_, r8, a8) = cache.lookup_and_decide(5, &ext, fetch, &row209, true, &DiscardPoison::None, false);
        assert_eq!((r8, a8), (Some((209, false)), Act::Skip));
        assert_eq!(Arc::as_ptr(cache.resolved.as_ref().unwrap()), ptr_zero);

        // Frame 6 with `whitelist=false` kill-switch: even row 209 returns Act::Zero.
        let (_, r9, a9) = cache.lookup_and_decide(6, &ext, fetch, &row209, false, &DiscardPoison::None, false);
        assert_eq!((r9, a9), (Some((209, false)), Act::Zero));

        // Local counts: 5 Zero (r2, r3, r5, r6, r9), 0 Poison, 4 Skip (r1, r4, r7, r8), 3 unlisted (r3, r5, r6).
        assert_eq!(cache.take_counts(), [5, 0, 4, 3]);
        assert_eq!(cache.take_counts(), [0, 0, 0, 0]);
    }

    #[test]
    fn dag_overwrite_elide_defaults_on_and_ledger_is_monotonic_fail_closed() {
        // FN2-MEM.5 Pt 2: DAG overwrite elision is baked ON (`LARP_DAG_OVERWRITE_ELIDE` retired in NS3-4.4).
        assert!(dag_overwrite_elide_enabled());

        let skip_row = Some((2, false));
        let need_row = Some((13, true));

        // With `dag_elide = false` (default), `decide_with_dag` matches `decide` identically
        // even when `dag_proven = true`!
        assert_eq!(decide_with_dag(false, false, true, None, &DiscardPoison::None, false, 1), Act::Zero);
        assert_eq!(decide_with_dag(false, false, true, need_row, &DiscardPoison::None, false, 1), Act::Zero);
        assert_eq!(decide_with_dag(true, false, false, skip_row, &DiscardPoison::None, false, 1), Act::Skip);

        // With `dag_elide = true` AND `dag_proven = true`, single-sample zero-clear elides to Skip,
        // while PengVIn `need = 1` rows ALWAYS fail closed to `Act::Zero`.
        assert_eq!(decide_with_dag(false, true, true, None, &DiscardPoison::None, false, 1), Act::Skip);
        assert_eq!(decide_with_dag(false, true, true, skip_row, &DiscardPoison::None, false, 1), Act::Skip);
        assert_eq!(decide_with_dag(false, true, true, need_row, &DiscardPoison::None, false, 1), Act::Zero);

        // Fail-closed guards: unproven, MSAA (samples > 1), non-zero clear, partial DS plane, and Poison override.
        assert_eq!(decide_with_dag(false, true, false, None, &DiscardPoison::None, false, 1), Act::Zero);
        assert_eq!(decide_with_dag(false, true, true, None, &DiscardPoison::None, false, 4), Act::Zero);
        assert_eq!(decide_with_dag(false, true, true, None, &DiscardPoison::None, true, 1), Act::Zero);
        assert_eq!(decide_with_dag_guarded(false, true, true, None, &DiscardPoison::None, false, 1, false), Act::Zero);
        assert_eq!(decide_with_dag_guarded(false, true, true, None, &DiscardPoison::None, false, 1, true), Act::Skip);
        assert!(!sub_covers_all_planes(45, [0, 1, 0, 1, 0, 1])); // D24S8 depth-only plane fails closed!
        assert!(!sub_covers_all_planes(20, [0, 1, 0, 1, 1, 1])); // D32S8X24 stencil-only plane fails closed!
        assert!(sub_covers_all_planes(45, [0, 1, 0, 1, 0, 2])); // D24S8 both planes!
        assert!(sub_covers_all_planes(45, [u32::MAX, 0, 0, 0, 0, 0])); // ALL_SUBRESOURCES!
        assert!(sub_covers_all_planes(28, [0, 1, 0, 1, 0, 1])); // Single-plane RGBA8!
        assert_eq!(decide_with_dag(false, true, true, None, &DiscardPoison::All, false, 1), Act::Poison);
        assert_eq!(decide_with_dag(false, true, true, need_row, &DiscardPoison::Need, false, 1), Act::Poison);

        // Monotonic fail-closed `DagOverwriteLedger`: requires DAG_PROOF_CONFIRM_COUNT proofs
        // with zero failures; any single failure permanently taints the class.
        let cls_a = class(26, QUALITY.0, 1, 0x3);
        let cls_b = class(87, QUALITY.0, 1, 0x3);
        let mut ledger = DagOverwriteLedger::default();
        assert!(!ledger.has_proven());
        assert!(!ledger.is_proven(&cls_a));

        for step in 1..DAG_PROOF_CONFIRM_COUNT {
            assert!(!ledger.note(cls_a, true), "step {step} below confirmation threshold");
            assert!(!ledger.is_proven(&cls_a));
        }
        assert!(ledger.note(cls_a, true), "reaches Proven at threshold");
        assert!(ledger.is_proven(&cls_a));
        assert!(ledger.has_proven());

        // Single negative verdict revokes Proven and permanently taints cls_a.
        assert!(!ledger.note(cls_a, false));
        assert!(!ledger.is_proven(&cls_a));
        assert!(!ledger.has_proven());
        assert_eq!(ledger.tainted_count(), 1);
        for _ in 0..10 {
            assert!(!ledger.note(cls_a, true), "tainted class must stay tainted forever");
            assert!(!ledger.is_proven(&cls_a));
        }
        assert!(!ledger.note(cls_a, false));
        assert_eq!(ledger.tainted_count(), 1);

        // Independent class `cls_b` can still reach Proven cleanly.
        for _ in 0..DAG_PROOF_CONFIRM_COUNT {
            ledger.note(cls_b, true);
        }
        assert!(ledger.is_proven(&cls_b));
        assert!(ledger.has_proven());
    }

    #[test]
    fn dag_ledger_tls_snapshot_tracks_proven_and_tainted_without_spurious_gen_bumps() {
        let cls = class(0xABCD_0101, QUALITY.0, 1, 0x3);
        assert!(!is_dag_proven_overwrite(&cls));
        assert!(!is_dag_tainted(&cls));

        // Steps below `DAG_PROOF_CONFIRM_COUNT` stay invisible (no snapshot rebuild/gen bump).
        let gen_before = DAG_LEDGER_GEN.load(Ordering::Acquire);
        for _ in 1..DAG_PROOF_CONFIRM_COUNT {
            note_dag_rt_overwrite(cls, true);
            assert!(!is_dag_proven_overwrite(&cls));
            assert!(!is_dag_tainted(&cls));
        }
        assert_eq!(DAG_LEDGER_GEN.load(Ordering::Acquire), gen_before);

        // Reaching `Proven` publishes snapshot and bumps `DAG_LEDGER_GEN` once.
        let proven_before = DAG_LEDGER_PROVEN.load(Ordering::Relaxed);
        let tainted_before = DAG_LEDGER_TAINTED.load(Ordering::Relaxed);
        note_dag_rt_overwrite(cls, true);
        let gen_proven = DAG_LEDGER_GEN.load(Ordering::Acquire);
        assert_eq!(gen_proven, gen_before + 1);
        assert_eq!(DAG_LEDGER_PROVEN.load(Ordering::Relaxed), proven_before + 1);
        assert_eq!(DAG_LEDGER_TAINTED.load(Ordering::Relaxed), tainted_before);
        assert!(is_dag_proven_overwrite(&cls));
        assert!(!is_dag_tainted(&cls));

        // Redundant `true` on `Proven` does not rebuild snapshot or bump generation.
        note_dag_rt_overwrite(cls, true);
        assert_eq!(DAG_LEDGER_GEN.load(Ordering::Acquire), gen_proven);

        // Single `false` transitions `Proven -> Tainted`, publishing snapshot and bumping once.
        note_dag_rt_overwrite(cls, false);
        let gen_tainted = DAG_LEDGER_GEN.load(Ordering::Acquire);
        assert_eq!(gen_tainted, gen_proven + 1);
        assert_eq!(DAG_LEDGER_PROVEN.load(Ordering::Relaxed), proven_before);
        assert_eq!(DAG_LEDGER_TAINTED.load(Ordering::Relaxed), tainted_before + 1);
        assert!(!is_dag_proven_overwrite(&cls));
        assert!(is_dag_tainted(&cls));

        // Redundant `false` or `true` on `Tainted` does not bump generation or revive class.
        note_dag_rt_overwrite(cls, false);
        note_dag_rt_overwrite(cls, true);
        assert_eq!(DAG_LEDGER_GEN.load(Ordering::Acquire), gen_tainted);
        assert!(!is_dag_proven_overwrite(&cls));
        assert!(is_dag_tainted(&cls));
    }

    #[test]
    fn dag_elide_eligible_excludes_aliased_and_pooled_resources() {
        assert!(dag_elide_eligible(true, true, false, true));
        assert!(!dag_elide_eligible(true, true, true, true));
        assert!(!dag_elide_eligible(false, true, false, true));
        assert!(!dag_elide_eligible(true, false, false, true));
        assert!(!dag_elide_eligible(true, true, false, false));
    }
}
