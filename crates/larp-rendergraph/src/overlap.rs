//! Clean-room cross-frame tail/head overlap hazard planner (`NS3-9.2` / `BNT-043`).
//!
//! Zero `windows` COM dependencies and zero `BTreeMap`/`BTreeSet` heap allocations.
//! Coordinates Frame N's tail lists (Ray Reconstruction compute + post-FX/UI present
//! tail) running on dedicated queues concurrently with Frame N+1's head lists:
//! - [`VaSpans`] tracks sorted, coalesced GPU VA intervals (plus dual-span
//!   [`FrameArenaSpans`] safety across 2 GiB window boundaries).
//! - [`EndLedger`] records Frame N's tail touches and decides whether each Frame N+1
//!   list may [`OverlapDecision::RunConcurrent`], rebind via
//!   [`OverlapDecision::UseTwin`], or must [`OverlapDecision::WaitForEnd`].
//! - [`TwinPlan`] enforces the `16` twin / `128 MiB` room / `16 MiB` single-cap
//!   budget, `depth_plane0_only` for `RAYS`-exclusive targets, `1x1x1x1` mip1 gate
//!   for `late` twins, and off-lock fence-gated deferred retirement.
//! - [`ExposureDefer`] models the 1-frame deferred 16-byte exposure write into a
//!   256-byte owned buffer with immediate bypass on camera cut/reset/warmup.
//! - [`OverlapCounters`] provides Stage 0 active-path & conflict telemetry.

/// Total VRAM budget reserved for cross-frame texture twins (128 MiB).
pub const TWIN_ROOM_BYTES: u64 = 128 << 20;

/// Maximum number of concurrently active texture twins.
pub const TWIN_MAX_COUNT: usize = 16;

/// Maximum byte size allowed for any single texture twin (16 MiB).
pub const TWIN_MAX_SINGLE_BYTES: u64 = 16 << 20;

/// Conservative byte span assumed when a list reports a base VA without a length.
pub const UNSAID_RANGE_BYTES: u64 = 64 << 10;

/// Whole-heap view threshold above which engine heap writes are partitioned away
/// from previous-frame constant pools (16 MiB).
pub const WHOLE_HEAP_VIEW_BYTES: u64 = 16 << 20;

/// Minimum consecutive steady Ray Reconstruction frames before overlap activates.
pub const RR_STEADY_WARMUP_FRAMES: u32 = 8;

/// Shader hash for the 16-byte end-of-frame exposure measurement pass.
pub const EXPOSURE_MEASURE_SHADER_HASH: u64 = 0x3fe8_21a8_916a_4564;

/// Byte size of the exposure measurement payload copied between slots.
pub const EXPOSURE_MEASURE_BYTES: u64 = 16;

/// Byte size of the owned UAV staging buffer backing deferred exposure writes.
pub const EXPOSURE_BUFFER_BYTES: u64 = 256;

/// Logical reader ID reserved for Ray Reconstruction (`RAYS`-exclusive depth plane0).
pub const RAYS_READER_ID: u64 = 1;

/// Number of distinct [`ConflictReason`] histogram buckets.
pub const CONFLICT_REASON_COUNT: usize = 8;

/// Maximum number of un-twinable `(tex_id, program)` pairs cached before stopping retries.
const MAX_BLACKLIST_ENTRIES: usize = 64;

/// How a list accesses a texture resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReadKind {
    /// Shader resource view bound directly to a shader program.
    View(u64),
    /// Bindless descriptor index passed to a shader program as a constant word.
    Word(u64),
    /// Alternate-format view index passed to a shader program (not twin-rebindable).
    Half(u64),
    /// Depth/stencil test attachment read.
    Test,
    /// Texture copy or present read.
    Copy,
    /// Engine-internal untracked work.
    Ours,
}

impl ReadKind {
    /// Shader program identifier when the read belongs to a shader stage.
    #[inline]
    pub const fn program_id(self) -> Option<u64> {
        match self {
            Self::View(p) | Self::Word(p) | Self::Half(p) => Some(p),
            Self::Test | Self::Copy | Self::Ours => None,
        }
    }

    /// True when the descriptor/index binding can be redirected to a twin copy.
    #[inline]
    pub const fn can_rebind_twin(self) -> bool {
        matches!(self, Self::View(_) | Self::Word(_))
    }

    /// True when the read is a pure copy or present read.
    #[inline]
    pub const fn is_copy(self) -> bool {
        matches!(self, Self::Copy)
    }
}

/// Which side of the frame boundary / present a command list executes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListSide {
    /// Inside Frame N's overlapping tail (before present).
    End,
    /// In Frame N+1 after Frame N's overlapping tail was submitted.
    After,
    /// Serial / unrelated queue (no twin binding is valid).
    Neither,
}

/// Half-open GPU virtual address interval `[start, end)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaSpan {
    pub start: u64,
    pub end: u64,
}

impl VaSpan {
    #[inline]
    pub const fn new(start: u64, end: u64) -> Option<Self> {
        if start < end {
            Some(Self { start, end })
        } else {
            None
        }
    }

    #[inline]
    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    #[inline]
    pub const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Sorted, disjoint, coalesced set of half-open GPU VA spans `[start, end)`.
///
/// Adjacent intervals `[a, b)` and `[b, c)` are merged into `[a, c)` so overlap
/// checks run in `O(log N)` binary search (single span) or `O(N + M)` two-pointer
/// sweep (span set vs span set) with zero tree allocations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VaSpans {
    spans: Vec<VaSpan>,
}

impl VaSpans {
    #[inline]
    pub fn new() -> Self {
        Self { spans: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self { spans: Vec::with_capacity(cap) }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.spans.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    #[inline]
    pub fn as_slice(&self) -> &[VaSpan] {
        &self.spans
    }

    /// Inserts `[start, end)`, coalescing any overlapping or adjacent intervals.
    /// Empty or inverted ranges (`start >= end`) are ignored.
    pub fn insert(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let first = self.spans.partition_point(|s| s.end < start);
        let behind = first + self.spans[first..].partition_point(|s| s.start <= end);
        let merged = self.spans[first..behind].iter().fold(
            VaSpan { start, end },
            |acc, s| VaSpan {
                start: acc.start.min(s.start),
                end: acc.end.max(s.end),
            },
        );
        self.spans.splice(first..behind, [merged]);
    }

    /// Inserts a conservative [`UNSAID_RANGE_BYTES`] span when only `base` is known.
    #[inline]
    pub fn insert_unsaid(&mut self, base: u64) {
        if base != 0 {
            self.insert(base, base.saturating_add(UNSAID_RANGE_BYTES));
        }
    }

    /// Returns `true` iff `[start, end)` strictly overlaps any stored span.
    /// Adjacent intervals (`end == s.start` or `start == s.end`) do not overlap.
    #[inline]
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        let idx = self.spans.partition_point(|s| s.end <= start);
        self.spans.get(idx).is_some_and(|s| s.start < end)
    }

    /// Returns the first strictly overlapping sub-range `(ov_start, ov_end)`
    /// between `self` and `other`, or `None` if disjoint/adjacent.
    pub fn first_overlap_spans(&self, other: &Self) -> Option<(u64, u64)> {
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.spans.len() && j < other.spans.len() {
            let a = self.spans[i];
            let b = other.spans[j];
            if a.end <= b.start {
                i += 1;
            } else if b.end <= a.start {
                j += 1;
            } else {
                return Some((a.start.max(b.start), a.end.min(b.end)));
            }
        }
        None
    }

    /// Returns `true` iff any span in `self` strictly overlaps any span in `other`.
    #[inline]
    pub fn overlaps_spans(&self, other: &Self) -> bool {
        self.first_overlap_spans(other).is_some()
    }

    /// Returns the first strictly overlapping sub-range `(ov_start, ov_end)`
    /// where `self`'s span is narrower than `wide_threshold` (excluding
    /// whole-heap `WIDE = 16 MiB` shader views), or `None` if none overlap.
    pub fn first_overlap_narrow_spans(&self, other: &Self, wide_threshold: u64) -> Option<(u64, u64)> {
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.spans.len() && j < other.spans.len() {
            let a = self.spans[i];
            if a.len() >= wide_threshold {
                i += 1;
                continue;
            }
            let b = other.spans[j];
            if a.end <= b.start {
                i += 1;
            } else if b.end <= a.start {
                j += 1;
            } else {
                return Some((a.start.max(b.start), a.end.min(b.end)));
            }
        }
        None
    }

    /// Returns `true` iff any span in `self` narrower than `wide_threshold`
    /// (excluding whole-heap `WIDE = 16 MiB` shader views) strictly overlaps
    /// any span in `other`.
    #[inline]
    pub fn overlaps_narrow_spans(&self, other: &Self, wide_threshold: u64) -> bool {
        self.first_overlap_narrow_spans(other, wide_threshold).is_some()
    }

    /// Merges all intervals from `other` into `self` while preserving sorted,
    /// disjoint, non-adjacent coalescing.
    pub fn merge(&mut self, other: &Self) {
        if other.spans.is_empty() {
            return;
        }
        if self.spans.is_empty() {
            self.spans.extend_from_slice(&other.spans);
            return;
        }
        let mut merged: Vec<VaSpan> = Vec::with_capacity(self.spans.len() + other.spans.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.spans.len() || j < other.spans.len() {
            let next = match (self.spans.get(i), other.spans.get(j)) {
                (Some(&a), Some(&b)) => {
                    if a.start <= b.start {
                        i += 1;
                        a
                    } else {
                        j += 1;
                        b
                    }
                }
                (Some(&a), None) => {
                    i += 1;
                    a
                }
                (None, Some(&b)) => {
                    j += 1;
                    b
                }
                (None, None) => break,
            };
            if let Some(last) = merged.last_mut()
                && next.start <= last.end
            {
                last.end = last.end.max(next.end);
            } else {
                merged.push(next);
            }
        }
        self.spans = merged;
    }

    /// Removes an exact span `[start, end)` if present, or splits/trims any
    /// stored interval overlapping `[start, end)`.
    pub fn subtract(&mut self, start: u64, end: u64) {
        if start >= end || self.spans.is_empty() {
            return;
        }
        let first = self.spans.partition_point(|s| s.end <= start);
        let behind = first + self.spans[first..].partition_point(|s| s.start < end);
        if first == behind {
            return;
        }
        let mut replacement = [VaSpan::default(); 2];
        let mut rep_len = 0usize;
        let head = self.spans[first];
        if head.start < start {
            replacement[rep_len] = VaSpan { start: head.start, end: start };
            rep_len += 1;
        }
        let tail = self.spans[behind - 1];
        if tail.end > end {
            replacement[rep_len] = VaSpan { start: end, end: tail.end };
            rep_len += 1;
        }
        self.spans.splice(first..behind, replacement[..rep_len].iter().copied());
    }
}

/// Frame-data arena descriptor spanning one or two contiguous GPU VA windows.
///
/// Handles arenas split across 2 GiB VA window boundaries so `offset_of` and
/// `hits_few_turn_heap` never alias or misclassify the second segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameArenaSpans {
    pub first_va: u64,
    pub first_len: u64,
    pub second_va: u64,
    pub second_len: u64,
    pub pages_end: u64,
    pub few_turn_end: u64,
    pub three_turns: bool,
}

impl FrameArenaSpans {
    pub const fn new(
        first_va: u64,
        first_len: u64,
        second_va: u64,
        second_len: u64,
        pages_end: u64,
        read_end: u64,
        three_turns: bool,
    ) -> Self {
        let total = first_len.saturating_add(second_len);
        let few_turn_end = if three_turns { read_end } else { total };
        Self {
            first_va,
            first_len,
            second_va,
            second_len,
            pages_end,
            few_turn_end,
            three_turns,
        }
    }

    /// Logical byte offset inside the arena if `va` falls in either span.
    #[inline]
    pub const fn offset_of(&self, va: u64) -> Option<u64> {
        if self.first_len != 0 {
            let off = va.wrapping_sub(self.first_va);
            if off < self.first_len {
                return Some(off);
            }
        }
        if self.second_len != 0 {
            let off = va.wrapping_sub(self.second_va);
            if off < self.second_len {
                return Some(self.first_len.saturating_add(off));
            }
        }
        None
    }

    /// True when `va` lies inside either recorded arena span.
    #[inline]
    pub const fn contains_va(&self, va: u64) -> bool {
        self.offset_of(va).is_some()
    }

    /// True when `[va, va + len)` lies completely within one arena span.
    #[inline]
    pub const fn contains_range(&self, va: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        if self.first_len != 0 {
            let off = va.wrapping_sub(self.first_va);
            if off < self.first_len && len <= self.first_len - off {
                return true;
            }
        }
        if self.second_len != 0 {
            let off = va.wrapping_sub(self.second_va);
            if off < self.second_len && len <= self.second_len - off {
                return true;
            }
        }
        false
    }

    /// True when `[va, va + len)` overlaps `[pages_end, few_turn_end)` in either span.
    pub const fn hits_few_turn_heap(&self, va: u64, len: u64) -> bool {
        if len == 0 || self.pages_end >= self.few_turn_end {
            return false;
        }
        let end = va.saturating_add(len);
        if self.first_len != 0 {
            let s_end = self.first_va.saturating_add(self.first_len);
            let ov_start = if va > self.first_va { va } else { self.first_va };
            let ov_end = if end < s_end { end } else { s_end };
            if ov_start < ov_end {
                let off_s = ov_start - self.first_va;
                let off_e = ov_end - self.first_va;
                if off_s < self.few_turn_end && self.pages_end < off_e {
                    return true;
                }
            }
        }
        if self.second_len != 0 {
            let s_end = self.second_va.saturating_add(self.second_len);
            let ov_start = if va > self.second_va { va } else { self.second_va };
            let ov_end = if end < s_end { end } else { s_end };
            if ov_start < ov_end {
                let off_s = self.first_len.saturating_add(ov_start - self.second_va);
                let off_e = self.first_len.saturating_add(ov_end - self.second_va);
                if off_s < self.few_turn_end && self.pages_end < off_e {
                    return true;
                }
            }
        }
        false
    }
}

/// Bitmask tags identifying which list metadata source populated `read_vas`/`written_vas` (`BNT-230b`).
pub const VA_SRC_HELD_SPANS: u8 = 1 << 0;
pub const VA_SRC_WRITES: u8 = 1 << 1;
pub const VA_SRC_COPIES: u8 = 1 << 2;
pub const VA_SRC_CARD_READS: u8 = 1 << 3;
pub const VA_SRC_HELD_RANGES: u8 = 1 << 4;
pub const VA_SRC_COPIES_HELD: u8 = 1 << 5;
pub const VA_SRC_FED_COPY: u8 = 1 << 6;
pub const VA_SRC_OWNED_COPY: u8 = 1 << 7;

/// Diagnostic snapshot of the first VA overlap between [`EndLedger`] and a candidate [`Touch`] (`BNT-230b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaOverlapDiag {
    pub kind: &'static str,
    pub ov_start: u64,
    pub ov_end: u64,
    pub ov_len: u64,
    pub self_r_src: u8,
    pub self_w_src: u8,
    pub next_r_src: u8,
    pub next_w_src: u8,
    pub self_r_cnt: usize,
    pub self_w_cnt: usize,
    pub next_r_cnt: usize,
    pub next_w_cnt: usize,
}

/// Per-command-list summary of resources touched for cross-frame overlap analysis.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Touch {
    /// Textures read by this list and how each was accessed.
    pub read_textures: Vec<(u64, ReadKind)>,
    /// Textures written by this list.
    pub write_textures: Vec<u64>,
    /// Title-memory GPU VA ranges read by this list.
    pub read_vas: VaSpans,
    /// Title-memory GPU VA ranges written by this list.
    pub written_vas: VaSpans,
    /// Source bitmask of metadata sites that populated `read_vas` (`VA_SRC_*`).
    pub va_read_src: u8,
    /// Source bitmask of metadata sites that populated `written_vas` (`VA_SRC_*`).
    pub va_write_src: u8,
    /// True when the list builds, updates, or traces ray-tracing structures.
    pub ray_structures_touched: bool,
    /// True when a shader can read unknown/indirect addresses not listed here.
    pub unsaid_unknown_reads: bool,
    /// True when the list contains only copy (or clock/query) work, no draws/dispatches.
    pub copies_only: bool,
    /// True when the list writes the 16-byte exposure measurement slot.
    pub wrote_exposure: bool,
    /// Twin SRV overrides bound into this list as `(tex_id, twin_slot)`.
    pub twin_overrides: Vec<(u64, u32)>,
    /// Active shader program hash (0 when none / copy-only).
    pub program: u64,
    /// True when the list contains untracked engine-internal work.
    pub has_ours: bool,
    /// True when the list records GPU clock timestamps or readback queries.
    pub asks_clock_or_query: bool,
    /// True when the list wrote into frame-owned arena memory.
    pub wrote_frame_own: bool,
    /// True when the list copied out of frame-owned arena memory without a shader.
    pub copied_frame_own: bool,
    /// True when the list accessed frame heaps with fewer turns than in-flight frames.
    pub touched_few_turn_heaps: bool,
    /// Twin slots snapshotted immediately before this tail list.
    pub copied_twin_slots: Vec<u32>,
}

impl Touch {
    pub fn clear(&mut self) {
        self.read_textures.clear();
        self.write_textures.clear();
        self.read_vas.clear();
        self.written_vas.clear();
        self.va_read_src = 0;
        self.va_write_src = 0;
        self.ray_structures_touched = false;
        self.unsaid_unknown_reads = false;
        self.copies_only = false;
        self.wrote_exposure = false;
        self.twin_overrides.clear();
        self.program = 0;
        self.has_ours = false;
        self.asks_clock_or_query = false;
        self.wrote_frame_own = false;
        self.copied_frame_own = false;
        self.touched_few_turn_heaps = false;
        self.copied_twin_slots.clear();
    }

    pub fn record_read_tex(&mut self, tex_id: u64, kind: ReadKind) {
        if !self.read_textures.ends_with(&[(tex_id, kind)]) {
            self.read_textures.push((tex_id, kind));
        }
    }

    pub fn record_write_tex(&mut self, tex_id: u64) {
        if !self.write_textures.contains(&tex_id) {
            self.write_textures.push(tex_id);
        }
    }

    /// Records a GPU VA access, partitioning frame-arena memory safely across
    /// dual 2 GiB window spans. A zero `len` records a conservative
    /// [`UNSAID_RANGE_BYTES`] interval.
    pub fn record_va(&mut self, va: u64, len: u64, written: bool, arena: Option<&FrameArenaSpans>) {
        if va == 0 {
            return;
        }
        let eff_len = if len == 0 { UNSAID_RANGE_BYTES } else { len };
        if let Some(a) = arena {
            if a.hits_few_turn_heap(va, eff_len) {
                self.touched_few_turn_heaps = true;
            }
            if a.contains_range(va, eff_len) {
                self.wrote_frame_own |= written;
                self.copied_frame_own |= !written && self.program == 0;
                return;
            }
            if a.contains_va(va) {
                // Range starts inside the arena and spills past it: mark frame-own
                // flags AND keep the spilled tail tracked in `read_vas`/`written_vas`.
                self.wrote_frame_own |= written;
                self.copied_frame_own |= !written && self.program == 0;
            }
        }
        let end = va.saturating_add(eff_len);
        if written {
            self.written_vas.insert(va, end);
        } else if self.program != 0 && eff_len >= WHOLE_HEAP_VIEW_BYTES {
            // Whole-heap shader view (>= 16 MiB `WIDE`): partitioned away from
            // previous-frame constant pools so early Frame N+1 draws do not
            // falsely serialize on Frame N's tail heap writes.
        } else {
            self.read_vas.insert(va, end);
        }
    }

    /// Removes a deferred exposure write VA from `written_vas` once redirected
    /// into [`ExposureDefer`]'s owned 256-byte staging buffer.
    #[inline]
    pub fn clear_deferred_exposure_va(&mut self, va: u64) {
        if va != 0 {
            self.written_vas.subtract(va, va.saturating_add(EXPOSURE_MEASURE_BYTES));
        }
    }

    /// True when this list executes strictly plain copy (or clock/query) work.
    #[inline]
    pub fn is_plain_copy(&self) -> bool {
        self.copies_only
            && !self.has_ours
            && !self.unsaid_unknown_reads
            && !self.ray_structures_touched
            && !self.wrote_exposure
            && self.write_textures.is_empty()
            && self.twin_overrides.is_empty()
            && self.read_textures.iter().all(|(_, k)| k.is_copy())
    }
}

/// Reason a Frame N+1 list cannot safely run concurrently with Frame N's tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConflictReason {
    /// Frame N+1 writes a texture that Frame N's tail reads (or both write it).
    TextureWriteRead,
    /// Frame N+1 reads a texture that Frame N's tail writes.
    TextureReadWrite,
    /// Overlapping GPU virtual address ranges (RAW, WAR, or WAW).
    VaOverlap,
    /// Ray-tracing acceleration structure access on both sides.
    RayStructure,
    /// Missing/untracked metadata forces conservative serialization.
    UnsaidConservative,
    /// Un-deferred 16-byte exposure slot hazard.
    ExposureHazard,
    /// Conflict would be twin-resolvable, but twin count/room/single cap is full.
    NoBudgetForTwin,
    /// Warmup (`rr_steady_frames < 8`), camera cut, resize, or gate block.
    WarmupOrCutOrResize,
}

impl ConflictReason {
    pub const ALL: [Self; CONFLICT_REASON_COUNT] = [
        Self::TextureWriteRead,
        Self::TextureReadWrite,
        Self::VaOverlap,
        Self::RayStructure,
        Self::UnsaidConservative,
        Self::ExposureHazard,
        Self::NoBudgetForTwin,
        Self::WarmupOrCutOrResize,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::TextureWriteRead => 0,
            Self::TextureReadWrite => 1,
            Self::VaOverlap => 2,
            Self::RayStructure => 3,
            Self::UnsaidConservative => 4,
            Self::ExposureHazard => 5,
            Self::NoBudgetForTwin => 6,
            Self::WarmupOrCutOrResize => 7,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TextureWriteRead => "tex_wr",
            Self::TextureReadWrite => "tex_rw",
            Self::VaOverlap => "va",
            Self::RayStructure => "rt",
            Self::UnsaidConservative => "unsaid",
            Self::ExposureHazard => "exposure",
            Self::NoBudgetForTwin => "twin_budget",
            Self::WarmupOrCutOrResize => "gate",
        }
    }
}

/// Detailed conflict entry reported by [`EndLedger::collect_conflicts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlapConflict {
    pub reason: ConflictReason,
    pub tex_id: u64,
    pub reader: ReadKind,
    pub late_twin_candidate: bool,
}

/// Concrete twin binding returned by [`OverlapDecision::UseTwin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwinBinding {
    pub tex_id: u64,
    pub twin_slot: u32,
    pub generation: u64,
    pub program: u64,
    pub late: bool,
    pub depth_plane0_only: bool,
}

/// Scheduler verdict for a Frame N+1 list checked against Frame N's [`EndLedger`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OverlapDecision {
    RunConcurrent,
    WaitForEnd(ConflictReason),
    UseTwin(Vec<TwinBinding>),
}

/// Record describing a stale twin SRV that must be rebound to its live texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaleTwinRestore {
    pub tex_id: u64,
    pub twin_slot: u32,
    pub side: ListSide,
    pub reason: &'static str,
}

/// Resource specification used to register a texture twin inside [`TwinPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwinSpec {
    pub tex_id: u64,
    pub byte_size: u64,
    pub width: u32,
    pub height: u32,
    pub depth_or_array: u16,
    pub mip_levels: u16,
    pub sample_count: u32,
    pub is_buffer: bool,
    pub is_depth: bool,
    pub total_planes: u32,
    pub late: bool,
    pub reader_program: u64,
}

/// Public snapshot of an active twin entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwinEntry {
    pub slot: u32,
    pub generation: u64,
    pub tex_id: u64,
    pub byte_size: u64,
    pub late: bool,
    pub depth_plane0_only: bool,
    pub planes_to_copy: u32,
    pub rays_exclusive: bool,
}

/// Why [`TwinPlan::register`] declined to allocate a twin for a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwinRejectReason {
    AlreadyOppositeSide,
    UnsupportedResourceKind,
    LateNotSingleTexel,
    ExceedsSingleSizeCap,
    ExceedsCountCap,
    ExceedsRoomBudget,
}

/// Deferred retirement record held until the GPU fence reaches `retired_at_fence`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetiredTwin {
    pub slot: u32,
    pub tex_id: u64,
    pub generation: u64,
    pub byte_size: u64,
    pub retired_at_fence: u64,
}

#[derive(Clone, Copy, Debug)]
struct TwinRecord {
    entry: TwinEntry,
    is_depth: bool,
    total_planes: u32,
}

/// Tracks learned blocking targets, twin budgets (`16` / `128 MiB` / `16 MiB` max),
/// `RAYS`-exclusive depth-plane0 optimization, `1x1x1x1` late-twin gating, and
/// off-lock fence-gated deferred retirement.
#[derive(Clone, Debug)]
pub struct TwinPlan {
    records: Vec<TwinRecord>,
    readers: Vec<(u64, u64)>,
    pending_learns: Vec<(u64, u64, bool)>,
    blacklist: Vec<(u64, u64)>,
    retired: Vec<RetiredTwin>,
    active_bytes: u64,
    next_slot: u32,
    generation: u64,
}

impl Default for TwinPlan {
    fn default() -> Self {
        Self::new()
    }
}

impl TwinPlan {
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
            readers: Vec::new(),
            pending_learns: Vec::new(),
            blacklist: Vec::new(),
            retired: Vec::new(),
            active_bytes: 0,
            next_slot: 1,
            generation: 1,
        }
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn active_bytes(&self) -> u64 {
        self.active_bytes
    }

    #[inline]
    pub fn pending_retire_count(&self) -> usize {
        self.retired.len()
    }

    #[inline]
    pub fn pending_retire_bytes(&self) -> u64 {
        self.retired.iter().fold(0u64, |acc, r| acc.saturating_add(r.byte_size))
    }

    #[inline]
    pub fn pending_learn_count(&self) -> usize {
        self.pending_learns.len()
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn active_entries(&self) -> Vec<TwinEntry> {
        self.records.iter().map(|r| r.entry).collect()
    }

    pub fn get_by_slot(&self, slot: u32) -> Option<TwinEntry> {
        self.records.iter().find(|r| r.entry.slot == slot).map(|r| r.entry)
    }

    pub fn find_by_tex(&self, tex_id: u64) -> Option<TwinEntry> {
        self.records.iter().find(|r| r.entry.tex_id == tex_id).map(|r| r.entry)
    }

    pub fn find_for_reader(&self, tex_id: u64, program: u64) -> Option<TwinEntry> {
        if !self.readers.contains(&(tex_id, program)) {
            return None;
        }
        self.find_by_tex(tex_id)
    }

    pub fn is_blacklisted(&self, tex_id: u64, program: u64) -> bool {
        self.blacklist.contains(&(tex_id, program))
    }

    /// True iff `tex_id` has at least one registered reader and all are `RAYS_READER_ID`.
    pub fn is_rays_exclusive(&self, tex_id: u64) -> bool {
        let mut saw_any = false;
        for &(id, prog) in &self.readers {
            if id == tex_id {
                saw_any = true;
                if prog != RAYS_READER_ID {
                    return false;
                }
            }
        }
        saw_any
    }

    pub fn clear_blacklist(&mut self) {
        self.blacklist.clear();
    }

    /// Records twin-eligible blocking conflicts from Frame N for allocation on Frame N+1.
    /// Returns the number of newly queued `(tex_id, program, late)` learns.
    /// If any conflict is non-twinable (e.g. `UnsaidConservative`, `VaOverlap`, `Test`, `Copy`,
    /// `Ours`, `RayStructure`, `ExposureHazard`), learns nothing for this batch.
    pub fn learn_conflicts(&mut self, conflicts: &[OverlapConflict]) -> usize {
        if conflicts.is_empty() {
            return 0;
        }
        let mut batch: Vec<(u64, u64, bool)> = Vec::with_capacity(conflicts.len());
        for c in conflicts {
            let item = match (c.reason, c.reader) {
                (ConflictReason::TextureWriteRead, ReadKind::View(prog) | ReadKind::Word(prog)) => {
                    (c.tex_id, prog, false)
                }
                (ConflictReason::TextureReadWrite, ReadKind::View(prog))
                    if c.late_twin_candidate =>
                {
                    (c.tex_id, prog, true)
                }
                _ => return 0,
            };
            if self.is_blacklisted(item.0, item.1) {
                return 0;
            }
            if !batch.contains(&item) {
                batch.push(item);
            }
        }
        let mut added = 0usize;
        for item in batch {
            if self.find_for_reader(item.0, item.1).is_some_and(|e| e.late == item.2) {
                continue;
            }
            if !self.pending_learns.contains(&item) {
                self.pending_learns.push(item);
                added += 1;
            }
        }
        added
    }

    /// Drains learned `(tex_id, program, late)` targets queued during Frame N.
    pub fn take_pending_learns(&mut self) -> Vec<(u64, u64, bool)> {
        std::mem::take(&mut self.pending_learns)
    }

    /// Registers a twin (or attaches an additional reader to an existing twin on the
    /// same side), enforcing single/count/room caps and plane0/single-texel rules.
    pub fn register(&mut self, spec: TwinSpec) -> Result<TwinEntry, TwinRejectReason> {
        if let Some(idx) = self.records.iter().position(|r| r.entry.tex_id == spec.tex_id) {
            if self.records[idx].entry.late != spec.late {
                self.note_blacklist(spec.tex_id, spec.reader_program);
                return Err(TwinRejectReason::AlreadyOppositeSide);
            }
            let added_reader = if !self.readers.contains(&(spec.tex_id, spec.reader_program)) {
                self.readers.push((spec.tex_id, spec.reader_program));
                true
            } else {
                false
            };
            if added_reader {
                let rays_exclusive = self.is_rays_exclusive(spec.tex_id);
                let rec = &mut self.records[idx];
                rec.entry.rays_exclusive = rays_exclusive;
                rec.entry.depth_plane0_only = rec.is_depth && rays_exclusive;
                rec.entry.planes_to_copy = if rec.entry.depth_plane0_only {
                    1
                } else {
                    rec.total_planes.max(1)
                };
                self.generation = self.generation.saturating_add(1);
                rec.entry.generation = self.generation;
            }
            return Ok(self.records[idx].entry);
        }

        if spec.is_buffer || spec.sample_count != 1 || spec.byte_size == 0 {
            self.note_blacklist(spec.tex_id, spec.reader_program);
            return Err(TwinRejectReason::UnsupportedResourceKind);
        }
        if spec.late && (spec.width, spec.height, spec.depth_or_array, spec.mip_levels) != (1, 1, 1, 1) {
            self.note_blacklist(spec.tex_id, spec.reader_program);
            return Err(TwinRejectReason::LateNotSingleTexel);
        }
        if spec.byte_size > TWIN_MAX_SINGLE_BYTES {
            self.note_blacklist(spec.tex_id, spec.reader_program);
            return Err(TwinRejectReason::ExceedsSingleSizeCap);
        }
        if self.records.len() >= TWIN_MAX_COUNT {
            self.note_blacklist(spec.tex_id, spec.reader_program);
            return Err(TwinRejectReason::ExceedsCountCap);
        }
        if self.active_bytes.saturating_add(spec.byte_size) > TWIN_ROOM_BYTES {
            self.note_blacklist(spec.tex_id, spec.reader_program);
            return Err(TwinRejectReason::ExceedsRoomBudget);
        }

        let slot = self.next_slot;
        self.next_slot = self.next_slot.wrapping_add(1).max(1);
        self.generation = self.generation.saturating_add(1);
        self.readers.push((spec.tex_id, spec.reader_program));
        let rays_exclusive = self.is_rays_exclusive(spec.tex_id);
        let depth_plane0_only = spec.is_depth && rays_exclusive;
        let total_planes = spec.total_planes.max(1);
        let planes_to_copy = if depth_plane0_only { 1 } else { total_planes };
        let entry = TwinEntry {
            slot,
            generation: self.generation,
            tex_id: spec.tex_id,
            byte_size: spec.byte_size,
            late: spec.late,
            depth_plane0_only,
            planes_to_copy,
            rays_exclusive,
        };
        self.records.push(TwinRecord {
            entry,
            is_depth: spec.is_depth,
            total_planes,
        });
        self.active_bytes = self.active_bytes.saturating_add(spec.byte_size);
        Ok(entry)
    }

    /// Frame N+1 allocation pass: drains `pending_learns` and registers each
    /// target resolved by `resolve`. Returns `(registered_or_matched, rejected)`.
    pub fn register_learned(
        &mut self,
        mut resolve: impl FnMut(u64, u64, bool) -> Option<TwinSpec>,
    ) -> (usize, usize) {
        let learns = self.take_pending_learns();
        let (mut ok, mut rejected) = (0usize, 0usize);
        for (tex_id, program, late) in learns {
            let Some(mut spec) = resolve(tex_id, program, late) else {
                rejected += 1;
                continue;
            };
            spec.tex_id = tex_id;
            spec.reader_program = program;
            spec.late = late;
            if self.register(spec).is_ok() {
                ok += 1;
            } else {
                rejected += 1;
            }
        }
        (ok, rejected)
    }

    /// Removes `tex_id` from active lookups and schedules its retirement behind
    /// `fence`. The twin must stay alive until [`Self::drain_completed`] returns it.
    pub fn retire_after_fence(&mut self, tex_id: u64, fence: u64) -> Option<RetiredTwin> {
        let idx = self.records.iter().position(|r| r.entry.tex_id == tex_id)?;
        let rec = self.records.swap_remove(idx);
        self.readers.retain(|&(id, _)| id != tex_id);
        self.active_bytes = self.active_bytes.saturating_sub(rec.entry.byte_size);
        self.generation = self.generation.saturating_add(1);
        let retired = RetiredTwin {
            slot: rec.entry.slot,
            tex_id: rec.entry.tex_id,
            generation: rec.entry.generation,
            byte_size: rec.entry.byte_size,
            retired_at_fence: fence,
        };
        self.retired.push(retired);
        Some(retired)
    }

    /// Schedules all active twins for deferred retirement behind `fence`.
    pub fn retire_all_after_fence(&mut self, fence: u64) -> usize {
        let count = self.records.len();
        if count == 0 {
            return 0;
        }
        for rec in self.records.drain(..) {
            self.retired.push(RetiredTwin {
                slot: rec.entry.slot,
                tex_id: rec.entry.tex_id,
                generation: rec.entry.generation,
                byte_size: rec.entry.byte_size,
                retired_at_fence: fence,
            });
        }
        self.readers.clear();
        self.active_bytes = 0;
        self.generation = self.generation.saturating_add(1);
        count
    }

    /// Returns all retired twins whose fence has landed (`retired_at_fence <= completed_fence`).
    /// Callers MUST drop the underlying GPU resources after releasing any registry lock.
    pub fn drain_completed(&mut self, completed_fence: u64) -> Vec<RetiredTwin> {
        let mut ready = Vec::new();
        let mut i = 0usize;
        while i < self.retired.len() {
            if self.retired[i].retired_at_fence <= completed_fence {
                ready.push(self.retired.swap_remove(i));
            } else {
                i += 1;
            }
        }
        ready
    }

    fn note_blacklist(&mut self, tex_id: u64, program: u64) {
        if self.blacklist.len() < MAX_BLACKLIST_ENTRIES && !self.blacklist.contains(&(tex_id, program)) {
            self.blacklist.push((tex_id, program));
        }
    }
}

/// Origin bitmask for `EndLedger` texture entries (`BNT-230` diagnostics).
pub const TAIL_ORIGIN_UNKNOWN: u8 = 0;
pub const TAIL_ORIGIN_RR_EVAL: u8 = 1;
pub const TAIL_ORIGIN_POSTFX: u8 = 2;

fn format_tail_origin(bits: u8) -> &'static str {
    match bits {
        TAIL_ORIGIN_RR_EVAL => "rr_eval",
        TAIL_ORIGIN_POSTFX => "postfx",
        3 => "rr_eval+postfx",
        _ => "unknown",
    }
}

/// Ledger recording what Frame N's tail lists read and wrote for overlap checks
/// against Frame N+1 head lists and Frame N+2 early start gating.
#[derive(Clone, Debug, Default)]
pub struct EndLedger {
    reads: Vec<(u64, Vec<ReadKind>)>,
    writes: Vec<u64>,
    read_origins: Vec<(u64, u8)>,
    write_origins: Vec<(u64, u8)>,
    tail_lists_n: u32,
    read_vas: VaSpans,
    written_vas: VaSpans,
    va_read_src: u8,
    va_write_src: u8,
    ray_structures_touched: bool,
    unsaid: bool,
    wrote_exposure: bool,
    wrote_frame_own: bool,
    touched_few_turn_heaps: bool,
    hands_over_to_cpu: bool,
    copied_twin_slots: Vec<u32>,
    written_since_end: Vec<u64>,
    last_end_textures: Vec<u64>,
    spare_readers: Vec<Vec<ReadKind>>,
}

impl EndLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all per-frame state while preserving allocated scratch capacity.
    pub fn begin(&mut self) {
        for (_, mut readers) in self.reads.drain(..) {
            readers.clear();
            self.spare_readers.push(readers);
        }
        self.writes.clear();
        self.read_origins.clear();
        self.write_origins.clear();
        self.tail_lists_n = 0;
        self.read_vas.clear();
        self.written_vas.clear();
        self.va_read_src = 0;
        self.va_write_src = 0;
        self.ray_structures_touched = false;
        self.unsaid = false;
        self.wrote_exposure = false;
        self.wrote_frame_own = false;
        self.touched_few_turn_heaps = false;
        self.hands_over_to_cpu = false;
        self.copied_twin_slots.clear();
        self.written_since_end.clear();
    }

    /// Records twin slots snapshotted immediately before this tail started.
    pub fn record_copied_twins(&mut self, slots: &[u32]) {
        for &slot in slots {
            if !self.copied_twin_slots.contains(&slot) {
                self.copied_twin_slots.push(slot);
            }
        }
    }

    /// Marks the current tail conservative because an unknown/untracked list ran.
    pub fn add_unsaid_tail_list(&mut self) {
        self.unsaid = true;
        self.tail_lists_n = self.tail_lists_n.saturating_add(1);
    }

    /// Merges one tail command list's [`Touch`] into this ledger.
    pub fn add_tail_list(&mut self, touch: &Touch) {
        self.add_tail_list_with_origin(touch, TAIL_ORIGIN_UNKNOWN);
    }

    /// Merges one tail command list's [`Touch`] into this ledger, tagging origin bits
    /// (`TAIL_ORIGIN_RR_EVAL` / `TAIL_ORIGIN_POSTFX`) for `WR_N` / `RW_N` diagnostics.
    pub fn add_tail_list_with_origin(&mut self, touch: &Touch, origin: u8) {
        self.tail_lists_n = self.tail_lists_n.saturating_add(1);
        if touch.unsaid_unknown_reads {
            self.unsaid = true;
            return;
        }
        for &(tex_id, kind) in &touch.read_textures {
            self.record_read(tex_id, kind);
            if origin != TAIL_ORIGIN_UNKNOWN {
                Self::record_origin(&mut self.read_origins, tex_id, origin);
            }
        }
        for &tex_id in &touch.write_textures {
            if !self.writes.contains(&tex_id) {
                self.writes.push(tex_id);
            }
            if origin != TAIL_ORIGIN_UNKNOWN {
                Self::record_origin(&mut self.write_origins, tex_id, origin);
            }
        }
        self.read_vas.merge(&touch.read_vas);
        self.written_vas.merge(&touch.written_vas);
        self.va_read_src |= touch.va_read_src;
        self.va_write_src |= touch.va_write_src;
        self.ray_structures_touched |= touch.ray_structures_touched;
        self.wrote_exposure |= touch.wrote_exposure;
        self.wrote_frame_own |= touch.wrote_frame_own;
        self.touched_few_turn_heaps |= touch.touched_few_turn_heaps;
        self.hands_over_to_cpu |= touch.asks_clock_or_query;
        if !touch.copied_twin_slots.is_empty() {
            self.record_copied_twins(&touch.copied_twin_slots);
        }
    }

    fn record_origin(table: &mut Vec<(u64, u8)>, tex_id: u64, origin: u8) {
        if let Some((_, bits)) = table.iter_mut().find(|(id, _)| *id == tex_id) {
            *bits |= origin;
        } else {
            table.push((tex_id, origin));
        }
    }

    #[inline]
    pub fn tail_lists_n(&self) -> u32 {
        self.tail_lists_n
    }

    #[inline]
    pub fn reads_len(&self) -> usize {
        self.reads.len()
    }

    #[inline]
    pub fn writes_len(&self) -> usize {
        self.writes.len()
    }

    pub fn read_origin_of(&self, tex_id: u64) -> &'static str {
        let bits = self
            .read_origins
            .iter()
            .find(|(id, _)| *id == tex_id)
            .map(|&(_, b)| b)
            .unwrap_or(TAIL_ORIGIN_UNKNOWN);
        format_tail_origin(bits)
    }

    pub fn write_origin_of(&self, tex_id: u64) -> &'static str {
        let bits = self
            .write_origins
            .iter()
            .find(|(id, _)| *id == tex_id)
            .map(|&(_, b)| b)
            .unwrap_or(TAIL_ORIGIN_UNKNOWN);
        format_tail_origin(bits)
    }

    /// Records swap-chain/present texture reads and refreshes `last_end_textures`.
    pub fn finalize_end(&mut self, present_reads: &[u64]) {
        self.last_end_textures.clear();
        for (tex_id, readers) in &self.reads {
            if readers.iter().any(|r| !r.is_copy()) {
                self.last_end_textures.push(*tex_id);
            }
        }
        self.last_end_textures.extend_from_slice(self.writes.as_slice());
        self.last_end_textures.sort_unstable();
        self.last_end_textures.dedup();
        for &tex_id in present_reads {
            self.record_read(tex_id, ReadKind::Copy);
        }
    }

    /// Sorted, deduplicated texture IDs touched (non-copy-read or written) by the last tail.
    #[inline]
    pub fn last_end_textures(&self) -> &[u64] {
        &self.last_end_textures
    }

    /// Splits `items` into `(not_touched_by_last_end, touched_by_last_end)` preserving order.
    pub fn partition_for_end<T>(&self, items: Vec<T>, id: impl Fn(&T) -> u64) -> (Vec<T>, Vec<T>) {
        let mut front = Vec::with_capacity(items.len());
        let mut back = Vec::new();
        for item in items {
            if self.last_end_textures.binary_search(&id(&item)).is_ok() {
                back.push(item);
            } else {
                front.push(item);
            }
        }
        (front, back)
    }

    /// Records textures written after Frame N's tail finished so stale `late` twins
    /// are detected by [`Self::sorts_out`] and [`Self::check_next_frame_list`].
    pub fn record_post_end_write(&mut self, touch: &Touch) {
        for &tex_id in &touch.write_textures {
            if !self.written_since_end.contains(&tex_id) {
                self.written_since_end.push(tex_id);
            }
        }
    }

    #[inline]
    pub fn is_unsaid(&self) -> bool {
        self.unsaid
    }

    /// True when Frame N+2 may safely begin while Frame N's tail is still executing:
    /// the tail is fully tracked and touches no few-turn frame heaps, CPU readback
    /// clocks/queries, or ray-tracing structures.
    #[inline]
    pub fn is_apart(&self) -> bool {
        !self.unsaid
            && !self.touched_few_turn_heaps
            && !self.hands_over_to_cpu
            && !self.ray_structures_touched
    }

    /// True when `next` is a pure non-conflicting copy (or standalone clock query)
    /// that can be hoisted ahead of Frame N's tail.
    pub fn leaves_alone(&self, next: &Touch) -> bool {
        if self.unsaid || !next.is_plain_copy() {
            return false;
        }
        let has_copies = !next.read_textures.is_empty() || !next.read_vas.is_empty();
        if next.asks_clock_or_query && has_copies {
            return false;
        }
        if !next.asks_clock_or_query && !has_copies {
            return false;
        }
        if self.wrote_frame_own && next.copied_frame_own {
            return false;
        }
        if next
            .read_textures
            .iter()
            .any(|&(tex_id, _)| self.writes.contains(&tex_id) || self.has_read(tex_id))
        {
            return false;
        }
        if next.write_textures.iter().any(|tex_id| self.writes.contains(tex_id) || self.has_read(*tex_id)) {
            return false;
        }
        !(self.written_vas.overlaps_spans(&next.read_vas)
            || self.read_vas.overlaps_spans(&next.written_vas)
            || self.written_vas.overlaps_spans(&next.written_vas))
    }

    /// Returns a diagnostic snapshot of the first VA overlap between this tail
    /// ledger and Frame N+1's `next` list, matching [`Self::collect_conflicts`] order.
    #[inline]
    pub fn va_overlap_diag(&self, next: &Touch) -> Option<VaOverlapDiag> {
        let (kind, (ov_start, ov_end)) =
            if let Some(ov) = next.written_vas.first_overlap_spans(&self.written_vas) {
                ("waw", ov)
            } else if let Some(ov) = next.written_vas.first_overlap_spans(&self.read_vas) {
                ("war", ov)
            } else if let Some(ov) = next
                .read_vas
                .first_overlap_narrow_spans(&self.written_vas, WHOLE_HEAP_VIEW_BYTES)
            {
                ("raw_narrow", ov)
            } else {
                return None;
            };
        Some(VaOverlapDiag {
            kind,
            ov_start,
            ov_end,
            ov_len: ov_end.saturating_sub(ov_start),
            self_r_src: self.va_read_src,
            self_w_src: self.va_write_src,
            next_r_src: next.va_read_src,
            next_w_src: next.va_write_src,
            self_r_cnt: self.read_vas.len(),
            self_w_cnt: self.written_vas.len(),
            next_r_cnt: next.read_vas.len(),
            next_w_cnt: next.written_vas.len(),
        })
    }

    /// Collects all raw conflicts between Frame N's tail and Frame N+1's `next` list.
    pub fn collect_conflicts(&self, next: &Touch) -> Vec<OverlapConflict> {
        let mut out = Vec::new();
        if self.unsaid || next.unsaid_unknown_reads || next.has_ours {
            out.push(OverlapConflict {
                reason: ConflictReason::UnsaidConservative,
                tex_id: 0,
                reader: ReadKind::Ours,
                late_twin_candidate: false,
            });
            return out;
        }
        if self.ray_structures_touched || next.ray_structures_touched {
            out.push(OverlapConflict {
                reason: ConflictReason::RayStructure,
                tex_id: 0,
                reader: ReadKind::Ours,
                late_twin_candidate: false,
            });
        }
        if self.wrote_exposure && next.wrote_exposure {
            out.push(OverlapConflict {
                reason: ConflictReason::ExposureHazard,
                tex_id: 0,
                reader: ReadKind::Ours,
                late_twin_candidate: false,
            });
        }
        for &tex_id in &next.write_textures {
            if self.writes.contains(&tex_id) {
                // WAW on the same texture cannot be resolved by a read twin.
                out.push(OverlapConflict {
                    reason: ConflictReason::TextureWriteRead,
                    tex_id,
                    reader: ReadKind::Ours,
                    late_twin_candidate: false,
                });
            } else if let Some(readers) = self.readers_of(tex_id) {
                for &reader in readers {
                    out.push(OverlapConflict {
                        reason: ConflictReason::TextureWriteRead,
                        tex_id,
                        reader,
                        late_twin_candidate: false,
                    });
                }
            }
        }
        for &(tex_id, reader) in &next.read_textures {
            if self.writes.contains(&tex_id) {
                out.push(OverlapConflict {
                    reason: ConflictReason::TextureReadWrite,
                    tex_id,
                    reader,
                    late_twin_candidate: matches!(reader, ReadKind::View(_)),
                });
            }
        }
        if next.written_vas.overlaps_spans(&self.written_vas)
            || next.written_vas.overlaps_spans(&self.read_vas)
            || next
                .read_vas
                .overlaps_narrow_spans(&self.written_vas, WHOLE_HEAP_VIEW_BYTES)
        {
            out.push(OverlapConflict {
                reason: ConflictReason::VaOverlap,
                tex_id: 0,
                reader: ReadKind::Ours,
                late_twin_candidate: false,
            });
        }
        out
    }

    /// Evaluates whether Frame N+1's `next` list can run concurrently, via active
    /// snapshotted twins, or must wait for Frame N's tail fence.
    pub fn check_next_frame_list(&self, next: &Touch, twins: &TwinPlan) -> OverlapDecision {
        let conflicts = self.collect_conflicts(next);
        if conflicts.is_empty() {
            return OverlapDecision::RunConcurrent;
        }
        let mut bindings = Vec::new();
        for c in &conflicts {
            let Some(prog) = c.reader.program_id() else {
                return OverlapDecision::WaitForEnd(c.reason);
            };
            let want_late = match c.reason {
                ConflictReason::TextureWriteRead if c.reader.can_rebind_twin() => false,
                ConflictReason::TextureReadWrite if c.late_twin_candidate => true,
                _ => return OverlapDecision::WaitForEnd(c.reason),
            };
            if let Some(entry) = twins.find_for_reader(c.tex_id, prog) {
                if entry.late != want_late {
                    return OverlapDecision::WaitForEnd(c.reason);
                }
                if !self.copied_twin_slots.contains(&entry.slot) {
                    return OverlapDecision::WaitForEnd(c.reason);
                }
                if want_late && self.written_since_end.contains(&c.tex_id) {
                    return OverlapDecision::WaitForEnd(c.reason);
                }
                let binding = TwinBinding {
                    tex_id: entry.tex_id,
                    twin_slot: entry.slot,
                    generation: entry.generation,
                    program: prog,
                    late: entry.late,
                    depth_plane0_only: entry.depth_plane0_only,
                };
                if !bindings.contains(&binding) {
                    bindings.push(binding);
                }
            } else if twins.active_count() >= TWIN_MAX_COUNT
                || twins.active_bytes() >= TWIN_ROOM_BYTES
                || twins.is_blacklisted(c.tex_id, prog)
            {
                return OverlapDecision::WaitForEnd(ConflictReason::NoBudgetForTwin);
            } else {
                return OverlapDecision::WaitForEnd(c.reason);
            }
        }
        if bindings.is_empty() {
            OverlapDecision::RunConcurrent
        } else {
            OverlapDecision::UseTwin(bindings)
        }
    }

    /// Validates twin SRV overrides on `touch` for `side`. Any stale, un-snapshotted,
    /// overwritten, or wrong-side override is stripped from `touch.twin_overrides`,
    /// restored as a live [`ReadKind::View`] read, and returned so the GPU layer can
    /// rewrite the SRV back to the original texture.
    pub fn sorts_out(
        &self,
        touch: &mut Touch,
        twins: &TwinPlan,
        side: ListSide,
    ) -> Vec<StaleTwinRestore> {
        let mut restored = Vec::new();
        let overrides = std::mem::take(&mut touch.twin_overrides);
        let mut kept = Vec::with_capacity(overrides.len());
        let program = touch.program;
        let writes = touch.write_textures.clone();
        for (tex_id, twin_slot) in overrides {
            let reason = match twins.get_by_slot(twin_slot) {
                None => Some("missing_twin"),
                Some(entry) if entry.tex_id != tex_id => Some("slot_tex_mismatch"),
                Some(_) if !self.copied_twin_slots.contains(&twin_slot) => Some("not_snapshotted"),
                Some(_) if writes.contains(&tex_id) => Some("list_also_writes"),
                Some(entry) => match side {
                    ListSide::End if entry.late => Some("wrong_side_end_late"),
                    ListSide::End if self.writes.contains(&tex_id) => Some("tail_wrote_texture"),
                    ListSide::After if !entry.late => Some("wrong_side_after_early"),
                    ListSide::After if self.written_since_end.contains(&tex_id) => {
                        Some("overwritten_since_end")
                    }
                    ListSide::Neither => Some("no_overlap_side"),
                    ListSide::End | ListSide::After => None,
                },
            };
            if let Some(why) = reason {
                touch.record_read_tex(tex_id, ReadKind::View(program));
                restored.push(StaleTwinRestore {
                    tex_id,
                    twin_slot,
                    side,
                    reason: why,
                });
            } else {
                kept.push((tex_id, twin_slot));
            }
        }
        touch.twin_overrides = kept;
        restored
    }

    fn record_read(&mut self, tex_id: u64, kind: ReadKind) {
        if let Some((_, readers)) = self.reads.iter_mut().find(|(id, _)| *id == tex_id) {
            if !readers.contains(&kind) {
                readers.push(kind);
            }
        } else {
            let mut readers = self.spare_readers.pop().unwrap_or_default();
            readers.push(kind);
            self.reads.push((tex_id, readers));
        }
    }

    fn has_read(&self, tex_id: u64) -> bool {
        self.reads.iter().any(|(id, _)| *id == tex_id)
    }

    fn readers_of(&self, tex_id: u64) -> Option<&[ReadKind]> {
        self.reads.iter().find(|(id, _)| *id == tex_id).map(|(_, v)| v.as_slice())
    }
}

/// Plan returned by [`ExposureDefer::before_end`] or [`ExposureDefer::settle`] to copy
/// the staged 16-byte exposure payload into its live title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExposureCopyPlan {
    pub dest_slot: usize,
    pub dest_va: u64,
    pub bytes: u64,
}

/// Write routing decision produced by [`ExposureDefer::plan_write`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExposureWritePlan {
    /// Redirect Frame N's 16-byte exposure write into the 256-byte owned buffer.
    RedirectToOwned {
        target_slot: usize,
        dest_va: u64,
        copy_bytes: u64,
        owned_bytes: u64,
    },
    /// Write directly to the title slot (startup discovery, cut/warmup bypass, or overlap off).
    WriteDirect {
        slot: usize,
        bypassed_due_to_cut_or_warmup: bool,
    },
}

/// 1-frame deferred 16-byte exposure slot state machine.
///
/// Frame N's [`EXPOSURE_MEASURE_SHADER_HASH`] write is redirected into a 256-byte
/// owned UAV buffer so Frame N+1 early draws keep reading the prior exposure without
/// blocking on Frame N's tail. Right before Frame N+1's tail starts, the staged 16
/// bytes copy into the target title slot. Camera cuts, resets, and the first
/// [`RR_STEADY_WARMUP_FRAMES`] RR frames immediately bypass deferral.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExposureDefer {
    known_slots: [Option<u64>; 2],
    latest: usize,
    pending: bool,
    ready_for_end: bool,
}

impl ExposureDefer {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub const fn is_pending(&self) -> bool {
        self.pending
    }

    #[inline]
    pub const fn is_ready_for_end(&self) -> bool {
        self.ready_for_end
    }

    #[inline]
    pub const fn latest_slot(&self) -> usize {
        self.latest
    }

    #[inline]
    pub const fn known_slots(&self) -> [Option<u64>; 2] {
        self.known_slots
    }

    /// Runs immediately before a frame's tail begins. Flushes any previously staged
    /// 16-byte write into its title slot and arms deferral only when overlap is
    /// eligible, both ping-pong slots are known, `!camera_cut`, and warmup finished.
    pub fn before_end(
        &mut self,
        overlap_eligible: bool,
        camera_cut: bool,
        rr_steady_frames: u32,
    ) -> Option<ExposureCopyPlan> {
        self.ready_for_end = false;
        let copy = self.take_pending_copy();
        let warmed = rr_steady_frames >= RR_STEADY_WARMUP_FRAMES;
        if overlap_eligible && !camera_cut && warmed && self.known_slots.iter().all(Option::is_some) {
            self.ready_for_end = true;
        }
        copy
    }

    /// Plans where an [`EXPOSURE_MEASURE_SHADER_HASH`] write to `slot_va` lands.
    /// Never redirects two consecutive writes into the same slot, and immediately
    /// bypasses on camera cut or during the first [`RR_STEADY_WARMUP_FRAMES`] RR frames.
    pub fn plan_write(
        &mut self,
        slot_va: u64,
        camera_cut: bool,
        rr_steady_frames: u32,
    ) -> ExposureWritePlan {
        if camera_cut || rr_steady_frames < RR_STEADY_WARMUP_FRAMES {
            let slot = self.record_direct_write(slot_va);
            return ExposureWritePlan::WriteDirect {
                slot,
                bypassed_due_to_cut_or_warmup: true,
            };
        }
        let other = 1 - self.latest;
        if self.ready_for_end && self.known_slots[other] == Some(slot_va) {
            self.latest = other;
            self.pending = true;
            self.ready_for_end = false;
            return ExposureWritePlan::RedirectToOwned {
                target_slot: other,
                dest_va: slot_va,
                copy_bytes: EXPOSURE_MEASURE_BYTES,
                owned_bytes: EXPOSURE_BUFFER_BYTES,
            };
        }
        let slot = self.record_direct_write(slot_va);
        ExposureWritePlan::WriteDirect {
            slot,
            bypassed_due_to_cut_or_warmup: false,
        }
    }

    /// Records a direct write into `slot_va` (learning slot 0/1 identities).
    pub fn record_direct_write(&mut self, slot_va: u64) -> usize {
        let which = match self.known_slots.iter().position(|&s| s == Some(slot_va)) {
            Some(idx) => idx,
            None => {
                let idx = 1 - self.latest;
                self.known_slots[idx] = Some(slot_va);
                idx
            }
        };
        self.latest = which;
        self.pending = false;
        self.ready_for_end = false;
        which
    }

    /// Flushes any staged 16-byte exposure write immediately (e.g. overlap stopped).
    pub fn settle(&mut self) -> Option<ExposureCopyPlan> {
        self.ready_for_end = false;
        self.take_pending_copy()
    }

    /// Handles a camera cut or reset: flushes any pending prior write before the
    /// cut's direct write and disarms deferral.
    pub fn on_cut_or_reset(&mut self) -> Option<ExposureCopyPlan> {
        self.ready_for_end = false;
        self.take_pending_copy()
    }

    fn take_pending_copy(&mut self) -> Option<ExposureCopyPlan> {
        if !self.pending {
            return None;
        }
        self.pending = false;
        let dest_va = self.known_slots[self.latest]?;
        Some(ExposureCopyPlan {
            dest_slot: self.latest,
            dest_va,
            bytes: EXPOSURE_MEASURE_BYTES,
        })
    }
}

/// Stage 0 active-path & conflict telemetry counters for cross-frame tail overlap.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverlapCounters {
    pub ends_overlapped: u64,
    pub ends_serialized: u64,
    pub ends_finished_free: u64,
    pub lists_concurrent: u64,
    pub lists_waited: u64,
    pub lists_hoisted_copies: u64,
    pub conflict_histogram: [u64; CONFLICT_REASON_COUNT],
    pub twins_active: u64,
    pub twins_bytes: u64,
    pub twin_copies_issued: u64,
    pub twins_learned: u64,
    pub twin_restores: u64,
    pub exposure_deferred: u64,
    pub exposure_cut_bypasses: u64,
    pub rr_compute_splits: u64,
    pub tail_graphics_splits: u64,
}

impl OverlapCounters {
    #[inline]
    pub fn record_conflict(&mut self, reason: ConflictReason) {
        self.conflict_histogram[reason.index()] =
            self.conflict_histogram[reason.index()].saturating_add(1);
    }

    pub fn record_decision(&mut self, decision: &OverlapDecision) {
        match decision {
            OverlapDecision::RunConcurrent | OverlapDecision::UseTwin(_) => {
                self.lists_concurrent = self.lists_concurrent.saturating_add(1);
            }
            OverlapDecision::WaitForEnd(reason) => {
                self.lists_waited = self.lists_waited.saturating_add(1);
                self.record_conflict(*reason);
            }
        }
    }

    pub fn sync_twins(&mut self, twins: &TwinPlan) {
        self.twins_active = twins.active_count() as u64;
        self.twins_bytes = twins.active_bytes();
    }

    /// Formats a compact single-line Stage 0 telemetry string.
    pub fn format_summary(&self) -> String {
        format!(
            "ends_ov={} ends_ser={} free={} lists_conc={} lists_wait={} hoist={} rr_sp={} tail_sp={} twins={} ({}B) twin_cp={} learned={} restores={} exp_def={} exp_cut={} hist=[wr:{} rw:{} va:{} rt:{} unsaid:{} exp:{} bud:{} gate:{}]",
            self.ends_overlapped,
            self.ends_serialized,
            self.ends_finished_free,
            self.lists_concurrent,
            self.lists_waited,
            self.lists_hoisted_copies,
            self.rr_compute_splits,
            self.tail_graphics_splits,
            self.twins_active,
            self.twins_bytes,
            self.twin_copies_issued,
            self.twins_learned,
            self.twin_restores,
            self.exposure_deferred,
            self.exposure_cut_bypasses,
            self.conflict_histogram[0],
            self.conflict_histogram[1],
            self.conflict_histogram[2],
            self.conflict_histogram[3],
            self.conflict_histogram[4],
            self.conflict_histogram[5],
            self.conflict_histogram[6],
            self.conflict_histogram[7],
        )
    }
}

/// Target hardware queue selected by [`CrossFrameSplitter`] for a submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitQueueRoute {
    /// Engine main `GRAPHICS` queue (Frame N head or Frame N+1 geometry).
    EngineGraphics,
    /// Dedicated async `COMPUTE` queue for Frame N's Ray Reconstruction pass.
    RrCompute,
    /// Dedicated Optimus-safe tail `DIRECT` queue (`presentq`) for Frame N's
    /// post-FX / tone-map / UI tail running concurrently with Frame N+1 geometry.
    TailGraphics,
}

/// Snapshot copy operation scheduled immediately before Frame N's tail forks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwinCopyOp {
    pub tex_id: u64,
    pub twin_slot: u32,
    pub generation: u64,
    pub late: bool,
    pub depth_plane0_only: bool,
    pub planes_to_copy: u32,
}

/// Per-submission metadata supplied to [`CrossFrameSplitter::plan_submit`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SubmitListDesc {
    /// True when the submission contains compute-only command lists.
    pub is_compute: bool,
    /// True when the submission launches Frame N's Ray Reconstruction compute pass.
    pub is_rr_compute: bool,
    /// True when a `DIRECT` submission carries Frame N's inline Ray Reconstruction
    /// evaluation (e.g. `dlss::dispatch` -> `ngx.evaluate` on a `DIRECT` list).
    /// Starts the overlapped tail on [`SplitQueueRoute::TailGraphics`] — NEVER
    /// routes a `DIRECT` command list onto [`SplitQueueRoute::RrCompute`].
    pub is_rr_tail_direct: bool,
    /// True when the submission carries Frame N's post-RR post-FX/UI graphics tail.
    pub is_postfx_or_ui_tail: bool,
    /// True when touch metadata is missing/incomplete (`UNSAID` conservative fallback).
    pub is_unsaid: bool,
    /// True when the submission includes RT acceleration-structure build/trace boundaries.
    pub has_rt_boundary: bool,
    /// True when the submission records CPU readbacks/write-backs that must stay ordered
    /// on the engine queue (`hands_over_to_cpu`).
    pub has_cpu_readback: bool,
    /// Non-zero title VA when this submission executes `EXPOSURE_MEASURE_SHADER_HASH`.
    pub exposure_write_va: u64,
    /// Resource touches recorded for this submission.
    pub touch: Touch,
}

/// Partition of a single multi-list submission into pre-RR engine graphics,
/// RR compute, and post-RR tail graphics slices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitBatchPartition {
    pub prefix_gfx: Vec<usize>,
    pub rr_compute: Vec<usize>,
    pub tail_gfx: Vec<usize>,
}

impl SplitBatchPartition {
    /// Partitions a batch described by `(is_compute_list, is_rr_compute)` into:
    /// - `prefix_gfx`: `DIRECT` lists preceding the first RR compute list
    /// - `rr_compute`: `COMPUTE` lists belonging to the RR phase
    /// - `tail_gfx`: `DIRECT` lists following the RR compute phase
    ///
    /// If no RR compute list is present, all indices remain in `prefix_gfx`.
    pub fn plan(list_kinds: &[(bool, bool)]) -> Self {
        let mut out = Self::default();
        let Some(first_rr) = list_kinds.iter().position(|&(is_cmp, is_rr)| is_cmp && is_rr) else {
            out.prefix_gfx.extend(0..list_kinds.len());
            return out;
        };
        out.prefix_gfx.extend(0..first_rr);
        let mut in_tail_gfx = false;
        for (idx, &(is_cmp, _is_rr)) in list_kinds.iter().enumerate().skip(first_rr) {
            if is_cmp && !in_tail_gfx {
                out.rr_compute.push(idx);
            } else {
                in_tail_gfx = true;
                out.tail_gfx.push(idx);
            }
        }
        out
    }

    #[inline]
    pub fn has_split(&self) -> bool {
        !self.rr_compute.is_empty()
    }
}

/// Concrete routing, fence-sync, twin, and exposure actions produced by
/// [`CrossFrameSplitter::plan_submit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitSubmitPlan {
    pub route: SplitQueueRoute,
    /// When `Some(f)`, the target queue MUST wait on the tail completion fence `f`
    /// before executing this submission (`waits_for_end` or prior-tail drain).
    pub wait_tail_fence: Option<u64>,
    /// When `true`, `GRAPHICS` must signal `hand` and `COMPUTE` must wait on it
    /// before executing Frame N's RR compute tail.
    pub fork_gfx_to_rr: bool,
    /// When `Some(f)`, `TailGraphics` must wait on `rr_done` fence `f` before
    /// executing Frame N's post-FX / UI tail.
    pub wait_rr_done_fence: Option<u64>,
    /// True when a plain non-conflicting copy list inside an active tail is hoisted
    /// ahead onto `EngineGraphics` (`EndLedger::leaves_alone`).
    pub hoist_copy_ahead: bool,
    /// Active twins to snapshot immediately before Frame N's tail forks.
    pub twin_copies_before_tail: Vec<TwinCopyOp>,
    /// Deferred 16-byte exposure flush to record before Frame N's tail begins.
    pub exposure_copy_before_tail: Option<ExposureCopyPlan>,
    /// Routing decision for an `EXPOSURE_MEASURE_SHADER_HASH` write in this list.
    pub exposure_write_plan: Option<ExposureWritePlan>,
    /// Twin SRV bindings active for this list (`OverlapDecision::UseTwin`).
    pub active_twin_bindings: Vec<TwinBinding>,
    /// Stale/wrong-side twin SRV overrides restored to live textures (`sorts_out`).
    pub stale_twin_restores: Vec<StaleTwinRestore>,
    /// Number of newly learned blocking conflicts queued into [`TwinPlan`].
    pub learned_conflicts: usize,
    /// Frame N+1 conflict evaluation result when checked against an in-flight tail.
    pub decision: Option<OverlapDecision>,
}

impl Default for SplitSubmitPlan {
    fn default() -> Self {
        Self {
            route: SplitQueueRoute::EngineGraphics,
            wait_tail_fence: None,
            fork_gfx_to_rr: false,
            wait_rr_done_fence: None,
            hoist_copy_ahead: false,
            twin_copies_before_tail: Vec::new(),
            exposure_copy_before_tail: None,
            exposure_write_plan: None,
            active_twin_bindings: Vec::new(),
            stale_twin_restores: Vec::new(),
            learned_conflicts: 0,
            decision: None,
        }
    }
}

/// Result returned when Frame N's overlapped tail seals at `Present`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailFinalizeResult {
    /// True iff Frame N actually routed cross-queue tail work (`ends_ov` incremented).
    pub overlapped: bool,
    /// Tail completion fence value Frame N+1 hazards must wait on.
    pub tail_fence: u64,
    /// True iff Frame N+2 may safely begin while Frame N's tail still executes.
    pub is_apart: bool,
    /// True iff any list in Frame N's tail was conservative/unsaid.
    pub ended_unsaid: bool,
}

/// Pure-Rust cross-frame RR-compute / Tail-graphics title-list splitter (`NS3-9.2` Phase B).
///
/// Separates Frame N's Ray Reconstruction (`RrCompute`) and post-FX/UI tail
/// (`TailGraphics` on Optimus-guarded `presentq`) so they execute concurrently
/// with Frame N+1's geometry on `EngineGraphics`, emitting exact fence waits
/// (`waits_for_end`), pre-tail twin snapshots (`TwinPlan`), stale twin restores
/// (`sorts_out`), plain-copy hoisting (`leaves_alone`), and 1-frame deferred
/// exposure redirects (`ExposureDefer`).
#[derive(Clone, Debug, Default)]
pub struct CrossFrameSplitter {
    in_tail: bool,
    tail_routed_any: bool,
    rr_compute_routed: bool,
    tail_rejoined: bool,
    tail_in_flight: bool,
    last_end_fence: u64,
    active_rr_fence: u64,
    tail_waited_rr_fence: u64,
    engine_waited_tail: bool,
    compute_waited_tail: bool,
}

impl CrossFrameSplitter {
    pub const fn new() -> Self {
        Self {
            in_tail: false,
            tail_routed_any: false,
            rr_compute_routed: false,
            tail_rejoined: false,
            tail_in_flight: false,
            last_end_fence: 0,
            active_rr_fence: 0,
            tail_waited_rr_fence: 0,
            engine_waited_tail: false,
            compute_waited_tail: false,
        }
    }

    #[inline]
    pub const fn in_tail(&self) -> bool {
        self.in_tail
    }

    #[inline]
    pub const fn rr_compute_routed(&self) -> bool {
        self.rr_compute_routed
    }

    #[inline]
    pub const fn tail_in_flight(&self) -> bool {
        self.tail_in_flight
    }

    #[inline]
    pub const fn last_end_fence(&self) -> u64 {
        self.last_end_fence
    }

    #[inline]
    pub const fn active_rr_fence(&self) -> u64 {
        self.active_rr_fence
    }

    #[inline]
    pub const fn has_unwaited_tail(&self) -> bool {
        self.tail_in_flight && self.last_end_fence != 0 && !self.engine_waited_tail
    }

    /// Records the `COMPUTE` fence signalled behind Frame N's routed RR compute pass.
    #[inline]
    pub fn record_rr_fence(&mut self, rr_fence: u64) {
        if rr_fence > self.active_rr_fence {
            self.active_rr_fence = rr_fence;
        }
    }

    /// Marks the active tail window as opened on `EngineGraphics` (e.g. inline
    /// `DIRECT` DLSS-RR eval kept on `GRAPHICS`), deferring `tail_routed_any`
    /// until a real Phase 2 list actually executes on `TailGraphics` (`NS3-9.2`).
    #[inline]
    pub fn set_tail_routed_any(&mut self, routed: bool) {
        self.tail_routed_any = routed;
    }

    /// Plans queue routing, cross-queue waits, twin snapshots/restores, and deferred
    /// exposure actions for one submission.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_submit(
        &mut self,
        eligible: bool,
        can_split_tail: bool,
        is_compute_queue: bool,
        rr_steady_frames: u32,
        camera_cut: bool,
        completed_tail_fence: u64,
        desc: &mut SubmitListDesc,
        ledger: &mut EndLedger,
        twins: &mut TwinPlan,
        exposure: &mut ExposureDefer,
        counters: &mut OverlapCounters,
    ) -> SplitSubmitPlan {
        let mut plan = SplitSubmitPlan::default();

        if desc.has_cpu_readback {
            desc.touch.asks_clock_or_query = true;
        }
        if desc.has_rt_boundary {
            desc.touch.ray_structures_touched = true;
        }
        if desc.is_unsaid {
            desc.touch.unsaid_unknown_reads = true;
        }

        // Check whether Frame N-1's in-flight tail already landed on the GPU.
        if self.tail_in_flight
            && self.last_end_fence != 0
            && completed_tail_fence >= self.last_end_fence
        {
            if !self.engine_waited_tail && !is_compute_queue {
                counters.ends_finished_free = counters.ends_finished_free.saturating_add(1);
            }
            self.tail_in_flight = false;
            self.engine_waited_tail = true;
            self.compute_waited_tail = true;
        }

        // Fail-closed: if overlap is ineligible (Optimus/hybrid, Streamline, XeSS-FG,
        // non-DLSS-FG, cut, resize, or RR warmup < 8), rejoin cleanly and run serial.
        if !eligible || !can_split_tail || camera_cut || rr_steady_frames < RR_STEADY_WARMUP_FRAMES {
            if self.in_tail || self.has_unwaited_tail() {
                let (wait_f, exp_copy) = self.cancel_or_rejoin(ledger, exposure, counters);
                plan.wait_tail_fence = wait_f;
                plan.exposure_copy_before_tail = exp_copy;
            }
            if !desc.touch.twin_overrides.is_empty() {
                plan.stale_twin_restores = ledger.sorts_out(&mut desc.touch, twins, ListSide::Neither);
                counters.twin_restores =
                    counters.twin_restores.saturating_add(plan.stale_twin_restores.len() as u64);
            }
            if desc.exposure_write_va != 0 {
                let wp = exposure.plan_write(desc.exposure_write_va, camera_cut, rr_steady_frames);
                if matches!(wp, ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: true, .. }) {
                    counters.exposure_cut_bypasses = counters.exposure_cut_bypasses.saturating_add(1);
                }
                plan.exposure_write_plan = Some(wp);
            }
            return plan;
        }

        // Phase 1: Start Frame N's overlapped tail at the Ray Reconstruction boundary.
        // - Genuine `COMPUTE` RR lists route to `SplitQueueRoute::RrCompute` (matching
        //   `SplitBatchPartition::plan`; zero D3D12 `WRONG_TYPE`).
        // - Inline `DIRECT` DLSS-RR lists (`is_rr_tail_direct && !is_compute`) route to
        //   `SplitQueueRoute::TailGraphics` (dedicated Optimus-safe `DIRECT` tail queue),
        //   NEVER onto `RrCompute`.
        if !self.in_tail
            && desc.is_compute
            && desc.is_rr_compute
            && !desc.has_rt_boundary
            && !desc.is_unsaid
        {
            // Drain any unwaited Frame N-1 tail before opening Frame N's tail.
            if self.tail_in_flight && self.last_end_fence != 0 && !self.engine_waited_tail {
                plan.wait_tail_fence = Some(self.last_end_fence);
                self.engine_waited_tail = true;
                self.compute_waited_tail = true;
            }
            plan.exposure_copy_before_tail =
                exposure.before_end(true, false, rr_steady_frames);

            let entries = twins.active_entries();
            let mut copied_slots = Vec::with_capacity(entries.len());
            for entry in entries {
                copied_slots.push(entry.slot);
                plan.twin_copies_before_tail.push(TwinCopyOp {
                    tex_id: entry.tex_id,
                    twin_slot: entry.slot,
                    generation: entry.generation,
                    late: entry.late,
                    depth_plane0_only: entry.depth_plane0_only,
                    planes_to_copy: entry.planes_to_copy,
                });
            }
            counters.twin_copies_issued =
                counters.twin_copies_issued.saturating_add(copied_slots.len() as u64);

            ledger.begin();
            ledger.record_copied_twins(&copied_slots);
            desc.touch.copied_twin_slots = copied_slots;
            if !desc.touch.twin_overrides.is_empty() {
                plan.stale_twin_restores = ledger.sorts_out(&mut desc.touch, twins, ListSide::End);
                counters.twin_restores =
                    counters.twin_restores.saturating_add(plan.stale_twin_restores.len() as u64);
            }
            if desc.exposure_write_va != 0 {
                let wp = exposure.plan_write(desc.exposure_write_va, false, rr_steady_frames);
                if matches!(wp, ExposureWritePlan::RedirectToOwned { .. }) {
                    desc.touch.clear_deferred_exposure_va(desc.exposure_write_va);
                    desc.touch.wrote_exposure = false;
                    counters.exposure_deferred = counters.exposure_deferred.saturating_add(1);
                } else {
                    desc.touch.wrote_exposure = true;
                }
                plan.exposure_write_plan = Some(wp);
            }
            ledger.add_tail_list_with_origin(&desc.touch, TAIL_ORIGIN_RR_EVAL);

            self.in_tail = true;
            self.tail_routed_any = true;
            self.rr_compute_routed = true;
            self.tail_rejoined = false;
            self.tail_waited_rr_fence = 0;

            plan.route = SplitQueueRoute::RrCompute;
            plan.fork_gfx_to_rr = true;
            counters.rr_compute_splits = counters.rr_compute_splits.saturating_add(1);
            return plan;
        }
        if !self.in_tail
            && !desc.is_compute
            && desc.is_rr_tail_direct
            && !desc.is_unsaid
        {
            if self.tail_in_flight && self.last_end_fence != 0 && !self.engine_waited_tail {
                plan.wait_tail_fence = Some(self.last_end_fence);
                self.engine_waited_tail = true;
                self.compute_waited_tail = true;
            }
            plan.exposure_copy_before_tail =
                exposure.before_end(true, false, rr_steady_frames);

            let entries = twins.active_entries();
            let mut copied_slots = Vec::with_capacity(entries.len());
            for entry in entries {
                copied_slots.push(entry.slot);
                plan.twin_copies_before_tail.push(TwinCopyOp {
                    tex_id: entry.tex_id,
                    twin_slot: entry.slot,
                    generation: entry.generation,
                    late: entry.late,
                    depth_plane0_only: entry.depth_plane0_only,
                    planes_to_copy: entry.planes_to_copy,
                });
            }
            counters.twin_copies_issued =
                counters.twin_copies_issued.saturating_add(copied_slots.len() as u64);

            ledger.begin();
            ledger.record_copied_twins(&copied_slots);
            desc.touch.copied_twin_slots = copied_slots;
            if !desc.touch.twin_overrides.is_empty() {
                plan.stale_twin_restores = ledger.sorts_out(&mut desc.touch, twins, ListSide::End);
                counters.twin_restores =
                    counters.twin_restores.saturating_add(plan.stale_twin_restores.len() as u64);
            }
            if desc.exposure_write_va != 0 {
                let wp = exposure.plan_write(desc.exposure_write_va, false, rr_steady_frames);
                if matches!(wp, ExposureWritePlan::RedirectToOwned { .. }) {
                    desc.touch.clear_deferred_exposure_va(desc.exposure_write_va);
                    desc.touch.wrote_exposure = false;
                    counters.exposure_deferred = counters.exposure_deferred.saturating_add(1);
                } else {
                    desc.touch.wrote_exposure = true;
                }
                plan.exposure_write_plan = Some(wp);
            }
            ledger.add_tail_list_with_origin(&desc.touch, TAIL_ORIGIN_RR_EVAL);

            self.in_tail = true;
            self.tail_routed_any = true;
            self.rr_compute_routed = false;
            self.tail_rejoined = false;
            self.tail_waited_rr_fence = 0;

            plan.route = SplitQueueRoute::TailGraphics;
            plan.fork_gfx_to_rr = false;
            counters.tail_graphics_splits = counters.tail_graphics_splits.saturating_add(1);
            return plan;
        }

        // Phase 2: Inside Frame N's active tail (post-RR post-FX / UI / plain copies).
        if self.in_tail {
            // Hoist pure non-conflicting copy lists ahead of the tail onto EngineGraphics.
            if !self.tail_rejoined
                && !is_compute_queue
                && !desc.is_postfx_or_ui_tail
                && !desc.has_rt_boundary
                && ledger.leaves_alone(&desc.touch)
            {
                plan.route = SplitQueueRoute::EngineGraphics;
                plan.hoist_copy_ahead = true;
                counters.lists_hoisted_copies = counters.lists_hoisted_copies.saturating_add(1);
                return plan;
            }

            if !desc.touch.twin_overrides.is_empty() {
                plan.stale_twin_restores = ledger.sorts_out(&mut desc.touch, twins, ListSide::End);
                counters.twin_restores =
                    counters.twin_restores.saturating_add(plan.stale_twin_restores.len() as u64);
            }
            if desc.exposure_write_va != 0 {
                let wp = exposure.plan_write(desc.exposure_write_va, false, rr_steady_frames);
                if matches!(wp, ExposureWritePlan::RedirectToOwned { .. }) {
                    desc.touch.clear_deferred_exposure_va(desc.exposure_write_va);
                    desc.touch.wrote_exposure = false;
                    counters.exposure_deferred = counters.exposure_deferred.saturating_add(1);
                } else {
                    desc.touch.wrote_exposure = true;
                }
                plan.exposure_write_plan = Some(wp);
            }
            // Lists with RT boundaries serialize on EngineGraphics and latch `tail_rejoined`
            // so later lists stay on EngineGraphics instead of ping-ponging back to TailGraphics.
            // Lists with only CPU readbacks (`has_cpu_readback`) stay on EngineGraphics so
            // `land()` fires on the GRAPHICS fence, WITHOUT latching `tail_rejoined`, so later
            // pure post-FX/UI submits can still route to TailGraphics behind `execute_tail_list`'s
            // `GRAPHICS -> hand` fence (`NS3-9.2`).
            if self.tail_rejoined || desc.has_rt_boundary || desc.has_cpu_readback {
                if !self.tail_rejoined && desc.has_rt_boundary {
                    self.tail_rejoined = true;
                    counters.ends_serialized = counters.ends_serialized.saturating_add(1);
                }
                if self.active_rr_fence > self.tail_waited_rr_fence {
                    plan.wait_rr_done_fence = Some(self.active_rr_fence);
                    self.tail_waited_rr_fence = self.active_rr_fence;
                }
                // EngineGraphics runs in GRAPHICS FIFO order (ahead of Frame N+1 GRAPHICS),
                // so do NOT dump its texture/VA reads & writes into EndLedger (which tracks
                // out-of-band TailGraphics / RrCompute work). Still keep `is_apart()`
                // conservative when RT, CPU readback/query, or unsaid work ran (`BNT-230`).
                if desc.is_unsaid {
                    ledger.add_unsaid_tail_list();
                } else {
                    if desc.touch.ray_structures_touched {
                        ledger.ray_structures_touched = true;
                    }
                    if desc.touch.asks_clock_or_query {
                        ledger.hands_over_to_cpu = true;
                    }
                }
                plan.route = SplitQueueRoute::EngineGraphics;
                return plan;
            }

            let origin = if desc.is_rr_compute || desc.is_rr_tail_direct {
                TAIL_ORIGIN_RR_EVAL
            } else if desc.is_postfx_or_ui_tail {
                TAIL_ORIGIN_POSTFX
            } else {
                TAIL_ORIGIN_UNKNOWN
            };
            if desc.is_unsaid {
                ledger.add_unsaid_tail_list();
            } else {
                ledger.add_tail_list_with_origin(&desc.touch, origin);
            }

            if is_compute_queue && desc.is_compute {
                plan.route = SplitQueueRoute::RrCompute;
                counters.rr_compute_splits = counters.rr_compute_splits.saturating_add(1);
            } else {
                if self.active_rr_fence > self.tail_waited_rr_fence {
                    plan.wait_rr_done_fence = Some(self.active_rr_fence);
                    self.tail_waited_rr_fence = self.active_rr_fence;
                }
                plan.route = SplitQueueRoute::TailGraphics;
                self.tail_routed_any = true;
                counters.tail_graphics_splits = counters.tail_graphics_splits.saturating_add(1);
            }
            return plan;
        }

        // Phase 3: Frame N+1 head list arriving while Frame N's tail is still in flight.
        if self.tail_in_flight && self.last_end_fence != 0 {
            if !desc.touch.twin_overrides.is_empty() {
                plan.stale_twin_restores = ledger.sorts_out(&mut desc.touch, twins, ListSide::After);
                counters.twin_restores =
                    counters.twin_restores.saturating_add(plan.stale_twin_restores.len() as u64);
            }

            let already_waited = if is_compute_queue {
                self.compute_waited_tail
            } else {
                self.engine_waited_tail
            };

            if !already_waited {
                let decision = ledger.check_next_frame_list(&desc.touch, twins);
                counters.record_decision(&decision);
                match &decision {
                    OverlapDecision::RunConcurrent => {}
                    OverlapDecision::UseTwin(bindings) => {
                        plan.active_twin_bindings = bindings.clone();
                    }
                    OverlapDecision::WaitForEnd(_) => {
                        plan.wait_tail_fence = Some(self.last_end_fence);
                        if is_compute_queue {
                            self.compute_waited_tail = true;
                        } else {
                            self.engine_waited_tail = true;
                        }
                        let raw_conflicts = ledger.collect_conflicts(&desc.touch);
                        let learned = twins.learn_conflicts(&raw_conflicts);
                        plan.learned_conflicts = learned;
                        counters.twins_learned = counters.twins_learned.saturating_add(learned as u64);
                    }
                }
                plan.decision = Some(decision);
            }

            if desc.exposure_write_va != 0 {
                let wp = exposure.plan_write(desc.exposure_write_va, false, rr_steady_frames);
                if matches!(wp, ExposureWritePlan::RedirectToOwned { .. }) {
                    desc.touch.clear_deferred_exposure_va(desc.exposure_write_va);
                    desc.touch.wrote_exposure = false;
                    counters.exposure_deferred = counters.exposure_deferred.saturating_add(1);
                } else if matches!(wp, ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: true, .. }) {
                    counters.exposure_cut_bypasses = counters.exposure_cut_bypasses.saturating_add(1);
                }
                plan.exposure_write_plan = Some(wp);
            }

            ledger.record_post_end_write(&desc.touch);
            plan.route = if is_compute_queue {
                SplitQueueRoute::RrCompute
            } else {
                SplitQueueRoute::EngineGraphics
            };
            return plan;
        }

        // Steady Frame N pre-tail work with no prior tail in flight.
        if !desc.touch.twin_overrides.is_empty() {
            plan.stale_twin_restores = ledger.sorts_out(&mut desc.touch, twins, ListSide::Neither);
            counters.twin_restores =
                counters.twin_restores.saturating_add(plan.stale_twin_restores.len() as u64);
        }
        if desc.exposure_write_va != 0 {
            plan.exposure_write_plan = Some(exposure.plan_write(
                desc.exposure_write_va,
                false,
                rr_steady_frames,
            ));
        }
        plan.route = if is_compute_queue {
            SplitQueueRoute::RrCompute
        } else {
            SplitQueueRoute::EngineGraphics
        };
        plan
    }

    /// Seals Frame N's tail at `Present`, publishing `tail_fence` for Frame N+1
    /// hazard checks and incrementing `counters.ends_overlapped` ONLY when real
    /// cross-queue tail work ran (`tail_routed_any == true`).
    pub fn finalize_tail(
        &mut self,
        tail_fence: u64,
        present_reads: &[u64],
        ledger: &mut EndLedger,
        counters: &mut OverlapCounters,
    ) -> TailFinalizeResult {
        if !self.in_tail || !self.tail_routed_any || tail_fence == 0 {
            self.in_tail = false;
            self.tail_routed_any = false;
            self.rr_compute_routed = false;
            self.tail_rejoined = false;
            return TailFinalizeResult {
                overlapped: false,
                tail_fence: 0,
                is_apart: false,
                ended_unsaid: ledger.is_unsaid(),
            };
        }
        ledger.finalize_end(present_reads);
        let is_apart = ledger.is_apart();
        let ended_unsaid = ledger.is_unsaid();
        self.in_tail = false;
        self.tail_routed_any = false;
        self.rr_compute_routed = false;
        self.tail_rejoined = false;
        self.tail_in_flight = true;
        self.last_end_fence = tail_fence;
        self.engine_waited_tail = false;
        self.compute_waited_tail = false;
        counters.ends_overlapped = counters.ends_overlapped.saturating_add(1);
        TailFinalizeResult {
            overlapped: true,
            tail_fence,
            is_apart,
            ended_unsaid,
        }
    }

    /// Rejoins an active or in-flight overlapped tail back onto `EngineGraphics`
    /// and settles any pending deferred exposure copy.
    pub fn cancel_or_rejoin(
        &mut self,
        ledger: &mut EndLedger,
        exposure: &mut ExposureDefer,
        counters: &mut OverlapCounters,
    ) -> (Option<u64>, Option<ExposureCopyPlan>) {
        let wait_fence = if self.tail_in_flight && self.last_end_fence != 0 && !self.engine_waited_tail {
            Some(self.last_end_fence)
        } else {
            None
        };
        if self.in_tail {
            counters.ends_serialized = counters.ends_serialized.saturating_add(1);
        }
        self.in_tail = false;
        self.tail_routed_any = false;
        self.rr_compute_routed = false;
        self.tail_rejoined = false;
        self.tail_in_flight = false;
        self.engine_waited_tail = true;
        self.compute_waited_tail = true;
        self.tail_waited_rr_fence = self.active_rr_fence;
        ledger.begin();
        let exp_copy = exposure.settle();
        (wait_fence, exp_copy)
    }

    /// Resets splitter state on a camera cut or swap-chain resize, returning any
    /// unwaited tail fence and pending exposure flush.
    pub fn on_cut_or_resize(
        &mut self,
        ledger: &mut EndLedger,
        exposure: &mut ExposureDefer,
    ) -> (Option<u64>, Option<ExposureCopyPlan>) {
        let wait_fence = if self.tail_in_flight && self.last_end_fence != 0 && !self.engine_waited_tail {
            Some(self.last_end_fence)
        } else {
            None
        };
        self.in_tail = false;
        self.tail_routed_any = false;
        self.rr_compute_routed = false;
        self.tail_rejoined = false;
        self.tail_in_flight = false;
        self.engine_waited_tail = true;
        self.compute_waited_tail = true;
        self.tail_waited_rr_fence = self.active_rr_fence;
        ledger.begin();
        let exp_copy = exposure.on_cut_or_reset();
        (wait_fence, exp_copy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn depth_spec(tex_id: u64, bytes: u64, reader_program: u64) -> TwinSpec {
        TwinSpec {
            tex_id,
            byte_size: bytes,
            width: 1280,
            height: 720,
            depth_or_array: 1,
            mip_levels: 1,
            sample_count: 1,
            is_buffer: false,
            is_depth: true,
            total_planes: 2,
            late: false,
            reader_program,
        }
    }

    fn texel_spec(tex_id: u64, w: u32, h: u32, mips: u16, late: bool, prog: u64) -> TwinSpec {
        TwinSpec {
            tex_id,
            byte_size: 256,
            width: w,
            height: h,
            depth_or_array: 1,
            mip_levels: mips,
            sample_count: 1,
            is_buffer: false,
            is_depth: false,
            total_planes: 1,
            late,
            reader_program: prog,
        }
    }

    #[test]
    fn va_spans_merge_coalesce_and_avoid_adjacent_false_conflicts() {
        let mut a = VaSpans::new();
        a.insert(0x2000, 0x2100);
        a.insert(0x1000, 0x1100);
        a.insert(0x1100, 0x1200); // adjacent -> coalesce
        a.insert(0x1180, 0x1300); // overlapping -> coalesce
        a.insert(0x3000, 0x3000); // empty ignored
        assert_eq!(a.as_slice(), &[VaSpan { start: 0x1000, end: 0x1300 }, VaSpan { start: 0x2000, end: 0x2100 }]);
        assert!(!a.overlaps(0x1300, 0x1400));
        assert!(a.overlaps(0x12ff, 0x1400));

        let mut b = VaSpans::new();
        b.insert(0x1300, 0x2000);
        assert!(!a.overlaps_spans(&b));
        a.merge(&b);
        assert_eq!(a.as_slice(), &[VaSpan { start: 0x1000, end: 0x2100 }]);

        a.subtract(0x1100, 0x1200);
        assert_eq!(a.as_slice(), &[VaSpan { start: 0x1000, end: 0x1100 }, VaSpan { start: 0x1200, end: 0x2100 }]);

        // Zero-length VA access records conservative UNSAID_RANGE_BYTES.
        let mut touch = Touch::default();
        touch.record_va(0x4000, 0, false, None);
        assert_eq!(touch.read_vas.as_slice(), &[VaSpan { start: 0x4000, end: 0x4000 + UNSAID_RANGE_BYTES }]);
    }

    #[test]
    fn held_va_spans_merged_read_write_preserves_exact_tail_overlap_without_unsaid() {
        let mut held = VaSpans::new();
        held.insert(0x10_0000, 0x10_2000);
        held.insert(0x10_2000, 0x10_4000); // adjacent -> coalesced
        held.insert(0x20_0000, 0x20_1000);
        assert_eq!(held.len(), 2);

        let mut tail_touch = Touch::default();
        tail_touch.read_vas.merge(&held);
        tail_touch.written_vas.merge(&held);
        let mut ledger = EndLedger::new();
        ledger.begin();
        ledger.add_tail_list(&tail_touch);
        assert!(!ledger.is_unsaid());

        let twins = TwinPlan::new();

        // Disjoint write and adjacent write both run concurrently.
        let mut disjoint = Touch::default();
        disjoint.record_va(0x30_0000, 0x1000, true, None);
        assert_eq!(ledger.check_next_frame_list(&disjoint, &twins), OverlapDecision::RunConcurrent);

        let mut adjacent = Touch::default();
        adjacent.record_va(0x10_4000, 0x1000, true, None);
        assert_eq!(ledger.check_next_frame_list(&adjacent, &twins), OverlapDecision::RunConcurrent);

        // Overlapping write and narrow read both wait with exact VaOverlap.
        let mut hit_write = Touch::default();
        hit_write.record_va(0x10_3000, 0x100, true, None);
        assert_eq!(
            ledger.check_next_frame_list(&hit_write, &twins),
            OverlapDecision::WaitForEnd(ConflictReason::VaOverlap)
        );

        let mut hit_read = Touch::default();
        hit_read.record_va(0x20_0800, 0x100, false, None);
        assert_eq!(
            ledger.check_next_frame_list(&hit_read, &twins),
            OverlapDecision::WaitForEnd(ConflictReason::VaOverlap)
        );
    }

    #[test]
    fn va_overlap_diag_reports_exact_subrange_kind_and_sources() {
        let mut a = VaSpans::new();
        a.insert(0x1000, 0x1000 + WHOLE_HEAP_VIEW_BYTES); // wide span skipped by narrow check
        a.insert(0x2000_0000, 0x2000_0200);
        let mut b = VaSpans::new();
        b.insert(0x2000, 0x3000); // overlaps only wide span in `a`
        b.insert(0x2000_0180, 0x2000_0400);
        assert_eq!(a.first_overlap_spans(&b), Some((0x2000, 0x3000)));
        assert_eq!(
            a.first_overlap_narrow_spans(&b, WHOLE_HEAP_VIEW_BYTES),
            Some((0x2000_0180, 0x2000_0200))
        );

        let mut tail_write = Touch {
            va_write_src: VA_SRC_COPIES_HELD | VA_SRC_FED_COPY,
            ..Default::default()
        };
        tail_write.record_va(0x5000_0000, 0x1000, true, None);
        let mut tail_read = Touch {
            va_read_src: VA_SRC_CARD_READS,
            ..Default::default()
        };
        tail_read.record_va(0x6000_0000, 0x800, false, None);

        let mut ledger = EndLedger::new();
        ledger.begin();
        ledger.add_tail_list(&tail_write);
        ledger.add_tail_list(&tail_read);

        // WAW check.
        let mut next_waw = Touch {
            va_write_src: VA_SRC_WRITES,
            ..Default::default()
        };
        next_waw.record_va(0x5000_0400, 0x200, true, None);
        let d = ledger.va_overlap_diag(&next_waw).expect("expected WAW diag");
        assert_eq!(d.kind, "waw");
        assert_eq!((d.ov_start, d.ov_end, d.ov_len), (0x5000_0400, 0x5000_0600, 0x200));
        assert_eq!(d.self_r_src, VA_SRC_CARD_READS);
        assert_eq!(d.self_w_src, VA_SRC_COPIES_HELD | VA_SRC_FED_COPY);
        assert_eq!(d.next_r_src, 0);
        assert_eq!(d.next_w_src, VA_SRC_WRITES);
        assert_eq!((d.self_r_cnt, d.self_w_cnt, d.next_r_cnt, d.next_w_cnt), (1, 1, 0, 1));

        // WAR check.
        let mut next_war = Touch {
            va_write_src: VA_SRC_COPIES,
            ..Default::default()
        };
        next_war.record_va(0x6000_0600, 0x400, true, None);
        let d = ledger.va_overlap_diag(&next_war).expect("expected WAR diag");
        assert_eq!(d.kind, "war");
        assert_eq!((d.ov_start, d.ov_end, d.ov_len), (0x6000_0600, 0x6000_0800, 0x200));
        assert_eq!(d.next_w_src, VA_SRC_COPIES);

        // RAW narrow check skips wide read span, hits narrow read span.
        let mut next_raw = Touch {
            va_read_src: VA_SRC_HELD_RANGES,
            ..Default::default()
        };
        next_raw.record_va(0x5000_0000, WHOLE_HEAP_VIEW_BYTES, false, None);
        assert_eq!(ledger.va_overlap_diag(&next_raw), None);
        next_raw.read_vas.clear();
        next_raw.record_va(0x5000_0e00, 0x400, false, None);
        let d = ledger.va_overlap_diag(&next_raw).expect("expected raw_narrow diag");
        assert_eq!(d.kind, "raw_narrow");
        assert_eq!((d.ov_start, d.ov_end, d.ov_len), (0x5000_0e00, 0x5000_1000, 0x200));
        assert_eq!(d.next_r_src, VA_SRC_HELD_RANGES);

        // `begin()` clears source bitmasks.
        ledger.begin();
        assert_eq!(ledger.va_overlap_diag(&next_waw), None);
        assert_eq!(ledger.va_read_src, 0);
        assert_eq!(ledger.va_write_src, 0);
    }

    #[test]
    fn frame_arena_dual_span_crosses_2gib_boundary_safely() {
        let arena = FrameArenaSpans::new(0x10_0000, 0x2000, 0x90_0000, 0x2000, 0x1000, 0x3000, true);
        assert_eq!(arena.offset_of(0x10_0000), Some(0));
        assert_eq!(arena.offset_of(0x10_1fff), Some(0x1fff));
        assert_eq!(arena.offset_of(0x10_2000), None);
        assert_eq!(arena.offset_of(0x90_0000), Some(0x2000));
        assert_eq!(arena.offset_of(0x90_1fff), Some(0x3fff));
        assert!(!arena.hits_few_turn_heap(0x10_0000, 0x1000));
        assert!(arena.hits_few_turn_heap(0x10_0ff0, 0x20)); // straddles pages -> few_turn
        assert!(arena.hits_few_turn_heap(0x90_0000, 0x100)); // offset 0x2000..0x2100 < read_end
        assert!(!arena.hits_few_turn_heap(0x90_1000, 0x100)); // offset 0x3000..0x3100 >= read_end (3 turns)

        let mut t = Touch { program: 7, ..Default::default() };
        t.record_va(0x90_0000, 0x40, true, Some(&arena));
        assert!(t.wrote_frame_own);
        assert!(t.touched_few_turn_heaps);
        assert!(t.written_vas.is_empty());

        let mut spill = Touch { program: 7, ..Default::default() };
        spill.record_va(0x10_1f00, 0x200, true, Some(&arena));
        assert!(!spill.written_vas.is_empty());
    }

    #[test]
    fn twin_plan_enforces_caps_depth_plane0_late_single_texel_and_deferred_retire() {
        let mut plan = TwinPlan::new();

        // Single-twin > 16 MiB rejected.
        assert_eq!(
            plan.register(depth_spec(99, TWIN_MAX_SINGLE_BYTES + 1, RAYS_READER_ID)),
            Err(TwinRejectReason::ExceedsSingleSizeCap)
        );

        // Late non-1x1x1x1 rejected, 1x1x1x1 mip1 accepted.
        assert_eq!(
            plan.register(texel_spec(50, 2, 1, 1, true, 0xAA)),
            Err(TwinRejectReason::LateNotSingleTexel)
        );
        assert_eq!(
            plan.register(texel_spec(51, 1, 1, 2, true, 0xAA)),
            Err(TwinRejectReason::LateNotSingleTexel)
        );
        let late = plan.register(texel_spec(52, 1, 1, 1, true, 0xAA)).unwrap();
        assert!(late.late);

        // RAYS-exclusive depth target uses plane0 only; adding a second reader widens planes.
        let d = plan.register(depth_spec(10, 4 << 20, RAYS_READER_ID)).unwrap();
        assert!(d.rays_exclusive && d.depth_plane0_only && d.planes_to_copy == 1);
        let d_wide = plan.register(depth_spec(10, 4 << 20, 0x777)).unwrap();
        assert!(!d_wide.rays_exclusive && !d_wide.depth_plane0_only && d_wide.planes_to_copy == 2);

        // Fill to 128 MiB room cap (already using 256 B + 4 MiB).
        let mut plan128 = TwinPlan::new();
        for i in 0..8u64 {
            assert!(plan128.register(depth_spec(100 + i, TWIN_MAX_SINGLE_BYTES, RAYS_READER_ID)).is_ok());
        }
        assert_eq!(plan128.active_bytes(), TWIN_ROOM_BYTES);
        assert_eq!(
            plan128.register(depth_spec(200, 4096, RAYS_READER_ID)),
            Err(TwinRejectReason::ExceedsRoomBudget)
        );

        // Fill to 16 count cap under room budget.
        let mut plan16 = TwinPlan::new();
        for i in 0..TWIN_MAX_COUNT as u64 {
            assert!(plan16.register(depth_spec(300 + i, 4096, RAYS_READER_ID)).is_ok());
        }
        assert_eq!(plan16.active_count(), TWIN_MAX_COUNT);
        assert_eq!(
            plan16.register(depth_spec(400, 4096, RAYS_READER_ID)),
            Err(TwinRejectReason::ExceedsCountCap)
        );

        // Off-lock deferred retirement respects fence order.
        let r1 = plan16.retire_after_fence(300, 10).unwrap();
        let r2 = plan16.retire_after_fence(301, 20).unwrap();
        assert_eq!(plan16.active_count(), TWIN_MAX_COUNT - 2);
        assert_eq!(plan16.pending_retire_count(), 2);
        assert!(plan16.drain_completed(9).is_empty());
        assert_eq!(plan16.drain_completed(10), vec![r1]);
        assert!(plan16.drain_completed(19).is_empty());
        assert_eq!(plan16.drain_completed(20), vec![r2]);
        assert_eq!(plan16.pending_retire_count(), 0);
    }

    #[test]
    fn ledger_sorts_out_stale_twins_checks_is_apart_and_hoists_plain_copies() {
        let mut twins = TwinPlan::new();
        let early = twins.register(depth_spec(6, 4096, RAYS_READER_ID)).unwrap();
        let late = twins.register(texel_spec(42, 1, 1, 1, true, 0x55)).unwrap();

        let mut tail = Touch::default();
        tail.record_read_tex(6, ReadKind::View(RAYS_READER_ID));
        tail.record_write_tex(42);
        tail.record_va(0x8000, 0x100, false, None);
        tail.copied_twin_slots.push(early.slot);
        tail.copied_twin_slots.push(late.slot);

        let mut end = EndLedger::new();
        end.begin();
        end.add_tail_list(&tail);
        end.finalize_end(&[999]);
        assert!(end.is_apart());
        assert_eq!(end.last_end_textures(), &[6, 42]);

        // Plain non-conflicting copy hoists ahead of tail.
        let mut plain_copy = Touch { copies_only: true, ..Default::default() };
        plain_copy.record_read_tex(77, ReadKind::Copy);
        plain_copy.record_va(0xA000, 0x80, false, None);
        plain_copy.record_va(0xB000, 0x80, true, None);
        assert!(end.leaves_alone(&plain_copy));

        // Conflicting copy stays behind.
        let mut bad_copy = Touch { copies_only: true, ..Default::default() };
        bad_copy.record_read_tex(6, ReadKind::Copy);
        assert!(!end.leaves_alone(&bad_copy));

        // Next frame writing texture 6 uses the snapshotted early twin.
        let mut head = Touch::default();
        head.record_write_tex(6);
        assert_eq!(
            end.check_next_frame_list(&head, &twins),
            OverlapDecision::UseTwin(vec![TwinBinding {
                tex_id: 6,
                twin_slot: early.slot,
                generation: early.generation,
                program: RAYS_READER_ID,
                late: false,
                depth_plane0_only: true,
            }])
        );

        // Wrong-side and post-end overwritten twins are restored by sorts_out.
        let mut wrong_side = Touch {
            program: RAYS_READER_ID,
            twin_overrides: vec![(6, early.slot), (42, late.slot)],
            ..Default::default()
        };
        let restored = end.sorts_out(&mut wrong_side, &twins, ListSide::End);
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].tex_id, 42);
        assert_eq!(restored[0].reason, "wrong_side_end_late");
        assert_eq!(wrong_side.twin_overrides, vec![(6, early.slot)]);
        assert!(wrong_side.read_textures.contains(&(42, ReadKind::View(RAYS_READER_ID))));

        let mut post_write = Touch::default();
        post_write.record_write_tex(42);
        end.record_post_end_write(&post_write);
        let mut stale_after = Touch {
            program: 0x55,
            twin_overrides: vec![(42, late.slot)],
            ..Default::default()
        };
        let restored_after = end.sorts_out(&mut stale_after, &twins, ListSide::After);
        assert_eq!(restored_after.len(), 1);
        assert_eq!(restored_after[0].reason, "overwritten_since_end");
        assert!(stale_after.twin_overrides.is_empty());

        // Few-turn heap or ray structures block Frame N+2 early start (`is_apart == false`).
        let mut rt_tail = Touch { ray_structures_touched: true, ..Default::default() };
        rt_tail.record_write_tex(7);
        end.add_tail_list(&rt_tail);
        assert!(!end.is_apart());
    }

    #[test]
    fn exposure_defer_redirects_settles_and_bypasses_cuts_and_warmup() {
        let mut exp = ExposureDefer::new();
        assert_eq!(exp.before_end(true, false, 10), None);
        assert!(!exp.is_ready_for_end()); // slots unknown

        assert_eq!(
            exp.plan_write(0x1000, false, 10),
            ExposureWritePlan::WriteDirect { slot: 1, bypassed_due_to_cut_or_warmup: false }
        );
        assert_eq!(exp.before_end(true, false, 10), None);
        assert_eq!(
            exp.plan_write(0x2000, false, 10),
            ExposureWritePlan::WriteDirect { slot: 0, bypassed_due_to_cut_or_warmup: false }
        );
        // Both slots learned -> warm frame arms deferral.
        assert_eq!(exp.before_end(true, false, RR_STEADY_WARMUP_FRAMES), None);
        assert!(exp.is_ready_for_end());
        assert_eq!(
            exp.plan_write(0x1000, false, RR_STEADY_WARMUP_FRAMES),
            ExposureWritePlan::RedirectToOwned {
                target_slot: 1,
                dest_va: 0x1000,
                copy_bytes: EXPOSURE_MEASURE_BYTES,
                owned_bytes: EXPOSURE_BUFFER_BYTES,
            }
        );
        assert!(exp.is_pending());

        // Never redirects two consecutive writes into the same slot.
        assert_eq!(
            exp.plan_write(0x2000, false, RR_STEADY_WARMUP_FRAMES),
            ExposureWritePlan::WriteDirect { slot: 0, bypassed_due_to_cut_or_warmup: false }
        );

        // Defer again, then hit a camera cut: old pending flushes, new write bypasses.
        assert_eq!(exp.before_end(true, false, RR_STEADY_WARMUP_FRAMES), None);
        assert!(matches!(
            exp.plan_write(0x1000, false, RR_STEADY_WARMUP_FRAMES),
            ExposureWritePlan::RedirectToOwned { target_slot: 1, .. }
        ));
        assert_eq!(
            exp.before_end(true, true, RR_STEADY_WARMUP_FRAMES),
            Some(ExposureCopyPlan { dest_slot: 1, dest_va: 0x1000, bytes: 16 })
        );
        assert!(!exp.is_ready_for_end());
        assert_eq!(
            exp.plan_write(0x2000, true, RR_STEADY_WARMUP_FRAMES),
            ExposureWritePlan::WriteDirect { slot: 0, bypassed_due_to_cut_or_warmup: true }
        );

        // First 7 RR steady frames bypass deferral immediately.
        assert_eq!(exp.before_end(true, false, RR_STEADY_WARMUP_FRAMES - 1), None);
        assert!(!exp.is_ready_for_end());
        assert_eq!(
            exp.plan_write(0x1000, false, RR_STEADY_WARMUP_FRAMES - 1),
            ExposureWritePlan::WriteDirect { slot: 1, bypassed_due_to_cut_or_warmup: true }
        );
    }

    #[test]
    fn counters_summary_tracks_decisions_and_histogram() {
        let mut c = OverlapCounters::default();
        c.ends_overlapped = 12;
        c.ends_serialized = 3;
        c.record_decision(&OverlapDecision::RunConcurrent);
        c.record_decision(&OverlapDecision::WaitForEnd(ConflictReason::VaOverlap));
        let s = c.format_summary();
        assert!(s.contains("ends_ov=12") && s.contains("lists_conc=1") && s.contains("lists_wait=1") && s.contains("va:1"));
    }

    #[test]
    fn cross_frame_splitter_overlaps_rr_tail_against_next_frame_geometry_with_ends_ov_gt_0() {
        let mut splitter = CrossFrameSplitter::new();
        let mut ledger = EndLedger::new();
        let mut twins = TwinPlan::new();
        let mut exposure = ExposureDefer::new();
        let mut counters = OverlapCounters::default();

        // Warm exposure ping-pong slot knowledge during earlier serial frames.
        assert_eq!(exposure.record_direct_write(0xE000), 1);
        assert_eq!(exposure.record_direct_write(0xE100), 0);

        // Frame N: RR compute pass starts the overlapped tail and forks onto COMPUTE.
        let mut rr_touch = Touch { program: RAYS_READER_ID, ..Default::default() };
        rr_touch.record_read_tex(10, ReadKind::View(RAYS_READER_ID)); // depth buffer
        rr_touch.record_write_tex(20); // RR output
        let mut rr_desc = SubmitListDesc {
            is_compute: true,
            is_rr_compute: true,
            touch: rr_touch,
            ..Default::default()
        };
        let rr_plan = splitter.plan_submit(
            true,
            true,
            true,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut rr_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(rr_plan.route, SplitQueueRoute::RrCompute);
        assert!(rr_plan.fork_gfx_to_rr);
        assert!(rr_plan.wait_tail_fence.is_none());
        assert!(splitter.in_tail());
        splitter.record_rr_fence(10);

        // Plain non-conflicting copy during Frame N tail hoists ahead onto EngineGraphics.
        let mut copy_touch = Touch { copies_only: true, ..Default::default() };
        copy_touch.record_read_tex(777, ReadKind::Copy);
        copy_touch.record_va(0x90_0000, 0x100, false, None);
        let mut copy_desc = SubmitListDesc { touch: copy_touch, ..Default::default() };
        let copy_plan = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut copy_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(copy_plan.route, SplitQueueRoute::EngineGraphics);
        assert!(copy_plan.hoist_copy_ahead);

        // Frame N post-FX/UI tail routes to TailGraphics waiting on RR fence 10 and
        // redirects the 16 B exposure write into the 256 B owned UAV buffer.
        let mut tail_touch = Touch { program: 0xAA, ..Default::default() };
        tail_touch.record_read_tex(20, ReadKind::View(0xAA));
        tail_touch.record_write_tex(30); // tonemapped backbuffer source
        tail_touch.record_va(0xE000, EXPOSURE_MEASURE_BYTES, true, None);
        let mut tail_desc = SubmitListDesc {
            is_postfx_or_ui_tail: true,
            exposure_write_va: 0xE000,
            touch: tail_touch,
            ..Default::default()
        };
        let tail_plan = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut tail_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(tail_plan.route, SplitQueueRoute::TailGraphics);
        assert_eq!(tail_plan.wait_rr_done_fence, Some(10));
        assert!(matches!(
            tail_plan.exposure_write_plan,
            Some(ExposureWritePlan::RedirectToOwned { target_slot: 1, dest_va: 0xE000, .. })
        ));
        assert!(exposure.is_pending());

        // Frame N Present seals the tail: ends_ov > 0!
        let fin1 = splitter.finalize_tail(100, &[30], &mut ledger, &mut counters);
        assert!(fin1.overlapped);
        assert_eq!(fin1.tail_fence, 100);
        assert!(fin1.is_apart);
        assert_eq!(counters.ends_overlapped, 1);

        // Frame N+1 Geometry pass 1 (disjoint targets + reads old exposure VA 0xE000)
        // runs concurrently on EngineGraphics with ZERO tail wait!
        let mut geo1_touch = Touch { program: 0x5114, ..Default::default() };
        geo1_touch.record_write_tex(500);
        geo1_touch.record_va(0xE000, EXPOSURE_MEASURE_BYTES, false, None);
        let mut geo1_desc = SubmitListDesc { touch: geo1_touch, ..Default::default() };
        let geo1_plan = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES + 1,
            false,
            99,
            &mut geo1_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(geo1_plan.route, SplitQueueRoute::EngineGraphics);
        assert_eq!(geo1_plan.wait_tail_fence, None);
        assert_eq!(geo1_plan.decision, Some(OverlapDecision::RunConcurrent));

        // Frame N+1 Depth prepass writes texture 10 (read by Frame N's RR): triggers
        // waits_for_end(100) and learns (10, RAYS_READER_ID) for Frame N+2 twin snapshot!
        let mut geo2_touch = Touch { program: 0x5115, ..Default::default() };
        geo2_touch.record_write_tex(10);
        let mut geo2_desc = SubmitListDesc { touch: geo2_touch, ..Default::default() };
        let geo2_plan = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES + 1,
            false,
            99,
            &mut geo2_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(geo2_plan.wait_tail_fence, Some(100));
        assert_eq!(geo2_plan.decision, Some(OverlapDecision::WaitForEnd(ConflictReason::TextureWriteRead)));
        assert_eq!(geo2_plan.learned_conflicts, 1);

        // Materialize learned depth twin (RAYS-exclusive -> depth_plane0_only, 1 plane).
        let (ok, rej) = twins.register_learned(|tex_id, prog, late| {
            assert_eq!((tex_id, prog, late), (10, RAYS_READER_ID, false));
            Some(depth_spec(tex_id, 4 << 20, prog))
        });
        assert_eq!((ok, rej), (1, 0));

        // Frame N+2 RR compute snapshots the depth twin (plane0 only) and flushes staged exposure.
        let mut rr2_touch = Touch { program: RAYS_READER_ID, ..Default::default() };
        rr2_touch.record_read_tex(10, ReadKind::View(RAYS_READER_ID));
        let mut rr2_desc = SubmitListDesc {
            is_compute: true,
            is_rr_compute: true,
            touch: rr2_touch,
            ..Default::default()
        };
        let rr2_plan = splitter.plan_submit(
            true,
            true,
            true,
            RR_STEADY_WARMUP_FRAMES + 2,
            false,
            100,
            &mut rr2_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(rr2_plan.exposure_copy_before_tail, Some(ExposureCopyPlan { dest_slot: 1, dest_va: 0xE000, bytes: 16 }));
        assert_eq!(rr2_plan.twin_copies_before_tail.len(), 1);
        assert!(rr2_plan.twin_copies_before_tail[0].depth_plane0_only);
        assert_eq!(rr2_plan.twin_copies_before_tail[0].planes_to_copy, 1);

        let fin2 = splitter.finalize_tail(200, &[30], &mut ledger, &mut counters);
        assert!(fin2.overlapped);
        assert_eq!(counters.ends_overlapped, 2);

        // Frame N+3 writes depth texture 10 -> resolved via UseTwin with ZERO wait!
        let mut geo3_touch = Touch { program: 0x5115, ..Default::default() };
        geo3_touch.record_write_tex(10);
        let mut geo3_desc = SubmitListDesc { touch: geo3_touch, ..Default::default() };
        let geo3_plan = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES + 3,
            false,
            150,
            &mut geo3_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(geo3_plan.wait_tail_fence, None);
        assert!(matches!(geo3_plan.decision, Some(OverlapDecision::UseTwin(_))));
        assert_eq!(geo3_plan.active_twin_bindings.len(), 1);
        assert!(geo3_plan.active_twin_bindings[0].depth_plane0_only);

        // When GPU completes fence 200 before next submission, ends_finished_free increments.
        let mut geo4_desc = SubmitListDesc::default();
        let geo4_plan = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES + 3,
            false,
            200,
            &mut geo4_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(geo4_plan.wait_tail_fence, None);
        assert_eq!(counters.ends_finished_free, 1);
        assert!(counters.format_summary().contains("ends_ov=2"));
    }

    #[test]
    fn cross_frame_splitter_whole_heap_wide_view_hazard_rejection_sorts_out_and_batch_split() {
        // Mixed batch split: [0: pre-RR gfx, 1..3: RR compute, 3..5: post-FX/UI tail].
        let part = SplitBatchPartition::plan(&[
            (false, false),
            (true, true),
            (true, false),
            (false, false),
            (false, false),
        ]);
        assert!(part.has_split());
        assert_eq!(part.prefix_gfx, vec![0]);
        assert_eq!(part.rr_compute, vec![1, 2]);
        assert_eq!(part.tail_gfx, vec![3, 4]);

        let no_split = SplitBatchPartition::plan(&[(false, false), (false, false)]);
        assert!(!no_split.has_split());
        assert_eq!(no_split.prefix_gfx, vec![0, 1]);

        let mut splitter = CrossFrameSplitter::new();
        let mut ledger = EndLedger::new();
        let mut twins = TwinPlan::new();
        let mut exposure = ExposureDefer::new();
        let mut counters = OverlapCounters::default();
        let late_twin = twins.register(texel_spec(88, 1, 1, 1, true, 0x99)).unwrap();

        // Frame N tail writes narrow VA range [0x2000_0000, 0x2000_1000).
        let mut rr_touch = Touch { program: RAYS_READER_ID, ..Default::default() };
        rr_touch.record_va(0x2000_0000, 0x1000, true, None);
        rr_touch.record_write_tex(88);
        let mut rr_desc = SubmitListDesc {
            is_compute: true,
            is_rr_compute: true,
            touch: rr_touch,
            ..Default::default()
        };
        let _ = splitter.plan_submit(
            true,
            true,
            true,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut rr_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        let fin = splitter.finalize_tail(50, &[], &mut ledger, &mut counters);
        assert!(fin.overlapped);

        // Whole-heap shader view (>= WHOLE_HEAP_VIEW_BYTES = 16 MiB) covering Frame N's
        // written address must NOT trigger a false VaOverlap wait.
        let mut wide_touch = Touch { program: 0x333, ..Default::default() };
        wide_touch.record_va(0x2000_0000, WHOLE_HEAP_VIEW_BYTES, false, None);
        let mut wide_desc = SubmitListDesc { touch: wide_touch, ..Default::default() };
        let wide_plan = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut wide_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(wide_plan.wait_tail_fence, None);
        assert_eq!(wide_plan.decision, Some(OverlapDecision::RunConcurrent));

        // Conservative zero-length VA read expands to UNSAID_RANGE_BYTES (64 KiB) and
        // MUST reject via waits_for_end(VaOverlap) + restore stale twin override.
        let mut unsaid_va_touch = Touch {
            program: 0x99,
            twin_overrides: vec![(88, late_twin.slot)],
            ..Default::default()
        };
        unsaid_va_touch.record_write_tex(88); // list also writes -> sorts_out restores
        unsaid_va_touch.record_va(0x2000_0000, 0, false, None);
        let mut unsaid_desc = SubmitListDesc { touch: unsaid_va_touch, ..Default::default() };
        let unsaid_plan = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut unsaid_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(unsaid_plan.stale_twin_restores.len(), 1);
        assert_eq!(unsaid_plan.stale_twin_restores[0].reason, "list_also_writes");
        assert_eq!(unsaid_plan.wait_tail_fence, Some(50));
        assert!(matches!(unsaid_plan.decision, Some(OverlapDecision::WaitForEnd(_))));
    }

    #[test]
    fn cross_frame_splitter_enforces_warmup_cut_and_ineligible_bypasses() {
        let mut splitter = CrossFrameSplitter::new();
        let mut ledger = EndLedger::new();
        let mut twins = TwinPlan::new();
        let mut exposure = ExposureDefer::new();
        let mut counters = OverlapCounters::default();

        // Warmup < 8 or ineligible never opens a tail and keeps ends_ov == 0.
        for &(eligible, can_split, steady, cut) in &[
            (false, true, RR_STEADY_WARMUP_FRAMES, false),
            (true, false, RR_STEADY_WARMUP_FRAMES, false),
            (true, true, RR_STEADY_WARMUP_FRAMES - 1, false),
            (true, true, RR_STEADY_WARMUP_FRAMES, true),
        ] {
            let mut rr_desc = SubmitListDesc {
                is_compute: true,
                is_rr_compute: true,
                ..Default::default()
            };
            let plan = splitter.plan_submit(
                eligible,
                can_split,
                true,
                steady,
                cut,
                0,
                &mut rr_desc,
                &mut ledger,
                &mut twins,
                &mut exposure,
                &mut counters,
            );
            assert_eq!(plan.route, SplitQueueRoute::EngineGraphics);
            assert!(!plan.fork_gfx_to_rr);
            let fin = splitter.finalize_tail(10, &[], &mut ledger, &mut counters);
            assert!(!fin.overlapped);
        }
        assert_eq!(counters.ends_overlapped, 0);

        // Start a valid overlapped frame with pending exposure, then trigger a cut:
        // on_cut_or_resize must return both the unwaited tail fence and exposure copy.
        let _ = exposure.record_direct_write(0x1000);
        let _ = exposure.record_direct_write(0x2000);
        let mut rr_desc = SubmitListDesc {
            is_compute: true,
            is_rr_compute: true,
            exposure_write_va: 0x1000,
            ..Default::default()
        };
        let _ = splitter.plan_submit(
            true,
            true,
            true,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut rr_desc,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert!(exposure.is_pending());
        let fin = splitter.finalize_tail(77, &[], &mut ledger, &mut counters);
        assert!(fin.overlapped);
        assert_eq!(counters.ends_overlapped, 1);

        let (wait_f, exp_copy) = splitter.on_cut_or_resize(&mut ledger, &mut exposure);
        assert_eq!(wait_f, Some(77));
        assert_eq!(exp_copy, Some(ExposureCopyPlan { dest_slot: 1, dest_va: 0x1000, bytes: 16 }));
        assert!(!splitter.tail_in_flight());
        assert!(!exposure.is_pending());
    }

    #[test]
    fn cross_frame_splitter_rejects_direct_rr_from_compute_and_latches_mid_tail_rejoin() {
        let mut splitter = CrossFrameSplitter::new();
        let mut ledger = EndLedger::new();
        let mut twins = TwinPlan::new();
        let mut exposure = ExposureDefer::new();
        let mut counters = OverlapCounters::default();

        // A DIRECT command list flagged `is_rr_compute` must NEVER route to `RrCompute`.
        let mut direct_rr = SubmitListDesc {
            is_compute: false,
            is_rr_compute: true,
            ..Default::default()
        };
        let p0 = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut direct_rr,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(p0.route, SplitQueueRoute::EngineGraphics);
        assert!(!p0.fork_gfx_to_rr);
        assert!(!splitter.in_tail());

        // Start a genuine COMPUTE RR tail, then inject a mid-tail RT boundary:
        // must rejoin EngineGraphics after waiting on RR fence and stay there.
        let mut cmp_rr = SubmitListDesc {
            is_compute: true,
            is_rr_compute: true,
            ..Default::default()
        };
        let p1 = splitter.plan_submit(
            true,
            true,
            true,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut cmp_rr,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(p1.route, SplitQueueRoute::RrCompute);
        splitter.record_rr_fence(25);

        let mut rt_mid = SubmitListDesc {
            has_rt_boundary: true,
            ..Default::default()
        };
        let p2 = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut rt_mid,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(p2.route, SplitQueueRoute::EngineGraphics);
        assert_eq!(p2.wait_rr_done_fence, Some(25));
        assert_eq!(counters.ends_serialized, 1);

        // Following post-FX list must NOT jump back onto TailGraphics.
        let mut post_after_rt = SubmitListDesc {
            is_postfx_or_ui_tail: true,
            ..Default::default()
        };
        let p3 = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut post_after_rt,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(p3.route, SplitQueueRoute::EngineGraphics);
        assert!(!p3.hoist_copy_ahead);
        assert_eq!(counters.ends_serialized, 1);

        let fin = splitter.finalize_tail(88, &[], &mut ledger, &mut counters);
        assert!(!fin.is_apart);
    }

    #[test]
    fn cross_frame_splitter_starts_direct_rr_tail_on_tail_graphics_never_compute() {
        let mut splitter = CrossFrameSplitter::new();
        let mut ledger = EndLedger::new();
        let mut twins = TwinPlan::new();
        let mut exposure = ExposureDefer::new();
        let mut counters = OverlapCounters::default();

        // Inline DIRECT DLSS-RR evaluation opens on TailGraphics (never RrCompute -> 0 WRONG_TYPE).
        let mut rr_touch = Touch::default();
        rr_touch.record_read_tex(10, ReadKind::View(RAYS_READER_ID));
        rr_touch.record_write_tex(20);
        let mut rr_direct = SubmitListDesc {
            is_compute: false,
            is_rr_compute: false,
            is_rr_tail_direct: true,
            touch: rr_touch,
            ..Default::default()
        };
        let p0 = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut rr_direct,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(p0.route, SplitQueueRoute::TailGraphics);
        assert!(!p0.fork_gfx_to_rr);
        assert!(splitter.in_tail());
        assert_eq!(counters.rr_compute_splits, 0);
        assert_eq!(counters.tail_graphics_splits, 1);

        // Unsaid DIRECT RR tail must stay fail-closed (no fake ends_ov).
        let mut unsaid_rr = SubmitListDesc {
            is_rr_tail_direct: true,
            is_unsaid: true,
            ..Default::default()
        };
        let mut s2 = CrossFrameSplitter::new();
        let mut l2 = EndLedger::new();
        let mut c2 = OverlapCounters::default();
        let pu = s2.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut unsaid_rr,
            &mut l2,
            &mut twins,
            &mut exposure,
            &mut c2,
        );
        assert_eq!(pu.route, SplitQueueRoute::EngineGraphics);
        assert!(!s2.in_tail());

        // Real tail fence 41 seals Frame N: ends_ov == 1, conflicting Frame N+1 write waits on 41.
        let fin = splitter.finalize_tail(41, &[20], &mut ledger, &mut counters);
        assert!(fin.overlapped);
        assert_eq!(fin.tail_fence, 41);
        assert_eq!(counters.ends_overlapped, 1);

        let mut next_conflict = SubmitListDesc::default();
        next_conflict.touch.record_write_tex(10);
        let p1 = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES + 1,
            false,
            40,
            &mut next_conflict,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(p1.wait_tail_fence, Some(41));
        assert!(matches!(p1.decision, Some(OverlapDecision::WaitForEnd(_))));
    }

    #[test]
    fn bnt230_phase2_engine_graphics_does_not_pollute_end_ledger_textures() {
        let mut splitter = CrossFrameSplitter::new();
        let mut ledger = EndLedger::new();
        let mut twins = TwinPlan::new();
        let mut exposure = ExposureDefer::new();
        let mut counters = OverlapCounters::default();

        // Open Frame N tail with inline DIRECT RR (cleared on GRAPHICS deferral).
        let mut rr_direct = SubmitListDesc {
            is_rr_tail_direct: true,
            ..Default::default()
        };
        rr_direct.touch.record_write_tex(100);
        let _ = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut rr_direct,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        splitter.set_tail_routed_any(false);
        ledger.begin();

        // Phase 2 list with CPU readback routes to EngineGraphics -> must NOT pollute reads/writes,
        // while keeping `hands_over_to_cpu` conservative for `is_apart()`.
        let mut readback_gfx = SubmitListDesc {
            has_cpu_readback: true,
            ..Default::default()
        };
        readback_gfx.touch.record_write_tex(200);
        readback_gfx.touch.record_read_tex(201, ReadKind::View(0));
        let p_rb = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut readback_gfx,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(p_rb.route, SplitQueueRoute::EngineGraphics);
        assert_eq!(ledger.writes_len(), 0);
        assert_eq!(ledger.reads_len(), 0);
        assert_eq!(ledger.tail_lists_n(), 0);

        // Phase 2 pure post-FX list routes to TailGraphics -> recorded with POSTFX origin.
        let mut postfx = SubmitListDesc {
            is_postfx_or_ui_tail: true,
            ..Default::default()
        };
        postfx.touch.record_read_tex(300, ReadKind::View(0));
        let p_fx = splitter.plan_submit(
            true,
            true,
            false,
            RR_STEADY_WARMUP_FRAMES,
            false,
            0,
            &mut postfx,
            &mut ledger,
            &mut twins,
            &mut exposure,
            &mut counters,
        );
        assert_eq!(p_fx.route, SplitQueueRoute::TailGraphics);
        assert_eq!(ledger.tail_lists_n(), 1);
        assert_eq!(ledger.read_origin_of(300), "postfx");

        let fin = splitter.finalize_tail(55, &[], &mut ledger, &mut counters);
        assert!(fin.overlapped);
        assert!(!fin.is_apart);

        // Frame N+1 writing textures from `rr_direct` (100) or `EngineGraphics` readback (200/201)
        // must NOT trigger WaitForEnd.
        let mut next_free = Touch::default();
        next_free.record_write_tex(100);
        next_free.record_write_tex(200);
        next_free.record_write_tex(201);
        assert_eq!(ledger.check_next_frame_list(&next_free, &twins), OverlapDecision::RunConcurrent);

        // Frame N+1 writing `postfx`'s read texture (300) MUST still wait.
        let mut next_conflict = Touch::default();
        next_conflict.record_write_tex(300);
        assert_eq!(
            ledger.check_next_frame_list(&next_conflict, &twins),
            OverlapDecision::WaitForEnd(ConflictReason::TextureWriteRead)
        );
    }
}
