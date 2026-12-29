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

    /// Returns `true` iff any span in `self` strictly overlaps any span in `other`.
    pub fn overlaps_spans(&self, other: &Self) -> bool {
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.spans.len() && j < other.spans.len() {
            let a = self.spans[i];
            let b = other.spans[j];
            if a.end <= b.start {
                i += 1;
            } else if b.end <= a.start {
                j += 1;
            } else {
                return true;
            }
        }
        false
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

/// Ledger recording what Frame N's tail lists read and wrote for overlap checks
/// against Frame N+1 head lists and Frame N+2 early start gating.
#[derive(Clone, Debug, Default)]
pub struct EndLedger {
    reads: Vec<(u64, Vec<ReadKind>)>,
    writes: Vec<u64>,
    read_vas: VaSpans,
    written_vas: VaSpans,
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
        self.read_vas.clear();
        self.written_vas.clear();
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
    }

    /// Merges one tail command list's [`Touch`] into this ledger.
    pub fn add_tail_list(&mut self, touch: &Touch) {
        if touch.unsaid_unknown_reads {
            self.unsaid = true;
            return;
        }
        for &(tex_id, kind) in &touch.read_textures {
            self.record_read(tex_id, kind);
        }
        for &tex_id in &touch.write_textures {
            if !self.writes.contains(&tex_id) {
                self.writes.push(tex_id);
            }
        }
        self.read_vas.merge(&touch.read_vas);
        self.written_vas.merge(&touch.written_vas);
        self.ray_structures_touched |= touch.ray_structures_touched;
        self.wrote_exposure |= touch.wrote_exposure;
        self.wrote_frame_own |= touch.wrote_frame_own;
        self.touched_few_turn_heaps |= touch.touched_few_turn_heaps;
        self.hands_over_to_cpu |= touch.asks_clock_or_query;
        if !touch.copied_twin_slots.is_empty() {
            self.record_copied_twins(&touch.copied_twin_slots);
        }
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
            || next.read_vas.overlaps_spans(&self.written_vas)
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
    pub lists_concurrent: u64,
    pub lists_waited: u64,
    pub conflict_histogram: [u64; CONFLICT_REASON_COUNT],
    pub twins_active: u64,
    pub twins_bytes: u64,
    pub twin_restores: u64,
    pub exposure_deferred: u64,
    pub exposure_cut_bypasses: u64,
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
            "ends_ov={} ends_ser={} lists_conc={} lists_wait={} twins={} ({}B) restores={} exp_def={} exp_cut={} hist=[wr:{} rw:{} va:{} rt:{} unsaid:{} exp:{} bud:{} gate:{}]",
            self.ends_overlapped,
            self.ends_serialized,
            self.lists_concurrent,
            self.lists_waited,
            self.twins_active,
            self.twins_bytes,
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
}
