//! The reflections' hit distance for DLSS Ray Reconstruction (`DLSSD.SpecularHitDistance`),
//! and for FSR's Ray Regeneration later: how far each reflected ray went, which lets the
//! denoiser move a reflection with its own depth instead of the surface's (less smear) and
//! keep mirror-like ones sharp.
//!
//! Ported from `57-larp-more-better` (`af6892c`, `crates/larp-gpu/src/rrhit.rs`, originally
//! `rickestrickster/larp` v1.3.0-rr-release, GPL-3.0-or-later).
//!
//! When the reflection temporal resolve (`CS_TemporalResolve2_Opaque_FrameStatistics`,
//! `71883e40620a567a`) runs, the view 16 dwords into its second root table is an `RGBA16F`
//! texture whose active reflection region holds the signed world-space hit distance in red.
//! [`snapshot`] reads the active reflection dimensions from [`REFL_CBV`] (`(0, 1032)`), copies
//! that exact active region into one of a 4-slot lease-ring (`Arc::strong_count == 1`),
//! invalidates obsolete rings before reallocating outside the mutex on resize, and stamps
//! every snapshot with `(frame, seq)` so stale guides are never exposed.

#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::HostList;

/// The program whose dispatch the snapshot is taken at.
pub(crate) const RESOLVE: &str = "71883e40620a567a";
/// Its hit-distance texture view: the second root table, 16 dwords (+64 bytes) in.
pub(crate) const VIEW: (usize, u64) = (1, 16);
/// Its reflection-dimensions constant buffer view: the first root table, 1032 dwords (+4128 bytes) in.
/// Bytes `0..8` hold `[reflection_width, reflection_height]` as little-endian `f32`.
pub(crate) const REFL_CBV: (usize, u64) = (0, 1032);
/// Size in bytes of one console view descriptor record.
pub(crate) const VIEW_DESCRIPTOR_BYTES: u64 = 32;
/// Snapshots in turn, none written while an earlier frame's decode may read it.
const RING: usize = 4;
/// The snapshots' state between their copies: compute shader read only (legal on both Direct and Compute lists).
pub(crate) const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// `#4029` / `01-vodka` (`b97d1a94`): whether the reflection distance/motion copy path is enabled.
/// Disabled when `LARP_RR_RAW` Beer boot mode owns full-res hit distance directly (`W17D-1`).
pub(crate) fn enabled() -> bool {
    !crate::rrraw::state::boot_mode() && asked()
}

/// Whether `LARP_RR_HIT` allows the `#4029` pooled snapshot/motion path (`=0` or `=old` disables).
pub(super) fn asked() -> bool {
    static NEW: OnceLock<bool> = OnceLock::new();
    *NEW.get_or_init(|| {
        !super::hit_off()
            && !std::env::var("LARP_RR_HIT").is_ok_and(|s| s.trim().eq_ignore_ascii_case("old"))
    })
}

/// Counts allocations refused because the `#4029` pool was busy or over budget.
#[allow(dead_code)]
pub(super) static BUSY: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    size: [u32; 2],
    format: DXGI_FORMAT,
    heap_type: D3D12_HEAP_TYPE,
}

impl Key {
    fn new(size: [u32; 2], format: DXGI_FORMAT) -> Self {
        Self { size, format, heap_type: super::convert::DEFAULT_HEAP.Type }
    }
}

struct Slot {
    key: Key,
    texture: ID3D12Resource,
}

// SAFETY: immutable metadata and a free-threaded D3D12 resource. Recording lists retain `Arc<Slot>`
// through retirement before another write can select the slot.
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

/// Bounded 3-4 slot retired-texture reuse pool (`01-vodka` / `#4029`).
#[derive(Default)]
pub(super) struct Pool(Vec<Arc<Slot>>);

fn idle<T>(slots: &mut [Arc<T>]) -> Option<usize> {
    slots.iter_mut().position(|s| Arc::get_mut(s).is_some())
}

/// Never shrink the warm working set just because pressure fluctuated. Keep 3 warm slots for
/// frames in flight; trim only an unused 4th spare slot under level-3 pressure.
fn reuse<T>(slots: &mut Vec<Arc<T>>, pressure: u32, matches: impl Fn(&T) -> bool) -> Option<Arc<T>> {
    // Re-check compatibility at selection time in case a busy old allocation retired after retain.
    let index = slots.iter_mut().position(|s| matches(s) && Arc::get_mut(s).is_some())?;
    let slot = slots[index].clone();
    if pressure >= 3
        && slots.len() > 3
        && let Some(i) = idle(slots)
    {
        slots.swap_remove(i);
    }
    Some(slot)
}

/// Allow growing a cold pool up to 3 slots under any pressure, and a 4th spare only at pressure 0
/// when the spare allocation still fits within the VRAM target.
fn can_grow(count: usize, pressure: u32, fits_budget: impl FnOnce() -> bool) -> bool {
    count < 3 || (count == 3 && pressure == 0 && fits_budget())
}

/// Validates that a traced reflection grid matches full or half render dimensions.
#[allow(dead_code)]
pub(super) fn fits(size: [u32; 2], render: [u32; 2]) -> bool {
    size == render || size == render.map(|n| n.div_ceil(2)) || size == render.map(|n| n / 2)
}

fn pressure_level(figures: Option<crate::cardmem::Figures>) -> u32 {
    let Some(m) = figures else { return 0 };
    if m.budget == 0 {
        return 0;
    }
    let target = m.target();
    if m.used >= m.budget {
        3
    } else if m.used >= target {
        2
    } else if m.used >= target.saturating_mul(9) / 10 {
        1
    } else {
        0
    }
}

impl Pool {
    pub(super) fn output(&mut self, list: &HostList, size: [u32; 2]) -> Option<ID3D12Resource> {
        let slot = self.reserve(Key::new(size, DXGI_FORMAT_R16G16_FLOAT))?;
        let texture = slot.texture.clone();
        list.hold(Box::new(slot));
        Some(texture)
    }

    fn reserve(&mut self, key: Key) -> Option<Arc<Slot>> {
        // Keep busy slots alive across resizes; never grow past 4 live allocations.
        self.0.retain(|s| s.key == key || Arc::strong_count(s) > 1);
        let figures = crate::cardmem::figures();
        let pressure = pressure_level(figures);
        if let Some(slot) = reuse(&mut self.0, pressure, |s| s.key == key) {
            return Some(slot);
        }
        let Key { size, format, .. } = key;
        if !can_grow(self.0.len(), pressure, || {
            let bytes = u64::from(size[0]) * u64::from(size[1]) * 8;
            figures.is_none_or(|m| m.used.saturating_add(bytes) <= m.target())
        }) {
            BUSY.fetch_add(1, Relaxed);
            return None;
        }
        let texture = super::convert::create_texture(&crate::host::host()?.device, size, format).ok()?;
        let slot = Arc::new(Slot { key, texture });
        self.0.push(slot.clone());
        Some(slot)
    }
}

/// A captured hit-distance snapshot paired atomically with its active guide dimensions and
/// a per-slot in-flight lease that prevents ring wrap from overwriting the texture until
/// every producer and consumer command list referencing it has reset.
pub(crate) struct Snapshot {
    pub(crate) texture: ID3D12Resource,
    pub(crate) size: [u32; 2],
    pub(crate) lease: Arc<()>,
}

struct Published {
    index: usize,
    seq: u64,
    frame: u64,
}

struct RingSlot<T> {
    texture: T,
    lease: Arc<()>,
}

struct Ring<T> {
    size: [u32; 2],
    generation: u64,
    next: usize,
    newest: Option<Published>,
    /// Monotonic `(frame, seq)` high-water mark for this ring generation, retained even when
    /// `newest` is cleared on slot reclamation so a stalled older producer cannot publish later.
    last_published: Option<(u64, u64)>,
    slots: Vec<RingSlot<T>>,
}

struct Acquired<T> {
    generation: u64,
    seq: u64,
    index: usize,
    texture: T,
    lease: Arc<()>,
    retired: Vec<T>,
}

enum AcquireStep<T> {
    Ready(Acquired<T>),
    NeedAlloc { generation: u64 },
    BusyOrStale,
}

struct RingState<T> {
    generation: u64,
    seq: u64,
    latest_frame: u64,
    ring: Option<Ring<T>>,
}

impl<T: Clone> RingState<T> {
    const fn new() -> Self {
        Self { generation: 0, seq: 0, latest_frame: 0, ring: None }
    }

    /// Invalidates any published snapshot for `frame` or earlier (ignoring stale older-frame calls)
    /// and bumps the generation so in-flight pre-invalidation recordings cannot publish a stale guide.
    fn invalidate_for_frame(&mut self, frame: u64) {
        if frame < self.latest_frame {
            return;
        }
        self.latest_frame = frame;
        self.generation = self.generation.wrapping_add(1).max(1);
        if let Some(ring) = self.ring.as_mut() {
            ring.newest = None;
            ring.last_published = None;
            ring.generation = self.generation;
        }
    }

    /// Releases the ring's stored textures for drop outside the mutex (in-flight command lists
    /// retain their own cloned COM references) and invalidates any in-flight publication.
    fn take_all(&mut self) -> Vec<T> {
        self.generation = self.generation.wrapping_add(1).max(1);
        self.ring
            .take()
            .map_or_else(Vec::new, |old| old.slots.into_iter().map(|s| s.texture).collect())
    }

    /// Picks the next idle slot (`Arc::strong_count(&slot.lease) == 1`) in the existing ring.
    /// If every slot is still held by an in-flight producer/consumer list, invalidates `frame`
    /// and returns `None` so an active texture is never overwritten.
    fn take_free_slot(&mut self, frame: u64, retired: Vec<T>) -> Option<Acquired<T>> {
        let ring = self.ring.as_mut()?;
        let len = ring.slots.len();
        if len == 0 {
            self.invalidate_for_frame(frame);
            return None;
        }
        for offset in 0..len {
            let index = ring.next.wrapping_add(offset) % len;
            if Arc::strong_count(&ring.slots[index].lease) == 1 {
                if ring.newest.as_ref().is_some_and(|p| p.index == index) {
                    ring.newest = None;
                }
                ring.next = index.wrapping_add(1) % len;
                self.latest_frame = frame;
                self.seq = self.seq.wrapping_add(1).max(1);
                let slot = &ring.slots[index];
                return Some(Acquired {
                    generation: ring.generation,
                    seq: self.seq,
                    index,
                    texture: slot.texture.clone(),
                    lease: Arc::clone(&slot.lease),
                    retired,
                });
            }
        }
        self.invalidate_for_frame(frame);
        None
    }

    /// Fast path under `RINGS`: acquires an idle slot if the current ring already matches `active`,
    /// or invalidates `frame` and requests an out-of-lock allocation when a resize is needed.
    fn try_acquire_existing(&mut self, active: [u32; 2], frame: u64) -> AcquireStep<T> {
        if frame < self.latest_frame {
            return AcquireStep::BusyOrStale;
        }
        if active[0] == 0 || active[1] == 0 {
            self.invalidate_for_frame(frame);
            return AcquireStep::BusyOrStale;
        }
        if self.ring.as_ref().is_none_or(|r| r.size != active) {
            self.invalidate_for_frame(frame);
            return AcquireStep::NeedAlloc { generation: self.generation };
        }
        match self.take_free_slot(frame, Vec::new()) {
            Some(acq) => AcquireStep::Ready(acq),
            None => AcquireStep::BusyOrStale,
        }
    }

    /// Installs a freshly allocated candidate ring (built outside `RINGS`), returning
    /// `(Option<Acquired<T>>, unused_to_drop_outside_lock)` so neither replaced nor discarded
    /// textures are ever dropped while holding the mutex.
    fn install_and_acquire(
        &mut self,
        active: [u32; 2],
        frame: u64,
        expected_generation: u64,
        candidate: Vec<T>,
    ) -> (Option<Acquired<T>>, Vec<T>) {
        if self.generation != expected_generation
            || frame < self.latest_frame
            || active[0] == 0
            || active[1] == 0
            || candidate.len() != RING
        {
            return (None, candidate);
        }
        self.generation = self.generation.wrapping_add(1).max(1);
        let slots = candidate
            .into_iter()
            .map(|texture| RingSlot { texture, lease: Arc::new(()) })
            .collect();
        let retired = self
            .ring
            .replace(Ring {
                size: active,
                generation: self.generation,
                next: 0,
                newest: None,
                last_published: None,
                slots,
            })
            .map_or_else(Vec::new, |old| old.slots.into_iter().map(|s| s.texture).collect());
        (self.take_free_slot(frame, retired), Vec::new())
    }

    #[cfg(test)]
    fn acquire(
        &mut self,
        active: [u32; 2],
        frame: u64,
        alloc: impl FnOnce([u32; 2]) -> Option<Vec<T>>,
    ) -> Option<Acquired<T>> {
        match self.try_acquire_existing(active, frame) {
            AcquireStep::Ready(acq) => Some(acq),
            AcquireStep::BusyOrStale => None,
            AcquireStep::NeedAlloc { generation } => {
                let candidate = alloc(active)?;
                let (acq, unused) = self.install_and_acquire(active, frame, generation, candidate);
                drop(unused);
                acq
            }
        }
    }

    /// Publishes slot `index` as newest only if it belongs to the current ring generation,
    /// does not regress the frame epoch, and is strictly newer than any published sequence.
    fn publish(&mut self, generation: u64, seq: u64, index: usize, frame: u64) -> bool {
        if frame < self.latest_frame {
            return false;
        }
        let Some(ring) = self.ring.as_mut() else {
            return false;
        };
        if ring.generation != generation || index >= ring.slots.len() {
            return false;
        }
        if ring.last_published.is_some_and(|(pf, ps)| frame < pf || seq <= ps) {
            return false;
        }
        if ring.newest.as_ref().is_some_and(|p| frame < p.frame || seq <= p.seq) {
            return false;
        }
        self.latest_frame = frame;
        ring.last_published = Some((frame, seq));
        ring.newest = Some(Published { index, seq, frame });
        true
    }

    /// Returns the newest snapshot paired with a live slot lease only when captured for `current_frame`.
    fn newest_for_frame(&self, current_frame: u64) -> Option<(T, [u32; 2], Arc<()>)> {
        let ring = self.ring.as_ref()?;
        let pub_rec = ring.newest.as_ref()?;
        if pub_rec.frame != current_frame {
            return None;
        }
        ring.slots
            .get(pub_rec.index)
            .map(|s| (s.texture.clone(), ring.size, Arc::clone(&s.lease)))
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for RingState<ID3D12Resource> {}

static RINGS: Mutex<RingState<ID3D12Resource>> = Mutex::new(RingState::new());
static FULL_RES_REFL: AtomicBool = AtomicBool::new(false);

/// Updates whether the title's stochastic reflections run at full render resolution
/// (`true` for GI-Ultra / tier 3; `false` for GI-High and below, where reflections
/// populate the top-left quarter of the hit-distance texture).
pub fn set_full_res_reflections(full: bool) {
    FULL_RES_REFL.store(full, Relaxed);
}

/// `LARP_RR_HIT_DISTANCE=0` turns the guide off (on by default while ray reconstruction runs).
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_RR_HIT_DISTANCE")
            .map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Computes `base + dwords * 4` and verifies that both the root-table base and the full
/// [`VIEW_DESCRIPTOR_BYTES`] descriptor record lie aligned within `[heap_start, heap_end)`.
pub(crate) fn checked_descriptor_handle(
    base: u64,
    dwords: u64,
    heap_start: u64,
    heap_end: u64,
) -> Option<u64> {
    if heap_start == 0 || heap_end <= heap_start {
        return None;
    }
    if base < heap_start || base >= heap_end {
        return None;
    }
    if (base - heap_start) % VIEW_DESCRIPTOR_BYTES != 0 {
        return None;
    }
    let offset = dwords.checked_mul(4)?;
    if offset % VIEW_DESCRIPTOR_BYTES != 0 {
        return None;
    }
    let handle = base.checked_add(offset)?;
    let record_end = handle.checked_add(VIEW_DESCRIPTOR_BYTES)?;
    (handle >= heap_start && record_end <= heap_end).then_some(handle)
}

/// Reads the `[reflection_width, reflection_height]` little-endian `f32` pair from the resolve
/// pass's reflection-dimensions CBV (`REFL_CBV`) via [`crate::host::read_into`].
pub(crate) fn read_cbv_refl_size(addr: u64, size: u32) -> Option<[f32; 2]> {
    if addr == 0 || size < 8 {
        return None;
    }
    if crate::regions::touches_taken(addr as usize, 8) {
        return None;
    }
    let mut bytes = [0u8; 8];
    if !crate::host::read_into(addr as *const u8, &mut bytes) {
        return None;
    }
    Some([
        f32::from_le_bytes(bytes[0..4].try_into().ok()?),
        f32::from_le_bytes(bytes[4..8].try_into().ok()?),
    ])
}

/// Resolves the active guide dimensions inside `source_size` from the resolve's
/// reflection-size CBV (`cbv_refl_size`). Suppresses (`None`) ambiguous full-res
/// sources when the CBV is missing or invalid rather than stretching a quarter-frame.
pub(crate) fn resolve_active_size(
    source_size: [u32; 2],
    cbv_refl_size: Option<[f32; 2]>,
    render_size: Option<[u32; 2]>,
) -> Option<[u32; 2]> {
    if source_size[0] == 0 || source_size[1] == 0 {
        return None;
    }
    if let Some([rw, rh]) = cbv_refl_size
        && rw.is_finite()
        && rh.is_finite()
        && rw >= 1.0
        && rh >= 1.0
        && rw <= source_size[0] as f32 + 0.5
        && rh <= source_size[1] as f32 + 0.5
    {
        let w = (rw.round() as u32).clamp(1, source_size[0]);
        let h = (rh.round() as u32).clamp(1, source_size[1]);
        return Some([w, h]);
    }
    if let Some([rw, rh]) = render_size
        && rw > 0
        && rh > 0
        && source_size[0] <= rw.div_ceil(2)
        && source_size[1] <= rh.div_ceil(2)
    {
        return Some(source_size);
    }
    None
}

/// Resolves active hit-distance guide dimensions, falling back to the GI tier's
/// reflection resolution (`full_res_refl`) when `cbv_refl_size` is unavailable (`None`)
/// on a full-res source texture. Invalid/out-of-range CBV values remain suppressed (`None`).
pub(crate) fn resolve_active_size_for_tier(
    source_size: [u32; 2],
    cbv_refl_size: Option<[f32; 2]>,
    render_size: Option<[u32; 2]>,
    full_res_refl: bool,
) -> Option<[u32; 2]> {
    if source_size[0] == 0 || source_size[1] == 0 {
        return None;
    }
    if let Some(active) = resolve_active_size(source_size, cbv_refl_size, render_size) {
        return Some(active);
    }
    if cbv_refl_size.is_none() {
        if full_res_refl {
            Some(source_size)
        } else {
            Some([source_size[0].div_ceil(2), source_size[1].div_ceil(2)])
        }
    } else {
        None
    }
}

/// The D3D12 source copy box covering `[0..active[0], 0..active[1]]`.
pub(crate) fn copy_box(active: [u32; 2]) -> D3D12_BOX {
    D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: active[0],
        bottom: active[1],
        back: 1,
    }
}

pub(crate) fn invalidate_for_frame(frame: u64) {
    let mut rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
    rings.invalidate_for_frame(frame);
}

pub(crate) fn invalidate() {
    invalidate_for_frame(crate::frame::current());
}

/// Releases cached snapshot ring textures (e.g. under VRAM pressure or guide reset),
/// dropping COM handles outside the mutex while leaving in-flight command-list clones alive.
pub(crate) fn release() {
    let retired = {
        let mut rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
        rings.take_all()
    };
    drop(retired);
}

fn snapshot_texture(device: &ID3D12Device, size: [u32; 2]) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation into our own out value.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut made) }.ok()?;
    let made = made?;
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
    Some(made)
}

/// At the resolve's dispatch on `list`: copies the active guide region of its hit-distance
/// texture (`source`, a title texture) into the next idle ring snapshot.
pub(crate) fn snapshot(list: &HostList, source: usize, cbv_refl_size: Option<[f32; 2]>, frame: u64) {
    if !wanted() || !crate::dlss::rr_active() {
        return;
    }
    if source == 0 {
        invalidate_for_frame(frame);
        return;
    }
    let Some(texture) = crate::resource::host_resource(source as crate::object::This) else {
        invalidate_for_frame(frame);
        return;
    };
    let Some(copy) = crate::resource::host_copy(source as crate::object::This) else {
        invalidate_for_frame(frame);
        return;
    };
    let Some(layout) = list.layout_now(&copy) else {
        invalidate_for_frame(frame);
        return;
    };
    // SAFETY: a live texture's description.
    let desc = unsafe { texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width < 1
        || desc.Width > u64::from(u32::MAX)
        || desc.Height < 1
    {
        invalidate_for_frame(frame);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                format = desc.Format.0,
                width = desc.Width,
                height = desc.Height,
                "DLSS Ray Reconstruction: the reflections' hit distance is not where it was looked for (no guide)"
            );
        }
        return;
    }
    let source_size = [desc.Width as u32, desc.Height];
    let render_size = crate::dlss::live_sizes().map(|(render, _)| render);
    let Some(active) =
        resolve_active_size_for_tier(source_size, cbv_refl_size, render_size, FULL_RES_REFL.load(Relaxed))
    else {
        invalidate_for_frame(frame);
        static AMBIG: AtomicBool = AtomicBool::new(false);
        if !AMBIG.swap(true, Relaxed) {
            tracing::info!(
                source = format_args!("{}x{}", source_size[0], source_size[1]),
                "DLSS Ray Reconstruction: active reflection guide dimensions unavailable from resolve CBV (suppressing guide)"
            );
        }
        return;
    };
    let Some(host) = crate::host::host() else {
        invalidate_for_frame(frame);
        return;
    };
    let step = {
        let mut rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
        rings.try_acquire_existing(active, frame)
    };
    let (acquired, unused) = match step {
        AcquireStep::Ready(acq) => (Some(acq), Vec::new()),
        AcquireStep::BusyOrStale => (None, Vec::new()),
        AcquireStep::NeedAlloc { generation } => {
            let Some(candidate): Option<Vec<ID3D12Resource>> =
                (0..RING).map(|_| snapshot_texture(&host.device, active)).collect()
            else {
                return;
            };
            let mut rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
            rings.install_and_acquire(active, frame, generation, candidate)
        }
    };
    drop(unused);
    let Some(Acquired { generation, seq, index: i, texture: snap, lease, retired }) = acquired else {
        return;
    };
    for old in &retired {
        list.keep(old);
    }
    list.hold(Box::new(lease));
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    let region = copy_box(active);
    list.mark_gpu_work();
    // SAFETY: an open list; both textures live (held by the list below); the source transitions
    // to copy source and back around the copy, ours from REST to copy destination and back.
    unsafe {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&snap),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        crate::barriers::record_state_transitions7(
            &list.list7,
            &[(&snap, REST, D3D12_RESOURCE_STATE_COPY_DEST)],
        );
        crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
        list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&region));
        crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
        crate::barriers::record_state_transitions7(
            &list.list7,
            &[(&snap, D3D12_RESOURCE_STATE_COPY_DEST, REST)],
        );
    }
    list.keep(&snap);
    list.hold(Box::new(copy));
    {
        let mut rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
        rings.publish(generation, seq, i, frame);
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(
            active = format_args!("{}x{}", active[0], active[1]),
            source = format_args!("{}x{}", source_size[0], source_size[1]),
            "DLSS Ray Reconstruction: the reflections' hit distance is taken at their temporal resolve (LARP_RR_HIT_DISTANCE)"
        );
    }
}

/// The newest snapshot paired with its active guide dimensions if captured in the current frame.
pub(crate) fn newest() -> Option<Snapshot> {
    let frame = crate::frame::current();
    let rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
    rings.newest_for_frame(frame).map(|(texture, size, lease)| Snapshot { texture, size, lease })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_size_and_tier_fallback_handle_half_full_and_invalid_cbv() {
        assert_eq!(resolve_active_size([1920, 1080], Some([960.0, 540.0]), Some([1920, 1080])), Some([960, 540]));
        assert_eq!(resolve_active_size([2688, 1560], Some([2688.0, 1560.0]), Some([2688, 1560])), Some([2688, 1560]));
        assert_eq!(resolve_active_size([960, 540], None, Some([1920, 1080])), Some([960, 540]));
        assert_eq!(resolve_active_size([1920, 1080], None, Some([1920, 1080])), None);
        assert_eq!(resolve_active_size([1920, 1080], Some([f32::NAN, 1080.0]), Some([1920, 1080])), None);
        assert_eq!(resolve_active_size([1920, 1080], Some([4096.0, 2160.0]), Some([1920, 1080])), None);

        assert_eq!(resolve_active_size_for_tier([2560, 1440], None, Some([2560, 1440]), false), Some([1280, 720]));
        assert_eq!(resolve_active_size_for_tier([1921, 1081], None, Some([1921, 1081]), false), Some([961, 541]));
        assert_eq!(resolve_active_size_for_tier([2560, 1440], None, Some([2560, 1440]), true), Some([2560, 1440]));
        assert_eq!(resolve_active_size_for_tier([960, 540], None, Some([1920, 1080]), false), Some([960, 540]));
        assert_eq!(resolve_active_size_for_tier([1920, 1080], Some([f32::NAN, 1080.0]), Some([1920, 1080]), true), None);

        set_full_res_reflections(true);
        assert!(FULL_RES_REFL.load(Relaxed));
        set_full_res_reflections(false);
        assert!(!FULL_RES_REFL.load(Relaxed));
    }

    #[test]
    fn copy_box_and_rest_state_are_compute_legal() {
        let full = copy_box([1920, 1080]);
        assert_eq!((full.left, full.top, full.right, full.bottom, full.front, full.back), (0, 0, 1920, 1080, 0, 1));
        assert_eq!(REST.0 & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0, 0);
        assert_ne!(REST.0 & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0, 0);
    }

    #[test]
    fn checked_descriptor_handle_enforces_bounds_alignment_and_overflow() {
        let heap_start = 0x1_0000_0000u64;
        let heap_end = heap_start + 256 * VIEW_DESCRIPTOR_BYTES;
        assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, heap_start, heap_end), Some(heap_start + 64));
        assert_eq!(checked_descriptor_handle(heap_start, REFL_CBV.1, heap_start, heap_end), Some(heap_start + 4128));
        let last_cbv = heap_end - VIEW_DESCRIPTOR_BYTES - REFL_CBV.1 * 4;
        assert_eq!(checked_descriptor_handle(last_cbv, REFL_CBV.1, heap_start, heap_end), Some(heap_end - VIEW_DESCRIPTOR_BYTES));
        assert_eq!(checked_descriptor_handle(last_cbv + 1, REFL_CBV.1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_start + 4, VIEW.1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_start, 1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_start, REFL_CBV.1, heap_start, heap_start + 64 * VIEW_DESCRIPTOR_BYTES), None);
        assert_eq!(checked_descriptor_handle(u64::MAX - 31, VIEW.1, u64::MAX - 255, u64::MAX), None);
        assert_eq!(checked_descriptor_handle(u64::MAX - 31, 0, u64::MAX - 255, u64::MAX), None);
    }

    #[test]
    fn ring_lease_and_invalidation_prevent_overwrite_and_stale_publish() {
        let mut state: RingState<usize> = RingState::new();
        let make = |_sz: [u32; 2]| Some((0..RING).collect::<Vec<_>>());
        let mut in_flight = Vec::new();
        for f in 1..=RING as u64 {
            let acq = state.acquire([2688, 1560], f, make).expect("free slot");
            assert_eq!(acq.index, (f - 1) as usize);
            assert!(state.publish(acq.generation, acq.seq, acq.index, f));
            in_flight.push(acq);
        }
        let (_, _, consumer_lease) = state.newest_for_frame(4).expect("frame 4 published");
        assert!(state.acquire([2688, 1560], 5, make).is_none());
        drop(in_flight.remove(3));
        assert!(state.acquire([2688, 1560], 5, make).is_none());
        drop(consumer_lease);
        let acq5 = state.acquire([2688, 1560], 5, make).expect("slot 3 released");
        assert_eq!(acq5.index, 3);
        assert!(state.publish(acq5.generation, acq5.seq, acq5.index, 5));

        // Delayed out-of-lock resize rejected after same-frame invalidation.
        let AcquireStep::NeedAlloc { generation } = state.try_acquire_existing([1920, 1080], 6) else {
            panic!("expected NeedAlloc");
        };
        state.invalidate_for_frame(6);
        let (acq, unused) = state.install_and_acquire([1920, 1080], 6, generation, vec![10, 11, 12, 13]);
        assert!(acq.is_none());
        assert_eq!(unused, vec![10, 11, 12, 13]);

        // Reclaiming published slot clears newest and blocks stalled older producer.
        let mut s2: RingState<usize> = RingState::new();
        let stalled = s2.acquire([960, 540], 20, make).unwrap();
        let newer = s2.acquire([960, 540], 20, make).unwrap();
        let _h2 = s2.acquire([960, 540], 20, make).unwrap();
        let _h3 = s2.acquire([960, 540], 20, make).unwrap();
        assert!(s2.publish(newer.generation, newer.seq, newer.index, 20));
        drop(newer);
        let reclaimer = s2.acquire([960, 540], 20, make).unwrap();
        assert_eq!(reclaimer.index, 1);
        assert!(s2.newest_for_frame(20).is_none());
        assert!(!s2.publish(stalled.generation, stalled.seq, stalled.index, 20));
        drop((stalled, reclaimer));
        assert_eq!(s2.take_all().len(), RING);
    }

    #[test]
    fn read_cbv_refl_size_skips_gpu_owned_taken_region() {
        let mut buf = [1112.0_f32, 624.0_f32];
        let addr = buf.as_mut_ptr() as usize;
        assert_eq!(read_cbv_refl_size(addr as u64, 8), Some([1112.0, 624.0]));
        assert!(crate::regions::take(addr, 8));
        assert_eq!(read_cbv_refl_size(addr as u64, 8), None);
        assert!(crate::regions::untake(addr).is_some());
        assert_eq!(read_cbv_refl_size(addr as u64, 8), Some([1112.0, 624.0]));
    }

    #[test]
    fn pool_retirement_between_pruning_and_reuse_checks_key() {
        let key = Key::new([1712, 960], DXGI_FORMAT_R16G16_FLOAT);
        for old in [
            Key { size: [1280, 720], ..key },
            Key { format: DXGI_FORMAT_R32_FLOAT, ..key },
            Key { heap_type: D3D12_HEAP_TYPE_UPLOAD, ..key },
        ] {
            let mut slots = vec![Arc::new(old)];
            let list = slots[0].clone();
            slots.retain(|s| **s == key || Arc::strong_count(s) > 1);
            drop(list);
            assert!(reuse(&mut slots, 0, |s| *s == key).is_none());
            slots.push(Arc::new(key));
            assert_eq!(*reuse(&mut slots, 3, |s| *s == key).unwrap(), key);
        }
    }

    #[test]
    fn pool_growth_pressure_trim_and_fits_validation() {
        for level in [3, 2, 1, 0, 4] {
            for count in 0..3 {
                assert!(can_grow(count, level, || false));
            }
            assert!(!can_grow(3, level, || false));
            assert_eq!(can_grow(3, level, || true), level == 0);
            assert!(!can_grow(4, level, || true));
        }
        let mut slots: Vec<_> = (0..4).map(Arc::new).collect();
        let busy = slots[0].clone();
        for level in [0, 1, 2, 1, 2] {
            let slot = reuse(&mut slots, level, |_| true).unwrap();
            assert_ne!(slot, busy);
            assert_eq!(slots.len(), 4);
        }
        for level in [3, 4, 1, 3, 0] {
            let slot = reuse(&mut slots, level, |_| true).unwrap();
            assert_ne!(slot, busy);
            assert_eq!(slots.len(), 3);
        }
        let _in_flight = slots.clone();
        assert!(reuse(&mut slots, 3, |_| true).is_none());
        assert_eq!(slots.len(), 3);
        assert_eq!(idle(&mut slots), None);

        let size = [1920, 1080];
        assert!(fits(size, size));
        assert!(fits([960, 540], size));
        assert!(fits([641, 361], [1281, 721]));
        assert!(!fits([960, 540], [1280, 720]));
    }
}
