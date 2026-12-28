//! Host copies of the title's textures beside the statements that fill
//! them (`crate::texevents`, `crate::mips`): what the host GPU writes into
//! them by a copy or resolve ([`host_written`]), the copy that brings a
//! view the title placed in another format up to date with the texture the
//! host writes in its memory ([`alias`]), and the detiling the statements
//! use ([`detile_into`]).
//!
//! A texture the title fills gets its bytes only at a statement of the
//! title's or a copy on the card; until the first, its host copy holds
//! zeros. Nothing reads title memory at a use. Diagnostics count a use of
//! such a texture that neither has reached ([`used`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// `LARP_ALIAS_DIRECT` (default on; set `0` to disable): copy compatible
/// aliased textures directly GPU-to-GPU via `CopyResource` instead of staging
/// through an intermediate buffer (half VRAM bandwidth, zero staging buffer,
/// zero staging barriers).
fn alias_direct_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_ALIAS_DIRECT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "alias copies: direct texture-to-texture CopyResource (LARP_ALIAS_DIRECT)");
        on
    })
}

static ALIAS_DIRECT_HITS: AtomicU64 = AtomicU64::new(0);
static ALIAS_STAGED_HITS: AtomicU64 = AtomicU64::new(0);

/// Returns a typeless format-family tag for DXGI formats that D3D12 allows
/// direct `CopyResource` between (same family => bit-compatible direct copy).
/// Excludes multi-plane depth-stencil formats (`D32_FLOAT_S8X24_UINT`, `D24_UNORM_S8_UINT`).
/// `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` shares 32-bit family `8`, narrowed by
/// [`direct_copy_compatible`] to `R32_UINT`/`R32_SINT` only so `D3D12_DEBUG=1` stays clean.
fn dxgi_typeless_family(f: DXGI_FORMAT) -> Option<u8> {
    match f {
        DXGI_FORMAT_R32G32B32A32_TYPELESS
        | DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R32G32B32A32_UINT
        | DXGI_FORMAT_R32G32B32A32_SINT => Some(1),
        DXGI_FORMAT_R32G32B32_TYPELESS
        | DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32B32_UINT
        | DXGI_FORMAT_R32G32B32_SINT => Some(2),
        DXGI_FORMAT_R16G16B16A16_TYPELESS
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16B16A16_UINT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16B16A16_SINT => Some(3),
        DXGI_FORMAT_R32G32_TYPELESS
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT => Some(4),
        DXGI_FORMAT_R10G10B10A2_TYPELESS
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R10G10B10A2_UINT => Some(5),
        DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_UINT
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8B8A8_SINT => Some(6),
        DXGI_FORMAT_R16G16_TYPELESS
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_UINT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_SINT => Some(7),
        DXGI_FORMAT_R32_TYPELESS
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R32_SINT
        | DXGI_FORMAT_R9G9B9E5_SHAREDEXP => Some(8),
        DXGI_FORMAT_R8G8_TYPELESS
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_UINT
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R8G8_SINT => Some(9),
        DXGI_FORMAT_R16_TYPELESS
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_D16_UNORM
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_UINT
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R16_SINT => Some(10),
        DXGI_FORMAT_R8_TYPELESS
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_UINT
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R8_SINT => Some(11),
        DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Some(12),
        DXGI_FORMAT_B8G8R8X8_TYPELESS
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => Some(13),
        DXGI_FORMAT_BC1_TYPELESS | DXGI_FORMAT_BC1_UNORM | DXGI_FORMAT_BC1_UNORM_SRGB => Some(14),
        DXGI_FORMAT_BC2_TYPELESS | DXGI_FORMAT_BC2_UNORM | DXGI_FORMAT_BC2_UNORM_SRGB => Some(15),
        DXGI_FORMAT_BC3_TYPELESS | DXGI_FORMAT_BC3_UNORM | DXGI_FORMAT_BC3_UNORM_SRGB => Some(16),
        DXGI_FORMAT_BC4_TYPELESS | DXGI_FORMAT_BC4_UNORM | DXGI_FORMAT_BC4_SNORM => Some(17),
        DXGI_FORMAT_BC5_TYPELESS | DXGI_FORMAT_BC5_UNORM | DXGI_FORMAT_BC5_SNORM => Some(18),
        DXGI_FORMAT_BC6H_TYPELESS | DXGI_FORMAT_BC6H_UF16 | DXGI_FORMAT_BC6H_SF16 => Some(19),
        DXGI_FORMAT_BC7_TYPELESS | DXGI_FORMAT_BC7_UNORM | DXGI_FORMAT_BC7_UNORM_SRGB => Some(20),
        _ => None,
    }
}

/// D3D12 allows direct `CopyResource` reinterpretation between
/// `R9G9B9E5_SHAREDEXP` and `R32_UINT`/`R32_SINT` (never `D32_FLOAT`,
/// `R32_FLOAT`, or `R32_TYPELESS`, keeping `D3D12_DEBUG=1` error-free).
#[inline]
fn r9g9b9e5_copy_compatible(other: DXGI_FORMAT) -> bool {
    matches!(other, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_SINT)
}

/// Whether `from` and `to` can be copied directly via `CopyResource` in D3D12.
fn direct_copy_compatible(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    // Guard against MSAA depth-stencil <-> color mismatch on strict drivers.
    let depth_mismatch_msaa = a.SampleDesc.Count > 1
        && ((a.Flags.0 ^ b.Flags.0) & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0;
    let format_ok = if a.Format == b.Format {
        true
    } else if a.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP {
        r9g9b9e5_copy_compatible(b.Format)
    } else if b.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP {
        r9g9b9e5_copy_compatible(a.Format)
    } else {
        dxgi_typeless_family(a.Format)
            .is_some_and(|fa| dxgi_typeless_family(b.Format) == Some(fa))
    };
    !depth_mismatch_msaa
        && a.Dimension == b.Dimension
        && a.Width == b.Width
        && a.Height == b.Height
        && a.DepthOrArraySize == b.DepthOrArraySize
        && a.MipLevels == b.MipLevels
        && a.SampleDesc.Count == b.SampleDesc.Count
        && a.SampleDesc.Quality == b.SampleDesc.Quality
        && format_ok
}

/// One part of a [`Through`]: its layout in the written texture's format,
/// then in the read one's.
type AliasPart = (
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
);

enum AliasPlan {
    Direct,
    Through(Through),
}

/// Descriptor fields determining a single-sample alias's copy layout
/// (`70-fidelity cb89e71`). The title can place a new texture at a previously used address.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FootprintKey {
    dimension: D3D12_RESOURCE_DIMENSION,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: DXGI_FORMAT,
}

impl FootprintKey {
    fn of(desc: &D3D12_RESOURCE_DESC) -> Self {
        Self {
            dimension: desc.Dimension,
            width: desc.Width,
            height: desc.Height,
            depth_or_array_size: desc.DepthOrArraySize,
            mip_levels: desc.MipLevels,
            format: desc.Format,
        }
    }
}

struct CachedAliasPlan {
    source_id: u64,
    written: D3D12_RESOURCE_DESC,
    read: D3D12_RESOURCE_DESC,
    from_key: FootprintKey,
    to_key: FootprintKey,
    plan: AliasPlan,
}

impl CachedAliasPlan {
    fn fits(&self, source_id: u64, written: &D3D12_RESOURCE_DESC, read: &D3D12_RESOURCE_DESC) -> bool {
        if self.source_id != source_id
            || self.from_key != FootprintKey::of(written)
            || self.to_key != FootprintKey::of(read)
            || !through_fits(&self.written, &self.read, written, read)
        {
            return false;
        }
        match &self.plan {
            AliasPlan::Direct => true,
            AliasPlan::Through(t) => t.bytes > 0,
        }
    }
}

/// Levels times layers of a texture of `d` (a volume's slices are one part).
fn alias_parts(d: &D3D12_RESOURCE_DESC) -> u32 {
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize)
    };
    u32::from(d.MipLevels) * layers
}

/// Whether the cached alias plan descriptions still match the current
/// source (`written`) and view (`read`) textures (`#1998`).
fn through_fits(
    cached_written: &D3D12_RESOURCE_DESC,
    cached_read: &D3D12_RESOURCE_DESC,
    written: &D3D12_RESOURCE_DESC,
    read: &D3D12_RESOURCE_DESC,
) -> bool {
    cached_written == written && cached_read == read
}

/// Since the start: alias layouts rebuilt because the textures they were made
/// for changed ([`through_fits`]).
static THROUGH_STALE: AtomicU64 = AtomicU64::new(0);

/// Layouts of a texture the host writes copied through the shared staging
/// buffer ([`SHARED_THROUGH`]) into a view the title placed in its memory in
/// another format ([`alias`]): every level of every layer as each of the two
/// formats lays it out for a copy (the written texture's layout first).
struct Through {
    bytes: u64,
    parts: Vec<AliasPart>,
}

/// Initial capacity of the shared [`AliasPlan::Through`] staging buffer
/// (`14 MiB`, replacing ~59 per-view allocations / ~220 MiB; grows cleanly if
/// a single copy exceeds `14 MiB`).
const SHARED_THROUGH_BYTES: u64 = 14 << 20;

/// Reusable shared staging buffer for [`AliasPlan::Through`] copies.
/// Every staged alias writes, transitions, reads back, and restores the buffer
/// to `COMMON` on the same command list, so one monotonically non-shrinking
/// buffer serves all staged alias views.
struct SharedThrough<B> {
    buffer: Option<(B, u64)>,
}

impl<B: Clone> SharedThrough<B> {
    const fn new() -> Self {
        Self { buffer: None }
    }

    fn target_bytes(current: u64, needed: u64) -> u64 {
        if current >= needed {
            current
        } else {
            needed.max(SHARED_THROUGH_BYTES)
        }
    }

    fn get(&self, needed: u64) -> Option<B> {
        let (buffer, cap) = self.buffer.as_ref()?;
        (*cap >= needed).then(|| buffer.clone())
    }

    /// Installs `(buffer, cap)` unless a peer already installed a buffer of at
    /// least `needed` bytes. Returns `(chosen, loser_to_drop_outside_lock)`.
    fn install(&mut self, buffer: B, cap: u64, needed: u64) -> (B, Option<B>) {
        if let Some((existing, existing_cap)) = self.buffer.as_ref()
            && *existing_cap >= needed
        {
            return (existing.clone(), Some(buffer));
        }
        let old = self.buffer.replace((buffer.clone(), cap)).map(|(b, _)| b);
        (buffer, old)
    }
}

static SHARED_THROUGH: Mutex<SharedThrough<ID3D12Resource>> = Mutex::new(SharedThrough::new());

/// Returns the shared staging buffer holding at least `needed` bytes,
/// allocating/growing strictly outside [`SHARED_THROUGH`] and dropping any
/// losing/replaced buffer strictly outside the lock.
fn shared_through_buffer(host: &crate::host::Host, needed: u64) -> Option<ID3D12Resource> {
    if needed == 0 {
        return None;
    }
    let current_cap = {
        let guard = SHARED_THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = guard.get(needed) {
            return Some(buf);
        }
        guard.buffer.as_ref().map_or(0, |(_, cap)| *cap)
    };
    let alloc_bytes = SharedThrough::<ID3D12Resource>::target_bytes(current_cap, needed);
    let made = host.uav_buffer(crate::hostmem::Pool::Textures, alloc_bytes)?;
    crate::host::name(&made, || format!("shared alias copy buffer ({} MiB)", alloc_bytes >> 20));
    let (chosen, loser) = {
        let mut guard = SHARED_THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        guard.install(made, alloc_bytes, needed)
    };
    drop(loser);
    Some(chosen)
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AliasBarrierSpec {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
}

/// Before-copy (WAR) and after-copy (RAW) Enhanced barrier specs for a `COMMON`
/// alias destination (`20-tequila` `e0120c4`, GPL-3.0-or-later).
const ALIAS_COMMON_SPECS: [AliasBarrierSpec; 2] = [
    AliasBarrierSpec {
        sync: [crate::barriers::SYNC_ALL_SHADING, crate::barriers::SYNC_COPY],
        access: [crate::barriers::ACCESS_SHADER_RESOURCE, crate::barriers::ACCESS_COPY_DEST],
        layout: [crate::barriers::LAYOUT_COMMON, crate::barriers::LAYOUT_COMMON],
    },
    AliasBarrierSpec {
        sync: [crate::barriers::SYNC_COPY, crate::barriers::SYNC_ALL_SHADING],
        access: [crate::barriers::ACCESS_COPY_DEST, crate::barriers::ACCESS_SHADER_RESOURCE],
        layout: [crate::barriers::LAYOUT_COMMON, crate::barriers::LAYOUT_COMMON],
    },
];

/// Returns `(before_copy, after_copy)` Enhanced texture barriers on a `COMMON`
/// alias destination. Reuses `barriers::around` to populate private `resource`
/// and `flags` fields, then writes `ALIAS_COMMON_SPECS` so the texture stays in
/// `LAYOUT_COMMON`. Emitted via `barriers::record_textures7` so compute command
/// lists automatically sanitize `SYNC_ALL_SHADING`.
fn alias_common_barriers(texture: &ID3D12Resource, sub: [u32; 6]) -> [crate::barriers::Texture; 2] {
    let [mut before, mut after] = crate::barriers::around(
        texture,
        sub,
        crate::barriers::LAYOUT_COMMON,
        crate::barriers::ACCESS_COPY_DEST,
    );
    before.sync = ALIAS_COMMON_SPECS[0].sync;
    before.access = ALIAS_COMMON_SPECS[0].access;
    before.layout = ALIAS_COMMON_SPECS[0].layout;
    after.sync = ALIAS_COMMON_SPECS[1].sync;
    after.access = ALIAS_COMMON_SPECS[1].access;
    after.layout = ALIAS_COMMON_SPECS[1].layout;
    [before, after]
}

/// Builds `(before_copy, after_copy)` Enhanced barriers on alias destination
/// `to_copy` (even on a list's first copy, since an earlier list in a coalesced
/// `ExecuteCommandLists` batch may have sampled `to_copy`). Leaves legacy-state
/// textures (`rest().is_some()`) untouched so Enhanced and legacy barriers are
/// never mixed.
fn alias_dest_barriers(
    list: &HostList,
    to_copy: &crate::resource::HostTexture,
) -> (Vec<crate::barriers::Texture>, Vec<crate::barriers::Texture>) {
    if to_copy.rest().is_some() {
        return (Vec::new(), Vec::new());
    }
    let mut before = Vec::new();
    let mut after = Vec::new();
    for (sub, layout, _) in list.layouts_now_sourced(to_copy) {
        if layout == crate::barriers::LAYOUT_UNDEFINED {
            continue;
        }
        let [b, a] = if layout == crate::barriers::LAYOUT_COMMON {
            alias_common_barriers(&to_copy.texture, sub)
        } else {
            crate::barriers::around(&to_copy.texture, sub, layout, crate::barriers::ACCESS_COPY_DEST)
        };
        before.push(b);
        after.push(a);
    }
    if before.len() > 1 {
        let shape = to_copy.shape();
        crate::barriers::coalesce_texture_barriers(shape, &mut before);
        crate::barriers::coalesce_texture_barriers(shape, &mut after);
    }
    (before, after)
}

const FORGOT_RING_LEN: usize = 64;

struct PlansCache<T> {
    map: HashMap<usize, Arc<T>>,
    forgot_seq: u64,
    forgot_ring: [(usize, u64); FORGOT_RING_LEN],
}

impl<T> PlansCache<T> {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            forgot_seq: 0,
            forgot_ring: [(0, 0); FORGOT_RING_LEN],
        }
    }

    fn note_forgot(&mut self, resource: usize) {
        self.map.remove(&resource);
        let seq = self.forgot_seq.wrapping_add(1);
        self.forgot_seq = seq;
        self.forgot_ring[(seq as usize) & (FORGOT_RING_LEN - 1)] = (resource, seq);
    }

    fn was_forgotten_since(&self, resource: usize, seen_seq: u64) -> bool {
        let delta = self.forgot_seq.wrapping_sub(seen_seq);
        if delta == 0 {
            return false;
        }
        if delta >= FORGOT_RING_LEN as u64 {
            return true;
        }
        self.forgot_ring
            .iter()
            .any(|&(r, s)| r == resource && s.wrapping_sub(seen_seq) > 0 && s.wrapping_sub(seen_seq) <= delta)
    }

    /// Commits `entry` built outside `PLANS` lock unless a peer already inserted
    /// a matching plan or `forget(key)` raced during allocation (`02-larpcity #475`).
    /// Returns `(plan_to_use, loser_to_drop_unlocked)`.
    fn commit(
        &mut self,
        key: usize,
        seen_seq: u64,
        entry: Arc<T>,
        fits: impl FnOnce(&T) -> bool,
    ) -> (Arc<T>, Option<Arc<T>>) {
        if let Some(peer) = self.map.get(&key)
            && fits(peer)
        {
            return (peer.clone(), Some(entry));
        }
        if self.was_forgotten_since(key, seen_seq) {
            return (entry, None);
        }
        let replaced = self.map.insert(key, entry.clone());
        (entry, replaced)
    }
}

/// The copy plans of [`alias`], by the placed view's texture.
static PLANS: Mutex<Option<PlansCache<CachedAliasPlan>>> = Mutex::new(None);

/// Builds an alias plan (`Direct` or `Through`) strictly OUTSIDE [`PLANS`] lock
/// so `GetCopyableFootprints` and `host.uav_buffer` never block other threads.
fn build_alias_plan(
    host: &crate::host::Host,
    placed: This,
    source: This,
    of_from: &D3D12_RESOURCE_DESC,
    of_to: &D3D12_RESOURCE_DESC,
) -> Option<AliasPlan> {
    if alias_direct_enabled() && direct_copy_compatible(of_from, of_to) {
        tracing::debug!(
            view = ?placed,
            texture = ?source,
            width = of_from.Width,
            height = of_from.Height,
            written_as = of_from.Format.0,
            read_as = of_to.Format.0,
            "alias copies: direct GPU CopyResource plan"
        );
        return Some(AliasPlan::Direct);
    }
    let parts = alias_parts(of_from);
    if parts == 0 || parts > ALIAS_PARTS || parts != alias_parts(of_to) {
        return None;
    }
    let mut rows = [(); 2].map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
    let mut bytes = [0u64; 2];
    // SAFETY: plain queries; the out pointers are ours and hold `parts` layouts each.
    unsafe {
        host.device.GetCopyableFootprints(
            of_from,
            0,
            parts,
            0,
            Some(rows[0].as_mut_ptr()),
            None,
            None,
            Some(&mut bytes[0]),
        );
        host.device.GetCopyableFootprints(
            of_to,
            0,
            parts,
            0,
            Some(rows[1].as_mut_ptr()),
            None,
            None,
            Some(&mut bytes[1]),
        );
    }
    let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
        let (fa, fb) = (a.Footprint, b.Footprint);
        a.Offset == b.Offset
            && (fa.Width, fa.Height, fa.Depth, fa.RowPitch) == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
    });
    if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
        return None;
    }
    tracing::debug!(
        view = ?placed,
        texture = ?source,
        width = of_from.Width,
        height = of_from.Height,
        parts,
        written_as = of_from.Format.0,
        read_as = of_to.Format.0,
        bytes = bytes[0],
        "alias copies: staged copy through shared intermediate buffer"
    );
    let [of_written, of_read] = rows;
    Some(AliasPlan::Through(Through {
        bytes: bytes[0],
        parts: of_written.into_iter().zip(of_read).collect(),
    }))
}

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: directly via `CopyResource` when
/// the formats share a D3D12 typeless family (`LARP_ALIAS_DIRECT`), else
/// through a device-local staging buffer. Recorded the first time the list
/// reads the view and again whenever the list used `source` in another way
/// since (wrote it).
/// False if the copy cannot be made: the view shows what `placed`'s own
/// host copy holds.
pub(crate) fn alias(list: &HostList, placed: This, owner: crate::resource::TextureRef) -> bool {
    let source = owner.get();
    let source_id = owner.id();
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    // SAFETY: live textures.
    let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
    let key = placed as usize;
    let (hit, stale, seen_seq) = {
        let mut guard = PLANS.lock().unwrap_or_else(|e| e.into_inner());
        let cache = guard.get_or_insert_with(PlansCache::new);
        match cache.map.get(&key) {
            Some(entry) if entry.fits(source_id, &of_from, &of_to) => (Some(entry.clone()), None, cache.forgot_seq),
            Some(_) => (None, cache.map.remove(&key), cache.forgot_seq),
            None => (None, None, cache.forgot_seq),
        }
    };
    if let Some(stale) = stale {
        let n = THROUGH_STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::debug!(
                times = n,
                view = ?placed,
                texture = ?source,
                made_for = ?(stale.written.Format.0, stale.read.Format.0),
                formats_now = ?(of_from.Format.0, of_to.Format.0),
                parts_now = ?(alias_parts(&of_from), alias_parts(&of_to)),
                "alias copies: cached layouts no longer match source/view textures; rebuilding"
            );
        }
        drop(stale);
    }
    let cached = match hit {
        Some(entry) => entry,
        None => {
            let Some(plan) = build_alias_plan(host, placed, source, &of_from, &of_to) else {
                return false;
            };
            let built = Arc::new(CachedAliasPlan {
                source_id,
                written: of_from,
                read: of_to,
                from_key: FootprintKey::of(&of_from),
                to_key: FootprintKey::of(&of_to),
                plan,
            });
            let (chosen, loser) = {
                let mut guard = PLANS.lock().unwrap_or_else(|e| e.into_inner());
                let cache = guard.get_or_insert_with(PlansCache::new);
                cache.commit(key, seen_seq, built, |peer| peer.fits(source_id, &of_from, &of_to))
            };
            // Drop any losing/replaced alias plan strictly outside `PLANS`.
            drop(loser);
            chosen
        }
    };
    let plan = &cached.plan;
    let first = list.first_use(placed as usize);
    // Refresh on first use and whenever the source's write generation changes.
    // A source SRV read between a write and this alias copy must not hide it (`#6697`).
    let Some(to_copy) = crate::resource::host_copy(placed) else {
        return false;
    };
    let Some((from_copy, _)) = crate::resource::host_side(source) else {
        return false;
    };
    let written = list.uses(source, &from_copy, COPY_SOURCE);
    let (alias_dirty, write_epoch) = list.alias_write_epoch(&to_copy, &from_copy);
    if !first && !written && !alias_dirty {
        return true;
    }
    let through_buf = match plan {
        AliasPlan::Direct => None,
        AliasPlan::Through(through) => {
            let Some(buf) = shared_through_buffer(host, through.bytes) else {
                return false;
            };
            Some(buf)
        }
    };
    if to_copy.rest().is_some() {
        crate::barriers::loom_work(list);
    }
    crate::list::uses(list, placed, COPY_DEST);
    // Texture-to-texture alias copy never writes any indirect-argument buffer.
    crate::formatviews::add(crate::formatviews::N::Copies, 1);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    match plan {
        AliasPlan::Direct => {
            ALIAS_DIRECT_HITS.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if crate::host::timing_run()
                && let Some(key) = crate::copystat::where_wanted("alias copy")
            {
                let side = |t: &ID3D12Resource| {
                    // SAFETY: a live resource.
                    let d = unsafe { t.GetDesc() };
                    format!(
                        "{}x{}x{} mips {} f{} {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.MipLevels,
                        d.Format.0,
                        crate::host::heap_kind(t)
                    )
                };
                crate::copystat::where_note(
                    key,
                    format!(
                        "direct CopyResource from {source:?} ({}) into {placed:?} ({}), {}",
                        side(from),
                        side(to),
                        if first { "the list's first read of the view" } else { "the source was used another way since the last copy" }
                    ),
                );
            }
            list.mark_gpu_work();
            let (mut there, mut back) = crate::barriers::bracket_layer_copy(list, &from_copy, None);
            let (to_before, to_after) = alias_dest_barriers(list, &to_copy);
            there.extend(to_before);
            if crate::amdgen::remap_sync_active() {
                crate::barriers::loom_work(list);
                crate::barriers::sync_wait(list);
                crate::barriers::record_textures7(&list.list7, &there);
            } else if !crate::barriers::loom_flush_with_textures(list, &there) {
                crate::barriers::loom_work(list);
                crate::barriers::record_textures7(&list.list7, &there);
            }
            // SAFETY: an open list and live compatible textures in COPY_SOURCE/COPY_DEST.
            unsafe { list.list.CopyResource(to, from) };
            back.extend(to_after);
            if !back.is_empty() {
                if !crate::amdgen::remap_sync_active() {
                    list.keep(&from_copy.texture);
                    list.keep(&to_copy.texture);
                    if !crate::barriers::loom_push_textures(list, &back) {
                        crate::barriers::record_textures7(&list.list7, &back);
                    }
                } else {
                    crate::barriers::record_textures7(&list.list7, &back);
                }
            }
            list.alias_refreshed(&to_copy, &from_copy, write_epoch);
            true
        }
        AliasPlan::Through(through) => {
            let Some(through_buf) = through_buf.as_ref() else {
                return false;
            };
            ALIAS_STAGED_HITS.fetch_add(1, Ordering::Relaxed);
            let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: index as u32,
                },
            };
            let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(through_buf) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: *row,
                },
            };
            let (read, written_state) = (
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            #[cfg(feature = "diagnostics")]
            if crate::host::timing_run()
                && let Some(key) = crate::copystat::where_wanted("alias copy")
            {
                let side = |t: &ID3D12Resource| {
                    // SAFETY: a live resource.
                    let d = unsafe { t.GetDesc() };
                    format!(
                        "{}x{}x{} mips {} f{} {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.MipLevels,
                        d.Format.0,
                        crate::host::heap_kind(t)
                    )
                };
                // SAFETY: a live buffer.
                let bytes = unsafe { through_buf.GetDesc() }.Width;
                crate::copystat::where_note(
                    key,
                    format!(
                        "from {source:?} ({}) through a buffer of {bytes:#x} bytes ({}) into {placed:?} ({}): two texture copies \
                         of {} parts, {}",
                        side(from),
                        crate::host::heap_kind(through_buf),
                        side(to),
                        through.parts.len(),
                        if first { "the list's first read of the view" } else { "the source was used another way since the last copy" }
                    ),
                );
            }
            list.mark_gpu_work();
            let (there, mut back) = crate::barriers::bracket_layer_copy(list, &from_copy, None);
            let (to_before, to_after) = alias_dest_barriers(list, &to_copy);
            if crate::amdgen::remap_sync_active() {
                crate::barriers::loom_work(list);
                crate::barriers::sync_wait(list);
                crate::barriers::record_textures7(&list.list7, &there);
            } else if !crate::barriers::loom_flush_with_textures(list, &there) {
                crate::barriers::loom_work(list);
                crate::barriers::record_textures7(&list.list7, &there);
            }
            // SAFETY: an open list and live resources; the buffer is as big as
            // the footprints and rests in the common state between copies.
            let (written_sync, written_access, _) =
                crate::barriers::state_to_barrier_sync_access_layout(written_state);
            let (read_sync, read_access, _) =
                crate::barriers::state_to_barrier_sync_access_layout(read);
            unsafe {
                crate::barriers::transition_buffer_enhanced7(
                    &list.list7,
                    through_buf,
                    crate::barriers::SYNC_ALL,
                    written_sync,
                    crate::barriers::ACCESS_COMMON,
                    written_access,
                );
                for (index, (of_written, _)) in through.parts.iter().enumerate() {
                    list.list
                        .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
                }
                crate::barriers::transition_buffer_enhanced7(
                    &list.list7,
                    through_buf,
                    written_sync,
                    read_sync,
                    written_access,
                    read_access,
                );
            }
            crate::barriers::record_textures7(&list.list7, &to_before);
            // SAFETY: as above; `to_before` orders prior shader reads of `to` ahead of the write.
            unsafe {
                for (index, (_, of_read)) in through.parts.iter().enumerate() {
                    list.list
                        .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
                }
                crate::barriers::transition_buffer_enhanced7(
                    &list.list7,
                    through_buf,
                    read_sync,
                    crate::barriers::SYNC_ALL,
                    read_access,
                    crate::barriers::ACCESS_COMMON,
                );
            }
            back.extend(to_after);
            if !back.is_empty() {
                if !crate::amdgen::remap_sync_active() {
                    list.keep(&from_copy.texture);
                    list.keep(&to_copy.texture);
                    if !crate::barriers::loom_push_textures(list, &back) {
                        crate::barriers::record_textures7(&list.list7, &back);
                    }
                } else {
                    crate::barriers::record_textures7(&list.list7, &back);
                }
            }
            list.alias_refreshed(&to_copy, &from_copy, write_epoch);
            list.keep(through_buf);
            true
        }
    }
}

/// A host copy or resolve writes `resource`: its contents are on the host,
/// not in title memory, which stays as it was (a flag on the resource,
/// `crate::resource::host_wrote`).
pub(crate) fn host_written(resource: This) {
    let new = crate::resource::note_host_written(resource);
    // Diagnostics: where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so (the first 200) if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is not where the copy
/// wrote: the copied texels are on the card in the other texture, and only
/// [`alias`] brings them to this view.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::debug!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "placed textures: a view lies in the memory of a texture the host copied into: its own host copy holds none of what the copy wrote (the first 200)"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory. `resource` is a live resource.
pub(crate) fn host_wrote(resource: usize) -> bool {
    crate::resource::host_wrote(resource as This)
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    // Its memory may be given to other textures now (one run: most of the
    // lines of `placed_in_host_written` were views in memory a released
    // texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let mut plans = PLANS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cache) = plans.as_mut() {
        cache.note_forgot(resource);
    }
}

/// Diagnostics, since the last line and since the start: uses of a texture
/// the title fills whose host copy no statement fed and no list wrote
/// ([`used`]).
#[cfg(feature = "diagnostics")]
static UNFED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Diagnostics: a use of title texture `resource`, one the title fills
/// ([`title_written`]): a table's read, a copy's source, the upscaler's
/// input (not the making of a slot). A host copy the title's events feed is
/// counted by them (`crate::texevents::serves`, with its check); one no
/// statement fed and no list wrote holds zeros, and is counted here and
/// named once per description (the first 64): what it is, how it came to
/// be and whether the title's events reach it
/// (`crate::resource::describe_at`). A kind named here in the world is a
/// kind of texture with no statement.
#[cfg(feature = "diagnostics")]
pub(crate) fn used(resource: This) {
    if crate::texevents::serves(resource) || crate::resource::host_wrote(resource) {
        return;
    }
    for n in &UNFED {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let (width, height, slices, levels, format) = desc.brief();
    let shape = format!("{width}x{height}x{slices}, {levels} levels, format {format}");
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 64 || seen.contains(&shape) {
            return;
        }
        seen.push(shape.clone());
    }
    tracing::debug!(
        frame = crate::frame::current(),
        address = format_args!("{:#x}", memory as usize),
        texture = %crate::resource::describe_at(memory as u64, Some(resource)),
        "a texture used before any statement of the title's or copy on the card reached it, of a description not \
         named yet: {shape}"
    );
}

/// Diagnostics: the line of [`used`], per frame since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn unfed_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "  textures used before any statement of the title's or copy on the card reached them (a table's read, a \
         copy's source, the upscaler's input; their host copies hold zeros) per frame: {:.2}, since the start {}",
        UNFED[0].swap(0, Relaxed) as f64 / frames,
        UNFED[1].load(Relaxed),
    );
}

/// Whether a host texture's contents are the title's to state (it fills
/// them itself): a texture the host GPU does not render to or write.
#[cfg(feature = "diagnostics")]
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// One subresource to detile into upload memory: the title's level and
/// array slice, and where its rows go (the footprint's offset is from
/// `data`) with their count.
pub(crate) struct Part {
    pub(crate) mip: u32,
    pub(crate) slice: u32,
    pub(crate) footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(crate) rows: u32,
}

/// Bounds the writable slice length passed to `Layout::detile` so an odd-height
/// or unpadded last row never creates a mutable slice past the end of D3D12's
/// upload buffer (`WL2-L1 #3(d)`).
fn detile_slice_len(pitch: usize, rows: u32, depth: u32, row_bytes: usize) -> Option<usize> {
    if rows == 0 || depth == 0 {
        return Some(0);
    }
    let last_row = row_bytes.min(pitch);
    let last_slice = (rows as usize - 1).checked_mul(pitch)?.checked_add(last_row)?;
    let full_slice = (rows as usize).checked_mul(pitch)?;
    (depth as usize - 1)
        .checked_mul(full_slice)?
        .checked_add(last_slice)
}

/// Detiles the subresources `parts` of a texture laid out as `layout` from
/// `tiled` (its memory from the start, at least as far as the levels named
/// reach) into upload memory at `data`. False if one could not be detiled
/// (said once).
pub(crate) fn detile_into(layout: &larp_formats::texture::Layout, tiled: &[u8], data: *mut u8, parts: &[Part]) -> bool {
    let _zone = larp_tracy::zone!("texture: detile");
    for p in parts {
        let f = p.footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let row_bytes = layout
            .mips
            .get(p.mip as usize)
            .map_or(pitch, |m| m.width as usize * layout.desc.element_bytes as usize);
        let Some(len) = detile_slice_len(pitch, p.rows, f.Depth, row_bytes) else {
            once!(mip = p.mip, slice = p.slice, rows = p.rows, depth = f.Depth, pitch, "texture detile slice overflow");
            return false;
        };
        if len == 0 {
            continue;
        }
        // SAFETY: the caller's upload memory holds every part's footprint up to its last row's width.
        let linear = unsafe { std::slice::from_raw_parts_mut(data.add(p.footprint.Offset as usize), len) };
        if let Err(e) = layout.detile(tiled, p.mip, p.slice, linear, pitch, pitch * p.rows as usize) {
            once!(?e, mip = p.mip, slice = p.slice, desc = ?layout.desc, "texture of a title event not detiled");
            return false;
        }
    }
    true
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

// The two questions above and below are not put to `VirtualQuery`, which
// answers with the length of the run of pages in the same state, found by
// walking the page tables to the run's end: 8.8 ms for one question in the
// title's 1.1 GB block (round 6). Asked three or more times for each of
// 3,000 textures a frame, the walks took 208-264 ms a frame, and
// the submitting thread's write-watch askings waited behind them (one run:
// 8-22 askings a frame of 6-21 ms each, 46-172 ms).

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries).
#[cfg(feature = "diagnostics")]
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    // By 64 KiB block, one page asked of each: the title's memory is
    // mapped in blocks of that size (the console's page), and the
    // answer is a measure of how much of a texture has arrived, not a
    // promise that every byte can be read. By page, a texture half there
    // cost a failed kernel read for each of its missing pages at each
    // asking: 1,663 textures "uploaded in part", asked every frame, took
    // 90-160 ms a frame.
    const BLOCK: usize = 64 << 10;
    const KERNEL_PAGE: usize = 4096;
    let last_byte = start.saturating_add(len - 1);
    let (first, last) = (start / BLOCK, last_byte / BLOCK);
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut there = 0u64;
    let mut block = first;
    while block <= last {
        let n = (last - block + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            let lo = ((block + i) * BLOCK).max(start);
            entry.VirtualAddress = (lo & !(KERNEL_PAGE - 1)) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            let base = (block + i) * BLOCK;
            let lo = base.max(start);
            let hi = base.saturating_add(BLOCK).min(end);
            let probe = (lo & !(KERNEL_PAGE - 1)) as *const u8;
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(probe, &mut byte) {
                there += (hi - lo) as u64;
            }
        }
        block += n;
    }
    there
}

#[cfg(test)]
mod alias_tests {
    use super::*;

    fn tex_desc(format: DXGI_FORMAT, w: u64, h: u32, samples: u32, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            Flags: flags,
            ..Default::default()
        }
    }

    #[test]
    fn typeless_family_groups_same_width_aliases_and_rejects_dual_plane_depth_stencil() {
        assert_eq!(
            dxgi_typeless_family(DXGI_FORMAT_R8G8B8A8_UNORM),
            dxgi_typeless_family(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
        );
        assert_eq!(
            dxgi_typeless_family(DXGI_FORMAT_R8G8B8A8_UNORM),
            dxgi_typeless_family(DXGI_FORMAT_R8G8B8A8_UINT)
        );
        assert_eq!(
            dxgi_typeless_family(DXGI_FORMAT_R32_FLOAT),
            dxgi_typeless_family(DXGI_FORMAT_D32_FLOAT)
        );
        assert_eq!(
            dxgi_typeless_family(DXGI_FORMAT_BC1_UNORM),
            dxgi_typeless_family(DXGI_FORMAT_BC1_UNORM_SRGB)
        );
        assert_ne!(
            dxgi_typeless_family(DXGI_FORMAT_R8G8B8A8_UNORM),
            dxgi_typeless_family(DXGI_FORMAT_R32_UINT)
        );
        assert_eq!(dxgi_typeless_family(DXGI_FORMAT_D32_FLOAT_S8X24_UINT), None);
        assert_eq!(dxgi_typeless_family(DXGI_FORMAT_D24_UNORM_S8_UINT), None);
    }

    #[test]
    fn direct_copy_compatible_checks_dimensions_samples_and_format() {
        let a = tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, D3D12_RESOURCE_FLAG_NONE);
        let b = tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 256, 256, 1, D3D12_RESOURCE_FLAG_NONE);
        let c = tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 512, 256, 1, D3D12_RESOURCE_FLAG_NONE);
        let d = tex_desc(DXGI_FORMAT_R32_UINT, 256, 256, 1, D3D12_RESOURCE_FLAG_NONE);
        assert!(direct_copy_compatible(&a, &b));
        assert!(!direct_copy_compatible(&a, &c));
        assert!(!direct_copy_compatible(&a, &d));

        let msaa_d = tex_desc(DXGI_FORMAT_D32_FLOAT, 256, 256, 4, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let msaa_c = tex_desc(DXGI_FORMAT_R32_FLOAT, 256, 256, 4, D3D12_RESOURCE_FLAG_NONE);
        assert!(!direct_copy_compatible(&msaa_d, &msaa_c));
    }

    #[test]
    fn through_fits_rejects_mismatched_written_or_read_descs() {
        let w = tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let r = tex_desc(DXGI_FORMAT_R32_UINT, 256, 256, 1, D3D12_RESOURCE_FLAG_NONE);
        assert!(super::through_fits(&w, &r, &w, &r));
        let w2 = tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 512, 256, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let r2 = tex_desc(DXGI_FORMAT_R32_FLOAT, 256, 256, 1, D3D12_RESOURCE_FLAG_NONE);
        assert!(!super::through_fits(&w, &r, &w2, &r));
        assert!(!super::through_fits(&w, &r, &w, &r2));
    }

    #[test]
    fn alias_common_barriers_bracket_copy_with_war_and_raw() {
        use crate::barriers::{
            ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE, LAYOUT_COMMON, SYNC_ALL_SHADING, SYNC_COPY,
        };
        let [before, after] = super::ALIAS_COMMON_SPECS;
        assert_eq!(before.sync, [SYNC_ALL_SHADING, SYNC_COPY]);
        assert_eq!(before.access, [ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST]);
        assert_eq!(before.layout, [LAYOUT_COMMON, LAYOUT_COMMON]);
        assert_eq!(after.sync, [SYNC_COPY, SYNC_ALL_SHADING]);
        assert_eq!(after.access, [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE]);
        assert_eq!(after.layout, [LAYOUT_COMMON, LAYOUT_COMMON]);
    }

    #[test]
    fn alias_dest_barriers_coalesce_full_subresource_set_to_whole() {
        let [before_spec, after_spec] = super::ALIAS_COMMON_SPECS;
        let shape = [4u32, 6, 1];
        let mut before: Vec<_> = (0..(shape[0] * shape[1]))
            .map(|sub| {
                crate::barriers::texture_for_test(
                    before_spec.sync,
                    before_spec.access,
                    before_spec.layout,
                    0x1000,
                    [sub, 0, 0, 0, 0, 0],
                )
            })
            .collect();
        let mut after: Vec<_> = (0..(shape[0] * shape[1]))
            .map(|sub| {
                crate::barriers::texture_for_test(
                    after_spec.sync,
                    after_spec.access,
                    after_spec.layout,
                    0x1000,
                    [sub, 0, 0, 0, 0, 0],
                )
            })
            .collect();
        crate::barriers::coalesce_texture_barriers(shape, &mut before);
        crate::barriers::coalesce_texture_barriers(shape, &mut after);
        assert_eq!(before.len(), 1);
        assert_eq!(after.len(), 1);
        assert_eq!(before[0].sub, crate::barriers::WHOLE);
        assert_eq!(after[0].sub, crate::barriers::WHOLE);
        assert_eq!(before[0].sync, before_spec.sync);
        assert_eq!(before[0].access, before_spec.access);
        assert_eq!(after[0].sync, after_spec.sync);
        assert_eq!(after[0].access, after_spec.access);
    }

    #[test]
    fn plans_cache_generation_guard_prevents_resurrection_and_reuses_peer() {
        let mut cache = PlansCache::<u32>::new();
        let seen0 = cache.forgot_seq;
        // Normal insert outside lock commits cleanly.
        let e1 = Arc::new(1);
        let (chosen, loser) = cache.commit(10, seen0, e1.clone(), |_| true);
        assert!(Arc::ptr_eq(&chosen, &e1));
        assert!(loser.is_none());

        // Peer race: existing fitting entry wins and caller drops loser unlocked.
        let e2 = Arc::new(2);
        let (chosen, loser) = cache.commit(10, seen0, e2.clone(), |_| true);
        assert!(Arc::ptr_eq(&chosen, &e1));
        assert!(loser.is_some_and(|l| Arc::ptr_eq(&l, &e2)));

        // Concurrent forget of unrelated key does NOT block caching target key.
        let seen1 = cache.forgot_seq;
        cache.note_forgot(99);
        let e3 = Arc::new(3);
        let (chosen, loser) = cache.commit(20, seen1, e3.clone(), |_| true);
        assert!(Arc::ptr_eq(&chosen, &e3));
        assert!(loser.is_none());
        assert!(cache.map.contains_key(&20));

        // Concurrent forget of target key blocks resurrecting a stale entry.
        let seen2 = cache.forgot_seq;
        cache.note_forgot(30);
        let e4 = Arc::new(4);
        let (chosen, loser) = cache.commit(30, seen2, e4.clone(), |_| true);
        assert!(Arc::ptr_eq(&chosen, &e4));
        assert!(loser.is_none());
        assert!(!cache.map.contains_key(&30));

        // >= FORGOT_RING_LEN forgets conservatively block resurrection.
        let seen3 = cache.forgot_seq;
        for other in 1000..1000 + FORGOT_RING_LEN {
            cache.note_forgot(other);
        }
        let e5 = Arc::new(5);
        let _ = cache.commit(40, seen3, e5, |_| true);
        assert!(!cache.map.contains_key(&40));
    }

    #[test]
    fn alias_footprints_follow_format_and_shape_even_for_equal_byte_sizes() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            ..Default::default()
        };
        let key = FootprintKey::of(&desc);
        assert!(key == FootprintKey::of(&desc));
        for changed in [
            D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..desc },
            D3D12_RESOURCE_DESC { Width: 32, Height: 64, ..desc },
            D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..desc },
            D3D12_RESOURCE_DESC { MipLevels: 2, ..desc },
            D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..desc },
        ] {
            assert!(key != FootprintKey::of(&changed));
        }
    }

    #[test]
    fn detile_slice_len_caps_odd_last_row_and_handles_empty() {
        // 3 rows at pitch 256, 20 bytes/row: 2 * 256 + 20 = 532 (not 768).
        assert_eq!(super::detile_slice_len(256, 3, 1, 20), Some(532));
        // 1-row odd-width mip: only 12 bytes, never full pitch.
        assert_eq!(super::detile_slice_len(256, 1, 1, 12), Some(12));
        // 3D depth 2: full first slice (3 * 256) + capped second slice (532).
        assert_eq!(super::detile_slice_len(256, 3, 2, 20), Some(768 + 532));
        // Row width larger than pitch caps at pitch.
        assert_eq!(super::detile_slice_len(64, 2, 1, 128), Some(128));
        // Empty dimensions safely return 0.
        assert_eq!(super::detile_slice_len(256, 0, 1, 20), Some(0));
        assert_eq!(super::detile_slice_len(256, 3, 0, 20), Some(0));
        // Overflow returns None instead of wrapping.
        assert_eq!(super::detile_slice_len(usize::MAX, 2, 1, 1), None);
    }

    #[test]
    fn r9g9b9e5_sharedexp_family_and_direct_copy_rules() {
        assert_eq!(dxgi_typeless_family(DXGI_FORMAT_R9G9B9E5_SHAREDEXP), Some(8));
        let r9 = tex_desc(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 1706, 960, 1, D3D12_RESOURCE_FLAG_NONE);
        let r32u = tex_desc(
            DXGI_FORMAT_R32_UINT,
            1706,
            960,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let r32s = tex_desc(DXGI_FORMAT_R32_SINT, 1706, 960, 1, D3D12_RESOURCE_FLAG_NONE);
        let r32f = tex_desc(DXGI_FORMAT_R32_FLOAT, 1706, 960, 1, D3D12_RESOURCE_FLAG_NONE);
        let d32f = tex_desc(DXGI_FORMAT_D32_FLOAT, 1706, 960, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let r32t = tex_desc(DXGI_FORMAT_R32_TYPELESS, 1706, 960, 1, D3D12_RESOURCE_FLAG_NONE);
        let rgba = tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 1706, 960, 1, D3D12_RESOURCE_FLAG_NONE);
        let small_r32u = tex_desc(DXGI_FORMAT_R32_UINT, 128, 128, 1, D3D12_RESOURCE_FLAG_NONE);

        assert!(direct_copy_compatible(&r9, &r9));
        assert!(direct_copy_compatible(&r32u, &r9));
        assert!(direct_copy_compatible(&r9, &r32u));
        assert!(direct_copy_compatible(&r32s, &r9));
        assert!(direct_copy_compatible(&r9, &r32s));

        assert!(!direct_copy_compatible(&r32f, &r9));
        assert!(!direct_copy_compatible(&r9, &r32f));
        assert!(!direct_copy_compatible(&d32f, &r9));
        assert!(!direct_copy_compatible(&r9, &d32f));
        assert!(!direct_copy_compatible(&r32t, &r9));
        assert!(!direct_copy_compatible(&r9, &r32t));
        assert!(!direct_copy_compatible(&rgba, &r9));
        assert!(!direct_copy_compatible(&small_r32u, &r9));
    }

    #[test]
    fn shared_through_sizes_reuses_grows_and_returns_loser_off_lock() {
        const MIB: u64 = 1 << 20;
        assert_eq!(SHARED_THROUGH_BYTES, 14 * MIB);
        assert_eq!(SharedThrough::<u32>::target_bytes(0, 4 * MIB), 14 * MIB);
        assert_eq!(SharedThrough::<u32>::target_bytes(14 * MIB, 8 * MIB), 14 * MIB);
        assert_eq!(SharedThrough::<u32>::target_bytes(14 * MIB, 14 * MIB), 14 * MIB);
        assert_eq!(SharedThrough::<u32>::target_bytes(14 * MIB, 20 * MIB), 20 * MIB);
        assert_eq!(SharedThrough::<u32>::target_bytes(20 * MIB, 6 * MIB), 20 * MIB);

        let mut shared = SharedThrough::<u32>::new();
        assert_eq!(shared.get(4 * MIB), None);

        // First allocation floors at 14 MiB and serves all smaller views.
        let (chosen, loser) = shared.install(1, 14 * MIB, 4 * MIB);
        assert_eq!((chosen, loser), (1, None));
        assert_eq!(shared.get(1 * MIB), Some(1));
        assert_eq!(shared.get(14 * MIB), Some(1));
        assert_eq!(shared.get(14 * MIB + 1), None);

        // Concurrent peer allocating a smaller/equal buffer loses and is returned for off-lock drop.
        let (chosen, loser) = shared.install(2, 14 * MIB, 8 * MIB);
        assert_eq!((chosen, loser), (1, Some(2)));

        // Larger copy grows monotonically and returns old 14 MiB buffer for off-lock drop.
        let (chosen, loser) = shared.install(3, 20 * MIB, 20 * MIB);
        assert_eq!((chosen, loser), (3, Some(1)));
        assert_eq!(shared.get(14 * MIB), Some(3));
        assert_eq!(shared.get(20 * MIB), Some(3));

        // Late-finishing smaller race allocation does not shrink or clobber 20 MiB buffer.
        let (chosen, loser) = shared.install(4, 16 * MIB, 16 * MIB);
        assert_eq!((chosen, loser), (3, Some(4)));
        assert_eq!(shared.get(20 * MIB), Some(3));
    }
}
