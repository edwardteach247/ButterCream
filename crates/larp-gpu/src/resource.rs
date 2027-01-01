//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, fence};

use larp_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

impl ResourceDesc {
    /// Diagnostics: width, height, depth or slices, levels and format.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief(&self) -> (u64, u32, u32, u32, u32) {
        (self.width, self.height, u32::from(self.depth_or_array_size), u32::from(self.mip_levels), self.format)
    }

    /// Diagnostics: [`ResourceDesc::brief`] of a description as words.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief_of(desc: &[u32; 14]) -> (u64, u32, u32, u32, u32) {
        // SAFETY: 56 bytes in the description's layout.
        unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() }.brief()
    }

    /// The bind flags (target 0x1, depth 0x2, unordered access 0x4).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn samples(&self) -> u32 {
        self.sample_count
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout description in console memory, as the console's layout
/// library gives it (`larp-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
fn texture_desc(desc: &ResourceDesc) -> Option<texture::TextureDesc> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    Some(TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
}

/// The console layout of a texture description, if supported.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    // Some callers consume the planes; share the immutable CPU layout across
    // lookups while keeping owned results independent.
    shared_texture_layout(desc).map(|t| (*t).clone())
}

fn layout_key(desc: &ResourceDesc) -> Option<texture::TextureDesc> {
    let mut td = texture_desc(desc)?;
    td.mips = mip_count(desc);
    Some(td)
}

// Adapted from 01-vodka a389ba2 (originally from joshdude/PengVIn
// 9293224623de3e6800214d2cdaad20cc475cdb5d, GPL-3.0-or-later). Cache CPU
// layouts only, never resources or GPU addresses. Four ways per shard bound
// storage and avoid a global flush on streaming misses.
const LAYOUT_SHARDS: usize = 1024;
const LAYOUT_WAYS: usize = 4;
type LayoutEntry = (texture::TextureDesc, Option<std::sync::Arc<texture::Texture>>);

struct LayoutShard {
    entries: [Option<LayoutEntry>; LAYOUT_WAYS],
    next: usize,
}

impl LayoutShard {
    const fn new() -> Self {
        Self { entries: [const { None }; LAYOUT_WAYS], next: 0 }
    }

    fn find(
        &self,
        key: &texture::TextureDesc,
    ) -> Option<&Option<std::sync::Arc<texture::Texture>>> {
        self.entries.iter().flatten().find(|(k, _)| k == key).map(|(_, value)| value)
    }
}

fn layout_shard(key: texture::TextureDesc) -> usize {
    use std::hash::BuildHasher;
    // Hash only selects the shard; equality checks the full TextureDesc key.
    let texture::TextureDesc {
        dimension,
        width,
        height,
        depth_or_array,
        mips,
        format,
        samples,
        swizzle,
    } = key;
    let hash = crate::host::FastHash::default().hash_one((
        dimension as u32,
        width,
        height,
        depth_or_array,
        mips,
        format,
        samples,
        swizzle.0,
    ));
    hash as usize % LAYOUT_SHARDS
}

fn cached_layout(
    shard: &std::sync::RwLock<LayoutShard>,
    key: texture::TextureDesc,
) -> Option<std::sync::Arc<texture::Texture>> {
    if let Some(hit) = shard.read().unwrap_or_else(|e| e.into_inner()).find(&key) {
        return hit.clone();
    }
    // Build outside both locks, including unsupported layouts (cached None).
    let made = texture::Texture::new(&key).ok().map(std::sync::Arc::new);
    let mut shard = shard.write().unwrap_or_else(|e| e.into_inner());
    if let Some(hit) = shard.find(&key) {
        return hit.clone();
    }
    let next = shard.next;
    let old = shard.entries[next].replace((key, made.clone()));
    shard.next = (next + 1) % LAYOUT_WAYS;
    drop(shard);
    drop(old);
    made
}

fn shared_texture_layout(desc: &ResourceDesc) -> Option<std::sync::Arc<texture::Texture>> {
    static LAYOUTS: [std::sync::RwLock<LayoutShard>; LAYOUT_SHARDS] =
        [const { std::sync::RwLock::new(LayoutShard::new()) }; LAYOUT_SHARDS];
    let key = layout_key(desc)?;
    cached_layout(&LAYOUTS[layout_shard(key)], key)
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(td) = texture_desc(desc)
        && let Ok((tex_size, tex_alignment)) = texture::Texture::footprint(&td)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(tex_alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: tex_size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The console also renders to and writes R9G9B9E5 (67): the output of
/// the title's FidelityFX path is such a texture, and no pass of its
/// other path made one (one run: the host refused the texture, so the
/// upscaler had nothing to write). There 16-bit float RGBA stands in:
/// every value of the format is a 16-bit float exactly (nine bits of
/// mantissa, from 2^-24 to 65408).
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    use windows::Win32::Graphics::Direct3D12::*;
    static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    let refused = REFUSED.get_or_init(|| {
        STAND_INS.map(|(f, stand_in)| {
            let Some(host) = crate::host::host() else {
                return false;
            };
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                ..Default::default()
            };
            // SAFETY: a plain query into our own structure.
            let asked = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            };
            let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
            let refused = asked.is_err() || support.Support1.0 & both != both;
            if refused {
                tracing::debug!(
                    format = f,
                    stand_in,
                    "formats: the host does not render to this one: another stands in (28: 8-bit RGBA, 10: 16-bit float RGBA)"
                );
            }
            refused
        })
    });
    if refused[i] {
        return STAND_INS[i].1;
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// where the title's barriers take the depth texture into the unordered
/// access layout and out of it (`crate::barriers`, `HostList::twin_in`,
/// `twin_out`). Its textures are the layer's own: they rest in the
/// unordered access state, and each copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    /// The colour texture.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// Cached copyable footprints for the stencil plane's mips and slices
    /// in [`Twin::through`], computed once at twin creation.
    pub(crate) through_rows: Box<[windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT]>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane. Lazily allocated on the first
    /// depth-plane UAV access via [`Twin::plane_or_init`] (`W6A-15`).
    plane: std::sync::OnceLock<Option<std::sync::Arc<HostTexture>>>,
    /// Host `D3D12_RESOURCE_DESC`-layout parameters for lazy [`Twin::plane`]
    /// allocation (`Some` iff the texture has a stencil plane).
    plane_desc: Option<ResourceDesc>,
    /// `colour` and `plane` were handed out for an unordered access view or
    /// an unordered access barrier ([`twin_resource`], [`twin_plane_resource`])
    /// since they were made: what shaders write a twin through. Also powers
    /// WP-6.5 depth-twin copy elision when neither plane has ever had a UAV view.
    asked: [std::sync::atomic::AtomicBool; 2],
    /// Number of depth->UAV barrier transitions observed on this twin so far;
    /// lets WP-6.5 keep `twin_in` on initial transitions in case a lazy UAV
    /// view is created on the first cycle before eliding permanently unused twins.
    barriers_seen: std::sync::atomic::AtomicU64,
    /// Placed in `crate::poolheap`'s sibling depth-twin alias heap: an
    /// `ALIASING` barrier is emitted before entering `UNORDERED_ACCESS`.
    pub(crate) aliased: bool,
}

impl Twin {
    /// Whether this twin belongs to a depth texture with a stencil plane,
    /// without triggering lazy [`Twin::plane`] allocation.
    #[inline]
    pub(crate) fn has_stencil(&self) -> bool {
        self.through.is_some()
    }

    /// Returns the depth-plane twin only if already allocated (never allocates).
    #[inline]
    pub(crate) fn plane(&self) -> Option<&std::sync::Arc<HostTexture>> {
        self.plane.get().and_then(Option::as_ref)
    }

    /// True if a prior lazy [`Twin::plane_or_init`] allocation attempt failed.
    #[inline]
    pub(crate) fn plane_failed(&self) -> bool {
        self.plane.get().is_some_and(Option::is_none)
    }

    /// Returns the depth-plane twin, lazily creating its `ID3D12Resource` on
    /// first depth-plane UAV access (`W6A-15`). Returns `None` for single-plane
    /// depth twins or if host allocation fails.
    pub(crate) fn plane_or_init(&self, host: &crate::host::Host) -> Option<&HostTexture> {
        let desc = self.plane_desc?;
        self.plane
            .get_or_init(|| alloc_depth_plane_twin(host, desc))
            .as_deref()
    }

    #[inline]
    pub(crate) fn uav_asked(&self) -> (bool, bool) {
        (
            self.asked[0].load(std::sync::atomic::Ordering::Acquire),
            self.asked[1].load(std::sync::atomic::Ordering::Acquire),
        )
    }

    #[inline]
    pub(crate) fn mark_colour_asked(&self) {
        if !self.asked[0].load(std::sync::atomic::Ordering::Relaxed) {
            self.asked[0].store(true, std::sync::atomic::Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn mark_plane_asked(&self) {
        if !self.asked[1].load(std::sync::atomic::Ordering::Relaxed) {
            self.asked[1].store(true, std::sync::atomic::Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn note_barrier(&self) -> u64 {
        self.barriers_seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
}

/// `LARP_TWIN_KEEP` (default ON; `0`/`off`/`false`/`no` disables; `W9C+-1` /
/// `44-lumegx-rdna1 c626343`): elides redundant per-list depth<->twin copies
/// and depth-plane restore passes when the twin is already synced and no write
/// modified the depth texture or twin since.
#[inline(always)]
pub(crate) const fn twin_keep() -> bool {
    true
}

/// Per-frame counts of elided depth-twin operations (`[0]` = colour/stencil copies,
/// `[1]` = depth-plane restore passes) under `LARP_TWIN_KEEP`.
pub(crate) static TWINS_KEPT: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Which of the twins of a depth texture an unordered view with the title's
/// description `desc` names: `1` = colour twin (single plane, or stencil plane
/// when the view names plane 1 or a stencil format), `2` = depth plane's twin.
pub(crate) fn twin_view_planes(twin: &Twin, desc: Option<&[u32; 10]>) -> u8 {
    twin_view_planes_for(twin.has_stencil(), twin.plane_failed(), desc)
}

fn twin_view_planes_for(has_stencil: bool, plane_failed: bool, desc: Option<&[u32; 10]>) -> u8 {
    if !has_stencil || plane_failed {
        return 1;
    }
    const TEXTURE2D: u32 = 4;
    const TEXTURE2DARRAY: u32 = 5;
    let Some(w) = desc else {
        return 2;
    };
    let plane = match w[1] {
        TEXTURE2D => w[3],
        TEXTURE2DARRAY => w[5],
        _ => 0,
    };
    let fmt = pc_format(w[0]);
    // Stencil formats: R8_UINT (62), X24_TYPELESS_G8_UINT (47), X32_TYPELESS_G8X24_UINT (22).
    if plane == 1 || matches!(fmt, 22 | 47 | 62) {
        1
    } else {
        2
    }
}

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Opt-in A/B env flag (`LARP_LAZY_DEPTH_UAV_TWIN`, default ON unless `0|off|false|no`,
/// `W14A-17`, `82-cal b1bbfdc`): defer depth-UAV colour twin allocation until a UAV view
/// creation or UAV enhanced barrier actually needs it.
#[inline(always)]
pub(crate) const fn lazy_depth_uav_twin() -> bool {
    true
}

#[inline]
#[cfg(test)]
fn parse_lazy_depth_uav_twin(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Sentinel pointer stored in `Hosted::lazy_twin` once creation was attempted and returned `None`.
static NO_TWIN: Option<std::sync::Arc<Twin>> = None;

#[inline]
fn no_twin_ptr() -> *mut Option<std::sync::Arc<Twin>> {
    std::ptr::addr_of!(NO_TWIN) as *mut Option<std::sync::Arc<Twin>>
}

/// Returns an already-materialized colour twin for `this` without triggering
/// lazy allocation (`W14A-17`, `LARP_LAZY_DEPTH_UAV_TWIN`).
#[inline]
fn existing_twin_ref<'a>(
    this: This,
    eager_twin: &'a Option<std::sync::Arc<Twin>>,
) -> Option<&'a std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Acquire;
    if let Some(t) = eager_twin {
        return Some(t);
    }
    let p = resource(this).host.lazy_twin.load(Acquire);
    if p.is_null() || p == no_twin_ptr() {
        return None;
    }
    // SAFETY: non-null non-sentinel `p` points to a leaked `Box<Option<Arc<Twin>>>`
    // freed only in `drop_host_copy` / `Resource::drop` via deferred `host::retire`.
    unsafe { (*p).as_ref() }
}

/// Ensures the colour twin for depth-UAV texture `this` exists (when allowed), returning a
/// borrowed reference valid as long as `this`'s `Hosted` allocation stays live.
fn ensure_twin_ref<'a>(this: This) -> Option<&'a std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    let (host, existing) = hosted_ref(this, true)?;
    if let Some(t) = existing_twin_ref(this, existing) {
        return Some(t);
    }
    let r = resource(this);
    if r.host.lazy_twin.load(Acquire) == no_twin_ptr() {
        return None;
    }
    if r.desc.flags & 6 != 6 {
        return None;
    }
    let _guard = r.host.made_lock.lock().unwrap_or_else(|e| e.into_inner());
    let p = r.host.lazy_twin.load(Acquire);
    if !p.is_null() {
        if p == no_twin_ptr() {
            return None;
        }
        return unsafe { (*p).as_ref() };
    }
    let made_twin = twin_texture(&r.desc, &host.texture, r.host.twin_at.load(Relaxed));
    tracing::debug!(
        resource = ?this,
        desc = ?r.desc,
        twin = made_twin.is_some(),
        backing = %r.backing.label(),
        "depth textures: lazy colour twin resolved (LARP_LAZY_DEPTH_UAV_TWIN)"
    );
    match made_twin {
        Some(t) => {
            let raw = Box::into_raw(Box::new(Some(t)));
            r.host.lazy_twin.store(raw, Release);
            // SAFETY: `raw` was just stored and remains live until `drop_host_copy` / `Resource::drop`.
            unsafe { (*raw).as_ref() }
        }
        None => {
            r.host.lazy_twin.store(no_twin_ptr(), Release);
            None
        }
    }
}

/// Peeks the twin of `this` without marking either plane as UAV-asked; callers
/// creating a UAV call `mark_colour_asked()` / `mark_plane_asked()` only once a
/// matching UAV view actually succeeds.
pub(crate) fn twin_peek<'a>(this: This) -> Option<&'a Twin> {
    if this.is_null() {
        return None;
    }
    let twin = ensure_twin_ref(this)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy (or deferred retirement after in-flight frames).
    Some(unsafe { &*std::sync::Arc::as_ptr(twin) })
}

/// The twin's texture, for the unordered access views of `this`.
#[allow(dead_code)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let t = twin_peek(this)?;
    t.mark_colour_asked();
    Some(&t.colour.texture)
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[allow(dead_code)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let twin = twin_peek(this)?;
    let host = crate::host::host()?;
    let plane = twin.plane_or_init(host)?;
    twin.mark_plane_asked();
    Some(&plane.texture)
}

/// Host `D3D12_RESOURCE_DESC` of the single-plane colour twin for a depth+UAV
/// texture (`R16_TYPELESS` or `R32_TYPELESS`, 1 sample), shared by both
/// `crate::poolheap::member` registration and [`twin_texture`] placement so
/// descriptions match bit-for-bit. Returns `None` for non-depth+UAV, MSAA, or
/// depth-stencil textures.
/// True for non-MSAA single-plane depth textures (`D32_FLOAT`/`D16_UNORM` families)
/// that may share a virtual address across multiple siblings outside `poolheap`
/// (both `DEPTH_AND_UNORDERED` and `WL3-M1` `shadow_by_drawing` depth-only DSVs).
pub(crate) fn is_one_plane_depth_desc(desc: &ResourceDesc) -> bool {
    const DEPTH: u32 = 2; // D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    const ONE_PLANE: [u32; 2] = [39, 53];
    desc.dimension != BUFFER
        && desc.flags & DEPTH != 0
        && desc.sample_count <= 1
        && ONE_PLANE.contains(&family(pc_format(desc.format)))
}

pub(crate) fn one_plane_twin_desc(
    desc: &ResourceDesc,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC> {
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED || !is_one_plane_depth_desc(desc) {
        return None;
    }
    let typeless = family(pc_format(desc.format));
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = typeless;
    // SAFETY: `ResourceDesc` has the host `D3D12_RESOURCE_DESC` layout (checked in `host_texture`).
    Some(unsafe {
        std::ptr::from_ref(&d)
            .cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>()
            .read()
    })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. Without a twin such views stay null.
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    at: usize,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut aliased = false;
    let mut texture: Option<ID3D12Resource> = None;
    let mut twin_token: Option<crate::poolheap::PlacementToken> = None;
    if !stencil && at != 0 {
        // SAFETY: `d` matches `D3D12_RESOURCE_DESC` layout (as in `one_plane_twin_desc`).
        let plain = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
        let placed_twin = match crate::poolheap::twin_with_token(at, &plain) {
            Some((h, o, tok)) => Some((h, o, Some(tok))),
            None => crate::poolheap::shared_depth::twin(at, &plain).map(|(h, o)| (h, o, None)),
        };
        if let Some((twin_heap, offset, tok)) = placed_twin {
            let mut placed: Option<ID3D12Resource> = None;
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: plain.Dimension,
                Alignment: plain.Alignment,
                Width: plain.Width,
                Height: plain.Height,
                DepthOrArraySize: plain.DepthOrArraySize,
                MipLevels: plain.MipLevels,
                Format: plain.Format,
                SampleDesc: plain.SampleDesc,
                Layout: plain.Layout,
                Flags: plain.Flags,
                SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
            };
            // Prefer Enhanced-Barrier `CreatePlacedResource2` (`BARRIER_LAYOUT_UNORDERED_ACCESS`)
            // so `LARP_SCOPED_TWIN_BARRIER` Enhanced barriers never trigger legacy interop `id=1350`.
            // SAFETY: live heap and validated offset from `poolheap::lay_out`.
            let made = if let Some(device10) = host.device10() {
                unsafe {
                    device10.CreatePlacedResource2(
                        &twin_heap,
                        offset,
                        &desc1,
                        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                        None,
                        None,
                        &mut placed,
                    )
                }
            } else {
                unsafe {
                    host.device.CreatePlacedResource(
                        &twin_heap,
                        offset,
                        &plain,
                        D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                        None,
                        &mut placed,
                    )
                }
            };
            match (made, placed.take()) {
                (Ok(()), Some(t)) if crate::poolheap::hold(&t, &twin_heap) => {
                    texture = Some(t);
                    aliased = true;
                    twin_token = tok;
                }
                (made, _) => {
                    crate::poolheap::refused();
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = ?made.err(),
                            desc = ?d,
                            offset,
                            "a depth twin of the alias pool could not be placed in the twin heap: committed instead (said once)"
                        );
                    });
                }
            }
        }
    }
    // Committed heap flag used for depth-twin UAV textures (`W6A-15`): both
    // `colour` and `plane` are pure `ALLOW_UNORDERED_ACCESS` (never RT/DS, so
    // `CREATE_NOT_ZEROED` cannot trigger D3D12 debug layer `id=1422`), matching
    // `poolheap`'s sibling depth-twin heaps and avoiding synchronous zero-clears.
    const TWIN_COMMIT_HEAP_FLAGS: D3D12_HEAP_FLAGS = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
    if texture.is_none() {
        // SAFETY: `d` matches `D3D12_RESOURCE_DESC` layout (as in `one_plane_twin_desc`).
        let plain_d = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
        let est_bytes = crate::texheap::cached_alloc_bytes(host, &plain_d).unwrap_or(0);
        let admission_res = crate::cardmem::admission::begin_unconditional(crate::hostmem::Place::Card, est_bytes);
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: plain_d.Dimension,
            Alignment: plain_d.Alignment,
            Width: plain_d.Width,
            Height: plain_d.Height,
            DepthOrArraySize: plain_d.DepthOrArraySize,
            MipLevels: plain_d.MipLevels,
            Format: plain_d.Format,
            SampleDesc: plain_d.SampleDesc,
            Layout: plain_d.Layout,
            Flags: plain_d.Flags,
            SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
        };
        // SAFETY: the description has the host layout, as in `host_texture`;
        // prefer Enhanced-Barrier `CreateCommittedResource3` (`BARRIER_LAYOUT_UNORDERED_ACCESS`)
        // so Enhanced twin barriers never trigger legacy interop `id=1350`.
        let made = crate::cardmem::commit::retry_d3d12_oom(
            "resource::CreateCommittedResource(twin)",
            est_bytes,
            || {
                let mut out: Option<ID3D12Resource> = None;
                if let Some(device10) = host.device10() {
                    unsafe {
                        device10.CreateCommittedResource3(
                            &heap,
                            TWIN_COMMIT_HEAP_FLAGS,
                            &desc1,
                            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                            None,
                            None::<&ID3D12ProtectedResourceSession>,
                            None,
                            &mut out,
                        )
                    }
                } else {
                    unsafe {
                        host.device.CreateCommittedResource(
                            &heap,
                            TWIN_COMMIT_HEAP_FLAGS,
                            (&raw const d).cast(),
                            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                            None,
                            &mut out,
                        )
                    }
                }
                .map(|()| out)
            },
        );
        match made {
            Ok(Some(t)) => {
                if let Some(r) = admission_res {
                    r.commit();
                }
                texture = Some(t);
            }
            Ok(None) => {}
            Err(e) => {
                tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
            }
        }
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    if !aliased {
        crate::residency::set_resource(&host.device, &texture, crate::residency::Priority::Critical);
        crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
    }
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    crate::host::note_texture("depth twin", &texture);
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let (through, through_rows) = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
        let mut bytes = 0;
        // SAFETY: a plain query; `rows` has `planes` entries and `bytes` is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                Some(rows.as_mut_ptr()),
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(crate::hostmem::Pool::Textures, bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        (Some(buffer), rows.into_boxed_slice())
    } else {
        (None, Vec::new().into_boxed_slice())
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    // `W6A-15`: defer allocating the `ID3D12Resource` until first depth-plane
    // UAV access via `Twin::plane_or_init`.
    let plane_desc = depth_plane_twin_desc(&d, desc.format, stencil);
    TWINS[0].fetch_add(1, Relaxed);
    let mut colour = HostTexture::own(texture, UNORDERED_ACCESS);
    colour.pool_token = twin_token;
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(colour),
        through,
        through_rows,
        plane: std::sync::OnceLock::new(),
        plane_desc,
        asked: Default::default(),
        barriers_seen: std::sync::atomic::AtomicU64::new(0),
        aliased,
    }))
}

#[inline]
fn depth_plane_twin_desc(colour_desc: &ResourceDesc, console_format: u32, stencil: bool) -> Option<ResourceDesc> {
    if !stencil {
        return None;
    }
    let mut pd = *colour_desc;
    pd.format = depth_plane_twin_format(console_format);
    Some(pd)
}

#[cold]
#[inline(never)]
fn alloc_depth_plane_twin(host: &crate::host::Host, d: ResourceDesc) -> Option<std::sync::Arc<HostTexture>> {
    use windows::Win32::Graphics::Direct3D12::*;
    const UNORDERED_ACCESS: u32 = 0x8;
    const TWIN_COMMIT_HEAP_FLAGS: D3D12_HEAP_FLAGS = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // SAFETY: `d` matches `D3D12_RESOURCE_DESC` layout (`flags == UNORDERED`, no RT/DS).
    let plain_d = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let est_bytes = crate::texheap::cached_alloc_bytes(host, &plain_d).unwrap_or(0);
    let admission_res = crate::cardmem::admission::begin_unconditional(crate::hostmem::Place::Card, est_bytes);
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: plain_d.Dimension,
        Alignment: plain_d.Alignment,
        Width: plain_d.Width,
        Height: plain_d.Height,
        DepthOrArraySize: plain_d.DepthOrArraySize,
        MipLevels: plain_d.MipLevels,
        Format: plain_d.Format,
        SampleDesc: plain_d.SampleDesc,
        Layout: plain_d.Layout,
        Flags: plain_d.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let made = crate::cardmem::commit::retry_d3d12_oom(
        "resource::CreateCommittedResource(depth_plane_twin)",
        est_bytes,
        || {
            let mut out: Option<ID3D12Resource> = None;
            if let Some(device10) = host.device10() {
                unsafe {
                    device10.CreateCommittedResource3(
                        &heap,
                        TWIN_COMMIT_HEAP_FLAGS,
                        &desc1,
                        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                        None,
                        None::<&ID3D12ProtectedResourceSession>,
                        None,
                        &mut out,
                    )
                }
            } else {
                unsafe {
                    host.device.CreateCommittedResource(
                        &heap,
                        TWIN_COMMIT_HEAP_FLAGS,
                        (&raw const d).cast(),
                        D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                        None,
                        &mut out,
                    )
                }
            }
            .map(|()| out)
        },
    );
    let texture = match made {
        Ok(Some(t)) => {
            if let Some(r) = admission_res {
                r.commit();
            }
            Some(t)
        }
        Ok(None) => None,
        Err(e) => {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
            None
        }
    };
    texture.map(|texture| {
        crate::residency::set_resource(&host.device, &texture, crate::residency::Priority::Critical);
        crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
        crate::host::name(&texture, || {
            format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
        });
        std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS))
    })
}

#[inline]
fn depth_plane_twin_format(console_format: u32) -> u32 {
    if (118..=120).contains(&console_format) { 53 } else { 39 }
}

/// The typeless format of a format's family (itself if it has none).
/// O(1) 100-byte lookup table replacing a 22-entry linear scan (~55M calls/run).
#[inline(always)]
pub(crate) fn family(format: u32) -> u32 {
    const TABLE: [u8; 100] = {
        const FAMILIES: [(usize, usize); 22] = [
            (1, 4),
            (5, 8),
            (9, 14),
            (15, 18),
            (19, 22),
            (23, 25),
            (27, 32),
            (33, 38),
            (39, 43),
            (44, 47),
            (48, 52),
            (53, 59),
            (60, 65),
            (70, 72),
            (73, 75),
            (76, 78),
            (79, 81),
            (82, 84),
            (90, 91),
            (92, 93),
            (94, 96),
            (97, 99),
        ];
        let mut t = [0u8; 100];
        let mut f = 0usize;
        while f < 100 {
            t[f] = f as u8;
            f += 1;
        }
        let mut i = 0usize;
        while i < FAMILIES.len() {
            let (first, last) = FAMILIES[i];
            let mut k = first;
            while k <= last {
                t[k] = first as u8;
                k += 1;
            }
            i += 1;
        }
        t[87] = 90;
        t[88] = 92;
        t
    };
    if format < 100 {
        u32::from(TABLE[format as usize])
    } else {
        format
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Returns `(format, dimension, depth_or_array_size, sample_count)` for a null-desc
/// RTV/DSV targeting a typeless host copy (`None` if the host copy is already typed).
pub(crate) fn null_view_shape(this: This) -> Option<(u32, u32, u16, u32)> {
    let fmt = view_format(this)?;
    let desc = &resource(this).desc;
    Some((fmt, desc.dimension, desc.depth_or_array_size, desc.sample_count))
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0. Multisampled textures may only have 1 mip
/// level per D3D12 spec.
fn mip_count(desc: &ResourceDesc) -> u32 {
    if desc.dimension != BUFFER && desc.sample_count > 1 {
        return 1;
    }
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

/// Layout for landing a boxed or full texture readback into title memory
/// while preserving unwritten rows, slices, and title padding (`08-victory-xmem 00d72dd`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ReadBackLayout {
    pub(crate) row: usize,
    pub(crate) rows: usize,
    pub(crate) depth: usize,
    pub(crate) title_bytes: usize,
    host_pitch: usize,
    title_pitch: usize,
    title_slice_pitch: usize,
}

impl ReadBackLayout {
    /// Copies written rows out of a mapped host readback buffer into `title`.
    ///
    /// # Safety
    /// `source` holds the host footprint and `title` holds at least `title_bytes`
    /// writable bytes; the two ranges do not overlap.
    pub(crate) unsafe fn copy_rows(&self, source: *const u8, title: *mut u8) {
        for slice in 0..self.depth {
            let host_slice = slice * self.host_pitch * self.rows;
            let title_slice = slice * self.title_slice_pitch;
            for row in 0..self.rows {
                // SAFETY: both pitches and covered extents were checked at record time.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source.add(host_slice + row * self.host_pitch),
                        title.add(title_slice + row * self.title_pitch),
                        self.row,
                    );
                }
            }
        }
    }
}

/// Bytes, width and height of one complete storage block. Packed RGB
/// (`R8G8_B8G8_UNORM` / `G8R8_G8B8_UNORM`, DXGI 68/69) shares two color
/// components across two adjacent texels on the same row.
fn texel_block(format: u32) -> Option<(u64, u64, u64)> {
    if matches!(format, 68 | 69) {
        return Some((4, 2, 1));
    }
    let (bytes, block) = element(format)?;
    Some((bytes, block, block))
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block_w, block_h) = texel_block(self.format)?;
        let lines = u64::from(self.height).div_ceil(block_h).checked_mul(u64::from(self.depth))?;
        let last = u64::from(self.width).div_ceil(block_w).checked_mul(element)?;
        u64::from(self.row_pitch)
            .checked_mul(lines.saturating_sub(1))?
            .checked_add(last)
    }

    /// True when both footprints share the same DXGI format and row pitch.
    #[inline]
    pub(crate) fn same_pitch_and_format(&self, other: &Self) -> bool {
        self.format == other.format && self.row_pitch == other.row_pitch
    }

    /// For a read back through a host buffer at `(0, 0, 0)`: sizes the host footprint to the
    /// copied `source_box` (when formats share block geometry) while keeping the
    /// title's row and slice pitches in [`ReadBackLayout`] (`08-victory-xmem 00d72dd`).
    pub(crate) fn host_rows(
        &self,
        source_box: Option<(u32, [u32; 3])>,
    ) -> Option<(PlacedFootprint, u64, ReadBackLayout)> {
        let (host, size, _dst_offset, layout) = self.host_rows_at([0, 0, 0], source_box)?;
        Some((host, size, layout))
    }

    /// For a read back through a host buffer at block-aligned destination corner
    /// `dst_origin = [x, y, z]`: sizes the host footprint to the copied `source_box`
    /// (when formats share block geometry), validates bounds with checked arithmetic,
    /// and returns `(host_footprint, host_bytes, title_byte_offset, layout)` (`W37-A07`).
    pub(crate) fn host_rows_at(
        &self,
        dst_origin: [u32; 3],
        source_box: Option<(u32, [u32; 3])>,
    ) -> Option<(PlacedFootprint, u64, u64, ReadBackLayout)> {
        let (block_bytes, block_w, block_h) = texel_block(self.format)?;
        let [width, height, depth] = source_box
            .filter(|&(format, _)| texel_block(format) == Some((block_bytes, block_w, block_h)))
            .map_or([self.width, self.height, self.depth], |(_, extent)| extent);
        let [x, y, z] = dst_origin;
        if [width, height, depth].contains(&0)
            || !u64::from(x).is_multiple_of(block_w)
            || !u64::from(y).is_multiple_of(block_h)
            || x.checked_add(width).is_none_or(|end| end > self.width)
            || y.checked_add(height).is_none_or(|end| end > self.height)
            || z.checked_add(depth).is_none_or(|end| end > self.depth)
        {
            return None;
        }
        let row = usize::try_from(u64::from(width).div_ceil(block_w).checked_mul(block_bytes)?).ok()?;
        let rows = usize::try_from(u64::from(height).div_ceil(block_h)).ok()?;
        let title_rows = usize::try_from(u64::from(self.height).div_ceil(block_h)).ok()?;
        let title_pitch = self.row_pitch as usize;
        if title_pitch < row {
            return None;
        }
        let x_bytes = u64::from(x)
            .checked_div(block_w)?
            .checked_mul(block_bytes)?;
        let y_blocks = u64::from(y).checked_div(block_h)?;
        let slices = depth as usize;
        let host_pitch = row.max(1).checked_next_multiple_of(256)?;
        let size = host_pitch.checked_mul(rows)?.checked_mul(slices)?;
        let title_slice_pitch = title_pitch.checked_mul(title_rows)?;
        let dst_offset = u64::from(z)
            .checked_mul(u64::try_from(title_slice_pitch).ok()?)?
            .checked_add(y_blocks.checked_mul(u64::try_from(title_pitch).ok()?)?)?
            .checked_add(x_bytes)?;
        let title_bytes = title_slice_pitch
            .checked_mul(slices - 1)?
            .checked_add(title_pitch.checked_mul(rows - 1)?)?
            .checked_add(row)?;
        let host = PlacedFootprint {
            offset: 0,
            width,
            height,
            depth,
            row_pitch: u32::try_from(host_pitch).ok()?,
            ..*self
        };
        let layout = ReadBackLayout {
            row,
            rows,
            depth: slices,
            title_bytes,
            host_pitch,
            title_pitch,
            title_slice_pitch,
        };
        Some((host, size as u64, dst_offset, layout))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.checked_next_multiple_of(PITCH)?).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block_width, block_height) = texel_block(format)?;
    let width = desc
        .width
        .checked_shr(mip)
        .unwrap_or(0)
        .max(1)
        .checked_next_multiple_of(block_width)?;
    let height = u64::from(desc.height)
        .checked_shr(mip)
        .unwrap_or(0)
        .max(1)
        .checked_next_multiple_of(block_height)?;
    let depth = if desc.dimension == TEXTURE_3D {
        u32::from(desc.depth_or_array_size)
            .checked_shr(mip)
            .unwrap_or(0)
            .max(1)
    } else {
        1
    };
    let row_size = (width / block_width).checked_mul(element)?;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.checked_next_multiple_of(pitch_alignment)?).ok()?,
    };
    Some((
        footprint,
        u32::try_from(height / block_height).ok()?,
        row_size,
    ))
}

/// Device method: places subresources at 512-byte boundaries relative to the
/// caller's base. Row pitch is aligned to 512 bytes for depth/stencil planes
/// and 256 bytes otherwise. Unknown or overflowing sizes give the documented
/// all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = 0u64;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.filter(|_| known).and_then(|d| {
            let index = first.checked_add(i)?;
            let (mut footprint, row_count, row_size) = subresource(d, index)?;
            let offset = end.checked_next_multiple_of(PLACEMENT)?;
            footprint.offset = base.checked_add(offset)?;
            let pitch = u64::from(footprint.row_pitch);
            let lines = u64::from(row_count).checked_mul(u64::from(footprint.depth))?;
            let span = pitch
                .checked_mul(lines.saturating_sub(1))?
                .checked_add(row_size)?;
            let next_end = offset.checked_add(span)?;
            base.checked_add(next_end)?;
            end = next_end;
            Some((footprint, row_count, row_size))
        });
        let (layout, row_count, row_size) = match one {
            Some(placed) => placed,
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter().copied(), |_, _| ())) };
    out
}

/// The newer description (`D3D12_RESOURCE_DESC1`): the plain fields followed
/// immediately by a sampler feedback mip region (width, height, depth) inside
/// the 4 bytes of trailing padding that `ResourceDesc` leaves at the end.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc1 {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 64);
#[cfg(windows)]
const _: () = {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1;
    assert!(size_of::<ResourceDesc1>() == size_of::<D3D12_RESOURCE_DESC1>());
    assert!(align_of::<ResourceDesc1>() == align_of::<D3D12_RESOURCE_DESC1>());
    assert!(
        std::mem::offset_of!(ResourceDesc1, flags)
            == std::mem::offset_of!(D3D12_RESOURCE_DESC1, Flags)
    );
    assert!(
        std::mem::offset_of!(ResourceDesc1, mip_region)
            == std::mem::offset_of!(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion)
    );
};

impl ResourceDesc1 {
    fn plain(self) -> ResourceDesc {
        ResourceDesc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_count: self.sample_count,
            sample_quality: self.sample_quality,
            layout: self.layout,
            flags: self.flags,
        }
    }
}

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let count = if descs.is_null() { 0 } else { count as usize };
    // SAFETY: the title passes `count` 64-byte `D3D12_RESOURCE_DESC1` values;
    // `read_unaligned` handles 4-byte-aligned title buffers safely.
    let descs = (0..count).map(|i| unsafe { descs.add(i).read_unaligned() }.plain());
    let total = place(descs, |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place(
    descs: impl Iterator<Item = ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(&desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::trace!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::debug!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heaps: the title makes one"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    /// No memory: an object at a loaded handle (`crate::mips`), whose
    /// texture is the handle's ([`create_at_address`]). The handle stands
    /// where an address would be.
    Handle(u64),
}

impl Backing {
    fn label(&self) -> String {
        match *self {
            Backing::Committed(ref m) => format!("Committed({:#x})", m.address()),
            Backing::Placed { heap, offset } => format!("Placed(heap={heap:p}, off={offset:#x})"),
            Backing::Address(at) => format!("Address({at:p})"),
            Backing::Handle(h) => format!("Handle({h:#x})"),
        }
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    /// Monotonic allocation identity: unlike a title pointer it does not recur
    /// on address reuse (`W9C-6` / `50-larp-nerr d0a1346`).
    identity: u64,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    host: Hosted,
}

/// Cached subresource copyable footprints for aliased non-RT zero-copies
/// (`crate::barriers::copy_zeros`): avoids ~5,000/s `GetDesc` +
/// `GetCopyableFootprints` COM calls into `D3D12Core.dll`.
pub(crate) struct CopyZeroInfo {
    pub(crate) mips: u32,
    pub(crate) slices: u32,
    pub(crate) footprints: Box<[windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT]>,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    /// For a title texture's host copy: the layout the title's barriers in
    /// the lists submitted so far left each subresource in, as the host
    /// has it (`crate::barriers`; applied as each list is submitted,
    /// `HostList::layouts_submitted`, under the submission lock). What the
    /// layer records of its own on the texture at a submission brackets
    /// from it (`crate::barriers::bracket`).
    layouts: std::sync::Mutex<Layouts>,
    /// Its mips, array slices (one for a volume) and planes.
    shape: [u32; 3],
    /// The bytes the host gives it.
    bytes: u64,
    /// The host texture's resource flags, as made (a description never
    /// changes): what the list's moves and [`HostTexture::title_written`]
    /// read in place of asking the texture (`GetDesc`) at every use.
    flags: u32,
    /// Cached immutable `D3D12_RESOURCE_DESC` metadata (`Format.0`, `Dimension.0`,
    /// `SampleDesc.Count`, `Width`, `Height`, `DepthOrArraySize`) from creation
    /// so barrier hot paths (`taken`, `clear_aliased_rt`, `copy_zeros`,
    /// `discard_zero`) never re-invoke `ID3D12Resource::GetDesc()`.
    desc_format: i32,
    desc_dimension: i32,
    desc_samples: u32,
    desc_width: u32,
    desc_height: u32,
    desc_depth_or_array: u16,
    /// Lazily cached subresource footprints for `crate::barriers::copy_zeros`.
    zero_footprints: std::sync::OnceLock<CopyZeroInfo>,
    /// Whether its contents come from title memory ([`fills`]), for the
    /// memory line ([`census`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    filled: bool,
    /// Its contents went up at one of the title's events (`crate::texevents`,
    /// the video write-back) since it was made.
    fed: std::sync::atomic::AtomicBool,
    /// Diagnostics: a list recorded it in a write state since its last
    /// upload at a lock of a texture the host writes (`crate::texevents`
    /// `lock_written`; set in `HostList::uses`).
    #[cfg(feature = "diagnostics")]
    list_wrote: std::sync::atomic::AtomicBool,
    /// The formats outside its family it was made castable to
    /// (`crate::formatviews`): views in them are made of it
    /// (`crate::descriptor::host` `fits`). Empty for most.
    casts: Box<[u32]>,
    /// A view in one of [`HostTexture::casts`] was made of it
    /// ([`cast_at`]): counted while it lives.
    cast_viewed: std::sync::atomic::AtomicBool,
    /// Placed in the shared alias-pool heap (`crate::poolheap`): unwritten
    /// render-target pixels may inherit stale VRAM from aliased siblings unless
    /// cleared on `LAYOUT_UNDEFINED` / `DISCARD` acquisition (`crate::barriers`).
    /// Whether this texture was placed inside the shared alias-pool heap
    /// (`crate::poolheap`) or shared-depth heap.
    aliased: bool,
    /// True only when created as a committed resource (`CreateCommittedResource3`),
    /// never for placed resources (`poolheap`, `shared_depth`, `texheap`, `placedrt`).
    /// D3D12 `SetResidencyPriority` is legal on committed resources only.
    committed: bool,
    /// Whether this texture's guest address lies inside a title alias pool
    /// (`crate::regions::pool_range_of`), whether placed in a shared pool heap
    /// or committed with memory of its own (e.g., 16-32 GB GPUs with
    /// `LARP_ALIAS_SHARE=0`).
    in_alias_pool: bool,
    /// Set while `poolheap`'s 600-frame stale scan has demoted this object so the
    /// next use bypasses `STALE_TOUCH_STRIDE` and restores priority immediately.
    stale_demoted: std::sync::atomic::AtomicBool,
    /// `frame + 1` of the last `poolheap::touch` update (`0` = never touched).
    stale_touch_frame: std::sync::atomic::AtomicU64,
    /// Title-specified clear color (if non-depth & finite) for `LARP_DISCARD_ZERO=auto`
    /// and hardware fast-clear matching (`W9A+-2`, `57-larp-more-better`).
    clear_color: Option<[f32; 4]>,
    /// True only while a freshly committed (`!aliased`) host texture is still
    /// guaranteed WDDM/D3D12 zero-initialized at birth. Currently kept disabled
    /// via `take_known_zero_at_birth()` returning `false` (soundness under
    /// out-of-order submission & DISCARD compression invalidation).
    known_zero_at_birth: std::sync::atomic::AtomicBool,
    /// True while a placed `poolheap` RT/DS (or S3-promoted RT) texture in a
    /// `CREATE_NOT_ZEROED` heap has not yet received its one-time birth
    /// `DiscardResource` (fixes D3D12 `id=1422` without losing `CREATE_NOT_ZEROED`).
    needs_birth_discard: std::sync::atomic::AtomicBool,
    /// Set once when any barrier transitions this texture into `UNORDERED_ACCESS`,
    /// replacing the 64-mutex `ShaderWrittenTracker` map in `barriers.rs`.
    shader_written: std::sync::atomic::AtomicBool,
    /// True when this aliased UAV-only texture was promoted with
    /// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET` (`#6604` / `V3-4.3` / S3) so
    /// `barriers::texture_aliased` routes it through `taken()` (skipping
    /// `Kept`/`Written` while fast-clearing `Cleared`).
    promoted_rt: bool,
    /// Lazily pre-baked persistent CPU RTV handles for full-slice aliased
    /// zero-clears (`V3-4.3`), eliminating per-discard `CreateRenderTargetView`.
    aliased_rtvs: std::sync::OnceLock<Option<crate::barriers::PrebakedRtvs>>,
    /// Set once when `crate::vrs` downsamples this texture as a VRS rate image
    /// so `HostList::uses` only bumps `write_epoch` on actual VRS sources (0 RMW
    /// overhead on non-VRS textures; Atlas Loom C57).
    vrs_watched: std::sync::atomic::AtomicBool,
    /// Monotonic write counter bumped on write uses while `vrs_watched` is true
    /// to invalidate per-list VRS downsample caches (`crate::vrs`).
    write_epoch: std::sync::atomic::AtomicU64,
    /// For a texture of the layer's own, which no barrier of the title's
    /// is passed to: the legacy state it is in whenever no command of a
    /// list is using it otherwise. A list that needs another state for a
    /// use moves it there and back before it closes
    /// (`HostList::own_use`), so every list finds it there with no word
    /// from another. A depth texture's twins (unordered access), and the
    /// texture of a loaded handle (`crate::mips`) whose object this is
    /// ([`HostTexture::at_handle`]: the state its uploads' drains leave it
    /// in, which holds the views' reads and the copies out of it). None
    /// for a title texture's host copy.
    /// Whether this host texture is a depth texture / aliased pool texture.
    rest: Option<u32>,
    /// True once `copyback::buffers` registers a CPU readback buffer for this texture.
    /// Allows `HostList::uses` to skip locking `deferred.wrote` on the 99.5% of write
    /// textures that the CPU never reads back (`LARP_UAV_USES_FAST=1`).
    copyback_tracked: std::sync::atomic::AtomicBool,
    /// True once a shader/UAV view of this host texture has ever been mirrored
    /// into a shader-visible title descriptor heap slot (`0..count`), so shaders
    /// could index it bindlessly without naming it in `Touch::textures` (`17D-A2`).
    ever_in_bindless_heap: std::sync::atomic::AtomicBool,
    /// Pins a loaded handle's `Hosted` alive until after `self.texture` drops
    /// (declared AFTER `texture` so `ID3D12Resource::drop` releases its COM ref
    /// first, letting `Hosted::drop` -> `texheap::make::park` observe `refs == 1`).
    _hosted: Option<std::sync::Arc<crate::texevents::Hosted>>,
    /// Per-host-copy alias-pool token (`47-clancy-larp a05a56c`), declared AFTER
    /// `texture` so `ID3D12Resource::drop` runs before decrementing live tokens.
    pool_token: Option<crate::poolheap::PlacementToken>,
}

/// The layouts of a host texture's subresources ([`HostTexture::layouts`]):
/// one for all, or one each (by subresource index: mip, then slice, then
/// plane) once the title named some apart.
struct Layouts {
    all: u32,
    each: Vec<u32>,
}

/// Only entries recorded on this list are authoritative during parallel
/// recording. An unstated subresource remains unknown for the caller to
/// resolve from the title state. Replay in order, just as at submission
/// (`37-legend` `4b58fe3`).
pub(crate) fn recorded_layouts(
    shape: [u32; 3],
    entries: impl Iterator<Item = ([u32; 6], u32)>,
) -> Vec<([u32; 6], u32)> {
    let mut layouts = Layouts::new(crate::barriers::LAYOUT_UNDEFINED);
    for (sub, layout) in entries {
        layouts.stated(shape, sub, layout);
    }
    layouts.ranges()
}

impl Layouts {
    fn new(layout: u32) -> Self {
        Self { all: layout, each: Vec::new() }
    }

    fn ranges(&self) -> Vec<([u32; 6], u32)> {
        if self.each.is_empty() {
            vec![(crate::barriers::WHOLE, self.all)]
        } else {
            self.each
                .iter()
                .enumerate()
                .map(|(i, &layout)| ([i as u32, 0, 0, 0, 0, 0], layout))
                .collect()
        }
    }

    fn stated(&mut self, shape: [u32; 3], sub: [u32; 6], layout: u32) {
        if sub[1] == 0 && sub[0] == u32::MAX {
            self.all = layout;
            self.each.clear();
            return;
        }
        let [mips, slices, planes] = shape;
        let Some(total) = (mips as usize)
            .checked_mul(slices as usize)
            .and_then(|n| n.checked_mul(planes as usize))
        else {
            return;
        };
        if total == 0 {
            return;
        }
        if sub[1] == 0 {
            let index = sub[0] as usize;
            if index >= total {
                return;
            }
            if self.each.is_empty() {
                if self.all == layout {
                    return;
                }
                self.each = vec![self.all; total];
            }
            if let Some(l) = self.each.get_mut(index) {
                *l = layout;
            }
        } else {
            let p_end = sub[4].saturating_add(sub[5]).min(planes);
            let s_end = sub[2].saturating_add(sub[3]).min(slices);
            let m_end = sub[0].saturating_add(sub[1]).min(mips);
            if sub[4] >= p_end || sub[2] >= s_end || sub[0] >= m_end {
                return;
            }
            if sub[4] == 0 && p_end == planes && sub[2] == 0 && s_end == slices && sub[0] == 0 && m_end == mips {
                self.all = layout;
                self.each.clear();
                return;
            }
            if self.each.is_empty() {
                if self.all == layout {
                    return;
                }
                self.each = vec![self.all; total];
            }
            let mips_len = mips as usize;
            let plane_stride = mips_len * (slices as usize);
            for plane in sub[4]..p_end {
                for slice in sub[2]..s_end {
                    let row = (slice as usize) * mips_len + (plane as usize) * plane_stride;
                    for mip in sub[0]..m_end {
                        if let Some(l) = self.each.get_mut(row + (mip as usize)) {
                            *l = layout;
                        }
                    }
                }
            }
        }
        if self.each.iter().all(|&l| l == layout) {
            self.all = layout;
            self.each.clear();
        }
    }
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
pub(crate) type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds, on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
struct Hosted {
    /// The host copy (and eager twin when `LARP_LAZY_DEPTH_UAV_TWIN=0`) once made (`Box<Made>` owned via `AtomicPtr` for
    /// 100% lock-free zero-clone reads; `drop_host_copy` swaps to null and defers
    /// freeing via `host::retire` so live borrows remain valid through in-flight frames).
    made: std::sync::atomic::AtomicPtr<Made>,
    /// Lazily initialized depth-UAV colour twin (`W14A-17`, `82-cal b1bbfdc`).
    /// Null = uninitialized; `&NO_TWIN` = attempted and `None`; otherwise owned `Box<Option<Arc<Twin>>>`.
    lazy_twin: std::sync::atomic::AtomicPtr<Option<std::sync::Arc<Twin>>>,
    /// Alias-pool address passed to `twin_texture` if created lazily after `hosted_make`.
    twin_at: std::sync::atomic::AtomicUsize,
    /// Serializes first-time creation + `texevents::object_made` publication.
    made_lock: std::sync::Mutex<()>,
    /// The layout (a `D3D12_BARRIER_LAYOUT`; for a creation with a legacy
    /// state, the layout of that state) and clear value the title created
    /// the texture with.
    layout: u32,
    clear: Option<[u32; 5]>,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// Its contents come from the title's events (`crate::texevents`). Its
    /// host copy is filled whole from title memory when it is made (the
    /// last event left the memory as it is) and again at each event (an
    /// Unmap after a write lock, the video write-back).
    /// Set at the creation of a texture object the title fills, and for a
    /// texture [`texture_at`] makes for views placed at such an object's
    /// memory.
    evented: std::sync::atomic::AtomicBool,
    /// The host wrote it by a copy or resolve (`crate::texture::host_written`):
    /// its contents are on the host, not in title memory.
    host_written: std::sync::atomic::AtomicBool,
    /// The title wrote it by a lock although its contents are the host's
    /// (its flags, or `host_written`): from that Unmap on its lock writes
    /// are its content events (`crate::texevents` `lock_written`), and a host
    /// copy made after one is filled from its memory. It stays the host's
    /// otherwise.
    locked: std::sync::atomic::AtomicBool,
    /// The formats the title's own castable list names (device 0x3f8,
    /// [`create_committed3`]): its host copy is made castable to them too
    /// (`crate::formatviews`).
    casts: Box<[u32]>,
}

/// How a title texture came to be, for the texture events' counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Creation {
    /// The title's object at an address of its own (device 0x428): its
    /// initial data is tiled there before the call.
    Address,
    /// A committed resource (0x3f8): memory of ours, zeros until the title
    /// writes it through a Map.
    Committed,
    /// Placed in a heap (memory of ours).
    Heap,
    /// Made by [`texture_at`] for views placed at an object's memory.
    PlacedView,
}

impl Creation {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Creation::Address => "the title's object at an address",
            Creation::Committed => "committed",
            Creation::Heap => "placed in a heap",
            Creation::PlacedView => "made for placed views at an object's memory",
        }
    }
}

/// How `this` (a texture) came to be.
pub(crate) fn creation(this: This) -> Creation {
    let r = resource(this);
    match r.backing {
        Backing::Committed(_) => Creation::Committed,
        Backing::Placed { .. } => Creation::Heap,
        Backing::Address(_) if r.host.placed.load(std::sync::atomic::Ordering::Relaxed) => Creation::PlacedView,
        // (An object at a loaded handle is the title's object at its
        // texture's place; it has no memory and no events.)
        Backing::Address(_) | Backing::Handle(_) => Creation::Address,
    }
}

/// Whether `this` takes its contents from the title's texture events
/// ([`Hosted::evented`]).
pub(crate) fn evented(this: This) -> bool {
    !this.is_null() && resource(this).host.evented.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `this` is one of the title's own texture objects at an address
/// ([`ADDRESSED`]): the textures [`textures_at`] its memory gives are those
/// its events reach.
pub(crate) fn addressed(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_)) && creation(this) == Creation::Address
}

/// A texture object the title fills was created (`kind`): its contents come
/// from the title's texture events from now on ([`Hosted::evented`]).
/// The textures [`texture_at`] made for placed views at the memory of the
/// title's own object take theirs from the same events: the creation is the
/// first, so those with a host copy are filled now.
fn evented_from_creation(this: This, kind: Creation) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    crate::texevents::object_created(this, kind);
    if !fills(&r.desc) {
        return;
    }
    r.host.evented.store(true, Relaxed);
    if kind != Creation::Address {
        return;
    }
    let address = r.data() as u64;
    let size = footprint(&r.desc).map_or(0, |f| f.size);
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &p)| p)
        .collect();
    for p in placed {
        let p = p as This;
        if !within(p, size) {
            continue;
        }
        resource(p).host.evented.store(true, Relaxed);
        if let Some(host) = host_copy_made(p) {
            crate::texevents::object_made(p, &host);
        }
    }
}

/// Whether placed texture `placed` lies within `size` bytes of its start.
fn within(placed: This, size: u64) -> bool {
    footprint(&resource(placed).desc).is_some_and(|f| f.size <= size)
}

/// For the memory line: host copies of title textures made since the
/// start.
pub(crate) static COPIES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every title texture alive (not buffers), by address: for the statements
/// that find a texture by address after the fact ([`host_copy_stated`]) and
/// the memory line. A texture leaves the table before it is freed.
struct Textures {
    objects: std::collections::BTreeSet<usize>,
    /// Count of live non-placed title textures anchored at each GPU address
    /// (`01-vodka 7fa4e93`, `#4053`). Placed view entries retire with the last owner.
    anchors: std::collections::BTreeMap<u64, usize>,
}

static TEXTURES: std::sync::Mutex<Textures> = std::sync::Mutex::new(Textures {
    objects: std::collections::BTreeSet::new(),
    anchors: std::collections::BTreeMap::new(),
});

pub(crate) struct TextureTable(std::sync::MutexGuard<'static, Textures>);

impl std::ops::Deref for TextureTable {
    type Target = std::collections::BTreeSet<usize>;

    fn deref(&self) -> &Self::Target {
        &self.0.objects
    }
}

fn textures() -> TextureTable {
    TextureTable(TEXTURES.lock().unwrap_or_else(|e| e.into_inner()))
}

#[inline(always)]
const fn drop_evict() -> bool {
    true
}

/// Locks the live texture object set so deferred bindless paging retries can
/// keep a resolved title texture alive while creating its SRV/UAV.
#[inline(never)]
pub(crate) fn lock_texture_table() -> TextureTable {
    textures()
}

/// Locks the live texture object set and returns the guard only if `resource`
/// is still registered (`57-larp-more-better af6892c`).
#[inline(never)]
pub(crate) fn lock_live_texture(resource: usize) -> Option<TextureTable> {
    let live = textures();
    live.contains(&resource).then_some(live)
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory, oldest live writer first:
/// what a view the title places in that memory in another format shows
/// ([`alias_of`]). Retained by identity so releasing a newer writer restores
/// the surviving older one (`18-larpcity-neo 95e2b0d`, GPL-3.0-or-later). A
/// texture leaves the table before it is freed.
static TARGETS_AT: std::sync::OnceLock<std::sync::RwLock<crate::host::FastMap<u64, Vec<usize>>>> =
    std::sync::OnceLock::new();

#[inline]
fn targets_at() -> &'static std::sync::RwLock<crate::host::FastMap<u64, Vec<usize>>> {
    TARGETS_AT.get_or_init(|| std::sync::RwLock::new(crate::host::FastMap::default()))
}

/// Lock-free written-target bucket counter matching [`TARGETS_AT`] (`A-04`,
/// `#1687`): most textures the title places lie at none of those addresses, so
/// callers skip `targets_at().read()` when the bucket is zero.
static TARGETS_NEAR: Near<{ 1 << 14 }> = Near([const { AtomicU32::new(0) }; 1 << 14]);

/// Counted strictly under `targets_at().write()`: incremented before an entry
/// is pushed and decremented after it is removed. A reader observing `0` via
/// `Acquire` synchronizes-with the `Release` decrement and observes the map
/// after removal.
struct Near<const N: usize>([AtomicU32; N]);

impl<const N: usize> Near<N> {
    #[inline]
    fn place(&self, address: u64) -> &AtomicU32 {
        &self.0[((address >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % N]
    }

    #[inline]
    fn enters(&self, address: u64) {
        self.place(address).fetch_add(1, Release);
    }

    #[inline]
    fn leaves(&self, address: u64) {
        self.place(address).fetch_sub(1, Release);
    }

    /// True iff no live address in [`TARGETS_AT`] hashes to `address`'s bucket.
    #[inline]
    fn none(&self, address: u64) -> bool {
        self.place(address).load(Acquire) == 0
    }
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other's contents are the title memory's, which
/// nothing writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light.
/// With `crate::formatviews` such a view of a pair its table casts is a
/// view of the written texture itself ([`cast_at`]), and has no texture of
/// its own.
pub(crate) fn alias_of(this: This) -> Option<TextureRef> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one_texture(&r.desc) {
        return None;
    }
    if TARGETS_NEAR.none(r.data() as u64) {
        return None;
    }
    // Pin the current owner before releasing `targets_at()`'s lock (`W9C-6` /
    // `50-larp-nerr d0a1346`). Final release unlinks under `targets_at().write()`
    // before reclaiming the Box. Drop the lock before even a shape rejection
    // could drop the last reference (avoiding re-entrant write-lock deadlock!).
    let other = {
        let targets = targets_at().read().unwrap_or_else(|e| e.into_inner());
        targets
            .get(&(r.data() as u64))?
            .iter()
            .rev()
            .find_map(|&at| TextureRef::acquire(at))?
    };
    same_shape(&resource(other.get()).desc, &r.desc).then_some(other)
}

/// Pinned reference to a live title texture resource (`W9C-6` / `50-larp-nerr d0a1346`),
/// preventing release/reuse races while recording render-target alias copies.
pub(crate) struct TextureRef(usize);

impl TextureRef {
    fn acquire(at: usize) -> Option<Self> {
        if at == 0 {
            return None;
        }
        // SAFETY: caller holds `targets_at()` read lock; `Drop for Resource`
        // takes `targets_at().write()` before deallocating `Box<Resource>`, and
        // `add_ref_alive` returns `false` if refcount already reached 0.
        unsafe { object::add_ref_alive(at as This) }.then_some(Self(at))
    }

    #[inline]
    pub(crate) fn get(&self) -> This {
        self.0 as This
    }

    #[inline]
    pub(crate) fn id(&self) -> u64 {
        resource(self.get()).identity
    }
}

impl Drop for TextureRef {
    fn drop(&mut self) {
        resource_release(self.0 as This);
    }
}

/// Whether `d` describes a texture of a counted level chain and layers
/// and one sample (a level count of 0 asks for a full chain: not counted
/// here).
fn one_texture(d: &ResourceDesc) -> bool {
    d.dimension != BUFFER && d.mip_levels >= 1 && d.depth_or_array_size >= 1 && d.sample_count <= 1
}

/// Whether a texture the host writes, described by `written`, and a view's
/// texture placed in its memory, described by `read`, have the same
/// dimension, size, levels and layers and uncompressed texels of one width
/// ([`alias_of`], [`cast_at`]).
fn same_shape(written: &ResourceDesc, read: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    one_texture(written)
        && written.dimension == read.dimension
        && written.width == read.width
        && written.height == read.height
        && written.mip_levels == read.mip_levels
        && written.depth_or_array_size == read.depth_or_array_size
        && written.flags & DEPTH == 0
        && target_format(written.format) == written.format
        && element(written.format).is_some_and(|e| e.1 == 1 && Some(e) == element(read.format))
}

/// Why a shader view placed in the memory of a texture the host writes, in
/// a format the pair table casts that texture's format to
/// (`crate::formatviews`), is left to the copy ([`cast_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// A shape [`alias_of`] would not take either.
    Shape,
    /// The texture's host copy is not castable to the format (made before
    /// the rule, without the host's answer, or refused).
    NotCastable,
}

/// For a shader view placed at `address` with the resource description
/// `desc` (words), in `format` (the view's): the title texture the host
/// writes there, if the pair table casts its format to `format`
/// (`crate::formatviews`). `Ok`: that texture and its host copy (made now
/// if it is not: whether it is castable is known only once it is made),
/// castable to `format`, of the shape [`alias_of`] takes: the view is a
/// view of it. `Err`: why the view is left to the copy. `None`: no such
/// pair at that address.
pub(crate) fn cast_at(
    address: u64,
    desc: &[u32; 14],
    format: u32,
) -> Option<Result<(This, std::sync::Arc<HostTexture>), Left>> {
    cast_at_checked(address, desc, format, None)
}

/// As [`cast_at`], additionally verifying `written` is still present in `live`
/// (`TEXTURES` lock, acquired before `TARGETS_AT`) when called from a deferred
/// bindless paging retry (`57-larp-more-better af6892c`).
pub(crate) fn cast_at_checked(
    address: u64,
    desc: &[u32; 14],
    format: u32,
    live: Option<&TextureTable>,
) -> Option<Result<(This, std::sync::Arc<HostTexture>), Left>> {
    if TARGETS_NEAR.none(address) {
        return None;
    }
    // SAFETY: 56 bytes in the description's layout.
    let read = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let written = {
        // Under the table's lock: a texture leaves it before it is freed.
        let targets = targets_at().read().unwrap_or_else(|e| e.into_inner());
        let written = *targets.get(&address)?.last()?;
        if live.is_some_and(|live| !live.contains(&written)) {
            return None;
        }
        let written = written as This;
        let w = &resource(written).desc;
        if !crate::formatviews::pair(w.format, format) {
            return None;
        }
        if !fills(&read) || !one_texture(&read) || !same_shape(w, &read) {
            return Some(Err(Left::Shape));
        }
        written
    };
    // shortcut: as for `alias_of`'s answer, the texture is used after the
    // table's lock is let go: the title releases a texture only after the
    // lists that name it ran, and rewrites the views placed at it.
    match hosted(written, true) {
        Some((copy, _)) if copy.casts().contains(&format) => Some(Ok((written, copy))),
        _ => Some(Err(Left::NotCastable)),
    }
}

    /// Whether `texture` is the host copy of the title texture the host writes
    /// at `address`. Makes none, and never blocks (`02-larpcity #6070`).
    pub(crate) fn written_is(
        address: u64,
        texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    ) -> bool {
        if TARGETS_NEAR.none(address) {
            return false;
        }
        let targets = targets_at().read().unwrap_or_else(|e| e.into_inner());
        let Some(&at) = targets.get(&address).and_then(|v| v.last()) else { return false };
        let p = resource(at as This)
            .host
            .made
            .load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: non-null `made` points to a live `Box<Made>` retired only after in-flight frames.
        (!p.is_null()).then(|| unsafe { &*p }).is_some_and(|(copy, _)| copy.texture == *texture)
    }

/// Whether `this` is a texture [`texture_at`] made for views placed in
/// memory (not a title object).
pub(crate) fn made_for_views(this: This) -> bool {
    !this.is_null() && resource(this).host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// The title wrote texture `this`, one the host writes or wrote, by a lock:
/// its lock writes are its content events from now on ([`Hosted::locked`]).
/// Whether this is the first.
pub(crate) fn follow_locks(this: This) -> bool {
    !this.is_null() && !resource(this).host.locked.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Why a lock's write of texture `this` cannot go into its host copy, if
/// it cannot: a depth texture (the host copies whole subresources of depth
/// only, and one shaders also write has a colour twin the copy would miss;
/// the title locks none for writing) or one of several samples (no copy
/// from a buffer reaches it).
pub(crate) fn lock_excluded(this: This) -> Option<&'static str> {
    const DEPTH: u32 = 0x2;
    let d = &resource(this).desc;
    if d.flags & DEPTH != 0 {
        Some("depth")
    } else if d.sample_count > 1 {
        Some("multisampled")
    } else {
        None
    }
}

/// Texture `this`'s description as a line names it: dimension, width x
/// height x depth or layers, levels, format, flags, samples.
pub(crate) fn shape(this: This) -> String {
    let d = &resource(this).desc;
    let dimension = match d.dimension {
        2 => "1D",
        3 => "2D",
        TEXTURE_3D => "3D",
        _ => "?",
    };
    format!(
        "{dimension} {}x{}x{} levels {} format {} flags {:#x} samples {}",
        d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format, d.flags, d.sample_count
    )
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be; host copies are made on first use): a descriptor slot written
/// with a view of it waits (`crate::descriptor::make_waiting`).
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.load(std::sync::atomic::Ordering::Acquire).is_null()
}

/// The host side of title texture `this` by reference (lock-free after creation):
/// made now if it is not there and `make` says so. `None` for buffers and for
#[inline]
const fn should_touch_pool(
    in_alias_pool: bool,
    last_tag: u64,
    now: u64,
    stale_demoted: bool,
) -> bool {
    if !in_alias_pool {
        return false;
    }
    if stale_demoted || last_tag == 0 {
        return true;
    }
    let tag = now.saturating_add(1);
    tag.saturating_sub(last_tag) >= crate::poolheap::STALE_TOUCH_STRIDE
}

#[inline]
const fn should_apply_stale_demotion(last_tag: u64, scan_frame: u64) -> bool {
    let min_keep_tag = scan_frame
        .saturating_sub(crate::poolheap::STALE_RT_FRAMES)
        .saturating_add(1);
    last_tag <= min_keep_tag
}

#[inline(always)]
fn note_pool_use_for(r: &Resource, host: &HostTexture, object: usize) {
    if !host.in_alias_pool {
        return;
    }
    let now = crate::frame::current();
    let last_tag = host.stale_touch_frame.load(std::sync::atomic::Ordering::Relaxed);
    let demoted = host.stale_demoted.load(std::sync::atomic::Ordering::Relaxed);
    if !should_touch_pool(true, last_tag, now, demoted) {
        return;
    }
    note_pool_use_cold(r, host, object, now, now.saturating_add(1));
}

#[cold]
fn note_pool_use_cold(r: &Resource, host: &HostTexture, object: usize, now: u64, tag: u64) {
    use std::sync::atomic::Ordering::Release;
    match crate::poolheap::touch(object, now) {
        crate::poolheap::StaleTouch::Busy => {}
        crate::poolheap::StaleTouch::Untracked | crate::poolheap::StaleTouch::Active => {
            host.stale_touch_frame.fetch_max(tag, Release);
        }
        crate::poolheap::StaleTouch::Restored(priority) => {
            let _guard = r.host.made_lock.lock().unwrap_or_else(|e| e.into_inner());
            host.stale_touch_frame.fetch_max(tag, Release);
            host.stale_demoted.store(false, Release);
            if host.committed
                && let Some(h) = crate::host::host_if_initialized()
            {
                crate::residency::restore_resource_priority(&h.device, &host.texture, priority);
            }
            let total_restored = crate::poolheap::note_stale_restored();
            tracing::debug!(
                object = format_args!("{object:#x}"),
                committed = host.committed,
                ?priority,
                frame = now,
                total_restored,
                "alias pool: restored stale-demoted texture on reuse"
            );
        }
    }
}

/// Applies a 600-frame stale-texture demotion from `poolheap::old_pool_tick`
/// outside `poolheap::STATE`. Always sets `stale_demoted` on live pooled
/// `HostTexture`s so the next reuse restores tracker state immediately; calls
/// `residency::set_resource_stale_minimum` strictly on committed resources.
/// Returns `true` if a committed D3D12 resource priority was lowered.
pub(crate) fn apply_stale_demotion(object: usize, scan_frame: u64) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let Some(held) = held_texture(object) else {
        return false;
    };
    let r = resource(held.get());
    let _guard = r.host.made_lock.lock().unwrap_or_else(|e| e.into_inner());
    let p = r.host.made.load(Acquire);
    if p.is_null() {
        return false;
    }
    // SAFETY: `p` points to a live `Box<Made>` while `made_lock` is held.
    let host = &(unsafe { &*p }).0;
    if !should_apply_stale_demotion(host.stale_touch_frame.load(Acquire), scan_frame) {
        return false;
    }
    host.stale_demoted.store(true, Release);
    if host.committed
        && let Some(h) = crate::host::host_if_initialized()
    {
        crate::residency::set_resource_stale_minimum(&h.device, &host.texture);
        return true;
    }
    false
}

/// textures the host refuses.
#[inline]
fn hosted_ref<'a>(this: This, make: bool) -> Option<&'a Made> {
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let p = r.host.made.load(std::sync::atomic::Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: `p` points to a heap-allocated `Box<Made>` kept alive until `Drop` or
        // deferred `host::retire` after all in-flight frames finish.
        let made = unsafe { &*p };
        if make {
            note_pool_use_for(r, &made.0, this as usize);
        }
        return Some(made);
    }
    if !make || r.host.refused.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let made = hosted_make(this, r)?;
    note_pool_use_for(r, &made.0, this as usize);
    Some(made)
}

#[cold]
fn hosted_make<'a>(this: This, r: &'a Resource) -> Option<&'a Made> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    let _guard = r.host.made_lock.lock().unwrap_or_else(|e| e.into_inner());
    let p = r.host.made.load(Acquire);
    if !p.is_null() {
        // SAFETY: `p` points to a live `Box<Made>`.
        return Some(unsafe { &*p });
    }
    if r.host.refused.load(Relaxed) {
        return None;
    }
    let clear = r
        .host
        .clear
        .as_ref()
        .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
    // In the layout the title created it with, as the host has that
    // layout (`crate::barriers`): the title's barriers of it start
    // there.
    let layout = crate::barriers::made_in(r.host.layout, r.desc.flags & 6 == 6);
    // A title's object at an address may be a member of the alias
    // pool, placed in its heap (`crate::poolheap`).
    let at = match r.backing {
        Backing::Address(at) if !r.host.placed.load(Relaxed) => at as usize,
        _ => 0,
    };
    // Capture the placement the title object was registered under before making
    // its host copy (which may happen after the pool was replaced).
    let placement = if at != 0 { crate::poolheap::placement_of(this as usize) } else { None };
    let Some(HostTextureMade {
        texture,
        casts,
        aliased,
        pooled,
        committed,
        already_placedrt_cleared,
        pool_token,
    }) = host_texture(&r.desc, layout, clear, Some(&r.host.casts), at, placement)
    else {
        r.host.refused.store(true, Relaxed);
        return None;
    };
    // Over the name `host_texture` gave it: the title's object, and the
    // name the title gave that, for a report of a fault on the card.
    crate::host::name(&texture, || {
        format!(
            "title texture {this:p} {}x{} f{} flags {:#x}{}",
            r.desc.width,
            r.desc.height,
            r.desc.format,
            r.desc.flags,
            crate::object::title_name(this).map(|n| format!(" \"{n}\"")).unwrap_or_default()
        )
    });
    r.host.twin_at.store(at, Relaxed);
    let lazy = lazy_depth_uav_twin();
    let twin = if lazy {
        None
    } else {
        twin_texture(&r.desc, &texture, at)
    };
    // One line per depth texture with unordered access: its address is
    // the one target dumps and the captured frame's list of commands
    // name.
    if r.desc.flags & 6 == 6 {
        tracing::debug!(
            resource = ?this,
            desc = ?r.desc,
            twin = twin.is_some(),
            lazy,
            backing = %r.backing.label(),
            "depth textures: one with unordered access made"
        );
    }
    let mut host = HostTexture::new(texture, layout);
    host.filled = fills(&r.desc);
    host.aliased = aliased;
    host.committed = committed;
    host.pool_token = pool_token;
    host.in_alias_pool = aliased || (at != 0 && crate::regions::pool_range_of(at).is_some());
    if (r.desc.flags & 2) == 0
        && let Some(cv) = r.host.clear
    {
        let c = [
            f32::from_bits(cv[1]),
            f32::from_bits(cv[2]),
            f32::from_bits(cv[3]),
            f32::from_bits(cv[4]),
        ];
        if c.iter().all(|v| v.is_finite()) {
            host.clear_color = Some(c);
        }
    }
    host.promoted_rt = host.in_alias_pool && (r.desc.flags & 1) == 0 && (host.flags & 1) != 0;
    if placed_rtds_needs_birth_init(aliased, pooled, host.flags, already_placedrt_cleared) {
        // Enqueue a one-time birth `DiscardResource` on `PreBatch` so placed/aliased/pooled
        // RT/DS textures (including `poolheap::shared_depth` and `texheap` where
        // `pool_token` is `None`) are initialized BEFORE any `CopyTextureRegion` /
        // `CopyResource` (`id=1422`), falling back to barrier-time `needs_birth_discard`
        // only if the initial layout is not DIRECT-compatible.
        if !crate::placedrt::enqueue_birth_discard(&host.texture, host.flags, layout) {
            host.needs_birth_discard.store(true, std::sync::atomic::Ordering::Release);
        }
    }
    if !casts.is_empty() {
        use crate::formatviews::{N, add};
        add(N::Made, 1);
        add(N::Alive, 1);
        add(N::AliveBytes, host.bytes);
        host.casts = casts;
    }
    COPIES_MADE.fetch_add(1, Relaxed);
    let host = std::sync::Arc::new(host);
    // A texture of the title's events: filled whole from title memory
    // now (what its last event left there), ahead of the next
    // submission, and fed from then on. Under `made_lock`: a thread that
    // asks for the host copy finds it fed once its upload is queued.
    // So is one the host writes that the title wrote by a lock.
    if r.host.evented.load(Relaxed) || r.host.locked.load(Relaxed) {
        crate::texevents::object_made(this, &host);
    }
    let raw = Box::into_raw(Box::new((host, twin)));
    r.host.made.store(raw, Release);
    // Slots the title wrote with views of it while it had no host copy
    // are made before the next submission runs.
    crate::descriptor::texture_made(this as usize);
    // SAFETY: `raw` was just stored and remains live until `Drop` or deferred `host::retire`.
    Some(unsafe { &*raw })
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[inline]
fn hosted(this: This, make: bool) -> Option<Made> {
    hosted_ref(this, make).cloned()
}

/// A statement of the title's said the memory of texture `resource` written
/// while it had no host copy (`crate::texevents` `feed`), or a slot made
/// inside a submission's drain found it so (`crate::descriptor`
/// `stated_late`): if slots wait for its copy, the copy is made now, and its
/// making fills it from the statement. Whether it was. `resource` may be
/// gone by now (whoever found it holds nothing of it): it is looked up
/// under the table's lock, which a texture leaves before it is freed.
pub(crate) fn host_copy_stated(resource: This) -> bool {
    // Pin a COM reference under `TEXTURES` and immediately DROP the global mutex
    // BEFORE `hosted_ref(resource, true)` allocates D3D12 textures or detiles!
    let Some(_held) = held_texture(resource as usize) else {
        return false;
    };
    crate::descriptor::waits(resource as usize)
        && host_waits(resource)
        && hosted_ref(resource, true).is_some()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(feature = "diagnostics")]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted_ref(this, false)?;
    Some(&host.texture)
}

/// For the memory line ([`Census::by`]): the kinds of title textures by
/// the bind flags the title gave them (depth; else render target; else
/// unordered access; else none of these).
#[cfg(feature = "diagnostics")]
pub(crate) const KINDS: [&str; 4] = ["depth", "render target", "unordered access only", "none of these"];

/// For the memory line ([`Census::by`]): the size classes of host copies,
/// by their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) const SIZES: [&str; 5] = ["under 1 MiB", "1 to 4 MiB", "4 to 16 MiB", "16 to 64 MiB", "64 MiB and over"];

/// What [`census`] finds.
#[cfg(feature = "diagnostics")]
pub(crate) struct Census {
    /// Title textures with a host copy the host renders to or writes and
    /// those copies' bytes (colour twins included); title textures without
    /// a host copy and the bytes of title memory they are; host copies of
    /// textures the title fills and their bytes; of all title textures,
    /// the placed ones with a host copy; the bytes of the colour twins
    /// alone (the layer's own: the console has no second texture for a
    /// depth texture shaders write); and, of the host copies of placed
    /// textures the title fills, the bytes of those whose title memory is
    /// not mapped any more and of those a descriptor slot still shows (the
    /// card holds a texture the title has given up for as long as a slot
    /// shows it). The last two are estimates from every 16th such texture:
    /// asking Windows about the memory of all 16,000 takes too long.
    pub(crate) counts: [u64; 10],
    /// Title textures with a host copy, by where the title's object lies
    /// (0: in the alias pool's reservation, `crate::regions::pool_ranges`;
    /// 1: elsewhere), by [`KINDS`] and by the [`SIZES`] of the host copy:
    /// how many, and the host copies' bytes (twins not included).
    pub(crate) by: [[[[u64; 2]; SIZES.len()]; KINDS.len()]; 2],
    /// Title textures with no host copy yet, by the same place: how many,
    /// and the bytes of title memory they are.
    pub(crate) unmade: [[u64; 2]; 2],
    /// The largest host copies, largest first: their bytes and what they
    /// are.
    pub(crate) largest: Vec<(u64, String)>,
    /// Depth textures' twins ([`Twin`]): colour twins, depth plane twins
    /// and through buffers, how many and their bytes (0 to 5); the colour
    /// twins and the plane twins ever asked for ([`Twin::asked`]), how many
    /// and their bytes (6 to 9); the depth textures none of whose twins was
    /// ever asked for, and the bytes of all their twins and through
    /// buffers (10, 11).
    pub(crate) twins: [u64; 12],
    /// The textures with a host copy whose object lies in the alias pool:
    /// their title memory (start, end) and their host copies' bytes.
    pub(crate) in_pool: Vec<(usize, usize, u64)>,
    /// Every texture whose object lies in the alias pool, with a host copy
    /// or not: its title memory (start, end), its host copy's bytes (0:
    /// none yet) and its kind (an index of [`KINDS`]).
    pub(crate) pool_all: Vec<(usize, usize, u64, usize)>,
}

/// For the memory lines: the title textures alive and their host copies
/// ([`Census`]), in one walk of the table.
#[cfg(feature = "diagnostics")]
pub(crate) fn census() -> Census {
    use std::sync::atomic::Ordering::Relaxed;
    const EVERY: u64 = 16;
    const LARGEST: usize = 10;
    const MIB: u64 = 1 << 20;
    let mut c = Census {
        counts: [0; 10],
        by: [[[[0; 2]; SIZES.len()]; KINDS.len()]; 2],
        unmade: [[0; 2]; 2],
        largest: Vec::new(),
        twins: [0; 12],
        in_pool: Vec::new(),
        pool_all: Vec::new(),
    };
    let count = &mut c.counts;
    let mut placed_filled = 0u64;
    // Asked before the table is locked: no lock of the reservations' is
    // held with it.
    let pool = crate::regions::pool_ranges();
    let mut sizes: Vec<(u64, usize)> = Vec::new();
    let mut non_pool_by_addr: std::collections::HashMap<usize, Vec<(u64, u32, (u64, u32, u32, u32, u32))>> =
        std::collections::HashMap::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        let start = r.data() as usize;
        let place = usize::from(!(matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e)));
        let made_ptr = r.host.made.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: live `Box<Made>` if non-null.
        let made = (!made_ptr.is_null()).then(|| unsafe { &*made_ptr });
        if place == 1
            && matches!(r.backing, Backing::Address(_))
            && !r.host.placed.load(Relaxed)
            && !fills(&r.desc)
            && let Some((host, _)) = made
        {
            non_pool_by_addr.entry(start).or_default().push((host.bytes, r.desc.flags, r.desc.brief()));
        }
        if place == 0 {
            let kind = match r.desc.flags {
                f if f & 2 != 0 => 0,
                f if f & 1 != 0 => 1,
                f if f & 4 != 0 => 2,
                _ => 3,
            };
            let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
            c.pool_all.push((start, start + title, made.map_or(0, |(host, _)| host.bytes), kind));
        }
        match made {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
                let kind = match r.desc.flags {
                    f if f & 2 != 0 => 0,
                    f if f & 1 != 0 => 1,
                    f if f & 4 != 0 => 2,
                    _ => 3,
                };
                let size = match host.bytes {
                    b if b < MIB => 0,
                    b if b < 4 * MIB => 1,
                    b if b < 16 * MIB => 2,
                    b if b < 64 * MIB => 3,
                    _ => 4,
                };
                let cell = &mut c.by[place][kind][size];
                cell[0] += 1;
                cell[1] += host.bytes;
                sizes.push((host.bytes, at));
                if place == 0 {
                    let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
                    c.in_pool.push((start, start + title, host.bytes));
                }
                if let Some(t) = twin {
                    let mut all_bytes = t.colour.bytes;
                    c.twins[0] += 1;
                    c.twins[1] += t.colour.bytes;
                    let colour_asked = t.asked[0].load(Relaxed);
                    if colour_asked {
                        c.twins[6] += 1;
                        c.twins[7] += t.colour.bytes;
                    }
                    let mut plane_asked = false;
                    if let Some(p) = t.plane() {
                        all_bytes += p.bytes;
                        c.twins[2] += 1;
                        c.twins[3] += p.bytes;
                        plane_asked = t.asked[1].load(Relaxed);
                        if plane_asked {
                            c.twins[8] += 1;
                            c.twins[9] += p.bytes;
                        }
                    }
                    if let Some(through) = &t.through {
                        // As `crate::hostmem` counts a buffer.
                        // SAFETY: a plain query of a live resource.
                        let bytes = unsafe { through.GetDesc() }.Width.next_multiple_of(KIB_64);
                        all_bytes += bytes;
                        c.twins[4] += 1;
                        c.twins[5] += bytes;
                    }
                    if !colour_asked && !plane_asked {
                        c.twins[10] += 1;
                        c.twins[11] += all_bytes;
                    }
                }
            }
            None => {
                let bytes = footprint(&r.desc).map_or(0, |f| f.size);
                count[2] += 1;
                count[3] += bytes;
                c.unmade[place][0] += 1;
                c.unmade[place][1] += bytes;
            }
        }
    }
    sizes.sort_unstable_by_key(|&(bytes, _)| std::cmp::Reverse(bytes));
    for &(bytes, at) in sizes.iter().take(LARGEST) {
        // SAFETY: as above, under the same lock.
        let r = unsafe { &*(at as *const Resource) };
        let (width, height, slices, mips, format) = r.desc.brief();
        let start = r.data() as usize;
        let in_pool = matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e);
        let made_ptr = r.host.made.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: live `Box<Made>` if non-null, held under the `textures()` lock.
        let twin = (!made_ptr.is_null())
            .then(|| unsafe { &*made_ptr })
            .and_then(|(_, t)| t.as_ref().map(|t| t.colour.bytes + t.plane().map_or(0, |p| p.bytes)));
        c.largest.push((
            bytes,
            format!(
                "{width}x{height}x{slices} {mips} mips f{format}{} flags {:#x}, {:.1} MiB{} ({:.1} MiB of title memory), {}, \
                 {} at {start:#x}",
                if r.desc.sample_count > 1 { format!(" {} samples", r.desc.sample_count) } else { String::new() },
                r.desc.flags,
                bytes as f64 / MIB as f64,
                twin.map_or(String::new(), |t| format!(" and twins {:.1} MiB", t as f64 / MIB as f64)),
                footprint(&r.desc).map_or(0, |f| f.size) as f64 / MIB as f64,
                creation(at as This).name(),
                if in_pool { "in the alias pool" } else { "outside the alias pool" },
            ),
        ));
    }
    let (mut other_addrs, mut other_tex, mut other_own, mut other_min) = (0u64, 0u64, 0u64, 0u64);
    let mut other_sample: Vec<String> = Vec::new();
    for (addr, items) in non_pool_by_addr {
        if items.len() < 2 || items.iter().all(|&(_, f, _)| f & 6 == 6) {
            continue;
        }
        other_addrs += 1;
        other_tex += items.len() as u64;
        other_own += items.iter().map(|&(b, _, _)| b).sum::<u64>();
        other_min += items.iter().map(|&(b, _, _)| b).max().unwrap_or(0);
        if other_sample.len() < 8 {
            let desc_s: Vec<String> = items
                .iter()
                .map(|&(b, f, (w, h, s, m, fmt))| format!("{w}x{h}x{s} m{m} f{fmt} fl{f:#x} ({}K)", b >> 10))
                .collect();
            other_sample.push(format!("{addr:#x}: [{}]", desc_s.join(", ")));
        }
    }
    if other_addrs > 0 {
        tracing::debug!(
            "outside-pool shared-address non-depth+UAV host-written textures: {other_addrs} addrs ({other_tex} tex), \
             {:.1} MiB own -> {:.1} MiB aliased (potential save {:.1} MiB); sample: {}",
            other_own as f64 / MIB as f64,
            other_min as f64 / MIB as f64,
            (other_own.saturating_sub(other_min)) as f64 / MIB as f64,
            other_sample.join("; "),
        );
    }
    c
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

type TexShapeKey = (u32, u32, u16, i32, u32, u32);
static HOST_TEX_CENSUS: std::sync::Mutex<Option<std::collections::HashMap<TexShapeKey, (u64, u64)>>> =
    std::sync::Mutex::new(None);

fn record_tex_census(key: TexShapeKey, bytes: u64, add: bool) {
    if !crate::hostmem::breakdown_info() {
        return;
    }
    let mut g = HOST_TEX_CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(std::collections::HashMap::new);
    if add {
        let e = map.entry(key).or_insert((0, 0));
        e.0 = e.0.saturating_add(1);
        e.1 = e.1.saturating_add(bytes);
    } else if let Some(e) = map.get_mut(&key) {
        e.0 = e.0.saturating_sub(1);
        e.1 = e.1.saturating_sub(bytes);
        if e.0 == 0 {
            map.remove(&key);
        }
    }
}

/// Top-15 live `HostTexture` shapes by bytes for `LARP_VRAM_BREAKDOWN=1`.
pub(crate) fn top_host_texture_shapes() -> String {
    if !crate::hostmem::breakdown_info() {
        return String::new();
    }
    let mut rows: Vec<(TexShapeKey, u64, u64)> = {
        let g = HOST_TEX_CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = g.as_ref() else {
            return String::new();
        };
        map.iter().map(|(&k, &(n, b))| (k, n, b)).collect()
    };
    rows.sort_by_key(|&(_, _, b)| std::cmp::Reverse(b));
    rows.truncate(15);
    rows.into_iter()
        .map(|((w, h, d, fmt, flags, mips), n, b)| {
            format!("{}MB({n}x {w}x{h}x{d} L{mips} f{fmt} {flags:#x})", b >> 20)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The bytes the host allocates for a texture described by `desc`.
fn host_bytes(desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    if let Some(bytes) = crate::texheap::cached_alloc_bytes(host, &desc) {
        return bytes;
    }
    // SAFETY: a plain query on a live device.
    unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
}

impl HostTexture {
    /// The host copy of a title texture, made in host layout `layout`.
    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let bytes = host_bytes(desc);
        let shape = shape_of(&texture, &desc);
        let desc_width = desc.Width.min(u64::from(u32::MAX)) as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        record_tex_census(
            (desc_width, desc.Height, desc.DepthOrArraySize, desc.Format.0, desc.Flags.0 as u32, shape[0].max(1)),
            bytes,
            true,
        );
        HostTexture {
            layouts: std::sync::Mutex::new(Layouts::new(layout)),
            shape,
            texture,
            bytes,
            flags: desc.Flags.0 as u32,
            desc_format: desc.Format.0,
            desc_dimension: desc.Dimension.0,
            desc_samples: desc.SampleDesc.Count,
            desc_width,
            desc_height: desc.Height,
            desc_depth_or_array: desc.DepthOrArraySize,
            zero_footprints: std::sync::OnceLock::new(),
            filled: false,
            fed: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            aliased: false,
            committed: false,
            in_alias_pool: false,
            stale_demoted: std::sync::atomic::AtomicBool::new(false),
            stale_touch_frame: std::sync::atomic::AtomicU64::new(0),
            clear_color: None,
            known_zero_at_birth: std::sync::atomic::AtomicBool::new(false),
            needs_birth_discard: std::sync::atomic::AtomicBool::new(false),
            shader_written: std::sync::atomic::AtomicBool::new(false),
            promoted_rt: false,
            aliased_rtvs: std::sync::OnceLock::new(),
            vrs_watched: std::sync::atomic::AtomicBool::new(false),
            write_epoch: std::sync::atomic::AtomicU64::new(0),
            rest: None,
            copyback_tracked: std::sync::atomic::AtomicBool::new(false),
            ever_in_bindless_heap: std::sync::atomic::AtomicBool::new(false),
            _hosted: None,
            pool_token: None,
        }
    }

    /// Cached immutable texture metadata `(flags, dxgi_format, dimension, samples, mips, slices)`
    /// captured once at `HostTexture::new`, avoiding `ID3D12Resource::GetDesc()` on barrier hot paths.
    #[inline(always)]
    pub(crate) fn desc_meta(&self) -> (u32, i32, i32, u32, u32, u32) {
        (
            self.flags,
            self.desc_format,
            self.desc_dimension,
            self.desc_samples,
            self.shape[0].max(1),
            self.shape[1].max(1),
        )
    }

    /// Cached immutable texture extent `(width, height, depth_or_array_size)`
    /// captured once at `HostTexture::new` (preserves 3D depth, unlike `shape[1]`).
    #[inline(always)]
    pub(crate) fn desc_extent(&self) -> (u32, u32, u16) {
        (self.desc_width, self.desc_height, self.desc_depth_or_array)
    }

    /// Lazily queries and caches all subresource `D3D12_SUBRESOURCE_FOOTPRINT`s in a single
    /// `ID3D12Device::GetCopyableFootprints` call for `crate::barriers::copy_zeros`.
    pub(crate) fn copy_zero_info(
        &self,
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    ) -> &CopyZeroInfo {
        self.zero_footprints.get_or_init(|| {
            use windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT;
            // SAFETY: plain query on a live resource, run once per aliased texture lifetime.
            let desc = unsafe { self.texture.GetDesc() };
            let mips = self.shape[0].max(1);
            let slices = self.shape[1].max(1);
            let total = (mips as usize).saturating_mul(slices as usize);
            let mut placed = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); total];
            if total > 0 {
                // SAFETY: plain device query into caller-owned slice of `total` entries.
                unsafe {
                    device.GetCopyableFootprints(
                        &desc,
                        0,
                        total as u32,
                        0,
                        Some(placed.as_mut_ptr()),
                        None,
                        None,
                        None,
                    );
                }
            }
            let footprints = placed.into_iter().map(|p| p.Footprint).collect::<Box<[_]>>();
            CopyZeroInfo { mips, slices, footprints }
        })
    }

    /// Marks this host texture as a VRS rate image source so write uses bump
    /// [`write_epoch`](Self::write_epoch) for per-list VRS downsample caching (Atlas C57).
    #[inline]
    pub(crate) fn mark_vrs_watched(&self) {
        if !self.vrs_watched.load(std::sync::atomic::Ordering::Relaxed) {
            self.vrs_watched.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn vrs_watched(&self) -> bool {
        self.vrs_watched.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn write_epoch(&self) -> u64 {
        self.write_epoch.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn bump_write_epoch(&self) {
        self.write_epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Marks that a shader/UAV view of this texture has been mirrored into a
    /// shader-visible title descriptor heap slot (`0..count`) (`17D-A2`).
    #[inline]
    pub(crate) fn mark_in_bindless_heap(&self) {
        if !self.ever_in_bindless_heap.load(std::sync::atomic::Ordering::Relaxed) {
            self.ever_in_bindless_heap.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether a shader/UAV view of this texture has ever been mirrored into a
    /// shader-visible title descriptor heap slot (`17D-A2`).
    #[inline]
    pub(crate) fn ever_in_bindless_heap(&self) -> bool {
        self.ever_in_bindless_heap.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Marks this host texture as having a CPU readback buffer (`crate::copyback::buffers`).
    #[inline]
    pub(crate) fn mark_copyback_tracked(&self) {
        self.copyback_tracked.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether `crate::copyback::buffers` tracks CPU readbacks for this texture.
    #[inline]
    pub(crate) fn copyback_tracked(&self) -> bool {
        self.copyback_tracked.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether this host texture is a depth texture placed in an aliased heap
    /// (`crate::poolheap` or `crate::poolheap::shared_depth`).
    #[cfg(feature = "diagnostics")]
    #[inline]
    pub(crate) fn aliased_depth(&self) -> bool {
        self.aliased && (self.flags & 2) != 0
    }

    /// Whether this host texture is placed in the shared alias-pool heap
    /// (`crate::poolheap`), where its memory may be shared with other members.
    #[inline]
    pub(crate) fn aliased(&self) -> bool {
        self.aliased
    }

    /// Alias for [`Self::aliased`] (shared pool-heap placement).
    #[inline]
    pub(crate) fn pooled(&self) -> bool {
        self.aliased
    }

    /// Whether this texture's guest address lies inside a title alias pool
    /// (`crate::regions::pool_range_of`), whether pooled or committed.
    #[inline]
    pub(crate) fn in_alias_pool(&self) -> bool {
        self.in_alias_pool
    }

    /// Title-specified clear color, if any (non-depth & finite).
    #[inline]
    pub(crate) fn clear_color(&self) -> Option<[f32; 4]> {
        self.clear_color
    }

    /// True when the texture's effective discard-clear value is all zero bits.
    #[inline]
    pub(crate) fn clear_color_is_zero(&self) -> bool {
        self.clear_color
            .is_none_or(|c| c.iter().all(|v| v.to_bits() == 0))
    }

    /// Consumes the birth-zero guarantee if active.
    ///
    /// Kept disabled (`false`) per `57-larp-more-better` v0.6.1 Opus P1-1:
    /// recording-time elision is unsafe under out-of-order command list
    /// submission, list re-execution, and DISCARD color-compression invalidation;
    /// S3 ROP fast-clear handles the clear safely in hardware.
    #[inline]
    pub(crate) fn take_known_zero_at_birth(&self) -> bool {
        let _ = self
            .known_zero_at_birth
            .swap(false, std::sync::atomic::Ordering::AcqRel);
        false
    }

    /// Consumes the one-time birth `DiscardResource` flag for `CREATE_NOT_ZEROED`
    /// placed RT/DS textures (`id=1422`).
    #[inline]
    pub(crate) fn take_birth_discard(&self) -> bool {
        self.needs_birth_discard.load(std::sync::atomic::Ordering::Relaxed)
            && self.needs_birth_discard.swap(false, std::sync::atomic::Ordering::AcqRel)
    }

    /// Invalidates any birth-zero guarantee once a write, bind, or barrier touches this texture.
    #[inline]
    pub(crate) fn clear_known_zero_at_birth(&self) {
        if self.known_zero_at_birth.load(std::sync::atomic::Ordering::Relaxed) {
            self.known_zero_at_birth
                .store(false, std::sync::atomic::Ordering::Release);
        }
    }

    /// Marks this texture as having entered `UNORDERED_ACCESS` (lock-free fast path:
    /// skips atomic store once already set).
    #[inline(always)]
    pub(crate) fn note_shader_written(&self) {
        if !self.shader_written.load(std::sync::atomic::Ordering::Relaxed) {
            self.shader_written.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether any barrier has transitioned this texture into `UNORDERED_ACCESS`.
    #[inline(always)]
    pub(crate) fn is_shader_written(&self) -> bool {
        self.shader_written.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_known_zero_at_birth(&self) -> bool {
        self.known_zero_at_birth.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn s3_upgraded_rtv(&self) -> bool {
        self.promoted_rt
    }

    /// Whether this host texture is a render target placed in the shared
    /// alias-pool heap (`crate::poolheap`), requiring a zero-clear when
    /// acquired from `LAYOUT_UNDEFINED` / `DISCARD`.
    #[inline]
    pub(crate) fn aliased_rt(&self) -> bool {
        self.aliased && (self.flags & 1) != 0
    }

    /// Whether `ALLOW_RENDER_TARGET` was added solely by `#6604` / `V3-4.3`
    /// alias-pool UAV promotion (not requested by the title).
    #[inline]
    pub(crate) fn promoted_rt(&self) -> bool {
        self.promoted_rt
    }

    /// Persistent pre-baked full-slice CPU RTV handles for aliased zero-clears.
    #[inline]
    pub(crate) fn aliased_rtvs(&self) -> &std::sync::OnceLock<Option<crate::barriers::PrebakedRtvs>> {
        &self.aliased_rtvs
    }

    /// A texture of the layer's own that rests in legacy state `rest`
    /// ([`HostTexture::rest`]).
    fn own(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        let mut own = HostTexture::new(texture, crate::barriers::LAYOUT_COMMON);
        own.rest = Some(rest);
        own
    }

    /// The host copy of a resource object at a loaded handle
    /// (`crate::mips`): the handle's own texture, which rests in `rest`
    /// ([`HostTexture::rest`]). Its bytes on the card are counted with the
    /// handle's texture (`crate::texevents`), not here.
    fn at_handle(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        rest: u32,
        hosted: std::sync::Arc<crate::texevents::Hosted>,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let mut own = HostTexture::own(texture, rest);
        HOST_TEXTURES[1].fetch_sub(own.bytes, Relaxed);
        own.bytes = 0;
        own._hosted = Some(hosted);
        own
    }

    /// The state it rests in, if it is a texture of the layer's own
    /// ([`HostTexture::rest`]).
    pub(crate) fn rest(&self) -> Option<u32> {
        self.rest
    }

    /// The layout each of its subresources has after the lists submitted
    /// so far ([`HostTexture::layouts`]), as barrier ranges: the whole
    /// texture, or each subresource by its index.
    pub(crate) fn layouts(&self) -> Vec<([u32; 6], u32)> {
        self.layouts.lock().unwrap_or_else(|e| e.into_inner()).ranges()
    }

    /// The layout of subresource `subresource` after the lists submitted so far.
    pub(crate) fn layout_of(&self, subresource: u32) -> Option<u32> {
        let [mips, slices, planes] = self.shape;
        if subresource >= mips.checked_mul(slices)?.checked_mul(planes)? {
            return None;
        }
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        if layouts.each.is_empty() {
            Some(layouts.all)
        } else {
            layouts.each.get(subresource as usize).copied()
        }
    }

    /// A barrier of the title's in a list now submitted leaves the
    /// subresources `sub` (a barrier's range) in host layout `layout`.
    pub(crate) fn stated(&self, sub: [u32; 6], layout: u32) {
        self.layouts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stated(self.shape, sub, layout);
    }

    /// Its mips, array slices and planes.
    pub(crate) fn shape(&self) -> [u32; 3] {
        self.shape
    }

    /// The formats outside its family it was made castable to
    /// ([`HostTexture::casts`]).
    pub(crate) fn casts(&self) -> &[u32] {
        &self.casts
    }

    /// A view in one of its castable formats was made of it: counted once.
    pub(crate) fn note_cast_view(&self) {
        if !self.cast_viewed.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::formatviews::add(crate::formatviews::N::AliveViewed, 1);
        }
    }

    /// The host texture's resource flags ([`HostTexture::flags`]).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// Whether its contents come from title memory: the host GPU neither
    /// renders to it nor writes it (no target, depth or unordered access
    /// flag), as `crate::texture::title_written` asks the texture.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_written(&self) -> bool {
        const TARGET_DEPTH_UNORDERED: u32 = 0x7;
        self.flags & TARGET_DEPTH_UNORDERED == 0
    }

    /// Whether its contents go up at the title's events ([`HostTexture::fed`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Its contents go up at the title's events from now on; whether they
    /// did before.
    pub(crate) fn feed(&self) -> bool {
        self.fed.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Diagnostics: a list records it in a write state ([`HostTexture::list_wrote`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_list_write(&self) {
        self.list_wrote.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Diagnostics: whether a list recorded it in a write state since the
    /// last ask.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn take_list_write(&self) -> bool {
        self.list_wrote.swap(false, std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        record_tex_census(
            (self.desc_width, self.desc_height, self.desc_depth_or_array, self.desc_format, self.flags, self.shape[0].max(1)),
            self.bytes,
            false,
        );
        if !self.casts.is_empty() {
            use crate::formatviews::{N, sub};
            sub(N::Alive, 1);
            sub(N::AliveBytes, self.bytes);
            if self.cast_viewed.load(Relaxed) {
                sub(N::AliveViewed, 1);
            }
        }
    }
}

/// Static plane count for known DXGI formats (avoids COM `GetDevice` +
/// `CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO)` on every texture creation).
#[inline]
fn dxgi_plane_count(format: i32) -> Option<u32> {
    match format {
        // 2-plane depth-stencil families (R32G8X24, R24G8) and 2-plane YUV formats.
        19..=22 | 44..=47 | 103..=106 | 111 | 189 => Some(2),
        // Standard single-plane DXGI formats.
        0..=132 => Some(1),
        _ => None,
    }
}

/// The mips, array slices (one for a volume) and planes of host texture
/// `texture`, of description `desc`.
fn shape_of(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> [u32; 3] {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO, D3D12_RESOURCE_DIMENSION_TEXTURE3D, ID3D12Device,
    };
    let planes = match dxgi_plane_count(desc.Format.0) {
        Some(p) => p,
        None => {
            let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 1 };
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: plain queries: the texture's device, and a format's planes
            // into a structure of the given size.
            unsafe {
                if texture.GetDevice(&mut device).is_ok()
                    && let Some(device) = &device
                {
                    let asked = device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_INFO,
                        (&raw mut info).cast(),
                        size_of_val(&info) as u32,
                    );
                    if asked.is_err() {
                        info.PlaneCount = 1;
                    }
                }
            }
            u32::from(info.PlaneCount).max(1)
        }
    };
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    [u32::from(desc.MipLevels).max(1), slices.max(1), planes]
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory lines.
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted_ref(this, true)?;
    Some(&host.texture)
}

/// A title texture's host copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted_ref(this, true).map(|(host, _)| host.clone())
}

/// Drops and retires the host copy of an orphaned old alias-pool texture
/// (`03-gimzzy 70206f3`, `LARP_OLD_POOL`) without destroying the title COM
/// object itself. Deferred retirement keeps `Box<Made>` alive through all
/// in-flight frames so lock-free `hosted_ref` borrows stay sound.
pub(crate) fn drop_host_copy(object: usize) -> bool {
    let Some(held) = held_texture(object) else {
        return false;
    };
    let r = resource(held.get());
    let (ptr, twin_ptr) = {
        let _guard = r.host.made_lock.lock().unwrap_or_else(|e| e.into_inner());
        (
            r.host.made.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel),
            r.host.lazy_twin.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel),
        )
    };
    if !twin_ptr.is_null() && twin_ptr != no_twin_ptr() {
        // SAFETY: exclusively owned non-sentinel `Box<Option<Arc<Twin>>>`.
        crate::host::retire(unsafe { Box::from_raw(twin_ptr) });
    }
    if ptr.is_null() {
        return false;
    }
    // SAFETY: we exclusively took ownership of the `Box<Made>` pointer from `r.host.made`.
    let made = unsafe { Box::from_raw(ptr) };
    crate::descriptor::forget(object);
    crate::host::retire(made);
    true
}

/// Keeps a title texture referenced until dropped.
pub(crate) struct Held(This);

// SAFETY: `This` is a synchronized refcounted title resource pointer.
unsafe impl Send for Held {}

impl Held {
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// Pins a live title texture at `address` if it is still registered in `TEXTURES`.
pub(crate) fn held_texture(address: usize) -> Option<Held> {
    if address == 0 {
        return None;
    }
    let all = textures();
    let this = address as This;
    // SAFETY: a registered texture cannot finish dropping while `textures()` is locked.
    (all.contains(&address) && unsafe { object::add_ref_alive(this) }).then(|| Held(this))
}

/// A title texture's host copy and twin, borrowed without cloning `Arc`s.
/// Made now if this is its first use; asking counts as a use.
/// Under `LARP_LAZY_DEPTH_UAV_TWIN` (default ON), returns any already-materialized
/// twin without forcing allocation.
#[inline]
pub(crate) fn host_side_ref<'a>(this: This) -> Option<&'a Made> {
    if this.is_null() {
        return None;
    }
    hosted_ref(this, true)
}

/// Like [`host_side_ref`], returning any already-materialized eager OR lazy
/// colour twin without triggering lazy allocation (`W14A-17`).
#[inline]
pub(crate) fn host_side_existing_twin_ref<'a>(
    this: This,
) -> Option<(&'a std::sync::Arc<HostTexture>, Option<&'a std::sync::Arc<Twin>>)> {
    if this.is_null() {
        return None;
    }
    let (host, eager_twin) = hosted_ref(this, true)?;
    Some((host, existing_twin_ref(this, eager_twin)))
}

/// Owned counterpart of [`host_side_existing_twin_ref`].
#[inline]
pub(crate) fn host_side_existing_twin(this: This) -> Option<Made> {
    let (host, twin) = host_side_existing_twin_ref(this)?;
    Some((host.clone(), twin.cloned()))
}

/// Combined texture barrier lookup folding `depth_and_unordered` +
/// `host_side_with_twin_ref` / `host_side_existing_twin_ref` into a single
/// null/dimension/flags check while preserving `W14A-17` lazy twin semantics.
#[inline]
pub(crate) fn texture_barrier_info<'a>(
    this: This,
    need_twin_layout: bool,
) -> Option<(&'a std::sync::Arc<HostTexture>, bool, Option<&'a std::sync::Arc<Twin>>)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let depth_unordered = (r.desc.flags & 6) == 6;
    let p = r.host.made.load(std::sync::atomic::Ordering::Acquire);
    let made = if !p.is_null() {
        // SAFETY: `p` points to a heap-allocated `Box<Made>` kept alive until `Drop` or
        // deferred `host::retire` after all in-flight frames finish.
        unsafe { &*p }
    } else if r.host.refused.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    } else {
        hosted_make(this, r)?
    };
    note_pool_use_for(r, &made.0, this as usize);
    let twin = if depth_unordered && need_twin_layout {
        made.1.as_ref().or_else(|| ensure_twin_ref(this))
    } else {
        existing_twin_ref(this, &made.1)
    };
    Some((&made.0, depth_unordered, twin))
}

/// Like [`host_side_ref`], but lazily materializes a depth-UAV colour twin when
/// `LARP_LAZY_DEPTH_UAV_TWIN` is active (`W14A-17`, `82-cal b1bbfdc`).
#[inline]
pub(crate) fn host_side_with_twin_ref<'a>(
    this: This,
) -> Option<(&'a std::sync::Arc<HostTexture>, Option<&'a std::sync::Arc<Twin>>)> {
    if this.is_null() {
        return None;
    }
    let (host, eager_twin) = hosted_ref(this, true)?;
    let twin = eager_twin.as_ref().or_else(|| ensure_twin_ref(this));
    Some((host, twin))
}

/// Owned counterpart of [`host_side_with_twin_ref`].
#[inline]
pub(crate) fn host_side_with_twin(this: This) -> Option<Made> {
    let (host, twin) = host_side_with_twin_ref(this)?;
    Some((host.clone(), twin.cloned()))
}

/// A title texture's host copy and twin, made now if this is its first use,
/// in one ask ([`hosted`]): what a use passes down to the steps that need
/// either. Asking is a use.
pub(crate) fn host_side(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

/// Whether the host wrote texture `this` by a copy or resolve
/// ([`Hosted::host_written`]). `this` is a live resource.
pub(crate) fn host_wrote(this: This) -> bool {
    !this.is_null() && resource(this).host.host_written.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host writes texture `this` by a copy or resolve: whether it had not
/// before.
pub(crate) fn note_host_written(this: This) -> bool {
    !this.is_null() && !resource(this).host.host_written.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Diagnostics: whether a title texture's host copy is fed by the title's
/// events (`None`: no host copy), asked without counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(this: This) -> Option<bool> {
    if this.is_null() {
        return None;
    }
    let p = resource(this).host.made.load(std::sync::atomic::Ordering::Acquire);
    (!p.is_null()).then(|| unsafe { &*p }.0.fed())
}

/// A title texture's host copy if it is made, without making it.
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted_ref(this, false).map(|(host, _)| host.clone())
}

/// Whether `this` is one of our resources (a pointer the title hands back).
pub(crate) fn is_resource(this: This) -> bool {
    // SAFETY: the caller's pointer is an object of ours or null.
    !this.is_null() && unsafe { (*this).table() } == RESOURCE_FUNCTIONS.0.as_ptr()
}

/// The host's description of the texture the title describes with `desc`:
/// what [`host_texture`] makes it with.
fn host_desc(desc: &ResourceDesc) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // D3D12 forbids mip chains on multisampled textures (`SampleDesc.Count > 1`).
    if d.dimension != BUFFER && d.sample_count > 1 {
        d.mip_levels = 1;
    }
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// Adds `ALLOW_RENDER_TARGET` to a pooled UAV texture when `rule` allows
/// (`#6604` / `V3-4.3`) so both `poolheap::member` (`create_at_address`) and
/// `host_texture` agree on resource flags (`poolheap::same`).
fn clearable_desc_with(mut d: ResourceDesc, rule: impl Fn(u32, u32, u32) -> bool) -> ResourceDesc {
    const TARGET: u32 = 1;
    if rule(d.flags, d.format, d.sample_count) {
        d.flags |= TARGET;
    }
    d
}

fn clearable_desc(d: ResourceDesc) -> ResourceDesc {
    let flagged = clearable_desc_with(d, crate::barriers::clearable);
    by_size_3d_volume(d, flagged, resource_allocation_bytes)
}

/// Drops an added `ALLOW_RENDER_TARGET` flag on a pooled UAV 3D volume when the
/// device allocates more than `12.5%` (`1/8`) extra memory for it (`W23C-4(a)`,
/// ref `02-larpcity d110b5ac3 #1448`, `GPL-3.0-or-later`).
///
/// Only ever drops a flag added by [`clearable_desc_with`]: volumes drawn to by
/// the title already carry `ALLOW_RENDER_TARGET` and remain untouched.
fn by_size_3d_volume(
    d: ResourceDesc,
    flagged: ResourceDesc,
    allocation: impl Fn(&ResourceDesc) -> Option<u64>,
) -> ResourceDesc {
    if d.dimension != TEXTURE_3D || flagged.flags == d.flags {
        return flagged;
    }
    match (allocation(&d), allocation(&flagged)) {
        (Some(plain), Some(target)) if target > plain.saturating_add(plain / 8) => d,
        _ => flagged,
    }
}

/// Queries `ID3D12Device::GetResourceAllocationInfo` for `d`, returning `None`
/// on missing host or invalid `u64::MAX` size.
fn resource_allocation_bytes(d: &ResourceDesc) -> Option<u64> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;
    let host = crate::host::host()?;
    if let Some(bytes) = crate::texheap::cached_alloc_bytes(
        host,
        // SAFETY: `ResourceDesc` matches `D3D12_RESOURCE_DESC` layout (checked by tests).
        unsafe { &*std::ptr::from_ref(d).cast::<D3D12_RESOURCE_DESC>() },
    ) {
        return (bytes != u64::MAX).then_some(bytes);
    }
    // SAFETY: `ResourceDesc` matches `D3D12_RESOURCE_DESC` layout.
    let plain = unsafe { std::ptr::from_ref(d).cast::<D3D12_RESOURCE_DESC>().read() };
    // SAFETY: plain query on a live D3D12 device.
    let info = unsafe { host.device.GetResourceAllocationInfo(0, &[plain]) };
    (info.SizeInBytes != u64::MAX).then_some(info.SizeInBytes)
}

/// Optimized clear value (format + 4 payload words) for a texture placed in the
/// alias pool with host flags as in `d`: preserves a title-supplied value;
/// otherwise supplies zero in `d.format` for every eligible single-sample
/// non-typeless render target (title-flagged or S3-promoted) so D3D12 fast-clears
/// match without warning 820 (`02-larpcity a89c9146`, Dr.Jumbled, GPL-3.0-or-later).
fn pool_clear_value(title: Option<[u32; 5]>, d: &ResourceDesc) -> Option<[u32; 5]> {
    const TARGET: u32 = 1;
    title.or_else(|| {
        (d.flags & TARGET != 0 && d.sample_count == 1 && !crate::barriers::typeless_format(d.format))
            .then_some([d.format, 0, 0, 0, 0])
    })
}

struct HostTextureMade {
    texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    casts: Box<[u32]>,
    aliased: bool,
    pooled: bool,
    committed: bool,
    already_placedrt_cleared: bool,
    pool_token: Option<crate::poolheap::PlacementToken>,
}

/// Whether a newly created placed/aliased/pooled RT or DS texture needs a
/// one-time birth `DiscardResource` on `PreBatch` (`id=1422`): true for ALL
/// placed/aliased/pooled textures (`poolheap`, `poolheap::shared_depth`,
/// `texheap`) with `ALLOW_RENDER_TARGET` (1) or `ALLOW_DEPTH_STENCIL` (2)
/// unless `placedrt::make` already enqueued a discard+clear.
#[inline]
const fn placed_rtds_needs_birth_init(
    aliased: bool,
    pooled: bool,
    flags: u32,
    already_placedrt_cleared: bool,
) -> bool {
    const RT_DS_MASK: u32 = 1 | 2;
    !already_placedrt_cleared && (aliased || pooled) && (flags & RT_DS_MASK) != 0
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. With the formats outside its
/// family it is castable to (`crate::formatviews::casts_for`; `title`: the
/// title's own castable list, none for a texture that is never castable: one
/// made for views placed in memory). A title texture's is made through
/// `ID3D12Device10` in host layout `state` (the title's barriers name it,
/// `crate::barriers`), with that list where the host casts, and without it
/// (and none) where it does not or refuses it; one made for views placed in
/// memory is the layer's own, placed in a heap in legacy state `state`.
/// `at`: the address of a title's object at an address (0: none): one in
/// the alias pool is placed in the pool's heap where its host copies share
/// memory (`crate::poolheap`), else and otherwise committed.
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    at: usize,
    placement: Option<u64>,
) -> Option<HostTextureMade> {
    // (The description it is made with: [`host_desc`].)
    use windows::Win32::Graphics::Direct3D12::*;
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = host_desc(desc);
    // Opt-in `LARP_UI_HALF=1` (`57-larp-more-better`, `W9C+-4`): halve 4K UI RTs
    // and 4K `D32_S8X24` UI DSVs (matched in `poolheap::member`) to 1080p.
    let half = title.is_some()
        && crate::ui_half::wanted_now(
            d.width,
            d.height,
            d.format,
            d.flags,
            d.mip_levels,
            at,
            crate::hud_layout::active(),
        );
    if half {
        (d.width, d.height) = crate::ui_half::HALF;
    }
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // For `crate::host::note_texture`: a title's texture object, or one made
    // for a texture the title placed in memory itself.
    let what = if title.is_some() { "texture" } else { "placed texture" };
    let name = |t: &ID3D12Resource, castable: bool| {
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}{}",
                d.width,
                d.height,
                d.format,
                d.flags,
                if castable { " castable" } else { "" }
            )
        });
    };
    // A texture the title placed ([`placed_host_texture`]): a piece of a
    // heap that stays (`crate::texheap`), not a committed texture of its
    // own, which the title's streaming would make by the thousand a second.
    let Some(title) = title else {
        let _zone = larp_tracy::zone!("host texture: placed in a heap");
        let state = D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32);
        let (texture, _bytes) = crate::texheap::texture(host, (&raw const d).cast(), state)?;
        let birth_done = if placed_rtds_needs_birth_init(false, true, d.flags, false) {
            crate::placedrt::enqueue_birth_discard_legacy(&texture, d.flags, state)
        } else {
            false
        };
        name(&texture, false);
        crate::host::note_texture(what, &texture);
        return Some(HostTextureMade {
            texture,
            casts: Box::default(),
            aliased: false,
            pooled: true,
            committed: false,
            already_placedrt_cleared: birth_done,
            pool_token: None,
        });
    };
    let device = host.device10()?;
    let mut casts = crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title);
    if !casts.is_empty() && crate::formatviews::casting().is_none() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    let plain = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Alignment: plain.Alignment,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        Format: plain.Format,
        SampleDesc: plain.SampleDesc,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let pooled = std::cell::Cell::new(false);
    let aliased_pool = std::cell::Cell::new(false);
    let placedrt_cleared = std::cell::Cell::new(false);
    let in_alias_pool = at != 0 && crate::regions::pool_range_of(at).is_some();
    // `#6604` / `V3-4.3` / `W9A+-2` S3: promote clearable single-sample UAV alias-pool
    // members (pooled or committed when `s3_fast_clear_enabled()`) with `ALLOW_RENDER_TARGET`
    // so discards use hardware `ClearRenderTargetView` instead of DMA `copy_zeros`.
    let flagged = at != 0 && crate::barriers::s3_fast_clear_enabled() && clearable_desc(d).flags != d.flags;
    let pool_d = if flagged {
        ResourceDesc { flags: d.flags | 1, ..d }
    } else {
        d
    };
    let pool_plain = if flagged {
        D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAGS(plain.Flags.0 | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0),
            ..plain
        }
    } else {
        plain
    };
    let pool_desc1 = D3D12_RESOURCE_DESC1 { Flags: pool_plain.Flags, ..desc1 };
    // Provide an optimized `[0,0,0,0]` clear value for all eligible pooled
    // single-sample non-typeless render targets when the title gave none;
    // D3D12 mandates NULL for non-targets and typeless formats (`02-larpcity a89c9146`).
    let pool_clear = pool_clear_value(clear_value, &pool_d);
    let commit_s3_upgrade = flagged && in_alias_pool;
    let commit_desc1 = if commit_s3_upgrade { pool_desc1 } else { desc1 };
    let commit_clear = if commit_s3_upgrade { pool_clear } else { clear_value };
    let (in_pool, pool_token) = if at != 0 {
        match crate::poolheap::texture_with_token(at, &pool_plain, placement) {
            Some((heap, off, tok)) => (Some((heap, off)), Some(tok)),
            None => (crate::poolheap::shared_depth::texture(at, &plain), None),
        }
    } else {
        (None, None)
    };
    let make = |casts: &[u32]| {
        let formats: Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> =
            casts.iter().map(|&f| windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32)).collect();
        let mut texture: Option<ID3D12Resource> = None;
        if let Some((pool_heap, offset)) = &in_pool {
            let _zone = larp_tracy::zone!("host texture: CreatePlacedResource2");
            // SAFETY: as the committed creation below, in a live heap at
            // an offset of its layout's.
            let made = unsafe {
                device.CreatePlacedResource2(
                    pool_heap,
                    *offset,
                    &pool_desc1,
                    D3D12_BARRIER_LAYOUT(state as i32),
                    pool_clear.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                    (!formats.is_empty()).then_some(formats.as_slice()),
                    &mut texture,
                )
            };
            match (made, texture.take()) {
                (Ok(()), Some(t)) if crate::poolheap::hold(&t, pool_heap) => {
                    pooled.set(true);
                    aliased_pool.set(true);
                    return Ok(Some(t));
                }
                (made, _) => {
                    crate::poolheap::refused();
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = ?made.err(),
                            desc = ?d,
                            offset,
                            "a texture of the alias pool could not be placed in the pool's heap: committed instead (said \
                             once; counted)"
                        );
                    });
                }
            }
        }
        // Keep mutable RT/DS/UAV title targets (`d.flags & 0x7 != 0`) off D3D12MA
        // `place_texture2`: reused non-zeroed sub-allocations are marked `aliased_pool = false`
        // and lack birth discard/clear, leaving stale HDR/GI/reflection data after `When::Reset`.
        // Pure sampled/streaming textures (`(d.flags & 0x7) == 0`) remain placed in D3D12MA;
        // mutable targets fall through to `placedrt` (which explicitly clears to 0) or OS-zeroed
        // `CreateCommittedResource3`.
        let plain_mutable = (plain.Flags
            & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            != D3D12_RESOURCE_FLAG_NONE;
        if in_pool.is_none()
            && (d.flags & 0x7) == 0
            && !plain_mutable
            && let Some(t) = crate::texheap::place_texture2(
                host,
                device,
                &plain,
                &desc1,
                D3D12_BARRIER_LAYOUT(state as i32),
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                (!formats.is_empty()).then_some(formats.as_slice()),
            )
        {
            pooled.set(true);
            return Ok(Some(t));
        }
        if crate::placedrt::enabled()
            && crate::placedrt::eligible(&plain)
            && let Some(p) = crate::placedrt::make(
                host,
                device,
                &plain,
                &desc1,
                state,
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                casts,
            )
        {
            if let Some(pri) = crate::residency::for_texture_flags(d.flags) {
                crate::residency::set_heap(&host.device, &p.heap, pri);
            }
            crate::hostmem::heap(crate::hostmem::Pool::Textures, &p.heap);
            pooled.set(true);
            placedrt_cleared.set(true);
            return Ok(Some(p.texture));
        }
        let _zone = larp_tracy::zone!("host texture: CreateCommittedResource3");
        let t0 = crate::hitch::enabled().then(std::time::Instant::now);
        // W10C-1 (`LARP_ASYNC_RESIDENT`, default ON on native Windows): create
        // committed read-only default-heap textures (`(flags & 0x7) == 0`) with
        // `CREATE_NOT_RESIDENT` + `EnqueueMakeResident`, failing closed to
        // synchronous resident creation if unsupported or refused.
        let async_flag = if (d.flags & 0x7) == 0
            && crate::residency::async_texture_eligible(heap.Type, commit_desc1.Flags.0 as u32)
        {
            crate::residency::async_texture_heap_flag(&host.device)
        } else {
            D3D12_HEAP_FLAG_NONE
        };
        let est_bytes = crate::texheap::cached_alloc_bytes(host, &plain).unwrap_or(0);
        let admission_res = crate::cardmem::admission::begin_unconditional(crate::hostmem::Place::Card, est_bytes);
        // SAFETY: a description of the host's layout, a clear value of the
        // same (format, then color or depth and stencil), the formats as
        // many as given; the out pointer is ours.
        let mut made: windows::core::Result<Option<ID3D12Resource>> =
            crate::cardmem::commit::retry_d3d12_oom(
                "resource::CreateCommittedResource3",
                est_bytes,
                || {
                    let mut out: Option<ID3D12Resource> = None;
                    unsafe {
                        device.CreateCommittedResource3(
                            &heap,
                            async_flag,
                            &commit_desc1,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            commit_clear.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                            None::<&ID3D12ProtectedResourceSession>,
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut out,
                        )
                    }
                    .map(|()| out)
                },
            );
        if async_flag != D3D12_HEAP_FLAG_NONE {
            let queued = made
                .as_ref()
                .ok()
                .and_then(Option::as_ref)
                .is_some_and(|t| crate::residency::enqueue_texture(&host.device, t));
            if !queued {
                // SAFETY: synchronous resident fallback when async residency is refused.
                made = crate::cardmem::commit::retry_d3d12_oom(
                    "resource::CreateCommittedResource3(sync)",
                    est_bytes,
                    || {
                        let mut out: Option<ID3D12Resource> = None;
                        unsafe {
                            device.CreateCommittedResource3(
                                &heap,
                                D3D12_HEAP_FLAG_NONE,
                                &commit_desc1,
                                D3D12_BARRIER_LAYOUT(state as i32),
                                commit_clear.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                                None::<&ID3D12ProtectedResourceSession>,
                                (!formats.is_empty()).then_some(formats.as_slice()),
                                &mut out,
                            )
                        }
                        .map(|()| out)
                    },
                );
            }
        }
        if matches!(made, Ok(Some(_)))
            && let Some(r) = admission_res
        {
            r.commit();
        }
        if let Some(t0) = t0 {
            let us = t0.elapsed().as_micros() as u64;
            crate::hitch::record_extra(crate::hitch::Extra::CreateTex, us, d.width);
            if us >= 5_000 && crate::hitch::world_frames_drawn() >= 10 {
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    ms = format_args!("{:.1}", us as f64 / 1000.0),
                    w = d.width,
                    h = d.height,
                    fmt = d.format,
                    flags = format_args!("{:#x}", d.flags),
                    frame = crate::frame::current(),
                    "slow_tex what=committed_tex"
                );
            }
        }
        made
    };
    let mut made = make(&casts);
    if !casts.is_empty() && !matches!(made, Ok(Some(_))) {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "format views: the host refused a castable texture; made without the list, its views in another \
                 format copied into (said once; counted)"
            );
        });
        casts.clear();
        made = make(&casts);
    }
    match made {
        Ok(Some(t)) => {
            // Tag non-shared alias-pool textures (both committed and `placedrt::make`,
            // where `aliased_pool` is `false` even though `pooled` may be `true`) with
            // their object's registration placement so stale descriptor slots sweep them
            // on resolution/upscaler switches (`02-larpcity #1340`).
            if let Some(placement) = placement.filter(|_| !aliased_pool.get()) {
                let bytes = crate::texheap::cached_alloc_bytes(host, &plain).unwrap_or_else(|| {
                    // SAFETY: plain query on a live device.
                    let size = unsafe { host.device.GetResourceAllocationInfo(0, &[plain]) }.SizeInBytes;
                    if size == u64::MAX { 0 } else { size }
                });
                crate::poolheap::on_its_own(&t, placement, bytes);
            }
            // (One placed in the alias pool's heap is counted with the heap.)
            if !pooled.get() {
                if let Some(p) = crate::residency::for_texture_flags(d.flags) {
                    crate::residency::set_resource(&host.device, &t, p);
                }
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &t);
            }
            name(&t, !casts.is_empty());
            crate::host::note_texture(what, &t);
            if half {
                crate::ui_half::halved(&t);
            }
            let token = pool_token.filter(|_| aliased_pool.get());
            Some(HostTextureMade {
                texture: t,
                casts: casts.into_boxed_slice(),
                aliased: aliased_pool.get(),
                pooled: pooled.get(),
                committed: !pooled.get(),
                already_placedrt_cleared: placedrt_cleared.get(),
                pool_token: token,
            })
        }
        made => {
            tracing::warn!(error = ?made.err(), desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// A texture's console memory and description; `None` for buffers and for
/// an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER && !matches!(r.backing, Backing::Handle(_))).then(|| (r.data().cast_const(), r.desc))
}

/// The width the title gave texture `this`; `None` for buffers and for
/// what is not a resource of ours (`GimzzyLarp` Nerr 5.1/5.2).
pub(crate) fn texture_width(this: This) -> Option<u64> {
    if !is_resource(this) {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then_some(r.desc.width)
}

/// Whether the host texture was halved by `LARP_UI_HALF=1` (`crate::ui_half::is_halved`).
#[allow(dead_code)]
pub(crate) fn is_ui_halved(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> bool {
    crate::ui_half::is_halved(texture)
}

/// Whether a render-pass attachment mix `[plain, halved]` rescales viewports/scissors (`crate::ui_half::rescales`).
#[allow(dead_code)]
pub(crate) fn ui_half_rescales(counts: [usize; 2]) -> bool {
    crate::ui_half::rescales(counts)
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
            // Not memory: what the object's GPU address answers.
            Backing::Handle(handle) => handle as *mut u8,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    hand_out_resource_placed(desc, heap, heap_flags, backing, state, clear, casts, false, iid, out, |_| {})
}

#[allow(clippy::too_many_arguments)]
fn hand_out_resource_placed(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    casts: &[u32],
    placed: bool,
    iid: *const Iid,
    out: *mut This,
    unlisted: impl FnOnce(This),
) -> HRESULT {
    let resource = new_resource(desc, heap, heap_flags, backing, state, clear, casts);
    if placed {
        resource.host.placed.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // Register pool membership before publishing `resource` into `TEXTURES` /
    // `TARGETS_AT` so another thread never creates its host copy without a placement.
    if !out.is_null() {
        unlisted(std::ptr::from_ref::<Resource>(&resource) as This);
    }
    let mut makeahead_target: Option<(This, u32, usize)> = None;
    // The host copy waits for the texture's first use ([`Hosted`]).
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        let data_addr = resource.data() as usize;
        makeahead_target = Some((at as This, desc.flags, data_addr));
        let anchor = !placed && drop_evict();
        {
            let mut all = textures();
            all.0.objects.insert(at);
            if anchor {
                *all.0.anchors.entry(data_addr as u64).or_default() += 1;
            }
        }
        if !fills(&desc) {
            let addr = data_addr as u64;
            {
                let mut targets = targets_at().write().unwrap_or_else(|e| e.into_inner());
                TARGETS_NEAR.enters(addr);
                targets.entry(addr).or_default().push(at);
            }
            object_changed(addr);
        }
    }
    // A buffer at a piece's address (`crate::pieces`) is no title buffer:
    // binds there are the piece's buffer's.
    if desc.dimension == BUFFER && !crate::pieces::holds(resource.data() as u64, desc.width) {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    let hr = object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out);
    if hr == S_OK {
        if let Some((this, flags, addr)) = makeahead_target {
            crate::makeahead::created(this, flags, addr);
        }
    }
    hr
}

/// A resource of the layer's, not yet in any table and not handed out.
fn new_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
) -> Box<Resource> {
    static NEXT_IDENTITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        identity: NEXT_IDENTITY.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        desc,
        heap,
        heap_flags,
        backing,
        host: Hosted {
            made: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            lazy_twin: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            twin_at: std::sync::atomic::AtomicUsize::new(0),
            made_lock: std::sync::Mutex::new(()),
            layout,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            refused: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            evented: std::sync::atomic::AtomicBool::new(false),
            host_written: std::sync::atomic::AtomicBool::new(false),
            locked: std::sync::atomic::AtomicBool::new(false),
            casts: casts.into(),
        },
    })
}

impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: whoever looks at the ones in
        // it does so under its lock.
        if self.desc.dimension != BUFFER {
            let empty_anchor = {
                let mut all = textures();
                if all.0.objects.remove(&(std::ptr::from_ref::<Resource>(self) as usize))
                    && !self.host.placed.load(std::sync::atomic::Ordering::Relaxed)
                    && let std::collections::btree_map::Entry::Occupied(mut n) =
                        all.0.anchors.entry(self.data() as u64)
                {
                    *n.get_mut() -= 1;
                    (*n.get() == 0).then(|| n.remove_entry().0)
                } else {
                    None
                }
            };
            // Always lock `PLACED_TEXTURES` BEFORE `TEXTURES` (matching `texture_at`)
            // to prevent AB-BA deadlocks, and re-check `anchors` under both locks.
            if let Some(addr) = empty_anchor {
                let detached = {
                    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
                    let all = textures();
                    if !all.0.anchors.contains_key(&addr) {
                        take_placed_in_range_with(&mut map, addr, 1, Some(&PLACED_READY))
                    } else {
                        (Vec::new(), Vec::new())
                    }
                };
                if !detached.1.is_empty() {
                    enqueue_placed_evicted(detached.0, detached.1);
                }
            }
            crate::texevents::object_released(std::ptr::from_ref::<Resource>(self).cast());
            if !fills(&self.desc) {
                let at = self.data() as u64;
                let this = std::ptr::from_ref::<Resource>(self) as usize;
                let was_current = {
                    let mut targets = targets_at().write().unwrap_or_else(|e| e.into_inner());
                    if let Some(writers) = targets.get_mut(&at) {
                        let current = writers.last() == Some(&this);
                        let before = writers.len();
                        writers.retain(|&o| o != this);
                        let removed = before - writers.len();
                        if writers.is_empty() {
                            targets.remove(&at);
                        }
                        for _ in 0..removed {
                            TARGETS_NEAR.leaves(at);
                        }
                        current
                    } else {
                        false
                    }
                };
                if was_current {
                    object_changed(at);
                }
            }
            // One the title created at an address ([`ADDRESSED`]; those
            // `texture_at` makes are marked placed).
            if let Backing::Address(at) = self.backing
                && self.desc.dimension != BUFFER
                && !self.host.placed.load(std::sync::atomic::Ordering::Relaxed)
            {
                let mut addressed = addressed_map().write().unwrap_or_else(|e| e.into_inner());
                if let Some(objects) = addressed.get_mut(&(at as u64)) {
                    let this = std::ptr::from_ref::<Resource>(self) as usize;
                    objects.retain(|&o| o != this);
                    if objects.is_empty() {
                        addressed.remove(&(at as u64));
                        object_changed(at as u64);
                    }
                }
            }
        }
        // Retire staged views before taking the host copy: kept views hold a
        // host resource clone that must drop first.
        crate::hairtables::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        // A submission that already took the first copy owns its source.
        // A later submission must not start another copy as the host retires.
        crate::copyback::buffers::forget(std::ptr::from_ref::<Resource>(self) as usize);
        let ptr = *self.host.made.get_mut();
        let twin_ptr = *self.host.lazy_twin.get_mut();
        // SAFETY: `Drop` has exclusive access to `self`, so owning and freeing `Box<Made>` is sound.
        let made = (!ptr.is_null()).then(|| unsafe { *Box::from_raw(ptr) });
        let lazy_twin = (!twin_ptr.is_null() && twin_ptr != no_twin_ptr())
            .then(|| unsafe { *Box::from_raw(twin_ptr) })
            .flatten();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault). (A staged
            // view of the texture not yet let go holds it too,
            // `crate::descriptor::stage`'s `Kept::texture`.)
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::debug!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset, or a staged view not yet let go, \
                     holds its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin); release-only COM drops go via larp-reaper.
        if let Some((host, twin)) = made {
            crate::host::retire_release(0, host);
            if let Some(twin) = twin {
                crate::host::retire_release(0, twin);
            }
        }
        if let Some(twin) = lazy_twin {
            crate::host::retire_release(0, twin);
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
        // Notify alias pool strictly AFTER `shadow::unregister` so concurrent slot looks
        // never see a stale shadow registration and prematurely evict the heap (`02-larpcity #565`).
        if let Backing::Address(at) = self.backing {
            let obj = std::ptr::from_ref::<Resource>(self) as usize;
            crate::poolheap::gone(obj, at as usize);
            crate::poolheap::shared_depth::gone(obj, at as usize);
        }
        // The title's last Release of an object at a loaded handle: the
        // object names the handle no longer (its host copy, the handle's
        // texture, was retired above with the lists that hold it).
        if let Backing::Handle(handle) = self.backing {
            crate::mips::object_gone(handle);
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    committed(heap, heap_flags, desc, crate::barriers::state_layout(state), clear, &[], iid, out)
}

/// [`create_committed`] with the title's castable formats (`casts`), a
/// texture in `layout` (a `D3D12_BARRIER_LAYOUT`).
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn committed(
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::trace!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let made = hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        layout,
        clear,
        casts,
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Committed);
    }
    made
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked. The
/// castable formats are kept for the host copy (`crate::formatviews`;
/// the title's calls read pass none: counted, the first said).
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    _protected: This,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let casts: &[u32] = if castable_count == 0 || castable.is_null() {
        &[]
    } else {
        // SAFETY: the title passes `castable_count` formats.
        unsafe { std::slice::from_raw_parts(castable, castable_count as usize) }
    };
    if !casts.is_empty() {
        crate::formatviews::add(crate::formatviews::N::TitleLists, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            // SAFETY: the title passes a description (null is tolerated).
            let desc = unsafe { desc.as_ref() }.copied();
            tracing::debug!(?desc, ?casts, "format views: the title made a committed resource with a castable list (said once; counted)");
        });
    }
    committed(heap, heap_flags, desc, layout, clear, casts, iid, out)
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    this: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_at_address_inner(this, address, desc, layout, clear, false, iid, out)
}

#[allow(clippy::too_many_arguments)]
fn create_at_address_inner(
    this: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    placed: bool,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    if crate::mips::is_handle(address) {
        return at_handle(address, desc, layout, clear, iid, out);
    }
    // A texture object of the title's in the streaming arena: in a
    // resource's chunk, where a loaded texture's object is at its handle,
    // it is counted (`crate::mips::arena_texture`).
    if !this.is_null() && desc.dimension != BUFFER && crate::pager::in_arena(address as usize, 1) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        crate::mips::arena_texture(address, false, &words);
    }
    tracing::trace!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    // Register in the alias pool before `hand_out_resource_placed` lists the
    // object in `TEXTURES` / `TARGETS_AT`, so concurrent host-copy creation always
    // sees its registration placement (`02-larpcity #1340`).
    let join_pool = |object: This| {
        if this.is_null() {
            return;
        }
        let object = object as usize;
        if desc.dimension == BUFFER {
            let size = desc.width.next_multiple_of(1 << 16);
            crate::poolheap::member(
                object,
                address as usize,
                (address + desc.width) as usize,
                crate::poolheap::buffer_desc(size),
                Box::default(),
                None,
            );
        } else if let Some(title) = footprint(&desc) {
            // Match `host_texture`'s `#6604` / `V3-4.3` promoted RT flag and `ui_half`
            // 4K `D32_S8X24` UI DSV halving so the pool layout and placed resource agree
            // (`poolheap::same`).
            let mut d = clearable_desc(host_desc(&desc));
            if crate::ui_half::wanted_now(
                d.width,
                d.height,
                d.format,
                d.flags,
                d.mip_levels,
                address as usize,
                crate::hud_layout::active(),
            ) {
                (d.width, d.height) = crate::ui_half::HALF;
            }
            // SAFETY: the description has the host layout (as in
            // `host_texture`).
            let plain = unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() };
            // (The title gives an object at an address no castable list.)
            let casts = if crate::formatviews::casting().is_some() {
                crate::formatviews::casts_for(d.format, d.flags, d.sample_count, &[])
            } else {
                Vec::new()
            };
            let casts_box = casts.into_boxed_slice();
            let twin_desc = one_plane_twin_desc(&desc);
            if twin_desc.is_some() || is_one_plane_depth_desc(&desc) {
                crate::poolheap::shared_depth::member(object, address as usize, plain, casts_box.clone(), twin_desc);
            }
            crate::poolheap::member(
                object,
                address as usize,
                (address + title.size) as usize,
                plain,
                casts_box,
                twin_desc,
            );
        }
    };
    let made = hand_out_resource_placed(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        layout,
        clear,
        &[],
        placed,
        iid,
        out,
        join_pool,
    );
    // The title's own texture objects at addresses (not those `texture_at`
    // makes, which pass no device): placed views of their memory are
    // theirs ([`object_at`]).
    if made == S_OK && !this.is_null() && desc.dimension != BUFFER {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        addressed_map().write().unwrap_or_else(|e| e.into_inner()).entry(address).or_default().push(object);
        object_changed(address);
        evented_from_creation(object as This, Creation::Address);
    }
    made
}

/// [`create_at_address`] at a handle (`crate::mips`).
///
/// A mip handle: the title's `tex_create_d3d_resource` asks for an object
/// at the texture's memory for a class that is always in place. Such a
/// texture has no resource object, like every other mip texture: the
/// title's paths to one test for it. Success, with none.
///
/// A loaded handle: a resource object whose host copy is the handle's own
/// texture, so the title's lists use it (copies, barriers, the states its
/// uses need) as any object's. It has no memory: nothing reads or uploads
/// one for it ([`texture_memory`] has none; it counts as written by the
/// host, so no sweep takes it), and its GPU address is the
/// handle. The handle's texture is the layer's own
/// ([`HostTexture::rest`]): the title's barriers of the object are not
/// passed to it, and it is in its resting state when any list that names
/// it runs (its upload's drain goes ahead of every list of the submission
/// that first could; `crate::mips` counts a layout that writes).
fn at_handle(handle: u64, desc: ResourceDesc, layout: u32, clear: *const c_void, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let (texture, rest, hosted_tex) = match crate::mips::object_asked(handle, &words, layout) {
        crate::mips::AtHandle::Mip => {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
        crate::mips::AtHandle::Refused => return E_OUTOFMEMORY,
        crate::mips::AtHandle::Loaded(texture, rest, hosted) => (texture, rest, hosted),
    };
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let resource = new_resource(desc, DEFAULT, 0, Backing::Handle(handle), COMMON, clear, &[]);
    let host = std::sync::Arc::new(HostTexture::at_handle(texture, rest, hosted_tex));
    resource
        .host
        .made
        .store(Box::into_raw(Box::new((host, None))), std::sync::atomic::Ordering::Release);
    resource.host.host_written.store(true, std::sync::atomic::Ordering::Relaxed);
    // (Refused, the object is dropped here, and names the handle no more.)
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Texture objects the title created at an address of its own
/// ([`create_at_address`]), by address while they live. A texture leaves
/// the table before it is freed.
static ADDRESSED: std::sync::OnceLock<std::sync::RwLock<crate::host::FastMap<u64, Vec<usize>>>> =
    std::sync::OnceLock::new();

#[inline]
fn addressed_map() -> &'static std::sync::RwLock<crate::host::FastMap<u64, Vec<usize>>> {
    ADDRESSED.get_or_init(|| std::sync::RwLock::new(crate::host::FastMap::default()))
}

/// A title texture whose memory starts at an address ([`textures_at`]).
pub(crate) struct AtAddress {
    /// The resource (an object the title created there, or one
    /// [`texture_at`] made for placed views there); a key only once the
    /// lock that found it is let go.
    pub(crate) resource: This,
    /// Made by [`texture_at`] for placed views (else the title's object).
    pub(crate) placed: bool,
    pub(crate) desc: ResourceDesc,
    /// Its host copy if one is made (asking is not a use).
    pub(crate) host: Option<std::sync::Arc<HostTexture>>,
}

/// The textures the title fills ([`fills`]) whose memory starts at
/// `address`: those it created there itself and those placed views there
/// are shown through ([`texture_at`], one per description). For the video
/// planes' write-back (`crate::texevents`): draws sample a plane through a
/// view the title placed at its address, so through the second kind.
pub(crate) fn textures_at(address: u64) -> Vec<AtAddress> {
    let at = |this: This, placed: bool| {
        let r = resource(this);
        let p = r.host.made.load(std::sync::atomic::Ordering::Acquire);
        let host = (!p.is_null()).then(|| unsafe { &*p }.0.clone());
        AtAddress { resource: this, placed, desc: r.desc, host }
    };
    // Kept for the run ([`PLACED_TEXTURES`]).
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &r)| r)
        .collect();
    let mut found: Vec<AtAddress> = placed.into_iter().map(|r| at(r as This, true)).collect();
    // Under the table's lock: a texture leaves it before it is freed.
    let addressed = addressed_map().read().unwrap_or_else(|e| e.into_inner());
    found.extend(addressed.get(&address).into_iter().flatten().map(|&r| at(r as This, false)));
    drop(addressed);
    found.retain(|t| fills(&t.desc));
    found
}

/// What title texture object has its memory at `address`, if any: one the
/// title created there ([`create_at_address`]), or one the host writes
/// (target, depth, unordered access) wherever its memory is. A placed view
/// of such memory shows that object's contents, whose events are the
/// object's (`crate::texevents`).
pub(crate) fn object_at(address: u64) -> Option<ObjectAt> {
    if !TARGETS_NEAR.none(address)
        && targets_at().read().unwrap_or_else(|e| e.into_inner()).contains_key(&address)
    {
        return Some(ObjectAt::HostWritten);
    }
    addressed_map()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&address)
        .then_some(ObjectAt::Created)
}

/// Diagnostics: what is known of the textures whose memory starts at
/// `address` (and of `viewed`, the resource a slot's view names): the
/// title's objects there, a texture the host writes there, the textures
/// made for placed views there; each with its description, how it came to
/// be, whether its contents come from the title's events and its host copy
/// is fed, whether the host wrote it, and its maps and unmaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(address: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let one = |this: This| {
        let r = resource(this);
        let d = &r.desc;
        // (Not asked through `hosted`: looking is no use.)
        let p = r.host.made.load(std::sync::atomic::Ordering::Acquire);
        let fed = (!p.is_null()).then(|| unsafe { &*p }.0.fed());
        let host = match fed {
            None => "none",
            Some(true) => "fed",
            Some(false) => "not fed",
        };
        format!(
            "{this:?} {}x{}x{} format {} levels {} flags {:#x} ({}; {}), contents {}, host copy {host}, the host wrote \
             it {}, {}",
            d.width,
            d.height,
            d.depth_or_array_size,
            d.format,
            d.mip_levels,
            d.flags,
            creation(this).name(),
            if fills(d) { "the title fills it" } else { "the host writes it" },
            if evented(this) { "from the title's events" } else { "not from the title's events" },
            crate::texture::host_wrote(this as usize),
            crate::texevents::seen(this),
        )
    };
    let mut out = String::new();
    let _ = write!(
        out,
        "{}",
        match object_at(address) {
            Some(ObjectAt::Created) => "the title's object lies there",
            Some(ObjectAt::HostWritten) => "a texture the host writes lies there",
            None => "no texture object lies there",
        }
    );
    // The viewed texture and the title's objects under their tables' locks
    // (a texture leaves them before it is freed); the textures for placed
    // views are kept for the run.
    if let Some(v) = viewed {
        let all = textures();
        if all.contains(&(v as usize)) {
            let _ = write!(out, "; the slot's view names {}", one(v));
        }
    }
    {
        let addressed = addressed_map().read().unwrap_or_else(|e| e.into_inner());
        for &o in addressed.get(&address).into_iter().flatten().filter(|&&o| Some(o as This) != viewed) {
            let _ = write!(out, "; object {}", one(o as This));
        }
    }
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &p)| p)
        .collect();
    for p in placed.into_iter().filter(|&p| Some(p as This) != viewed) {
        let _ = write!(out, "; for placed views {}", one(p as This));
    }
    out
}

/// What [`object_at`] says for `address` may be another answer from now
/// on (with the title's texture events, and with `crate::formatviews`: a
/// view there in another format may be a view of another texture, or of
/// none): a staged view of a placed texture there
/// (`crate::descriptor::stage`) is made again at its next use.
fn object_changed(address: u64) {
    crate::descriptor::stage::placed_texture_changed(address);
}

/// The kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectAt {
    /// One the host writes.
    HostWritten,
    /// One the title created at that address.
    Created,
}

/// `desc` (resource description words, of a texture of `mips` levels)
/// with its levels from `first` on as the whole texture: width and height
/// halved `first` times (at least 1), `first` fewer levels.
pub(crate) fn placed_desc_from(desc: &[u32; 14], first: u32, mips: u32) -> [u32; 14] {
    // SAFETY: 56 bytes in the description's layout.
    let mut d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    d.width = (d.width >> first.min(63)).max(1);
    d.height = (d.height >> first.min(31)).max(1);
    if d.dimension == TEXTURE_3D {
        d.depth_or_array_size =
            (u32::from(d.depth_or_array_size) >> first.min(31)).max(1) as u16;
    }
    d.mip_levels = mips.saturating_sub(first).clamp(1, u32::from(u16::MAX)) as u16;
    let mut out = [0u32; 14];
    // SAFETY: as above, into 56 bytes.
    unsafe { out.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(d) };
    out
}

/// The console layout of plane 0 of a texture with the resource
/// description `desc` (words); `None` for a buffer or a description the
/// layout library does not know.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<texture::Layout> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let t = shared_texture_layout(&d)?;
    Some(t.planes.first()?.layout.clone())
}

/// The description [`placed_host_texture`] makes the host texture of
/// `desc` (words) with; `None` for a buffer's. The host texture's
/// subresources and their footprints follow from it alone.
pub(crate) fn placed_host_desc(desc: &[u32; 14]) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d = host_desc(&d);
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    Some(unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() })
}

/// Returns `true` when a host texture description is eligible for direct
/// hardware `COPY` DMA queue uploads (`CopyTextureRegion` with implicit
/// `COMMON -> COPY_DEST -> COMMON` promotion/decay, zero `DIRECT` barriers).
///
/// D3D12 forbids `COPY` queue texture copies on MSAA (`SampleDesc.Count > 1`),
/// depth/stencil resources/formats, and render-target/UAV textures whose
/// compression metadata or write states cannot silently decay to `COMMON`.
#[inline]
pub(crate) fn copy_queue_eligible(desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    if desc.SampleDesc.Count > 1 {
        return false;
    }
    let disallow = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
    if (desc.Flags.0 & disallow) != 0 {
        return false;
    }
    !matches!(
        desc.Format,
        DXGI_FORMAT_D16_UNORM
            | DXGI_FORMAT_D24_UNORM_S8_UINT
            | DXGI_FORMAT_D32_FLOAT
            | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            | DXGI_FORMAT_R24G8_TYPELESS
            | DXGI_FORMAT_R24_UNORM_X8_TYPELESS
            | DXGI_FORMAT_X24_TYPELESS_G8_UINT
            | DXGI_FORMAT_R32G8X24_TYPELESS
            | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
            | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
    )
}

/// A host texture for a texture the title placed in memory, with the
/// resource description `desc` (words), made in `COMMON` (when eligible for
/// `COPY` DMA uploads) or `COPY_DEST`, together with its cached D3D12
/// allocation size in bytes.
pub(crate) fn placed_host_texture(desc: &[u32; 14]) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    const COPY_DEST: u32 = 0x400;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    let host = crate::host::host()?;
    // SAFETY: 56 bytes in the description's layout.
    let desc = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let d = host_desc(&desc);
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let _zone = larp_tracy::zone!("host texture: placed in a heap");
    // SAFETY: `HostDesc` matches `D3D12_RESOURCE_DESC` layout (checked at compile time).
    let d3d_desc = unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() };
    let state = if copy_queue_eligible(&d3d_desc) {
        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON
    } else {
        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES(
            crate::host::legal_for(d.flags, crate::host::texture_state(COPY_DEST)) as i32,
        )
    };
    let (texture, bytes) = crate::texheap::texture_placed(host, (&raw const d).cast(), state)?;
    if placed_rtds_needs_birth_init(false, true, d.flags, false) {
        crate::placedrt::enqueue_birth_discard_legacy(&texture, d.flags, state);
    }
    crate::host::name(&texture, || format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags));
    crate::host::note_texture("placed texture", &texture);
    Some((texture, bytes))
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address),
/// and so is its host texture once made.
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Lock-free 2-way fast-path table mirroring [`PLACED_TEXTURES`] (`A-04`,
/// `#1687`), invalidated under `PLACED_TEXTURES` lock on every unmap/drop
/// eviction. Each slot embeds `(addr, key, ptr)` guarded by an even/odd `seq`
/// word so readers never dereference a potentially-evicted `This` pointer
/// during probe and writers are strictly serialized (zero stale-put ABA).
static PLACED_READY: PlacedReady<{ 1 << 14 }> = PlacedReady::new();

struct PlacedSlot {
    seq: AtomicU64,
    addr: AtomicU64,
    ptr: AtomicUsize,
    key: [AtomicU32; 14],
}

impl PlacedSlot {
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            addr: AtomicU64::new(0),
            ptr: AtomicUsize::new(0),
            key: [const { AtomicU32::new(0) }; 14],
        }
    }

    fn write(&self, addr: u64, key: &[u32; 14], ptr: usize) {
        let seq = self.seq.load(Relaxed);
        self.seq.store(seq.wrapping_add(1), Relaxed);
        fence(Release);
        self.addr.store(addr, Relaxed);
        self.ptr.store(ptr, Relaxed);
        for (dst, &w) in self.key.iter().zip(key) {
            dst.store(w, Relaxed);
        }
        self.seq.store(seq.wrapping_add(2), Release);
    }

    fn clear(&self) {
        if self.ptr.load(Relaxed) == 0 {
            return;
        }
        self.write(0, &[0; 14], 0);
    }

    fn read_if_match(&self, address: u64, key: &[u32; 14]) -> Option<usize> {
        let seq1 = self.seq.load(Acquire);
        if seq1 & 1 != 0 {
            return None;
        }
        let ptr = self.ptr.load(Relaxed);
        if ptr == 0 {
            return None;
        }
        let mut matched = self.addr.load(Relaxed) == address;
        if matched {
            for (src, &want) in self.key.iter().zip(key) {
                if src.load(Relaxed) != want {
                    matched = false;
                    break;
                }
            }
        }
        fence(Acquire);
        let seq2 = self.seq.load(Relaxed);
        (seq1 == seq2 && matched).then_some(ptr)
    }

    /// Reads slot contents while the caller holds `PLACED_TEXTURES`.
    fn snapshot(&self) -> Option<(u64, [u32; 14], usize)> {
        let ptr = self.ptr.load(Relaxed);
        if ptr == 0 {
            return None;
        }
        let addr = self.addr.load(Relaxed);
        let key = std::array::from_fn(|i| self.key[i].load(Relaxed));
        Some((addr, key, ptr))
    }
}

struct PlacedReady<const N: usize>([[PlacedSlot; 2]; N]);

impl<const N: usize> PlacedReady<N> {
    const fn new() -> Self {
        Self([const { [const { PlacedSlot::empty() }; 2] }; N])
    }

    #[inline]
    fn places(&self, address: u64, key: &[u32; 14]) -> &[PlacedSlot; 2] {
        let hash = key.iter().fold(address >> 8, |h, &w| {
            (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        });
        &self.0[(hash >> 32) as usize % N]
    }

    #[inline]
    fn find(&self, address: u64, key: &[u32; 14]) -> Option<usize> {
        let [newest, before] = self.places(address, key);
        newest
            .read_if_match(address, key)
            .or_else(|| before.read_if_match(address, key))
    }

    /// Inserts or promotes `(address, key) -> ptr` as newest. Caller MUST hold
    /// `PLACED_TEXTURES` so `put` and `remove` are strictly serialized.
    fn put(&self, address: u64, key: &[u32; 14], ptr: usize) {
        if ptr == 0 {
            return;
        }
        let [newest, before] = self.places(address, key);
        if let Some((cur_addr, cur_key, cur_ptr)) = newest.snapshot() {
            if cur_addr == address && cur_key == *key {
                if cur_ptr != ptr {
                    newest.write(address, key, ptr);
                }
                return;
            }
            before.write(cur_addr, &cur_key, cur_ptr);
        }
        newest.write(address, key, ptr);
    }

    /// Invalidates any slot matching `(address, key)` and `ptr`. Caller MUST
    /// hold `PLACED_TEXTURES` so no stale lookup can re-insert an evicted entry.
    fn remove(&self, address: u64, key: &[u32; 14], ptr: usize) {
        for slot in self.places(address, key) {
            if slot.ptr.load(Relaxed) == ptr {
                slot.clear();
            }
        }
    }
}

/// Evicts placed-texture entries from [`PLACED_TEXTURES`] when their backing
/// streaming-arena range is unmapped (`20-tequila` `e0120c4`, default on;
/// `0`/`off` disables).
#[inline(always)]
const fn unmap_evict() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EvictedPlaced {
    ptr: usize,
    since: u64,
    stamp: u64,
}

impl EvictedPlaced {
    fn step(&mut self, frame: u64, started: u64, finished: u64, wait: u64, can_stamp: bool) -> bool {
        if self.stamp == 0 && can_stamp && self.since.saturating_add(wait) <= frame {
            self.stamp = started.saturating_add(1);
        }
        self.stamp != 0 && self.stamp <= finished
    }
}

/// Evicted [`PLACED_TEXTURES`] entries awaiting two-phase deferred release off
/// `pager`'s lock (so raw `This` pointers already handed out by [`texture_at`]
/// remain valid across in-flight frames without UAF or ABA).
static PLACED_EVICTED: std::sync::Mutex<Vec<EvictedPlaced>> = std::sync::Mutex::new(Vec::new());
static PLACED_EVICTED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const PLACED_EVICT_MAX_PER_DRAIN: usize = 256;

#[cfg(test)]
fn take_placed_in_range(
    map: &mut std::collections::BTreeMap<(u64, [u32; 14]), usize>,
    at: u64,
    len: u64,
) -> (Vec<u64>, Vec<usize>) {
    take_placed_in_range_with::<1>(map, at, len, None)
}

fn take_placed_in_range_with<const N: usize>(
    map: &mut std::collections::BTreeMap<(u64, [u32; 14]), usize>,
    at: u64,
    len: u64,
    ready: Option<&PlacedReady<N>>,
) -> (Vec<u64>, Vec<usize>) {
    if len == 0 || map.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let end = at.checked_add(len);
    let keys: Vec<(u64, [u32; 14])> = map
        .range((at, [0u32; 14])..)
        .take_while(|((addr, _), _)| end.is_none_or(|e| *addr < e))
        .map(|(k, _)| *k)
        .collect();
    if keys.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut changed = Vec::with_capacity(keys.len());
    let mut removed = Vec::with_capacity(keys.len());
    for key in keys {
        if let Some(ptr) = map.remove(&key) {
            if let Some(r) = ready {
                r.remove(key.0, &key.1, ptr);
            }
            if changed.last() != Some(&key.0) {
                changed.push(key.0);
            }
            removed.push(ptr);
        }
    }
    (changed, removed)
}

fn enqueue_placed_evicted(changed: Vec<u64>, removed: Vec<usize>) {
    if removed.is_empty() {
        return;
    }
    crate::descriptor::stage::placed_textures_changed(&changed);
    let since = crate::frame::current();
    let mut q = PLACED_EVICTED.lock().unwrap_or_else(|e| e.into_inner());
    q.reserve(removed.len());
    for ptr in removed {
        q.push(EvictedPlaced { ptr, since, stamp: 0 });
    }
    PLACED_EVICTED_COUNT.store(q.len(), std::sync::atomic::Ordering::Release);
}

/// Removes every [`PLACED_TEXTURES`] entry in `[at, at + len)` when GPU memory
/// is unmapped (`crate::texevents::unmapped`, called under `pager`'s lock), so
/// a subsequent warm-pool reuse of the same address cannot hit a stale host
/// texture. Only leaf locks are taken here; `resource_release` is deferred to
/// [`drain_placed_evicted_if_any`] on `slotfree::send`.
pub(crate) fn placed_unmapped(at: u64, len: u64) {
    if len == 0 || !unmap_evict() {
        return;
    }
    let (changed, removed) = {
        let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        take_placed_in_range_with(&mut map, at, len, Some(&PLACED_READY))
    };
    enqueue_placed_evicted(changed, removed);
}

/// Frame-tick reap hook for evicted placed views (`01-vodka 7fa4e93`, `#4053`).
/// Cost is a single acquire load when empty.
#[allow(dead_code)]
#[inline]
pub(crate) fn reap_evicted_held_tick() {
    drain_placed_evicted_if_any();
}

/// Returns `[live_host_bytes, placed_count, placed_bytes, evicted_held_count, evicted_held_bytes]`
/// without creating host copies (`01-vodka 7fa4e93`, `#4053`).
pub(crate) fn texture_memory_summary() -> [u64; 5] {
    let bytes_of = |ptr: usize| -> u64 {
        let p = resource(ptr as This).host.made.load(std::sync::atomic::Ordering::Acquire);
        if p.is_null() {
            return 0;
        }
        // SAFETY: `ptr` is held live by `PLACED_TEXTURES` or `PLACED_EVICTED` under its lock.
        let (copy, twin) = unsafe { &*p };
        copy.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes)
    };
    let mut counts = [HOST_TEXTURES[1].load(std::sync::atomic::Ordering::Relaxed), 0, 0, 0, 0];
    {
        let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        for &ptr in map.values() {
            counts[1] += 1;
            counts[2] += bytes_of(ptr);
        }
    }
    let q = PLACED_EVICTED.lock().unwrap_or_else(|e| e.into_inner());
    counts[3] = q.len() as u64;
    counts[4] = q.iter().map(|e| bytes_of(e.ptr)).sum();
    counts
}

fn drain_placed_evicted_queue(
    q: &mut Vec<EvictedPlaced>,
    frame: u64,
    started: u64,
    finished: u64,
    wait: u64,
    can_stamp: bool,
    max_per_drain: usize,
) -> Vec<usize> {
    let mut ready = Vec::new();
    let mut i = 0;
    while i < q.len() {
        let done = q[i].step(frame, started, finished, wait, can_stamp);
        if done && ready.len() < max_per_drain {
            ready.push(q.swap_remove(i).ptr);
        } else {
            i += 1;
        }
    }
    ready
}

/// Releases evicted [`PLACED_TEXTURES`] entries whose two-phase frame + fence
/// wait has elapsed (called from `crate::slotfree::send` with no `pager` lock).
#[inline]
pub(crate) fn drain_placed_evicted_if_any() {
    if PLACED_EVICTED_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0 {
        drain_placed_evicted_slow();
    }
}

#[cold]
#[inline(never)]
fn drain_placed_evicted_slow() {
    let frame = crate::frame::current();
    let finished = crate::host::finished();
    let can_stamp = crate::slotfree::may_stamp();
    let started = if can_stamp { crate::host::started() } else { 0 };
    let wait = crate::slotfree::wait_frames();
    let ready = {
        let mut q = PLACED_EVICTED.lock().unwrap_or_else(|e| e.into_inner());
        let ready = drain_placed_evicted_queue(
            &mut q,
            frame,
            started,
            finished,
            wait,
            can_stamp,
            PLACED_EVICT_MAX_PER_DRAIN,
        );
        PLACED_EVICTED_COUNT.store(q.len(), std::sync::atomic::Ordering::Release);
        ready
    };
    for ptr in ready {
        resource_release(ptr as This);
    }
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: the filler is whatever the title's stack held, so the set has an
/// entry for every value it ever saw there and none ever leaves it, and
/// only the memory line reads the count.
#[cfg(feature = "diagnostics")]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(feature = "diagnostics")]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`]. Read by the memory line (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// Normalizes a placed resource description for keying: words 1 and 13 are
/// struct padding (after `dimension`, and at the end) where the title leaves
/// uninitialized stack values, so two views of the same texture can differ
/// only there.
#[inline]
pub(crate) fn placed_desc_key(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// The bytes of title memory the mips from `first` on of a texture with the
/// resource description `desc` take where the title placed it. A title that
/// streams textures describes every mip of them and has memory for the ones
/// it streamed in, which a view of it shows: the title puts the
/// next texture right behind a 1024x1024 one of which 128x128 is there.
/// (Taken for as long as its description, such a texture lay over its
/// neighbours: 109,638 views were taken for stale in 8 minutes and showed
/// nothing from then on, and 700 KB were read for the 12 KB there.)
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if first == 0 || d.dimension == BUFFER {
        return placed_bytes(desc);
    }
    let whole = placed_bytes(desc)?;
    let Some(t) = shared_texture_layout(&d).filter(|t| t.planes.len() == 1) else {
        return Some(whole);
    };
    let bytes = t.planes[0].layout.bytes_from(first);
    Some(bytes.next_multiple_of(t.alignment.max(1)).min(whole))
}

/// The first mip a placed texture's view shows. Every view kind with
/// levels has it in the same word (2D, 2D array, 3D, cube, cube array), and
/// the title's rewrite after a mip swap (`desc_rewrite_texture_srv_mip_range`
/// RVA 0x04EC_C510 / `rvadb::gpu::DESC_REWRITE_TEXTURE_SRV_MIP_RANGE_RVA`) writes it into each: a 2D array view also for a texture of
/// one slice (its flag at +69 bit 7).
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D: u32 = 4;
    const TEXTURE_2D_ARRAY: u32 = 5;
    const TEXTURE_3D: u32 = 8;
    const TEXTURE_CUBE: u32 = 9;
    const TEXTURE_CUBE_ARRAY: u32 = 10;
    match *view {
        [_, TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY, _, _, first, ..] => {
            first.min(15)
        }
        _ => 0,
    }
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_desc_key(desc);
    let desc = &key;
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(r) = PLACED_READY.find(address, desc) {
        return Some(r as This);
    }
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&r) = map.get(&(address, *desc)) {
        PLACED_READY.put(address, desc, r);
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address_inner(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        true,
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    PLACED_READY.put(address, desc, out as usize);
    crate::texture::placed_in_host_written(address, desc);
    // Views placed at the memory of the title's own object there show what
    // that object's events put there: so does this texture's host copy.
    if fills(&d) {
        let covered = addressed_map()
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&address)
            .into_iter()
            .flatten()
            .any(|&o| evented(o as This) && footprint(&resource(o as This).desc).is_some_and(|f| within(out, f.size)));
        if covered {
            resource(out).host.evented.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::texevents::object_created(out, Creation::PlacedView);
        }
    }
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    let made = hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        crate::barriers::state_layout(state),
        clear,
        &[],
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Heap);
    }
    made
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, read: *const c_void, out: *mut *mut u8) -> HRESULT {
    // An object at a loaded handle has no memory: the title's use of the
    // pointer faults at the instruction that names the reader (said here
    // first, counted).
    if let Backing::Handle(handle) = resource(this).backing {
        crate::mips::object_mapped(handle);
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(handle as *mut u8) };
        }
        return S_OK;
    }
    if !out.is_null() {
        // A buffer at a piece's address (`crate::pieces`): its system copy.
        let data = resource(this).data();
        let data = if resource(this).desc.dimension == BUFFER && crate::pieces::holds(data as u64, 1) {
            crate::pieces::readable(data as u64, resource(this).desc.width, crate::pieces::Reader::Map) as *mut u8
        } else {
            data
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(data) };
        // A texture's map opens (its Unmap is the event, `crate::texevents`).
        if resource(this).desc.dimension != BUFFER {
            crate::texevents::object_mapped(this);
        }
        // A read lock of a texture the GPU writes: answered with its
        // readback buffer (`crate::copyback::mapped`).
        if resource(this).desc.dimension != BUFFER
            && let Some(buffer) = crate::copyback::mapped(this, read, out)
        {
            // SAFETY: as above.
            unsafe { out.write(buffer) };
        }
    }
    S_OK
}
/// Validates a `D3D12_RANGE { Begin, End }` passed to `ID3D12Resource::Unmap`
/// on a buffer (`W11C-10d` RT instance-ring consumer): rejects empty/zero
/// (`ebx == 0`), inverted (`begin >= end`), or out-of-bounds (`end > width`)
/// ranges, returning `Some((begin, end))` for valid written byte ranges.
#[inline]
fn parse_unmap_written_range(begin: usize, end: usize, width: u64) -> Option<(usize, usize)> {
    let width = usize::try_from(width).ok()?;
    if width == 0 || begin >= end || end > width {
        return None;
    }
    Some((begin, end))
}

/// A texture's `ID3D12Resource::Unmap` after a CPU lock that may have written
/// it is the title's statement that its memory holds new contents
/// (`crate::texevents`); for non-handle buffers with a non-null `D3D12_RANGE`
/// (e.g., `larp-recomp::rt_ring`'s exact `ebx * 64` RT instance-ring range),
/// forwards the validated written byte subrange to `crate::wcheap::note_unmap_written`.
/// Note: this is a CPU write-lock unlock, not a GPU virtual-memory unmap —
/// `PLACED_TEXTURES` eviction runs in [`placed_unmapped`].
extern "system" fn unmap(this: This, _sub: u32, written: *const c_void) {
    let r = resource(this);
    if matches!(r.backing, Backing::Handle(_)) {
        return;
    }
    if r.desc.dimension != BUFFER {
        crate::texevents::object_unmapped(this);
        return;
    }
    if written.is_null() {
        return;
    }
    #[repr(C)]
    struct D3d12WrittenRange {
        begin: usize,
        end: usize,
    }
    // SAFETY: D3D12 `ID3D12Resource::Unmap` passes either NULL or a valid
    // `D3D12_RANGE { SIZE_T Begin; SIZE_T End; }` pointer (16 bytes on x64).
    let range = unsafe { written.cast::<D3d12WrittenRange>().read_unaligned() };
    if let Some((begin, end)) = parse_unmap_written_range(range.begin, range.end, r.desc.width) {
        let addr = r.data() as usize;
        let len = usize::try_from(r.desc.width).unwrap_or(0);
        let _ = crate::wcheap::note_unmap_written(addr, len, begin, end);
    }
}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    // (An object at a loaded handle answers with the handle: no title code
    // left standing asks a loaded texture's object for it, and one not found
    // faults on the value.)
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 && !matches!(r.backing, Backing::Handle(_)) {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
            Backing::Handle(_) => "at a loaded handle".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
mod desc1_tests {
    use super::*;

    fn buf_desc1(width: u64) -> ResourceDesc1 {
        ResourceDesc1 {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
            mip_region: [0; 3],
        }
    }

    #[test]
    fn newer_descriptions_lie_64_bytes_apart() {
        let pair = [buf_desc1(0x1_0000), buf_desc1(0x2_0000)];
        let mut out = AllocationInfo { size: 0, alignment: 0 };
        let mut each = [AllocationInfo1 { offset: 0, alignment: 0, size: 0 }; 2];
        allocation_info2(
            &mut out,
            std::ptr::null_mut(),
            0,
            2,
            pair.as_ptr(),
            each.as_mut_ptr(),
        );
        assert_eq!(out.size, 0x3_0000);
        assert_eq!(out.alignment, KIB_64);
        assert_eq!(each[0], AllocationInfo1 { offset: 0, alignment: KIB_64, size: 0x1_0000 });
        assert_eq!(each[1], AllocationInfo1 { offset: 0x1_0000, alignment: KIB_64, size: 0x2_0000 });

        // Unaligned 4-byte-shifted input + null `each` must not UB or misread element 1.
        let mut unaligned = vec![0u8; 4 + 2 * size_of::<ResourceDesc1>()];
        // SAFETY: `pair` is plain data copied into an unaligned byte buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pair.as_ptr().cast::<u8>(),
                unaligned.as_mut_ptr().add(4),
                2 * size_of::<ResourceDesc1>(),
            );
        }
        let mut out2 = AllocationInfo { size: 0, alignment: 0 };
        allocation_info2(
            &mut out2,
            std::ptr::null_mut(),
            0,
            2,
            unsafe { unaligned.as_ptr().add(4).cast::<ResourceDesc1>() },
            std::ptr::null_mut(),
        );
        assert_eq!(out2.size, 0x3_0000);
        assert_eq!(out2.alignment, KIB_64);

        // Null `descs` must return an empty 64 KiB-aligned footprint cleanly.
        let mut out3 = AllocationInfo { size: 99, alignment: 0 };
        allocation_info2(
            &mut out3,
            std::ptr::null_mut(),
            0,
            4,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        assert_eq!(out3.size, 0);
        assert_eq!(out3.alignment, KIB_64);
    }

    #[test]
    fn copy_queue_eligibility_filters_rt_ds_uav_and_msaa() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        assert!(copy_queue_eligible(&d));
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        assert!(!copy_queue_eligible(&d));
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert!(!copy_queue_eligible(&d));
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        assert!(!copy_queue_eligible(&d));
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        d.SampleDesc.Count = 4;
        assert!(!copy_queue_eligible(&d));
        d.SampleDesc.Count = 1;
        d.Format = DXGI_FORMAT_D32_FLOAT;
        assert!(!copy_queue_eligible(&d));
        d.Format = DXGI_FORMAT_R32G8X24_TYPELESS;
        assert!(!copy_queue_eligible(&d));
        d.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        assert!(copy_queue_eligible(&d));
    }
}

#[cfg(test)]
mod copyable_footprints_tests {
    use super::*;

    fn tex2d_desc(format: u32, width: u64, height: u32, mips: u16, array_size: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    #[test]
    fn placed_desc_from_halves_3d_depth_and_preserves_2d_array() {
        let mut vol = tex2d_desc(28, 64, 32, 5, 16);
        vol.dimension = TEXTURE_3D;
        let mut words = [0u32; 14];
        // SAFETY: ResourceDesc is 56 bytes.
        unsafe { words.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(vol) };
        let shrunk = placed_desc_from(&words, 2, 5);
        // SAFETY: 56 bytes.
        let out = unsafe { shrunk.as_ptr().cast::<ResourceDesc>().read_unaligned() };
        assert_eq!((out.width, out.height, out.depth_or_array_size, out.mip_levels), (16, 8, 4, 3));

        let arr = tex2d_desc(28, 64, 32, 5, 16);
        unsafe { words.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(arr) };
        let shrunk_arr = placed_desc_from(&words, 2, 5);
        let out_arr = unsafe { shrunk_arr.as_ptr().cast::<ResourceDesc>().read_unaligned() };
        assert_eq!(
            (out_arr.width, out_arr.height, out_arr.depth_or_array_size, out_arr.mip_levels),
            (16, 8, 16, 3)
        );
    }

    #[test]
    fn copyable_footprints_handles_depth_stencil_planes_and_relative_base() {
        let desc = tex2d_desc(20, 16, 8, 1, 2);
        let mut layouts = [NO_FOOTPRINT; 4];
        let mut rows = [0u32; 4];
        let mut row_sizes = [0u64; 4];
        let mut total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &desc,
            0,
            4,
            128,
            layouts.as_mut_ptr(),
            rows.as_mut_ptr(),
            row_sizes.as_mut_ptr(),
            &mut total,
        );
        assert_eq!(layouts[0].format, 39);
        assert_eq!(layouts[0].row_pitch, 512);
        assert_eq!(layouts[0].offset, 128);
        assert_eq!(row_sizes[0], 64);
        assert_eq!(rows[0], 8);
        assert_eq!(layouts[1].offset, 4224);
        assert_eq!(layouts[2].format, 60);
        assert_eq!(layouts[2].row_pitch, 512);
        assert_eq!(layouts[2].offset, 8320);
        assert_eq!(row_sizes[2], 16);
        assert_eq!(rows[2], 8);
        assert_eq!(layouts[3].offset, 12416);
        assert_eq!(total, 15888);
        assert!(subresource(&desc, 4).is_none());

        let small = tex2d_desc(28, 1, 1, 1, 2);
        let mut small_layouts = [NO_FOOTPRINT; 2];
        let mut small_rows = [0u32; 2];
        let mut small_row_sizes = [0u64; 2];
        let mut small_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &small,
            0,
            2,
            64,
            small_layouts.as_mut_ptr(),
            small_rows.as_mut_ptr(),
            small_row_sizes.as_mut_ptr(),
            &mut small_total,
        );
        assert_eq!(small_layouts[0].offset, 64);
        assert_eq!(small_layouts[1].offset, 576);
        assert_eq!(small_total, 516);
    }

    #[test]
    fn texel_block_handles_packed_2x1_formats() {
        for fmt in [68u32, 69] {
            let desc = tex2d_desc(fmt, 6, 3, 1, 1);
            let (fp, rows, row_size) = subresource(&desc, 0).expect("packed 2x1 even width");
            assert_eq!((fp.width, fp.height, rows, row_size), (6, 3, 3, 12));
            assert_eq!(fp.row_pitch, 256);

            let odd = tex2d_desc(fmt, 5, 3, 1, 1);
            let (fp, rows, row_size) = subresource(&odd, 0).expect("packed 2x1 odd width");
            assert_eq!((fp.width, fp.height, rows, row_size), (6, 3, 3, 12));
            assert_eq!(fp.row_pitch, 256);

            let odd_fp = PlacedFootprint {
                offset: 0,
                format: fmt,
                width: 5,
                height: 3,
                depth: 1,
                row_pitch: 256,
            };
            assert_eq!(odd_fp.bytes(), Some(256 * 2 + 12));
            let (host, size, layout) = odd_fp.host_rows(None).expect("host_rows");
            assert_eq!(host.row_pitch, 256);
            assert_eq!((size, layout.row, layout.rows, layout.title_pitch), (256 * 3, 12, 3, 256));
        }
    }

    #[test]
    fn host_rows_at_supports_nonzero_corners_and_bounds_checks() {
        let dst = PlacedFootprint {
            offset: 0,
            format: 28, // R8G8B8A8_UNORM (4 B, 1x1)
            width: 16,
            height: 8,
            depth: 2,
            row_pitch: 256,
        };
        let (host, size, dst_off, layout) = dst
            .host_rows_at([4, 2, 1], Some((28, [6, 3, 1])))
            .expect("valid nonzero corner");
        assert_eq!((host.width, host.height, host.depth, host.row_pitch), (6, 3, 1, 256));
        assert_eq!(size, 256 * 3);
        assert_eq!(dst_off, (256 * 8) + (256 * 2) + (4 * 4));
        assert_eq!((layout.row, layout.rows, layout.depth), (24, 3, 1));
        assert_eq!(layout.title_bytes, 256 * 2 + 24);

        // Out-of-bounds corner + extent rejected.
        assert!(dst.host_rows_at([12, 0, 0], Some((28, [6, 1, 1]))).is_none());
        assert!(dst.host_rows_at([0, 6, 0], Some((28, [1, 3, 1]))).is_none());
        assert!(dst.host_rows_at([0, 0, 2], Some((28, [1, 1, 1]))).is_none());
        assert!(dst.host_rows_at([u32::MAX, 0, 0], Some((28, [2, 1, 1]))).is_none());

        // Block-compressed corner alignment (BC1 = 71, 4x4 blocks).
        let bc = PlacedFootprint {
            offset: 0,
            format: 71,
            width: 16,
            height: 16,
            depth: 1,
            row_pitch: 256,
        };
        assert!(bc.host_rows_at([2, 0, 0], Some((71, [4, 4, 1]))).is_none());
        assert!(bc.host_rows_at([0, 2, 0], Some((71, [4, 4, 1]))).is_none());
        let (_, _, bc_off, bc_layout) = bc
            .host_rows_at([4, 4, 0], Some((71, [8, 4, 1])))
            .expect("aligned bc corner");
        assert_eq!(bc_off, 256 + 8);
        assert_eq!((bc_layout.row, bc_layout.rows), (16, 1));
    }

    #[test]
    fn copyable_footprints_rejects_overflow_near_u64_max() {
        let small = tex2d_desc(28, 1, 1, 1, 3);
        let mut layouts = [NO_FOOTPRINT; 3];
        let mut rows = [0u32; 3];
        let mut row_sizes = [0u64; 3];
        let mut total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &small,
            0,
            3,
            u64::MAX - 255,
            layouts.as_mut_ptr(),
            rows.as_mut_ptr(),
            row_sizes.as_mut_ptr(),
            &mut total,
        );
        assert_eq!(total, u64::MAX);
        assert_eq!(layouts[0].offset, u64::MAX - 255);
        assert_eq!(rows[0], 1);
        assert_eq!(row_sizes[0], 4);
        for i in 1..3 {
            assert_eq!(layouts[i], NO_FOOTPRINT);
            assert_eq!(rows[i], u32::MAX);
            assert_eq!(row_sizes[i], u64::MAX);
        }

        let one = tex2d_desc(28, 1, 1, 1, 1);
        let mut one_layout = [NO_FOOTPRINT; 1];
        let mut one_rows = [0u32; 1];
        let mut one_row_sizes = [0u64; 1];
        let mut one_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &one,
            0,
            1,
            u64::MAX,
            one_layout.as_mut_ptr(),
            one_rows.as_mut_ptr(),
            one_row_sizes.as_mut_ptr(),
            &mut one_total,
        );
        assert_eq!(one_total, u64::MAX);
        assert_eq!(one_layout[0], NO_FOOTPRINT);
        assert_eq!(one_rows[0], u32::MAX);
        assert_eq!(one_row_sizes[0], u64::MAX);

        let vol = ResourceDesc {
            dimension: TEXTURE_3D,
            alignment: 0,
            width: 1 << 27,
            height: 1 << 31,
            depth_or_array_size: 32,
            mip_levels: 2,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let mut vol_layouts = [NO_FOOTPRINT; 2];
        let mut vol_rows = [0u32; 2];
        let mut vol_row_sizes = [0u64; 2];
        let mut vol_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &vol,
            0,
            2,
            0,
            vol_layouts.as_mut_ptr(),
            vol_rows.as_mut_ptr(),
            vol_row_sizes.as_mut_ptr(),
            &mut vol_total,
        );
        assert_eq!(vol_total, u64::MAX);
        assert_eq!(vol_layouts, [NO_FOOTPRINT; 2]);
        assert_eq!(vol_rows, [u32::MAX; 2]);
        assert_eq!(vol_row_sizes, [u64::MAX; 2]);

        let mut wrap_layouts = [NO_FOOTPRINT; 2];
        let mut wrap_rows = [0u32; 2];
        let mut wrap_row_sizes = [0u64; 2];
        let mut wrap_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &one,
            u32::MAX,
            2,
            0,
            wrap_layouts.as_mut_ptr(),
            wrap_rows.as_mut_ptr(),
            wrap_row_sizes.as_mut_ptr(),
            &mut wrap_total,
        );
        assert_eq!(wrap_total, u64::MAX);
        assert_eq!(wrap_layouts, [NO_FOOTPRINT; 2]);
        assert_eq!(wrap_rows, [u32::MAX; 2]);
        assert_eq!(wrap_row_sizes, [u64::MAX; 2]);
    }
}

#[cfg(test)]
mod clearable_desc_tests {
    use super::*;

    fn desc(flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 160,
            height: 90,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 26,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        }
    }

    #[test]
    fn the_flag_is_added_only_where_the_rule_takes_the_texture() {
        const TARGET: u32 = 1;
        const UNORDERED: u32 = 4;
        let taken = clearable_desc_with(desc(UNORDERED), |_, _, _| true);
        assert_eq!(taken.flags, TARGET | UNORDERED);
        let expected = ResourceDesc { flags: TARGET | UNORDERED, ..desc(UNORDERED) };
        assert_eq!(format!("{taken:?}"), format!("{expected:?}"));
        let left = clearable_desc_with(desc(UNORDERED), |_, _, _| false);
        assert_eq!(format!("{left:?}"), format!("{:?}", desc(UNORDERED)));
        let seen = std::cell::Cell::new(None);
        clearable_desc_with(desc(UNORDERED), |flags, format, samples| {
            seen.set(Some((flags, format, samples)));
            false
        });
        assert_eq!(seen.get(), Some((UNORDERED, 26, 1)));
    }

    #[test]
    fn alias_source_survives_release_and_replacement_at_the_same_address() {
        let mut bytes = [0u8; 256];
        let data = bytes.as_mut_ptr();
        let make = |flags| {
            let desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 8,
                height: 8,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                flags,
            };
            let heap = HeapProperties {
                kind: 1,
                cpu_pages: 0,
                pool: 0,
                creation_nodes: 1,
                visible_nodes: 1,
            };
            let r = new_resource(desc, heap, 0, Backing::Address(data), 0, std::ptr::null(), &[]);
            r.host.placed.store(flags == 0, std::sync::atomic::Ordering::Relaxed);
            let ptr = Box::into_raw(r) as This;
            object::add_ref(ptr); // title's reference, as in hand_out
            textures().0.objects.insert(ptr as usize);
            if flags != 0 {
                TARGETS_NEAR.enters(data as u64);
                targets_at().write().unwrap().entry(data as u64).or_default().push(ptr as usize);
            }
            ptr
        };
        let view = make(0);
        let old = make(1);
        let held = alias_of(view).unwrap();
        assert_eq!(resource_release(old), 1);
        let replacement = make(1);
        assert_ne!(alias_of(view).unwrap().id(), held.id());
        drop(held);
        assert_eq!(alias_of(view).unwrap().get(), replacement);
        assert_eq!(resource_release(replacement), 0);
        assert!(alias_of(view).is_none());
        resource_release(view);
    }

    #[test]
    fn pooled_clear_value_covers_eligible_targets_and_preserves_title_value() {
        const TARGET: u32 = 1;
        const DEPTH: u32 = 2;
        const UNORDERED: u32 = 4;
        let promoted = clearable_desc_with(desc(UNORDERED), |_, _, _| true);
        assert_eq!(pool_clear_value(None, &promoted), Some([26, 0, 0, 0, 0]));
        assert_eq!(pool_clear_value(None, &desc(TARGET)), Some([26, 0, 0, 0, 0]));
        assert_eq!(pool_clear_value(None, &ResourceDesc { format: 10, ..promoted }), Some([10, 0, 0, 0, 0]));
        let colour = [26, 1.0f32.to_bits(), 0.5f32.to_bits(), 0, 1.0f32.to_bits()];
        assert_eq!(pool_clear_value(Some(colour), &desc(TARGET)), Some(colour));
        let depth = [40, 1.0f32.to_bits(), 0, 0, 0];
        assert_eq!(pool_clear_value(Some(depth), &ResourceDesc { format: 39, ..desc(DEPTH) }), Some(depth));
        assert_eq!(pool_clear_value(None, &desc(UNORDERED)), None);
        assert_eq!(pool_clear_value(None, &desc(0)), None);
        assert_eq!(pool_clear_value(None, &ResourceDesc { format: 40, ..desc(DEPTH) }), None);
        assert_eq!(pool_clear_value(None, &ResourceDesc { format: 27, ..desc(TARGET | UNORDERED) }), None);
        assert_eq!(pool_clear_value(None, &ResourceDesc { sample_count: 4, ..desc(TARGET) }), None);
    }

    #[test]
    fn same_address_writers_restore_previous_on_release_by_identity() {
        let mut bytes = [0u8; 256];
        let data = bytes.as_mut_ptr();
        let make = |flags| {
            let desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 8,
                height: 8,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                flags,
            };
            let heap = HeapProperties {
                kind: 1,
                cpu_pages: 0,
                pool: 0,
                creation_nodes: 1,
                visible_nodes: 1,
            };
            let r = new_resource(desc, heap, 0, Backing::Address(data), 0, std::ptr::null(), &[]);
            r.host.placed.store(flags == 0, std::sync::atomic::Ordering::Relaxed);
            let ptr = Box::into_raw(r) as This;
            object::add_ref(ptr);
            textures().0.objects.insert(ptr as usize);
            if flags != 0 {
                TARGETS_NEAR.enters(data as u64);
                targets_at().write().unwrap().entry(data as u64).or_default().push(ptr as usize);
            }
            ptr
        };
        let view = make(0);
        let older = make(4);
        let newer = make(4);
        assert_eq!(object_at(data as u64), Some(ObjectAt::HostWritten));
        assert_eq!(alias_of(view).unwrap().get(), newer);
        assert_eq!(resource_release(newer), 0);
        assert_eq!(object_at(data as u64), Some(ObjectAt::HostWritten));
        assert_eq!(alias_of(view).unwrap().get(), older);
        let third = make(4);
        assert_eq!(resource_release(older), 0);
        assert_eq!(alias_of(view).unwrap().get(), third);
        assert_eq!(resource_release(third), 0);
        assert_eq!(object_at(data as u64), None);
        assert!(alias_of(view).is_none());
        resource_release(view);
    }

    #[test]
    fn depth_plane_twin_format_selects_r16_only_for_console_16bit_ds() {
        for fmt in 118..=120 {
            assert_eq!(depth_plane_twin_format(fmt), 53, "fmt={fmt}");
        }
        for fmt in [0, 19, 20, 39, 40, 44, 45, 53, 55, 117, 121] {
            assert_eq!(depth_plane_twin_format(fmt), 39, "fmt={fmt}");
        }
    }

    #[test]
    fn lazy_twin_plane_desc_and_view_planes_detect_stencil_without_allocation() {
        assert!(parse_lazy_depth_uav_twin(None));
        assert!(parse_lazy_depth_uav_twin(Some("1")));
        assert!(!parse_lazy_depth_uav_twin(Some("0")));
        assert!(!parse_lazy_depth_uav_twin(Some("off")));
        let base = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1920,
            height: 1080,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 60, // R8_TYPELESS
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 4, // ALLOW_UNORDERED_ACCESS
        };
        assert!(depth_plane_twin_desc(&base, 44, false).is_none());
        let pd32 = depth_plane_twin_desc(&base, 44, true).expect("stencil twin captures plane desc");
        assert_eq!(pd32.format, 39);
        assert_eq!((pd32.width, pd32.height, pd32.flags), (1920, 1080, 4));
        let pd16 = depth_plane_twin_desc(&base, 119, true).expect("16-bit ds twin captures plane desc");
        assert_eq!(pd16.format, 53);

        // Stencil detection uses `has_stencil` (`through.is_some()`) while `plane` OnceLock stays empty.
        let slot: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        assert!(slot.get().is_none());
        let failed = slot.get().is_some_and(Option::is_none);
        assert!(!failed);

        // Single-plane always maps to plane 1.
        assert_eq!(twin_view_planes_for(false, false, None), 1);
        // Stencil-bearing with unallocated (not failed) plane maps depth view to 2, stencil view to 1.
        assert_eq!(twin_view_planes_for(true, false, None), 2);
        let mut stencil_uav = [0u32; 10];
        stencil_uav[1] = 4; // TEXTURE2D
        stencil_uav[3] = 1; // PlaneSlice = 1
        assert_eq!(twin_view_planes_for(true, false, Some(&stencil_uav)), 1);
        let mut depth_uav = [0u32; 10];
        depth_uav[1] = 4; // TEXTURE2D
        depth_uav[3] = 0; // PlaneSlice = 0
        assert_eq!(twin_view_planes_for(true, false, Some(&depth_uav)), 2);
        assert!(slot.get().is_none(), "stencil detection must not populate OnceLock");
        // Failed allocation caches `Some(None)` and falls back to plane 1.
        let _ = slot.set(None);
        assert!(slot.get().is_some_and(Option::is_none));
        assert_eq!(twin_view_planes_for(true, true, Some(&depth_uav)), 1);
    }
}

#[cfg(test)]
mod placed_unmap_evict_tests {
    use super::*;

    #[test]
    fn take_placed_in_range_evicts_exact_range_and_handles_overflow() {
        let mut map = std::collections::BTreeMap::new();
        let d = |w: u32| [3, 0, 0, 0, w, 0, w, 0x10001, 28, 1, 0, 0, 0, 0];
        map.insert((0x1000, d(4)), 1);
        map.insert((0x2000, d(8)), 2);
        map.insert((0x2000, d(16)), 3);
        map.insert((0x2fff, d(32)), 4);
        map.insert((0x3000, d(64)), 5);
        map.insert((u64::MAX, d(2)), 6);

        assert_eq!(take_placed_in_range(&mut map, 0x2000, 0), (vec![], vec![]));
        let (changed, removed) = take_placed_in_range(&mut map, 0x2000, 0x1000);
        assert_eq!(changed, vec![0x2000, 0x2fff]);
        assert_eq!(removed, vec![2, 3, 4]);
        assert!(map.contains_key(&(0x1000, d(4))));
        assert!(map.contains_key(&(0x3000, d(64))));

        let (changed, removed) = take_placed_in_range(&mut map, u64::MAX, 1);
        assert_eq!(changed, vec![u64::MAX]);
        assert_eq!(removed, vec![6]);
        assert_eq!(map.len(), 2);
    }

    #[test]
    fn placed_ready_invalidates_on_unmap_and_preserves_siblings() {
        let ready = PlacedReady::<1>::new();
        let key_a: [u32; 14] = [3, 0, 0, 0, 16, 0, 16, 0x1_0001, 28, 1, 0, 0, 0, 0];
        let mut key_b = key_a;
        key_b[4] = 32;
        let mut map = std::collections::BTreeMap::new();
        map.insert((0x1000, key_a), 101);
        map.insert((0x2000, key_b), 202);
        ready.put(0x1000, &key_a, 101);
        ready.put(0x2000, &key_b, 202);
        assert_eq!(ready.find(0x1000, &key_a), Some(101));
        assert_eq!(ready.find(0x2000, &key_b), Some(202));

        // Unmapping [0x1000, 0x2000) evicts key_a from both map and PlacedReady while keeping key_b.
        let (changed, removed) = take_placed_in_range_with(&mut map, 0x1000, 0x1000, Some(&ready));
        assert_eq!(changed, vec![0x1000]);
        assert_eq!(removed, vec![101]);
        assert_eq!(ready.find(0x1000, &key_a), None);
        assert_eq!(ready.find(0x2000, &key_b), Some(202));

        // Re-inserting a new pointer at the same key replaces cleanly without returning stale 101.
        ready.put(0x1000, &key_a, 303);
        assert_eq!(ready.find(0x1000, &key_a), Some(303));
        // Wrong word in any non-padding slot misses cleanly.
        for word in (0..14).filter(|w| ![1, 13].contains(w)) {
            let mut wrong = key_a;
            wrong[word] ^= 1;
            assert_eq!(ready.find(0x1000, &wrong), None, "word {word}");
        }
        // Eviction of 3rd colliding key drops oldest slot cleanly.
        let mut key_c = key_a;
        key_c[4] = 64;
        ready.put(0x3000, &key_c, 404);
        assert_eq!(ready.find(0x3000, &key_c), Some(404));
        assert_eq!(ready.find(0x1000, &key_a), Some(303));
        assert_eq!(ready.find(0x2000, &key_b), None);
    }

    #[test]
    fn targets_near_tracks_colliding_addresses_and_zeroes_on_leave() {
        let near = Near::<1>([const { AtomicU32::new(0) }; 1]);
        assert!(near.none(0x1000));
        near.enters(0x1000);
        near.enters(0x2000);
        near.leaves(0x2000);
        assert!(!near.none(0x1000));
        near.leaves(0x1000);
        assert!(near.none(0x1000));
    }

    #[test]
    fn placed_ready_seqlock_concurrent_reads_never_tear() {
        let ready = PlacedReady::<{ 1 << 8 }>::new();
        let key_a: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 28, 1, 0, 0, 0, 0];
        let mut key_b = key_a;
        key_b[4] = 128;
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                for i in 0..4_000usize {
                    let addr_a = 0x1_0000u64 + ((i & 7) as u64) * 0x100;
                    let ptr_a = 0x1000 + addr_a as usize;
                    ready.put(addr_a, &key_a, ptr_a);
                    if i % 2 == 0 {
                        ready.put(addr_a, &key_b, ptr_a + 0x10_0000);
                    } else {
                        ready.remove(addr_a, &key_a, ptr_a);
                    }
                }
                stop.store(true, Release);
            });
            for _ in 0..3 {
                s.spawn(|| {
                    while !stop.load(Acquire) {
                        for k in 0..8u64 {
                            let addr = 0x1_0000u64 + k * 0x100;
                            if let Some(p) = ready.find(addr, &key_a) {
                                assert_eq!(p, 0x1000 + addr as usize);
                            }
                            if let Some(p) = ready.find(addr, &key_b) {
                                assert_eq!(p, 0x1000 + addr as usize + 0x10_0000);
                            }
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn drain_placed_evicted_is_two_phase_and_bounded() {
        let mut q = vec![
            EvictedPlaced { ptr: 10, since: 1, stamp: 0 },
            EvictedPlaced { ptr: 20, since: 1, stamp: 0 },
            EvictedPlaced { ptr: 30, since: 2, stamp: 0 },
        ];
        assert!(drain_placed_evicted_queue(&mut q, 4, 9, 9, 4, true, 1).is_empty());
        assert!(q.iter().all(|e| e.stamp == 0));
        // `can_stamp = false` does not stamp.
        assert!(drain_placed_evicted_queue(&mut q, 5, 9, 9, 4, false, 1).is_empty());
        assert!(q.iter().all(|e| e.stamp == 0));
        // Frame 5 stamps the two frame-1 entries with 10, never freeing in the same call.
        assert!(drain_placed_evicted_queue(&mut q, 5, 9, 9, 4, true, 1).is_empty());
        assert_eq!(q[0].stamp, 10);
        assert_eq!(q[1].stamp, 10);
        assert_eq!(q[2].stamp, 0);
        // Frame 6, `finished = 10`, cap = 1: pops one frame-1 entry and stamps frame-2 entry with 11.
        let ready = drain_placed_evicted_queue(&mut q, 6, 10, 10, 4, true, 1);
        assert_eq!(ready.len(), 1);
        assert_eq!(q.len(), 2);
        assert!(q.iter().any(|e| e.ptr == 30 && e.stamp == 11));
        // Drain remaining once 11 finishes.
        let mut rest = drain_placed_evicted_queue(&mut q, 6, 11, 11, 4, false, 8);
        rest.extend(ready);
        rest.sort_unstable();
        assert_eq!(rest, vec![10, 20, 30]);
        assert!(q.is_empty());
    }

    #[test]
    fn parse_unmap_written_range_validates_rt_ring_subranges_and_bounds() {
        const RING_BYTES: u64 = 128 * 1024;
        // Zero-length (`ebx == 0` -> `Begin=0, End=0`) and inverted ranges rejected.
        assert_eq!(parse_unmap_written_range(0, 0, RING_BYTES), None);
        assert_eq!(parse_unmap_written_range(64, 64, RING_BYTES), None);
        assert_eq!(parse_unmap_written_range(128, 64, RING_BYTES), None);
        // Zero-width buffer or end past buffer width rejected.
        assert_eq!(parse_unmap_written_range(0, 64, 0), None);
        assert_eq!(parse_unmap_written_range(0, RING_BYTES as usize + 64, RING_BYTES), None);
        // Exact `ebx * 64` RT instance-ring subrange accepted.
        assert_eq!(parse_unmap_written_range(0, 320 * 64, RING_BYTES), Some((0, 20_480)));
        assert_eq!(parse_unmap_written_range(0, RING_BYTES as usize, RING_BYTES), Some((0, RING_BYTES as usize)));
    }
}

#[cfg(test)]
mod layout_cache_tests {
    use std::sync::{Arc, RwLock};

    use super::*;
    use texture::{Dimension, Swizzle, Texture, TextureDesc};

    fn rgba() -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 128,
            height: 128,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0x105,
            flags: 0,
        }
    }

    #[test]
    fn keys_distinguish_every_layout_field() {
        let d = rgba();
        let key = layout_key(&d).unwrap();
        for other in [
            ResourceDesc { dimension: 2, height: 1, layout: 1, ..d },
            ResourceDesc { dimension: 4, ..d },
            ResourceDesc { width: 256, ..d },
            ResourceDesc { height: 256, ..d },
            ResourceDesc { depth_or_array_size: 2, ..d },
            ResourceDesc { mip_levels: 2, ..d },
            ResourceDesc { format: 29, ..d },
            ResourceDesc { sample_count: 2, ..d },
            ResourceDesc { layout: 0x109, ..d },
            ResourceDesc { layout: 0, flags: 1, ..d },
            ResourceDesc { layout: 0, flags: 2, ..d },
        ] {
            let other = layout_key(&other).unwrap();
            assert_ne!(key, other);
            let shard = RwLock::new(LayoutShard::new());
            let first = cached_layout(&shard, key).unwrap();
            let second = cached_layout(&shard, other).unwrap();
            assert!(!Arc::ptr_eq(&first, &second));
            assert_eq!(*second, Texture::new(&other).unwrap());
            assert!(Arc::ptr_eq(&first, &cached_layout(&shard, key).unwrap()));
        }
    }

    #[test]
    fn aliases_share_layout_while_alignment_stays_per_allocation() {
        const MIB_4: u64 = 4 << 20;
        let d = rgba();
        let alias = ResourceDesc {
            sample_count: 0,
            sample_quality: 7,
            alignment: MIB_4,
            layout: 0x105,
            flags: 7,
            ..d
        };
        assert_eq!(layout_key(&d), layout_key(&alias));
        assert_eq!(footprint(&alias).unwrap(), AllocationInfo { size: MIB_4, alignment: MIB_4 });
        assert!(footprint(&d).unwrap().size < MIB_4);
        assert_eq!(
            layout_key(&ResourceDesc { mip_levels: 0, ..d }),
            layout_key(&ResourceDesc { mip_levels: 8, ..d })
        );
        assert_eq!(layout_key(&ResourceDesc { layout: 0, flags: 3, ..d }).unwrap().swizzle, Swizzle::SW_64KB_Z_X);
        assert_eq!(layout_key(&ResourceDesc { layout: 0, flags: 1, ..d }).unwrap().swizzle, Swizzle::SW_64KB_R_X);
        assert_eq!(
            layout_key(&ResourceDesc { dimension: 2, height: 1, layout: 0, flags: 3, ..d }).unwrap().swizzle,
            Swizzle::LINEAR
        );
        for bad in [
            ResourceDesc { dimension: BUFFER, ..d },
            ResourceDesc { width: u64::from(u32::MAX) + 129, ..d },
            ResourceDesc { layout: 0x205, ..d },
        ] {
            assert!(layout_key(&bad).is_none());
            assert!(texture_layout(&bad).is_none());
        }
    }

    #[test]
    fn msaa_textures_clamp_mip_levels_to_one() {
        let base = rgba();
        let msaa_zero = ResourceDesc { sample_count: 4, mip_levels: 0, ..base };
        let msaa_multi = ResourceDesc { sample_count: 4, mip_levels: 5, ..base };
        assert_eq!(mip_count(&msaa_zero), 1);
        assert_eq!(mip_count(&msaa_multi), 1);
        assert_eq!(host_desc(&msaa_zero).mip_levels, 1);
        assert_eq!(host_desc(&msaa_multi).mip_levels, 1);

        let mut raw = [0u32; 14];
        // SAFETY: `ResourceDesc` matches `[u32; 14]` (56 bytes).
        unsafe { raw.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(msaa_multi) };
        assert_eq!(placed_host_desc(&raw).expect("texture desc").MipLevels, 1);

        // Non-MSAA texture keeps its requested mip chain.
        let single = ResourceDesc { sample_count: 1, mip_levels: 5, ..base };
        assert_eq!(mip_count(&single), 5);
        assert_eq!(host_desc(&single).mip_levels, 5);
    }

    #[test]
    fn cached_planes_match_uncached_including_full_chains_and_failures() {
        let d = rgba();
        for (dimension, kind, height, depth) in [
            (2, Dimension::Tex1d, 1, 3),
            (3, Dimension::Tex2d, 73, 6),
            (4, Dimension::Tex3d, 33, 256),
        ] {
            for format in [28, 45, 71, 98, 118, u32::MAX] {
                for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S, Swizzle(255)] {
                    let desc = ResourceDesc {
                        dimension,
                        height,
                        depth_or_array_size: depth,
                        mip_levels: 0,
                        format,
                        layout: 0x100 | swizzle.0,
                        ..d
                    };
                    let expected = Texture::new(&TextureDesc {
                        dimension: kind,
                        width: 128,
                        height,
                        depth_or_array: u32::from(depth),
                        mips: 0,
                        format,
                        samples: 1,
                        swizzle,
                    })
                    .ok();
                    assert_eq!(texture_layout(&desc), expected);
                    assert_eq!(shared_texture_layout(&desc).as_deref(), expected.as_ref());
                }
            }
        }
    }

    #[test]
    fn shard_evicts_round_robin_and_bounds_negative_results() {
        let shard = RwLock::new(LayoutShard::new());
        let key = layout_key(&rgba()).unwrap();
        let held = cached_layout(&shard, key).unwrap();
        for i in 1..=LAYOUT_WAYS * 3 {
            let invalid = TextureDesc { format: u32::MAX - i as u32, ..key };
            assert!(cached_layout(&shard, invalid).is_none());
            let locked = shard.read().unwrap();
            assert!(matches!(locked.find(&invalid), Some(None)));
            assert_eq!(locked.entries.iter().flatten().count(), (i + 1).min(LAYOUT_WAYS));
            assert_eq!(locked.find(&key).is_some(), i < LAYOUT_WAYS);
        }
        let rebuilt = cached_layout(&shard, key).unwrap();
        assert!(!Arc::ptr_eq(&held, &rebuilt));
        assert_eq!(held, rebuilt);
    }

    #[test]
    fn concurrent_misses_publish_one_layout_per_key() {
        let shard = RwLock::new(LayoutShard::new());
        let key = layout_key(&rgba()).unwrap();
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let readers = std::array::from_fn::<_, 4, _>(|_| {
                scope.spawn(|| {
                    start.wait();
                    cached_layout(&shard, key).unwrap()
                })
            });
            let published = readers.map(|r| r.join().unwrap());
            assert!(published.iter().all(|t| Arc::ptr_eq(t, &published[0])));
        });
        assert_eq!(shard.read().unwrap().entries.iter().flatten().count(), 1);
    }

    #[test]
    fn poolheap_gone_runs_after_shadow_unregister() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        static TARGET_OBJ: AtomicUsize = AtomicUsize::new(0);
        static TARGET_ADDR: AtomicUsize = AtomicUsize::new(0);
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static STILL_IN_SHADOW: AtomicBool = AtomicBool::new(false);

        fn probe(obj: usize, addr: usize) {
            if obj == TARGET_OBJ.load(Ordering::Relaxed) && addr == TARGET_ADDR.load(Ordering::Relaxed) {
                CALLS.fetch_add(1, Ordering::Relaxed);
                let alive = crate::shadow::meets_registered(addr, 256);
                STILL_IN_SHADOW.store(alive, Ordering::Relaxed);
            }
        }

        let buf = Box::new([0u8; 256]);
        let addr = buf.as_ptr() as usize;
        let desc = ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let r = new_resource(desc, heap, 0, Backing::Address(buf.as_ptr().cast_mut()), 0, std::ptr::null(), &[]);
        let obj = std::ptr::from_ref::<Resource>(&r) as usize;
        crate::shadow::register(obj, addr as u64, 256);
        TARGET_OBJ.store(obj, Ordering::Relaxed);
        TARGET_ADDR.store(addr, Ordering::Relaxed);
        CALLS.store(0, Ordering::Relaxed);
        STILL_IN_SHADOW.store(false, Ordering::Relaxed);
        crate::poolheap::set_gone_probe(Some(probe));
        drop(r);
        crate::poolheap::set_gone_probe(None);
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        assert!(!STILL_IN_SHADOW.load(Ordering::Relaxed));
    }

    #[test]
    fn unlisted_callback_runs_before_texture_tables_publish() {
        let mem = Box::new([0u8; 256]);
        let addr = mem.as_ptr() as usize;
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 1,
        };
        let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let mut out = std::ptr::null();
        let mut seen = None;
        let hr = hand_out_resource_placed(
            desc,
            heap,
            0,
            Backing::Address(mem.as_ptr().cast_mut()),
            0,
            std::ptr::null(),
            &[],
            true,
            &RESOURCE_IIDS[0],
            &mut out,
            |obj| {
                let in_textures = textures().0.objects.contains(&(obj as usize));
                let in_targets = targets_at()
                    .read()
                    .unwrap()
                    .get(&(addr as u64))
                    .is_some_and(|v| v.contains(&(obj as usize)));
                seen = Some((obj as usize, in_textures, in_targets));
            },
        );
        assert_eq!(hr, S_OK);
        assert_eq!(seen, Some((out as usize, false, false)));
        assert!(textures().0.objects.contains(&(out as usize)));
        assert_eq!(resource_release(out), 0);
    }

    #[test]
    fn placed_drop_evict_tracks_anchors_without_counting_placed_views() {
        let mem = Box::new([0u8; 256]);
        let addr = mem.as_ptr() as u64;
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let mut owner1 = std::ptr::null();
        let mut owner2 = std::ptr::null();
        let mut view = std::ptr::null();
        assert_eq!(create_at_address_inner(std::ptr::null(), addr, &desc, 0, std::ptr::null(), false, &RESOURCE_IIDS[0], &mut owner1), S_OK);
        assert_eq!(create_at_address_inner(std::ptr::null(), addr, &desc, 0, std::ptr::null(), false, &RESOURCE_IIDS[0], &mut owner2), S_OK);
        assert_eq!(create_at_address_inner(std::ptr::null(), addr, &desc, 0, std::ptr::null(), true, &RESOURCE_IIDS[0], &mut view), S_OK);
        // SAFETY: 56 bytes in the description's layout.
        let key = placed_desc_key(&unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() });
        PLACED_TEXTURES.lock().unwrap().insert((addr, key), view as usize);
        if drop_evict() {
            assert_eq!(textures().0.anchors.get(&addr).copied(), Some(2));
        }
        assert_eq!(resource_release(owner1), 0);
        assert!(PLACED_TEXTURES.lock().unwrap().contains_key(&(addr, key)));
        assert_eq!(resource_release(owner2), 0);
        if drop_evict() {
            assert!(!PLACED_TEXTURES.lock().unwrap().contains_key(&(addr, key)));
            assert!(!textures().0.anchors.contains_key(&addr));
            // Clean up queued entry from this test.
            let mut q = PLACED_EVICTED.lock().unwrap();
            let before = q.len();
            q.retain(|e| e.ptr != view as usize);
            PLACED_EVICTED_COUNT.store(q.len(), std::sync::atomic::Ordering::Release);
            if q.len() < before {
                drop(q);
                assert_eq!(resource_release(view), 0);
            }
        } else {
            let mut map = PLACED_TEXTURES.lock().unwrap();
            if let Some(ptr) = map.remove(&(addr, key)) {
                PLACED_READY.remove(addr, &key, ptr);
            }
            drop(map);
            assert_eq!(resource_release(view), 0);
        }
    }

    #[test]
    fn birth_init_eligibility_covers_texheap_and_shared_depth_rtds() {
        const RT: u32 = 1;
        const DS: u32 = 2;
        const UAV: u32 = 4;

        // poolheap::shared_depth (aliased=true, pooled=true, pool_token=None) depth texture -> eligible.
        assert!(placed_rtds_needs_birth_init(true, true, DS, false));
        // poolheap RT / S3-promoted RT (aliased=true, pooled=true) -> eligible.
        assert!(placed_rtds_needs_birth_init(true, true, RT, false));
        assert!(placed_rtds_needs_birth_init(true, true, RT | UAV, false));
        // texheap placed RT/DS (aliased=false, pooled=true, pool_token=None) -> eligible.
        assert!(placed_rtds_needs_birth_init(false, true, RT, false));
        assert!(placed_rtds_needs_birth_init(false, true, DS, false));
        // Non-RT/DS pooled/aliased textures (pure SRV or pure UAV) -> NOT eligible.
        assert!(!placed_rtds_needs_birth_init(true, true, 0, false));
        assert!(!placed_rtds_needs_birth_init(true, true, UAV, false));
        assert!(!placed_rtds_needs_birth_init(false, true, 0, false));
        assert!(!placed_rtds_needs_birth_init(false, true, UAV, false));
        // Committed OS-zeroed RT/DS (aliased=false, pooled=false) -> NOT eligible.
        assert!(!placed_rtds_needs_birth_init(false, false, RT, false));
        assert!(!placed_rtds_needs_birth_init(false, false, DS, false));
        // placedrt::make already enqueued discard+clear -> do not double-enqueue.
        assert!(!placed_rtds_needs_birth_init(false, true, RT, true));
    }

    #[test]
    fn one_plane_depth_desc_accepts_depth_only_and_uav_rejects_stencil_and_msaa() {
        let mk = |dim, fmt, flags, sample_count| ResourceDesc {
            dimension: dim,
            alignment: 0,
            width: 512,
            height: 512,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: fmt,
            sample_count,
            sample_quality: 0,
            layout: 0,
            flags,
        };
        // D32_FLOAT (40) / D16_UNORM (55): depth-only (2) and depth+UAV (6) both eligible for shared_depth.
        assert!(is_one_plane_depth_desc(&mk(3, 40, 2, 1)));
        assert!(is_one_plane_depth_desc(&mk(3, 55, 2, 1)));
        assert!(is_one_plane_depth_desc(&mk(3, 40, 6, 1)));
        // Only depth+UAV gets a colour twin desc; depth-only gets None.
        assert!(one_plane_twin_desc(&mk(3, 40, 2, 1)).is_none());
        assert!(one_plane_twin_desc(&mk(3, 40, 6, 1)).is_some());
        // Reject buffer, non-depth, MSAA, and stencil-bearing D24S8 (45) / D32S8X24 (20).
        assert!(!is_one_plane_depth_desc(&mk(1, 40, 2, 1)));
        assert!(!is_one_plane_depth_desc(&mk(3, 40, 4, 1)));
        assert!(!is_one_plane_depth_desc(&mk(3, 40, 2, 4)));
        assert!(!is_one_plane_depth_desc(&mk(3, 45, 2, 1)));
        assert!(!is_one_plane_depth_desc(&mk(3, 20, 2, 1)));
    }

    #[test]
    fn lean_3d_volume_drops_added_rt_flag_only_when_over_eighth_larger() {
        const RT: u32 = 1;
        const UAV: u32 = 4;
        let vol = ResourceDesc {
            dimension: TEXTURE_3D,
            alignment: 0,
            width: 128,
            height: 128,
            depth_or_array_size: 64,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: UAV,
        };
        let flagged = ResourceDesc { flags: UAV | RT, ..vol };
        // > 12.5% larger (e.g. 82 MB vs 65 MB) -> drop added ALLOW_RENDER_TARGET.
        assert_eq!(
            by_size_3d_volume(vol, flagged, |d| Some(if d.flags & RT != 0 { 82 << 20 } else { 65 << 20 })).flags,
            UAV
        );
        // Exactly +12.5% (9 vs 8) -> keep flag for hardware clear.
        assert_eq!(
            by_size_3d_volume(vol, flagged, |d| Some(if d.flags & RT != 0 { 9 << 20 } else { 8 << 20 })).flags,
            UAV | RT
        );
        // Title already flagged RT -> untouched.
        assert_eq!(
            by_size_3d_volume(flagged, flagged, |_| Some(82 << 20)).flags,
            UAV | RT
        );
        // 2D texture -> untouched even if query returns larger.
        let tex2d = ResourceDesc { dimension: TEXTURE_2D, depth_or_array_size: 1, ..vol };
        let tex2d_rt = ResourceDesc { flags: UAV | RT, ..tex2d };
        assert_eq!(
            by_size_3d_volume(tex2d, tex2d_rt, |d| Some(if d.flags & RT != 0 { 82 << 20 } else { 65 << 20 })).flags,
            UAV | RT
        );
        // Query failure (`None`) -> fails safe, keeps flag.
        assert_eq!(by_size_3d_volume(vol, flagged, |_| None).flags, UAV | RT);
    }

    #[test]
    fn stale_pool_touch_throttle_bypass_and_demotion_race_guard() {
        use super::{should_apply_stale_demotion, should_touch_pool};
        let stride = crate::poolheap::STALE_TOUCH_STRIDE;
        let rt_frames = crate::poolheap::STALE_RT_FRAMES;

        // Non-pooled textures never touch `poolheap::STATE`.
        assert!(!should_touch_pool(false, 0, 0, true));
        // Fresh pooled texture (`last_tag == 0`) touches even at frame 0.
        assert!(should_touch_pool(true, 0, 0, false));
        // Steady state throttles until `STALE_TOUCH_STRIDE` frames elapse.
        assert!(!should_touch_pool(true, 1, 0, false));
        assert!(!should_touch_pool(true, 1, stride - 1, false));
        assert!(should_touch_pool(true, 1, stride, false));
        // Backward frame counter stays suppressed unless demoted.
        assert!(!should_touch_pool(true, 101, 50, false));
        // Demoted flag always bypasses the stride for immediate priority restore.
        assert!(should_touch_pool(true, 101, 100, true));

        // Demotion race guard skips entries touched more recently than `scan - STALE_RT_FRAMES`.
        assert!(should_apply_stale_demotion(0, rt_frames));
        assert!(should_apply_stale_demotion(1, rt_frames));
        assert!(!should_apply_stale_demotion(2, rt_frames));
        assert!(should_apply_stale_demotion(101, 100 + rt_frames));
        assert!(!should_apply_stale_demotion(102, 100 + rt_frames));
        assert!(!should_apply_stale_demotion(1301, 100 + rt_frames));
    }
}
