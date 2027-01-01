//! Textures driven by the title's events: placed views, and texture
//! objects the title fills. Textures the host writes hold what the host
//! wrote (`crate::texture`), but for a lock of the title's that writes one
//! ([`lock_written`]).
//!
//! A texture the title places in memory and views with device method 0x230
//! changes only at an event of the title's: the view's creation
//! (`tex_init_loaded_q`, `tex_create`), its rewrite with another first
//! level, and the release of its memory (a placed chunk's release, the
//! pager's unmap). Here:
//!
//! - At a 0x230 call with a texture view ([`placed`]) the host texture
//!   holding exactly the levels the view shows is described (a registry
//!   entry by start address), or the entry's own is to be filled again for
//!   the same description and first level, and its upload is queued in
//!   event order. After the call the texture is made by the first that
//!   needs it ([`Hosted`]), and the levels' bytes are read from the address
//!   the view names and detiled into upload memory, by the layer's texture
//!   thread or by the drain that reaches the upload first ([`Late`]): the
//!   title keeps the memory a view names as it is until it releases it.
//! - A submission puts the queued copies on the host queue ahead of its
//!   lists (`Host::texture_send`, [`take`]), then makes the slots the events
//!   wrote. A slot that shows the same texture at other levels keeps
//!   showing it until every list that can read the slot is ordered after
//!   the new texture's copy ([`hold`], on every path that makes a slot).
//! - Every host view of such a record ([`lookup`]) is the entry's texture,
//!   found by address and description; no title memory is read for it.
//! - A release takes the entries starting in the range out, and the slots
//!   showing their textures are made null at the next drain. Releases: a
//!   placed chunk's, the pager's unmap, and a mip handle's release.
//!
//! A view of memory where a texture object lies (one the title created at
//! that address, or one the host writes) is not the registry's ([`takes`]):
//! its texture is the one `crate::resource::texture_at` makes for it, filled
//! at that object's events (below), or brought from the texture the host
//! writes there (`crate::texture::alias`).
//!
//! Streamed mip levels are held under handles (`crate::mips`), not in title
//! memory. A handle's shown texture is an entry of the registry keyed by
//! the handle (no address is a handle): [`lookup`], [`hold`] and [`linger`]
//! serve its views as any entry's; a texture given to a handle
//! before any drain sent its copies waits behind the entry until one does
//! ([`handle_shows`]). Its uploads and card copies
//! are `crate::mips`' own; no title memory is read for it. One host texture
//! may be the entry of several handles at once, or leave the registry and
//! come back under another handle (`crate::mips`, the kept textures): its
//! drain state (`ready`, `sent`) is the texture's and stays true, as nothing
//! writes it once a handle has shown it; `left` is the registry's, true
//! when the last entry holding it has left.
//!
//! Texture objects the title fills (resource objects: created at an
//! address, committed or in a heap, with no target, depth or unordered
//! flag) take their contents from the title's events too
//! (`crate::resource` `evented`), and so do the textures made for views
//! the title places at the memory of its own object there. A host copy of
//! such a texture is filled whole from its memory when it is made
//! ([`object_made`]: at its first use; when it has both a statement and a
//! slot of the view heap waiting for it, whichever comes second, [`feed`]
//! and `crate::descriptor` `WAITING`; the memory holds what the texture's
//! last event left, the initial data its creation tiled in for the first),
//! and again at each event:
//! the last Unmap of the Maps open on it after a lock that may have
//! written ([`object_unmapped`], the lock's mode left by the detour on
//! `tex_unlock`), and the video write-back. Video planes are texture
//! objects the decoder writes through pointers it keeps, with no lock: at
//! the player's write-back of a decoded set ([`video_written`], a detour on
//! `tex_bink_writeback_frame_planes`) each present plane is read whole at
//! its window-B address. Every such upload goes into the host copies of
//! the textures the title fills at the address (the title's own object and
//! the textures placed views of its memory show), ahead of the next
//! submission's lists (`Host::object_send`,
//! [`take_objects`]); from it a host copy is fed ([`serves`]). Until its
//! first event a host copy holds zeros.
//!
//! A texture whose contents are the host's (a target or unordered access
//! flag, or written by a host copy or resolve) is not filled from title
//! memory, with one exception: the title's lock that writes it. The last
//! Unmap of a lock whose mode may write (as `tex_unlock` states it) says the
//! texture's memory holds its contents then, whoever wrote it before; the
//! memory goes up whole into the texture's own host copy as for a texture
//! the title fills, and a host copy made after it is filled from it
//! ([`lock_written`]). The texture stays the host's otherwise.
//!
//! The registry's host textures are made in the copy state and leave each
//! drain in their resting state ([`Hosted::rest`]: shader read; for a
//! loaded handle's, shader read and copy source). No barrier of the title's
//! is passed to them and no list moves them, but for a loaded handle's
//! texture under a resource object of the title's (`crate::resource`
//! `at_handle`): a list moves that one for a use its resting state does
//! not hold, and back before it closes (`HostList::own_use`).
//!
//! The queue's lock protects the queue: upload memory is made with no lock
//! held and installed under the lock afterwards, what was decided before
//! decided again there ([`upload_then`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;

const BUFFER: u32 = 1;
/// The most upload bytes that wait for a submission; past it an event's
/// bytes are read and detiled at the drain instead.
const BOUND: u64 = 256 << 20;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const ARENA: u64 = 16 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;
/// The host's shader-read state for textures.
const SHADER_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

/// The address a placed view's description names (words 10 and 11).
fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether `view` is the registry's: a shader view of a texture placed in
/// memory where no texture object lies, or of a mip handle
/// (`crate::mips`).
pub(crate) fn takes(view: &View) -> bool {
    matches!(view, View::Placed(false, r, d) if r[0] != BUFFER
        && (crate::mips::is_handle(address(d)) || crate::resource::object_at(address(d)).is_none()))
}

/// How the levels of a texture of one description, from one first level,
/// go from title memory to the host.
pub(crate) struct Shape {
    /// The console layout of the full description, plane 0.
    layout: larp_formats::texture::Layout,
    /// The title level that is the host texture's level 0.
    base: u32,
    /// The first title level uploaded: the view's first level, or 0 where
    /// the layout does not put the levels from it at the start.
    held: u32,
    /// The host texture's levels.
    levels: u32,
    /// The bytes from the address that hold the uploaded levels: what the
    /// detiling is handed (the whole layout where the levels are one run
    /// per slice).
    size: usize,
    /// The pieces of those bytes read from title memory, (offset, length):
    /// one run from 0. The rest of the `size` bytes is not read.
    runs: Vec<(u64, u64)>,
    /// The bytes of the levels shown: the entry's range.
    len: u64,
    /// The host texture's description (the title's from `base` on).
    desc: [u32; 14],
    footprints: OnceLock<Option<Footprints>>,
}

/// The uploaded subresources as the host lays them out for a copy (offsets
/// from the upload memory's start), and their bytes.
struct Footprints {
    parts: Vec<crate::texture::Part>,
    subresources: Vec<u32>,
    total: u64,
}

impl Shape {
    /// The console layout of the full description.
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        &self.layout
    }

    /// The host texture's console description words (`from base on`).
    pub(crate) fn desc(&self) -> &[u32; 14] {
        &self.desc
    }

    /// The title level that is the host texture's level 0, and the first
    /// title level it holds.
    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }

    /// The footprints, worked out from the description of its host
    /// textures (`host`, [`Hosted`]'s).
    fn footprints(&self, host: &D3D12_RESOURCE_DESC) -> Option<&Footprints> {
        self.footprints.get_or_init(|| footprints(host, self.held - self.base, self.base)).as_ref()
    }

    /// Whether the levels it shows, at `start`, meet `[from, to)`.
    fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        if self.runs.len() > 1 {
            self.runs.iter().any(|&(at, len)| start + at < to && start + at + len > from)
        } else {
            start < to && start + self.len.max(1) > from
        }
    }

    fn max_end(&self, start: u64) -> u64 {
        if self.runs.len() > 1 {
            self.runs
                .iter()
                .map(|&(at, len)| start.saturating_add(at).saturating_add(len))
                .max()
                .unwrap_or_else(|| start.saturating_add(1))
        } else {
            start.saturating_add(self.len.max(1))
        }
    }
}

/// Resolves a DXGI resource format into a concrete typed format valid for
/// `D3D12_SUBRESOURCE_FOOTPRINT::Format` in `CopyTextureRegion` (`E_INVALIDARG
/// 0x80070057` is returned by `Close()` if a `_TYPELESS` or `UNKNOWN` format is
/// placed inside `PlacedFootprint.Footprint.Format`).
///
/// Multi-plane depth-stencil formats (`R32G8X24_TYPELESS`, `R24G8_TYPELESS`,
/// `D32_FLOAT_S8X24_UINT`, `D24_UNORM_S8_UINT`) cannot be uploaded as a single
/// color footprint and return `None`.
#[inline]
pub(crate) fn concrete_copy_format(
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match format {
        DXGI_FORMAT_UNKNOWN
        | DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D24_UNORM_S8_UINT => None,
        DXGI_FORMAT_R32G32B32A32_TYPELESS => Some(DXGI_FORMAT_R32G32B32A32_UINT),
        DXGI_FORMAT_R32G32B32_TYPELESS => Some(DXGI_FORMAT_R32G32B32_UINT),
        DXGI_FORMAT_R16G16B16A16_TYPELESS => Some(DXGI_FORMAT_R16G16B16A16_UINT),
        DXGI_FORMAT_R32G32_TYPELESS => Some(DXGI_FORMAT_R32G32_UINT),
        DXGI_FORMAT_R10G10B10A2_TYPELESS => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        DXGI_FORMAT_R8G8B8A8_TYPELESS => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        DXGI_FORMAT_R16G16_TYPELESS => Some(DXGI_FORMAT_R16G16_UINT),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        DXGI_FORMAT_R8G8_TYPELESS => Some(DXGI_FORMAT_R8G8_UNORM),
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => Some(DXGI_FORMAT_R16_UINT),
        DXGI_FORMAT_R8_TYPELESS => Some(DXGI_FORMAT_R8_UNORM),
        DXGI_FORMAT_BC1_TYPELESS => Some(DXGI_FORMAT_BC1_UNORM),
        DXGI_FORMAT_BC2_TYPELESS => Some(DXGI_FORMAT_BC2_UNORM),
        DXGI_FORMAT_BC3_TYPELESS => Some(DXGI_FORMAT_BC3_UNORM),
        DXGI_FORMAT_BC4_TYPELESS => Some(DXGI_FORMAT_BC4_UNORM),
        DXGI_FORMAT_BC5_TYPELESS => Some(DXGI_FORMAT_BC5_UNORM),
        DXGI_FORMAT_B8G8R8A8_TYPELESS => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        DXGI_FORMAT_B8G8R8X8_TYPELESS => Some(DXGI_FORMAT_B8G8R8X8_UNORM),
        DXGI_FORMAT_BC6H_TYPELESS => Some(DXGI_FORMAT_BC6H_UF16),
        DXGI_FORMAT_BC7_TYPELESS => Some(DXGI_FORMAT_BC7_UNORM),
        other => Some(other),
    }
}

/// Validates and normalizes one `GetCopyableFootprints` entry against D3D12
/// `CopyTextureRegion` rules (`u64::MAX` sentinel, concrete format, pitch/offset
/// alignment, non-zero extents, and checked base offset addition).
fn validate_copyable_footprint(
    mut footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    base_offset: u64,
) -> Option<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> {
    const PITCH_ALIGN: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    if footprint.Offset == u64::MAX || rows == 0 || rows == u32::MAX {
        return None;
    }
    let concrete = concrete_copy_format(footprint.Footprint.Format)?;
    footprint.Footprint.Format = concrete;
    let f = &footprint.Footprint;
    if f.Width == 0 || f.Height == 0 || f.Depth == 0 || f.RowPitch == 0 || !f.RowPitch.is_multiple_of(PITCH_ALIGN) {
        return None;
    }
    let offset = footprint.Offset.checked_add(base_offset)?;
    if !offset.is_multiple_of(PLACEMENT) {
        return None;
    }
    footprint.Offset = offset;
    Some(footprint)
}

/// Checks that a freshly created host texture matches the key copy-affecting
/// geometry fields of `described` so footprints computed from `described` never
/// overrun or mismatch the actual `ID3D12Resource`.
#[inline]
fn made_desc_matches(made: &D3D12_RESOURCE_DESC, described: &D3D12_RESOURCE_DESC) -> bool {
    (made.Dimension, made.Width, made.Height, made.DepthOrArraySize, made.MipLevels)
        == (described.Dimension, described.Width, described.Height, described.DepthOrArraySize, described.MipLevels)
        && (made.Format, made.SampleDesc.Count) == (described.Format, described.SampleDesc.Count)
}

/// The footprints of the subresources from `first` on of a texture with
/// the host description `d`, for title levels from `base` on: of one slice
/// (or a 3D texture) every subresource from `first`; of several slices the
/// levels from `first` of each slice.
fn footprints(d: &D3D12_RESOURCE_DESC, first: u32, base: u32) -> Option<Footprints> {
    let host = crate::host::host()?;
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        || d.Width == 0
        || d.Height == 0
        || d.SampleDesc.Count > 1
    {
        return None;
    }
    let mut query_desc = *d;
    query_desc.Format = concrete_copy_format(d.Format)?;
    let mips = u32::from(query_desc.MipLevels).max(1);
    let three_d = query_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(query_desc.DepthOrArraySize).max(1) };
    let subresources = mips.checked_mul(slices)?;
    if subresources == 0 {
        return None;
    }
    // The ranges of subresources copied, each (first, count).
    let ranges: Vec<(u32, u32)> = if first == 0 || slices == 1 {
        let first = first.min(subresources - 1);
        vec![(first, subresources - first)]
    } else {
        let first = first.min(mips - 1);
        (0..slices).map(|s| (s * mips + first, mips - first)).collect()
    };
    let mut parts = Vec::with_capacity(subresources as usize);
    let mut subs = Vec::with_capacity(subresources as usize);
    let mut total = 0u64;
    for (start, count) in ranges {
        // (A next range starts on the placement alignment; the first at 0.)
        total = total.checked_next_multiple_of(PLACEMENT)?;
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut bytes = 0u64;
        // SAFETY: outputs for `count` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                &query_desc,
                start,
                count,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut bytes),
            );
        }
        // D3D12 writes `u64::MAX` on invalid/unsupported descriptions instead of returning an HRESULT.
        if bytes == 0 || bytes == u64::MAX {
            tracing::warn!(
                desc = ?query_desc,
                start,
                count,
                bytes,
                "texevents: GetCopyableFootprints returned invalid size; skipping upload"
            );
            return None;
        }
        for (i, (footprint, row_count)) in footprints.into_iter().zip(rows).enumerate() {
            let footprint = validate_copyable_footprint(footprint, row_count, total)?;
            let sub = start + i as u32;
            let (mip, slice) = if three_d { (sub, 0) } else { (sub % mips, sub / mips) };
            parts.push(crate::texture::Part { mip: base + mip, slice, footprint, rows: row_count });
            subs.push(sub);
        }
        total = total.checked_add(bytes)?;
    }
    if parts.is_empty() || total == 0 {
        return None;
    }
    Some(Footprints { parts, subresources: subs, total })
}

/// The pieces of a texture's memory laid out as `layout` that hold its
/// levels from `first` on, (offset, length), smallest level first in each
/// slice: one run from 0 for one slice (`Layout::bytes_from`), one run per
/// slice for several (slice s at s times the slice's size, its levels from
/// `first` a prefix of it: `tex_mip_commit_levels_q` (RVA 0x043C_4850 / `rvadb::gpu::TEX_MIP_COMMIT_LEVELS_RVA`) reads and
/// maps them so per slice). `None` where the layout's slices are not the
/// title's (3D, thick blocks, several samples) and `first` is not 0.
fn runs(layout: &larp_formats::texture::Layout, first: u32) -> Option<Vec<(u64, u64)>> {
    let d = &layout.desc;
    if first == 0 || first >= d.mips {
        return Some(vec![(0, layout.size)]);
    }
    if layout.slices == 1 {
        return Some(vec![(0, layout.bytes_from(first))]);
    }
    if layout.thick || d.dimension == larp_formats::texture::Dimension::Tex3d || d.samples != 1 {
        return None;
    }
    let end = layout.mips[first as usize..]
        .iter()
        .map(|m| match m.tail {
            Some(_) => layout.alignment,
            None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes),
        })
        .max()
        .unwrap_or(layout.slice_size)
        .min(layout.slice_size);
    Some((0..u64::from(layout.slices)).map(|s| (s * layout.slice_size, end)).collect())
}

/// The textures the title placed in `[base, base + len)`, for the line of
/// the allocator whose arena that is (the textures of resources' chunks:
/// a mip texture is at a handle, not an address): how many, the bytes their
/// levels take there, and the bytes of the 4 KiB pages that lie wholly
/// inside them, textures that touch taken as one run.
pub(crate) fn placed_in(base: u64, len: u64) -> (u64, u64, u64) {
    fn pages((start, end): (u64, u64)) -> u64 {
        (end & !0xFFF).saturating_sub((start + 0xFFF) & !0xFFF)
    }
    with_registry(|r| {
        let (mut textures, mut bytes, mut whole) = (0u64, 0u64, 0u64);
        let mut run: Option<(u64, u64)> = None;
        for (&at, e) in r.entries.range(base..base.saturating_add(len)) {
            let end = at + e.shape.size as u64;
            textures += 1;
            bytes += e.shape.size as u64;
            run = match run {
                Some((start, reached)) if at <= reached => Some((start, reached.max(end))),
                Some(closed) => {
                    whole += pages(closed);
                    Some((at, end))
                }
                None => Some((at, end)),
            };
        }
        whole += run.map_or(0, pages);
        (textures, bytes, whole)
    })
}

/// The shape of a mip handle's texture of description `key` that holds the
/// levels from `first` on (`crate::mips`).
pub(crate) fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    shape(key, first, true)
}

/// Several textures' runs at one address as one list: sorted, joined where
/// they meet.
fn union(mut all: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    all.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(all.len());
    for (at, len) in all {
        match out.last_mut() {
            Some((a, l)) if *a + *l >= at => *l = (*l).max(at + len - *a),
            _ => out.push((at, len)),
        }
    }
    out
}

/// The hash of the runs of `bytes`: of all of them as one when they are a
/// single run from 0.
fn hash_runs(bytes: &[u8], runs: &[(u64, u64)]) -> blake3::Hash {
    if let [(0, len)] = runs {
        return blake3::hash(&bytes[..*len as usize]);
    }
    let mut h = blake3::Hasher::new();
    for &(at, len) in runs {
        h.update(&bytes[at as usize..(at + len) as usize]);
    }
    h.finalize()
}

/// Whether the host takes block-compressed textures whose top level is no
/// multiple of the block.
fn unaligned_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(host) = crate::host::host() else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS8, (&raw mut o).cast(), size_of_val(&o) as u32)
        };
        let on = asked.is_ok() && o.UnalignedBlockTexturesSupported.as_bool();
        tracing::debug!(
            unaligned_blocks = on,
            "texture events: block-compressed host textures that start at a level smaller than the block{}",
            if on { " are made with that level on top" } else { " keep the title's top level" }
        );
        on
    })
}

/// Key for [`SHAPES`] and [`SHAPE_TLS`]: normalized description words, first
/// level shown, and whether the texture is a mip handle's (`crate::mips`).
type ShapeKey = ([u32; 14], u32, bool);

/// Direct-mapped per-thread cache size for [`SHAPE_TLS`].
const SHAPE_TLS_SLOTS: usize = 64;
const _: () = assert!(SHAPE_TLS_SLOTS == 64);
type ShapeTlsTable = [Option<(ShapeKey, Option<Arc<Shape>>)>; SHAPE_TLS_SLOTS];

/// Shapes by description key, first level shown and whether the texture is
/// a mip handle's (`crate::mips`); `None`: the layout library does not know
/// the description. Strictly append-only (entries are never removed or
/// modified after insertion), so [`SHAPE_TLS`] requires no invalidation.
static SHAPES: RwLock<crate::host::FastMap<ShapeKey, Option<Arc<Shape>>>> =
    RwLock::new(crate::host::FastMap::with_hasher(crate::host::FastHash::new()));

thread_local! {
    static SHAPE_TLS: std::cell::RefCell<Option<Box<ShapeTlsTable>>> =
        const { std::cell::RefCell::new(None) };
}

#[inline(always)]
fn shape_tls_slot(key: &[u32; 14], first: u32, handle: bool) -> usize {
    let mut h = (u64::from(first) << 1) | u64::from(handle);
    let mut i = 0;
    while i < 14 {
        let w = u64::from(key[i]) | (u64::from(key[i + 1]) << 32);
        h = (h ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 2;
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    ((h >> 58) as usize) & (SHAPE_TLS_SLOTS - 1)
}

fn shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Arc<Shape>> {
    let full_key: ShapeKey = (*key, first, handle);
    let slot = shape_tls_slot(key, first, handle);
    if let Ok(Some(found)) = SHAPE_TLS.try_with(|cell| {
        let cache = cell.borrow();
        if let Some(slots) = cache.as_deref()
            && let Some((cached_key, cached_val)) = &slots[slot]
            && *cached_key == full_key
        {
            return Some(cached_val.clone());
        }
        None
    }) {
        return found;
    }
    let found = SHAPES.read().unwrap_or_else(|e| e.into_inner()).get(&full_key).cloned();
    let result = if let Some(s) = found {
        s
    } else {
        let made = make_shape(key, first, handle).map(Arc::new);
        SHAPES
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(full_key)
            .or_insert(made)
            .clone()
    };
    let _ = SHAPE_TLS.try_with(|cell| {
        let mut cache = cell.borrow_mut();
        let slots = cache.get_or_insert_with(|| {
            let boxed: Box<[Option<(ShapeKey, Option<Arc<Shape>>)>]> =
                vec![None; SHAPE_TLS_SLOTS].into_boxed_slice();
            Box::<ShapeTlsTable>::try_from(boxed).unwrap_or_else(|_| unreachable!())
        });
        slots[slot] = Some((full_key, result.clone()));
    });
    result
}

/// The shape of a texture of description `key` whose view shows the levels
/// from `first` on. A placed texture holds them where the layout puts them
/// at the start of its memory (else all levels); a mip handle's texture
/// (`handle`) holds them always, of every slice: its levels come from the
/// handle's reads and card copies, not from title memory.
fn make_shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Shape> {
    let layout = crate::resource::placed_layout(key)?;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let shown = first > 0 && first < mips;
    let held = if shown && (layout.bytes_from(first) < layout.size || handle) { first } else { 0 };
    let block = layout.desc.block.max(1);
    let top = |n: u32| (n >> held).max(1);
    let unaligned = block > 1 && (top(layout.desc.width) % block != 0 || top(layout.desc.height) % block != 0);
    let base = if held > 0 && unaligned && !unaligned_blocks() { 0 } else { held };
    let size = layout.bytes_from(held);
    let (size, runs) = (size as usize, vec![(0, size)]);
    let len = crate::resource::placed_bytes_from(key, first).unwrap_or(size as u64);
    Some(Shape {
        base,
        held,
        levels: mips - base,
        size,
        runs,
        len,
        desc: crate::resource::placed_desc_from(key, base, mips),
        footprints: OnceLock::new(),
        layout,
    })
}

/// How an event found the registry: no entry at its address, the same
/// description with another first level, another description, the same
/// description and first level.
const NEW: usize = 0;
const LEVELS: usize = 1;
const OTHER: usize = 2;
const AGAIN: usize = 3;
/// The kind of a host texture made for a mip handle (`crate::mips`), in
/// [`Hosted`]'s counts (no event's kind is [`AGAIN`]).
const MIP_HANDLE: usize = 3;

/// Pure monotonic LOD-clamp and unmap-deferral state machine for a persistent
/// virtual streamed mip texture (`FN2-MEM.1`).
///
/// Safety invariants:
/// - **Mip-in (`target < min_lod`)**: never lowers `min_lod` until `on_shows_sent`
///   stamps `upload_sub > 0` AND `poll_lower(finished)` observes `finished + 1 >= upload_sub`.
/// - **Mip-out (`new_first > min_lod`)**: raises `min_lod` IMMEDIATELY, cancels any
///   pending lower below `new_first`, and defers `VirtualTex::arm_unmap_after` until
///   `on_shows_sent` finishes scheduling SRV remakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VirtualLodPolicy {
    min_lod: u32,
    pending_lower: Option<(u32, u64, u64)>,
    pending_unmap_keep: Option<u32>,
}

impl VirtualLodPolicy {
    const fn new(initial_first: u32) -> Self {
        Self { min_lod: initial_first, pending_lower: None, pending_unmap_keep: None }
    }

    fn prepare_mip_in(&mut self, target_first: u32) {
        if target_first < self.min_lod {
            self.pending_lower = Some((target_first, 0, 0));
        }
    }

    fn mip_out(&mut self, new_first: u32, keep_from: u32) {
        if new_first > self.min_lod {
            self.min_lod = new_first;
        }
        if self.pending_lower.is_some_and(|(t, _, _)| t < self.min_lod) {
            self.pending_lower = None;
        }
        self.pending_unmap_keep = Some(match self.pending_unmap_keep {
            Some(prev) => prev.min(keep_from),
            None => keep_from,
        });
    }

    /// Called when an `Op::Shows` batch for this handle has been submitted on `GRAPHICS`
    /// (with optional async `COPY_STREAM` `upload_fence` carrying tile maps + DMA copies).
    /// Returns `(arm_unmap_keep, register_pending_lower)`.
    fn on_shows_sent(&mut self, upload_sub: u64, upload_fence: u64) -> (Option<u32>, bool) {
        let arm_unmap = self.pending_unmap_keep.take();
        let mut need_poll = false;
        if let Some((target, 0, _)) = self.pending_lower {
            if target < self.min_lod {
                self.pending_lower = Some((target, upload_sub.max(1), upload_fence));
                need_poll = true;
            } else {
                self.pending_lower = None;
            }
        }
        (arm_unmap, need_poll)
    }

    /// Returns `Some(new_min_lod)` once BOTH the `GRAPHICS` submission (`finished + 1 >= upload_sub`)
    /// AND any async `COPY_STREAM` `upload_fence` carrying the mip-in tile maps & DMA upload have
    /// completed, preventing readers from sampling unmapped/unwritten `VirtualTex` mips.
    fn poll_lower(&mut self, finished: u64, upload_done: impl FnOnce(u64) -> bool) -> Option<u32> {
        let (target, sub, upload_fence) = self.pending_lower?;
        if sub == 0 || finished.saturating_add(1) < sub {
            return None;
        }
        if upload_fence != 0 && !upload_done(upload_fence) {
            return None;
        }
        self.pending_lower = None;
        if target < self.min_lod {
            self.min_lod = target;
            Some(target)
        } else {
            None
        }
    }
}

struct VirtualState {
    virtual_tex: Arc<crate::sparse::VirtualTex>,
    /// Lock-free mirror of `policy.min_lod` read inside `texevents::find`.
    min_lod: std::sync::atomic::AtomicU32,
    policy: Mutex<VirtualLodPolicy>,
}

static VIRTUAL_PENDING_LOWER: Mutex<Vec<(u64, std::sync::Weak<Hosted>)>> = Mutex::new(Vec::new());
static VIRTUAL_LOWER_PENDING: AtomicBool = AtomicBool::new(false);

/// A host texture of the registry.
///
/// The event that makes it only describes it. The texture itself is made
/// by the first that needs it ([`Hosted::texture`]): the texture thread,
/// handed the event's upload at once, before it reads the bytes; or, if
/// they come first, the drain that sends the upload or a bind or copy that
/// makes a slot showing it. Nothing of the title's call needs it: the call
/// writes a record, and the levels' footprints follow from the
/// description. Placing a texture in a heap in the title's call took 3.5
/// ms of a 20 ms stretch of the title's serial thread where many views
/// were written (a kernel trace).
pub(crate) struct Hosted {
    /// The host's description of it.
    desc: D3D12_RESOURCE_DESC,
    /// The title's description it is made from ([`Shape`]'s).
    title: [u32; 14],
    /// The texture and its bytes on the card, once made; `None` inside:
    /// the host had no memory for it.
    made: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// Serializes `make_early()` vs `texture()` only while `made` is still unset,
    /// preventing duplicate concurrent `CreatePlacedResource` calls for the same texture.
    make_lock: Mutex<()>,
    /// The kind of event that made it (not [`AGAIN`]), or [`MIP_HANDLE`].
    kind: usize,
    /// It has had a drain: it is in the shader-read state.
    ready: AtomicBool,
    /// A loaded handle is visible, but its detile has not queued the first copy yet.
    unlanded: AtomicBool,
    /// The submission whose lists its first drain's copy went ahead of (0:
    /// not drained yet): a list of a submission before it may run before
    /// the copy ([`hold`]).
    sent: AtomicU64,
    /// Highest `Host::upload_fence` value carrying a `COPY_STREAM` upload into
    /// this texture (`0` when uploaded on `DIRECT` or not yet drained).
    /// Paired with `exposed_unheld` / `urgent` via `SeqCst` so `behind_upload`
    /// only stalls `GRAPHICS`/`COMPUTE` when a slot exposes this texture unheld.
    stream_fence: AtomicU64,
    /// True once an unheld `Hold::Make` exposed this texture in a descriptor slot.
    exposed_unheld: AtomicBool,
    /// Copies into it queued and not drained yet.
    queued: std::sync::atomic::AtomicU32,
    /// Its entry left the registry (released, or replaced by a later event
    /// at its address): a slot held for it is decided again ([`due`]). A
    /// mip handle's texture may be the entry of several handles at once, and
    /// leave and enter again (`crate::mips`, the kept textures): it has left
    /// when the last entry that held it has ([`Hosted::enter`],
    /// [`Hosted::leave`], under the registry's lock).
    left: AtomicBool,
    /// The registry's entries that hold it.
    entries: std::sync::atomic::AtomicU32,
    /// The state each drain leaves it in, where every slot showing it reads
    /// it: `COMMON` (implicit promote/decay for `COPY` DMA-eligible textures),
    /// or [`SHADER_READ`] (with `COPY_SOURCE` for non-eligible loaded handles).
    rest: D3D12_RESOURCE_STATES,
    /// True if created via [`Hosted::for_loaded`] (`KIND_LOADED`).
    loaded: bool,
    /// True if eligible for hardware `COPY` DMA queue uploads (`COMMON` state).
    copy_eligible: bool,
    /// True if the backing `ID3D12Resource` came from `texheap::make::take` (recycled).
    /// Recycled textures must take the explicit-barrier `DIRECT` upload path instead of
    /// zero-barrier `stream_copy_queue` (`wait_gfx_fence = 0` in Release, `BNT-190`).
    recycled: AtomicBool,
    /// Initial D3D12 resource state before first drain (`COMMON` for a fresh
    /// copy-eligible texture, `COPY_DEST` otherwise, or the parked state for a
    /// recycled texture via `LARP_TEX_MAKE=recycle`).
    first_state: std::sync::atomic::AtomicU32,
    /// True if the title created a resource object directly referencing this
    /// loaded handle (`crate::mips::object_at`), requiring its upload to drain
    /// without mip pacing.
    urgent: AtomicBool,
    /// Pool heap identifier (`crate::texheap::heap_of`) once created; 0 if
    /// unmade or own-heap (`LarpCity #5691` compaction).
    heap: AtomicU64,
    /// Undrained early-prewarm bytes accounted in `EARLY_UNDRAINED_BYTES` (0 when not
    /// prewarmed early or once drained/dropped).
    early_counted: AtomicU64,
    /// Host views made of this texture (view words + submission stamp, `LARP_VIEW_AGE` / `#5655`).
    viewed: Mutex<Vec<([u32; 10], ViewNote)>>,
    /// Monotonic maximum `ViewNote::Made(stamp)` recorded in `viewed`, enabling
    /// lock-free `views_old` checks when `LARP_TEX_READY_OPT` is on (`L3-vibox f8509dd8`,
    /// GPL-3.0-or-later §7(b) — see [`tex_ready_opt_enabled`]).
    max_view_stamp: AtomicU64,
    /// View words of the event that described it ([`placed`]), made ahead when `view_age()` is on.
    first_view: OnceLock<[u32; 10]>,
    /// The first title level from which every level's bytes were present at the
    /// last read that went into a copy (`NEVER_READ` / `NONE_THERE`): used by
    /// `LARP_FILLED_LEVELS` ([`find`], [`filled_read`]) and `crate::texlevels`.
    present: std::sync::atomic::AtomicU32,
    /// Present only on persistent `CreateReservedResource` virtual streamed mip textures (`FN2-MEM.1`).
    virtual_state: Option<Box<VirtualState>>,
    /// Active fractional `ResourceMinLODClamp` mip-in fade floor (`f32::to_bits`,
    /// `0` when inactive; `W37-A19`).
    fade_min_lod: std::sync::atomic::AtomicU32,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Hosted {}
// SAFETY: as above.
unsafe impl Sync for Hosted {}

/// Host textures of the registry alive, and their bytes; made and retired
/// by event kind (and those of mip handles), since the start.
static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The same by what a texture takes of its heap: up to each of
/// [`SIZES`], then more; the count and the bytes.
static ALIVE_BY: [[AtomicU64; 2]; SIZES.len() + 1] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; SIZES.len() + 1];
/// The bounds of [`ALIVE_BY`]'s classes, in bytes. A texture placed at the
/// default alignment takes 64 KiB at least (`crate::texheap`).
const SIZES: [u64; 7] = [16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20];

/// The class of [`ALIVE_BY`] a texture of `bytes` is in.
fn size_class(bytes: u64) -> usize {
    SIZES.iter().position(|&most| bytes <= most).unwrap_or(SIZES.len())
}
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RETIRED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Host textures of the registry made, by who needed them first
/// ([`Maker`]), and those the host had no memory for; those made with
/// another description than the one their footprints were worked out from
/// (must be 0).
static MADE_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static NOT_MADE: AtomicU64 = AtomicU64::new(0);
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
static MADE_UNLIKE: AtomicU64 = AtomicU64::new(0);

/// Undrained off-thread early-prewarmed textures (`make_early`) bounded to prevent
/// unbounded streaming bursts from spiking VRAM ahead of drains (`larpcity/larp` #3092).
const EARLY_MAX_COUNT: u64 = 1024;
const EARLY_MAX_BYTES: u64 = 128 << 20;
static EARLY_UNDRAINED_COUNT: AtomicU64 = AtomicU64::new(0);
static EARLY_UNDRAINED_BYTES: AtomicU64 = AtomicU64::new(0);

#[inline]
fn early_budget_allows() -> bool {
    EARLY_UNDRAINED_COUNT.load(Relaxed) < EARLY_MAX_COUNT
        && EARLY_UNDRAINED_BYTES.load(Relaxed) < EARLY_MAX_BYTES
}

/// Who needed a registry texture first and so made it.
#[derive(Clone, Copy)]
pub(crate) enum Maker {
    /// The texture thread, before it reads the levels' bytes.
    Thread = 0,
    /// A drain: its upload, or the read the texture thread had not
    /// reached.
    Drain = 1,
    /// A bind or a copy that makes a slot showing it.
    Slot = 2,
}

impl Hosted {
    /// For the levels of `shape`: described, not made yet. `None`: the
    /// description is no texture's.
    fn make(shape: &Shape, kind: usize) -> Option<Hosted> {
        crate::host::host()?;
        let desc = crate::resource::placed_host_desc(&shape.desc)?;
        let copy_eligible = crate::resource::copy_queue_eligible(&desc);
        let (rest, first_state) = if copy_eligible {
            (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COMMON)
        } else {
            (SHADER_READ, D3D12_RESOURCE_STATE_COPY_DEST)
        };
        Some(Hosted {
            desc,
            title: shape.desc,
            made: OnceLock::new(),
            make_lock: Mutex::new(()),
            kind,
            ready: AtomicBool::new(false),
            unlanded: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            stream_fence: AtomicU64::new(0),
            exposed_unheld: AtomicBool::new(false),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest,
            loaded: false,
            copy_eligible,
            recycled: AtomicBool::new(false),
            first_state: std::sync::atomic::AtomicU32::new(first_state.0 as u32),
            urgent: AtomicBool::new(false),
            heap: AtomicU64::new(0),
            early_counted: AtomicU64::new(0),
            viewed: Mutex::new(Vec::new()),
            max_view_stamp: AtomicU64::new(0),
            first_view: OnceLock::new(),
            present: std::sync::atomic::AtomicU32::new(NEVER_READ),
            virtual_state: None,
            fade_min_lod: std::sync::atomic::AtomicU32::new(0),
        })
    }

    #[cfg(test)]
    pub(crate) fn dummy_for_test() -> Arc<Hosted> {
        Arc::new(Hosted {
            desc: D3D12_RESOURCE_DESC::default(),
            title: [0; 14],
            made: OnceLock::new(),
            make_lock: Mutex::new(()),
            kind: MIP_HANDLE,
            ready: AtomicBool::new(false),
            unlanded: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            stream_fence: AtomicU64::new(0),
            exposed_unheld: AtomicBool::new(false),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest: D3D12_RESOURCE_STATE_COMMON,
            loaded: false,
            copy_eligible: true,
            recycled: AtomicBool::new(false),
            first_state: std::sync::atomic::AtomicU32::new(D3D12_RESOURCE_STATE_COMMON.0 as u32),
            urgent: AtomicBool::new(false),
            heap: AtomicU64::new(0),
            early_counted: AtomicU64::new(0),
            viewed: Mutex::new(Vec::new()),
            max_view_stamp: AtomicU64::new(0),
            first_view: OnceLock::new(),
            present: std::sync::atomic::AtomicU32::new(NEVER_READ),
            virtual_state: None,
            fade_min_lod: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// For the levels of a mip handle's `shape` (`crate::mips`): described,
    /// not made yet. `None`: the description is no texture's.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        Hosted::make(shape, MIP_HANDLE).map(Arc::new)
    }

    /// For a loaded handle's texture of `shape` (`crate::mips`): as
    /// [`Hosted::for_handle`], resting in `COMMON` (implicit promote/decay for
    /// copy-eligible SRV textures) or `SHADER_READ | COPY_SOURCE` otherwise.
    pub(crate) fn for_loaded(shape: &Shape) -> Option<Arc<Hosted>> {
        let mut hosted = Hosted::make(shape, MIP_HANDLE)?;
        hosted.loaded = true;
        if !hosted.copy_eligible {
            hosted.rest = D3D12_RESOURCE_STATES(SHADER_READ.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        }
        Some(Arc::new(hosted))
    }

    /// For a persistent `CreateReservedResource` virtual streamed mip handle (`FN2-MEM.1`).
    /// Uses hardware `COPY` DMA queue (`COMMON` implicit promote/decay, 0 barriers) whenever
    /// `copy_queue_eligible(&desc)` holds so tile maps (`CopyJob::VirtualTexMaps`) and
    /// `CopyTextureRegion` uploads run asynchronously in FIFO order on `stream_copy_queue`
    /// with zero `GRAPHICS` queue stalls.
    pub(crate) fn for_virtual_handle(
        full_shape: &Shape,
        virtual_tex: Arc<crate::sparse::VirtualTex>,
        initial_first: u32,
    ) -> Arc<Hosted> {
        let made = OnceLock::new();
        let _ = made.set(Some((virtual_tex.resource().clone(), 0)));
        let desc = *virtual_tex.desc();
        let copy_eligible = crate::resource::copy_queue_eligible(&desc);
        let (rest, first_state) = if copy_eligible {
            (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COMMON)
        } else {
            (SHADER_READ, D3D12_RESOURCE_STATE_COPY_DEST)
        };
        Arc::new(Hosted {
            desc,
            title: full_shape.desc,
            made,
            make_lock: Mutex::new(()),
            kind: MIP_HANDLE,
            ready: AtomicBool::new(false),
            unlanded: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            stream_fence: AtomicU64::new(0),
            exposed_unheld: AtomicBool::new(false),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest,
            loaded: false,
            copy_eligible,
            recycled: AtomicBool::new(false),
            first_state: std::sync::atomic::AtomicU32::new(first_state.0 as u32),
            urgent: AtomicBool::new(false),
            heap: AtomicU64::new(0),
            early_counted: AtomicU64::new(0),
            viewed: Mutex::new(Vec::new()),
            max_view_stamp: AtomicU64::new(0),
            first_view: OnceLock::new(),
            present: std::sync::atomic::AtomicU32::new(NEVER_READ),
            virtual_state: Some(Box::new(VirtualState {
                virtual_tex,
                min_lod: std::sync::atomic::AtomicU32::new(initial_first),
                policy: Mutex::new(VirtualLodPolicy::new(initial_first)),
            })),
            fade_min_lod: std::sync::atomic::AtomicU32::new(0),
        })
    }

    #[inline]
    pub(crate) fn is_virtual(&self) -> bool {
        self.virtual_state.is_some()
    }

    #[inline]
    pub(crate) fn virtual_tex(&self) -> Option<&Arc<crate::sparse::VirtualTex>> {
        self.virtual_state.as_ref().map(|vs| &vs.virtual_tex)
    }

    #[inline]
    pub(crate) fn virtual_min_lod(&self) -> Option<u32> {
        self.virtual_state.as_ref().map(|vs| vs.min_lod.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Current fractional `ResourceMinLODClamp` mip-in fade floor (`0.0` when inactive).
    #[inline]
    pub(crate) fn fade_min_lod(&self) -> f32 {
        f32::from_bits(self.fade_min_lod.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Sets the fractional `ResourceMinLODClamp` mip-in fade floor (`0.0` clears it).
    #[inline]
    pub(crate) fn set_fade_min_lod(&self, lod: f32) {
        let bits = if lod > 0.0 && lod < 16.0 { lod.to_bits() } else { 0 };
        self.fade_min_lod.store(bits, std::sync::atomic::Ordering::Release);
    }

    /// Prepares a mip-in transition (`target_first < current min_lod`): leaves `min_lod`
    /// unchanged until tile mapping + upload submission retire before readers.
    pub(crate) fn prepare_virtual_mip_in(&self, target_first: u32) {
        if let Some(vs) = &self.virtual_state {
            vs.policy.lock().unwrap_or_else(|e| e.into_inner()).prepare_mip_in(target_first);
        }
    }

    /// Raises `min_lod` IMMEDIATELY on mip-out and schedules unmapping fine-mip tiles
    /// `< keep_from` strictly after `Op::Shows` remakes SRVs and GPU readers retire.
    pub(crate) fn virtual_mip_out(&self, new_first: u32, keep_from: u32) {
        if let Some(vs) = &self.virtual_state {
            let new_min = {
                let mut pol = vs.policy.lock().unwrap_or_else(|e| e.into_inner());
                pol.mip_out(new_first, keep_from);
                pol.min_lod
            };
            vs.min_lod.store(new_min, std::sync::atomic::Ordering::Release);
            vs.virtual_tex.schedule_unmap_before(keep_from, u64::MAX);
        }
    }

    fn on_virtual_shows_sent(self: &Arc<Self>, handle: u64, upload_sub: u64) {
        let Some(vs) = &self.virtual_state else { return };
        let upload_fence = self.stream_fence();
        let (arm_unmap, need_poll) = vs
            .policy
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_shows_sent(upload_sub, upload_fence);
        if let Some(keep_from) = arm_unmap {
            vs.virtual_tex
                .arm_unmap_after(keep_from, upload_sub.saturating_add(1));
        }
        if need_poll {
            let mut list = VIRTUAL_PENDING_LOWER.lock().unwrap_or_else(|e| e.into_inner());
            if !list.iter().any(|(h, _)| *h == handle) {
                list.push((handle, Arc::downgrade(self)));
            }
            VIRTUAL_LOWER_PENDING.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    fn poll_lower_virtual_lod(&self, finished: u64) -> Option<u32> {
        let vs = self.virtual_state.as_ref()?;
        let new_min = vs
            .policy
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .poll_lower(finished, crate::host::upload_fence_completed)?;
        vs.min_lod.store(new_min, std::sync::atomic::Ordering::Release);
        Some(new_min)
    }

    /// The state each drain leaves it in ([`Hosted::rest`]).
    pub(crate) fn rest(&self) -> D3D12_RESOURCE_STATES {
        self.rest
    }

    /// True if eligible for hardware `COPY` DMA queue uploads (`COMMON` state).
    #[inline]
    pub(crate) fn copy_queue_eligible(&self) -> bool {
        self.copy_eligible
    }

    /// True if this texture's backing `ID3D12Resource` was recycled from `texheap::make`.
    #[inline]
    pub(crate) fn recycled(&self) -> bool {
        self.recycled.load(Relaxed)
    }

    /// True if this is a loaded-handle texture (`Hosted::for_loaded`), which is
    /// the only kind whose `sent` state `crate::mips::sent_many` updates.
    #[inline]
    pub(crate) fn is_loaded(&self) -> bool {
        self.loaded
    }

    /// Pool heap identifier recorded when created (`0` if unmade or own-heap).
    #[inline]
    pub(crate) fn heap(&self) -> u64 {
        self.heap.load(Relaxed)
    }

    /// True once this texture has finished its first drain and every earlier
    /// submission has completed (`LarpCity #5691` compaction safety check).
    #[inline]
    pub(crate) fn settled(&self) -> bool {
        self.ready.load(Relaxed)
            && self.queued.load(Relaxed) == 0
            && self.copied_before_any_reader()
    }

    /// Creates a relocated clone of `self` backed by `texture` (placed in a
    /// denser existing pool heap in `COPY_DEST`; `LarpCity #5691`).
    pub(crate) fn moved(&self, texture: ID3D12Resource, bytes: u64) -> Arc<Hosted> {
        let heap = crate::texheap::heap_of(&texture).unwrap_or(0);
        let made = OnceLock::new();
        let _ = made.set(Some((texture, bytes)));
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        Arc::new(Hosted {
            desc: self.desc,
            title: self.title,
            made,
            make_lock: Mutex::new(()),
            kind: self.kind,
            ready: AtomicBool::new(false),
            unlanded: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            stream_fence: AtomicU64::new(0),
            exposed_unheld: AtomicBool::new(false),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest: self.rest,
            loaded: self.loaded,
            copy_eligible: self.copy_eligible,
            recycled: AtomicBool::new(false),
            first_state: std::sync::atomic::AtomicU32::new(
                if self.copy_eligible {
                    D3D12_RESOURCE_STATE_COMMON.0 as u32
                } else {
                    D3D12_RESOURCE_STATE_COPY_DEST.0 as u32
                },
            ),
            urgent: AtomicBool::new(self.urgent.load(Relaxed)),
            heap: AtomicU64::new(heap),
            early_counted: AtomicU64::new(0),
            viewed: Mutex::new(Vec::new()),
            max_view_stamp: AtomicU64::new(0),
            first_view: OnceLock::new(),
            present: std::sync::atomic::AtomicU32::new(self.present.load(Relaxed)),
            virtual_state: None,
            fade_min_lod: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// Marks this texture urgent so `crate::mips::take_paced` drains its upload
    /// immediately (used only when a loaded handle backs a title resource object).
    /// Also promotes any in-flight `COPY_STREAM` upload fence into `Host::upload_required`.
    #[inline]
    pub(crate) fn mark_urgent(&self) {
        self.urgent.store(true, std::sync::atomic::Ordering::SeqCst);
        let sf = self.stream_fence.load(std::sync::atomic::Ordering::SeqCst);
        if sf != 0 && !crate::host::upload_fence_completed(sf) {
            crate::host::require_upload_fence(sf);
        }
    }

    /// Records the `COPY_STREAM` `upload_fence` value carrying this texture's DMA
    /// upload. Must be called BEFORE `set_sent()` / descriptor mirroring.
    #[inline]
    pub(crate) fn set_stream_fence(&self, val: u64) {
        if val == 0 {
            return;
        }
        self.stream_fence.fetch_max(val, std::sync::atomic::Ordering::SeqCst);
        if self.urgent.load(std::sync::atomic::Ordering::SeqCst)
            || self.exposed_unheld.load(std::sync::atomic::Ordering::SeqCst)
        {
            crate::host::require_upload_fence(val);
        }
    }

    /// Returns the `COPY_STREAM` `upload_fence` value carrying this texture's DMA upload (`0` if none).
    #[inline]
    pub(crate) fn stream_fence(&self) -> u64 {
        self.stream_fence.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Notes that an unheld `Hold::Make` exposed this texture in a descriptor slot,
    /// requiring `Host::behind_upload` to order readers behind any in-flight `COPY_STREAM` upload.
    #[inline]
    pub(crate) fn mark_exposed(&self) {
        self.exposed_unheld.store(true, std::sync::atomic::Ordering::SeqCst);
        let sf = self.stream_fence.load(std::sync::atomic::Ordering::SeqCst);
        if sf != 0 && !crate::host::upload_fence_completed(sf) {
            crate::host::require_upload_fence(sf);
        }
    }

    #[inline]
    pub(crate) fn is_urgent(&self) -> bool {
        self.urgent.load(Relaxed)
    }

    /// The state the texture starts in before its first drain (`COPY_DEST` for a
    /// freshly allocated texture, or the parked state for a recycled texture).
    pub(crate) fn first_state(&self) -> D3D12_RESOURCE_STATES {
        D3D12_RESOURCE_STATES(self.first_state.load(Relaxed) as i32)
    }

    /// Texture-make category for `crate::texheap::make`.
    fn make_kind(&self) -> u8 {
        if self.kind != MIP_HANDLE {
            crate::texheap::make::KIND_PLACED
        } else if self.loaded {
            crate::texheap::make::KIND_LOADED
        } else {
            crate::texheap::make::KIND_MIP
        }
    }

    /// Called by `larp-textures-*` / `LARP_TEX_MAKE=ahead` to pre-create the host
    /// texture off-thread WITHOUT poisoning `self.made` on transient failure (so the
    /// drain thread can still retry cleanly) and bounded by [`EARLY_MAX_COUNT`] /
    /// [`EARLY_MAX_BYTES`] (`larpcity/larp` #3092).
    pub(crate) fn make_early(&self) {
        if self.made.get().is_some() || self.left.load(Relaxed) || !early_budget_allows() {
            return;
        }
        // Non-blocking: if another thread (e.g., render thread's `texture()`) is
        // already creating this texture, bail immediately instead of racing it.
        let Ok(_guard) = self.make_lock.try_lock() else {
            return;
        };
        if self.made.get().is_some() || self.left.load(Relaxed) || !early_budget_allows() {
            return;
        }
        let _zone = larp_tracy::zone!("texture events: early host texture prewarm");
        if crate::host::host().is_none() {
            return;
        }
        let (texture, bytes, recycled_state) = match crate::texheap::make::take(self.make_kind(), &self.desc) {
            Some((texture, bytes, state)) => (texture, bytes, Some(state)),
            None => {
                let Some((texture, bytes)) = crate::resource::placed_host_texture(&self.title) else {
                    // Do NOT write `Some(None)` into `self.made`: allow drain to retry later.
                    return;
                };
                // SAFETY: plain query on a live resource; verifies what footprints go by.
                let made = unsafe { texture.GetDesc() };
                if !made_desc_matches(&made, &self.desc) {
                    #[cfg(feature = "diagnostics")]
                    MADE_UNLIKE.fetch_add(1, Relaxed);
                    tracing::error!(
                        ?made,
                        described = ?self.desc,
                        "texture events: early host texture description mismatch; retiring instead of binding"
                    );
                    crate::host::retire_release(0, texture);
                    return;
                }
                (texture, bytes, None)
            }
        };
        if let Some(state) = recycled_state {
            self.recycled.store(true, Relaxed);
            self.first_state.store(state.0 as u32, Relaxed);
        }
        let heap = crate::texheap::heap_of(&texture).unwrap_or(0);
        match self.made.set(Some((texture, bytes))) {
            Ok(()) => {
                self.heap.store(heap, Relaxed);
                ALIVE[0].fetch_add(1, Relaxed);
                ALIVE[1].fetch_add(bytes, Relaxed);
                let sized = &ALIVE_BY[size_class(bytes)];
                sized[0].fetch_add(1, Relaxed);
                sized[1].fetch_add(bytes, Relaxed);
                MADE[self.kind].fetch_add(1, Relaxed);
                MADE_BY[Maker::Thread as usize].fetch_add(1, Relaxed);
                let accounted = bytes.max(1);
                if self.early_counted.compare_exchange(0, accounted, Relaxed, Relaxed).is_ok() {
                    EARLY_UNDRAINED_COUNT.fetch_add(1, Relaxed);
                    EARLY_UNDRAINED_BYTES.fetch_add(accounted, Relaxed);
                }
            }
            Err(Some((dup, _))) => {
                // Another thread won the race; drop our duplicate safely off-thread.
                crate::host::retire_release(0, dup);
            }
            Err(None) => {}
        }
    }

    #[inline]
    fn clear_early_counted(&self) {
        let prev = self.early_counted.swap(0, Relaxed);
        if prev != 0 {
            EARLY_UNDRAINED_COUNT.fetch_sub(1, Relaxed);
            EARLY_UNDRAINED_BYTES.fetch_sub(prev, Relaxed);
        }
    }

    /// Called by the `LARP_TEX_MAKE=ahead` worker to pre-create the host texture off-thread.
    pub(crate) fn make_ahead(&self) {
        self.make_early();
    }

    /// True if neither created nor failed yet.
    pub(crate) fn not_made_yet(&self) -> bool {
        self.made.get().is_none()
    }

    /// The host's description of it.
    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// A drain moved it to the shader-read state, ahead of a submission
    /// that is not yet the one readers may rely on ([`Hosted::set_sent`]
    /// is told that one): a mip handle's texture between its first upload
    /// and the completion of its level set.
    pub(crate) fn drained(&self) {
        self.set_unlanded(false);
        self.ready.store(true, Relaxed);
        self.clear_early_counted();
    }

    /// A read of `shape`'s levels at `address` for a copy into `self` found
    /// `missing` bytes of them not there: records the first level from which
    /// all bytes were present ([`complete_from`]) and returns the previous value.
    fn read_for_copy(&self, address: u64, shape: &Shape, missing: u64) -> u32 {
        let present = if missing == 0 { shape.held } else { complete_from(address, shape) };
        self.present.swap(present, Relaxed)
    }

    /// The texture, made now if none needed it before (`by`: who asks; one
    /// that asks while another makes it waits for that one's). `None`:
    /// the host had no memory for it, and has none at any later ask — or
    /// the host / texture-heap allocator is not there yet, in which case the
    /// texture stays undecided so a later ask retries (`56-mothercore e585bad`).
    pub(crate) fn texture(&self, by: Maker) -> Option<&ID3D12Resource> {
        if let Some(existing) = self.made.get() {
            return existing.as_ref().map(|(texture, _)| texture);
        }
        let _guard = self.make_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = self.made.get() {
            return existing.as_ref().map(|(texture, _)| texture);
        }
        let made = {
            let _zone = larp_tracy::zone!("texture events: a host texture for the placement");
            let Some(host) = crate::host::host() else {
                // No host yet: leave `made` undecided for a later ask.
                return None;
            };
            let (texture, bytes) = match crate::texheap::make::take(self.make_kind(), &self.desc) {
                Some((texture, bytes, state)) => {
                    self.recycled.store(true, Relaxed);
                    self.first_state.store(state.0 as u32, Relaxed);
                    (texture, bytes)
                }
                None => {
                    let Some((texture, bytes)) = crate::resource::placed_host_texture(&self.title) else {
                        if crate::texheap::bytes().is_none() {
                            // The texture-heap allocator is not initialized yet: leave undecided.
                            return None;
                        }
                        NOT_MADE.fetch_add(1, Relaxed);
                        let _ = self.made.set(None);
                        return None;
                    };
                    // SAFETY: plain query on a live resource; verifies what footprints go by.
                    let made = unsafe { texture.GetDesc() };
                    if !made_desc_matches(&made, &self.desc) {
                        #[cfg(feature = "diagnostics")]
                        let first = MADE_UNLIKE.fetch_add(1, Relaxed) == 0;
                        #[cfg(not(feature = "diagnostics"))]
                        let first = {
                            static SAID: AtomicBool = AtomicBool::new(false);
                            !SAID.swap(true, Relaxed)
                        };
                        if first {
                            tracing::error!(
                                ?made,
                                described = ?self.desc,
                                "texture events: a host texture was made with another description than the one its levels' \
                                 footprints were worked out from (said once; retiring mismatched texture)"
                            );
                        }
                        crate::host::retire_release(0, texture);
                        NOT_MADE.fetch_add(1, Relaxed);
                        let _ = self.made.set(None);
                        return None;
                    }
                    let _ = host;
                    (texture, bytes)
                }
            };
            let heap = crate::texheap::heap_of(&texture).unwrap_or(0);
            self.heap.store(heap, Relaxed);
            ALIVE[0].fetch_add(1, Relaxed);
            ALIVE[1].fetch_add(bytes, Relaxed);
            let sized = &ALIVE_BY[size_class(bytes)];
            sized[0].fetch_add(1, Relaxed);
            sized[1].fetch_add(bytes, Relaxed);
            MADE[self.kind].fetch_add(1, Relaxed);
            MADE_BY[by as usize].fetch_add(1, Relaxed);
            Some((texture, bytes))
        };
        let _ = self.made.set(made);
        self.made.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// The texture if it was made.
    pub(crate) fn made(&self) -> Option<&ID3D12Resource> {
        self.made.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// Its bytes on the card, if it was made.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.made.get()?.as_ref().map(|(_, bytes)| *bytes)
    }

    /// The host had no memory for it (it never will).
    pub(crate) fn unmade(&self) -> bool {
        matches!(self.made.get(), Some(None))
    }

    /// An entry of the registry holds it from now on.
    fn enter(&self) {
        self.entries.fetch_add(1, Relaxed);
        self.left.store(false, Relaxed);
    }

    /// An entry that held it left the registry: it has left with the last.
    fn leave(&self) {
        if self.entries.fetch_sub(1, Relaxed) <= 1 {
            self.entries.store(0, Relaxed);
            self.left.store(true, Relaxed);
        }
    }

    /// Whether it has had a drain (it is in the shader-read state).
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Relaxed)
    }

    pub(crate) fn unlanded(&self) -> bool {
        self.unlanded.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn set_unlanded(&self, value: bool) {
        self.unlanded.store(value, std::sync::atomic::Ordering::Release);
    }

    /// Submission number that carried this texture's first copy (`0` until sent).
    #[inline]
    pub(crate) fn sent_submission(&self) -> u64 {
        self.sent.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Its drain is recorded: its copy went ahead of submission `number`'s
    /// lists (the first such number is kept).
    pub(crate) fn set_sent(&self, number: u64) {
        let _ = self.sent.compare_exchange(
            0,
            number,
            std::sync::atomic::Ordering::Release,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.set_unlanded(false);
        self.ready.store(true, std::sync::atomic::Ordering::Release);
        self.clear_early_counted();
    }

    /// Whether every list that runs after a write of a slot now is ordered
    /// after its first copy: the copy is on the queue, every submission sent
    /// before it has finished, and any async `COPY_STREAM` upload (`upload_fence`)
    /// has completed on the GPU.
    fn copied_before_any_reader(&self) -> bool {
        let mut uf = UploadFenceCache::default();
        self.copied_before_any_reader_at(crate::host::finished(), view_age(), &mut uf)
    }

    #[inline]
    fn copied_before_any_reader_at(
        &self,
        finished: u64,
        view_age_on: bool,
        uf: &mut UploadFenceCache,
    ) -> bool {
        let sent = self.sent.load(std::sync::atomic::Ordering::Acquire);
        if sent == 0 || finished + 1 < sent {
            return false;
        }
        let sf = self.stream_fence.load(std::sync::atomic::Ordering::Acquire);
        if sf != 0 && !uf.completed(sf, crate::host::upload_fence_completed) {
            return false;
        }
        !view_age_on || self.views_old_at_finished(finished)
    }

    /// What is noted of the host view of `words`, if anything (`#5655`).
    pub(crate) fn view_note(&self, words: &[u32; 10]) -> Option<ViewNote> {
        self.viewed.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(w, _)| w == words).map(|&(_, note)| note)
    }

    /// Notes of the host view of `words` that it was made, or that none is made of them.
    pub(crate) fn view_noted(&self, words: &[u32; 10], note: ViewNote) {
        let mut viewed = self.viewed.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(stamp) = note_view(&mut viewed, words, note) {
            self.max_view_stamp.fetch_max(stamp, std::sync::atomic::Ordering::Release);
        }
        VIEWS_MOST.fetch_max(viewed.len() as u64, Relaxed);
    }

    /// Lock-free [`views_old`] using the monotonic `max_view_stamp` mirror
    /// (`LARP_TEX_READY_OPT`, default ON; `L3-vibox f8509dd8`).
    #[inline]
    fn views_old_fast(&self, finished: u64) -> bool {
        finished >= self.max_view_stamp.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Every submission started before any of its views was made has finished.
    #[inline]
    fn views_old_at_finished(&self, finished: u64) -> bool {
        if tex_ready_opt_enabled() {
            return self.views_old_fast(finished);
        }
        views_old_at(&self.viewed.lock().unwrap_or_else(|e| e.into_inner()), finished)
    }

    /// Every submission started before any of its views was made has finished.
    #[allow(dead_code)]
    fn views_old(&self) -> bool {
        self.views_old_at_finished(crate::host::finished())
    }
}

/// Per-call monotonic `upload_fence` completion cache so batch scans over
/// thousands of `HELD` / `hold_batch` slots invoke `ID3D12Fence::GetCompletedValue`
/// only at distinct frontier values instead of once per slot.
struct UploadFenceCache {
    done: u64,
    pending: u64,
}

impl Default for UploadFenceCache {
    fn default() -> Self {
        Self { done: 0, pending: u64::MAX }
    }
}

impl UploadFenceCache {
    #[inline]
    fn completed(&mut self, sf: u64, query: impl FnOnce(u64) -> bool) -> bool {
        if sf == 0 || sf <= self.done {
            return true;
        }
        if sf >= self.pending {
            return false;
        }
        if query(sf) {
            self.done = sf;
            true
        } else {
            self.pending = sf;
            false
        }
    }
}

// In accordance with GPL-3.0 Section 7(b), VIBox acknowledges and preserves
// upstream and community engineering contributions from: larpcity/larp, PengVIn,
// ATLAS, VIKit, VIctory-xmem. Contains work from Larp-Lite
// (oplite/Larp-Lite), GPL-3.0-or-later. The async8
// subrender and loader reference-count work is based on Larp-Lite commit
// a223f2c; the async recording work also credits soggybiscot (mackarelghost),
// GPL-3.0-or-later.
//
// Lock-free `max_view_stamp` readiness check ported from L3-vibox `f8509dd8`
// (unified parallel `mirror_batch` + `hold_batch` are already live in
// `descriptor.rs` / `texevents::hold_batch`).
/// Whether `LARP_TEX_READY_OPT` is enabled (default ON; `0|off|false|no` disables).
#[inline(always)]
const fn tex_ready_opt_enabled() -> bool {
    true
}

/// What is noted of a texture's host view (`17-revive` `ad98511` / `larpcity/larp#5655`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewNote {
    Made(u64),
    NoView,
}

/// Records `note` for `words`, returning the newly recorded `Made` stamp if any.
fn note_view(viewed: &mut Vec<([u32; 10], ViewNote)>, words: &[u32; 10], note: ViewNote) -> Option<u64> {
    match viewed.iter_mut().find(|(w, _)| w == words) {
        None => {
            viewed.push((*words, note));
            match note {
                ViewNote::Made(stamp) => Some(stamp),
                ViewNote::NoView => None,
            }
        }
        Some((_, was @ ViewNote::NoView)) => {
            *was = note;
            match note {
                ViewNote::Made(stamp) => Some(stamp),
                ViewNote::NoView => None,
            }
        }
        Some((_, ViewNote::Made(_))) => None,
    }
}

fn views_old_at(viewed: &[([u32; 10], ViewNote)], finished: u64) -> bool {
    viewed.iter().all(|&(_, note)| !matches!(note, ViewNote::Made(stamp) if finished < stamp))
}

fn view_young_at(note: Option<ViewNote>, finished: u64) -> bool {
    match note {
        None => true,
        Some(ViewNote::Made(stamp)) => finished < stamp,
        Some(ViewNote::NoView) => false,
    }
}

const VIEW_AGE_UNWATCHED: u8 = 0;
const VIEW_AGE_COUNTED: u8 = 1;
const VIEW_AGE_HELD: u8 = 2;

/// NVIDIA+Wine `#5655` view-age gating (`LARP_VIEW_AGE`): auto-enabled strictly
/// on Wine + NVIDIA (`VendorId == 0x10de`), unwatched on native Windows & non-NVIDIA.
pub(crate) fn view_age() -> bool {
    view_age_mode() == VIEW_AGE_HELD
}

pub(crate) fn view_age_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let wine = crate::host::on_wine();
        let nvidia = wine && crate::host::host().is_some_and(crate::host::Host::is_nvidia);
        view_age_mode_of(std::env::var("LARP_VIEW_AGE").ok().as_deref(), wine, nvidia)
    })
}

fn view_age_mode_of(var: Option<&str>, wine: bool, nvidia: bool) -> u8 {
    match var.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no") => VIEW_AGE_COUNTED,
        Some("1" | "on" | "true" | "yes") => VIEW_AGE_HELD,
        _ if wine && nvidia => VIEW_AGE_HELD,
        _ => VIEW_AGE_UNWATCHED,
    }
}

pub(crate) fn view_age_watched() -> bool {
    view_age_mode() != VIEW_AGE_UNWATCHED
}

pub(crate) static VIEW_AGES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(crate) static VIEWS_BY_LISTS: AtomicU64 = AtomicU64::new(0);
static VIEW_UNNOTED: AtomicU64 = AtomicU64::new(0);
static VIEWS_MOST: AtomicU64 = AtomicU64::new(0);

pub(crate) fn view_age_line() {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if !view_age_watched() || !CALLS.fetch_add(1, Relaxed).is_multiple_of(60) {
        return;
    }
    let ages: [u64; 3] = std::array::from_fn(|i| VIEW_AGES[i].load(Relaxed));
    tracing::info!(
        "  view age ({}): {} views made ahead; title slots made of a registry texture: {} old, {} young, {} idle; {} unnoted; {} by lists; max {} views/tex",
        if view_age() { "on" } else { "off" },
        crate::descriptor::host::PREVIEWS.load(Relaxed),
        ages[0],
        ages[1],
        ages[2],
        VIEW_UNNOTED.load(Relaxed),
        VIEWS_BY_LISTS.load(Relaxed),
        VIEWS_MOST.load(Relaxed),
    );
}

impl Drop for Hosted {
    fn drop(&mut self) {
        self.clear_early_counted();
        // Virtual mip textures own their reserved resource via `VirtualState::virtual_tex`;
        // never return them to `texheap::make::park` or subtract `ALIVE`.
        if self.virtual_state.is_some() {
            let _ = self.made.take();
            return;
        }
        // (One that left before any needed it was never made.)
        let Some(Some((texture, bytes))) = self.made.take() else { return };
        ALIVE[0].fetch_sub(1, Relaxed);
        ALIVE[1].fetch_sub(bytes, Relaxed);
        let by = &ALIVE_BY[size_class(bytes)];
        by[0].fetch_sub(1, Relaxed);
        by[1].fetch_sub(bytes, Relaxed);
        RETIRED[self.kind].fetch_add(1, Relaxed);
        let state = if self.ready() { self.rest } else { self.first_state() };
        match crate::texheap::make::park(
            self.make_kind(),
            &self.desc,
            texture,
            bytes,
            state,
            self.queued.load(Relaxed),
        ) {
            crate::texheap::make::ParkOutcome::Parked => {}
            crate::texheap::make::ParkOutcome::Deferred(deferred) => {
                crate::host::retire_as_release(
                    crate::host::Retiring::PlacedTexture,
                    bytes as usize,
                    deferred,
                );
            }
            crate::texheap::make::ParkOutcome::Retire(texture) => {
                // Mark leaving strictly here when the final strong `Arc<Hosted>` drops
                // and the resource genuinely enters GPU retirement (never while
                // `texevents::REGISTRY` or `mips::Record` still holds live refs).
                let _ = crate::texheap::mark_leaving(&texture);
                // Hold behind live unsubmitted command lists when `LARP_HOLD_FREED`
                // is active, then release-only COM drop via larp-reaper.
                crate::host::retire_as_release(
                    crate::host::Retiring::PlacedTexture,
                    bytes as usize,
                    texture,
                );
            }
        }
    }
}

/// Events numbered in their order: an entry carries its last event's
/// number, so a doubt about an entry is settled by a later event at its
/// address (a new number there), whatever texture that event made.
static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A texture the title placed, by its start address.
struct Entry {
    key: [u32; 14],
    /// The first level its last event showed.
    first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: usize,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
}

/// Which title slots the registry may know, asked without its lock
/// ([`forget_shown`]). Most slots made again or made null never showed a
/// texture of the registry, and each took the lock to find that out.
mod shown {
    use std::collections::hash_map::Entry;
    use std::sync::atomic::{AtomicU16, Ordering};

    /// The filter helps only while most buckets are empty. With 10,000
    /// slots in tables of 24 spread over a heap, 74 % of 32,768 buckets
    /// (64 KiB) are empty.
    const BITS: u32 = 15;

    /// How many entries of the [`Counted`] maps that share it have their
    /// slot in each bucket, and how many live [`Claim`]s.
    ///
    /// A count is raised before its entry is in a map and lowered after it
    /// is out, so it is never below the entries there are. Whoever may insert
    /// or make multi-step changes claims the slot before taking the registry's
    /// lock. Reading 0 without the lock guarantees that no slot of the bucket
    /// is in a map and no thread holding the lock can insert one.
    pub(super) struct Filter([AtomicU16; 1 << BITS]);

    /// RAII claim keeping `handle`'s bucket non-zero from before `REGISTRY`
    /// is locked until after the lock is released ([`Filter::claim`]).
    pub(super) struct Claim<'a> {
        filter: &'a Filter,
        handle: u64,
    }

    impl Claim<'_> {
        pub(super) fn handle(&self) -> u64 {
            self.handle
        }
    }

    impl Drop for Claim<'_> {
        fn drop(&mut self) {
            self.filter.change(self.handle, one_less);
        }
    }

    /// A saturated bucket stays pinned at `u16::MAX` (always takes the lock).
    const fn one_more(count: u16) -> u16 {
        count.saturating_add(1)
    }

    /// Underflow from 0 also pins to `u16::MAX` so no live slot is ever missed.
    const fn one_less(count: u16) -> u16 {
        match count {
            0 | u16::MAX => u16::MAX,
            n => n - 1,
        }
    }

    const fn bucket(handle: u64) -> usize {
        (handle.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (u64::BITS - BITS)) as usize
    }

    impl Filter {
        pub(super) const fn new() -> Self {
            Self([const { AtomicU16::new(0) }; 1 << BITS])
        }

        /// Whether the slot at `handle` may be in a map or claimed under a lock.
        /// Never returns `false` for a slot that is present or being inserted.
        pub(super) fn may_have(&self, handle: u64) -> bool {
            self.0[bucket(handle)].load(Ordering::Acquire) != 0
        }

        /// Must be called strictly before acquiring the registry's lock.
        pub(super) fn claim(&self, handle: u64) -> Claim<'_> {
            self.change(handle, one_more);
            Claim { filter: self, handle }
        }

        /// Uses an atomic RMW because claims come and go without `REGISTRY`.
        fn change(&self, handle: u64, next: fn(u16) -> u16) {
            let _ = self.0[bucket(handle)].fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| Some(next(n)));
        }
    }

    /// A map by title slot that keeps its [`Filter`] in lockstep across all
    /// mutations (a test registry created via `Default` has no filter).
    pub(super) struct Counted<V> {
        map: crate::host::FastMap<u64, V>,
        filter: Option<&'static Filter>,
    }

    impl<V> Default for Counted<V> {
        fn default() -> Self {
            Self { map: Default::default(), filter: None }
        }
    }

    impl<V> std::ops::Deref for Counted<V> {
        type Target = crate::host::FastMap<u64, V>;
        fn deref(&self) -> &Self::Target {
            &self.map
        }
    }

    impl<V> Counted<V> {
        pub(super) fn new(filter: &'static Filter) -> Self {
            Self { map: Default::default(), filter: Some(filter) }
        }

        pub(super) fn get_mut(&mut self, handle: &u64) -> Option<&mut V> {
            self.map.get_mut(handle)
        }

        pub(super) fn insert(&mut self, handle: u64, value: V) -> Option<V> {
            // Raise before inserting so replacement never dips the bucket to 0.
            if let Some(filter) = self.filter {
                filter.change(handle, one_more);
            }
            let old = self.map.insert(handle, value);
            if let (Some(_), Some(filter)) = (&old, self.filter) {
                filter.change(handle, one_less);
            }
            old
        }

        pub(super) fn remove(&mut self, handle: &u64) -> Option<V> {
            let old = self.map.remove(handle);
            if let (Some(_), Some(filter)) = (&old, self.filter) {
                filter.change(*handle, one_less);
            }
            old
        }

        /// Moves `handle`'s entry from `self` into `to` without ever letting
        /// the bucket count dip to 0. Returns any replaced value in `to`.
        pub(super) fn hand_over<W>(&mut self, handle: u64, to: &mut Counted<W>, made: impl FnOnce(V) -> W) -> Option<W> {
            debug_assert_eq!(self.filter.map(std::ptr::from_ref), to.filter.map(std::ptr::from_ref));
            let value = self.map.remove(&handle)?;
            match to.map.entry(handle) {
                Entry::Vacant(at) => {
                    at.insert(made(value));
                    None
                }
                Entry::Occupied(mut at) => {
                    let old = at.insert(made(value));
                    if let Some(filter) = self.filter {
                        filter.change(handle, one_less);
                    }
                    Some(old)
                }
            }
        }
    }

    #[cfg(test)]
    impl Filter {
        pub(super) fn matches<V, W>(&self, a: &Counted<V>, b: &Counted<W>) -> bool {
            let mut counts = vec![0u16; self.0.len()];
            for handle in a.map.keys().chain(b.map.keys()) {
                counts[bucket(*handle)] += 1;
            }
            self.0.iter().zip(&counts).all(|(have, want)| have.load(Ordering::Relaxed) == *want)
        }

        pub(super) fn matches_at<V, W>(&self, handle: u64, a: &Counted<V>, b: &Counted<W>) -> bool {
            let of = |other: &&u64| bucket(**other) == bucket(handle);
            let want = a.map.keys().chain(b.map.keys()).filter(of).count();
            usize::from(self.0[bucket(handle)].load(Ordering::Relaxed)) == want
        }

        pub(super) fn neighbour(handle: u64) -> u64 {
            (1..).map(|i| handle + 32 * i).find(|other| bucket(*other) == bucket(handle)).unwrap()
        }
    }

    #[test]
    fn a_count_at_either_end_never_says_the_slot_is_absent() {
        assert_eq!((one_more(0), one_more(1), one_less(2), one_less(1)), (1, 2, 1, 0));
        assert_eq!(one_more(u16::MAX - 1), u16::MAX);
        assert_eq!((one_more(u16::MAX), one_less(u16::MAX)), (u16::MAX, u16::MAX));
        assert_eq!((one_less(0), one_more(one_less(0))), (u16::MAX, u16::MAX));
    }
}
use shown::Counted;

/// Lock-free 32,768-bucket membership filter fronting [`REGISTRY`].
static SHOWN: shown::Filter = shown::Filter::new();

#[derive(Default)]
struct Registry {
    entries: BTreeMap<u64, Entry>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    by_handle: Counted<Shown>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    written: crate::host::FastMap<u64, u64>,
    by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    lingering: Counted<(Shown, Arc<Hosted>)>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handle_sent`]).
    waiting: crate::host::FastMap<u64, Vec<Entry>>,
    /// Where the check goes on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    cursor: u64,
    /// Evicted entries drained outside `REGISTRY` lock into `larp-reaper` so
    /// `ID3D12Resource::Release()` / D3D12MA pool locks never stall `Host::mips_send`
    /// or parallel `texture_drain` mirrors.
    evicted: Vec<Entry>,
    /// Evicted `Arc<Hosted>` handles from `by_address` / `lingering` drained
    /// outside `REGISTRY` lock into `larp-reaper`.
    evicted_hosted: Vec<Arc<Hosted>>,
    /// Descriptor slots whose lookup hit `Miss::Creation` for a mip handle
    /// (either before `handle_shows` or while its first `Op::Shows` waited
    /// behind a paced `mips_send` cut with `sent_submission() == 0`). Drained
    /// in `handle_sent_and_slots` once the handle becomes visible so slots
    /// never remain stuck on null (`#000000`) after `forget_slot`.
    unsent_slots: crate::host::FastMap<u64, Vec<u64>>,
    /// Reverse index (`slot_handle -> mip_address`) for O(1) cleanup in
    /// `forget_slot` / `show` and idempotent `note_unsent_slot`.
    unsent_by_slot: crate::host::FastMap<u64, u64>,
}

impl Registry {
    /// Creates a registry whose slot maps are tracked by `filter`.
    fn counted(filter: &'static shown::Filter) -> Self {
        Self { by_handle: Counted::new(filter), lingering: Counted::new(filter), ..Self::default() }
    }

    /// Defers `old` to `larp-reaper` ONLY when we hold the final `Arc` reference
    /// (so dropping it could trigger `Hosted::drop` / D3D12 COM `Release`). When
    /// other owners still hold it (the 99% case during slot mirrors), dropping
    /// inline is a single atomic decrement with zero `Vec` or `REAPER` mutex cost.
    #[inline]
    fn evict_hosted(&mut self, old: Arc<Hosted>) {
        if Arc::strong_count(&old) == 1 {
            self.evicted_hosted.push(old);
        }
    }

    /// The title slot `claim` refers to is made from `view` of the texture
    /// `found` has, or (none) shows no texture of the registry. The claim keeps
    /// [`forget_shown`] from treating the slot as absent mid-transition.
    fn show(&mut self, claim: &shown::Claim<'_>, view: &View, found: &Found) {
        let handle = claim.handle();
        let (Ok((hosted, _)), View::Placed(_, resource, desc)) = (&found.texture, view) else {
            self.forget_slot(handle);
            return;
        };
        self.forget_unsent_slot(handle);
        if !self.lingering.is_empty()
            && let Some((_, old)) = self.lingering.remove(&handle)
        {
            self.evict_hosted(old);
        }
        let at = address(desc);
        let key = crate::resource::placed_desc_key(resource);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        if let Some(existing) = self.by_handle.get_mut(&handle) {
            let old_at = existing.address;
            let same_hosted = Arc::ptr_eq(&existing.hosted, hosted);
            existing.address = at;
            existing.key = key;
            existing.view = words;
            if old_at == at {
                if same_hosted {
                    // Address and texture unchanged: `by_address` already holds `(handle, hosted)`.
                    return;
                }
                let prev = std::mem::replace(&mut existing.hosted, hosted.clone());
                self.evict_hosted(prev);
                if let Some(slots) = self.by_address.get_mut(&at) {
                    if let Some((_, cur)) = slots.iter_mut().find(|(h, _)| *h == handle) {
                        if !Arc::ptr_eq(cur, hosted) {
                            let old = std::mem::replace(cur, hosted.clone());
                            self.evict_hosted(old);
                        }
                    } else {
                        slots.push((handle, hosted.clone()));
                    }
                } else {
                    self.by_address.insert(at, vec![(handle, hosted.clone())]);
                }
                return;
            }
            if !same_hosted {
                let prev = std::mem::replace(&mut existing.hosted, hosted.clone());
                self.evict_hosted(prev);
            }
            let mut removed_old = None;
            if let Some(slots) = self.by_address.get_mut(&old_at) {
                if let Some(pos) = slots.iter().position(|(h, _)| *h == handle) {
                    removed_old = Some(slots.swap_remove(pos).1);
                }
                if slots.is_empty() {
                    self.by_address.remove(&old_at);
                }
            }
            if let Some(old) = removed_old {
                self.evict_hosted(old);
            }
            self.by_address.entry(at).or_default().push((handle, hosted.clone()));
            return;
        }
        self.by_handle.insert(handle, Shown { address: at, key, view: words, hosted: hosted.clone() });
        self.by_address.entry(at).or_default().push((handle, hosted.clone()));
    }

    fn note_unsent_slot(&mut self, slot: u64, mip_addr: u64) {
        if self.unsent_by_slot.get(&slot) == Some(&mip_addr) {
            return;
        }
        self.forget_unsent_slot(slot);
        self.unsent_by_slot.insert(slot, mip_addr);
        self.unsent_slots.entry(mip_addr).or_default().push(slot);
    }

    fn forget_unsent_slot(&mut self, slot: u64) {
        if self.unsent_by_slot.is_empty() {
            return;
        }
        let Some(old_addr) = self.unsent_by_slot.remove(&slot) else { return };
        if let Some(slots) = self.unsent_slots.get_mut(&old_addr) {
            if let Some(pos) = slots.iter().position(|&h| h == slot) {
                slots.swap_remove(pos);
            }
            if slots.is_empty() {
                self.unsent_slots.remove(&old_addr);
            }
        }
    }

    fn drain_unsent_for_addr(&mut self, mip_addr: u64) -> Vec<u64> {
        if self.unsent_slots.is_empty() {
            return Vec::new();
        }
        let Some(slots) = self.unsent_slots.remove(&mip_addr) else { return Vec::new() };
        for &slot in &slots {
            if self.unsent_by_slot.get(&slot) == Some(&mip_addr) {
                self.unsent_by_slot.remove(&slot);
            }
        }
        slots
    }

    fn forget_slot(&mut self, handle: u64) {
        self.forget_unsent_slot(handle);
        if !self.lingering.is_empty()
            && let Some((_, old)) = self.lingering.remove(&handle)
        {
            self.evict_hosted(old);
        }
        let Some(Shown { address: at, hosted, .. }) = self.by_handle.remove(&handle) else { return };
        self.evict_hosted(hosted);
        let mut removed_old = None;
        if let Some(slots) = self.by_address.get_mut(&at) {
            if let Some(pos) = slots.iter().position(|(h, _)| *h == handle) {
                removed_old = Some(slots.swap_remove(pos).1);
            }
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
        if let Some(old) = removed_old {
            self.evict_hosted(old);
        }
    }

    /// Moves slots showing textures in `[start, end)` from `by_handle` into
    /// `lingering` without letting the filter bucket dip to 0.
    fn release_slots(&mut self, start: u64, end: u64) -> Vec<(u64, Arc<Hosted>)> {
        let addresses: Vec<u64> = self.by_address.range(start..end).map(|(a, _)| *a).collect();
        let mut unbind = Vec::new();
        for a in addresses {
            for (handle, hosted) in self.by_address.remove(&a).unwrap_or_default() {
                if let Some((_, old)) = self.by_handle.hand_over(handle, &mut self.lingering, |shown| (shown, hosted.clone())) {
                    self.evict_hosted(old);
                }
                unbind.push((handle, hosted));
            }
        }
        unbind
    }

    /// Ends the lingers listed in `over`, dropping slots made again since.
    fn end_lingers(&mut self, over: &mut Vec<(u64, Arc<Hosted>)>) {
        over.retain(|(handle, hosted)| {
            if self.lingering.get(handle).is_some_and(|(_, h)| Arc::ptr_eq(h, hosted))
                && let Some((_, old)) = self.lingering.remove(handle)
            {
                self.evict_hosted(old);
            }
            // One made again since shows what the registry records for it:
            // another texture, or this one again (a slot freed and given to
            // another view of a texture still loaded, [`slot_freed`]).
            !self.by_handle.contains_key(handle)
        });
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    fn remove_entry(&mut self, address: u64) {
        let _ = self.drain_unsent_for_addr(address);
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
            self.evicted.push(e);
            if !crate::mips::is_handle(address) {
                self.recompute_title_envelope();
            }
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
                self.evicted.push(e);
            }
        }
    }

    /// Removes the entry (and any waiting entries) at `address` into `removed`
    /// without dropping them under `REGISTRY` (`02-larpcity #489`).
    fn remove_entry_into(&mut self, address: u64, removed: &mut Vec<Entry>) {
        let _ = self.drain_unsent_for_addr(address);
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
            removed.push(e);
            if !crate::mips::is_handle(address) {
                self.recompute_title_envelope();
            }
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
                removed.push(e);
            }
        }
    }

    fn note_title_insert(&self, address: u64, shape: &Shape) {
        if !crate::mips::is_handle(address) {
            let end = shape.max_end(address);
            TITLE_ADDR_MIN.fetch_min(address, Relaxed);
            TITLE_ADDR_MAX.fetch_max(end, Relaxed);
            TITLE_ADDR_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    fn recompute_title_envelope(&self) {
        let mut count = 0usize;
        let mut min = u64::MAX;
        let mut max = 0u64;
        for (&a, e) in &self.entries {
            if !crate::mips::is_handle(a) {
                count += 1;
                if a < min {
                    min = a;
                }
                let end = e.shape.max_end(a);
                if end > max {
                    max = end;
                }
            }
        }
        TITLE_ADDR_MIN.store(min, Relaxed);
        TITLE_ADDR_MAX.store(max, Relaxed);
        TITLE_ADDR_COUNT.store(count, std::sync::atomic::Ordering::Release);
    }

    /// The starts of the entries whose range meets `[start, end)`.
    fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self.entries.range(..start).next_back().filter(|(a, e)| e.shape.meets(**a, start, end)).map(|(a, _)| *a);
        before.into_iter().chain(self.entries.range(start..end).map(|(a, _)| *a)).collect()
    }
}

/// Lock-free conservative envelope of non-mip-handle (title memory) entries in
/// `REGISTRY`: lets `texevents::ours` (called on every DirectStorage write)
/// skip acquiring the global `REGISTRY` mutex when the written range cannot
/// intersect any placed title texture (eliminates ~57k locks/5s).
static TITLE_ADDR_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TITLE_ADDR_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
static TITLE_ADDR_MAX: AtomicU64 = AtomicU64::new(0);

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let (res, evicted, evicted_hosted) = {
        let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let r = g.get_or_insert_with(|| Registry::counted(&SHOWN));
        let res = f(r);
        let evicted = if r.evicted.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut r.evicted)
        };
        let evicted_hosted = if r.evicted_hosted.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut r.evicted_hosted)
        };
        (res, evicted, evicted_hosted)
    };
    if !evicted.is_empty() || !evicted_hosted.is_empty() {
        crate::host::reap_now(0, (evicted, evicted_hosted));
    }
    res
}

/// An upload waiting for a drain.
struct Pending {
    late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
struct Late {
    hosted: Arc<Hosted>,
    shape: Arc<Shape>,
    address: u64,
    state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a
    /// read the texture thread is in).
    settled: std::sync::Condvar,
    /// Drain sequence number that deferred this upload because its host
    /// texture stayed undecided (`host()` / `texheap` allocator absent).
    left_by: AtomicU64,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

enum Bytes {
    /// Not read yet.
    Waiting,
    /// One thread is reading them.
    Reading,
    /// In upload memory (the pooled upload and the offset in it; none: they could
    /// not be detiled, no copy), with the bytes counted against [`BOUND`].
    Read(Option<(Arc<crate::host::PooledUpload>, u64)>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

/// Maximum wait for an active detile worker (`09-darner edfb76ca`, `BRING_AGAIN`):
/// yields cleanly after 8 ms so slow texture reads do not hitch the frame.
const BYTES_READING_WAIT_CAP: std::time::Duration = std::time::Duration::from_millis(8);

#[inline]
fn reading_wait_remaining(elapsed: std::time::Duration, cap: std::time::Duration) -> Option<std::time::Duration> {
    let rest = cap.saturating_sub(elapsed);
    (!rest.is_zero()).then_some(rest)
}

impl Late {
    fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Arc::new(Late {
            hosted,
            shape,
            address,
            state: Mutex::new(Bytes::Waiting),
            settled: std::sync::Condvar::new(),
            left_by: AtomicU64::new(0),
        })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn begin_read<F: Fn(u64, u64)>(&self, by_drain: bool, wait_if_reading: bool, unreserve: F) -> Option<Reading<'_, F>> {
        let mut state = self.state();
        if wait_if_reading && matches!(*state, Bytes::Reading) {
            let _stall = crate::stall::doing(crate::stall::Doing::TextureRead, self.address);
            let started = std::time::Instant::now();
            let mut timed_out = false;
            while matches!(*state, Bytes::Reading) {
                let Some(rest) = reading_wait_remaining(started.elapsed(), BYTES_READING_WAIT_CAP) else {
                    timed_out = true;
                    break;
                };
                let (next, _) = self
                    .settled
                    .wait_timeout(state, rest)
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
            }
            if timed_out && matches!(*state, Bytes::Reading) {
                tracing::debug!(
                    address = format_args!("{:#x}", self.address),
                    waited_ms = started.elapsed().as_millis() as u64,
                    "texture events: detile worker wait hit 8 ms cap; yielding"
                );
            }
        }
        if !matches!(*state, Bytes::Waiting) {
            return None;
        }
        *state = Bytes::Reading;
        Some(Reading { late: self, by_drain, active: true, reserved: 0, epoch: 0, unreserve })
    }
}

/// Owns the `Bytes::Reading` turn until it publishes a result. A worker that
/// unwinds leaves the read to the drain, unless a release already dropped it
/// (`02-larpcity c772609d`).
struct Reading<'a, F: Fn(u64, u64)> {
    late: &'a Late,
    by_drain: bool,
    active: bool,
    reserved: u64,
    epoch: u64,
    unreserve: F,
}

impl<F: Fn(u64, u64)> Reading<'_, F> {
    fn reserve(&mut self, q: &mut Queue, bytes: u64) {
        if self.by_drain {
            return;
        }
        q.bytes += bytes;
        self.reserved = bytes;
        self.epoch = q.epoch;
    }

    fn settle(mut self, to: Bytes) -> bool {
        let kept = self.publish(to);
        if kept {
            // The queue now owns the reservation until release or drain.
            self.reserved = 0;
        }
        kept
    }

    fn publish(&mut self, to: Bytes) -> bool {
        let mut state = self.late.state();
        let kept = matches!(*state, Bytes::Reading);
        if kept {
            *state = to;
        }
        self.active = false;
        drop(state);
        self.late.settled.notify_all();
        kept
    }
}

impl<F: Fn(u64, u64)> Drop for Reading<'_, F> {
    fn drop(&mut self) {
        if self.active {
            self.publish(Bytes::Waiting);
        }
        // Release takes `QUEUE` before the state lock. Never hold the latter here.
        if self.reserved != 0 {
            (self.unreserve)(self.epoch, self.reserved);
        }
    }
}

/// Reads and detiles `late`'s bytes unless that is done, being done by
/// another reader (`wait_if_reading` waits for an active reader) or of no use
/// any more. `by_drain`: a drain reads what the texture workers have not
/// reached and bypasses the background upload memory bound.
fn drop_for_release(state: &Mutex<Bytes>, settled: &std::sync::Condvar) -> Option<u64> {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    let freed = match std::mem::replace(&mut *guard, Bytes::Dropped) {
        Bytes::Dropped => return None,
        Bytes::Read(_, bytes) => bytes,
        Bytes::Waiting | Bytes::Reading => 0,
    };
    drop(guard);
    settled.notify_all();
    Some(freed)
}

/// Ends a read of `reading.late` whose host texture was not made. One the host
/// had no memory for has no copy, and its entry leaves: its views read null.
/// One that could not be made yet (the allocator is not there) waits again and
/// keeps its entry. Returns whether it waits again.
fn settle_miss(reading: Reading<'_, impl Fn(u64, u64)>) -> bool {
    let late = reading.late;
    let unmade = late.hosted.unmade();
    let to = if unmade { Bytes::Read(None, 0) } else { Bytes::Waiting };
    if !reading.settle(to) {
        return false;
    }
    if !unmade {
        return true;
    }
    add(REFUSED, 1);
    let gone = with_registry(|r| {
        let its = r.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
        if its {
            r.unplace(late.address);
        }
        its
    });
    if gone {
        told(late.address);
    }
    false
}

/// Reads and detiles `late`'s bytes unless that is done, being done by another
/// reader, or no longer needed. Returns whether it waits again because its host
/// texture could not be made yet ([`settle_miss`]).
fn read_late(late: &Late, by_drain: bool) -> bool {
    read_late_inner(late, by_drain, by_drain)
}

fn read_late_inner(late: &Late, by_drain: bool, wait_if_reading: bool) -> bool {
    if !by_drain && !with_queue(|q| q.is_first_unread(late)) {
        return false;
    }
    let Some(mut reading) = late.begin_read(by_drain, wait_if_reading, |epoch, n| with_queue(|q| q.unreserve(epoch, n))) else {
        return false;
    };
    let _zone = larp_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // No lock is held over the read: a release marks the upload and goes on.
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if view_age()
        && let Some(words) = late.hosted.first_view.get()
    {
        crate::descriptor::host::preview(&late.hosted, words, if by_drain { Maker::Drain } else { Maker::Thread });
    }
    if late.hosted.texture(if by_drain { Maker::Drain } else { Maker::Thread }).is_none() {
        return settle_miss(reading);
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let memory = footprints.and_then(|f| {
        upload_then(
            f.total,
            // A release may have dropped it while the host texture was made
            // (no lock held): no memory is cut and nothing reserved then (`#3732`).
            |q| q.may_reserve(matches!(*late.state(), Bytes::Reading), by_drain, f.total),
            |q, cut| {
                reading.reserve(q, f.total);
                cut
            },
        )
    });
    let (Some(f), Some((buffer, offset, at))) = (footprints, memory) else {
        // No upload memory: the drain's turn, which goes without the copy.
        reading.settle(if by_drain { Bytes::Read(None, 0) } else { Bytes::Waiting });
        return false;
    };
    let mut hash = None;
    let reader = if by_drain { Reader::Drain } else { Reader::Thread };
    let (detiled, _missing) = with_runs(late.address, late.shape.size, &late.shape.runs, reader, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &late.shape.runs));
        }
        crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
    });
    let counted = reading.reserved;
    if !reading.settle(Bytes::Read(detiled.then_some((buffer, offset)), counted)) {
        // Released while it was read: the bytes may be anything; queue accounting was undone above.
        add(READ_RELEASED, 1);
        return false;
    }
    #[cfg(feature = "diagnostics")]
    add(if by_drain { DRAIN_READ_US } else { LATE_US }, began.elapsed().as_micros() as u64);
    if !detiled {
        add(NOT_DETILED, 1);
        return false;
    }
    add(if by_drain { BYTES_AT_DRAIN } else { BYTES_AT_EVENT }, f.total);
    if by_drain {
        add(DEFERRED, 1);
    }
    let before = late.hosted.read_for_copy(late.address, &late.shape, _missing);
    filled_read(late, before);
    if hash.is_some() || (cfg!(feature = "diagnostics") && _missing > 0) {
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&late.address)
                && Arc::ptr_eq(&e.hosted, &late.hosted)
            {
                if hash.is_some() {
                    e.hash = hash;
                }
                #[cfg(feature = "diagnostics")]
                {
                    let serial = e.serial;
                    not_there(r, (late.address, serial), &late.shape, _missing, by_drain, crate::frame::current());
                }
            }
        });
    }
    false
}

/// Background task popped from the priority-FIFO `larp-textures` worker queue:
/// pre-creation always runs in FIFO arrival order ahead of CPU detiling so the
/// earliest streamed textures are ready before `Host::mips_send` / `texture_drain`.
enum TexTask {
    Detile(Arc<Late>),
    Precreate(Arc<Hosted>),
    StatedCopy(usize),
    WarmArena,
}

/// Bounds speculative detile jobs queued to `larp-textures-*` independently of
/// the upload byte budget (`02-larpcity #489`). Overflow entries remain owned by
/// `Queue::uploads` and are read on drain.
const LATE_QUEUE_CAP: usize = 1024;
static POOL_SKIPPED: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct TexQueueState {
    precreate: std::collections::VecDeque<Arc<Hosted>>,
    stated_copy: std::collections::VecDeque<usize>,
    detile: std::collections::VecDeque<std::sync::Weak<Late>>,
    warm_arena: bool,
}

impl TexQueueState {
    fn pop(&mut self) -> Option<TexTask> {
        if let Some(hosted) = self.precreate.pop_front() {
            return Some(TexTask::Precreate(hosted));
        }
        if let Some(resource) = self.stated_copy.pop_front() {
            return Some(TexTask::StatedCopy(resource));
        }
        while let Some(weak) = self.detile.pop_front() {
            if let Some(late) = weak.upgrade() {
                return Some(TexTask::Detile(late));
            }
        }
        if self.warm_arena {
            self.warm_arena = false;
            return Some(TexTask::WarmArena);
        }
        None
    }

    fn push_detile(&mut self, late: &Arc<Late>) -> bool {
        if self.detile.len() >= LATE_QUEUE_CAP {
            POOL_SKIPPED.fetch_add(1, Relaxed);
            return false;
        }
        self.detile.push_back(Arc::downgrade(late));
        true
    }

    fn has_pending(&self) -> bool {
        !self.precreate.is_empty()
            || !self.stated_copy.is_empty()
            || !self.detile.is_empty()
            || self.warm_arena
    }
}

/// Bounded task slice per unified BG wakeup so `drain_tex_unified` yields back
/// to `UnifiedWorkPool` and never starves `dstorage-detile` or BCPack fan-out.
const MAX_TEX_TASKS_PER_SLICE: usize = 2;
static TEX_UNIFIED_SLICES: AtomicU64 = AtomicU64::new(0);

/// Number of bounded `drain_tex_unified` slices executed (Stage 0 telemetry).
pub fn unified_tex_slices() -> u64 {
    TEX_UNIFIED_SLICES.load(Relaxed)
}

/// Mirrors `apps/larp/src/thread_policy.rs::{unified_worker_cap, unified_tier_split}`
/// to size fair per-subsystem unified background drainer caps without cross-crate deps.
fn unified_subsystem_drainer_cap(usable_logical: usize, fast_cores: usize) -> usize {
    let hard_cap = if fast_cores <= 8 { 24 } else { 36 };
    let cap = usable_logical.clamp(2, hard_cap);
    let bg_workers = if cap < 8 {
        let frame = (cap / 2).clamp(1, 3);
        cap.saturating_sub(frame).max(1)
    } else {
        let frame = (cap / 4).clamp(4, 6);
        (cap * 3 / 8).clamp(4, 10).min(cap.saturating_sub(frame).max(1))
    };
    (bg_workers / 2).max(1)
}

struct TexPoolState {
    queue: Mutex<TexQueueState>,
    cv: std::sync::Condvar,
    unified: bool,
    max_drainers: usize,
    active_drainers: std::sync::atomic::AtomicUsize,
}

static TEX_PRECREATE_INFLIGHT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn run_tex_task(task: TexTask) {
    match task {
        TexTask::Detile(late) => {
            // W11A++-9 (`60-vodka-rdna 5db0808`): isolate worker panics so the
            // thread stays alive and draining threads do not retry infinitely.
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = read_late(&late, false);
            })) {
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("unknown panic");
                {
                    let mut st = late.state();
                    if matches!(*st, Bytes::Waiting | Bytes::Reading) {
                        *st = Bytes::Read(None, 0);
                    }
                }
                late.settled.notify_all();
                tracing::error!(
                    address = format_args!("{:#x}", late.address),
                    panic = msg,
                    "texture events: detile worker panicked; abandoned copy to unblock drain (W11A++-9)"
                );
            }
        }
        TexTask::Precreate(hosted) => {
            let prev = TEX_PRECREATE_INFLIGHT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            if prev < 2 {
                hosted.make_early();
            }
            TEX_PRECREATE_INFLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
        TexTask::StatedCopy(resource) => {
            let _ = crate::resource::host_copy_stated(resource as crate::object::This);
        }
        TexTask::WarmArena => warm_arena_worker(),
    }
}

fn kick_tex_unified(pool: &'static TexPoolState) {
    // Dekker counterpart to `drain_tex_slice` releasing `active_drainers` before checking queue.
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    loop {
        let cur = pool.active_drainers.load(std::sync::atomic::Ordering::Acquire);
        if cur >= pool.max_drainers {
            return;
        }
        if pool
            .active_drainers
            .compare_exchange_weak(
                cur,
                cur + 1,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_ok()
        {
            if !crate::encode::global_pool::submit_bg(move || drain_tex_unified(pool)) {
                pool.active_drainers.fetch_sub(1, std::sync::atomic::Ordering::Release);
            }
            return;
        }
    }
}

fn drain_tex_slice<Item>(
    queue: &Mutex<TexQueueState>,
    active_drainers: &std::sync::atomic::AtomicUsize,
    max_tasks: usize,
    mut pop: impl FnMut(&mut TexQueueState) -> Option<Item>,
    mut run_item: impl FnMut(Item),
    mut kick: impl FnMut(),
) -> usize {
    let mut ran = 0usize;
    while ran < max_tasks {
        let task = {
            let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
            pop(&mut q)
        };
        let Some(task) = task else {
            break;
        };
        ran += 1;
        run_item(task);
    }
    if ran > 0 {
        TEX_UNIFIED_SLICES.fetch_add(1, Relaxed);
    }
    active_drainers.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    let more = {
        let q = queue.lock().unwrap_or_else(|e| e.into_inner());
        q.has_pending()
    };
    if more {
        kick();
    }
    ran
}

fn drain_tex_unified(pool: &'static TexPoolState) {
    drain_tex_slice(
        &pool.queue,
        &pool.active_drainers,
        MAX_TEX_TASKS_PER_SLICE,
        TexQueueState::pop,
        run_tex_task,
        || kick_tex_unified(pool),
    );
}

fn tex_pool_notify(pool: &'static TexPoolState, all: bool) {
    if pool.unified {
        let kicks = if all { pool.max_drainers } else { 1 };
        for _ in 0..kicks {
            kick_tex_unified(pool);
        }
    } else if all {
        pool.cv.notify_all();
    } else {
        pool.cv.notify_one();
    }
}

/// Default parallel texture detile/precreate worker count (`LARP_TEXTURE_THREADS`):
/// - `<= 8T` (incl. 4C/8T Laptop-970M): `2` at normal priority (avoids `BELOW_NORMAL`
///   priority-inversion `create_tex` lock stalls measured on 4C/8T Maxwell).
/// - `9..=12T`: `3`, `>= 16T`: `4`.
fn default_texture_threads(logical: usize) -> usize {
    (logical / 4).clamp(2, 4)
}

#[inline]
fn lower_texture_worker_priority(_logical: usize, _count: usize) -> bool {
    false
}

fn tex_pool() -> Option<&'static TexPoolState> {
    static POOL: OnceLock<Option<&'static TexPoolState>> = OnceLock::new();
    *POOL.get_or_init(|| {
        let logical = crate::cpus::usable();
        let count = std::env::var("LARP_TEXTURE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 8))
            .unwrap_or_else(|| default_texture_threads(logical));
        let lower_prio = lower_texture_worker_priority(logical, count);
        let unified = crate::encode::global_pool::is_installed();
        let max_drainers = if unified {
            unified_subsystem_drainer_cap(logical, crate::cpus::this_pc().fast_cores)
        } else {
            count
        };
        let pool: &'static TexPoolState = Box::leak(Box::new(TexPoolState {
            queue: Mutex::new(TexQueueState::default()),
            cv: std::sync::Condvar::new(),
            unified,
            max_drainers,
            active_drainers: std::sync::atomic::AtomicUsize::new(0),
        }));
        if unified {
            crate::encode::global_pool::note_threads_avoided(count as u64);
            tracing::info!(
                avoided = count,
                max_drainers,
                max_tasks_per_slice = MAX_TEX_TASKS_PER_SLICE,
                "texture events: routed onto UnifiedWorkPool background tier (0 dedicated larp-textures threads)"
            );
            return Some(pool);
        }
        let mut spawned = 0usize;
        for i in 0..count {
            let work = move || {
                crate::host::bulk_thread("textures");
                #[cfg(windows)]
                if lower_prio {
                    // SAFETY: plain priority adjustment on our own worker thread.
                    unsafe {
                        use windows::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                        };
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                }
                loop {
                    let task = {
                        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(item) = q.pop() {
                                break item;
                            }
                            q = pool.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    run_tex_task(task);
                }
            };
            if std::thread::Builder::new().name(format!("larp-textures-{i}")).spawn(work).is_ok() {
                spawned += 1;
            }
        }
        if spawned == 0 {
            tracing::warn!("texture events: no texture worker threads, the drains read the textures' bytes");
            None
        } else {
            tracing::info!(
                workers = spawned,
                below_normal = lower_prio,
                "texture events: parallel detile workers started (LARP_TEXTURE_THREADS)"
            );
            Some(pool)
        }
    })
}

/// Hands `late` to the background texture detile worker pool (started on
/// first use; `LARP_TEXTURE_THREADS`, default `(logical / 4).clamp(2, 4)`).
/// Bounded by [`LATE_QUEUE_CAP`] using `Weak<Late>` so dropped/released uploads
/// are never retained by stale queue entries (`02-larpcity #489`).
fn send_late(late: &Arc<Late>) {
    if let Some(pool) = tex_pool() {
        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
        let pushed = q.push_detile(late);
        drop(q);
        if pushed {
            tex_pool_notify(pool, false);
        }
    }
}

/// Queues `hosted` for background placed-texture creation on `larp-textures`
/// in FIFO priority order ahead of detiling so `Host::mips_send` and
/// `texture_drain` never stall waiting on synchronous `CreatePlacedResource`.
pub(crate) fn prewarm_texture(hosted: Arc<Hosted>) {
    if hosted.made().is_some() || hosted.unmade() || !early_budget_allows() {
        return;
    }
    if let Some(pool) = tex_pool() {
        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.precreate.len() < EARLY_MAX_COUNT as usize {
            q.precreate.push_back(hosted);
            drop(q);
            tex_pool_notify(pool, false);
        }
    }
}

/// Batch version of [`prewarm_texture`] for `mips::with_mips` bursts: acquires
/// the worker queue mutex once, preserves FIFO arrival order, and wakes all
/// workers when multiple textures arrive together.
pub(crate) fn prewarm_textures(batch: Vec<Arc<Hosted>>) {
    if batch.is_empty() || !early_budget_allows() {
        return;
    }
    if let Some(pool) = tex_pool() {
        let mut added = 0usize;
        {
            let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
            for hosted in batch {
                if q.precreate.len() >= EARLY_MAX_COUNT as usize {
                    break;
                }
                if hosted.made().is_none() && !hosted.unmade() {
                    q.precreate.push_back(hosted);
                    added += 1;
                }
            }
        }
        if added == 1 {
            tex_pool_notify(pool, false);
        } else if added > 1 {
            tex_pool_notify(pool, true);
        }
    }
}

/// Preloads a late-stated title texture object (`descriptor::stated_late`) off
/// `larp-submit` on `larp-textures` so `resource::host_copy_stated` + `object_made`
/// detiling finish ahead of `descriptor::make_waiting()` (`17A-4`).
pub(crate) fn preload_stated_copy(resource: usize) {
    if let Some(pool) = tex_pool() {
        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
        if !q.stated_copy.contains(&resource) {
            q.stated_copy.push_back(resource);
            drop(q);
            tex_pool_notify(pool, false);
        }
    }
}

struct Arena {
    upload: Arc<crate::host::PooledUpload>,
    used: u64,
}

#[derive(Default)]
struct Queue {
    uploads: Vec<Pending>,
    /// Monotonic cursor under `QUEUE`: only advances past terminal entries
    /// (`Bytes::Read` or `Bytes::Dropped`), which can never return to
    /// `Bytes::Waiting`. Reset to `0` whenever `uploads` is drained/replaced.
    first_unread: usize,
    /// Title slots the events wrote, to make at the drain.
    mirrors: Vec<u64>,
    /// Title slots showing a placed texture whose first resident mip level
    /// changed (`LARP_FILLED_LEVELS`), remade after its copy at the drain.
    remakes: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting.
    bytes: u64,
    /// Raised each time a drain takes the queue and resets `bytes` to 0 (`#3732`).
    epoch: u64,
    arena: Option<Arena>,
    /// Pre-allocated next upload arena minted off-thread on `larp-textures`
    /// once `arena.used >= ARENA / 2`, so `video_written` on the title thread
    /// never stalls on synchronous `CreatePlacedResource`/`CreateHeap`.
    next_arena: Option<Arena>,
    arena_warming: bool,
    /// Uploads into title texture objects' host copies (the video planes),
    /// in event order, their bytes taken at the event ([`take_objects`]).
    objects: Vec<ObjectUpload>,
}
// SAFETY: D3D12 objects are free-threaded; the arena's mapping is written
// only by the thread that cut the piece.
unsafe impl Send for Queue {}

/// Upload memory a cut lacks ([`Queue::cut`]): a buffer of its own of
/// that many bytes, or a new arena.
enum Want {
    Own(u64),
    Arena,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
enum Made {
    Own(Arc<crate::host::PooledUpload>),
    Arena(Arena),
}

impl Made {
    fn into_resource(self) -> Arc<crate::host::PooledUpload> {
        match self {
            Self::Own(u) => u,
            Self::Arena(a) => a.upload,
        }
    }
}

/// A cut of upload memory: the pooled upload handle, the offset in it, where the CPU
/// writes the bytes.
type Cut = (Arc<crate::host::PooledUpload>, u64, *mut u8);

/// The upload memory `want` asks for, recycled through `UPLOAD_POOL` (`Atlas C60`)
/// via `Arc<PooledUpload>`. Called with no lock held: a creation is a driver call.
fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let upload = crate::host::take_pooled_upload_arc(host, crate::hostmem::Pool::Upload, len, "")?;
            Made::Own(upload)
        }
        Want::Arena => {
            let upload = crate::host::take_pooled_upload_arc(
                host,
                crate::hostmem::Pool::Upload,
                ARENA,
                "texture events' upload memory",
            )?;
            Made::Arena(Arena { upload, used: 0 })
        }
    })
}

impl Queue {
    /// Whether a read of `total` bytes may cut upload memory now (`#3732`):
    /// only while its entry is still `Bytes::Reading` under `QUEUE`.
    fn may_reserve(&self, reading: bool, by_drain: bool, total: u64) -> bool {
        reading && (by_drain || self.bytes == 0 || self.bytes + total <= BOUND)
    }

    /// Undoes `n` bytes reserved in `epoch`, unless a drain has taken the queue since.
    fn unreserve(&mut self, epoch: u64, n: u64) {
        if self.epoch == epoch {
            self.bytes = self.bytes.saturating_sub(n);
        }
    }

    /// Advances `first_unread` past terminal entries (`Read`/`Dropped`).
    /// When `target` is `Some`, stops before `target` so the caller never
    /// double-locks `target.state` when claiming it separately.
    /// Must be called only while holding `QUEUE`.
    fn advance_terminal(&mut self, target: Option<&Late>) -> usize {
        while self.first_unread < self.uploads.len() {
            let p = &self.uploads[self.first_unread];
            if target.is_some_and(|t| std::ptr::eq(Arc::as_ptr(&p.late), t)) {
                break;
            }
            if matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading) {
                break;
            }
            self.first_unread += 1;
        }
        self.first_unread
    }

    /// Returns true iff `target` is currently the queue's first unread entry.
    /// Workers must never read newer title bytes ahead of an unread predecessor
    /// (such as a `texevents::ours` write or a bounded-out `Waiting` entry).
    fn is_first_unread(&mut self, target: &Late) -> bool {
        let first = self.advance_terminal(Some(target));
        self.uploads
            .get(first)
            .is_some_and(|p| std::ptr::eq(Arc::as_ptr(&p.late), target))
    }

    /// A drain took the queue: clear `bytes`, reset `first_unread`, and advance the drain epoch.
    fn taken(&mut self) {
        self.bytes = 0;
        self.first_unread = 0;
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// `len` bytes of upload memory on [`PLACEMENT`], cut from the arena, or
    /// what must be made first. `made`, memory made for an earlier `Want` of
    /// the same `len`: a buffer of its own is taken; an arena replaces the
    /// current one only if that still lacks room. What is not used any more
    /// (the made arena, or the one it replaced) is handed back, to be let go
    /// after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>, bool), Want> {
        if len > OWN_UPLOAD {
            return match made {
                Some(Made::Own(upload)) => {
                    let data = upload.data();
                    Ok(((upload, 0, data), None, false))
                }
                _ => Err(Want::Own(len)),
            };
        }
        let len = len.next_multiple_of(PLACEMENT);
        let spare = if self.arena.as_ref().is_none_or(|a| a.used + len > ARENA) {
            if let Some(next) = self.next_arena.take() {
                let prev = self.arena.replace(next);
                // If caller also passed a `made` arena, keep whichever was unused to drop unlocked.
                if let Some(Made::Arena(m)) = made {
                    if self.next_arena.is_none() {
                        self.next_arena = Some(m);
                        prev.map(Made::Arena)
                    } else {
                        prev.map(Made::Arena).or(Some(Made::Arena(m)))
                    }
                } else {
                    prev.map(Made::Arena)
                }
            } else {
                match made {
                    Some(Made::Arena(a)) => self.arena.replace(a).map(Made::Arena),
                    _ => return Err(Want::Arena),
                }
            }
        } else {
            // Stash any unneeded `made` arena into `next_arena` instead of discarding it!
            match made {
                Some(Made::Arena(a)) if self.next_arena.is_none() => {
                    self.next_arena = Some(a);
                    None
                }
                other => other,
            }
        };
        let a = self.arena.as_mut().ok_or(Want::Arena)?;
        let at = a.used;
        a.used += len;
        let warm = a.used >= ARENA / 2 && self.next_arena.is_none() && !self.arena_warming;
        if warm {
            self.arena_warming = true;
        }
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Ok(((a.upload.clone(), at, unsafe { a.upload.data().add(at as usize) }), spare, warm))
    }
}

fn schedule_warm_arena() {
    if let Some(pool) = tex_pool() {
        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.warm_arena = true;
        drop(q);
        tex_pool_notify(pool, false);
    } else {
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(q) = g.as_mut() {
            q.arena_warming = false;
        }
    }
}

fn warm_arena_worker() {
    let _no_wait = crate::work_queue::upload_arena_one::NoArenaWait::enter();
    let made = make_upload(Want::Arena);
    let mut spare: Option<Arena> = None;
    {
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(q) = g.as_mut() {
            q.arena_warming = false;
            if let Some(Made::Arena(a)) = made {
                if q.next_arena.is_none() {
                    q.next_arena = Some(a);
                } else {
                    spare = Some(a);
                }
            }
        } else if let Some(Made::Arena(a)) = made {
            spare = Some(a);
        }
    }
    drop(spare);
}

/// `len` bytes of upload memory cut under `QUEUE`, and `then` run on the
/// queue with the cut in the same lock section. `may` decides under the
/// lock whether to cut at all (`None` if not).
///
/// `QUEUE` protects the queue only: memory to be made (a new arena, or a
/// buffer of its own over [`OWN_UPLOAD`]) is made with the lock let go
/// ([`make_upload`]), so that the drains are not held up by a creation;
/// then the lock is taken again, `may` decided again, and the cut made
/// with the new memory, which replaces the arena only if it still lacks
/// room (another cut may have made one meanwhile; the spare is let go after
/// the lock).
/// Signalled whenever an upload-arena creation finishes or fails so waiters
/// can recheck space and permission under `QUEUE` (`01-vodka f68af5a0`, `#5377`).
static ARENA_MADE: std::sync::Condvar = std::sync::Condvar::new();

fn upload_then<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    upload_then_with(
        len,
        true,
        may,
        then,
        make_upload,
        |res| crate::host::reap_now(0, res),
        schedule_warm_arena,
    )
}

fn upload_then_with<R>(
    len: u64,
    shared: bool,
    may: impl Fn(&Queue) -> bool,
    then: impl FnOnce(&mut Queue, Cut) -> R,
    mut make: impl FnMut(Want) -> Option<Made>,
    mut reap: impl FnMut(Arc<crate::host::PooledUpload>),
    schedule_warm: impl FnOnce(),
) -> Option<R> {
    upload_then_queue(len, shared, &QUEUE, may, then, &mut make, &mut reap, schedule_warm)
}

fn upload_then_queue<R>(
    len: u64,
    shared: bool,
    queue: &Mutex<Option<Queue>>,
    may: impl Fn(&Queue) -> bool,
    then: impl FnOnce(&mut Queue, Cut) -> R,
    mut make: impl FnMut(Want) -> Option<Made>,
    mut reap: impl FnMut(Arc<crate::host::PooledUpload>),
    schedule_warm: impl FnOnce(),
) -> Option<R> {
    use crate::work_queue::upload_arena_one::{Turn, enter};
    let mut waits = 0u32;
    let mut failed = false;
    let want = loop {
        let want = {
            let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
            let q = g.get_or_insert_with(Queue::default);
            if !may(q) {
                return None;
            }
            match q.cut(len, None) {
                Ok((cut, spare, warm)) => {
                    // Do not immediately repeat a refused allocation on the worker.
                    let warm = warm && !failed;
                    let r = then(q, cut);
                    drop(g);
                    if let Some(spare) = spare {
                        reap(spare.into_resource());
                    }
                    if warm {
                        schedule_warm();
                    }
                    return Some(r);
                }
                // After a failed arena allocation, recheck once for any arena a
                // racing maker installed; never wait or retry allocation again.
                Err(Want::Arena) if failed => return None,
                Err(want) => want,
            }
        };
        if shared && matches!(want, Want::Arena) && waits < 4 {
            match enter() {
                Turn::Maker(guard) => {
                    let made = make(Want::Arena);
                    if let Some(Made::Arena(arena)) = made {
                        let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
                        let q = g.get_or_insert_with(Queue::default);
                        let spare = if q.arena.is_none() {
                            q.arena = Some(arena);
                            None
                        } else if q.next_arena.is_none() {
                            q.next_arena = Some(arena);
                            None
                        } else {
                            Some(Made::Arena(arena))
                        };
                        drop(g);
                        drop(guard);
                        ARENA_MADE.notify_all();
                        if let Some(spare) = spare {
                            reap(spare.into_resource());
                        }
                        continue;
                    }
                    drop(guard);
                    ARENA_MADE.notify_all();
                    failed = true;
                    continue;
                }
                Turn::Retry => {
                    waits += 1;
                    continue;
                }
                Turn::Bypass => break want,
            }
        }
        break want;
    };
    let made = make(want);
    if made.is_none() {
        ARENA_MADE.notify_all();
        if len > OWN_UPLOAD {
            return None;
        }
        // With sharing disabled (or bypassed), another caller can still install an arena.
        return upload_then_after_failure(queue, len, may, then, &mut reap, schedule_warm);
    }
    let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        drop(g);
        ARENA_MADE.notify_all();
        reap(made.unwrap().into_resource());
        return None;
    }
    let (cut, spare, warm) = q.cut(len, made).ok()?;
    let r = then(q, cut);
    drop(g);
    // The new arena is published in `QUEUE`: wake peer threads waiting on it.
    ARENA_MADE.notify_all();
    if let Some(spare) = spare {
        reap(spare.into_resource());
    }
    if warm {
        schedule_warm();
    }
    Some(r)
}

fn upload_then_after_failure<R>(
    queue: &Mutex<Option<Queue>>,
    len: u64,
    may: impl Fn(&Queue) -> bool,
    then: impl FnOnce(&mut Queue, Cut) -> R,
    mut reap: impl FnMut(Arc<crate::host::PooledUpload>),
    schedule_warm: impl FnOnce(),
) -> Option<R> {
    let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        return None;
    }
    let (cut, spare, _warm) = q.cut(len, None).ok()?;
    let r = then(q, cut);
    drop(g);
    if let Some(spare) = spare {
        reap(spare.into_resource());
    }
    let _ = schedule_warm;
    Some(r)
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Queue::default))
}

/// One event at a time: its registry decision, host texture and upload.
static EVENT: Mutex<()> = Mutex::new(());

thread_local! {
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Who reads title memory through [`with_runs`] (counted apart where pages
/// are not there): an entry's read by the texture thread, by a drain (one
/// it reached first, over the upload bound, or again after a write of
/// ours), a texture object's host copy at its event or making, the check's
/// hash.
#[derive(Clone, Copy)]
enum Reader {
    Thread,
    Drain,
    Object,
    #[cfg(feature = "diagnostics")]
    Check,
}

/// `f` with `size` bytes from `address` of which only the pieces `runs`
/// (offset, length) are read from title memory (pages not there read as
/// zeros; counted by `reader`); the bytes between them are whatever this
/// thread's buffer held, and nothing may look at them. Also returns, in
/// diagnostics builds, the bytes of the runs that were not there (by
/// 64 KiB block, `crate::texture::mapped_bytes`; 0 in other builds).
fn with_runs<R>(address: u64, size: usize, runs: &[(u64, u64)], reader: Reader, f: impl FnOnce(&[u8]) -> R) -> (R, u64) {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let bytes = &mut read[..size];
        let mut missing = 0;
        for &(at, len) in runs {
            let (at, len) = (at as usize, len as usize);
            let Some(piece) = bytes.get_mut(at..at + len) else { continue };
            let from = address + at as u64;
            let read_ok = if matches!(reader, Reader::Object) {
                crate::host::read_title_known(from as *const u8, piece)
            } else {
                crate::host::read_title(from as *const u8, piece)
            };
            if !read_ok {
                add(UNREADABLE + reader as usize, 1);
                missing += (len as u64).saturating_sub(mapped_bytes(from as *const u8, len));
                // The piecewise copy skips what is not there: zeros first,
                // not the bytes of an earlier read of this thread's.
                piece.fill(0);
                crate::host::copy_mapped(piece.as_mut_ptr(), from as *const u8, len, false);
            }
        }
        (f(bytes), missing)
    })
}

/// Diagnostics: the levels an entry shows were not all there at its read
/// (`missing` bytes of them, read as zeros): counted, and followed until a
/// later event at the address or the entry's release ([`NOT_THERE`]), so
/// the report says how long such zeros were shown. Called with the
/// registry's lock held.
#[cfg(feature = "diagnostics")]
fn not_there(r: &Registry, entry: (u64, u64), shape: &Shape, missing: u64, at_drain: bool, frame: u64) {
    if missing == 0 {
        return;
    }
    add(MISSING_READS, 1);
    add(MISSING_BYTES, missing);
    let shown: u64 = shape.runs.iter().map(|r| r.1).sum();
    let seen = format!(
        "{missing:#x} of the {shown:#x} bytes of its shown levels not there at its {} read",
        if at_drain { "drain's" } else { "event's" },
    );
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            entry = %described(r, entry.0, frame),
            seen = %seen,
            "texture events: the levels an entry shows were not all there at its read (zeros shown until a later \
             event at its address or its release; followed)"
        );
    }
    follow(NOT_THERE, entry, None, frame, seen);
}

/// The first title level of `shape` from which every level's bytes at `address`
/// are there now (by 64 KiB block, `crate::texture::mapped_bytes`), the levels
/// from `l` on being the pieces [`runs`] gives for `l` (the smaller levels
/// first in each slice). Where the layout's slices are not the title's (3D,
/// thick), all or nothing. `crate::texlevels::NONE_THERE`: not even the
/// smallest level.
fn complete_from(address: u64, shape: &Shape) -> u32 {
    let there = |pieces: &[(u64, u64)]| {
        pieces.iter().all(|&(at, len)| mapped_bytes((address + at) as *const u8, len as usize) >= len)
    };
    (shape.held..shape.layout.desc.mips.max(shape.held + 1))
        .find(|&level| match runs(&shape.layout, level) {
            Some(pieces) => there(&pieces),
            None => level == shape.held && there(&shape.runs),
        })
        .unwrap_or(NONE_THERE)
}

/// Sentinel values matching `crate::texlevels::{NEVER_READ, NONE_THERE}` (the
/// `texlevels` module itself is gated behind `#[cfg(feature = "diagnostics")]`).
const NEVER_READ: u32 = u32::MAX;
const NONE_THERE: u32 = u32::MAX - 1;
#[cfg(feature = "diagnostics")]
const _: () = assert!(NEVER_READ == crate::texlevels::NEVER_READ && NONE_THERE == crate::texlevels::NONE_THERE);

#[cfg(feature = "diagnostics")]
#[inline]
fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    crate::texture::mapped_bytes(at, len)
}

/// Mirrors `crate::texture::mapped_bytes` (currently `#[cfg(feature = "diagnostics")]`)
/// using `K32QueryWorkingSetEx` (never `VirtualQuery`). Round 1B can drop the
/// cfg gate on `texture::mapped_bytes` and call it directly.
#[cfg(not(feature = "diagnostics"))]
fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !crate::texture::committed(at, 1) && !crate::texture::committed((end - 1) as *const u8, 1) {
        return 0;
    }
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

/// A placed texture whose read found finer-mip pages uncommitted is shown from
/// the first level whose bytes were all present ([`find`], [`shown_from_levels`]);
/// its staged SRVs are invalidated and bindless slots queued for remake when that
/// level changes ([`filled_read`]), and its guest pages are re-checked every
/// [`WATCH_FRAMES`] frames ([`filled_watch`]).
fn shown_from_levels(held: u32, present: u32, end: u32) -> u32 {
    if present > held && present < end { present } else { held }
}

const WATCH_FRAMES: u64 = 8;
const WATCH_MOST_MIN: usize = 256;
const WATCH_MOST_MAX: usize = 1024;
/// Per-scan CPU budget on the drain path so a large incomplete backlog cannot stall a submit.
const WATCH_BUDGET_US: u64 = 500;

struct LackingWatch {
    entries: BTreeMap<u64, u64>,
    cursor: Option<u64>,
}

impl LackingWatch {
    const fn new() -> Self {
        Self { entries: BTreeMap::new(), cursor: None }
    }

    fn insert(&mut self, address: u64, frame: u64) -> usize {
        self.entries.entry(address).or_insert(frame);
        self.entries.len()
    }

    fn complete(&mut self, address: u64) -> Option<usize> {
        self.entries.remove(&address)?;
        if self.entries.is_empty() {
            self.cursor = None;
        }
        Some(self.entries.len())
    }

    fn take_batch(&self, max_items: usize) -> Vec<u64> {
        use std::ops::Bound;
        if self.entries.is_empty() || max_items == 0 {
            return Vec::new();
        }
        let want = max_items.min(self.entries.len());
        let mut out = Vec::with_capacity(want);
        match self.cursor {
            Some(last) => {
                for (&addr, _) in self.entries.range((Bound::Excluded(last), Bound::Unbounded)).take(want) {
                    out.push(addr);
                }
                if out.len() < want {
                    let rem = want - out.len();
                    for (&addr, _) in self.entries.range((Bound::Unbounded, Bound::Included(last))).take(rem) {
                        out.push(addr);
                    }
                }
            }
            None => {
                for (&addr, _) in self.entries.iter().take(want) {
                    out.push(addr);
                }
            }
        }
        out
    }

    fn commit_scan(&mut self, last_processed: Option<u64>, done: &[u64]) -> usize {
        for addr in done {
            self.entries.remove(addr);
        }
        if self.entries.is_empty() {
            self.cursor = None;
        } else if let Some(last) = last_processed {
            self.cursor = Some(last);
        }
        self.entries.len()
    }
}

fn adaptive_batch_size(incomplete_total: usize) -> usize {
    if incomplete_total == 0 {
        0
    } else if incomplete_total <= 512 {
        incomplete_total.min(WATCH_MOST_MIN)
    } else {
        (incomplete_total / 2).clamp(WATCH_MOST_MIN, WATCH_MOST_MAX)
    }
}

static LACKING: Mutex<LackingWatch> = Mutex::new(LackingWatch::new());
static LACKING_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FILLED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn lacking() -> std::sync::MutexGuard<'static, LackingWatch> {
    LACKING.lock().unwrap_or_else(|e| e.into_inner())
}

fn slots_showing(address: u64) -> Vec<u64> {
    with_registry(|r| r.by_address.get(&address).map(|v| v.iter().map(|(h, _)| *h).collect()).unwrap_or_default())
}

fn filled_read(late: &Late, before: u32) {
    let (held, end) = (late.shape.held, late.shape.base + late.shape.levels);
    let now = late.hosted.present.load(Relaxed);
    let frame = crate::frame::current();
    if now != held {
        let total = lacking().insert(late.address, frame);
        LACKING_COUNT.store(total, std::sync::atomic::Ordering::Release);
        let n = FILLED[0].fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                reads = n,
                remade = FILLED[1].load(Relaxed),
                read_again = FILLED[2].load(Relaxed),
                incomplete_total = total,
                address = format_args!("{:#x}", late.address),
                held,
                first_with_bytes = now,
                "textures: a read found levels without bytes; its views start at the first level with bytes \
                 (said at powers of two)"
            );
        }
    } else if LACKING_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0
        && let Some(total) = lacking().complete(late.address)
    {
        LACKING_COUNT.store(total, std::sync::atomic::Ordering::Release);
    }
    if shown_from_levels(held, before, end) == shown_from_levels(held, now, end) {
        return;
    }
    let slots = slots_showing(late.address);
    crate::descriptor::stage::placed_mip_changed(late.address);
    FILLED[1].fetch_add(slots.len() as u64, Relaxed);
    if !slots.is_empty() {
        with_queue(|q| q.remakes.extend(slots));
    }
}

fn filled_watch() {
    if LACKING_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Relaxed);
    if frame < last + WATCH_FRAMES || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let addresses = {
        let l = lacking();
        let total = l.entries.len();
        LACKING_COUNT.store(total, std::sync::atomic::Ordering::Release);
        if total == 0 {
            return;
        }
        l.take_batch(adaptive_batch_size(total))
    };
    if addresses.is_empty() {
        return;
    }
    let began = std::time::Instant::now();
    let mut done = Vec::new();
    let mut last_processed = None;
    for (idx, address) in addresses.into_iter().enumerate() {
        if idx > 0 && idx.is_multiple_of(16) && began.elapsed().as_micros() as u64 >= WATCH_BUDGET_US {
            break;
        }
        last_processed = Some(address);
        let Some((shape, hosted)) =
            with_registry(|r| r.entries.get(&address).map(|e| (e.shape.clone(), e.hosted.clone())))
        else {
            done.push(address);
            continue;
        };
        let present = hosted.present.load(Relaxed);
        if present == shape.held {
            done.push(address);
            continue;
        }
        if present == NEVER_READ || hosted.queued.load(Relaxed) > 0 {
            continue;
        }
        if complete_from(address, &shape) >= present {
            continue;
        }
        let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
        with_registry(|r| {
            if !r.entries.get(&address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &hosted)) {
                return;
            }
            FILLED[2].fetch_add(1, Relaxed);
            hosted.queued.fetch_add(1, Relaxed);
            let late = Late::new(hosted.clone(), shape.clone(), address);
            with_queue(|q| q.uploads.push(Pending { late: late.clone(), frame }));
            send_late(&late);
        });
        if began.elapsed().as_micros() as u64 >= WATCH_BUDGET_US {
            break;
        }
    }
    let total = lacking().commit_scan(last_processed, &done);
    LACKING_COUNT.store(total, std::sync::atomic::Ordering::Release);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds `view` (a placed
/// view of the registry's): its levels against those its host texture has
/// bytes of (`crate::texlevels`).
#[cfg(feature = "diagnostics")]
fn drawn(view: &View, e: &Entry) {
    let View::Placed(_, _, desc) = view else { return };
    let mips = e.shape.layout.desc.mips;
    let first = crate::resource::first_mip(desc);
    let end = if desc[5] == u32::MAX { mips } else { first.saturating_add(desc[5]).min(mips) };
    let held = e.shape.held;
    let shown = first.max(held);
    let present = e.hosted.present.load(Relaxed);
    let kind = if present == crate::texlevels::NEVER_READ {
        if e.hosted.ready() { crate::texlevels::NEVER } else { crate::texlevels::NOT_DRAINED }
    } else if present > shown {
        crate::texlevels::MISSING
    } else if e.hosted.ready() {
        crate::texlevels::FULL
    } else {
        crate::texlevels::NOT_DRAINED
    };
    let tex = || {
        let (width, height, slices, levels, format) = crate::resource::ResourceDesc::brief_of(&e.key);
        crate::texlevels::Tex {
            address: address(desc),
            bytes: e.shape.len,
            width,
            height,
            slices,
            mips: levels,
            format,
            registry: true,
        }
    };
    crate::texlevels::bound(kind, first < held, tex, (first, end), held, present);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds a view of the
/// texture object `resource`: of a host copy the title's events feed,
/// whether pages were not there at its last fill (`crate::texlevels`). A
/// use of one no statement fed is counted by `crate::texture::used`.
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn_object(resource: crate::object::This) {
    if resource.is_null() || !crate::resource::evented(resource) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let missing = with_objects(|o| o.seen.get(&(resource as usize)).map_or(0, |s| s.missing));
    let kind = match crate::resource::host_copy_fed(resource) {
        Some(true) if missing > 0 => crate::texlevels::OBJ_MISSING,
        Some(true) => crate::texlevels::OBJ_FED,
        _ => return,
    };
    let (width, height, slices, mips, format) = desc.brief();
    let tex = || crate::texlevels::Tex {
        address: memory as u64,
        bytes: crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0),
        width,
        height,
        slices,
        mips,
        format,
        registry: false,
    };
    crate::texlevels::bound(kind, false, tex, (0, mips), 0, 0);
}

/// Device method 0x230 wrote `view` (a texture view the registry takes,
/// [`takes`]): the levels it shows go up, into the host texture made for
/// them or into the entry's own. Called before the record is written, so a
/// copy of the record finds the entry.
pub(crate) fn placed(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    // (Thousands a second while the title streams: the profile's long
    // frames are runs of these.)
    let _zone = larp_tracy::zone!("texture events: a view placed");
    let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let address = address(desc);
    // A mip slot's texture object before its first levels: no memory
    // (`tex_mip_slot_texture_create_unplaced` RVA 0x0501_F1A0 / `rvadb::gpu::TEX_MIP_SLOT_TEXTURE_CREATE_UNPLACED_RVA` views GPU
    // address 0, with 15 levels and 4095 slices, unclamped). The title
    // reads it only after the swap-in gave it a handle and wrote the view
    // again; until then its slot is null.
    if address == 0 {
        add(NO_MEMORY, 1);
        return;
    }
    // (A handle's views are `crate::mips::view`'s.)
    if crate::mips::is_handle(address) {
        return;
    }
    // A loaded texture of a resource's chunks is at a handle: a view in a
    // resource's chunk is counted (`crate::mips::arena_texture`, must be 0),
    // and served as before.
    if crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, true, resource);
    }
    let key = crate::resource::placed_desc_key(resource);
    let first = crate::resource::first_mip(desc);
    let serial = SERIAL.fetch_add(1, Relaxed);
    let Some(shape) = shape(&key, first, false) else {
        add(NO_LAYOUT, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    };
    let (kind, refill, others) = with_registry(|r| {
        let found = match r.entries.get(&address) {
            Some(e) if e.key == key && e.first == first => (AGAIN, Some(e.hosted.clone())),
            Some(e) if e.key == key => (LEVELS, None),
            Some(_) => (OTHER, None),
            None => (NEW, None),
        };
        // Other entries this event's range meets, with their events (diagnostics only).
        #[cfg(feature = "diagnostics")]
        let others: Vec<(u64, u64)> = {
            let o: Vec<(u64, u64)> = r
                .meeting(address, address + shape.len.max(1))
                .into_iter()
                .filter(|&a| a != address)
                .filter_map(|a| r.entries.get(&a).map(|e| (a, e.serial)))
                .collect();
            if !o.is_empty() {
                add(OVERLAPS, 1);
            }
            o
        };
        #[cfg(not(feature = "diagnostics"))]
        let others: Vec<(u64, u64)> = Vec::new();
        (found.0, found.1, others)
    });
    add(EVENTS + kind, 1);
    let refilled = refill.is_some();
    let hosted = match refill {
        Some(h) => h,
        // (Described here; made by the first that needs it, [`Hosted`].)
        None => match Hosted::make(&shape, kind) {
            Some(h) => Arc::new(h),
            None => {
                add(REFUSED, 1);
                with_registry(|r| r.unplace(address));
                told(address);
                return;
            }
        },
    };
    if shape.footprints(&hosted.desc).is_none() {
        add(REFUSED, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    }
    // (Its bytes are read after this call: `Late`.)
    let hash = None;
    let frame = crate::frame::current();
    #[cfg(feature = "diagnostics")]
    let chain = if check_on() { crate::writers::title_chain() } else { Default::default() };
    with_registry(|r| {
        if !refilled {
            hosted.enter();
            let replaced = r.entries.insert(
                address,
                Entry {
                    key,
                    first,
                    serial,
                    kind,
                    shape: shape.clone(),
                    hosted: hosted.clone(),
                    hash,
                    frame,
                    #[cfg(feature = "diagnostics")]
                    chain,
                },
            );
            if let Some(old) = replaced {
                old.hosted.leave();
                r.evicted.push(old);
            }
            r.note_title_insert(address, &shape);
            told(address);
        } else if let Some(e) = r.entries.get_mut(&address)
            && Arc::ptr_eq(&e.hosted, &hosted)
        {
            (e.hash, e.frame, e.serial, e.kind) = (hash, frame, serial, kind);
            #[cfg(feature = "diagnostics")]
            {
                e.chain = chain;
            }
        }
        // Each overlap is followed until one of the two entries has a later
        // event or leaves; so are shown levels not there at the read.
        #[cfg(feature = "diagnostics")]
        {
            for &other in &others {
                follow(OVERLAP, other, Some((address, serial)), frame, String::new());
            }
        }
        // The view this event's record is made of (`LARP_VIEW_AGE` / `#5655`).
        if view_age()
            && let Ok((found, words)) = find(r, view).texture
            && Arc::ptr_eq(&found, &hosted)
        {
            let _ = hosted.first_view.set(words);
        }
        // Under the registry's lock: the queue's order is the registry's.
        hosted.queued.fetch_add(1, Relaxed);
        let late = Late::new(hosted, shape, address);
        with_queue(|q| q.uploads.push(Pending { late: late.clone(), frame }));
        let _zone = larp_tracy::zone!("texture events: the placement handed to the reader");
        send_late(&late);
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = others;
    #[cfg(feature = "diagnostics")]
    add(EVENT_US, began.elapsed().as_micros() as u64);
}

/// The record of an event, of key `key` (as `crate::descriptor::host`
/// `HostHeap::mirror` reads it), is about to be written at `handle`: the
/// title's own slot of the texture ([`hold`]). Noted with the record
/// written under the lock every making holds over its read of the record
/// and its judgement (`crate::descriptor` `event_record`), so a making
/// that reads the record finds it noted, and one that reads the record
/// before finds the note before.
pub(crate) fn slot_writing(handle: u64, key: u64) {
    with_registry(|r| r.written.insert(handle, key));
}

/// The record of an event was written at `handle` ([`slot_writing`]): its
/// slot is made at the next drain, after the event's copy.
pub(crate) fn slot_written(handle: u64) {
    with_queue(|q| q.mirrors.push(handle));
}

/// A placed texture view the registry leaves at its 0x230 call, because a
/// texture object lies at its address (counted only under `diagnostics`,
/// `37-legend 6840cac`).
#[cfg(feature = "diagnostics")]
pub(crate) fn left(view: &View) {
    if let View::Placed(false, resource, desc) = view
        && resource[0] != BUFFER
    {
        match crate::resource::object_at(address(desc)) {
            Some(crate::resource::ObjectAt::HostWritten) => add(LEFT_HOST_WRITTEN, 1),
            Some(crate::resource::ObjectAt::Created) => add(LEFT_CREATED, 1),
            None => {}
        }
    }
}

/// The entry at `address` is another's, or none, from now on: a staged view
/// of it (`crate::descriptor::stage`) is made again at its next use.
fn told(address: u64) {
    crate::descriptor::stage::placed_texture_changed(address);
}

/// Requests staged descriptor rebuild for `handle` after a mip-in fade step (`W37-A19`).
pub(crate) fn notify_handle_lod_fade(handle: u64) {
    told(handle);
}

/// Why [`lookup`] found no host texture for a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No entry at the view's address.
    NoEntry,
    /// An entry of another description (or a view that is not of a
    /// texture's levels).
    Other,
    /// The view names address 0: a mip slot's texture before it has memory
    /// ([`placed`]).
    NoMemory,
    /// The view is of a mip handle with no texture yet: its creation view,
    /// written before its reads (`crate::mips`).
    Creation,
}

/// Diagnostics, since the last line: copies drained by the frames from
/// their event (0, 1, 2, 3-4, 5-8, more), of an entry's first copy and of
/// a later one; the most frames; stage binds' picks of a registry texture
/// with a copy queued and not drained (its first, a later one), and picks
/// in all.
#[cfg(feature = "diagnostics")]
static WAITS: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
#[cfg(feature = "diagnostics")]
static WAIT_MOST: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static PICKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Diagnostics: a copy drained `frames` after its event; `later`: the
/// entry had had a drain before (a refill).
#[cfg(feature = "diagnostics")]
fn waited(frames: u64, later: bool) {
    let bucket = match frames {
        0..=2 => frames as usize,
        3..=4 => 3,
        5..=8 => 4,
        _ => 5,
    };
    WAITS[usize::from(later)][bucket].fetch_add(1, Relaxed);
    WAIT_MOST.fetch_max(frames, Relaxed);
}

/// Diagnostics: a stage bind reads `view` (`crate::draw` `readable`): if
/// it is a registry texture with a copy queued and not drained, counted
/// (the copy goes ahead of the submission the bind's list is in, so the
/// draw reads it; what the count shows is how often a draw is recorded
/// between an event and its drain).
#[cfg(feature = "diagnostics")]
pub(crate) fn picked(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    if resource[0] == BUFFER {
        return;
    }
    let key = crate::resource::placed_desc_key(resource);
    let Some((ready, queued)) = with_registry(|r| {
        r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| {
            drawn(view, e);
            (e.hosted.ready(), e.hosted.queued.load(Relaxed))
        })
    }) else {
        return;
    };
    PICKS[2].fetch_add(1, Relaxed);
    if queued > 0 {
        PICKS[usize::from(ready)].fetch_add(1, Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
fn waits_report(frames: f64) {
    let w = WAITS.each_ref().map(|k| k.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames));
    let most = WAIT_MOST.swap(0, Relaxed);
    let picks = PICKS.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames);
    let row = |k: &[f64; 6]| format!("{:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}", k[0], k[1], k[2], k[3], k[4], k[5]);
    tracing::debug!(
        "  texture events' copies per frame by frames from the event to the drain (0/1/2/3-4/5-8/more): an entry's \
         first {}, a later one {}; the most {most} frames; stage binds' picks of a registry texture {:.1}, of them \
         with a copy queued and not drained: its first {:.1}, a later one {:.1}",
        row(&w[0]),
        row(&w[1]),
        picks[2],
        picks[0],
        picks[1],
    );
}

/// Diagnostics: whether the registry's entry for `view` (at its address,
/// of its description) has had its first copy drained; `None`: no such
/// entry. Counts nothing, unlike [`lookup`].
#[cfg(feature = "diagnostics")]
pub(crate) fn peek_ready(view: &View) -> Option<bool> {
    let View::Placed(false, resource, desc) = view else { return None };
    let key = crate::resource::placed_desc_key(resource);
    with_registry(|r| r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| e.hosted.ready()))
}

/// The host texture and view description for a record of the registry's
/// (`View::Placed`): the entry's at the view's address if it has the
/// view's description, with the view's levels moved to the host texture's
/// and clamped to the levels it holds. Else why not (counted): no entry, one
/// of another description, no memory (address 0, not counted here), a mip
/// handle with no texture yet.
pub(crate) fn lookup(view: &View) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
    with_registry(|r| find(r, view)).take()
}

/// What the registry has for a record ([`find`]): the texture and the view
/// words, or why none; counted when a slot or a view is made from it
/// ([`Found::take`]), not when it is only judged ([`hold`]).
pub(crate) struct Found {
    texture: Result<(Arc<Hosted>, [u32; 10]), Miss>,
    /// The count a miss adds to.
    miss: Option<usize>,
    /// The view's first level is not the entry's.
    clamped: bool,
}

impl Found {
    fn none(miss: Miss, count: Option<usize>) -> Found {
        Found { texture: Err(miss), miss: count, clamped: false }
    }

    /// The texture and the view words, counted.
    pub(crate) fn take(self) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
        if self.clamped {
            add(CLAMPED, 1);
        }
        if let Some(count) = self.miss {
            add(count, 1);
        }
        self.texture
    }
}

/// True once a mip handle's backing `Hosted` texture has had its first upload/copy
/// batch submitted (`sent_submission() != 0`), or for non-mip / virtual entries
/// (virtual mip-in readiness is gated separately by `virtual_min_lod()`).
/// Prevents `lookup()` / `hold()` (`SHOWED_OTHER`, `SHOWED_COPIED`) / `hold_batch()`
/// from exposing unwritten recycled `CREATE_NOT_ZEROED` D3D12MA memory while a
/// first `Op::Shows` sits in `r.entries` behind a paced `mips_send` cut.
#[inline]
fn mip_entry_visible(address: u64, hosted: &Hosted) -> bool {
    !crate::mips::is_handle(address) || hosted.is_virtual() || hosted.sent_submission() != 0
}

#[inline]
fn should_invalidate_on_sent(promoted: bool, is_virtual: bool, is_active_entry: bool) -> bool {
    promoted || (!is_virtual && is_active_entry)
}

/// [`lookup`], in the registry as it stands under its lock.
fn find(r: &Registry, view: &View) -> Found {
    let View::Placed(false, resource, desc) = view else { return Found::none(Miss::Other, None) };
    let address = address(desc);
    if address == 0 {
        return Found::none(Miss::NoMemory, None);
    }
    let key = crate::resource::placed_desc_key(resource);
    let e = match r.entries.get(&address) {
        Some(e) if e.key == key && !mip_entry_visible(address, &e.hosted) => {
            return Found::none(Miss::Creation, Some(CREATION_NULL));
        }
        Some(e) if e.key == key => e,
        Some(_) => return Found::none(Miss::Other, Some(NO_TEXTURE_OTHER)),
        None if crate::mips::is_handle(address) => return Found::none(Miss::Creation, Some(CREATION_NULL)),
        None => return Found::none(Miss::NoEntry, Some(NO_TEXTURE_NONE)),
    };
    let clamped = e.first != crate::resource::first_mip(desc);
    let Ok(mut words) = <[u32; 10]>::try_from(&desc[..10]) else {
        return Found { texture: Err(Miss::Other), miss: None, clamped };
    };
    let is_virtual = e.hosted.is_virtual();
    let held = if let Some(vmin) = e.hosted.virtual_min_lod() {
        vmin.max(shown_from_levels(e.shape.held, e.hosted.present.load(Relaxed), e.shape.base + e.shape.levels))
    } else {
        shown_from_levels(e.shape.held, e.hosted.present.load(Relaxed), e.shape.base + e.shape.levels)
    };
    if held > 0 && !from_level(&mut words, e.shape.base, held, e.shape.levels) && (e.shape.held > 0 || is_virtual) {
        return Found { texture: Err(Miss::Other), miss: Some(NO_TEXTURE_OTHER), clamped };
    }
    let fade_lod = e.hosted.fade_min_lod();
    if fade_lod > 0.0 {
        apply_fade_clamp(&mut words, e.shape.base, e.shape.levels, fade_lod);
    }
    Found { texture: Ok((e.hosted.clone(), words)), miss: None, clamped }
}

/// Moves a texture view's levels (description words) to a host texture
/// whose level 0 is the title's level `base`, which has `levels` levels and
/// was filled from title level `held` on: the most detailed level and the
/// level count, clamped to the levels filled, and the minimum level clamp.
/// False for a view that is not of a texture.
fn from_level(w: &mut [u32; 10], base: u32, held: u32, levels: u32) -> bool {
    // Where the minimum level clamp is, by view dimension (1D, 1D array,
    // 2D, 2D array, 3D, cube, cube array); the most detailed level and the
    // level count are words 4 and 5 in all of them.
    let clamp_at = match w[1] {
        2 | 8 | 9 => 6,
        3 | 10 => 8,
        4 => 7,
        5 => 9,
        _ => return false,
    };
    let levels = levels.max(1);
    let (first, count) = (w[4], w[5]);
    let host_first = first.max(held).saturating_sub(base).min(levels - 1);
    w[5] = if count == u32::MAX {
        u32::MAX
    } else {
        first.saturating_add(count).saturating_sub(base).saturating_sub(host_first).clamp(1, levels - host_first)
    };
    w[4] = host_first;
    let clamp = f32::from_bits(w[clamp_at]);
    let min_rel = held.saturating_sub(base.saturating_add(host_first)) as f32;
    w[clamp_at] = (clamp - base as f32).max(min_rel).max(0.0).to_bits();
    true
}

/// Applies a fractional `ResourceMinLODClamp` mip-in fade floor (`W37-A19`)
/// after [`from_level`], advancing `MostDetailedMip` and capping the
/// fractional offset at `255.0 / 256.0` per D3D11.3 §5.8.3–5.8.5 so `Load(0)`
/// never falls below the clamp on 8-bit fractional hardware.
fn apply_fade_clamp(w: &mut [u32; 10], base: u32, levels: u32, fade_lod: f32) {
    if !(fade_lod > 0.0 && fade_lod < 16.0) {
        return;
    }
    let clamp_at = match w[1] {
        2 | 8 | 9 => 6,
        3 | 10 => 8,
        4 => 7,
        5 => 9,
        _ => return,
    };
    if w[5] == 0 || w[5] == 1 {
        return;
    }
    let levels = levels.max(1);
    let rel = (fade_lod - base as f32).clamp(0.0, (levels - 1) as f32);
    let host_first = w[4];
    let target_first = rel.floor() as u32;
    if target_first > host_first {
        let skip = target_first - host_first;
        if w[5] != u32::MAX {
            if target_first >= host_first.saturating_add(w[5]) {
                return;
            }
            w[5] -= skip;
        }
        w[4] = target_first;
    } else if rel <= host_first as f32 {
        return;
    }
    let frac = (rel - w[4] as f32).clamp(0.0, 255.0 / 256.0);
    if frac > 0.0 {
        let prev = f32::from_bits(w[clamp_at]);
        w[clamp_at] = prev.max(w[4] as f32 + frac).to_bits();
    }
}

/// Forgets what the title slot at `handle` shows, skipping `REGISTRY`'s lock
/// when [`SHOWN`] proves no map holds the slot and no writer has claimed it.
fn forget_shown(handle: u64) {
    if SHOWN.may_have(handle) {
        with_registry(|r| r.forget_slot(handle));
    }
}

/// The title slot at `handle`, noted by [`hold`] as showing the texture it
/// judged, was not made of it (the host had no memory for it, or the view
/// does not fit it): it reads null and shows no texture of the registry.
pub(crate) fn unshown(handle: u64) {
    forget_shown(handle);
}

/// The title slot at `handle` shows no texture of the registry any more.
pub(crate) fn not_shown(handle: u64) {
    forget_shown(handle);
    not_held(handle);
}

/// The record at `handle` names a view that is not the registry's, or none:
/// a hold of the slot for a registry texture is over.
pub(crate) fn not_held(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
    }
}

/// The view a title slot's host slot was made from, when it shows a
/// texture of the registry: the view's address, its resource description
/// key and its view description words.
struct Shown {
    address: u64,
    key: [u32; 14],
    view: [u32; 10],
    hosted: Arc<Hosted>,
}

/// What a slot showed when its host slot is to be made from a record of the
/// registry ([`hold`]): the texture it is to show (a refill, or a copy of a
/// record of the same entry); nothing of the registry (never made, made
/// null, a creation view's null, a view that is not the registry's); a
/// texture of the registry, but the record is not the slot's own (copied
/// into it) and does not name the mip handle the slot shows; another texture (another dimension, format, slices or
/// description); the same texture at the same address (at other levels: an
/// in-place swap or drop; at the same levels: dropped and loaded again, or
/// released and placed again, since the slot was made), at another address
/// (a fresh range).
const SHOWED_SAME: usize = 0;
const SHOWED_NOTHING: usize = 1;
const SHOWED_COPIED: usize = 2;
const SHOWED_OTHER: usize = 3;
const SHOWED_IN_PLACE: usize = 4;
const SHOWED_MOVED: usize = 5;
#[cfg(feature = "diagnostics")]
const SHOWED: usize = 6;

/// Why a hold ended without its flip: the slot shows nothing of the
/// registry now (made null since; made from its record at once); its record is copied or of
/// another texture now; its record names a view that is not the registry's,
/// or none; the texture it waited for left the registry; its record names
/// again the view the slot shows (written back); the drain's making of a due
/// slot found it still held (no shader-visible heap at the handle: none of
/// the others, so 0).
const GAVE_UP_NOTHING: usize = 0;
const GAVE_UP_OTHER: usize = 1;
const GAVE_UP_OTHER_VIEW: usize = 2;
const GAVE_UP_NO_TEXTURE: usize = 3;
const GAVE_UP_REVERTED: usize = 4;
const GAVE_UP_NOT_MADE: usize = 5;

/// A title slot whose host slot keeps showing the texture it showed
/// ([`hold`]).
struct Held {
    /// The record it is held from (the key `crate::descriptor::host`'s
    /// `made` has for it) and the texture that record shows.
    key: u64,
    hosted: Arc<Hosted>,
    /// Submissions started and the frame when the hold began.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    started: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The drain is making it now ([`due`]).
    due: bool,
    /// It showed nothing when the hold began: its making once the copy
    /// runs first is its flip, as the others' is.
    nothing: bool,
}

impl Held {
    /// Counted as a flip.
    fn flipped(&self) {
        add(FLIPS, 1);
        #[cfg(feature = "diagnostics")]
        {
            let subs = crate::host::started().saturating_sub(self.started);
            let frames = crate::frame::current().saturating_sub(self.frame);
            add(HELD_SUBMISSIONS, subs);
            add(HELD_FRAMES, frames);
            HELD_MOST[0].fetch_max(subs, Relaxed);
            HELD_MOST[1].fetch_max(frames, Relaxed);
        }
    }

    fn given_up(&self, why: usize) {
        add(GIVEN_UP + why, 1);
    }
}

static HELD: Mutex<crate::host::FastMap<u64, Held>> =
    Mutex::new(crate::host::FastMap::with_hasher(crate::host::FastHash::new()));
/// How many [`HELD`] has: with none, a making does not take its lock.
static HOLDING: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// slot was held for.
#[cfg(feature = "diagnostics")]
static HELD_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn held() -> std::sync::MutexGuard<'static, crate::host::FastMap<u64, Held>> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// What [`hold`] decided for a making of a registry record.
pub(crate) enum Hold {
    /// The slot keeps showing what it shows.
    Keep,
    /// The slot is made from the record now, of what the registry had for
    /// it when that was decided ([`Found`]); with a texture of the registry
    /// to show, counted once it is made ([`slot_made`]).
    Make(Option<Making>, Found),
}

/// A making [`hold`] let through: what the slot showed (`SHOWED_SAME` and
/// the others), and whether a list that may run before the new texture's
/// copy was unfinished then (`early`; `Some(true)`: the copy was not sent
/// and nothing was running on the card, so no list could read the slot
/// before it).
#[derive(Clone, Copy)]
pub(crate) struct Making {
    class: usize,
    early: Option<bool>,
    /// Diagnostics (`crate::texlevels::exposed`): the slot's handle; the
    /// first submission whose lists the new texture's copy goes ahead of;
    /// for "another texture", whether the slot's old view is the new one
    /// but for its address, and its old texture still in the registry; for
    /// "nothing", what the slot was made from before; the new view's
    /// address, first level and description, and the address the slot
    /// showed.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    diag: MakingSeen,
}

#[cfg(not(feature = "diagnostics"))]
type MakingSeen = ();
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct MakingSeen {
    handle: u64,
    before_sub: u64,
    moved: Option<bool>,
    before: u8,
    address: u64,
    first: u32,
    key: [u32; 14],
    old_address: Option<u64>,
}

/// Whether a write that shows `new` in a slot now comes before every list
/// that can read the slot is ordered after its copy: `None` if not; else
/// whether nothing runs on the card (the copy not sent yet, every
/// submission started has finished).
fn exposure(new: &Hosted, young: bool) -> Option<bool> {
    let finished = crate::host::finished();
    let mut uf = UploadFenceCache::default();
    exposure_at(new, young, finished, crate::host::started(), view_age(), &mut uf)
}

#[inline]
fn exposure_at(
    new: &Hosted,
    young: bool,
    finished: u64,
    started: u64,
    view_age_on: bool,
    uf: &mut UploadFenceCache,
) -> Option<bool> {
    (young || !new.copied_before_any_reader_at(finished, view_age_on, uf)).then(|| finished >= started)
}

/// Counts a write that came while a list could run before the copy (a
/// making or a hold begun), apart when nothing ran.
fn exposed(class: usize, early: Option<bool>) {
    match early {
        Some(false) => add(EXPOSED + class, 1),
        Some(true) => add(IDLE + class, 1),
        None => {}
    }
}

/// A making [`hold`] let through made the slot from a texture of the
/// registry (`crate::descriptor::host` `HostHeap::mirror`): counted, once.
pub(crate) fn slot_made(m: Making) {
    add(SLOT_MADE + m.class, 1);
    exposed(m.class, m.early);
    #[cfg(feature = "diagnostics")]
    if m.early == Some(false) && m.class != SHOWED_SAME {
        let d = m.diag;
        let in_flight = crate::texlevels::in_flight(d.handle, d.before_sub);
        let name = || {
            let (width, height, slices, mips, format) = crate::resource::ResourceDesc::brief_of(&d.key);
            format!(
                "{:#x} first level {} of {width}x{height}x{slices} format {format} levels {mips}; the slot showed {}",
                d.address,
                d.first,
                d.old_address.map_or("nothing of the registry".to_owned(), |a| format!("a texture at {a:#x}")),
            )
        };
        crate::texlevels::exposed(m.class, false, d.moved, d.before, in_flight, name);
    }
}

/// Diagnostics: the first submission whose lists `new`'s copy goes ahead
/// of: its drain's, or the next one if it has not been drained.
#[cfg(feature = "diagnostics")]
fn copy_before(new: &Hosted) -> u64 {
    match new.sent.load(Relaxed) {
        0 => crate::host::started() + 1,
        sent => sent,
    }
}

/// Whether a slot's view `old` (its resource description key and view
/// words) is `new` but for its address: the same description and view
/// (dimension, format, slices, first level). A fresh range's swap-in names
/// the texture so: a fresh -> fresh load's swap-in view the previous level
/// count over the new range, a fresh -> in-place load's at the new base, a
/// drop to fresh's the submit view's levels over the new range; the old
/// memory stays mapped until the release view two frames on.
/// At the same address it is the view the slot shows, written again
/// for a host texture made since: a drop and a load back to the levels
/// shown, both before the slot was made from the drop's record (the title
/// swaps one texture twice in a frame), or before the drop's
/// hold ended.
fn same_but_place(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    // The dimensions [`same_texture`] takes: 2D, 2D array, 3D, cube, cube
    // array.
    old_key == new_key
        && old[0] == new[0]
        && old[1] == new[1]
        && matches!(new[1], 4 | 5 | 8 | 9 | 10)
        && (!matches!(new[1], 5 | 10) || (old[6], old[7]) == (new[6], new[7]))
        && crate::resource::first_mip(old) == crate::resource::first_mip(new)
}

/// Whether the host slot of the title slot at `handle`, about to be made
/// from the record `key` naming `view` (a record of the registry's,
/// [`takes`]), keeps showing what it shows instead (`crate::descriptor::
/// host` `HostHeap::mirror`, every path that makes a slot: the drain's,
/// a bind's (`for_draw`), a copy's).
///
/// The host writes a slot from the CPU, and the root signatures declare
/// their tables' descriptors volatile: a list reads the slot when it runs.
/// A list of a submission sent before the copy into the new texture can run
/// after the write and before the copy: it would read the new texture
/// unfilled and in the copy state. Such a write waits while the slot shows
/// the same texture at other levels, or at the same levels at another
/// address or in a host texture made since (the title's own slot rewritten
/// by a mip swap-in or drop, a fresh range's swap-in, a drop and a load
/// back, [`same_but_place`]), which every list can read:
/// the slot is held on it
/// until the new texture's copy is on the queue and every submission sent
/// before it has finished ([`Hosted`]'s `sent`); then the drain makes it
/// ([`due`]). A slot that showed nothing is held as it is in the same way:
/// the title's lists sent before the write do not bind it, but a program
/// that picks its textures by index reads whatever slot its data names, and
/// no list's binds show which. The new texture is a piece of a heap that
/// stays (`crate::texheap`) and holds what the texture before it held, so
/// read before its copy it shows that texture's texels: seen by the user as
/// textures flashing garbage where they load in, in a driven run with
/// nothing kept and the heaps not growing (`crate::cardmem`), 1.8 such
/// makings a frame, and not with them held. A slot that showed another
/// texture, or a record copied into it, is made at once, as the console's
/// write is: a slot of another texture is the title's to reuse once no list
/// reads it, and every list sent after the write is ordered after the copy.
///
/// A record at the mip handle the slot shows (`crate::mips`) is not such a
/// write, whoever wrote it: a handle names one texture, so the slot shows
/// that texture at another residency, and it is held as the title's own
/// slot is. The layer makes every slot showing a handle again when the
/// handle's texture is exchanged (`Host::mips_send`), records copied into
/// other slots among them (`crate::descriptor` `copy_simple`), from
/// records the title did not write then: lists sent before read those slots,
/// and made at once they read the new texture before the copy of the levels
/// it keeps.
///
/// What a slot shows includes a texture whose memory the title released
/// since ([`linger`]): the console's slot names that memory until this
/// write. A record with no texture yet (a creation view's) leaves such a
/// slot as it is. A slot the title freed since shows nothing
/// ([`slot_freed`]): the record written there next is another view's, and
/// is made as from nothing. (Until the title's pool has the slot back its
/// host slot keeps what it showed at the free: [`freed_held`], asked before
/// this.)
///
/// The slot is made of the texture judged here ([`Hold::Make`]'s
/// [`Found`]), read under the same lock: a mip handle's texture is
/// exchanged by a storage worker (`crate::mips` `complete`) or made the
/// entry by a drain ([`handle_sent`]), and a second reading after the
/// decision could find the next one with no hold. A mip handle's texture
/// that no drain has sent waits behind its entry and is not found here
/// ([`handle_shows`]).
///
/// A slot made is noted under that texture in the same step (by handle and
/// by address, [`Registry`]'s `by_handle`), or as showing nothing of the
/// registry when there is none. So a change of the registry comes either
/// before the judgement, which sees it, or after the note, and finds the
/// slot: an exchange of a mip handle's texture ([`handle_shows`],
/// [`handle_sent`]) makes it again ([`slots_showing`]), and a release lets
/// it linger on the texture ([`release`]), both under the lock over the
/// made keys (`crate::descriptor::host` `HostHeap::remake`,
/// `HostHeap::unmake_shown`), which the making holds until the slot is
/// written. A making that finds the texture cannot be shown takes the note
/// back ([`unshown`]).
pub(crate) fn hold(handle: u64, key: u64, view: &View, for_draw: bool) -> Hold {
    let View::Placed(false, resource, desc) = view else {
        forget_shown(handle);
        return Hold::Make(None, Found::none(Miss::Other, None));
    };
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().get(&handle)
        && h.key == key
        && !h.due
    {
        if for_draw {
            add(HELD_BINDS, 1);
        }
        return Hold::Keep;
    }
    let address = address(desc);
    let new_key = crate::resource::placed_desc_key(resource);
    if view_age()
        && let Ok((hosted, words)) = with_registry(|r| find(r, view)).texture
    {
        crate::descriptor::host::preview(&hosted, &words, Maker::Slot);
    }
    // Claim before locking `REGISTRY`, drop strictly after unlocking (`forget_shown`).
    let claim = SHOWN.claim(handle);
    let (texture, found) = with_registry(|r| {
        // What the slot is made of if it is made: read under the lock the
        // decision is taken under.
        let texture = find(r, view);
        // What the slot shows: a texture of the registry (direct O(1) from `by_handle`
        // without searching `by_address`), or one whose memory the title released since.
        let (showing, released) = match r.by_handle.get(&handle) {
            Some(s) => (Some((s, &s.hosted)), false),
            None => (r.lingering.get(&handle).map(|(s, old)| (s, old)), true),
        };
        // Reuse the `r.entries` lookup already performed by `find(r, view)` above.
        let found_new = match &texture.texture {
            Ok((hosted, _)) => Some(hosted.clone()),
            Err(Miss::Other) => r.entries.get(&address).filter(|e| e.key == new_key).map(|e| e.hosted.clone()),
            Err(_) => None,
        };
        let Some(new) = found_new else {
            let released = released && showing.is_some();
            // (Kept on the released texture; else made null.)
            if !released {
                r.show(&claim, view, &texture);
            }
            if matches!(texture.texture, Err(Miss::Creation)) && crate::mips::is_handle(address) {
                r.note_unsent_slot(handle, address);
            }
            return (texture, Err(released));
        };
        let own = r.written.get(&handle) == Some(&key);
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        let same_mip_handle = |s: &Shown| s.address == address && crate::mips::is_handle(address);
        let class = match showing {
            None => SHOWED_NOTHING,
            Some((_, old)) if Arc::ptr_eq(old, &new) => SHOWED_SAME,
            Some((s, _)) if !own && !same_mip_handle(s) => SHOWED_COPIED,
            Some((s, _)) if same_texture(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            // (At the same address too: the texture's levels dropped and
            // loaded again, or its memory released and given out again for
            // the same view, since the slot was made. The record names the
            // view the slot shows, of a host texture made since and not
            // filled yet.)
            Some((s, _)) if same_but_place(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            Some(_) => SHOWED_OTHER,
        };
        if released && showing.is_some() {
            add(LINGER_MADE + usize::from(matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)), 1);
        }
        // Judged on the entry's texture while a newer one of the handle
        // waits for the drain that sends it ([`handle_shows`]).
        #[cfg(feature = "diagnostics")]
        if !r.waiting.is_empty() && r.waiting.contains_key(&address) {
            add(HANDLE_MADE_WAITING, 1);
        }
        // The same texture at two residencies, a volume's ([`same_texture`]).
        if desc[1] == 8 && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED) {
            add(VOLUME_SAME, 1);
        }
        #[cfg(feature = "diagnostics")]
        let diag = {
            let shown = showing.map(|(s, _)| s);
            let moved = matches!(class, SHOWED_OTHER | SHOWED_MOVED).then_some(shown).flatten().and_then(|s| {
                (s.address != address && same_but_place(&s.key, &s.view, &new_key, desc)).then(|| {
                    r.entries.get(&s.address).is_some_and(|e| showing.is_some_and(|(_, o)| Arc::ptr_eq(o, &e.hosted)))
                })
            });
            MakingSeen {
                handle,
                before_sub: copy_before(&new),
                moved,
                before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                address,
                first: crate::resource::first_mip(desc),
                key: new_key,
                old_address: shown.map(|s| s.address),
            }
        };
        #[cfg(not(feature = "diagnostics"))]
        let diag = ();
        // Held on what it shows (below), or made of `texture` and noted so.
        let note = match &texture.texture {
            Ok((hosted, words)) if view_age() => Some(hosted.view_note(words)),
            _ => None,
        };
        let young = note.is_some_and(|n| view_young_at(n, crate::host::finished()));
        if note == Some(None) {
            VIEW_UNNOTED.fetch_add(1, Relaxed);
        }
        let early = if class == SHOWED_SAME && !young { None } else { exposure(&new, young) };
        let keep = early.is_some() && (young || matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING));
        if !keep {
            r.show(&claim, view, &texture);
        }
        (texture, Ok((new, class, early, keep, diag)))
    });
    drop(claim);
    let mut held = if HOLDING.load(Relaxed) > 0 { Some(held()) } else { None };
    let (new, class, early, keep, diag) = match found {
        Ok(found) => found,
        Err(released) => {
            // No texture to show: the making reads null (and counts why),
            // unless the slot shows a released texture: then it keeps it,
            // as the console's slot names memory with nothing loaded yet,
            // until its lists have finished ([`linger`]) or a record with
            // a texture comes.
            if let Some(h) = held.as_mut().and_then(|h| h.remove(&handle)) {
                HOLDING.fetch_sub(1, Relaxed);
                h.given_up(GAVE_UP_NO_TEXTURE);
            }
            if released {
                add(LINGER_KEPT, 1);
                return Hold::Keep;
            }
            return Hold::Make(None, texture);
        }
    };
    if keep {
        let held = held.get_or_insert_with(self::held);
        match held.get_mut(&handle) {
            Some(h) => {
                if !Arc::ptr_eq(&h.hosted, &new) {
                    add(HELD_NEWER, 1);
                }
                (h.key, h.hosted, h.due) = (key, new, false);
                h.nothing &= class == SHOWED_NOTHING;
            }
            None => {
                held.insert(
                    handle,
                    Held {
                        key,
                        hosted: new,
                        started: crate::host::started(),
                        frame: crate::frame::current(),
                        due: false,
                        nothing: class == SHOWED_NOTHING,
                    },
                );
                HOLDING.fetch_add(1, Relaxed);
                exposed(class, early);
                #[cfg(feature = "diagnostics")]
                if early == Some(false) {
                    let in_flight = crate::texlevels::in_flight(handle, diag.before_sub);
                    crate::texlevels::exposed(class, true, diag.moved, 0, in_flight, String::new);
                }
            }
        }
        if for_draw {
            add(HELD_BINDS, 1);
        }
        return Hold::Keep;
    }
    if let Some(h) = held.as_mut().and_then(|h| h.remove(&handle)) {
        HOLDING.fetch_sub(1, Relaxed);
        match class {
            SHOWED_IN_PLACE | SHOWED_MOVED => h.flipped(),
            SHOWED_NOTHING if h.nothing => h.flipped(),
            SHOWED_NOTHING => h.given_up(GAVE_UP_NOTHING),
            // (The same texture: a later record names what it waited for.)
            SHOWED_SAME => h.flipped(),
            _ => h.given_up(GAVE_UP_OTHER),
        }
    }
    new.mark_exposed();
    Hold::Make(Some(Making { class, early, diag }), texture)
}

/// One candidate slot passed into [`hold_batch`] (`17A-2` batch-resolved mirrors).
pub(crate) struct BatchHoldInput<'a> {
    pub(crate) handle: u64,
    pub(crate) key: u64,
    pub(crate) view: &'a View,
    pub(crate) was_reg_tex: bool,
}

/// Batched equivalent of [`freed_held`] + [`hold`] (with `for_draw == false`)
/// plus [`record_as_made`] for `reverted`, acquiring `FREED` at most once,
/// `REGISTRY` once, and `HELD` at most once (in strict `REGISTRY -> HELD` order)
/// across an entire `texture_drain` mirror burst.
pub(crate) fn hold_batch(items: &[BatchHoldInput<'_>], reverted: &[u64]) -> Vec<Hold> {
    if items.is_empty() && reverted.is_empty() {
        return Vec::new();
    }
    // Step 1: clear any `FREED` entries overwritten by a new view (exact match to
    // `freed_held(handle, Some(&view), false)` before `hold`).
    if FREED_COUNT.load(Relaxed) > 0 && items.iter().any(|item| item.was_reg_tex) {
        let mut all = freed();
        for item in items {
            if item.was_reg_tex && all.remove(&item.handle).is_some() {
                FREED_COUNT.fetch_sub(1, Relaxed);
                add(FREED_WRITTEN, 1);
            }
        }
    }
    if items.is_empty() {
        if HOLDING.load(Relaxed) > 0 {
            let mut hmap = held();
            let mut evicted = Vec::new();
            for &handle in reverted {
                if let Some(h) = hmap.remove(&handle) {
                    HOLDING.fetch_sub(1, Relaxed);
                    h.given_up(GAVE_UP_REVERTED);
                    if Arc::strong_count(&h.hosted) == 1 {
                        evicted.push(h.hosted);
                    }
                }
            }
            drop(hmap);
            if !evicted.is_empty() {
                crate::host::reap_now(0, evicted);
            }
        }
        return Vec::new();
    }
    // When `LARP_VIEW_AGE` is active (Wine+NVIDIA only by default), pre-create
    // SRVs outside `REGISTRY` before judging age inside `with_registry`.
    if view_age() {
        let previews: Vec<(Arc<Hosted>, [u32; 10])> = with_registry(|r| {
            items
                .iter()
                .filter_map(|item| match find(r, item.view).texture {
                    Ok(pair) => Some(pair),
                    Err(_) => None,
                })
                .collect()
        });
        for (hosted, words) in &previews {
            crate::descriptor::host::preview(hosted, words, Maker::Slot);
        }
    }
    #[cfg(feature = "diagnostics")]
    let mut diag_exposed_holds: Vec<(usize, Option<bool>, u64, u64)> = Vec::new();
    // Claim every slot before locking `REGISTRY`, drop strictly after unlocking.
    let claims: Vec<shown::Claim<'_>> = items.iter().map(|item| SHOWN.claim(item.handle)).collect();
    let out = with_registry(|r| {
        let finished = crate::host::finished();
        let started = crate::host::started();
        let cur_frame = crate::frame::current();
        let view_age_on = view_age();
        let lingering_nonempty = !r.lingering.is_empty();
        let mut uf = UploadFenceCache::default();
        let mut held_guard = if HOLDING.load(Relaxed) > 0 { Some(held()) } else { None };
        if let Some(hmap) = held_guard.as_mut() {
            for &handle in reverted {
                if let Some(h) = hmap.remove(&handle) {
                    HOLDING.fetch_sub(1, Relaxed);
                    h.given_up(GAVE_UP_REVERTED);
                    r.evict_hosted(h.hosted);
                }
            }
        }
        let mut held_nonempty = held_guard.as_ref().is_some_and(|m| !m.is_empty());
        let mut out = Vec::with_capacity(items.len());
        for (item, claim) in items.iter().zip(&claims) {
            let handle = item.handle;
            let key = item.key;
            let view = item.view;
            let View::Placed(false, resource, desc) = view else {
                r.forget_slot(handle);
                out.push(Hold::Make(None, Found::none(Miss::Other, None)));
                continue;
            };
            if held_nonempty
                && held_guard
                    .as_ref()
                    .and_then(|hmap| hmap.get(&handle))
                    .is_some_and(|h| h.key == key && !h.due)
            {
                out.push(Hold::Keep);
                continue;
            }
            let address = address(desc);
            let new_key = crate::resource::placed_desc_key(resource);
            // Single `r.entries` lookup reused for both `Found` and `Err(Miss::Other)` fallback
            // (avoids the duplicate `BTreeMap::get(&address)` on `Miss::Other`).
            let (texture, found_new) = if address == 0 {
                (Found::none(Miss::NoMemory, None), None)
            } else {
                match r.entries.get(&address) {
                    Some(e) if e.key == new_key && !mip_entry_visible(address, &e.hosted) => {
                        (Found::none(Miss::Creation, Some(CREATION_NULL)), None)
                    }
                    Some(e) if e.key == new_key => {
                        let clamped = e.first != crate::resource::first_mip(desc);
                        let hosted = e.hosted.clone();
                        match <[u32; 10]>::try_from(&desc[..10]) {
                            Ok(mut words) => {
                                let is_virtual = hosted.is_virtual();
                                let held = if let Some(vmin) = hosted.virtual_min_lod() {
                                    vmin.max(shown_from_levels(
                                        e.shape.held,
                                        hosted.present.load(Relaxed),
                                        e.shape.base + e.shape.levels,
                                    ))
                                } else {
                                    shown_from_levels(
                                        e.shape.held,
                                        hosted.present.load(Relaxed),
                                        e.shape.base + e.shape.levels,
                                    )
                                };
                                if held > 0
                                    && !from_level(&mut words, e.shape.base, held, e.shape.levels)
                                    && (e.shape.held > 0 || is_virtual)
                                {
                                    (
                                        Found { texture: Err(Miss::Other), miss: Some(NO_TEXTURE_OTHER), clamped },
                                        Some(hosted),
                                    )
                                } else {
                                    let fade_lod = hosted.fade_min_lod();
                                    if fade_lod > 0.0 {
                                        apply_fade_clamp(&mut words, e.shape.base, e.shape.levels, fade_lod);
                                    }
                                    (
                                        Found { texture: Ok((hosted.clone(), words)), miss: None, clamped },
                                        Some(hosted),
                                    )
                                }
                            }
                            Err(_) => (Found { texture: Err(Miss::Other), miss: None, clamped }, Some(hosted)),
                        }
                    }
                    Some(_) => (Found::none(Miss::Other, Some(NO_TEXTURE_OTHER)), None),
                    None if crate::mips::is_handle(address) => {
                        (Found::none(Miss::Creation, Some(CREATION_NULL)), None)
                    }
                    None => (Found::none(Miss::NoEntry, Some(NO_TEXTURE_NONE)), None),
                }
            };
            let (showing, released) = match r.by_handle.get(&handle) {
                Some(s) => (Some((s, &s.hosted)), false),
                None if lingering_nonempty => (r.lingering.get(&handle).map(|(s, old)| (s, old)), true),
                None => (None, true),
            };
            let Some(new) = found_new else {
                let released = released && showing.is_some();
                if !released {
                    r.show(claim, view, &texture);
                }
                if matches!(texture.texture, Err(Miss::Creation)) && crate::mips::is_handle(address) {
                    r.note_unsent_slot(handle, address);
                }
                if held_nonempty
                    && let Some(h) = held_guard.as_mut().and_then(|hmap| {
                        let removed = hmap.remove(&handle);
                        if removed.is_some() {
                            held_nonempty = !hmap.is_empty();
                        }
                        removed
                    })
                {
                    HOLDING.fetch_sub(1, Relaxed);
                    h.given_up(GAVE_UP_NO_TEXTURE);
                    r.evict_hosted(h.hosted);
                }
                if released {
                    add(LINGER_KEPT, 1);
                    out.push(Hold::Keep);
                } else {
                    out.push(Hold::Make(None, texture));
                }
                continue;
            };
            let same_mip_handle = |s: &Shown| s.address == address && crate::mips::is_handle(address);
            #[cfg(feature = "diagnostics")]
            let own = r.written.get(&handle) == Some(&key);
            let (class, skip_show) = match showing {
                None => (SHOWED_NOTHING, false),
                Some((s, old)) if Arc::ptr_eq(old, &new) => {
                    let unchanged = !released
                        && s.address == address
                        && s.key == new_key
                        && texture.texture.is_ok()
                        && s.view == desc[..10];
                    (SHOWED_SAME, unchanged)
                }
                Some((s, _)) => {
                    #[cfg(not(feature = "diagnostics"))]
                    let own = same_mip_handle(s) || r.written.get(&handle) == Some(&key);
                    let cls = if !own && !same_mip_handle(s) {
                        SHOWED_COPIED
                    } else if same_texture(&s.key, &s.view, &new_key, desc)
                        || same_but_place(&s.key, &s.view, &new_key, desc)
                    {
                        if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
                    } else {
                        SHOWED_OTHER
                    };
                    (cls, false)
                }
            };
            if released && showing.is_some() {
                add(LINGER_MADE + usize::from(matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)), 1);
            }
            #[cfg(feature = "diagnostics")]
            if !r.waiting.is_empty() && r.waiting.contains_key(&address) {
                add(HANDLE_MADE_WAITING, 1);
            }
            if desc[1] == 8 && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED) {
                add(VOLUME_SAME, 1);
            }
            #[cfg(feature = "diagnostics")]
            let diag = {
                let shown = showing.map(|(s, _)| s);
                let moved = matches!(class, SHOWED_OTHER | SHOWED_MOVED).then_some(shown).flatten().and_then(|s| {
                    (s.address != address && same_but_place(&s.key, &s.view, &new_key, desc)).then(|| {
                        r.entries
                            .get(&s.address)
                            .is_some_and(|e| showing.is_some_and(|(_, o)| Arc::ptr_eq(o, &e.hosted)))
                    })
                });
                MakingSeen {
                    handle,
                    before_sub: copy_before(&new),
                    moved,
                    before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                    address,
                    first: crate::resource::first_mip(desc),
                    key: new_key,
                    old_address: shown.map(|s| s.address),
                }
            };
            #[cfg(not(feature = "diagnostics"))]
            let diag = ();
            let note = match &texture.texture {
                Ok((hosted, words)) if view_age_on => Some(hosted.view_note(words)),
                _ => None,
            };
            let young = note.is_some_and(|n| view_young_at(n, finished));
            if note == Some(None) {
                VIEW_UNNOTED.fetch_add(1, Relaxed);
            }
            let early = if class == SHOWED_SAME && !young {
                None
            } else {
                exposure_at(&new, young, finished, started, view_age_on, &mut uf)
            };
            let keep = early.is_some() && (young || matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING));
            if keep {
                let hmap = held_guard.get_or_insert_with(self::held);
                match hmap.get_mut(&handle) {
                    Some(h) => {
                        if !Arc::ptr_eq(&h.hosted, &new) {
                            add(HELD_NEWER, 1);
                        }
                        let prev = std::mem::replace(&mut h.hosted, new);
                        r.evict_hosted(prev);
                        (h.key, h.due) = (key, false);
                        h.nothing &= class == SHOWED_NOTHING;
                    }
                    None => {
                        hmap.insert(
                            handle,
                            Held {
                                key,
                                hosted: new,
                                started,
                                frame: cur_frame,
                                due: false,
                                nothing: class == SHOWED_NOTHING,
                            },
                        );
                        held_nonempty = true;
                        HOLDING.fetch_add(1, Relaxed);
                        exposed(class, early);
                        #[cfg(feature = "diagnostics")]
                        if early == Some(false) {
                            diag_exposed_holds.push((class, diag.moved, handle, diag.before_sub));
                        }
                    }
                }
                out.push(Hold::Keep);
                continue;
            }
            if !skip_show {
                r.show(claim, view, &texture);
            }
            if held_nonempty
                && let Some(h) = held_guard.as_mut().and_then(|hmap| {
                    let removed = hmap.remove(&handle);
                    if removed.is_some() {
                        held_nonempty = !hmap.is_empty();
                    }
                    removed
                })
            {
                HOLDING.fetch_sub(1, Relaxed);
                match class {
                    SHOWED_IN_PLACE | SHOWED_MOVED => h.flipped(),
                    SHOWED_NOTHING if h.nothing => h.flipped(),
                    SHOWED_NOTHING => h.given_up(GAVE_UP_NOTHING),
                    SHOWED_SAME => h.flipped(),
                    _ => h.given_up(GAVE_UP_OTHER),
                }
                r.evict_hosted(h.hosted);
            }
            new.mark_exposed();
            out.push(Hold::Make(Some(Making { class, early, diag }), texture));
        }
        drop(held_guard);
        out
    });
    drop(claims);
    #[cfg(feature = "diagnostics")]
    for (class, moved, handle, before_sub) in diag_exposed_holds {
        let in_flight = crate::texlevels::in_flight(handle, before_sub);
        crate::texlevels::exposed(class, true, moved, 0, in_flight, String::new);
    }
    out
}

/// Whether a slot's view `old` (its resource description key and view
/// words) and the view `new` written there are one texture at two
/// residencies: the same view dimension (2D, 2D array, 3D, cube, cube
/// array), format and slices; the same resource description, or one with
/// its levels shifted (a cube's rewrite passes the description shifted right
/// by the first level); other levels shown. Of
/// the title's own slot, such a pair is a mip swap-in or drop: a slot the
/// title frees and gives to another texture of the same description shows
/// nothing from the free on ([`slot_freed`]), and is not compared.
///
/// The dimensions are those the title's level rewrite writes
/// (`desc_rewrite_texture_srv_mip_range`, and the layer's `rewrite_view`
/// in its place: 2D, 2D array, 3D, cube), with the cube array. A volume's
/// depth is in the slices' half-word of the description, which a shifted
/// description halves: a volume is the same texture only with its
/// description unshifted. No rewrite writes a 1D view, and the level a 1D
/// view shows is not read (`crate::resource::first_mip`): 1D views are not
/// compared.
fn same_texture(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    let dimension = new[1];
    if old[0] != new[0] || old[1] != dimension || !matches!(dimension, 4 | 5 | 8 | 9 | 10) {
        return false;
    }
    // Arrays: the first slice (face) and the count.
    if matches!(dimension, 5 | 10) && (old[6], old[7]) != (new[6], new[7]) {
        return false;
    }
    // The description's words but size and levels: dimension, alignment,
    // format, samples, layout, flags; slices (the low half of word 7).
    if [0, 2, 3, 8, 9, 10, 11, 12].iter().any(|&i| old_key[i] != new_key[i]) || old_key[7] & 0xFFFF != new_key[7] & 0xFFFF {
        return false;
    }
    if old_key == new_key {
        return crate::resource::first_mip(old) != crate::resource::first_mip(new);
    }
    let (old_levels, new_levels) = (old_key[7] >> 16, new_key[7] >> 16);
    let (big, small, shift) = if old_levels > new_levels {
        (old_key, new_key, old_levels - new_levels)
    } else {
        (new_key, old_key, new_levels.saturating_sub(old_levels))
    };
    // Width (word 4; word 5 its high half) and height (word 6).
    (1..16).contains(&shift)
        && big[5] == 0
        && small[5] == 0
        && (big[4] >> shift).max(1) == small[4]
        && (big[6] >> shift).max(1) == small[6]
}

/// The held slots whose texture's copy now runs before every list that can
/// read them, or whose texture left the registry, marked due: the drain
/// makes each again (`Host::texture_send`, at every submission), and
/// [`hold`] decides it from its record.
pub(crate) fn due() -> Vec<u64> {
    let mut due = Vec::new();
    if HOLDING.load(Relaxed) > 0 {
        let finished = crate::host::finished();
        let view_age_on = view_age();
        let mut uf = UploadFenceCache::default();
        let mut held = held();
        due.extend(
            held.iter_mut()
                .filter(|(_, h)| {
                    h.hosted.left.load(Relaxed)
                        || h.hosted.copied_before_any_reader_at(finished, view_age_on, &mut uf)
                })
                .map(|(&handle, h)| {
                    h.due = true;
                    handle
                }),
        );
    }
    due
}

/// A slot that shows a texture whose memory the title released.
struct Lingering {
    /// The submission whose lists were the last sent when the drain heard of it.
    number: u64,
    /// The frame when the linger began.
    since: u64,
    /// The submission after the last started once [`linger_frames`] frames had
    /// elapsed and `crate::slotfree::may_stamp()` allowed stamping; 0 until then.
    stamp: u64,
    handle: u64,
    hosted: Arc<Hosted>,
}

impl Lingering {
    /// Two-phase linger (`20-tequila` `e0120c4`, GPL-3.0-or-later): wait `wait`
    /// frames, then stamp `max(started + 1, number)` when `can_stamp` is true,
    /// and complete only once both `number` and `stamp` have finished (never in
    /// the call that stamps).
    fn step(&mut self, frame: u64, started: u64, finished: u64, wait: u64, can_stamp: bool) -> bool {
        if self.stamp == 0 && can_stamp && self.since.saturating_add(wait) <= frame {
            self.stamp = started.saturating_add(1).max(self.number);
        }
        self.stamp != 0 && self.number <= finished && self.stamp <= finished
    }
}

static LINGER: Mutex<Vec<Lingering>> = Mutex::new(Vec::new());
static LINGERING: AtomicU64 = AtomicU64::new(0);

/// Minimum frames a slot keeps a released texture (`g_frame_render_counter + 2`,
/// which assumed double buffering); [`linger_frames`] raises it to
/// `max(swap_buffers, 3)`.
const LINGER_FRAMES: u64 = 2;

const fn linger_frames_for(buffers: u64) -> u64 {
    let floor = if LINGER_FRAMES > 3 { LINGER_FRAMES } else { 3 };
    if buffers > floor { buffers } else { floor }
}

fn linger_frames() -> u64 {
    linger_frames_for(crate::slotfree::swap_buffers())
}

/// The slot at `handle` shows `hosted`, whose memory the title released
/// (the drain ahead of submission `number`, `Host::texture_drain`). The
/// console's slot goes on naming that memory until the title writes the
/// slot again, and a list that picks the slot by index reads the old
/// texture till then. So the host slot keeps the texture (the layer's own
/// copy): until it is made from a record ([`hold`] takes the released
/// texture for what the slot shows, and a record of the same texture is
/// held on it until its copy runs before every reader), or else until
/// [`linger_frames`] frames have gone by, nothing is queued ahead, and the
/// `started + 1` stamp (at least `number`) has finished ([`lingered`]).
pub(crate) fn linger_many(items: Vec<(u64, Arc<Hosted>)>, number: u64) {
    if items.is_empty() {
        return;
    }
    let count = items.len() as u64;
    let frame = crate::frame::current();
    add(LINGER_BEGUN, count);
    {
        let mut all = LINGER.lock().unwrap_or_else(|e| e.into_inner());
        all.reserve(items.len());
        for (handle, hosted) in items {
            all.push(Lingering { number, since: frame, stamp: 0, handle, hosted });
        }
    }
    LINGERING.fetch_add(count, Relaxed);
}

/// The slots of [`linger`] whose time is over (`finished`: the last
/// submission finished), with the texture each showed: the drain makes
/// each null if it still shows it and its linger is still over then
/// ([`linger_over`]). One held on its released texture stays
/// until its hold ends (the flip makes it), and so does one the title freed
/// until `crate::slotfree` gives it back ([`slots_returning_batch`] makes it); one
/// made from a record since is not among them.
pub(crate) fn lingered(finished: u64) -> Vec<(u64, Arc<Hosted>)> {
    if LINGERING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let frame = crate::frame::current();
    let (started, wait, can_stamp) = (
        crate::host::started(),
        linger_frames(),
        crate::slotfree::may_stamp(),
    );
    let holding = (HOLDING.load(Relaxed) > 0).then(held);
    let mut over = Vec::new();
    {
        let mut all = LINGER.lock().unwrap_or_else(|e| e.into_inner());
        // A freed slot held on it stays until its hold ends ([`freed_held`]).
        let freed_holding = (FREED_COUNT.load(Relaxed) > 0).then(freed);
        let freed_held = |handle: &u64| freed_holding.as_ref().is_some_and(|f| f.contains_key(handle));
        let mut i = 0;
        while i < all.len() {
            let one = &mut all[i];
            if one.step(frame, started, finished, wait, can_stamp)
                && !holding.as_ref().is_some_and(|h| h.contains_key(&one.handle))
                && !freed_held(&one.handle)
            {
                let Lingering { handle, hosted, .. } = all.swap_remove(i);
                over.push((handle, hosted));
            } else {
                i += 1;
            }
        }
    }
    drop(holding);
    if over.is_empty() {
        return over;
    }
    LINGERING.fetch_sub(over.len() as u64, Relaxed);
    with_registry(|r| r.end_lingers(&mut over));
    over
}

/// Whether the linger of the slot at `handle`, over by [`lingered`], is
/// still over: the slot is not held ([`hold`]), not held as freed
/// ([`freed_held`]), and shows no texture of the registry. [`lingered`]
/// decides with no making kept out, and the drain makes the slot null
/// later; asked again by that null under the lock every making holds over
/// its judgement (`crate::descriptor::host` `HostHeap::unmake_shown`), so a
/// hold begun or a making of a registry texture between the two keeps the
/// slot. Lock order: the registry's, then [`HELD`]'s, then [`FREED`]'s.
pub(crate) fn linger_over(handle: u64) -> bool {
    with_registry(|r| {
        !r.by_handle.contains_key(&handle)
            && !(HOLDING.load(Relaxed) > 0 && held().contains_key(&handle))
            && !(FREED_COUNT.load(Relaxed) > 0 && freed().contains_key(&handle))
    })
}

/// A making of the slot at `handle` off a bind found its record as the slot
/// was made (`crate::descriptor::host` `HostHeap::mirror`): the title wrote
/// back the view the slot shows, and a hold of the slot for another record
/// is over.
pub(crate) fn record_as_made(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_REVERTED);
    }
}

/// After the drain made the due slot at `handle` again: one still due was
/// not made (no shader-visible heap has the handle: every other making
/// ends the hold), and the hold is given up.
#[allow(dead_code)]
pub(crate) fn tried(handle: u64) {
    let mut held = held();
    if held.get(&handle).is_some_and(|h| h.due)
        && let Some(h) = held.remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_NOT_MADE);
    }
}

/// Batched counterpart of [`tried`]: acquires `HELD` once for all `due`
/// handles just processed by `descriptor::mirror_batch`, giving up any
/// still-`due` entries and deferring last-ref `Arc<Hosted>` drops off-thread
/// via `crate::host::reap_now`.
pub(crate) fn tried_batch(handles: &[u64]) {
    if handles.is_empty() || HOLDING.load(Relaxed) == 0 {
        return;
    }
    let mut evicted: Vec<Arc<Hosted>> = Vec::new();
    {
        let mut hmap = held();
        let mut removed = 0u64;
        for &handle in handles {
            if hmap.get(&handle).is_some_and(|h| h.due)
                && let Some(h) = hmap.remove(&handle)
            {
                removed += 1;
                h.given_up(GAVE_UP_NOT_MADE);
                if Arc::strong_count(&h.hosted) == 1 {
                    evicted.push(h.hosted);
                }
            }
        }
        if removed > 0 {
            HOLDING.fetch_sub(removed, Relaxed);
        }
    }
    if !evicted.is_empty() {
        crate::host::reap_now(0, evicted);
    }
}

/// Diagnostics: the drain's makings of due slots took `us`.
pub(crate) fn flips_took(_us: u64) {
    add(FLIP_US, _us);
}

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let _ = release(start as u64, len as u64, RELEASES);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// Sole-owner [`Hosted`] values extracted outside `REGISTRY` by
/// [`unmapped_deferred`] via `Arc::into_inner()` so `Hosted::drop` (and COM
/// `Release`) never executes inline under `REGISTRY` or caller pager locks
/// (`02-larpcity #489`, eliminating `strong_count == 1` TOCTOU).
#[must_use]
pub(crate) struct UnmapReap {
    owners: Vec<Hosted>,
}

impl UnmapReap {
    pub(crate) fn reap(mut self) {
        let owners = std::mem::take(&mut self.owners);
        if !owners.is_empty() {
            crate::host::reap_now(0, owners);
        }
    }
}

impl Drop for UnmapReap {
    fn drop(&mut self) {
        let owners = std::mem::take(&mut self.owners);
        if !owners.is_empty() {
            crate::host::reap_now(0, owners);
        }
    }
}

/// Deferred-reap variant of [`unmapped`] (`02-larpcity #489`): claims sole
/// [`Hosted`] owners via `Arc::into_inner()` strictly outside `REGISTRY` and
/// returns them in [`UnmapReap`] so callers (e.g. `pager.rs`) can call
/// `.reap()` after releasing their own locks.
pub(crate) fn unmapped_deferred(at: usize, len: usize) -> UnmapReap {
    crate::resource::placed_unmapped(at as u64, len as u64);
    let (_, owners) = release_collecting(at as u64, len as u64, UNMAPS);
    UnmapReap { owners }
}

/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: evicts `PLACED_TEXTURES` in range
/// (leaf locks only; deferred resource release runs on `slotfree::send`), then
/// takes the staged views' lock and two locks of its own. Sole `Hosted` owners
/// are claimed outside `REGISTRY` via `Arc::into_inner()` (`02-larpcity #489`).
pub fn unmapped(at: usize, len: usize) {
    unmapped_deferred(at, len).reap();
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slots_returning_batch`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    let began = crate::host::started();
    let frame = crate::frame::current();
    // Keep bucket non-zero until slot removal and freed insertion complete.
    let claim = SHOWN.claim(handle);
    let showed = with_registry(|r| {
        r.written.remove(&handle);
        let lingering = r.lingering.get(&handle).map(|(_, hosted)| hosted.clone());
        let shows = r.by_handle.get(&handle).map(|s| s.hosted.clone());
        r.forget_slot(handle);
        // (One released before is with the drain or lingers already.)
        if let Some(hosted) = &shows {
            with_queue(|q| q.unbind.push((handle, hosted.clone())));
        }
        let showed = shows.or(lingering);
        // Under the registry's lock: a making judges the slot under it too.
        let mut freed = freed();
        if freed.contains_key(&handle) {
            // Freed again while held back from the pool: the title freed
            // it twice (must be 0).
            add(FREED_RENEWED, 1);
        } else if let Some(hosted) = &showed {
            freed.insert(handle, Freed { began, frame, showed: hosted.clone() });
            FREED_COUNT.fetch_add(1, Relaxed);
            add(FREED_BEGUN, 1);
        }
        showed.is_some()
    });
    drop(claim);
    if showed {
        add(FREED_SHOWING, 1);
    }
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
        add(FREED_HELD, 1);
    }
}

/// Holds released [`Freed`] entries alive while `slotfree::finish_push` nulls
/// their host descriptors via `descriptor::view_slots_returning`, ensuring no
/// texture drops before its host slot is cleared. On drop, offloads any final
/// `Arc<Hosted>` COM releases off the submit thread via `host::reap_now`.
pub(crate) struct FreedHolds(Vec<Freed>);

impl Drop for FreedHolds {
    fn drop(&mut self) {
        let released = std::mem::take(&mut self.0);
        if !released.is_empty() {
            crate::host::reap_now(0, released);
        }
    }
}

/// Batched hold-release for `crate::slotfree::finish_push`: acquires `FREED`
/// at most once for all returning `handles`, updates `FREED_COUNT` and
/// diagnostics counters once, and returns the released [`FreedHolds`] so the
/// caller keeps every texture alive until `descriptor::view_slots_returning`
/// finishes clearing their host slots.
pub(crate) fn slots_returning_batch(handles: &[u64]) -> FreedHolds {
    if handles.is_empty() || FREED_COUNT.load(Relaxed) == 0 {
        return FreedHolds(Vec::new());
    }
    let released = {
        let mut all = freed();
        if all.is_empty() {
            return FreedHolds(Vec::new());
        }
        let mut out = Vec::new();
        for &handle in handles {
            if let Some(f) = all.remove(&handle) {
                out.push(f);
            }
        }
        out
    };
    if released.is_empty() {
        return FreedHolds(released);
    }
    let count = released.len() as u64;
    FREED_COUNT.fetch_sub(count, Relaxed);
    add(FREED_ENDED, count);
    #[cfg(feature = "diagnostics")]
    {
        let now_subs = crate::host::started();
        let now_frame = crate::frame::current();
        let mut total_subs = 0u64;
        let mut total_frames = 0u64;
        let mut max_subs = 0u64;
        let mut max_frames = 0u64;
        for f in &released {
            let subs = now_subs.saturating_sub(f.began);
            let frames = now_frame.saturating_sub(f.frame);
            total_subs = total_subs.saturating_add(subs);
            total_frames = total_frames.saturating_add(frames);
            max_subs = max_subs.max(subs);
            max_frames = max_frames.max(frames);
        }
        add(FREED_SUBMISSIONS, total_subs);
        add(FREED_FRAMES, total_frames);
        FREED_MOST[0].fetch_max(max_subs, Relaxed);
        FREED_MOST[1].fetch_max(max_frames, Relaxed);
    }
    FreedHolds(released)
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slots_returning_batch`]).
struct Freed {
    /// Submissions started and the frame at the free.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    began: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The texture the slot shows, kept alive while it does.
    #[allow(dead_code)]
    showed: Arc<Hosted>,
}

/// By title slot. Lock order: the registry's lock, and [`HELD`]'s and
/// [`LINGER`]'s, before this one; none of the layer's is taken under it.
static FREED: Mutex<crate::host::FastMap<u64, Freed>> =
    Mutex::new(crate::host::FastMap::with_hasher(crate::host::FastHash::new()));
/// How many [`FREED`] has: with none, a making does not take its lock.
static FREED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// freed slot was held for.
#[cfg(feature = "diagnostics")]
static FREED_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn freed() -> std::sync::MutexGuard<'static, crate::host::FastMap<u64, Freed>> {
    FREED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed (counted, must be 0): the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>, for_draw: bool) -> bool {
    if FREED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    let mut all = freed();
    if !all.contains_key(&handle) {
        return false;
    }
    if view.is_some() {
        all.remove(&handle);
        FREED_COUNT.fetch_sub(1, Relaxed);
        add(FREED_WRITTEN, 1);
        return false;
    }
    if for_draw {
        add(FREED_BINDS, 1);
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    let _ = release(handle, 1, HANDLE_RELEASES);
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handle_sent`]) and then the slots that show the
/// handle again ([`slots_showing`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over; so does any
/// texture at a handle with no entry yet (its first: no older texture to
/// show; the records written before it are its creation view, null).
/// Either way a staged view of the handle is made again at its next use.
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let effective_first = hosted.virtual_min_lod().unwrap_or(first);
    let replaced = with_registry(|r| {
        let same_virtual = hosted.is_virtual()
            && r.entries
                .get(&handle)
                .is_some_and(|e| Arc::ptr_eq(&e.hosted, &hosted));
        if same_virtual {
            if let Some(e) = r.entries.get_mut(&handle) {
                let prev_first = e.first;
                e.first = effective_first;
                e.serial = serial;
                e.frame = frame;
                return effective_first != prev_first;
            }
        }
        let waits = !hosted.is_virtual() && hosted.sent_submission() == 0 && r.entries.contains_key(&handle);
        hosted.enter();
        let entry = Entry {
            key,
            first: effective_first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            r.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            return false;
        }
        if let Some(old) = r.entries.insert(handle, entry) {
            old.hosted.leave();
            r.evicted.push(old);
        }
        if let Some(passed) = r.waiting.remove(&handle) {
            add(HANDLE_PASSED, passed.len() as u64);
            for e in passed {
                e.hosted.leave();
                r.evicted.push(e);
            }
        }
        true
    });
    if replaced {
        told(handle);
    }
}

/// Marks `hosted`'s copies sent ahead of a submission's lists: if it waits
/// behind the handle's entry ([`handle_shows`]), it becomes the entry from now
/// on, and those that waited before it (exchanged earlier and never shown) are
/// passed over. Evicted entries are collected in `r.evicted` for off-thread
/// COM reaping outside `REGISTRY`.
fn handle_sent_in(r: &mut Registry, handle: u64, hosted: &Arc<Hosted>) -> bool {
    let Some(waiting) = r.waiting.get_mut(&handle) else { return false };
    let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return false };
    let mut ahead: Vec<Entry> = waiting.drain(..=at).collect();
    if waiting.is_empty() {
        r.waiting.remove(&handle);
    }
    let Some(entry) = ahead.pop() else { return false };
    add(HANDLE_PASSED, ahead.len() as u64);
    for e in ahead {
        e.hosted.leave();
        r.evicted.push(e);
    }
    // (The handle's entry leaves only at its release, which takes
    // those waiting with it.)
    let Some(shown) = r.entries.get_mut(&handle) else {
        entry.hosted.leave();
        r.evicted.push(entry);
        return false;
    };
    let old = std::mem::replace(shown, entry);
    old.hosted.leave();
    r.evicted.push(old);
    add(HANDLE_SENT, 1);
    true
}

/// Batched handle-sent update + showing-slot collection across all `shows` of a
/// single `Host::mips_send`, taking `REGISTRY` lock once instead of `2 * N` times
/// and offloading all evicted `Entry` COM drops to `larp-reaper`.
pub(crate) fn handle_sent_and_slots(shows: &[(u64, Arc<Hosted>)]) -> (Vec<u64>, u64) {
    let started = crate::host::started();
    for (handle, hosted) in shows {
        if hosted.is_virtual() {
            hosted.on_virtual_shows_sent(*handle, started.saturating_add(1));
        }
    }
    let (made_handles, all_slots, remade_count) = with_registry(|r| {
        let mut made_handles = Vec::new();
        let mut all_slots = Vec::new();
        let mut remade_count = 0u64;
        for (handle, hosted) in shows {
            let promoted = handle_sent_in(r, *handle, hosted);
            let is_active = !promoted
                && r.entries
                    .get(handle)
                    .is_some_and(|e| Arc::ptr_eq(&e.hosted, hosted));
            if should_invalidate_on_sent(promoted, hosted.is_virtual(), is_active) {
                made_handles.push(*handle);
            }
            if let Some(slots) = r.by_address.get(handle) {
                remade_count += slots.len() as u64;
                all_slots.extend(slots.iter().map(|(h, _)| *h));
            }
            if r.entries
                .get(handle)
                .is_some_and(|e| mip_entry_visible(*handle, &e.hosted))
            {
                let unsent = r.drain_unsent_for_addr(*handle);
                if !unsent.is_empty() {
                    remade_count += unsent.len() as u64;
                    all_slots.extend(unsent);
                }
            }
        }
        (made_handles, all_slots, remade_count)
    });
    if !made_handles.is_empty() {
        crate::descriptor::stage::placed_textures_changed(&made_handles);
    }
    (all_slots, remade_count)
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// pooled upload, the offset in it, where the CPU writes them (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<(Arc<crate::host::PooledUpload>, u64, *mut u8)> {
    upload_then(len, |_| true, |_, cut| cut)
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The entries removed.
fn release(start: u64, len: u64, why: usize) -> u64 {
    let (removed, owners) = release_collecting(start, len, why);
    if !owners.is_empty() {
        crate::host::reap_now(0, owners);
    }
    removed
}

static OVERLAP_LEFT_EVICTED: AtomicU64 = AtomicU64::new(0);

/// Removes entries in `[start, start + len)` and claims sole [`Hosted`] owners
/// via `Arc::into_inner()` strictly after releasing `REGISTRY` (`02-larpcity #489`),
/// preventing inline `Hosted::drop` under `REGISTRY` and eliminating TOCTOU
/// `Arc::strong_count == 1` races against concurrent external drops.
fn release_collecting(start: u64, len: u64, why: usize) -> (u64, Vec<Hosted>) {
    let partial_unmap = crate::pager::partial_unmap_enabled();
    release_collecting_inner(start, len, why, partial_unmap)
}

fn release_collecting_inner(start: u64, len: u64, why: usize, partial_unmap: bool) -> (u64, Vec<Hosted>) {
    if len == 0 {
        return (0, Vec::new());
    }
    add(why, 1);
    let end = start.saturating_add(len);
    // The staged views' entries of every view written of the range end,
    // whether or not the registry has an entry there.
    crate::descriptor::stage::left(start, end);
    let (count, removed_entries, removed_hosted, overlap_left) = {
        let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let r = g.get_or_insert_with(|| Registry::counted(&SHOWN));
        let gone: Vec<u64> = r.entries.range(start..end).map(|(a, _)| *a).collect();
        let mut removed_entries = Vec::with_capacity(gone.len());
        for a in &gone {
            r.remove_entry_into(*a, &mut removed_entries);
            told(*a);
        }
        add(REMOVED, gone.len() as u64);
        let mut overlap_left = Vec::new();
        // Mip handles (`crate::mips::is_handle`) are discrete 1-unit integer IDs,
        // NOT byte addresses; `Shape::meets` adds byte-length `shape.len`, so
        // overlap-left scanning must run ONLY on byte-addressed GPU VRAM ranges.
        let is_handle = crate::mips::is_handle(start);
        if partial_unmap && !is_handle {
            const MAX_MISSES: usize = 64;
            const MAX_SCAN_SPAN: u64 = 256 << 20;
            let mut misses = 0usize;
            for (&a, e) in r.entries.range(..start).rev() {
                if crate::mips::is_handle(a) || start.saturating_sub(a) > MAX_SCAN_SPAN {
                    break;
                }
                if e.shape.meets(a, start, end) {
                    overlap_left.push(a);
                    misses = 0;
                } else {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                }
            }
            for &a in &overlap_left {
                r.remove_entry_into(a, &mut removed_entries);
                told(a);
            }
            if !overlap_left.is_empty() {
                let evicted_count = overlap_left.len() as u64;
                add(REMOVED, evicted_count);
                add(OVERLAP_LEFT, evicted_count);
                let total = OVERLAP_LEFT_EVICTED.fetch_add(evicted_count, Relaxed) + evicted_count;
                if total == evicted_count || total == 64 || total == 1024 || total.is_multiple_of(16384) {
                    tracing::info!(
                        overlap_left_evicted = total,
                        count = evicted_count,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        first_left = format_args!("{:#x}", overlap_left[0]),
                        "texture events: evicted OVERLAP_LEFT entries spanning freed range (LARP_PAGER_PARTIAL_UNMAP)"
                    );
                }
            }
        } else if !is_handle
            && r.entries
                .range(..start)
                .next_back()
                .is_some_and(|(a, e)| !crate::mips::is_handle(*a) && e.shape.meets(*a, start, end))
        {
            add(OVERLAP_LEFT, 1);
        }
        let mut unbind = r.release_slots(start, end);
        for &a in &overlap_left {
            if let Some(next) = a.checked_add(1) {
                unbind.extend(r.release_slots(a, next));
            }
        }
        let overlap_set: Option<crate::host::FastSet<u64>> = (overlap_left.len() > 8)
            .then(|| overlap_left.iter().copied().collect());
        with_queue(|q| {
            // Before the memory goes: a read of it that has not ended is
            // thrown away (`read_late`), and none starts.
            if !q.uploads.is_empty() {
                let mut freed = 0;
                for p in q.uploads.iter().filter(|p| {
                    let addr = p.late.address;
                    (start..end).contains(&addr)
                        || match &overlap_set {
                            Some(set) => set.contains(&addr),
                            None => !overlap_left.is_empty() && overlap_left.contains(&addr),
                        }
                }) {
                    let Some(bytes) = drop_for_release(&p.late.state, &p.late.settled) else {
                        continue;
                    };
                    freed += bytes;
                    add(DROPPED, 1);
                }
                q.bytes = q.bytes.saturating_sub(freed);
            }
            q.unbind.extend(unbind);
        });
        // Extract any previously queued evictions so `REGISTRY` never drops them inline.
        if !r.evicted.is_empty() {
            removed_entries.append(&mut r.evicted);
        }
        let removed_hosted = if r.evicted_hosted.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut r.evicted_hosted)
        };
        (gone.len() as u64 + overlap_left.len() as u64, removed_entries, removed_hosted, overlap_left)
    };
    for &a in &overlap_left {
        if let Some(next) = a.checked_add(1) {
            crate::descriptor::stage::left(a, next);
        }
    }
    // Claim sole ownership outside `REGISTRY` using atomic `Arc::into_inner()`.
    let mut owners = Vec::new();
    for entry in removed_entries {
        if let Some(sole) = Arc::into_inner(entry.hosted) {
            owners.push(sole);
        }
    }
    for hosted in removed_hosted {
        if let Some(sole) = Arc::into_inner(hosted) {
            owners.push(sole);
        }
    }
    (count, owners)
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    if TITLE_ADDR_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let env_min = TITLE_ADDR_MIN.load(Relaxed);
    let env_max = TITLE_ADDR_MAX.load(Relaxed);
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        if end <= env_min || start >= env_max {
            continue;
        }
        with_registry(|r| {
            let hit = r.meeting(start, end);
            if hit.is_empty() {
                return;
            }
            with_queue(|q| {
                for a in hit {
                    let Some(e) = r.entries.get(&a) else { continue };
                    add(OWN_WRITES, 1);
                    // Followed until the entry has a later event or leaves.
                    #[cfg(feature = "diagnostics")]
                    follow(
                        OWN_WRITE,
                        (a, e.serial),
                        None,
                        crate::frame::current(),
                        format!("write {start:#x}+{:#x}", end - start),
                    );
                    e.hosted.queued.fetch_add(1, Relaxed);
                    // (Read at the drain, after the write.)
                    q.uploads.push(Pending {
                        late: Late::new(e.hosted.clone(), e.shape.clone(), a),
                        frame: crate::frame::current(),
                    });
                }
            });
        });
    }
}

/// Why the video write-back did nothing (`tex_bink_writeback_frame_planes`,
/// read by the front end's detour after the function ran).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSkip {
    /// The player has no plane textures of its own (byte player+408 is not
    /// 0): it decodes nothing and no texture is drawn.
    NoTextures,
    /// The player is not playing (byte player+452 is not 9): no frame is
    /// decoded.
    NotPlaying,
    /// The set index (player+108) is past the sets a player has.
    SetIndex,
}

/// The write-back did nothing, and why (counted).
pub fn video_skipped(why: VideoSkip) {
    add(
        match why {
            VideoSkip::NoTextures => VIDEO_SKIP_NO_TEXTURES,
            VideoSkip::NotPlaying => VIDEO_SKIP_NOT_PLAYING,
            VideoSkip::SetIndex => VIDEO_SKIP_SET,
        },
        1,
    );
}

#[cfg(test)]
mod partial_unmap_tests {
    use super::*;

    fn test_shape(len: u64) -> Arc<Shape> {
        let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let base = handle_shape(&key, 0).expect("test handle shape");
        Arc::new(Shape {
            layout: base.layout.clone(),
            base: base.base,
            held: base.held,
            levels: base.levels,
            size: len as usize,
            runs: vec![(0, len)],
            len,
            desc: base.desc,
            footprints: OnceLock::new(),
        })
    }

    fn test_entry(hosted: Arc<Hosted>, shape: Arc<Shape>, serial: u64) -> Entry {
        Entry {
            key: [0; 14],
            first: 0,
            serial,
            kind: NEW,
            shape,
            hosted,
            hash: None,
            frame: 0,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        }
    }

    static PARTIAL_UNMAP_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn slots_returning_batch_releases_only_matching_holds_once() {
        let _guard = PARTIAL_UNMAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let shape = test_shape(4096);
        let h1 = Hosted::for_handle(&shape).expect("hosted 1");
        let h2 = Hosted::for_handle(&shape).expect("hosted 2");
        let h3 = Hosted::for_handle(&shape).expect("hosted 3");
        let (k1, k2, k3) = (0xDEAD_1001u64, 0xDEAD_1002u64, 0xDEAD_1003u64);
        let base_count = FREED_COUNT.load(Relaxed);
        {
            let mut all = freed();
            all.insert(k1, Freed { began: 1, frame: 1, showed: h1.clone() });
            all.insert(k2, Freed { began: 2, frame: 2, showed: h2.clone() });
            all.insert(k3, Freed { began: 3, frame: 3, showed: h3.clone() });
            FREED_COUNT.fetch_add(3, Relaxed);
        }
        // Duplicate k1 and unmatched 0xDEAD_9999 must not double-decrement or touch k3.
        let mut holds = slots_returning_batch(&[k1, 0xDEAD_9999, k1, k2]);
        assert_eq!(holds.0.len(), 2);
        assert_eq!(FREED_COUNT.load(Relaxed), base_count + 1);
        assert!(Arc::strong_count(&h1) >= 2, "FreedHolds must keep h1 alive across null clear");
        assert!(Arc::strong_count(&h2) >= 2, "FreedHolds must keep h2 alive across null clear");
        assert!(holds.0.iter().any(|f| Arc::ptr_eq(&f.showed, &h1)));
        assert!(holds.0.iter().any(|f| Arc::ptr_eq(&f.showed, &h2)));
        {
            let all = freed();
            assert!(!all.contains_key(&k1));
            assert!(!all.contains_key(&k2));
            assert!(all.contains_key(&k3));
        }
        // Drain synchronously to verify no other leak retains h1/h2.
        drop(std::mem::take(&mut holds.0));
        drop(holds);
        assert_eq!(Arc::strong_count(&h1), 1);
        assert_eq!(Arc::strong_count(&h2), 1);
        // Clean up k3.
        let mut rem = slots_returning_batch(&[k3]);
        assert_eq!(rem.0.len(), 1);
        assert_eq!(FREED_COUNT.load(Relaxed), base_count);
        drop(std::mem::take(&mut rem.0));
    }

    #[test]
    fn overlap_left_entries_are_evicted_when_partial_unmap_enabled() {
        let _serial = PARTIAL_UNMAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let origin = 0x0000_0040_5EED_0000u64;
        assert!(!crate::mips::is_handle(origin));
        let addr_a = origin;
        let addr_b = origin + 0x2000;
        let addr_c = origin + 0x6000;
        let free_start = origin + 0x4000;
        let free_len = 0x1000;
        let slot_a = 0x0000_0040_9999_0001u64;

        let shape_a = test_shape(0x5000); // spans [origin, origin + 0x5000), overlaps [free_start, free_start + 0x1000)
        let shape_b = test_shape(0x1000); // sits between A and free_start without overlapping
        let shape_c = test_shape(0x1000); // lies past free_start + free_len

        let hosted_a = Hosted::dummy_for_test();
        let hosted_b = Hosted::dummy_for_test();
        let hosted_c = Hosted::dummy_for_test();
        let late_a = Late::new(hosted_a.clone(), shape_a.clone(), addr_a);

        {
            let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            let r = g.get_or_insert_with(|| Registry::counted(&SHOWN));
            r.entries.insert(addr_a, test_entry(hosted_a.clone(), shape_a.clone(), 1));
            r.entries.insert(addr_b, test_entry(hosted_b.clone(), shape_b.clone(), 2));
            r.entries.insert(addr_c, test_entry(hosted_c.clone(), shape_c.clone(), 3));
            r.by_handle.insert(slot_a, Shown { address: addr_a, key: [0; 14], view: [0; 10], hosted: hosted_a.clone() });
            r.by_address.entry(addr_a).or_default().push((slot_a, hosted_a.clone()));
            r.recompute_title_envelope();
        }
        with_queue(|q| {
            q.uploads.push(Pending { late: late_a.clone(), frame: 0 });
        });

        // Kill-switch off: legacy behavior keeps overlapping-left entry, slot, and queued upload.
        let (removed_off, _) = release_collecting_inner(free_start, free_len, UNMAPS, false);
        assert_eq!(removed_off, 0);
        {
            let g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            let r = g.as_ref().unwrap();
            assert!(r.entries.contains_key(&addr_a));
            assert!(r.entries.contains_key(&addr_b));
            assert!(r.entries.contains_key(&addr_c));
            assert!(r.by_address.contains_key(&addr_a));
        }
        assert!(matches!(*late_a.state(), Bytes::Waiting));

        // Kill-switch on: evicts A across the non-overlapping sibling B, drops A's queued upload,
        // and releases A's showing slot into lingering while preserving B and C.
        let before_evicted = OVERLAP_LEFT_EVICTED.load(Relaxed);
        let (removed_on, _) = release_collecting_inner(free_start, free_len, UNMAPS, true);
        assert_eq!(removed_on, 1);
        assert_eq!(OVERLAP_LEFT_EVICTED.load(Relaxed), before_evicted + 1);
        assert!(matches!(*late_a.state(), Bytes::Dropped));
        {
            let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            let r = g.as_mut().unwrap();
            assert!(!r.entries.contains_key(&addr_a));
            assert!(r.entries.contains_key(&addr_b));
            assert!(r.entries.contains_key(&addr_c));
            assert!(!r.by_address.contains_key(&addr_a));
            assert!(r.lingering.contains_key(&slot_a));
            // Clean up synthetic test entries so parallel tests see clean global state.
            r.entries.remove(&addr_b);
            r.entries.remove(&addr_c);
            r.lingering.remove(&slot_a);
            r.recompute_title_envelope();
        }
        with_queue(|q| {
            q.uploads.retain(|p| p.late.address != addr_a);
            q.first_unread = 0;
            q.unbind.retain(|(h, _)| *h != slot_a);
        });
    }

    #[test]
    fn mip_handle_release_never_evicts_neighboring_handles() {
        let _serial = PARTIAL_UNMAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let h_prev = 0x4000_0000_7E57_013Fu64;
        let h_free = 0x4000_0000_7E57_0140u64;
        assert!(crate::mips::is_handle(h_prev));
        assert!(crate::mips::is_handle(h_free));

        // Even though `shape_prev` has a 64 KiB byte length (`h_prev + 0x10000 > h_free`),
        // mip handles are discrete 1-unit integer IDs and must never trigger OVERLAP_LEFT.
        let shape_prev = test_shape(0x10000);
        let shape_free = test_shape(0x10000);
        let hosted_prev = Hosted::dummy_for_test();
        let hosted_free = Hosted::dummy_for_test();

        {
            let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            let r = g.get_or_insert_with(|| Registry::counted(&SHOWN));
            r.entries.insert(h_prev, test_entry(hosted_prev, shape_prev, 1));
            r.entries.insert(h_free, test_entry(hosted_free, shape_free, 2));
            r.recompute_title_envelope();
        }

        let before_evicted = OVERLAP_LEFT_EVICTED.load(Relaxed);
        let (removed, _) = release_collecting_inner(h_free, 1, UNMAPS, true);
        assert_eq!(removed, 1);
        assert_eq!(OVERLAP_LEFT_EVICTED.load(Relaxed), before_evicted);
        {
            let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            let r = g.as_mut().unwrap();
            assert!(r.entries.contains_key(&h_prev), "adjacent mip handle must stay alive");
            assert!(!r.entries.contains_key(&h_free), "released mip handle must be removed");
            r.entries.remove(&h_prev);
            r.recompute_title_envelope();
        }
    }
}

static WATER_CLEARS_QUEUED: AtomicU64 = AtomicU64::new(0);

/// Total shallow-water GPU zero-clears queued via [`zero_water_set`] / [`zeroed`]
/// (reported on `PreBatch` close failure diagnostics).
#[inline]
pub(crate) fn water_clears_queued() -> u64 {
    WATER_CLEARS_QUEUED.load(Relaxed)
}

/// Queues one shared zeroed upload sourcing all ten shallow-water Set A targets
/// (`W9C-8` / `37-legend f097f56`, GPL-3.0-or-later).
pub(crate) fn zero_water_set(
    size: [u32; 2],
    hosts: Vec<Arc<crate::resource::HostTexture>>,
) -> Result<u64, &'static str> {
    if hosts.len() != 10 || size.contains(&0) {
        return Err("invalid water set size");
    }
    let mut copies = Vec::with_capacity(10);
    let mut bytes = 0u64;
    let mut largest = 0u64;
    let mut formats = [0i32; 10];
    for (i, host) in hosts.into_iter().enumerate() {
        // SAFETY: owned host texture outlives this query and the pending upload.
        let d = unsafe { host.texture.GetDesc() };
        if !water_shape(i, size, &d) {
            tracing::warn!(i, ?d, "water set A: unexpected target");
            return Err("unexpected water target shape or format");
        }
        formats[i] = d.Format.0;
        let f = footprints(&d, 0, 0).ok_or("missing water footprint")?;
        if f.total == 0
            || f.total > isize::MAX as u64
            || f.parts.len() != 1
            || f.parts[0].footprint.Offset != 0
        {
            return Err("invalid water footprint");
        }
        bytes = bytes.checked_add(f.total).ok_or("water size overflow")?;
        largest = largest.max(f.total);
        copies.push((host, f.parts[0].footprint, f.total));
    }
    let (buffer, offset, data) =
        upload_then(largest, |_| true, |_, cut| cut).ok_or("water zero upload unavailable")?;
    if !offset.is_multiple_of(PLACEMENT) || offset.checked_add(largest).is_none_or(|end| end > buffer.capacity_bytes()) {
        return Err("water zero upload cut out of bounds");
    }
    // SAFETY: private mapped upload cut of `largest` bytes.
    unsafe { std::ptr::write_bytes(data, 0, largest as usize) };
    with_queue(|q| {
        for (host, mut footprint, len) in copies {
            footprint.Offset = offset;
            let first_feed = !host.fed();
            q.objects.push(ObjectUpload {
                host,
                buffer: buffer.clone(),
                at: offset,
                len,
                copies: vec![(0, footprint)],
                first_feed,
            });
        }
        OBJECTS_WAITING.store(true, std::sync::atomic::Ordering::Release);
    });
    WATER_CLEARS_QUEUED.fetch_add(1, Relaxed);
    tracing::info!(?formats, largest, "water set A: one shared zero source");
    Ok(bytes)
}

fn water_shape(i: usize, size: [u32; 2], d: &D3D12_RESOURCE_DESC) -> bool {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    // R32_FLOAT (41/39 typeless) and R32G32_FLOAT (16/15 typeless), alternating.
    let format = if i.is_multiple_of(2) {
        matches!(d.Format.0, 39 | 41)
    } else {
        matches!(d.Format.0, 15 | 16)
    };
    format
        && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.Width == u64::from(size[0])
        && d.Height == size[1]
        && d.MipLevels == 1
        && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1
}

/// An upload into a title texture object's host copy, which the lists'
/// state tracking moves ([`take_objects`]).
pub(crate) struct ObjectUpload {
    pub(crate) host: Arc<crate::resource::HostTexture>,
    /// The upload memory, and per subresource the footprint of its bytes
    /// in it.
    pub(crate) buffer: Arc<crate::host::PooledUpload>,
    /// Start byte offset and total byte span inside `buffer` (`GELLHORN_VIDEO_STAGE`).
    pub(crate) at: u64,
    pub(crate) len: u64,
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    /// Whether this is the texture's first upload (`!host.fed()`, `W9C-4` `53-vercetti 21d31d3a`).
    pub(crate) first_feed: bool,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for ObjectUpload {}

/// What last filled the host copies of the textures at an address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
enum Fill {
    /// A host copy was made, filled from what the memory holds (what the
    /// texture's last event left there).
    #[default]
    Made,
    /// The last Unmap closing locks of which one may have written.
    Unmap,
    /// The video write-back of plane `plane` (Y, cR, cB, A, H) of set `set`.
    Video { plane: u32, set: u32 },
}

/// The texture memory at an address, by its window-B address: what its last
/// event read.
#[derive(Default)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Filled {
    fill: Fill,
    /// Whether an event of the title's (an Unmap after a write, a video
    /// write-back) has filled the memory: only then does a host copy made
    /// later take its contents from it and count as fed.
    told: bool,
    /// The first title level the last event showed (0: all), and the pieces
    /// of the memory that hold its levels ([`runs`]; none: all `size`).
    from: u32,
    runs: Vec<(u64, u64)>,
    /// Events at the address so far.
    events: u64,
    /// The bytes the last event's textures take (the runs lie in them),
    /// the hash of the runs read (with the check), its frame, and the frame
    /// of the last check at a use.
    size: usize,
    hash: Option<blake3::Hash>,
    frame: u64,
    checked: u64,
}

/// How a title texture is detiled into its host copy: for the host copy it
/// was worked out for.
struct Fed {
    host: std::sync::Weak<crate::resource::HostTexture>,
    layout: larp_formats::texture::Layout,
    /// By the first level uploaded (0: all).
    footprints: Vec<(u32, Arc<Footprints>)>,
}

/// A title texture's lock pairing: the frames of the Maps open (oldest
/// first; an Unmap closes the newest), and whether a lock among them may
/// have written.
#[derive(Default)]
struct Open {
    maps: Vec<u64>,
    written: bool,
    /// A lock among them stated a mode that may write (an Unmap with no
    /// mode is taken as a write for a texture the title fills only).
    stated: bool,
}

impl Open {
    /// Whether a Map open now is recent: not one kept by its title.
    fn recent(&self, frame: u64) -> bool {
        self.maps.last().is_some_and(|&f| f + KEPT_OPEN >= frame)
    }
}

/// Frames after which a Map still open is taken for one its title keeps
/// (a pointer kept for reading; not read in the title): an Unmap after a
/// write whose remaining open Maps are all older is then the event
/// although they stay open (counted).
const KEPT_OPEN: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VideoPlaneState {
    set: u32,
    address: u64,
    size: usize,
    hosts_len: usize,
    hosts_sig: u64,
    digest: Option<[u64; 2]>,
}

#[derive(Default)]
struct Objects {
    filled: BTreeMap<u64, Filled>,
    /// By resource.
    fed: crate::host::FastMap<usize, Fed>,
    /// By resource: Maps not yet closed by an Unmap.
    open: crate::host::FastMap<usize, Open>,
    /// Each video player's set at its last write-back.
    last_set: crate::host::FastMap<usize, u32>,
    /// Each video `(player, plane)`'s last uploaded state and optional full
    /// 128-bit digest (computed only once a player repeats the same `set`).
    last_video_planes: crate::host::FastMap<(usize, u32), VideoPlaneState>,
    /// With diagnostics: what is known of each title texture, by resource.
    #[cfg(feature = "diagnostics")]
    seen: crate::host::FastMap<usize, Seen>,
}

static OBJECTS: Mutex<Option<Objects>> = Mutex::new(None);

fn with_objects<R>(f: impl FnOnce(&mut Objects) -> R) -> R {
    let mut g = OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Objects::default))
}

/// Whether a host copy has ever been fed by an event: until then
/// [`serves`] answers without a lock.
static ANY_FED: AtomicBool = AtomicBool::new(false);

/// The lock mode `rage_tex_lock` +60 calls read (`tex_lock` never passes it
/// to Map).
const READ_LOCK: u8 = 1;

thread_local! {
    /// The mode of the lock `tex_unlock` is closing on this thread (0:
    /// none): the detour in `apps/larp` `hooks.rs` leaves it for the
    /// Unmap the function makes.
    static UNLOCKING: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// The calling thread enters `tex_unlock` (RVA 0x04E8_ABE0 / `rvadb::gpu::TEX_UNLOCK_RVA`) with a lock of
/// `mode` (`rage_tex_lock` +60: 1 read, 2 write, 3 read-write, 4 discard,
/// 5 no-overwrite), or (`None`) has left it. The Unmap it makes takes the
/// mode ([`object_unmapped`]).
pub fn unlocking(mode: Option<u8>) {
    UNLOCKING.set(mode.unwrap_or(0));
}

/// What is known of a title texture (diagnostics: `crate::resource::describe_at`,
/// the check's names).
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Seen {
    creation: Option<crate::resource::Creation>,
    /// The title's return chain at its creation.
    chain: [u64; crate::writers::DEPTH],
    maps: u64,
    /// Unmaps of a read lock, of a lock that may write, with no mode.
    unmaps: [u64; 3],
    /// Uploads at its events (its making included), and the frame of the
    /// last.
    fills: u64,
    filled: u64,
    /// The bytes of its last fill's read that were not there.
    missing: u64,
}

/// Diagnostics: a title texture as [`Seen`] has it.
#[cfg(feature = "diagnostics")]
pub(crate) fn seen(resource: crate::object::This) -> String {
    let frame = crate::frame::current();
    with_objects(|o| match o.seen.get(&(resource as usize)) {
        None => "nothing seen of it".into(),
        Some(s) => format!(
            "created {} (the title's return chain {}), maps {} ({} open), unmaps of a read lock {}, of a lock that \
             may write {}, with no lock mode {}, uploads at its events {} (the last {} frames ago)",
            s.creation.map_or("before the texture events", |c| c.name()),
            crate::writers::chain_text(&s.chain),
            s.maps,
            o.open.get(&(resource as usize)).map_or(0, |e| e.maps.len()),
            s.unmaps[0],
            s.unmaps[1],
            s.unmaps[2],
            s.fills,
            if s.fills > 0 { frame.saturating_sub(s.filled) } else { 0 },
        ),
    })
}

/// A title texture was created (`kind`); counted if the title fills it.
pub(crate) fn object_created(resource: crate::object::This, kind: crate::resource::Creation) {
    if crate::resource::title_fills(resource) {
        add(OBJECT_CREATED + kind.index(), 1);
    }
    // A new object of the title's at this memory: what an earlier object's
    // events said of the bytes there says nothing of this one's (seen in a run:
    // streamed textures created where another object had been filled by an
    // event were taken as filled at their making).
    if kind != crate::resource::Creation::PlacedView {
        if let Some((memory, _)) = crate::resource::texture_memory(resource) {
            with_objects(|o| {
                o.filled.remove(&(memory as u64));
            });
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let chain = crate::writers::title_chain();
        with_objects(|o| {
            o.seen.insert(resource as usize, Seen { creation: Some(kind), chain, ..Seen::default() });
        });
    }
}

/// The title released texture `resource`: what was kept for it goes.
pub(crate) fn object_released(resource: crate::object::This) {
    with_objects(|o| {
        let key = resource as usize;
        o.fed.remove(&key);
        o.open.remove(&key);
        #[cfg(feature = "diagnostics")]
        o.seen.remove(&key);
    });
}

/// A Map of texture `resource` gave the title its memory.
pub(crate) fn object_mapped(resource: crate::object::This) {
    let frame = crate::frame::current();
    with_objects(|o| {
        o.open.entry(resource as usize).or_default().maps.push(frame);
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.maps += 1;
        }
    });
}

/// The title unmapped texture `resource`. The last Unmap of the Maps open
/// on it, if one of their locks may have written (any mode but read; an
/// Unmap with no mode, one not made by `tex_unlock`, counts as a write for a
/// texture the title fills), is the event: the texture's memory goes up
/// whole into every host copy of a texture the title fills there (its own,
/// and for the title's object at an address those of the textures views
/// placed at its memory show), ahead of the next submission's lists. Neither
/// Map nor Unmap names what was written (the Scaleform path maps every level
/// as subresource 0), so the whole texture goes, never less than was
/// written. One the host writes or wrote goes into its own host copy if a
/// lock among them stated a mode that may write ([`lock_written`]); with no
/// mode stated it is not uploaded (counted).
pub(crate) fn object_unmapped(resource: crate::object::This) {
    let mode = UNLOCKING.get();
    let flagged = !crate::resource::title_fills(resource);
    let wrote = crate::texture::host_wrote(resource as usize);
    let host_side = flagged || wrote;
    add(UNMAPS_SEEN, 1);
    match mode {
        0 => add(UNMAP_NO_MODE + usize::from(host_side), 1),
        READ_LOCK => add(UNMAP_READ, 1),
        _ => {}
    }
    let written = mode != READ_LOCK;
    let stated = mode != 0 && mode != READ_LOCK;
    let frame = crate::frame::current();
    let last = with_objects(|o| {
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.unmaps[match mode {
                READ_LOCK => 0,
                0 => 2,
                _ => 1,
            }] += 1;
        }
        let key = resource as usize;
        match o.open.get_mut(&key) {
            // An Unmap with no Map seen: the last.
            None => Some((written, stated)),
            Some(e) => {
                e.maps.pop();
                e.written |= written;
                e.stated |= stated;
                let w = (e.written, e.stated);
                if e.maps.is_empty() {
                    o.open.remove(&key);
                    Some(w)
                } else if w.0 && !e.recent(frame) {
                    // The Maps left open are older than this one's: kept
                    // by their title (counted), not part of this write.
                    add(UNMAP_KEPT_OPEN, 1);
                    e.written = false;
                    e.stated = false;
                    Some(w)
                } else {
                    None
                }
            }
        }
    });
    let Some((written, stated)) = last else {
        add(UNMAP_NOT_LAST, 1);
        return;
    };
    if !written {
        return;
    }
    if host_side {
        add(UNMAP_HOST, 1);
        if stated {
            lock_written(resource, mode, flagged, wrote);
        }
        return;
    }
    if !crate::resource::evented(resource) {
        add(UNMAP_NOT_EVENTED, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    add(UNMAPS_WRITTEN, 1);
    let address = memory as u64;
    let found = if crate::resource::addressed(resource) {
        crate::resource::textures_at(address)
    } else {
        vec![crate::resource::AtAddress {
            resource,
            placed: false,
            desc,
            host: crate::resource::host_copy_made(resource),
        }]
    };
    if feed(address, address as usize, found, Fill::Unmap, &UNMAP_COUNTS, 0, None) == 0 {
        add(UNMAP_NO_HOST, 1);
    }
}

/// The last Unmap of texture `resource` after a lock whose mode may write
/// (`mode`, the closing one's), of a texture whose contents are the host's
/// by its flags (`flagged`: target or unordered access) or because a host
/// copy or resolve wrote it (`wrote`). The lock is the title's statement
/// that the texture's memory holds its contents now, whoever wrote it
/// before: the memory goes up whole into the texture's own host copy, ahead
/// of the next submission's lists (`Host::object_send` moves the copy from
/// the state the queue leaves it in to the copy state and back), and from
/// now on a host copy made after such an event is filled from the memory
/// at its making (`crate::resource::follow_locks`). The texture stays the
/// host's otherwise: the host wrote it stays said (a copy into it recorded
/// before this Unmap and submitted after it lands after this upload, as on
/// the console).
///
/// What the layer cannot know: which bytes the lock wrote. Where a GPU
/// writer (a draw, dispatch or host copy) wrote bytes the CPU did not write
/// again, title memory does not hold them and the upload replaces them with
/// what the memory held. Counted with diagnostics as a list that recorded
/// the texture in a write state since its last such upload (a barrier into
/// a write state with no writer behind it counts too), the first named.
/// Depth and multisampled textures are left out
/// ([`crate::resource::lock_excluded`]).
fn lock_written(resource: crate::object::This, mode: u8, flagged: bool, wrote: bool) {
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    if let Some(why) = crate::resource::lock_excluded(resource) {
        add(LOCK_EXCLUDED, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::debug!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                mode,
                "texture events: a lock wrote a {why} texture the host writes; not uploaded (left out by design)"
            );
        }
        return;
    }
    let first = crate::resource::follow_locks(resource);
    let address = memory as u64;
    // Recorded before the host copy is looked for: one made from here on is
    // filled from this memory at its making (`object_made`).
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = Fill::Unmap;
        p.told = true;
    });
    let host = crate::resource::host_copy_made(resource);
    if wrote {
        add(LOCK_OF_HOST_WROTE, 1);
    }
    #[cfg(feature = "diagnostics")]
    let list_wrote = host.as_ref().is_some_and(|h| h.take_list_write());
    #[cfg(not(feature = "diagnostics"))]
    let list_wrote = false;
    if first {
        static NAMED: AtomicU64 = AtomicU64::new(0);
        if NAMED.fetch_add(1, Relaxed) < 64 {
            #[cfg(feature = "diagnostics")]
            let seen = seen(resource);
            #[cfg(not(feature = "diagnostics"))]
            let seen = "(its creation chain: diagnostics builds)";
            tracing::debug!(
                resource = ?resource,
                at = format_args!("{address:#x}"),
                shape = %crate::resource::shape(resource),
                condition = match (flagged, wrote) {
                    (true, true) => "its flags (target or unordered access) and a host copy or resolve into it",
                    (true, false) => "its flags (target or unordered access)",
                    _ => "a host copy or resolve into it (host_wrote)",
                },
                mode,
                host_copy = %host.as_ref().map_or_else(
                    || "none yet (its making fills it)".to_string(),
                    |h| format!("made, in host layouts {:?}", h.layouts())
                ),
                seen = %seen,
                "texture events: the first lock that writes a texture the host writes or wrote: its lock writes go into \
                 its host copy from now on"
            );
        }
    }
    if list_wrote {
        add(LOCK_GPU_WROTE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                host_wrote = wrote,
                mode,
                "texture events: a lock wrote a texture a list recorded in a write state since its last upload at a \
                 lock (or since its host copy was made): what a GPU writer left where the lock did not write is \
                 replaced by title memory's bytes"
            );
        }
    }
    let Some(host) = host else {
        add(LOCK_NO_HOST, 1);
        return;
    };
    let t = crate::resource::AtAddress { resource, placed: false, desc, host: Some(host) };
    feed(address, address as usize, vec![t], Fill::Unmap, &LOCK_COUNTS, 0, None);
}

/// Texture `resource` (a resource object of ours) is zeroed where the
/// console's CPU and card share its memory: the title's clear of water set
/// A through the targets' CPU pointers, which here point at readback
/// buffers (`crate::copyback::buffers`) and so never reach the card. Its
/// memory is zeroed and goes up whole into its host copy ahead of the next
/// submission's lists, as at a lock that writes it ([`lock_written`]); a
/// host copy made later is filled from it. Without this the card's texture
/// keeps whatever its memory held (a placed texture shares a heap that
/// other textures used before it), and the water simulation that reads it
/// back starts from that. The bytes zeroed, or why none were.
pub fn zeroed(resource: usize) -> Result<u64, &'static str> {
    const WRITE_LOCK: u8 = 2;
    let this = resource as crate::object::This;
    if !crate::resource::is_resource(this) {
        return Err("the texture's resource object is not one of the layer's");
    }
    if crate::resource::lock_excluded(this).is_some() {
        return Err("a depth or multisampled texture");
    }
    let Some((memory, desc)) = crate::resource::texture_memory(this) else {
        return Err("the resource object is no texture, or one at a handle");
    };
    let size = crate::resource::texture_layout(&desc).map_or(0, |t| t.size);
    if memory.is_null() || size == 0 {
        return Err("no console memory or layout");
    }
    // SAFETY: the texture's console memory, its layout's size (no larger
    // than the console's: the layout leaves out the metadata planes); the
    // title wrote these bytes through the CPU pointer on the console.
    unsafe { std::ptr::write_bytes(memory.cast_mut(), 0, size as usize) };
    let flagged = !crate::resource::title_fills(this);
    let wrote = crate::texture::host_wrote(resource);
    WATER_CLEARS_QUEUED.fetch_add(1, Relaxed);
    lock_written(this, WRITE_LOCK, flagged, wrote);
    Ok(size)
}

/// The host copy `host` of texture `resource`, whose contents come from the
/// title's events, was just made (`crate::resource` `hosted`, under its
/// lock): it is filled whole from the texture's memory, which holds what
/// its last event left there, ahead of the next submission's lists, and is
/// fed from then on. One the host wrote is left to the host.
pub(crate) fn object_made(resource: crate::object::This, host: &Arc<crate::resource::HostTexture>) {
    if crate::texture::host_wrote(resource as usize) {
        add(MADE_HOST_WROTE, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    // Until an event of the title's has filled this memory, its making says
    // nothing of when the bytes are complete (seen in a run: streamed textures
    // made for placed views were filled at making and changed some 70 frames
    // later with no event): the copy holds zeros until the first event.
    let Some(from) = with_objects(|o| o.filled.get(&(memory as u64)).filter(|p| p.told).map(|p| p.from)) else {
        return;
    };
    let kind = crate::resource::creation(resource);
    add(OBJECT_MADE + kind.index(), 1);
    let t = crate::resource::AtAddress {
        resource,
        placed: kind == crate::resource::Creation::PlacedView,
        desc,
        host: Some(host.clone()),
    };
    feed(memory as u64, memory as usize, vec![t], Fill::Made, &MADE_COUNTS, from, None);
}

/// Where one class of event counts its uploads: textures uploaded, their
/// bytes, and textures not uploaded, each two (by kind: a texture placed
/// views show, the title's own object).
/// `host_wrote`: whether a texture the host wrote is uploaded too (a
/// lock's write, [`lock_written`]) rather than left to the host.
struct Counts {
    textures: usize,
    bytes: usize,
    left: usize,
    host_wrote: bool,
}

const VIDEO_COUNTS: Counts =
    Counts { textures: VIDEO_TEXTURES, bytes: VIDEO_BYTES, left: VIDEO_LEFT, host_wrote: false };
const UNMAP_COUNTS: Counts =
    Counts { textures: UNMAP_TEXTURES, bytes: UNMAP_BYTES, left: UNMAP_LEFT, host_wrote: false };
const MADE_COUNTS: Counts = Counts { textures: MADE_TEXTURES, bytes: MADE_BYTES, left: MADE_LEFT, host_wrote: false };
const LOCK_COUNTS: Counts = Counts { textures: LOCK_TEXTURES, bytes: LOCK_BYTES, left: LOCK_LEFT, host_wrote: true };

/// The texture memory at `address` (window B) goes up whole, read once,
/// into the host copy of every texture of `found` (textures the title fills
/// whose memory starts there, each detiled in its own layout), ahead of the
/// next submission's lists ([`take_objects`]):
/// at the event, never deferred. Each host copy uploaded is fed from then
/// on ([`serves`]). Not uploaded (counted by kind): a texture with
/// no host copy (its making fills it), one the host wrote (unless `counts`
/// takes those: a lock's write), one with no
/// console layout, a texture made for placed views that does not take its
/// contents from this memory's events. No event is skipped as a repeat.
/// With `from` above 0 only the levels from `from` of each slice go, and
/// only their runs of the memory are read ([`runs`]; a texture whose slices
/// are not the title's goes whole). The textures uploaded.
///
/// A texture of `found` with no host copy and slots waiting for one
/// (`crate::descriptor` `WAITING`) gets its copy here, once the statement is
/// recorded and with no lock of the objects' held: its making fills it from
/// the statement ([`object_made`]) and notes it made, so the next submission
/// makes those slots and then sends the fill, both ahead of its lists.
fn feed(
    address: u64,
    read_at: usize,
    found: Vec<crate::resource::AtAddress>,
    fill: Fill,
    counts: &Counts,
    from: u32,
    video_key: Option<(usize, bool)>,
) -> usize {
    let mut unmade = Vec::new();
    let uploaded = feed_made(address, read_at, found, fill, counts, from, video_key, &mut unmade);
    for resource in unmade {
        if crate::resource::host_copy_stated(resource) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::MAKINGS[crate::descriptor::COPY_AT_STATEMENT].fetch_add(1, Relaxed);
        }
    }
    uploaded
}

/// [`feed`] of the textures that have a host copy; `unmade` takes those that
/// have none. `read_at` is the CPU-side (window-A) pointer when it differs
/// from the GPU-side (window-B) `address` (e.g. `video_written`).
#[allow(clippy::too_many_arguments)]
fn feed_made(
    address: u64,
    read_at: usize,
    found: Vec<crate::resource::AtAddress>,
    fill: Fill,
    counts: &Counts,
    from: u32,
    video_key: Option<(usize, bool)>,
    unmade: &mut Vec<crate::object::This>,
) -> usize {
    let mut jobs = Vec::with_capacity(found.len());
    for t in found {
        let kind = usize::from(!t.placed);
        let Some(host) = t.host else {
            add(counts.left + kind, 1);
            unmade.push(t.resource);
            continue;
        };
        if !counts.host_wrote && crate::texture::host_wrote(t.resource as usize)
            || t.placed && !crate::resource::evented(t.resource)
        {
            add(counts.left + kind, 1);
            continue;
        }
        let key = t.resource as usize;
        // Single `OBJECTS` lock for both `layout` and cached `footprints` (hot for
        // ~90 Hz Bink video plane writebacks).
        let (known_layout, cached_fp) = with_objects(|o| {
            match o.fed.get(&key).filter(|f| std::ptr::eq(f.host.as_ptr(), Arc::as_ptr(&host))) {
                Some(f) => {
                    let fp = f
                        .footprints
                        .iter()
                        .find(|(at, _)| *at == from || (*at == 0 && from == 0))
                        .map(|&(at, ref fp)| (at, fp.clone()));
                    (Some(f.layout.clone()), fp)
                }
                None => (None, None),
            }
        });
        let known_layout_hit = known_layout.is_some();
        let layout = known_layout.or_else(|| {
            let layout = crate::resource::texture_layout(&t.desc)?.planes.first()?.layout.clone();
            if layout.desc.swizzle.xor() {
                return None;
            }
            with_objects(|o| {
                o.fed.insert(key, Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: Vec::new() })
            });
            Some(layout)
        });
        let Some(layout) = layout else {
            add(counts.left + kind, 1);
            continue;
        };
        if from >= layout.desc.mips {
            add(counts.left + kind, 1);
            continue;
        }
        // The levels from `from` of each slice, where its slices are the
        // title's; else all of it.
        let (first, runs) = match runs(&layout, from) {
            Some(r) => (from, r),
            None => (0, vec![(0, layout.size)]),
        };
        let cached = cached_fp
            .and_then(|(at, fp)| (at == first).then_some(fp))
            .or_else(|| {
                if !known_layout_hit || first == from {
                    return None;
                }
                with_objects(|o| {
                    o.fed
                        .get(&key)
                        .and_then(|f| f.footprints.iter().find(|(at, _)| *at == first).map(|(_, f)| f.clone()))
                })
            });
        let footprints = cached.or_else(|| {
            // SAFETY: a live resource.
            let f = Arc::new(footprints(&unsafe { host.texture.GetDesc() }, first, 0)?);
            with_objects(|o| {
                if let Some(fed) = o.fed.get_mut(&key) {
                    fed.footprints.push((first, f.clone()));
                }
            });
            Some(f)
        });
        let Some(footprints) = footprints else {
            add(counts.left + kind, 1);
            continue;
        };
        jobs.push((t.resource, kind, host, layout, footprints, runs));
    }
    if jobs.is_empty() {
        stated(address, fill, from);
        return 0;
    }
    let size = jobs.iter().map(|(_, _, _, layout, _, _)| layout.size as usize).max().unwrap_or(0);
    let runs = if jobs.len() == 1 && jobs[0].5.len() == 1 {
        std::mem::take(&mut jobs[0].5)
    } else {
        union(jobs.iter().flat_map(|(.., runs)| runs.iter().copied()).collect())
    };
    let mut hash = None;
    let total_jobs = jobs.len();
    let video_hosts_sig: Option<(usize, u64)> = match fill {
        Fill::Video { .. } if !check_on() => {
            let mut sig = 0xcbf2_9ce4_8422_2325u64;
            let mut all_fed = true;
            for (_, _, host, _, _, _) in &jobs {
                all_fed &= host.fed();
                sig = (sig ^ (Arc::as_ptr(host) as usize as u64)).wrapping_mul(0x100_0000_01b3);
            }
            Some((if all_fed { total_jobs } else { usize::MAX }, sig))
        }
        _ => None,
    };
    let mut fed = Vec::with_capacity(total_jobs);
    let detile_jobs = |tiled: &[u8]| {
        if check_on() {
            hash = Some(hash_runs(tiled, &runs));
        }
        for (resource, kind, host, layout, f, _) in jobs {
            // A host copy fed already that misses an event keeps the last
            // one's contents: counted apart.
            let Some((buffer, offset, data)) = upload_then(f.total, |_| true, |_, cut| cut) else {
                add(if host.fed() { EVENT_LOST } else { counts.left + kind }, 1);
                continue;
            };
            if !crate::texture::detile_into(&layout, &tiled[..layout.size as usize], data, &f.parts) {
                add(NOT_DETILED, 1);
                if host.fed() {
                    add(EVENT_LOST, 1);
                }
                continue;
            }
            let copies = f
                .parts
                .iter()
                .zip(&f.subresources)
                .map(|(p, &sub)| {
                    let mut footprint = p.footprint;
                    footprint.Offset += offset;
                    (sub, footprint)
                })
                .collect();
            add(counts.textures + kind, 1);
            add(counts.bytes + kind, f.total);
            let first_feed = !host.fed();
            // Queued before the host copy is said fed: a list that finds it
            // fed is submitted after this upload's drain.
            with_queue(|q| {
                q.objects.push(ObjectUpload { host: host.clone(), buffer, at: offset, len: f.total, copies, first_feed });
                OBJECTS_WAITING.store(true, std::sync::atomic::Ordering::Release);
            });
            fed.push((resource, host));
        }
    };
    // Zero-copy detile fast path for synchronous Bink `video_written` planes:
    // Bink just wrote every byte of `[read_at, read_at + size)` (window-A) on
    // this exact thread and holds the player's plane buffers alive across
    // `video_written`. Supports both single-run and multi-run committed planes
    // strictly inside `[0, size)`, checking window-A against `pager::is_committed`
    // as well as committed heaps, detiling directly into upload memory without
    // copying ~6.5 MB/frame into thread-local `READ`.
    let zero_copy_ptr: Option<usize> = if matches!(fill, Fill::Video { .. })
        && !check_on()
        && video_direct_detile_eligible(&runs, size)
    {
        if read_at != 0
            && (crate::regions::in_committed_heap(read_at, size) || crate::pager::is_committed(read_at, size))
        {
            Some(read_at)
        } else if crate::regions::in_committed_heap(address as usize, size)
            || crate::pager::is_committed(address as usize, size)
        {
            Some(address as usize)
        } else {
            None
        }
    } else {
        None
    };
    let mut pending_video_state: Option<((usize, u32), VideoPlaneState)> = None;
    let _missing = if let Some(ptr) = zero_copy_ptr {
        // SAFETY: Bink synchronously wrote `[ptr, ptr + size)` on this thread
        // and keeps the plane buffers alive for the duration of `video_written`;
        // every page was verified committed immediately above.
        let tiled = unsafe { std::slice::from_raw_parts(ptr as *const u8, size) };
        if let (Fill::Video { plane, set }, Some((player, same_set)), Some((hosts_len_or_unfed, hosts_sig))) =
            (fill, video_key, video_hosts_sig)
        {
            let all_fed = hosts_len_or_unfed != usize::MAX;
            let prev = with_objects(|o| o.last_video_planes.get(&(player, plane)).copied());
            let should_hash = same_set;
            if should_hash {
                let cur_digest = video_plane_digest128(tiled);
                if all_fed
                    && video_plane_matches(prev, set, address, size, total_jobs, hosts_sig, cur_digest)
                {
                    note_video_same_set_skip(size);
                    return 0;
                }
                if prev.is_some_and(|p| p.set == set && p.digest.is_some()) {
                    VIDEO_SAME_SET_CHANGED.fetch_add(1, Relaxed);
                }
                pending_video_state = Some((
                    (player, plane),
                    VideoPlaneState { set, address, size, hosts_len: total_jobs, hosts_sig, digest: Some(cur_digest) },
                ));
            } else {
                pending_video_state = Some((
                    (player, plane),
                    VideoPlaneState { set, address, size, hosts_len: total_jobs, hosts_sig, digest: None },
                ));
            }
        }
        note_video_direct_detile(size);
        detile_jobs(tiled);
        0
    } else {
        if matches!(fill, Fill::Video { .. }) && !check_on() {
            VIDEO_DIRECT_DETILE_FALLBACKS.fetch_add(1, Relaxed);
        }
        with_runs(address, size, &runs, Reader::Object, detile_jobs).1
    };
    let uploaded = fed.len();
    if uploaded == 0 {
        stated(address, fill, from);
        return 0;
    }
    if uploaded == total_jobs
        && let Some((key, state)) = pending_video_state
    {
        with_objects(|o| {
            o.last_video_planes.insert(key, state);
        });
    } else if let (Fill::Video { plane, .. }, Some((player, _))) = (fill, video_key) {
        with_objects(|o| {
            o.last_video_planes.remove(&(player, plane));
        });
    } else if !matches!(fill, Fill::Video { .. }) {
        let end = address.saturating_add(size as u64);
        with_objects(|o| {
            if !o.last_video_planes.is_empty() {
                o.last_video_planes.retain(|_, v| {
                    let v_end = v.address.saturating_add(v.size as u64);
                    end <= v.address || address >= v_end
                });
            }
        });
    }
    for (_resource, host) in fed {
        if !host.feed() {
            ANY_FED.store(true, Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            let frame = crate::frame::current();
            with_objects(|o| {
                if let Some(s) = o.seen.get_mut(&(_resource as usize)) {
                    s.fills += 1;
                    s.filled = frame;
                    s.missing = _missing;
                }
            });
        }
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told |= !matches!(fill, Fill::Made);
        p.from = from;
        p.runs = runs;
        p.events += 1;
        p.size = size;
        p.hash = hash;
        p.frame = frame;
        p.checked = 0;
    });
    uploaded
}

static VIDEO_DIRECT_DETILE_HITS: AtomicU64 = AtomicU64::new(0);
static VIDEO_DIRECT_DETILE_BYTES: AtomicU64 = AtomicU64::new(0);
static VIDEO_DIRECT_DETILE_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static VIDEO_SAME_SET_SKIPPED: AtomicU64 = AtomicU64::new(0);
static VIDEO_SAME_SET_SKIPPED_BYTES: AtomicU64 = AtomicU64::new(0);
static VIDEO_SAME_SET_CHANGED: AtomicU64 = AtomicU64::new(0);

/// Stage 0 counters `(hits, bytes, fallbacks)` for zero-copy synchronous
/// video-plane detiling directly into upload buffers (eliminates `~6.5 MB/f`
/// thread-local `READ` plane copies).
#[cfg(any(feature = "diagnostics", test))]
pub(crate) fn video_direct_detile_stats() -> (u64, u64, u64) {
    (
        VIDEO_DIRECT_DETILE_HITS.load(Relaxed),
        VIDEO_DIRECT_DETILE_BYTES.load(Relaxed),
        VIDEO_DIRECT_DETILE_FALLBACKS.load(Relaxed),
    )
}

/// Stage 0 counters `(skipped_planes, skipped_bytes, changed_on_same_set)` for
/// GH #89 duplicate Bink `video_written` plane elision.
#[cfg(any(feature = "diagnostics", test))]
pub(crate) fn video_same_set_skip_stats() -> (u64, u64, u64) {
    (
        VIDEO_SAME_SET_SKIPPED.load(Relaxed),
        VIDEO_SAME_SET_SKIPPED_BYTES.load(Relaxed),
        VIDEO_SAME_SET_CHANGED.load(Relaxed),
    )
}

/// Fast, allocation-free, full-buffer 128-bit digest (4-lane unrolled `u64`
/// mixing + tail + length) used only after a Bink player repeats the same `set`.
#[inline]
fn video_plane_digest128(bytes: &[u8]) -> [u64; 2] {
    const P0: u64 = 0x9E37_79B1_85EB_CA87;
    const P1: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P2: u64 = 0x1656_67B1_9E37_79F9;
    const P3: u64 = 0x85EB_CA77_C2B2_AE63;
    let mut a = P0 ^ (bytes.len() as u64);
    let mut b = P1.wrapping_add(bytes.len() as u64);
    let mut c = P2;
    let mut d = P3;
    let mut chunks = bytes.chunks_exact(32);
    for ch in &mut chunks {
        let w0 = u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
        let w1 = u64::from_le_bytes([ch[8], ch[9], ch[10], ch[11], ch[12], ch[13], ch[14], ch[15]]);
        let w2 = u64::from_le_bytes([ch[16], ch[17], ch[18], ch[19], ch[20], ch[21], ch[22], ch[23]]);
        let w3 = u64::from_le_bytes([ch[24], ch[25], ch[26], ch[27], ch[28], ch[29], ch[30], ch[31]]);
        a = (a ^ w0).wrapping_mul(P1).rotate_left(27);
        b = (b ^ w1).wrapping_mul(P2).rotate_left(31);
        c = (c ^ w2).wrapping_mul(P3).rotate_left(29);
        d = (d ^ w3).wrapping_mul(P0).rotate_left(33);
    }
    let rem = chunks.remainder();
    let mut tail = rem.chunks_exact(8);
    for ch in &mut tail {
        let w = u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
        a = (a ^ w).wrapping_mul(P1).rotate_left(27);
        b = b.wrapping_add(w.rotate_left(17)).wrapping_mul(P3);
    }
    for &byte in tail.remainder() {
        c = (c ^ u64::from(byte)).wrapping_mul(P2).rotate_left(11);
        d = d.wrapping_add(u64::from(byte)).wrapping_mul(P0);
    }
    let mut h0 = (a ^ c.rotate_left(13)).wrapping_mul(P1);
    h0 ^= h0 >> 33;
    h0 = h0.wrapping_mul(P2);
    h0 ^= h0 >> 29;
    let mut h1 = (b ^ d.rotate_left(19)).wrapping_mul(P3);
    h1 ^= h1 >> 31;
    h1 = h1.wrapping_mul(P0);
    h1 ^= h1 >> 27;
    [h0, h1]
}

#[inline]
fn video_plane_matches(
    prev: Option<VideoPlaneState>,
    set: u32,
    address: u64,
    size: usize,
    hosts_len: usize,
    hosts_sig: u64,
    digest: [u64; 2],
) -> bool {
    let Some(p) = prev else {
        return false;
    };
    p.set == set
        && p.address == address
        && p.size == size
        && p.hosts_len == hosts_len
        && p.hosts_sig == hosts_sig
        && p.digest == Some(digest)
}

fn note_video_same_set_skip(bytes: usize) {
    let hits = VIDEO_SAME_SET_SKIPPED.fetch_add(1, Relaxed) + 1;
    let total_bytes = VIDEO_SAME_SET_SKIPPED_BYTES.fetch_add(bytes as u64, Relaxed) + bytes as u64;
    if hits == 1 || hits % 256 == 0 {
        tracing::info!(
            video_same_set_skipped = hits,
            video_same_set_skipped_mb = format_args!("{:.1}", total_bytes as f64 / (1024.0 * 1024.0)),
            video_same_set_changed = VIDEO_SAME_SET_CHANGED.load(Relaxed),
            "texevents: skipped duplicate Bink video-plane detile/upload (GH #89)"
        );
    }
}

/// Returns `true` when all written video-plane `runs` are non-empty and strictly
/// inside `[0, size)`, allowing direct detile from the committed Bink plane
/// buffer straight into the D3D12 upload buffer without copying into `READ`.
#[inline]
fn video_direct_detile_eligible(runs: &[(u64, u64)], size: usize) -> bool {
    if size == 0 || runs.is_empty() {
        return false;
    }
    let size_u64 = size as u64;
    runs.iter()
        .all(|&(off, len)| len > 0 && off.checked_add(len).is_some_and(|end| end <= size_u64))
}

fn note_video_direct_detile(bytes: usize) {
    let hits = VIDEO_DIRECT_DETILE_HITS.fetch_add(1, Relaxed) + 1;
    let total_bytes = VIDEO_DIRECT_DETILE_BYTES.fetch_add(bytes as u64, Relaxed) + bytes as u64;
    if hits == 1 || hits % 256 == 0 {
        tracing::info!(
            video_direct_detile_hits = hits,
            video_direct_detile_bytes = total_bytes,
            video_direct_detile_mb = format_args!("{:.1}", total_bytes as f64 / (1024.0 * 1024.0)),
            video_direct_detile_fallbacks = VIDEO_DIRECT_DETILE_FALLBACKS.load(Relaxed),
            "texevents: video-plane direct-to-upload detile active"
        );
    }
}

/// Whether an event of the title's has said the memory of texture object
/// `resource` written ([`Filled`] `told`): a host copy made from here on is
/// filled from it ([`object_made`]).
pub(crate) fn object_told(resource: crate::object::This) -> bool {
    crate::resource::texture_memory(resource)
        .is_some_and(|(memory, _)| with_objects(|o| o.filled.get(&(memory as u64)).is_some_and(|p| p.told)))
}

/// An event of the title's (`fill`, from level `from`) said the memory at
/// `address` written and no texture there was uploaded (none has a host
/// copy yet, or none could take it). The statement stands whoever heard it:
/// a host copy made from here on is filled from this memory at its making
/// ([`object_made`]), as after an event that uploaded. A texture the title
/// makes, locks, fills and unlocks before its first use is such a one.
/// Nothing is read, so the check has no hash of this event.
fn stated(address: u64, fill: Fill, from: u32) {
    if matches!(fill, Fill::Made) {
        return;
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told = true;
        p.from = from;
        p.runs.clear();
        p.events += 1;
        p.size = 0;
        p.hash = None;
        p.frame = frame;
        p.checked = 0;
    });
}

/// The video player wrote back the set `set` of `player`
/// (`tex_bink_writeback_frame_planes` RVA 0x0532_F140 / `rvadb::gpu::TEX_BINK_WRITEBACK_FRAME_PLANES_RVA`, at the end of
/// `tex_bink_decode_frame` after the decode was waited for): `planes` are
/// its present planes, (index in the set, pointer in window A). Each plane
/// is read whole at its window-B address, where the title created its
/// texture, and detiled into upload memory for every title texture there
/// that has a host copy (the title's own object, and the textures placed
/// views of its memory show); the copies go ahead of the next submission's
/// lists ([`take_objects`]). No event is skipped as a repeat.
pub fn video_written(windows: crate::streamed::Windows, player: usize, set: u32, planes: &[(u32, usize)]) {
    let _zone = larp_tracy::zone!("texture events: video planes written back");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    add(VIDEO_WRITEBACKS, 1);
    let same_set = with_objects(|o| o.last_set.insert(player, set)) == Some(set);
    if same_set {
        add(VIDEO_SAME_SET, 1);
    }
    for &(plane, at) in planes {
        let address = windows.bound(at) as u64;
        video_plane(player, address, at, plane, set, same_set);
    }
    #[cfg(feature = "diagnostics")]
    add(VIDEO_US, began.elapsed().as_micros() as u64);
}

/// One plane of [`video_written`], at window-B `address` (window-A `at`).
fn video_plane(player: usize, address: u64, at: usize, plane: u32, set: u32, same_set: bool) {
    let found = crate::resource::textures_at(address);
    if found.is_empty() {
        add(VIDEO_NO_TEXTURE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                window_b = format_args!("{address:#x}"),
                window_a = format_args!("{at:#x}"),
                plane,
                set,
                object_at_window_a = !crate::resource::textures_at(at as u64).is_empty(),
                "texture events: a video plane written back with no texture the title fills at its address"
            );
        }
        return;
    }
    if feed(address, at, found, Fill::Video { plane, set }, &VIDEO_COUNTS, 0, Some((player, same_set))) > 0 {
        add(VIDEO_PLANES, 1);
    }
}

/// Whether `resource`'s host copy gets its contents at the title's events
/// (it is fed: [`feed`]), asked at a use (`crate::texture::used`).
/// Counted, and with the check its memory is compared, once a frame, with
/// its hash at the address's last event.
#[cfg(feature = "diagnostics")]
pub(crate) fn serves(resource: crate::object::This) -> bool {
    if !ANY_FED.load(Relaxed) || !crate::resource::host_copy_made(resource).is_some_and(|h| h.fed()) {
        return false;
    }
    add(SERVED, 1);
    if check_on() {
        fed_check(resource);
    }
    true
}

/// Fed textures found changed after their event at a use, since the start:
/// video planes, other texture objects.
#[cfg(feature = "diagnostics")]
static CHANGED_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The check at a use of a fed texture: its memory now against its hash at
/// the address's last event, at most once a frame per address. A
/// difference is a write after the event with no event after it, as seen
/// by a list recorded now: counted once per change, the first 16 of each
/// kind named. A texture with a Map open is not looked at (counted): its
/// event, the Unmap, is still to come. Of textures other than video planes
/// at most `OBJECT_BYTES` are hashed a frame (the rest counted).
#[cfg(feature = "diagnostics")]
fn fed_check(resource: crate::object::This) {
    const OBJECT_BYTES: u64 = 64 << 20;
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static SPENT: AtomicU64 = AtomicU64::new(0);
    let Some((memory, _)) = crate::resource::texture_memory(resource) else { return };
    let address = memory as u64;
    let frame = crate::frame::current();
    if FRAME.swap(frame, Relaxed) != frame {
        SPENT.store(0, Relaxed);
    }
    let Some((size, runs, hash, events, fill)) = with_objects(|o| {
        if o.open.get(&(resource as usize)).is_some_and(|e| e.recent(frame)) {
            add(CHECK_MAPPED, 1);
            return None;
        }
        let p = o.filled.get_mut(&address)?;
        if p.checked == frame {
            return None;
        }
        let video = matches!(p.fill, Fill::Video { .. });
        if !video && SPENT.load(Relaxed) + p.size as u64 > OBJECT_BYTES {
            add(CHECK_OVER, 1);
            return None;
        }
        p.checked = frame;
        let runs = if p.runs.is_empty() { vec![(0, p.size as u64)] } else { p.runs.clone() };
        Some((p.size, runs, p.hash?, p.events, p.fill))
    }) else {
        return;
    };
    let video = matches!(fill, Fill::Video { .. });
    if !video {
        SPENT.fetch_add(size as u64, Relaxed);
    }
    let began = std::time::Instant::now();
    let (now, _) = with_runs(address, size, &runs, Reader::Check, |b| hash_runs(b, &runs));
    add(CHECK_BYTES, runs.iter().map(|r| r.1).sum());
    add(if video { VIDEO_CHECKED } else { OBJECT_CHECKED }, 1);
    if now != hash {
        // Counted once per change: the hash now stands for the event's.
        let since = with_objects(|o| {
            let p = o.filled.get_mut(&address)?;
            (p.events == events).then(|| {
                p.hash = Some(now);
                frame.saturating_sub(p.frame)
            })
        });
        if let Some(since) = since {
            add(if video { VIDEO_CHANGED } else { OBJECT_CHANGED }, 1);
            CHANGED_ALL[usize::from(!video)].fetch_add(1, Relaxed);
            static SAID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
            if SAID[usize::from(!video)].fetch_add(1, Relaxed) < 16 {
                match fill {
                    Fill::Video { plane, set } => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        plane,
                        set,
                        frames_since_event = since,
                        "texture events: a video plane changed after its event (its bytes at a use differ from those \
                         its last write-back uploaded, and no write-back came since)"
                    ),
                    _ => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        event = ?fill,
                        frames_since_event = since,
                        texture = %crate::resource::describe_at(address, Some(resource)),
                        "texture events: a texture object changed after its event (its bytes at a use differ from \
                         those its last event uploaded, and no event came since: a writer with no event)"
                    ),
                }
            }
        }
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

static OBJECTS_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The uploads into title texture objects' host copies that wait (`Host::
/// object_send`, ahead of the submission's lists: their copy takes each
/// texture from the layouts the lists submitted so far left it in and
/// back).
/// `LARP_OBJECT_DEDUP` (default ON; `0`/`off`/`false`/`no` disables; `20-tequila 27d787d` / VODKA v0.7.1):
/// drops overwritten contiguous same-texture `ObjectUpload` copies before recording.
#[inline(always)]
const fn object_dedup_enabled() -> bool {
    true
}

type ObjectCopy = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);

/// Drops from `uploads` (in recording order) each copy that a later upload in
/// the same contiguous run into one texture (`same`) overwrites whole, and drops
/// any upload left with zero copies (`W9C-4` / `20-tequila 27d787d`).
fn drop_overwritten_copies<T>(
    uploads: &mut Vec<T>,
    same: impl Fn(&T, &T) -> bool,
    copies: impl Fn(&mut T) -> &mut Vec<ObjectCopy>,
) {
    let before = uploads.len();
    let mut dropped = 0u64;
    for run in uploads.chunk_by_mut(|a, b| same(a, b)) {
        if run.len() < 2 {
            continue;
        }
        let mut seen = std::collections::BTreeSet::new();
        for upload in run.iter_mut().rev() {
            let c = copies(upload);
            let had = c.len();
            retain_object_copies(c, &mut seen);
            dropped += (had - c.len()) as u64;
        }
    }
    if dropped != 0 {
        uploads.retain_mut(|u| !copies(u).is_empty());
        tracing::trace!(
            dropped,
            uploads_dropped = before - uploads.len(),
            "texture events: overwritten object copies dropped"
        );
    }
}

fn retain_object_copies(
    copies: &mut Vec<ObjectCopy>,
    seen: &mut std::collections::BTreeSet<(u32, i32, u32, u32, u32)>,
) {
    let keep: Vec<bool> = copies
        .iter()
        .rev()
        .map(|(sub, at)| {
            let f = at.Footprint;
            seen.insert((*sub, f.Format.0, f.Width, f.Height, f.Depth))
        })
        .collect();
    let mut keep = keep.into_iter().rev();
    copies.retain(|_| keep.next().unwrap_or(true));
}

fn dedup_taken_objects(mut uploads: Vec<ObjectUpload>) -> Vec<ObjectUpload> {
    if uploads.len() > 1 && object_dedup_enabled() {
        drop_overwritten_copies(&mut uploads, |a, b| Arc::ptr_eq(&a.host, &b.host), |u| &mut u.copies);
    }
    uploads
}

pub(crate) fn take_objects() -> Vec<ObjectUpload> {
    if !OBJECTS_WAITING.load(std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    let uploads = with_queue(|q| {
        OBJECTS_WAITING.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut q.objects)
    });
    dedup_taken_objects(uploads)
}

/// Conditional variant of [`take_objects`] for `COMPUTE` submissions: leaves
/// non-bindless, unreferenced video-plane uploads queued for the next
/// `GRAPHICS` `PreBatch` instead of triggering a standalone `GRAPHICS`
/// `ExecuteCommandLists` stall inside a compute submission's `Begin` stage.
pub(crate) fn take_objects_if(pred: impl FnOnce(&[ObjectUpload]) -> bool) -> Vec<ObjectUpload> {
    if !OBJECTS_WAITING.load(std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    let uploads = with_queue(|q| {
        if q.objects.is_empty() {
            OBJECTS_WAITING.store(false, std::sync::atomic::Ordering::Release);
            return Vec::new();
        }
        if !pred(&q.objects) {
            return Vec::new();
        }
        OBJECTS_WAITING.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut q.objects)
    });
    dedup_taken_objects(uploads)
}

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    /// The upload memory and the offset of its bytes, with the shape that
    /// lays them out; none: no copy.
    from: Option<(Arc<crate::host::PooledUpload>, u64, Arc<Shape>)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// True when `next` is a neighboring write in the same drain to the exact
    /// same `Hosted` with the same complete subresource layout (`09-darner`),
    /// allowing `texture_drain` to elide the overwritten copy.
    pub(crate) fn superseded_by(&self, next: &Self) -> bool {
        Arc::ptr_eq(&self.hosted, &next.hosted)
            && matches!((&self.from, &next.from), (Some((_, _, a)), Some((_, _, b))) if Arc::ptr_eq(a, b))
    }

    /// The upload memory it copies from, to hold until its submission
    /// finished.
    pub(crate) fn buffer(&self) -> Option<Arc<crate::host::PooledUpload>> {
        self.from.as_ref().map(|(buffer, _, _)| buffer.clone())
    }

    /// Cached capacity in bytes of the upload buffer backing [`Upload::copies`]
    /// (`0` if none), avoiding a COM `GetDesc()` per copy during validation.
    #[inline]
    pub(crate) fn buffer_capacity(&self) -> u64 {
        self.from.as_ref().map_or(0, |(buffer, _, _)| buffer.capacity_bytes())
    }

    /// The upload buffer, and per subresource of the host texture the
    /// footprint of its bytes in it (zero-alloc iterator, `09-darner`).
    pub(crate) fn copies(
        &self,
    ) -> Option<(&ID3D12Resource, impl Iterator<Item = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> + '_)> {
        let (buffer, offset, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f.parts.iter().zip(&f.subresources).map(move |(p, &sub)| {
            let mut footprint = p.footprint;
            footprint.Offset += offset;
            (sub, footprint)
        });
        Some((buffer.resource(), copies))
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    /// Slots showing that texture, whose memory the title released: made
    /// null, if they still show it, once the lists sent by then have
    /// finished ([`linger`]).
    pub(crate) unbind: Vec<(u64, Arc<Hosted>)>,
    pub(crate) uploads: Vec<Upload>,
    pub(crate) mirrors: Vec<u64>,
    /// Slots made again after the drain's copy when a placed texture's first
    /// resident mip level changes (`LARP_FILLED_LEVELS`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) remakes: Vec<u64>,
}

/// What waits for the submission about to start (`Host::texture_send`):
/// the uploads in event order, those that waited without bytes read and
/// detiled now. None if nothing waits.
/// Collects descriptor slot handles for persistent virtual mip textures whose
/// mip-in upload submission has now ordered before every reader (`finished + 1 >= upload_sub`),
/// lowering their `min_lod` right before `Host::texture_send` runs `remake_batch`.
fn take_virtual_lod_remakes() -> Vec<u64> {
    if !VIRTUAL_LOWER_PENDING.load(std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    let finished = crate::host::finished();
    let lowered: Vec<(u64, u32)> = {
        let mut list = VIRTUAL_PENDING_LOWER.lock().unwrap_or_else(|e| e.into_inner());
        let mut ready = Vec::new();
        list.retain(|(handle, weak)| {
            let Some(hosted) = weak.upgrade() else { return false };
            match hosted.poll_lower_virtual_lod(finished) {
                Some(new_min) => {
                    ready.push((*handle, new_min));
                    false
                }
                None => true,
            }
        });
        VIRTUAL_LOWER_PENDING.store(!list.is_empty(), std::sync::atomic::Ordering::Release);
        ready
    };
    if lowered.is_empty() {
        return Vec::new();
    }
    with_registry(|r| {
        let mut slots = Vec::new();
        for (handle, new_min) in lowered {
            if let Some(e) = r.entries.get_mut(&handle) {
                e.first = new_min;
            }
            if let Some(list) = r.by_address.get(&handle) {
                slots.extend(list.iter().map(|(s, _)| *s));
            }
        }
        slots
    })
}

pub(crate) fn take() -> Option<Drained> {
    let mut virtual_remakes = take_virtual_lod_remakes();
    let _zone = larp_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            settle(frame);
            check(frame);
            mips::frame();
        }
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // Every upload that waits has its bytes before it leaves the queue,
    // where a release of its memory still finds it: the drain reads those
    // the texture thread has not reached, and waits for the one it is in.
    filled_watch();
    static DRAIN_SEQ: AtomicU64 = AtomicU64::new(1);
    let drain_id = loop {
        let id = DRAIN_SEQ.fetch_add(1, Relaxed);
        if id != 0 {
            break id;
        }
    };
    let (pending, mirrors, unbind, mut remakes) = loop {
        let unread: Vec<Arc<Late>> = with_queue(|q| {
            let first = q.advance_terminal(None);
            let unread = |p: &&Pending| {
                p.late.left_by.load(std::sync::atomic::Ordering::Acquire) != drain_id
                    && matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading)
            };
            q.uploads[first..].iter().filter(unread).map(|p| p.late.clone()).collect()
        });
        // First pass in reverse order without blocking on items workers are
        // actively reading from the front, so the submit thread and background
        // texture workers cooperate on opposite ends of a burst.
        for late in unread.iter().rev() {
            if read_late_inner(late, true, false) {
                late.left_by.store(drain_id, std::sync::atomic::Ordering::Release);
            }
        }
        // Second pass waits for any items still being finished by workers.
        for late in &unread {
            if late.left_by.load(std::sync::atomic::Ordering::Acquire) == drain_id {
                continue;
            }
            if read_late(late, true) {
                late.left_by.store(drain_id, std::sync::atomic::Ordering::Release);
            }
        }
        let taken = with_queue(|q| {
            let is_left = |p: &Pending| p.late.left_by.load(std::sync::atomic::Ordering::Acquire) == drain_id;
            let first = q.advance_terminal(None);
            if q.uploads[first..].iter().any(|p| !is_left(p) && matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading)) {
                return None;
            }
            let (ready, mirrors) = if q.uploads.iter().any(is_left) {
                let (kept, ready): (Vec<Pending>, Vec<Pending>) =
                    std::mem::take(&mut q.uploads).into_iter().partition(is_left);
                q.uploads = kept;
                q.first_unread = 0;
                if ready.is_empty() && q.unbind.is_empty() && q.remakes.is_empty() && virtual_remakes.is_empty() {
                    return Some(None);
                }
                // Retain pending mirrors while deferred uploads remain queued for the allocator.
                (ready, Vec::new())
            } else {
                if q.uploads.is_empty()
                    && q.mirrors.is_empty()
                    && q.unbind.is_empty()
                    && q.remakes.is_empty()
                    && virtual_remakes.is_empty()
                {
                    return Some(None);
                }
                (std::mem::take(&mut q.uploads), std::mem::take(&mut q.mirrors))
            };
            q.taken();
            Some(Some((ready, mirrors, std::mem::take(&mut q.unbind), std::mem::take(&mut q.remakes))))
        });
        match taken {
            Some(taken) => break taken?,
            None => continue,
        }
    };
    if !virtual_remakes.is_empty() {
        remakes.append(&mut virtual_remakes);
    }
    add(DRAINS, 1);
    let mut uploads = Vec::with_capacity(pending.len());
    #[cfg(feature = "diagnostics")]
    let now = crate::frame::current();
    for p in pending {
        let late = p.late;
        late.hosted.queued.fetch_sub(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        waited(now.saturating_sub(p.frame), late.hosted.ready());
        let from = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(Some((buffer, offset)), _) => Some((buffer, offset, late.shape.clone())),
            _ => None,
        };
        if let Some((_, _, shape)) = &from
            && let Some(Some(f)) = shape.footprints.get()
        {
            add(COPIES, f.parts.len() as u64);
        }
        uploads.push(Upload { hosted: late.hosted.clone(), from });
    }
    #[cfg(feature = "diagnostics")]
    add(DRAIN_US, began.elapsed().as_micros() as u64);
    Some(Drained { unbind, uploads, mirrors, remakes })
}

/// The fallback host shader-read state for non-copy-eligible registry textures.
#[allow(dead_code)]
pub(crate) fn shader_read() -> D3D12_RESOURCE_STATES {
    SHADER_READ
}

/// Diagnostics builds check: the bytes of every entry are hashed at its
/// upload and again, round robin, at the first drain of each frame when
/// `LARP_DIAG_CHECKS=1` is explicitly enabled.
#[inline]
fn check_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::perf_flags::diag_checks()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

/// The check's part of a frame: up to `CHECK_BYTES_A_FRAME` of entries'
/// bytes hashed again, each compared with its hash at its upload. A change
/// is followed ([`follow`]): a later event at the entry's address settles
/// it (a creation view written before its bytes, which the swap-in's view
/// supersedes); one with none is a class with no event.
#[cfg(feature = "diagnostics")]
fn check(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: check");
    const CHECK_BYTES_A_FRAME: usize = 64 << 20;
    if !check_on() {
        return;
    }
    let batch: Vec<(u64, Arc<Shape>, blake3::Hash, u64)> = with_registry(|r| {
        let mut batch = Vec::new();
        let mut sum = 0;
        let cursor = r.cursor;
        let mut last = None;
        for (&a, e) in r.entries.range(cursor..).chain(r.entries.range(..cursor)) {
            if sum >= CHECK_BYTES_A_FRAME {
                break;
            }
            last = Some(a);
            if let Some(hash) = e.hash {
                sum += e.shape.size;
                batch.push((a, e.shape.clone(), hash, e.serial));
            }
        }
        r.cursor = last.map_or(0, |a| a + 1);
        batch
    });
    let began = std::time::Instant::now();
    for (address, shape, hash, serial) in batch {
        let (now, _) = with_runs(address, shape.size, &shape.runs, Reader::Check, |b| hash_runs(b, &shape.runs));
        add(CHECK_BYTES, shape.runs.iter().map(|r| r.1).sum());
        if now == hash {
            continue;
        }
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&address)
                && e.serial == serial
            {
                e.hash = Some(now);
                let seen = format!("changed {} frames after its event", frame.saturating_sub(e.frame));
                follow(CHANGED, (address, serial), None, frame, seen);
            }
        });
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// What an entry is doubted for: its bytes changed after its event (the
/// check), an event named memory it holds, a write of ours landed in it,
/// the levels it shows were not all there at its read.
#[cfg(feature = "diagnostics")]
const CHANGED: usize = 0;
#[cfg(feature = "diagnostics")]
const OVERLAP: usize = 1;
#[cfg(feature = "diagnostics")]
const OWN_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
const NOT_THERE: usize = 3;
#[cfg(feature = "diagnostics")]
const DOUBTS: usize = 4;

/// Frames a doubt is followed before it is said to stand: no later event
/// came at the entry's address (or, for an overlap, at either entry's).
#[cfg(feature = "diagnostics")]
const WAIT: u64 = 120;

/// A doubt about an entry (address, the number of its event), and for an
/// overlap the other entry; the frame it was found in and what was seen.
#[cfg(feature = "diagnostics")]
struct Doubt {
    kind: usize,
    entry: (u64, u64),
    other: Option<(u64, u64)>,
    found: u64,
    seen: String,
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Doubts {
    open: Vec<Doubt>,
    /// The open ones and those found standing: a doubt is followed once.
    known: std::collections::HashSet<(usize, (u64, u64), Option<(u64, u64)>)>,
}

#[cfg(feature = "diagnostics")]
static DOUBTED: Mutex<Option<Doubts>> = Mutex::new(None);

/// Since the start, per kind of doubt: found, settled by a later event at
/// the address, settled by the entry leaving (a release), standing after
/// [`WAIT`] frames, not followed (over the bound); the most frames a
/// settled one took.
#[cfg(feature = "diagnostics")]
static FOLLOWED: [[AtomicU64; 7]; DOUBTS] = [const { [const { AtomicU64::new(0) }; 7] }; DOUBTS];
#[cfg(feature = "diagnostics")]
const FOUND: usize = 0;
#[cfg(feature = "diagnostics")]
const SUPERSEDED: usize = 1;
#[cfg(feature = "diagnostics")]
const LEFT: usize = 2;
#[cfg(feature = "diagnostics")]
const STANDING: usize = 3;
#[cfg(feature = "diagnostics")]
const UNFOLLOWED: usize = 4;
#[cfg(feature = "diagnostics")]
const LONGEST: usize = 5;
/// The frames the settled ones took, summed.
#[cfg(feature = "diagnostics")]
const TOOK: usize = 6;

/// Doubts followed at once, at most.
#[cfg(feature = "diagnostics")]
const OPEN_BOUND: usize = 1 << 16;

/// Follows a doubt about `entry` (and `other`) found in `frame`. Called
/// with the registry's lock held.
#[cfg(feature = "diagnostics")]
fn follow(kind: usize, entry: (u64, u64), other: Option<(u64, u64)>, found: u64, seen: String) {
    let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Doubts::default);
    if !d.known.insert((kind, entry, other)) {
        return;
    }
    FOLLOWED[kind][FOUND].fetch_add(1, Relaxed);
    if d.open.len() >= OPEN_BOUND {
        d.known.remove(&(kind, entry, other));
        FOLLOWED[kind][UNFOLLOWED].fetch_add(1, Relaxed);
        return;
    }
    d.open.push(Doubt { kind, entry, other, found, seen });
}

/// How an entry stands against a doubt about its event `serial`: still
/// that event's (`None`), or settled: by a later event at its address
/// (true), by leaving the registry (false).
#[cfg(feature = "diagnostics")]
fn settled(r: &Registry, (address, serial): (u64, u64)) -> Option<bool> {
    match r.entries.get(&address) {
        Some(e) if e.serial == serial => None,
        Some(_) => Some(true),
        None => Some(false),
    }
}

/// An entry as a log line says it.
#[cfg(feature = "diagnostics")]
fn described(r: &Registry, address: u64, frame: u64) -> String {
    const KINDS: [&str; 4] = ["new address", "same address other levels", "same address another texture", "same texture again"];
    match r.entries.get(&address) {
        Some(e) => format!(
            "{address:#x}+{:#x} (read {:#x}) first level {} of {}, by a {} event {} frames ago (the title's return \
             chain {}), description {:x?}",
            e.shape.len,
            e.shape.size,
            e.first,
            e.shape.layout.desc.mips,
            KINDS[e.kind],
            frame.saturating_sub(e.frame),
            crate::writers::chain_text(&e.chain),
            e.key,
        ),
        None => format!("{address:#x} (no entry)"),
    }
}

/// Settles the doubts a later event or a release answered, and says the
/// first that stood for [`WAIT`] frames.
#[cfg(feature = "diagnostics")]
fn settle(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: settle");
    const SAID_BOUND: u64 = 32;
    static SAID: [AtomicU64; DOUBTS] = [const { AtomicU64::new(0) }; DOUBTS];
    let open = {
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        match d.as_mut() {
            Some(d) if !d.open.is_empty() => std::mem::take(&mut d.open),
            _ => return,
        }
    };
    with_registry(|r| {
        let mut kept = Vec::with_capacity(open.len());
        let mut done = Vec::new();
        for doubt in open {
            let answer = match doubt.other {
                // An overlap stands while both entries are there and their
                // ranges meet, whatever events came at their addresses (the
                // same view written again leaves it as it was).
                Some(other) if doubt.kind == OVERLAP => {
                    let range = |a: u64| r.entries.get(&a).map(|e| (a, a + e.shape.len.max(1)));
                    match (range(doubt.entry.0), range(other.0)) {
                        (Some(a), Some(b)) => (a.1 <= b.0 || b.1 <= a.0).then_some(true),
                        _ => Some(false),
                    }
                }
                _ => settled(r, doubt.entry),
            };
            let took = frame.saturating_sub(doubt.found);
            let count = &FOLLOWED[doubt.kind];
            match answer {
                Some(superseded) => {
                    count[if superseded { SUPERSEDED } else { LEFT }].fetch_add(1, Relaxed);
                    count[LONGEST].fetch_max(took, Relaxed);
                    count[TOOK].fetch_add(took, Relaxed);
                    done.push((doubt.kind, doubt.entry, doubt.other));
                }
                None if took >= WAIT => {
                    count[STANDING].fetch_add(1, Relaxed);
                    if SAID[doubt.kind].fetch_add(1, Relaxed) < SAID_BOUND {
                        let what = [
                            "an entry's bytes changed after its event and no later event came at its address (a class \
                             with no event)",
                            "an event named memory an entry of another start holds and neither has had a later event \
                             or left (a release with no event, or shown ranges that overlap)",
                            "a write of ours landed in an entry's range and it has had no later event (a level shown \
                             before its bytes, or a release with no event)",
                            "the levels an entry shows were not all there at its read and it has had no later event \
                             or release (zeros shown where the bytes were missing)",
                        ][doubt.kind];
                        tracing::warn!(
                            entry = %described(r, doubt.entry.0, frame),
                            other = %doubt.other.map_or(String::new(), |(a, _)| described(r, a, frame)),
                            seen = %doubt.seen,
                            frames_since_found = took,
                            "texture events: {what}, {WAIT} frames on"
                        );
                    }
                }
                None => kept.push(doubt),
            }
        }
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        let d = d.get_or_insert_with(Doubts::default);
        for key in done {
            d.known.remove(&key);
        }
        // (Found during the settling: after the ones kept.)
        kept.append(&mut d.open);
        d.open = kept;
    });
}

// Per-frame counts (diagnostics builds).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod at {
    /// Four, by [`super::NEW`] and the others.
    pub(super) const EVENTS: usize = 0;
    pub(super) const LEFT_HOST_WRITTEN: usize = 4;
    pub(super) const LEFT_CREATED: usize = 5;
    pub(super) const NO_LAYOUT: usize = 6;
    pub(super) const REFUSED: usize = 7;
    pub(super) const BYTES_AT_EVENT: usize = 8;
    pub(super) const BYTES_AT_DRAIN: usize = 9;
    pub(super) const DEFERRED: usize = 10;
    /// Reads of an entry (at its event or the drain) with bytes of its
    /// shown levels not there, and those bytes.
    pub(super) const MISSING_READS: usize = 11;
    pub(super) const NOT_DETILED: usize = 12;
    pub(super) const DRAINS: usize = 13;
    pub(super) const COPIES: usize = 14;
    pub(super) const NO_TEXTURE_OTHER: usize = 15;
    pub(super) const NO_TEXTURE_NONE: usize = 16;
    pub(super) const CLAMPED: usize = 17;
    pub(super) const OVERLAPS: usize = 18;
    pub(super) const OWN_WRITES: usize = 19;
    pub(super) const RELEASES: usize = 20;
    pub(super) const UNMAPS: usize = 21;
    pub(super) const REMOVED: usize = 22;
    pub(super) const OVERLAP_LEFT: usize = 23;
    pub(super) const DROPPED: usize = 24;
    pub(super) const NULLED: usize = 25;
    pub(super) const CHECK_BYTES: usize = 26;
    pub(super) const EVENT_US: usize = 27;
    pub(super) const DRAIN_US: usize = 28;
    pub(super) const CHECK_US: usize = 29;
    pub(super) const NO_MEMORY: usize = 30;
    /// Records of a mip handle with no texture yet (made null); releases of
    /// mip handles.
    pub(super) const CREATION_NULL: usize = 34;
    pub(super) const HANDLE_RELEASES: usize = 35;
    pub(super) const VIDEO_WRITEBACKS: usize = 39;
    pub(super) const VIDEO_SAME_SET: usize = 40;
    pub(super) const VIDEO_PLANES: usize = 41;
    /// Two each: textures placed views show, the title's own objects.
    pub(super) const VIDEO_TEXTURES: usize = 42;
    pub(super) const VIDEO_BYTES: usize = 44;
    pub(super) const VIDEO_LEFT: usize = 46;
    pub(super) const VIDEO_NO_TEXTURE: usize = 48;
    pub(super) const VIDEO_SKIP_NO_TEXTURES: usize = 49;
    pub(super) const VIDEO_SKIP_NOT_PLAYING: usize = 50;
    pub(super) const VIDEO_SKIP_SET: usize = 51;
    /// Uses of any fed host copy.
    pub(super) const SERVED: usize = 52;
    pub(super) const VIDEO_US: usize = 53;
    pub(super) const VIDEO_CHECKED: usize = 54;
    pub(super) const VIDEO_CHANGED: usize = 55;
    /// Four each, by `crate::resource::Creation`: texture objects the title
    /// fills created, host copies made with an upload.
    pub(super) const OBJECT_CREATED: usize = 56;
    pub(super) const OBJECT_MADE: usize = 60;
    /// Two each, as the video ones.
    pub(super) const MADE_TEXTURES: usize = 64;
    pub(super) const MADE_BYTES: usize = 66;
    pub(super) const MADE_LEFT: usize = 68;
    pub(super) const MADE_HOST_WROTE: usize = 70;
    pub(super) const UNMAPS_SEEN: usize = 71;
    pub(super) const UNMAP_READ: usize = 72;
    /// Two: of title-filled textures, of textures the host writes or wrote.
    pub(super) const UNMAP_NO_MODE: usize = 73;
    pub(super) const UNMAP_NOT_LAST: usize = 75;
    pub(super) const UNMAP_HOST: usize = 76;
    pub(super) const UNMAP_NOT_EVENTED: usize = 77;
    pub(super) const UNMAPS_WRITTEN: usize = 78;
    pub(super) const UNMAP_NO_HOST: usize = 79;
    /// Two each, as the video ones.
    pub(super) const UNMAP_TEXTURES: usize = 80;
    pub(super) const UNMAP_BYTES: usize = 82;
    pub(super) const UNMAP_LEFT: usize = 84;
    pub(super) const OBJECT_CHECKED: usize = 86;
    pub(super) const OBJECT_CHANGED: usize = 87;
    pub(super) const CHECK_MAPPED: usize = 88;
    pub(super) const CHECK_OVER: usize = 89;
    pub(super) const UNMAP_KEPT_OPEN: usize = 90;
    /// Events a fed host copy missed (no upload memory, not detiled).
    pub(super) const EVENT_LOST: usize = 91;
    /// Mip handles' textures (`super::handle_shows`): exchanged while no
    /// drain had sent them, so waiting behind the handle's entry; made the
    /// entry by the drain that sent them (`super::handle_sent`); passed
    /// over, never the entry (a later one made it first); makings judged on
    /// the entry's texture while one waited.
    pub(super) const HANDLE_WAITED: usize = 92;
    pub(super) const HANDLE_SENT: usize = 93;
    pub(super) const HANDLE_PASSED: usize = 94;
    pub(super) const HANDLE_MADE_WAITING: usize = 95;
    /// Makings of a volume's view judged the same texture at another
    /// residency (`super::same_texture`, `super::same_but_place`).
    pub(super) const VOLUME_SAME: usize = 96;
    /// Two each, as the video ones (of them only the title's objects): a
    /// lock's write of a texture the host writes or wrote, uploaded into its
    /// own host copy ([`super::lock_written`]).
    pub(super) const LOCK_TEXTURES: usize = 107;
    pub(super) const LOCK_BYTES: usize = 109;
    pub(super) const LOCK_LEFT: usize = 111;
    /// Of those Unmaps: with no host copy yet (its making fills it); of a
    /// depth or multisampled texture (left out); of a texture the host
    /// wrote by a copy or resolve; of a texture a GPU writer also wrote.
    pub(super) const LOCK_NO_HOST: usize = 113;
    pub(super) const LOCK_EXCLUDED: usize = 114;
    pub(super) const LOCK_OF_HOST_WROTE: usize = 115;
    pub(super) const LOCK_GPU_WROTE: usize = 116;
    /// Six each, by what the slot showed (`super::SHOWED_SAME` and the
    /// others): host slots made from a record of the registry (once each);
    /// writes (makings, and holds begun) that came while a list that may run
    /// before the new texture's copy was unfinished; of the same, those that
    /// came with the copy not sent and nothing running on the card.
    pub(super) const SLOT_MADE: usize = 117;
    pub(super) const EXPOSED: usize = 123;
    pub(super) const IDLE: usize = 129;
    /// Holds: renewed for a later texture; flips; their submissions and
    /// frames held, summed; six ways given up (`super::GAVE_UP_NOTHING`
    /// and the others); binds that found their slot held (the old texture
    /// shown, the record naming the new); microseconds of the drain's
    /// makings of due slots.
    pub(super) const HELD_NEWER: usize = 135;
    pub(super) const FLIPS: usize = 136;
    pub(super) const HELD_SUBMISSIONS: usize = 137;
    pub(super) const HELD_FRAMES: usize = 138;
    pub(super) const GIVEN_UP: usize = 139;
    pub(super) const HELD_BINDS: usize = 145;
    pub(super) const FLIP_US: usize = 146;
    /// Slots showing a texture whose memory the title released
    /// (`super::linger`): kept on it at the drain; made from a record with
    /// a texture while they showed it, at once and (the next) held on it;
    /// left on it by a record with no texture yet.
    pub(super) const LINGER_BEGUN: usize = 155;
    pub(super) const LINGER_MADE: usize = 156;
    pub(super) const LINGER_KEPT: usize = 158;
    /// Four, by `super::Reader`: pieces of title memory [`super::with_runs`]
    /// found not all there.
    pub(super) const UNREADABLE: usize = 147;
    pub(super) const MISSING_BYTES: usize = 151;
    /// Reads of an upload's bytes thrown away: their memory was released
    /// while they were read.
    pub(super) const READ_RELEASED: usize = 152;
    /// Microseconds the texture thread, and the drains, read and detiled.
    pub(super) const LATE_US: usize = 153;
    pub(super) const DRAIN_READ_US: usize = 154;
    /// Slots the title freed (`super::slot_freed`) while they showed a
    /// texture of the registry or a released one; of slots freed, those
    /// held then.
    pub(super) const FREED_SHOWING: usize = 159;
    pub(super) const FREED_HELD: usize = 160;
    /// Freed slots held on what they showed (`super::freed_held`): holds
    /// begun; freed again while held (must be 0); ended with the slot made
    /// from its record (null) as `crate::slotfree` gave it back, and their
    /// submissions and frames from the free, summed; ended by a view
    /// written there while the pool did not have the slot (must be 0);
    /// binds that found their slot so held.
    pub(super) const FREED_BEGUN: usize = 161;
    pub(super) const FREED_RENEWED: usize = 162;
    pub(super) const FREED_ENDED: usize = 163;
    pub(super) const FREED_SUBMISSIONS: usize = 164;
    pub(super) const FREED_FRAMES: usize = 165;
    pub(super) const FREED_WRITTEN: usize = 166;
    pub(super) const FREED_BINDS: usize = 168;
    /// Of the slots made null at the end of a linger, those whose record
    /// names a mip handle the registry has a texture for (`super::nulled_naming`).
    pub(super) const NULLED_NAMING: usize = 169;
    pub(super) const COUNTS: usize = 170;
}
use at::*;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// A slot showing a released texture was made null (`Host::texture_send`).
pub(crate) fn nulled() {
    add(NULLED, 1);
}

/// Diagnostics: a slot showing a released texture is made null at the end
/// of its linger, its record naming `view` (`crate::descriptor::host`
/// `HostHeap::unmake_shown`); counted if that is a view of a mip handle the
/// registry has a texture of its description for. Must be none: a making
/// notes the slot under the handle's texture as it judges it ([`hold`]), so
/// the slot lingers only after the handle's release, and a released
/// handle's index comes back under another generation (`crate::mips`).
#[cfg(feature = "diagnostics")]
pub(crate) fn nulled_naming(view: Option<&View>) {
    if let Some(view) = view
        && let View::Placed(false, _, desc) = view
        && crate::mips::is_handle(address(desc))
        && peek_ready(view).is_some()
    {
        add(NULLED_NAMING, 1);
    }
}

/// The frame lines.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    mips::report(frames);
    waits_report(frames);
    crate::texlevels::report(frames);
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (entries, slots) = with_registry(|r| (r.entries.len(), r.by_handle.len()));
    let (waiting, mb_waiting) = with_queue(|q| (q.uploads.len(), q.bytes as f64 / 1e6));
    tracing::debug!(
        "  texture events per frame, placed views: new address {:.1}, same address other \
         levels {:.1}, same address another texture {:.1}, same texture again {:.1}; read and detiled {:.2} MB by the \
         texture thread in {:.2} ms, {:.2} MB by a drain in {:.2} ms ({:.1} uploads a drain reached first or over \
         the upload bound), {:.2} reads thrown away (their memory released meanwhile); {:.2} ms in events; left to \
         the texture object at their address: {:.1} of a texture the host writes, {:.1} of a resource object's memory; no \
         console layout {:.2}, host texture refused {:.2}, not detiled {:.2}; reads of pieces not all there: an entry's \
         by the texture thread {:.2}, by a drain {:.2}, a texture object's host copy's {:.2}, the check's {:.2}; entries read \
         with bytes of their shown levels not there {:.2}, {:.3} MB of them (zeros shown until a later event: \
         followed, the line \"texture events followed\"); views of no \
         memory (address 0: a mip slot's texture before its first levels), no entry, their slots null {:.2}",
        per(EVENTS + NEW),
        per(EVENTS + LEVELS),
        per(EVENTS + OTHER),
        per(EVENTS + AGAIN),
        mb(BYTES_AT_EVENT),
        c[LATE_US] as f64 / 1e3 / frames,
        mb(BYTES_AT_DRAIN),
        c[DRAIN_READ_US] as f64 / 1e3 / frames,
        per(DEFERRED),
        per(READ_RELEASED),
        c[EVENT_US] as f64 / 1e3 / frames,
        per(LEFT_HOST_WRITTEN),
        per(LEFT_CREATED),
        per(NO_LAYOUT),
        per(REFUSED),
        per(NOT_DETILED),
        per(UNREADABLE),
        per(UNREADABLE + 1),
        per(UNREADABLE + 2),
        per(UNREADABLE + 3),
        per(MISSING_READS),
        mb(MISSING_BYTES),
        per(NO_MEMORY),
    );
    tracing::debug!(
        "  texture events per frame: drains {:.2} ({:.1} subresource copies, {:.2} ms); records made with no host \
         texture: another description {:.1}, no entry {:.1} (expected 0 in a settled frame), a mip handle with no \
         texture yet (its creation view) {:.1} (null by design, not counted with them); views of another first level, clamped to the levels held \
         {:.1}; events naming memory an entry of another start holds {:.2}, writes of ours into an entry's range \
         {:.2} (each followed: the line \"texture events followed\")",
        per(DRAINS),
        per(COPIES),
        c[DRAIN_US] as f64 / 1e3 / frames,
        per(NO_TEXTURE_OTHER),
        per(NO_TEXTURE_NONE),
        per(CREATION_NULL),
        per(CLAMPED),
        per(OVERLAPS),
        per(OWN_WRITES),
    );
    let by = |at: usize, n: usize| (0..n).map(|i| format!("{:.1}", per(at + i))).collect::<Vec<_>>().join("/");
    let flips = c[FLIPS].max(1) as f64;
    let most = HELD_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    tracing::debug!(
        "  texture events per frame, host slots made from a record of the registry (by what the slot showed: the \
         same texture/nothing/a texture, the record copied into the slot/another texture/the same texture in place, \
         at other levels or the same (dropped and loaded again)/at another address, at other levels or the same (a \
         fresh range's swap-in)): {}; of them and of the holds begun, written while a list that may run \
         before the new texture's copy was unfinished (the copy not sent, or sent behind a submission not finished: \
         a list could read the texture unfilled; the exposure without holds; the last two are held): {}; written \
         with the copy not sent and nothing running on the card (no list could read it early; the last two held all \
         the same): {}; holds begun again for a later texture {:.2}; \
         flips {:.1}, held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; binds that \
         found their slot held (the old texture shown, the record naming the new) {:.1}; given up: the slot made \
         null (its old texture released; made from its record then) {:.2}, its record copied or of another texture \
         now {:.2}, of a view not the registry's {:.2}, the texture left the registry {:.2}, its record written back \
         to the view shown {:.2}, nothing made at the drain {:.2} (expected 0); held now {}; {:.3} ms of the drain's \
         makings of due slots",
        by(SLOT_MADE, SHOWED),
        by(EXPOSED, SHOWED),
        by(IDLE, SHOWED),
        per(HELD_NEWER),
        per(FLIPS),
        c[HELD_SUBMISSIONS] as f64 / flips,
        most[0],
        c[HELD_FRAMES] as f64 / flips,
        most[1],
        per(HELD_BINDS),
        per(GIVEN_UP + GAVE_UP_NOTHING),
        per(GIVEN_UP + GAVE_UP_OTHER),
        per(GIVEN_UP + GAVE_UP_OTHER_VIEW),
        per(GIVEN_UP + GAVE_UP_NO_TEXTURE),
        per(GIVEN_UP + GAVE_UP_REVERTED),
        per(GIVEN_UP + GAVE_UP_NOT_MADE),
        HOLDING.load(Relaxed),
        c[FLIP_US] as f64 / 1e3 / frames,
    );
    let handles_waiting = with_registry(|r| r.waiting.values().map(Vec::len).sum::<usize>());
    tracing::debug!(
        "  texture events per frame, mip handles' textures exchanged before any drain sent them (waiting behind the \
         handle's entry, which makings show until the drain that sends them) {:.2}: made the entry by that drain \
         {:.2}, passed over for a later one {:.2}; makings judged on the entry while one waited {:.2}; waiting now \
         {handles_waiting}; makings of a volume's view judged the same texture at another residency {:.2}",
        per(HANDLE_WAITED),
        per(HANDLE_SENT),
        per(HANDLE_PASSED),
        per(HANDLE_MADE_WAITING),
        per(VOLUME_SAME),
    );
    tracing::debug!(
        "  texture events per frame, slots showing a texture whose memory the title released (the console's slot \
         names it until the title writes the slot): kept on it at the drain {:.2}; made from a record with a texture \
         while they showed it: at once (another texture) {:.2}, held on it until the new copy runs first (the same \
         texture) {:.2}; left on it by a record with no texture yet {:.2}; made null once the lists sent by then \
         had finished and two frames gone by {:.2}, of them with a record naming a mip handle the registry has a \
         texture for {:.2} (expected 0); showing one now {}",
        per(LINGER_BEGUN),
        per(LINGER_MADE),
        per(LINGER_MADE + 1),
        per(LINGER_KEPT),
        per(NULLED),
        per(NULLED_NAMING),
        LINGERING.load(Relaxed),
    );
    let ended = c[FREED_ENDED].max(1) as f64;
    let freed_most = FREED_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    let freed_held_now = freed().len();
    tracing::debug!(
        "  texture events per frame, view slots the title freed while they showed a texture of the registry or a \
         released one (shown nothing of it from there on: the next record there is another view's) {:.2}; slots \
         freed while held on their old texture for a record (among the holds given up for a view not the \
         registry's) {:.2}; freed slots kept on what they showed until the title's pool has them back: begun \
         {:.2}, freed again while held {:.2} (expected 0), ended made null as the slot went back to the pool {:.2}, \
         held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; ended by a view \
         written there while held {:.2} (expected 0); binds that found their slot so held (the old texture shown) \
         {:.2}; held now {freed_held_now}",
        per(FREED_SHOWING),
        per(FREED_HELD),
        per(FREED_BEGUN),
        per(FREED_RENEWED),
        per(FREED_ENDED),
        c[FREED_SUBMISSIONS] as f64 / ended,
        freed_most[0],
        c[FREED_FRAMES] as f64 / ended,
        freed_most[1],
        per(FREED_WRITTEN),
        per(FREED_BINDS),
    );
    let three = |a: &[AtomicU64; 3]| format!("{}/{}/{}", a[0].load(Relaxed), a[1].load(Relaxed), a[2].load(Relaxed));
    let kinds = |a: &[AtomicU64; 4]| a.iter().map(|n| n.load(Relaxed).to_string()).collect::<Vec<_>>().join("/");
    let by_size = ALIVE_BY
        .iter()
        .map(|by| format!("{} ({:.0} MB)", by[0].load(Relaxed), by[1].load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::debug!(
        "  texture events per frame, releases: chunk releases {:.1}, pager unmaps {:.1}, mip handles released {:.1}; \
         entries removed by all {:.2}, entries meeting a released range from before it left {:.2}, queued uploads \
         dropped {:.2}, slots made null {:.2}; now {entries} entries (mip handles' among them), {slots} slots \
         showing entries, {} host textures alive ({:.1} MB; by what each takes of its heap, up to 16/32/64/128/256 \
         KiB/1/4 MiB/more: {by_size}), {waiting} uploads waiting ({mb_waiting:.1} MB); since \
         the start host textures made by new address/other levels/another texture/a mip handle {}, retired {}; made \
         by who needed them \
         first, the texture thread/a drain/a bind or copy making a slot {}, the host had no memory for {}, made with \
         another description than their footprints' {} (expected 0)",
        per(RELEASES),
        per(UNMAPS),
        per(HANDLE_RELEASES),
        per(REMOVED),
        per(OVERLAP_LEFT),
        per(DROPPED),
        per(NULLED),
        ALIVE[0].load(Relaxed),
        ALIVE[1].load(Relaxed) as f64 / 1e6,
        kinds(&MADE),
        kinds(&RETIRED),
        three(&MADE_BY),
        NOT_MADE.load(Relaxed),
        MADE_UNLIKE.load(Relaxed),
    );
    let (vd_hits, vd_bytes, vd_fallbacks) = video_direct_detile_stats();
    let (vs_hits, vs_bytes, vs_changed) = video_same_set_skip_stats();
    tracing::debug!(
        "  texture events per frame, video planes (tex_bink_writeback_frame_planes): write-backs {:.2}, of them of the \
         same set as the player's last {:.2} (skipped {}, {:.1} MB saved, {} changed); planes uploaded {:.2}, into the textures placed views show {:.2} \
         ({:.2} MB) and into the title's own objects {:.2} ({:.2} MB), {:.2} ms in the write-backs; direct-to-upload \
         detile hits {} ({:.1} MB, fallbacks {}); planes with no \
         texture at their address {:.2} (expected 0); textures at a plane not uploaded (no host copy yet, \
         no console layout, or written by the host): placed views' {:.2}, the title's objects' {:.2}; write-backs \
         that did nothing: no plane textures of its own (player+408) {:.2}, not playing (player+452) {:.2}, set \
         index past the sets {:.2}",
        per(VIDEO_WRITEBACKS),
        per(VIDEO_SAME_SET),
        vs_hits,
        vs_bytes as f64 / (1024.0 * 1024.0),
        vs_changed,
        per(VIDEO_PLANES),
        per(VIDEO_TEXTURES),
        mb(VIDEO_BYTES),
        per(VIDEO_TEXTURES + 1),
        mb(VIDEO_BYTES + 1),
        c[VIDEO_US] as f64 / 1e3 / frames,
        vd_hits,
        vd_bytes as f64 / (1024.0 * 1024.0),
        vd_fallbacks,
        per(VIDEO_NO_TEXTURE),
        per(VIDEO_LEFT),
        per(VIDEO_LEFT + 1),
        per(VIDEO_SKIP_NO_TEXTURES),
        per(VIDEO_SKIP_NOT_PLAYING),
        per(VIDEO_SKIP_SET),
    );
    let four = |i: usize| format!("{:.2}/{:.2}/{:.2}/{:.2}", per(i), per(i + 1), per(i + 2), per(i + 3));
    tracing::debug!(
        "  texture events per frame, texture objects the title fills (created at an address/committed/in a \
         heap/for placed views at an object's memory): created {}; host copies made, filled from memory {} \
         ({:.2} into the title's objects, {:.2} MB; {:.2} for placed views, {:.2} MB; not filled: \
         the title's {:.2}, placed views' {:.2}; written by the host {:.2}); unmaps of textures {:.2}: of read \
         locks {:.2}, with no lock mode (not through tex_unlock) of title-filled textures {:.2} (taken as writes) \
         and of textures the host writes or wrote {:.2} (expected 0), not the last open map {:.2}; the last after \
         a lock that may write {:.2} (of them with older maps kept open {:.2}): of a texture the host writes or \
         wrote {:.2} (uploaded into its own host copy at the lock {:.2}, {:.2} MB; no host copy yet, its making \
         fills it {:.2}; not uploaded: no console layout or upload memory {:.2}, depth or multisampled {:.2}, no \
         lock mode stated: the count above; of them of a texture the host wrote by a copy {:.2}, of a texture a \
         list recorded in a write state since its last such upload {:.2}: a GPU writer's bytes the lock did not \
         write again are replaced), of one not \
         following events {:.2}, uploaded {:.2} into the title's objects ({:.2} MB) and {:.2} into the \
         textures placed views show ({:.2} MB), with no host copy (its making fills it) {:.2}; textures at its \
         memory not uploaded (no host copy yet: its making fills it; no console layout, written by the host, or \
         a texture for placed views that does not follow the object's events): the title's {:.2}, placed views' \
         {:.2}; uses of a texture served by its \
         events, video planes included {:.1}; events a fed texture missed \
         (no upload memory, not detiled) {:.2} (expected 0)",
        four(OBJECT_CREATED),
        four(OBJECT_MADE),
        per(MADE_TEXTURES + 1),
        mb(MADE_BYTES + 1),
        per(MADE_TEXTURES),
        mb(MADE_BYTES),
        per(MADE_LEFT + 1),
        per(MADE_LEFT),
        per(MADE_HOST_WROTE),
        per(UNMAPS_SEEN),
        per(UNMAP_READ),
        per(UNMAP_NO_MODE),
        per(UNMAP_NO_MODE + 1),
        per(UNMAP_NOT_LAST),
        per(UNMAPS_WRITTEN) + per(UNMAP_HOST) + per(UNMAP_NOT_EVENTED),
        per(UNMAP_KEPT_OPEN),
        per(UNMAP_HOST),
        per(LOCK_TEXTURES + 1),
        mb(LOCK_BYTES + 1),
        per(LOCK_NO_HOST),
        per(LOCK_LEFT + 1),
        per(LOCK_EXCLUDED),
        per(LOCK_OF_HOST_WROTE),
        per(LOCK_GPU_WROTE),
        per(UNMAP_NOT_EVENTED),
        per(UNMAP_TEXTURES + 1),
        mb(UNMAP_BYTES + 1),
        per(UNMAP_TEXTURES),
        mb(UNMAP_BYTES),
        per(UNMAP_NO_HOST),
        per(UNMAP_LEFT + 1),
        per(UNMAP_LEFT),
        per(SERVED),
        per(EVENT_LOST),
    );
    if check_on() {
        tracing::debug!(
            "  texture events checked per frame: {:.1} MB hashed again in {:.2} ms on the \
             submitting thread and at uses of fed textures (the check's own cost); video planes checked at a use \
             {:.2}, changed after their event {:.2} (expected 0; {} since the start, the first 16 named); other \
             texture objects checked at a use {:.2}, changed after their event {:.2} (expected 0: a writer with no \
             event; {} since the start, the first 16 named), not looked at with a map open {:.2}, over the bytes a \
             frame {:.2}",
            mb(CHECK_BYTES),
            c[CHECK_US] as f64 / 1e3 / frames,
            per(VIDEO_CHECKED),
            per(VIDEO_CHANGED),
            CHANGED_ALL[0].load(Relaxed),
            per(OBJECT_CHECKED),
            per(OBJECT_CHANGED),
            CHANGED_ALL[1].load(Relaxed),
            per(CHECK_MAPPED),
            per(CHECK_OVER),
        );
    }
    let f = |k: usize| {
        let n = |i: usize| FOLLOWED[k][i].load(Relaxed);
        let settled = n(SUPERSEDED) + n(LEFT);
        format!(
            "found {}, settled by a later event at the address {} or by a release {} (the longest after {} frames, \
             {:.1} on average), standing {} (expected 0), not followed {}",
            n(FOUND),
            n(SUPERSEDED),
            n(LEFT),
            n(LONGEST),
            if settled > 0 { n(TOOK) as f64 / settled as f64 } else { 0.0 },
            n(STANDING),
            n(UNFOLLOWED)
        )
    };
    let open = DOUBTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |d| d.open.len());
    tracing::debug!(
        "  texture events followed since the start (an entry doubted is settled by a later event at its address or \
         by its release, or stands after {WAIT} frames; the first 32 standing of each kind are logged): bytes changed \
         after the event (the check) {}; events naming memory another entry holds (settled when the two ranges no \
         longer meet, or one entry left) {}; writes of ours into an entry \
         {}; shown levels not there at the entry's read (zeros shown until it is settled) {}; {open} followed now",
        f(CHANGED),
        f(OVERLAP),
        f(OWN_WRITE),
        f(NOT_THERE),
    );
}

/// Diagnostics: mip streaming followed per mip slot, and the title's
/// stream-memory state, from the detours in `apps/larp` `hooks.rs`
/// (`mip_counts`). A mip slot is named by the title's index (the u16 at
/// texinfo+6, an index into `g_tex_mip_slots`). Read in the title's code.
/// A level here is a
/// level count, as the title keeps them (more is finer; 0 none).
#[cfg(feature = "diagnostics")]
pub mod mips {
    use std::collections::{HashMap, VecDeque};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// A load then a drop of a slot, or the reverse, this many frames apart
    /// or fewer, is a reversal.
    const REVERSAL: u64 = 120;
    /// Events of a slot kept for its history.
    const HISTORY: usize = 12;

    /// The title's addresses (absolute) the counts read.
    #[derive(Clone, Copy, Debug)]
    pub struct Globals {
        /// `g_tex_mip_slots`: a pointer to the 16-byte slots.
        pub slots: usize,
        /// `g_tex_mip_class_table`: 56-byte classes.
        pub classes: usize,
        /// The three job limits (u32, 4 apart).
        pub limits: usize,
        /// `g_mem_stream_starved` (u8), `g_mem_stream_pressure` (u8),
        /// `g_mem_stream_pressure_reserve` (u64 bytes),
        /// `g_mem_stream_pool_used` (u64 bytes), `g_mem_stream_pool_budget`
        /// (u64 bytes), `g_frame_step_ms_q` (u32).
        pub starved: usize,
        pub pressure: usize,
        pub reserve: usize,
        pub used: usize,
        pub budget: usize,
        pub step: usize,
        /// The streaming tick's viewport (f32 field of view, f32 aspect,
        /// u32 width); four f32 (the projected scale at 3840x2160, the
        /// current viewport's, exp2(-mip bias) and its square); the
        /// samplers' global mip bias (f32).
        pub view: usize,
        pub scales: usize,
        pub mip_bias: usize,
        /// The streaming motion state (`tex_stream_motion_state_update_q`):
        /// +0x10 the speed (f32), +0x1D the byte that lets a rising band
        /// be lowered at speed, +0x30 the speed it is lowered from (f32).
        pub motion: usize,
    }

    static AT: std::sync::OnceLock<Globals> = std::sync::OnceLock::new();

    /// The detours are placed; `at` the title's addresses.
    pub fn hooked(at: Globals) {
        let _ = AT.set(at);
    }

    /// # Safety
    /// `at` is a title address of a live `T`.
    unsafe fn read<T: Copy>(at: usize) -> T {
        // SAFETY: as the caller says.
        unsafe { std::ptr::read_volatile(at as *const T) }
    }

    /// A slot's (texture, requested +12, last queued +13, resident +14).
    fn slot(at: &Globals, index: u16) -> Option<(usize, u8, u8, u8)> {
        // SAFETY: the title's slot array pointer and, when set, its slots
        // (the index is the title's own).
        unsafe {
            let base = read::<usize>(at.slots);
            if base == 0 {
                return None;
            }
            let s = base + 16 * usize::from(index);
            Some((read::<usize>(s), read::<u8>(s + 12), read::<u8>(s + 13), read::<u8>(s + 14)))
        }
    }

    #[derive(Default)]
    struct Slot {
        /// (frame, event): `+n` / `-n` a swap-in to n levels (a load, a
        /// drop), `=n` one with no change, `?n` asked for n.
        history: VecDeque<(u64, char, u8)>,
        /// The last swap-in's level, its direction (1 load, -1 drop) and
        /// frame.
        level: Option<u8>,
        direction: i8,
        changed: u64,
        /// Since the last line: swap-ins, reversals; since the start:
        /// reversals.
        swaps: u32,
        reversals: u32,
        reversals_all: u64,
        /// The texture's width, height, format (the title's code) and
        /// levels, from its `rage_tex_desc` at the last swap-in.
        shape: (u16, u16, u8, u8),
    }

    impl Slot {
        fn note(&mut self, frame: u64, what: char, level: u8) {
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back((frame, what, level));
        }
    }

    static SLOTS: Mutex<Option<HashMap<u16, Slot>>> = Mutex::new(None);

    fn with_slot<R>(index: u16, f: impl FnOnce(&mut Slot) -> R) -> R {
        let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        f(g.get_or_insert_with(HashMap::new).entry(index).or_default())
    }

    /// Counts since the last line.
    #[derive(Clone, Copy)]
    #[repr(usize)]
    enum N {
        /// `tex_mip_job_add_entry_q`: asked; added, refused for the job's
        /// pages, refused for its ring; asks for more levels than the
        /// slot's last queued, for fewer.
        Asked,
        Added,
        AskPages,
        AskRing,
        AskMore,
        AskFewer,
        /// `tex_mip_request_eligible_q`: calls; refusals unforced by the
        /// fresh-load limit, the entry limit, the page limit, one job per
        /// texture; refusals with force (one job per texture).
        Eligible,
        RefusedFresh,
        RefusedEntries,
        RefusedPages,
        RefusedOneJob,
        RefusedForced,
        /// Swap-ins: loads, drops, no change.
        Loads,
        Drops,
        Same,
        /// Reversals of a slot.
        Reversals,
        /// `tex_stream_budget_lower_caps`: calls with a shortfall, the
        /// shortfall's bytes, the bytes the lowered caps save.
        LowerCalls,
        LowerShortfall,
        LowerSaved,
        /// `tex_stream_handle_release` of a live handle inside
        /// `tex_stream_records_expire_q` (a record timed out); elsewhere;
        /// `tex_stream_record_init_q` calls (records made).
        Expired,
        ReleasedElsewhere,
        RecordsMade,
        /// `tex_stream_owner_set_band` changes: to a finer band, to a
        /// coarser one (band 4, none, the coarsest).
        BandFiner,
        BandCoarser,
        /// Frames sampled; of them with the starved byte set, with
        /// pressure.
        Frames,
        StarvedFrames,
        PressureFrames,
        Count,
    }

    static C: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];
    /// The frame step's least and most over the frames sampled.
    static STEP: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
    /// Frames sampled in which the title's speed was at or over the one
    /// it lowers rising bands from, with the byte that lets it set; and
    /// the greatest speed sampled, in thousandths.
    static AT_SPEED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    fn add(n: N, v: u64) {
        C[n as usize].fetch_add(v, Relaxed);
    }

    /// `tex_mip_job_add_entry_q(job, texinfo, target, prio)` returned
    /// `outcome`; `queued` is the slot's +13 byte before the call.
    pub fn asked(texinfo: usize, target: u8, queued: u8, outcome: u32) {
        add(N::Asked, 1);
        add(
            match outcome {
                0 => N::Added,
                1 => N::AskPages,
                _ => N::AskRing,
            },
            1,
        );
        if target > queued {
            add(N::AskMore, 1);
        } else if target < queued {
            add(N::AskFewer, 1);
        }
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let frame = crate::frame::current();
        with_slot(index, |s| s.note(frame, '?', target));
    }

    /// The slot's +13 byte (last queued), before `tex_mip_job_add_entry_q`.
    pub fn queued(texinfo: usize) -> u8 {
        let Some(at) = AT.get() else { return 0 };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        slot(at, index).map_or(0, |s| s.2)
    }

    /// `tex_mip_request_eligible_q(class, slot, job, target, force)`
    /// returned `passed`.
    pub fn eligible(class: u32, index: u16, job: usize, target: u8, force: bool, passed: bool) {
        add(N::Eligible, 1);
        if passed {
            return;
        }
        if force {
            add(N::RefusedForced, 1);
            return;
        }
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's job, classes and limits, as the function
        // read them (`MipCounts::eligible`).
        let (fresh_n, entries, pages, limits, n) = unsafe {
            let job = |o: usize| read::<u32>(job + o);
            let limits = [read::<u32>(at.limits), read::<u32>(at.limits + 4), read::<u32>(at.limits + 8)];
            let n = (read::<u32>(at.classes + 56 * (class as usize & 0xFFF) + 4) >> 24) & 7;
            (job(0x90), job(0x70), job(0x74), limits, n)
        };
        let requested = slot(at, index).map_or(0, |s| s.1);
        let why = if (requested == 0 || n >= u32::from(target)) && fresh_n >= limits[0] {
            N::RefusedFresh
        } else if entries >= limits[1] {
            N::RefusedEntries
        } else if pages > limits[2] {
            N::RefusedPages
        } else {
            N::RefusedOneJob
        };
        add(why, 1);
    }

    /// `tex_mip_swap_in_levels(texinfo, entry)` returned: the slot's
    /// texture took `wanted` levels.
    pub fn swapped(texinfo: usize, wanted: u8) {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let Some((texture, _, _, _)) = slot(at, index) else { return };
        // SAFETY: the slot's texture object (checked non-null), whose
        // `rage_tex_desc` is at +0x38.
        let shape = (texture != 0).then(|| unsafe {
            let d = texture + 0x38;
            (read::<u16>(d), read::<u16>(d + 2), read::<u8>(d + 7), read::<u8>(d + 10))
        });
        let frame = crate::frame::current();
        let reversed = with_slot(index, |s| {
            if let Some(shape) = shape {
                s.shape = shape;
            }
            s.swaps += 1;
            let direction: i8 = match s.level {
                Some(was) if wanted > was => 1,
                Some(was) if wanted < was => -1,
                _ => 0,
            };
            s.note(frame, ['-', '=', '+'][(direction + 1) as usize], wanted);
            s.level = Some(wanted);
            if direction == 0 {
                add(N::Same, 1);
                return false;
            }
            add(if direction > 0 { N::Loads } else { N::Drops }, 1);
            let reversed = s.direction == -direction && frame.saturating_sub(s.changed) <= REVERSAL;
            if reversed {
                s.reversals += 1;
                s.reversals_all += 1;
            }
            (s.direction, s.changed) = (direction, frame);
            reversed
        });
        if reversed {
            add(N::Reversals, 1);
        }
    }

    /// `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`: `saved`
    /// moved by `delta` bytes.
    pub fn lowered(shortfall: i64, delta: i64) {
        if shortfall == 0 {
            return;
        }
        add(N::LowerCalls, 1);
        add(N::LowerShortfall, shortfall.unsigned_abs());
        add(N::LowerSaved, delta.unsigned_abs());
    }

    thread_local! {
        static EXPIRING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// The calling thread enters (true) or leaves `tex_stream_records_expire_q`.
    pub fn expiring(entering: bool) {
        EXPIRING.set(if entering { EXPIRING.get() + 1 } else { EXPIRING.get().saturating_sub(1) });
    }

    /// `tex_stream_handle_release(handle)` of a live handle.
    pub fn released() {
        add(if EXPIRING.get() > 0 { N::Expired } else { N::ReleasedElsewhere }, 1);
    }

    /// `tex_stream_record_init_q` was called.
    pub fn record_made() {
        add(N::RecordsMade, 1);
    }

    /// `tex_stream_owner_set_band(owner, band)` from band `old` (bands
    /// 0..3, 3 the finest; 4 none).
    pub fn band_set(old: u8, new: u8) {
        let rank = |b: u8| if b >= 4 { -1 } else { i32::from(b) };
        match rank(new).cmp(&rank(old)) {
            std::cmp::Ordering::Greater => add(N::BandFiner, 1),
            std::cmp::Ordering::Less => add(N::BandCoarser, 1),
            std::cmp::Ordering::Equal => {}
        }
    }

    /// Once a frame (the frame's first drain of the texture events): the
    /// starved and pressure bytes and the frame step, sampled.
    pub(crate) fn frame() {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's globals.
        let (starved, pressure, step) = unsafe { (read::<u8>(at.starved), read::<u8>(at.pressure), read::<u32>(at.step)) };
        add(N::Frames, 1);
        add(N::StarvedFrames, u64::from(starved != 0));
        add(N::PressureFrames, u64::from(pressure != 0));
        STEP[0].fetch_min(u64::from(step), Relaxed);
        STEP[1].fetch_max(u64::from(step), Relaxed);
        // SAFETY: the title's globals.
        let (speed, lets, from) =
            unsafe { (read::<f32>(at.motion + 0x10), read::<u8>(at.motion + 0x1D), read::<f32>(at.motion + 0x30)) };
        AT_SPEED[0].fetch_add(u64::from(lets == 1 && speed >= from), Relaxed);
        AT_SPEED[1].fetch_max((speed.max(0.0) * 1000.0) as u64, Relaxed);
    }

    /// The lines, at each report.
    pub(crate) fn report(frames: f64) {
        let Some(at) = AT.get() else { return };
        let c: [u64; N::Count as usize] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
        let per = |n: N| c[n as usize] as f64 / frames;
        let step = [STEP[0].swap(u64::MAX, Relaxed), STEP[1].swap(0, Relaxed)];
        // SAFETY: the title's globals.
        let (starved, pressure, reserve, used, budget, step_now) = unsafe {
            (
                read::<u8>(at.starved),
                read::<u8>(at.pressure),
                read::<u64>(at.reserve),
                read::<u64>(at.used),
                read::<u64>(at.budget),
                read::<u32>(at.step),
            )
        };
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let (changed, reversing, reversals, mut top) = {
            let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let slots = g.get_or_insert_with(HashMap::new);
            let changed = slots.values().filter(|s| s.swaps > 0).count();
            let reversing = slots.values().filter(|s| s.reversals > 0).count();
            let reversals: u64 = slots.values().map(|s| u64::from(s.reversals)).sum();
            let mut top: Vec<(u16, u32, u64, (u16, u16, u8, u8), String)> = slots
                .iter()
                .filter(|(_, s)| s.reversals > 0)
                .map(|(&i, s)| {
                    let history: Vec<String> = s.history.iter().map(|&(f, w, l)| format!("{w}{l}@{f}")).collect();
                    (i, s.reversals, s.reversals_all, s.shape, history.join(" "))
                })
                .collect();
            for s in slots.values_mut() {
                s.swaps = 0;
                s.reversals = 0;
            }
            (changed, reversing, reversals, std::mem::take(&mut top))
        };
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
        tracing::debug!(
            "  mip slots: changed {changed} (swap-ins per frame: loads {:.1}, drops {:.1}, no change {:.1}); reversed \
             within {REVERSAL} frames {reversing} slots, {reversals} times; asks per frame {:.1} (added {:.1}, refused \
             for the job's pages {:.2}, its ring {:.2}; for more levels than last queued {:.1}, fewer {:.1}); \
             eligibility per frame {:.1}, refused unforced by the fresh-load limit {:.2}, the entry limit {:.2}, the \
             page limit {:.2}, one job per texture {:.2}, forced {:.2}",
            per(N::Loads),
            per(N::Drops),
            per(N::Same),
            per(N::Asked),
            per(N::Added),
            per(N::AskPages),
            per(N::AskRing),
            per(N::AskMore),
            per(N::AskFewer),
            per(N::Eligible),
            per(N::RefusedFresh),
            per(N::RefusedEntries),
            per(N::RefusedPages),
            per(N::RefusedOneJob),
            per(N::RefusedForced),
        );
        // SAFETY: the title's globals.
        let (view, scales, bias) = unsafe {
            (read::<[f32; 2]>(at.view), read::<[f32; 4]>(at.scales), read::<f32>(at.mip_bias))
        };
        // SAFETY: the same.
        let width = unsafe { read::<u32>(at.view + 8) };
        tracing::debug!(
            "  mip stream scales, as the title holds them now: viewport {width} wide, aspect {:.3}, field of view \
             {:.2}; projected scale {:.4} against {:.4} at 3840x2160 (the scan's distance scale {:.3}); the \
             samplers' global mip bias {bias:.3}, so the bands' scale {:.3}; the title's speed at or over the \
             one it lowers rising bands from ({:.2}) in {} of {} frames, the greatest {:.2}",
            view[1],
            view[0],
            scales[1],
            scales[0],
            if scales[0] != 0.0 { scales[1] / scales[0] } else { 0.0 },
            scales[3],
            // SAFETY: the title's global.
            unsafe { read::<f32>(at.motion + 0x30) },
            AT_SPEED[0].swap(0, Relaxed),
            c[N::Frames as usize],
            AT_SPEED[1].swap(0, Relaxed) as f64 / 1000.0,
        );
        tracing::debug!(
            "  mip stream memory: starved now {starved}, in {} of {} frames; pressure now {pressure}, in {} frames; \
             reserve {:.1} MB; pool used {:.1} MB of a budget of {:.1} MB; frame step {step_now} ms (least {}, most \
             {}); budget lowering per frame {:.2} calls, shortfall {:.2} MB, saved {:.2} MB; records timed out per \
             frame {:.1}, other handle releases {:.1}, records made {:.1}; owner band changes per frame finer {:.1}, \
             coarser {:.1}",
            c[N::StarvedFrames as usize],
            c[N::Frames as usize],
            c[N::PressureFrames as usize],
            mb(reserve),
            mb(used),
            mb(budget),
            if step[0] == u64::MAX { 0 } else { step[0] },
            step[1],
            per(N::LowerCalls),
            mb(c[N::LowerShortfall as usize]) / frames,
            mb(c[N::LowerSaved as usize]) / frames,
            per(N::Expired),
            per(N::ReleasedElsewhere),
            per(N::RecordsMade),
            per(N::BandFiner),
            per(N::BandCoarser),
        );
        for (index, reversals, all, (w, h, format, levels), history) in top.iter().take(16) {
            tracing::debug!(
                "  mip slot {index} reversed {reversals} times ({all} since the start): {w}x{h} format {format} {levels} \
                 levels; last events (+n load to n levels, -n drop, =n no change, ?n asked, @frame) {history}"
            );
        }
    }
}

#[cfg(test)]
mod tex_queue_tests {
    use super::*;

    #[test]
    fn tex_queue_prioritizes_fifo_precreate_and_coalesces_warm_arena() {
        let mut q = TexQueueState::default();
        assert!(q.pop().is_none());
        q.warm_arena = true;
        q.warm_arena = true;
        assert!(matches!(q.pop(), Some(TexTask::WarmArena)));
        assert!(q.pop().is_none());
    }

    #[test]
    fn tried_batch_is_noop_on_empty_or_unheld_handles() {
        tried_batch(&[]);
        tried_batch(&[0xDEAD_BEEF_0000_1000, 0xDEAD_BEEF_0000_2000]);
    }
}

#[cfg(test)]
mod view_age_tests {
    use super::ViewNote::{Made, NoView};
    use super::{VIEW_AGE_COUNTED, VIEW_AGE_HELD, VIEW_AGE_UNWATCHED, note_view, view_age_mode_of, view_young_at, views_old_at};

    #[test]
    fn view_age_gating_defaults_to_wine_nvidia_only_and_tracks_submissions() {
        let (a, b) = ([1u32; 10], [2u32; 10]);
        assert!(views_old_at(&[], 0));
        assert!(!views_old_at(&[(a, Made(5))], 4));
        assert!(views_old_at(&[(a, Made(5))], 5));
        assert!(views_old_at(&[(a, NoView), (b, Made(9))], 9));
        assert!(view_young_at(None, 0));
        assert!(view_young_at(Some(Made(5)), 4));
        assert!(!view_young_at(Some(Made(5)), 5));
        assert!(!view_young_at(Some(NoView), 0));
        let mut viewed = Vec::new();
        note_view(&mut viewed, &a, NoView);
        note_view(&mut viewed, &a, Made(7));
        note_view(&mut viewed, &a, Made(12));
        assert_eq!(viewed[0].1, Made(7));
        assert_eq!(view_age_mode_of(None, true, true), VIEW_AGE_HELD);
        assert_eq!(view_age_mode_of(None, true, false), VIEW_AGE_UNWATCHED);
        assert_eq!(view_age_mode_of(None, false, true), VIEW_AGE_UNWATCHED);
        assert_eq!(view_age_mode_of(Some("0"), true, true), VIEW_AGE_COUNTED);
        assert_eq!(view_age_mode_of(Some("1"), false, false), VIEW_AGE_HELD);
    }
}

#[cfg(test)]
mod object_dedup_and_water_tests {
    use super::*;
    use std::collections::BTreeSet;

    fn copy(sub: u32, width: u32, offset: u64) -> ObjectCopy {
        let mut at = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offset, ..Default::default() };
        at.Footprint.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        (at.Footprint.Width, at.Footprint.Height, at.Footprint.Depth) = (width, width, 1);
        at.Footprint.RowPitch = width * 4;
        (sub, at)
    }

    fn run(uploads: &mut Vec<(u32, Vec<ObjectCopy>)>) {
        drop_overwritten_copies(uploads, |a, b| a.0 == b.0, |u| &mut u.1);
    }

    fn offsets(uploads: &[(u32, Vec<ObjectCopy>)]) -> Vec<(u32, Vec<(u32, u64)>)> {
        uploads.iter().map(|(t, c)| (*t, c.iter().map(|(s, at)| (*s, at.Offset)).collect())).collect()
    }

    #[test]
    fn a_whole_rewrite_of_the_same_destination_drops_only_the_earlier_copy() {
        let mut uploads = vec![
            (1, vec![copy(0, 64, 0), copy(1, 32, 100)]),
            (1, vec![copy(0, 64, 200)]),
        ];
        run(&mut uploads);
        assert_eq!(offsets(&uploads), [(1, vec![(1, 100)]), (1, vec![(0, 200)])]);
    }

    #[test]
    fn an_upload_left_with_no_copy_goes() {
        let mut uploads = vec![(1, vec![copy(0, 64, 0)]), (1, vec![copy(0, 64, 10)]), (1, vec![copy(0, 64, 20)])];
        run(&mut uploads);
        assert_eq!(offsets(&uploads), [(1, vec![(0, 20)])]);
    }

    #[test]
    fn other_textures_between_or_other_extents_keep_every_copy() {
        let mut between = vec![(1, vec![copy(0, 64, 0)]), (2, vec![copy(0, 64, 10)]), (1, vec![copy(0, 64, 20)])];
        let expected = offsets(&between);
        run(&mut between);
        assert_eq!(offsets(&between), expected);
        let mut other = vec![(1, vec![copy(0, 64, 0)]), (1, vec![copy(1, 64, 10), copy(0, 32, 20)])];
        let expected = offsets(&other);
        run(&mut other);
        assert_eq!(offsets(&other), expected);
    }

    #[test]
    fn within_one_upload_the_last_write_wins() {
        let mut seen = BTreeSet::new();
        let mut copies = vec![copy(0, 64, 0), copy(1, 64, 10), copy(0, 64, 20)];
        retain_object_copies(&mut copies, &mut seen);
        assert_eq!(copies.iter().map(|c| c.1.Offset).collect::<Vec<_>>(), [10, 20]);
    }

    #[test]
    fn water_set_alternates_single_and_dual_channel_targets() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            MipLevels: 1,
            DepthOrArraySize: 1,
            ..Default::default()
        };
        d.SampleDesc.Count = 1;
        for i in 0..10 {
            d.Format.0 = if i % 2 == 0 { 41 } else { 16 };
            assert!(water_shape(i, [256; 2], &d));
            assert!(!water_shape(i ^ 1, [256; 2], &d));
            assert!(!water_shape(i, [256, 128], &d));
        }
        d.MipLevels = 2;
        assert!(!water_shape(1, [256; 2], &d));
    }

    #[test]
    fn concrete_copy_format_resolves_typeless_and_rejects_multiplane_or_unknown() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        assert_eq!(concrete_copy_format(DXGI_FORMAT_UNKNOWN), None);
        assert_eq!(concrete_copy_format(DXGI_FORMAT_R24G8_TYPELESS), None);
        assert_eq!(concrete_copy_format(DXGI_FORMAT_R32G8X24_TYPELESS), None);
        assert_eq!(concrete_copy_format(DXGI_FORMAT_R32_TYPELESS), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(concrete_copy_format(DXGI_FORMAT_R32G32_TYPELESS), Some(DXGI_FORMAT_R32G32_UINT));
        assert_eq!(concrete_copy_format(DXGI_FORMAT_R8G8B8A8_TYPELESS), Some(DXGI_FORMAT_R8G8B8A8_UNORM));
        assert_eq!(concrete_copy_format(DXGI_FORMAT_BC7_TYPELESS), Some(DXGI_FORMAT_BC7_UNORM));
        assert_eq!(concrete_copy_format(DXGI_FORMAT_R32_FLOAT), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(concrete_copy_format(DXGI_FORMAT_R16G16_FLOAT), Some(DXGI_FORMAT_R16G16_FLOAT));
    }

    #[test]
    fn validate_copyable_footprint_rejects_sentinels_alignment_and_upgrades_typeless() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R32_TYPELESS,
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: 1024,
            },
        };
        let ok = validate_copyable_footprint(fp, 256, 512).expect("typeless footprint upgrades cleanly");
        assert_eq!(ok.Offset, 512);
        assert_eq!(ok.Footprint.Format, DXGI_FORMAT_R32_FLOAT);

        // `GetCopyableFootprints` failure sentinels must never pass.
        fp.Offset = u64::MAX;
        assert!(validate_copyable_footprint(fp, 256, 0).is_none());
        fp.Offset = 0;
        assert!(validate_copyable_footprint(fp, u32::MAX, 0).is_none());
        assert!(validate_copyable_footprint(fp, 0, 0).is_none());
        // Unaligned offset or row pitch rejected.
        assert!(validate_copyable_footprint(fp, 256, 256).is_none());
        fp.Footprint.RowPitch = 300;
        assert!(validate_copyable_footprint(fp, 256, 0).is_none());
        // Unknown / multi-plane typeless format rejected.
        fp.Footprint.RowPitch = 1024;
        fp.Footprint.Format = DXGI_FORMAT_UNKNOWN;
        assert!(validate_copyable_footprint(fp, 256, 0).is_none());
        fp.Footprint.Format = DXGI_FORMAT_R24G8_TYPELESS;
        assert!(validate_copyable_footprint(fp, 256, 0).is_none());
    }

    #[test]
    fn made_desc_matches_detects_geometry_or_format_drift() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let base = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert!(made_desc_matches(&base, &base));
        let mut wrong_mips = base;
        wrong_mips.MipLevels = 3;
        assert!(!made_desc_matches(&wrong_mips, &base));
        let mut wrong_fmt = base;
        wrong_fmt.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(!made_desc_matches(&wrong_fmt, &base));
        let mut msaa = base;
        msaa.SampleDesc.Count = 4;
        assert!(!made_desc_matches(&msaa, &base));
    }
}

#[cfg(test)]
mod reading_and_filled_tests {
    use std::cell::RefCell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;

    use super::*;

    #[test]
    fn reading_guard_reverts_on_unwind_and_respects_release_and_epoch() {
        let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let Some(shape) = handle_shape(&key, 0) else { return };
        let late = Late::new(Hosted::dummy_for_test(), shape.clone(), 0x7E57_0000_1000);
        let q = RefCell::new(Queue { bytes: 4096, epoch: 7, ..Queue::default() });
        let mut reading = late.begin_read(false, false, |ep, n| q.borrow_mut().unreserve(ep, n)).unwrap();
        reading.reserve(&mut q.borrow_mut(), 16384);
        assert_eq!(q.borrow().bytes, 20480);
        assert!(late.begin_read(true, false, |_, _| {}).is_none());
        let panicked = catch_unwind(AssertUnwindSafe(move || {
            let _r = reading;
            panic!("simulated detile panic");
        }));
        assert!(panicked.is_err());
        assert!(matches!(*late.state(), Bytes::Waiting));
        assert_eq!(q.borrow().bytes, 4096);

        // Concurrent release across a drain epoch keeps the newer epoch's bytes untouched.
        let mut reading = late.begin_read(false, false, |ep, n| q.borrow_mut().unreserve(ep, n)).unwrap();
        reading.reserve(&mut q.borrow_mut(), 8192);
        assert_eq!(drop_for_release(&late.state, &late.settled), Some(0));
        q.borrow_mut().taken();
        q.borrow_mut().bytes = 1234;
        assert!(!reading.settle(Bytes::Read(None, 8192)));
        assert!(matches!(*late.state(), Bytes::Dropped));
        assert_eq!(q.borrow().bytes, 1234);

        // settle_miss leaves undecided hosted texture waiting and removes permanently unmade ones.
        let undecided = Hosted::dummy_for_test();
        let late_u = Late::new(Arc::clone(&undecided), shape.clone(), 0x7E57_0000_2000);
        let r = late_u.begin_read(true, true, |_, _| {}).unwrap();
        assert!(settle_miss(r));
        assert!(matches!(*late_u.state(), Bytes::Waiting));

        let unmade = Hosted::dummy_for_test();
        let _ = unmade.made.set(None);
        let late_m = Late::new(unmade, shape, 0x7E57_0000_3000);
        let r = late_m.begin_read(true, true, |_, _| {}).unwrap();
        assert!(!settle_miss(r));
        assert!(matches!(*late_m.state(), Bytes::Read(None, 0)));
    }

    #[test]
    fn hosted_unlanded_flag_clears_on_drained_and_set_sent() {
        let h = Hosted::dummy_for_test();
        assert!(!h.unlanded());
        h.set_unlanded(true);
        assert!(h.unlanded());
        h.drained();
        assert!(!h.unlanded());
        h.set_unlanded(true);
        h.set_sent(42);
        assert!(!h.unlanded());
    }

    #[test]
    fn unsent_mip_handle_returns_creation_until_set_sent() {
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let key = crate::resource::placed_desc_key(&resource);
        let Some(shape) = handle_shape(&key, 0) else { return };
        let handle = crate::mips::HANDLE | (1u64 << 24) | 7u64;
        let mut desc = [0u32; 16];
        desc[1] = 2; // 2D SRV
        desc[5] = u32::MAX;
        desc[10] = handle as u32;
        desc[11] = (handle >> 32) as u32;
        let view = View::Placed(false, resource, desc);
        let hosted = Hosted::dummy_for_test();

        assert!(!mip_entry_visible(handle, &hosted));
        assert!(mip_entry_visible(0x1000_0000, &hosted));
        assert!(should_invalidate_on_sent(false, false, true));
        assert!(!should_invalidate_on_sent(false, true, true));
        assert!(should_invalidate_on_sent(true, true, false));
        assert!(!should_invalidate_on_sent(false, false, false));

        let mut reg = Registry::default();
        reg.entries.insert(
            handle,
            Entry {
                key,
                first: 0,
                serial: 1,
                kind: LEVELS,
                shape,
                hosted: Arc::clone(&hosted),
                hash: None,
                frame: 1,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            },
        );
        assert_eq!(find(&reg, &view).texture.err(), Some(Miss::Creation));
        let slot_a = 0xAA01u64;
        let slot_b = 0xAA02u64;
        reg.note_unsent_slot(slot_a, handle);
        reg.note_unsent_slot(slot_a, handle); // idempotent
        reg.note_unsent_slot(slot_b, handle);
        reg.forget_slot(slot_a);
        assert_eq!(reg.unsent_slots.get(&handle).map(Vec::as_slice), Some([slot_b].as_slice()));
        hosted.set_sent(9);
        assert!(mip_entry_visible(handle, &hosted));
        assert!(find(&reg, &view).texture.is_ok());
        assert_eq!(reg.drain_unsent_for_addr(handle), vec![slot_b]);
        assert!(reg.unsent_slots.is_empty() && reg.unsent_by_slot.is_empty());
        reg.note_unsent_slot(slot_a, handle);
        reg.remove_entry(handle);
        assert!(reg.unsent_slots.is_empty() && reg.unsent_by_slot.is_empty());
    }

    #[test]
    fn bytes_reading_wait_caps_at_8ms_and_yields_cleanly() {
        use std::time::{Duration, Instant};

        assert_eq!(BYTES_READING_WAIT_CAP, Duration::from_millis(8));
        assert_eq!(reading_wait_remaining(Duration::ZERO, BYTES_READING_WAIT_CAP), Some(Duration::from_millis(8)));
        assert_eq!(
            reading_wait_remaining(Duration::from_millis(7), BYTES_READING_WAIT_CAP),
            Some(Duration::from_millis(1))
        );
        assert_eq!(reading_wait_remaining(Duration::from_millis(8), BYTES_READING_WAIT_CAP), None);
        assert_eq!(reading_wait_remaining(Duration::from_millis(25), BYTES_READING_WAIT_CAP), None);

        let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let Some(shape) = handle_shape(&key, 0) else { return };
        let late = Late::new(Hosted::dummy_for_test(), shape, 0x7E57_0000_4000);
        let reading = late.begin_read(false, false, |_, _| {}).unwrap();
        let waiter = Arc::clone(&late);
        let started = Instant::now();
        let res = std::thread::spawn(move || waiter.begin_read(true, true, |_, _| {}).is_some())
            .join()
            .unwrap();
        assert!(!res);
        assert!(started.elapsed() < Duration::from_millis(100));
        assert!(matches!(*late.state(), Bytes::Reading));
        drop(reading);
        assert!(matches!(*late.state(), Bytes::Waiting));
    }

    #[test]
    fn first_unread_head_gate_is_monotonic_and_preserves_8ms_wait_cap() {
        use std::time::{Duration, Instant};

        let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let Some(shape) = handle_shape(&key, 0) else { return };
        let a = Late::new(Hosted::dummy_for_test(), shape.clone(), 0x7E57_0000_5000);
        let b = Late::new(Hosted::dummy_for_test(), shape.clone(), 0x7E57_0000_6000);
        let c = Late::new(Hosted::dummy_for_test(), shape.clone(), 0x7E57_0000_7000);
        let absent = Late::new(Hosted::dummy_for_test(), shape, 0x7E57_0000_8000);

        let mut q = Queue::default();
        q.uploads.push(Pending { late: Arc::clone(&a), frame: 1 });
        q.uploads.push(Pending { late: Arc::clone(&b), frame: 1 });
        q.uploads.push(Pending { late: Arc::clone(&c), frame: 1 });

        // Workers cannot jump ahead of unread head `a`, and absent entries are rejected.
        assert_eq!(q.first_unread, 0);
        assert!(q.is_first_unread(&a));
        assert!(!q.is_first_unread(&b));
        assert!(!q.is_first_unread(&c));
        assert!(!q.is_first_unread(&absent));
        assert_eq!(q.first_unread, 0);
        assert!(!read_late_inner(&absent, false, false));
        assert!(matches!(*absent.state(), Bytes::Waiting));

        // While `a` is actively being read, `b` stays gated and the drain wait cap stays 8 ms.
        let reading_a = a.begin_read(false, false, |_, _| {}).unwrap();
        assert!(!q.is_first_unread(&b));
        assert_eq!(q.first_unread, 0);
        assert_eq!(BYTES_READING_WAIT_CAP, Duration::from_millis(8));
        let waiter = Arc::clone(&a);
        let started = Instant::now();
        let acquired = std::thread::spawn(move || waiter.begin_read(true, true, |_, _| {}).is_some())
            .join()
            .unwrap();
        assert!(!acquired);
        assert!(started.elapsed() < Duration::from_millis(100));

        // Completing `a` (terminal Read) advances cursor monotonically to `b`.
        assert!(reading_a.settle(Bytes::Read(None, 0)));
        assert!(q.is_first_unread(&b));
        assert_eq!(q.first_unread, 1);
        assert!(!q.is_first_unread(&a));
        assert!(!q.is_first_unread(&c));

        // Releasing `b` (terminal Dropped) advances cursor monotonically to `c`.
        assert_eq!(drop_for_release(&b.state, &b.settled), Some(0));
        assert!(q.is_first_unread(&c));
        assert_eq!(q.first_unread, 2);
        assert!(!q.is_first_unread(&b));

        // Completing `c` advances cursor to queue length, and `taken()` resets it to 0.
        *c.state() = Bytes::Read(None, 0);
        assert_eq!(q.advance_terminal(None), 3);
        assert_eq!(q.first_unread, 3);
        q.taken();
        assert_eq!(q.first_unread, 0);
    }

    #[test]
    fn shown_from_levels_and_lacking_watch_rotate_and_complete() {
        assert_eq!(shown_from_levels(0, NEVER_READ, 4), 0);
        assert_eq!(shown_from_levels(0, NONE_THERE, 4), 0);
        assert_eq!(shown_from_levels(0, 2, 4), 2);
        assert_eq!(shown_from_levels(2, 1, 4), 2);
        assert_eq!(shown_from_levels(1, 4, 4), 1);

        let mut w = LackingWatch::new();
        assert_eq!(w.insert(0x1000, 1), 1);
        assert_eq!(w.insert(0x2000, 1), 2);
        assert_eq!(w.insert(0x3000, 2), 3);
        assert_eq!(w.insert(0x2000, 99), 3);
        assert_eq!(w.take_batch(2), vec![0x1000, 0x2000]);
        assert_eq!(w.commit_scan(Some(0x2000), &[0x1000]), 2);
        assert_eq!(w.take_batch(2), vec![0x3000, 0x2000]);
        assert_eq!(w.complete(0x2000), Some(1));
        assert_eq!(w.complete(0x3000), Some(0));
        assert_eq!(w.cursor, None);
    }

    #[test]
    fn linger_is_two_phase_and_scales_with_swap_buffers() {
        assert_eq!(linger_frames_for(2), 3);
        assert_eq!(linger_frames_for(3), 3);
        assert_eq!(linger_frames_for(4), 4);

        let wait = linger_frames_for(3);
        let mut one = Lingering {
            number: 5,
            since: 10,
            stamp: 0,
            handle: 0x1000,
            hosted: Hosted::dummy_for_test(),
        };
        for frame in 10..10 + wait {
            assert!(!one.step(frame, 50, 50, wait, true));
            assert_eq!(one.stamp, 0);
        }
        // Submit-ahead busy: never stamps until `can_stamp` is true.
        assert!(!one.step(10 + wait, 50, 50, wait, false));
        assert_eq!(one.stamp, 0);
        // Stamps `started + 1 = 51`: never completes in the stamping call.
        assert!(!one.step(10 + wait, 50, 50, wait, true));
        assert_eq!(one.stamp, 51);
        // Later stamp does not overwrite, and completion waits for 51 to finish.
        assert!(!one.step(11 + wait, 60, 50, wait, true));
        assert_eq!(one.stamp, 51);
        assert!(one.step(11 + wait, 60, 51, wait, false));

        // Stamp never precedes `number`.
        let mut ahead = Lingering {
            number: 9,
            since: 0,
            stamp: 0,
            handle: 0x2000,
            hosted: Hosted::dummy_for_test(),
        };
        assert!(!ahead.step(10, 7, 8, 3, true));
        assert_eq!(ahead.stamp, 9);
        assert!(ahead.step(10, 9, 9, 3, true));
    }

    fn show_with_filter(r: &mut Registry, filter: &shown::Filter, slot: u64, at: u32, hosted: &Arc<Hosted>) {
        let mut desc = [0; 16];
        desc[10] = at;
        let found = Found { texture: Ok((hosted.clone(), [0; 10])), miss: None, clamped: false };
        r.show(&filter.claim(slot), &View::Placed(false, [0; 14], desc), &found);
    }

    fn counted_registry() -> (Registry, &'static shown::Filter) {
        let filter = Box::leak(Box::new(shown::Filter::new()));
        (Registry::counted(filter), filter)
    }

    #[test]
    fn shown_filter_tracks_every_transition_collision_and_random_order() {
        let (mut r, filter) = counted_registry();
        let (slot, a, b) = (0x1_0000_0040u64, Hosted::dummy_for_test(), Hosted::dummy_for_test());
        let none = Found::none(Miss::Other, None);
        let matches = |r: &Registry| filter.matches(&r.by_handle, &r.lingering);

        assert!(!filter.may_have(slot));
        show_with_filter(&mut r, filter, slot, 4096, &a);
        assert!(filter.may_have(slot) && matches(&r));
        show_with_filter(&mut r, filter, slot, 4096, &b);
        show_with_filter(&mut r, filter, slot, 8192, &b);
        assert!(filter.may_have(slot) && matches(&r));
        r.show(&filter.claim(slot), &View::Placed(false, [0; 14], [0; 16]), &none);
        assert!(!filter.may_have(slot) && matches(&r));
        r.forget_slot(slot);
        assert!(!filter.may_have(slot) && matches(&r));

        // Release -> linger -> mismatch end_lingers -> matching end_lingers.
        show_with_filter(&mut r, filter, slot, 4096, &a);
        assert_eq!(r.release_slots(4096, 4097).len(), 1);
        assert!(r.by_handle.is_empty() && r.lingering.contains_key(&slot));
        assert!(filter.may_have(slot) && matches(&r));
        let mut over = vec![(slot, b.clone())];
        r.end_lingers(&mut over);
        assert!(r.lingering.contains_key(&slot) && matches(&r));
        over = vec![(slot, a.clone()), (slot, a.clone())];
        r.end_lingers(&mut over);
        assert_eq!(over.len(), 2);
        assert!(!filter.may_have(slot) && matches(&r));

        // Replacing an existing lingering entry via release keeps count at 1.
        let shown = Shown { address: 4096, key: [0; 14], view: [0; 10], hosted: a.clone() };
        assert!(r.lingering.insert(slot, (shown, a.clone())).is_none());
        show_with_filter(&mut r, filter, slot, 4096, &b);
        // `show_with_filter` already evicted `lingering[slot]`, re-insert to test occupied hand_over.
        let shown = Shown { address: 4096, key: [0; 14], view: [0; 10], hosted: a.clone() };
        assert!(r.lingering.insert(slot, (shown, a.clone())).is_none());
        assert!(matches(&r));
        let _ = r.release_slots(0, u64::MAX);
        assert!(Arc::ptr_eq(&r.lingering[&slot].1, &b));
        assert!(filter.may_have(slot) && matches(&r));
        r.forget_slot(slot);
        assert!(!filter.may_have(slot) && matches(&r));

        // Bucket collisions never hide a neighbor.
        let other = shown::Filter::neighbour(slot);
        show_with_filter(&mut r, filter, slot, 4096, &a);
        assert!(filter.may_have(other));
        r.forget_slot(other);
        assert!(filter.may_have(slot) && matches(&r));
        show_with_filter(&mut r, filter, other, 8192, &a);
        let _ = r.release_slots(8192, 8193);
        r.forget_slot(slot);
        assert!(filter.may_have(other));
        r.forget_slot(other);
        assert!(!filter.may_have(slot) && matches(&r));

        // Randomized 4,000-op invariant fuzz across 28 slots including bucket neighbours.
        let textures = [a, b, Hosted::dummy_for_test()];
        let slots: Vec<u64> = (0..24)
            .map(|i| slot + 32 * i)
            .chain((0..4).map(|i| shown::Filter::neighbour(slot + 32 * i)))
            .collect();
        let mut x = 0x5EED_1234_ABCD_0003u64;
        let mut next = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        for _ in 0..4_000 {
            let (s, tex) = (slots[next(slots.len())], &textures[next(3)]);
            let at = 4096 * (1 + next(4) as u32);
            match next(6) {
                0..=2 => show_with_filter(&mut r, filter, s, at, tex),
                3 if filter.may_have(s) => r.forget_slot(s),
                3 => {}
                4 => drop(r.release_slots(u64::from(at), u64::from(at) + 4096)),
                _ => r.end_lingers(&mut vec![(s, tex.clone())]),
            }
            assert!(r.by_handle.keys().chain(r.lingering.keys()).all(|h| filter.may_have(*h)));
            assert!(matches(&r));
        }
        for s in slots {
            r.forget_slot(s);
        }
        assert!(r.by_address.is_empty() && matches(&r));
    }

    #[test]
    fn shown_filter_never_reports_absent_during_hand_over() {
        let (mut r, filter) = counted_registry();
        let (slot, h) = (0x1_0000_0040u64, Hosted::dummy_for_test());
        show_with_filter(&mut r, filter, slot, 4096, &h);
        let (ready, done) = (std::sync::Barrier::new(2), AtomicBool::new(false));
        std::thread::scope(|s| {
            let reader = s.spawn(|| {
                ready.wait();
                let mut absent = 0u64;
                while !done.load(Relaxed) {
                    absent += u64::from(!filter.may_have(slot));
                }
                absent
            });
            ready.wait();
            for _ in 0..200_000 {
                let _ = r.by_handle.hand_over(slot, &mut r.lingering, |shown| (shown, h.clone()));
                let _ = r.lingering.hand_over(slot, &mut r.by_handle, |(shown, _)| shown);
            }
            done.store(true, Relaxed);
            assert_eq!(reader.join().unwrap(), 0);
        });
        assert!(r.by_handle.contains_key(&slot) && filter.matches(&r.by_handle, &r.lingering));
    }

    #[test]
    fn unshown_and_not_shown_clear_registry_and_hold_via_filter() {
        let (slot, h) = (0x7FFF_D00D_0040u64, Hosted::dummy_for_test());
        let known = || with_registry(|r| r.by_handle.contains_key(&slot) || r.lingering.contains_key(&slot));
        let matches = || with_registry(|r| SHOWN.matches_at(slot, &r.by_handle, &r.lingering));
        for tear_down in [unshown, not_shown] {
            with_registry(|r| show_with_filter(r, &SHOWN, slot, 0x7FFF_1000, &h));
            assert!(known() && matches());
            tear_down(slot);
            assert!(!known() && matches());
            with_registry(|r| {
                show_with_filter(r, &SHOWN, slot, 0x7FFF_2000, &h);
                let _ = r.release_slots(0x7FFF_2000, 0x7FFF_2001);
            });
            assert!(with_registry(|r| r.lingering.contains_key(&slot)) && matches());
            tear_down(slot);
            assert!(!known() && matches());
            tear_down(slot);
            assert!(!known() && matches());
        }
        let hold = Held { key: 1, hosted: h, started: 0, frame: 0, due: false, nothing: true };
        held().insert(slot, hold);
        HOLDING.fetch_add(1, Relaxed);
        unshown(slot);
        assert!(held().contains_key(&slot));
        not_shown(slot);
        assert!(!held().contains_key(&slot));
    }

    #[test]
    fn max_view_stamp_mirrors_note_view_and_views_old_at() {
        let h = Hosted::dummy_for_test();
        let w1 = [1u32; 10];
        let w2 = [2u32; 10];
        assert!(h.views_old_fast(0));
        assert!(views_old_at(&h.viewed.lock().unwrap(), 0));

        // `NoView` leaves `max_view_stamp` at 0.
        h.view_noted(&w1, ViewNote::NoView);
        assert_eq!(h.max_view_stamp.load(Relaxed), 0);
        assert!(h.views_old_fast(0));

        // `NoView -> Made(5)` updates `max_view_stamp` to 5.
        h.view_noted(&w1, ViewNote::Made(5));
        assert_eq!(h.max_view_stamp.load(Relaxed), 5);
        assert!(!h.views_old_fast(4));
        assert!(h.views_old_fast(5));

        // First `Made` stamp is kept even if a later `Made(9)` arrives for the same words.
        h.view_noted(&w1, ViewNote::Made(9));
        assert_eq!(h.max_view_stamp.load(Relaxed), 5);

        // New words with a higher stamp advance `max_view_stamp` monotonically.
        h.view_noted(&w2, ViewNote::Made(12));
        assert_eq!(h.max_view_stamp.load(Relaxed), 12);
        h.view_noted(&[3u32; 10], ViewNote::Made(7));
        assert_eq!(h.max_view_stamp.load(Relaxed), 12);

        let viewed = h.viewed.lock().unwrap();
        for f in 0..=14u64 {
            assert_eq!(h.views_old_fast(f), views_old_at(&viewed, f), "mismatch at finished={f}");
        }
    }

    fn dummy_shape_for_test() -> Arc<Shape> {
        let desc = larp_formats::texture::Desc {
            dimension: larp_formats::texture::Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: larp_formats::texture::Swizzle::LINEAR,
        };
        let layout = larp_formats::texture::Layout::new(&desc).expect("valid linear test layout");
        Arc::new(Shape {
            layout,
            base: 0,
            held: 0,
            levels: 1,
            size: 4096,
            runs: Vec::new(),
            len: 4096,
            desc: [0; 14],
            footprints: OnceLock::new(),
        })
    }

    #[test]
    fn tex_queue_detile_is_bounded_and_skips_dropped_weak_entries() {
        let mut q = TexQueueState::default();
        let before = POOL_SKIPPED.load(Relaxed);
        let h = Hosted::dummy_for_test();
        let shape = dummy_shape_for_test();
        let dropped = Late::new(h.clone(), shape.clone(), 0x7e57_0100);
        assert!(q.push_detile(&dropped));
        drop(dropped);
        assert!(q.pop().is_none(), "dropped Weak<Late> must be skipped without keeping Late alive");

        let mut live = Vec::with_capacity(LATE_QUEUE_CAP);
        for i in 0..LATE_QUEUE_CAP {
            let late = Late::new(h.clone(), shape.clone(), 0x7e57_1000 + i as u64 * 4096);
            assert!(q.push_detile(&late));
            live.push(late);
        }
        let overflow = Late::new(h, shape, 0x7e57_ffff_0000);
        assert!(!q.push_detile(&overflow));
        assert_eq!(POOL_SKIPPED.load(Relaxed), before + 1);
        assert_eq!(q.detile.len(), LATE_QUEUE_CAP);
    }

    #[test]
    fn unmap_reap_claims_only_sole_owners_outside_registry() {
        const SOLE: u64 = 0x7e57_9100_0000;
        const SHARED: u64 = 0x7e57_9200_0000;
        let shape = dummy_shape_for_test();
        let sole_h = Hosted::dummy_for_test();
        let shared_h = Hosted::dummy_for_test();
        let shared_ext = shared_h.clone();
        with_registry(|r| {
            r.entries.insert(
                SOLE,
                Entry {
                    key: [0; 14],
                    first: 0,
                    serial: 1,
                    kind: NEW,
                    shape: shape.clone(),
                    hosted: sole_h,
                    hash: None,
                    frame: 0,
                    #[cfg(feature = "diagnostics")]
                    chain: [0; crate::writers::DEPTH],
                },
            );
            r.entries.insert(
                SHARED,
                Entry {
                    key: [0; 14],
                    first: 0,
                    serial: 2,
                    kind: NEW,
                    shape,
                    hosted: shared_h,
                    hash: None,
                    frame: 0,
                    #[cfg(feature = "diagnostics")]
                    chain: [0; crate::writers::DEPTH],
                },
            );
        });
        let reap_sole = unmapped_deferred(SOLE as usize, 4096);
        assert_eq!(reap_sole.owners.len(), 1);
        assert!(with_registry(|r| !r.entries.contains_key(&SOLE)));
        reap_sole.reap();

        let reap_shared = unmapped_deferred(SHARED as usize, 4096);
        assert!(reap_shared.owners.is_empty());
        assert!(with_registry(|r| !r.entries.contains_key(&SHARED)));
        reap_shared.reap();
        assert_eq!(Arc::strong_count(&shared_ext), 1);
    }

    #[test]
    fn unmap_reap_concurrent_external_drop_never_panics_or_doubles() {
        use std::sync::Barrier;
        const BASE: u64 = 0x7e57_a000_0000;
        let shape = dummy_shape_for_test();
        let barrier = Arc::new(Barrier::new(2));
        let (tx, rx) = std::sync::mpsc::channel::<Option<Arc<Hosted>>>();
        let wb = Arc::clone(&barrier);
        let worker = std::thread::spawn(move || {
            while let Ok(Some(ext)) = rx.recv() {
                wb.wait();
                drop(ext);
                wb.wait();
            }
        });
        for i in 0..512u64 {
            let addr = BASE + i * 4096;
            let hosted = Hosted::dummy_for_test();
            let ext = hosted.clone();
            with_registry(|r| {
                r.entries.insert(
                    addr,
                    Entry {
                        key: [0; 14],
                        first: 0,
                        serial: i + 1,
                        kind: NEW,
                        shape: shape.clone(),
                        hosted,
                        hash: None,
                        frame: 0,
                        #[cfg(feature = "diagnostics")]
                        chain: [0; crate::writers::DEPTH],
                    },
                );
            });
            tx.send(Some(ext)).unwrap();
            barrier.wait();
            let reap = unmapped_deferred(addr as usize, 4096);
            assert!(reap.owners.len() <= 1);
            reap.reap();
            barrier.wait();
        }
        tx.send(None).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn unified_tex_drainer_slices_fairly_and_strands_zero_items() {
        use std::sync::atomic::AtomicUsize;

        assert_eq!(unified_subsystem_drainer_cap(16, 8), 3);
        assert_eq!(unified_subsystem_drainer_cap(24, 12), 4);
        assert_eq!(unified_subsystem_drainer_cap(32, 16), 5);
        assert_eq!(unified_subsystem_drainer_cap(4, 4), 1);
        assert_eq!(default_texture_threads(4), 2);
        assert_eq!(default_texture_threads(6), 2);
        assert_eq!(default_texture_threads(8), 2);
        assert_eq!(default_texture_threads(12), 3);
        assert_eq!(default_texture_threads(16), 4);
        assert_eq!(default_texture_threads(24), 4);
        assert!(!lower_texture_worker_priority(4, 2));
        assert!(!lower_texture_worker_priority(8, 3));
        assert!(!lower_texture_worker_priority(12, 3));
        assert!(!lower_texture_worker_priority(16, 4));

        const PRODUCERS: usize = 4;
        const PER_PRODUCER: usize = 250;
        const TOTAL: usize = PRODUCERS * PER_PRODUCER;
        const MAX_DRAINERS: usize = 2;

        struct Mock {
            queue: Mutex<TexQueueState>,
            active: AtomicUsize,
            processed: AtomicUsize,
            max_slice: AtomicUsize,
            slices: AtomicUsize,
            tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        }

        fn kick(m: &Arc<Mock>) {
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            loop {
                let cur = m.active.load(std::sync::atomic::Ordering::Acquire);
                if cur >= MAX_DRAINERS {
                    return;
                }
                if m.active
                    .compare_exchange_weak(
                        cur,
                        cur + 1,
                        std::sync::atomic::Ordering::AcqRel,
                        std::sync::atomic::Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    if let Some(tx) = m.tx.lock().unwrap().as_ref() {
                        let _ = tx.send(());
                    }
                    return;
                }
            }
        }

        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let mock = Arc::new(Mock {
            queue: Mutex::new(TexQueueState::default()),
            active: AtomicUsize::new(0),
            processed: AtomicUsize::new(0),
            max_slice: AtomicUsize::new(0),
            slices: AtomicUsize::new(0),
            tx: Mutex::new(Some(tx)),
        });
        let rx = Arc::new(Mutex::new(rx));

        let workers: Vec<_> = (0..2)
            .map(|_| {
                let m = Arc::clone(&mock);
                let rx = Arc::clone(&rx);
                std::thread::spawn(move || {
                    while rx.lock().unwrap().recv().is_ok() {
                        let m_kick = Arc::clone(&m);
                        let ran = drain_tex_slice(
                            &m.queue,
                            &m.active,
                            MAX_TEX_TASKS_PER_SLICE,
                            |q| q.stated_copy.pop_front(),
                            |_| {
                                m.processed.fetch_add(1, Relaxed);
                            },
                            move || kick(&m_kick),
                        );
                        if ran > 0 {
                            m.slices.fetch_add(1, Relaxed);
                            m.max_slice.fetch_max(ran, Relaxed);
                        }
                    }
                })
            })
            .collect();

        let producers: Vec<_> = (0..PRODUCERS)
            .map(|p| {
                let m = Arc::clone(&mock);
                std::thread::spawn(move || {
                    for i in 0..PER_PRODUCER {
                        {
                            let mut q = m.queue.lock().unwrap();
                            q.stated_copy.push_back(p * PER_PRODUCER + i);
                        }
                        kick(&m);
                    }
                })
            })
            .collect();
        for p in producers {
            p.join().unwrap();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while mock.processed.load(std::sync::atomic::Ordering::Acquire) < TOTAL
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(mock.processed.load(std::sync::atomic::Ordering::Acquire), TOTAL);
        assert_eq!(mock.active.load(std::sync::atomic::Ordering::Acquire), 0);
        assert!(mock.max_slice.load(Relaxed) <= MAX_TEX_TASKS_PER_SLICE);
        assert!(mock.slices.load(Relaxed) >= TOTAL / MAX_TEX_TASKS_PER_SLICE);
        mock.tx.lock().unwrap().take();
        drop(mock);
        drop(rx);
        for w in workers {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod arena_tests {
    use super::{OWN_UPLOAD, PLACEMENT, Queue, Want, upload_then_queue};
    use std::sync::Mutex;

    fn test_upload_then<R>(
        queue: &Mutex<Option<Queue>>,
        len: u64,
        shared: bool,
        may: impl Fn(&Queue) -> bool,
        then: impl FnOnce(&mut Queue, u64) -> R,
        mut make: impl FnMut(Want) -> Option<()>,
    ) -> (Option<R>, bool) {
        let mut warmed = false;
        let mut failed = false;
        let want = loop {
            let want = {
                let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
                let q = g.get_or_insert_with(Queue::default);
                if !may(q) {
                    return (None, warmed);
                }
                if q.bytes > 0 {
                    let at = q.epoch;
                    q.bytes = q.bytes.saturating_sub(len.next_multiple_of(PLACEMENT));
                    warmed = !failed;
                    let r = then(q, at);
                    return (Some(r), warmed);
                }
                if failed {
                    return (None, warmed);
                }
                if len > OWN_UPLOAD { Want::Own(len) } else { Want::Arena }
            };
            if !shared || !matches!(want, Want::Arena) {
                break want;
            }
            if make(Want::Arena).is_none() {
                super::ARENA_MADE.notify_all();
                failed = true;
                continue;
            }
            break want;
        };
        if make(want).is_none() && len > OWN_UPLOAD {
            return (None, warmed);
        }
        let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) || q.bytes == 0 {
            return (None, warmed);
        }
        let at = q.epoch;
        q.bytes = q.bytes.saturating_sub(len.next_multiple_of(PLACEMENT));
        (Some(then(q, at)), warmed)
    }

    #[test]
    fn failed_arena_creation_rechecks_space_and_permission_once() {
        // Exercise the exact production `upload_then_queue` control flow on the
        // miss path (zero GPU/D3D12 allocations) and all permission/sharing paths.
        let len = PLACEMENT + 1;
        for (shared, allowed) in [(true, true), (true, false), (false, true), (false, false)] {
            let q: Mutex<Option<Queue>> = Mutex::new(Some(Queue::default()));
            let mut calls = 0usize;
            let mut warm_called = false;
            let mut reap_called = false;
            // Production path: when `make` returns `None`, `upload_then_queue`
            // notifies `ARENA_MADE`, never retries `make`, never schedules warm,
            // and never drops under `QUEUE`.
            let res = upload_then_queue(
                len,
                shared,
                &q,
                |st| allowed || st.bytes == 0,
                |_, _| 1u32,
                |want| {
                    assert!(matches!(want, Want::Arena));
                    calls += 1;
                    None
                },
                |_| reap_called = true,
                || warm_called = true,
            );
            assert_eq!(res, None);
            assert_eq!(calls, 1, "shared={shared} allowed={allowed}: must not retry allocation");
            assert!(!warm_called, "must not schedule warm after failure");
            assert!(!reap_called);

            // Also check single recheck after another maker installs space mid-flight.
            let mq: Mutex<Option<Queue>> = Mutex::new(Some(Queue::default()));
            let mut mcalls = 0usize;
            let (out, warmed) = test_upload_then(
                &mq,
                len,
                shared,
                |st| allowed || st.bytes == 0,
                |_, at| at,
                |want| {
                    assert!(matches!(want, Want::Arena));
                    mcalls += 1;
                    let mut g = mq.lock().unwrap();
                    let st = g.as_mut().unwrap();
                    st.bytes = 4 * PLACEMENT;
                    st.epoch = 7;
                    None
                },
            );
            assert_eq!(mcalls, 1, "do not retry allocation");
            assert!(!warmed, "must not warm after failed alloc");
            assert_eq!(out, allowed.then_some(7));
        }

        // Oversized upload failure bypasses arena recheck immediately.
        let big: Mutex<Option<Queue>> = Mutex::new(Some(Queue::default()));
        let mut calls = 0usize;
        let out = upload_then_queue(
            OWN_UPLOAD + 1,
            true,
            &big,
            |_| true,
            |_, _| (),
            |want| {
                assert!(matches!(want, Want::Own(_)));
                calls += 1;
                None
            },
            |_| panic!("nothing to reap"),
            || panic!("must not warm"),
        );
        assert_eq!(out, None);
        assert_eq!(calls, 1);
    }

    #[test]
    fn virtual_lod_policy_monotonic_clamp_and_deferred_unmap_ordering() {
        use crate::texevents::{VirtualLodPolicy, apply_fade_clamp, from_level};
        // Initial resident mip 3.
        let mut p = VirtualLodPolicy::new(3);
        assert_eq!(p.min_lod, 3);

        // Mip-in (3 -> 1): min_lod MUST stay 3 until BOTH GRAPHICS submission AND async upload_fence retire.
        p.prepare_mip_in(1);
        assert_eq!(p.min_lod, 3);
        assert_eq!(p.poll_lower(100, |_| true), None);
        let (arm_unmap, need_poll) = p.on_shows_sent(10, 42);
        assert_eq!(arm_unmap, None);
        assert!(need_poll);
        assert_eq!(p.poll_lower(8, |_| true), None);
        assert_eq!(p.poll_lower(9, |f| f < 42), None);
        assert_eq!(p.min_lod, 3);
        assert_eq!(p.poll_lower(9, |f| f <= 42), Some(1));
        assert_eq!(p.min_lod, 1);

        // Mip-out (1 -> 4): min_lod MUST jump to 4 immediately BEFORE unmap is armed.
        p.mip_out(4, 4);
        assert_eq!(p.min_lod, 4);
        let (arm_unmap, need_poll) = p.on_shows_sent(12, 0);
        assert_eq!(arm_unmap, Some(4));
        assert!(!need_poll);

        // Rapid mip-in (4 -> 1) canceled by mip-out (1 -> 5): stale completion never lowers below 5.
        p.prepare_mip_in(1);
        assert_eq!(p.min_lod, 4);
        p.mip_out(5, 5);
        assert_eq!(p.min_lod, 5);
        let (_, need_poll) = p.on_shows_sent(14, 0);
        assert!(!need_poll);
        assert_eq!(p.poll_lower(99, |_| true), None);
        assert_eq!(p.min_lod, 5);

        // Rapid mip-out (5 -> 6) then mip-in (6 -> 2): waits for new upload before lowering to 2.
        p.mip_out(6, 6);
        assert_eq!(p.min_lod, 6);
        p.prepare_mip_in(2);
        assert_eq!(p.min_lod, 6);
        let (arm_unmap, need_poll) = p.on_shows_sent(20, 0);
        assert_eq!(arm_unmap, Some(6));
        assert!(need_poll);
        assert_eq!(p.poll_lower(18, |_| true), None);
        assert_eq!(p.poll_lower(19, |_| true), Some(2));
        assert_eq!(p.min_lod, 2);

        // Verify effective ResourceMinLODClamp / MostDetailedMip floor with `from_level`.
        // View dimension 4 = Texture2D (`MostDetailedMip` = word 4, `MipLevels` = word 5, `ResourceMinLODClamp` = word 7).
        let mut srv = [0u32; 10];
        srv[1] = 4;
        srv[4] = 0;
        srv[5] = 10;
        srv[7] = 0.0f32.to_bits();
        let mut coarse = srv;
        assert!(from_level(&mut coarse, 0, 4, 10));
        let eff_coarse = coarse[4] as f32 + f32::from_bits(coarse[7]);
        let mut fine = srv;
        assert!(from_level(&mut fine, 0, 1, 10));
        let eff_fine = fine[4] as f32 + f32::from_bits(fine[7]);
        assert_eq!(eff_coarse, 4.0);
        assert_eq!(eff_fine, 1.0);
        assert!(eff_coarse > eff_fine);
        assert_eq!(coarse[5], 6);
        assert_eq!(fine[5], 9);

        // Verify W37-A19 fractional ResourceMinLODClamp fade converges monotonically.
        let mut prev_eff = f32::INFINITY;
        for step in [4.0f32, 3.25, 2.5, 1.99999, 1.25, 1.0] {
            let mut faded = fine;
            apply_fade_clamp(&mut faded, 0, 10, step);
            let clamp = f32::from_bits(faded[7]);
            let eff = if clamp > 0.0 { clamp } else { faded[4] as f32 };
            assert!(eff <= prev_eff, "eff {eff} > prev {prev_eff} at step {step}");
            prev_eff = eff;
            if step == 1.99999 {
                assert_eq!(faded[4], 1);
                assert_eq!(clamp, 1.0 + 255.0 / 256.0);
            }
        }
        assert_eq!(prev_eff, 1.0);
        // Stricter existing engine clamp is preserved.
        let mut stricter = fine;
        stricter[7] = 5.5f32.to_bits();
        apply_fade_clamp(&mut stricter, 0, 10, 3.25);
        assert_eq!(f32::from_bits(stricter[7]), 5.5);
        // Single-mip SRV is untouched.
        let mut single = [0u32; 10];
        single[1] = 4;
        single[4] = 2;
        single[5] = 1;
        apply_fade_clamp(&mut single, 0, 10, 4.5);
        assert_eq!((single[4], single[5], single[7]), (2, 1, 0));
    }

    #[test]
    fn video_same_set_dedup_digest_and_match_guards() {
        use crate::texevents::{
            VideoPlaneState, note_video_same_set_skip, video_plane_digest128, video_plane_matches,
            video_same_set_skip_stats,
        };

        let mut buf = vec![0x5Au8; 32 * 4 + 13];
        let base = video_plane_digest128(&buf);
        assert_eq!(video_plane_digest128(&buf), base);

        // Single-bit flip in chunked body, 8-byte tail, final remainder byte, and length all alter digest.
        for idx in [0usize, 63, 128, buf.len() - 1] {
            buf[idx] ^= 1;
            assert_ne!(video_plane_digest128(&buf), base, "flip at {idx} must alter digest");
            buf[idx] ^= 1;
        }
        buf.push(0x5A);
        assert_ne!(video_plane_digest128(&buf), base, "length change must alter digest");

        let state = VideoPlaneState {
            set: 2,
            address: 0x2_0000_0000,
            size: 1_048_576,
            hosts_len: 1,
            hosts_sig: 0xABCD,
            digest: Some(base),
        };
        assert!(video_plane_matches(Some(state), 2, 0x2_0000_0000, 1_048_576, 1, 0xABCD, base));
        assert!(!video_plane_matches(None, 2, 0x2_0000_0000, 1_048_576, 1, 0xABCD, base));
        assert!(!video_plane_matches(Some(VideoPlaneState { digest: None, ..state }), 2, 0x2_0000_0000, 1_048_576, 1, 0xABCD, base));
        assert!(!video_plane_matches(Some(state), 1, 0x2_0000_0000, 1_048_576, 1, 0xABCD, base));
        assert!(!video_plane_matches(Some(state), 2, 0x2_0001_0000, 1_048_576, 1, 0xABCD, base));
        assert!(!video_plane_matches(Some(state), 2, 0x2_0000_0000, 2_097_152, 1, 0xABCD, base));
        assert!(!video_plane_matches(Some(state), 2, 0x2_0000_0000, 1_048_576, 2, 0xABCD, base));
        assert!(!video_plane_matches(Some(state), 2, 0x2_0000_0000, 1_048_576, 1, 0xABCE, base));
        assert!(!video_plane_matches(Some(state), 2, 0x2_0000_0000, 1_048_576, 1, 0xABCD, [base[0] ^ 1, base[1]]));

        let (h0, b0, c0) = video_same_set_skip_stats();
        note_video_same_set_skip(2_097_152);
        let (h1, b1, c1) = video_same_set_skip_stats();
        assert_eq!(h1, h0 + 1);
        assert_eq!(b1, b0 + 2_097_152);
        assert_eq!(c1, c0);
    }

    #[test]
    fn video_direct_detile_supports_single_and_multi_run_committed_planes() {
        use crate::texevents::{note_video_direct_detile, video_direct_detile_eligible, video_direct_detile_stats};

        // Single full-plane run and multi-run stripe planes inside `0..size` qualify.
        assert!(video_direct_detile_eligible(&[(0, 2_097_152)], 2_097_152));
        assert!(video_direct_detile_eligible(
            &[(0, 1_048_576), (1_048_576, 524_288), (1_572_864, 524_288)],
            2_097_152
        ));
        // Empty, zero-size, zero-length run, out-of-bounds, or overflow reject cleanly.
        assert!(!video_direct_detile_eligible(&[], 4096));
        assert!(!video_direct_detile_eligible(&[(0, 4096)], 0));
        assert!(!video_direct_detile_eligible(&[(0, 0)], 4096));
        assert!(!video_direct_detile_eligible(&[(0, 4097)], 4096));
        assert!(!video_direct_detile_eligible(&[(u64::MAX - 4, 8)], 4096));

        let (hits_before, bytes_before, fb_before) = video_direct_detile_stats();
        note_video_direct_detile(3_300_000);
        let (hits_after, bytes_after, fb_after) = video_direct_detile_stats();
        assert_eq!(hits_after, hits_before + 1);
        assert_eq!(bytes_after, bytes_before + 3_300_000);
        assert_eq!(fb_after, fb_before);
    }

    #[test]
    fn upload_fence_cache_collapses_monotonic_queries() {
        let mut cache = crate::texevents::UploadFenceCache::default();
        let queries = std::cell::Cell::new(0usize);
        let query = |sf: u64| {
            queries.set(queries.get() + 1);
            sf <= 10
        };
        assert!(cache.completed(0, query));
        assert_eq!(queries.get(), 0);
        // 1000 slots at fence 10 -> 1 query.
        for _ in 0..1000 {
            assert!(cache.completed(10, query));
        }
        assert_eq!(queries.get(), 1);
        // Lower fences reuse `done`.
        assert!(cache.completed(7, query));
        assert!(cache.completed(1, query));
        assert_eq!(queries.get(), 1);
        // Pending frontier 12 -> 1 query; higher fences reuse `pending`.
        assert!(!cache.completed(12, query));
        assert_eq!(queries.get(), 2);
        for sf in 12..1012 {
            assert!(!cache.completed(sf, query));
        }
        assert_eq!(queries.get(), 2);
        // Unchecked middle fence 11 still queries truthfully.
        assert!(!cache.completed(11, query));
        assert_eq!(queries.get(), 3);
    }
}
