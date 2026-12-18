//! Live texture overrides for native mods (`04-jaxe 91b5fe4`, `W9E-2`, GPL-3.0-or-later):
//! a mod names a streamed texture by its content (the mip file's path hash and
//! the texinfo's index in that file, [`Content`]) and gives an RGBA8 image; every
//! copy of that texture on the card shows the image, encoded in the texture's
//! own format and stretched to each level, until the mod clears it.
//!
//! `apps/larp/src/texture_api.rs` exports the v2 C ABI (`larp_texture_*`) and
//! delegates directly to [`texture_list`], [`texture_override`], and
//! [`texture_clear`]. `crate::mips` connects its GPU repaint/restore/listing
//! callbacks via [`register_mips_hooks`]; until hooked, the override table,
//! BC1–BC7 + plain-format encoders, and dirty batch queue remain live and
//! queryable via [`paint_for`] / [`fill`].
//!
//! Formats written: BC1–BC7 (single-subset encoders) and plain 8/16/32-bit
//! formats in [`encoding`]. Only plain 2D textures are painted.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

use windows::Win32::Graphics::Dxgi::Common::*;

use crate::mips::Content;

/// An image, RGBA8 rows top to bottom.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Image {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

/// What an overridden texture is painted with.
pub(crate) type Paint = Arc<Image>;

/// Callbacks provided by `crate::mips` to repaint, restore, and list resident
/// streamed 2D textures on the GPU.
pub(crate) struct MipsHooks {
    pub(crate) repaint_many: fn(&[(Content, Paint)]) -> usize,
    pub(crate) repaint_new: fn(&[(Content, Paint)]) -> usize,
    pub(crate) restore_many: fn(&[Content]) -> usize,
    pub(crate) listed: fn(u32, u32) -> Vec<(Content, u32, u32, i32)>,
}

static MIPS_HOOKS: OnceLock<MipsHooks> = OnceLock::new();

/// Registers the `crate::mips` GPU repaint/restore/list hooks (called once at init).
#[allow(dead_code)]
pub(crate) fn register_mips_hooks(hooks: MipsHooks) {
    let _ = MIPS_HOOKS.set(hooks);
}

/// The largest image side accepted.
const MOST_SIDE: u32 = 8192;
/// Textures painted at once, and the wait between batches so no single
/// submission carries thousands of copies.
const BATCH: usize = 192;
const GAP: Duration = Duration::from_millis(40);
/// How often the watcher checks for newly streamed copies of overridden textures.
const LOOK: Duration = Duration::from_millis(100);

/// Fast-path atomic indicating whether at least one live override exists (zero
/// lock traffic on normal upload paths when no mod overrides are active).
static HAS_OVERRIDES: AtomicBool = AtomicBool::new(false);
/// The active overrides, keyed by `(path_hash, texinfo_index)`.
static LIVE: RwLock<Option<HashMap<(u32, u32), Paint>>> = RwLock::new(None);
/// Overrides set or changed and not yet painted on the card.
static DIRTY: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
/// Serializes paints and clears so a late paint never lands after a clear.
static PAINTING: Mutex<()> = Mutex::new(());

fn live() -> std::sync::RwLockReadGuard<'static, Option<HashMap<(u32, u32), Paint>>> {
    LIVE.read().unwrap_or_else(|e| e.into_inner())
}

/// Fast atomic check for whether any live texture override is currently active.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn has_overrides() -> bool {
    HAS_OVERRIDES.load(Ordering::Relaxed)
}

/// Returns the active override paint for `content`, if any.
#[allow(dead_code)]
pub(crate) fn paint_for(content: Content) -> Option<Paint> {
    if !has_overrides() {
        return None;
    }
    live()
        .as_ref()
        .and_then(|m| m.get(&(content.path, content.index)).cloned())
}

/// The paints of `ids` that are still overridden.
fn paints_of(ids: &[(u32, u32)]) -> Vec<(Content, Paint)> {
    let live = live();
    let Some(m) = live.as_ref() else {
        return Vec::new();
    };
    ids.iter()
        .filter_map(|&(path, index)| {
            m.get(&(path, index))
                .map(|p| (Content { path, index }, p.clone()))
        })
        .collect()
}

fn repaint_many(paints: &[(Content, Paint)]) -> usize {
    MIPS_HOOKS.get().map_or(0, |h| (h.repaint_many)(paints))
}

fn repaint_new(paints: &[(Content, Paint)]) -> usize {
    MIPS_HOOKS.get().map_or(0, |h| (h.repaint_new)(paints))
}

fn restore_many(contents: &[Content]) -> usize {
    MIPS_HOOKS.get().map_or(0, |h| (h.restore_many)(contents))
}

/// Starts (once) the background thread that drains queued overrides in batches
/// and repaints newly streamed copies of overridden textures.
fn watch() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("texture-override".into())
            .spawn(|| {
                let mut since_look = Duration::ZERO;
                loop {
                    std::thread::sleep(GAP);
                    since_look += GAP;
                    let batch: Vec<(u32, u32)> = {
                        let mut d = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
                        let n = d.len().min(BATCH);
                        d.drain(..n).collect()
                    };
                    if !batch.is_empty() {
                        let _held = PAINTING.lock().unwrap_or_else(|e| e.into_inner());
                        let _ = repaint_many(&paints_of(&batch));
                        continue;
                    }
                    if since_look < LOOK {
                        continue;
                    }
                    since_look = Duration::ZERO;
                    let _ = crate::mips::prune_override_backups();
                    if !has_overrides() {
                        continue;
                    }
                    let ids: Vec<(u32, u32)> = live()
                        .as_ref()
                        .map(|m| m.keys().copied().collect())
                        .unwrap_or_default();
                    for chunk in ids.chunks(BATCH) {
                        let painted = {
                            let _held = PAINTING.lock().unwrap_or_else(|e| e.into_inner());
                            repaint_new(&paints_of(chunk))
                        };
                        if painted > 0 {
                            std::thread::sleep(GAP);
                        }
                    }
                }
            });
    });
}

/// Overrides the streamed textures `ids` with an image (`rgba`: `width` x
/// `height` RGBA8 rows, top first), replacing an earlier override of them.
/// Up to [`BATCH`] ids are painted immediately; larger batches are drained by
/// the background worker (`BATCH` per `GAP`). Returns the count painted now
/// (`0` when queued asynchronously), or `None` if the image dimensions/buffer
/// are invalid.
pub fn texture_override(ids: &[(u32, u32)], rgba: &[u8], width: u32, height: u32) -> Option<usize> {
    let bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))?;
    if width == 0 || height == 0 || width > MOST_SIDE || height > MOST_SIDE || rgba.len() < bytes {
        return None;
    }
    if ids.is_empty() {
        return Some(0);
    }
    let image = Arc::new(Image {
        width,
        height,
        rgba: rgba[..bytes].to_vec(),
    });
    watch();
    let _held = PAINTING.lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
        let live = live.get_or_insert_with(Default::default);
        for &id in ids {
            live.insert(id, image.clone());
        }
        HAS_OVERRIDES.store(!live.is_empty(), Ordering::Release);
    }
    if ids.len() > BATCH {
        DIRTY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend_from_slice(ids);
        tracing::info!(
            "texture override: {} textures ({width}x{height}) queued",
            ids.len()
        );
        return Some(0);
    }
    let paints: Vec<(Content, Paint)> = ids
        .iter()
        .map(|&(path, index)| (Content { path, index }, image.clone()))
        .collect();
    let n = repaint_many(&paints);
    tracing::info!(
        "texture override: {} textures ({width}x{height}), {n} on the card painted",
        ids.len()
    );
    Some(n)
}

/// Removes overrides for `ids` and restores the title's original texels on the
/// card. Returns the number of `ids` that had an active override.
pub fn texture_clear(ids: &[(u32, u32)]) -> usize {
    let _held = PAINTING.lock().unwrap_or_else(|e| e.into_inner());
    let gone: HashSet<(u32, u32)> = ids.iter().copied().collect();
    DIRTY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|id| !gone.contains(id));
    let had = {
        let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
        let removed = live.as_mut().map_or(0, |m| {
            ids.iter().filter(|id| m.remove(id).is_some()).count()
        });
        let any = live.as_ref().is_some_and(|m| !m.is_empty());
        HAS_OVERRIDES.store(any, Ordering::Release);
        removed
    };
    let contents: Vec<Content> = ids
        .iter()
        .map(|&(path, index)| Content { path, index })
        .collect();
    let n = restore_many(&contents);
    tracing::info!(
        "texture override: {} cleared, {n} on the card given back",
        ids.len()
    );
    had
}

/// A streamed texture currently resident on the card ([`texture_list`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Listed {
    pub path: u32,
    pub index: u32,
    pub width: u32,
    pub height: u32,
    /// Its DXGI format.
    pub format: u32,
    /// Whether an override currently paints it.
    pub overridden: bool,
}

/// Lists paintable streamed 2D textures currently resident on the card with
/// longer side in `min..=max`, sorted by `(path, index)`.
pub fn texture_list(min: u32, max: u32) -> Vec<Listed> {
    let Some(hooks) = MIPS_HOOKS.get() else {
        return Vec::new();
    };
    let mut out: Vec<Listed> = {
        let live = live();
        (hooks.listed)(min, max)
            .into_iter()
            .map(|(c, width, height, format)| Listed {
                path: c.path,
                index: c.index,
                width,
                height,
                format: format as u32,
                overridden: live
                    .as_ref()
                    .is_some_and(|m| m.contains_key(&(c.path, c.index))),
            })
            .collect()
    };
    out.sort_by_key(|l| (l.path, l.index));
    out
}

/// Writes `paint` into mapped upload memory for a level `width` x `height`
/// pixels (`rows` rows of `row_bytes` at `data + offset`, `pitch` apart,
/// `depth` slices of `rows`). Unsupported formats are left untouched.
///
/// # Safety
/// `data` must point to writable memory covering the entire subresource footprint.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) unsafe fn fill(
    data: *mut u8,
    offset: u64,
    pitch: u32,
    width: u32,
    height: u32,
    rows: u32,
    depth: u32,
    row_bytes: u64,
    format: DXGI_FORMAT,
    paint: &Paint,
) {
    let Some(encoded) = encode(paint, width, height, format) else {
        return;
    };
    for r in 0..u64::from(rows) * u64::from(depth) {
        let Some(src) = encoded.get((r % u64::from(rows)) as usize) else {
            continue;
        };
        // SAFETY: inside the footprint, by the caller.
        let row = unsafe {
            std::slice::from_raw_parts_mut(
                data.add((offset + r * u64::from(pitch)) as usize),
                row_bytes as usize,
            )
        };
        let n = row.len().min(src.len());
        row[..n].copy_from_slice(&src[..n]);
    }
}

/// Nearest-neighbour stretch of `image` to `w` x `h`.
fn stretch(image: &Image, w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let sy = (u64::from(y) * u64::from(image.height) / u64::from(h)) as u32;
        for x in 0..w {
            let sx = (u64::from(x) * u64::from(image.width) / u64::from(w)) as u32;
            let s = ((sy * image.width + sx) * 4) as usize;
            let o = ((y * w + x) * 4) as usize;
            out[o..o + 4].copy_from_slice(&image.rgba[s..s + 4]);
        }
    }
    out
}

fn rgb565(p: [u8; 3]) -> u16 {
    (u16::from(p[0]) >> 3) << 11 | (u16::from(p[1]) >> 2) << 5 | u16::from(p[2]) >> 3
}

fn from565(c: u16) -> [i32; 3] {
    let (r, g, b) = (
        i32::from(c >> 11 & 31),
        i32::from(c >> 5 & 63),
        i32::from(c & 31),
    );
    [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2]
}

/// One 4x4 block of RGBA pixels as BC1 (4-colour opaque mode).
fn bc1_block(px: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut lo = [255u8; 3];
    let mut hi = [0u8; 3];
    for p in px {
        for c in 0..3 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    let (mut c0, mut c1) = (rgb565(hi), rgb565(lo));
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    if c0 == c1 {
        return out;
    }
    let (a, b) = (from565(c0), from565(c1));
    let palette = [
        a,
        b,
        [0, 1, 2].map(|c| (2 * a[c] + b[c]) / 3),
        [0, 1, 2].map(|c| (a[c] + 2 * b[c]) / 3),
    ];
    let mut indices = 0u32;
    for (i, p) in px.iter().enumerate() {
        let best = (0..4)
            .min_by_key(|&k| {
                (0..3)
                    .map(|c| (i32::from(p[c]) - palette[k][c]).pow(2))
                    .sum::<i32>()
            })
            .unwrap() as u32;
        indices |= best << (2 * i);
    }
    out[4..8].copy_from_slice(&indices.to_le_bytes());
    out
}

fn linear(v: u8) -> f32 {
    (f32::from(v) / 255.0).powf(2.2)
}

fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let b = v.min(65504.0).to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    (exp as u16) << 10 | ((b >> 13) & 0x3ff) as u16
}

fn px_bytes(f: DXGI_FORMAT, p: [u8; 4]) -> Vec<u8> {
    let l = ((u32::from(p[0]) * 77 + u32::from(p[1]) * 150 + u32::from(p[2]) * 29) >> 8) as u8;
    let lin = |c: u8| half(linear(c)).to_le_bytes();
    match f {
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_A8_UNORM => vec![l],
        DXGI_FORMAT_R8G8_UNORM => vec![l, l],
        DXGI_FORMAT_R16_UNORM => (u16::from(l) * 257).to_le_bytes().to_vec(),
        DXGI_FORMAT_R16_FLOAT => lin(l).to_vec(),
        DXGI_FORMAT_R16G16_FLOAT => [lin(l), lin(l)].concat(),
        DXGI_FORMAT_R32_FLOAT => linear(l).to_le_bytes().to_vec(),
        DXGI_FORMAT_R10G10B10A2_UNORM => {
            let c = |v: u8| u32::from(v) * 1023 / 255;
            (c(p[0]) | c(p[1]) << 10 | c(p[2]) << 20 | 3 << 30)
                .to_le_bytes()
                .to_vec()
        }
        _ => [lin(p[0]), lin(p[1]), lin(p[2]), half(1.0).to_le_bytes()].concat(),
    }
}

/// One 4x4 block as BC6H unsigned mode 11 (one region, 10-bit endpoints, 4-bit weights).
fn bc6_block(px: &[[u8; 4]; 16]) -> [u8; 16] {
    let q = |c: u8| (u32::from(half(linear(c))) / 31).min(1023) as i32;
    let qs: Vec<[i32; 3]> = px.iter().map(|p| [q(p[0]), q(p[1]), q(p[2])]).collect();
    let mut e0 = [1023i32; 3];
    let mut e1 = [0i32; 3];
    for p in &qs {
        for c in 0..3 {
            e0[c] = e0[c].min(p[c]);
            e1[c] = e1[c].max(p[c]);
        }
    }
    let span: Vec<i64> = (0..3).map(|c| i64::from(e1[c] - e0[c])).collect();
    let len: i64 = span.iter().map(|s| s * s).sum();
    let mut w: Vec<u32> = qs
        .iter()
        .map(|p| {
            if len == 0 {
                return 0;
            }
            let dot: i64 = (0..3).map(|c| i64::from(p[c] - e0[c]) * span[c]).sum();
            ((dot * 15 + len / 2) / len).clamp(0, 15) as u32
        })
        .collect();
    if w[0] >= 8 {
        std::mem::swap(&mut e0, &mut e1);
        for v in &mut w {
            *v = 15 - *v;
        }
    }
    let mut bits = 0u128;
    let mut at = 0;
    let mut put = |v: u32, n: u32| {
        bits |= u128::from(v & ((1 << n) - 1)) << at;
        at += n;
    };
    put(3, 5);
    for c in 0..3 {
        put(e0[c] as u32, 10);
    }
    for c in 0..3 {
        put(e1[c] as u32, 10);
    }
    put(w[0], 3);
    for &v in &w[1..] {
        put(v, 4);
    }
    bits.to_le_bytes()
}

fn bc2_alpha(px: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut bits = 0u64;
    for (i, p) in px.iter().enumerate() {
        bits |= u64::from(p[3] >> 4) << (4 * i);
    }
    bits.to_le_bytes()
}

fn luma(px: &[[u8; 4]; 16]) -> [[u8; 4]; 16] {
    px.map(|p| {
        let l = ((u32::from(p[0]) * 77 + u32::from(p[1]) * 150 + u32::from(p[2]) * 29) >> 8) as u8;
        [l, l, l, l]
    })
}

fn bc3_alpha(px: &[[u8; 4]; 16]) -> [u8; 8] {
    let a0 = px.iter().map(|p| p[3]).max().unwrap();
    let a1 = px.iter().map(|p| p[3]).min().unwrap();
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    if a0 == a1 {
        return out;
    }
    let (f0, f1) = (i32::from(a0), i32::from(a1));
    let palette: Vec<i32> = (0..8)
        .map(|k| match k {
            0 => f0,
            1 => f1,
            k => ((8 - k) * f0 + (k - 1) * f1) / 7,
        })
        .collect();
    let mut bits = 0u64;
    for (i, p) in px.iter().enumerate() {
        let best = (0..8)
            .min_by_key(|&k| (i32::from(p[3]) - palette[k]).abs())
            .unwrap() as u64;
        bits |= best << (3 * i);
    }
    out[2..8].copy_from_slice(&bits.to_le_bytes()[..6]);
    out
}

/// One 4x4 block as BC7 mode 6 (single subset, 7-bit RGBA endpoints, 4-bit weights).
fn bc7_block(px: &[[u8; 4]; 16]) -> [u8; 16] {
    let mut lo = [255u8; 4];
    let mut hi = [0u8; 4];
    for p in px {
        for c in 0..4 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    let (mut e0, mut e1) = (lo.map(|v| v >> 1), hi.map(|v| v >> 1));
    let span: Vec<i32> = (0..4)
        .map(|c| i32::from(e1[c]) - i32::from(e0[c]))
        .collect();
    let len: i32 = span.iter().map(|s| s * s).sum();
    let mut w: Vec<u32> = px
        .iter()
        .map(|p| {
            if len == 0 {
                return 0;
            }
            let dot: i32 = (0..4)
                .map(|c| (i32::from(p[c] >> 1) - i32::from(e0[c])) * span[c])
                .sum();
            ((dot * 15 + len / 2) / len).clamp(0, 15) as u32
        })
        .collect();
    if w[0] >= 8 {
        std::mem::swap(&mut e0, &mut e1);
        for v in &mut w {
            *v = 15 - *v;
        }
    }
    let mut bits = 0u128;
    let mut at = 0;
    let mut put = |v: u32, n: u32| {
        bits |= u128::from(v & ((1 << n) - 1)) << at;
        at += n;
    };
    put(1 << 6, 7);
    for c in 0..4 {
        put(u32::from(e0[c]), 7);
        put(u32::from(e1[c]), 7);
    }
    put(0, 1);
    put(0, 1);
    put(w[0], 3);
    for &v in &w[1..] {
        put(v, 4);
    }
    bits.to_le_bytes()
}

enum Encoding {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6,
    Px(DXGI_FORMAT),
    Bc7,
    Rgba,
    Bgra,
}

/// Whether [`fill`] can encode `format`.
#[allow(dead_code)]
pub(crate) fn paintable(format: DXGI_FORMAT) -> bool {
    encoding(format).is_some()
}

fn encoding(format: DXGI_FORMAT) -> Option<Encoding> {
    Some(match format {
        DXGI_FORMAT_BC1_UNORM | DXGI_FORMAT_BC1_UNORM_SRGB | DXGI_FORMAT_BC1_TYPELESS => {
            Encoding::Bc1
        }
        DXGI_FORMAT_BC2_UNORM | DXGI_FORMAT_BC2_UNORM_SRGB | DXGI_FORMAT_BC2_TYPELESS => {
            Encoding::Bc2
        }
        DXGI_FORMAT_BC3_UNORM | DXGI_FORMAT_BC3_UNORM_SRGB | DXGI_FORMAT_BC3_TYPELESS => {
            Encoding::Bc3
        }
        DXGI_FORMAT_BC4_UNORM | DXGI_FORMAT_BC4_TYPELESS => Encoding::Bc4,
        DXGI_FORMAT_BC5_UNORM | DXGI_FORMAT_BC5_TYPELESS => Encoding::Bc5,
        DXGI_FORMAT_BC7_UNORM | DXGI_FORMAT_BC7_UNORM_SRGB | DXGI_FORMAT_BC7_TYPELESS => {
            Encoding::Bc7
        }
        DXGI_FORMAT_BC6H_UF16 | DXGI_FORMAT_BC6H_TYPELESS => Encoding::Bc6,
        DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R16G16B16A16_FLOAT => Encoding::Px(format),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_TYPELESS => Encoding::Rgba,
        DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8A8_TYPELESS => Encoding::Bgra,
        _ => return None,
    })
}

fn encode(image: &Image, w: u32, h: u32, format: DXGI_FORMAT) -> Option<Vec<Vec<u8>>> {
    let e = encoding(format)?;
    let (w, h) = (w.max(1), h.max(1));
    let rgba = stretch(image, w, h);
    let at = |x: u32, y: u32| -> [u8; 4] {
        let o = ((y.min(h - 1) * w + x.min(w - 1)) * 4) as usize;
        rgba[o..o + 4].try_into().unwrap()
    };
    Some(match e {
        Encoding::Px(f) => (0..h)
            .map(|y| (0..w).flat_map(|x| px_bytes(f, at(x, y))).collect())
            .collect(),
        Encoding::Rgba | Encoding::Bgra => (0..h)
            .map(|y| {
                (0..w)
                    .flat_map(|x| {
                        let p = at(x, y);
                        if matches!(e, Encoding::Bgra) {
                            [p[2], p[1], p[0], p[3]]
                        } else {
                            p
                        }
                    })
                    .collect()
            })
            .collect(),
        _ => (0..h.div_ceil(4))
            .map(|by| {
                let mut row = Vec::new();
                for bx in 0..w.div_ceil(4) {
                    let mut px = [[0u8; 4]; 16];
                    for (i, p) in px.iter_mut().enumerate() {
                        *p = at(bx * 4 + i as u32 % 4, by * 4 + i as u32 / 4);
                    }
                    match e {
                        Encoding::Bc1 => row.extend_from_slice(&bc1_block(&px)),
                        Encoding::Bc2 => {
                            row.extend_from_slice(&bc2_alpha(&px));
                            row.extend_from_slice(&bc1_block(&px));
                        }
                        Encoding::Bc3 => {
                            row.extend_from_slice(&bc3_alpha(&px));
                            row.extend_from_slice(&bc1_block(&px));
                        }
                        Encoding::Bc4 => row.extend_from_slice(&bc3_alpha(&luma(&px))),
                        Encoding::Bc5 => {
                            let l = bc3_alpha(&luma(&px));
                            row.extend_from_slice(&l);
                            row.extend_from_slice(&l);
                        }
                        Encoding::Bc6 => row.extend_from_slice(&bc6_block(&px)),
                        _ => row.extend_from_slice(&bc7_block(&px)),
                    }
                }
                row
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc4_and_bc5_sizes() {
        let p = Image {
            width: 1,
            height: 1,
            rgba: vec![200, 100, 50, 255],
        };
        assert_eq!(encode(&p, 8, 8, DXGI_FORMAT_BC4_UNORM).unwrap()[0].len(), 16);
        assert_eq!(encode(&p, 8, 8, DXGI_FORMAT_BC5_UNORM).unwrap()[0].len(), 32);
        assert_eq!(encode(&p, 8, 8, DXGI_FORMAT_BC2_UNORM).unwrap()[0].len(), 32);
        assert_eq!(encode(&p, 8, 8, DXGI_FORMAT_BC6H_UF16).unwrap()[0].len(), 32);
        for (f, n) in [
            (DXGI_FORMAT_R8_UNORM, 1),
            (DXGI_FORMAT_A8_UNORM, 1),
            (DXGI_FORMAT_R8G8_UNORM, 2),
            (DXGI_FORMAT_R16_UNORM, 2),
            (DXGI_FORMAT_R16_FLOAT, 2),
            (DXGI_FORMAT_R16G16_FLOAT, 4),
            (DXGI_FORMAT_R32_FLOAT, 4),
            (DXGI_FORMAT_R10G10B10A2_UNORM, 4),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8),
        ] {
            assert_eq!(encode(&p, 4, 2, f).unwrap()[0].len(), 4 * n, "{f:?}");
        }
    }

    #[test]
    fn halves_and_bc6_header() {
        assert_eq!(half(1.0), 0x3C00);
        assert_eq!(half(0.5), 0x3800);
        let v = u128::from_le_bytes(bc6_block(&[[255, 255, 255, 255]; 16]));
        assert_eq!(v & 31, 3);
        assert_eq!((v >> 5) & 1023, 495);
    }

    #[test]
    fn bc1_of_one_colour() {
        let b = bc1_block(&[[255, 0, 0, 255]; 16]);
        assert_eq!(b, [0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0]);
    }

    #[test]
    fn bc1_two_colours_pick_their_endpoints() {
        let mut px = [[0, 0, 0, 255]; 16];
        px[5] = [255, 255, 255, 255];
        let b = bc1_block(&px);
        assert_eq!(u16::from_le_bytes([b[0], b[1]]), 0xFFFF);
        assert_eq!(u16::from_le_bytes([b[2], b[3]]), 0);
        let idx = u32::from_le_bytes(b[4..8].try_into().unwrap());
        assert_eq!(idx >> 10 & 3, 0);
        assert_eq!(idx & 3, 1);
    }

    #[test]
    fn bc7_mode6_header_and_anchor() {
        let mut px = [[255, 255, 255, 255]; 16];
        px[3] = [0, 0, 0, 255];
        let v = u128::from_le_bytes(bc7_block(&px));
        assert_eq!(v & 0x7F, 0x40);
        let w0 = (v >> 65) & 7;
        let w3 = (v >> (68 + 4 * 2)) & 15;
        assert_ne!(w0, w3);
    }

    #[test]
    fn stretch_nearest() {
        let i = Image {
            width: 2,
            height: 1,
            rgba: vec![1, 1, 1, 1, 2, 2, 2, 2],
        };
        assert_eq!(
            stretch(&i, 4, 1),
            vec![1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]
        );
    }

    #[test]
    fn override_registry_validates_and_clears_entries() {
        let px = [255u8, 0, 128, 255];
        assert!(texture_override(&[(1, 2)], &px, 0, 1).is_none());
        assert!(texture_override(&[(1, 2)], &px, 9000, 1).is_none());
        assert!(texture_override(&[(1, 2)], &px[..2], 1, 1).is_none());
        let id = (0xDEAD_BEEF, 7);
        assert_eq!(texture_override(&[id], &px, 1, 1), Some(0));
        assert!(has_overrides());
        assert!(paint_for(Content { path: id.0, index: id.1 }).is_some());
        assert_eq!(texture_clear(&[id]), 1);
        assert!(paint_for(Content { path: id.0, index: id.1 }).is_none());
    }
}
