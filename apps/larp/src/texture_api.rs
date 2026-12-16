//! Live texture override v2 C ABI for native mods (`04-jaxe 91b5fe4`, GPL-3.0-or-later).
//!
//! Exported by name from `larp.exe` (`/EXPORT:larp_texture_*` in `apps/larp/build.rs`):
//! a mod resolves them via `GetProcAddress(GetModuleHandleW(NULL), ...)`.
//! A texture is identified by `(path, index)` — the mip file's path hash (`record+0x24`)
//! and its texinfo index.
//!
//! The GPU backing (`larp_gpu::texture_override`) registers callbacks via
//! [`register_backend`]; until registered, the C exports fail cleanly (`0` / `-1`).

use std::sync::OnceLock;

/// The version of these exports. A mod checks it before calling anything else.
pub const VERSION: u32 = 2;

/// One texture entry written by [`larp_texture_list`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LarpTexture {
    pub path: u32,
    pub index: u32,
    pub width: u32,
    pub height: u32,
    /// Its DXGI format.
    pub format: u32,
    /// 1 if an override paints it now.
    pub overridden: u32,
}

/// GPU backend callbacks registered by the graphics layer (`larp_gpu::texture_override`).
pub struct TextureBackend {
    pub list: fn(u32, u32) -> Vec<LarpTexture>,
    pub set_override: fn(&[(u32, u32)], &[u8], u32, u32) -> Option<usize>,
    pub clear: fn(&[(u32, u32)]) -> usize,
}

static BACKEND: OnceLock<TextureBackend> = OnceLock::new();

/// Registers the GPU texture-override backend (called once at startup).
pub fn register_backend(backend: TextureBackend) {
    let _ = BACKEND.set(backend);
}

/// Connects the exported C ABI (`larp_texture_*`) to `larp_gpu::texture_override` (`W9E-2`).
/// Idempotent (`OnceLock`): safe to call before mod loading and again during `run::run`.
pub fn install() {
    register_backend(TextureBackend {
        list: |min, max| {
            larp_hle::texture_override::texture_list(min, max)
                .into_iter()
                .map(|t| LarpTexture {
                    path: t.path,
                    index: t.index,
                    width: t.width,
                    height: t.height,
                    format: t.format,
                    overridden: u32::from(t.overridden),
                })
                .collect()
        },
        set_override: larp_hle::texture_override::texture_override,
        clear: larp_hle::texture_override::texture_clear,
    });
}

/// The version of these exports ([`VERSION`]).
#[unsafe(no_mangle)]
pub extern "C" fn larp_texture_api_version() -> u32 {
    VERSION
}

/// Decodes `count` `(path, index)` pairs from `ids`.
///
/// # Safety
/// `ids` points to `2 * count` readable `u32`s.
unsafe fn id_list(ids: *const u32, count: u32) -> Option<Vec<(u32, u32)>> {
    if ids.is_null() || count > (1 << 20) {
        return None;
    }
    // SAFETY: caller's contract.
    let flat = unsafe { std::slice::from_raw_parts(ids, 2 * count as usize) };
    Some(flat.chunks_exact(2).map(|p| (p[0], p[1])).collect())
}

/// Writes streamed 2D textures currently resident on the GPU (`min..=max` texels
/// on their longer side) into `out` (up to `most`), sorted by `(path, index)`.
/// Returns total matching count (which may exceed `most`), or `0` if backend inactive.
///
/// # Safety
/// `out` points to `most` writable [`LarpTexture`]s (or null with `most == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn larp_texture_list(
    min: u32,
    max: u32,
    out: *mut LarpTexture,
    most: u32,
) -> i32 {
    let Some(backend) = BACKEND.get() else {
        return 0;
    };
    let all = (backend.list)(min, max);
    if !out.is_null() {
        for (i, t) in all.iter().take(most as usize).enumerate() {
            // SAFETY: caller guarantees `most` writable slots at `out`.
            unsafe { out.add(i).write(*t) };
        }
    }
    i32::try_from(all.len()).unwrap_or(i32::MAX)
}

/// Paints `count` streamed textures `ids` with `width x height` RGBA8 pixels
/// until [`larp_texture_clear`]. Returns count painted immediately, or `-1` if refused.
///
/// # Safety
/// `ids` points to `2 * count` readable `u32`s and `rgba` to `width * height * 4` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn larp_texture_override(
    ids: *const u32,
    count: u32,
    rgba: *const u8,
    width: u32,
    height: u32,
) -> i32 {
    if rgba.is_null() || width == 0 || height == 0 || width > 8192 || height > 8192 {
        return -1;
    }
    let Some(backend) = BACKEND.get() else {
        return -1;
    };
    // SAFETY: caller's contract.
    let Some(ids) = (unsafe { id_list(ids, count) }) else {
        return -1;
    };
    let Some(len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
    else {
        return -1;
    };
    // SAFETY: caller's contract.
    let bytes = unsafe { std::slice::from_raw_parts(rgba, len) };
    match (backend.set_override)(&ids, bytes, width, height) {
        Some(n) => i32::try_from(n).unwrap_or(i32::MAX),
        None => -1,
    }
}

/// Clears texture overrides for `count` `(path, index)` pairs in `ids`.
/// Returns number cleared, or `-1` if refused.
///
/// # Safety
/// `ids` points to `2 * count` readable `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn larp_texture_clear(ids: *const u32, count: u32) -> i32 {
    let Some(backend) = BACKEND.get() else {
        return -1;
    };
    // SAFETY: caller's contract.
    let Some(ids) = (unsafe { id_list(ids, count) }) else {
        return -1;
    };
    i32::try_from((backend.clear)(&ids)).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_is_2_and_rejects_invalid_args() {
        assert_eq!(larp_texture_api_version(), 2);
        assert_eq!(std::mem::size_of::<LarpTexture>(), 24);
        unsafe {
            assert_eq!(larp_texture_override(std::ptr::null(), 1, [0u8; 4].as_ptr(), 1, 1), -1);
            assert_eq!(larp_texture_override([1u32, 2].as_ptr(), 1, std::ptr::null(), 1, 1), -1);
            assert_eq!(larp_texture_override([1u32, 2].as_ptr(), 1, [0u8; 4].as_ptr(), 0, 1), -1);
            assert_eq!(larp_texture_override([1u32, 2].as_ptr(), 1, [0u8; 4].as_ptr(), 9000, 1), -1);
            assert_eq!(larp_texture_clear(std::ptr::null(), 1), -1);
        }
    }

    #[test]
    fn install_wires_backend_and_roundtrips_override_and_clear() {
        install();
        let ids = [0xCAFE_BABEu32, 42u32];
        let rgba = [255u8, 64, 32, 255];
        unsafe {
            assert_eq!(larp_texture_list(0, 4096, std::ptr::null_mut(), 0), 0);
            assert_eq!(
                larp_texture_override(ids.as_ptr(), 1, rgba.as_ptr(), 1, 1),
                0
            );
            assert_eq!(larp_texture_clear(ids.as_ptr(), 1), 1);
            assert_eq!(larp_texture_clear(ids.as_ptr(), 1), 0);
        }
    }
}
