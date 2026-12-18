//! `LARP_DEEP_BARRIERS` (on by default, `0` turns it off): three sound narrowings
//! on top of Loom (`super::loom`), from the Atlas package's Loom C46 (after VIKit
//! `d50d6df8`) and C51A/C51B (GPL-3.0-or-later), hardened with LarpCeption `a521335`'s
//! pure compute-UAV write-scope guard:
//!
//! - Subsumption: drops buffered globals already covered in both syncs and accesses
//!   by another buffered global ([`push`], [`subsume`]).
//! - Before a compute dispatch: narrows a pure compute-UAV texture barrier into
//!   `GENERIC_READ` whose `SyncAfter` is shading + `SYNC_COPY` to
//!   `SYNC_COMPUTE_SHADING | SYNC_COPY`, owing the graphics read to the next
//!   non-dispatch command ([`narrow_generic_read`]).
//! - Texture refinement ([`refine_textures`]): drops pure read-to-read same-layout
//!   non-discard texture barriers (respecting `no_elide` flags) and narrows
//!   `SyncBefore` of transitions leaving `RENDER_TARGET` or `DEPTH_STENCIL_WRITE`
//!   from `SYNC_ALL`/`SYNC_ALL_SHADING` to `SYNC_RENDER_TARGET`/`SYNC_DEPTH_STENCIL`.

use super::{
    ACCESS_COMMON, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_NO_ACCESS,
    ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, Global,
    LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED,
    LAYOUT_UNORDERED_ACCESS, SYNC_ALL, SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY,
    SYNC_DEPTH_STENCIL, SYNC_DRAW, SYNC_INDEX_INPUT, SYNC_NONE, SYNC_NON_PIXEL_SHADING,
    SYNC_PIXEL_SHADING, SYNC_RAYTRACING, SYNC_RENDER_TARGET, SYNC_VERTEX_SHADING, Texture,
};

const SYNC_SPLIT: u32 = 0x8000_0000;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
/// Accesses that only read a texture.
const READ_ONLY: u32 =
    ACCESS_SHADER_RESOURCE | ACCESS_DEPTH_STENCIL_READ | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE;

const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(SYNC_SPLIT == D3D12_BARRIER_SYNC_SPLIT.0 as u32);
    assert!(ACCESS_DEPTH_STENCIL_READ == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32);
    assert!(ACCESS_RESOLVE_SOURCE == D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32);
};

/// Whether `LARP_DEEP_BARRIERS` is on (default ON; `=0` disables).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_DEEP_BARRIERS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "barriers: LARP_DEEP_BARRIERS (buffered global subsumption, GENERIC_READ dispatch narrowing, read-to-read & RT/DSV texture refinement; Atlas Loom C46/C51A/C51B)"
        );
        on
    })
}

/// Expands compound `D3D12_BARRIER_SYNC` umbrella bits into the concrete stages they cover.
#[inline]
fn expand(sync: u32) -> u32 {
    let mut s = sync;
    if s & SYNC_DRAW != 0 {
        s |= SYNC_INDEX_INPUT
            | SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_DEPTH_STENCIL
            | SYNC_RENDER_TARGET;
    }
    if s & SYNC_ALL_SHADING != 0 {
        s |= SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_RAYTRACING
            | SYNC_NON_PIXEL_SHADING;
    }
    if s & SYNC_NON_PIXEL_SHADING != 0 {
        s |= SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    s
}

#[inline]
fn sync_covers(big: u32, small: u32) -> bool {
    if (big | small) & SYNC_SPLIT != 0 {
        return big == small;
    }
    if big & SYNC_ALL != 0 || small == SYNC_NONE {
        return true;
    }
    if small & SYNC_ALL != 0 {
        return false;
    }
    let small = expand(small);
    expand(big) & small == small
}

#[inline]
fn access_covers(big: u32, small: u32) -> bool {
    if big == ACCESS_NO_ACCESS || small == ACCESS_NO_ACCESS {
        return big == small;
    }
    big == ACCESS_COMMON || (small != ACCESS_COMMON && big & small == small)
}

/// True if `big` covers every stage and access of `small` on both sides.
#[inline]
pub(super) fn subsumes(big: &Global, small: &Global) -> bool {
    (0..2).all(|i| sync_covers(big.sync[i], small.sync[i]) && access_covers(big.access[i], small.access[i]))
}

/// Inserts `g` into `globals`, dropping it if already subsumed and removing any entries `g` subsumes.
pub(super) fn push(globals: &mut Vec<Global>, g: Global) {
    if globals.iter().any(|p| subsumes(p, &g)) {
        return;
    }
    globals.retain(|p| !subsumes(&g, p));
    globals.push(g);
}

/// Removes any global entries subsumed by another entry in `globals`.
pub(super) fn subsume(globals: &mut Vec<Global>) {
    if globals.len() > 1 {
        let all = std::mem::take(globals);
        for g in all {
            push(globals, g);
        }
    }
}

/// Before a compute dispatch, narrows a pure compute-UAV texture transition into
/// `GENERIC_READ` whose `SyncAfter` is shading + `SYNC_COPY` (with compute accesses
/// + `COPY_SOURCE`) to `SYNC_COMPUTE_SHADING | SYNC_COPY`, returning the owed
/// shader-read access mask for later graphics work.
///
/// Strictly requires pure compute-UAV `before` (LarpCeption `a521335`) so
/// `RENDER_TARGET` / `DEPTH_STENCIL` / `COPY` write scopes are never dropped.
pub(super) fn narrow_generic_read(
    t: &mut Texture,
    shading: u32,
    has_compute: u32,
    compute: u32,
) -> Option<u32> {
    let before_compute_uav = t.sync[0] == SYNC_COMPUTE_SHADING
        && t.access[0] == ACCESS_UNORDERED_ACCESS
        && t.layout[0] == LAYOUT_UNORDERED_ACCESS;
    if !before_compute_uav {
        return None;
    }
    let after = t.sync[1];
    let narrows = t.layout[1] == LAYOUT_GENERIC_READ
        && after & has_compute != 0
        && after & !(shading | SYNC_COPY) == 0
        && after & shading & !SYNC_COMPUTE_SHADING != 0
        && t.access[1] != ACCESS_COMMON
        && t.access[1] & !(compute | ACCESS_COPY_SOURCE) == 0;
    if !narrows {
        return None;
    }
    t.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
    Some(t.access[1] & !ACCESS_COPY_SOURCE)
}

/// Drops same-layout, non-discard, pure read-to-read transitions (unless flagged in `no_elide`).
/// Used by `barriers::title_groups` when `graph::narrow_textures_masked` already performed
/// RT/DSV `SyncBefore` narrowing and `Read::has_tex_ro_noop` flagged at least one candidate.
pub(super) fn drop_readonly_noops(textures: &mut Vec<Texture>, no_elide: &[bool]) -> u32 {
    let mut dropped = 0u32;
    let mut idx = 0usize;
    textures.retain(|t| {
        let protected = no_elide.get(idx).copied().unwrap_or(false);
        idx += 1;
        if !protected
            && t.layout[0] == t.layout[1]
            && t.layout[0] != LAYOUT_UNDEFINED
            && t.flags == 0
            && t.access[0] != ACCESS_COMMON
            && t.access[1] != ACCESS_COMMON
            && ((t.access[0] | t.access[1]) & !READ_ONLY) == 0
        {
            dropped += 1;
            false
        } else {
            true
        }
    });
    dropped
}

/// Refines a title call's texture barriers in-place:
/// - Drops same-layout, non-discard, pure read-to-read transitions (unless flagged in `no_elide`).
/// - Narrows `SyncBefore` on transitions leaving `RENDER_TARGET` or `DEPTH_STENCIL_WRITE`
///   from `SYNC_ALL`/`SYNC_ALL_SHADING` to `SYNC_RENDER_TARGET`/`SYNC_DEPTH_STENCIL`.
pub(super) fn refine_textures(textures: &mut Vec<Texture>, no_elide: &[bool]) -> u32 {
    let mut changed = 0u32;
    let mut idx = 0usize;
    textures.retain_mut(|t| {
        let protected = no_elide.get(idx).copied().unwrap_or(false);
        idx += 1;
        if !protected
            && t.layout[0] == t.layout[1]
            && t.layout[0] != LAYOUT_UNDEFINED
            && t.flags == 0
            && t.access.iter().all(|&a| a != ACCESS_COMMON && a & !READ_ONLY == 0)
        {
            changed += 1;
            return false;
        }
        let wide = |own: u32| t.sync[0] != own && t.sync[0] & (SYNC_ALL | SYNC_ALL_SHADING | own) != 0;
        if t.layout[0] == LAYOUT_RENDER_TARGET
            && t.access[0] == ACCESS_RENDER_TARGET
            && wide(SYNC_RENDER_TARGET)
        {
            t.sync[0] = SYNC_RENDER_TARGET;
            changed += 1;
        } else if t.layout[0] == LAYOUT_DEPTH_STENCIL_WRITE
            && t.access[0] == ACCESS_DEPTH_STENCIL_WRITE
            && wide(SYNC_DEPTH_STENCIL)
        {
            t.sync[0] = SYNC_DEPTH_STENCIL;
            changed += 1;
        }
        true
    });
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(sync: [u32; 2], access: [u32; 2], layout: [u32; 2]) -> Texture {
        Texture { sync, access, layout, resource: std::ptr::null_mut(), sub: [0; 6], flags: 0 }
    }

    #[test]
    fn wider_global_subsumes_narrower_while_split_and_no_access_stay_exact() {
        let wide = Global {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut g = vec![narrow];
        push(&mut g, wide);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].sync, wide.sync);
        push(&mut g, narrow);
        assert_eq!(g.len(), 1);
        let split = Global {
            sync: [SYNC_SPLIT, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        push(&mut g, split);
        assert_eq!(g.len(), 2);
        let none = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
        };
        push(&mut g, none);
        assert_eq!(g.len(), 3);
    }

    #[test]
    fn generic_read_only_narrows_pure_compute_uav_writes() {
        let shading = SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_ALL_SHADING
            | SYNC_NON_PIXEL_SHADING;
        let has_compute = SYNC_ALL | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING;
        let compute = 0x2 | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE;

        // Pure compute UAV -> GENERIC_READ: narrows and owes SHADER_RESOURCE.
        let mut t = tex(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
        );
        assert_eq!(narrow_generic_read(&mut t, shading, has_compute, compute), Some(ACCESS_SHADER_RESOURCE));
        assert_eq!(t.sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY);

        // RENDER_TARGET -> GENERIC_READ must NOT narrow (LarpCeption a521335).
        let mut rt = tex(
            [SYNC_RENDER_TARGET, SYNC_ALL_SHADING | SYNC_COPY],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
        );
        assert_eq!(narrow_generic_read(&mut rt, shading, has_compute, compute), None);
        assert_eq!(rt.sync[1], SYNC_ALL_SHADING | SYNC_COPY);
    }

    #[test]
    fn refine_textures_drops_read_to_read_and_narrows_rt_dsv_sync_before() {
        let mut list = vec![
            tex([SYNC_ALL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ; 2]),
            tex(
                [SYNC_ALL_SHADING; 2],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
            ),
            tex(
                [SYNC_ALL, SYNC_ALL_SHADING],
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
                [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ],
            ),
            // Write in same layout stays untouched.
            tex([SYNC_ALL_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], [LAYOUT_UNORDERED_ACCESS; 2]),
        ];
        assert_eq!(refine_textures(&mut list, &[]), 3);
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].sync[0], SYNC_RENDER_TARGET);
        assert_eq!(list[1].sync[0], SYNC_DEPTH_STENCIL);
        assert_eq!(list[2].sync, [SYNC_ALL_SHADING; 2]);

        // `drop_readonly_noops` drops only unprotected read-to-read no-ops without rewriting RT/DSV.
        let mut ro_list = vec![
            tex([SYNC_ALL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ; 2]),
            tex([SYNC_ALL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ; 2]),
            tex(
                [SYNC_ALL_SHADING; 2],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
            ),
        ];
        assert_eq!(drop_readonly_noops(&mut ro_list, &[false, true, false]), 1);
        assert_eq!(ro_list.len(), 2);
        assert_eq!(ro_list[0].layout, [LAYOUT_GENERIC_READ; 2]);
        assert_eq!(ro_list[1].sync[0], SYNC_ALL_SHADING);
    }
}
