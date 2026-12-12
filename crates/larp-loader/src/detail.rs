//! Tree 3D far-LOD distance lockstep (ported from `victory-xmem`, GPL-3.0-or-later):
//! keeps 3D tree far-LOD (`GetDrawableLodDistances` `+0x5579ce0`, `GetEntityLodDistances`
//! `+0x4e65350`, `CEntityBatch` grid overlap `+0xde1e1f`, and `0x0f0f` cold-start batch ctor
//! masks) synchronized with the octahedral impostor near-cull (`+0x68bd138` / `+0x7676738`)
//! whenever `treeQuality` is High (`1.5x`) or Ultra (`2.0x`), eliminating disappearing-tree
//! gaps between 3D geometry and distant impostors.
//!
//! On by default for verified build 1.0.2.1 (`b99f876b74d4a77f`); set `LARP_TREE_LOD_SYNC=0`
//! (or `off`) to disable. When `scale <= 1.0`, the impostor floor short-circuits cleanly.

const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// RAGE 9 tree distance globals & `.rdata` constants (build 1.0.2.1 RVAs).
const TREE_DIST_SCALE_GLOBAL: usize = 0x68bd138;
const TREE_RUNTIME_DIST_SCALE_GLOBAL: usize = 0x7676738;
const TREE_LOD_SCALE_0_GLOBAL: usize = 0xa15e100;
const TREE_SIZE_SCALE_GLOBAL: usize = 0x68bd190;
const RDATA_ONE_F32: usize = 0x5fc6ed8;
const RDATA_TWENTY_F32: usize = 0x6159ce0;

struct Site {
    at: usize,
    what: &'static str,
    bytes: &'static [u8],
}

/// `+0x5579ce0`: `GetDrawableLodDistances(this, out_lodDists, out_fadeWidths)` 7-byte prologue.
const TREE_DRAWABLE_LOD_ENTRY: Site = Site {
    at: 0x5579ce0,
    what: "tree 3D last-LOD distance sync",
    bytes: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20],
};

/// `+0x4e65350`: `GetEntityLodDistances(this, out_vec4)` 6-byte prologue.
const TREE_ENTITY_LOD_ENTRY: Site = Site {
    at: 0x4e65350,
    what: "tree 3D entity-LOD distance sync",
    bytes: &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
};

/// `+0xde1e1f`: `CEntityBatch` occupancy-grid LOD mask overwrite (`vmovss [rsp+rax*4+0x60], xmm0`).
const TREE_GRID_LOD_OVERWRITE: Site = Site {
    at: 0xde1e1f,
    what: "tree occupancy-grid last-LOD overlap",
    bytes: &[0xc5, 0xfa, 0x11, 0x44, 0x84, 0x60],
};

/// Cold-start `0x0f0f` masks for `type 0x06` and `type 0x1b` `CEntityBatch` ctors.
const TREE_BATCH_06_CTOR_MASK1: Site = Site {
    at: 0x4f43844,
    what: "tree batch type 0x06 ctor mask[0]",
    bytes: &[0xc6, 0x86, 0xd1, 0x02, 0x00, 0x00, 0x00],
};
const TREE_BATCH_06_CTOR_MASK2: Site = Site {
    at: 0x4f43870,
    what: "tree batch type 0x06 ctor mask[1]",
    bytes: &[0xc6, 0x86, 0xd2, 0x02, 0x00, 0x00, 0x00],
};
const TREE_BATCH_1B_CTOR_MASK1: Site = Site {
    at: 0x118edc2,
    what: "tree batch type 0x1b ctor mask[0]",
    bytes: &[0xc6, 0x86, 0xd1, 0x02, 0x00, 0x00, 0x00],
};
const TREE_BATCH_1B_CTOR_MASK2: Site = Site {
    at: 0x118edfc,
    what: "tree batch type 0x1b ctor mask[1]",
    bytes: &[0xc6, 0x86, 0xd2, 0x02, 0x00, 0x00, 0x00],
};

#[derive(Clone, Copy)]
struct TreeLodAddrs {
    scale: usize,
    runtime_scale: usize,
    lod_scale0: usize,
    size_scale: usize,
    one: usize,
    twenty: usize,
}

fn patch_rel32(code: &mut [u8], disp_pos: usize, target: usize) {
    let disp = i32::try_from((target as isize) - ((disp_pos + 4) as isize))
        .expect("branch target fits in rel32");
    code[disp_pos..disp_pos + 4].copy_from_slice(&disp.to_le_bytes());
}

fn emit_tree_guard_and_orig(prologue: &[u8], resume_addr: usize) -> (Vec<u8>, usize) {
    let mut c = Vec::with_capacity(200);
    // test rcx, rcx ; jz .orig
    c.extend([0x48, 0x85, 0xc9]);
    let jz_null = c.len();
    c.extend([0x74, 0x00]);
    // movzx eax, byte ptr [rcx + 0x138]
    c.extend([0x0f, 0xb6, 0x81, 0x38, 0x01, 0x00, 0x00]);
    // cmp al, 0x06 ; je .check_arch
    c.extend([0x3c, 0x06]);
    let je_type = c.len();
    c.extend([0x74, 0x00]);
    // cmp al, 0x1b ; jne .orig
    c.extend([0x3c, 0x1b]);
    let jne_type = c.len();
    c.extend([0x75, 0x00]);
    let check_arch = c.len();
    c[je_type + 1] = (check_arch - (je_type + 2)) as u8;
    // mov rax, qword ptr [rcx + 0x320] ; test rax, rax ; jz .orig
    c.extend([0x48, 0x8b, 0x81, 0x20, 0x03, 0x00, 0x00]);
    c.extend([0x48, 0x85, 0xc0]);
    let jz_arch = c.len();
    c.extend([0x74, 0x00]);
    // cmp byte ptr [rax + 0x24], 0 ; jne .tree_path
    c.extend([0x80, 0x78, 0x24, 0x00]);
    let jne_tree = c.len();
    c.extend([0x75, 0x00]);
    // .orig: displaced prologue + jmp qword ptr [rip + 0] ; dq resume_addr
    let orig = c.len();
    for j in [jz_null, jne_type, jz_arch] {
        let disp = i8::try_from((orig as isize) - ((j + 2) as isize))
            .expect("tree guard branch fits in rel8");
        c[j + 1] = disp as u8;
    }
    c.extend(prologue);
    c.extend([0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    c.extend((resume_addr as u64).to_le_bytes());
    let tree_path = c.len();
    let tree_disp = i8::try_from((tree_path as isize) - ((jne_tree + 2) as isize))
        .expect("tree path branch fits in rel8");
    c[jne_tree + 1] = tree_disp as u8;
    (c, orig)
}

fn emit_impostor_floor(c: &mut Vec<u8>, a: TreeLodAddrs) {
    // movabs r9, one ; vucomiss xmm1, dword ptr [r9] ; jbe rel32 .store
    c.extend([0x49, 0xb9]);
    c.extend((a.one as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x78, 0x2e, 0x09]);
    c.extend([0x0f, 0x86]);
    let jbe_store = c.len();
    c.extend([0, 0, 0, 0]);
    // mov r9, qword ptr [rcx + 0x320] ; vmovss xmm2, dword ptr [r9 + 0x58]
    c.extend([0x4c, 0x8b, 0x89, 0x20, 0x03, 0x00, 0x00]);
    c.extend([0xc4, 0xc1, 0x7a, 0x10, 0x51, 0x58]);
    // movabs r9, runtime_scale ; vmulss xmm2, xmm2, dword ptr [r9]
    c.extend([0x49, 0xb9]);
    c.extend((a.runtime_scale as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x6a, 0x59, 0x11]);
    // movabs r9, lod_scale0 ; vmovss xmm3, [r9] ; vmaxss xmm3, xmm3, [r9+0x80] ; vmulss xmm2, xmm2, xmm3
    c.extend([0x49, 0xb9]);
    c.extend((a.lod_scale0 as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x7a, 0x10, 0x19]);
    c.extend([0xc4, 0xc1, 0x62, 0x5f, 0x99, 0x80, 0x00, 0x00, 0x00]);
    c.extend([0xc5, 0xea, 0x59, 0xd3]);
    // vmovss xmm3, [rcx+0x328] ; movabs r9, size_scale ; vmulss xmm3, xmm3, [r9]
    c.extend([0xc5, 0xfa, 0x10, 0x99, 0x28, 0x03, 0x00, 0x00]);
    c.extend([0x49, 0xb9]);
    c.extend((a.size_scale as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x62, 0x59, 0x19]);
    // movabs r9, one ; vmaxss xmm3, xmm3, [r9] ; vmulss xmm2, xmm2, xmm3
    c.extend([0x49, 0xb9]);
    c.extend((a.one as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x62, 0x5f, 0x19]);
    c.extend([0xc5, 0xea, 0x59, 0xd3]);
    // vaddss xmm2, xmm2, [rcx+0x334] ; movabs r9, twenty ; vaddss xmm2, xmm2, [r9] ; vmaxss xmm0, xmm0, xmm2
    c.extend([0xc5, 0xea, 0x58, 0x91, 0x34, 0x03, 0x00, 0x00]);
    c.extend([0x49, 0xb9]);
    c.extend((a.twenty as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x6a, 0x58, 0x11]);
    c.extend([0xc5, 0xfa, 0x5f, 0xc2]);
    let store = c.len();
    patch_rel32(c, jbe_store, store);
}

fn tree_drawable_lod_thunk(addrs: TreeLodAddrs, resume_addr: usize) -> Vec<u8> {
    let (mut c, orig) = emit_tree_guard_and_orig(TREE_DRAWABLE_LOD_ENTRY.bytes, resume_addr);
    c.extend([0x48, 0x83, 0xec, 0x38]);
    c.extend([0x48, 0x89, 0x4c, 0x24, 0x20]);
    c.extend([0x48, 0x89, 0x54, 0x24, 0x28]);
    let call_disp = ((orig as isize) - ((c.len() + 5) as isize)) as i32;
    c.push(0xe8);
    c.extend(call_disp.to_le_bytes());
    c.extend([0x83, 0xf8, 0x03, 0x0f, 0x87]);
    let ja_done = c.len();
    c.extend([0, 0, 0, 0]);
    c.extend([0x48, 0x8b, 0x4c, 0x24, 0x20]);
    c.extend([0x48, 0x8b, 0x54, 0x24, 0x28]);
    c.extend([0xc5, 0xfa, 0x10, 0x04, 0x82]);
    c.extend([0xc5, 0xe8, 0x57, 0xd2]);
    c.extend([0xc5, 0xf8, 0x2e, 0xc2]);
    c.extend([0x0f, 0x86]);
    let jbe_zero = c.len();
    c.extend([0, 0, 0, 0]);
    c.extend([0x49, 0xb8]);
    c.extend((addrs.scale as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x7a, 0x10, 0x08]);
    c.extend([0xc5, 0xfa, 0x59, 0xc1]);
    emit_impostor_floor(&mut c, addrs);
    c.extend([0xc5, 0xfa, 0x11, 0x04, 0x82]);
    let done = c.len();
    patch_rel32(&mut c, ja_done, done);
    patch_rel32(&mut c, jbe_zero, done);
    c.extend([0x48, 0x83, 0xc4, 0x38, 0xc3]);
    c
}

fn tree_entity_lod_thunk(addrs: TreeLodAddrs, resume_addr: usize) -> Vec<u8> {
    let (mut c, orig) = emit_tree_guard_and_orig(TREE_ENTITY_LOD_ENTRY.bytes, resume_addr);
    c.extend([0x48, 0x83, 0xec, 0x38]);
    c.extend([0x48, 0x89, 0x4c, 0x24, 0x20]);
    let call_disp = ((orig as isize) - ((c.len() + 5) as isize)) as i32;
    c.push(0xe8);
    c.extend(call_disp.to_le_bytes());
    c.extend([0x48, 0x8b, 0x4c, 0x24, 0x20]);
    c.extend([0xc5, 0xfa, 0x10, 0x00]);
    c.extend([0xc5, 0xe8, 0x57, 0xd2]);
    c.extend([0xc5, 0xf8, 0x2e, 0xc2]);
    c.extend([0x0f, 0x86]);
    let jbe_zero = c.len();
    c.extend([0, 0, 0, 0]);
    c.extend([0x49, 0xb8]);
    c.extend((addrs.scale as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x7a, 0x10, 0x08]);
    c.extend([0xc5, 0xfa, 0x59, 0xc1]);
    emit_impostor_floor(&mut c, addrs);
    c.extend([0xc5, 0xfa, 0x11, 0x00]);
    c.extend([0x49, 0xb9]);
    c.extend((addrs.twenty as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x7a, 0x58, 0x01]);
    c.extend([0xc5, 0xfa, 0x11, 0x40, 0x04]);
    let done = c.len();
    patch_rel32(&mut c, jbe_zero, done);
    c.extend([0xc5, 0xf8, 0x10, 0x00]);
    c.extend([0x48, 0x83, 0xc4, 0x38, 0xc3]);
    c
}

fn tree_grid_lod_thunk(resume_addr: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(38);
    c.extend([0xc5, 0xfa, 0x58, 0x05]);
    c.extend(26i32.to_le_bytes());
    c.extend([0xc5, 0xfa, 0x5f, 0x44, 0x84, 0x60]);
    c.extend(TREE_GRID_LOD_OVERWRITE.bytes);
    c.extend([0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    c.extend((resume_addr as u64).to_le_bytes());
    c.extend(20.0f32.to_le_bytes());
    c
}

fn site_matches(base: usize, size: usize, site: &Site) -> bool {
    if site.at.checked_add(site.bytes.len()).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: bounds checked against mapped image size.
    unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) == site.bytes }
}

#[cfg(windows)]
unsafe fn install_entry_thunk(base: usize, site: &Site, thunk: &[u8]) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let entry = base + site.at;
    let page = crate::tls::near(entry, 0).map_err(|e| format!("no executable page near {}: {e}", site.what))?;
    let disp = i32::try_from(page as isize - (entry as isize + 5))
        .map_err(|_| format!("thunk page out of rel32 reach for {}", site.what))?;
    // SAFETY: fresh 4096-byte writable allocation from `tls::near`.
    unsafe {
        std::ptr::copy_nonoverlapping(thunk.as_ptr(), page, thunk.len());
        let mut old = 0;
        if VirtualProtect(page as *const _, 4096, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err(format!("VirtualProtect failed for {}", site.what));
        }
        FlushInstructionCache(GetCurrentProcess(), page as *const _, thunk.len());
    }
    let mut jump = vec![0xe9];
    jump.extend(disp.to_le_bytes());
    jump.resize(site.bytes.len(), 0x90);
    // SAFETY: caller guarantees mapped image before title execution; `patch` checks expected bytes.
    unsafe { crate::patch(entry, site.bytes, &jump) }.map_err(|e| format!("{}: {e}", site.what))
}

/// Installs the 7-site tree 3D far-LOD lockstep thunks & `0x0f0f` cold-start batch masks
/// on verified build 1.0.2.1 unless `LARP_TREE_LOD_SYNC=0|off|false`.
///
/// # Safety
/// `base..base+size` must be the mapped title image and no title thread may be running yet.
#[cfg(windows)]
pub unsafe fn install_tree_lod_sync(blake3_hex: &str, base: usize, size: usize) {
    if matches!(
        std::env::var("LARP_TREE_LOD_SYNC").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    ) {
        tracing::info!("tree LOD sync: disabled via LARP_TREE_LOD_SYNC=0");
        return;
    }
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        tracing::debug!("tree LOD sync: not build 1.0.2.1; skipped");
        return;
    }
    let ctor_sites = [
        &TREE_BATCH_06_CTOR_MASK1,
        &TREE_BATCH_06_CTOR_MASK2,
        &TREE_BATCH_1B_CTOR_MASK1,
        &TREE_BATCH_1B_CTOR_MASK2,
    ];
    for site in [&TREE_DRAWABLE_LOD_ENTRY, &TREE_ENTITY_LOD_ENTRY, &TREE_GRID_LOD_OVERWRITE]
        .into_iter()
        .chain(ctor_sites)
    {
        if !site_matches(base, size, site) {
            tracing::warn!(site = site.what, rva = format_args!("{:#x}", site.at), "tree LOD sync: bytes differ; skipped");
            return;
        }
    }
    for (rva, expected) in [
        (TREE_SIZE_SCALE_GLOBAL, 1.0f32),
        (RDATA_ONE_F32, 1.0f32),
        (RDATA_TWENTY_F32, 20.0f32),
    ] {
        if rva.checked_add(4).is_none_or(|end| end > size) {
            tracing::warn!("tree LOD sync: constant outside image; skipped");
            return;
        }
        // SAFETY: checked inside mapped image.
        let bits = unsafe { ((base + rva) as *const u32).read_unaligned() };
        if bits != expected.to_bits() {
            tracing::warn!(rva = format_args!("{rva:#x}"), "tree LOD sync: .rdata constant differs; skipped");
            return;
        }
    }
    if TREE_LOD_SCALE_0_GLOBAL.checked_add(0x84).is_none_or(|end| end > size) {
        return;
    }
    let addrs = TreeLodAddrs {
        scale: base + TREE_DIST_SCALE_GLOBAL,
        runtime_scale: base + TREE_RUNTIME_DIST_SCALE_GLOBAL,
        lod_scale0: base + TREE_LOD_SCALE_0_GLOBAL,
        size_scale: base + TREE_SIZE_SCALE_GLOBAL,
        one: base + RDATA_ONE_F32,
        twenty: base + RDATA_TWENTY_F32,
    };
    let drawable_thunk = tree_drawable_lod_thunk(
        addrs,
        base + TREE_DRAWABLE_LOD_ENTRY.at + TREE_DRAWABLE_LOD_ENTRY.bytes.len(),
    );
    let entity_thunk = tree_entity_lod_thunk(
        addrs,
        base + TREE_ENTITY_LOD_ENTRY.at + TREE_ENTITY_LOD_ENTRY.bytes.len(),
    );
    let grid_thunk = tree_grid_lod_thunk(
        base + TREE_GRID_LOD_OVERWRITE.at + TREE_GRID_LOD_OVERWRITE.bytes.len(),
    );
    for (site, thunk) in [
        (&TREE_DRAWABLE_LOD_ENTRY, drawable_thunk.as_slice()),
        (&TREE_ENTITY_LOD_ENTRY, entity_thunk.as_slice()),
        (&TREE_GRID_LOD_OVERWRITE, grid_thunk.as_slice()),
    ] {
        if let Err(e) = unsafe { install_entry_thunk(base, site, thunk) } {
            tracing::warn!("tree LOD sync: {e}");
            return;
        }
    }
    for site in ctor_sites {
        let mut init_all = site.bytes.to_vec();
        *init_all.last_mut().expect("ctor mask imm8") = 0x0f;
        if let Err(e) = unsafe { crate::patch(base + site.at, site.bytes, &init_all) } {
            tracing::warn!("tree LOD sync: {}: {e}", site.what);
            return;
        }
    }
    tracing::info!(
        "tree LOD sync: 7-site 3D far-LOD lockstep + 0x0f0f cold-start batch masks installed (LARP_TREE_LOD_SYNC=0 disables)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_lod_sync_thunks_encode_expected_targets() {
        let addrs = TreeLodAddrs {
            scale: 0x1_468b_d138usize,
            runtime_scale: 0x1_4767_6738usize,
            lod_scale0: 0x1_4a15_e100usize,
            size_scale: 0x1_468b_d190usize,
            one: 0x1_45fc_6ed8usize,
            twenty: 0x1_4615_9ce0usize,
        };
        let d_thunk = tree_drawable_lod_thunk(addrs, 0x1_4557_9ce7);
        assert_eq!(d_thunk.len(), 291);
        assert_eq!(&d_thunk[0x26..0x2d], TREE_DRAWABLE_LOD_ENTRY.bytes);
        let e_thunk = tree_entity_lod_thunk(addrs, 0x1_44e6_5356);
        assert_eq!(e_thunk.len(), 293);
        assert_eq!(&e_thunk[0x26..0x2c], TREE_ENTITY_LOD_ENTRY.bytes);
        let g_thunk = tree_grid_lod_thunk(0x1_40de_1e25);
        assert_eq!(g_thunk.len(), 38);
        assert_eq!(f32::from_le_bytes(g_thunk[34..38].try_into().unwrap()), 20.0f32);
    }

    #[cfg(windows)]
    #[test]
    fn tree_grid_lod_thunk_preserves_overlap_without_clobbering_live_regs() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let anchor = 0u32;
        let page = crate::tls::near(&anchor as *const _ as usize, 0).unwrap();
        let base_addr = page as usize;
        let harness_off = 0x000usize;
        let thunk_off = 0x100usize;
        let mut harness = Vec::new();
        harness.extend([0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00]);
        harness.extend([0x44, 0x89, 0xc8]);
        harness.extend([0x44, 0x89, 0x44, 0x84, 0x60]);
        let jmp_pos = harness.len();
        harness.push(0xe9);
        harness.extend(((thunk_off as isize - (jmp_pos + 5) as isize) as i32).to_le_bytes());
        let resume_addr = base_addr + harness_off + harness.len();
        harness.extend([0xc4, 0xa1, 0x7a, 0x10, 0x44, 0x8c, 0x60]);
        harness.extend([0xc5, 0xfa, 0x58, 0xc1]);
        harness.extend([0x48, 0x81, 0xc4, 0x88, 0x00, 0x00, 0x00]);
        harness.push(0xc3);

        let thunk = tree_grid_lod_thunk(resume_addr);
        unsafe {
            std::ptr::copy_nonoverlapping(harness.as_ptr(), page.add(harness_off), harness.len());
            std::ptr::copy_nonoverlapping(thunk.as_ptr(), page.add(thunk_off), thunk.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page as *const _, 4096, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x200);
        }
        let run: extern "C" fn(f32, f32, u32, u32) -> f32 =
            unsafe { std::mem::transmute(base_addr + harness_off) };
        assert_eq!(run(75.0, 0.25, 110.0f32.to_bits(), 2), 110.25);
        assert_eq!(run(75.0, 0.25, 48.0f32.to_bits(), 2), 95.25);
    }

    #[cfg(windows)]
    #[test]
    fn tree_lod_sync_thunks_scale_only_far_lod_for_impostor_trees() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let scale = AtomicU32::new(2.0f32.to_bits());
        let runtime_scale = AtomicU32::new(2.0f32.to_bits());
        let mut lod_scale_buf = Box::new([0u8; 0x84]);
        let size_scale = 1.0f32;
        let one = 1.0f32;
        let twenty = 20.0f32;
        unsafe {
            std::ptr::write_volatile(lod_scale_buf.as_mut_ptr() as *mut f32, 1.0);
            std::ptr::write_volatile(lod_scale_buf.as_mut_ptr().add(0x80) as *mut f32, 1.0);
        }
        let mut mock_drawable = TREE_DRAWABLE_LOD_ENTRY.bytes.to_vec();
        mock_drawable.extend([
            0xc5, 0xf8, 0x29, 0x34, 0x24,
            0xc7, 0x02, 0x00, 0x00, 0x40, 0x41,
            0xc7, 0x42, 0x04, 0x00, 0x00, 0x00, 0x42,
            0xc7, 0x42, 0x08, 0x00, 0x00, 0x40, 0x42,
            0xc7, 0x42, 0x0c, 0x00, 0x00, 0x00, 0x00,
            0xb8, 0x02, 0x00, 0x00, 0x00,
            0x48, 0x83, 0xc4, 0x20,
            0x5b, 0x5f, 0x5e, 0xc3,
        ]);
        let mut mock_entity = TREE_ENTITY_LOD_ENTRY.bytes.to_vec();
        mock_entity.extend([
            0x48, 0x83, 0xec, 0x50,
            0xc5, 0xf8, 0x29, 0x74, 0x24, 0x20,
            0xc7, 0x02, 0x00, 0x00, 0x40, 0x42,
            0xc7, 0x42, 0x04, 0x00, 0x00, 0x88, 0x42,
            0xc7, 0x42, 0x08, 0x00, 0x00, 0x80, 0x3f,
            0xc7, 0x42, 0x0c, 0x00, 0x00, 0x80, 0x3f,
            0x48, 0x89, 0xd0,
            0x48, 0x83, 0xc4, 0x50,
            0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5e, 0xc3,
        ]);
        let addrs = TreeLodAddrs {
            scale: &scale as *const AtomicU32 as usize,
            runtime_scale: &runtime_scale as *const AtomicU32 as usize,
            lod_scale0: lod_scale_buf.as_ptr() as usize,
            size_scale: &size_scale as *const f32 as usize,
            one: &one as *const f32 as usize,
            twenty: &twenty as *const f32 as usize,
        };
        let page = crate::tls::near(addrs.scale, 0).unwrap();
        let base_addr = page as usize;
        let (d_mock_off, e_mock_off, d_thunk_off, e_thunk_off) = (0x000, 0x100, 0x200, 0x400);
        let d_thunk = tree_drawable_lod_thunk(addrs, base_addr + d_mock_off + TREE_DRAWABLE_LOD_ENTRY.bytes.len());
        let e_thunk = tree_entity_lod_thunk(addrs, base_addr + e_mock_off + TREE_ENTITY_LOD_ENTRY.bytes.len());
        unsafe {
            std::ptr::copy_nonoverlapping(mock_drawable.as_ptr(), page.add(d_mock_off), mock_drawable.len());
            std::ptr::copy_nonoverlapping(mock_entity.as_ptr(), page.add(e_mock_off), mock_entity.len());
            std::ptr::copy_nonoverlapping(d_thunk.as_ptr(), page.add(d_thunk_off), d_thunk.len());
            std::ptr::copy_nonoverlapping(e_thunk.as_ptr(), page.add(e_thunk_off), e_thunk.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page as *const _, 4096, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x600);
        }
        let hooked_drawable: extern "C" fn(*const u8, *mut [f32; 4], *mut [f32; 4]) -> u32 =
            unsafe { std::mem::transmute(base_addr + d_thunk_off) };
        let hooked_entity: extern "C" fn(*const u8, *mut [f32; 4]) -> *mut [f32; 4] =
            unsafe { std::mem::transmute(base_addr + e_thunk_off) };
        let mut model = Box::new([0u8; 0x340]);
        let mut arch = Box::new([0u8; 0x60]);
        let (mut lods, mut fades, mut ent) = ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
        unsafe {
            std::ptr::write_volatile(&mut arch[0x24], 1);
            std::ptr::write_volatile(arch.as_mut_ptr().add(0x58) as *mut f32, 35.0);
            std::ptr::write_volatile(&mut model[0x138], 0x06);
            std::ptr::write_volatile(model.as_mut_ptr().add(0x320) as *mut u64, arch.as_ptr() as usize as u64);
            std::ptr::write_volatile(model.as_mut_ptr().add(0x328) as *mut f32, 1.0);
            std::ptr::write_volatile(model.as_mut_ptr().add(0x334) as *mut f32, 10.0);
        }
        assert_eq!(hooked_drawable(model.as_ptr(), &mut lods, &mut fades), 2);
        assert_eq!(lods, [12.0, 32.0, 100.0, 0.0]);
        assert_eq!(hooked_entity(model.as_ptr(), &mut ent), &mut ent as *mut _);
        assert_eq!(ent, [100.0, 120.0, 1.0, 1.0]);
        scale.store(0.5f32.to_bits(), Ordering::Relaxed);
        assert_eq!(hooked_drawable(model.as_ptr(), &mut lods, &mut fades), 2);
        assert_eq!(lods, [12.0, 32.0, 24.0, 0.0]);
        assert_eq!(ent, [100.0, 120.0, 1.0, 1.0]);
    }
}
