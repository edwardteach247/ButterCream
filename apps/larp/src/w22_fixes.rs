//! Wave 8.1-B `B2a` retail `1.0.2.1` runtime guards and visual fixes.
//!
//! Every retail `1.0.2.1` RVA and expected byte array lives exclusively in
//! `larp_loader::larp_titledb::w22_b2` (keeps `architecture_lint` at `0/0/0`).
//!
//! Reconciled against existing ButterCream hooks (zero double-patching):
//! - `hair_shadows` (`02-larpcity #1391`): already live default-ON in `apps/larp/src/hair.rs`.
//! - `entity_lookup`: already guarded by `LARP_VIEW_PROBE_BOUND=1` (`tintfix.rs` fallback).
//! - `reflection_size` (`#1366`): wired in `apps/larp/src/hooks.rs`.
//! - `first_range` (`#1402`) + `imposter_quality` (`W22D-5`): wired in `apps/larp/src/mips.rs`.
//! - `ultrawide` `CutsceneFrame` (`Q-0.8`): wired in `apps/larp/src/letterbox.rs`.
//! - `rainfix` `Drops` (`Q-0.6`): wired in `apps/larp/src/weather.rs` (explicit opt-in only).

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use larp_loader::larp_titledb::w22_b2 as db;
use larp_loader::larp_titledb::{BuildId, SymbolId, TitleDb, ns3_81};

// ---------------------------------------------------------------------------
// Near-page stub emitter (RW -> copy -> RX -> FlushInstructionCache)
// ---------------------------------------------------------------------------

fn abs_jmp(target: usize) -> [u8; 14] {
    let mut out = [0u8; 14];
    out[..6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    out[6..14].copy_from_slice(&(target as u64).to_le_bytes());
    out
}

fn patch_rel8(code: &mut [u8], pos: usize, target: usize) {
    let rel = isize::try_from(target).expect("target") - isize::try_from(pos + 1).expect("pos");
    code[pos] = i8::try_from(rel).expect("rel8 in range") as u8;
}

fn patch_rel32(code: &mut [u8], pos: usize, target: usize) {
    let rel = isize::try_from(target).expect("target") - isize::try_from(pos + 4).expect("pos");
    code[pos..pos + 4].copy_from_slice(&i32::try_from(rel).expect("rel32 in range").to_le_bytes());
}

#[cfg(windows)]
fn alloc_near_rx(near: usize, reach_end: usize, bytes: &[u8]) -> Result<usize, &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let size = bytes.len().next_multiple_of(4096).max(4096);
    let step = 0x10_000usize;
    let lo = near.max(reach_end).saturating_sub(0x7000_0000).max(0x10000);
    let hi = near.min(reach_end).saturating_add(0x7000_0000);
    let mut ptr = std::ptr::null_mut();
    let mut probe = (near & !(step - 1)).saturating_sub(step);
    while probe >= lo {
        // SAFETY: reserves a fresh page near `near`; OS rejects occupied addresses.
        let p = unsafe { VirtualAlloc(probe as *const _, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if !p.is_null() {
            let addr = p as usize;
            let ok_start = i32::try_from(addr as i64 - (near + 5) as i64).is_ok();
            let ok_end = i32::try_from(reach_end as i64 - (addr + bytes.len()) as i64).is_ok();
            if ok_start && ok_end {
                ptr = p;
                break;
            }
            // SAFETY: out of rel32 reach; release immediately.
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
        }
        if probe < step {
            break;
        }
        probe -= step;
    }
    if ptr.is_null() {
        let mut probe_hi = (near & !(step - 1)).saturating_add(step);
        while probe_hi <= hi {
            // SAFETY: same as above.
            let p = unsafe {
                VirtualAlloc(probe_hi as *const _, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            };
            if !p.is_null() {
                let addr = p as usize;
                let ok_start = i32::try_from(addr as i64 - (near + 5) as i64).is_ok();
                let ok_end = i32::try_from(reach_end as i64 - (addr + bytes.len()) as i64).is_ok();
                if ok_start && ok_end {
                    ptr = p;
                    break;
                }
                // SAFETY: out of rel32 reach; release immediately.
                unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            }
            probe_hi = probe_hi.saturating_add(step);
        }
    }
    if ptr.is_null() {
        return Err("no free executable page within rel32 reach");
    }
    let mut old = 0u32;
    // SAFETY: freshly allocated RW page owned here; flipped to RX before publishing jump.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
        if VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &mut old) == 0 {
            VirtualFree(ptr, 0, MEM_RELEASE);
            return Err("VirtualProtect(RX) failed");
        }
        FlushInstructionCache(GetCurrentProcess(), ptr, bytes.len());
    }
    Ok(ptr as usize)
}

#[cfg(windows)]
unsafe fn jump_stub(at: usize, displaced: &[u8], stub: &[u8]) -> Result<(), String> {
    if displaced.len() < 5 {
        return Err("displaced span < 5 bytes".into());
    }
    let stub_addr = alloc_near_rx(at, at, stub).map_err(str::to_owned)?;
    let rel = i32::try_from(stub_addr as i64 - (at + 5) as i64)
        .map_err(|_| "stub out of rel32 reach".to_owned())?;
    let mut jmp = vec![0x90u8; displaced.len()];
    jmp[0] = 0xE9;
    jmp[1..5].copy_from_slice(&rel.to_le_bytes());
    // SAFETY: caller guarantees mapped idle code matching `displaced`.
    unsafe { larp_loader::patch(at, displaced, &jmp) }.map_err(|e| e.to_string())
}

#[cfg(windows)]
unsafe fn restore_bytes(at: usize, orig: &[u8]) {
    let mut cur = vec![0u8; orig.len()];
    // SAFETY: mapped idle code previously patched from `orig`.
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, cur.as_mut_ptr(), orig.len()) };
    if cur != orig {
        // SAFETY: restoring idle code to its verified original bytes.
        let _ = unsafe { larp_loader::patch(at, &cur, orig) };
    }
}

#[cfg(windows)]
unsafe fn patch_group(name: &str, sites: &[(usize, &[u8])]) -> Result<(), String> {
    let mut saved: Vec<(usize, Vec<u8>)> = Vec::with_capacity(sites.len());
    for &(at, new_bytes) in sites {
        let mut old = vec![0u8; new_bytes.len()];
        // SAFETY: caller verified mapped idle code range.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, old.as_mut_ptr(), new_bytes.len()) };
        // SAFETY: caller verified patch safety.
        if let Err(e) = unsafe { larp_loader::patch(at, &old, new_bytes) } {
            for (prev_at, prev_old) in saved.into_iter().rev() {
                // SAFETY: rollback previously applied sites on failure.
                unsafe { restore_bytes(prev_at, &prev_old) };
            }
            return Err(format!("{name} patch failed at {at:#x}: {e}"));
        }
        saved.push((at, old));
    }
    Ok(())
}

fn switch_on(name: &str) -> bool {
    !std::env::var_os(name).is_some_and(|v| v == "0")
}

fn holds(base: usize, size: usize, rva: usize, expected: &[u8]) -> bool {
    rva.checked_add(expected.len()).is_some_and(|end| end <= size)
        // SAFETY: bounds verified above inside mapped image.
        && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) } == expected
}

fn anchors_match(base: usize, size: usize, anchors: &[(usize, &[u8])]) -> bool {
    anchors.iter().all(|&(rva, expected)| holds(base, size, rva, expected))
}

// ---------------------------------------------------------------------------
// 1. `first_move` (`02-larpcity #1387`, `W22A-20(b)`)
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const FIRST_MOVE_STUB: [u8; 46] = [
    0x9C,
    0x3D, 0x00, 0x00, 0x00, 0xB0,
    0x73, 0x12,
    0x83, 0x7E, 0x30, 0x00,
    0x75, 0x18,
    0x83, 0x7E, 0x34, 0x00,
    0x75, 0x12,
    0x83, 0x7E, 0x38, 0x00,
    0x75, 0x0C,
    0xC7, 0x87, 0xF4, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x9D,
    0xC3,
    0x89, 0x87, 0xF4, 0x00, 0x00, 0x00,
    0x9D,
    0xC3,
];

fn install_first_move(base: usize, size: usize) {
    if !switch_on("LARP_FIRST_MOVE") {
        return;
    }
    if !holds(base, size, db::FIRST_MOVE_STORE_RVA, &db::FIRST_MOVE_STORE_CODE) {
        return;
    }
    // SAFETY: exact retail store verified inside mapped image before title threads start.
    match unsafe {
        larp_loader::call_stub(
            base + db::FIRST_MOVE_STORE_RVA,
            &db::FIRST_MOVE_STORE_CODE,
            &FIRST_MOVE_STUB,
        )
    } {
        Ok(()) => tracing::info!("w22: first_move (#1387) installed"),
        Err(e) => tracing::warn!("w22: first_move skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 2. `photo_flash` (`L1-pengvin photo_flash.rs`, `W22A-19(e)`)
// ---------------------------------------------------------------------------

static PHOTO_HELD_FRAMES: AtomicU32 = AtomicU32::new(0);

#[cfg(windows)]
fn install_photo_flash(base: usize, size: usize) {
    if !switch_on("LARP_PHOTO_FLASH") {
        return;
    }
    if !holds(base, size, db::PHOTO_FLASH_LOAD_RVA, &db::PHOTO_FLASH_LOAD_BYTES)
        || !holds(base, size, db::PHOTO_COPY_CALL_RVA, &db::PHOTO_COPY_CALL_BYTES)
        || db::PHOTO_COPY_TARGET_RVA >= size
    {
        return;
    }
    const FLASH_ALPHA: i32 = 0x10FEC;
    const FADED: f32 = 0.004;
    const MOST_FRAMES: u32 = 45;

    let mut stub = Vec::with_capacity(64);
    stub.extend([0x8B, 0x87]);
    stub.extend(FLASH_ALPHA.to_le_bytes());
    stub.push(0x3D);
    stub.extend(FADED.to_bits().to_le_bytes());
    stub.extend([0x7E, 0x15]);
    stub.extend([0x48, 0xB8]);
    stub.extend((PHOTO_HELD_FRAMES.as_ptr() as u64).to_le_bytes());
    stub.extend([0xFF, 0x00]);
    stub.extend([0x81, 0x38]);
    stub.extend(MOST_FRAMES.to_le_bytes());
    stub.extend([0x73, 0x01, 0xC3]);
    stub.extend([0x48, 0xB8]);
    stub.extend((PHOTO_HELD_FRAMES.as_ptr() as u64).to_le_bytes());
    stub.extend([0xC7, 0x00, 0, 0, 0, 0]);
    stub.extend(abs_jmp(base + db::PHOTO_COPY_TARGET_RVA));

    let at = base + db::PHOTO_COPY_CALL_RVA;
    let Ok(stub_addr) = alloc_near_rx(at, at, &stub) else {
        tracing::warn!("w22: photo_flash stub alloc failed");
        return;
    };
    let Ok(rel) = i32::try_from(stub_addr as i64 - (at + 5) as i64) else {
        return;
    };
    let mut call = [0xE8u8, 0, 0, 0, 0];
    call[1..5].copy_from_slice(&rel.to_le_bytes());
    // SAFETY: verified 5-byte `call rel32` before title threads start.
    match unsafe { larp_loader::patch(at, &db::PHOTO_COPY_CALL_BYTES, &call) } {
        Ok(()) => tracing::info!("w22: photo_flash delay installed"),
        Err(e) => tracing::warn!("w22: photo_flash patch failed: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 3. `ccd_pair_lookup` (`W22A-4`, `L1-pengvin ccd_pair_lookup.rs`)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn install_ccd_pair_lookup(base: usize, size: usize) {
    if !switch_on("LARP_CCD_GUARD") || !anchors_match(base, size, &db::CCD_ANCHORS) {
        return;
    }
    // Stub 1: active-pair list walker sentinel guard.
    let mut s1 = Vec::with_capacity(80);
    s1.extend_from_slice(&[0x66, 0x85, 0xED, 0x74, 0x00]);
    let je_ep1 = s1.len() - 1;
    s1.extend_from_slice(&[0x89, 0xC1, 0x44, 0x29, 0xF1, 0x76, 0x00]);
    let jbe_done = s1.len() - 1;
    let loop_top = s1.len();
    s1.extend_from_slice(&[
        0x0F, 0xB7, 0xD5, 0x48, 0x8D, 0x14, 0xD2, 0xC1, 0xE2, 0x04, 0x0F, 0xB7, 0x6C, 0x13, 0x4E,
        0x66, 0x85, 0xED, 0x74, 0x00,
    ]);
    let je_ep2 = s1.len() - 1;
    s1.extend_from_slice(&[0xFF, 0xC9, 0x75, 0x00]);
    let jne_loop = s1.len() - 1;
    s1.extend_from_slice(&[0x41, 0x89, 0xC6]);
    let done = s1.len();
    s1.extend_from_slice(&abs_jmp(base + db::CCD_WALKER_CALL_AT));
    let ep1 = s1.len();
    s1.extend_from_slice(&abs_jmp(base + db::CCD_WALKER_EPILOGUE_AT));
    patch_rel8(&mut s1, je_ep1, ep1);
    patch_rel8(&mut s1, jbe_done, done);
    patch_rel8(&mut s1, je_ep2, ep1);
    patch_rel8(&mut s1, jne_loop, loop_top);

    // Stub 2: CCD lookup bounds/gen/null check.
    let mut s2 = Vec::with_capacity(200);
    let mut z2 = Vec::new();
    let emit_z = |c: &mut Vec<u8>, z: &mut Vec<usize>, op: [u8; 2]| {
        c.extend_from_slice(&op);
        z.push(c.len());
        c.extend_from_slice(&[0; 4]);
    };
    s2.extend_from_slice(&[0x41, 0xF6, 0x46, 0x68, 0x04]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x84]);
    s2.extend_from_slice(&[0x48, 0x85, 0xD2]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x84]);
    s2.extend_from_slice(&[0x44, 0x8B, 0x4A, 0x24, 0x4C, 0x8B, 0x5A, 0x28, 0x4D, 0x85, 0xDB]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x84]);
    s2.extend_from_slice(&[0x0F, 0xB7, 0xC8, 0x44, 0x39, 0xC9]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x83]);
    s2.extend_from_slice(&[
        0x41, 0x89, 0xC0, 0x41, 0xC1, 0xE8, 0x10, 0xC1, 0xE1, 0x04, 0x66, 0x45, 0x39, 0x44, 0x0B,
        0x08,
    ]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x85]);
    s2.extend_from_slice(&[0x4D, 0x8B, 0x3C, 0x0B, 0x4D, 0x85, 0xFF]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x84]);
    s2.extend_from_slice(&[0x41, 0x8B, 0x16, 0x0F, 0xB7, 0xCA, 0x44, 0x39, 0xC9]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x83]);
    s2.extend_from_slice(&[
        0xC1, 0xEA, 0x10, 0xC1, 0xE1, 0x04, 0x66, 0x41, 0x39, 0x54, 0x0B, 0x08,
    ]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x85]);
    s2.extend_from_slice(&[0x4D, 0x8B, 0x2C, 0x0B, 0x4D, 0x85, 0xED]);
    emit_z(&mut s2, &mut z2, [0x0F, 0x84]);
    s2.extend_from_slice(&[
        0x45, 0x31, 0xE4, 0x4C, 0x89, 0x94, 0x24, 0xF0, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xAC, 0x24,
        0x88, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xBC, 0x24, 0x90, 0x00, 0x00, 0x00,
    ]);
    s2.extend_from_slice(&abs_jmp(base + db::CCD_CONT_AT));
    let exit_zero = s2.len();
    s2.extend_from_slice(&abs_jmp(base + db::CCD_EXIT_ZERO_AT));
    for pos in z2 {
        patch_rel32(&mut s2, pos, exit_zero);
    }

    // Stub 3: CCD pair processor lookup guard.
    let mut s3 = Vec::with_capacity(256);
    let mut z3 = Vec::new();
    s3.extend_from_slice(&[0x48, 0x89, 0xF1, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let je_clear = s3.len() - 4;
    s3.extend_from_slice(&[0x48, 0xBE]);
    s3.extend_from_slice(&((base + db::CCD_PH_LEVEL_RVA) as u64).to_le_bytes());
    s3.extend_from_slice(&[0x48, 0x8B, 0x36, 0x48, 0x85, 0xF6]);
    emit_z(&mut s3, &mut z3, [0x0F, 0x84]);
    s3.extend_from_slice(&[0x44, 0x8B, 0x56, 0x24, 0x4C, 0x8B, 0x5E, 0x28, 0x4D, 0x85, 0xDB]);
    emit_z(&mut s3, &mut z3, [0x0F, 0x84]);
    s3.extend_from_slice(&[0x8B, 0x51, 0x04, 0x44, 0x0F, 0xB7, 0xC2, 0x45, 0x39, 0xD0]);
    emit_z(&mut s3, &mut z3, [0x0F, 0x83]);
    s3.extend_from_slice(&[
        0x41, 0x89, 0xD1, 0x41, 0xC1, 0xE9, 0x10, 0x41, 0xC1, 0xE0, 0x04, 0x66, 0x47, 0x39, 0x4C,
        0x03, 0x08,
    ]);
    emit_z(&mut s3, &mut z3, [0x0F, 0x85]);
    s3.extend_from_slice(&[0x4F, 0x8B, 0x04, 0x03, 0x4D, 0x85, 0xC0]);
    emit_z(&mut s3, &mut z3, [0x0F, 0x84]);
    s3.extend_from_slice(&[0x44, 0x8B, 0x09, 0x41, 0x0F, 0xB7, 0xD1, 0x44, 0x39, 0xD2]);
    emit_z(&mut s3, &mut z3, [0x0F, 0x83]);
    s3.extend_from_slice(&[
        0x41, 0xC1, 0xE9, 0x10, 0xC1, 0xE2, 0x04, 0x66, 0x45, 0x39, 0x4C, 0x13, 0x08,
    ]);
    emit_z(&mut s3, &mut z3, [0x0F, 0x85]);
    s3.extend_from_slice(&[0x49, 0x8B, 0x14, 0x13, 0x48, 0x85, 0xD2]);
    emit_z(&mut s3, &mut z3, [0x0F, 0x84]);
    s3.extend_from_slice(&[0x80, 0xBA, 0x56, 0x01, 0x00, 0x00, 0x03, 0x74, 0x00]);
    let je_inst0 = s3.len() - 1;
    s3.extend_from_slice(&[0x41, 0x80, 0xB8, 0x56, 0x01, 0x00, 0x00, 0x03, 0x75, 0x00]);
    let jne_none = s3.len() - 1;
    s3.extend_from_slice(&[0x48, 0x8B, 0x52, 0x20, 0x41, 0xB0, 0x01, 0xEB, 0x00]);
    let jmp_h1 = s3.len() - 1;
    let inst0_fixed = s3.len();
    s3.extend_from_slice(&[0x49, 0x8B, 0x50, 0x20, 0x41, 0xB0, 0x01, 0xEB, 0x00]);
    let jmp_h2 = s3.len() - 1;
    let no_fixed = s3.len();
    s3.extend_from_slice(&[0x45, 0x31, 0xC0, 0x31, 0xD2]);
    let hit_cont = s3.len();
    s3.extend_from_slice(&abs_jmp(base + db::CCD_PROCESS_HIT_CONT_AT));
    let call_clear = s3.len();
    s3.extend_from_slice(&abs_jmp(base + db::CCD_PROCESS_CLEAR_CALL_AT));
    let ep3 = s3.len();
    s3.extend_from_slice(&abs_jmp(base + db::CCD_PROCESS_EPILOGUE_AT));
    patch_rel32(&mut s3, je_clear, call_clear);
    for pos in z3 {
        patch_rel32(&mut s3, pos, ep3);
    }
    patch_rel8(&mut s3, je_inst0, inst0_fixed);
    patch_rel8(&mut s3, jne_none, no_fixed);
    patch_rel8(&mut s3, jmp_h1, hit_cont);
    patch_rel8(&mut s3, jmp_h2, hit_cont);

    // Stub 4: tail instance lookup bounds check.
    let mut s4 = Vec::with_capacity(48);
    s4.extend_from_slice(&[0x0F, 0xB7, 0xC1, 0x89, 0xCA, 0x3B, 0x46, 0x24, 0x73, 0x00]);
    let jae_ep4 = s4.len() - 1;
    s4.extend_from_slice(&abs_jmp(base + db::CCD_PROCESS_TAIL_TABLE_AT));
    let ep4 = s4.len();
    s4.extend_from_slice(&abs_jmp(base + db::CCD_PROCESS_EPILOGUE_AT));
    patch_rel8(&mut s4, jae_ep4, ep4);

    let sites: [(usize, &[u8], Vec<u8>); 4] = [
        (db::CCD_WALKER_ADVANCE_AT, &db::CCD_WALKER_ADVANCE, s1),
        (db::CCD_LOOKUP_1_AT, &db::CCD_LOOKUP_1, s2),
        (db::CCD_PROCESS_LOOKUP_AT, &db::CCD_PROCESS_LOOKUP, s3),
        (db::CCD_PROCESS_TAIL_IDX_AT, &db::CCD_PROCESS_TAIL_IDX, s4),
    ];
    let mut placed = 0usize;
    for &(rva, old, ref stub) in &sites {
        // SAFETY: exact retail anchor bytes verified above before title threads start.
        if let Err(e) = unsafe { jump_stub(base + rva, old, stub) } {
            tracing::warn!("w22: ccd_pair_lookup failed at {rva:#x} ({e}); rolling back");
            for &(prev_rva, prev_old, _) in sites[..placed].iter().rev() {
                unsafe { restore_bytes(base + prev_rva, prev_old) };
            }
            return;
        }
        placed += 1;
    }
    tracing::info!("w22: W22A-4 ccd_pair_lookup guards placed (4/4)");
}

// ---------------------------------------------------------------------------
// 5. `async_job_pool` (`W22A-5`, `L1-pengvin async_job_pool.rs`)
// ---------------------------------------------------------------------------

const JOB_SIZE: usize = 0x130;
const EMPTY_SLOT: u32 = 0x1_FFFE;
const SLOT_MASK: u32 = 0x1_FFFF;
const GEN_MASK: u32 = 0xFFFE_0000;
const GEN_STEP: u32 = 0x0002_0000;
const TAG_MASK: u64 = 0xFFFF_FFFF_0000_0000;
const TAG_STEP: u64 = 1u64 << 32;
const FLAG_RETURN_HANDLE: u32 = 0x10;
const SLAB_SLOTS: usize = 256;
const MAX_OVERFLOW_SLOTS: usize = 65_536;

type TrackFn = unsafe extern "win64" fn(*mut AsyncJobPool, *mut u8);

#[repr(C)]
struct AsyncJobPool {
    base: usize,
    stride: u32,
    count: u32,
    used: AtomicU32,
    _pad14: u32,
    tracker: usize,
    head: AtomicU64,
    links: *mut AtomicU32,
    live_mask: u32,
    _pad34: u32,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct OverflowSlot {
    bytes: [u8; JOB_SIZE],
}

struct OverflowPool {
    free: Vec<usize>,
    allocated: usize,
    in_use: usize,
    peak: usize,
    total_allocs: u64,
}

impl OverflowPool {
    const fn new() -> Self {
        Self { free: Vec::new(), allocated: 0, in_use: 0, peak: 0, total_allocs: 0 }
    }

    fn alloc(&mut self) -> Option<(*mut u8, usize, usize, u64)> {
        if self.free.is_empty() {
            if self.allocated >= MAX_OVERFLOW_SLOTS {
                return None;
            }
            let slab = Box::leak(
                vec![const { OverflowSlot { bytes: [0; JOB_SIZE] } }; SLAB_SLOTS]
                    .into_boxed_slice(),
            );
            self.free.reserve(SLAB_SLOTS);
            for slot in slab.iter_mut().rev() {
                self.free.push(slot.bytes.as_mut_ptr() as usize);
            }
            self.allocated += SLAB_SLOTS;
        }
        let ptr = self.free.pop()?;
        self.in_use += 1;
        self.peak = self.peak.max(self.in_use);
        self.total_allocs += 1;
        Some((ptr as *mut u8, self.in_use, self.peak, self.total_allocs))
    }

    fn free(&mut self, job: *mut u8) {
        self.free.push(job as usize);
        self.in_use = self.in_use.saturating_sub(1);
    }
}

static ASYNC_POOL_BASE: AtomicUsize = AtomicUsize::new(0);
static ASYNC_OVERFLOW: LazyLock<Mutex<OverflowPool>> = LazyLock::new(|| Mutex::new(OverflowPool::new()));

unsafe fn try_pop_async_pool(pool: *mut AsyncJobPool) -> *mut u8 {
    if pool.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: live retail `AsyncJobPool`.
    unsafe {
        let base = (*pool).base;
        if base == 0 {
            return std::ptr::null_mut();
        }
        let links = (*pool).links;
        let mut head = (*pool).head.load(Ordering::Acquire);
        loop {
            let slot = head as u32;
            if slot == EMPTY_SLOT {
                return std::ptr::null_mut();
            }
            let next = (*links.add(slot as usize)).load(Ordering::Relaxed) & SLOT_MASK;
            let new_head = (head & TAG_MASK) | u64::from(next);
            match (*pool).head.compare_exchange_weak(
                head,
                new_head,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    (*pool).used.fetch_add(1, Ordering::AcqRel);
                    (*links.add(slot as usize)).fetch_or((*pool).live_mask, Ordering::Relaxed);
                    let job = (base + ((*pool).stride as usize).wrapping_mul(slot as usize)) as *mut u8;
                    if (*pool).tracker != 0 {
                        let track: TrackFn = std::mem::transmute(
                            ASYNC_POOL_BASE.load(Ordering::Relaxed) + db::ASYNC_POOL_TRACK_ALLOC_RVA,
                        );
                        track(pool, job);
                    }
                    return job;
                }
                Err(now) => head = now,
            }
        }
    }
}

extern "win64" fn async_alloc_slow(pool: *mut AsyncJobPool, flags: u32) -> *mut u8 {
    for _ in 0..16u32 {
        std::hint::spin_loop();
        // SAFETY: `r12` from verified retail alloc slow path.
        let job = unsafe { try_pop_async_pool(pool) };
        if !job.is_null() {
            return job;
        }
    }
    if flags & FLAG_RETURN_HANDLE == 0
        && let Some((job, in_use, peak, total)) = ASYNC_OVERFLOW
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc()
    {
        if total == 1 || total.is_power_of_two() {
            tracing::info!(
                overflow_in_use = in_use,
                overflow_peak = peak,
                overflow_total = total,
                "w22: async_job_pool overflow slot allocated"
            );
        }
        return job;
    }
    let mut tries = 0u32;
    loop {
        tries = tries.wrapping_add(1);
        if tries & 0xF == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        } else {
            std::hint::spin_loop();
        }
        // SAFETY: same as above.
        let job = unsafe { try_pop_async_pool(pool) };
        if !job.is_null() {
            return job;
        }
    }
}

extern "win64" fn async_release_job(pool: *mut AsyncJobPool, job: *mut u8) {
    if job.is_null() {
        return;
    }
    if !pool.is_null() {
        // SAFETY: live retail `AsyncJobPool`.
        unsafe {
            let base = (*pool).base;
            let stride = (*pool).stride as usize;
            let count = (*pool).count as usize;
            let off = (job as usize).wrapping_sub(base);
            if base != 0 && stride != 0 && off < stride.saturating_mul(count) && off % stride == 0 {
                let slot = (off / stride) as u32;
                let link = &*(*pool).links.add(slot as usize);
                let old_gen = link.load(Ordering::Relaxed) & GEN_MASK;
                let new_gen = if old_gen < GEN_MASK { old_gen.wrapping_add(GEN_STEP) } else { GEN_STEP };
                (*pool).used.fetch_sub(1, Ordering::AcqRel);
                let mut head = (*pool).head.load(Ordering::Acquire);
                loop {
                    let head_idx = (head as u32) & SLOT_MASK;
                    let new_head = (head & TAG_MASK).wrapping_add(TAG_STEP) | u64::from(slot);
                    link.store(new_gen | head_idx, Ordering::Relaxed);
                    match (*pool).head.compare_exchange_weak(
                        head,
                        new_head,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(now) => head = now,
                    }
                }
                if (*pool).tracker != 0 {
                    let track: TrackFn = std::mem::transmute(
                        ASYNC_POOL_BASE.load(Ordering::Relaxed) + db::ASYNC_POOL_TRACK_FREE_RVA,
                    );
                    track(pool, job);
                }
                return;
            }
        }
    }
    ASYNC_OVERFLOW.lock().unwrap_or_else(|e| e.into_inner()).free(job);
}

#[cfg(windows)]
fn install_async_job_pool(base: usize, size: usize) {
    if !switch_on("LARP_ASYNC_JOB_OVERFLOW")
        || !holds(base, size, db::ASYNC_POOL_EMPTY_CHECK_RVA, &db::ASYNC_POOL_EMPTY_CHECK_BYTES)
        || !holds(base, size, db::ASYNC_POOL_ALLOC_SLOW_RVA, &db::ASYNC_POOL_ALLOC_SLOW_BYTES)
        || !holds(base, size, db::ASYNC_POOL_RELEASE_RVA, &db::ASYNC_POOL_RELEASE_BYTES)
        || db::ASYNC_POOL_GLOBAL_RVA.checked_add(8).is_none_or(|end| end > size)
    {
        return;
    }
    ASYNC_POOL_BASE.store(base, Ordering::Relaxed);

    let mut slow = [0x90u8; db::ASYNC_POOL_ALLOC_SLOW_BYTES.len()];
    let mut i = 0;
    slow[i..i + 3].copy_from_slice(&[0x4C, 0x89, 0xE1]);
    i += 3;
    slow[i..i + 3].copy_from_slice(&[0x8B, 0x56, 0x08]);
    i += 3;
    slow[i..i + 2].copy_from_slice(&[0x48, 0xB8]);
    i += 2;
    slow[i..i + 8].copy_from_slice(&(async_alloc_slow as *const () as usize).to_le_bytes());
    i += 8;
    slow[i..i + 2].copy_from_slice(&[0xFF, 0xD0]);
    i += 2;
    slow[i..i + 3].copy_from_slice(&[0x48, 0x89, 0xC3]);
    i += 3;
    let rel = i32::try_from(
        db::ASYNC_POOL_ALLOC_CONT_RVA as isize - (db::ASYNC_POOL_ALLOC_SLOW_RVA + i + 5) as isize,
    )
    .expect("alloc cont rel32");
    slow[i] = 0xE9;
    slow[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());

    let mut rel_patch = [0x90u8; db::ASYNC_POOL_RELEASE_BYTES.len()];
    let mut j = 0;
    rel_patch[j..j + 7].copy_from_slice(&db::ASYNC_POOL_RELEASE_BYTES[..7]);
    j += 7;
    rel_patch[j..j + 3].copy_from_slice(&[0x48, 0x89, 0xF2]);
    j += 3;
    rel_patch[j..j + 2].copy_from_slice(&[0x48, 0xB8]);
    j += 2;
    rel_patch[j..j + 8].copy_from_slice(&(async_release_job as *const () as usize).to_le_bytes());
    j += 8;
    rel_patch[j..j + 2].copy_from_slice(&[0xFF, 0xD0]);
    j += 2;
    let rel8 = i8::try_from(
        db::ASYNC_POOL_RELEASE_CONT_RVA as isize - (db::ASYNC_POOL_RELEASE_RVA + j + 2) as isize,
    )
    .expect("release cont rel8");
    rel_patch[j] = 0xEB;
    rel_patch[j + 1] = rel8 as u8;

    // SAFETY: verified exact retail byte spans before title threads start.
    match unsafe {
        patch_group(
            "async_job_pool",
            &[
                (base + db::ASYNC_POOL_ALLOC_SLOW_RVA, slow.as_slice()),
                (base + db::ASYNC_POOL_RELEASE_RVA, rel_patch.as_slice()),
            ],
        )
    } {
        Ok(()) => tracing::info!("w22: W22A-5 async_job_pool overflow fallback placed"),
        Err(e) => tracing::warn!("w22: async_job_pool skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 6. `vehicle_lod_distances` (`W22A-6`, `L1-pengvin vehicle_lod_distances.rs`)
// ---------------------------------------------------------------------------

const VEH_DIST_CAP: usize = 0x100;
const VEH_MAX_CAMS: u32 = 6;
const VEH_MAX_SAFE_EXTRA: usize = (VEH_DIST_CAP / (VEH_MAX_CAMS as usize + 1)) - 1;
const VEH_EXTRA_COUNT_OFF: usize = 0x4CC;
const VEH_EXTRA_PTR_OFF: usize = 0x4D0;
const VEH_ENTRY_STRIDE: usize = 0x20;
const VEH_KEY_LEN: usize = 21;

static VEH_CAM_COUNT_ADDR: AtomicUsize = AtomicUsize::new(0);
static VEH_CLAMPED: AtomicU64 = AtomicU64::new(0);

pub fn max_before_append(cam_count: u32) -> usize {
    let per_point = cam_count.saturating_add(1).max(VEH_MAX_CAMS + 1) as usize;
    (VEH_DIST_CAP / per_point).saturating_sub(2)
}

pub fn compact_extra_entries(entries: &mut [[u8; VEH_ENTRY_STRIDE]], max_extra: usize) -> usize {
    if entries.len() <= max_extra {
        return entries.len();
    }
    let cap = max_extra.min(VEH_MAX_SAFE_EXTRA);
    if cap == 0 {
        return 0;
    }
    let mut kept = [[0u8; VEH_ENTRY_STRIDE]; VEH_MAX_SAFE_EXTRA];
    let mut kept_len = 0usize;
    for entry in entries.iter().rev() {
        let key = &entry[..VEH_KEY_LEN];
        if !kept[..kept_len].iter().any(|k| &k[..VEH_KEY_LEN] == key) {
            kept[kept_len] = *entry;
            kept_len += 1;
            if kept_len == cap {
                break;
            }
        }
    }
    kept[..kept_len].reverse();
    entries[..kept_len].copy_from_slice(&kept[..kept_len]);
    kept_len
}

extern "win64" fn veh_compact_before_append(component: *mut u8) {
    if component.is_null() {
        return;
    }
    let cam_addr = VEH_CAM_COUNT_ADDR.load(Ordering::Relaxed);
    let cam_count = if cam_addr != 0 {
        // SAFETY: verified retail global inside mapped image.
        unsafe { (cam_addr as *const u32).read_volatile() }
    } else {
        VEH_MAX_CAMS
    };
    // SAFETY: `component` is `rbp` at verified append guard site.
    unsafe {
        let count_ptr = component.add(VEH_EXTRA_COUNT_OFF).cast::<u32>();
        let count = count_ptr.read();
        if count == 0 {
            return;
        }
        let data_ptr = component
            .add(VEH_EXTRA_PTR_OFF)
            .cast::<*mut [u8; VEH_ENTRY_STRIDE]>()
            .read();
        if data_ptr.is_null() {
            count_ptr.write(0);
            return;
        }
        let limit = max_before_append(cam_count);
        if (count as usize) > limit {
            let entries = std::slice::from_raw_parts_mut(data_ptr, count as usize);
            let kept = compact_extra_entries(entries, limit) as u32;
            count_ptr.write(kept);
            let n = VEH_CLAMPED.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                tracing::debug!(old = count, new = kept, "w22: vehicle_lod_distances compacted");
            }
        }
    }
}

fn install_vehicle_lod_distances(base: usize, size: usize) {
    if !switch_on("LARP_VEH_LOD_GUARD")
        || !anchors_match(base, size, &db::VEH_LOD_ANCHORS)
        || !holds(base, size, db::VEH_LOD_APPEND_GUARD_RVA, &db::VEH_LOD_APPEND_GUARD_BYTES)
        || db::VEH_LOD_CAM_COUNT_RVA.checked_add(4).is_none_or(|e| e > size)
    {
        return;
    }
    VEH_CAM_COUNT_ADDR.store(base + db::VEH_LOD_CAM_COUNT_RVA, Ordering::Relaxed);
    let mut stub = Vec::with_capacity(80);
    // Preserve all volatile GPRs + flags; align stack using callee-saved `rbx`.
    stub.extend_from_slice(&[
        0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, 0x53,
        0x48, 0x89, 0xE3, // mov rbx, rsp
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
        0x48, 0x83, 0xE4, 0xF0, // and rsp, -16
        0x48, 0x89, 0xE9, // mov rcx, rbp
        0x48, 0xB8,
    ]);
    stub.extend_from_slice(&(veh_compact_before_append as *const () as usize).to_le_bytes());
    stub.extend_from_slice(&[
        0xFF, 0xD0, // call rax
        0x48, 0x89, 0xDC, // mov rsp, rbx
        0x5B, 0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D,
    ]);
    stub.extend_from_slice(&db::VEH_LOD_APPEND_GUARD_BYTES);
    stub.push(0xC3);

    // SAFETY: exact 12-byte site verified inside mapped image before title threads start.
    // `stub` is 68 bytes (> `larp_loader::call_stub`'s 64-byte slot), so place it in a
    // near-image RX page via `alloc_near_rx` and emit a 5-byte `call rel32` + NOP pad.
    let at = base + db::VEH_LOD_APPEND_GUARD_RVA;
    let res = (|| -> Result<(), String> {
        let stub_addr = alloc_near_rx(at, at, &stub).map_err(str::to_owned)?;
        let rel = i32::try_from(stub_addr as i64 - (at + 5) as i64)
            .map_err(|_| "vehicle_lod_distances stub out of rel32 reach".to_owned())?;
        let mut call = vec![0x90u8; db::VEH_LOD_APPEND_GUARD_BYTES.len()];
        call[0] = 0xE8;
        call[1..5].copy_from_slice(&rel.to_le_bytes());
        unsafe { larp_loader::patch(at, &db::VEH_LOD_APPEND_GUARD_BYTES, &call) }
            .map_err(|e| e.to_string())
    })();
    match res {
        Ok(()) => tracing::info!("w22: W22A-6 vehicle_lod_distances guard placed"),
        Err(e) => tracing::warn!("w22: vehicle_lod_distances skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 7. `task_delete_sync` (`W22A-7(a)`, `L1-pengvin task_delete_sync.rs`)
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct TdGateState {
    dag_holds: u32,
    ped_ai_phase0: bool,
    sim_dag_disable: bool,
    scoped_holds: u32,
}

impl TdGateState {
    const fn allows_immediate(&self) -> bool {
        self.dag_holds == 0 && !self.ped_ai_phase0 && !self.sim_dag_disable && self.scoped_holds == 0
    }
}

struct TdGate(Mutex<TdGateState>);

impl TdGate {
    const fn new() -> Self {
        Self(Mutex::new(TdGateState {
            dag_holds: 0,
            ped_ai_phase0: false,
            sim_dag_disable: false,
            scoped_holds: 0,
        }))
    }

    fn update(&self, flag: &AtomicU8, refcount: &AtomicU32, f: impl FnOnce(&mut TdGateState)) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut g);
        refcount.store(g.dag_holds, Ordering::Release);
        flag.store(u8::from(g.allows_immediate()), Ordering::Release);
    }
}

static TD_GATE: TdGate = TdGate::new();
static TD_FLAG_ADDR: AtomicUsize = AtomicUsize::new(0);
static TD_REF_ADDR: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn td_targets() -> (&'static AtomicU8, &'static AtomicU32) {
    // SAFETY: verified retail globals stored before patching any call site.
    unsafe {
        (
            AtomicU8::from_ptr(TD_FLAG_ADDR.load(Ordering::Acquire) as *mut u8),
            AtomicU32::from_ptr(TD_REF_ADDR.load(Ordering::Acquire) as *mut u32),
        )
    }
}

extern "win64" fn td_dag_acquire() {
    let (f, r) = td_targets();
    TD_GATE.update(f, r, |s| s.dag_holds = s.dag_holds.saturating_add(1));
}
extern "win64" fn td_dag_release() {
    let (f, r) = td_targets();
    TD_GATE.update(f, r, |s| s.dag_holds = s.dag_holds.saturating_sub(1));
}
extern "win64" fn td_ped_enter(_: u8) {
    let (f, r) = td_targets();
    TD_GATE.update(f, r, |s| s.ped_ai_phase0 = true);
}
extern "win64" fn td_ped_leave(_: u8) {
    let (f, r) = td_targets();
    TD_GATE.update(f, r, |s| s.ped_ai_phase0 = false);
}
extern "win64" fn td_sim_flags(dag: *mut u8, flags: u32) {
    let (f, r) = td_targets();
    TD_GATE.update(f, r, |s| s.sim_dag_disable = (flags & 3) == 3);
    if !dag.is_null() {
        // SAFETY: live simulation DAG object; original writes `[dag + 0x480] = flags`.
        unsafe { dag.add(0x480).cast::<u32>().write(flags) };
    }
}
extern "win64" fn td_scoped_enter(_: u8) {
    let (f, r) = td_targets();
    TD_GATE.update(f, r, |s| s.scoped_holds = s.scoped_holds.saturating_add(1));
}
extern "win64" fn td_scoped_leave(_: u8) {
    let (f, r) = td_targets();
    TD_GATE.update(f, r, |s| s.scoped_holds = s.scoped_holds.saturating_sub(1));
}

#[cfg(windows)]
fn install_task_delete_sync(base: usize, size: usize) {
    if !switch_on("LARP_TASK_DELETE_SYNC") {
        return;
    }
    let checks = [
        (db::TD_SET_IMMEDIATE_RVA, &db::TD_SET_IMMEDIATE_BYTES[..]),
        (db::TD_DAG_ACQUIRE_RVA, &db::TD_DAG_ACQUIRE_BYTES[..]),
        (db::TD_DAG_RELEASE_RVA, &db::TD_DAG_RELEASE_BYTES[..]),
        (db::TD_SIM_DAG_FLAGS_RVA, &db::TD_SIM_DAG_FLAGS_BYTES[..]),
        (db::TD_PED_AI_ENTER_CTX_RVA, &db::TD_PED_AI_ENTER_CTX_BYTES[..]),
        (db::TD_PED_AI_LEAVE_CALL_RVA, &db::TD_PED_AI_LEAVE_CALL_BYTES[..]),
        (db::TD_SCOPED_ENTER_CTX_RVA, &db::TD_SCOPED_ENTER_CTX_BYTES[..]),
        (db::TD_SCOPED_LEAVE_CTX_RVA, &db::TD_SCOPED_LEAVE_CTX_BYTES[..]),
    ];
    if db::TD_FLAG_RVA >= size || db::TD_REFCOUNT_RVA + 4 > size || !anchors_match(base, size, &checks) {
        return;
    }
    TD_FLAG_ADDR.store(base + db::TD_FLAG_RVA, Ordering::Release);
    TD_REF_ADDR.store(base + db::TD_REFCOUNT_RVA, Ordering::Release);

    let mut applied: Vec<(usize, Vec<u8>)> = Vec::new();
    let patch_rel = |rva: usize, old: &[u8], op: u8, target: usize, log: &mut Vec<(usize, Vec<u8>)>| -> Result<(), String> {
        let at = base + rva;
        let reach_target = if i32::try_from(target as i64 - (at + 5) as i64).is_ok() {
            target
        } else {
            let thunk = abs_jmp(target);
            alloc_near_rx(at, at, &thunk).map_err(str::to_owned)?
        };
        let rel = i32::try_from(reach_target as i64 - (at + 5) as i64)
            .map_err(|_| "target out of rel32 reach".to_owned())?;
        let mut p = [op, 0, 0, 0, 0];
        p[1..5].copy_from_slice(&rel.to_le_bytes());
        // SAFETY: exact verified site before title threads start.
        unsafe { larp_loader::patch(at, old, &p) }.map_err(|e| e.to_string())?;
        log.push((at, old.to_vec()));
        Ok(())
    };
    let res = (|| -> Result<(), String> {
        for (rva, old, hook) in [
            (db::TD_DAG_ACQUIRE_RVA, &db::TD_DAG_ACQUIRE_BYTES[..], td_dag_acquire as *const () as usize),
            (db::TD_DAG_RELEASE_RVA, &db::TD_DAG_RELEASE_BYTES[..], td_dag_release as *const () as usize),
            (db::TD_SIM_DAG_FLAGS_RVA, &db::TD_SIM_DAG_FLAGS_BYTES[..], td_sim_flags as *const () as usize),
        ] {
            let mut jmp = abs_jmp(hook);
            let _ = &mut jmp;
            // SAFETY: exact verified retail entry replaced with 14-byte abs jump.
            unsafe { larp_loader::patch(base + rva, &old[..14], &jmp) }.map_err(|e| e.to_string())?;
            applied.push((base + rva, old[..14].to_vec()));
        }
        // Unconditionally track Ped AI enter & scoped guard enter.
        unsafe { larp_loader::patch(base + db::TD_PED_AI_ENTER_JNE_RVA, &[0x75, 0x0C], &[0x90, 0x90]) }
            .map_err(|e| e.to_string())?;
        applied.push((base + db::TD_PED_AI_ENTER_JNE_RVA, vec![0x75, 0x0C]));
        patch_rel(db::TD_PED_AI_ENTER_JMP_RVA, &db::TD_PED_AI_ENTER_JMP_BYTES, 0xE9, td_ped_enter as *const () as usize, &mut applied)?;
        patch_rel(db::TD_PED_AI_LEAVE_CALL_RVA, &db::TD_PED_AI_LEAVE_CALL_BYTES, 0xE8, td_ped_leave as *const () as usize, &mut applied)?;
        unsafe {
            larp_loader::patch(
                base + db::TD_SCOPED_ENTER_LOAD_RVA,
                &db::TD_SCOPED_ENTER_CTX_BYTES[..7],
                &[0x40, 0xB5, 0x01, 0x90, 0x90, 0x90, 0x90],
            )
        }
        .map_err(|e| e.to_string())?;
        applied.push((base + db::TD_SCOPED_ENTER_LOAD_RVA, db::TD_SCOPED_ENTER_CTX_BYTES[..7].to_vec()));
        patch_rel(db::TD_SCOPED_ENTER_CALL_RVA, &db::TD_SCOPED_ENTER_CALL_BYTES, 0xE8, td_scoped_enter as *const () as usize, &mut applied)?;
        patch_rel(db::TD_SCOPED_LEAVE_CALL_RVA, &db::TD_SCOPED_LEAVE_CALL_BYTES, 0xE8, td_scoped_leave as *const () as usize, &mut applied)?;
        Ok(())
    })();
    match res {
        Ok(()) => tracing::info!("w22: W22A-7(a) task_delete_sync gate placed (4 subsystems)"),
        Err(e) => {
            tracing::warn!("w22: task_delete_sync failed ({e}); rolling back");
            for (at, old) in applied.into_iter().rev() {
                unsafe { restore_bytes(at, &old) };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. `world_clear_sync` (`W22A-7(b)`, `L1-pengvin world_clear_sync.rs`)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn install_world_clear_sync(base: usize, size: usize) {
    if !switch_on("LARP_WORLD_CLEAR_SYNC")
        || db::WC_POOL_GLOBAL_RVA.checked_add(8).is_none_or(|e| e > size)
        || !anchors_match(base, size, &db::WC_ANCHORS)
    {
        return;
    }
    let mut pub_stub = Vec::with_capacity(32);
    pub_stub.extend_from_slice(&[0x48, 0x89, 0x11, 0x48, 0xB8]);
    pub_stub.extend_from_slice(&((base + db::WC_POOL_GLOBAL_RVA) as u64).to_le_bytes());
    pub_stub.extend_from_slice(&[
        0x48, 0x8B, 0x00, 0x44, 0x8B, 0x40, 0x30, 0x48, 0x8B, 0x40, 0x28, 0xF0, 0x44, 0x09, 0x04,
        0x90, 0xC3,
    ]);
    let mut dag_stub = Vec::with_capacity(48);
    dag_stub.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x8C, 0x24]);
    dag_stub.extend_from_slice(&(0x50u32 + 8 + 0x28).to_le_bytes());
    dag_stub.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00, 0x48, 0xB8]);
    dag_stub.extend_from_slice(&((base + db::WC_ADD_DEPENDENCY_RVA) as u64).to_le_bytes());
    dag_stub.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28]);
    dag_stub.extend_from_slice(&abs_jmp(base + db::WC_CURRENT_NODE_RVA));

    // SAFETY: exact retail anchor bytes verified above before title threads start.
    unsafe {
        if let Err(e) = larp_loader::call_stub(base + db::WC_PUBLISH_CALL_RVA, &db::WC_PUBLISH_CALL_BYTES, &pub_stub) {
            tracing::warn!("w22: world_clear_sync publish stub failed: {e}");
            return;
        }
        if let Err(e) = larp_loader::call_stub(base + db::WC_DAG_NODE18_CALL_RVA, &db::WC_DAG_NODE18_CALL_BYTES, &dag_stub) {
            restore_bytes(base + db::WC_PUBLISH_CALL_RVA, &db::WC_PUBLISH_CALL_BYTES);
            tracing::warn!("w22: world_clear_sync DAG stub failed: {e}");
            return;
        }
        if let Err(e) = larp_loader::patch(base + db::WC_PREMATURE_RVA, &db::WC_PREMATURE_BYTES, &[0x90; 11]) {
            restore_bytes(base + db::WC_DAG_NODE18_CALL_RVA, &db::WC_DAG_NODE18_CALL_BYTES);
            restore_bytes(base + db::WC_PUBLISH_CALL_RVA, &db::WC_PUBLISH_CALL_BYTES);
            tracing::warn!("w22: world_clear_sync NOP failed: {e}");
            return;
        }
    }
    tracing::info!("w22: W22A-7(b) world_clear_sync placed (deferred lock-or + Node13->Node18)");
}

// ---------------------------------------------------------------------------
// 9. `secmo_colliders` (`W22A-7(c)`, `L1-pengvin secmo_colliders.rs`)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn install_secmo_colliders(base: usize, size: usize) {
    if !switch_on("LARP_SECMO_GUARD") || !anchors_match(base, size, &db::SECMO_ANCHORS) {
        return;
    }
    let mut ov = Vec::with_capacity(144);
    ov.extend_from_slice(&[
        0x4C, 0x89, 0xC6, 0x48, 0x89, 0xD7, 0xF6, 0x81, 0x04, 0x02, 0x00, 0x00, 0x40, 0x75, 0x00,
    ]);
    let jne_reb = ov.len() - 1;
    let after_reb = ov.len();
    ov.extend_from_slice(&[0x8B, 0x59, 0x78, 0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00]);
    ov.extend_from_slice(&abs_jmp(base + db::SECMO_OVERLAP_CONT_AT));
    let reb = ov.len();
    patch_rel8(&mut ov, jne_reb, reb);
    ov.extend_from_slice(&[
        0x48, 0x89, 0xCB, 0x48, 0x8B, 0x83, 0xE8, 0x00, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x74, 0x00,
    ]);
    let je_nc = ov.len() - 1;
    ov.extend_from_slice(&[0x48, 0x05, 0xC8, 0x00, 0x00, 0x00]);
    let nc = ov.len();
    patch_rel8(&mut ov, je_nc, nc);
    ov.extend_from_slice(&[
        0x48, 0x8D, 0x4B, 0x68, 0x48, 0x8D, 0x93, 0x88, 0x00, 0x00, 0x00, 0x4C, 0x8D, 0x83, 0x98,
        0x00, 0x00, 0x00, 0x4C, 0x8D, 0x8B, 0xA8, 0x00, 0x00, 0x00, 0x4C, 0x8D, 0x93, 0xC8, 0x00,
        0x00, 0x00, 0x48, 0x83, 0xEC, 0x30, 0x4C, 0x89, 0x54, 0x24, 0x20, 0x48, 0x89, 0x44, 0x24,
        0x28, 0x48, 0xB8,
    ]);
    ov.extend_from_slice(&((base + db::SECMO_REBUILD_PROLOGUE_AT) as u64).to_le_bytes());
    ov.extend_from_slice(&[
        0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x30, 0x80, 0xA3, 0x04, 0x02, 0x00, 0x00, 0xBF, 0x48, 0x89,
        0xD9, 0xEB, 0x00,
    ]);
    let jb_ov = ov.len() - 1;
    patch_rel8(&mut ov, jb_ov, after_reb);

    let mut rc = Vec::with_capacity(48);
    rc.extend_from_slice(&db::SECMO_REALLOC_COLLIDERS_WRITE);
    rc.extend_from_slice(&[
        0x80, 0x8F, 0x3C, 0x01, 0x00, 0x00, 0x40, 0x48, 0x8B, 0x47, 0x28, 0x48, 0x85, 0xC0, 0x74,
        0x00,
    ]);
    let je_d = rc.len() - 1;
    rc.extend_from_slice(&[0x80, 0x88, 0x04, 0x02, 0x00, 0x00, 0x40]);
    let rd = rc.len();
    patch_rel8(&mut rc, je_d, rd);
    rc.extend_from_slice(&abs_jmp(base + db::SECMO_REALLOC_COLLIDERS_EPILOGUE_AT));

    let mut rcl = Vec::with_capacity(32);
    rcl.extend_from_slice(&db::SECMO_REALLOC_CLOTHS_WRITE);
    rcl.extend_from_slice(&[0x80, 0x8F, 0x6C, 0x01, 0x00, 0x00, 0x40]);
    rcl.extend_from_slice(&abs_jmp(base + db::SECMO_REALLOC_CLOTHS_EPILOGUE_AT));

    let mut placed: Vec<(usize, &[u8])> = Vec::with_capacity(11);
    let rollback = |p: Vec<(usize, &[u8])>| {
        for (at, old) in p.into_iter().rev() {
            unsafe { restore_bytes(at, old) };
        }
    };
    for (rva, old, stub) in [
        (db::SECMO_OVERLAP_LOAD_AT, &db::SECMO_OVERLAP_LOAD[..], ov),
        (db::SECMO_REALLOC_COLLIDERS_WRITE_AT, &db::SECMO_REALLOC_COLLIDERS_WRITE[..], rc),
        (db::SECMO_REALLOC_CLOTHS_WRITE_AT, &db::SECMO_REALLOC_CLOTHS_WRITE[..], rcl),
    ] {
        // SAFETY: verified exact retail bytes before title threads start.
        if let Err(e) = unsafe { jump_stub(base + rva, old, &stub) } {
            tracing::warn!("w22: secmo_colliders stub failed at {rva:#x} ({e}); rolling back");
            rollback(placed);
            return;
        }
        placed.push((base + rva, old));
    }
    const OLD_RELOAD: [u8; 8] = [0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40];
    const OR_DIRTY: [u8; 8] = [0x41, 0x80, 0x8F, 0x04, 0x02, 0x00, 0x00, 0x40];
    for rva in db::SECMO_PRESERVE_PATCH_RVAS {
        if let Err(e) = unsafe { larp_loader::patch(base + rva, &OLD_RELOAD, &OR_DIRTY) } {
            tracing::warn!("w22: secmo_colliders pre-reserve patch failed ({e}); rolling back");
            rollback(placed);
            return;
        }
        placed.push((base + rva, &OLD_RELOAD));
    }
    const JE7: [u8; 2] = [0x74, 0x07];
    const NOP2: [u8; 2] = [0x90, 0x90];
    for rva in db::SECMO_ADD_SKIP_RVAS {
        if let Err(e) = unsafe { larp_loader::patch(base + rva, &JE7, &NOP2) } {
            tracing::warn!("w22: secmo_colliders add-skip patch failed ({e}); rolling back");
            rollback(placed);
            return;
        }
        placed.push((base + rva, &JE7));
    }
    tracing::info!("w22: W22A-7(c) secmo_colliders guards placed (11/11)");
}

// ---------------------------------------------------------------------------
// 10. `leg_ik_bound` (`W22A-8(a)`, `L1-pengvin leg_ik_bound.rs`)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn install_leg_ik_bound(base: usize, size: usize) {
    if !switch_on("LARP_LEG_IK_GUARD") || !anchors_match(base, size, &db::LEG_IK_ANCHORS) {
        return;
    }
    let state_chk = |modrm: u8, cont: usize, fb: usize| {
        let mut c = Vec::with_capacity(64);
        c.extend_from_slice(&[0x48, 0x8B, modrm, 0x08, 0x48, 0x85, 0xC0, 0x74, 0x00]);
        let j1 = c.len() - 1;
        c.extend_from_slice(&[0x48, 0x83, 0xB8, 0x28, 0x09, 0x00, 0x00, 0x00, 0x74, 0x00]);
        let j2 = c.len() - 1;
        c.extend_from_slice(&abs_jmp(base + cont));
        let f = c.len();
        c.extend_from_slice(&abs_jmp(base + fb));
        patch_rel8(&mut c, j1, f);
        patch_rel8(&mut c, j2, f);
        c
    };
    let pelvis_dr = |vfmsub: [u8; 5], cont: usize| {
        let mut c = Vec::with_capacity(64);
        c.extend_from_slice(&[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00]);
        c.extend_from_slice(&vfmsub);
        c.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00, 0xC5, 0xF2, 0x58, 0x40, 0x28]);
        let j = c.len() - 6;
        c.extend_from_slice(&abs_jmp(base + cont));
        let nb = c.len();
        c.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xC1]);
        c.extend_from_slice(&abs_jmp(base + cont));
        patch_rel8(&mut c, j, nb);
        c
    };
    let foot_dr = |vmov: [u8; 5], vxor: [u8; 5], cont: usize| {
        let mut c = Vec::with_capacity(64);
        c.extend_from_slice(&[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x74, 0x00]);
        let j = c.len() - 1;
        c.extend_from_slice(&vmov);
        c.extend_from_slice(&abs_jmp(base + cont));
        let nb = c.len();
        c.extend_from_slice(&vxor);
        c.extend_from_slice(&abs_jmp(base + cont));
        patch_rel8(&mut c, j, nb);
        c
    };
    let mut root_chk = Vec::with_capacity(64);
    root_chk.extend_from_slice(&[0x84, 0xC0, 0x75, 0x00, 0x4D, 0x85, 0xF6, 0x74, 0x00, 0x49, 0x83, 0xBE, 0x28, 0x09, 0x00, 0x00, 0x00, 0x74, 0x00]);
    root_chk.extend_from_slice(&abs_jmp(base + db::LEG_IK_ANCHORS[8].0 + db::LEG_IK_ANCHORS[8].1.len()));
    let rfb = root_chk.len();
    root_chk.extend_from_slice(&abs_jmp(base + db::LEG_IK_FALLBACKS[4]));
    patch_rel8(&mut root_chk, 3, rfb);
    patch_rel8(&mut root_chk, 8, rfb);
    patch_rel8(&mut root_chk, 18, rfb);

    let r_cont = db::LEG_IK_ANCHORS[9].0 + db::LEG_IK_ANCHORS[9].1.len();
    let mut root_dr = Vec::with_capacity(64);
    root_dr.extend_from_slice(&[0x49, 0x8B, 0x86, 0x28, 0x09, 0x00, 0x00, 0xC5, 0xF8, 0x59, 0xC6, 0x48, 0x85, 0xC0, 0x74, 0x00]);
    let rdj = root_dr.len() - 1;
    root_dr.extend_from_slice(&[0xC4, 0xE2, 0x79, 0x18, 0x48, 0x28, 0xC5, 0xF8, 0x5C, 0xC9, 0xC4, 0xE3, 0x79, 0x0C, 0xF9, 0x04]);
    root_dr.extend_from_slice(&abs_jmp(base + r_cont));
    let rdnb = root_dr.len();
    root_dr.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xF8]);
    root_dr.extend_from_slice(&abs_jmp(base + r_cont));
    patch_rel8(&mut root_dr, rdj, rdnb);

    let mut cz = Vec::with_capacity(64);
    cz.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00, 0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x74, 0x00, 0xC5, 0xC1, 0xC6, 0xC7, 0x01, 0xC5, 0xFA, 0x58, 0x40, 0x28]);
    cz.extend_from_slice(&abs_jmp(base + db::LEG_IK_CONTACT_Z_INSERT_AT));
    let czs = cz.len();
    cz.extend_from_slice(&abs_jmp(base + db::LEG_IK_CONTACT_Z_SKIP));
    patch_rel8(&mut cz, 4, czs);
    patch_rel8(&mut cz, 16, czs);

    let a = &db::LEG_IK_ANCHORS;
    let f = &db::LEG_IK_FALLBACKS;
    let patches = [
        (a[0].0, a[0].1, state_chk(0x46, a[0].0 + a[0].1.len(), f[0])),
        (a[1].0, a[1].1, pelvis_dr([0xC4, 0xE2, 0x49, 0xAB, 0xC8], a[1].0 + a[1].1.len())),
        (a[2].0, a[2].1, state_chk(0x47, a[2].0 + a[2].1.len(), f[1])),
        (a[3].0, a[3].1, foot_dr([0xC5, 0x7A, 0x10, 0x58, 0x28], [0xC4, 0x41, 0x20, 0x57, 0xDB], a[3].0 + a[3].1.len())),
        (a[4].0, a[4].1, state_chk(0x46, a[4].0 + a[4].1.len(), f[2])),
        (a[5].0, a[5].1, pelvis_dr([0xC4, 0xE2, 0x41, 0xAB, 0xC8], a[5].0 + a[5].1.len())),
        (a[6].0, a[6].1, state_chk(0x47, a[6].0 + a[6].1.len(), f[3])),
        (a[7].0, a[7].1, foot_dr([0xC5, 0x7A, 0x10, 0x50, 0x28], [0xC4, 0x41, 0x28, 0x57, 0xD2], a[7].0 + a[7].1.len())),
        (a[8].0, a[8].1, root_chk),
        (a[9].0, a[9].1, root_dr),
        (a[10].0, a[10].1, cz),
    ];
    let mut placed = 0usize;
    for &(rva, old, ref stub) in &patches {
        if let Err(e) = unsafe { jump_stub(base + rva, old, stub) } {
            tracing::warn!("w22: leg_ik_bound failed at {rva:#x} ({e}); rolling back");
            for &(pr, po, _) in patches[..placed].iter().rev() {
                unsafe { restore_bytes(base + pr, po) };
            }
            return;
        }
        placed += 1;
    }
    tracing::info!("w22: W22A-8(a) leg_ik_bound guards placed (11/11)");
}

// ---------------------------------------------------------------------------
// 11. `skeleton_bone_lookup` (`W22A-8(b)`, `L1-pengvin skeleton_bone_lookup.rs`)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn install_skeleton_bone_lookup(base: usize, size: usize) {
    if !switch_on("LARP_SKEL_BONE_GUARD") || !anchors_match(base, size, &db::SKEL_ANCHORS) {
        return;
    }
    let mut s1 = Vec::with_capacity(64);
    s1.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00, 0x48, 0x83, 0xBC, 0x24, 0x80, 0x00, 0x00, 0x00, 0x00, 0x74, 0x00]);
    s1.extend_from_slice(db::SKEL_ANCHORS[0].1);
    s1.extend_from_slice(&abs_jmp(base + db::SKEL_ENTITY_CONT_AT));
    let sk1 = s1.len();
    s1.extend_from_slice(&abs_jmp(base + db::SKEL_SKIP_TARGET_AT));
    patch_rel8(&mut s1, 4, sk1);
    patch_rel8(&mut s1, 15, sk1);

    let mut s2 = Vec::with_capacity(144);
    let mut skips = Vec::with_capacity(8);
    s2.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00]);
    skips.push(s2.len() - 1);
    s2.extend_from_slice(&[0x8B, 0x54, 0x24, 0x74, 0x44, 0x8B, 0x88, 0xD4, 0x01, 0x00, 0x00, 0x45, 0x85, 0xC9, 0x7E, 0x00]);
    skips.push(s2.len() - 1);
    s2.extend_from_slice(&[0x44, 0x39, 0xCA, 0x73, 0x00]);
    skips.push(s2.len() - 1);
    s2.extend_from_slice(&[0x44, 0x8B, 0x50, 0x14, 0x45, 0x85, 0xD2, 0x7E, 0x00]);
    skips.push(s2.len() - 1);
    s2.extend_from_slice(&[0x41, 0x83, 0xFA, 48, 0x77, 0x00]);
    skips.push(s2.len() - 1);
    s2.extend_from_slice(&[0x45, 0x31, 0xC9]);
    let cloop = s2.len();
    s2.extend_from_slice(&[0x4E, 0x8B, 0x5C, 0xC8, 0x18, 0x4D, 0x85, 0xDB, 0x74, 0x00]);
    skips.push(s2.len() - 1);
    s2.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x4B, 0x6C, 0x39, 0xCA, 0x72, 0x00]);
    let jbf = s2.len() - 1;
    s2.extend_from_slice(&[0x29, 0xCA, 0x41, 0xFF, 0xC1, 0x45, 0x39, 0xD1, 0x72, 0x00]);
    let jbl = s2.len() - 1;
    s2.extend_from_slice(&[0xEB, 0x00]);
    skips.push(s2.len() - 1);
    let found = s2.len();
    s2.extend_from_slice(&[0x49, 0x8B, 0x4B, 0x28, 0x48, 0x85, 0xC9, 0x74, 0x00]);
    skips.push(s2.len() - 1);
    s2.extend_from_slice(&[0x48, 0x63, 0xD2, 0x48, 0x8D, 0x14, 0x92, 0x48, 0xC1, 0xE2, 0x04, 0x8B, 0x4C, 0x11, 0x1C]);
    s2.extend_from_slice(&abs_jmp(base + db::SKEL_BONE_CONT_AT));
    let sk2 = s2.len();
    s2.extend_from_slice(&abs_jmp(base + db::SKEL_SKIP_TARGET_AT));
    patch_rel8(&mut s2, jbf, found);
    patch_rel8(&mut s2, jbl, cloop);
    for p in skips {
        patch_rel8(&mut s2, p, sk2);
    }

    let mut s3 = Vec::with_capacity(48);
    s3.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00]);
    s3.extend_from_slice(db::SKEL_ANCHORS[6].1);
    s3.extend_from_slice(&abs_jmp(base + db::SKEL_B_CONT_AT));
    let sk3 = s3.len();
    s3.extend_from_slice(&abs_jmp(base + db::SKEL_SKIP_TARGET_AT));
    patch_rel8(&mut s3, 4, sk3);

    let sites = [
        (db::SKEL_ENTITY_GUARD_AT, db::SKEL_ANCHORS[0].1, s1),
        (db::SKEL_BONE_LOOKUP_AT, db::SKEL_ANCHORS[3].1, s2),
        (db::SKEL_B_GUARD_AT, db::SKEL_ANCHORS[6].1, s3),
    ];
    let mut placed = 0usize;
    for &(rva, old, ref stub) in &sites {
        if let Err(e) = unsafe { jump_stub(base + rva, old, stub) } {
            tracing::warn!("w22: skeleton_bone_lookup failed at {rva:#x} ({e}); rolling back");
            for &(pr, po, _) in sites[..placed].iter().rev() {
                unsafe { restore_bytes(base + pr, po) };
            }
            return;
        }
        placed += 1;
    }
    tracing::info!("w22: W22A-8(b) skeleton_bone_lookup guards placed (3/3)");
}

// ---------------------------------------------------------------------------
// 12. `script_shutdown_gc` (`W22A-8(c)`, `L1-pengvin script_shutdown_gc.rs`)
// ---------------------------------------------------------------------------

static GC_DRAIN_FN: AtomicUsize = AtomicUsize::new(0);
static GC_SHUTDOWN_FN: AtomicUsize = AtomicUsize::new(0);

extern "win64" fn drain_session_gc() -> u8 {
    let drain = GC_DRAIN_FN.load(Ordering::Acquire);
    if drain != 0 {
        // SAFETY: verified retail async-callback drainer called after script threads end.
        unsafe { std::mem::transmute::<usize, unsafe extern "win64" fn()>(drain)() };
    }
    let gc = GC_SHUTDOWN_FN.load(Ordering::Acquire);
    if gc == 0 {
        return 0;
    }
    // SAFETY: verified retail `ShutdownGC()`.
    let shutdown_gc: unsafe extern "win64" fn() -> u8 = unsafe { std::mem::transmute(gc) };
    let mut passes = 0u32;
    let mut last = 0u8;
    while passes < 64 {
        passes += 1;
        last = unsafe { shutdown_gc() };
        if last == 0 {
            break;
        }
    }
    if passes > 1 {
        tracing::info!(passes, last, "w22: script_shutdown_gc drained multi-pass finalizers");
    }
    last
}

fn install_script_shutdown_gc(base: usize, size: usize) {
    if !switch_on("LARP_SHUTDOWN_GC_DRAIN") || !anchors_match(base, size, &db::GC_ANCHORS) {
        return;
    }
    GC_DRAIN_FN.store(base + db::GC_DRAIN_ASYNC_RVA, Ordering::Release);
    GC_SHUTDOWN_FN.store(base + db::GC_SHUTDOWN_RVA, Ordering::Release);
    // SAFETY: verified retail `call rel32` before title threads start.
    match unsafe {
        larp_loader::call_site(
            base + db::GC_CALL_RVA,
            &db::GC_CALL_BYTES,
            drain_session_gc as *const () as usize,
        )
    } {
        Ok(()) => tracing::info!("w22: W22A-8(c) script_shutdown_gc multi-pass drain placed"),
        Err(e) => tracing::warn!("w22: script_shutdown_gc skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 13. `map_types` (`W22A-8(d)`, honors doubled reserve capacity from `poolfix.rs:447`)
// ---------------------------------------------------------------------------

static MAP_TYPES_BASE: AtomicUsize = AtomicUsize::new(0);
static MAP_TYPES_ORIG: AtomicUsize = AtomicUsize::new(0);

extern "win64" fn map_types_fits(store: usize, file: u32) -> u8 {
    unsafe {
        let kept = AtomicU32::from_ptr((store + 0xDC) as *mut u32);
        let counted = kept.load(Ordering::Acquire) != 0;
        let orig: unsafe extern "win64" fn(usize, u32) -> u8 =
            std::mem::transmute(MAP_TYPES_ORIG.load(Ordering::Acquire));
        if orig(store, file) == 0 {
            return 0;
        }
        if counted && kept.load(Ordering::Acquire) != 0 {
            return 1;
        }
        let base = MAP_TYPES_BASE.load(Ordering::Relaxed);
        let global_index: unsafe extern "win64" fn(u32, *mut u32, u32) -> *mut u32 =
            std::mem::transmute(base + db::MAP_TYPES_GLOBAL_INDEX_RVA);
        let placed: unsafe extern "win64" fn(*mut [usize; 19], u32) =
            std::mem::transmute(base + db::MAP_TYPES_PLACED_RVA);
        let find: unsafe extern "win64" fn(u64, *mut u32, u8) -> usize =
            std::mem::transmute(base + db::MAP_TYPES_FIND_RVA);
        let mut index = 0u32;
        global_index(((store + 0x08) as *const u32).read(), &mut index, file);
        let mut resource = [0usize; 19];
        placed(&mut resource, index);
        let contents = resource[2];
        let types = ((contents + 0x18) as *const *const usize).read();
        let count = ((contents + 0x20) as *const u16).read();
        let new = (0..usize::from(count))
            .filter(|&at| find(((types.add(at).read() + 0x08) as *const u64).read(), std::ptr::null_mut(), 1) == 0)
            .count() as u32;
        let admitted = AtomicU32::from_ptr((store + 0xE0) as *mut u32);
        let before = admitted.fetch_add(new, Ordering::AcqRel);
        // Reads live reserve capacity dynamically (honors `poolfix.rs:447` doubling at `MAP_TYPES_RESERVE_RVA`).
        let reserve = ((base + db::MAP_TYPES_RESERVE_RVA) as *const usize).read();
        let cap = ((reserve + 0x0C) as *const u32).read();
        let used = AtomicU32::from_ptr((reserve + 0x10) as *mut u32).load(Ordering::Acquire);
        if u64::from(used) + u64::from(before) + u64::from(new) <= u64::from(cap) {
            return 1;
        }
        admitted.fetch_sub(new, Ordering::AcqRel);
        AtomicU8::from_ptr((store + 0xE4) as *mut u8).store(1, Ordering::Release);
        0
    }
}

fn install_map_types(base: usize, size: usize) {
    if !switch_on("LARP_MAP_TYPES_GUARD")
        || !holds(base, size, db::MAP_TYPES_FITS_RVA, &db::MAP_TYPES_FITS_CODE)
        || !holds(base, size, db::MAP_TYPES_FIND_RVA, &db::MAP_TYPES_FIND_CODE)
        || db::MAP_TYPES_RESERVE_RVA.checked_add(8).is_none_or(|e| e > size)
    {
        return;
    }
    MAP_TYPES_BASE.store(base, Ordering::Relaxed);
    // SAFETY: exact retail function bytes verified before title threads start.
    match unsafe {
        larp_loader::detour(
            base + db::MAP_TYPES_FITS_RVA,
            &db::MAP_TYPES_FITS_CODE[..db::MAP_TYPES_FITS_ENTRY],
            &[],
            map_types_fits as *const () as usize,
            &MAP_TYPES_ORIG,
        )
    } {
        Ok(()) => tracing::info!("w22: W22A-8(d) map_types reserve guard placed (honors poolfix)"),
        Err(e) => tracing::warn!("w22: map_types skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 14. `shadow_by_drawing` (`NS3-3.2` / `WL3-M1`, default ON; `LARP_SHADOW_BY_DRAWING=0` disables)
// ---------------------------------------------------------------------------

const SHADOW_RANGE_NEW: [u8; 32] = [
    0x75, 0x11, 0x41, 0xC7, 0x47, 0x12, 0x00, 0x00, 0x21, 0x00, 0x66, 0x41, 0xC7, 0x47, 0x16, 0x00,
    0x10, 0xEB, 0x0D, 0x41, 0x83, 0x4F, 0x12, 0xFF, 0x66, 0x41, 0x83, 0x4F, 0x16, 0xFF, 0x66, 0x90,
];
const SHADOW_SWITCH_NEW: [u8; 7] = [0xC6, 0x05, 0xF8, 0xFC, 0x7D, 0x07, 0x00];

fn parse_shadow_by_drawing_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn exact_symbol_bytes(db: &TitleDb, id: SymbolId) -> Option<(usize, Vec<u8>)> {
    let entry = db.get(id)?;
    let mut old = Vec::with_capacity(entry.prologue_mask.len());
    for byte in entry.prologue_mask {
        match *byte {
            larp_loader::larp_titledb::PrologueByte::Exact(b) => old.push(b),
            _ => return None,
        }
    }
    Some((entry.rva as usize, old))
}

fn shadow_by_drawing_symbol_bytes(
    db: &TitleDb,
    id: SymbolId,
) -> Option<(usize, Vec<u8>)> {
    exact_symbol_bytes(db, id)
}

#[cfg(windows)]
fn install_shadow_by_drawing(base: usize, size: usize) {
    let raw = std::env::var("LARP_SHADOW_BY_DRAWING").ok();
    if !parse_shadow_by_drawing_enabled(raw.as_deref()) {
        return;
    }
    let db = TitleDb::retail_1_0_2_1();
    let (Some((range_rva, range_old)), Some((switch_rva, switch_old))) = (
        shadow_by_drawing_symbol_bytes(db, SymbolId::ShadowByDrawingRange),
        shadow_by_drawing_symbol_bytes(db, SymbolId::ShadowByDrawingSwitch),
    ) else {
        tracing::warn!("w22: WL3-M1 shadow_by_drawing titledb entries unavailable");
        return;
    };
    if range_old.len() != SHADOW_RANGE_NEW.len()
        || switch_old.len() != SHADOW_SWITCH_NEW.len()
        || !holds(base, size, range_rva, &range_old)
        || !holds(base, size, switch_rva, &switch_old)
    {
        tracing::warn!(
            range_rva = format_args!("{range_rva:#x}"),
            switch_rva = format_args!("{switch_rva:#x}"),
            "w22: WL3-M1 shadow_by_drawing bytes mismatch; skipped"
        );
        return;
    }
    // SAFETY: exact retail sites verified inside mapped image before title threads start.
    match unsafe {
        patch_group(
            "shadow_by_drawing",
            &[
                (base + range_rva, &SHADOW_RANGE_NEW),
                (base + switch_rva, &SHADOW_SWITCH_NEW),
            ],
        )
    } {
        Ok(()) => tracing::info!(
            range_rva = format_args!("{range_rva:#x}"),
            switch_rva = format_args!("{switch_rva:#x}"),
            "w22: NS3-3.2 WL3-M1 shadow_by_drawing active (default ON; LARP_SHADOW_BY_DRAWING=0 disables)"
        ),
        Err(e) => tracing::warn!("w22: WL3-M1 shadow_by_drawing skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 15. `world_object_pool` (`NS3-8.1`, `09-darner bc59b57d`: 1,500 -> 3,000)
// ---------------------------------------------------------------------------

const fn mov_eax_imm32(val: u32) -> [u8; 5] {
    let le = val.to_le_bytes();
    [0xB8, le[0], le[1], le[2], le[3]]
}

fn install_world_object_pool(base: usize, size: usize) {
    let db = TitleDb::retail_1_0_2_1();
    let Some((rva, old)) = exact_symbol_bytes(db, SymbolId::WorldObjectPoolCap) else {
        tracing::warn!("w22: NS3-8.1 world_object_pool titledb entry unavailable");
        return;
    };
    let new = mov_eax_imm32(ns3_81::WORLD_OBJECT_POOL_NEW_CAP);
    if old.len() != new.len() || !holds(base, size, rva, &old) {
        tracing::warn!(
            rva = format_args!("{rva:#x}"),
            "w22: NS3-8.1 world_object_pool bytes mismatch; skipped"
        );
        return;
    }
    // SAFETY: exact verified retail init call replaced before title threads start.
    match unsafe { larp_loader::patch(base + rva, &old, &new) } {
        Ok(()) => tracing::info!(
            rva = format_args!("{rva:#x}"),
            old_cap = ns3_81::WORLD_OBJECT_POOL_OLD_CAP,
            new_cap = ns3_81::WORLD_OBJECT_POOL_NEW_CAP,
            "w22: NS3-8.1 world_object_pool expanded"
        ),
        Err(e) => tracing::warn!("w22: NS3-8.1 world_object_pool skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 16. `shared_shader_keep` (`NS3-8.1`, `131-charlatan d77cc08` / Darner `aa6a3bd0`)
// ---------------------------------------------------------------------------

fn patch_shared_shader_skip(old: &[u8]) -> Option<Vec<u8>> {
    if old.len() != 21 {
        return None;
    }
    let mut patched = old.to_vec();
    patched[0] = 0xEB;
    patched[1] = (old.len() - 2) as u8;
    patched[2] = 0x90;
    Some(patched)
}

fn install_shared_shader_keep(base: usize, size: usize) {
    let db = TitleDb::retail_1_0_2_1();
    let Some((rva, old)) = exact_symbol_bytes(db, SymbolId::SharedShaderFree) else {
        tracing::warn!("w22: NS3-8.1 shared_shader_keep titledb entry unavailable");
        return;
    };
    let Some(new) = patch_shared_shader_skip(&old) else {
        tracing::warn!("w22: NS3-8.1 shared_shader_keep unexpected mask length");
        return;
    };
    if !holds(base, size, rva, &old) {
        tracing::warn!(
            rva = format_args!("{rva:#x}"),
            "w22: NS3-8.1 shared_shader_keep bytes mismatch; skipped"
        );
        return;
    }
    // SAFETY: exact 21-byte dtor+free sequence verified before title threads start.
    match unsafe { larp_loader::patch(base + rva, &old, &new) } {
        Ok(()) => tracing::info!(
            rva = format_args!("{rva:#x}"),
            "w22: NS3-8.1 shared_shader_keep installed (fixes +0x5387667 UAF)"
        ),
        Err(e) => tracing::warn!("w22: NS3-8.1 shared_shader_keep skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 17. `request_null_guard` (`NS3-8.1`, `131-charlatan d77cc08` / Darner `aa6a3bd0`)
// ---------------------------------------------------------------------------

// `mov rax, [rdi+0x10]; imul r12, rbp, -1; dec rax; js +4; cmp byte [rax+0x29], 0; js +0x10d; nop`
// All three incoming edges set `rbp = 0x1_0000_0000` (giving `r12 = 0xFFFF_FFFF_0000_0000`),
// and `rax` is dead at both the fallthrough and skip destinations.
const REQUEST_NULL_GUARD_NEW: [u8; 24] = [
    0x48, 0x8B, 0x47, 0x10, 0x4C, 0x6B, 0xE5, 0xFF, 0x48, 0xFF, 0xC8, 0x78, 0x04, 0x80, 0x78, 0x29,
    0x00, 0x0F, 0x88, 0x0D, 0x01, 0x00, 0x00, 0x90,
];

fn install_request_null_guard(base: usize, size: usize) {
    let db = TitleDb::retail_1_0_2_1();
    let Some((rva, old)) = exact_symbol_bytes(db, SymbolId::RequestNullCheck) else {
        tracing::warn!("w22: NS3-8.1 request_null_guard titledb entry unavailable");
        return;
    };
    if old.len() != REQUEST_NULL_GUARD_NEW.len() || !holds(base, size, rva, &old) {
        tracing::warn!(
            rva = format_args!("{rva:#x}"),
            "w22: NS3-8.1 request_null_guard bytes mismatch; skipped"
        );
        return;
    }
    // SAFETY: exact 24-byte retail check verified before title threads start.
    match unsafe { larp_loader::patch(base + rva, &old, &REQUEST_NULL_GUARD_NEW) } {
        Ok(()) => tracing::info!(
            rva = format_args!("{rva:#x}"),
            "w22: NS3-8.1 request_null_guard installed (fixes +0x1EC8C3D)"
        ),
        Err(e) => tracing::warn!("w22: NS3-8.1 request_null_guard skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 18. `tree_billboard_dist` (`NS3-8.1` clean-room, High/Ultra billboard scale -> 1.0)
// ---------------------------------------------------------------------------

fn tree_billboard_replacement() -> [u8; 8] {
    let med = 1.0f32.to_le_bytes();
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&med);
    out[4..8].copy_from_slice(&med);
    out
}

fn install_tree_billboard_dist(base: usize, size: usize) {
    let db = TitleDb::retail_1_0_2_1();
    let Some((rva, old)) = exact_symbol_bytes(db, SymbolId::TreeBillboardDist) else {
        tracing::warn!("w22: NS3-8.1 tree_billboard_dist titledb entry unavailable");
        return;
    };
    let new = tree_billboard_replacement();
    if old.len() != new.len() || !holds(base, size, rva, &old) {
        tracing::warn!(
            rva = format_args!("{rva:#x}"),
            "w22: NS3-8.1 tree_billboard_dist bytes mismatch; skipped"
        );
        return;
    }
    // SAFETY: verified `.rdata` `[1.5f32, 2.0f32]` table pair before title threads start.
    match unsafe { larp_loader::patch(base + rva, &old, &new) } {
        Ok(()) => tracing::info!(
            rva = format_args!("{rva:#x}"),
            "w22: NS3-8.1 tree_billboard_dist clamped High/Ultra to Medium (1.0)"
        ),
        Err(e) => tracing::warn!("w22: NS3-8.1 tree_billboard_dist skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 19. `countdown_remainder` (`NS3-8.1` clean-room, `mov [rcx+0x10], eax`)
// ---------------------------------------------------------------------------

const COUNTDOWN_STORE_EAX: [u8; 3] = [0x89, 0x41, 0x10];

fn install_countdown_remainder(base: usize, size: usize) {
    let db = TitleDb::retail_1_0_2_1();
    let (Some((step_rva, step_old)), Some((store_rva, store_old))) = (
        exact_symbol_bytes(db, SymbolId::CountdownStep),
        exact_symbol_bytes(db, SymbolId::CountdownStoreMs),
    ) else {
        tracing::warn!("w22: NS3-8.1 countdown_remainder titledb entries unavailable");
        return;
    };
    if store_old.len() != COUNTDOWN_STORE_EAX.len()
        || !holds(base, size, step_rva, &step_old)
        || !holds(base, size, ns3_81::COUNTDOWN_SUM_MS_RVA, &ns3_81::COUNTDOWN_SUM_MS_BYTES)
        || !holds(base, size, ns3_81::COUNTDOWN_FRAME_MS_RVA, &ns3_81::COUNTDOWN_FRAME_MS_BYTES)
        || !holds(base, size, store_rva, &store_old)
    {
        tracing::warn!(
            store_rva = format_args!("{store_rva:#x}"),
            "w22: NS3-8.1 countdown_remainder bytes mismatch; skipped"
        );
        return;
    }
    // SAFETY: exact function entry, both conversion ops, and store verified before title runs.
    match unsafe { larp_loader::patch(base + store_rva, &store_old, &COUNTDOWN_STORE_EAX) } {
        Ok(()) => tracing::info!(
            store_rva = format_args!("{store_rva:#x}"),
            "w22: NS3-8.1 countdown_remainder installed (cumulative ms)"
        ),
        Err(e) => tracing::warn!("w22: NS3-8.1 countdown_remainder skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 20. `save_wait_floor` (`NS3-8.1` clean-room, 3.3 s wall-clock floor)
// ---------------------------------------------------------------------------

const MAX_TRACKED_SAVES: usize = 8;

struct SaveRequestWindow {
    request_addr: usize,
    deadline_frame: u32,
    started_at: Instant,
    polls: u32,
}

struct SaveWaitTracker {
    entries: Vec<SaveRequestWindow>,
}

impl SaveWaitTracker {
    const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    fn record_and_should_wait(
        &mut self,
        request_addr: usize,
        deadline_frame: u32,
        now: Instant,
        floor: Duration,
    ) -> (bool, u32) {
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|e| e.request_addr == request_addr && e.deadline_frame == deadline_frame)
        {
            slot.polls = slot.polls.saturating_add(1);
            return (now.saturating_duration_since(slot.started_at) < floor, slot.polls);
        }
        if self.entries.len() >= MAX_TRACKED_SAVES
            && let Some((oldest_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.started_at)
        {
            self.entries.swap_remove(oldest_idx);
        }
        self.entries.push(SaveRequestWindow {
            request_addr,
            deadline_frame,
            started_at: now,
            polls: 1,
        });
        (Duration::ZERO < floor, 1)
    }
}

#[cfg(windows)]
static SAVE_TIMEOUT_ORIG: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static SAVE_WAIT_TRACKER: LazyLock<Mutex<SaveWaitTracker>> =
    LazyLock::new(|| Mutex::new(SaveWaitTracker::new()));

#[cfg(windows)]
extern "win64" fn save_timeout_with_floor(request: *const [u32; 2]) -> u8 {
    if !request.is_null() {
        // SAFETY: retail callers pass a readable `[u32; 2]` request header (`[+4]` deadline frame).
        let deadline_frame = unsafe { (*request)[1] };
        if deadline_frame != 0 {
            let (keep_waiting, polls) = SAVE_WAIT_TRACKER
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_and_should_wait(
                    request as usize,
                    deadline_frame,
                    Instant::now(),
                    Duration::from_millis(ns3_81::SAVE_WAIT_FLOOR_MS),
                );
            if keep_waiting {
                if polls == 101 {
                    tracing::info!(
                        floor_ms = ns3_81::SAVE_WAIT_FLOOR_MS,
                        "w22: NS3-8.1 save_wait_floor extending wait past 100 frames"
                    );
                }
                return 0;
            }
        }
    }
    let orig = SAVE_TIMEOUT_ORIG.load(Ordering::Acquire);
    if orig == 0 {
        return 0;
    }
    // SAFETY: verified retail `SaveTimeoutCheck` entry stored before patching call sites.
    let func: unsafe extern "win64" fn(*const [u32; 2]) -> u8 = unsafe { std::mem::transmute(orig) };
    let expired = unsafe { func(request) };
    if expired != 0 {
        tracing::warn!(
            floor_ms = ns3_81::SAVE_WAIT_FLOOR_MS,
            "w22: NS3-8.1 save_wait_floor save memory wait expired after floor"
        );
    }
    expired
}

#[cfg(windows)]
fn install_save_wait_floor(base: usize, size: usize) {
    let db = TitleDb::retail_1_0_2_1();
    let Some((fn_rva, fn_old)) = exact_symbol_bytes(db, SymbolId::SaveTimeoutCheck) else {
        tracing::warn!("w22: NS3-8.1 save_wait_floor missing SaveTimeoutCheck entry");
        return;
    };
    if !holds(base, size, fn_rva, &fn_old) {
        tracing::warn!(
            fn_rva = format_args!("{fn_rva:#x}"),
            "w22: NS3-8.1 save_wait_floor target prologue mismatch; skipped"
        );
        return;
    }
    let mut calls: Vec<(usize, [u8; 5])> = Vec::with_capacity(3);
    for id in [
        SymbolId::SaveWaitCall0,
        SymbolId::SaveWaitCall1,
        SymbolId::SaveWaitCall2,
    ] {
        let Some((rva, old)) = exact_symbol_bytes(db, id) else {
            tracing::warn!("w22: NS3-8.1 save_wait_floor missing entry for {id:?}");
            return;
        };
        let Ok(old5): Result<[u8; 5], _> = old.as_slice().try_into() else {
            tracing::warn!("w22: NS3-8.1 save_wait_floor invalid call length for {id:?}");
            return;
        };
        if !holds(base, size, rva, &old5) || old5[0] != 0xE8 {
            tracing::warn!(
                rva = format_args!("{rva:#x}"),
                "w22: NS3-8.1 save_wait_floor call bytes mismatch; skipped"
            );
            return;
        }
        let disp = i32::from_le_bytes([old5[1], old5[2], old5[3], old5[4]]);
        let target = (rva + 5).wrapping_add_signed(disp as isize);
        if target != fn_rva {
            tracing::warn!(
                rva = format_args!("{rva:#x}"),
                target = format_args!("{target:#x}"),
                "w22: NS3-8.1 save_wait_floor call target mismatch; skipped"
            );
            return;
        }
        calls.push((rva, old5));
    }
    SAVE_TIMEOUT_ORIG.store(base + fn_rva, Ordering::Release);
    let mut applied: Vec<(usize, [u8; 5])> = Vec::with_capacity(calls.len());
    for &(rva, old5) in &calls {
        // SAFETY: exact 5-byte `call rel32` verified before title threads start.
        if let Err(e) = unsafe {
            larp_loader::call_site(base + rva, &old5, save_timeout_with_floor as *const () as usize)
        } {
            tracing::warn!("w22: NS3-8.1 save_wait_floor failed at {rva:#x} ({e}); rolling back");
            for &(prev_rva, prev_old) in applied.iter().rev() {
                unsafe { restore_bytes(base + prev_rva, &prev_old) };
            }
            return;
        }
        applied.push((rva, old5));
    }
    tracing::info!(
        sites = applied.len(),
        floor_ms = ns3_81::SAVE_WAIT_FLOOR_MS,
        "w22: NS3-8.1 save_wait_floor installed"
    );
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Installs all verified Wave 8.1-B `B2a` and `NS3-8.1` retail `1.0.2.1` crash guards and fixes.
/// Safe to call on any build: non-retail hashes and mismatched bytes fail closed cleanly.
pub fn install(blake3_hex: &str, base: usize, size: usize) {
    if !BuildId::RETAIL_1_0_2_1.matches_hex(blake3_hex) || base == 0 || size == 0 {
        return;
    }
    install_first_move(base, size);
    #[cfg(windows)]
    {
        install_photo_flash(base, size);
        install_ccd_pair_lookup(base, size);
        install_async_job_pool(base, size);
        install_vehicle_lod_distances(base, size);
        install_task_delete_sync(base, size);
        install_world_clear_sync(base, size);
        install_secmo_colliders(base, size);
        install_leg_ik_bound(base, size);
        install_skeleton_bone_lookup(base, size);
        install_shadow_by_drawing(base, size);
        install_save_wait_floor(base, size);
    }
    install_script_shutdown_gc(base, size);
    install_map_types(base, size);
    install_world_object_pool(base, size);
    install_shared_shader_keep(base, size);
    install_request_null_guard(base, size);
    install_tree_billboard_dist(base, size);
    install_countdown_remainder(base, size);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vehicle_lod_compaction_keeps_most_recent_unique_entries_within_cap() {
        let mut entries = vec![[0u8; VEH_ENTRY_STRIDE]; 60];
        for (i, e) in entries.iter_mut().enumerate() {
            e[0] = (i % 10) as u8;
            e[25] = i as u8; // padding byte ignored by 21-byte key
        }
        let max = max_before_append(6);
        assert_eq!(max, 34);
        let kept = compact_extra_entries(&mut entries, max);
        assert_eq!(kept, 10);
        assert_eq!(entries[9][25], 59); // newest duplicate retained
    }

    #[test]
    fn task_delete_gate_requires_all_four_subsystems_idle() {
        let mut s = TdGateState::default();
        assert!(s.allows_immediate());
        s.dag_holds = 1;
        assert!(!s.allows_immediate());
        s.ped_ai_phase0 = true;
        s.dag_holds = 0;
        assert!(!s.allows_immediate());
        s.sim_dag_disable = true;
        s.ped_ai_phase0 = false;
        assert!(!s.allows_immediate());
        s.scoped_holds = 1;
        s.sim_dag_disable = false;
        assert!(!s.allows_immediate());
        s.scoped_holds = 0;
        assert!(s.allows_immediate());
    }

    #[test]
    fn shadow_by_drawing_flag_and_titledb_patch_lengths() {
        assert!(parse_shadow_by_drawing_enabled(None));
        assert!(parse_shadow_by_drawing_enabled(Some("")));
        assert!(parse_shadow_by_drawing_enabled(Some("1")));
        assert!(parse_shadow_by_drawing_enabled(Some("ON")));
        assert!(parse_shadow_by_drawing_enabled(Some("true")));
        assert!(!parse_shadow_by_drawing_enabled(Some("0")));
        assert!(!parse_shadow_by_drawing_enabled(Some(" 0 ")));
        assert!(!parse_shadow_by_drawing_enabled(Some("off")));
        assert!(!parse_shadow_by_drawing_enabled(Some("OFF")));
        assert!(!parse_shadow_by_drawing_enabled(Some("false")));
        assert!(!parse_shadow_by_drawing_enabled(Some("no")));
        let db = TitleDb::retail_1_0_2_1();
        let (range_rva, range_old) =
            shadow_by_drawing_symbol_bytes(db, SymbolId::ShadowByDrawingRange)
                .expect("ShadowByDrawingRange exact mask");
        let (switch_rva, switch_old) =
            shadow_by_drawing_symbol_bytes(db, SymbolId::ShadowByDrawingSwitch)
                .expect("ShadowByDrawingSwitch exact mask");
        assert!(range_rva > 0 && switch_rva > 0);
        assert_eq!(range_old.len(), SHADOW_RANGE_NEW.len());
        assert_eq!(switch_old.len(), SHADOW_SWITCH_NEW.len());
        // Preserve RIP-relative displacement of the shadow switch store byte.
        assert_eq!(&switch_old[3..7], &SHADOW_SWITCH_NEW[2..6]);
        assert_eq!(SHADOW_SWITCH_NEW[6], 0x00);
    }

    #[test]
    fn ns3_81_patch_transforms_and_titledb_masks_match() {
        let db = TitleDb::retail_1_0_2_1();

        // 1. World-object pool `mov eax, 3000`.
        let (_, pool_old) =
            exact_symbol_bytes(db, SymbolId::WorldObjectPoolCap).expect("pool exact mask");
        let pool_new = mov_eax_imm32(ns3_81::WORLD_OBJECT_POOL_NEW_CAP);
        assert_eq!(pool_old.len(), pool_new.len());
        assert_eq!(pool_new, [0xB8, 0xB8, 0x0B, 0x00, 0x00]);

        // 2. Shared shader free skip jumps straight past the 21-byte block.
        let (_, sh_old) =
            exact_symbol_bytes(db, SymbolId::SharedShaderFree).expect("shader exact mask");
        let sh_new = patch_shared_shader_skip(&sh_old).expect("21B skip transform");
        assert_eq!(sh_new.len(), sh_old.len());
        assert_eq!((sh_new[0], 2 + usize::from(sh_new[1]), sh_new[2]), (0xEB, 21, 0x90));
        assert_eq!(&sh_new[3..], &sh_old[3..]);
        assert!(patch_shared_shader_skip(&[0u8; 20]).is_none());

        // 3. Request null guard keeps identical 24B span and skip destination.
        let (req_rva, req_old) =
            exact_symbol_bytes(db, SymbolId::RequestNullCheck).expect("request exact mask");
        assert_eq!(req_old.len(), REQUEST_NULL_GUARD_NEW.len());
        assert_eq!(&REQUEST_NULL_GUARD_NEW[..4], &req_old[..4]);
        let old_disp = i32::from_le_bytes(req_old[20..24].try_into().unwrap());
        let new_disp = i32::from_le_bytes(REQUEST_NULL_GUARD_NEW[19..23].try_into().unwrap());
        assert_eq!(
            (req_rva + 24).wrapping_add_signed(old_disp as isize),
            (req_rva + 23).wrapping_add_signed(new_disp as isize)
        );
        assert_eq!(REQUEST_NULL_GUARD_NEW[23], 0x90);

        // 4. High/Ultra tree billboard scale clamps `[1.5, 2.0]` to `[1.0, 1.0]`.
        let (_, tree_old) =
            exact_symbol_bytes(db, SymbolId::TreeBillboardDist).expect("tree exact mask");
        let tree_new = tree_billboard_replacement();
        assert_eq!(tree_old.len(), tree_new.len());
        assert_eq!(f32::from_le_bytes(tree_old[0..4].try_into().unwrap()), 1.5);
        assert_eq!(f32::from_le_bytes(tree_old[4..8].try_into().unwrap()), 2.0);
        assert_eq!(f32::from_le_bytes(tree_new[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(tree_new[4..8].try_into().unwrap()), 1.0);

        // 5. Countdown store switches `edx` (0x51) -> `eax` (0x41) keeping offset `0x10`.
        let (_, cd_old) =
            exact_symbol_bytes(db, SymbolId::CountdownStoreMs).expect("countdown exact mask");
        assert_eq!(cd_old, [0x89, 0x51, 0x10]);
        assert_eq!(COUNTDOWN_STORE_EAX, [0x89, 0x41, 0x10]);
    }

    #[test]
    fn ns3_81_save_wait_tracker_enforces_floor_and_bounds_entries() {
        let floor = Duration::from_millis(ns3_81::SAVE_WAIT_FLOOR_MS);
        let t0 = Instant::now();
        let mut tracker = SaveWaitTracker::new();

        // New request waits until the full 3.3 s wall-clock floor elapses.
        assert_eq!(tracker.record_and_should_wait(0x100, 100, t0, floor), (true, 1));
        assert_eq!(
            tracker.record_and_should_wait(0x100, 100, t0 + Duration::from_millis(3_299), floor),
            (true, 2)
        );
        assert_eq!(
            tracker.record_and_should_wait(0x100, 100, t0 + floor, floor),
            (false, 3)
        );
        // Same timed-out request keeps its original timestamp rather than restarting the floor.
        assert_eq!(
            tracker.record_and_should_wait(0x100, 100, t0 + floor + Duration::from_millis(50), floor),
            (false, 4)
        );
        // Distinct deadline or distinct request address gets its own window.
        assert_eq!(
            tracker.record_and_should_wait(0x100, 200, t0 + floor, floor),
            (true, 1)
        );
        // Capacity stays bounded at `MAX_TRACKED_SAVES`, evicting the oldest entry.
        for i in 0..20usize {
            let _ = tracker.record_and_should_wait(
                0x200 + i * 16,
                100 + i as u32,
                t0 + Duration::from_secs(10 + i as u64),
                floor,
            );
        }
        assert_eq!(tracker.entries.len(), MAX_TRACKED_SAVES);
        assert!(tracker.entries.iter().all(|e| e.request_addr >= 0x200));
    }
}
