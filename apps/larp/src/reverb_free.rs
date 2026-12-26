//! Pre-free reverb room-block teardown hook (`FN2-AUD.4`, `0x116_5F8F -> 0x116_6050`).
//!
//! Adapted from `121-cointosser` (`Hustler v2.1`, GPL-3.0-or-later):
//! `crates/hustler-sound/src/program.rs:54,92,106-109` &
//! `crates/hustler-sound/src/reverb/mod.rs:130-137,259-284`.
//!
//! RAGE frees a reverb room's block buffers at `0x116_5F8F` (`call 0x116_6050`)
//! before calling `XDspDeactivate`. With `FN2-AUD.1`'s async DSP coprocessor pool
//! running off-thread, draining and evicting the room stream BEFORE calling the
//! original `blocks_back(blocks)` prevents UAF on the backing buffers.
//!
//! Coordinator wiring (2 lines):
//! - `crates/larp-titledb/src/lib.rs`: add `SymbolId::ReverbBlocksFree` (`rva: 0x0116_5F8F`,
//!   `prologue_mask: exact_bytes![0xE8, 0xBC, 0x00, 0x00, 0x00]`, `Subsystem::Audio`).
//! - `apps/larp/src/main.rs`: `mod reverb_free;` and in `apps/larp/src/hooks.rs`:
//!   `if let Err(e) = crate::reverb_free::install(blake3_hex, base) { tracing::warn!("{e}"); }`.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use larp_loader::larp_titledb::{SymbolId, TitleDb, fn2_aud4};

/// Retail `1.0.2.1` call site that releases a reverb room's block buffers.
pub const BLOCKS_CALL_RVA: usize = 0x116_5F8F;
/// Exact `E8 rel32` instruction bytes at [`BLOCKS_CALL_RVA`] (`call 0x116_6050`).
pub const BLOCKS_CALL_BYTES: [u8; 5] = [0xE8, 0xBC, 0x00, 0x00, 0x00];
/// Target function (`blocks_back`) reached by [`BLOCKS_CALL_BYTES`].
pub const BLOCKS_CALLEE_RVA: usize = fn2_aud4::BLOCKS_CALLEE_RVA;

/// Offsets inside RAGE's reverb room object relative to `room = blocks - ROOM_BLOCKS_OFFSET`.
pub const ROOM_NUMBER_OFFSET: usize = 0x60;
pub const ROOM_HANDLE_OFFSET: usize = 0x70;
pub const ROOM_BLOCKS_OFFSET: usize = 0x98;

const _: () = {
    let disp = i32::from_le_bytes([
        BLOCKS_CALL_BYTES[1],
        BLOCKS_CALL_BYTES[2],
        BLOCKS_CALL_BYTES[3],
        BLOCKS_CALL_BYTES[4],
    ]);
    assert!(BLOCKS_CALL_BYTES[0] == 0xE8);
    assert!((BLOCKS_CALL_RVA as isize + 5 + disp as isize) as usize == BLOCKS_CALLEE_RVA);
};

static ORIG_BLOCKS_BACK: AtomicUsize = AtomicUsize::new(0);
static HOOK_CALLS: AtomicU64 = AtomicU64::new(0);

/// Stage 0 counter: total invocations of the `0x116_5F8F` pre-free hook.
pub fn hook_calls() -> u64 {
    HOOK_CALLS.load(Ordering::Relaxed)
}

/// Stage 0 counter: total room-block evictions executed before free (`dsp_prefree_evictions`).
pub fn prefree_evictions() -> u64 {
    larp_hle::modules::dsp::prefree_evictions()
}

/// Verifies the exact 5-byte `call 0x116_6050` sequence expected on retail `1.0.2.1`.
#[inline]
pub fn verify_call_bytes(bytes: &[u8]) -> bool {
    bytes == BLOCKS_CALL_BYTES
}

/// Extracts the room's DSP stream handle from RAGE's `blocks` pointer (`room + 0x98`).
///
/// # Safety
/// `blocks` must point to the `blocks` field inside a readable RAGE reverb room object.
pub unsafe fn room_handle_from_blocks(blocks: usize) -> Option<usize> {
    let room = blocks.checked_sub(ROOM_BLOCKS_OFFSET)?;
    // SAFETY: caller guarantees `room` is a valid RAGE reverb room object.
    let number = unsafe { ((room + ROOM_NUMBER_OFFSET) as *const i32).read_unaligned() };
    if number < 0 {
        return None;
    }
    // SAFETY: as above.
    let handle = unsafe { ((room + ROOM_HANDLE_OFFSET) as *const usize).read_unaligned() };
    (handle != 0).then_some(handle)
}

/// Hook replacing the `call 0x116_6050` instruction at [`BLOCKS_CALL_RVA`].
///
/// Drains and evicts any in-flight `FN2-AUD.1` async DSP job referencing the room
/// before forwarding to the engine's original `blocks_back(blocks)`.
///
/// # Safety
/// Called by the title at [`BLOCKS_CALL_RVA`] after [`install`] succeeded.
pub unsafe extern "system" fn give_blocks_back(blocks: usize) {
    let calls = HOOK_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    // SAFETY: title passes the `blocks` field inside a live RAGE reverb room object.
    let mut evicted = match unsafe { room_handle_from_blocks(blocks) } {
        Some(handle) => larp_hle::modules::dsp::evict_room_block_before_free(handle),
        None => 0,
    };
    if evicted == 0 {
        evicted = larp_hle::modules::dsp::evict_room_block_before_free(blocks);
    }
    if calls == 1 && evicted > 0 {
        tracing::info!(
            dsp_prefree_evictions = prefree_evictions(),
            hook_calls = calls,
            "reverb_free: 0x116_5F8F pre-free room-block teardown active"
        );
    }
    let orig = ORIG_BLOCKS_BACK.load(Ordering::Acquire);
    debug_assert_ne!(orig, 0);
    if orig != 0 {
        // SAFETY: stored in `install` before patching the call site; identical ABI.
        let blocks_back: unsafe extern "system" fn(usize) = unsafe { std::mem::transmute(orig) };
        unsafe { blocks_back(blocks) };
    }
}

/// Verifies retail `1.0.2.1` prologue bytes for `SymbolId::ReverbBlocksFree` and redirects
/// the call site to [`give_blocks_back`].
///
/// # Safety
/// `base` must be the mapped title image base, and no title thread may be executing
/// bytes at the `SymbolId::ReverbBlocksFree` call site during installation.
pub unsafe fn install(blake3_hex: &str, base: usize) -> Result<(), String> {
    if larp_game::hooks::hooks(blake3_hex).is_none() {
        return Err("reverb_free: unsupported title build; 0x116_5F8F hook skipped".to_owned());
    }
    let db = TitleDb::retail_1_0_2_1();
    let entry = db
        .get(SymbolId::ReverbBlocksFree)
        .ok_or_else(|| "reverb_free: ReverbBlocksFree missing from TitleDb".to_owned())?;
    let site = db
        .resolve(base, SymbolId::ReverbBlocksFree)
        .ok_or_else(|| "reverb_free: null base or address overflow for ReverbBlocksFree".to_owned())?;
    // SAFETY: mapped title code, by contract.
    unsafe { db.verify_prologue(base, entry) }
        .map_err(|e| format!("reverb_free: prologue check failed at +{BLOCKS_CALL_RVA:#x}: {e}"))?;
    let bytes = unsafe { std::slice::from_raw_parts(site as *const u8, BLOCKS_CALL_BYTES.len()) };
    if !verify_call_bytes(bytes) {
        return Err(format!(
            "reverb_free: unexpected bytes at +{BLOCKS_CALL_RVA:#x}: {bytes:02X?}, expected {BLOCKS_CALL_BYTES:02X?}"
        ));
    }
    ORIG_BLOCKS_BACK.store(base + BLOCKS_CALLEE_RVA, Ordering::Release);
    // SAFETY: exact `E8 rel32` call site verified above; title has not started yet.
    unsafe {
        larp_loader::call_site(site, &BLOCKS_CALL_BYTES, give_blocks_back as *const () as usize)
    }
    .map_err(|e| format!("reverb_free: call_site at +{BLOCKS_CALL_RVA:#x} failed: {e}"))?;
    tracing::info!(
        site = format_args!("title+{BLOCKS_CALL_RVA:#x}"),
        callee = format_args!("title+{BLOCKS_CALLEE_RVA:#x}"),
        "reverb_free: installed pre-free room-block teardown hook"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_bytes_resolve_to_blocks_callee() {
        assert!(verify_call_bytes(&[0xE8, 0xBC, 0x00, 0x00, 0x00]));
        assert!(!verify_call_bytes(&[0xE8, 0xBD, 0x00, 0x00, 0x00]));
        assert!(!verify_call_bytes(&[0x90, 0x90, 0x90, 0x90, 0x90]));
        let disp = i32::from_le_bytes([
            BLOCKS_CALL_BYTES[1],
            BLOCKS_CALL_BYTES[2],
            BLOCKS_CALL_BYTES[3],
            BLOCKS_CALL_BYTES[4],
        ]);
        assert_eq!((BLOCKS_CALL_RVA as isize + 5 + disp as isize) as usize, BLOCKS_CALLEE_RVA);
    }

    #[test]
    fn room_handle_from_blocks_validates_number_and_offset() {
        assert_eq!(unsafe { room_handle_from_blocks(0) }, None);
        assert_eq!(unsafe { room_handle_from_blocks(ROOM_BLOCKS_OFFSET - 1) }, None);

        let mut room = vec![0u8; 0xC0];
        let base = room.as_mut_ptr() as usize;
        let blocks = base + ROOM_BLOCKS_OFFSET;

        // Negative room number -> None.
        unsafe {
            ((base + ROOM_NUMBER_OFFSET) as *mut i32).write_unaligned(-1);
            ((base + ROOM_HANDLE_OFFSET) as *mut usize).write_unaligned(0x1234_5678);
            assert_eq!(room_handle_from_blocks(blocks), None);
        }
        // Valid room number with zero handle -> None.
        unsafe {
            ((base + ROOM_NUMBER_OFFSET) as *mut i32).write_unaligned(3);
            ((base + ROOM_HANDLE_OFFSET) as *mut usize).write_unaligned(0);
            assert_eq!(room_handle_from_blocks(blocks), None);
        }
        // Valid room number and non-zero handle -> Some(handle).
        unsafe {
            ((base + ROOM_HANDLE_OFFSET) as *mut usize).write_unaligned(0xCAFE_BABE_1234_5678);
            assert_eq!(room_handle_from_blocks(blocks), Some(0xCAFE_BABE_1234_5678));
        }
    }
}
