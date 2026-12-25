//! Proactive `+0x31F50` loading-screen race guard (`FN2-P0.7`, default-ON).
//!
//! When a loading-screen frame began before global constants received their
//! initial dirty marks (`marked = 8`) and reaches `LoadingFrameUpdate`
//! (`0x04FD_1C39`) while frame heap 1 is still uninitialized (`0`), calling
//! `apply_marked` (`0x04E3_0830`) proactively prevents the `+0x31F50` `int3`
//! (keeping `larp-loader/src/crash.rs` VEH spin as the safety net).
//!
//! Reads the live relocated `marks[]` address directly from `apply_marked`'s
//! patched `lea r8, [rip + disp32]` instruction after `subrender` finishes so
//! context-slot relocations are automatically respected.
//!
//! Adapted from `121-cointosser` `crates/hustler-pc/src/engine/loading_frame.rs`
//! (`GPL-3.0-or-later`). `LARP_LOADING_GUARD=0|off|false|no` disables.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_loader::larp_titledb::fn2_p07::{
    LOADING_FRAME_APPLY_MARKED_LEA_OFFSET, LOADING_FRAME_CONTEXT_AT, LOADING_FRAME_DIRTY_WORDS_RVA,
    LOADING_FRAME_FLAG_AT, LOADING_FRAME_HEAP_1_OFFSET, LOADING_FRAME_HEAP_STATE_RVA,
    LOADING_FRAME_INDEX_AT, LOADING_FRAME_MARKED_BIT,
};
use larp_loader::larp_titledb::{PrologueByte, SymbolEntry, SymbolId, TitleDb};

#[derive(Clone, Copy)]
struct Places {
    heap1: usize,
    marks: usize,
    marked: u32,
    index_at: usize,
    flag_at: usize,
    context_at: usize,
    apply_marked: usize,
    update: usize,
}

static PLACES: OnceLock<Places> = OnceLock::new();
static APPLIED_PROACTIVE: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn applied_proactive_count() -> u64 {
    APPLIED_PROACTIVE.load(Ordering::Relaxed)
}

fn enabled_from_env(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn exact_bytes_5(entry: &SymbolEntry) -> Option<[u8; 5]> {
    let mut out = [0u8; 5];
    if entry.prologue_mask.len() != 5 {
        return None;
    }
    for (slot, b) in out.iter_mut().zip(entry.prologue_mask) {
        match b {
            PrologueByte::Exact(v) => *slot = *v,
            _ => return None,
        }
    }
    Some(out)
}

/// Resolves the live `marks[]` array pointer from `apply_marked`'s `lea r8, [rip+disp32]`
/// at `+0x46` (catching `subrender::recording_threads` relocations transparently).
fn resolve_marks_ptr(base: usize, apply_marked_rva: usize, image_size: usize) -> Option<usize> {
    let lea_off = apply_marked_rva.checked_add(LOADING_FRAME_APPLY_MARKED_LEA_OFFSET)?;
    if lea_off.checked_add(7)? > image_size {
        return None;
    }
    let lea_addr = base.checked_add(lea_off)?;
    // SAFETY: bounded inside the verified readable retail image.
    let insn = unsafe { std::slice::from_raw_parts(lea_addr as *const u8, 7) };
    if insn[..3] != [0x4C, 0x8D, 0x05] {
        return None;
    }
    let disp = i32::from_le_bytes([insn[3], insn[4], insn[5], insn[6]]);
    let next_ip = lea_addr.checked_add(7)?;
    let target = next_ip.wrapping_add_signed(disp as isize);
    (target != 0).then_some(target)
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn current_thread_block() -> usize {
    let Some(tls_index) = larp_loader::title_tls_index() else {
        return 0;
    };
    let tls_array: usize;
    // SAFETY: Windows x64 TEB `gs:[0x58]` holds the static TLS pointer array;
    // `tls_index` came from the loaded title image's TLS directory.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) tls_array,
            options(nostack, readonly, preserves_flags),
        );
        if tls_array == 0 {
            return 0;
        }
        (tls_array as *const usize).add(tls_index as usize).read()
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn current_thread_block() -> usize {
    0
}

impl Places {
    /// Returns the context pointer needing proactive `apply_marked`, or `None`
    /// when frame heap 1 is already initialized or bit `8` is clear.
    ///
    /// # Safety
    /// All addresses in `self` and `block` must be live and aligned.
    unsafe fn at_risk(&self, block: usize) -> Option<u64> {
        // SAFETY: caller guarantees live mapped pointers.
        unsafe {
            if (self.heap1 as *const u64).read_volatile() != 0 {
                return None;
            }
            let index = usize::from(((block + self.index_at) as *const u8).read());
            let flag = usize::from(((block + self.flag_at) as *const u8).read());
            let slot = index + flag;
            let marks = (self.marks as *const u32).add(slot).read_volatile();
            let context = ((block + self.context_at) as *const u64).read();
            (marks & self.marked != 0 && context != 0).then_some(context)
        }
    }

    /// # Safety
    /// See [`Self::at_risk`].
    unsafe fn call_update(&self, block: usize, object: u64, on: u64) -> u64 {
        let context = if block == 0 {
            None
        } else {
            // SAFETY: non-null TLS block.
            unsafe { self.at_risk(block) }
        };
        if let Some(context) = context {
            // SAFETY: title's own `apply_marked(ctx)` routine on the owning thread.
            let apply: extern "system" fn(u64) = unsafe { std::mem::transmute(self.apply_marked) };
            apply(context);
            let n = APPLIED_PROACTIVE.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                applied = n,
                "loading_frame_guard: applied initial dirty marks before uninitialized frame heap 1 (+0x31F50 avoided)"
            );
        }
        // SAFETY: original call target decoded from the verified `E8 rel32` site.
        let orig_update: extern "system" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(self.update) };
        orig_update(object, on)
    }
}

extern "system" fn updating(object: u64, on: u64) -> u64 {
    let places = PLACES.get().expect("PLACES initialized before call_site patch");
    // SAFETY: installed on verified retail image after `subrender`.
    unsafe { places.call_update(current_thread_block(), object, on) }
}

/// Installs the proactive `+0x31F50` loading-screen race guard after `subrender`
/// relocates `dirty_words` (`LARP_LOADING_GUARD=0|off|false|no` disables).
pub fn install(hash: &str, base: usize, size_of_image: usize) {
    let env = std::env::var("LARP_LOADING_GUARD").ok();
    if !enabled_from_env(env.as_deref()) {
        tracing::info!("hook: loading_frame_guard off (LARP_LOADING_GUARD=0)");
        return;
    }
    let db = TitleDb::retail_1_0_2_1();
    if !db.build().matches_hex(hash) || base == 0 {
        return;
    }
    let (Some(upd_sym), Some(apply_sym)) = (
        db.get(SymbolId::LoadingFrameUpdate),
        db.get(SymbolId::LoadingFrameApplyMarked),
    ) else {
        return;
    };
    let Some(call_bytes) = exact_bytes_5(upd_sym) else {
        return;
    };
    let upd_rva = upd_sym.rva as usize;
    let apply_rva = apply_sym.rva as usize;
    let heap1_rva = LOADING_FRAME_HEAP_STATE_RVA + LOADING_FRAME_HEAP_1_OFFSET;
    if upd_rva.saturating_add(5) > size_of_image
        || apply_rva.saturating_add(apply_sym.mask_byte_len()) > size_of_image
        || heap1_rva.saturating_add(size_of::<u64>()) > size_of_image
    {
        tracing::warn!("hook: loading_frame_guard skipped (image bounds)");
        return;
    }
    // SAFETY: bounds checked above.
    let apply_slice = unsafe {
        std::slice::from_raw_parts((base + apply_rva) as *const u8, apply_sym.mask_byte_len())
    };
    if db.verify_prologue_slice(apply_slice, apply_sym, None).is_err() {
        tracing::warn!("hook: loading_frame_guard skipped (apply_marked prologue mismatch)");
        return;
    }
    let marks = resolve_marks_ptr(base, apply_rva, size_of_image)
        .unwrap_or(base + LOADING_FRAME_DIRTY_WORDS_RVA);
    let relocated = marks != base + LOADING_FRAME_DIRTY_WORDS_RVA;
    let rel = i32::from_le_bytes([call_bytes[1], call_bytes[2], call_bytes[3], call_bytes[4]]);
    let update = (base + upd_rva + call_bytes.len()).wrapping_add_signed(rel as isize);
    let _ = PLACES.set(Places {
        heap1: base + heap1_rva,
        marks,
        marked: LOADING_FRAME_MARKED_BIT,
        index_at: LOADING_FRAME_INDEX_AT,
        flag_at: LOADING_FRAME_FLAG_AT,
        context_at: LOADING_FRAME_CONTEXT_AT,
        apply_marked: base + apply_rva,
        update,
    });
    // SAFETY: call bytes verified inside `call_site`; called before title threads run.
    match unsafe { larp_loader::call_site(base + upd_rva, &call_bytes, updating as *const () as usize) } {
        Ok(()) => tracing::info!(
            marks = format_args!("{marks:#x}"),
            relocated,
            "hook: loading_frame_guard active (default-ON; LARP_LOADING_GUARD=0 disables)"
        ),
        Err(e) => tracing::warn!(%e, "hook: loading_frame_guard call_site failed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_APPLIED: AtomicU64 = AtomicU64::new(0);
    static TEST_UPDATED: AtomicU64 = AtomicU64::new(0);

    extern "system" fn mock_apply(ctx: u64) {
        TEST_APPLIED.store(ctx, Ordering::SeqCst);
    }

    extern "system" fn mock_update(obj: u64, on: u64) -> u64 {
        TEST_UPDATED.fetch_add(1, Ordering::SeqCst);
        obj ^ on
    }

    #[test]
    fn env_and_at_risk_trigger_only_when_heap_empty_and_bit_8_marked() {
        assert!(enabled_from_env(None));
        assert!(!enabled_from_env(Some("0")));
        assert!(!enabled_from_env(Some("off")));

        TEST_APPLIED.store(0, Ordering::SeqCst);
        TEST_UPDATED.store(0, Ordering::SeqCst);
        let mut heap1 = 0u64;
        let mut marks = [0u32; 8];
        let mut tls_block = [0u8; 32];
        tls_block[2] = 3; // index
        tls_block[1] = 1; // flag -> slot = 4
        let ctx_val: u64 = 0x1234_5678_9ABC_DEF0;
        tls_block[16..24].copy_from_slice(&ctx_val.to_le_bytes());

        let places = Places {
            heap1: &raw mut heap1 as usize,
            marks: marks.as_mut_ptr() as usize,
            marked: LOADING_FRAME_MARKED_BIT,
            index_at: 2,
            flag_at: 1,
            context_at: 16,
            apply_marked: mock_apply as *const () as usize,
            update: mock_update as *const () as usize,
        };

        // Other mark bits clear -> no proactive apply.
        marks[4] = 0x1FFF & !LOADING_FRAME_MARKED_BIT;
        assert_eq!(unsafe { places.call_update(tls_block.as_ptr() as usize, 0xA, 0x3) }, 0x9);
        assert_eq!(TEST_APPLIED.load(Ordering::SeqCst), 0);

        // Mark bit 8 set & heap1 == 0 -> proactive apply fires before update!
        marks[4] = LOADING_FRAME_MARKED_BIT;
        std::hint::black_box(&marks);
        assert_eq!(unsafe { places.call_update(tls_block.as_ptr() as usize, 0xA, 0x3) }, 0x9);
        assert_eq!(TEST_APPLIED.load(Ordering::SeqCst), ctx_val);

        // Once heap1 is initialized, proactive apply stays silent.
        TEST_APPLIED.store(0, Ordering::SeqCst);
        heap1 = 0x1000;
        std::hint::black_box(&heap1);
        assert_eq!(unsafe { places.call_update(tls_block.as_ptr() as usize, 0xA, 0x3) }, 0x9);
        assert_eq!(TEST_APPLIED.load(Ordering::SeqCst), 0);
        assert_eq!(TEST_UPDATED.load(Ordering::SeqCst), 3);

        // Relocated `lea r8, [rip+disp32]` resolver test.
        let mut fake = vec![0u8; 0x100];
        let lea_pos = LOADING_FRAME_APPLY_MARKED_LEA_OFFSET;
        fake[lea_pos..lea_pos + 3].copy_from_slice(&[0x4C, 0x8D, 0x05]);
        let disp: i32 = 0x30;
        fake[lea_pos + 3..lea_pos + 7].copy_from_slice(&disp.to_le_bytes());
        let base = fake.as_ptr() as usize;
        assert_eq!(resolve_marks_ptr(base, 0, fake.len()), Some(base + lea_pos + 7 + 0x30));
    }
}
