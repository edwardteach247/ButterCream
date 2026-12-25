//! Baphomet Patch (`FN2-GFX.1`, adapted from `09-darner` `9fb71388`, GPL-3.0-or-later).
//!
//! Eliminates spurious physical command-list splits and barrier flushes on two
//! retail `1.0.2.1` RAGE command-list entry points:
//! - `0x0504_03A0` (`ListSplits`): RAGE rotates its guest list token within the
//!   same segment strictly to sort draw packets. Marks the thread's
//!   `frame_compiler` state `loose = true` so the open `PodStream` / physical
//!   list carries across the token rotation without forcing `Close()` /
//!   `ExecuteCommandLists`.
//! - `0x04ED_4670` (`LabelWord`): RAGE writes an unawaited GPU progress marker
//!   word. Classifies the marker `goes_on(false)` so it records inline as
//!   `IrOpcode::WriteBufferImmediate` instead of splitting physical lists or
//!   taking `PodFallbackReason::Other`.
//!
//! Controlled by kill-switch `LARP_BAPHOMET_COALESCE=0|1` (default `1`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Retail `1.0.2.1` executable BLAKE3 digest (`larp_titledb::RETAIL_1_0_2_1_BLAKE3`).
pub const RETAIL_1_0_2_1_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `ListSplits` (`0x0504_03A0`, `.text` file offset `0x0503_F7A0`, `RSI_RDI_28`).
pub const LIST_SPLITS_RVA: usize = 0x0504_03A0;
pub const LIST_SPLITS_ENTRY: &[u8] = &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];
pub const LIST_SPLITS_PROLOGUE: [u8; 16] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x41, 0x08, 0x48, 0x89, 0xCE, 0x39, 0xD0, 0x0F, 0x94,
];

/// `LabelWord` (`0x04ED_4670`, `.text` file offset `0x04ED_3A70`, `RSI_RDI_28`).
pub const LABEL_WORD_RVA: usize = 0x04ED_4670;
pub const LABEL_WORD_ENTRY: &[u8] = &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];
pub const LABEL_WORD_PROLOGUE: [u8; 16] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x79, 0x48, 0x89, 0xD6, 0x48, 0x85, 0xFF, 0x74,
];

const WHICH_LIST_SPLITS: u32 = 2;
const WHICH_LABEL_WORD: u32 = 4;

static INSTALLED: AtomicBool = AtomicBool::new(false);
static O_LIST_SPLITS: AtomicUsize = AtomicUsize::new(0);
static O_LABEL_WORD: AtomicUsize = AtomicUsize::new(0);

#[cfg(not(test))]
unsafe extern "C" {
    fn larp_baphomet_set_loose_split(loose: bool);
    fn larp_baphomet_mark_unawaited_label_word();
}

#[inline]
pub fn parse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no")
    )
}

#[inline]
pub fn env_enabled() -> bool {
    parse_enabled(std::env::var("LARP_BAPHOMET_COALESCE").ok().as_deref())
}

#[inline]
fn dispatch_before(which: u32, set_loose: impl FnOnce(bool), mark_label: impl FnOnce()) {
    match which {
        WHICH_LIST_SPLITS => set_loose(true),
        WHICH_LABEL_WORD => mark_label(),
        _ => {}
    }
}

#[cfg(not(test))]
extern "system" fn before(which: u32) {
    dispatch_before(
        which,
        // SAFETY: exported `#[unsafe(no_mangle)]` pure-TLS/atomic entry in `larp-gpu::host::frame_compiler`.
        |loose| unsafe { larp_baphomet_set_loose_split(loose) },
        || unsafe { larp_baphomet_mark_unawaited_label_word() },
    );
}

#[cfg(test)]
extern "system" fn before(_which: u32) {}

/// Preserves all caller-saved registers (`rax, rcx, rdx, r8..r11, rflags, ymm0..ymm15`)
/// across the pre-call hook and tail-jumps to the original retail prologue.
#[cfg(target_arch = "x86_64")]
macro_rules! baphomet_thunk {
    ($name:ident, $original:ident, $which:expr) => {
        #[unsafe(naked)]
        unsafe extern "system" fn $name() {
            // Entry: rsp % 16 == 8. Eight pushes (64 B) + sub rsp, 552 -> rsp % 16 == 0.
            // `[rsp + 0..32]` is Win64 shadow space; `[rsp + 32..544]` saves ymm0..ymm15.
            core::arch::naked_asm!(
                "push rax",
                "push rcx",
                "push rdx",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "pushfq",
                "sub rsp, 552",
                "vmovups [rsp + 32], ymm0",
                "vmovups [rsp + 64], ymm1",
                "vmovups [rsp + 96], ymm2",
                "vmovups [rsp + 128], ymm3",
                "vmovups [rsp + 160], ymm4",
                "vmovups [rsp + 192], ymm5",
                "vmovups [rsp + 224], ymm6",
                "vmovups [rsp + 256], ymm7",
                "vmovups [rsp + 288], ymm8",
                "vmovups [rsp + 320], ymm9",
                "vmovups [rsp + 352], ymm10",
                "vmovups [rsp + 384], ymm11",
                "vmovups [rsp + 416], ymm12",
                "vmovups [rsp + 448], ymm13",
                "vmovups [rsp + 480], ymm14",
                "vmovups [rsp + 512], ymm15",
                "mov ecx, {which}",
                "call {before}",
                "vmovups ymm0, [rsp + 32]",
                "vmovups ymm1, [rsp + 64]",
                "vmovups ymm2, [rsp + 96]",
                "vmovups ymm3, [rsp + 128]",
                "vmovups ymm4, [rsp + 160]",
                "vmovups ymm5, [rsp + 192]",
                "vmovups ymm6, [rsp + 224]",
                "vmovups ymm7, [rsp + 256]",
                "vmovups ymm8, [rsp + 288]",
                "vmovups ymm9, [rsp + 320]",
                "vmovups ymm10, [rsp + 352]",
                "vmovups ymm11, [rsp + 384]",
                "vmovups ymm12, [rsp + 416]",
                "vmovups ymm13, [rsp + 448]",
                "vmovups ymm14, [rsp + 480]",
                "vmovups ymm15, [rsp + 512]",
                "add rsp, 552",
                "popfq",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rdx",
                "pop rcx",
                "pop rax",
                "jmp qword ptr [rip + {original}]",
                which = const $which,
                before = sym before,
                original = sym $original,
            )
        }
    };
}

#[cfg(target_arch = "x86_64")]
baphomet_thunk!(list_splits_thunk, O_LIST_SPLITS, WHICH_LIST_SPLITS);
#[cfg(target_arch = "x86_64")]
baphomet_thunk!(label_word_thunk, O_LABEL_WORD, WHICH_LABEL_WORD);

struct DetourSpec<'a> {
    name: &'static str,
    rva: usize,
    entry: &'static [u8],
    prologue: &'static [u8; 16],
    hook: usize,
    original: &'a AtomicUsize,
}

fn verify_prologues(base: usize, specs: &[DetourSpec<'_>]) -> Result<(), String> {
    for spec in specs {
        // SAFETY: mapped title image verified before any title thread executes.
        let got = unsafe { core::slice::from_raw_parts((base + spec.rva) as *const u8, spec.prologue.len()) };
        if got != spec.prologue.as_slice() {
            return Err(format!(
                "baphomet: {} at title+{:#x} prologue mismatch (expected {:02x?}, got {:02x?})",
                spec.name, spec.rva, spec.prologue, got
            ));
        }
    }
    Ok(())
}

fn install_all_atomic<FDetour, FRestore>(
    base: usize,
    specs: &[DetourSpec<'_>; 2],
    mut apply_detour: FDetour,
    mut restore_bytes: FRestore,
) -> Result<usize, String>
where
    FDetour: FnMut(usize, &'static [u8], usize, &AtomicUsize) -> Result<(), String>,
    FRestore: FnMut(usize, &'static [u8]),
{
    let mut placed: Vec<(usize, &'static [u8], &AtomicUsize)> = Vec::with_capacity(specs.len());
    for spec in specs {
        if let Err(err) = apply_detour(base + spec.rva, spec.entry, spec.hook, spec.original) {
            for (addr, orig_bytes, orig_slot) in placed.into_iter().rev() {
                restore_bytes(addr, orig_bytes);
                orig_slot.store(0, Ordering::Release);
            }
            return Err(format!(
                "baphomet: {} at title+{:#x} detour failed: {err}; rolled back all baphomet hooks",
                spec.name, spec.rva
            ));
        }
        placed.push((base + spec.rva, spec.entry, spec.original));
    }
    Ok(placed.len())
}

#[cfg(target_os = "windows")]
unsafe fn restore_code_bytes(target: usize, orig: &[u8]) {
    let mut current = vec![0u8; orig.len()];
    // SAFETY: mapped code verified readable at `target` before any title thread runs.
    unsafe { core::ptr::copy_nonoverlapping(target as *const u8, current.as_mut_ptr(), orig.len()) };
    if current != orig {
        if let Err(e) = unsafe { larp_loader::patch(target, &current, orig) } {
            tracing::error!("baphomet: rollback at {target:#x} failed: {e}");
        }
    }
}

/// Installs the Baphomet Patch (`0x0504_03A0` `ListSplits`, `0x04ED_4670` `LabelWord`)
/// before title threads start. Safe no-op on non-retail builds, non-AVX CPUs, or
/// when `LARP_BAPHOMET_COALESCE=0`.
pub fn install(blake3_hex: &str, base: usize) {
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        let _ = (blake3_hex, base);
        return;
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        if !env_enabled() {
            tracing::info!("baphomet: disabled (LARP_BAPHOMET_COALESCE=0)");
            return;
        }
        if !blake3_hex.eq_ignore_ascii_case(RETAIL_1_0_2_1_BLAKE3) {
            tracing::debug!("baphomet: skipping non-retail build");
            return;
        }
        if !std::is_x86_feature_detected!("avx") {
            tracing::info!("baphomet: AVX unavailable; skipping ymm-preserving detours");
            return;
        }
        if INSTALLED.swap(true, Ordering::AcqRel) {
            return;
        }
        let specs = [
            DetourSpec {
                name: "ListSplits",
                rva: LIST_SPLITS_RVA,
                entry: LIST_SPLITS_ENTRY,
                prologue: &LIST_SPLITS_PROLOGUE,
                hook: list_splits_thunk as *const () as usize,
                original: &O_LIST_SPLITS,
            },
            DetourSpec {
                name: "LabelWord",
                rva: LABEL_WORD_RVA,
                entry: LABEL_WORD_ENTRY,
                prologue: &LABEL_WORD_PROLOGUE,
                hook: label_word_thunk as *const () as usize,
                original: &O_LABEL_WORD,
            },
        ];
        if let Err(why) = verify_prologues(base, &specs) {
            INSTALLED.store(false, Ordering::Release);
            tracing::warn!("{why}");
            return;
        }
        match install_all_atomic(
            base,
            &specs,
            |addr, entry, hook, orig| {
                // SAFETY: exact 16-byte prologues verified above before title threads start;
                // both 6-byte entries (`push rsi; push rdi; sub rsp, 0x28`) have zero RIP-relative ops.
                unsafe { larp_loader::detour(addr, entry, &[], hook, orig) }.map_err(|e| e.to_string())
            },
            |addr, orig| unsafe { restore_code_bytes(addr, orig) },
        ) {
            Ok(placed) => tracing::info!(
                placed,
                list_splits_rva = format_args!("{LIST_SPLITS_RVA:#x}"),
                label_word_rva = format_args!("{LABEL_WORD_RVA:#x}"),
                "baphomet: installed ListSplits (loose=true) & LabelWord (goes_on=false) hooks"
            ),
            Err(why) => {
                INSTALLED.store(false, Ordering::Release);
                tracing::warn!("{why}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_enabled_defaults_on_and_respects_kill_switch() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some("no")));
    }

    #[test]
    fn dispatch_before_routes_split_and_label_exclusively() {
        let mut loose = false;
        let mut label = 0u32;
        dispatch_before(WHICH_LIST_SPLITS, |v| loose = v, || label += 1);
        assert!(loose);
        assert_eq!(label, 0);

        loose = false;
        dispatch_before(WHICH_LABEL_WORD, |v| loose = v, || label += 1);
        assert!(!loose);
        assert_eq!(label, 1);

        dispatch_before(99, |v| loose = v, || label += 1);
        assert!(!loose);
        assert_eq!(label, 1);
    }

    #[test]
    fn partial_detour_failure_rolls_back_first_hook() {
        let orig0 = AtomicUsize::new(0);
        let orig1 = AtomicUsize::new(0);
        let specs = [
            DetourSpec {
                name: "ListSplits",
                rva: LIST_SPLITS_RVA,
                entry: LIST_SPLITS_ENTRY,
                prologue: &LIST_SPLITS_PROLOGUE,
                hook: 0x1000,
                original: &orig0,
            },
            DetourSpec {
                name: "LabelWord",
                rva: LABEL_WORD_RVA,
                entry: LABEL_WORD_ENTRY,
                prologue: &LABEL_WORD_PROLOGUE,
                hook: 0x2000,
                original: &orig1,
            },
        ];
        let mut restored = Vec::new();
        let mut calls = 0usize;
        let err = install_all_atomic(
            0x1_0000_0000,
            &specs,
            |addr, _entry, _hook, slot| {
                calls += 1;
                if calls == 2 {
                    return Err("injected failure".to_owned());
                }
                slot.store(addr + 0x40, Ordering::Release);
                Ok(())
            },
            |addr, _bytes| restored.push(addr),
        )
        .expect_err("second detour fails");
        assert!(err.contains("rolled back"));
        assert_eq!(restored, vec![0x1_0000_0000 + LIST_SPLITS_RVA]);
        assert_eq!(orig0.load(Ordering::Acquire), 0);
        assert_eq!(orig1.load(Ordering::Acquire), 0);
    }
}
