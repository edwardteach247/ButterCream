//! Baphomet Patch (`FN2-GFX.1` / `NS3-3.1`, adapted from `09-darner` `9fb71388`, GPL-3.0-or-later).
//!
//! Resolves both retail `1.0.2.1` RAGE command-list entry points exclusively via
//! `larp_titledb::TitleDb::retail_1_0_2_1()` (zero raw hex RVAs or hardcoded
//! prologues) and installs `.pdata`-safe [`larp_loader::AtomicRelayHook`] relays
//! behind `ymm0..ymm15`-preserving pre-call thunks:
//! - `SymbolId::BAPHOMET_ROTATE` (`ListSplits`): RAGE rotates its guest list token
//!   within the same segment strictly to sort draw packets. Marks the thread's
//!   state `loose = true` so the open `DirectSegmentedRecorder` / `PodStream`
//!   segment carries across the token rotation without closing or emitting a
//!   global barrier.
//! - `SymbolId::BAPHOMET_PROGRESS` (`LabelWord`): RAGE writes an unawaited GPU
//!   progress marker word. Classifies the marker `goes_on(false)` so it records
//!   inline as `WriteBufferImmediate` instead of splitting physical segments.
//!
//! Controlled by kill-switch `LARP_BAPHOMET_COALESCE=0|1` (default `1`).

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use larp_loader::larp_titledb::{SymbolEntry, SymbolId, TitleDb};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use larp_loader::larp_titledb::HookMode;

const WHICH_LIST_SPLITS: u32 = 2;
const WHICH_LABEL_WORD: u32 = 4;

static INSTALLED: AtomicBool = AtomicBool::new(false);
static O_LIST_SPLITS: AtomicUsize = AtomicUsize::new(0);
static O_LABEL_WORD: AtomicUsize = AtomicUsize::new(0);
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
static INSTALLED_RELAYS: OnceLock<Vec<larp_loader::AtomicRelayHook>> = OnceLock::new();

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
        // SAFETY: exported `#[unsafe(no_mangle)]` pure-TLS/atomic entry in `larp-gpu::host::direct_recorder`.
        |loose| unsafe { larp_baphomet_set_loose_split(loose) },
        || unsafe { larp_baphomet_mark_unawaited_label_word() },
    );
}

#[cfg(test)]
extern "system" fn before(_which: u32) {}

/// Preserves all caller-saved registers (`rax, rcx, rdx, r8..r11, rflags, ymm0..ymm15`)
/// across the pre-call hook and tail-jumps to the `.pdata`-registered relay trampoline.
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

struct RelaySpec<'a> {
    entry: &'static SymbolEntry,
    hook: usize,
    original: &'a AtomicUsize,
}

fn resolve_specs<'a>(
    db: &TitleDb,
    rotate_hook: usize,
    progress_hook: usize,
    rotate_orig: &'a AtomicUsize,
    progress_orig: &'a AtomicUsize,
) -> Option<[RelaySpec<'a>; 2]> {
    let rotate = db.get(SymbolId::BAPHOMET_ROTATE)?;
    let progress = db.get(SymbolId::BAPHOMET_PROGRESS)?;
    if !rotate.has_verified_prologue() || !progress.has_verified_prologue() {
        return None;
    }
    Some([
        RelaySpec {
            entry: rotate,
            hook: rotate_hook,
            original: rotate_orig,
        },
        RelaySpec {
            entry: progress,
            hook: progress_hook,
            original: progress_orig,
        },
    ])
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn pe_image_size(base: usize) -> Option<usize> {
    if base == 0 {
        return None;
    }
    // SAFETY: `base` is the mapped title PE image header verified before title threads start.
    unsafe {
        let dos = base as *const u8;
        if dos.cast::<u16>().read_unaligned() != 0x5A4D {
            return None;
        }
        let e_lfanew = dos.add(0x3C).cast::<u32>().read_unaligned() as usize;
        if e_lfanew == 0 || e_lfanew > 0x1000 {
            return None;
        }
        let nt = dos.add(e_lfanew);
        if nt.cast::<u32>().read_unaligned() != 0x0000_4550 {
            return None;
        }
        let size = nt.add(0x50).cast::<u32>().read_unaligned() as usize;
        (size > 0x1000).then_some(size)
    }
}

fn install_all_atomic<H, FInstall, FActivate, FRollback>(
    base: usize,
    specs: &[RelaySpec<'_>; 2],
    mut install_one: FInstall,
    mut activate_one: FActivate,
    mut rollback_one: FRollback,
) -> Result<Vec<H>, String>
where
    FInstall: FnMut(usize, usize, &AtomicUsize) -> Result<H, String>,
    FActivate: FnMut(&H),
    FRollback: FnMut(H),
{
    let mut placed: Vec<(H, &AtomicUsize)> = Vec::with_capacity(specs.len());
    for spec in specs {
        let target = base
            .checked_add(spec.entry.rva as usize)
            .ok_or_else(|| format!("baphomet: address overflow for {}", spec.entry.name))?;
        match install_one(target, spec.hook, spec.original) {
            Ok(handle) => placed.push((handle, spec.original)),
            Err(err) => {
                for (handle, orig_slot) in placed.into_iter().rev() {
                    rollback_one(handle);
                    orig_slot.store(0, Ordering::Release);
                }
                return Err(format!(
                    "baphomet: {} at title+{:#x} .pdata relay failed: {err}; rolled back all baphomet hooks",
                    spec.entry.name, spec.entry.rva
                ));
            }
        }
    }
    // Activate only after EVERY trampoline pointer is stored with Release ordering.
    let mut handles = Vec::with_capacity(placed.len());
    for (handle, _) in placed {
        activate_one(&handle);
        handles.push(handle);
    }
    Ok(handles)
}

/// Installs the Baphomet Patch (`SymbolId::BAPHOMET_ROTATE` & `SymbolId::BAPHOMET_PROGRESS`)
/// via `larp-titledb` verification and `.pdata`-registered `AtomicRelayHook` relays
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
        let db = TitleDb::retail_1_0_2_1();
        if !db.build().matches_hex(blake3_hex) {
            tracing::debug!("baphomet: skipping non-retail build");
            return;
        }
        if !std::is_x86_feature_detected!("avx") {
            tracing::info!("baphomet: AVX unavailable; skipping ymm-preserving relays");
            return;
        }
        let Some(image_size) = pe_image_size(base) else {
            tracing::warn!("baphomet: could not read mapped PE SizeOfImage; skipping relays");
            return;
        };
        let Some(specs) = resolve_specs(
            db,
            list_splits_thunk as *const () as usize,
            label_word_thunk as *const () as usize,
            &O_LIST_SPLITS,
            &O_LABEL_WORD,
        ) else {
            tracing::warn!("baphomet: TitleDb entries missing or unverified; skipping relays");
            return;
        };
        if INSTALLED.swap(true, Ordering::AcqRel) {
            return;
        }
        for spec in &specs {
            let end = (spec.entry.rva as usize).saturating_add(spec.entry.mask_byte_len());
            if end > image_size {
                INSTALLED.store(false, Ordering::Release);
                tracing::warn!(
                    symbol = spec.entry.name,
                    rva = format_args!("{:#x}", spec.entry.rva),
                    image_size,
                    "baphomet: symbol outside mapped image"
                );
                return;
            }
            // SAFETY: bounds checked against mapped PE `SizeOfImage` before title threads run.
            if let Err(err) = unsafe { db.verify_prologue(base, spec.entry) } {
                INSTALLED.store(false, Ordering::Release);
                tracing::warn!(symbol = spec.entry.name, %err, "baphomet: prologue mismatch");
                return;
            }
        }
        let Ok(zone) = larp_loader::RelayZone::create_near(base, image_size, 0x1_0000, 0x4000) else {
            INSTALLED.store(false, Ordering::Release);
            tracing::warn!("baphomet: failed to reserve .pdata RelayZone near title image");
            return;
        };
        match install_all_atomic(
            base,
            &specs,
            |target, hook, orig_slot| {
                // Install in `HookMode::Off` first so `orig_slot` always holds the
                // `.pdata`-registered trampoline before switching live to `HookMode::Replace`.
                // SAFETY: exact retail 1.0.2.1 prologues verified via `TitleDb::verify_prologue`.
                let relay = unsafe { zone.install(target, 0, hook, HookMode::Off) }
                    .map_err(|e| e.to_string())?;
                orig_slot.store(relay.original(), Ordering::Release);
                Ok(relay)
            },
            |relay| {
                let _ = relay.set_mode(HookMode::Replace);
            },
            |relay| {
                if let Err(e) = relay.uninstall() {
                    tracing::error!("baphomet: relay rollback failed: {e}");
                }
            },
        ) {
            Ok(relays) => {
                let _ = zone.seal();
                let placed = relays.len();
                let _ = INSTALLED_RELAYS.set(relays);
                tracing::info!(
                    placed,
                    rotate_rva = format_args!("{:#x}", specs[0].entry.rva),
                    progress_rva = format_args!("{:#x}", specs[1].entry.rva),
                    "baphomet: installed TitleDb .pdata relays (loose=true & goes_on=false)"
                );
            }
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
    fn resolves_titledb_entries_and_rolls_back_partial_relay_failure() {
        let db = TitleDb::retail_1_0_2_1();
        let orig0 = AtomicUsize::new(0);
        let orig1 = AtomicUsize::new(0);
        let specs = resolve_specs(db, 0x1000, 0x2000, &orig0, &orig1)
            .expect("both Baphomet symbols registered with verified prologues");
        assert_eq!(specs[0].entry.id, SymbolId::BAPHOMET_ROTATE);
        assert_eq!(specs[1].entry.id, SymbolId::BAPHOMET_PROGRESS);

        let mut rolled_back = Vec::new();
        let mut activated = Vec::new();
        let mut calls = 0usize;
        let err = install_all_atomic(
            0x1_0000_0000,
            &specs,
            |addr, _hook, slot| {
                calls += 1;
                if calls == 2 {
                    return Err("injected failure".to_owned());
                }
                slot.store(addr + 0x40, Ordering::Release);
                Ok(addr)
            },
            |&addr| activated.push(addr),
            |addr| rolled_back.push(addr),
        )
        .expect_err("second relay fails");
        assert!(err.contains("rolled back"));
        assert_eq!(rolled_back, vec![0x1_0000_0000 + specs[0].entry.rva as usize]);
        assert!(activated.is_empty(), "must not activate before both trampolines exist");
        assert_eq!(orig0.load(Ordering::Acquire), 0);
        assert_eq!(orig1.load(Ordering::Acquire), 0);
    }
}
