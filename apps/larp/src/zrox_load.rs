// Z-ROX attribution (GPL-3.0-or-later, section 7(b)):
// Uses `zrox-link` derived from Z-ROX by KLVS and Z-ROX. See `NOTICE-ZROX.md`.

//! Pure-Rust in-process `.zrox` loader for deterministic benchmark tours
//! (`LARP_BENCH=<tour>`) and opt-in trainer loading (`LARP_ZROX=1`).
//!
//! When neither `LARP_BENCH` nor `LARP_ZROX` / `LARP_ZROX_DLL` is set,
//! [`requested()`] returns `false` and **zero** allocations, VA probes, or
//! code patches occur.

use std::ffi::c_void;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use larp_loader::LoadedImage;
use zrox_link::{ModInput, layout::game::SUPPORTED};

/// ButterCreme-safe embedded `zrox.toml` for `LARP_ZROX=1` trainer mode:
/// disables hotkeys that collide with ButterCreme (`F7` First Person,
/// `F9` Perf Overlay, `F10` Settings Menu, `F11` Profiler Capture).
const SAFE_TRAINER_CONFIG: &str = r#"[zrox]
log_file = true
model_wait_ms = 5000

[keys]
menu = "F4"
spawn_vehicle = "F5"
give_weapons = "F6"
clear_wanted = "none"
never_wanted = "F8"
invincible = "none"
spawn_companion = "none"
spawn_prop = "none"
inspect = "F12"
look = "Shift+F12"
"#;

/// Lightweight embedded config for `zrox_bench.dll`: no interactive hotkeys.
const BENCH_CONFIG: &str = r#"[zrox]
log_file = true
model_wait_ms = 5000
"#;

#[derive(Clone, Debug)]
pub enum Mode {
    Off,
    Bench {
        tour_path: PathBuf,
        dll_path: PathBuf,
        phases_out: PathBuf,
        auto_exit: bool,
    },
    Trainer {
        dll_path: PathBuf,
        config: String,
    },
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("0") && !s.eq_ignore_ascii_case("off") && !s.eq_ignore_ascii_case("false"))
}

fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn find_dll(env_override: Option<String>, candidates: &[PathBuf]) -> Result<PathBuf> {
    if let Some(p) = env_override {
        let path = PathBuf::from(&p);
        if path.is_file() {
            return Ok(path);
        }
        bail!("Z-ROX DLL override not found: {}", path.display());
    }
    for c in candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    let tried: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
    bail!("could not locate required Z-ROX mod DLL (checked: {})", tried.join(", "))
}

fn mods_disabled_env() -> bool {
    std::env::var("LARP_NO_MODS").is_ok_and(|v| v.trim() == "1")
}

fn trainer_allowed(no_mods: bool, has_zrox: bool, has_zrox_dll: bool) -> bool {
    !no_mods && (has_zrox || has_zrox_dll)
}

fn requested_from(has_bench: bool, has_zrox: bool, has_zrox_dll: bool, no_mods: bool) -> bool {
    has_bench || trainer_allowed(no_mods, has_zrox, has_zrox_dll)
}

/// Fast check whether any Z-ROX mod (`LARP_BENCH` or `LARP_ZROX`) was requested.
/// `Mode::Bench` (`LARP_BENCH`) remains active even when `LARP_NO_MODS=1`, while
/// `Mode::Trainer` (`LARP_ZROX` / `LARP_ZROX_DLL`) is disabled by `LARP_NO_MODS=1`.
pub fn requested() -> bool {
    requested_from(
        non_empty_env("LARP_BENCH").is_some(),
        non_empty_env("LARP_ZROX").is_some(),
        non_empty_env("LARP_ZROX_DLL").is_some(),
        mods_disabled_env(),
    )
}

pub fn detect_mode() -> Result<Mode> {
    if let Some(bench_arg) = non_empty_env("LARP_BENCH") {
        let dir = exe_dir();
        let tour_path = resolve_tour_path(&bench_arg, &dir)?;
        let dll_candidates = [
            dir.join("zrox").join("zrox_bench.dll"),
            PathBuf::from("tools/zrox-bench/target/x86_64-pc-windows-msvc/release/zrox_bench.dll"),
            PathBuf::from("zrox/zrox_bench.dll"),
        ];
        let dll_path = find_dll(non_empty_env("LARP_BENCH_DLL"), &dll_candidates)?;
        let phases_out = if let Some(p) = non_empty_env("LARP_BENCH_PHASES_OUT") {
            PathBuf::from(p)
        } else if let Some(csv) = std::env::var_os("LARP_FRAME_TIMES_FILE").filter(|v| !v.is_empty()) {
            PathBuf::from(csv).with_file_name("phases.json")
        } else {
            dir.join("phases.json")
        };
        let auto_exit = non_empty_env("LARP_BENCH_AUTO_EXIT").is_some();
        return Ok(Mode::Bench { tour_path, dll_path, phases_out, auto_exit });
    }
    let has_zrox = non_empty_env("LARP_ZROX").is_some();
    let has_zrox_dll = non_empty_env("LARP_ZROX_DLL").is_some();
    if has_zrox || has_zrox_dll {
        if mods_disabled_env() {
            tracing::info!("zrox_load: trainer disabled (LARP_NO_MODS=1)");
            return Ok(Mode::Off);
        }
        let dir = exe_dir();
        let dll_candidates = [
            dir.join("zrox").join("zrox_trainer.dll"),
            PathBuf::from("zrox/zrox_trainer.dll"),
        ];
        let dll_path = find_dll(non_empty_env("LARP_ZROX_DLL"), &dll_candidates)?;
        let config = std::env::var("LARP_ZROX_CONFIG")
            .ok()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| SAFE_TRAINER_CONFIG.to_owned());
        return Ok(Mode::Trainer { dll_path, config });
    }
    Ok(Mode::Off)
}

fn resolve_tour_path(spec: &str, exe_dir: &Path) -> Result<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_file() {
        return Ok(std::fs::canonicalize(&direct).unwrap_or(direct));
    }
    let named = if spec.ends_with(".txt") { spec.to_owned() } else { format!("{spec}.txt") };
    let candidates = [
        PathBuf::from("scripts/bench/tours").join(&named),
        exe_dir.join("tours").join(&named),
        exe_dir.join("../../scripts/bench/tours").join(&named),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(std::fs::canonicalize(c).unwrap_or_else(|_| c.clone()));
        }
    }
    bail!("LARP_BENCH tour file not found: '{spec}' (also checked scripts/bench/tours/{named})")
}

/// Reserved ±2 GiB RWX VA range right after the mapped game image so later DLL
/// loads / heaps cannot crowd out `.zrox` placement before `spawn_main()`.
pub struct Reservation {
    pub base: usize,
    pub section_rva: u32,
    pub size: usize,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.base != 0 {
            #[cfg(windows)]
            // SAFETY: releasing an unused reservation created by `reserve_near`.
            unsafe {
                windows_sys::Win32::System::Memory::VirtualFree(
                    self.base as *mut c_void,
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                );
            }
        }
    }
}

/// Reserves `reserve_bytes` of free VA within +2 GiB above `image_base + size_of_image`
/// immediately after `larp_loader::load()` so rel32 jumps from `0x01BA_E8B0` always reach.
#[cfg(windows)]
pub fn reserve_near(image_base: usize, size_of_image: u32, reserve_bytes: usize) -> Option<Reservation> {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        VirtualQuery,
    };
    const GRAIN: usize = 0x1_0000;
    const REACH: usize = 0x7FC0_0000;
    let size = reserve_bytes.max(0x40_0000).next_multiple_of(GRAIN);
    let mut at = (image_base + size_of_image as usize).next_multiple_of(GRAIN);
    let limit = image_base.saturating_add(REACH);
    while at.saturating_add(size) < limit {
        // SAFETY: querying our own process VA space.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 {
            break;
        }
        let end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if mbi.State == MEM_FREE && end >= at.saturating_add(size) {
            // SAFETY: reserving free region at 64 KiB-aligned `at`.
            let got = unsafe { VirtualAlloc(at as *const c_void, size, MEM_RESERVE, PAGE_EXECUTE_READWRITE) };
            if got as usize == at {
                let section_rva = (at - image_base) as u32;
                return Some(Reservation { base: at, section_rva, size });
            }
        }
        at = end.next_multiple_of(GRAIN);
    }
    None
}

#[cfg(not(windows))]
pub fn reserve_near(_image_base: usize, _size_of_image: u32, _reserve_bytes: usize) -> Option<Reservation> {
    None
}

/// Pre-seeds `sw.game_priority = 0` in the trainer store file (only if absent)
/// so Z-ROX trainer does not fight ButterCreme's thread/process priority policy.
fn preseed_trainer_store(title_dir: &Path) {
    let candidates = [
        title_dir.join("mods").join("zrox-trainer").join("store.txt"),
        title_dir.join("Data").join("store.txt"),
    ];
    for p in candidates {
        if p.exists() {
            continue;
        }
        if let Some(parent) = p.parent()
            && parent.is_dir()
        {
            let _ = std::fs::write(&p, "sw.game_priority = 0\n");
        }
    }
}

/// Links, rebases, maps, and activates the requested Z-ROX mod in-process right
/// before `spawn_main()`. Zero-cost no-op when [`Mode::Off`].
pub fn install(
    image: &LoadedImage,
    original_exe: &[u8],
    reservation: Option<Reservation>,
    title_dir: &Path,
) -> Result<()> {
    let mode = detect_mode()?;
    let (mode_tag, mod_name, dll_path, config) = match &mode {
        Mode::Off => return Ok(()),
        Mode::Bench { tour_path, dll_path, phases_out, auto_exit } => {
            larp_hle::bench_ipc::set_profile_trigger(larp_hle::profile::key);
            larp_hle::bench_ipc::init(tour_path, phases_out.clone(), *auto_exit)
                .map_err(anyhow::Error::msg)?;
            println!(
                "zrox           BENCHMARK DIRECTOR LOADED (KLVS and Z-ROX) — tour: {}",
                tour_path.display()
            );
            ("bench", "zrox_bench", dll_path.clone(), BENCH_CONFIG.to_owned())
        }
        Mode::Trainer { dll_path, config } => {
            preseed_trainer_store(title_dir);
            println!(
                "zrox           OPT-IN TRAINER LOADED (KLVS and Z-ROX) — F4 opens menu; disable for perf/crash reports"
            );
            ("trainer", "zrox_trainer", dll_path.clone(), config.clone())
        }
    };

    let dll_bytes = std::fs::read(&dll_path)
        .with_context(|| format!("reading Z-ROX mod DLL {}", dll_path.display()))?;
    let mod_input = ModInput { name: mod_name.to_owned(), dll: &dll_bytes, config };
    let needed = zrox_link::estimate_section_size(std::slice::from_ref(&mod_input))
        .map_err(anyhow::Error::msg)?;

    let mut res = match reservation {
        Some(r) if r.size >= needed => r,
        _ => reserve_near(image.base(), image.info().size_of_image, needed)
            .ok_or_else(|| anyhow::anyhow!("zrox_load: no free VA within +2 GiB of game image ({needed} bytes needed)"))?,
    };

    let mut linked = zrox_link::link_section(
        original_exe,
        std::slice::from_ref(&mod_input),
        &SUPPORTED,
        res.section_rva,
    )
    .map_err(|e| anyhow::anyhow!("zrox_link refused image/mod: {e}"))?;

    if linked.section.len() > res.size {
        bail!(
            "zrox_load: linked section ({} bytes) exceeded reserved VA ({} bytes)",
            linked.section.len(),
            res.size
        );
    }
    linked.rebase_to(image.base() as u64).map_err(anyhow::Error::msg)?;

    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // SAFETY: committing inside our own reserved VA range `res.base..res.base + res.size`.
        let committed = unsafe {
            VirtualAlloc(
                res.base as *const c_void,
                linked.section.len(),
                MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            )
        };
        if committed as usize != res.base {
            bail!("zrox_load: VirtualAlloc(MEM_COMMIT) at {:#x} failed", res.base);
        }
        // SAFETY: committed RWX memory of `linked.section.len()` bytes; no title thread runs yet.
        unsafe {
            std::ptr::copy_nonoverlapping(
                linked.section.as_ptr(),
                res.base as *mut u8,
                linked.section.len(),
            );
            FlushInstructionCache(GetCurrentProcess(), res.base as *const c_void, linked.section.len());
        }
    }

    // Disarm Drop on Reservation now that `.zrox` is permanently live for the process.
    let section_va = res.base;
    res.base = 0;

    // Verify the live bytes at `hook_site` match `hook_old` before patching.
    let hook_va = image.base() + linked.hook_site as usize;
    // SAFETY: `hook_site` is inside the mapped game image and verified by `zrox_link::check_game`.
    let live_bytes = unsafe { std::slice::from_raw_parts(hook_va as *const u8, linked.hook_old.len()) };
    if live_bytes != linked.hook_old.as_slice() {
        bail!(
            "zrox_load: live bytes at hook site {:#x} changed before Z-ROX patch (expected {:02x?}, found {:02x?})",
            linked.hook_site,
            linked.hook_old,
            live_bytes
        );
    }

    // SAFETY: no title threads running yet; `hook_site` is verified and trampoline is committed.
    unsafe {
        larp_loader::patch(hook_va, &linked.hook_old, &linked.hook_new)
            .map_err(|e| anyhow::anyhow!("zrox_load: failed to patch hook at {hook_va:#x}: {e}"))?;
    }

    larp_loader::set_zrox_mode(mode_tag);
    tracing::info!(
        mode = mode_tag,
        dll = %dll_path.display(),
        section_va = format_args!("{section_va:#x}"),
        section_bytes = linked.section.len(),
        relocs = linked.new_relocs.len(),
        imports = linked.imports_resolved,
        hook_site = format_args!("{:#x}", linked.hook_site),
        hook_entry = format_args!("{:#x}", linked.hook_entry),
        "zrox_load: in-process .zrox section linked and hooked (KLVS and Z-ROX)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{SAFE_TRAINER_CONFIG, requested_from, trainer_allowed};

    #[test]
    fn safe_trainer_config_avoids_f11_profiler_collision() {
        assert!(SAFE_TRAINER_CONFIG.contains("spawn_prop = \"none\""));
        assert!(!SAFE_TRAINER_CONFIG.contains("\"F11\""));
    }

    #[test]
    fn no_mods_disables_trainer_but_keeps_bench() {
        assert!(!trainer_allowed(true, true, false));
        assert!(!trainer_allowed(true, false, true));
        assert!(trainer_allowed(false, true, false));
        assert!(!requested_from(false, true, true, true));
        assert!(requested_from(true, false, false, true));
        assert!(requested_from(true, true, false, true));
        assert!(requested_from(false, true, false, false));
    }
}
