//! PS5 Pro console quality profile (`W14E-4` + `W17E-2`, adapted from
//! `84-victory-ma` `e556164` and `01-vodka` `574b2a7a`, GPL-3.0-or-later).
//!
//! Runs on Xbox Series X memory budgets with the 48 curated high-detail native
//! overrides (including the 8 `574b2a7a` detail upgrades while leaving HDR,
//! display, upscaler, and density untouched) plus vendor-aware NVIDIA defaults
//! (`ray_reconstruction = auto`, `reflex = boost`). Switching back to Series X
//! or Series S (`LARP_PS5_PRO=0`) reverts only entries that still match this
//! preset, leaving manual user tweaks intact.

use std::path::Path;

/// Curated PS5 Pro native detail overrides applied on top of Series X.
pub(crate) const DETAIL: &[(&str, &str)] = &[
    ("bvh_quality", "ultra"),
    ("rt_directional_shadows", "medium"),
    ("rt_lod_light_shadows", "on"),
    ("rt_dynamic_shadows", "on"),
    ("global_illumination_quality", "high"),
    ("reflection_quality", "ultra"),
    ("full_reflections", "on"),
    ("mirror_quality", "high"),
    ("directional_shadow_quality", "high"),
    ("local_shadow_quality", "high"),
    ("shadow_soft_shadows", "high"),
    ("directional_screen_space_shadow_quality", "1"),
    ("lighting_quality", "high"),
    ("particle_quality", "high"),
    ("subsurface_scatter_quality", "high"),
    ("tessellation", "high"),
    ("texture_quality", "high"),
    ("volumetrics_quality", "high"),
    ("water_quality", "high"),
    ("async_compute_enabled", "on"),
    ("damage_models_enabled", "on"),
    ("decal_quality", "high"),
    ("decoration_resolution_shift", "0"),
    ("deepsurface_quality", "high"),
    ("fur_display_quality", "high"),
    ("hair_gpu_memory_budget", "high"),
    ("hair_simulation_quality", "high"),
    ("texture_streaming_quality", "high"),
    ("ped_max_texture_quality", "ultra"),
    ("ped_prop_max_texture_quality", "ultra"),
    ("pom_quality", "high"),
    ("shadow_alpha_shadow_quality", "high"),
    ("shadow_alpha_tinted_shadows", "on"),
    ("shadow_grass_shadows", "high"),
    ("shadow_long_shadows", "on"),
    ("shadow_particle_shadows", "on"),
    ("tree_tessellation_enabled", "off"),
    ("vehicle_max_texture_quality", "ultra"),
    ("vehicle_hd_count", "2"),
    ("volumetrics_lighting_quality", "medium"),
    ("volumetrics_raymarch_resolution_unclamped", "on"),
    ("water_lighting_quality", "high"),
    ("water_simulation_quality", "high"),
    ("water_surface_wave_sim_quality", "high"),
    ("weapon_max_texture_quality", "high"),
    ("map_msaa", "on"),
    ("vrs_enabled", "off"),
    ("timecycle_quality", "medium"),
];

/// Vendor-aware NVIDIA extras layered on top of [`DETAIL`] when running on an
/// NVIDIA GPU (`ray_reconstruction = auto` matches `larp_game::settings::SETTINGS`).
pub(crate) const NVIDIA_EXTRAS: &[(&str, &str)] = &[
    ("ray_reconstruction", "auto"),
    ("reflex", "boost"),
];

/// Collects the full PS5 Pro target list for the detected GPU vendor.
pub(crate) fn target_entries(nvidia: bool) -> Vec<(&'static str, &'static str)> {
    let mut entries = Vec::with_capacity(DETAIL.len() + if nvidia { NVIDIA_EXTRAS.len() } else { 0 });
    entries.extend_from_slice(DETAIL);
    if nvidia {
        entries.extend_from_slice(NVIDIA_EXTRAS);
    }
    entries
}

/// Filters [`target_entries`] down to `(key, value)` pairs currently registered
/// in `larp_game::settings::SETTINGS` with a matching choice value so callers
/// never panic or emit unknown keys into `settings.ini`.
pub(crate) fn supported_entries(nvidia: bool) -> Vec<(&'static str, &'static str)> {
    target_entries(nvidia)
        .into_iter()
        .filter(|&(key, value)| {
            larp_game::settings::SETTINGS.iter().any(|s| {
                s.key == key && s.choices.iter().any(|c| c.text == value)
            })
        })
        .collect()
}

/// Returns whether a majority of the active settings match the PS5 Pro preset.
pub(crate) fn is_majority_active(current: &[(&str, &str)], nvidia: bool) -> bool {
    let entries = supported_entries(nvidia);
    if entries.is_empty() {
        return false;
    }
    let matches = entries
        .iter()
        .filter(|&&(k, v)| current.iter().any(|&(ck, cv)| ck == k && cv == v))
        .count();
    matches * 2 > entries.len()
}

/// Computes the minimal revert diff when switching off PS5 Pro: only keys
/// whose current value still matches the preset revert (`"on"` for `reflex`
/// when `dlss_active`, otherwise `"default"`). Manual user edits are kept.
pub(crate) fn revert_entries<'a>(
    current: &[(&'a str, &'a str)],
    nvidia: bool,
    dlss_active: bool,
) -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    for (key, pro_val) in target_entries(nvidia) {
        if current.iter().any(|&(ck, cv)| ck == key && cv == pro_val) {
            let fallback = if key == "reflex" && dlss_active {
                "on"
            } else {
                "default"
            };
            out.push((key, fallback));
        }
    }
    out
}

fn parse_ini_pairs(text: &str) -> Vec<(&str, &str)> {
    text.lines()
        .filter_map(|line| {
            let stripped = line.split('#').next()?.split(';').next()?.trim();
            let (k, v) = stripped.split_once('=')?;
            let (k, v) = (k.trim(), v.trim());
            (!k.is_empty() && !v.is_empty()).then_some((k, v))
        })
        .collect()
}

fn update_ini_text(text: &str, updates: &[(&str, &str)]) -> (String, usize) {
    let mut seen = vec![false; updates.len()];
    let mut changed = 0usize;
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            out.push(line.to_owned());
            continue;
        }
        let body = line.split('#').next().unwrap_or(line).split(';').next().unwrap_or(line);
        let body_trimmed = body.trim_end();
        if let Some((k, v)) = body_trimmed.split_once('=') {
            let key = k.trim();
            if let Some(idx) = updates.iter().position(|&(uk, _)| uk == key) {
                seen[idx] = true;
                let new_val = updates[idx].1;
                if v.trim() != new_val {
                    changed += 1;
                }
                let comment = &line[body_trimmed.len()..];
                let lead = &line[..line.len() - trimmed.len()];
                out.push(format!("{lead}{key} = {new_val}{comment}"));
                continue;
            }
        }
        out.push(line.to_owned());
    }
    for (idx, &(k, v)) in updates.iter().enumerate() {
        if !seen[idx] {
            out.push(format!("{k} = {v}"));
            changed += 1;
        }
    }
    let mut joined = out.join(eol);
    if !joined.is_empty() {
        joined.push_str(eol);
    }
    (joined, changed)
}

#[cfg(windows)]
fn is_primary_gpu_nvidia() -> bool {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
    };
    const NVIDIA_VENDOR_ID: u32 = 0x10DE;
    // SAFETY: standard COM factory creation with no preconditions.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return false;
    };
    let mut best: Option<(u64, bool)> = None;
    for index in 0..32u32 {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
            continue;
        }
        let vram = desc.DedicatedVideoMemory as u64;
        if best.is_none_or(|(best_vram, _)| vram > best_vram) {
            best = Some((vram, desc.VendorId == NVIDIA_VENDOR_ID));
        }
    }
    best.is_some_and(|(_, nv)| nv)
}

#[cfg(not(windows))]
fn is_primary_gpu_nvidia() -> bool {
    false
}

fn write_ini_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ini.ps5pro.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// Applies (`LARP_PS5_PRO=1`) or reverts (`LARP_PS5_PRO=0`, only if majority
/// active) the PS5 Pro preset in `settings_file` before `larp_hle::settings::load`.
/// Zero-cost no-op when `LARP_PS5_PRO` is unset.
pub(crate) fn apply_if_requested(settings_file: &Path) {
    let Some(raw) = std::env::var("LARP_PS5_PRO").ok() else {
        return;
    };
    let want = match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => true,
        "0" | "off" | "false" | "no" => false,
        other => {
            tracing::warn!(raw = other, "ps5_pro: ignoring invalid LARP_PS5_PRO (expected 0/1)");
            return;
        }
    };
    let nvidia = is_primary_gpu_nvidia();
    let existing = std::fs::read_to_string(settings_file).unwrap_or_default();
    let current = parse_ini_pairs(&existing);
    let updates = if want {
        supported_entries(nvidia)
    } else if is_majority_active(&current, nvidia) {
        let dlss_active = current
            .iter()
            .any(|&(k, v)| k == "upscaler" && v.eq_ignore_ascii_case("dlss"));
        revert_entries(&current, nvidia, dlss_active)
    } else {
        return;
    };
    let (next, changed) = update_ini_text(&existing, &updates);
    if changed == 0 {
        return;
    }
    match write_ini_atomic(settings_file, &next) {
        Ok(()) => tracing::info!(
            enable = want,
            nvidia,
            changed,
            total = updates.len(),
            "ps5_pro: updated settings.ini preset entries (LARP_PS5_PRO)"
        ),
        Err(e) => tracing::warn!(
            path = %settings_file.display(),
            error = %e,
            "ps5_pro: failed to update settings.ini"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn detail_table_has_48_unique_entries_with_574b2a7a_upgrades_and_preserves_hdr() {
        assert_eq!(DETAIL.len(), 48);
        let mut seen = HashSet::new();
        for &(key, val) in DETAIL {
            assert!(!key.is_empty() && !val.is_empty());
            assert!(seen.insert(key), "duplicate PS5 Pro key: {key}");
            assert!(!key.starts_with("hdr"), "PS5 Pro preset must preserve HDR setting: {key}");
        }
        assert_eq!(target_entries(false).len(), 48);
        assert_eq!(target_entries(true).len(), 50);
        for expected in [
            ("reflection_quality", "ultra"),
            ("full_reflections", "on"),
            ("volumetrics_quality", "high"),
            ("texture_streaming_quality", "high"),
            ("ped_max_texture_quality", "ultra"),
            ("ped_prop_max_texture_quality", "ultra"),
            ("weapon_max_texture_quality", "high"),
            ("vrs_enabled", "off"),
        ] {
            assert!(DETAIL.contains(&expected), "missing upgraded PS5 Pro entry: {expected:?}");
        }
        // Existing HDR lines remain untouched across preset updates.
        let ini = "hdr = on\nhdr_paper_white = 200\nreflection_quality = medium\n";
        let (updated, changed) = update_ini_text(ini, DETAIL);
        assert!(changed > 0);
        assert!(updated.contains("hdr = on\n"));
        assert!(updated.contains("hdr_paper_white = 200\n"));
        assert!(updated.contains("reflection_quality = ultra\n"));
        assert!(updated.contains("vrs_enabled = off\n"));
    }

    #[test]
    fn nvidia_extras_match_larp_game_settings_and_revert_preserves_user_edits() {
        let supported = supported_entries(true);
        assert!(supported.iter().any(|&(k, v)| k == "ray_reconstruction" && v == "auto"));
        assert!(supported.iter().any(|&(k, v)| k == "reflex" && v == "boost"));

        // Manual override of `reflex` stays untouched while `ray_reconstruction` reverts.
        let current = [("ray_reconstruction", "auto"), ("reflex", "on")];
        let reverted = revert_entries(&current, true, true);
        assert_eq!(reverted, vec![("ray_reconstruction", "default")]);

        let current_pro = [("ray_reconstruction", "auto"), ("reflex", "boost")];
        let reverted_dlss = revert_entries(&current_pro, true, true);
        assert!(reverted_dlss.contains(&("reflex", "on")));
        assert!(reverted_dlss.contains(&("ray_reconstruction", "default")));
    }

    #[test]
    fn update_ini_text_preserves_comments_and_tracks_changes() {
        let initial = "# header\nreflex = on # keep comment\nfoo = bar\n";
        let (updated, changed) = update_ini_text(
            initial,
            &[("reflex", "boost"), ("foo", "bar"), ("ray_reconstruction", "on")],
        );
        assert_eq!(changed, 2);
        assert!(updated.contains("# header\n"));
        assert!(updated.contains("reflex = boost # keep comment\n"));
        assert!(updated.contains("foo = bar\n"));
        assert!(updated.contains("ray_reconstruction = on\n"));
    }
}
