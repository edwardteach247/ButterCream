//! PS5 Pro console quality profile (`W14E-4`, adapted from `84-victory-ma`
//! `e556164`, GPL-3.0-or-later).
//!
//! Runs on Xbox Series X memory budgets with the 47 curated high-detail native
//! overrides plus vendor-aware NVIDIA defaults (`ray_reconstruction = on`,
//! `reflex = boost`). Switching back to Series X or Series S reverts only
//! entries that still match this preset, leaving manual user tweaks intact.
//!
//! NOTE: Integration requires a 1-line `mod ps5_pro;` in `apps/larp/src/main.rs`
//! and wiring into `crates/larp-hle/src/settings/` (plus adding any of the 47
//! granular title setting keys not yet present in `larp_game::settings::SETTINGS`).

/// Curated PS5 Pro native detail overrides applied on top of Series X.
#[allow(dead_code)]
pub(crate) const DETAIL: &[(&str, &str)] = &[
    ("bvh_quality", "ultra"),
    ("rt_directional_shadows", "medium"),
    ("rt_lod_light_shadows", "on"),
    ("rt_dynamic_shadows", "on"),
    ("global_illumination_quality", "high"),
    ("reflection_quality", "high"),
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
    ("volumetrics_quality", "medium"),
    ("water_quality", "high"),
    ("async_compute_enabled", "on"),
    ("damage_models_enabled", "on"),
    ("decal_quality", "high"),
    ("decoration_resolution_shift", "0"),
    ("deepsurface_quality", "high"),
    ("fur_display_quality", "high"),
    ("hair_gpu_memory_budget", "high"),
    ("hair_simulation_quality", "high"),
    ("texture_streaming_quality", "medium"),
    ("ped_max_texture_quality", "high"),
    ("ped_prop_max_texture_quality", "high"),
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
    ("weapon_max_texture_quality", "medium"),
    ("map_msaa", "on"),
    ("vrs_enabled", "on"),
    ("timecycle_quality", "medium"),
];

/// Vendor-aware NVIDIA extras layered on top of [`DETAIL`] when running on an
/// NVIDIA GPU.
#[allow(dead_code)]
pub(crate) const NVIDIA_EXTRAS: &[(&str, &str)] = &[
    ("ray_reconstruction", "on"),
    ("reflex", "boost"),
];

/// Collects the full PS5 Pro target list for the detected GPU vendor.
#[allow(dead_code)]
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
#[allow(dead_code)]
pub(crate) fn supported_entries(nvidia: bool) -> Vec<(&'static str, &'static str)> {
    target_entries(nvidia)
        .into_iter()
        .filter(|&(key, value)| {
            larp_game::settings::SETTINGS.iter().any(|s| {
                s.key == key && s.choices.iter().any(|c| c.name == value)
            })
        })
        .collect()
}

/// Returns whether a majority of the active settings match the PS5 Pro preset.
#[allow(dead_code)]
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
#[allow(dead_code)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn detail_table_has_47_unique_entries_and_nvidia_extras() {
        assert_eq!(DETAIL.len(), 47);
        let mut seen = HashSet::new();
        for &(key, val) in DETAIL {
            assert!(!key.is_empty() && !val.is_empty());
            assert!(seen.insert(key), "duplicate PS5 Pro key: {key}");
        }
        assert_eq!(target_entries(false).len(), 47);
        assert_eq!(target_entries(true).len(), 49);
    }

    #[test]
    fn nvidia_extras_match_larp_game_settings_and_revert_preserves_user_edits() {
        let supported = supported_entries(true);
        assert!(supported.iter().any(|&(k, v)| k == "ray_reconstruction" && v == "on"));
        assert!(supported.iter().any(|&(k, v)| k == "reflex" && v == "boost"));

        // Manual override of `reflex` stays untouched while `ray_reconstruction` reverts.
        let current = [("ray_reconstruction", "on"), ("reflex", "on")];
        let reverted = revert_entries(&current, true, true);
        assert_eq!(reverted, vec![("ray_reconstruction", "default")]);

        let current_pro = [("ray_reconstruction", "on"), ("reflex", "boost")];
        let reverted_dlss = revert_entries(&current_pro, true, true);
        assert!(reverted_dlss.contains(&("reflex", "on")));
        assert!(reverted_dlss.contains(&("ray_reconstruction", "default")));
    }
}
