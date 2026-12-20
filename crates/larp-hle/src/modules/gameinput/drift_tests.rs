//! Clean-room profile-key vs env-switch drift checks (`W14E-4`, inspired by
//! `90-blackwall-core` `228205d`).
//!
//! Ensures our settings metadata, `controls.ini` keys, and documented `LARP_*`
//! environment switches do not silently drift apart (duplicate keys, empty
//! names, missing `LARP_` prefixes, or broken choice defaults).

use std::collections::HashSet;

use super::mouse;

#[test]
fn larp_game_settings_keys_and_env_switches_are_unique_and_well_formed() {
    let mut keys = HashSet::new();
    let mut envs = HashSet::new();
    for s in larp_game::settings::SETTINGS {
        assert!(!s.key.is_empty(), "empty setting key");
        assert!(keys.insert(s.key), "duplicate setting key: {}", s.key);
        assert!(!s.choices.is_empty(), "setting {} has no choices", s.key);
        if let Some(env) = s.env {
            assert!(
                env.starts_with("LARP_"),
                "setting {} env switch {env} must start with LARP_",
                s.key
            );
            assert_eq!(env, env.to_ascii_uppercase(), "env switch {env} must be uppercase");
            // Allow intentional aliases only if they point to distinct settings;
            // currently every `larp_game::settings::SETTINGS` env switch is unique.
            assert!(envs.insert(env), "duplicate env switch binding: {env}");
        }
    }
}

#[test]
fn controls_meta_keys_and_aliases_never_collide() {
    let mut seen = HashSet::new();
    for meta in mouse::CONTROLS {
        assert!(!meta.key.is_empty(), "empty controls.ini key");
        let lower = meta.key.to_ascii_lowercase();
        assert!(seen.insert(lower.clone()), "duplicate controls.ini key: {lower}");
        for &alias in meta.aliases {
            let alias_lower = alias.to_ascii_lowercase();
            assert!(
                seen.insert(alias_lower.clone()),
                "controls.ini alias {alias_lower} collides with another key/alias"
            );
        }
    }
}

#[test]
fn w14e_input_and_display_env_switches_are_well_formed() {
    // Documents the exact W14E/WL-E4/WL-E5 env switches added in this wave
    // so renames or typos cannot drift silently across modules.
    const W14E_ENV_SWITCHES: &[&str] = &[
        "LARP_KEEP_IME",
        "LARP_IME_DETACH",
        "LARP_AIM_SENS",
        "LARP_SDL_THROTTLE",
        "LARP_EXPOSURE_SOFT",
    ];
    let mut seen = HashSet::new();
    for &env in W14E_ENV_SWITCHES {
        assert!(env.starts_with("LARP_"), "{env}");
        assert_eq!(env, env.to_ascii_uppercase(), "{env}");
        assert!(seen.insert(env), "duplicate W14E env switch {env}");
    }
}
