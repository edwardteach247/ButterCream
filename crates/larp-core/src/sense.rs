//! Safe settings coherency guard (`05-larp-dilih`, GPL-3.0-or-later):
//! blocks known-breaking developer switches unless `LARP_DEV=1` and clamps
//! nonsensical memory budgets (`--card-budget` / `--stream-budget`) to safe floors.

use std::cell::Cell;
use std::collections::HashSet;
use std::fmt::Display;
use std::sync::Mutex;

fn first(key: &str, asked: &str) -> bool {
    static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    said.get_or_insert_with(HashSet::new)
        .insert(format!("{key}\0{asked}"))
}

pub fn blocked(key: &str, asked: impl Display, breaks: &str, safe: impl Display) {
    let asked = asked.to_string();
    if first(key, &asked) {
        eprintln!("settings       WARNING: {key} {asked} is not allowed (breaks {breaks}); using {safe}");
    }
}

pub fn allowed(key: &str, asked: impl Display, breaks: &str) {
    let asked = asked.to_string();
    if first(key, &asked) {
        eprintln!("settings       WARNING: {key} {asked} breaks {breaks}; allowed because LARP_DEV=1");
    }
}

pub fn fixed(key: &str, asked: impl Display, why: &str, using: impl Display) {
    let asked = asked.to_string();
    if first(key, &asked) {
        eprintln!("settings       WARNING: {key} {asked} makes no sense ({why}); using {using}");
    }
}

thread_local! {
    static DEV_HERE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[doc(hidden)]
pub fn dev_for_this_thread(on: Option<bool>) {
    DEV_HERE.with(|d| d.set(on));
}

pub fn dev() -> bool {
    DEV_HERE.with(Cell::get).unwrap_or_else(|| {
        std::env::var("LARP_DEV").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "true" | "yes"
            )
        })
    })
}

pub fn locked(key: &str) -> bool {
    let _ = key;
    !dev()
}

#[must_use]
pub fn refuse(key: &str, asked: impl Display, breaks: &str, safe: impl Display) -> bool {
    if locked(key) {
        blocked(key, asked, breaks, safe);
        true
    } else {
        allowed(key, asked, breaks);
        false
    }
}

pub struct Breaking {
    pub name: &'static str,
    pub bad: &'static [&'static str],
    pub breaks: &'static str,
    pub evidence: &'static str,
}

pub const BREAKING: &[Breaking] = &[
    Breaking {
        name: "LARP_NVIDIA_SHADOW_REPLACE",
        bad: &["1"],
        breaks: "the shadows: 16x16 blocks with soft/lamp shadows above Low; NVIDIA OOMs compiling it",
        evidence: "#180",
    },
    Breaking {
        name: "LARP_AMD_GLASS_PREPASS",
        bad: &["1"],
        breaks: "the game on AMD cards: amdxc64 crashes compiling breakable-glass prepass",
        evidence: "dfb445b01",
    },
    Breaking {
        name: "LARP_NO_SCREEN_GRADIENT",
        bad: &["1"],
        breaks: "the sky: blocks around the sun on some systems",
        evidence: "#203",
    },
    Breaking {
        name: "LARP_SHIFT_CLAMP",
        bad: &[],
        breaks: "the GPU: device removed at load",
        evidence: "PERF-SO-arm1",
    },
    Breaking {
        name: "LARP_CLAMP_RANGE",
        bad: &[],
        breaks: "the GPU: device removed at load",
        evidence: "PERF-SO-arm2",
    },
];

fn breaks(b: &Breaking, value: &str) -> bool {
    let v = value.trim();
    if b.bad.is_empty() {
        !matches!(
            v.to_ascii_lowercase().as_str(),
            "" | "0" | "off" | "false" | "no"
        )
    } else {
        b.bad.iter().any(|bad| v.eq_ignore_ascii_case(bad))
    }
}

fn held_back<'a>(env: impl Fn(&str) -> Option<String>) -> Vec<(&'a Breaking, String)> {
    BREAKING
        .iter()
        .filter_map(|b| env(b.name).filter(|v| breaks(b, v)).map(|v| (b, v)))
        .collect()
}

/// `value` of the variable `name` without the white space around it, when it is one of ours
/// (`LARP_*`, `DARNER_*`) and has any.
fn trimmed<'a>(name: &str, value: &'a str) -> Option<&'a str> {
    let ours = name.starts_with("LARP_") || name.starts_with("DARNER_");
    Some(value.trim()).filter(|t| ours && t.len() != value.len())
}

/// Takes the white space around the values of our variables out of this process's environment, so
/// every switch reads `1 ` as `1`: cmd's `set LARP_X=1 && larp ...` stores the space before `&&`.
///
/// # Safety
/// Call at the start, before any other thread runs (it changes the environment).
pub unsafe fn trim_env() {
    let vars: Vec<_> = std::env::vars_os().collect();
    for (name, value) in &vars {
        if let (Some(n), Some(v)) = (name.to_str(), value.to_str())
            && let Some(t) = trimmed(n, v)
        {
            // SAFETY: the caller's: no other thread yet.
            unsafe { std::env::set_var(name, t) };
        }
    }
}

/// Removes known-breaking env switches unless `LARP_DEV=1`.
///
/// # Safety
/// Call once at process startup before spawning worker threads.
pub unsafe fn scrub_env() {
    let dev = dev();
    for (b, value) in held_back(|name| std::env::var(name).ok()) {
        if dev {
            eprintln!(
                "settings       WARNING: {}={value} breaks {} ({}); kept because LARP_DEV=1",
                b.name, b.breaks, b.evidence
            );
        } else {
            blocked(
                b.name,
                &value,
                b.breaks,
                "unset (set LARP_DEV=1 to override)",
            );
            // SAFETY: startup single-threaded environment mutation.
            unsafe { std::env::remove_var(b.name) };
        }
    }
}

pub const LEAST_BUDGET_MB: u64 = 1536;

/// Clamps `--card-budget` / `--stream-budget` to a safe minimum (1536 MB).
pub fn budget_mb(option: &str, asked: Option<u64>) -> Option<u64> {
    match asked? {
        0 => {
            fixed(option, "0", "a budget of no memory", "none (the default)");
            None
        }
        mb if mb < LEAST_BUDGET_MB => {
            fixed(
                option,
                mb,
                "too little memory for the title's streaming",
                LEAST_BUDGET_MB,
            );
            Some(LEAST_BUDGET_MB)
        }
        mb => Some(mb),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(set: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| set.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned())
    }

    #[test]
    fn breaking_values_are_held_back_and_budgets_clamped() {
        let names = |set: &[(&str, &str)]| -> Vec<&'static str> {
            held_back(env(set)).into_iter().map(|(b, _)| b.name).collect()
        };
        assert_eq!(names(&[("LARP_NVIDIA_SHADOW_REPLACE", "1")]), ["LARP_NVIDIA_SHADOW_REPLACE"]);
        assert!(names(&[("LARP_NVIDIA_SHADOW_REPLACE", "0")]).is_empty());
        assert_eq!(names(&[("LARP_SHIFT_CLAMP", "on")]), ["LARP_SHIFT_CLAMP"]);
        assert_eq!(budget_mb("--card-budget", None), None);
        assert_eq!(budget_mb("--card-budget", Some(0)), None);
        assert_eq!(budget_mb("--card-budget", Some(64)), Some(LEAST_BUDGET_MB));
        assert_eq!(budget_mb("--stream-budget", Some(6144)), Some(6144));
    }

    #[test]
    fn white_space_around_our_values_is_trimmed() {
        assert_eq!(trimmed("LARP_DEV", "1 "), Some("1"));
        assert_eq!(trimmed("LARP_STALL_S", " 30\t"), Some("30"));
        assert_eq!(trimmed("DARNER_DS_TRIGGER_RUMBLE", "wall "), Some("wall"));
        assert_eq!(trimmed("LARP_DEV", "1"), None);
        assert_eq!(trimmed("LARP_CACHE_DIR", "C:\\a b"), None);
        assert_eq!(trimmed("PATH", "C:\\x "), None);
    }
}
