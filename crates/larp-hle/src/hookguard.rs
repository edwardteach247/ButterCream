//! `LARP_HOOK_CATCH` (default ON; `=0`/`off` lets panics abort, `=report` logs
//! and re-unwinds): catches Rust panics inside hook bodies before they cross an
//! `extern "C"`/`extern "system"` ABI boundary, logs them once per hook, and
//! falls back cleanly to the title's own behavior.
//!
//! Zero cost on the non-panicking fast path (x86-64 table-driven unwinding;
//! `caught` is `#[cold] #[inline(never)]`).

use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    Report,
    Act,
}

pub(crate) fn parse(v: Option<&str>) -> Mode {
    match v.map(str::trim).unwrap_or("1") {
        "0" | "off" | "false" => Mode::Off,
        "report" => Mode::Report,
        _ => Mode::Act,
    }
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("LARP_HOOK_CATCH").ok().as_deref()))
}

static CAUGHT: AtomicU64 = AtomicU64::new(0);
static FELL_BACK: AtomicU64 = AtomicU64::new(0);
static BY_HOOK: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// Runs our part `f` of hook `name`; on a panic, returns `R::default()` in
/// `Mode::Act` or re-unwinds otherwise. Never wrap calls into title code.
#[inline(always)]
pub fn guard<R: Default>(name: &'static str, f: impl FnOnce() -> R) -> R {
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            caught(name, p, true);
            R::default()
        }
    }
}

/// As [`guard`], with `fallback` standing for our part on a panic.
#[inline(always)]
#[allow(dead_code)]
pub fn guard_or<R>(name: &'static str, fallback: impl FnOnce() -> R, f: impl FnOnce() -> R) -> R {
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            caught(name, p, true);
            fallback()
        }
    }
}

/// Body of a hook that replaces a title function whole (no fallback).
#[inline(always)]
#[allow(dead_code)]
pub fn guard_replaced<R>(name: &'static str, f: impl FnOnce() -> R) -> R {
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            caught(name, p, false);
            std::panic::resume_unwind(Box::new("hook guard: unreachable"))
        }
    }
}

fn message(p: &(dyn Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "(non-string panic)".to_owned()
    }
}

#[cold]
#[inline(never)]
fn caught(name: &'static str, p: Box<dyn Any + Send>, can_fall_back: bool) {
    let n = CAUGHT.fetch_add(1, Relaxed) + 1;
    let first = {
        let mut by = BY_HOOK.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|(h, _)| *h == name) {
            Some((_, c)) => {
                *c += 1;
                false
            }
            None => {
                by.push((name, 1));
                true
            }
        }
    };
    let mode = mode();
    let falls_back = mode == Mode::Act && can_fall_back;
    if first || !falls_back {
        let text = format!(
            "hook guard: panic #{n} in `{name}`: {} ({})",
            message(&*p),
            if falls_back {
                "falling back to title behavior"
            } else {
                "re-unwinding"
            }
        );
        eprintln!("{text}");
        tracing::error!("{text}");
    }
    if falls_back {
        FELL_BACK.fetch_add(1, Relaxed);
        return;
    }
    std::panic::resume_unwind(p);
}

#[allow(dead_code)]
pub fn caught_count() -> u64 {
    CAUGHT.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes() {
        assert_eq!(parse(None), Mode::Act);
        assert_eq!(parse(Some("1")), Mode::Act);
        assert_eq!(parse(Some("report")), Mode::Report);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("off")), Mode::Off);
    }
}
