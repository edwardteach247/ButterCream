//! The console's 16-bit attribute pairs kept packed between stages (`LARP_HALF_PAIRS`;
//! ported from `26-mandy` `3b20bede0..4d56dfdb8` by `underlight3d`, GPL-3.0-or-later).
//!
//! When enabled, a vertex/mesh parameter of whole 16-bit rows travels packed (one `u32`
//! component per console dword, declared `nointerpolation`) and the pixel stage interpolates
//! halves via `attributeAtVertex` + `SV_Barycentrics`.
//!
//! ## Host Pairing Safety (`HOST_PAIRING_READY`)
//! Because a packed producer must run unpacked (`translate_unpacked`) when linked with a
//! replaced pixel shader or non-triangle topology (`unpacked_stages`), default-ON activation
//! on native Windows NVIDIA requires the host (`larp-gpu`) to opt in via
//! [`set_host_pairing_ready`] once `pipeline/host.rs` routes [`unpacked_stages`].
//! Explicitly setting `LARP_HALF_PAIRS=1`/`on`/`true`/`yes` always activates it immediately.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use super::container::SigElement;
use crate::native::StageIo;

/// Which 16-bit pairs travel packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// None: every 16-bit value a 32-bit component of its own (as before).
    Off,
    /// Every parameter of whole 16-bit rows.
    On,
}

/// The level `LARP_HALF_PAIRS` gives on this host ([`level_of`]).
pub fn level() -> Level {
    static ASKED: OnceLock<Option<Level>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| asked(std::env::var("LARP_HALF_PAIRS").ok().as_deref()));
    level_of_asked(asked, default_on())
}

fn asked(value: Option<&str>) -> Option<Level> {
    let value = value?.trim();
    let is = |words: [&str; 4]| words.iter().any(|w| value.eq_ignore_ascii_case(w));
    if is(["0", "off", "false", "no"]) {
        Some(Level::Off)
    } else if is(["1", "on", "true", "yes"]) {
        Some(Level::On)
    } else {
        None
    }
}

/// The level `value` gives on a host where the pairs are on by default or not.
pub fn level_of(value: Option<&str>, default_on: bool) -> Level {
    level_of_asked(asked(value), default_on)
}

fn level_of_asked(asked: Option<Level>, default_on: bool) -> Level {
    asked.unwrap_or(if default_on { Level::On } else { Level::Off })
}

/// Whether the host runs under Wine or Proton, as `larp-gpu` says when it makes the host.
static WINE: AtomicBool = AtomicBool::new(false);

/// Whether `larp-gpu` has wired [`unpacked_stages`] / [`super::translate_unpacked`] for
/// replaced stages and non-triangle topologies (guards default-ON activation so mixed
/// replaced+translated PSOs never mismatch signatures).
static HOST_PAIRING_READY: AtomicBool = AtomicBool::new(false);

/// Says whether the host runs under Wine or Proton.
pub fn set_wine(wine: bool) {
    WINE.store(wine, Ordering::Relaxed);
}

/// Whether the host runs under Wine or Proton, as [`set_wine`] said.
pub fn wine() -> bool {
    WINE.load(Ordering::Relaxed)
}

/// Signals that `larp-gpu` handles [`unpacked_stages`] (`translate_unpacked` for replaced
/// producers/consumers and non-triangle topologies), enabling the measured native-Windows
/// NVIDIA default when `LARP_HALF_PAIRS` is unset.
pub fn set_host_pairing_ready(ready: bool) {
    HOST_PAIRING_READY.store(ready, Ordering::Relaxed);
}

/// Whether `larp-gpu` has signalled unpacked-stage pairing readiness.
pub fn host_pairing_ready() -> bool {
    HOST_PAIRING_READY.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static TEST_HOST: std::cell::Cell<Option<(bool, bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// Whether the pairs are on by default on this host.
pub fn default_on() -> bool {
    let (nvidia, wine, ready) = host_facts();
    default_on_for(nvidia, wine, ready)
}

fn host_facts() -> (bool, bool, bool) {
    #[cfg(test)]
    if let Some(facts) = TEST_HOST.get() {
        return facts;
    }
    (super::host_nvidia(), wine(), host_pairing_ready())
}

fn default_on_for(nvidia: bool, wine: bool, host_ready: bool) -> bool {
    host_ready && nvidia && !wine
}

/// What a pipeline draws, as far as packed pairs go ([`unpacked_stages`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Primitive {
    /// Triangles (including console quads drawn as triangles).
    Triangles,
    /// Console rectangle lists (`rect_list_gs` copies integer outputs flat).
    Rectangles,
    /// Lines (`attributeAtVertex(2)` is undefined).
    Lines,
    /// Points (`attributeAtVertex(1..=2)` are undefined).
    Points,
}

/// Which stages of a pipeline run their program's translation with the pairs unpacked
/// (`translate_unpacked`): `(first_unpacked, pixel_unpacked)`.
pub fn unpacked_stages(
    first_packs: bool,
    first_replaced: bool,
    pixel: Option<bool>,
    primitive: Primitive,
) -> (bool, bool) {
    if first_replaced {
        return (false, pixel == Some(false));
    }
    if !first_packs {
        return (false, false);
    }
    match pixel {
        Some(true) => (true, false),
        Some(false) if primitive != Primitive::Triangles => (true, true),
        _ => (false, false),
    }
}

/// The startup summary line `(is_warning, line)` for `LARP_HALF_PAIRS`.
pub fn summary() -> (bool, String) {
    let (nvidia, wine, ready) = host_facts();
    summary_of_host(
        std::env::var("LARP_HALF_PAIRS").ok().as_deref(),
        nvidia,
        wine,
        ready,
    )
}

const ON: &str = "the 16-bit attribute pairs travel packed, one u32 per console dword; the pixel interpolates them from their vertices";
const OFF: &str =
    "each 16-bit attribute a 32-bit component of its own, as before the pairs were packed";

fn summary_of_host(value: Option<&str>, nvidia: bool, wine: bool, ready: bool) -> (bool, String) {
    let value = value.map(str::trim);
    match value {
        Some(on) if asked(Some(on)) == Some(Level::On) => {
            (false, format!("LARP_HALF_PAIRS={on}: on: {ON}"))
        }
        Some(off) if asked(Some(off)) == Some(Level::Off) => {
            (false, format!("LARP_HALF_PAIRS={off}: off: {OFF}"))
        }
        _ => {
            let on = default_on_for(nvidia, wine, ready);
            let why = if !ready {
                "off (host unpacked-stage pairing not armed; 1 turns it on)"
            } else if nvidia && !wine {
                "on (the default on native Windows NVIDIA; 0 turns it off)"
            } else if nvidia && wine {
                "off (the default under Wine or Proton; 1 turns it on)"
            } else {
                "off (the default on non-NVIDIA adapters; 1 turns it on)"
            };
            let desc = if on { ON } else { OFF };
            match value {
                None => (false, format!("LARP_HALF_PAIRS unset: {why}: {desc}")),
                Some(other) => (
                    true,
                    format!("LARP_HALF_PAIRS={other}: not a setting (0: off, 1: on); {why}: {desc}"),
                ),
            }
        }
    }
}

thread_local! {
    static ON_THREAD: std::cell::Cell<Option<Level>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with every translation on this thread at `level`.
#[doc(hidden)]
pub fn with_level<T>(level: Level, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Level>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ON_THREAD.set(self.0);
        }
    }
    let _restore = Restore(ON_THREAD.replace(Some(level)));
    f()
}

/// Process-wide override for offline tests (`0`: none, `1`: Off, `2`: On).
static FORCED: AtomicU8 = AtomicU8::new(0);

#[doc(hidden)]
pub fn translate_with(level: Level) {
    FORCED.store(
        match level {
            Level::Off => 1,
            Level::On => 2,
        },
        Ordering::Relaxed,
    );
}

pub(super) fn current() -> Level {
    current_of(ON_THREAD.get(), FORCED.load(Ordering::Relaxed))
}

fn current_of(thread: Option<Level>, forced: u8) -> Level {
    if let Some(level) = thread {
        return level;
    }
    match forced {
        1 => Level::Off,
        2 => Level::On,
        _ => level(),
    }
}

/// Returns whether a console container's vertex/mesh stage would export packed 16-bit pairs
/// under the active [`current`] level (lets `larp-gpu` query `first_packs` for [`unpacked_stages`]
/// without requiring an extra serialized field on `HostShader`).
pub fn program_packs_outputs(container: &[u8]) -> bool {
    let level = current();
    if level == Level::Off {
        return false;
    }
    let Ok(c) = crate::Container::parse(container) else {
        return false;
    };
    let Ok(native) = super::translated_program(&c) else {
        return false;
    };
    if !matches!(native.stage, crate::HwStage::Vs | crate::HwStage::Ms) {
        return false;
    }
    let Some(part) = c.part(crate::FourCC::OSG1) else {
        return false;
    };
    let Ok(outputs) = super::signature(part.data) else {
        return false;
    };
    !packed(&native.io, &outputs, level).is_empty()
}

/// A console parameter of 16-bit pairs that travels packed: one `u32` element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Packed {
    pub row: u8,
    pub dwords: u8,
    pub elements: Vec<usize>,
}

/// The parameters of `console` (a stage's console signature: a producer's outputs, a pixel's
/// inputs) that travel packed at `level`.
pub(super) fn packed(io: &StageIo, console: &[SigElement], level: Level) -> Vec<Packed> {
    if level == Level::Off {
        return Vec::new();
    }
    let packs: Vec<(u8, Option<u8>)> = match io {
        StageIo::Vs { .. } | StageIo::Ms(_) => super::lower::half_outputs(io, console)
            .into_iter()
            .filter(|(_, h)| h.0)
            .map(|(r, h)| (r, h.1))
            .collect(),
        StageIo::Ps { .. } => super::lower::input_packs(io, console),
        _ => return Vec::new(),
    };
    let mut packs = packs;
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    let at = |r: u8, col: u8| {
        console
            .iter()
            .position(|e| e.row == Some(u32::from(r)) && e.col == col)
    };
    let mut out = Vec::new();
    for (a, mut of) in super::lower::packed_layout(console, &packs) {
        let b = packs.iter().find(|p| p.0 == a).and_then(|p| p.1);
        let own_a = |r: Option<u32>| r == Some(u32::from(a));
        let own = |r: Option<u32>| {
            r.is_some_and(|r| r == u32::from(a) || b.is_some_and(|b| r == u32::from(b)))
        };
        of.sort_by_key(|p| p.0);
        let Some(elements) = of
            .iter()
            .map(|&(_, r, col, _)| at(r, col))
            .collect::<Option<Vec<usize>>>()
        else {
            continue;
        };
        // Ignore `SV_Barycentrics` (`kind == 28`) when testing for non-half row sharing.
        let is_packable_half = |e: &SigElement| {
            e.half && e.kind == 0 && e.comp == 9 && !matches!(e.interp, 6 | 7)
        };
        let interp_parity_ok = |idxs: &[usize]| {
            let Some(&first) = idxs.first() else {
                return false;
            };
            let want = console[first].interp != 0;
            idxs.iter().all(|&i| (console[i].interp != 0) == want)
        };
        let whole = !elements.is_empty()
            && elements
                .iter()
                .all(|&i| is_packable_half(&console[i]) && own(console[i].row))
            && interp_parity_ok(&elements)
            && (0..console.len())
                .all(|i| !own(console[i].row) || console[i].kind == 28 || elements.contains(&i));
        let (chosen_elements, dwords, was_split) = if whole {
            let has_bary_sibling = (0..console.len())
                .any(|i| own(console[i].row) && console[i].kind == 28);
            let dwords = of
                .iter()
                .map(|&(d, _, _, cols)| d + cols.div_ceil(2))
                .max()
                .unwrap_or(0);
            (elements, dwords, has_bary_sibling)
        } else if b.is_some() {
            // Mixed `(a, Some(b))` pair: split pure `f16` row `a` when partner `b` holds
            // non-half elements, keeping `b` untouched so `lower.rs`'s `pairs[&a]` stays exact.
            let a_elems: Vec<usize> = of
                .iter()
                .filter(|&&(_, r, _, _)| r == a)
                .filter_map(|&(_, r, col, _)| at(r, col))
                .collect();
            let a_clean = !a_elems.is_empty()
                && a_elems.iter().all(|&i| is_packable_half(&console[i]))
                && interp_parity_ok(&a_elems)
                && (0..console.len())
                    .all(|i| !own_a(console[i].row) || console[i].kind == 28 || a_elems.contains(&i));
            if !a_clean {
                continue;
            }
            let dwords = a_elems
                .iter()
                .map(|&i| console[i].cols.div_ceil(2))
                .sum::<u8>()
                .min(4);
            (a_elems, dwords, true)
        } else {
            continue;
        };
        if was_split {
            // Ensure a free row within the 32-row output budget exists if `a` shares a row
            // with `SV_Barycentrics` (or any surviving non-packed element).
            let collides = (0..console.len())
                .any(|i| !chosen_elements.contains(&i) && console[i].row == Some(u32::from(a)));
            if collides {
                let next_free = console
                    .iter()
                    .filter_map(|e| e.row)
                    .map(|r| r + 1)
                    .max()
                    .unwrap_or(0);
                if next_free >= 32 {
                    continue;
                }
            }
            super::mesh_link::mesh_stage_compact::note_hpairs_mixed_split(1);
        }
        out.push(Packed {
            row: a,
            dwords,
            elements: chosen_elements,
        });
    }
    out
}

/// Splits individual generic `f16` elements sharing a register row with non-`f16`
/// elements into dedicated packed-half rows (`20-tequila 16649004`), enforcing
/// `SV_Barycentrics` exclusion, interpolation-mode parity, and the 32-row output budget.
/// Returns the number of elements split.
#[allow(dead_code)]
pub(super) fn split_mixed_half_elements(console: &mut [SigElement]) -> u32 {
    let packable = |e: &SigElement| {
        e.half && e.kind == 0 && e.comp == 9 && e.row.is_some() && !matches!(e.interp, 6 | 7)
    };
    let mut free = console
        .iter()
        .filter_map(|e| e.row)
        .map(|r| r + 1)
        .max()
        .unwrap_or(0);
    let mut mixed: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for e in console.iter() {
        if e.kind != 28 && !packable(e) && let Some(r) = e.row {
            mixed.insert(r);
        }
    }
    let mut split_count = 0u32;
    let mut interp_by_row: std::collections::HashMap<u32, bool> = std::collections::HashMap::new();
    for e in console.iter_mut() {
        if !packable(e) {
            continue;
        }
        let Some(r) = e.row else { continue };
        let interp_flag = e.interp != 0;
        let parity_ok = *interp_by_row.entry(r).or_insert(interp_flag) == interp_flag;
        if !parity_ok {
            continue;
        }
        if mixed.contains(&r) {
            if free >= 32 {
                // Fail closed when splitting would exceed D3D12's 32-row limit.
                continue;
            }
            e.row = Some(free);
            e.col = 0;
            free += 1;
            split_count += 1;
        }
        e.usage = (0..e.cols)
            .filter(|c| (e.usage >> c) & 1 != 0)
            .fold(0, |all, c| all | (1 << (c / 2)));
        e.cols = e.cols.div_ceil(2);
        e.comp = 5;
        e.interp = u8::from(interp_flag);
    }
    if split_count != 0 {
        super::mesh_link::mesh_stage_compact::note_hpairs_mixed_split(u64::from(split_count));
    }
    split_count
}

/// A pixel program's 16-bit inputs that no read of its stage data reaches.
pub(super) fn unread(io: &StageIo, console: &[SigElement]) -> Vec<usize> {
    let StageIo::Ps { inputs, .. } = io else {
        return Vec::new();
    };
    let layout = super::lower::packed_layout(console, &super::lower::input_packs(io, console));
    let at = |e: &SigElement, r: u8| e.row == Some(u32::from(r));
    let read = |e: &SigElement| {
        inputs.iter().any(|i| at(e, i.row))
            || layout
                .iter()
                .flat_map(|p| &p.1)
                .any(|&(_, r, col, _)| at(e, r) && e.col == col)
    };
    (0..console.len())
        .filter(|&i| {
            console[i].half
                && console[i].kind == 0
                && console[i].row.is_some()
                && !read(&console[i])
        })
        .collect()
}

/// The host signature of `console` with each of `packed` one `u32` element and `unread` removed.
pub(super) fn host_signature(
    console: &[SigElement],
    packed: &[Packed],
    unread: &[usize],
) -> (Vec<SigElement>, HashMap<u8, (usize, u8)>) {
    let gone: Vec<usize> = packed
        .iter()
        .flat_map(|p| p.elements.iter().copied())
        .chain(unread.iter().copied())
        .collect();
    let mut out: Vec<SigElement> = (0..console.len())
        .filter(|i| !gone.contains(i))
        .map(|i| console[i].clone())
        .collect();
    let mut at = HashMap::new();
    let mut next_free = console
        .iter()
        .filter_map(|e| e.row)
        .map(|r| r + 1)
        .max()
        .unwrap_or(0);
    for p in packed {
        let lead = &console[p.elements[0]];
        let collides = out.iter().any(|e| e.row == Some(u32::from(p.row)));
        let host_row = if collides && next_free < 32 {
            let r = next_free;
            next_free += 1;
            r
        } else {
            u32::from(p.row)
        };
        at.insert(p.row, (out.len(), p.dwords));
        out.push(SigElement {
            name: lead.name.clone(),
            index: lead.index,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(host_row),
            col: 0,
            cols: p.dwords,
            usage: 0,
            half: false,
        });
    }
    (out, at)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Hook<T: Copy + 'static>(&'static std::thread::LocalKey<std::cell::Cell<Option<T>>>);
    impl<T: Copy + 'static> Hook<T> {
        fn set(key: &'static std::thread::LocalKey<std::cell::Cell<Option<T>>>, value: T) -> Self {
            key.set(Some(value));
            Hook(key)
        }
    }
    impl<T: Copy + 'static> Drop for Hook<T> {
        fn drop(&mut self) {
            self.0.set(None);
        }
    }

    #[test]
    fn values_read_as_documented() {
        for default_on in [true, false] {
            assert_eq!(level_of(Some("0"), default_on), Level::Off);
            assert_eq!(level_of(Some(" 0 "), default_on), Level::Off);
            assert_eq!(level_of(Some("1"), default_on), Level::On);
            assert_eq!(level_of(Some(" 1 "), default_on), Level::On);
            let default = if default_on { Level::On } else { Level::Off };
            assert_eq!(level_of(None, default_on), default);
            for off in ["off", "OFF", " Off ", "false", "False", "no", "NO"] {
                assert_eq!(level_of(Some(off), default_on), Level::Off, "{off:?}");
            }
            for on in ["on", "ON", " On ", "true", "TRUE", "yes", "Yes"] {
                assert_eq!(level_of(Some(on), default_on), Level::On, "{on:?}");
            }
            for other in ["", "2", "00", "maybe"] {
                assert_eq!(level_of(Some(other), default_on), default, "{other:?}");
            }
        }
    }

    #[test]
    fn default_requires_native_windows_nvidia_and_host_ready() {
        assert!(default_on_for(true, false, true));
        assert!(!default_on_for(true, false, false));
        assert!(!default_on_for(true, true, true));
        assert!(!default_on_for(false, false, true));
        assert!(!default_on_for(false, true, true));
        let _h = Hook::set(&TEST_HOST, (true, false, true));
        assert!(default_on());
    }

    #[test]
    fn thread_level_restores_after_panic() {
        let _ = std::panic::catch_unwind(|| with_level(Level::Off, || panic!("boom")));
        assert_eq!(ON_THREAD.get(), None);
        with_level(Level::On, || {
            let _ = std::panic::catch_unwind(|| with_level(Level::Off, || panic!("boom")));
            assert_eq!(ON_THREAD.get(), Some(Level::On));
        });
    }

    #[test]
    fn stages_run_unpacked_where_packed_pairs_would_not_hold() {
        use Primitive::*;
        for primitive in [Triangles, Rectangles, Lines, Points] {
            let both = primitive != Triangles;
            let cases = [
                ((true, false, Some(false)), (both, both)),
                ((true, false, Some(true)), (true, false)),
                ((true, false, None), (false, false)),
                ((false, false, Some(false)), (false, false)),
                ((false, false, Some(true)), (false, false)),
                ((false, false, None), (false, false)),
                ((true, true, Some(false)), (false, true)),
                ((true, true, Some(true)), (false, false)),
                ((true, true, None), (false, false)),
                ((false, true, Some(false)), (false, true)),
                ((false, true, Some(true)), (false, false)),
                ((false, true, None), (false, false)),
            ];
            for ((packs, replaced, pixel), want) in cases {
                assert_eq!(
                    unpacked_stages(packs, replaced, pixel, primitive),
                    want,
                    "{:?}",
                    (packs, replaced, pixel, primitive)
                );
            }
        }
    }

    #[test]
    fn mixed_half_row_split_respects_bary_interp_and_32_row_budget() {
        let mut sig = vec![
            SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(2),
                col: 0,
                cols: 2,
                usage: 0b11,
                half: true,
            },
            SigElement {
                name: "TEXCOORD".into(),
                index: 1,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(2),
                col: 2,
                cols: 2,
                usage: 0b11,
                half: false,
            },
            SigElement {
                name: "SV_Barycentrics".into(),
                index: 0,
                kind: 28,
                comp: 9,
                interp: 2,
                row: Some(2),
                col: 0,
                cols: 3,
                usage: 0b111,
                half: false,
            },
        ];
        let before = super::super::mesh_link::mesh_stage_compact::counters().hpairs_mixed_split;
        assert_eq!(split_mixed_half_elements(&mut sig), 1);
        assert_eq!(sig[0].row, Some(3), "split f16 gets fresh row");
        assert_eq!((sig[0].col, sig[0].cols, sig[0].comp, sig[0].interp), (0, 1, 5, 1));
        assert_eq!((sig[1].row, sig[1].col, sig[1].cols, sig[1].comp), (Some(2), 2, 2, 9));
        assert!(
            super::super::mesh_link::mesh_stage_compact::counters().hpairs_mixed_split > before
        );

        // Exceeding the 32-row budget fails closed without splitting.
        let mut full_budget = vec![
            SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(31),
                col: 0,
                cols: 2,
                usage: 0b11,
                half: true,
            },
            SigElement {
                name: "TEXCOORD".into(),
                index: 1,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(31),
                col: 2,
                cols: 2,
                usage: 0b11,
                half: false,
            },
        ];
        assert_eq!(split_mixed_half_elements(&mut full_budget), 0);
        assert_eq!(full_budget[0].row, Some(31));

        // Sample-frequency `interp == 6` is never packed.
        let mut sample_half = vec![SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 6,
            row: Some(4),
            col: 0,
            cols: 2,
            usage: 0b11,
            half: true,
        }];
        assert_eq!(split_mixed_half_elements(&mut sample_half), 0);
    }
}
