//! W8A-7 (`Mangrove origin/vir` `UPSCALER-TIME-2`, `LARP_RR_LEAN`): Bit-exact lean RR
//! preparation skipping unused hit/reactive transitions and duplicate roughness fetches
//! when normals and roughness share the same G-buffer texture (`rough_in == normals_in`),
//! plus fast RT-count/format early-rejection in `gbuffer`.

use std::sync::OnceLock;

const SWITCH: &str = "LARP_RR_LEAN";
const SPELL: u64 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mode {
    pass: Pass,
    bind: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Off,
    On,
    Alternate,
}

const DEFAULT_ON: Mode = Mode { pass: Pass::On, bind: true };
const OFF: Mode = Mode { pass: Pass::Off, bind: false };

fn parse(value: Option<&str>) -> Mode {
    match value.unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "" | "1" | "on" | "true" | "yes" => DEFAULT_ON,
        "0" | "off" | "false" | "no" => OFF,
        "pass" => Mode { pass: Pass::On, bind: false },
        "bind" => Mode { pass: Pass::Off, bind: true },
        "alternate" => Mode { pass: Pass::Alternate, bind: true },
        _ => DEFAULT_ON,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var(SWITCH).ok().as_deref()))
}

pub(crate) fn pass() -> bool {
    match mode().pass {
        Pass::Off => false,
        Pass::On => true,
        Pass::Alternate => (crate::queue::presented() / SPELL).is_multiple_of(2),
    }
}

#[allow(dead_code)]
pub(super) fn bind() -> bool {
    mode().bind
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lean_switch_parses() {
        assert_eq!(parse(None), DEFAULT_ON);
        assert_eq!(parse(Some("0")), OFF);
        assert_eq!(parse(Some("pass")), Mode { pass: Pass::On, bind: false });
        assert_eq!(parse(Some("bind")), Mode { pass: Pass::Off, bind: true });
        assert_eq!(parse(Some("alternate")), Mode { pass: Pass::Alternate, bind: true });
    }
}
