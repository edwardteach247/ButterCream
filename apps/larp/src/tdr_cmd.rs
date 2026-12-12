//! `larp tdr`: Windows' GPU timeout (`TdrDelay`, `TdrDdiDelay`) for slow frames
//! (`larpcity/larp` #4990, GPL-3.0-or-later).

use larp_hle::tdr::{self, DEFAULT_DDI_DELAY};

pub const DELAYS: std::ops::RangeInclusive<u32> = DEFAULT_DDI_DELAY..=60;

pub fn check_delay(delay: u32) -> anyhow::Result<u32> {
    if DELAYS.contains(&delay) {
        Ok(delay)
    } else {
        anyhow::bail!(
            "--delay {delay}: use {} to {} seconds",
            DELAYS.start(),
            DELAYS.end()
        )
    }
}

pub fn raises(delay: u32, now_delay: Option<u32>, now_ddi: Option<u32>) -> [Option<u32>; 2] {
    let delay_target = delay;
    let ddi_target = delay.max(DEFAULT_DDI_DELAY);
    [
        (now_delay.unwrap_or(2) < delay_target).then_some(delay_target),
        (now_ddi.unwrap_or(DEFAULT_DDI_DELAY) < ddi_target).then_some(ddi_target),
    ]
}

fn shown(value: Option<u32>, default: &str) -> String {
    value.map_or_else(|| format!("not set (Windows' default, {default})"), |v| v.to_string())
}

fn refused(name: &str, status: u32) -> anyhow::Error {
    if status == 5 {
        anyhow::anyhow!("{name}: changing Windows' GPU timeout needs Administrator (run this from an Administrator terminal)")
    } else {
        anyhow::anyhow!("{name}: the registry refused the change (error {status})")
    }
}

fn partly(error: anyhow::Error, done: &[&str], what: &str) -> anyhow::Error {
    if done.is_empty() {
        error
    } else {
        error.context(format!(
            "{} was already {what}; check with `larp tdr`, undo with `larp tdr --reset`",
            done.join(" and ")
        ))
    }
}

pub fn command(delay: Option<u32>, reset: bool) -> anyhow::Result<()> {
    let [level, now_delay, now_ddi] = tdr::read_values();
    if reset {
        let mut done: Vec<&str> = Vec::new();
        for name in ["TdrDelay", "TdrDdiDelay"] {
            tdr::delete_value(name).map_err(|s| partly(refused(name, s), &done, "removed"))?;
            done.push(name);
        }
        println!("TdrDelay and TdrDdiDelay removed (Windows' defaults: 2 s and 5 s).");
        println!("Restart Windows for it to take effect.");
        return Ok(());
    }
    let Some(delay) = delay else {
        println!("TdrLevel     {}", shown(level, "3, recover"));
        println!("TdrDelay     {}", shown(now_delay, "2 s"));
        println!("TdrDdiDelay  {}", shown(now_ddi, "5 s"));
        println!("Raise them with `larp tdr --delay 10` (Administrator); undo with `larp tdr --reset`.");
        return Ok(());
    };
    let delay = check_delay(delay)?;
    let [new_delay, new_ddi] = raises(delay, now_delay, now_ddi);
    if new_delay.is_none() && new_ddi.is_none() {
        println!(
            "Nothing to change: TdrDelay {} and TdrDdiDelay {} already give at least {delay} s.",
            shown(now_delay, "2 s"),
            shown(now_ddi, "5 s")
        );
        return Ok(());
    }
    let mut done: Vec<&str> = Vec::new();
    for (name, value) in [("TdrDelay", new_delay), ("TdrDdiDelay", new_ddi)] {
        if let Some(value) = value {
            tdr::set_value(name, value).map_err(|s| partly(refused(name, s), &done, "set"))?;
            done.push(name);
        }
    }
    let [_, after_delay, after_ddi] = tdr::read_values();
    println!(
        "TdrDelay {} -> {}, TdrDdiDelay {} -> {} (seconds; a value already high enough was kept).",
        shown(now_delay, "2 s"),
        shown(after_delay, "2 s"),
        shown(now_ddi, "5 s"),
        shown(after_ddi, "5 s")
    );
    println!("Restart Windows for it to take effect. Undo with `larp tdr --reset`.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delays_below_windows_ddi_default_or_above_60_are_refused() {
        assert_eq!(check_delay(5).unwrap(), 5);
        assert_eq!(check_delay(10).unwrap(), 10);
        assert_eq!(check_delay(60).unwrap(), 60);
        for bad in [0, 2, 3, 4, 61] {
            assert!(check_delay(bad).is_err(), "--delay {bad}");
        }
    }

    #[test]
    fn unset_and_higher_values_behave_safely() {
        assert_eq!(raises(10, None, None), [Some(10), Some(10)]);
        assert_eq!(raises(10, None, Some(60)), [Some(10), None]);
        assert_eq!(raises(10, Some(30), None), [None, Some(10)]);
        assert_eq!(raises(5, None, None), [Some(5), None]);
    }
}
