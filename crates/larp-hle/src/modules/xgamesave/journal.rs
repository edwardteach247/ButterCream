//! One-line save activity journal (`62-linkoarts` `fdf54e716`, GPL-3.0-or-later).
//!
//! Logs each container write or delete (name, bytes, HRESULT, elapsed ms,
//! containers opened in the attempt, whether quota was queried), plus any
//! attempt that opened containers and asked for remaining quota before going
//! quiet for [`APART`] without writing anything.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::HRESULT;

/// Activity separated by at least this long starts a new save attempt.
const APART: Duration = Duration::from_secs(5);

#[derive(Default)]
pub(super) struct Journal {
    opened: Vec<String>,
    room_asked: Option<Instant>,
    last: Option<Instant>,
}

impl Journal {
    fn close_stale(&mut self, now: Instant) -> Option<String> {
        let stale = self
            .last
            .is_some_and(|at| now.saturating_duration_since(at) >= APART);
        if !stale {
            return None;
        }
        let line = self.room_asked.map(|asked| {
            format!(
                "game saves: the title asked how much room is left {:.1} s ago and wrote nothing (opened {})",
                now.saturating_duration_since(asked).as_secs_f32(),
                self.opened_list()
            )
        });
        *self = Self::default();
        line
    }

    fn opened_list(&self) -> String {
        if self.opened.is_empty() {
            "none".to_owned()
        } else {
            self.opened.join(", ")
        }
    }

    pub(super) fn opened(&mut self, name: &str, now: Instant) -> Option<String> {
        let line = self.close_stale(now);
        if !self.opened.iter().any(|n| n == name) {
            self.opened.push(name.to_owned());
        }
        self.last = Some(now);
        line
    }

    pub(super) fn room_asked(&mut self, now: Instant) -> Option<String> {
        let line = self.close_stale(now);
        self.room_asked = Some(now);
        self.last = Some(now);
        line
    }

    pub(super) fn written(
        &mut self,
        name: &str,
        bytes: usize,
        hr: HRESULT,
        took: Duration,
        now: Instant,
    ) -> Vec<String> {
        let mut lines: Vec<String> = self.close_stale(now).into_iter().collect();
        lines.push(format!(
            "game saves: {name} written, {bytes} bytes in {} ms: hr=0x{:08X} (opened {}; room asked: {})",
            took.as_millis(),
            hr as u32,
            self.opened_list(),
            if self.room_asked.is_some() { "yes" } else { "no" }
        ));
        *self = Self::default();
        lines
    }

    pub(super) fn deleted(&mut self, name: &str, hr: HRESULT, now: Instant) -> Vec<String> {
        let mut lines: Vec<String> = self.close_stale(now).into_iter().collect();
        lines.push(format!(
            "game saves: {name} deleted: hr=0x{:08X}",
            hr as u32
        ));
        self.last = Some(now);
        lines
    }
}

static JOURNAL: Mutex<Option<Journal>> = Mutex::new(None);

pub(super) fn note<L: IntoIterator<Item = String>>(f: impl FnOnce(&mut Journal, Instant) -> L) {
    let lines: Vec<String> = {
        let mut guard = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
        f(guard.get_or_insert_with(Journal::default), Instant::now())
            .into_iter()
            .collect()
    };
    for line in lines {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autosave_is_logged_as_one_line() {
        let t0 = Instant::now();
        let mut j = Journal::default();
        for (i, name) in ["Player", "SARC0015", "SettingsProfileSettings"]
            .iter()
            .enumerate()
        {
            assert_eq!(j.opened(name, t0 + Duration::from_millis(i as u64)), None);
        }
        assert_eq!(j.room_asked(t0 + Duration::from_millis(100)), None);
        assert_eq!(j.opened("SARC0015", t0 + Duration::from_millis(500)), None);
        let lines = j.written(
            "SARC0015",
            643_040,
            0,
            Duration::from_millis(32),
            t0 + Duration::from_millis(540),
        );
        assert_eq!(
            lines,
            [
                "game saves: SARC0015 written, 643040 bytes in 32 ms: hr=0x00000000 \
                 (opened Player, SARC0015, SettingsProfileSettings; room asked: yes)"
            ]
        );
        assert!(j.opened.is_empty() && j.room_asked.is_none());
    }

    #[test]
    fn aborted_attempt_that_asked_room_is_logged_on_next_open() {
        let t0 = Instant::now();
        let mut j = Journal::default();
        assert_eq!(j.opened("Player", t0), None);
        assert_eq!(j.room_asked(t0 + Duration::from_millis(80)), None);
        let next = t0 + Duration::from_secs(60) + Duration::from_millis(80);
        assert_eq!(
            j.opened("Player", next),
            Some(
                "game saves: the title asked how much room is left 60.0 s ago and wrote nothing (opened Player)"
                    .to_owned()
            )
        );
        assert_eq!(j.opened, ["Player"]);
    }

    #[test]
    fn delete_and_failed_write_log_hresult() {
        let t0 = Instant::now();
        let mut j = Journal::default();
        assert_eq!(
            j.deleted("SARC0001", 0, t0),
            ["game saves: SARC0001 deleted: hr=0x00000000"]
        );
        assert_eq!(
            j.written(
                "SARC0015",
                10,
                0x8083_0006_u32 as i32,
                Duration::from_millis(3),
                t0,
            ),
            ["game saves: SARC0015 written, 10 bytes in 3 ms: hr=0x80830006 (opened none; room asked: no)"]
        );
    }
}
