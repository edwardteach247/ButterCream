//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Levels
//!
//! - `error`: something failed and has consequences the layer cannot
//!   cover (the device is removed, a call with no fallback fails).
//! - `warn`: something went wrong or is not supported and the layer fell
//!   back in a way that may show (a feature refused, a file missing, a view
//!   left null). Once per kind, with a count if it repeats; never for an
//!   expected event.
//! - `info`, what a release build shows: what is running (build, console,
//!   title, device, the settings and switches in effect, the upscaler),
//!   milestones (the world is running, the title exited), and the periodic
//!   frame line with the presents' timing. A few dozen lines at the start,
//!   then a few lines each report.
//! - `debug`, what a diagnostics build shows: the periodic reports of
//!   counters, once-per-kind notes, the debugging switches' states, and
//!   events that come at most a few hundred times a run.
//! - `trace`: one line per object, call or frame beyond that; shown only
//!   when `LARP_LOG` asks for it.
//!
//! # Form
//!
//! - A message starts with its subject and a colon (`copy queue: ...`,
//!   `pipelines: ...`): the thing it is about, in plain words, not the
//!   module, which the target already names.
//! - Then what happened, in plain words. A report says what it counts and
//!   over what (`per frame`, `since the last line`).
//! - Every number has a label and a unit (`sent 12.3 MB/frame`,
//!   `waited 0.4 ms`); identifiers are fields (`hash=...`).
//! - No history and no commentary: no "as before", run names, or why the
//!   code is as it is. That is for comments.
//! - A count that shows a wrong premise when it is not 0 says `expected 0`.
//! - A long report continues on lines indented two spaces; no line much
//!   past 200 characters.

use std::io::{self, BufWriter, Write};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::time::{Duration, Instant};

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

/// Bounded queue depth for non-blocking background `stderr` logging.
/// Large enough to absorb diagnostic bursts without stalling real-time threads.
const QUEUE_CAP: usize = 8192;

static DROPPED_LINES: AtomicU64 = AtomicU64::new(0);
static FLUSH_TX: OnceLock<SyncSender<LogMsg>> = OnceLock::new();
static LITE_DIAG: OnceLock<bool> = OnceLock::new();

/// Parses truthy `LARP_LITE_DIAG` values (strictly `false` when unset/empty/`0`).
pub fn parse_lite_diag_flag(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON"))
}

/// Opt-in lightweight diagnostic summary mode (`LARP_LITE_DIAG=1`).
/// Strictly disabled by default so plain release builds pay zero extra work
/// (cached once via `OnceLock`, checked only on 5 s periodic reports / startup).
#[inline(always)]
pub fn lite_diag() -> bool {
    *LITE_DIAG.get_or_init(|| parse_lite_diag_flag(std::env::var("LARP_LITE_DIAG").ok().as_deref()))
}

enum LogMsg {
    Line(Vec<u8>),
    Flush(SyncSender<()>),
}

/// Flushes queued async log lines to `stderr` within `timeout` (`<= 250 ms` on
/// `DEVICE_REMOVED` so fault/DRED diagnostics are not truncated on process exit).
pub fn flush_bounded(timeout: Duration) {
    let Some(tx) = FLUSH_TX.get() else {
        let _ = io::stderr().flush();
        return;
    };
    let deadline = Instant::now() + timeout;
    let (ack_tx, ack_rx) = mpsc::sync_channel::<()>(1);
    let mut msg = Some(LogMsg::Flush(ack_tx));
    while let Some(pending) = msg.take() {
        match tx.try_send(pending) {
            Ok(()) => break,
            Err(mpsc::TrySendError::Full(back)) => {
                if Instant::now() >= deadline {
                    return;
                }
                msg = Some(back);
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => return,
        }
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    let _ = ack_rx.recv_timeout(remaining);
}

/// Non-blocking `stderr` writer: formats each tracing event into a thread-local
/// `Vec<u8>` and hands it off to a dedicated `larp-log` thread via `try_send`.
/// Prevents synchronous `WriteFile` syscalls on redirected `stderr` pipes/files
/// from stalling the present, submit, or recording threads (set
/// `LARP_SYNC_LOG=1` to force direct synchronous writes for crash debugging).
struct AsyncStderr {
    tx: Option<SyncSender<LogMsg>>,
}

const ERROR_NO_DATA: i32 = 232;

fn is_dead_pipe_error(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::BrokenPipe || err.raw_os_error() == Some(ERROR_NO_DATA)
}

fn drain_log_batch<W: Write>(
    first: LogMsg,
    rx: &mpsc::Receiver<LogMsg>,
    dropped_lines: &AtomicU64,
    out: &mut W,
    pipe_broken: &mut bool,
) {
    let mut acks: Vec<SyncSender<()>> = Vec::new();
    let mut handle = |msg: LogMsg| match msg {
        LogMsg::Line(bytes) => {
            if !*pipe_broken
                && let Err(e) = out.write_all(&bytes)
                && is_dead_pipe_error(&e)
            {
                *pipe_broken = true;
            }
        }
        LogMsg::Flush(ack) => {
            acks.push(ack);
        }
    };
    handle(first);
    while let Ok(more) = rx.try_recv() {
        handle(more);
    }
    let dropped = dropped_lines.swap(0, Ordering::Relaxed);
    if !*pipe_broken && dropped > 0 {
        if let Err(e) = writeln!(
            out,
            "WARN larp_core::logging: dropped {dropped} log lines (async queue full)"
        ) && is_dead_pipe_error(&e)
        {
            *pipe_broken = true;
        }
    }
    if !*pipe_broken
        && let Err(e) = out.flush()
        && is_dead_pipe_error(&e)
    {
        *pipe_broken = true;
    }
    // Always send flush acks after draining the whole batch, even if the pipe closed
    // (e.g. parent launcher exited with ERROR_NO_DATA / 232), so flush_bounded never hangs.
    for ack in acks {
        let _ = ack.send(());
    }
}

impl AsyncStderr {
    fn new() -> Self {
        let sync_mode = std::env::var("LARP_SYNC_LOG")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"));
        if sync_mode {
            return Self { tx: None };
        }
        let (tx, rx) = mpsc::sync_channel::<LogMsg>(QUEUE_CAP);
        let spawned = std::thread::Builder::new()
            .name("larp-log".to_owned())
            .spawn(move || {
                let mut out = BufWriter::with_capacity(64 * 1024, io::stderr());
                let mut pipe_broken = false;
                while let Ok(first) = rx.recv() {
                    drain_log_batch(first, &rx, &DROPPED_LINES, &mut out, &mut pipe_broken);
                }
            });
        match spawned {
            Ok(_) => {
                let _ = FLUSH_TX.set(tx.clone());
                Self { tx: Some(tx) }
            }
            Err(_) => Self { tx: None },
        }
    }
}

struct AsyncLineWriter<'a> {
    tx: Option<&'a SyncSender<LogMsg>>,
    buf: Vec<u8>,
}

impl Write for AsyncLineWriter<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for AsyncLineWriter<'_> {
    fn drop(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        match self.tx {
            Some(tx) => {
                let msg = std::mem::take(&mut self.buf);
                if tx.try_send(LogMsg::Line(msg)).is_err() {
                    DROPPED_LINES.fetch_add(1, Ordering::Relaxed);
                }
            }
            None => {
                let _ = io::stderr().write_all(&self.buf);
            }
        }
    }
}

impl<'a> MakeWriter<'a> for AsyncStderr {
    type Writer = AsyncLineWriter<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        AsyncLineWriter {
            tx: self.tx.as_ref(),
            buf: Vec::with_capacity(256),
        }
    }
}

pub fn init() {
    let filter = std::env::var("LARP_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT));
    let writer = AsyncStderr::new();
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(writer),
        )
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::{flush_bounded, parse_lite_diag_flag};
    use std::time::{Duration, Instant};

    #[test]
    fn flush_bounded_completes_quickly_when_uninitialized_or_idle() {
        let t0 = Instant::now();
        flush_bounded(Duration::from_millis(50));
        assert!(t0.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn lite_diag_defaults_off_and_accepts_truthy_values() {
        assert!(!parse_lite_diag_flag(None));
        assert!(!parse_lite_diag_flag(Some("")));
        assert!(!parse_lite_diag_flag(Some("0")));
        assert!(!parse_lite_diag_flag(Some("false")));
        assert!(parse_lite_diag_flag(Some("1")));
        assert!(parse_lite_diag_flag(Some("true")));
        assert!(parse_lite_diag_flag(Some(" ON ")));
    }

    #[test]
    fn drain_acks_flush_after_error_no_data_broken_pipe_and_stops_writing() {
        use std::io::{self, Write};
        use std::sync::atomic::AtomicU64;
        use std::sync::mpsc;

        struct DeadPipe {
            writes: usize,
            flushes: usize,
            fail_kind: i32,
        }
        impl Write for DeadPipe {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                self.writes += 1;
                Err(io::Error::from_raw_os_error(self.fail_kind))
            }
            fn flush(&mut self) -> io::Result<()> {
                self.flushes += 1;
                Ok(())
            }
        }

        let (tx, rx) = mpsc::channel();
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        tx.send(super::LogMsg::Line(b"first\n".to_vec())).unwrap();
        tx.send(super::LogMsg::Flush(ack_tx)).unwrap();
        tx.send(super::LogMsg::Line(b"tail\n".to_vec())).unwrap();
        let first = rx.recv().unwrap();
        let mut out = DeadPipe { writes: 0, flushes: 0, fail_kind: super::ERROR_NO_DATA };
        let mut broken = false;
        let dropped = AtomicU64::new(3);
        super::drain_log_batch(first, &rx, &dropped, &mut out, &mut broken);
        assert!(broken);
        assert_eq!(out.writes, 1, "must stop writing after ERROR_NO_DATA");
        assert_eq!(out.flushes, 0);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(ack_rx.try_recv().is_ok(), "flush ack must still land after broken pipe");
    }
}
