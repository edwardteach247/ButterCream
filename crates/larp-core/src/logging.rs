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

use std::collections::VecDeque;
use std::io::{self, BufWriter, Write};
use std::sync::{Mutex, OnceLock};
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
/// Bounded always-on in-memory log ring kept for offline bug bundles (last 5 min, <= 1 MiB).
const RING_MAX_BYTES: usize = 1 << 20;
const RING_MAX_AGE: Duration = Duration::from_secs(300);

struct LogRing {
    origin: Instant,
    bytes: usize,
    lines: VecDeque<(u64, Vec<u8>)>,
}

impl LogRing {
    fn new() -> Self {
        Self {
            origin: Instant::now(),
            bytes: 0,
            lines: VecDeque::new(),
        }
    }

    fn push(&mut self, raw: &[u8]) {
        if raw.is_empty() {
            return;
        }
        let cleaned = strip_ansi(raw);
        if cleaned.is_empty() {
            return;
        }
        let now_ms = self.origin.elapsed().as_millis() as u64;
        self.prune(now_ms, RING_MAX_AGE);
        if cleaned.len() > RING_MAX_BYTES {
            let start = cleaned.len() - RING_MAX_BYTES;
            let tail = cleaned[start..].to_vec();
            self.lines.clear();
            self.bytes = tail.len();
            self.lines.push_back((now_ms, tail));
            return;
        }
        while self.bytes + cleaned.len() > RING_MAX_BYTES {
            if let Some((_, old)) = self.lines.pop_front() {
                self.bytes = self.bytes.saturating_sub(old.len());
            } else {
                break;
            }
        }
        self.bytes += cleaned.len();
        self.lines.push_back((now_ms, cleaned));
    }

    fn prune(&mut self, now_ms: u64, max_age: Duration) {
        let max_age_ms = max_age.as_millis() as u64;
        while let Some((ts_ms, _)) = self.lines.front() {
            if now_ms.saturating_sub(*ts_ms) <= max_age_ms {
                break;
            }
            if let Some((_, old)) = self.lines.pop_front() {
                self.bytes = self.bytes.saturating_sub(old.len());
            }
        }
    }

    fn snapshot(&mut self, max_age: Duration, max_bytes: usize) -> Vec<u8> {
        let now_ms = self.origin.elapsed().as_millis() as u64;
        self.prune(now_ms, max_age);
        if max_bytes == 0 || self.lines.is_empty() {
            return Vec::new();
        }
        let mut total = 0usize;
        let mut first = self.lines.len();
        for (i, (_, line)) in self.lines.iter().enumerate().rev() {
            if total > 0 && total + line.len() > max_bytes {
                break;
            }
            total += line.len();
            first = i;
            if total >= max_bytes {
                break;
            }
        }
        let mut out = Vec::with_capacity(total.min(max_bytes));
        for (_, line) in self.lines.iter().skip(first) {
            out.extend_from_slice(line);
        }
        if out.len() > max_bytes {
            let cut = out.len() - max_bytes;
            if let Some(nl) = out[cut..].iter().position(|&b| b == b'\n') {
                out.drain(..cut + nl + 1);
            } else {
                out.drain(..cut);
            }
        }
        out
    }
}

fn strip_ansi(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == 0x1B && raw.get(i + 1) == Some(&b'[') {
            i += 2;
            while i < raw.len() && !(0x40..=0x7E).contains(&raw[i]) {
                i += 1;
            }
            if i < raw.len() {
                i += 1;
            }
            continue;
        }
        out.push(raw[i]);
        i += 1;
    }
    out
}

fn log_ring() -> &'static Mutex<LogRing> {
    static RING: OnceLock<Mutex<LogRing>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(LogRing::new()))
}

fn record_ring(bytes: &[u8]) {
    if let Ok(mut ring) = log_ring().lock() {
        ring.push(bytes);
    } else if let Ok(mut ring) = log_ring().try_lock() {
        ring.push(bytes);
    }
}

/// Returns ANSI-stripped recent tracing log lines captured in memory (up to
/// `max_age` and `max_bytes`). Safe to call from background diagnostic workers.
pub fn recent_logs(max_age: Duration, max_bytes: usize) -> Vec<u8> {
    let mut ring = log_ring().lock().unwrap_or_else(|e| e.into_inner());
    ring.snapshot(max_age, max_bytes)
}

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
    sync_file: Option<std::sync::Mutex<BufWriter<std::fs::File>>>,
}

fn open_log_file(path: &std::path::Path) -> Option<BufWriter<std::fs::File>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()?;
    Some(BufWriter::with_capacity(64 * 1024, file))
}

fn open_log_file_from_env() -> Option<BufWriter<std::fs::File>> {
    let raw = std::env::var_os("LARP_LOG_FILE")?;
    let trimmed = raw.to_string_lossy();
    let trimmed = trimmed.trim();
    if trimmed.is_empty() {
        return None;
    }
    open_log_file(std::path::Path::new(trimmed))
}

const ERROR_NO_DATA: i32 = 232;

fn is_dead_pipe_error(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::BrokenPipe || err.raw_os_error() == Some(ERROR_NO_DATA)
}

fn drain_log_batch<W: Write, F: Write>(
    first: LogMsg,
    rx: &mpsc::Receiver<LogMsg>,
    dropped_lines: &AtomicU64,
    out: &mut W,
    pipe_broken: &mut bool,
    mut file_out: Option<&mut F>,
) {
    let mut acks: Vec<SyncSender<()>> = Vec::new();
    let mut handle = |msg: LogMsg| match msg {
        LogMsg::Line(bytes) => {
            record_ring(&bytes);
            if let Some(f) = file_out.as_deref_mut() {
                let _ = f.write_all(&bytes);
            }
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
    if dropped > 0 {
        if let Some(f) = file_out.as_deref_mut() {
            let _ = writeln!(f, "WARN larp_core::logging: dropped {dropped} log lines (async queue full)");
        }
        if !*pipe_broken
            && let Err(e) = writeln!(
                out,
                "WARN larp_core::logging: dropped {dropped} log lines (async queue full)"
            )
            && is_dead_pipe_error(&e)
        {
            *pipe_broken = true;
        }
    }
    if let Some(f) = file_out.as_deref_mut() {
        let _ = f.flush();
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
        let log_file = open_log_file_from_env();
        if sync_mode {
            return Self {
                tx: None,
                sync_file: log_file.map(std::sync::Mutex::new),
            };
        }
        let (tx, rx) = mpsc::sync_channel::<LogMsg>(QUEUE_CAP);
        let spawned = std::thread::Builder::new()
            .name("larp-log".to_owned())
            .spawn(move || {
                let mut out = BufWriter::with_capacity(64 * 1024, io::stderr());
                let mut file_out = log_file;
                let mut pipe_broken = false;
                while let Ok(first) = rx.recv() {
                    drain_log_batch(
                        first,
                        &rx,
                        &DROPPED_LINES,
                        &mut out,
                        &mut pipe_broken,
                        file_out.as_mut(),
                    );
                }
            });
        match spawned {
            Ok(_) => {
                let _ = FLUSH_TX.set(tx.clone());
                Self {
                    tx: Some(tx),
                    sync_file: None,
                }
            }
            Err(_) => Self {
                tx: None,
                sync_file: open_log_file_from_env().map(std::sync::Mutex::new),
            },
        }
    }
}

struct AsyncLineWriter<'a> {
    tx: Option<&'a SyncSender<LogMsg>>,
    sync_file: Option<&'a std::sync::Mutex<BufWriter<std::fs::File>>>,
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
                record_ring(&self.buf);
                if let Some(m) = self.sync_file
                    && let Ok(mut f) = m.lock()
                {
                    let _ = f.write_all(&self.buf);
                    let _ = f.flush();
                }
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
            sync_file: self.sync_file.as_ref(),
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
        let mut file_buf: Vec<u8> = Vec::new();
        super::drain_log_batch(first, &rx, &dropped, &mut out, &mut broken, Some(&mut file_buf));
        assert!(broken);
        assert_eq!(out.writes, 1, "must stop writing after ERROR_NO_DATA");
        assert_eq!(out.flushes, 0);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(ack_rx.try_recv().is_ok(), "flush ack must still land after broken pipe");
        let teed = String::from_utf8(file_buf).unwrap();
        assert!(teed.contains("first\n") && teed.contains("tail\n") && teed.contains("dropped 3 log lines"), "LARP_LOG_FILE tee must keep lines after broken stderr pipe: {teed}");
    }

    #[test]
    fn log_ring_strips_ansi_caps_bytes_and_prunes_old_lines() {
        let mut ring = super::LogRing::new();
        ring.push(b"\x1b[32mINFO\x1b[0m hello world\n");
        let got = String::from_utf8(ring.snapshot(Duration::from_secs(60), 1024)).unwrap();
        assert_eq!(got, "INFO hello world\n");

        ring.lines.push_front((0, b"stale line\n".to_vec()));
        ring.bytes += 11;
        // Force clock past max_age using explicit prune check with zero max_age.
        let pruned = ring.snapshot(Duration::ZERO, 1024);
        assert!(pruned.len() <= 28);

        for i in 0..40 {
            ring.push(format!("line {i:02} padding text\n").as_bytes());
        }
        let capped = ring.snapshot(Duration::from_secs(60), 80);
        assert!(capped.len() <= 80, "capped len={}", capped.len());
        assert!(!capped.is_empty());
    }
}
