//! Session & total playtime tracker (`playtime.txt` beside data folder,
//! atomic tmp/rename + `.lock` file + 60 s background checkpoint, ported
//! from `10-revictory`, GPL-3.0-or-later).

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};
use std::time::{Duration, Instant};

const CHECKPOINT_EVERY: Duration = Duration::from_secs(60);

static SESSION: OnceLock<Session> = OnceLock::new();

trait Total: Send + Sync {
    fn read(&self) -> io::Result<u64>;
    fn add(&self, add: u64) -> io::Result<u64>;
}

struct Session {
    total: Arc<dyn Total>,
    started: Instant,
    previous: AtomicU64,
    known: AtomicBool,
    saved: Mutex<u64>,
}

fn read_total(path: &Path) -> io::Result<u64> {
    match fs::read_to_string(path) {
        Ok(text) => text
            .trim()
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid playtime total")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(e),
    }
}

struct FileTotal {
    path: PathBuf,
}

impl FileTotal {
    fn lock(&self) -> io::Result<File> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.path.with_extension("lock"))?;
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;
            use windows_sys::Win32::Storage::FileSystem::{
                LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
            };
            // SAFETY: live file handle and zeroed OVERLAPPED.
            let ok = unsafe {
                LockFileEx(
                    file.as_raw_handle(),
                    LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                    0,
                    1,
                    0,
                    &mut std::mem::zeroed(),
                )
            };
            if ok == 0 {
                let e = io::Error::last_os_error();
                return Err(if e.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
                    io::ErrorKind::WouldBlock.into()
                } else {
                    e
                });
            }
        }
        Ok(file)
    }
}

impl Total for FileTotal {
    fn read(&self) -> io::Result<u64> {
        read_total(&self.path)
    }

    fn add(&self, add: u64) -> io::Result<u64> {
        let _lock = self.lock()?;
        let total = self.read()?.saturating_add(add);
        let temp = self.path.with_extension("tmp");
        let mut file = File::create(&temp)?;
        writeln!(file, "{total}")?;
        file.sync_all()?;
        drop(file);
        fs::rename(temp, &self.path)?;
        Ok(total)
    }
}

impl Session {
    fn open(path: PathBuf) -> Self {
        Self::with_total(Arc::new(FileTotal { path }))
    }

    fn with_total(total: Arc<dyn Total>) -> Self {
        let previous = total.read().ok();
        Self {
            total,
            started: Instant::now(),
            previous: AtomicU64::new(previous.unwrap_or_default()),
            known: AtomicBool::new(previous.is_some()),
            saved: Mutex::new(0),
        }
    }

    fn minutes(&self, now: Instant) -> Minutes {
        let elapsed = now.saturating_duration_since(self.started).as_secs();
        Minutes {
            session: elapsed / 60,
            total: self
                .known
                .load(Ordering::Acquire)
                .then(|| self.previous.load(Ordering::Relaxed).saturating_add(elapsed) / 60),
        }
    }

    fn save(&self, elapsed: u64) -> io::Result<()> {
        for _ in 0..3 {
            match self.try_save(elapsed) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5))
                }
                result => return result,
            }
        }
        self.try_save(elapsed)
    }

    fn try_save(&self, elapsed: u64) -> io::Result<()> {
        let mut saved = match self.saved.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(io::ErrorKind::WouldBlock.into()),
        };
        if elapsed <= *saved {
            return Ok(());
        }
        let total = self.total.add(elapsed - *saved)?;
        self.previous
            .store(total.saturating_sub(elapsed), Ordering::Relaxed);
        self.known.store(true, Ordering::Release);
        *saved = elapsed;
        Ok(())
    }
}

/// Starts playtime tracking in `path` and spawns the 60 s checkpoint thread.
pub fn start_in(path: PathBuf) {
    if SESSION.set(Session::open(path)).is_err() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-playtime".into())
        .spawn(|| loop {
            std::thread::sleep(CHECKPOINT_EVERY);
            checkpoint();
        });
}

/// Flushes unsaved seconds to disk (called on shutdown and every 60 s).
pub fn checkpoint() {
    if let Some(s) = SESSION.get()
        && let Err(e) = s.save(s.started.elapsed().as_secs())
    {
        tracing::warn!("playtime not saved: {e}");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Minutes {
    pub(crate) session: u64,
    pub(crate) total: Option<u64>,
}

pub(crate) fn minutes() -> Option<Minutes> {
    Some(SESSION.get()?.minutes(Instant::now()))
}

pub(crate) fn clock(minutes: u64) -> String {
    format!("{}:{:02}", minutes / 60, minutes % 60)
}

pub(crate) fn line() -> Option<String> {
    let m = minutes()?;
    let total = m.total.map_or_else(|| "?".to_owned(), clock);
    Some(format!("{} / {total}", clock(m.session)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MemoryTotal(AtomicU64);
    impl Total for MemoryTotal {
        fn read(&self) -> io::Result<u64> {
            Ok(self.0.load(Ordering::Relaxed))
        }
        fn add(&self, add: u64) -> io::Result<u64> {
            Ok(self.0.fetch_add(add, Ordering::Relaxed).saturating_add(add))
        }
    }

    #[test]
    fn checkpoints_merge_only_unsaved_seconds() {
        let total = Arc::new(MemoryTotal::default());
        let a = Session::with_total(total.clone());
        let b = Session::with_total(total.clone());
        a.save(60).unwrap();
        b.save(25).unwrap();
        a.save(90).unwrap();
        assert_eq!(total.read().unwrap(), 115);
        assert_eq!(clock(125), "2:05");
    }
}
