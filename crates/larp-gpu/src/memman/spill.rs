//! Content-addressed pack-file spill for cold shader containers and DXIL host
//! code (`crate::memman`).
//!
//! When `LARP_MEM` is unset (default OFF), [`Spillable`] is a plain `Vec<u8>`
//! (`Spillable::Fixed`) and [`Spillable::get`] returns `Code::Borrowed(&[u8])`
//! with zero locks, zero cloning, and zero disk I/O.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Kind {
    Container = 0,
    Dxil = 1,
}

impl Kind {
    pub(crate) fn ext(self) -> &'static str {
        match self {
            Kind::Container => "container",
            Kind::Dxil => "dxil",
        }
    }
}

/// Borrowed bytes (when `LARP_MEM` is off) or shared `Arc<[u8]>` (when on).
pub(crate) enum Code<'a> {
    Borrowed(&'a [u8]),
    Shared(Arc<[u8]>),
}

impl std::ops::Deref for Code<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Code::Borrowed(b) => b,
            Code::Shared(a) => a,
        }
    }
}

impl AsRef<[u8]> for Code<'_> {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

pub(crate) enum Spillable {
    Fixed(Vec<u8>),
    Slot(Box<Slot>),
}

pub(crate) struct Slot {
    len: usize,
    key: [u8; 32],
    bytes: Mutex<Option<Arc<[u8]>>>,
    last: AtomicU32,
}

impl Spillable {
    pub(crate) fn keyed(bytes: Vec<u8>, key: [u8; 32]) -> Self {
        if !super::tracks() || bytes.is_empty() {
            return Spillable::Fixed(bytes);
        }
        Spillable::Slot(Box::new(Slot {
            len: bytes.len(),
            key,
            bytes: Mutex::new(Some(Arc::from(bytes))),
            last: AtomicU32::new(super::now_s()),
        }))
    }

    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        if !super::tracks() || bytes.is_empty() {
            return Spillable::Fixed(bytes);
        }
        let key = *blake3::hash(&bytes).as_bytes();
        Self::keyed(bytes, key)
    }

    pub(crate) const fn empty() -> Self {
        Spillable::Fixed(Vec::new())
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Spillable::Fixed(v) => v.len(),
            Spillable::Slot(s) => s.len,
        }
    }

    pub(crate) fn slot(&self) -> Option<&Slot> {
        match self {
            Spillable::Fixed(_) => None,
            Spillable::Slot(s) => Some(s),
        }
    }

    pub(crate) fn get(&self, kind: Kind) -> Code<'_> {
        let s = match self {
            Spillable::Fixed(v) => return Code::Borrowed(v),
            Spillable::Slot(s) => s,
        };
        s.last.store(super::now_s(), Relaxed);
        let mut g = s.bytes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(a) = g.as_ref() {
            return Code::Shared(a.clone());
        }
        match restore(kind, &s.key, s.len) {
            Some(a) => {
                *g = Some(a.clone());
                Code::Shared(a)
            }
            None => Code::Shared(Arc::from(Vec::new())),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Skip {
    Busy,
    Held,
    Out,
    File,
}

impl Slot {
    pub(crate) fn last_s(&self) -> u32 {
        self.last.load(Relaxed)
    }

    pub(crate) fn resident(&self) -> bool {
        match self.bytes.try_lock() {
            Ok(g) => g.is_some(),
            Err(TryLockError::Poisoned(e)) => e.into_inner().is_some(),
            Err(TryLockError::WouldBlock) => true,
        }
    }

    /// Writes `self` into the content-addressed pack file and drops the
    /// resident `Arc` only if no other reader holds a clone.
    pub(crate) fn release(&self, kind: Kind, verify: bool) -> Result<u64, Skip> {
        let bytes = {
            let g = match self.bytes.try_lock() {
                Ok(g) => g,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => return Err(Skip::Busy),
            };
            match g.as_ref() {
                Some(a) => a.clone(),
                None => return Err(Skip::Out),
            }
        };
        if Arc::strong_count(&bytes) > 2 {
            return Err(Skip::Held);
        }
        if !write(kind, &self.key, &bytes, verify) {
            return Err(Skip::File);
        }
        drop(bytes);
        let mut g = match self.bytes.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(Skip::Busy),
        };
        match g.as_ref() {
            None => return Err(Skip::Out),
            Some(a) if Arc::strong_count(a) > 1 => return Err(Skip::Held),
            Some(_) => {}
        }
        let Some(a) = g.take() else { return Err(Skip::Out) };
        drop(g);
        drop(a);
        SPILLED[kind as usize].fetch_add(self.len as u64, Relaxed);
        Ok(self.len as u64)
    }
}

static SPILLED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static RESTORED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let base = std::env::var_os("LARP_MEM_SPILL").map_or_else(std::env::temp_dir, PathBuf::from);
        let dir = base.join(format!("larp-mem-{}", std::process::id()));
        match std::fs::create_dir_all(&dir) {
            Ok(()) => Some(dir),
            Err(e) => {
                tracing::warn!(error = %e, dir = %dir.display(), "LARP_MEM: spill directory unavailable");
                None
            }
        }
    })
    .as_ref()
}

pub(crate) fn prepare() -> Option<String> {
    let mine = dir()?;
    if let Some(base) = mine.parent()
        && let Ok(entries) = std::fs::read_dir(base)
    {
        for e in entries.flatten() {
            let p = e.path();
            let name = e.file_name();
            if p != *mine && name.to_string_lossy().starts_with("larp-mem-") && e.file_type().is_ok_and(|t| t.is_dir()) {
                let _ = std::fs::remove_dir_all(&p);
            }
        }
    }
    Some(mine.display().to_string())
}

struct Pack {
    file: Arc<std::fs::File>,
    end: u64,
    at: HashMap<[u8; 32], u64>,
}

static PACKS: [Mutex<Option<Pack>>; 2] = [const { Mutex::new(None) }; 2];

fn pack_lock(kind: Kind) -> std::sync::MutexGuard<'static, Option<Pack>> {
    PACKS[kind as usize].lock().unwrap_or_else(|e| e.into_inner())
}

fn find(kind: Kind, key: &[u8; 32]) -> Option<(Arc<std::fs::File>, u64)> {
    let g = pack_lock(kind);
    let p = g.as_ref()?;
    p.at.get(key).map(|&at| (p.file.clone(), at))
}

fn read_at(file: &std::fs::File, at: u64, len: usize) -> Option<Vec<u8>> {
    use std::os::windows::fs::FileExt;
    let mut v = vec![0u8; len];
    let mut done = 0;
    while done < len {
        match file.seek_read(&mut v[done..], at + done as u64) {
            Ok(0) | Err(_) => return None,
            Ok(n) => done += n,
        }
    }
    Some(v)
}

fn write(kind: Kind, key: &[u8; 32], bytes: &[u8], verify: bool) -> bool {
    use std::os::windows::fs::FileExt;
    let at = match find(kind, key).map(|(_, at)| at) {
        Some(at) => at,
        None => {
            let (file, at) = {
                let mut g = pack_lock(kind);
                if g.is_none() {
                    let Some(d) = dir() else { return false };
                    let opened = std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .open(d.join(format!("{}.pack", kind.ext())));
                    match opened {
                        Ok(f) => *g = Some(Pack { file: Arc::new(f), end: 0, at: HashMap::new() }),
                        Err(_) => return false,
                    }
                }
                let p = g.as_mut().expect("pack opened");
                let at = p.end;
                p.end += bytes.len() as u64;
                (p.file.clone(), at)
            };
            let mut done = 0;
            while done < bytes.len() {
                match file.seek_write(&bytes[done..], at + done as u64) {
                    Ok(0) | Err(_) => return false,
                    Ok(n) => done += n,
                }
            }
            if let Some(p) = pack_lock(kind).as_mut() {
                p.at.insert(*key, at);
            }
            at
        }
    };
    if verify {
        let good = find(kind, key)
            .and_then(|(f, _)| read_at(&f, at, bytes.len()))
            .is_some_and(|v| blake3::hash(&v).as_bytes() == key);
        if !good {
            if let Some(p) = pack_lock(kind).as_mut() {
                p.at.remove(key);
            }
            return false;
        }
    }
    true
}

fn restore(kind: Kind, key: &[u8; 32], len: usize) -> Option<Arc<[u8]>> {
    let v = find(kind, key).and_then(|(f, at)| read_at(&f, at, len))?;
    if blake3::hash(&v).as_bytes() != key {
        tracing::error!(?kind, len, "LARP_MEM: spilled bytes failed BLAKE3 verification");
        return None;
    }
    RESTORED[kind as usize].fetch_add(len as u64, Relaxed);
    Some(Arc::from(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_spillable_borrows_without_allocation() {
        let s = Spillable::Fixed(vec![1, 2, 3, 4]);
        assert_eq!(&*s.get(Kind::Container), &[1, 2, 3, 4]);
        assert!(s.slot().is_none());
    }
}
