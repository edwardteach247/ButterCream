//! Content-addressed pack-file spill for cold shader containers and DXIL host
//! code (`crate::memman`).
//!
//! When `LARP_MEM` is unset (default OFF), [`Spillable`] is a plain `Vec<u8>`
//! (`Spillable::Fixed`) and [`Spillable::get`] returns `Code::Borrowed(&[u8])`
//! with zero locks, zero cloning, and zero disk I/O.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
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
    /// Backed by an immutable on-disk file slice (`path[offset..offset+len]`).
    /// Holds RAM bytes during boot/warmup until `evict_disk_backed()` drops the
    /// RAM copy with zero disk writes; any rare later read reloads transiently
    /// via `seek_read` without re-pinning RAM.
    DiskBacked(Box<DiskBacking>),
    Slot(Box<Slot>),
}

pub(crate) struct DiskBacking {
    path: Arc<Path>,
    offset: u64,
    len: usize,
    bytes: Mutex<Option<Arc<[u8]>>>,
}

pub(crate) struct Slot {
    len: usize,
    key: [u8; 32],
    bytes: Mutex<Option<Arc<[u8]>>>,
    last: AtomicU32,
    resident: AtomicBool,
}

impl Drop for Slot {
    fn drop(&mut self) {
        if self.bytes.get_mut().unwrap_or_else(|e| e.into_inner()).take().is_some() {
            RESIDENT_BYTES.fetch_sub(self.len as u64, Relaxed);
        }
    }
}

impl Spillable {
    pub(crate) fn keyed(bytes: Vec<u8>, key: [u8; 32]) -> Self {
        if !super::tracks() || bytes.is_empty() {
            return Spillable::Fixed(bytes);
        }
        let len = bytes.len();
        RESIDENT_BYTES.fetch_add(len as u64, Relaxed);
        Spillable::Slot(Box::new(Slot {
            len,
            key,
            bytes: Mutex::new(Some(Arc::from(bytes))),
            last: AtomicU32::new(super::now_s()),
            resident: AtomicBool::new(true),
        }))
    }

    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        if !super::tracks() || bytes.is_empty() {
            return Spillable::Fixed(bytes);
        }
        let key = *blake3::hash(&bytes).as_bytes();
        Self::keyed(bytes, key)
    }

    /// Creates a disk-backed payload when `LARP_MEM` is off and `backing` is
    /// provided; falls back to `keyed`/`new` when `LARP_MEM` is active or no
    /// immutable on-disk backing exists.
    pub(crate) fn disk_backed(bytes: Vec<u8>, key: Option<[u8; 32]>, backing: Option<(Arc<Path>, u64)>) -> Self {
        if bytes.is_empty() {
            return Spillable::Fixed(bytes);
        }
        if let Some((path, offset)) = backing {
            return Spillable::DiskBacked(Box::new(DiskBacking {
                path,
                offset,
                len: bytes.len(),
                bytes: Mutex::new(Some(Arc::from(bytes))),
            }));
        }
        if super::tracks() {
            return match key {
                Some(k) => Self::keyed(bytes, k),
                None => Self::new(bytes),
            };
        }
        Spillable::Fixed(bytes)
    }

    pub(crate) const fn empty() -> Self {
        Spillable::Fixed(Vec::new())
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Spillable::Fixed(v) => v.len(),
            Spillable::DiskBacked(d) => d.len,
            Spillable::Slot(s) => s.len,
        }
    }

    /// Currently resident RAM bytes (returns `0` once evicted to disk).
    pub(crate) fn resident_len(&self) -> usize {
        match self {
            Spillable::Fixed(v) => v.len(),
            Spillable::DiskBacked(d) => {
                let g = d.bytes.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_some() { d.len } else { 0 }
            }
            Spillable::Slot(s) => {
                if s.resident() { s.len } else { 0 }
            }
        }
    }

    /// Drops the resident RAM buffer of a `DiskBacked` payload if no reader
    /// currently borrows it, returning the freed byte count (0 if already
    /// evicted, busy, or not disk-backed).
    pub(crate) fn evict_disk_backed(&self) -> u64 {
        let Spillable::DiskBacked(d) = self else {
            return 0;
        };
        let mut g = match d.bytes.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return 0,
        };
        match g.as_ref() {
            Some(a) if Arc::strong_count(a) == 1 => {
                let dropped = g.take();
                drop(g);
                drop(dropped);
                d.len as u64
            }
            _ => 0,
        }
    }

    pub(crate) fn slot(&self) -> Option<&Slot> {
        match self {
            Spillable::Fixed(_) | Spillable::DiskBacked(_) => None,
            Spillable::Slot(s) => Some(s),
        }
    }

    pub(crate) fn get(&self, kind: Kind) -> Code<'_> {
        let s = match self {
            Spillable::Fixed(v) => return Code::Borrowed(v),
            Spillable::DiskBacked(d) => {
                {
                    let g = d.bytes.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(a) = g.as_ref() {
                        return Code::Shared(a.clone());
                    }
                }
                // Evicted: reload transiently from the immutable on-disk slice
                // without re-pinning RAM permanently.
                match std::fs::File::open(&d.path).ok().and_then(|f| read_at(&f, d.offset, d.len)) {
                    Some(v) => return Code::Shared(Arc::from(v)),
                    None => {
                        tracing::warn!(
                            ?kind,
                            path = %d.path.display(),
                            offset = d.offset,
                            len = d.len,
                            "disk-backed shader payload unreadable on reload"
                        );
                        return Code::Shared(Arc::from(Vec::new()));
                    }
                }
            }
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
                s.resident.store(true, Relaxed);
                RESIDENT_BYTES.fetch_add(s.len as u64, Relaxed);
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
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn last_s(&self) -> u32 {
        self.last.load(Relaxed)
    }

    #[inline]
    pub(crate) fn resident(&self) -> bool {
        self.resident.load(Relaxed)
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
        self.resident.store(false, Relaxed);
        RESIDENT_BYTES.fetch_sub(self.len as u64, Relaxed);
        drop(g);
        drop(a);
        SPILLED[kind as usize].fetch_add(self.len as u64, Relaxed);
        Ok(self.len as u64)
    }
}

static RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
static SPILLED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static RESTORED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Approximate total bytes currently held in resident [`Spillable::Slot`]s.
/// Lets `memman` skip snapshotting all cached shaders when nothing is spillable.
#[inline]
pub(crate) fn resident_bytes() -> u64 {
    RESIDENT_BYTES.load(Relaxed)
}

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
    enum Target {
        Existing(u64),
        Append(Arc<std::fs::File>, u64),
    }
    let target = {
        let mut g = pack_lock(kind);
        if let Some(p) = g.as_ref()
            && let Some(&at) = p.at.get(key)
        {
            Target::Existing(at)
        } else {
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
            Target::Append(p.file.clone(), at)
        }
    };
    let at = match target {
        Target::Existing(at) => at,
        Target::Append(file, at) => {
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

    #[test]
    fn disk_backed_evicts_ram_and_reloads_exact_slice() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("larp-diskbacked-test-{}-{unique}.bin", std::process::id()));
        let mut file_bytes = b"VSH1xxxx____".to_vec();
        let payload: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        file_bytes.extend_from_slice(&payload);
        file_bytes.extend_from_slice(b"TRAILER");
        std::fs::write(&path, &file_bytes).unwrap();

        let arc_path: Arc<Path> = Arc::from(path.as_path());
        let s = Spillable::disk_backed(payload.clone(), None, Some((arc_path, 12)));
        assert_eq!(s.len(), payload.len());
        assert_eq!(s.resident_len(), payload.len());

        // While borrowed, eviction must skip cleanly.
        {
            let borrowed = s.get(Kind::Dxil);
            assert_eq!(&*borrowed, payload.as_slice());
            assert_eq!(s.evict_disk_backed(), 0);
        }

        // Once unborrowed, eviction releases RAM and subsequent get reloads from disk transiently.
        assert_eq!(s.evict_disk_backed(), payload.len() as u64);
        assert_eq!(s.resident_len(), 0);
        assert_eq!(s.evict_disk_backed(), 0);
        assert_eq!(&*s.get(Kind::Dxil), payload.as_slice());
        assert_eq!(s.resident_len(), 0, "transient reload must not re-pin RAM");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn slot_tracks_resident_flag_and_global_bytes_across_release_restore_drop() {
        let payload = vec![0xa5u8; 8192];
        let key = *blake3::hash(&payload).as_bytes();
        let before = resident_bytes();
        let s = Spillable::Slot(Box::new(Slot {
            len: payload.len(),
            key,
            bytes: Mutex::new(Some(Arc::from(payload.clone()))),
            last: AtomicU32::new(1),
            resident: AtomicBool::new(true),
        }));
        RESIDENT_BYTES.fetch_add(payload.len() as u64, Relaxed);
        let slot = s.slot().expect("slot variant");
        assert_eq!(slot.len(), payload.len());
        assert!(slot.resident());
        assert_eq!(resident_bytes(), before + payload.len() as u64);

        assert_eq!(slot.release(Kind::Container, true).ok(), Some(payload.len() as u64));
        assert!(!slot.resident());
        assert_eq!(s.resident_len(), 0);
        assert_eq!(resident_bytes(), before);

        assert_eq!(&*s.get(Kind::Container), payload.as_slice());
        assert!(slot.resident());
        assert_eq!(resident_bytes(), before + payload.len() as u64);

        drop(s);
        assert_eq!(resident_bytes(), before);
        *pack_lock(Kind::Container) = None;
        if let Some(d) = dir() {
            let _ = std::fs::remove_file(d.join("container.pack"));
            let _ = std::fs::remove_dir(d);
        }
    }
}
