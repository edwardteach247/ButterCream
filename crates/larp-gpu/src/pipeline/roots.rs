//! The root signatures of the title's host pipelines: one object each for
//! the whole run, made in the same order in every run (`root-signatures.bin`
//! beside the pipeline blobs). Replaying root-signature creation order before
//! loading pipelines avoids NVIDIA driver cache partial recompiles across runs.
//!
//! Concurrent launches and offline precompile merges coordinate via
//! `root-signatures.lock` (`57-larp-more-better-src`) so two processes never
//! interleave partial records into `root-signatures.bin`.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12RootSignature};

pub(super) const FILE: &str = "root-signatures.bin";
pub(super) const LOCK: &str = "root-signatures.lock";
pub(super) const TAG: &[u8; 8] = b"VICROOT1";

struct Roots {
    made: HashMap<Vec<u8>, ID3D12RootSignature>,
    dir: Option<PathBuf>,
}

static ROOTS: Mutex<Option<Roots>> = Mutex::new(None);

/// Acquires an exclusive OS file lock on `dir/root-signatures.lock` for the
/// duration of `f` (`57-larp-more-better-src`).
pub(super) fn with_list_lock<T>(dir: &Path, f: impl FnOnce() -> std::io::Result<T>) -> std::io::Result<T> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{LOCKFILE_EXCLUSIVE_LOCK, LockFileEx, UnlockFileEx};
    use windows_sys::Win32::System::IO::OVERLAPPED;

    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(LOCK))?;
    let handle = file.as_raw_handle().cast();
    // SAFETY: valid file handle and zeroed OVERLAPPED locking byte 0..1 exclusively.
    let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
    let ok = unsafe { LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &mut ov) };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    struct Unlock(windows_sys::Win32::Foundation::HANDLE);
    impl Drop for Unlock {
        fn drop(&mut self) {
            let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
            unsafe {
                let _ = UnlockFileEx(self.0, 0, 1, 0, &mut ov);
            }
        }
    }
    let _unlock = Unlock(handle);
    let result = f();
    drop(_unlock);
    drop(file);
    result
}

/// Parses whole records from `root-signatures.bin`, returning `(records, valid_byte_len)`.
pub(super) fn parse(bytes: &[u8]) -> (Vec<&[u8]>, usize) {
    let Some(mut rest) = bytes.strip_prefix(TAG) else {
        return (Vec::new(), 0);
    };
    let (mut list, mut whole) = (Vec::new(), TAG.len());
    while let Some((len, after)) = rest.split_first_chunk::<4>() {
        let len = u32::from_le_bytes(*len) as usize;
        let Some((root, after)) = after.split_at_checked(len) else {
            break;
        };
        whole += 4 + root.len();
        rest = after;
        if len != 0 {
            list.push(root);
        }
    }
    (list, whole)
}

fn open_cut(path: &Path, has: impl FnOnce(&[&[u8]]) -> bool) -> std::io::Result<Option<std::fs::File>> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let (listed, whole) = parse(&bytes);
    if has(&listed) {
        return Ok(None);
    }
    file.set_len(whole as u64)?;
    file.seek(SeekFrom::Start(whole as u64))?;
    if whole == 0 {
        file.write_all(TAG)?;
    }
    Ok(Some(file))
}

fn append(dir: &Path, root: &[u8]) -> std::io::Result<()> {
    with_list_lock(dir, || {
        let mut file = open_cut(&dir.join(FILE), |listed| listed.contains(&root))?;
        if let Some(file) = file.as_mut() {
            let mut record = (root.len() as u32).to_le_bytes().to_vec();
            record.extend_from_slice(root);
            file.write_all(&record)?;
        }
        Ok(())
    })
}

/// The root signature of the serialized description `bytes`: the run's one
/// object for it. The first call replays previously recorded ones in order;
/// new descriptions are created and appended atomically under `root-signatures.lock`.
pub(crate) fn get(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    let roots = roots.get_or_insert_with(|| listed(device));
    if let Some(root) = roots.made.get(bytes) {
        return Ok(root.clone());
    }
    // SAFETY: a serialized root signature, whole.
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes) }?;
    roots.made.insert(bytes.to_vec(), root.clone());
    if let Some(dir) = roots.dir.as_deref()
        && let Err(e) = append(dir, bytes)
    {
        tracing::warn!(
            error = %e,
            "host root signatures: list could not be updated; next run may create new ones in another order"
        );
        roots.dir = None;
    }
    Ok(root)
}

fn listed(device: &ID3D12Device) -> Roots {
    let mut made = HashMap::new();
    let Some(dir) = super::blobs::dir() else {
        return Roots { made, dir: None };
    };
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(
            error = %e,
            dir = %dir.display(),
            "host root signatures: cache directory could not be created"
        );
        return Roots { made, dir: None };
    }
    let path = dir.join(FILE);
    let mut refused = 0u32;
    let cut = with_list_lock(dir, || {
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e),
        };
        for root in parse(&bytes).0 {
            // SAFETY: a serialized root signature written whole by an earlier run.
            let again: windows::core::Result<ID3D12RootSignature> = unsafe { device.CreateRootSignature(0, root) };
            match again {
                Ok(again) => {
                    made.insert(root.to_vec(), again);
                }
                Err(_) => refused += 1,
            }
        }
        open_cut(&path, |_| false).map(drop)
    });
    if let Err(e) = &cut {
        tracing::warn!(
            error = %e,
            path = %path.display(),
            "host root signatures: list cannot be written"
        );
    }
    tracing::info!(
        listed = made.len(),
        refused,
        "host root signatures: replayed from previous runs in creation order"
    );
    Roots { made, dir: cut.ok().map(|()| dir.clone()) }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn concurrent_appends_under_lock_keep_every_root_signature_once() {
        let base = std::env::temp_dir().join(format!("larp-roots-lock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let all: Vec<Vec<u8>> = (0..4u8)
            .flat_map(|t| (0..8u8).map(move |i| vec![b'r', t, i, t ^ i]))
            .collect();
        let expected: HashSet<Vec<u8>> = all.iter().cloned().collect();
        std::thread::scope(|s| {
            for chunk in all.chunks(8) {
                let dir = &base;
                s.spawn(move || {
                    for root in chunk {
                        append(dir, root).unwrap();
                        append(dir, root).unwrap();
                    }
                });
            }
        });
        let bytes = std::fs::read(base.join(FILE)).unwrap();
        let (listed, whole) = parse(&bytes);
        assert_eq!(whole, bytes.len());
        assert_eq!(listed.len(), expected.len());
        let set: HashSet<Vec<u8>> = listed.into_iter().map(<[u8]>::to_vec).collect();
        assert_eq!(set, expected);
        assert!(base.join(LOCK).exists());
        let _ = std::fs::remove_dir_all(&base);
    }
}
