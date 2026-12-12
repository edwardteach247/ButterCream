//! The root signatures of the title's host pipelines: one object each for
//! the whole run, made in the same order in every run (`root-signatures.bin`
//! beside the pipeline blobs). Replaying root-signature creation order before
//! loading pipelines avoids NVIDIA driver cache partial recompiles across runs.

use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12RootSignature};

const FILE: &str = "root-signatures.bin";
const TAG: &[u8; 8] = b"VICROOT1";

struct Roots {
    made: HashMap<Vec<u8>, ID3D12RootSignature>,
    file: Option<std::fs::File>,
}

static ROOTS: Mutex<Option<Roots>> = Mutex::new(None);

/// The root signature of the serialized description `bytes`: the run's one
/// object for it. The first call replays previously recorded ones in order;
/// new descriptions are created and appended atomically.
pub(crate) fn get(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    let roots = roots.get_or_insert_with(|| listed(device));
    if let Some(root) = roots.made.get(bytes) {
        return Ok(root.clone());
    }
    // SAFETY: a serialized root signature, whole.
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes) }?;
    roots.made.insert(bytes.to_vec(), root.clone());
    if let Some(file) = roots.file.as_mut() {
        let mut record = (bytes.len() as u32).to_le_bytes().to_vec();
        record.extend_from_slice(bytes);
        if let Err(e) = file.write_all(&record) {
            tracing::warn!(
                error = %e,
                "host root signatures: list could not be updated; next run may create new ones in another order"
            );
            roots.file = None;
        }
    }
    Ok(root)
}

fn listed(device: &ID3D12Device) -> Roots {
    let mut made = HashMap::new();
    let Some(dir) = super::blobs::dir() else {
        return Roots { made, file: None };
    };
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(
            error = %e,
            dir = %dir.display(),
            "host root signatures: cache directory could not be created"
        );
        return Roots { made, file: None };
    }
    let path = dir.join(FILE);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            tracing::warn!(
                error = %e,
                path = %path.display(),
                "host root signatures: existing list could not be read; preserving file on disk without truncating"
            );
            return Roots { made, file: None };
        }
    };
    let (mut whole, mut refused) = (0usize, 0u32);
    if let Some(mut rest) = bytes.strip_prefix(TAG) {
        whole = TAG.len();
        while let Some((len, after)) = rest.split_first_chunk::<4>() {
            let len = u32::from_le_bytes(*len) as usize;
            let Some((root, after)) = after.split_at_checked(len) else { break };
            whole += 4 + len;
            rest = after;
            if len == 0 {
                continue;
            }
            // SAFETY: a serialized root signature written whole by an earlier run.
            let again: windows::core::Result<ID3D12RootSignature> = unsafe { device.CreateRootSignature(0, root) };
            match again {
                Ok(again) => {
                    made.insert(root.to_vec(), again);
                }
                Err(_) => refused += 1,
            }
        }
    }
    let file = (|| -> std::io::Result<std::fs::File> {
        let mut file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path)?;
        file.set_len(whole as u64)?;
        file.seek(SeekFrom::End(0))?;
        if whole == 0 {
            file.write_all(TAG)?;
        }
        Ok(file)
    })();
    if let Err(e) = &file {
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
    Roots { made, file: file.ok() }
}
