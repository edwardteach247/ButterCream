//! §7.0 Retail Binary Immutability Contract enforcement helpers.
//!
//! All transformations operate strictly in copy-on-write RAM or emit separate,
//! renamed `<cache_dir>/images/buttercream-<kind>-<source_blake3_16>.<ext>`
//! artifacts verified against the untouched retail executable's full 32-byte
//! BLAKE3 digest.

use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use crate::TitleApiError;

/// Prefix enforced on all newly emitted offline/cached ButterCream image artifacts.
pub const ARTIFACT_PREFIX: &str = "buttercream-";

/// Rejects `candidate` if it points at `retail_exe`, resides inside the retail
/// executable's own directory, or descends below `retail_exe`.
pub fn ensure_artifact_path_safe(retail_exe: &Path, candidate: &Path) -> Result<(), TitleApiError> {
    if candidate.as_os_str().is_empty() {
        return Err(TitleApiError::ImmutableRetailPath {
            candidate: candidate.to_path_buf(),
            retail_exe: retail_exe.to_path_buf(),
        });
    }
    let retail_resolved = resolve_best_effort(retail_exe);
    let cand_resolved = resolve_best_effort(candidate);

    if paths_equal(&cand_resolved, &retail_resolved)
        || has_ancestor_equal(&cand_resolved, &retail_resolved)
    {
        return Err(TitleApiError::ImmutableRetailPath {
            candidate: candidate.to_path_buf(),
            retail_exe: retail_exe.to_path_buf(),
        });
    }

    if let (Some(cand_parent), Some(retail_parent)) =
        (cand_resolved.parent(), retail_resolved.parent())
        && paths_equal(cand_parent, retail_parent)
    {
        return Err(TitleApiError::ImmutableRetailPath {
            candidate: candidate.to_path_buf(),
            retail_exe: retail_exe.to_path_buf(),
        });
    }
    Ok(())
}

/// Rejects `cache_images_dir` if it is empty, equals `retail_exe`, descends
/// below `retail_exe`, or equals `retail_exe`'s parent directory.
pub fn ensure_artifact_dir_distinct(
    retail_exe: &Path,
    cache_images_dir: &Path,
) -> Result<(), TitleApiError> {
    if cache_images_dir.as_os_str().is_empty() {
        return Err(TitleApiError::ImmutableRetailPath {
            candidate: cache_images_dir.to_path_buf(),
            retail_exe: retail_exe.to_path_buf(),
        });
    }
    let retail_resolved = resolve_best_effort(retail_exe);
    let dir_resolved = resolve_best_effort(cache_images_dir);

    if paths_equal(&dir_resolved, &retail_resolved)
        || has_ancestor_equal(&dir_resolved, &retail_resolved)
    {
        return Err(TitleApiError::ImmutableRetailPath {
            candidate: cache_images_dir.to_path_buf(),
            retail_exe: retail_exe.to_path_buf(),
        });
    }

    if let Some(retail_parent) = retail_resolved.parent()
        && paths_equal(&dir_resolved, retail_parent)
    {
        return Err(TitleApiError::ImmutableRetailPath {
            candidate: cache_images_dir.to_path_buf(),
            retail_exe: retail_exe.to_path_buf(),
        });
    }
    Ok(())
}

/// Builds and validates `<cache_images_dir>/buttercream-<kind>-<source_blake3_16>.<ext>`.
pub fn cache_artifact_path(
    cache_images_dir: &Path,
    retail_exe: &Path,
    kind: &str,
    source_blake3: [u8; 32],
    ext: &str,
) -> Result<PathBuf, TitleApiError> {
    ensure_artifact_dir_distinct(retail_exe, cache_images_dir)?;
    if kind.is_empty()
        || !kind
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(TitleApiError::InvalidArtifactKind(kind.to_owned()));
    }
    if ext.is_empty() || !ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(TitleApiError::InvalidArtifactExtension(ext.to_owned()));
    }
    let hash_hex = blake3::Hash::from_bytes(source_blake3).to_hex();
    let short_hex = &hash_hex[..16];
    let candidate = cache_images_dir.join(format!("{ARTIFACT_PREFIX}{kind}-{short_hex}.{ext}"));
    ensure_artifact_path_safe(retail_exe, &candidate)?;
    Ok(candidate)
}

/// Verifies that an artifact's embedded `source_blake3` equals the expected retail digest.
pub fn verify_source_blake3(expected: [u8; 32], actual: [u8; 32]) -> Result<(), TitleApiError> {
    if expected == actual {
        return Ok(());
    }
    Err(TitleApiError::ArtifactHashMismatch {
        expected: blake3::Hash::from_bytes(expected).to_hex().to_string(),
        actual: blake3::Hash::from_bytes(actual).to_hex().to_string(),
    })
}

/// Opens `retail_exe` strictly read-only, streams it into BLAKE3, and verifies `expected`.
pub fn verify_retail_file_blake3(retail_exe: &Path, expected: [u8; 32]) -> Result<(), TitleApiError> {
    let mut file = File::open(retail_exe).map_err(|source| TitleApiError::Io {
        path: retail_exe.to_path_buf(),
        source,
    })?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|source| TitleApiError::Io {
            path: retail_exe.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    verify_source_blake3(expected, *hasher.finalize().as_bytes())
}

fn has_ancestor_equal(path: &Path, target: &Path) -> bool {
    path.ancestors().any(|anc| paths_equal(anc, target))
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    if cfg!(windows) {
        a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    } else {
        a == b
    }
}

fn resolve_best_effort(path: &Path) -> PathBuf {
    let mut existing = path;
    let mut tail = Vec::new();
    loop {
        if let Ok(canon) = std::fs::canonicalize(existing) {
            let mut out = canon;
            for part in tail.into_iter().rev() {
                out.push(part);
            }
            return normalize_path(&out);
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_os_string());
                existing = parent;
            }
            _ => return normalize_path(path),
        }
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                Some(Component::ParentDir | Component::CurDir) | None => {
                    out.push(component.as_os_str());
                }
            },
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_retail_exe_and_same_directory_outputs() {
        let retail = Path::new("C:/Games/Retail/game_scarlett_master.exe");
        let same_exe_dot = Path::new("C:/Games/Retail/./game_scarlett_master.exe");
        let sibling = Path::new("C:/Games/Retail/buttercream-bolt-0000000000000000.exe");
        let cache_dir = Path::new("C:/Cache/ButterCream/images");
        let hash = [0xABu8; 32];

        assert!(matches!(
            ensure_artifact_path_safe(retail, retail),
            Err(TitleApiError::ImmutableRetailPath { .. })
        ));
        assert!(matches!(
            ensure_artifact_path_safe(retail, same_exe_dot),
            Err(TitleApiError::ImmutableRetailPath { .. })
        ));
        assert!(matches!(
            ensure_artifact_path_safe(retail, sibling),
            Err(TitleApiError::ImmutableRetailPath { .. })
        ));
        assert!(matches!(
            ensure_artifact_dir_distinct(retail, Path::new("C:/Games/Retail")),
            Err(TitleApiError::ImmutableRetailPath { .. })
        ));
        assert!(matches!(
            cache_artifact_path(cache_dir, retail, "../bad", hash, "exe"),
            Err(TitleApiError::InvalidArtifactKind(_))
        ));
        assert!(matches!(
            cache_artifact_path(cache_dir, retail, "bolt", hash, ".exe"),
            Err(TitleApiError::InvalidArtifactExtension(_))
        ));

        let safe = cache_artifact_path(cache_dir, retail, "bolt", hash, "exe")
            .expect("separate cache dir must be accepted");
        assert!(safe.ends_with("buttercream-bolt-abababababababab.exe"));
    }

    #[test]
    fn verifies_source_blake3_read_only_and_rejects_mismatch() {
        let good = *blake3::hash(b"scarlett-retail").as_bytes();
        let bad = *blake3::hash(b"tampered").as_bytes();
        assert!(verify_source_blake3(good, good).is_ok());
        assert!(matches!(
            verify_source_blake3(good, bad),
            Err(TitleApiError::ArtifactHashMismatch { .. })
        ));

        let unique = format!(
            "larp-title-api-ro-test-{}-{}.bin",
            std::process::id(),
            good[0]
        );
        let path = std::env::temp_dir().join(unique);
        std::fs::write(&path, b"scarlett-retail").expect("write temp test file");
        let ok_res = verify_retail_file_blake3(&path, good);
        let err_res = verify_retail_file_blake3(&path, bad);
        let _ = std::fs::remove_file(&path);
        assert!(ok_res.is_ok());
        assert!(matches!(err_res, Err(TitleApiError::ArtifactHashMismatch { .. })));
    }
}
