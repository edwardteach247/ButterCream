//! Live alternating-frame DXIL shader A/B profiler (`W8E-2` / `42-yotikz 3785751`).
//!
//! Off (zero overhead) unless a `shader-ab` folder exists beside the executable containing
//! `<16-hex-hash>.<stage>.dxil` files (`stage` in `vertex | pixel | compute | mesh`).
//!
//! On odd frames (`second() == true`), pipelines carrying a matching program can bind an
//! alternate host pipeline built with the file's DXIL while preserving the translated
//! interface (`~b` suffix in `LARP_CARD_TIMES`, which expands to 400 listed kinds so both
//! A and B variants appear side by side over the exact same scene a single frame apart).

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

/// Loads valid `<16-hex-hash>.<stage>.dxil` DXBC containers from `dir` and signs each
/// container's MD5 digest (`bytes[4..20]`) via `larp_shader::emit::container_digest`.
pub(crate) fn load_dir(dir: &Path) -> HashMap<(String, String), Vec<u8>> {
    let mut files = HashMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return files;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let mut parts = name.split('.');
        let (Some(hash), Some(stage), Some("dxil"), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let known = matches!(stage, "vertex" | "pixel" | "compute" | "mesh");
        if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) || !known {
            continue;
        }
        let Ok(mut bytes) = std::fs::read(entry.path()) else {
            continue;
        };
        if bytes.len() < 20 || &bytes[..4] != b"DXBC" {
            tracing::warn!(file = %name, "shader A/B: not a DXBC container, skipped");
            continue;
        }
        let digest = larp_shader::emit::container_digest(&bytes);
        bytes[4..20].copy_from_slice(&digest);
        files.insert((hash.to_ascii_lowercase(), stage.to_owned()), bytes);
    }
    files
}

/// The folder's signed DXIL overrides keyed by `(lowercase_hash, stage)`; read once.
fn files() -> &'static HashMap<(String, String), Vec<u8>> {
    static FILES: OnceLock<HashMap<(String, String), Vec<u8>>> = OnceLock::new();
    FILES.get_or_init(|| {
        let Some(dir) = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.join("shader-ab"))) else {
            return HashMap::new();
        };
        let files = load_dir(&dir);
        if !files.is_empty() {
            tracing::info!(
                folder = %dir.display(),
                programs = files.len(),
                "shader A/B: matching programs run alternate DXIL every other frame (`~b` in LARP_CARD_TIMES)"
            );
        }
        files
    })
}

/// Whether `shader-ab/` holds at least one alternate DXIL program.
pub(crate) fn on() -> bool {
    !files().is_empty()
}

/// Returns the signed alternate DXIL bytes for `(hash, stage)`, if present in `shader-ab/`.
#[allow(dead_code)]
pub(crate) fn code(hash: &str, stage: &str) -> Option<&'static [u8]> {
    if files().is_empty() {
        return None;
    }
    files().get(&(hash.to_ascii_lowercase(), stage.to_owned())).map(Vec::as_slice)
}

/// Whether the current frame executes the `~b` alternate shader variant (odd frames).
#[allow(dead_code)]
#[inline]
pub(crate) fn second() -> bool {
    crate::frame::current() % 2 == 1
}

/// Suffix appended to `cardzones` pass names when the `~b` variant executes.
#[allow(dead_code)]
pub(crate) const B_SUFFIX: &str = "~b";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_dir_parses_signs_and_filters_dxil_containers() {
        let dir = std::env::temp_dir().join(format!("larp-shader-ab-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Valid DXBC container (uppercase hash should normalize to lowercase).
        let mut valid = vec![0u8; 32];
        valid[..4].copy_from_slice(b"DXBC");
        valid[20..24].copy_from_slice(&1u32.to_le_bytes());
        valid[24..28].copy_from_slice(&32u32.to_le_bytes());
        std::fs::write(dir.join("ABCDEF0123456789.compute.dxil"), &valid).unwrap();

        // Invalid: non-DXBC magic, wrong stage, short hash.
        std::fs::write(dir.join("0123456789abcdef.pixel.dxil"), b"NOT_DXBC_HEADER_12345").unwrap();
        std::fs::write(dir.join("0123456789abcdef.hull.dxil"), &valid).unwrap();
        std::fs::write(dir.join("short.compute.dxil"), &valid).unwrap();

        let loaded = load_dir(&dir);
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(loaded.len(), 1);
        let bytes = loaded.get(&("abcdef0123456789".to_owned(), "compute".to_owned())).expect("loaded valid entry");
        let expected_digest = larp_shader::emit::container_digest(bytes);
        assert_eq!(&bytes[4..20], &expected_digest);
    }
}
