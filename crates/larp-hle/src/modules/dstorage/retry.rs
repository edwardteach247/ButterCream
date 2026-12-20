// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `60-vodka-rdna` (`1b33132`, upstream vodka / `recompdev/tequila#8`, GPL-3.0-or-later).
//! Adler-32 trailer recovery for 64 KiB `.rpf` plain-zlib records whose
//! `source_size` omits up to 4 trailing bytes of the RFC 1950 Adler-32 trailer.
//!
//! Only invoked on the cold retry path after both the initial decode and
//! ButterCreme's uncached `FILE_FLAG_NO_BUFFERING` reread fail with
//! `INVALID_DATA`. Never mutates `out` unless the completed stream fills
//! `out` completely with a valid `zlib-rs` checksum.
//!
//! `LARP_DSTORAGE_RETRY_ADLER=0|off|false|no` disables (default ON).

use std::os::windows::fs::FileExt;
use std::sync::OnceLock;

use super::{END_OF_FILE, HRESULT, INVALID_DATA, from_win32};

const MAX_RECORD_BYTES: usize = 4 << 20;
const RPF_SHORT_TRAILER_DEST: usize = 65_536;
const ADLER_TRAILER_BYTES: usize = 4;

/// Whether truncated Adler-32 trailer retry is enabled (default ON).
pub(super) fn adler_retry_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        super::default_on_flag(std::env::var("LARP_DSTORAGE_RETRY_ADLER").ok().as_deref())
    })
}

fn read_exact_at(file: &std::fs::File, out: &mut [u8], offset: u64) -> Result<(), HRESULT> {
    let mut done = 0usize;
    while done < out.len() {
        match file.seek_read(&mut out[done..], offset + done as u64) {
            Ok(0) => return Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(e) => return Err(from_win32(&e)),
        }
    }
    Ok(())
}

/// Appends up to 4 trailing Adler-32 bytes to `source`, inflates with strict
/// RFC 1950 `zlib-rs` checksum validation, and returns the decoded length only
/// when it fills `out` completely.
pub(super) fn finish_adler_record(
    source: &mut Vec<u8>,
    out: &mut [u8],
    tail: &[u8],
) -> Result<usize, &'static str> {
    let tail = &tail[..tail.len().min(ADLER_TRAILER_BYTES)];
    if tail.is_empty() || source.len() > MAX_RECORD_BYTES - tail.len() || out.len() > MAX_RECORD_BYTES {
        return Err("record size outside Adler-32 retry limits");
    }
    source
        .try_reserve_exact(tail.len())
        .map_err(|_| "out of memory for Adler-32 retry")?;
    source.extend_from_slice(tail);
    let mut state = zlib_rs::Inflate::new(true, 15);
    let written = super::inflate_run(&mut state, true, source, out)
        .map_err(|_| "completed record failed strict zlib inflate")?;
    if written != out.len() {
        return Err("completed record did not fill destination");
    }
    Ok(written)
}

/// Pure retry helper for 64 KiB `.rpf` plain zlib records missing the end of
/// their 4-byte Adler-32 trailer. Writes `out` only after strict decode succeeds.
pub(super) fn retry_truncated_adler_with(
    archive: &str,
    offset: u64,
    length: Option<u64>,
    source: &[u8],
    out: &mut [u8],
    mut read_tail: impl FnMut(u64, &mut [u8]) -> Result<(), HRESULT>,
) -> Result<usize, &'static str> {
    if out.len() != RPF_SHORT_TRAILER_DEST
        || !archive.to_ascii_lowercase().ends_with(".rpf")
        || source.is_empty()
        || source.len() >= MAX_RECORD_BYTES
    {
        return Err("not eligible for 64 KiB .rpf Adler-32 trailer retry");
    }
    let tail_at = offset
        .checked_add(source.len() as u64)
        .ok_or("record offset overflow")?;
    let avail = length
        .ok_or("archive length unknown")?
        .saturating_sub(tail_at);
    let tail_len = avail.min(ADLER_TRAILER_BYTES as u64) as usize;
    if tail_len == 0 {
        return Err("no bytes past record before archive EOF");
    }
    let mut extra = [0u8; ADLER_TRAILER_BYTES];
    read_tail(tail_at, &mut extra[..tail_len]).map_err(|_| "reading Adler-32 trailer failed")?;

    let mut fresh = Vec::new();
    fresh
        .try_reserve_exact(source.len() + tail_len)
        .map_err(|_| "out of memory for Adler-32 retry source")?;
    fresh.extend_from_slice(source);

    let mut decoded = Vec::new();
    decoded
        .try_reserve_exact(out.len())
        .map_err(|_| "out of memory for Adler-32 retry destination")?;
    decoded.resize(out.len(), 0);

    let n = finish_adler_record(&mut fresh, &mut decoded, &extra[..tail_len])?;
    out[..n].copy_from_slice(&decoded[..n]);
    Ok(n)
}

/// Attempts to recover a failed 64 KiB `.rpf` plain-zlib file request by
/// reading up to 4 trailing Adler-32 bytes from `file` and validating with
/// strict `zlib-rs`. Leaves `out` unchanged on error.
#[cold]
pub(super) fn try_recover_adler_trailer(
    file: &std::fs::File,
    archive: &str,
    offset: u64,
    length: Option<u64>,
    source: &[u8],
    out: &mut [u8],
) -> Result<usize, HRESULT> {
    if !adler_retry_enabled() {
        return Err(INVALID_DATA);
    }
    match retry_truncated_adler_with(archive, offset, length, source, out, |at, buf| {
        read_exact_at(file, buf, at)
    }) {
        Ok(n) => {
            tracing::warn!(
                archive,
                offset,
                source_size = source.len(),
                written = n,
                "dstorage: recovered 64 KiB .rpf record by reading missing Adler-32 trailer bytes"
            );
            Ok(n)
        }
        Err(reason) => {
            tracing::debug!(archive, offset, reason, "dstorage: Adler-32 trailer retry skipped/failed");
            Err(INVALID_DATA)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compressed_64k() -> Vec<u8> {
        let payload: Vec<u8> = (0..RPF_SHORT_TRAILER_DEST)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let mut out = vec![0u8; zlib_rs::compress_bound(payload.len())];
        let (stream, code) = zlib_rs::compress_slice(&mut out, &payload, Default::default());
        assert_eq!(code, zlib_rs::ReturnCode::Ok);
        stream.to_vec()
    }

    #[test]
    fn recovers_truncated_64k_rpf_adler_trailer_and_rejects_ineligible() {
        let full = compressed_64k();
        assert!(full.len() > 4);
        let trunc_len = full.len() - 3;
        let trunc = &full[..trunc_len];
        let trailer = &full[trunc_len..];

        // Eligible 64 KiB .rpf record recovers cleanly with exact payload.
        let mut out = vec![0xA5u8; RPF_SHORT_TRAILER_DEST];
        let n = retry_truncated_adler_with(
            "levels/main.rpf",
            100,
            Some(100 + full.len() as u64),
            trunc,
            &mut out,
            |at, buf| {
                assert_eq!(at, 100 + trunc_len as u64);
                assert_eq!(buf.len(), 3);
                buf.copy_from_slice(trailer);
                Ok(())
            },
        )
        .expect("truncated Adler-32 trailer should recover");
        assert_eq!(n, RPF_SHORT_TRAILER_DEST);
        assert_eq!(out[0], 7);
        assert_eq!(out[1], 38);

        // Non-.rpf rejected without touching `out`.
        let mut untouched = vec![0xA5u8; RPF_SHORT_TRAILER_DEST];
        assert!(
            retry_truncated_adler_with(
                "other/file.bin",
                0,
                Some(full.len() as u64),
                trunc,
                &mut untouched,
                |_, _| panic!("must not read trailer"),
            )
            .is_err()
        );
        assert!(untouched.iter().all(|&b| b == 0xA5));

        // Non-64 KiB destination rejected.
        let mut small = vec![0xA5u8; 4096];
        assert!(
            retry_truncated_adler_with(
                "levels/main.rpf",
                0,
                Some(full.len() as u64),
                trunc,
                &mut small,
                |_, _| panic!("must not read trailer"),
            )
            .is_err()
        );

        // EOF clamp: zero bytes left past record.
        assert!(
            retry_truncated_adler_with(
                "levels/main.rpf",
                0,
                Some(trunc_len as u64),
                trunc,
                &mut untouched,
                |_, _| panic!("must not read trailer"),
            )
            .is_err()
        );

        // Bad trailer byte fails without clobbering `out`.
        assert!(
            retry_truncated_adler_with(
                "levels/main.rpf",
                0,
                Some(full.len() as u64),
                trunc,
                &mut untouched,
                |_, buf| {
                    buf.copy_from_slice(&[trailer[0] ^ 1, trailer[1], trailer[2]]);
                    Ok(())
                },
            )
            .is_err()
        );
        assert!(untouched.iter().all(|&b| b == 0xA5));
    }
}
