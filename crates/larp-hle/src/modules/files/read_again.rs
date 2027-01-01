//! Recovery for synchronous file reads that terminate before the file's end.
//!
//! The title's reader for files opened with `FILE_FLAG_NO_BUFFERING` stops on
//! three outcomes and treats each as EOF: a 0-byte / short read,
//! `ERROR_HANDLE_EOF` (38), and `ERROR_INVALID_PARAMETER` (87). Callers assume
//! the destination buffer was filled; mid-file, stale bytes or zeros leak into
//! title memory and cause unrelated crashes later.
//!
//! When one of those outcomes lands strictly before the file's actual end on a
//! synchronous disk handle, we reopen a second *buffered* handle (no sector
//! alignment constraints), read the missing range into a temporary buffer, and
//! copy it into the title's memory from user mode (so guarded pages fault into
//! the GPU guard handler just like `fread`). Reads at or past true EOF keep
//! their original answer unchanged.
//!
//! Other errors are left to the title's own retry loop and logged at powers of
//! two.

use std::ffi::c_void;
use std::io;
use std::mem::ManuallyDrop;
use std::os::windows::fs::FileExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use windows_sys::Win32::Foundation::{
    ERROR_HANDLE_EOF, ERROR_INVALID_PARAMETER, ERROR_IO_PENDING, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_BEGIN, FILE_CURRENT, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_TYPE_DISK,
    GetFileSizeEx, GetFileType, GetFinalPathNameByHandleW, ReOpenFile, SetFilePointerEx,
};
use windows_sys::Win32::System::IO::OVERLAPPED;

use super::host;

/// Maximum bytes requested per recovery read into the scratch buffer.
const PIECE: usize = 1 << 20;
/// Backoff delays before each retry after a zero-progress attempt.
const PAUSES: [Duration; 3] = [
    Duration::from_millis(5),
    Duration::from_millis(20),
    Duration::from_millis(80),
];

/// `FILE_MODE_INFORMATION` flags from `NtQueryInformationFile`.
const FILE_NO_INTERMEDIATE_BUFFERING: u32 = 0x8;
const FILE_SYNCHRONOUS_IO: u32 = 0x10 | 0x20;
const GENERIC_READ: u32 = 0x8000_0000;

/// Arguments forwarded from `ReadFile`.
#[derive(Clone, Copy)]
pub(super) struct Read {
    pub file: *mut c_void,
    pub buffer: *mut u8,
    pub len: u32,
    pub read: *mut u32,
    pub overlapped: *mut c_void,
}

/// Inspects the host `ReadFile` outcome `(done, error)` and completes any
/// mid-file short read, `ERROR_HANDLE_EOF`, or `ERROR_INVALID_PARAMETER`
/// through a second buffered handle.
pub(super) fn answer(asked: &Read, done: i32, error: u32) -> (i32, u32) {
    if asked.file.is_null() || asked.file == INVALID_HANDLE_VALUE {
        return (done, error);
    }
    // SAFETY: caller-provided output count pointer, if non-null.
    let count = unsafe { asked.read.as_ref() }.copied();
    let got = match (done != 0, count) {
        (true, Some(n)) if n < asked.len => n,
        (false, _) if matches!(error, ERROR_HANDLE_EOF | ERROR_INVALID_PARAMETER) => 0,
        (false, _) => {
            static FAILED: AtomicU64 = AtomicU64::new(0);
            say_failed(asked, error, &FAILED);
            return (done, error);
        }
        _ => return (done, error),
    };
    if asked.buffer.is_null() {
        return (done, error);
    }
    let Some(ended) = Ended::inside(asked, done != 0, got) else {
        return (done, error);
    };
    let more = ended.read_beside(asked);
    ended.say(asked, done, error, more);
    if more > 0 && ended.tell(asked, more) {
        (1, 0)
    } else {
        (done, error)
    }
}

/// Metadata for a synchronous disk read that ended strictly before EOF.
struct Ended {
    at: u64,
    got: u32,
    held: u32,
    size: u64,
    mode: Option<u32>,
}

/// Bytes available in a file of `size` bytes for a read of `len` at `at`.
fn held(size: u64, at: u64, len: u32) -> u32 {
    u32::try_from(size.saturating_sub(at))
        .unwrap_or(u32::MAX)
        .min(len)
}

/// Opens a separate buffered handle to the same underlying file object.
fn reopen_buffered(file: &std::fs::File) -> io::Result<std::fs::File> {
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `file` is an open handle borrowed for this call; the returned handle is ours alone.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, share, 0) };
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: freshly opened handle owned exclusively by this `File`.
    Ok(unsafe { std::fs::File::from_raw_handle(handle) })
}

/// Starting offset of a synchronous read that advanced the file pointer by
/// `moved` bytes, or `None` for asynchronous handles / non-seekable objects.
fn place(asked: &Read, mode: Option<u32>, moved: u32) -> Option<u64> {
    // SAFETY: caller-provided `OVERLAPPED` pointer, if non-null.
    let overlapped = unsafe { asked.overlapped.cast::<OVERLAPPED>().as_ref() };
    let synchronous = match mode {
        Some(m) => m & FILE_SYNCHRONOUS_IO != 0,
        // Without mode info, treat a non-null event handle as asynchronous.
        None => overlapped.is_none_or(|o| o.hEvent.is_null()),
    };
    if !synchronous {
        return None;
    }
    match overlapped {
        // SAFETY: `Offset`/`OffsetHigh` are the file-read arm of `OVERLAPPED`.
        Some(o) => Some(unsafe {
            (u64::from(o.Anonymous.Anonymous.OffsetHigh) << 32)
                | u64::from(o.Anonymous.Anonymous.Offset)
        }),
        None => {
            let mut now = 0i64;
            // SAFETY: zero-distance query does not move the file pointer.
            if unsafe { SetFilePointerEx(asked.file, 0, &mut now, FILE_CURRENT) } == 0 {
                return None;
            }
            u64::try_from(now).ok()?.checked_sub(u64::from(moved))
        }
    }
}

/// Logs non-38/87 synchronous disk read failures at powers of two.
/// Returns `true` when a log line was emitted.
fn say_failed(asked: &Read, error: u32, count: &AtomicU64) -> bool {
    if error == ERROR_IO_PENDING {
        return false;
    }
    // SAFETY: plain handle type query.
    if unsafe { GetFileType(asked.file) } != FILE_TYPE_DISK {
        return false;
    }
    let file_mode = mode(asked.file);
    let Some(at) = place(asked, file_mode, 0) else {
        return false;
    };
    let n = count.fetch_add(1, Relaxed) + 1;
    if !n.is_power_of_two() {
        return false;
    }
    tracing::warn!(
        n,
        file = ?file_name(asked.file),
        offset = at,
        len = asked.len,
        error,
        why = %io::Error::from_raw_os_error(error as i32),
        address = format_args!("{:#x}", asked.buffer as usize),
        unbuffered = file_mode.map(|m| m & FILE_NO_INTERMEDIATE_BUFFERING != 0),
        "file reads: ReadFile failed (title reader retries)"
    );
    true
}

impl Ended {
    /// Returns `Some` only when `got` is strictly less than what the file holds
    /// at the read's offset on a synchronous disk handle.
    fn inside(asked: &Read, done: bool, got: u32) -> Option<Self> {
        // SAFETY: plain metadata queries on the caller's handle.
        let size = unsafe {
            if GetFileType(asked.file) != FILE_TYPE_DISK {
                return None;
            }
            let mut size = 0i64;
            if GetFileSizeEx(asked.file, &mut size) == 0 {
                return None;
            }
            u64::try_from(size).ok()?
        };
        let file_mode = mode(asked.file);
        let at = place(asked, file_mode, if done { got } else { 0 })?;
        let held = held(size, at, asked.len);
        (got < held).then_some(Self {
            at,
            got,
            held,
            size,
            mode: file_mode,
        })
    }

    /// Reads the missing range through a second buffered handle and copies it
    /// into `asked.buffer` from user mode. Returns the number of recovered bytes.
    fn read_beside(&self, asked: &Read) -> u32 {
        // SAFETY: borrowed handle remains owned by the caller and is never closed here.
        let file = ManuallyDrop::new(unsafe { std::fs::File::from_raw_handle(asked.file) });
        let mut second: Option<std::fs::File> = None;
        fill(
            (self.held - self.got) as usize,
            |from, out| {
                if second.is_none() {
                    second = Some(reopen_buffered(&file)?);
                }
                let handle = second.as_ref().ok_or(io::ErrorKind::NotFound)?;
                handle.seek_read(out, self.at + u64::from(self.got) + from as u64)
            },
            |from, bytes| {
                let to = asked.buffer as usize + self.got as usize + from;
                // Copy from user mode so guarded pages fault into the GPU guard handler.
                larp_gpu::kernel_write_begins(to, bytes.len());
                // SAFETY: caller's buffer holds `asked.len` bytes and `got + from + bytes.len() <= held <= len`.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, bytes.len());
                }
                larp_gpu::kernel_wrote(to, bytes.len());
            },
            std::thread::sleep,
        ) as u32
    }

    /// Updates the caller's file pointer, `OVERLAPPED`, and byte count to
    /// reflect `more` recovered bytes. Returns `false` if a sequential handle's
    /// file pointer could not be advanced.
    fn tell(&self, asked: &Read, more: u32) -> bool {
        let total = self.got + more;
        let end = i64::try_from(self.at + u64::from(total)).unwrap_or(i64::MAX);
        // SAFETY: caller's open disk handle.
        let moved =
            unsafe { SetFilePointerEx(asked.file, end, std::ptr::null_mut(), FILE_BEGIN) } != 0;
        // SAFETY: caller-provided `OVERLAPPED` and output count pointers, if non-null.
        unsafe {
            match asked.overlapped.cast::<OVERLAPPED>().as_mut() {
                Some(o) => {
                    o.Internal = 0;
                    o.InternalHigh = total as usize;
                }
                None if !moved => return false,
                None => {}
            }
            if let Some(read) = asked.read.as_mut() {
                *read = total;
            }
        }
        true
    }

    /// Logs a mid-file recovery event at powers of two.
    fn say(&self, asked: &Read, done: i32, error: u32, more: u32) {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let n = COUNT.fetch_add(1, Relaxed) + 1;
        if !n.is_power_of_two() {
            return;
        }
        tracing::warn!(
            n,
            file = ?file_name(asked.file),
            file_size = self.size,
            offset = self.at,
            len = asked.len,
            got = self.got,
            error = if done != 0 { 0 } else { error },
            address = format_args!("{:#x}", asked.buffer as usize),
            in_page = asked.buffer as usize & 0xFFF,
            unbuffered = self.mode.map(|m| m & FILE_NO_INTERMEDIATE_BUFFERING != 0),
            read_beside = more,
            missing = self.held - self.got - more,
            "file reads: ReadFile ended mid-file; recovered missing bytes via second buffered handle"
        );
    }
}

/// Reads up to `missing` bytes in chunks of `PIECE` using `read` and forwards
/// each non-empty chunk to `put`. Stops after one initial attempt plus
/// `PAUSES.len()` consecutive empty/error attempts.
fn fill(
    missing: usize,
    mut read: impl FnMut(usize, &mut [u8]) -> io::Result<usize>,
    mut put: impl FnMut(usize, &[u8]),
    mut pause: impl FnMut(Duration),
) -> usize {
    let mut beside = vec![0u8; missing.min(PIECE)];
    let (mut came, mut empty) = (0, 0);
    while came < missing {
        let want = (missing - came).min(PIECE);
        let n = read(came, &mut beside[..want]).unwrap_or(0).min(want);
        if n > 0 {
            put(came, &beside[..n]);
            came += n;
            empty = 0;
        } else if let Some(&delay) = PAUSES.get(empty) {
            pause(delay);
            empty += 1;
        } else {
            break;
        }
    }
    came
}

/// Queries `FileModeInformation` for `file`, returning `None` if unavailable.
fn mode(file: *mut c_void) -> Option<u32> {
    const FILE_MODE_INFORMATION: i32 = 16;
    let (mut status, mut file_mode) = ([0usize; 2], 0u32);
    let rc = host!("ntdll.dll", "NtQueryInformationFile": extern "system" fn(*mut c_void, *mut usize, *mut u32, u32, i32) -> i32)(
        file,
        status.as_mut_ptr(),
        &mut file_mode,
        size_of::<u32>() as u32,
        FILE_MODE_INFORMATION,
    );
    (rc >= 0).then_some(file_mode)
}

/// Returns only the file's basename so host folders/usernames are not logged.
fn file_name(file: *mut c_void) -> String {
    let mut path = vec![0u16; 1024];
    // SAFETY: buffer capacity matches `path.len()`.
    let n =
        unsafe { GetFinalPathNameByHandleW(file, path.as_mut_ptr(), path.len() as u32, 0) } as usize;
    let path = path.get(..n).unwrap_or_default();
    let start = path
        .iter()
        .rposition(|&c| c == u16::from(b'\\'))
        .map_or(0, |at| at + 1);
    String::from_utf16_lossy(&path[start..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED};

    const PAGE: usize = 4096;

    /// Page-aligned buffer matching the title's unbuffered read destinations.
    #[repr(align(4096))]
    struct AlignedBuf([u8; 3 * PAGE]);

    fn pattern(at: usize) -> u8 {
        (at * 31 + at / 251) as u8
    }

    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn new(label: &str, len: usize) -> Self {
            let unique = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "larp-read-again-{}-{label}-{unique}",
                std::process::id()
            ));
            let data: Vec<u8> = (0..len).map(pattern).collect();
            std::fs::write(&path, data).unwrap();
            Self(path)
        }

        fn open(&self, flags: u32) -> std::fs::File {
            std::fs::OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ)
                .custom_flags(flags)
                .open(&self.0)
                .unwrap()
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    extern "system" fn real_read(
        file: *mut c_void,
        buffer: *mut u8,
        len: u32,
        read: *mut u32,
        overlapped: *mut c_void,
    ) -> i32 {
        host!("kernel32.dll", "ReadFile": super::super::HostRead)(
            file, buffer, len, read, overlapped,
        )
    }

    extern "system" fn short_one_page(
        file: *mut c_void,
        buffer: *mut u8,
        len: u32,
        read: *mut u32,
        overlapped: *mut c_void,
    ) -> i32 {
        real_read(file, buffer, len.min(PAGE as u32), read, overlapped)
    }

    extern "system" fn zero_success(
        _file: *mut c_void,
        _buffer: *mut u8,
        _len: u32,
        read: *mut u32,
        _overlapped: *mut c_void,
    ) -> i32 {
        if !read.is_null() {
            // SAFETY: test-owned count slot.
            unsafe { *read = 0 };
        }
        // SAFETY: mirror a successful Win32 call leaving no stale error.
        unsafe { windows_sys::Win32::Foundation::SetLastError(0) };
        1
    }

    extern "system" fn fail_with<const ERR: u32>(
        _file: *mut c_void,
        _buffer: *mut u8,
        _len: u32,
        read: *mut u32,
        _overlapped: *mut c_void,
    ) -> i32 {
        if !read.is_null() {
            // SAFETY: test-owned count slot.
            unsafe { *read = 0 };
        }
        // SAFETY: plain thread-local error setter.
        unsafe { windows_sys::Win32::Foundation::SetLastError(ERR) };
        0
    }

    fn invoke(
        file: &std::fs::File,
        offset: Option<u64>,
        len: usize,
        host_read: super::super::HostRead,
    ) -> (i32, u32, u32, Box<AlignedBuf>) {
        let mut buf = Box::new(AlignedBuf([0xEE; 3 * PAGE]));
        let mut overlapped = OVERLAPPED::default();
        let ov_ptr = match offset {
            Some(at) => {
                overlapped.Anonymous.Anonymous.Offset = at as u32;
                overlapped.Anonymous.Anonymous.OffsetHigh = (at >> 32) as u32;
                (&raw mut overlapped).cast()
            }
            None => std::ptr::null_mut(),
        };
        let mut count = 0xCAFE_BABEu32;
        let done = super::super::read_file_by(
            host_read,
            file.as_raw_handle(),
            buf.0.as_mut_ptr(),
            len as u32,
            &mut count,
            ov_ptr,
        );
        // SAFETY: plain thread-local error getter.
        let err = unsafe { GetLastError() };
        (done, err, count, buf)
    }

    #[test]
    fn mid_file_short_and_zero_reads_recover_via_second_handle() {
        let temp = TempFile::new("short", 3 * PAGE);
        for host_read in [short_one_page, zero_success] {
            let file = temp.open(FILE_FLAG_NO_BUFFERING);
            let (done, err, count, buf) = invoke(&file, Some(0), 2 * PAGE, host_read);
            assert_eq!((done, err, count), (1, 0, (2 * PAGE) as u32));
            assert!((0..2 * PAGE).all(|i| buf.0[i] == pattern(i)));
            assert!(buf.0[2 * PAGE..].iter().all(|&b| b == 0xEE));
        }

        // Sequential read (no OVERLAPPED) also advances the file pointer cleanly.
        let file = temp.open(FILE_FLAG_NO_BUFFERING);
        let (done, err, count, buf) = invoke(&file, None, 2 * PAGE, short_one_page);
        assert_eq!((done, err, count), (1, 0, (2 * PAGE) as u32));
        assert!((0..2 * PAGE).all(|i| buf.0[i] == pattern(i)));
        let mut pos = 0i64;
        // SAFETY: valid test handle.
        assert_ne!(
            unsafe { SetFilePointerEx(file.as_raw_handle(), 0, &mut pos, FILE_CURRENT) },
            0
        );
        assert_eq!(pos, (2 * PAGE) as i64);
    }

    #[test]
    fn mid_file_err_38_and_87_recover_via_second_handle() {
        let temp = TempFile::new("errs", 3 * PAGE + 137);
        let file = temp.open(FILE_FLAG_NO_BUFFERING);

        for host_read in [
            fail_with::<ERROR_HANDLE_EOF>,
            fail_with::<ERROR_INVALID_PARAMETER>,
        ] {
            let (done, err, count, buf) = invoke(&file, Some(PAGE as u64), 2 * PAGE, host_read);
            assert_eq!((done, err, count), (1, 0, (2 * PAGE) as u32));
            assert!((0..2 * PAGE).all(|i| buf.0[i] == pattern(PAGE + i)));
        }

        // Real unaligned unbuffered read (host returns ERROR_INVALID_PARAMETER) recovers too.
        let mut buf = [0xEEu8; 64];
        let mut overlapped = OVERLAPPED::default();
        overlapped.Anonymous.Anonymous.Offset = 7;
        let mut count = 0u32;
        let done = super::super::ReadFile(
            file.as_raw_handle(),
            buf.as_mut_ptr(),
            64,
            &mut count,
            (&raw mut overlapped).cast(),
        );
        assert_eq!((done, count), (1, 64));
        assert!((0..64).all(|i| buf[i] == pattern(7 + i)));
    }

    #[test]
    fn true_eof_passes_through_unchanged() {
        let temp = TempFile::new("eof", 2 * PAGE);
        let file = temp.open(FILE_FLAG_NO_BUFFERING);

        // Starting strictly past EOF preserves ERROR_HANDLE_EOF and untouched buffer.
        let (done, err, count, buf) = invoke(&file, Some(3 * PAGE as u64), PAGE, real_read);
        assert_eq!((done, err, count), (0, ERROR_HANDLE_EOF, 0));
        assert!(buf.0.iter().all(|&b| b == 0xEE));

        // 0-byte success at true EOF stays a 0-byte success.
        let (done, err, count, buf) = invoke(&file, Some(2 * PAGE as u64), PAGE, zero_success);
        assert_eq!((done, err, count), (1, 0, 0));
        assert!(buf.0.iter().all(|&b| b == 0xEE));
    }

    #[test]
    fn other_errors_pass_through_and_log_at_powers_of_two() {
        const ERROR_NOACCESS: u32 = 998;
        const ERROR_NO_SYSTEM_RESOURCES: u32 = 1450;
        let temp = TempFile::new("other", 2 * PAGE);
        let file = temp.open(FILE_FLAG_NO_BUFFERING);

        let (done, err, _, buf) = invoke(&file, Some(0), PAGE, fail_with::<ERROR_NOACCESS>);
        assert_eq!((done, err), (0, ERROR_NOACCESS));
        assert!(buf.0.iter().all(|&b| b == 0xEE));

        let mut mem = [0u8; 16];
        let asked = Read {
            file: file.as_raw_handle(),
            buffer: mem.as_mut_ptr(),
            len: 16,
            read: std::ptr::null_mut(),
            overlapped: std::ptr::null_mut(),
        };
        let count = AtomicU64::new(0);
        let emitted: Vec<bool> = (0..5)
            .map(|_| say_failed(&asked, ERROR_NO_SYSTEM_RESOURCES, &count))
            .collect();
        assert_eq!(emitted, [true, true, false, true, false]);

        let skipped = AtomicU64::new(0);
        assert!(!say_failed(&asked, ERROR_IO_PENDING, &skipped));
        assert_eq!(skipped.load(Relaxed), 0);
    }

    #[test]
    fn async_handle_and_invalid_inputs_pass_through() {
        let temp = TempFile::new("async", 2 * PAGE);
        let async_file = temp.open(FILE_FLAG_OVERLAPPED);
        if mode(async_file.as_raw_handle()).is_some() {
            let (done, err, _, _) = invoke(
                &async_file,
                Some(0),
                PAGE,
                fail_with::<ERROR_INVALID_PARAMETER>,
            );
            assert_eq!((done, err), (0, ERROR_INVALID_PARAMETER));
        }

        let mut count = 0u32;
        let null_handle = Read {
            file: std::ptr::null_mut(),
            buffer: [0u8; 16].as_mut_ptr(),
            len: 16,
            read: &mut count,
            overlapped: std::ptr::null_mut(),
        };
        assert_eq!(
            answer(&null_handle, 0, ERROR_INVALID_PARAMETER),
            (0, ERROR_INVALID_PARAMETER)
        );

        let invalid_handle = Read {
            file: INVALID_HANDLE_VALUE,
            ..null_handle
        };
        assert_eq!(
            answer(&invalid_handle, 0, ERROR_HANDLE_EOF),
            (0, ERROR_HANDLE_EOF)
        );

        let sync_file = temp.open(0);
        let null_buf = Read {
            file: sync_file.as_raw_handle(),
            buffer: std::ptr::null_mut(),
            len: 16,
            read: &mut count,
            overlapped: std::ptr::null_mut(),
        };
        assert_eq!(answer(&null_buf, 0, ERROR_HANDLE_EOF), (0, ERROR_HANDLE_EOF));
    }

    #[test]
    fn fill_retries_are_bounded_and_reset_on_progress() {
        let (mut calls, mut out, mut slept) = (0, Vec::new(), Vec::new());
        let came = fill(
            10,
            |from, dst| {
                calls += 1;
                match calls {
                    1 => Err(io::Error::from_raw_os_error(ERROR_INVALID_PARAMETER as i32)),
                    2 => Ok(0),
                    3 => {
                        dst[..4].fill(from as u8);
                        Ok(4)
                    }
                    // Fail once again after progress to verify `empty` counter reset.
                    4 => Ok(0),
                    _ => {
                        dst.fill(from as u8);
                        Ok(dst.len())
                    }
                }
            },
            |from, bytes| {
                assert_eq!(from, out.len());
                out.extend_from_slice(bytes);
            },
            |delay| slept.push(delay),
        );
        assert_eq!((came, calls), (10, 5));
        assert_eq!(out, [0, 0, 0, 0, 4, 4, 4, 4, 4, 4]);
        assert_eq!(slept, [PAUSES[0], PAUSES[1], PAUSES[0]]);

        let mut calls = 0;
        let came = fill(
            10,
            |_, _| {
                calls += 1;
                Ok(0)
            },
            |_, _| panic!("unexpected bytes"),
            |_| {},
        );
        assert_eq!((came, calls), (0, 1 + PAUSES.len()));
    }

    #[test]
    fn held_clamps_safely_at_eof_and_overflow() {
        assert_eq!(held(100, 0, 40), 40);
        assert_eq!(held(100, 80, 40), 20);
        assert_eq!(held(100, 100, 40), 0);
        assert_eq!(held(100, 200, 40), 0);
        assert_eq!(held(u64::MAX, 0, u32::MAX), u32::MAX);
    }
}
