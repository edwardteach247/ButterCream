//! Best-effort read-ahead (`20-tequila`, GPL-3.0-or-later).
//! Each DirectStorage worker maps at most one temporary view to hint the OS
//! page cache for the next queued file read while decompressing the current one.

const GRANULARITY: u64 = 64 << 10; // Windows file mapping offsets are 64 KiB aligned.
const MAX_HINT: usize = 1 << 20;

#[derive(Debug, PartialEq)]
struct Window {
    base: u64,
    skip: usize,
    len: usize,
}

impl Window {
    fn new(size: u64, offset: u64, bytes: u32) -> Option<Self> {
        if bytes == 0 || offset.checked_add(u64::from(bytes))? > size {
            return None;
        }
        let skip = offset % GRANULARITY;
        Some(Self {
            base: offset - skip,
            skip: skip as usize,
            len: (bytes as usize).min(MAX_HINT),
        })
    }
}

#[cfg(windows)]
#[derive(Default)]
pub(super) struct Mapping(std::sync::OnceLock<Option<std::os::windows::io::OwnedHandle>>);

#[cfg(windows)]
impl Mapping {
    pub(super) fn hint(&self, file: &std::fs::File, size: u64, offset: u64, bytes: u32) {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY, PrefetchVirtualMemory,
            UnmapViewOfFile, WIN32_MEMORY_RANGE_ENTRY,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let Some(Window { base, skip, len }) = Window::new(size, offset, bytes) else {
            return;
        };
        let Some(mapping) = self.0.get_or_init(|| {
            // SAFETY: the file remains open. Zero maximum size uses its current length.
            let handle = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle(),
                    std::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            // SAFETY: a successful call returns a new handle owned by this file object.
            (!handle.is_null()).then(|| unsafe { OwnedHandle::from_raw_handle(handle) })
        }) else {
            return;
        };
        // SAFETY: the aligned view includes the entire hint and stays mapped through the call.
        unsafe {
            let view = MapViewOfFile(
                mapping.as_raw_handle(),
                FILE_MAP_READ,
                (base >> 32) as u32,
                base as u32,
                skip + len,
            );
            if view.Value.is_null() {
                return;
            }
            let range = WIN32_MEMORY_RANGE_ENTRY {
                VirtualAddress: view.Value.byte_add(skip),
                NumberOfBytes: len,
            };
            PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
            UnmapViewOfFile(view);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn invalid_ranges_do_not_create_a_mapping() {
        let file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        let size = file.metadata().unwrap().len();
        let mapping = Mapping::default();
        mapping.hint(&file, size, size, 1);
        assert!(mapping.0.get().is_none());
        mapping.hint(&file, size, size - 1, 1);
        assert!(mapping.0.get().is_some_and(Option::is_some));
    }

    #[test]
    fn unaligned_read_at_eof_keeps_high_offset_bits() {
        let base = (1 << 33) + GRANULARITY;
        let end = base + GRANULARITY + 6;
        let window = Window::new(end, end - 7, 7).unwrap();
        assert_eq!(window.base, base);
        assert_eq!(window.skip, GRANULARITY as usize - 1);
        assert_eq!(window.len, 7);
    }

    #[test]
    fn cap_applies_only_after_validating_the_full_read() {
        let end = u64::from(u32::MAX) + 1;
        assert_eq!(Window::new(end, 1, u32::MAX).unwrap().len, MAX_HINT);
        assert_eq!(Window::new(end, 2, u32::MAX), None);
        assert_eq!(Window::new(end, 0, 0), None);
        assert_eq!(Window::new(u64::MAX, u64::MAX - 1, 2), None);
    }
}
