//! The pipeline catalogs' bytes: a read-only memory mapping of the file's
//! length at open, or a private copy where that is not wanted or not
//! possible (`LARP_CATALOG_MMAP=0`, a system without file mappings).
//! Ported from `larpcity/larp` `#1945`.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::OnceLock;

/// File bytes, mapped or copied, with the valid length worked out at open.
pub(crate) struct Catalog {
    source: Source,
    valid: usize,
    full_len: usize,
    missing: bool,
}

enum Source {
    #[cfg(windows)]
    Mapped(Mapped),
    Owned(Vec<u8>),
}

impl Catalog {
    /// The file at `path` as a read-only mapping (a private copy when
    /// `LARP_CATALOG_MMAP=0` or the mapping fails), cut at `valid_len`.
    /// A missing file is an empty catalog.
    pub(crate) fn open(path: &Path, valid_len: impl Fn(&[u8]) -> u64) -> io::Result<Self> {
        Self::open_with(path, mmap_enabled(), valid_len)
    }

    pub(crate) fn open_with(
        path: &Path,
        mmap: bool,
        valid_len: impl Fn(&[u8]) -> u64,
    ) -> io::Result<Self> {
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::missing()),
            Err(error) => return Err(error),
        };
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "catalog longer than an address space"))?;
        if len == 0 {
            return Ok(Self::empty());
        }
        #[cfg(windows)]
        let mut catalog = match mmap.then(|| Self::map(&file, len)).transpose()? {
            Some(Some(mapped)) => Self { source: Source::Mapped(mapped), valid: len, full_len: len, missing: false },
            _ => Self::owned(&mut file, len)?,
        };
        #[cfg(not(windows))]
        let mut catalog = {
            let _ = mmap;
            Self::owned(&mut file, len)?
        };
        let whole = usize::try_from(valid_len(catalog.bytes()))
            .unwrap_or(len)
            .min(catalog.source.len());
        if whole < catalog.source.len() {
            // Torn last record: the next save truncates the file, so release the
            // Windows mapping and keep only the valid prefix in a private copy.
            catalog.source = Source::Owned(catalog.bytes()[..whole].to_vec());
        }
        catalog.valid = whole;
        Ok(catalog)
    }

    pub(crate) fn empty() -> Self {
        Self { source: Source::Owned(Vec::new()), valid: 0, full_len: 0, missing: false }
    }

    fn missing() -> Self {
        Self { source: Source::Owned(Vec::new()), valid: 0, full_len: 0, missing: true }
    }

    #[allow(dead_code)]
    pub(crate) fn full_len(&self) -> u64 {
        self.full_len as u64
    }

    #[allow(dead_code)]
    pub(crate) fn is_missing(&self) -> bool {
        self.missing
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        match &self.source {
            // SAFETY: view is `valid` bytes or more and lives as long as `self`.
            #[cfg(windows)]
            Source::Mapped(mapped) => unsafe { std::slice::from_raw_parts(mapped.view.Value.cast::<u8>(), self.valid) },
            Source::Owned(bytes) => &bytes[..self.valid],
        }
    }

    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.valid
    }

    #[allow(dead_code)]
    pub(crate) fn mapped(&self) -> bool {
        match &self.source {
            #[cfg(windows)]
            Source::Mapped(_) => true,
            Source::Owned(_) => false,
        }
    }

    fn owned(file: &mut File, len: usize) -> io::Result<Self> {
        let mut bytes = Vec::with_capacity(len);
        file.read_to_end(&mut bytes)?;
        Ok(Self { valid: bytes.len(), full_len: bytes.len(), missing: false, source: Source::Owned(bytes) })
    }

    #[cfg(windows)]
    fn map(file: &File, len: usize) -> io::Result<Option<Mapped>> {
        match unsafe { Mapped::new(file, len) } {
            Ok(mapped) => Ok(Some(mapped)),
            Err(_) => Ok(None),
        }
    }
}

impl Source {
    fn len(&self) -> usize {
        match self {
            #[cfg(windows)]
            Source::Mapped(mapped) => mapped.len,
            Source::Owned(bytes) => bytes.len(),
        }
    }
}

#[cfg(windows)]
struct Mapped {
    mapping: windows_sys::Win32::Foundation::HANDLE,
    view: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

#[cfg(windows)]
impl Mapped {
    unsafe fn new(file: &File, len: usize) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY,
        };
        let max = u64::try_from(len).unwrap_or(u64::MAX);
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle().cast(),
                std::ptr::null(),
                PAGE_READONLY,
                (max >> 32) as u32,
                max as u32,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
        if view.Value.is_null() {
            unsafe { CloseHandle(mapping) };
            return Err(io::Error::last_os_error());
        }
        Ok(Self { mapping, view, len })
    }
}

#[cfg(windows)]
impl Drop for Mapped {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: handles created by `Mapped::new` and closed once here.
        unsafe {
            UnmapViewOfFile(self.view);
            CloseHandle(self.mapping);
        }
    }
}

fn mmap_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_mmap(std::env::var("LARP_CATALOG_MMAP").ok().as_deref()))
}

fn parse_mmap(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_mmap_switch_defaults_on_and_reads_the_usual_off_values() {
        assert!(parse_mmap(None));
        assert!(parse_mmap(Some("1")));
        assert!(parse_mmap(Some("on")));
        assert!(!parse_mmap(Some("0")));
        assert!(!parse_mmap(Some(" off ")));
        assert!(!parse_mmap(Some("false")));
        assert!(!parse_mmap(Some("NO")));
    }
}
