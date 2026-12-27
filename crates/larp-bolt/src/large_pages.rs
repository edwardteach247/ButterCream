//! Runtime `2 MiB` `.texthot` large-page detection & in-place residency helper (`FN2-CPU.2` / `NS3-4.1`).
//!
//! Detects a `2 MiB`-aligned `.texthot` section emitted by `larp-bolt` inside a PE32+
//! image and checks (read-only via `TOKEN_QUERY`) whether the current process already
//! holds enabled `SeLockMemoryPrivilege`. When the image was already mapped with `2 MiB`
//! large pages (`larp-loader`'s full `MEM_LARGE_PAGES` or `VirtualAlloc2(MEM_RESERVE_PLACEHOLDER)`
//! + `CreateFileMappingW(SEC_LARGE_PAGES)` + `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)`),
//! reports `texthot_large_pages = true`, `bolt_large_pages_active = true`, and
//! `backing_base == source_va` at the exact target RVA. Otherwise (e.g., `LoadLibraryExW`
//! `MEM_IMAGE` view or unprivileged user without `SeLockMemoryPrivilege`), performs honest
//! in-place `PrefetchVirtualMemory` + `VirtualLock` on `source_va` and NEVER allocates or
//! copies into a disjoint unused `MEM_LARGE_PAGES` buffer. **Never** mutates OS security
//! policy or token privileges.
//!
//! Thin call-site note for `apps/larp/src/run.rs`:
//! Call [`map_or_lock_texthot_with_loader`], log `mapping.stage0_status()`, and call
//! `mapping.leak()` whenever `mapping.virtual_locked || mapping.backing_ptr().is_some()`
//! to retain locked/mapped `.texthot` pages for the lifetime of the guest image.

use larp_pe::ImageInfo;

/// Windows x86-64 large-page size (`2 MiB`).
pub const LARGE_PAGE_BYTES: usize = 2 << 20;
/// Exact 8-byte PE section name emitted by `pe_emit::emit_bolt_pe`.
pub const TEXTHOT_SECTION_NAME: &[u8; 8] = b".texthot";
/// Upper safety cap for `VirtualLock` fallback on `.texthot`.
const MAX_TEXTHOT_LOCK_BYTES: usize = crate::MAX_HOT_BUDGET_BYTES;

/// `IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ`
const SCN_RX_MASK: u32 = 0x6000_0000;

/// Metadata for a detected `.texthot` section inside a PE image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextHotSection {
    /// Mapped image base (`0` when inspected from raw file bytes).
    pub base: usize,
    /// Section RVA relative to `base`.
    pub rva: u32,
    /// Virtual size in bytes (`VirtualSize`).
    pub virtual_size: usize,
    /// PE section characteristics flags.
    pub characteristics: u32,
    /// `true` iff `rva` (and `base + rva` when `base != 0`) is `2 MiB`-aligned.
    pub two_mib_aligned: bool,
}

impl TextHotSection {
    /// Returns the runtime virtual address (`base + rva`).
    #[inline]
    pub fn va(&self) -> usize {
        self.base.wrapping_add(self.rva as usize)
    }

    /// Returns `virtual_size` rounded up to a `2 MiB` multiple.
    #[inline]
    pub fn aligned_backing_bytes(&self) -> Option<usize> {
        if self.virtual_size == 0 {
            return None;
        }
        self.virtual_size.checked_next_multiple_of(LARGE_PAGE_BYTES)
    }

    /// Returns `true` if the section carries read+execute characteristics.
    #[inline]
    pub fn is_rx(&self) -> bool {
        (self.characteristics & SCN_RX_MASK) == SCN_RX_MASK
    }
}

/// Read-only status of `SeLockMemoryPrivilege` on the current process token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrivilegeStatus {
    /// Privilege is present in the token and currently enabled (`SE_PRIVILEGE_ENABLED`).
    Enabled,
    /// Privilege is assigned in the token but not enabled (helper never mutates token state).
    AssignedNotEnabled,
    /// Privilege is absent from the current process token.
    Absent,
    /// Platform does not support Windows `SeLockMemoryPrivilege` checks.
    Unsupported,
    /// Read-only token query failed with the returned Win32 error code.
    QueryFailed(u32),
}

impl PrivilegeStatus {
    /// Returns the Stage 0 `fallback_reason` token corresponding to a non-enabled status.
    pub fn fallback_reason(self) -> &'static str {
        match self {
            Self::Enabled => "none",
            Self::AssignedNotEnabled => "se_lock_memory_privilege_not_enabled",
            Self::Absent => "se_lock_memory_privilege_absent",
            Self::Unsupported => "platform_unsupported",
            Self::QueryFailed(_) => "token_privilege_query_failed",
        }
    }
}

/// Platform operations abstracted for deterministic unit testing without OS privilege mutation.
pub trait LargePageOps {
    /// Returns `true` if the `.texthot` span is already backed by `2 MiB` large pages.
    fn is_already_large_page(&self, _section: TextHotSection) -> bool {
        false
    }

    /// Queries (read-only) whether the current process holds enabled `SeLockMemoryPrivilege`.
    fn query_privilege(&self) -> PrivilegeStatus;

    /// Returns the OS minimum large-page size in bytes (`GetLargePageMinimum()`).
    fn large_page_minimum(&self) -> usize;

    /// Hints the OS to sequentially fault `len` bytes starting at `va` in place
    /// (`PrefetchVirtualMemory`). Returns `true` when the OS accepted the hint.
    fn prefetch_virtual_memory(&mut self, va: usize, len: usize) -> bool;

    /// Locks `len` bytes starting at `va` in place via `VirtualLock`.
    fn virtual_lock(&mut self, va: usize, len: usize) -> Result<(), u32>;

    /// Releases a prior `VirtualLock` on `Drop`.
    fn virtual_unlock(&mut self, va: usize, len: usize);
}

/// Result of attempting `2 MiB` `MEM_LARGE_PAGES` backing for `.texthot`.
///
/// Frees any allocated backing region and unlocks any fallback `VirtualLock` on `Drop`
/// unless [`Self::leak`] is called to retain residency for the lifetime of the image.
#[derive(Debug)]
pub struct TextHotMapping {
    pub texthot_large_pages: bool,
    pub bolt_large_pages_active: bool,
    pub bolt_placeholder_mapped_bytes: usize,
    pub bolt_unprivileged_vlock_fallback: bool,
    pub texthot_bytes: usize,
    pub texthot_rva: u32,
    pub virtual_locked: bool,
    pub locked_bytes: usize,
    pub fallback_reason: Option<String>,
    source_va: usize,
    backing_base: usize,
    backing_len: usize,
    in_place_external: bool,
    leaked: bool,
}

impl TextHotMapping {
    /// Returns the mapped `.texthot` virtual address (`base + rva`), or `0` if absent.
    #[inline]
    pub fn source_va(&self) -> usize {
        self.source_va
    }

    /// Returns the `2 MiB` large-page backing base (`== source_va` when mapped in
    /// place by `larp-loader` via `MEM_LARGE_PAGES` or `MapViewOfFile3` placeholder
    /// remapping, `None` on unprivileged `LoadLibraryExW` fallback).
    #[inline]
    pub fn backing_ptr(&self) -> Option<*const u8> {
        (self.backing_base != 0).then_some(self.backing_base as *const u8)
    }

    /// Returns the `2 MiB`-rounded size in bytes of the in-place large-page backing region.
    #[inline]
    pub fn backing_len(&self) -> usize {
        self.backing_len
    }

    /// Formats the canonical Stage 0 telemetry string.
    pub fn stage0_status(&self) -> String {
        format!(
            "texthot_large_pages={} texthot_bytes={} texthot_rva={:#x} virtual_locked={} locked_bytes={} backing_base={:#x} source_va={:#x} bolt_large_pages_active={} bolt_placeholder_mapped_bytes={} bolt_unprivileged_vlock_fallback={} fallback_reason={}",
            self.texthot_large_pages,
            self.texthot_bytes,
            self.texthot_rva,
            self.virtual_locked,
            self.locked_bytes,
            self.backing_base,
            self.source_va,
            self.bolt_large_pages_active,
            self.bolt_placeholder_mapped_bytes,
            self.bolt_unprivileged_vlock_fallback,
            self.fallback_reason.as_deref().unwrap_or("none"),
        )
    }

    /// Consumes `self` without releasing the large-page backing or `VirtualLock`.
    pub fn leak(mut self) {
        self.leaked = true;
    }

    fn empty(reason: &str) -> Self {
        Self {
            texthot_large_pages: false,
            bolt_large_pages_active: false,
            bolt_placeholder_mapped_bytes: 0,
            bolt_unprivileged_vlock_fallback: false,
            texthot_bytes: 0,
            texthot_rva: 0,
            virtual_locked: false,
            locked_bytes: 0,
            fallback_reason: Some(reason.to_owned()),
            source_va: 0,
            backing_base: 0,
            backing_len: 0,
            in_place_external: false,
            leaked: false,
        }
    }
}

impl Drop for TextHotMapping {
    fn drop(&mut self) {
        if self.leaked || self.in_place_external {
            return;
        }
        #[cfg(windows)]
        {
            if self.virtual_locked && self.source_va != 0 && self.locked_bytes > 0 {
                // SAFETY: matches a successful `VirtualLock` on the mapped `.texthot` range.
                unsafe {
                    let _ = win32::VirtualUnlock(
                        self.source_va as *const core::ffi::c_void,
                        self.locked_bytes,
                    );
                }
            }
        }
    }
}

/// Detects a `.texthot` section in raw PE32+ file bytes.
pub fn detect_texthot_in_pe_bytes(pe: &[u8]) -> Option<TextHotSection> {
    let info = ImageInfo::parse(pe).ok()?;
    let sec = info.sections.iter().find(|s| s.name == ".texthot")?;
    if sec.virtual_size == 0 {
        return None;
    }
    let two_mib_aligned = (sec.rva as usize & (LARGE_PAGE_BYTES - 1)) == 0;
    Some(TextHotSection {
        base: 0,
        rva: sec.rva,
        virtual_size: sec.virtual_size as usize,
        characteristics: sec.characteristics,
        two_mib_aligned,
    })
}

/// Detects a `.texthot` section from an in-memory mapped PE32+ image header.
///
/// # Safety
/// `image_base` must be `0` or point to a readable mapped PE32+ image header of at least
/// `SizeOfHeaders` bytes.
pub unsafe fn detect_texthot_in_mapped_image(image_base: usize) -> Option<TextHotSection> {
    if image_base == 0 {
        return None;
    }
    let base_ptr = image_base as *const u8;
    // SAFETY: caller guarantees `image_base` points to readable PE header memory.
    unsafe {
        if (base_ptr as *const u16).read_unaligned() != 0x5A4D {
            return None;
        }
        let e_lfanew = (base_ptr.add(0x3C) as *const u32).read_unaligned() as usize;
        if !(0x40..=0x1000).contains(&e_lfanew) {
            return None;
        }
        let nt = base_ptr.add(e_lfanew);
        if (nt as *const u32).read_unaligned() != 0x0000_4550 {
            return None;
        }
        let num_sections = (nt.add(6) as *const u16).read_unaligned() as usize;
        let opt_size = (nt.add(20) as *const u16).read_unaligned() as usize;
        if num_sections == 0 || num_sections > 96 || opt_size < 0x70 {
            return None;
        }
        let opt = nt.add(24);
        let magic = (opt as *const u16).read_unaligned();
        if magic != 0x020B {
            return None;
        }
        let size_of_image = (opt.add(56) as *const u32).read_unaligned() as usize;
        let size_of_headers = (opt.add(60) as *const u32).read_unaligned() as usize;
        let sec_table_off = e_lfanew.checked_add(24)?.checked_add(opt_size)?;
        let sec_table_end = sec_table_off.checked_add(num_sections.checked_mul(40)?)?;
        if size_of_headers != 0 && sec_table_end > size_of_headers {
            return None;
        }
        for i in 0..num_sections {
            let sec = base_ptr.add(sec_table_off + i * 40);
            let name = core::slice::from_raw_parts(sec, 8);
            if name != TEXTHOT_SECTION_NAME {
                continue;
            }
            let vsize = (sec.add(8) as *const u32).read_unaligned() as usize;
            let rva = (sec.add(12) as *const u32).read_unaligned();
            let characteristics = (sec.add(36) as *const u32).read_unaligned();
            if vsize == 0 {
                return None;
            }
            let end_rva = (rva as usize).checked_add(vsize)?;
            if size_of_image != 0 && end_rva > size_of_image {
                return None;
            }
            let rva_aligned = (rva as usize & (LARGE_PAGE_BYTES - 1)) == 0;
            let va_aligned = (image_base.wrapping_add(rva as usize) & (LARGE_PAGE_BYTES - 1)) == 0;
            return Some(TextHotSection {
                base: image_base,
                rva,
                virtual_size: vsize,
                characteristics,
                two_mib_aligned: rva_aligned && va_aligned,
            });
        }
    }
    None
}

/// Core policy engine: reports `texthot_large_pages = true`,
/// `bolt_large_pages_active = true`, and `backing_base == source_va` ONLY when the
/// `.texthot` span is already mapped on `2 MiB` large pages in place at `source_va`
/// (via `larp-loader`'s `MEM_LARGE_PAGES` or `VirtualAlloc2(MEM_RESERVE_PLACEHOLDER)`
/// + `CreateFileMappingW(SEC_LARGE_PAGES)` + `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)`).
/// Never allocates or copies into a disjoint unused `MEM_LARGE_PAGES` buffer;
/// otherwise prefetches and locks `source_va` in place.
pub fn map_or_lock_texthot_with_ops(
    section: Option<TextHotSection>,
    ops: &mut dyn LargePageOps,
) -> TextHotMapping {
    map_or_lock_texthot_with_ops_and_bytes(section, ops, 0)
}

/// Same as [`map_or_lock_texthot_with_ops`], accepting the exact byte count mapped
/// via `larp-loader`'s placeholder `SEC_LARGE_PAGES` view (or `0` to report the
/// section's `2 MiB`-rounded span).
pub fn map_or_lock_texthot_with_ops_and_bytes(
    section: Option<TextHotSection>,
    ops: &mut dyn LargePageOps,
    loader_placeholder_bytes: usize,
) -> TextHotMapping {
    let Some(sec) = section else {
        return TextHotMapping::empty("no_texthot_section");
    };
    let source_va = sec.va();
    if sec.virtual_size == 0 || !sec.is_rx() {
        let mut m = TextHotMapping::empty("invalid_texthot_section");
        m.texthot_bytes = sec.virtual_size;
        m.texthot_rva = sec.rva;
        return m;
    }

    if ops.is_already_large_page(sec) && sec.two_mib_aligned && sec.base != 0 {
        let aligned_len = sec.aligned_backing_bytes().unwrap_or(0);
        let mapped_bytes = if loader_placeholder_bytes > 0 {
            loader_placeholder_bytes
        } else {
            aligned_len
        };
        return TextHotMapping {
            texthot_large_pages: true,
            bolt_large_pages_active: true,
            bolt_placeholder_mapped_bytes: mapped_bytes,
            bolt_unprivileged_vlock_fallback: false,
            texthot_bytes: sec.virtual_size,
            texthot_rva: sec.rva,
            virtual_locked: true,
            locked_bytes: sec.virtual_size,
            fallback_reason: None,
            source_va,
            backing_base: source_va,
            backing_len: aligned_len,
            in_place_external: true,
            leaked: false,
        };
    }

    let lock_len = sec.virtual_size.min(MAX_TEXTHOT_LOCK_BYTES);
    let rva_aligned = (sec.rva as usize & (LARGE_PAGE_BYTES - 1)) == 0;
    let mut unprivileged = false;
    let (base_reason, locked_suffix_reason) = if !rva_aligned {
        ("texthot_not_2mib_aligned", "texthot_not_2mib_aligned")
    } else {
        let priv_status = ops.query_privilege();
        if priv_status != PrivilegeStatus::Enabled {
            // Check privilege before VA alignment: unprivileged `LoadLibraryExW`
            // fallback maps DLLs at 64 KiB ASLR alignment (not 2 MiB) 31/32 times,
            // so a 2 MiB-aligned `.texthot` RVA without `SeLockMemoryPrivilege`
            // must still report `bolt_unprivileged_vlock_fallback = true`.
            unprivileged = matches!(
                priv_status,
                PrivilegeStatus::Absent | PrivilegeStatus::AssignedNotEnabled
            );
            let r = priv_status.fallback_reason();
            (r, r)
        } else if !sec.two_mib_aligned {
            ("texthot_not_2mib_aligned", "texthot_not_2mib_aligned")
        } else if ops.large_page_minimum() != LARGE_PAGE_BYTES {
            ("large_page_minimum_not_2mib", "large_page_minimum_not_2mib")
        } else {
            // `LoadLibraryExW` views cannot execute from a disjoint `MEM_LARGE_PAGES` copy;
            // keep `backing_base == 0` and lock `source_va` in place.
            ("loader_not_large_page", "loader_not_large_page_in_place_locked")
        }
    };

    let (virtual_locked, locked_bytes, fallback_reason) = if source_va != 0 && lock_len > 0 {
        let _ = ops.prefetch_virtual_memory(source_va, lock_len);
        match ops.virtual_lock(source_va, lock_len) {
            Ok(()) => (true, lock_len, Some(locked_suffix_reason.to_owned())),
            Err(err) => (
                false,
                0,
                Some(format!("{base_reason};virtual_lock_failed_{err}")),
            ),
        }
    } else {
        (false, 0, Some(base_reason.to_owned()))
    };

    TextHotMapping {
        texthot_large_pages: false,
        bolt_large_pages_active: false,
        bolt_placeholder_mapped_bytes: 0,
        bolt_unprivileged_vlock_fallback: unprivileged && virtual_locked,
        texthot_bytes: sec.virtual_size,
        texthot_rva: sec.rva,
        virtual_locked,
        locked_bytes,
        fallback_reason,
        source_va,
        backing_base: 0,
        backing_len: 0,
        in_place_external: false,
        leaked: false,
    }
}

/// Read-only check for `SeLockMemoryPrivilege` on the current process token.
pub fn query_lock_memory_privilege() -> PrivilegeStatus {
    #[cfg(windows)]
    {
        win32::query_lock_memory_privilege()
    }
    #[cfg(not(windows))]
    {
        PrivilegeStatus::Unsupported
    }
}

/// Detects `.texthot` in `image_base` and attempts `MEM_LARGE_PAGES` backing (or
/// `VirtualLock` fallback). Never modifies OS security policy.
pub fn map_or_lock_texthot(image_base: usize) -> TextHotMapping {
    map_or_lock_texthot_with_state(image_base, false)
}

/// Same as [`map_or_lock_texthot`], allowing callers using `larp-loader`'s `V3-2.4`
/// manual `2 MiB MEM_LARGE_PAGES` image map to report `already_large_pages = true`.
pub fn map_or_lock_texthot_with_state(
    image_base: usize,
    already_large_pages: bool,
) -> TextHotMapping {
    map_or_lock_texthot_with_loader(image_base, already_large_pages, 0)
}

/// Returns `true` iff `large_page_span` (`(span_start_va, span_len_bytes)`) covers
/// the entire mapped `.texthot` range `[sec.va() .. sec.va() + sec.virtual_size)`.
#[inline]
pub fn span_covers_texthot(
    section: TextHotSection,
    large_page_span: Option<(usize, usize)>,
) -> bool {
    let Some((lp_start, lp_len)) = large_page_span else {
        return false;
    };
    if section.base == 0 || section.virtual_size == 0 || lp_start == 0 || lp_len == 0 {
        return false;
    }
    let Some(lp_end) = lp_start.checked_add(lp_len) else {
        return false;
    };
    let va = section.va();
    let Some(va_end) = va.checked_add(section.virtual_size) else {
        return false;
    };
    va >= lp_start && va_end <= lp_end
}

/// Same as [`map_or_lock_texthot_with_loader`], but verifies that the loader's
/// active `2 MiB` large-page span (`Some((lp_start_va, lp_len))`) actually covers
/// `.texthot`'s exact virtual address range before reporting `backing_base == source_va`.
pub fn map_or_lock_texthot_with_span(
    image_base: usize,
    large_page_span: Option<(usize, usize)>,
    loader_placeholder_bytes: usize,
) -> TextHotMapping {
    // SAFETY: callers supply a loaded PE image base (or `0` to report missing).
    let section = unsafe { detect_texthot_in_mapped_image(image_base) };
    let already_large_pages = section.is_some_and(|sec| span_covers_texthot(sec, large_page_span));
    let mapped_bytes = if already_large_pages {
        loader_placeholder_bytes
    } else {
        0
    };
    #[cfg(windows)]
    {
        let mut ops = win32::Win32LargePageOps {
            already_large_pages,
        };
        map_or_lock_texthot_with_ops_and_bytes(section, &mut ops, mapped_bytes)
    }
    #[cfg(not(windows))]
    {
        struct UnsupportedOps {
            already_large_pages: bool,
        }
        impl LargePageOps for UnsupportedOps {
            fn is_already_large_page(&self, _section: TextHotSection) -> bool {
                self.already_large_pages
            }
            fn query_privilege(&self) -> PrivilegeStatus {
                PrivilegeStatus::Unsupported
            }
            fn large_page_minimum(&self) -> usize {
                0
            }
            fn prefetch_virtual_memory(&mut self, _: usize, _: usize) -> bool {
                false
            }
            fn virtual_lock(&mut self, _: usize, _: usize) -> Result<(), u32> {
                Err(0)
            }
            fn virtual_unlock(&mut self, _: usize, _: usize) {}
        }
        let mut ops = UnsupportedOps {
            already_large_pages,
        };
        map_or_lock_texthot_with_ops_and_bytes(section, &mut ops, mapped_bytes)
    }
}

/// Same as [`map_or_lock_texthot_with_state`], additionally recording the exact
/// `loader_placeholder_bytes` mapped via `VirtualAlloc2(MEM_RESERVE_PLACEHOLDER)`
/// + `CreateFileMappingW(SEC_LARGE_PAGES)` + `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)`.
pub fn map_or_lock_texthot_with_loader(
    image_base: usize,
    already_large_pages: bool,
    loader_placeholder_bytes: usize,
) -> TextHotMapping {
    // SAFETY: callers supply a loaded PE image base (or `0` to report missing).
    let section = unsafe { detect_texthot_in_mapped_image(image_base) };
    #[cfg(windows)]
    {
        let mut ops = win32::Win32LargePageOps {
            already_large_pages,
        };
        map_or_lock_texthot_with_ops_and_bytes(section, &mut ops, loader_placeholder_bytes)
    }
    #[cfg(not(windows))]
    {
        struct UnsupportedOps {
            already_large_pages: bool,
        }
        impl LargePageOps for UnsupportedOps {
            fn is_already_large_page(&self, _section: TextHotSection) -> bool {
                self.already_large_pages
            }
            fn query_privilege(&self) -> PrivilegeStatus {
                PrivilegeStatus::Unsupported
            }
            fn large_page_minimum(&self) -> usize {
                0
            }
            fn prefetch_virtual_memory(&mut self, _: usize, _: usize) -> bool {
                false
            }
            fn virtual_lock(&mut self, _: usize, _: usize) -> Result<(), u32> {
                Err(0)
            }
            fn virtual_unlock(&mut self, _: usize, _: usize) {}
        }
        let mut ops = UnsupportedOps {
            already_large_pages,
        };
        map_or_lock_texthot_with_ops_and_bytes(section, &mut ops, loader_placeholder_bytes)
    }
}

#[cfg(windows)]
mod win32 {
    use core::ffi::c_void;

    use super::{LargePageOps, PrivilegeStatus, TextHotSection};

    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_PRIVILEGES_CLASS: u32 = 3;
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    const ERROR_WORKING_SET_QUOTA: u32 = 1453;

    #[repr(C)]
    struct MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LuidAndAttributes {
        luid: Luid,
        attributes: u32,
    }

    const _: () = assert!(core::mem::size_of::<Luid>() == 8);
    const _: () = assert!(core::mem::size_of::<LuidAndAttributes>() == 12);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetLargePageMinimum() -> usize;
        fn GetLastError() -> u32;
        fn PrefetchVirtualMemory(
            h_process: *mut c_void,
            number_of_entries: usize,
            virtual_addresses: *const MemoryRangeEntry,
            flags: u32,
        ) -> i32;
        fn GetProcessWorkingSetSize(
            h_process: *mut c_void,
            lp_minimum_working_set_size: *mut usize,
            lp_maximum_working_set_size: *mut usize,
        ) -> i32;
        fn SetProcessWorkingSetSize(
            h_process: *mut c_void,
            dw_minimum_working_set_size: usize,
            dw_maximum_working_set_size: usize,
        ) -> i32;
        fn VirtualLock(lp_address: *const c_void, dw_size: usize) -> i32;
        pub(super) fn VirtualUnlock(lp_address: *const c_void, dw_size: usize) -> i32;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(
            process_handle: *mut c_void,
            desired_access: u32,
            token_handle: *mut *mut c_void,
        ) -> i32;
        fn LookupPrivilegeValueW(
            lp_system_name: *const u16,
            lp_name: *const u16,
            lp_luid: *mut Luid,
        ) -> i32;
        fn GetTokenInformation(
            token_handle: *mut c_void,
            token_information_class: u32,
            token_information: *mut c_void,
            token_information_length: u32,
            return_length: *mut u32,
        ) -> i32;
    }

    /// Read-only query of `SeLockMemoryPrivilege` via `TOKEN_QUERY` + `GetTokenInformation`.
    /// Never calls `AdjustTokenPrivileges` and never alters OS security policy.
    pub(super) fn query_lock_memory_privilege() -> PrivilegeStatus {
        let mut token: *mut c_void = core::ptr::null_mut();
        // SAFETY: pseudo-handle + plain out pointer; read-only `TOKEN_QUERY` access.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
            return PrivilegeStatus::QueryFailed(unsafe { GetLastError() });
        }

        let name: [u16; 22] = [
            b'S' as u16, b'e' as u16, b'L' as u16, b'o' as u16, b'c' as u16, b'k' as u16,
            b'M' as u16, b'e' as u16, b'm' as u16, b'o' as u16, b'r' as u16, b'y' as u16,
            b'P' as u16, b'r' as u16, b'i' as u16, b'v' as u16, b'i' as u16, b'l' as u16,
            b'e' as u16, b'g' as u16, b'e' as u16, 0,
        ];
        let mut target = Luid {
            low_part: 0,
            high_part: 0,
        };
        // SAFETY: NUL-terminated UTF-16 privilege name and valid out pointer.
        if unsafe { LookupPrivilegeValueW(core::ptr::null(), name.as_ptr(), &mut target) } == 0 {
            let err = unsafe { GetLastError() };
            unsafe {
                let _ = CloseHandle(token);
            }
            return PrivilegeStatus::QueryFailed(err);
        }

        let mut needed: u32 = 0;
        // SAFETY: sizing query with null buffer and zero length.
        let _ = unsafe {
            GetTokenInformation(token, TOKEN_PRIVILEGES_CLASS, core::ptr::null_mut(), 0, &mut needed)
        };
        let size_err = unsafe { GetLastError() };
        if needed < 4 || (size_err != ERROR_INSUFFICIENT_BUFFER && size_err != 0) {
            unsafe {
                let _ = CloseHandle(token);
            }
            return PrivilegeStatus::QueryFailed(size_err);
        }

        let mut buf = vec![0u8; needed as usize];
        // SAFETY: `buf` holds at least `needed` writable bytes.
        let ok = unsafe {
            GetTokenInformation(
                token,
                TOKEN_PRIVILEGES_CLASS,
                buf.as_mut_ptr().cast(),
                needed,
                &mut needed,
            )
        };
        let err = unsafe { GetLastError() };
        unsafe {
            let _ = CloseHandle(token);
        }
        if ok == 0 {
            return PrivilegeStatus::QueryFailed(err);
        }

        let count = u32::from_ne_bytes(buf[0..4].try_into().unwrap_or([0; 4])) as usize;
        let max_count = (buf.len().saturating_sub(4)) / core::mem::size_of::<LuidAndAttributes>();
        for i in 0..count.min(max_count) {
            let off = 4 + i * core::mem::size_of::<LuidAndAttributes>();
            // SAFETY: `off + 12 <= buf.len()` guaranteed by `max_count`.
            let entry = unsafe { (buf.as_ptr().add(off) as *const LuidAndAttributes).read_unaligned() };
            if entry.luid == target {
                return if (entry.attributes & SE_PRIVILEGE_ENABLED) != 0 {
                    PrivilegeStatus::Enabled
                } else {
                    PrivilegeStatus::AssignedNotEnabled
                };
            }
        }
        PrivilegeStatus::Absent
    }

    pub(super) struct Win32LargePageOps {
        pub(super) already_large_pages: bool,
    }

    impl LargePageOps for Win32LargePageOps {
        fn is_already_large_page(&self, _section: TextHotSection) -> bool {
            self.already_large_pages
        }

        fn query_privilege(&self) -> PrivilegeStatus {
            query_lock_memory_privilege()
        }

        fn large_page_minimum(&self) -> usize {
            // SAFETY: side-effect-free system query.
            unsafe { GetLargePageMinimum() }
        }

        fn prefetch_virtual_memory(&mut self, va: usize, len: usize) -> bool {
            if va == 0 || len == 0 {
                return false;
            }
            let entry = MemoryRangeEntry {
                virtual_address: va as *mut c_void,
                number_of_bytes: len,
            };
            // SAFETY: OS prefetch hint on caller's readable mapped `.texthot` range.
            unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0) != 0 }
        }

        fn virtual_lock(&mut self, va: usize, len: usize) -> Result<(), u32> {
            // SAFETY: locking mapped `.texthot` range in current process.
            if unsafe { VirtualLock(va as *const c_void, len) } != 0 {
                return Ok(());
            }
            let err = unsafe { GetLastError() };
            if err == ERROR_WORKING_SET_QUOTA {
                // Raise only this process's soft working-set minimum so a 3..16 MiB
                // `.texthot` unprivileged `VirtualLock` succeeds without touching OS
                // security policy.
                let proc = unsafe { GetCurrentProcess() };
                let (mut min_ws, mut max_ws) = (0usize, 0usize);
                if unsafe { GetProcessWorkingSetSize(proc, &mut min_ws, &mut max_ws) } != 0 {
                    let need_min = min_ws.saturating_add(len).saturating_add(4 << 20);
                    let need_max = max_ws.max(need_min.saturating_add(32 << 20));
                    if unsafe { SetProcessWorkingSetSize(proc, need_min, need_max) } != 0
                        && unsafe { VirtualLock(va as *const c_void, len) } != 0
                    {
                        return Ok(());
                    }
                    return Err(unsafe { GetLastError() });
                }
            }
            Err(err)
        }

        fn virtual_unlock(&mut self, va: usize, len: usize) {
            // SAFETY: matches a successful `VirtualLock` call.
            unsafe {
                let _ = VirtualUnlock(va as *const c_void, len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockOps {
        already_large: bool,
        privilege: Option<PrivilegeStatus>,
        min_large_page: usize,
        lock_result: Option<Result<(), u32>>,
        prefetch_calls: usize,
        lock_calls: usize,
    }

    impl LargePageOps for MockOps {
        fn is_already_large_page(&self, _section: TextHotSection) -> bool {
            self.already_large
        }
        fn query_privilege(&self) -> PrivilegeStatus {
            self.privilege.unwrap_or(PrivilegeStatus::Absent)
        }
        fn large_page_minimum(&self) -> usize {
            self.min_large_page
        }
        fn prefetch_virtual_memory(&mut self, va: usize, len: usize) -> bool {
            assert_ne!(va, 0);
            assert!(len > 0);
            self.prefetch_calls += 1;
            true
        }
        fn virtual_lock(&mut self, _va: usize, _len: usize) -> Result<(), u32> {
            self.lock_calls += 1;
            self.lock_result.unwrap_or(Ok(()))
        }
        fn virtual_unlock(&mut self, _va: usize, _len: usize) {}
    }

    fn make_section(base: usize, rva: u32, vsize: usize, chars: u32) -> TextHotSection {
        let aligned = (rva as usize & (LARGE_PAGE_BYTES - 1)) == 0
            && (base == 0 || (base.wrapping_add(rva as usize) & (LARGE_PAGE_BYTES - 1)) == 0);
        TextHotSection {
            base,
            rva,
            virtual_size: vsize,
            characteristics: chars,
            two_mib_aligned: aligned,
        }
    }

    #[test]
    fn missing_or_unaligned_texthot_falls_back_gracefully() {
        let mut ops = MockOps {
            privilege: Some(PrivilegeStatus::Enabled),
            min_large_page: LARGE_PAGE_BYTES,
            ..Default::default()
        };

        let missing = map_or_lock_texthot_with_ops(None, &mut ops);
        assert!(!missing.texthot_large_pages);
        assert_eq!(missing.backing_ptr(), None);
        assert_eq!(missing.backing_len(), 0);
        assert_eq!(missing.locked_bytes, 0);
        assert_eq!(missing.fallback_reason.as_deref(), Some("no_texthot_section"));
        assert!(missing.stage0_status().contains("texthot_large_pages=false"));
        assert!(missing.stage0_status().contains("texthot_bytes=0"));
        assert!(missing.stage0_status().contains("locked_bytes=0"));
        assert!(missing.stage0_status().contains("backing_base=0x0"));
        assert!(missing.stage0_status().contains("source_va=0x0"));
        assert!(missing.stage0_status().contains("fallback_reason=no_texthot_section"));
        assert_eq!(ops.prefetch_calls, 0);
        assert_eq!(ops.lock_calls, 0);

        let unaligned = make_section(0x1_4000_0000, 0x0021_0000, 2 << 20, 0x6000_0020);
        let mapped = map_or_lock_texthot_with_ops(Some(unaligned), &mut ops);
        assert!(!mapped.texthot_large_pages);
        assert!(mapped.virtual_locked);
        assert_eq!(mapped.locked_bytes, 2 << 20);
        assert_eq!(mapped.backing_ptr(), None);
        assert_eq!(mapped.fallback_reason.as_deref(), Some("texthot_not_2mib_aligned"));
        assert_eq!(ops.prefetch_calls, 1);
        assert_eq!(ops.lock_calls, 1);
        assert!(mapped.virtual_locked || mapped.backing_ptr().is_some());
        mapped.leak();
    }

    #[test]
    fn privilege_absent_or_unenabled_locks_in_place_without_disjoint_alloc() {
        let sec = make_section(0x1_4000_0000, 0x0020_0000, 3 << 20, 0x6000_0020);
        for (status, expected) in [
            (PrivilegeStatus::Absent, "se_lock_memory_privilege_absent"),
            (
                PrivilegeStatus::AssignedNotEnabled,
                "se_lock_memory_privilege_not_enabled",
            ),
        ] {
            let mut ops = MockOps {
                privilege: Some(status),
                min_large_page: LARGE_PAGE_BYTES,
                ..Default::default()
            };
            let m = map_or_lock_texthot_with_ops(Some(sec), &mut ops);
            assert!(!m.texthot_large_pages);
            assert!(!m.bolt_large_pages_active);
            assert_eq!(m.bolt_placeholder_mapped_bytes, 0);
            assert!(m.bolt_unprivileged_vlock_fallback);
            assert!(m.virtual_locked);
            assert_eq!(m.locked_bytes, 3 << 20);
            assert_eq!(m.backing_ptr(), None);
            assert_eq!(m.backing_len(), 0);
            assert_eq!(m.fallback_reason.as_deref(), Some(expected));
            assert_eq!(ops.prefetch_calls, 1);
            assert_eq!(ops.lock_calls, 1);
            assert_eq!(m.source_va(), sec.va());
            assert!(m.stage0_status().contains("backing_base=0x0"));
            assert!(m.stage0_status().contains(&format!("source_va={:#x}", sec.va())));
            assert!(m.stage0_status().contains("bolt_large_pages_active=false"));
            assert!(m.stage0_status().contains("bolt_placeholder_mapped_bytes=0"));
            assert!(m.stage0_status().contains("bolt_unprivileged_vlock_fallback=true"));
            assert!(m.stage0_status().contains(&format!("locked_bytes={}", 3 << 20)));
            assert!(m.stage0_status().contains(&format!("fallback_reason={expected}")));
            m.leak();
        }
    }

    #[test]
    fn enabled_privilege_without_large_page_loader_locks_in_place_with_zero_disjoint_alloc() {
        let sec = make_section(0x1_4000_0000, 0x0020_0000, (2 << 20) + 512, 0x6000_0020);

        // Loader did not map 2 MiB large pages (`!is_already_large_page`):
        // must NOT allocate a disjoint unmapped MEM_LARGE_PAGES copy; must prefetch + VirtualLock in place.
        let mut ops = MockOps {
            already_large: false,
            privilege: Some(PrivilegeStatus::Enabled),
            min_large_page: LARGE_PAGE_BYTES,
            ..Default::default()
        };
        let m = map_or_lock_texthot_with_ops(Some(sec), &mut ops);
        assert!(!m.texthot_large_pages);
        assert!(m.virtual_locked);
        assert_eq!(m.locked_bytes, (2 << 20) + 512);
        assert_eq!(m.backing_ptr(), None, "must never allocate a disjoint MEM_LARGE_PAGES buffer");
        assert_eq!(m.backing_len(), 0);
        assert_eq!(
            m.fallback_reason.as_deref(),
            Some("loader_not_large_page_in_place_locked")
        );
        assert_eq!(ops.prefetch_calls, 1);
        assert_eq!(ops.lock_calls, 1);
        let status = m.stage0_status();
        assert!(status.contains("texthot_large_pages=false"));
        assert!(status.contains("virtual_locked=true"));
        assert!(status.contains(&format!("locked_bytes={}", (2 << 20) + 512)));
        assert!(status.contains("backing_base=0x0"));
        assert!(status.contains("fallback_reason=loader_not_large_page_in_place_locked"));
        // Mirrors `apps/larp/src/run.rs` retention gate.
        assert!(m.virtual_locked || m.backing_ptr().is_some());
        m.leak();

        // Already large-page backed path (`larp-loader` V3-2.4 / NS3-4.1 placeholder remap):
        // `backing_base == source_va` at the exact target RVA, `2 MiB`-rounded backing length.
        let mut already_ops = MockOps {
            already_large: true,
            ..Default::default()
        };
        let already = map_or_lock_texthot_with_ops_and_bytes(Some(sec), &mut already_ops, 4 << 20);
        assert!(already.texthot_large_pages);
        assert!(already.bolt_large_pages_active);
        assert_eq!(already.bolt_placeholder_mapped_bytes, 4 << 20);
        assert!(!already.bolt_unprivileged_vlock_fallback);
        assert!(already.virtual_locked);
        assert_eq!(already.locked_bytes, (2 << 20) + 512);
        assert_eq!(already.source_va(), sec.va());
        assert_eq!(already.backing_ptr(), Some(sec.va() as *const u8));
        assert_eq!(already.backing_len(), 4 << 20);
        assert_eq!(already.fallback_reason, None);
        assert_eq!(already_ops.prefetch_calls, 0);
        assert_eq!(already_ops.lock_calls, 0);
        assert!(already.stage0_status().contains("texthot_large_pages=true"));
        assert!(already.stage0_status().contains("bolt_large_pages_active=true"));
        assert!(already.stage0_status().contains(&format!("bolt_placeholder_mapped_bytes={}", 4 << 20)));
        assert!(already.stage0_status().contains("bolt_unprivileged_vlock_fallback=false"));
        assert!(already.stage0_status().contains(&format!("backing_base={:#x}", sec.va())));
        assert!(already.stage0_status().contains(&format!("source_va={:#x}", sec.va())));
        assert!(already.stage0_status().contains("fallback_reason=none"));
        // Drop without calling `leak()` must NOT call VirtualUnlock on external loader mapping.
        drop(already);

        // Large-page minimum mismatch still prefetches and locks in place.
        let mut min_ops = MockOps {
            privilege: Some(PrivilegeStatus::Enabled),
            min_large_page: 4 << 20,
            ..Default::default()
        };
        let min_m = map_or_lock_texthot_with_ops(Some(sec), &mut min_ops);
        assert!(!min_m.texthot_large_pages);
        assert!(!min_m.bolt_large_pages_active);
        assert!(!min_m.bolt_unprivileged_vlock_fallback);
        assert!(min_m.virtual_locked);
        assert_eq!(min_m.backing_ptr(), None);
        assert_eq!(min_m.fallback_reason.as_deref(), Some("large_page_minimum_not_2mib"));
        assert_eq!(min_ops.prefetch_calls, 1);
        assert_eq!(min_ops.lock_calls, 1);
        min_m.leak();

        // VirtualLock failure (e.g., error 1453) reports honestly with zero disjoint allocation.
        let mut fail_ops = MockOps {
            privilege: Some(PrivilegeStatus::Enabled),
            min_large_page: LARGE_PAGE_BYTES,
            lock_result: Some(Err(1453)),
            ..Default::default()
        };
        let fail_m = map_or_lock_texthot_with_ops(Some(sec), &mut fail_ops);
        assert!(!fail_m.texthot_large_pages);
        assert!(!fail_m.bolt_large_pages_active);
        assert!(!fail_m.bolt_unprivileged_vlock_fallback);
        assert!(!fail_m.virtual_locked);
        assert_eq!(fail_m.locked_bytes, 0);
        assert_eq!(fail_m.backing_ptr(), None);
        assert_eq!(fail_ops.prefetch_calls, 1);
        assert_eq!(fail_ops.lock_calls, 1);
        assert_eq!(
            fail_m.fallback_reason.as_deref(),
            Some("loader_not_large_page;virtual_lock_failed_1453")
        );

        // Unprivileged VirtualLock failure keeps `bolt_unprivileged_vlock_fallback=false`.
        let mut unpriv_fail_ops = MockOps {
            privilege: Some(PrivilegeStatus::Absent),
            min_large_page: LARGE_PAGE_BYTES,
            lock_result: Some(Err(1453)),
            ..Default::default()
        };
        let unpriv_fail = map_or_lock_texthot_with_ops(Some(sec), &mut unpriv_fail_ops);
        assert!(!unpriv_fail.virtual_locked);
        assert!(!unpriv_fail.bolt_unprivileged_vlock_fallback);
        assert_eq!(unpriv_fail.backing_ptr(), None);
    }

    #[test]
    fn detect_mapped_image_rejects_null_and_malformed_headers() {
        // SAFETY: `0` is handled explicitly before dereferencing.
        assert_eq!(unsafe { detect_texthot_in_mapped_image(0) }, None);

        let junk = [0u8; 256];
        // SAFETY: readable 256-byte buffer; magic != MZ returns immediately.
        assert_eq!(unsafe { detect_texthot_in_mapped_image(junk.as_ptr() as usize) }, None);

        // Read-only live query must succeed cleanly without touching OS policy.
        let _status = query_lock_memory_privilege();
        let m = map_or_lock_texthot_with_state(0, false);
        assert!(!m.texthot_large_pages);
        assert_eq!(m.backing_ptr(), None);
        assert_eq!(m.fallback_reason.as_deref(), Some("no_texthot_section"));

        #[cfg(windows)]
        {
            let page = vec![0u8; 4096];
            let mut ops = win32::Win32LargePageOps {
                already_large_pages: false,
            };
            let _ = ops.prefetch_virtual_memory(page.as_ptr() as usize, page.len());
            assert!(!ops.prefetch_virtual_memory(0, 4096));
            assert!(!ops.prefetch_virtual_memory(page.as_ptr() as usize, 0));
        }
    }

    #[test]
    fn span_covers_texthot_requires_exact_range_containment() {
        let sec = make_section(0x1_4000_0000, 0x0B20_0000, 3 << 20, 0x6000_0020);
        // Exact 4 MiB placeholder span covering `.texthot` (3 MiB).
        assert!(span_covers_texthot(sec, Some((0x1_4B20_0000, 4 << 20))));
        // Full-image large-page span covering entire PE.
        assert!(span_covers_texthot(sec, Some((0x1_4000_0000, 0x0B80_0000))));
        // Interior `.text` large-page span does NOT cover `.texthot` at 0x0B20_0000.
        assert!(!span_covers_texthot(sec, Some((0x1_4020_0000, 0x05C0_0000))));
        // Truncated span (2 MiB < 3 MiB `.texthot`) must NOT claim full coverage.
        assert!(!span_covers_texthot(sec, Some((0x1_4B20_0000, 2 << 20))));
        assert!(!span_covers_texthot(sec, None));
        // Raw file metadata (`base == 0`) is never a mapped large-page span.
        let file_sec = make_section(0, 0x0B20_0000, 3 << 20, 0x6000_0020);
        assert!(!span_covers_texthot(file_sec, Some((0x0B20_0000, 4 << 20))));
    }

    #[test]
    fn unprivileged_64kib_aslr_loadlibrary_reports_privilege_fallback_honestly() {
        // `LoadLibraryExW` maps DLLs on 64 KiB boundaries (not 2 MiB) 31/32 times.
        // `.texthot`'s RVA (`0x0B20_0000`) IS 2 MiB-aligned, so an unprivileged launch
        // must still report `bolt_unprivileged_vlock_fallback = true` and the real
        // privilege reason instead of `texthot_not_2mib_aligned`.
        let aslr_64k_base = 0x7FF6_A121_0000usize;
        let sec = make_section(aslr_64k_base, 0x0B20_0000, 3 << 20, 0x6000_0020);
        assert!(!sec.two_mib_aligned);
        let mut ops = MockOps {
            privilege: Some(PrivilegeStatus::Absent),
            min_large_page: LARGE_PAGE_BYTES,
            ..Default::default()
        };
        let m = map_or_lock_texthot_with_ops(Some(sec), &mut ops);
        assert!(!m.texthot_large_pages);
        assert!(!m.bolt_large_pages_active);
        assert!(m.bolt_unprivileged_vlock_fallback);
        assert!(m.virtual_locked);
        assert_eq!(m.locked_bytes, 3 << 20);
        assert_eq!(m.backing_ptr(), None);
        assert_eq!(
            m.fallback_reason.as_deref(),
            Some("se_lock_memory_privilege_absent")
        );
        m.leak();
    }
}
