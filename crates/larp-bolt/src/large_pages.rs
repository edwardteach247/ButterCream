//! Runtime `2 MiB` `.texthot` `MEM_LARGE_PAGES` detection & backing helper (`FN2-CPU.2`).
//!
//! Detects a `2 MiB`-aligned `.texthot` section emitted by `larp-bolt` inside a PE32+
//! image, checks (read-only via `TOKEN_QUERY`) whether the current process already holds
//! enabled `SeLockMemoryPrivilege`, attempts a `MEM_LARGE_PAGES` executable backing copy
//! ONLY when already privileged, and gracefully falls back to `VirtualLock` on the
//! existing `.texthot` range. **Never** mutates OS security policy or token privileges.
//!
//! Thin call-site note for `apps/larp/src/run.rs` (`prefetch_and_lock_guest_text`):
//! Windows does not allow `VirtualAlloc(..., MEM_LARGE_PAGES)` to replace a slice of an
//! already-mapped `LoadLibraryExW` `MEM_IMAGE` view in place. Callers using
//! `larp-loader`'s manual `MEM_LARGE_PAGES` map should pass `already_large_pages = true`
//! to [`map_or_lock_texthot_with_state`]; callers on the `LoadLibraryExW` path can call
//! [`map_or_lock_texthot`] (or `detect_texthot_in_mapped_image` + `VirtualLock` fallback),
//! log `mapping.stage0_status()`, and call `mapping.leak()` only if retaining the
//! lock/backing for the lifetime of the guest image.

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

    /// Allocates a `2 MiB`-backed region of `aligned_len` bytes and copies `len` bytes from
    /// `src_va`, filling `[len..aligned_len]` with `0xCC`. Returns `Err(win32_error)` on failure.
    fn allocate_large_page_backing(
        &mut self,
        src_va: usize,
        len: usize,
        aligned_len: usize,
    ) -> Result<usize, u32>;

    /// Releases a region previously returned by [`Self::allocate_large_page_backing`].
    fn free_large_page_backing(&mut self, addr: usize);

    /// Fallback: locks `len` bytes starting at `va` via `VirtualLock`.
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
    pub texthot_bytes: usize,
    pub texthot_rva: u32,
    pub virtual_locked: bool,
    pub locked_bytes: usize,
    pub fallback_reason: Option<String>,
    source_va: usize,
    backing_base: usize,
    backing_len: usize,
    leaked: bool,
}

impl TextHotMapping {
    /// Returns the allocated `2 MiB` large-page backing pointer, if one was created.
    #[inline]
    pub fn backing_ptr(&self) -> Option<*const u8> {
        (self.backing_base != 0).then_some(self.backing_base as *const u8)
    }

    /// Returns the size in bytes of the allocated `2 MiB` large-page backing region.
    #[inline]
    pub fn backing_len(&self) -> usize {
        self.backing_len
    }

    /// Formats the canonical Stage 0 telemetry string.
    pub fn stage0_status(&self) -> String {
        format!(
            "texthot_large_pages={} texthot_bytes={} texthot_rva={:#x} virtual_locked={} fallback_reason={}",
            self.texthot_large_pages,
            self.texthot_bytes,
            self.texthot_rva,
            self.virtual_locked,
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
            texthot_bytes: 0,
            texthot_rva: 0,
            virtual_locked: false,
            locked_bytes: 0,
            fallback_reason: Some(reason.to_owned()),
            source_va: 0,
            backing_base: 0,
            backing_len: 0,
            leaked: false,
        }
    }
}

impl Drop for TextHotMapping {
    fn drop(&mut self) {
        if self.leaked {
            return;
        }
        #[cfg(windows)]
        {
            if self.backing_base != 0 {
                // SAFETY: `backing_base` was returned by `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, ...)`.
                unsafe {
                    let _ = win32::VirtualFree(
                        self.backing_base as *mut core::ffi::c_void,
                        0,
                        win32::MEM_RELEASE,
                    );
                }
            }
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

/// Core policy engine: tries `MEM_LARGE_PAGES` only when `.texthot` is `2 MiB`-aligned,
/// `SeLockMemoryPrivilege` is already enabled, and `GetLargePageMinimum() == 2 MiB`;
/// otherwise gracefully falls back to `VirtualLock`.
pub fn map_or_lock_texthot_with_ops(
    section: Option<TextHotSection>,
    ops: &mut dyn LargePageOps,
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

    if ops.is_already_large_page(sec) && sec.two_mib_aligned {
        return TextHotMapping {
            texthot_large_pages: true,
            texthot_bytes: sec.virtual_size,
            texthot_rva: sec.rva,
            virtual_locked: true,
            locked_bytes: sec.virtual_size,
            fallback_reason: None,
            source_va,
            backing_base: 0,
            backing_len: 0,
            leaked: false,
        };
    }

    let mut fallback_reason = if !sec.two_mib_aligned {
        Some("texthot_not_2mib_aligned".to_owned())
    } else {
        let priv_status = ops.query_privilege();
        if priv_status != PrivilegeStatus::Enabled {
            Some(priv_status.fallback_reason().to_owned())
        } else if ops.large_page_minimum() != LARGE_PAGE_BYTES {
            Some("large_page_minimum_not_2mib".to_owned())
        } else if let Some(aligned_len) = sec.aligned_backing_bytes() {
            match ops.allocate_large_page_backing(source_va, sec.virtual_size, aligned_len) {
                Ok(backing_base) => {
                    return TextHotMapping {
                        texthot_large_pages: true,
                        texthot_bytes: sec.virtual_size,
                        texthot_rva: sec.rva,
                        virtual_locked: false,
                        locked_bytes: 0,
                        fallback_reason: None,
                        source_va,
                        backing_base,
                        backing_len: aligned_len,
                        leaked: false,
                    };
                }
                Err(err) => Some(format!("virtual_alloc_large_pages_failed_{err}")),
            }
        } else {
            Some("texthot_size_overflow".to_owned())
        }
    };

    // Graceful fallback: lock the compact `.texthot` span via `VirtualLock`.
    let lock_len = sec.virtual_size.min(MAX_TEXTHOT_LOCK_BYTES);
    let (virtual_locked, locked_bytes) = if source_va != 0 && lock_len > 0 {
        match ops.virtual_lock(source_va, lock_len) {
            Ok(()) => (true, lock_len),
            Err(err) => {
                if let Some(reason) = fallback_reason.as_mut() {
                    reason.push_str(&format!(";virtual_lock_failed_{err}"));
                }
                (false, 0)
            }
        }
    } else {
        (false, 0)
    };

    TextHotMapping {
        texthot_large_pages: false,
        texthot_bytes: sec.virtual_size,
        texthot_rva: sec.rva,
        virtual_locked,
        locked_bytes,
        fallback_reason,
        source_va,
        backing_base: 0,
        backing_len: 0,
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
    // SAFETY: callers supply a loaded PE image base (or `0` to report missing).
    let section = unsafe { detect_texthot_in_mapped_image(image_base) };
    #[cfg(windows)]
    {
        let mut ops = win32::Win32LargePageOps {
            already_large_pages,
        };
        map_or_lock_texthot_with_ops(section, &mut ops)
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
            fn allocate_large_page_backing(&mut self, _: usize, _: usize, _: usize) -> Result<usize, u32> {
                Err(0)
            }
            fn free_large_page_backing(&mut self, _: usize) {}
            fn virtual_lock(&mut self, _: usize, _: usize) -> Result<(), u32> {
                Err(0)
            }
            fn virtual_unlock(&mut self, _: usize, _: usize) {}
        }
        let mut ops = UnsupportedOps {
            already_large_pages,
        };
        map_or_lock_texthot_with_ops(section, &mut ops)
    }
}

#[cfg(windows)]
mod win32 {
    use core::ffi::c_void;

    use super::{LARGE_PAGE_BYTES, LargePageOps, PrivilegeStatus, TextHotSection};

    pub(super) const MEM_COMMIT: u32 = 0x0000_1000;
    pub(super) const MEM_RESERVE: u32 = 0x0000_2000;
    pub(super) const MEM_RELEASE: u32 = 0x0000_8000;
    pub(super) const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_PRIVILEGES_CLASS: u32 = 3;
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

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
        fn VirtualAlloc(
            lp_address: *const c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        pub(super) fn VirtualFree(
            lp_address: *mut c_void,
            dw_size: usize,
            dw_free_type: u32,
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

        fn allocate_large_page_backing(
            &mut self,
            src_va: usize,
            len: usize,
            aligned_len: usize,
        ) -> Result<usize, u32> {
            if src_va == 0 || len == 0 || aligned_len < len || (aligned_len & (LARGE_PAGE_BYTES - 1)) != 0 {
                return Err(87); // ERROR_INVALID_PARAMETER
            }
            // Windows forbids `VirtualProtect` on `MEM_LARGE_PAGES` allocations, so executable
            // `.texthot` backing must request `PAGE_EXECUTE_READWRITE` directly at commit time.
            // SAFETY: fresh private large-page allocation; caller already verified enabled privilege.
            let ptr = unsafe {
                VirtualAlloc(
                    core::ptr::null(),
                    aligned_len,
                    MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                    PAGE_EXECUTE_READWRITE,
                )
            };
            if ptr.is_null() {
                return Err(unsafe { GetLastError() });
            }
            let dst = ptr as *mut u8;
            // SAFETY: `src_va..src_va+len` is the readable `.texthot` section and `dst..dst+aligned_len` is freshly committed.
            unsafe {
                core::ptr::copy_nonoverlapping(src_va as *const u8, dst, len);
                if aligned_len > len {
                    core::ptr::write_bytes(dst.add(len), 0xCC, aligned_len - len);
                }
            }
            Ok(ptr as usize)
        }

        fn free_large_page_backing(&mut self, addr: usize) {
            if addr != 0 {
                // SAFETY: matches allocation from `VirtualAlloc`.
                unsafe {
                    let _ = VirtualFree(addr as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }

        fn virtual_lock(&mut self, va: usize, len: usize) -> Result<(), u32> {
            // SAFETY: locking mapped `.texthot` range in current process.
            if unsafe { VirtualLock(va as *const c_void, len) } != 0 {
                Ok(())
            } else {
                Err(unsafe { GetLastError() })
            }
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
        alloc_result: Option<Result<usize, u32>>,
        lock_result: Option<Result<(), u32>>,
        alloc_calls: usize,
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
        fn allocate_large_page_backing(
            &mut self,
            _src_va: usize,
            len: usize,
            aligned_len: usize,
        ) -> Result<usize, u32> {
            assert!(aligned_len >= len);
            assert_eq!(aligned_len % LARGE_PAGE_BYTES, 0);
            self.alloc_calls += 1;
            self.alloc_result.unwrap_or(Err(1314))
        }
        fn free_large_page_backing(&mut self, _addr: usize) {}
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
            alloc_result: Some(Ok(0x2000_0000)),
            ..Default::default()
        };

        let missing = map_or_lock_texthot_with_ops(None, &mut ops);
        assert!(!missing.texthot_large_pages);
        assert_eq!(missing.fallback_reason.as_deref(), Some("no_texthot_section"));
        assert!(missing.stage0_status().contains("texthot_large_pages=false"));
        assert!(missing.stage0_status().contains("texthot_bytes=0"));
        assert!(missing.stage0_status().contains("fallback_reason=no_texthot_section"));
        assert_eq!(ops.alloc_calls, 0);

        let unaligned = make_section(0x1_4000_0000, 0x0021_0000, 2 << 20, 0x6000_0020);
        let mapped = map_or_lock_texthot_with_ops(Some(unaligned), &mut ops);
        assert!(!mapped.texthot_large_pages);
        assert!(mapped.virtual_locked);
        assert_eq!(mapped.fallback_reason.as_deref(), Some("texthot_not_2mib_aligned"));
        assert_eq!(ops.alloc_calls, 0, "must never attempt MEM_LARGE_PAGES when unaligned");
        assert_eq!(ops.lock_calls, 1);
        mapped.leak();
    }

    #[test]
    fn privilege_absent_or_unenabled_never_attempts_large_pages() {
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
                alloc_result: Some(Ok(0x3000_0000)),
                ..Default::default()
            };
            let m = map_or_lock_texthot_with_ops(Some(sec), &mut ops);
            assert!(!m.texthot_large_pages);
            assert!(m.virtual_locked);
            assert_eq!(m.texthot_bytes, 3 << 20);
            assert_eq!(m.fallback_reason.as_deref(), Some(expected));
            assert_eq!(ops.alloc_calls, 0);
            assert_eq!(ops.lock_calls, 1);
            assert!(m.stage0_status().contains(&format!("fallback_reason={expected}")));
            m.leak();
        }
    }

    #[test]
    fn enabled_privilege_backs_2mib_large_pages_and_handles_alloc_failure() {
        let sec = make_section(0x1_4000_0000, 0x0020_0000, (2 << 20) + 512, 0x6000_0020);

        // Success path.
        let mut ok_ops = MockOps {
            privilege: Some(PrivilegeStatus::Enabled),
            min_large_page: LARGE_PAGE_BYTES,
            alloc_result: Some(Ok(0x4000_0000)),
            ..Default::default()
        };
        let mut ok_map = map_or_lock_texthot_with_ops(Some(sec), &mut ok_ops);
        assert!(ok_map.texthot_large_pages);
        assert_eq!(ok_map.backing_len(), 4 << 20);
        assert_eq!(ok_map.backing_ptr(), Some(0x4000_0000 as *const u8));
        assert_eq!(ok_map.fallback_reason, None);
        assert_eq!(ok_ops.alloc_calls, 1);
        assert_eq!(ok_ops.lock_calls, 0);
        assert!(ok_map.stage0_status().contains("texthot_large_pages=true"));
        assert!(ok_map.stage0_status().contains("fallback_reason=none"));
        ok_map.backing_base = 0; // avoid calling VirtualFree on synthetic mock pointer in Drop

        // Already large-page backed path (`larp-loader` V3-2.4).
        let mut already_ops = MockOps {
            already_large: true,
            ..Default::default()
        };
        let already = map_or_lock_texthot_with_ops(Some(sec), &mut already_ops);
        assert!(already.texthot_large_pages);
        assert_eq!(already.fallback_reason, None);
        assert_eq!(already_ops.alloc_calls, 0);
        already.leak();

        // Large-page minimum mismatch.
        let mut min_ops = MockOps {
            privilege: Some(PrivilegeStatus::Enabled),
            min_large_page: 4 << 20,
            alloc_result: Some(Ok(0x4000_0000)),
            ..Default::default()
        };
        let min_m = map_or_lock_texthot_with_ops(Some(sec), &mut min_ops);
        assert!(!min_m.texthot_large_pages);
        assert_eq!(min_m.fallback_reason.as_deref(), Some("large_page_minimum_not_2mib"));
        min_m.leak();

        // Alloc failure (e.g. fragmented physical memory, error 1450) -> graceful VirtualLock fallback.
        let mut fail_ops = MockOps {
            privilege: Some(PrivilegeStatus::Enabled),
            min_large_page: LARGE_PAGE_BYTES,
            alloc_result: Some(Err(1450)),
            lock_result: Some(Err(1453)),
            ..Default::default()
        };
        let fail_m = map_or_lock_texthot_with_ops(Some(sec), &mut fail_ops);
        assert!(!fail_m.texthot_large_pages);
        assert!(!fail_m.virtual_locked);
        assert_eq!(
            fail_m.fallback_reason.as_deref(),
            Some("virtual_alloc_large_pages_failed_1450;virtual_lock_failed_1453")
        );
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
        assert_eq!(m.fallback_reason.as_deref(), Some("no_texthot_section"));
    }
}
