//! Title-agnostic declarative hook and HLE quirk descriptors (`NS4-5`).
//!
//! Concrete cartridges (such as `larp-title-gtavi`) populate slices of
//! [`MemoryHookSpec`] and [`HleQuirkDescriptor`] with build-verified RVAs and
//! `.pdata` unwind guarantees. Core runtime crates and
//! [`crate::DefaultScarlettProfile`] expose empty slices so unknown Scarlett
//! titles install zero title-specific detours.

/// Kind of copy-on-write RAM hook or metadata site declared by a cartridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookKind {
    /// Function-entry trampoline detour with `.pdata` unwind registration.
    Detour,
    /// Equal-length in-place instruction replacement after byte verification.
    InlinePatch,
    /// Redirected call site or dynamic load stub.
    CallStub,
    /// Code-cave trampoline jumping back after the patched site.
    CaveTrampoline,
    /// Read/patch target inside `.data` or `.rdata` (globals or constant tables).
    DataGlobal,
    /// Exception-handler (`VEH`) recovery or bounds-guard breakpoint site.
    GuardSite,
}

/// Declarative descriptor for a single title-specific memory hook site.
///
/// All executable mutations must obey §7.0 (`requires_cow == true` and
/// `.pdata`-registered thunks with zero naked detours).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryHookSpec {
    /// Stable logical hook identifier unique within a cartridge.
    pub id: &'static str,
    /// Subsystem label (e.g. `"scheduler"`, `"display"`, `"ray_tracing"`).
    pub subsystem: &'static str,
    /// Mechanism used to install or inspect the site.
    pub kind: HookKind,
    /// Relative virtual address inside the retail PE32+ image.
    pub rva: u32,
    /// Number of bytes checked or covered at `rva`.
    pub expected_len: usize,
    /// `true` when this site/thunk conforms to Windows `.pdata` unwind rules.
    pub pdata_verified: bool,
    /// `true` when mutations apply strictly to copy-on-write RAM (§7.0).
    pub requires_cow: bool,
}

impl MemoryHookSpec {
    /// Returns `rva + expected_len` using checked arithmetic.
    #[inline]
    pub const fn end_rva(&self) -> Option<u32> {
        if self.expected_len > u32::MAX as usize {
            return None;
        }
        self.rva.checked_add(self.expected_len as u32)
    }

    /// Returns `true` when `[rva, rva + expected_len)` does not overflow 32-bit
    /// PE32+ RVA space and lies within `mapped_size`.
    #[inline]
    pub const fn fits_in_image(&self, mapped_size: usize) -> bool {
        match self.end_rva() {
            Some(end) => (end as usize) <= mapped_size,
            None => false,
        }
    }
}

/// Broad subsystem bucket for a cartridge-owned [`HleQuirkDescriptor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuirkCategory {
    Audio,
    Scheduler,
    MemoryPool,
    DisplayUi,
    Graphics,
    Streaming,
    RayTracing,
    Input,
}

/// Declarative summary of a runtime/HLE quirk owned by a [`crate::TitleProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HleQuirkDescriptor {
    /// Stable identifier for logging and cartridge introspection.
    pub id: &'static str,
    /// Subsystem category impacted by this quirk.
    pub category: QuirkCategory,
    /// Concise human-readable description of the runtime behavior.
    pub summary: &'static str,
    /// Whether this quirk is active on a default zero-env run for the title.
    pub default_enabled: bool,
    /// Whether enabling this quirk modifies guest pages (strictly COW RAM per §7.0).
    pub requires_cow_ram: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_hook_spec_bounds_checks_prevent_overflow() {
        let spec = MemoryHookSpec {
            id: "sample_detour",
            subsystem: "scheduler",
            kind: HookKind::Detour,
            rva: 0x1000,
            expected_len: 16,
            pdata_verified: true,
            requires_cow: true,
        };
        assert_eq!(spec.end_rva(), Some(0x1010));
        assert!(spec.fits_in_image(0x1010));
        assert!(!spec.fits_in_image(0x100F));

        let overflow = MemoryHookSpec {
            id: "overflow_site",
            subsystem: "memory",
            kind: HookKind::DataGlobal,
            rva: u32::MAX - 3,
            expected_len: 8,
            pdata_verified: true,
            requires_cow: true,
        };
        assert_eq!(overflow.end_rva(), None);
        assert!(!overflow.fits_in_image(usize::MAX));

        let huge_len = MemoryHookSpec {
            id: "huge_len",
            subsystem: "memory",
            kind: HookKind::InlinePatch,
            rva: 0x100,
            expected_len: usize::MAX,
            pdata_verified: true,
            requires_cow: true,
        };
        assert_eq!(huge_len.end_rva(), None);
        assert!(!huge_len.fits_in_image(0x2000));
    }

    #[test]
    fn hle_quirk_descriptor_preserves_metadata() {
        let quirk = HleQuirkDescriptor {
            id: "sample-quirk",
            category: QuirkCategory::Audio,
            summary: "Sample title quirk descriptor",
            default_enabled: true,
            requires_cow_ram: true,
        };
        assert_eq!(quirk.id, "sample-quirk");
        assert_eq!(quirk.category, QuirkCategory::Audio);
        assert!(quirk.default_enabled);
        assert!(quirk.requires_cow_ram);
    }
}
