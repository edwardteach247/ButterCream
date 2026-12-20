//! Test fixture simulating a sparse title image built with
//! `VirtualAlloc(MEM_RESERVE)` plus selective `MEM_COMMIT` islands (`V6-A10`).
//!
//! Exercises `windows::protect_for_patch` / `restore_after_patch` and
//! `relocate` / `VirtualQuery` assumptions without requiring game binaries.

#![cfg(all(test, windows))]

use std::ptr;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
    VirtualFree, VirtualQuery,
};

const PAGE: usize = 0x1000;
/// 64 KiB granularity matches Windows allocation granularity and sparse gaps.
const SPAN: usize = 16 * PAGE;

/// RAII wrapper around a sparse `VirtualAlloc(MEM_RESERVE)` region.
struct SparseTitleImage {
    base: usize,
    size: usize,
}

impl SparseTitleImage {
    fn reserve(size: usize) -> Self {
        // SAFETY: reserves uncommitted VA range without touching physical memory.
        let ptr = unsafe { VirtualAlloc(ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!ptr.is_null(), "VirtualAlloc(MEM_RESERVE, {size:#x}) failed");
        Self {
            base: ptr as usize,
            size,
        }
    }

    fn commit(&self, offset: usize, len: usize, protect: u32) -> usize {
        assert!(offset.checked_add(len).is_some_and(|end| end <= self.size));
        let addr = self.base + offset;
        // SAFETY: `addr..addr+len` lies inside our reserved region.
        let ptr = unsafe { VirtualAlloc(addr as *mut _, len, MEM_COMMIT, protect) };
        assert!(!ptr.is_null(), "VirtualAlloc(MEM_COMMIT, {addr:#x}, {len:#x}) failed");
        ptr as usize
    }

    fn query_protect(&self, offset: usize) -> (u32, u32) {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: valid address inside our reserved region.
        let got = unsafe {
            VirtualQuery(
                (self.base + offset) as *const _,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        assert_eq!(got, std::mem::size_of::<MEMORY_BASIC_INFORMATION>());
        (mbi.State, mbi.Protect)
    }
}

impl Drop for SparseTitleImage {
    fn drop(&mut self) {
        // SAFETY: releases the exact base allocated by `VirtualAlloc(MEM_RESERVE)`.
        let ok = unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        assert_ne!(ok, 0, "VirtualFree(MEM_RELEASE) failed");
    }
}

#[test]
fn sparse_mem_reserve_committed_islands_and_holes() {
    let image = SparseTitleImage::reserve(SPAN);
    let text = image.commit(0, PAGE, PAGE_EXECUTE_READ);
    // Offset 1..3 pages stay uncommitted (`MEM_RESERVE`).
    let data = image.commit(4 * PAGE, PAGE, PAGE_READWRITE);
    let rodata = image.commit(8 * PAGE, PAGE, PAGE_READONLY);

    let (hole_state, _) = image.query_protect(2 * PAGE);
    assert_eq!(hole_state, MEM_RESERVE);

    // Patching a committed RX island succeeds and restores its exact prior protection.
    let mut old = 0u32;
    // SAFETY: `text` is a committed 4 KiB page owned by `image`.
    assert!(unsafe { crate::windows::protect_for_patch(text, 16, PAGE_EXECUTE_READWRITE, &mut old) });
    assert_eq!(old, PAGE_EXECUTE_READ);
    unsafe {
        ptr::write(text as *mut u8, 0x90);
        crate::windows::restore_after_patch(text, 16, old);
    }
    let (state, prot) = image.query_protect(0);
    assert_eq!(state, MEM_COMMIT);
    assert_eq!(prot, PAGE_EXECUTE_READ);

    // Patching an uncommitted reserved hole fails cleanly without crashing or committing memory.
    let mut hole_old = 0u32;
    let hole = image.base + 2 * PAGE;
    // SAFETY: `hole` is an uncommitted `MEM_RESERVE` page inside `image`; `VirtualProtect` returns 0.
    assert!(!unsafe { crate::windows::protect_for_patch(hole, 16, PAGE_EXECUTE_READWRITE, &mut hole_old) });
    let (after_state, _) = image.query_protect(2 * PAGE);
    assert_eq!(after_state, MEM_RESERVE);

    // Spanning across a committed boundary into an uncommitted hole also fails cleanly.
    let edge = text + PAGE - 4;
    let mut edge_old = 0u32;
    // SAFETY: spans from committed page 0 into reserved page 1; OS refuses atomically.
    assert!(!unsafe { crate::windows::protect_for_patch(edge, 16, PAGE_EXECUTE_READWRITE, &mut edge_old) });

    // Committed RW and RO islands retain their expected states.
    let (rw_state, rw_prot) = image.query_protect(data - image.base);
    assert_eq!((rw_state, rw_prot), (MEM_COMMIT, PAGE_READWRITE));
    let (ro_state, ro_prot) = image.query_protect(rodata - image.base);
    assert_eq!((ro_state, ro_prot), (MEM_COMMIT, PAGE_READONLY));
}
