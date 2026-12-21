// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Legend[FAC] (FiXaFAiL)
// Provenance: LEGEND-FAC-ORIG-2026
// Repository: https://github.com/fixafail/Legend
// Adapted for ButterCreme FullNative (adds LARP_OFFER_SHADER_CODE auto/1/0 policy
// and dynamic kernel32 lookup for OfferVirtualMemory/ReclaimVirtualMemory).
//! Lend idle translated shader bytecode pages back to Windows via
//! `OfferVirtualMemory` / `ReclaimVirtualMemory`.
//!
//! Listed pipelines stay named by their stages' bytecode at startup, keeping
//! ~700 MiB of rarely re-read bytecode resident on the heap during play. Once
//! startup completes ([`rest`]), unheld shader bytecode allocations are offered
//! to the OS with `VmOfferPriorityLow`: they leave the working set without
//! paging to disk and remain intact while physical RAM is plentiful. If Windows
//! reclaims a page, [`Code::hold`] reloads the bytes through `again` and checks
//! them against the original BLAKE3 digest before reusing the allocation.
//!
//! Policy (`LARP_OFFER_SHADER_CODE`):
//! - `0`/`off`/`false`/`no`: disabled (always keep `Code::Own`).
//! - `1`/`on`/`true`/`yes`: enabled on all RAM sizes.
//! - unset/`auto`: enabled automatically when total physical RAM is `<= 20 GiB`.

#![cfg(windows)]

use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{ERROR_BUSY, ERROR_SUCCESS};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const PAGE: usize = 4096;
const AUTO_RAM_LIMIT_BYTES: u64 = 20u64 << 30;
const VM_OFFER_PRIORITY_LOW: i32 = 2;

type OfferVirtualMemoryFn = unsafe extern "system" fn(*mut c_void, usize, i32) -> u32;
type ReclaimVirtualMemoryFn = unsafe extern "system" fn(*const c_void, usize) -> u32;

struct VmFns {
    offer: OfferVirtualMemoryFn,
    reclaim: ReclaimVirtualMemoryFn,
}

fn vm_fns() -> Option<&'static VmFns> {
    static FNS: OnceLock<Option<VmFns>> = OnceLock::new();
    FNS.get_or_init(|| {
        // SAFETY: static null-terminated module/export names in `kernel32.dll` (falling back to `kernelbase.dll`).
        unsafe {
            for dll in [b"kernel32.dll\0".as_slice(), b"kernelbase.dll\0".as_slice()] {
                let module = GetModuleHandleA(dll.as_ptr());
                if module.is_null() {
                    continue;
                }
                let (Some(offer), Some(reclaim)) = (
                    GetProcAddress(module, b"OfferVirtualMemory\0".as_ptr()),
                    GetProcAddress(module, b"ReclaimVirtualMemory\0".as_ptr()),
                ) else {
                    continue;
                };
                return Some(VmFns {
                    offer: std::mem::transmute::<unsafe extern "system" fn() -> isize, OfferVirtualMemoryFn>(offer),
                    reclaim: std::mem::transmute::<unsafe extern "system" fn() -> isize, ReclaimVirtualMemoryFn>(reclaim),
                });
            }
            None
        }
    })
    .as_ref()
}

fn total_physical_ram() -> Option<u64> {
    // SAFETY: plain POD struct zero-initialized with `dwLength` set.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: plain stack struct with `dwLength` initialized.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullTotalPhys)
}

fn should_offer_for_ram(env: Option<&str>, total_ram: Option<u64>, on_wine: bool) -> bool {
    if on_wine {
        return false;
    }
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => total_ram.is_some_and(|bytes| bytes <= AUTO_RAM_LIMIT_BYTES),
    }
}

/// Whether `LARP_OFFER_SHADER_CODE` enables offering translated shader code.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("LARP_OFFER_SHADER_CODE").ok();
        let total = total_physical_ram();
        let wine = crate::host::on_wine();
        let on = should_offer_for_ram(env.as_deref(), total, wine) && vm_fns().is_some();
        tracing::info!(
            on,
            total_ram_gib = total.map_or(0, |b| b >> 30),
            on_wine = wine,
            "pipeline code: OfferVirtualMemory shader-code lending (LARP_OFFER_SHADER_CODE, auto <=20 GiB)"
        );
        on
    })
}

static RESTING: AtomicBool = AtomicBool::new(false);
static OFFERED: AtomicU64 = AtomicU64::new(0);
static READ_AGAIN: AtomicU64 = AtomicU64::new(0);

/// Returns `(offered_mb, reloaded_count)` for memory-summary logging.
pub(crate) fn summary() -> (u64, u64) {
    (OFFERED.load(Relaxed) >> 20, READ_AGAIN.load(Relaxed))
}

/// Marks startup complete so unheld shader-code allocations are offered on drop.
pub(crate) fn rest() {
    RESTING.store(true, Relaxed);
}

pub(crate) enum Code {
    /// Kept resident for the run (replacements, `< 1 page`, Wine, or policy off).
    Own(Vec<u8>),
    /// Page-aligned allocation eligible for `OfferVirtualMemory`.
    Lent(Lent),
}

pub(crate) struct Lent {
    at: NonNull<u8>,
    len: usize,
    full: blake3::Hash,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    holders: u32,
    offered: bool,
    /// OS discarded the backing pages and `again` has not restored them yet.
    lost: bool,
}

// SAFETY: bytes are mutated only under `state` with `holders == 0`, and read only by active holders.
unsafe impl Send for Lent {}
// SAFETY: as above.
unsafe impl Sync for Lent {}

impl Drop for Lent {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        if state.offered {
            OFFERED.fetch_sub(self.size() as u64, Relaxed);
        }
        // SAFETY: owned allocation returned by `VirtualAlloc`.
        unsafe {
            VirtualFree(self.at.as_ptr().cast(), 0, MEM_RELEASE);
        }
    }
}

impl Code {
    /// Stores `bytes`; `again` indicates whether the caller can reload them from cache.
    pub(crate) fn new(bytes: Vec<u8>, again: bool) -> Code {
        if !again || bytes.len() < PAGE || !enabled() {
            return Code::Own(bytes);
        }
        match Lent::new(&bytes) {
            Some(lent) => Code::Lent(lent),
            None => Code::Own(bytes),
        }
    }

    /// Borrows the bytecode until the returned guard drops, reclaiming/reloading if offered.
    pub(crate) fn hold(&self, again: impl FnOnce() -> Result<Vec<u8>, String>) -> Result<Held<'_>, String> {
        match self {
            Code::Own(bytes) => Ok(Held::Own(bytes)),
            Code::Lent(lent) => lent.hold(reclaim, again),
        }
    }

    /// Offers the allocation immediately if nobody holds it.
    pub(crate) fn offer(&self) {
        if let Code::Lent(lent) = self {
            lent.offer(&mut lent.state.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }
}

/// Active borrow of translated shader bytecode.
pub(crate) enum Held<'a> {
    Own(&'a [u8]),
    Lent(&'a Lent),
    /// Reloaded fallback (hash mismatch or OS refused reclaim).
    Made(Vec<u8>),
}

impl Deref for Held<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Held::Own(bytes) => bytes,
            // SAFETY: `len` bytes initialized before publication and never offered while held.
            Held::Lent(lent) => unsafe { std::slice::from_raw_parts(lent.at.as_ptr(), lent.len) },
            Held::Made(bytes) => bytes,
        }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        if let Held::Lent(lent) = self {
            lent.let_go(RESTING.load(Relaxed));
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Back {
    Whole,
    Taken,
    Refused,
}

fn reclaim(at: *const c_void, size: usize) -> Back {
    let Some(fns) = vm_fns() else {
        return Back::Refused;
    };
    // SAFETY: whole `VirtualAlloc` region previously passed to `OfferVirtualMemory`.
    match unsafe { (fns.reclaim)(at, size) } {
        ERROR_SUCCESS => Back::Whole,
        ERROR_BUSY => Back::Taken,
        _ => Back::Refused,
    }
}

impl Lent {
    fn new(bytes: &[u8]) -> Option<Lent> {
        let alloc_bytes = bytes.len().next_multiple_of(PAGE);
        // SAFETY: dedicated page-aligned allocation released in `Drop`.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), alloc_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        let at = NonNull::new(at.cast::<u8>())?;
        // SAFETY: `alloc_bytes >= bytes.len()`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.as_ptr(), bytes.len()) };
        Some(Lent {
            at,
            len: bytes.len(),
            full: blake3::hash(bytes),
            state: Mutex::default(),
        })
    }

    #[inline]
    fn size(&self) -> usize {
        self.len.next_multiple_of(PAGE)
    }

    fn hold(
        &self,
        reclaim_fn: impl FnOnce(*const c_void, usize) -> Back,
        again: impl FnOnce() -> Result<Vec<u8>, String>,
    ) -> Result<Held<'_>, String> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.offered {
            match reclaim_fn(self.at.as_ptr().cast(), self.size()) {
                Back::Whole => {}
                Back::Taken => state.lost = true,
                Back::Refused => return again().map(Held::Made),
            }
            state.offered = false;
            OFFERED.fetch_sub(self.size() as u64, Relaxed);
        }
        if state.lost {
            READ_AGAIN.fetch_add(1, Relaxed);
            let bytes = again()?;
            if bytes.len() != self.len || blake3::hash(&bytes) != self.full {
                tracing::error!(
                    was = self.len,
                    now = bytes.len(),
                    "shader code: reloaded bytes differ from original hash; using reloaded copy without caching"
                );
                return Ok(Held::Made(bytes));
            }
            // SAFETY: region is reclaimed and `holders == 0`.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.at.as_ptr(), self.len) };
            state.lost = false;
        }
        state.holders += 1;
        Ok(Held::Lent(self))
    }

    fn let_go(&self, resting: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.holders -= 1;
        if resting {
            self.offer(&mut state);
        }
    }

    fn offer(&self, state: &mut State) {
        if state.holders != 0 || state.offered {
            return;
        }
        let Some(fns) = vm_fns() else {
            return;
        };
        // SAFETY: whole `VirtualAlloc` region with zero active holders.
        if unsafe { (fns.offer)(self.at.as_ptr().cast(), self.size(), VM_OFFER_PRIORITY_LOW) }
            == ERROR_SUCCESS
        {
            state.offered = true;
            OFFERED.fetch_add(self.size() as u64, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(seed: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| seed.wrapping_add((i * 31) as u8)).collect()
    }

    fn never() -> Result<Vec<u8>, String> {
        panic!("unexpected reload")
    }

    #[test]
    fn policy_auto_on_20gib_and_explicit_overrides() {
        let gib = 1u64 << 30;
        assert!(should_offer_for_ram(None, Some(16 * gib), false));
        assert!(should_offer_for_ram(None, Some(20 * gib), false));
        assert!(!should_offer_for_ram(None, Some(24 * gib), false));
        assert!(should_offer_for_ram(Some("1"), Some(64 * gib), false));
        assert!(!should_offer_for_ram(Some("0"), Some(16 * gib), false));
        assert!(!should_offer_for_ram(Some("1"), Some(16 * gib), true));
    }

    #[test]
    fn code_the_system_took_is_reloaded_once_and_verified() {
        let want = bytes(7, 20_000);
        let lent = Lent::new(&want).unwrap();
        lent.offer(&mut lent.state.lock().unwrap());
        let taken = |at: *const c_void, size: usize| {
            assert!(reclaim(at, size) != Back::Refused);
            // SAFETY: freshly reclaimed test allocation.
            unsafe { std::ptr::write_bytes(at.cast_mut().cast::<u8>(), 0xCC, size) };
            Back::Taken
        };
        assert!(lent.hold(taken, || Err("no cache".into())).is_err());
        assert_eq!(lent.state.lock().unwrap().holders, 0);
        let held = lent.hold(|_, _| panic!("not offered"), || Ok(want.clone())).unwrap();
        assert_eq!(&held[..], &want[..]);
        drop(held);
        assert_eq!(&lent.hold(reclaim, never).unwrap()[..], &want[..]);
    }

    #[test]
    fn hash_mismatch_and_refused_reclaim_use_made_copy() {
        let (want, other) = (bytes(1, 9000), bytes(2, 9000));
        let lent = Lent::new(&want).unwrap();
        lent.state.lock().unwrap().lost = true;
        assert_eq!(&lent.hold(reclaim, || Ok(other.clone())).unwrap()[..], &other[..]);
        assert_eq!(&lent.hold(reclaim, || Ok(want.clone())).unwrap()[..], &want[..]);
        lent.offer(&mut lent.state.lock().unwrap());
        assert_eq!(&lent.hold(|_, _| Back::Refused, || Ok(want.clone())).unwrap()[..], &want[..]);
        assert!(lent.state.lock().unwrap().offered);
        assert_eq!(&lent.hold(reclaim, never).unwrap()[..], &want[..]);
    }

    #[test]
    fn held_code_is_never_offered() {
        let want = bytes(3, 50_000);
        let code = Code::Lent(Lent::new(&want).unwrap());
        let Code::Lent(lent) = &code else { unreachable!() };
        let (first, second) = (code.hold(never).unwrap(), code.hold(never).unwrap());
        code.offer();
        assert!(!lent.state.lock().unwrap().offered);
        drop(first);
        code.offer();
        assert!(!lent.state.lock().unwrap().offered);
        assert_eq!(&second[..], &want[..]);
        drop(second);
        code.offer();
        assert!(lent.state.lock().unwrap().offered);
    }

    #[test]
    fn concurrent_hold_and_release_preserves_bytes() {
        let want = bytes(4, 30_000);
        let lent = Lent::new(&want).unwrap();
        std::thread::scope(|s| {
            for t in 0..8u32 {
                let (lent, want) = (&lent, &want);
                s.spawn(move || {
                    for i in 0..200u32 {
                        let held = lent
                            .hold(
                                |at, size| {
                                    if (i + t).is_multiple_of(5) {
                                        reclaim(at, size);
                                        Back::Taken
                                    } else {
                                        reclaim(at, size)
                                    }
                                },
                                || Ok(want.clone()),
                            )
                            .unwrap();
                        assert_eq!(&held[..], &want[..]);
                        std::mem::forget(held);
                        lent.let_go(true);
                    }
                });
            }
        });
        assert_eq!(lent.state.lock().unwrap().holders, 0);
    }
}
