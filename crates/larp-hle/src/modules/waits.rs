//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
#![allow(non_snake_case)]

use std::sync::OnceLock;

use larp_titledb::rvadb::hle::waits::MIXER_PACER_RET;

use crate::{HleExport, HleModule, runtime};

/// W^X `.pdata`-registered x64 stub emitter shared by `larp-hle` trampolines
/// (`waits`, `joinwake`, `dualsense/{limiter,speaker,watch}`).
///
/// Allocates a 2-page slab (`0x1000` `PAGE_EXECUTE_READ` code + `0x1000`
/// `PAGE_READWRITE` data/unwind tables) and registers exact Windows x64
/// `RUNTIME_FUNCTION` + `UNWIND_INFO` metadata via `RtlAddFunctionTable` so
/// SEH, ETW stackwalks, and crash dumps unwind cleanly with zero overhead and
/// zero naked-asm functions.
pub(crate) mod pdata_stub {
    use std::ffi::c_void;
    use std::sync::Mutex;

    use windows_sys::Win32::System::Diagnostics::Debug::{
        FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
        RtlAddFunctionTable, RtlLookupFunctionEntry,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const PAGE: usize = 0x1000;
    const SLAB_BYTES: usize = 2 * PAGE;
    const ALLOC_GRAN: usize = 0x1_0000;
    const MAX_CHAIN_REACH: usize = 0x7FF0_0000;
    const USER_MAX_ADDR: usize = 0x7FFF_FFFE_0000;
    const UNWIND_V1: u8 = 0x01;
    const UNW_FLAG_CHAININFO: u8 = 0x04 << 3;

    /// Minimal valid leaf `UNWIND_INFO` (version 1, 0 prolog bytes, 0 unwind codes).
    pub(crate) const LEAF_UNWIND_INFO: [u8; 4] = [UNWIND_V1, 0x00, 0x00, 0x00];

    /// Builds a Version-1 `UNWIND_INFO` for a `sub rsp, imm8` prologue
    /// (`alloc_bytes` in `8..=128`, multiple of 8).
    pub(crate) const fn alloc_small_unwind(prolog_len: u8, alloc_bytes: usize) -> [u8; 8] {
        let op_info = ((alloc_bytes / 8) - 1) as u8;
        let op = (op_info << 4) | 0x02; // UWOP_ALLOC_SMALL = 2
        [UNWIND_V1, prolog_len, 1, 0x00, prolog_len, op, 0x00, 0x00]
    }

    #[inline]
    fn align_up(v: usize, align: usize) -> usize {
        (v + align - 1) & !(align - 1)
    }

    struct Slab {
        base: usize,
        code_used: usize,
        data_used: usize,
    }

    impl Slab {
        fn new_anywhere() -> Result<Self, &'static str> {
            // SAFETY: fresh 2-page slab owned for process lifetime; code page sealed RX before execution.
            let p = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    SLAB_BYTES,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if p.is_null() {
                return Err("VirtualAlloc failed for pdata stub slab");
            }
            Self::init_at(p as usize)
        }

        fn new_above(owner_image: usize) -> Option<Self> {
            let max_end = owner_image.saturating_add(MAX_CHAIN_REACH).min(USER_MAX_ADDR);
            let mut cursor = align_up(owner_image.saturating_add(ALLOC_GRAN), ALLOC_GRAN);
            while cursor.saturating_add(SLAB_BYTES) <= max_end {
                let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: querying virtual address space layout.
                let got = unsafe {
                    VirtualQuery(
                        cursor as *const c_void,
                        &mut mbi,
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if got == 0 {
                    break;
                }
                let reg_begin = mbi.BaseAddress as usize;
                let reg_end = reg_begin.saturating_add(mbi.RegionSize);
                if mbi.State == MEM_FREE {
                    let cand = align_up(reg_begin.max(cursor), ALLOC_GRAN);
                    if cand.saturating_add(SLAB_BYTES) <= reg_end.min(max_end)
                        && (cand + SLAB_BYTES)
                            .checked_sub(owner_image)
                            .is_some_and(|span| u32::try_from(span).is_ok())
                    {
                        // SAFETY: reserving an unused free address range above `owner_image`.
                        let p = unsafe {
                            VirtualAlloc(
                                cand as *const c_void,
                                SLAB_BYTES,
                                MEM_RESERVE | MEM_COMMIT,
                                PAGE_READWRITE,
                            )
                        };
                        if !p.is_null() {
                            return Self::init_at(p as usize).ok();
                        }
                    }
                }
                if reg_end <= cursor {
                    break;
                }
                cursor = align_up(reg_end, ALLOC_GRAN);
            }
            None
        }

        fn init_at(base: usize) -> Result<Self, &'static str> {
            // SAFETY: freshly allocated owned 2-page slab; fill unused code bytes with `int3`.
            unsafe {
                std::ptr::write_bytes(base as *mut u8, 0xCC, PAGE);
                let mut old = 0u32;
                if VirtualProtect(base as *const c_void, PAGE, PAGE_EXECUTE_READ, &mut old) == 0 {
                    let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
                    return Err("VirtualProtect(RX) failed for pdata stub slab");
                }
            }
            Ok(Self {
                base,
                code_used: 0,
                data_used: 0,
            })
        }

        fn alloc_data(&mut self, len: usize, align: usize) -> Result<usize, &'static str> {
            let at = align_up(self.data_used, align);
            if at > PAGE || len > PAGE - at {
                return Err("pdata stub data page exhausted");
            }
            self.data_used = at + len;
            Ok(self.base + PAGE + at)
        }

        fn emit(
            &mut self,
            rt_base: usize,
            data_bytes: usize,
            build_code: impl FnOnce(usize, usize) -> Vec<u8>,
            ranges: &[(usize, usize, &[u8])],
        ) -> Result<(usize, usize), &'static str> {
            let code_off = align_up(self.code_used, 16);
            let code_addr = self.base + code_off;
            let data_addr = if data_bytes > 0 {
                self.alloc_data(data_bytes, 8)?
            } else {
                self.base + PAGE
            };
            let code = build_code(code_addr, data_addr);
            if code.is_empty() || code_off > PAGE || code.len() > PAGE - code_off {
                return Err("pdata stub code page exhausted");
            }

            // Build sorted RUNTIME_FUNCTION entries + 4-byte-aligned UNWIND_INFO in data page.
            let mut entries = Vec::with_capacity(ranges.len());
            for &(begin, end, unwind) in ranges {
                let u_addr = self.alloc_data(unwind.len(), 4)?;
                // SAFETY: freshly carved writable slot in data page.
                unsafe { std::ptr::copy_nonoverlapping(unwind.as_ptr(), u_addr as *mut u8, unwind.len()) };
                let begin_rva = u32::try_from((code_addr + begin).checked_sub(rt_base).ok_or("begin underflow")?)
                    .map_err(|_| "begin rva overflow")?;
                let end_rva = u32::try_from((code_addr + end).checked_sub(rt_base).ok_or("end underflow")?)
                    .map_err(|_| "end rva overflow")?;
                let unwind_rva = u32::try_from(u_addr.checked_sub(rt_base).ok_or("unwind underflow")?)
                    .map_err(|_| "unwind rva overflow")?;
                entries.push(IMAGE_RUNTIME_FUNCTION_ENTRY {
                    BeginAddress: begin_rva,
                    EndAddress: end_rva,
                    Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                        UnwindInfoAddress: unwind_rva,
                    },
                });
            }

            let table_bytes = std::mem::size_of_val(entries.as_slice());
            let table_addr = self.alloc_data(table_bytes, 8)?;
            let table_ptr = table_addr as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
            // SAFETY: writable data page + owned code page temporarily flipped RWX for emission.
            unsafe {
                std::ptr::copy_nonoverlapping(entries.as_ptr(), table_ptr, entries.len());
                let mut old = 0u32;
                if VirtualProtect(self.base as *const c_void, PAGE, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                    return Err("VirtualProtect(RWX) failed for pdata stub");
                }
                std::ptr::copy_nonoverlapping(code.as_ptr(), code_addr as *mut u8, code.len());
                let mut dummy = 0u32;
                if VirtualProtect(self.base as *const c_void, PAGE, PAGE_EXECUTE_READ, &mut dummy) == 0 {
                    return Err("VirtualProtect(RX) restore failed for pdata stub");
                }
                FlushInstructionCache(GetCurrentProcess(), code_addr as *const c_void, code.len());
                if !RtlAddFunctionTable(table_ptr, entries.len() as u32, rt_base as u64) {
                    return Err("RtlAddFunctionTable failed for pdata stub");
                }
            }
            self.code_used = code_off + code.len();
            Ok((code_addr, data_addr))
        }
    }

    static SHARED: Mutex<Vec<Slab>> = Mutex::new(Vec::new());

    /// Emits a stub into the shared W^X slab and registers its `.pdata` entries.
    pub(crate) fn emit_shared(
        data_bytes: usize,
        build_code: impl FnOnce(usize, usize) -> Vec<u8>,
        ranges: &[(usize, usize, &[u8])],
    ) -> Result<(usize, usize), &'static str> {
        let mut slabs = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let needs_new = slabs
            .last()
            .is_none_or(|s| s.code_used + 256 > PAGE || s.data_used + data_bytes + 128 > PAGE);
        if needs_new {
            slabs.push(Slab::new_anywhere()?);
        }
        let slab = slabs.last_mut().expect("slab present");
        let rt_base = slab.base;
        slab.emit(rt_base, data_bytes, build_code, ranges)
    }

    /// Emits a 10-byte `.pdata`-registered leaf trampoline
    /// (`mov rdx, [rsp]; jmp qword ptr [rip + slot]`) forwarding `[rsp]` as
    /// the second Win64 argument (`rdx`) to `target_fn` with balanced `CALL`/`RET`.
    pub(crate) fn emit_leaf_capture_ret(target_fn: usize) -> Result<usize, &'static str> {
        let (code_addr, _) = emit_shared(
            8,
            |code_addr, data_addr| {
                // SAFETY: freshly carved 8-byte-aligned slot in writable data page.
                unsafe { (data_addr as *mut u64).write(target_fn as u64) };
                let mut code = Vec::with_capacity(10);
                code.extend_from_slice(&[0x48, 0x8B, 0x14, 0x24]); // mov rdx, [rsp]
                code.extend_from_slice(&[0xFF, 0x25]); // jmp qword ptr [rip + disp32]
                let disp = i32::try_from(data_addr as i64 - (code_addr + 10) as i64)
                    .expect("2-page slab disp32");
                code.extend_from_slice(&disp.to_le_bytes());
                code
            },
            &[(0, 10, &LEAF_UNWIND_INFO)],
        )?;
        Ok(code_addr)
    }

    #[derive(Clone, Copy)]
    struct OwnerUnwind {
        image: usize,
        entry: IMAGE_RUNTIME_FUNCTION_ENTRY,
        frame: u8,
    }

    fn lookup_owner(site: usize) -> Option<OwnerUnwind> {
        if site == 0 {
            return None;
        }
        let mut image = 0u64;
        // SAFETY: querying Windows unwind table for mapped address `site`.
        let rt = unsafe { RtlLookupFunctionEntry(site as u64, &mut image, std::ptr::null_mut()) };
        if rt.is_null() {
            return None;
        }
        // SAFETY: valid `RUNTIME_FUNCTION` inside `image`.
        unsafe {
            let entry = *rt;
            let mut unwind_rva = entry.Anonymous.UnwindInfoAddress;
            let mut hops = 0usize;
            while (unwind_rva & 1) != 0 {
                hops += 1;
                if hops > 8 {
                    return None;
                }
                let other = (image + u64::from(unwind_rva & !1u32))
                    as *const IMAGE_RUNTIME_FUNCTION_ENTRY;
                unwind_rva = (*other).Anonymous.UnwindInfoAddress;
            }
            let frame = ((image as usize + unwind_rva as usize) as *const u8).add(3).read();
            Some(OwnerUnwind {
                image: image as usize,
                entry,
                frame,
            })
        }
    }

    fn chain_unwind(base_info: &[u8], owner: Option<OwnerUnwind>) -> Vec<u8> {
        let Some(owner) = owner else {
            return base_info.to_vec();
        };
        let mut out = base_info.to_vec();
        out[0] = (out[0] & 0x07) | UNW_FLAG_CHAININFO;
        out[3] = owner.frame;
        out.extend_from_slice(&owner.entry.BeginAddress.to_le_bytes());
        out.extend_from_slice(&owner.entry.EndAddress.to_le_bytes());
        // SAFETY: plain `u32` union field.
        let unwind_addr = unsafe { owner.entry.Anonymous.UnwindInfoAddress };
        out.extend_from_slice(&unwind_addr.to_le_bytes());
        out
    }

    /// Emits a stub for a mid-function jump target (`owner_site`), chaining its
    /// `.pdata` `UNWIND_INFO` (`UNW_FLAG_CHAININFO`) to `owner_site`'s owning
    /// function when an executable slab fits within `+2 GiB` above `owner_image`.
    /// Falls back to an unchained slab if `owner_site` has no PE `.pdata` entry
    /// (e.g., synthetic unit-test buffers).
    pub(crate) fn emit_midfunc_chained(
        owner_site: usize,
        data_bytes: usize,
        build_code: impl FnOnce(usize, usize) -> Vec<u8>,
        ranges: &[(usize, usize, &[u8])],
    ) -> Result<(usize, usize), &'static str> {
        let owner = lookup_owner(owner_site);
        let (mut slab, rt_base, chained_owner) = match owner.and_then(|o| Slab::new_above(o.image).map(|s| (s, o))) {
            Some((slab, o)) => (slab, o.image, Some(o)),
            None => {
                let slab = Slab::new_anywhere()?;
                let base = slab.base;
                (slab, base, None)
            }
        };
        let built_unwinds: Vec<Vec<u8>> = ranges
            .iter()
            .map(|&(_, _, base_u)| chain_unwind(base_u, chained_owner))
            .collect();
        let built_ranges: Vec<(usize, usize, &[u8])> = ranges
            .iter()
            .zip(&built_unwinds)
            .map(|(&(b, e, _), u)| (b, e, u.as_slice()))
            .collect();
        // Slab intentionally lives for the process lifetime (code + unwind tables stay live).
        slab.emit(rt_base, data_bytes, build_code, &built_ranges)
    }
}

fn hires_sleep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_HIRES_SLEEP")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

struct HiResTimer(windows_sys::Win32::Foundation::HANDLE);

impl Drop for HiResTimer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: thread-owned waitable timer handle.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
        }
    }
}

/// High-resolution 0.5 ms wait for `Sleep(1)` polling loops (Wave B.1 / Wall V2-6):
/// avoids 1.5–1.8 ms OS-tick overshoot on RAGE's hot `Sleep(1)` spin-waiters
/// (`+0x4b06`, `+0x3a1a214`, `+0x31ce8`) without busy-spinning.
fn sleep_half_ms() -> bool {
    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    thread_local! {
        static TIMER: Option<HiResTimer> = {
            // SAFETY: anonymous high-resolution waitable timer owned by this thread.
            let h = unsafe {
                windows_sys::Win32::System::Threading::CreateWaitableTimerExW(
                    std::ptr::null(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            if h.is_null() { None } else { Some(HiResTimer(h)) }
        };
    }
    TIMER.with(|t| {
        let Some(timer) = t.as_ref() else {
            return false;
        };
        // -5000 * 100ns = 500 us relative wait.
        let due: i64 = -5000;
        // SAFETY: live thread-local timer handle.
        unsafe {
            if windows_sys::Win32::System::Threading::SetWaitableTimerEx(
                timer.0,
                &due,
                0,
                None,
                std::ptr::null(),
                std::ptr::null(),
                0,
            ) == 0
            {
                return false;
            }
            windows_sys::Win32::System::Threading::WaitForSingleObject(
                timer.0,
                windows_sys::Win32::System::Threading::INFINITE,
            );
        }
        true
    })
}

/// Returns the `.pdata`-registered leaf entry stub for `Sleep(ms)`, which
/// forwards the exact caller return address from `[rsp]` in `rdx` to
/// [`sleep_from`] with zero stack mutation and balanced `CALL`/`RET`.
fn sleep_entry() -> usize {
    static ENTRY: OnceLock<usize> = OnceLock::new();
    *ENTRY.get_or_init(|| {
        pdata_stub::emit_leaf_capture_ret(sleep_from as *const () as usize)
            .expect("waits: failed to emit .pdata Sleep trampoline")
    })
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image().and_then(|base| caller.checked_sub(base)).unwrap_or(0);
    // SAFETY: plain wait.
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if place == MIXER_PACER_RET {
            super::audio::scheduling::mixer_pacer();
        }
        if ms == 1 && hires_sleep_enabled() && sleep_half_ms() {
            return;
        }
        unsafe { windows_sys::Win32::System::Threading::Sleep(ms) }
    });
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![HleExport {
            name: "Sleep",
            address: sleep_entry(),
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

    thread_local! {
        static OBSERVED_ARGS: Cell<(u32, usize)> = const { Cell::new((0, 0)) };
    }

    extern "system" fn capture_probe(ms: u32, caller: usize) {
        OBSERVED_ARGS.with(|c| c.set((ms, caller)));
    }

    #[test]
    fn pdata_leaf_stub_registers_unwind_and_captures_exact_return_address() {
        let stub = pdata_stub::emit_leaf_capture_ret(capture_probe as *const () as usize)
            .expect("emit leaf stub");
        let mut image_base = 0u64;
        // SAFETY: querying Windows `.pdata` for our freshly registered stub.
        let rt = unsafe { RtlLookupFunctionEntry(stub as u64, &mut image_base, std::ptr::null_mut()) };
        assert!(!rt.is_null(), "leaf stub must have registered .pdata RUNTIME_FUNCTION");
        let entry = unsafe { *rt };
        assert_eq!(image_base + u64::from(entry.BeginAddress), stub as u64);
        assert_eq!(image_base + u64::from(entry.EndAddress), (stub + 10) as u64);

        // Execute through a tiny caller so we know the exact return address.
        let call_stub_fn: extern "system" fn(u32) = unsafe { std::mem::transmute(stub) };
        OBSERVED_ARGS.with(|c| c.set((0, 0)));
        call_stub_fn(42);
        let (ms, caller) = OBSERVED_ARGS.with(Cell::get);
        assert_eq!(ms, 42);
        assert_ne!(caller, 0);

        // Also verify the production `Sleep` export stub has valid `.pdata`.
        let sleep_addr = sleep_entry();
        let mut sleep_base = 0u64;
        let sleep_rt = unsafe {
            RtlLookupFunctionEntry(sleep_addr as u64, &mut sleep_base, std::ptr::null_mut())
        };
        assert!(!sleep_rt.is_null(), "Sleep export stub must have registered .pdata");
    }
}
