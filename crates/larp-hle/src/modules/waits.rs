//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
#![allow(non_snake_case)]

use std::cell::{Cell, OnceCell};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize};
use std::time::{Duration, Instant};

use larp_titledb::BuildId;
use larp_titledb::rvadb::hle::loadwait as lw;
use larp_titledb::rvadb::hle::waits::MIXER_PACER_RET;

use crate::{HleExport, HleModule, runtime};

#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const c_void,
        compare_address: *const c_void,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32;
    fn WakeByAddressAll(address: *const c_void);
}

// ---------------------------------------------------------------------------
// `C-01` (`02-larpcity 754c6831a` `#1688`, reconciled with `apu.rs:483`):
// Reserves 3 Pro Audio MMCSS slots for idle (<5% CPU) title audio-clock
// threads so job workers sleeping 1-2 ms cannot exhaust every MMCSS slot.
// ---------------------------------------------------------------------------

const PACER_SAMPLE_AT: u32 = 100;
const PACER_PROMOTE_AT: u32 = 600;
const PACER_MAX_BUSY_PERCENT: u64 = 30;
const RESERVED_PACER_PLACES: u32 = 3;
const IDLE_PACER_BUSY_PERCENT: u64 = 5;

static PACERS: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PacerPlaces {
    most: u32,
    open: u32,
}

impl PacerPlaces {
    fn admits(self, taken: u32, busy: u64) -> bool {
        let cap = if taken < self.open {
            PACER_MAX_BUSY_PERCENT
        } else {
            IDLE_PACER_BUSY_PERCENT
        };
        taken < self.most && busy < cap
    }
}

fn pacer_places_for(apu_mmcss_on: bool, logical_cpus: usize) -> PacerPlaces {
    let open = super::apu::open_pacer_cap_for_apu(apu_mmcss_on, logical_cpus);
    PacerPlaces {
        most: open + RESERVED_PACER_PLACES,
        open,
    }
}

fn pacer_places() -> PacerPlaces {
    static PLACES: OnceLock<PacerPlaces> = OnceLock::new();
    *PLACES.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        pacer_places_for(super::apu::apu_mmcss_enabled(), cpus)
    })
}

struct PacerPlace(&'static AtomicU32);

impl PacerPlace {
    fn take(counter: &'static AtomicU32, places: PacerPlaces, busy: u64) -> Option<Self> {
        counter
            .fetch_update(Relaxed, Relaxed, |n| places.admits(n, busy).then_some(n + 1))
            .ok()
            .map(|_| Self(counter))
    }
}

impl Drop for PacerPlace {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

fn thread_cpu_100ns() -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let mut create = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut exit = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut kernel = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut user = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    // SAFETY: queries the calling thread's own CPU times into live stack structs.
    let ok = unsafe {
        GetThreadTimes(GetCurrentThread(), &mut create, &mut exit, &mut kernel, &mut user)
    };
    if ok == 0 {
        return None;
    }
    let ft = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    Some(ft(kernel).saturating_add(ft(user)))
}

#[derive(Clone, Copy)]
struct PacerState {
    streak: u32,
    done: bool,
    sample_at: Option<(Instant, u64)>,
}

thread_local! {
    static PACER_STATE: Cell<PacerState> = const {
        Cell::new(PacerState { streak: 0, done: false, sample_at: None })
    };
    static PACER_HOLD: OnceCell<(PacerPlace, super::audio::scheduling::AudioClass)> =
        const { OnceCell::new() };
}

fn observe_pacer(ms: u32) {
    if ms != 1 && ms != 2 {
        return;
    }
    let promote = PACER_STATE.with(|cell| {
        let mut st = cell.get();
        if st.done {
            return None;
        }
        st.streak = st.streak.saturating_add(1);
        let result = if st.streak == PACER_SAMPLE_AT {
            if let Some(cpu) = thread_cpu_100ns() {
                st.sample_at = Some((Instant::now(), cpu));
            }
            None
        } else if st.streak == PACER_PROMOTE_AT {
            st.done = true;
            if let (Some((t0, cpu0)), Some(cpu1)) = (st.sample_at.take(), thread_cpu_100ns()) {
                let wall_100ns = u64::try_from(t0.elapsed().as_nanos() / 100).unwrap_or(u64::MAX).max(1);
                let busy = cpu1.saturating_sub(cpu0).saturating_mul(100) / wall_100ns;
                Some(busy.min(100))
            } else {
                None
            }
        } else {
            None
        };
        cell.set(st);
        result
    });
    let Some(busy) = promote else {
        return;
    };
    let places = pacer_places();
    let Some(slot) = PacerPlace::take(&PACERS, places, busy) else {
        tracing::debug!(
            busy_percent = busy,
            taken = PACERS.load(Relaxed),
            open = places.open,
            most = places.most,
            "waits: short-sleep thread skipped Pro Audio slot (C-01)"
        );
        return;
    };
    let Some(class) = super::audio::scheduling::AudioClass::pro_audio() else {
        drop(slot);
        return;
    };
    let _ = PACER_HOLD.with(|hold| hold.set((slot, class)));
    tracing::info!(
        busy_percent = busy,
        open = places.open,
        most = places.most,
        "waits: title audio-clock pacer joined Pro Audio (C-01)"
    );
}

// ---------------------------------------------------------------------------
// `W37-B05` (`02-larpcity 33533944a` `#1719`):
// Loading-screen `Sleep(1|2)` tick handover via return-address match
// (`0` binary patches, `bench_ipc` neutral, zero new env flags).
// ---------------------------------------------------------------------------

trait HandOverCount {
    fn get(&self) -> u32;
    fn tell(&self, count: u32);
    fn sleep_while(&self, seen: u32);
}

struct HandOver<C> {
    posted: C,
    looked: C,
    main_saw: AtomicU32,
    render_saw: AtomicU32,
}

impl<C: HandOverCount> HandOver<C> {
    fn main_sleeps(&self, new_tick: bool) -> bool {
        if new_tick {
            self.main_saw.store(self.looked.get(), Relaxed);
            self.posted.tell(self.posted.get().wrapping_add(1));
        }
        hand_over_sleep(&self.looked, &self.main_saw)
    }

    fn render_sleeps(&self) -> bool {
        self.render_looked();
        hand_over_sleep(&self.posted, &self.render_saw)
    }

    fn render_looked(&self) {
        let saw = self.render_saw.load(Relaxed);
        if self.looked.get() != saw {
            self.looked.tell(saw);
        }
    }
}

fn hand_over_sleep<C: HandOverCount>(on: &C, saw: &AtomicU32) -> bool {
    let before = saw.load(Relaxed);
    on.sleep_while(before);
    let now = on.get();
    saw.store(now, Relaxed);
    now != before
}

struct SleptCount {
    count: AtomicU32,
    ms: u32,
}

impl HandOverCount for SleptCount {
    fn get(&self) -> u32 {
        self.count.load(Acquire)
    }

    fn tell(&self, count: u32) {
        self.count.store(count, Release);
        // SAFETY: `self.count` is a live static atomic key; WakeByAddressAll only uses its address.
        unsafe { WakeByAddressAll(self.count.as_ptr().cast()) };
    }

    fn sleep_while(&self, seen: u32) {
        use windows_sys::Win32::Foundation::{ERROR_TIMEOUT, GetLastError, SetLastError};
        use windows_sys::Win32::System::Threading::Sleep;
        // SAFETY: both pointers refer to live 4-byte values for the duration of the wait; last error preserved.
        unsafe {
            let error = GetLastError();
            let ended = WaitOnAddress(
                self.count.as_ptr().cast(),
                (&raw const seen).cast(),
                std::mem::size_of::<u32>(),
                self.ms,
            ) != 0;
            if !ended && GetLastError() != ERROR_TIMEOUT {
                Sleep(self.ms);
            }
            SetLastError(error);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadSide {
    Main,
    Render,
}

fn load_side(place: usize, ms: u32) -> Option<LoadSide> {
    match (place, ms) {
        (lw::MAIN_SLEEPS, 1) => Some(LoadSide::Main),
        (lw::RENDER_SLEEPS, 2) => Some(LoadSide::Render),
        _ => None,
    }
}

struct Seat(AtomicBool);
struct Seated<'a>(&'a Seat);

impl Seat {
    fn take(&self) -> Option<Seated<'_>> {
        // Only construct the drop guard on CAS success so a losing sleeper never releases the winner's seat.
        self.0
            .compare_exchange(false, true, Acquire, Relaxed)
            .ok()
            .map(|_| Seated(self))
    }
}

impl Drop for Seated<'_> {
    fn drop(&mut self) {
        self.0.0.store(false, Release);
    }
}

struct LoadStand {
    up: AtomicBool,
    since: Mutex<Option<Instant>>,
    main_sleeps: AtomicU64,
    main_slept_us: AtomicU64,
    ended_early: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LoadStood {
    long: Duration,
    main_sleeps: u64,
    main_slept: Duration,
    ended_early: u64,
}

impl LoadStand {
    const fn new() -> Self {
        Self {
            up: AtomicBool::new(false),
            since: Mutex::new(None),
            main_sleeps: AtomicU64::new(0),
            main_slept_us: AtomicU64::new(0),
            ended_early: AtomicU64::new(0),
        }
    }

    fn slept(&self, side: LoadSide, began: Instant, ended: Instant, early: bool) {
        if !self.up.load(Relaxed) {
            let mut since = self.since.lock().unwrap_or_else(|e| e.into_inner());
            if since.is_none() {
                *since = Some(began);
                self.main_sleeps.store(0, Relaxed);
                self.main_slept_us.store(0, Relaxed);
                self.ended_early.store(0, Relaxed);
                self.up.store(true, Relaxed);
            }
        }
        if side == LoadSide::Main {
            self.main_sleeps.fetch_add(1, Relaxed);
            self.main_slept_us
                .fetch_add(ended.duration_since(began).as_micros() as u64, Relaxed);
        }
        self.ended_early.fetch_add(u64::from(early), Relaxed);
    }

    fn over(&self, now: Instant) -> Option<LoadStood> {
        let since = self.since.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        self.up.store(false, Relaxed);
        Some(LoadStood {
            long: now.duration_since(since),
            main_sleeps: self.main_sleeps.load(Relaxed),
            main_slept: Duration::from_micros(self.main_slept_us.load(Relaxed)),
            ended_early: self.ended_early.load(Relaxed),
        })
    }
}

static LOAD_HAND_OVER: HandOver<SleptCount> = HandOver {
    posted: SleptCount { count: AtomicU32::new(0), ms: 2 },
    looked: SleptCount { count: AtomicU32::new(0), ms: 1 },
    main_saw: AtomicU32::new(0),
    render_saw: AtomicU32::new(0),
};
static LOAD_SEATS: [Seat; 2] = [const { Seat(AtomicBool::new(false)) }; 2];
static LOAD_STAND: LoadStand = LoadStand::new();
static LOAD_IMAGE: AtomicUsize = AtomicUsize::new(0);

fn other_loadwait_code(at: impl Fn(usize, usize) -> Vec<u8>) -> Option<usize> {
    lw::CODE
        .iter()
        .find(|(place, code)| at(*place, code.len()) != *code)
        .map(|(place, _)| *place)
}

fn loadwait_should_arm(blake3_hex: &str, bench_ipc_active: bool) -> bool {
    !bench_ipc_active && BuildId::RETAIL_1_0_2_1.matches_hex(blake3_hex)
}

/// Arms read-only loading-screen `Sleep(1|2)` tick handover for retail `1.0.2.1`
/// (`0` binary patches). Strictly a no-op when `bench_ipc_active == true`.
///
/// # Safety
/// `base` is the mapped title image, which stays live for the process lifetime.
pub unsafe fn install_loadwait(blake3_hex: &str, base: usize, bench_ipc_active: bool) {
    if !loadwait_should_arm(blake3_hex, bench_ipc_active) || base == 0 {
        return;
    }
    // SAFETY: retail `1.0.2.1` mapped image verified by BLAKE3 digest.
    let read = |place: usize, len: usize| unsafe {
        std::slice::from_raw_parts(base.wrapping_add(place) as *const u8, len)
    }
    .to_vec();
    if let Some(place) = other_loadwait_code(read) {
        tracing::warn!(
            rva = format_args!("{place:#x}"),
            "loading: tick handover skipped (unexpected code bytes)"
        );
        return;
    }
    LOAD_IMAGE.store(base, Release);
    tracing::info!(
        "loading: return-address Sleep(1|2) tick handover armed (W37-B05, 0 binary patches)"
    );
}

fn loadwait_screen() -> u32 {
    match LOAD_IMAGE.load(Acquire) {
        0 => 0,
        // SAFETY: aligned word inside the verified retail image (`install_loadwait`).
        base => unsafe { (base.wrapping_add(lw::SCREEN) as *const u32).read_volatile() },
    }
}

#[cold]
fn say_load_over() {
    if let Some(stood) = LOAD_STAND.over(Instant::now())
        && stood.long >= Duration::from_secs(1)
        && stood.main_sleeps > 0
    {
        tracing::info!(
            seconds = format_args!("{:.1}", stood.long.as_secs_f64()),
            main_thread_slept_s = format_args!("{:.2}", stood.main_slept.as_secs_f64()),
            in_sleeps = stood.main_sleeps,
            ended_early = stood.ended_early,
            "loading: the title's loading screen is gone (W37-B05)"
        );
    }
}

fn loadwait_sleeps(place: usize, ms: u32) -> bool {
    if crate::bench_ipc::is_active() || LOAD_IMAGE.load(Acquire) == 0 {
        return false;
    }
    let side = load_side(place, ms);
    if side.is_none() && !LOAD_STAND.up.load(Relaxed) {
        return false;
    }
    if loadwait_screen() == 0 {
        if LOAD_STAND.up.load(Relaxed) {
            say_load_over();
        }
        return false;
    }
    let Some(side) = side else {
        return false;
    };
    let base = LOAD_IMAGE.load(Acquire);
    let Some(_seat) = LOAD_SEATS[side as usize].take() else {
        return false;
    };
    let began = Instant::now();
    let early = if side == LoadSide::Render {
        LOAD_HAND_OVER.render_sleeps()
    } else {
        static LAST_TICK: AtomicU64 = AtomicU64::new(0);
        // SAFETY: aligned word inside the verified retail image (`install_loadwait`).
        let tick = unsafe { (base.wrapping_add(lw::TICK) as *const u64).read_volatile() };
        LOAD_HAND_OVER.main_sleeps(LAST_TICK.swap(tick, Relaxed) != tick)
    };
    LOAD_STAND.slept(side, began, Instant::now(), early);
    true
}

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
    if crate::tequila_retail::FasterStartup::maybe_spin_poll(place, ms) {
        return;
    }
    if loadwait_sleeps(place, ms) {
        return;
    }
    if place != 0 {
        observe_pacer(ms);
    }
    // SAFETY: plain wait.
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if place == MIXER_PACER_RET {
            super::audio::scheduling::mixer_pacer();
        }
        if ms == 1 && sleep_half_ms() {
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

    #[test]
    fn loadwait_displacements_signatures_and_bench_neutrality() {
        let leads_to = |idx: usize, from: usize| {
            let (place, bytes) = lw::CODE[idx];
            let by = i32::from_le_bytes(bytes[from..from + 4].try_into().unwrap());
            (place + from + 4).wrapping_add_signed(by as isize)
        };
        assert_eq!(leads_to(0, 3), lw::TICK);
        assert_eq!(leads_to(3, 2), lw::SCREEN);
        assert_eq!(lw::CODE[1].0 + 19, lw::MAIN_SLEEPS);
        assert_eq!(lw::CODE[2].0 + 10, lw::RENDER_SLEEPS);
        assert_eq!(leads_to(1, 15), leads_to(2, 6));

        assert!(loadwait_should_arm(larp_titledb::RETAIL_1_0_2_1_BLAKE3, false));
        assert!(!loadwait_should_arm(larp_titledb::RETAIL_1_0_2_1_BLAKE3, true));
        assert!(!loadwait_should_arm("00", false));

        assert_eq!(load_side(lw::MAIN_SLEEPS, 1), Some(LoadSide::Main));
        assert_eq!(load_side(lw::RENDER_SLEEPS, 2), Some(LoadSide::Render));
        assert_eq!(load_side(lw::MAIN_SLEEPS, 2), None);
        assert_eq!(load_side(lw::RENDER_SLEEPS, 1), None);

        let title = |place: usize, _: usize| {
            lw::CODE.iter().find(|c| c.0 == place).unwrap().1.to_vec()
        };
        assert_eq!(other_loadwait_code(title), None);
        let first_place = lw::CODE[0].0;
        let bad = |place: usize, len: usize| {
            let mut b = title(place, len);
            if place == first_place {
                b[0] ^= 1;
            }
            b
        };
        assert_eq!(other_loadwait_code(bad), Some(first_place));
    }

    #[test]
    fn loadwait_seat_and_counted_handover_prevent_double_release_and_spin() {
        let seat = Seat(AtomicBool::new(false));
        let first = seat.take().expect("free");
        assert!(seat.take().is_none());
        assert!(seat.take().is_none());
        drop(first);
        assert!(seat.take().is_some());

        #[derive(Default)]
        struct FakeCount {
            count: Cell<u32>,
            slept: Cell<u32>,
            told: Cell<u32>,
        }
        impl HandOverCount for FakeCount {
            fn get(&self) -> u32 { self.count.get() }
            fn tell(&self, count: u32) {
                self.count.set(count);
                self.told.set(self.told.get() + 1);
            }
            fn sleep_while(&self, seen: u32) {
                if self.count.get() == seen {
                    self.slept.set(self.slept.get() + 1);
                }
            }
        }
        let ho = HandOver {
            posted: FakeCount::default(),
            looked: FakeCount::default(),
            main_saw: AtomicU32::new(0),
            render_saw: AtomicU32::new(0),
        };
        // Main posts tick 1 -> render wakes once without sleeping.
        assert!(!ho.main_sleeps(true));
        assert_eq!(ho.posted.get(), 1);
        assert_eq!(ho.main_saw.load(Relaxed), 0);
        assert!(ho.render_sleeps());
        assert_eq!(ho.posted.slept.get(), 0);
        // Second render sleep sees no new tick -> sleeps full timeout.
        assert!(!ho.render_sleeps());
        assert_eq!(ho.posted.slept.get(), 1);
        assert_eq!(ho.looked.get(), 1);
        // Main sees render looked -> wakes early once.
        assert!(ho.main_sleeps(false));
        assert_eq!(ho.looked.slept.get(), 1);
    }

    #[test]
    fn pacer_slots_reserve_three_for_idle_audio_clocks_and_reconcile_apu_cap() {
        static TAKEN: AtomicU32 = AtomicU32::new(0);
        let default_places = pacer_places_for(false, 24);
        assert_eq!(default_places, PacerPlaces { most: 6, open: 3 });

        let capped_16t = pacer_places_for(true, 16);
        assert_eq!(capped_16t, PacerPlaces { most: 5, open: 2 });

        let busy_shares = [0, 8, 1, 0, 0, 23, 22, 24, 19, 21];
        let held = busy_shares.map(|busy| PacerPlace::take(&TAKEN, default_places, busy));
        let admitted: Vec<u64> = busy_shares
            .into_iter()
            .zip(&held)
            .filter(|(_, p)| p.is_some())
            .map(|(b, _)| b)
            .collect();
        assert_eq!(admitted, [0, 8, 1, 0, 0]);
        assert_eq!(TAKEN.load(Relaxed), 5);
        drop(held);
        assert_eq!(TAKEN.load(Relaxed), 0);

        assert!(default_places.admits(2, 29) && !default_places.admits(2, 30));
        assert!(default_places.admits(3, 4) && !default_places.admits(3, 5));
        assert!(default_places.admits(5, 0) && !default_places.admits(6, 0));
    }
}
