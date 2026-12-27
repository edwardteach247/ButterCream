//! Ported from `108-karma` (`90318a8`, `crates/larp-gpu/src/karma_awake.rs`, GPL-3.0-or-later)
//! and `recompdev/tequila v0.6.0` (`accf5105`, `cardawake.rs`, GPL-3.0).
//!
//! Keeps the card awake while the title draws next to nothing.
//!
//! Behind its pause menu, on the black screen between two scenes and while a
//! save loads, the title gives the card a few draws a frame. The driver takes
//! the clocks down within half a second and brings them back 200 to 300 ms
//! after the load does (RTX 4080 SUPER, 2026-12-23: the core from 2,745 to
//! 800 MHz and then to 210, the memory from 11,501 to 5,001 and then to 405).
//! The first four or five frames behind every menu took 40 to 57 ms for it and
//! not 22, the first ones behind a black screen up to 96.
//!
//! NVIDIA's low latency mode has a switch that keeps the card at its highest
//! performance state whatever the load, the "boost" of Reflex, and it does not
//! depend on the mode itself. While frames are that light this module sets
//! [`boost_requested`] so `crate::reflex` can lend boost to Reflex `On` without
//! overwriting the user's mode, and takes it back once the world draws again.
//!
//! The boost holds the memory's clock, and the core's only as far as there is
//! something to do: the menu's 77 draws a frame keep it at 2,000 MHz, a black
//! screen's three let it fall to 780. There the card is given something to do
//! ([`Load`]): one group of threads that counts, on a compute queue of its own,
//! which the title's work does not wait for.
//!
//! Not forever: whoever leaves the game in its menu has an idle card again
//! after [`MOST`], and nothing counts for longer than [`MOST_DARK`].
//! `LARP_CARD_AWAKE=0` (or legacy `KARMA_CARD_AWAKE=0`) turns all of it off,
//! `boost` only the counting, `load` only the Reflex boost request.
//!
//! Wired live in:
//! - `host.rs`: `crate::karma_awake::frame(draws_delta);`
//! - `reflex.rs`: lend boost when `wanted == Mode::On as u8 && crate::karma_awake::boost_requested()`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_SHADER_BYTECODE,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue,
    ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12Resource,
    ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// A frame of fewer draws is a light one: the title's menus have 3 to 80, its
/// world thousands.
const LIGHT: u64 = 500;
/// So many light frames in a row begin a light stretch. A single one is the
/// frame without a picture between two shots of a cutscene, and the clocks
/// only fall some tenths of a second into it.
const BEGINS: u32 = 4;
/// The frames have to be heavy for this long before the card is let go.
const ENDS: Duration = Duration::from_millis(1500);
/// How long one stretch keeps the card awake at most.
const MOST: Duration = Duration::from_secs(180);
/// A frame of fewer draws leaves the card nothing to do: a black screen has 3
/// to 11, a loading screen not many more.
const DARK: u64 = 30;
/// How long one stretch is given something to do at most.
const MOST_DARK: Duration = Duration::from_secs(60);

/// Mirrors whether [`frame`] currently asks `crate::reflex` to lend boost.
static BOOST_REQUESTED: AtomicBool = AtomicBool::new(false);
/// Stage 0 counters: Reflex boost-hold activations and dark-screen compute keep-alives.
static BOOST_HOLDS: AtomicU64 = AtomicU64::new(0);
static DARK_LOADS: AtomicU64 = AtomicU64::new(0);

fn update_boost_hold(flag: &AtomicBool, holds: &AtomicU64, want: bool) -> Option<u64> {
    let prev = flag.swap(want, Relaxed);
    (want && !prev).then(|| holds.fetch_add(1, Relaxed) + 1)
}

/// True while light menu/loading frames want Reflex boost held active.
#[inline]
pub(crate) fn boost_requested() -> bool {
    BOOST_REQUESTED.load(Relaxed)
}

struct Watch {
    /// True once at least one heavy (in-world, `draws >= LIGHT`) frame has been seen.
    saw_heavy: bool,
    /// The light frames in a row, and those with almost nothing drawn (`< DARK`).
    light: u32,
    dark: u32,
    /// When the light stretch began, and the heavy one after it.
    since: Option<Instant>,
    heavy: Option<Instant>,
    awake: bool,
}

impl Watch {
    const fn new() -> Self {
        Self { saw_heavy: false, light: 0, dark: 0, since: None, heavy: None, awake: false }
    }

    /// A frame of `draws` was presented at `now`: whether the card is to be
    /// kept awake from here on.
    fn frame(&mut self, draws: u64, now: Instant) -> bool {
        if draws >= LIGHT {
            self.saw_heavy = true;
        }
        if !self.saw_heavy {
            self.light = 0;
            self.dark = 0;
            self.since = None;
            self.awake = false;
            return false;
        }
        self.dark = if draws < DARK { self.dark.saturating_add(1) } else { 0 };
        if draws < LIGHT {
            self.heavy = None;
            self.light = self.light.saturating_add(1);
            let since = *self.since.get_or_insert(now);
            self.awake = (self.awake || self.light >= BEGINS) && now.duration_since(since) < MOST;
        } else {
            self.light = 0;
            if now.duration_since(*self.heavy.get_or_insert(now)) >= ENDS {
                (self.awake, self.since) = (false, None);
            }
        }
        self.awake
    }

    /// Whether [`BEGINS`] consecutive dark frames leave an awake card with
    /// nothing to do (ignoring single empty frames between cutscene shots).
    fn dark(&self, now: Instant) -> bool {
        self.awake
            && self.dark >= BEGINS
            && self.since.is_some_and(|since| now.duration_since(since) < MOST_DARK)
    }
}

/// Adaptive cancellable compute slice size (`20-tequila 400c8151`, GPL-3.0):
/// aims for ~1.3 ms per dispatch so the graphics queue never blocks behind a
/// long 8–42 ms dark-screen keep-alive when the world resumes.
const AIM_US: u64 = 1_300;
const FIRST_ROUNDS: u32 = 16_000;
const LEAST_ROUNDS: u32 = 2_000;
const MOST_ROUNDS: u32 = 125_000;
/// Maximum dark-frame hold window for the background worker without a refresh.
const FRAME_HOLD: Duration = Duration::from_millis(250);

fn fitted_rounds(rounds: u32, took_us: u64) -> u32 {
    let ceiling = u64::from(rounds.saturating_mul(2).min(MOST_ROUNDS));
    (u64::from(rounds).saturating_mul(AIM_US) / took_us.max(1))
        .clamp(u64::from(LEAST_ROUNDS), ceiling) as u32
}

/// One group that only counts. Its sum goes to a buffer nobody reads, so that
/// no compiler leaves it out.
const COUNTS: &str = r"
cbuffer Params : register(b0) { uint rounds; };
RWByteAddressBuffer sums : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint x = at.x;
    [loop] for (uint i = 0; i < rounds; i++) x = x * 1664525u + 1013904223u;
    sums.Store(at.x * 4, x);
}
";

/// Something to do for a card that would fall asleep: [`COUNTS`], dispatched
/// in short adaptive ~1.3 ms slices on a dedicated compute queue.
struct Load {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    event: *mut std::ffi::c_void,
    sent: u64,
    rounds: u32,
    _kept: (ID3D12RootSignature, ID3D12PipelineState, ID3D12Resource),
}

// SAFETY: D3D12 objects and the auto-reset event handle are owned by the single `larp-cardawake` worker.
unsafe impl Send for Load {}

impl Drop for Load {
    fn drop(&mut self) {
        if !self.event.is_null() {
            // SAFETY: handle created by `CreateEventW` in `Load::new`.
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(windows::Win32::Foundation::HANDLE(
                    self.event,
                ));
            }
        }
    }
}

impl Load {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let code = crate::host::compile(COUNTS, windows::core::s!("main"), windows::core::s!("cs_5_0"))?;
        let root = crate::host::root_signature_from_params(
            device,
            &[
                crate::host::root_param_constants(0, 1),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            ],
        )?;
        // SAFETY: plain creation; descriptions borrow live locals, and all referenced objects stay in `_kept`.
        unsafe {
            let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            let mut sums: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 256,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut sums,
            )?;
            let sums = sums.ok_or_else(windows::core::Error::empty)?;
            let kind = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, &pso)?;
            list.Close()?;
            let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None)?;
            Ok(Self {
                queue,
                allocator,
                list,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: event.0,
                sent: 0,
                rounds: FIRST_ROUNDS,
                _kept: (root, pso, sums),
            })
        }
    }

    /// Runs one adaptive ~1.3 ms slice synchronously on the `larp-cardawake` worker thread.
    fn run_slice(&mut self) -> windows::core::Result<()> {
        let (root, pso, sums) = &self._kept;
        let started = Instant::now();
        // SAFETY: prior submission finished (waited below), and all objects outlive `self`.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, pso)?;
            self.list.SetComputeRootSignature(root);
            self.list.SetComputeRoot32BitConstant(0, self.rounds, 0);
            self.list.SetComputeRootUnorderedAccessView(1, sums.GetGPUVirtualAddress());
            self.list.Dispatch(1, 1, 1);
            self.list.Close()?;
            let cmd: ID3D12CommandList = self.list.cast()?;
            self.queue.ExecuteCommandLists(&[Some(cmd)]);
            self.sent += 1;
            self.queue.Signal(&self.fence, self.sent)?;
            if self.fence.GetCompletedValue() < self.sent {
                let ev = windows::Win32::Foundation::HANDLE(self.event);
                self.fence.SetEventOnCompletion(self.sent, ev)?;
                windows::Win32::System::Threading::WaitForSingleObject(ev, 100);
            }
        }
        let took_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        self.rounds = fitted_rounds(self.rounds, took_us);
        Ok(())
    }
}

struct AwakeSignal {
    want: bool,
    until: Option<Instant>,
}

struct AwakeWorker {
    state: Mutex<AwakeSignal>,
    wake: Condvar,
}

impl AwakeWorker {
    const fn new() -> Self {
        Self {
            state: Mutex::new(AwakeSignal { want: false, until: None }),
            wake: Condvar::new(),
        }
    }

    fn update(&self, active: bool, now: Instant) {
        let mut s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let prev = s.want;
        s.want = active;
        s.until = active.then_some(now + FRAME_HOLD);
        if active && !prev {
            self.wake.notify_one();
        }
    }

    fn keep_going(&self, now: Instant) -> bool {
        let s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        s.want && s.until.is_some_and(|u| now < u)
    }

    fn wait_until_wanted(&self) {
        let mut s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if s.want && s.until.is_some_and(|u| Instant::now() < u) {
                return;
            }
            s.want = false;
            s = self.wake.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

static WORKER: AwakeWorker = AwakeWorker::new();

fn start_worker() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("larp-cardawake".into()).spawn(|| {
            let mut load: Option<Load> = None;
            loop {
                WORKER.wait_until_wanted();
                if load.is_none() {
                    let Some(host) = crate::host::host() else {
                        WORKER.update(false, Instant::now());
                        continue;
                    };
                    match Load::new(&host.device) {
                        Ok(l) => load = Some(l),
                        Err(e) => {
                            tracing::warn!(error = %e, "the card is given nothing to do on black screens");
                            return;
                        }
                    }
                }
                if let Some(l) = load.as_mut() {
                    l.rounds = l.rounds.min(FIRST_ROUNDS);
                    while WORKER.keep_going(Instant::now()) {
                        match l.run_slice() {
                            Ok(()) => {
                                let loads = DARK_LOADS.fetch_add(1, Relaxed) + 1;
                                if loads <= 8 || loads.is_multiple_of(256) {
                                    tracing::info!(
                                        cardawake_dark_loads = loads,
                                        rounds = l.rounds,
                                        "cardawake: dispatched cancellable dark-screen keep-alive slice"
                                    );
                                }
                            }
                            Err(e) => {
                                tracing::warn!(error = %e, "the card is given nothing more to do on black screens");
                                return;
                            }
                        }
                    }
                }
            }
        });
    });
}

fn update_load(dark: bool, now: Instant) {
    if dark {
        start_worker();
    }
    WORKER.update(dark, now);
}

/// `LARP_CARD_AWAKE` (or legacy `KARMA_CARD_AWAKE`): whether the driver's boost
/// is asked for, and whether the card is given something to do. Both by default.
fn parts() -> (bool, bool) {
    static PARTS: OnceLock<(bool, bool)> = OnceLock::new();
    *PARTS.get_or_init(|| {
        let raw = std::env::var("LARP_CARD_AWAKE")
            .or_else(|_| std::env::var("KARMA_CARD_AWAKE"))
            .unwrap_or_default();
        let (boost, load) = parse(&raw);
        tracing::info!(boost, load, "the card stays awake behind menus and black screens (LARP_CARD_AWAKE)");
        (boost, load)
    })
}

fn parse(value: &str) -> (bool, bool) {
    match value.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => (false, false),
        "boost" => (true, false),
        "load" => (false, true),
        _ => (true, true),
    }
}

/// At every present: how many draws its frame had.
pub(crate) fn frame(draws: u64) {
    static WATCH: Mutex<Watch> = Mutex::new(Watch::new());
    let (boost, load) = parts();
    if !boost && !load {
        BOOST_REQUESTED.store(false, Relaxed);
        return;
    }
    let now = Instant::now();
    let (awake, dark) = {
        let mut watch = WATCH.lock().unwrap_or_else(PoisonError::into_inner);
        (watch.frame(draws, now), watch.dark(now))
    };
    if let Some(holds) = update_boost_hold(&BOOST_REQUESTED, &BOOST_HOLDS, boost && awake)
        && (holds <= 16 || holds.is_multiple_of(64))
    {
        tracing::info!(
            draws,
            cardawake_boost_holds = holds,
            "cardawake: holding Reflex boost across light menu/loading frames"
        );
    }
    if load {
        update_load(dark, now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames of `draws` for `ms` at 60 a second: what the last one says.
    fn play(w: &mut Watch, at: &mut Instant, draws: u64, ms: u64) -> bool {
        let end = *at + Duration::from_millis(ms);
        let mut awake = w.awake;
        while *at < end {
            awake = w.frame(draws, *at);
            *at += Duration::from_micros(16_667);
        }
        awake
    }

    #[test]
    fn a_menu_keeps_the_card_awake_and_the_world_lets_it_go() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        assert!(!play(&mut w, &mut at, 6000, 5000));
        assert!(play(&mut w, &mut at, 77, 100), "before the clocks have fallen");
        assert!(play(&mut w, &mut at, 77, 20_000));
        assert!(play(&mut w, &mut at, 6000, 1000), "still while the clocks come back");
        assert!(!play(&mut w, &mut at, 6000, 1000));
        // The next one begins anew.
        assert!(play(&mut w, &mut at, 3, 2100));
    }

    #[test]
    fn one_empty_frame_between_two_shots_changes_nothing() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        for _ in 0..20 {
            assert!(!play(&mut w, &mut at, 9000, 700));
            assert!(!play(&mut w, &mut at, 0, 17));
        }
    }

    #[test]
    fn a_game_left_in_its_menu_gets_an_idle_card_and_the_next_menu_an_awake_one() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        assert!(!play(&mut w, &mut at, 6000, 1000));
        assert!(play(&mut w, &mut at, 77, 179_000));
        assert!(!play(&mut w, &mut at, 77, 2000));
        assert!(!play(&mut w, &mut at, 77, 600_000));
        assert!(!play(&mut w, &mut at, 6000, 3000));
        assert!(play(&mut w, &mut at, 77, 1000));
    }

    #[test]
    fn boot_dark_frames_before_first_heavy_frame_do_not_trigger_boost() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        assert!(!play(&mut w, &mut at, 0, 5000));
        assert!(!w.dark(at));
        assert!(!play(&mut w, &mut at, 3, 20_000));
        assert!(!w.dark(at));
        assert!(!play(&mut w, &mut at, 77, 1000));
        assert!(!w.awake);
        assert!(!play(&mut w, &mut at, 6000, 100));
        assert!(play(&mut w, &mut at, 3, 1000));
        assert!(w.dark(at));
    }

    #[test]
    fn only_a_black_screen_is_given_something_to_do_and_not_for_ever() {
        let (mut w, mut at) = (Watch::new(), Instant::now());
        play(&mut w, &mut at, 6000, 1000);
        assert!(!w.dark(at));
        play(&mut w, &mut at, 77, 1000);
        assert!(!w.dark(at), "the menu has its own work");
        // Single dark frame between shots does not start compute keep-alive.
        play(&mut w, &mut at, 3, 17);
        assert!(!w.dark(at));
        play(&mut w, &mut at, 3, 2000);
        assert!(w.dark(at));
        play(&mut w, &mut at, 3, 60_000);
        assert!(!w.dark(at) && w.awake);
        assert_eq!(fitted_rounds(100_000, 100), MOST_ROUNDS);
        assert_eq!(fitted_rounds(16_000, 100_000), LEAST_ROUNDS);
    }

    #[test]
    fn each_part_can_be_had_alone() {
        for (value, parts) in [
            ("", (true, true)),
            ("1", (true, true)),
            ("0", (false, false)),
            ("Off", (false, false)),
            (" boost ", (true, false)),
            ("load", (false, true)),
        ] {
            assert_eq!(parse(value), parts, "{value}");
        }
    }

    #[test]
    fn boost_hold_counter_counts_rising_edges_only() {
        let flag = AtomicBool::new(false);
        let holds = AtomicU64::new(0);
        assert_eq!(update_boost_hold(&flag, &holds, false), None);
        assert_eq!(update_boost_hold(&flag, &holds, true), Some(1));
        assert_eq!(update_boost_hold(&flag, &holds, true), None);
        assert_eq!(update_boost_hold(&flag, &holds, false), None);
        assert_eq!(update_boost_hold(&flag, &holds, true), Some(2));
        assert_eq!(holds.load(Relaxed), 2);
    }

    #[test]
    fn count_hlsl_compiles_without_isfinite() {
        assert!(!COUNTS.contains("isfinite("));
        let code = crate::host::compile(COUNTS, windows::core::s!("main"), windows::core::s!("cs_5_0"))
            .expect("karma_awake COUNTS HLSL must compile under cs_5_0");
        assert!(!code.is_empty());
    }

    /// Counts on the PC's own card for 3 s and prints how long one count took.
    #[test]
    #[ignore = "requires a hardware D3D12 adapter"]
    fn a_count_ends_and_is_sent_again() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the default adapter and an out pointer of ours.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.unwrap();
        let mut load = Load::new(&device.unwrap()).unwrap();
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(3) {
            load.run_slice().unwrap();
        }
        println!("{} counts in 3 s", load.sent);
        assert!(load.sent > 20);
    }
}
