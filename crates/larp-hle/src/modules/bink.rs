//! Skipping the title's Bink movies (`LARP_SKIP_BINK`). The title's own
//! Bink DLL stays loaded and opens every movie as before, but a movie that is
//! skipped is put on its last frame before its first one is shown and no
//! frame of it is decoded, so the title's own end-of-movie check ends it at
//! once. Off unless asked for: `1` skips the movies that do not loop (logos,
//! intros), `all` those that loop too (menu backgrounds, which then stay
//! dark). `LARP_SKIP_INTRO=1` skips only the intro, straight to the menu:
//! the title opens its movies from memory, so no name reaches the DLL, and
//! the intro is the first movie, skipped only when its size and length are
//! the intro's ([`INTRO`]); no later movie is skipped.
//!
//! Only the exports a player loop calls on an open movie are wrapped; they
//! all take the movie first and at most three integer or pointer arguments,
//! so a wrapper passes all four argument registers on unchanged. Opening,
//! frame buffers, sound and the decoding threads go straight to the DLL.
//! Each movie is looked at once, on the first of these calls for it, when
//! its looping flag is final (`BinkSetWillLoop` may change it after opening).
//!
//! Imports bound by the loader are wrapped ([`SkipMovies`]): those of the
//! executable and its DLLs at startup (beneath the FidelityFX interposer,
//! which only looks at its own DLL), and those of DLLs the title loads
//! later; a Bink export looked up with `GetProcAddress` is not.
//!
//! Written by C-GDev (fork PR 613, 75fe122c; the idea from XCL PR #1053,
//! code written anew for VIctory's loader), as carried in
//! CuteBooty/victory-8gb and lobomfz/VIctory-xmem (0a4aadf, 25b1a09);
//! the `VICTORY_` switches renamed `LARP_` for this tree.

use std::collections::HashMap;
use std::ffi::{OsStr, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use larp_loader::{ImportResolver, Provenance, Resolution};
use larp_pe::ImportSymbol;

/// Which movies are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off,
    /// Movies that play once.
    NotLooping,
    All,
    /// Only the intro.
    Intro,
}

/// The intro's width, height and frame count; the title's other movies are
/// 1920x1080.
const INTRO: (u32, u32, u32) = (3840, 2160, 450);
/// Whether the first movie has been looked at ([`Mode::Intro`]).
static FIRST_SEEN: AtomicBool = AtomicBool::new(false);

fn parse_mode(value: Option<&OsStr>) -> Mode {
    let Some(value) = value.and_then(OsStr::to_str) else {
        return Mode::Off;
    };
    match value.trim() {
        "" | "0" => Mode::Off,
        "1" => Mode::NotLooping,
        v if v.eq_ignore_ascii_case("all") => Mode::All,
        v => {
            tracing::warn!(
                value = v,
                "LARP_SKIP_BINK: expected 1 or all; not skipping"
            );
            Mode::Off
        }
    }
}

/// The start of the player's movie structure (`HBINK` points at it).
#[repr(C)]
#[allow(dead_code)] // the layout; not every field is read
struct Movie {
    width: u32,
    height: u32,
    frames: u32,
    /// The frame shown now, from 1.
    frame_num: u32,
    last_frame_num: u32,
    frame_rate: u32,
    frame_rate_div: u32,
    read_error: u32,
    open_flags: u32,
}
const _: () = assert!(std::mem::offset_of!(Movie, open_flags) == 0x20);

/// `open_flags`: the movie starts over after its last frame.
const WILL_LOOP: u32 = 0x80;

/// The wrapped exports, in the order of [`WRAPPERS`].
const NAMES: [&str; 9] = [
    "BinkClose",
    "BinkWait",
    "BinkShouldSkip",
    "BinkDoFrame",
    "BinkDoFrameAsync",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkNextFrame",
    "BinkGoto",
];
const CLOSE: usize = 0;
/// `BinkDoFrame` in [`NAMES`].
const DO_FRAME: usize = 3;
/// `BinkDoFrameAsync` / `BinkDoFrameAsyncMulti` / `BinkDoFrameAsyncWait` in [`NAMES`].
const DO_FRAME_ASYNC: usize = 4;
const DO_FRAME_ASYNC_MULTI: usize = 5;
const DO_FRAME_ASYNC_WAIT: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SkipState {
    /// Movie is not skipped; forward all exports normally.
    Play,
    /// Skipped movie awaiting its first title-issued decode call (after the
    /// title registers its YCbCr frame buffers) so frame 0 is decoded cleanly
    /// without a zeroed-buffer green flash or null-buffer AV.
    PendingPrime,
    /// Skipped movie whose async frame-0 decode was forwarded; forward the
    /// matching `BinkDoFrameAsyncWait` once, then mark `Primed`.
    PrimingAsync,
    /// Frame 0 has been decoded (or skipped on a non-decode call) and the
    /// movie is held on its final frame until closed.
    Primed,
}

type Export = extern "system" fn(*mut Movie, usize, usize, usize) -> usize;

const WRAPPERS: [Export; 9] = [
    close,
    wait,
    should_skip,
    do_frame,
    do_frame_async,
    do_frame_async_multi,
    do_frame_async_wait,
    next_frame,
    goto,
];

/// Stage 0 counter: skipped looping Bink polls paced so tight title loops
/// cannot spin at ~10 kHz (`W20A-9`).
static SKIPPED_LOOP_PACED_TICKS: AtomicU64 = AtomicU64::new(0);

/// Clamps a skipped looping movie's pacing interval into `[1 ms, 100 ms]`,
/// defaulting to 30 fps when header rate fields are zero or invalid.
fn loop_frame_interval(frame_rate: u32, frame_rate_div: u32) -> Duration {
    if frame_rate == 0 || frame_rate_div == 0 {
        return Duration::from_millis(33);
    }
    let nanos = (u128::from(frame_rate_div) * 1_000_000_000u128) / u128::from(frame_rate);
    Duration::from_nanos(nanos.clamp(1_000_000, 100_000_000) as u64)
}

#[derive(Clone, Copy, Debug)]
struct MovieEntry {
    state: SkipState,
    looping: bool,
    interval: Duration,
    next_tick: Option<Instant>,
}

/// Computes how long (if at all) to sleep when pacing a skipped looping movie,
/// advancing `next_tick` without oversleeping or starving on the first poll.
fn pace_step(next_tick: &mut Option<Instant>, interval: Duration, now: Instant) -> Option<Duration> {
    match *next_tick {
        None => {
            *next_tick = Some(now + interval);
            None
        }
        Some(target) if now < target => {
            let sleep = target - now;
            *next_tick = Some(target + interval);
            Some(sleep.min(Duration::from_millis(100)))
        }
        Some(_) => {
            *next_tick = Some(now + interval);
            None
        }
    }
}

/// The DLL's own address of each wrapped export (0 until bound).
static ORIGINALS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];
/// The [`Mode`] the wrappers were bound with.
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
/// Open movies seen so far, and their skip/prime/pacing state.
static MOVIES: std::sync::RwLock<Option<HashMap<usize, MovieEntry>>> = std::sync::RwLock::new(None);

/// Original `BinkStartAsyncThread` address (0 until bound) for Tier-2 placement.
static START_ASYNC_THREAD_ORIG: AtomicUsize = AtomicUsize::new(0);

/// Scoped `BinkStartAsyncThread` wrapper: places Bink2 decode threads created
/// during this call onto Tier-2 CCD1/E-cores (`placement::BinkSpawnScope`) so
/// in-world TV/billboard/phone videos never preempt RAGE render recorders.
extern "system" fn start_async_thread(thread_num: i32, thread_param: *const c_void) -> i32 {
    let orig = START_ASYNC_THREAD_ORIG.load(Ordering::Acquire);
    if orig == 0 {
        return 0;
    }
    let _scope = super::placement::BinkSpawnScope::enter();
    // SAFETY: `orig` is the bound `BinkStartAsyncThread(int, const void*) -> int` export.
    let f: extern "system" fn(i32, *const c_void) -> i32 = unsafe { std::mem::transmute(orig) };
    f(thread_num, thread_param)
}

fn is_bink_dll(dll: &str) -> bool {
    dll.get(..4).is_some_and(|start| start.eq_ignore_ascii_case("bink"))
}

fn wrap_start_async_thread(dll: &str, name: &str, address: usize) -> usize {
    if !is_bink_dll(dll) || address == 0 || name != "BinkStartAsyncThread" {
        return address;
    }
    let first = START_ASYNC_THREAD_ORIG.compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(dll, name, "a second Bink DLL: async thread placement skipped");
        return address;
    }
    tracing::info!(dll, "bink: wrapped BinkStartAsyncThread for Tier-2 decode thread placement");
    start_async_thread as *const () as usize
}

/// Limited-range broadcast black (BT.709 Y=16, Cr/Cb=128). Zeroed chroma
/// planes decode to bright green when a movie fails to unpack or is primed
/// before its first decoded frame (`20-tequila 3efb515e`, GPL-3.0-or-later).
const BLACK_Y: u8 = 0x10;
const BLACK_CHROMA: u8 = 0x80;

/// `BINKPLANE`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BinkPlane {
    buffer: usize,
    /// Non-zero when the movie allocates this plane.
    allocate: u32,
    pitch: u32,
}

/// `BINKFRAMEBUFFERS`: up to three sets of Y, Cr, Cb, alpha, and HDR planes.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BinkFrameBuffers {
    sets: u32,
    y_size: [u32; 2],
    chroma_size: [u32; 2],
    _current: u32,
    planes: [[BinkPlane; 5]; 3],
}
const _: () = assert!(std::mem::offset_of!(BinkFrameBuffers, planes) == 0x18);
const _: () = assert!(size_of::<BinkFrameBuffers>() == 0x108);

/// Original `BinkRegisterFrameBuffers` address (0 until bound).
static REGISTER_FRAME_BUFFERS_ORIG: AtomicUsize = AtomicUsize::new(0);

/// Returns validated `(address, byte_len, fill_value)` plane fills for broadcast
/// black initialization, or `None` if movie dimensions, set count, buffer
/// pointer, or pitch fail sanity checks.
///
/// # Safety
/// `movie` and `buffers` must be null or point to readable `Movie` and
/// `BinkFrameBuffers` structs as passed to `BinkRegisterFrameBuffers`.
unsafe fn black_fill_planes(
    movie: *const Movie,
    buffers: *const BinkFrameBuffers,
) -> Option<Vec<(usize, usize, u8)>> {
    if movie.is_null() || buffers.is_null() {
        return None;
    }
    // SAFETY: caller contract; unaligned reads handle arbitrary caller alignment.
    let (movie, given) = unsafe { (movie.read_unaligned(), buffers.read_unaligned()) };
    let near = |actual: u32, wanted: u32| (wanted..=wanted.saturating_add(256)).contains(&actual);
    let half = |size: u32| (size / 2).max(1);
    let valid = (1..=8192).contains(&movie.width)
        && (1..=8192).contains(&movie.height)
        && (1..=given.planes.len() as u32).contains(&given.sets)
        && near(given.y_size[0], movie.width)
        && near(given.y_size[1], movie.height)
        && near(given.chroma_size[0], half(movie.width))
        && near(given.chroma_size[1], half(movie.height));
    if !valid {
        return None;
    }
    let mut out = Vec::new();
    for set in &given.planes[..given.sets as usize] {
        for (plane, [width, height], fill) in [
            (set[0], given.y_size, BLACK_Y),
            (set[1], given.chroma_size, BLACK_CHROMA),
            (set[2], given.chroma_size, BLACK_CHROMA),
        ] {
            if plane.allocate == 0 || plane.buffer == 0 {
                continue;
            }
            // Reject null-page pointers and unexpected row pitches (small planes pad to 256 B).
            let max_pitch = width.saturating_mul(4).max(width.saturating_add(256));
            if plane.buffer < 0x1_0000 || !(width..=max_pitch).contains(&plane.pitch) {
                return None;
            }
            let bytes = (plane.pitch as usize).checked_mul(height as usize)?;
            if bytes == 0 || plane.buffer.checked_add(bytes).is_none() {
                return None;
            }
            out.push((plane.buffer, bytes, fill));
        }
    }
    Some(out)
}

/// Default-ON `BinkRegisterFrameBuffers` wrapper: initializes Y=0x10 and
/// Cr/Cb=0x80 before handing buffers to the Bink DLL so undecoded frames stay
/// black rather than green (`20-tequila 3efb515e`, zero env flags).
extern "system" fn register_frame_buffers(
    movie: *mut Movie,
    buffers: *mut BinkFrameBuffers,
    c: usize,
    d: usize,
) -> usize {
    // SAFETY: validated planes belong to the title for this call and have not been decoded into yet.
    unsafe {
        if let Some(fills) = black_fill_planes(movie, buffers) {
            for (addr, bytes, value) in fills {
                std::ptr::write_bytes(addr as *mut u8, value, bytes);
            }
        }
    }
    let orig = REGISTER_FRAME_BUFFERS_ORIG.load(Ordering::Acquire);
    if orig == 0 {
        return 0;
    }
    // SAFETY: `orig` is the bound `BinkRegisterFrameBuffers` export (2 args; `c`/`d` preserved).
    let f: extern "system" fn(*mut Movie, *mut BinkFrameBuffers, usize, usize) -> usize =
        unsafe { std::mem::transmute(orig) };
    f(movie, buffers, c, d)
}

fn wrap_register_frame_buffers(dll: &str, name: &str, address: usize) -> usize {
    if !is_bink_dll(dll) || address == 0 || name != "BinkRegisterFrameBuffers" {
        return address;
    }
    let first = REGISTER_FRAME_BUFFERS_ORIG.compare_exchange(
        0,
        address,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(dll, name, "a second Bink DLL: broadcast-black fill skipped");
        return address;
    }
    tracing::info!(dll, "bink: wrapped BinkRegisterFrameBuffers for default-ON broadcast-black fill");
    register_frame_buffers as *const () as usize
}

/// The address an import of `dll!name` found at `address` is bound to:
/// always wraps `BinkStartAsyncThread` (Tier-2 decode placement) and
/// `BinkRegisterFrameBuffers` (default-ON broadcast-black fill), plus playback
/// exports when `LARP_SKIP_BINK`/`LARP_SKIP_INTRO` asks for it.
pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
    static FROM_ENV: OnceLock<Mode> = OnceLock::new();
    let mode = *FROM_ENV.get_or_init(|| {
        let mut mode = parse_mode(std::env::var_os("LARP_SKIP_BINK").as_deref());
        if mode == Mode::Off && std::env::var("LARP_SKIP_INTRO").is_ok_and(|v| v.trim() == "1") {
            mode = Mode::Intro;
        }
        if mode != Mode::Off {
            tracing::info!(?mode, "Bink movies are skipped");
        }
        mode
    });
    if name == "BinkStartAsyncThread" {
        return wrap_start_async_thread(dll, name, address);
    }
    if name == "BinkRegisterFrameBuffers" {
        return wrap_register_frame_buffers(dll, name, address);
    }
    wrap_with(mode, dll, name, address)
}

fn wrap_with(mode: Mode, dll: &str, name: &str, address: usize) -> usize {
    let is_bink = dll
        .get(..4)
        .is_some_and(|start| start.eq_ignore_ascii_case("bink"));
    if mode == Mode::Off || !is_bink || address == 0 {
        return address;
    }
    let Some(i) = NAMES.iter().position(|&n| n == name) else {
        return address;
    };
    // One Bink DLL: the wrappers call the first one's exports.
    let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(dll, name, "a second Bink DLL: its movies are not skipped");
        return address;
    }
    MODE.store(mode as u8, Ordering::Relaxed);
    WRAPPERS[i] as usize
}

/// Calls the DLL's own export `i`.
fn forward(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let address = ORIGINALS[i].load(Ordering::Acquire);
    // SAFETY: only a wrapper calls this, and a wrapper is only bound once
    // its original is stored; every wrapped export has this shape (see the
    // module comment).
    let original: Export = unsafe { std::mem::transmute::<usize, Export>(address) };
    original(movie, a, b, c)
}

fn movies() -> std::sync::RwLockWriteGuard<'static, Option<HashMap<usize, MovieEntry>>> {
    MOVIES.write().unwrap_or_else(|e| e.into_inner())
}

fn movies_read() -> std::sync::RwLockReadGuard<'static, Option<HashMap<usize, MovieEntry>>> {
    MOVIES.read().unwrap_or_else(|e| e.into_inner())
}

fn finish_movie(movie: *mut Movie) {
    // SAFETY: the title passes the handle the DLL opened; it points at
    // the movie structure, which starts with `Movie`.
    unsafe {
        let frames = (*movie).frames;
        (*movie).frame_num = frames;
        (*movie).last_frame_num = frames;
    }
}

/// Returns the movie's current [`SkipState`], classifying it on first sight.
/// Never invokes Bink DLL exports while holding `MOVIES` and never calls
/// `BinkDoFrame` before the title itself issues a decode call (the title may
/// call `BinkWait` / `BinkGoto` before `BinkRegisterFrameBuffers`, where
/// `BinkDoFrame` dereferences a null frame-buffer pointer inside Bink).
fn classify(movie: *mut Movie) -> SkipState {
    if movie.is_null() {
        return SkipState::Play;
    }
    // Fast read-locked cache hit (`02-larpcity`, `W15C-3`).
    if let Some(entry) = movies_read().as_ref().and_then(|m| m.get(&(movie as usize))) {
        return entry.state;
    }
    let mut movies = movies();
    let movies_map = movies.get_or_insert_with(HashMap::new);
    let mut opened_log = None;
    let state = movies_map
        .entry(movie as usize)
        .or_insert_with(|| {
            // SAFETY: the title passes the handle the DLL opened; it points at
            // the movie structure, which starts with `Movie`.
            let m = unsafe { &*movie };
            let looping = m.open_flags & WILL_LOOP != 0;
            let mode = MODE.load(Ordering::Relaxed);
            let wanted = if mode == Mode::Intro as u8 {
                let first = !FIRST_SEEN.swap(true, Ordering::Relaxed);
                first && (m.width, m.height, m.frames) == INTRO
            } else {
                !looping || mode == Mode::All as u8
            };
            let skip = m.frames > 0 && wanted;
            opened_log = Some((m.width, m.height, m.frames, looping, skip));
            MovieEntry {
                state: if skip { SkipState::PendingPrime } else { SkipState::Play },
                looping,
                interval: loop_frame_interval(m.frame_rate, m.frame_rate_div),
                next_tick: None,
            }
        })
        .state;
    // Release `MOVIES` write lock before formatting/writing the newly-opened film log
    // (`20-tequila 0cdb91ee`) so concurrent movie calls never stall on log I/O.
    drop(movies);
    if let Some((width, height, frames, looping, skip)) = opened_log {
        tracing::info!(width, height, frames, looping, skip, "Bink movie");
    }
    state
}

fn set_movie_state(movie: *mut Movie, next: SkipState) {
    if let Some(entry) = movies().as_mut().and_then(|m| m.get_mut(&(movie as usize))) {
        entry.state = next;
    }
}

/// Sleeps outside `MOVIES` lock when a skipped looping movie is polled faster
/// than its nominal frame interval (`W20A-9`: prevents 10 kHz CPU spinning).
fn pace_skipped_loop(movie: *mut Movie) {
    if movie.is_null() {
        return;
    }
    let sleep = {
        let mut guard = movies();
        let Some(entry) = guard.as_mut().and_then(|m| m.get_mut(&(movie as usize))) else {
            return;
        };
        if !entry.looping || entry.state == SkipState::Play {
            return;
        }
        pace_step(&mut entry.next_tick, entry.interval, Instant::now())
    };
    if let Some(dur) = sleep {
        SKIPPED_LOOP_PACED_TICKS.fetch_add(1, Ordering::Relaxed);
        std::thread::sleep(dur);
    }
}

/// Whether `movie` is skipped for a non-decode export (`wait`, `should_skip`,
/// `next_frame`, `goto`). While `PendingPrime`/`PrimingAsync`, `wait` and
/// `should_skip` return 0 without jumping to the last frame yet so the title's
/// next decode call primes frame 0 with registered frame buffers; `next_frame`
/// advances to `Primed` and pins the movie on its final frame.
fn skipped(movie: *mut Movie, advance_to_end: bool) -> bool {
    let state = classify(movie);
    match state {
        SkipState::Play => false,
        SkipState::PendingPrime | SkipState::PrimingAsync => {
            if advance_to_end {
                set_movie_state(movie, SkipState::Primed);
                finish_movie(movie);
            }
            true
        }
        SkipState::Primed => {
            finish_movie(movie);
            true
        }
    }
}

extern "system" fn close(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if let Some(movies) = movies().as_mut() {
        movies.remove(&(movie as usize));
    }
    forward(CLOSE, movie, a, b, c)
}

extern "system" fn wait(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if skipped(movie, false) {
        pace_skipped_loop(movie);
        return 0;
    }
    forward(1, movie, a, b, c)
}

extern "system" fn should_skip(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if skipped(movie, false) {
        return 0;
    }
    forward(2, movie, a, b, c)
}

extern "system" fn do_frame(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    match classify(movie) {
        SkipState::Play => forward(DO_FRAME, movie, a, b, c),
        SkipState::PendingPrime => {
            set_movie_state(movie, SkipState::Primed);
            let r = forward(DO_FRAME, movie, a, b, c);
            finish_movie(movie);
            r
        }
        SkipState::PrimingAsync | SkipState::Primed => {
            finish_movie(movie);
            0
        }
    }
}

fn do_frame_async_impl(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    match classify(movie) {
        SkipState::Play => forward(i, movie, a, b, c),
        SkipState::PendingPrime => {
            set_movie_state(movie, SkipState::PrimingAsync);
            forward(i, movie, a, b, c)
        }
        SkipState::PrimingAsync | SkipState::Primed => {
            finish_movie(movie);
            1
        }
    }
}

extern "system" fn do_frame_async(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    do_frame_async_impl(DO_FRAME_ASYNC, movie, a, b, c)
}

extern "system" fn do_frame_async_multi(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    do_frame_async_impl(DO_FRAME_ASYNC_MULTI, movie, a, b, c)
}

extern "system" fn do_frame_async_wait(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    match classify(movie) {
        SkipState::Play => forward(DO_FRAME_ASYNC_WAIT, movie, a, b, c),
        SkipState::PrimingAsync => {
            let r = forward(DO_FRAME_ASYNC_WAIT, movie, a, b, c);
            if r != 0 {
                set_movie_state(movie, SkipState::Primed);
                finish_movie(movie);
            }
            r
        }
        SkipState::PendingPrime => 1,
        SkipState::Primed => {
            finish_movie(movie);
            1
        }
    }
}

extern "system" fn next_frame(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if skipped(movie, true) {
        return 0;
    }
    forward(7, movie, a, b, c)
}

extern "system" fn goto(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if skipped(movie, false) {
        return 0;
    }
    forward(8, movie, a, b, c)
}

/// Resolves through `inner`, binding the title's Bink exports to the
/// wrappers above when `LARP_SKIP_BINK` asks for it.
pub struct SkipMovies<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for SkipMovies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

/// Scoped Bink2 `ImportResolver` wrapper (`W18E-1`, concept from `76-kestrel-next`
/// `5f33271`): wraps `BinkStartAsyncThread` for Tier-2 CCD1/E-core decode thread
/// isolation plus optional `LARP_SKIP_BINK`/`LARP_SKIP_INTRO` skipping, keeping
/// all other DLL imports completely untouched.
#[allow(dead_code)]
pub struct VideoImports<'a> {
    inner: &'a dyn ImportResolver,
    active: bool,
}

#[allow(dead_code)]
impl<'a> VideoImports<'a> {
    pub fn new(inner: &'a dyn ImportResolver, active: bool) -> Self {
        Self { inner, active }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }
}

impl ImportResolver for VideoImports<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if !self.active || !is_bink_dll(dll) {
            return found;
        }
        match (found, symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (other, _) => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_values() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(mode(""), Mode::Off);
        assert_eq!(mode("0"), Mode::Off);
        assert_eq!(mode("1"), Mode::NotLooping);
        assert_eq!(mode("all"), Mode::All);
        assert_eq!(mode(" ALL "), Mode::All);
        assert_eq!(mode("yes"), Mode::Off);
    }

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static PRIMED: AtomicUsize = AtomicUsize::new(0);
    static CLOSED: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn dll_wait(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CALLS.fetch_add(1, Ordering::Relaxed);
        7
    }
    extern "system" fn dll_do_frame(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        PRIMED.fetch_add(1, Ordering::Relaxed);
        0
    }
    extern "system" fn dll_next(movie: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the test's own movie.
        unsafe { (*movie).frame_num += 1 };
        0
    }
    extern "system" fn dll_close(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CLOSED.fetch_add(1, Ordering::Relaxed);
        0
    }

    fn movie(frames: u32, open_flags: u32) -> Box<Movie> {
        Box::new(Movie {
            width: 1920,
            height: 1080,
            frames,
            frame_num: 1,
            last_frame_num: 0,
            frame_rate: 30,
            frame_rate_div: 1,
            read_error: 0,
            open_flags,
        })
    }

    // The wrappers' state is global, so all of it in one test.
    #[test]
    fn skips_movies_and_passes_the_rest_through() {
        let bind = |mode, dll: &str, name: &str, f: Export| -> Export {
            let address = wrap_with(mode, dll, name, f as usize);
            // SAFETY: either `f` or a wrapper of the same type.
            unsafe { std::mem::transmute::<usize, Export>(address) }
        };
        let dll = "Bink2Scarlett.dll";
        // Off, other DLLs and exports that are not wrapped stay as they are.
        assert_eq!(wrap_with(Mode::Off, dll, "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_with(Mode::All, "game.dll", "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_with(Mode::All, dll, "BinkGetRects", 0x1000), 0x1000);

        let wait = bind(Mode::NotLooping, dll, "BinkWait", dll_wait);
        let do_frame_fn = bind(Mode::NotLooping, dll, "BinkDoFrame", dll_do_frame);
        let next = bind(Mode::NotLooping, dll, "BinkNextFrame", dll_next);
        let close = bind(Mode::NotLooping, dll, "BinkClose", dll_close);
        let do_async = bind(Mode::NotLooping, dll, "BinkDoFrameAsyncMulti", dll_wait);
        let do_async_wait = bind(Mode::NotLooping, dll, "BinkDoFrameAsyncWait", dll_wait);
        assert_ne!(wait as usize, dll_wait as *const () as usize);
        // A second Bink DLL keeps its own exports.
        assert_eq!(
            wrap_with(Mode::NotLooping, "bink2other.dll", "BinkWait", 0x2000),
            0x2000
        );

        // A movie that plays once does NOT call BinkDoFrame during BinkWait
        // (frame buffers may not be registered yet!). Once the title issues
        // its own BinkDoFrame, frame 0 is primed once and the movie is pinned
        // on its last frame; subsequent decode/advance exports are skipped.
        let mut intro = movie(300, 0);
        let intro_ptr: *mut Movie = &mut *intro;
        assert_eq!(wait(intro_ptr, 0, 0, 0), 0);
        assert_eq!(PRIMED.load(Ordering::Relaxed), 0);
        assert_eq!(intro.frame_num, 1);
        assert_eq!(do_frame_fn(intro_ptr, 0, 0, 0), 0);
        assert_eq!((intro.frame_num, intro.last_frame_num), (300, 300));
        assert_eq!(PRIMED.load(Ordering::Relaxed), 1);
        assert_eq!(do_async(intro_ptr, 0, 0, 0), 1);
        assert_eq!(do_async_wait(intro_ptr, 0, 0, 0), 1);
        assert_eq!(next(intro_ptr, 0, 0, 0), 0);
        assert_eq!(intro.frame_num, 300);
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(PRIMED.load(Ordering::Relaxed), 1);

        // Async-decoded skipped movie: forwards BinkDoFrameAsyncMulti + Wait
        // once to prime frame 0, then pins to last frame and skips further calls.
        let mut async_intro = movie(200, 0);
        let async_ptr: *mut Movie = &mut *async_intro;
        assert_eq!(wait(async_ptr, 0, 0, 0), 0);
        assert_eq!(do_async(async_ptr, 0, 0, 0), 7);
        assert_eq!(do_async_wait(async_ptr, 0, 0, 0), 7);
        assert_eq!((async_intro.frame_num, async_intro.last_frame_num), (200, 200));
        assert_eq!(do_async(async_ptr, 0, 0, 0), 1);
        assert_eq!(CALLS.load(Ordering::Relaxed), 2);
        close(async_ptr, 0, 0, 0);

        // A looping one plays.
        let mut menu = movie(120, WILL_LOOP);
        let menu_ptr: *mut Movie = &mut *menu;
        assert_eq!(wait(menu_ptr, 0, 0, 0), 7);
        next(menu_ptr, 0, 0, 0);
        assert_eq!(menu.frame_num, 2);
        assert_eq!(CALLS.load(Ordering::Relaxed), 4);

        close(intro_ptr, 0, 0, 0);
        close(menu_ptr, 0, 0, 0);
        assert_eq!(CLOSED.load(Ordering::Relaxed), 3);
        assert!(movies().as_ref().unwrap().is_empty());

        // With `all`, looping movies are skipped too (decided per movie,
        // when it is first seen).
        bind(Mode::All, dll, "BinkWait", dll_wait);
        let mut menu = movie(120, WILL_LOOP);
        let menu_ptr: *mut Movie = &mut *menu;
        assert_eq!(wait(menu_ptr, 0, 0, 0), 0);
        assert_eq!(next(menu_ptr, 0, 0, 0), 0);
        assert_eq!(menu.frame_num, 120);
        close(menu_ptr, 0, 0, 0);
        // A null handle (a failed open) goes to the DLL.
        assert_eq!(wait(std::ptr::null_mut(), 0, 0, 0), 7);

        // The intro only: the first movie, when it is the 4K one of 450
        // frames; not another movie, nor a later one like the intro.
        bind(Mode::Intro, dll, "BinkWait", dll_wait);
        let intro = || {
            let mut m = movie(450, 0);
            (m.width, m.height) = (3840, 2160);
            m
        };
        let mut first = intro();
        let first_ptr: *mut Movie = &mut *first;
        let mut again = intro();
        let again_ptr: *mut Movie = &mut *again;
        let mut logo = movie(450, 0);
        let logo_ptr: *mut Movie = &mut *logo;
        assert_eq!(wait(first_ptr, 0, 0, 0), 0);
        assert_eq!(next(first_ptr, 0, 0, 0), 0);
        assert_eq!(first.frame_num, 450);
        assert_eq!(wait(again_ptr, 0, 0, 0), 7);
        assert_eq!(wait(logo_ptr, 0, 0, 0), 7);
        for m in [first_ptr, again_ptr, logo_ptr] {
            close(m, 0, 0, 0);
        }
        // A first movie that is not the intro: nothing is skipped.
        FIRST_SEEN.store(false, Ordering::Relaxed);
        let mut logo = movie(450, 0);
        let logo_ptr: *mut Movie = &mut *logo;
        let mut late = intro();
        let late_ptr: *mut Movie = &mut *late;
        assert_eq!(wait(logo_ptr, 0, 0, 0), 7);
        assert_eq!(wait(late_ptr, 0, 0, 0), 7);
        close(logo_ptr, 0, 0, 0);
        close(late_ptr, 0, 0, 0);
    }

    #[test]
    fn video_imports_wraps_bink_start_async_thread_and_scopes_to_bink_dlls() {
        struct FakeResolver;
        impl ImportResolver for FakeResolver {
            fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
                let addr = match (dll, symbol) {
                    ("Bink2Scarlett.dll", ImportSymbol::Name { name, .. })
                        if name == "BinkStartAsyncThread" => 0x5555_0000,
                    ("other.dll", ImportSymbol::Name { name, .. })
                        if name == "BinkStartAsyncThread" => 0x6666_0000,
                    _ => 0x7777_0000,
                };
                Resolution::Found { address: addr, provenance: Provenance::Title }
            }
        }
        let fake = FakeResolver;
        let sym = ImportSymbol::Name { name: "BinkStartAsyncThread".into(), hint: 0 };

        let inactive = VideoImports::new(&fake, false);
        assert!(!inactive.is_active());
        assert!(matches!(
            inactive.resolve("Bink2Scarlett.dll", &sym),
            Resolution::Found { address: 0x5555_0000, .. }
        ));

        let active = VideoImports::new(&fake, true);
        assert!(active.is_active());
        // Non-Bink DLLs stay completely untouched.
        assert!(matches!(
            active.resolve("other.dll", &sym),
            Resolution::Found { address: 0x6666_0000, .. }
        ));
        // Bink DLL gets wrapped onto `start_async_thread`.
        assert!(matches!(
            active.resolve("Bink2Scarlett.dll", &sym),
            Resolution::Found { address, provenance: Provenance::Title }
                if address == start_async_thread as *const () as usize
        ));
    }

    #[test]
    fn skipped_loop_pacer_throttles_fast_polls_and_clamps_rate() {
        assert_eq!(loop_frame_interval(0, 1), Duration::from_millis(33));
        assert_eq!(loop_frame_interval(30, 0), Duration::from_millis(33));
        assert_eq!(loop_frame_interval(1_000_000, 1), Duration::from_millis(1));
        assert_eq!(loop_frame_interval(1, 1), Duration::from_millis(100));
        let iv = loop_frame_interval(60, 1);
        assert!((16..=17).contains(&iv.as_millis()));

        let t0 = Instant::now();
        let mut next = None;
        // First poll returns immediately; rapid follow-up polls sleep remainder of frame interval.
        assert_eq!(pace_step(&mut next, iv, t0), None);
        assert_eq!(pace_step(&mut next, iv, t0 + Duration::from_micros(100)), Some(iv - Duration::from_micros(100)));
        // Late poll resets without accumulating negative debt.
        assert_eq!(pace_step(&mut next, iv, t0 + Duration::from_secs(2)), None);
        assert_eq!(next, Some(t0 + Duration::from_secs(2) + iv));
    }

    extern "system" fn dll_register_buffers(
        _: *mut Movie,
        buffers: *mut BinkFrameBuffers,
        c: usize,
        d: usize,
    ) -> usize {
        (buffers as usize).wrapping_add(c).wrapping_add(d)
    }

    #[test]
    fn register_frame_buffers_fills_broadcast_black_and_rejects_bad_layouts() {
        // BT.709 limited-range math: zeroed planes turn bright green, 0x10/0x80/0x80 is black.
        let bt709 = |y: u8, cr: u8, cb: u8| {
            let (y, cr, cb) = (
                1.164 * (f32::from(y) - 16.0),
                f32::from(cr) - 128.0,
                f32::from(cb) - 128.0,
            );
            [y + 1.793 * cr, y - 0.213 * cb - 0.533 * cr, y + 2.112 * cb]
                .map(|v| v.clamp(0.0, 255.0) as u8)
        };
        let [r, g, b] = bt709(0, 0, 0);
        assert!(r == 0 && g > 70 && b == 0, "expected green for zeros, got ({r}, {g}, {b})");
        assert_eq!(bt709(BLACK_Y, BLACK_CHROMA, BLACK_CHROMA), [0, 0, 0]);

        // Unconditional default-ON wrapping on Bink DLLs only; second DLL keeps its export.
        let orig = dll_register_buffers as *const () as usize;
        assert_eq!(wrap("other.dll", "BinkRegisterFrameBuffers", orig), orig);
        let wrapped_addr = wrap("Bink2Scarlett.dll", "BinkRegisterFrameBuffers", orig);
        assert_eq!(wrapped_addr, register_frame_buffers as *const () as usize);
        assert_eq!(wrap("bink2other.dll", "BinkRegisterFrameBuffers", 0x9999_0000), 0x9999_0000);

        let mut y_buf = vec![0u8; 256 * 8];
        let mut cr_buf = vec![0u8; 256 * 4];
        let mut cb_buf = vec![0u8; 256 * 4];
        let mut a_buf = vec![0x55u8; 256 * 8];
        let mut m = movie(10, 0);
        m.width = 16;
        m.height = 8;
        let mut fb = BinkFrameBuffers {
            sets: 1,
            y_size: [16, 8],
            chroma_size: [8, 4],
            _current: 0,
            planes: [[BinkPlane::default(); 5]; 3],
        };
        fb.planes[0][0] = BinkPlane { buffer: y_buf.as_mut_ptr() as usize, allocate: 1, pitch: 256 };
        fb.planes[0][1] = BinkPlane { buffer: cr_buf.as_mut_ptr() as usize, allocate: 1, pitch: 256 };
        fb.planes[0][2] = BinkPlane { buffer: cb_buf.as_mut_ptr() as usize, allocate: 1, pitch: 256 };
        fb.planes[0][3] = BinkPlane { buffer: a_buf.as_mut_ptr() as usize, allocate: 1, pitch: 256 };

        // SAFETY: valid test structs and heap buffers.
        let ret = unsafe {
            let f: extern "system" fn(*mut Movie, *mut BinkFrameBuffers, usize, usize) -> usize =
                std::mem::transmute(wrapped_addr);
            f(&mut *m, &mut fb, 3, 4)
        };
        assert_eq!(ret, (&raw mut fb as usize).wrapping_add(7));
        assert!(y_buf.iter().all(|&v| v == BLACK_Y));
        assert!(cr_buf.iter().all(|&v| v == BLACK_CHROMA));
        assert!(cb_buf.iter().all(|&v| v == BLACK_CHROMA));
        assert!(a_buf.iter().all(|&v| v == 0x55), "alpha plane must remain untouched");

        // Reject invalid dimensions, set counts, low pointers, and bad pitch.
        unsafe {
            assert!(black_fill_planes(std::ptr::null(), &fb).is_none());
            assert!(black_fill_planes(&*m, std::ptr::null()).is_none());
            let mut bad_sets = fb;
            bad_sets.sets = 4;
            assert!(black_fill_planes(&*m, &bad_sets).is_none());
            let mut bad_ptr = fb;
            bad_ptr.planes[0][0].buffer = 0x1000;
            assert!(black_fill_planes(&*m, &bad_ptr).is_none());
            let mut bad_pitch = fb;
            bad_pitch.planes[0][0].pitch = 8;
            assert!(black_fill_planes(&*m, &bad_pitch).is_none());
        }
    }

    #[test]
    fn classify_inserts_movie_and_leaves_lock_uncontended() {
        let mut m = movie(42, WILL_LOOP);
        let ptr: *mut Movie = &mut *m;
        let state1 = classify(ptr);
        let state2 = classify(ptr);
        assert_eq!(state1, state2);
        // After classify returns, write lock must be immediately released.
        let mut guard = MOVIES.try_write().expect("MOVIES lock must be released after classify");
        assert!(guard.as_mut().unwrap().remove(&(ptr as usize)).is_some());
    }
}
