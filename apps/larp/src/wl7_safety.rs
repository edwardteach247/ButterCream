//! Consolidated Wave 28 (`NS3-8.1 #11`) retail `1.0.2.1` crash, high-FPS save,
//! script-rate, pool-capacity, Scaleform fill/line, clean-room `WL-S06`, and
//! `WL-A05` cutscene-query safety pack (`Cache: NONE`, `0` new `LARP_*` flags,
//! `0` naked detours, `.pdata`-safe, `architecture_lint 0/0/0`).
//!
//! Every retail `1.0.2.1` RVA and instruction mask lives in
//! `larp_titledb::rvadb::wl7_safety`. Each sub-fix fails closed independently
//! on any build hash or byte mismatch.
//!
//! Deduplicated against live ButterCream (intentionally omitted here to avoid
//! double-hooking):
//! - 64-bit `slot_pools` (`#1403`, `+0x055D_43A0` / `+0x00AD_5DB0`): already
//!   live in `apps/larp/src/wl3_guards.rs` (`install_wait_pools`).
//! - 3 `02-larpcity ce219ef25` teardown hooks (`+0x00E5_0F92`/`+0x00E5_1040`
//!   world-clear mark-after-init, `+0x029D_FB69` 64-pass script GC drain, and
//!   `+0x0131_A8B8..A930` broken-object skeleton bone guard): already live in
//!   `apps/larp/src/w22_fixes.rs`. We install `+0x03DD_E8AD` (`end_stop`
//!   `int3 -> nop`) here to cover any object still alive past 64 GC passes.
//!
//! Recommended single-line call site in `apps/larp/src/run.rs` (after
//! `crate::w22_fixes::install(...)` so `save_wait` composes cleanly with
//! `w22_fixes::install_save_wait_floor`):
//! `crate::wl7_safety::install(&hash, image.base(), image.info().size_of_image as usize);`

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use larp_loader::larp_titledb::rvadb::{resolve_rva, wl7_safety as rva};
use larp_loader::larp_titledb::{BuildId, mask_byte_len, verify_prologue_bytes};

/// Summary of sub-fixes placed during [`install`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct InstallSummary {
    save_wait: bool,
    script_rate: bool,
    end_stop: bool,
    small_pool: bool,
    name_sets: bool,
    karma_fills: bool,
    wl_s06_last_queue: bool,
    wl_s06_no_model: bool,
    wl_s06_no_model_bit: bool,
    wl_s06_object_flag: bool,
    wl_a05_cutscene: bool,
    bnt126_shop_ctx: bool,
    bnt127_pool_dag: bool,
    bnt139_split_ptr: bool,
    bnt152_null_rsi: bool,
}

impl InstallSummary {
    const TOTAL: usize = 15;

    fn placed(self) -> usize {
        [
            self.save_wait,
            self.script_rate,
            self.end_stop,
            self.small_pool,
            self.name_sets,
            self.karma_fills,
            self.wl_s06_last_queue,
            self.wl_s06_no_model,
            self.wl_s06_no_model_bit,
            self.wl_s06_object_flag,
            self.wl_a05_cutscene,
            self.bnt126_shop_ctx,
            self.bnt127_pool_dag,
            self.bnt139_split_ptr,
            self.bnt152_null_rsi,
        ]
        .into_iter()
        .filter(|&ok| ok)
        .count()
    }
}

#[inline]
fn within(image_size: usize, rva: usize, len: usize) -> bool {
    rva.checked_add(len).is_some_and(|end| end <= image_size)
}

/// Checks `image[rva..rva + expected.len()] == expected` within `image_size`.
///
/// # Safety
/// `base` points to at least `image_size` readable bytes of the mapped title image.
unsafe fn matches_rva(base: usize, image_size: usize, rva: usize, expected: &[u8]) -> bool {
    if !within(image_size, rva, expected.len()) {
        return false;
    }
    let addr = resolve_rva(base, rva);
    // SAFETY: bounds checked against `image_size` above.
    unsafe { std::slice::from_raw_parts(addr as *const u8, expected.len()) == expected }
}

/// Restores `orig` over a freshly patched site during atomic rollback.
///
/// # Safety
/// `target..target + orig.len()` is mapped executable memory inside the title image.
#[cfg(windows)]
unsafe fn restore_bytes(target: usize, orig: &[u8]) {
    let mut current = vec![0u8; orig.len()];
    // SAFETY: readable mapped code just patched by us.
    unsafe { std::ptr::copy_nonoverlapping(target as *const u8, current.as_mut_ptr(), orig.len()) };
    if current != orig {
        let _ = unsafe { larp_loader::patch(target, &current, orig) };
    }
}

// ============================================================================
// 1. `save_wait` (`A-01`, `116-ryuki a54a976` / Beer 0.15.5, GPL-3.0-or-later)
// ============================================================================

static SAVE_WAIT_BASE: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn save_wait_deadline_after(now_ms: u32, frames: u32) -> u32 {
    if frames == 0 {
        return 0;
    }
    let allowed = (u64::from(frames) * 1000 / u64::from(rva::save_wait::SLOWEST_FRAMES_PER_SECOND))
        .min(0x7FFF_FFFF) as u32;
    let deadline = now_ms.wrapping_add(allowed);
    if deadline == 0 { 1 } else { deadline }
}

#[inline]
fn save_wait_overdue_ms(now_ms: u32, deadline: u32) -> Option<u32> {
    if deadline == 0 {
        return None;
    }
    let delta = now_ms.wrapping_sub(deadline) as i32;
    (delta > 0).then_some(delta as u32)
}

#[cfg(windows)]
#[inline]
unsafe fn save_wait_clock_ms(base: usize) -> u32 {
    let addr = resolve_rva(base, rva::save_wait::UNPAUSED_CLOCK_MS_RVA);
    // SAFETY: verified retail `.data` unpaused millisecond clock.
    unsafe { (addr as *const u32).read_volatile() }
}

#[cfg(windows)]
extern "system" fn save_wait_request(
    handle: *mut u32,
    bytes: u64,
    kind: u32,
    category: u32,
    frames: u32,
) {
    let base = SAVE_WAIT_BASE.load(Ordering::Acquire);
    if base == 0 || handle.is_null() {
        return;
    }
    // SAFETY: verified retail `1.0.2.1` helpers and globals matching `+0x1420E90`.
    unsafe {
        let release: unsafe extern "system" fn(*mut u32) =
            std::mem::transmute(resolve_rva(base, rva::save_wait::RELEASE_RVA));
        let create: unsafe extern "system" fn(*mut u32, u64, u32) =
            std::mem::transmute(resolve_rva(base, rva::save_wait::CREATE_RVA));
        let look: unsafe extern "system" fn(*mut u32, u32, u32) =
            std::mem::transmute(resolve_rva(base, rva::save_wait::LOOK_RVA));
        let ask: unsafe extern "system" fn(*mut u32, u32, u32) =
            std::mem::transmute(resolve_rva(base, rva::save_wait::ASK_RVA));
        release(handle);
        let mut buffer = 0u32;
        create(&mut buffer, bytes, kind);
        let mut object = 0u32;
        let module = (resolve_rva(base, rva::save_wait::BUFFER_MODULE_RVA) as *const u32).read();
        look(&mut object, buffer, module);
        ask(handle, object, category);
        let now_ms = save_wait_clock_ms(base);
        handle
            .byte_add(rva::save_wait::DEADLINE_OFF)
            .write(save_wait_deadline_after(now_ms, frames));
    }
}

#[cfg(windows)]
extern "system" fn save_wait_expired(handle: *mut u32) -> u8 {
    let base = SAVE_WAIT_BASE.load(Ordering::Acquire);
    if base == 0 || handle.is_null() {
        return 0;
    }
    // SAFETY: verified retail `1.0.2.1` helpers and unpaused ms clock matching `+0x25967D0`.
    unsafe {
        let deadline = handle.byte_add(rva::save_wait::DEADLINE_OFF).read();
        if deadline == 0 {
            return 0;
        }
        let resident: unsafe extern "system" fn(*mut u32) -> u8 =
            std::mem::transmute(resolve_rva(base, rva::save_wait::RESIDENT_RVA));
        if resident(handle) != 0 {
            return 0;
        }
        let now_ms = save_wait_clock_ms(base);
        let Some(overdue_ms) = save_wait_overdue_ms(now_ms, deadline) else {
            return 0;
        };
        let release: unsafe extern "system" fn(*mut u32) =
            std::mem::transmute(resolve_rva(base, rva::save_wait::RELEASE_RVA));
        release(handle);
        tracing::warn!(
            overdue_ms,
            "wl7_safety: save_wait buffer request expired after wall-clock unpaused deadline"
        );
        1
    }
}

#[cfg(windows)]
unsafe fn install_save_wait(base: usize, image_size: usize) -> bool {
    use rva::save_wait as s;
    let code_checks: [(usize, &[u8]); 8] = [
        (s::REQUEST_RVA, &s::REQUEST_ENTRY),
        (s::REQUEST_CALL_RELEASE_RVA, &s::REQUEST_CALL_RELEASE_ORIG),
        (s::REQUEST_CALL_CREATE_RVA, &s::REQUEST_CALL_CREATE_ORIG),
        (s::REQUEST_CALL_LOOK_RVA, &s::REQUEST_CALL_LOOK_ORIG),
        (s::REQUEST_CALL_ASK_RVA, &s::REQUEST_CALL_ASK_ORIG),
        (s::EXPIRED_RVA, &s::EXPIRED_ENTRY),
        (s::EXPIRED_CALL_RESIDENT_RVA, &s::EXPIRED_CALL_RESIDENT_ORIG),
        (s::EXPIRED_CALL_RELEASE_RVA, &s::EXPIRED_CALL_RELEASE_ORIG),
    ];
    let globals_ok = within(image_size, s::UNPAUSED_CLOCK_MS_RVA, 4)
        && within(image_size, s::BUFFER_MODULE_RVA, 4)
        && within(image_size, s::RELEASE_RVA, 4)
        && within(image_size, s::CREATE_RVA, 4)
        && within(image_size, s::LOOK_RVA, 4)
        && within(image_size, s::ASK_RVA, 4)
        && within(image_size, s::RESIDENT_RVA, 4);
    if !globals_ok
        || !code_checks
            .iter()
            .all(|&(off, want)| unsafe { matches_rva(base, image_size, off, want) })
    {
        tracing::warn!("wl7_safety: save_wait bytes mismatch; skipped");
        return false;
    }
    SAVE_WAIT_BASE.store(base, Ordering::Release);
    let req_addr = resolve_rva(base, s::REQUEST_RVA);
    let exp_addr = resolve_rva(base, s::EXPIRED_RVA);
    // SAFETY: exact 5-byte function entries verified above; single-threaded pre-launch.
    if let Err(e) = unsafe {
        larp_loader::replace(req_addr, &s::REQUEST_ENTRY, save_wait_request as *const () as usize)
    } {
        tracing::warn!(%e, "wl7_safety: save_wait request replace failed");
        return false;
    }
    // SAFETY: atomic rollback of `req_addr` if `exp_addr` fails.
    if let Err(e) = unsafe {
        larp_loader::replace(exp_addr, &s::EXPIRED_ENTRY, save_wait_expired as *const () as usize)
    } {
        unsafe { restore_bytes(req_addr, &s::REQUEST_ENTRY) };
        tracing::warn!(%e, "wl7_safety: save_wait expired replace failed; rolled back request");
        return false;
    }
    tracing::info!("wl7_safety: save_wait active (unpaused ms clock @ 20 FPS equiv)");
    true
}

// ============================================================================
// 2. `script_rate` (`A-01`, `84-victory-ma 5202b23f6`, GPL-3.0-or-later)
// ============================================================================

static SCRIPT_RATE_ORIG: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn script_reported_fps(asked: i32) -> i32 {
    if asked > rva::script_rate::HIGHEST_EXPLICIT_CAP_FPS {
        rva::script_rate::FASTEST_CONSOLE_FPS
    } else {
        asked
    }
}

#[cfg(windows)]
extern "system" fn script_rate_hook() -> i32 {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    let orig = SCRIPT_RATE_ORIG.load(Ordering::Acquire);
    if orig == 0 {
        return rva::script_rate::FASTEST_CONSOLE_FPS;
    }
    // SAFETY: verified retail target of `ASK_CALL_ORIG`, takes no args and returns `i32`.
    let asked = unsafe { std::mem::transmute::<usize, unsafe extern "system" fn() -> i32>(orig)() };
    let told = script_reported_fps(asked);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            told,
            asked,
            "wl7_safety: script_rate reporting {told} FPS to scripts (engine target {asked})"
        );
    }
    told
}

#[cfg(windows)]
unsafe fn install_script_rate(base: usize, image_size: usize) -> bool {
    use rva::script_rate as s;
    if !within(image_size, s::RATE_FN_RVA, 4)
        || !unsafe { matches_rva(base, image_size, s::ASK_RVA, &s::ASK_WINDOW_ORIG) }
    {
        tracing::warn!("wl7_safety: script_rate bytes mismatch; skipped");
        return false;
    }
    SCRIPT_RATE_ORIG.store(resolve_rva(base, s::RATE_FN_RVA), Ordering::Release);
    // SAFETY: verified direct 5-byte `call rel32` site; single-threaded pre-launch.
    match unsafe {
        larp_loader::call_site(
            resolve_rva(base, s::ASK_RVA),
            &s::ASK_CALL_ORIG,
            script_rate_hook as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!("wl7_safety: script_rate active (caps uncapped >300 FPS report to 60)");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: script_rate call_site failed");
            false
        }
    }
}

// ============================================================================
// 3. `end_stop` (`A-01`, `116-ryuki a54a976` `dead_ends.rs`)
// ============================================================================

#[cfg(windows)]
unsafe fn install_end_stop(base: usize, image_size: usize) -> bool {
    use rva::end_stop as s;
    if !unsafe { matches_rva(base, image_size, s::WINDOW_RVA, &s::WINDOW_ORIG) } {
        tracing::warn!("wl7_safety: end_stop bytes mismatch; skipped");
        return false;
    }
    // SAFETY: verified 24-byte surrounding window and 1-byte `int3` trap; pre-launch.
    match unsafe { larp_loader::patch(resolve_rva(base, s::STOP_RVA), &s::STOP_ORIG, &s::STOP_PATCH) } {
        Ok(()) => {
            tracing::info!("wl7_safety: end_stop active (session-end script pool int3 -> nop)");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: end_stop patch failed");
            false
        }
    }
}

// ============================================================================
// 4. `small_pool` (`A-01`, `116-ryuki a54a976` `small_pool.rs`)
// ============================================================================

static SMALL_POOL_LOOKUP: AtomicUsize = AtomicUsize::new(0);

/// Scales retail's 16-byte pool count (`40,000 -> 60,000`, `< 0xFFFE` sentinel),
/// never shrinking an already larger configured count.
#[inline]
const fn scaled_small_pool(count: u32) -> u32 {
    let grown = count.saturating_mul(rva::small_pool::DEFAULT_SCALE);
    let capped = if grown > rva::small_pool::MAX_ELEMENTS {
        rva::small_pool::MAX_ELEMENTS
    } else {
        grown
    };
    if capped < count { count } else { capped }
}

/// Validates that `maker` (`MAKER_START_RVA..MAKER_END_RVA`) contains exactly
/// one direct call to `LOOKUP_RVA`, at `MAKER_CALL_RVA`, preceded by the pool's
/// `POOL_NAME_HASH` immediate.
fn small_pool_call_in(maker: &[u8]) -> Option<[u8; 5]> {
    use rva::small_pool as s;
    let calls: Vec<usize> = (0..maker.len().saturating_sub(4))
        .filter(|&i| {
            let disp = i32::from_le_bytes([maker[i + 1], maker[i + 2], maker[i + 3], maker[i + 4]]);
            maker[i] == 0xE8
                && (s::MAKER_START_RVA + i + 5).checked_add_signed(disp as isize)
                    == Some(s::LOOKUP_RVA)
        })
        .collect();
    let at = s::MAKER_CALL_RVA - s::MAKER_START_RVA;
    let named = maker
        .get(..at)?
        .windows(4)
        .any(|w| w == s::POOL_NAME_HASH.to_le_bytes());
    (calls == [at] && named).then(|| maker[at..at + 5].try_into().expect("five bytes"))
}

#[cfg(windows)]
extern "system" fn small_pool_size_hook(table: usize, buckets: u32, name: u32, default: u32) -> u32 {
    let addr = SMALL_POOL_LOOKUP.load(Ordering::Acquire);
    if addr == 0 {
        return default;
    }
    // SAFETY: verified retail size lookup stored before patching `MAKER_CALL_RVA`.
    let lookup: extern "system" fn(usize, u32, u32, u32) -> u32 =
        unsafe { std::mem::transmute(addr) };
    let count = lookup(table, buckets, name, default);
    if name != rva::small_pool::POOL_NAME_HASH {
        return count;
    }
    let expanded = scaled_small_pool(count);
    tracing::info!(
        stock = count,
        expanded,
        element_bytes = rva::small_pool::ELEMENT_BYTES,
        "wl7_safety: small_pool expanded 16-byte element pool"
    );
    expanded
}

#[cfg(windows)]
unsafe fn install_small_pool(base: usize, image_size: usize) -> bool {
    use rva::small_pool as s;
    let maker_len = s::MAKER_END_RVA - s::MAKER_START_RVA;
    if !within(image_size, s::MAKER_START_RVA, maker_len)
        || !unsafe { matches_rva(base, image_size, s::LOOKUP_RVA, &s::LOOKUP_ENTRY) }
    {
        tracing::warn!("wl7_safety: small_pool bytes mismatch; skipped");
        return false;
    }
    // SAFETY: bounds checked above against `image_size`.
    let maker = unsafe {
        std::slice::from_raw_parts(resolve_rva(base, s::MAKER_START_RVA) as *const u8, maker_len)
    };
    let Some(call) = small_pool_call_in(maker) else {
        tracing::warn!("wl7_safety: small_pool maker call layout mismatch; skipped");
        return false;
    };
    SMALL_POOL_LOOKUP.store(resolve_rva(base, s::LOOKUP_RVA), Ordering::Release);
    // SAFETY: verified direct 5-byte `call rel32` site; pre-launch.
    match unsafe {
        larp_loader::call_site(
            resolve_rva(base, s::MAKER_CALL_RVA),
            &call,
            small_pool_size_hook as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!(
                max_elements = s::MAX_ELEMENTS,
                "wl7_safety: small_pool active (guards +0x3E425DA 16-byte pool int3)"
            );
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: small_pool call_site failed");
            false
        }
    }
}

// ============================================================================
// 5. `name_sets` (`A-01`, `116-ryuki a54a976` `title_stops.rs` / Jaxe `1aa48b0`)
// ============================================================================

static NAME_SETS_BASE: AtomicUsize = AtomicUsize::new(0);
static NAME_SETS_FULL: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
#[derive(Debug, PartialEq, Eq)]
struct NamePlace {
    groups: usize,
    end: u32,
    at: u32,
    new: bool,
}

extern "system" fn name_set_full(
    place: *mut NamePlace,
    groups: u32,
    first: usize,
    caller: usize,
) -> *mut NamePlace {
    let count = NAME_SETS_FULL.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        let caller_rva = caller.wrapping_sub(NAME_SETS_BASE.load(Ordering::Relaxed));
        tracing::warn!(
            count,
            caller_rva = format_args!("{caller_rva:#x}"),
            "wl7_safety: name_sets 27-entry set full; dropped overflow name instead of int3"
        );
    }
    if !place.is_null() {
        let limit = groups.saturating_mul(16);
        // SAFETY: title's valid output `NamePlace` pointer passed in `rax`.
        unsafe {
            place.write(NamePlace {
                groups: first,
                end: limit,
                at: limit,
                new: false,
            });
        }
    }
    place
}

/// Builds the 45-byte position-independent `.pdata`-safe stub called from
/// `name_sets::STOP_RVA` (`call_stub`), invoking `handler_addr` and jumping
/// directly to `epilogue_addr` (`pop rbx..pop r15; ret`).
fn build_name_sets_stub(handler_addr: usize, epilogue_addr: usize) -> [u8; 45] {
    let mut stub = [0u8; 45];
    // mov rcx, rax; mov r8, r9; mov r9, [rsp + 0x48]
    stub[0..11].copy_from_slice(&[
        0x48,
        0x89,
        0xC1,
        0x4D,
        0x89,
        0xC8,
        0x4C,
        0x8B,
        0x4C,
        0x24,
        rva::name_sets::CALLER_RSP_OFFSET,
    ]);
    // sub rsp, 0x20 (32-byte Win64 shadow space; stack is 16-byte aligned after `call stub`)
    stub[11..15].copy_from_slice(&[0x48, 0x83, 0xEC, 0x20]);
    // movabs rax, handler_addr; call rax
    stub[15..17].copy_from_slice(&[0x48, 0xB8]);
    stub[17..25].copy_from_slice(&(handler_addr as u64).to_le_bytes());
    stub[25..27].copy_from_slice(&[0xFF, 0xD0]);
    // add rsp, 0x28 (drop shadow space + `call stub` return address)
    stub[27..31].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
    // jmp qword ptr [rip + 0]; epilogue_addr
    stub[31..37].copy_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    stub[37..45].copy_from_slice(&(epilogue_addr as u64).to_le_bytes());
    stub
}

#[cfg(windows)]
unsafe fn install_name_sets(base: usize, image_size: usize) -> bool {
    use rva::name_sets as s;
    if !unsafe {
        matches_rva(base, image_size, s::STOP_RVA, &s::STOP_ORIG)
            && matches_rva(base, image_size, s::EPILOGUE_RVA, &s::EPILOGUE_ORIG)
    } {
        tracing::warn!("wl7_safety: name_sets bytes mismatch; skipped");
        return false;
    }
    NAME_SETS_BASE.store(base, Ordering::Release);
    let stub = build_name_sets_stub(
        name_set_full as *const () as usize,
        resolve_rva(base, s::EPILOGUE_RVA),
    );
    // SAFETY: verified 12-byte whole-instruction site and epilogue; 45-byte stub <= 48-byte slot.
    match unsafe { larp_loader::call_stub(resolve_rva(base, s::STOP_RVA), &s::STOP_ORIG, &stub) } {
        Ok(()) => {
            tracing::info!("wl7_safety: name_sets active (drops 28th overflow name cleanly)");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: name_sets call_stub failed");
            false
        }
    }
}

// ============================================================================
// 6. `karma_fills` (`A-01`, `108-karma 8a10885`, GPL-3.0-or-later)
// ============================================================================

type KarmaLookupFn = unsafe extern "system" fn(usize, u32, *mut u8);
type KarmaLetGoFn = unsafe extern "system" fn(usize);

static KARMA_FILL_ORIG: AtomicUsize = AtomicUsize::new(0);
static KARMA_LINE_ORIG: AtomicUsize = AtomicUsize::new(0);
static KARMA_LET_GO_AT: AtomicUsize = AtomicUsize::new(0);
static KARMA_WARNED: AtomicU32 = AtomicU32::new(0);

#[inline]
const fn karma_index_in_bounds(number: u32, count: u32) -> bool {
    number != 0 && number <= count
}

unsafe fn karma_guarded_lookup(
    list: usize,
    number: u32,
    out: *mut u8,
    what: &'static str,
    count_off: usize,
    orig_slot: &AtomicUsize,
    plain_bytes: usize,
    held_offs: &[usize],
) {
    if list != 0 {
        // SAFETY: non-null title shape list live for this lookup call.
        let count = unsafe { ((list + count_off) as *const u32).read() };
        if karma_index_in_bounds(number, count) {
            let orig = orig_slot.load(Ordering::Acquire);
            if orig != 0 {
                // SAFETY: verified detour trampoline with exact original signature.
                unsafe { std::mem::transmute::<usize, KarmaLookupFn>(orig)(list, number, out) };
            }
            return;
        }
        if KARMA_WARNED.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::warn!(
                what,
                number,
                count,
                "wl7_safety: karma_fills blocked OOB menu shape lookup; returning empty"
            );
        }
    }
    if out.is_null() {
        return;
    }
    let let_go_addr = KARMA_LET_GO_AT.load(Ordering::Acquire);
    // SAFETY: `out` is a writable fill/line struct; `let_go_addr` was verified at install.
    unsafe {
        out.write_bytes(0, plain_bytes);
        if let_go_addr != 0 {
            let let_go = std::mem::transmute::<usize, KarmaLetGoFn>(let_go_addr);
            for &off in held_offs {
                let ptr_slot = out.add(off).cast::<usize>();
                let prev = ptr_slot.replace(0);
                if prev != 0 {
                    let_go(prev);
                }
            }
        } else {
            for &off in held_offs {
                out.add(off).cast::<usize>().write(0);
            }
        }
    }
}

extern "system" fn karma_fill_hook(list: usize, number: u32, out: *mut u8) {
    // SAFETY: invoked by title with exact fill-lookup signature.
    unsafe {
        karma_guarded_lookup(
            list,
            number,
            out,
            "fill",
            rva::karma_fills::FILL_COUNT_OFF,
            &KARMA_FILL_ORIG,
            rva::karma_fills::FILL_PLAIN_BYTES,
            &rva::karma_fills::FILL_HELD_OFFS,
        );
    }
}

extern "system" fn karma_line_hook(list: usize, number: u32, out: *mut u8) {
    // SAFETY: invoked by title with exact line-lookup signature.
    unsafe {
        karma_guarded_lookup(
            list,
            number,
            out,
            "line",
            rva::karma_fills::LINE_COUNT_OFF,
            &KARMA_LINE_ORIG,
            rva::karma_fills::LINE_PLAIN_BYTES,
            &rva::karma_fills::LINE_HELD_OFFS,
        );
    }
}

#[cfg(windows)]
unsafe fn install_karma_fills(base: usize, image_size: usize) -> bool {
    use rva::karma_fills as s;
    if !unsafe {
        matches_rva(base, image_size, s::FILL_RVA, &s::FILL_ENTRY)
            && matches_rva(base, image_size, s::LINE_RVA, &s::LINE_ENTRY)
            && matches_rva(base, image_size, s::LET_GO_RVA, &s::LET_GO_ENTRY)
    } {
        tracing::warn!("wl7_safety: karma_fills bytes mismatch; skipped");
        return false;
    }
    KARMA_LET_GO_AT.store(resolve_rva(base, s::LET_GO_RVA), Ordering::Release);
    let fill_addr = resolve_rva(base, s::FILL_RVA);
    let line_addr = resolve_rva(base, s::LINE_RVA);
    // SAFETY: verified 7-byte non-RIP-relative prologues; single-threaded pre-launch.
    if let Err(e) = unsafe {
        larp_loader::detour(
            fill_addr,
            &s::FILL_ENTRY,
            &[],
            karma_fill_hook as *const () as usize,
            &KARMA_FILL_ORIG,
        )
    } {
        tracing::warn!(%e, "wl7_safety: karma_fills fill detour failed");
        return false;
    }
    if let Err(e) = unsafe {
        larp_loader::detour(
            line_addr,
            &s::LINE_ENTRY,
            &[],
            karma_line_hook as *const () as usize,
            &KARMA_LINE_ORIG,
        )
    } {
        unsafe { restore_bytes(fill_addr, &s::FILL_ENTRY) };
        KARMA_FILL_ORIG.store(0, Ordering::Release);
        tracing::warn!(%e, "wl7_safety: karma_fills line detour failed; rolled back fill");
        return false;
    }
    tracing::info!("wl7_safety: karma_fills active (Scaleform fill/line OOB guards)");
    true
}

// ============================================================================
// 7. `WL-S06` (`[CLEAN-ROOM ONLY]` — 3 retail `1.0.2.1` crash/OOB fixes)
// ============================================================================

static OBJ_FLAG_LOOKUP_AT: AtomicUsize = AtomicUsize::new(0);
static OBJ_FLAG_NULL_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Clean-room replacement for retail `0x044F_4190`: reads `[obj + 0x9C]`,
/// invokes `0x04FA_1860(id)`, guards against a null result (matching sibling
/// function `0x044F_41C0`), and returns bit 6 of `[found + 0xE5D]`.
extern "system" fn wl_s06_object_flag_guard(obj: *const u8) -> u8 {
    if obj.is_null() {
        return 0;
    }
    let lookup_addr = OBJ_FLAG_LOOKUP_AT.load(Ordering::Acquire);
    if lookup_addr == 0 {
        return 0;
    }
    // SAFETY: non-null object pointer with retail `u32` id at `+0x9C`; verified lookup target.
    let found = unsafe {
        let id = obj.add(rva::wl_s06::OBJ_FLAG_ID_OFF).cast::<u32>().read();
        let lookup: unsafe extern "system" fn(u32) -> *const u8 = std::mem::transmute(lookup_addr);
        lookup(id)
    };
    if found.is_null() {
        let n = OBJ_FLAG_NULL_SKIPS.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::warn!(
                n,
                "wl7_safety: WL-S06 object_flag guarded null lookup before [rax+0xE5D]"
            );
        }
        return 0;
    }
    // SAFETY: non-null object returned by retail lookup; matches stock `[rax + 0xE5D]`.
    let byte = unsafe { found.add(rva::wl_s06::OBJ_FLAG_BYTE_OFF).read() };
    (byte & rva::wl_s06::OBJ_FLAG_BIT_MASK) >> rva::wl_s06::OBJ_FLAG_BIT_SHIFT
}

#[cfg(windows)]
unsafe fn install_wl_s06_last_queue(base: usize, image_size: usize) -> bool {
    use rva::wl_s06 as s;
    if !unsafe {
        matches_rva(base, image_size, s::LAST_QUEUE_RVA, &s::LAST_QUEUE_ORIG)
            && matches_rva(base, image_size, s::LAST_QUEUE_EPILOGUE_RVA, &s::LAST_QUEUE_EPILOGUE_ORIG)
    } {
        tracing::warn!("wl7_safety: WL-S06 last_queue bytes mismatch; skipped");
        return false;
    }
    // SAFETY: exact 10-byte in-place replacement inside `.pdata [0x53fea70..0x53feb94]`.
    match unsafe {
        larp_loader::patch(
            resolve_rva(base, s::LAST_QUEUE_RVA),
            &s::LAST_QUEUE_ORIG,
            &s::LAST_QUEUE_PATCH,
        )
    } {
        Ok(()) => {
            tracing::info!("wl7_safety: WL-S06 last_queue active (fixes post-teleport stack underflow)");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: WL-S06 last_queue patch failed");
            false
        }
    }
}

#[cfg(windows)]
unsafe fn install_wl_s06_no_model(base: usize, image_size: usize) -> (bool, bool) {
    use rva::wl_s06 as s;
    let main_ok = if unsafe {
        matches_rva(base, image_size, s::NO_MODEL_ENTRY_RVA, &s::NO_MODEL_ENTRY_ORIG)
            && matches_rva(base, image_size, s::NO_MODEL_EPILOGUE_RVA, &s::NO_MODEL_EPILOGUE_ORIG)
            && matches_rva(base, image_size, s::NO_MODEL_SITE_RVA, &s::NO_MODEL_SITE_ORIG)
    } {
        // SAFETY: exact 7-byte in-place replacement inside `.pdata [0x4e68560..0x4e685c8]`.
        match unsafe {
            larp_loader::patch(
                resolve_rva(base, s::NO_MODEL_SITE_RVA),
                &s::NO_MODEL_SITE_ORIG,
                &s::NO_MODEL_SITE_PATCH,
            )
        } {
            Ok(()) => {
                tracing::info!("wl7_safety: WL-S06 no_model_loaded active (fixes 16 GiB OOB index)");
                true
            }
            Err(e) => {
                tracing::warn!(%e, "wl7_safety: WL-S06 no_model_loaded patch failed");
                false
            }
        }
    } else {
        tracing::warn!("wl7_safety: WL-S06 no_model_loaded bytes mismatch; skipped");
        false
    };

    let helper_ok = if unsafe {
        matches_rva(base, image_size, s::NO_MODEL_BIT_ENTRY_RVA, &s::NO_MODEL_BIT_ENTRY_ORIG)
            && matches_rva(base, image_size, s::NO_MODEL_BIT_SITE_RVA, &s::NO_MODEL_BIT_SITE_ORIG)
    } {
        // SAFETY: exact 7-byte in-place replacement inside leaf helper `0x04E6_85D0`.
        match unsafe {
            larp_loader::patch(
                resolve_rva(base, s::NO_MODEL_BIT_SITE_RVA),
                &s::NO_MODEL_BIT_SITE_ORIG,
                &s::NO_MODEL_BIT_SITE_PATCH,
            )
        } {
            Ok(()) => {
                tracing::info!("wl7_safety: WL-S06 no_model_bit helper active");
                true
            }
            Err(e) => {
                tracing::warn!(%e, "wl7_safety: WL-S06 no_model_bit patch failed");
                false
            }
        }
    } else {
        tracing::warn!("wl7_safety: WL-S06 no_model_bit bytes mismatch; skipped");
        false
    };

    (main_ok, helper_ok)
}

#[cfg(windows)]
unsafe fn install_wl_s06_object_flag(base: usize, image_size: usize) -> bool {
    use rva::wl_s06 as s;
    if !within(image_size, s::OBJ_FLAG_LOOKUP_RVA, 4)
        || !unsafe { matches_rva(base, image_size, s::OBJ_FLAG_FN_RVA, &s::OBJ_FLAG_FN_ORIG) }
    {
        tracing::warn!("wl7_safety: WL-S06 object_flag bytes mismatch; skipped");
        return false;
    }
    OBJ_FLAG_LOOKUP_AT.store(resolve_rva(base, s::OBJ_FLAG_LOOKUP_RVA), Ordering::Release);
    // SAFETY: verified 40-byte `.pdata` function; replacing first 7 bytes leaves
    // `OBJ_FLAG_READ_RVA` intact as VEH defense-in-depth.
    match unsafe {
        larp_loader::replace(
            resolve_rva(base, s::OBJ_FLAG_FN_RVA),
            &s::OBJ_FLAG_FN_ORIG[..s::OBJ_FLAG_ENTRY_LEN],
            wl_s06_object_flag_guard as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!("wl7_safety: WL-S06 object_flag active (guards null+0xE5D)");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: WL-S06 object_flag replace failed");
            false
        }
    }
}

// ============================================================================
// 8. `WL-A05` (`09-darner 602a3fa7` `is_cutscene_playing`, `+0x01D7_B380`)
// ============================================================================

static CUTSCENE_BASE: AtomicUsize = AtomicUsize::new(0);
static CUTSCENE_ORIG: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn can_query_cutscene(active_cutscene_present: bool, running_script_ptr: impl FnOnce() -> usize) -> bool {
    active_cutscene_present || running_script_ptr() != 0
}

#[cfg(windows)]
extern "system" fn is_cutscene_playing_guard() -> u8 {
    let base = CUTSCENE_BASE.load(Ordering::Acquire);
    let orig = CUTSCENE_ORIG.load(Ordering::Acquire);
    if base == 0 || orig == 0 {
        return 0;
    }
    // SAFETY: verified retail globals & helper entries checked at install time.
    unsafe {
        let there = (resolve_rva(base, rva::wl_a05::CUTSCENE_ACTIVE_PTR_RVA) as *const usize)
            .read_volatile()
            != 0;
        let script = || {
            let number: extern "system" fn(*mut u32) =
                std::mem::transmute(resolve_rva(base, rva::wl_a05::SCRIPT_NUMBER_RVA));
            let of: extern "system" fn(u32) -> usize =
                std::mem::transmute(resolve_rva(base, rva::wl_a05::SCRIPT_OF_RVA));
            let mut id = 0u32;
            number(&mut id);
            of(id)
        };
        if !can_query_cutscene(there, script) {
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    "wl7_safety: WL-A05 is_cutscene_playing answered false while no script is running"
                );
            }
            return 0;
        }
        let original: extern "system" fn() -> u8 = std::mem::transmute(orig);
        original()
    }
}

#[cfg(windows)]
unsafe fn install_wl_a05_cutscene(base: usize, image_size: usize) -> bool {
    use rva::wl_a05 as s;
    let num_len = mask_byte_len(s::SCRIPT_NUMBER_MASK);
    if !within(image_size, s::SCRIPT_NUMBER_RVA, num_len)
        || !within(image_size, s::CUTSCENE_ACTIVE_PTR_RVA, size_of::<usize>())
        || !unsafe {
            matches_rva(base, image_size, s::IS_CUTSCENE_PLAYING_RVA, &s::IS_CUTSCENE_PLAYING_ENTRY)
                && matches_rva(base, image_size, s::SCRIPT_OF_RVA, &s::SCRIPT_OF_ENTRY)
        }
    {
        tracing::warn!("wl7_safety: WL-A05 cutscene guard bytes mismatch; skipped");
        return false;
    }
    // SAFETY: bounds checked above; `verify_prologue_bytes` handles `LARP_TLS_DIRECT`
    // and legacy TLS thunks transparently via `PrologueByte::TlsMovGs`.
    let num_slice = unsafe {
        std::slice::from_raw_parts(resolve_rva(base, s::SCRIPT_NUMBER_RVA) as *const u8, num_len)
    };
    if let Err(err) = verify_prologue_bytes("wl_a05_script_number", num_slice, s::SCRIPT_NUMBER_MASK, None) {
        tracing::warn!(%err, "wl7_safety: WL-A05 script-number TLS prologue mismatch; skipped");
        return false;
    }
    CUTSCENE_BASE.store(base, Ordering::Release);
    // SAFETY: verified 12-byte non-RIP-relative prologue; single-threaded pre-launch.
    match unsafe {
        larp_loader::detour(
            resolve_rva(base, s::IS_CUTSCENE_PLAYING_RVA),
            &s::IS_CUTSCENE_PLAYING_ENTRY,
            &[],
            is_cutscene_playing_guard as *const () as usize,
            &CUTSCENE_ORIG,
        )
    } {
        Ok(()) => {
            tracing::info!("wl7_safety: WL-A05 is_cutscene_playing null-script guard active");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: WL-A05 cutscene detour failed");
            false
        }
    }
}

// ============================================================================
// 9. `BNT-126` (GH #92 `shop_menu` null `grcContext` guard on `+0x0290_B11F`)
// ============================================================================

#[cfg(windows)]
static BNT126_CALLEE_AT: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static BNT126_NULL_CTX_WARNED: AtomicBool = AtomicBool::new(false);

#[inline]
fn should_skip_bnt126_call(tls_block: usize, read_grc_ctx: impl FnOnce(usize) -> usize) -> bool {
    tls_block == 0 || read_grc_ctx(tls_block) == 0
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn warn_bnt126_null_ctx_once(tls_block: usize) {
    if !BNT126_NULL_CTX_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            tls_block = format_args!("{tls_block:#x}"),
            "wl7_safety: BNT-126 skipped +0x5cd5f10 call at +0x290b11f (null grcContext in TLS+0x12a8)"
        );
    }
}

#[cfg(windows)]
extern "system" fn bnt126_shop_menu_call_guard() {
    let callee = BNT126_CALLEE_AT.load(Ordering::Acquire);
    if callee == 0 {
        return;
    }
    // SAFETY: reads calling thread's redirected title TLS block (`gs:[0x1480+slot]` or `gs:[0x58][idx]`).
    let tls_block = unsafe { larp_loader::current_title_tls_block() };
    if should_skip_bnt126_call(tls_block, |blk| unsafe {
        ((blk + rva::bnt126::GRC_CONTEXT_TLS_OFF) as *const usize).read()
    }) {
        warn_bnt126_null_ctx_once(tls_block);
        return;
    }
    // SAFETY: verified retail 1.0.2.1 0-arg void Win64 helper (`+0x5cd5f10`).
    let f: unsafe extern "system" fn() = unsafe { std::mem::transmute(callee) };
    unsafe { f() };
}

#[cfg(windows)]
unsafe fn install_bnt126_shop_ctx(base: usize, image_size: usize) -> bool {
    use rva::bnt126 as s;
    if !unsafe {
        matches_rva(base, image_size, s::CALL_SITE_RVA, &s::CALL_SITE_ORIG)
            && matches_rva(base, image_size, s::CALLEE_RVA, &s::CALLEE_ENTRY)
    } {
        tracing::warn!("wl7_safety: BNT-126 call site bytes mismatch; skipped");
        return false;
    }
    BNT126_CALLEE_AT.store(resolve_rva(base, s::CALLEE_RVA), Ordering::Release);
    // SAFETY: verified direct `E8` call site on retail 1.0.2.1 before title threads run.
    match unsafe {
        larp_loader::call_site(
            resolve_rva(base, s::CALL_SITE_RVA),
            &s::CALL_SITE_ORIG,
            bnt126_shop_menu_call_guard as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!("wl7_safety: BNT-126 shop_menu null grcContext caller guard active");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: BNT-126 call_site patch failed");
            false
        }
    }
}

// ============================================================================
// 10. `BNT-127` (GH #92 stale pool handle NULL deref in `+0x0537_B210`)
// ============================================================================

type Bnt127RefFn = unsafe extern "system" fn(*mut u8, u32) -> u32;
type Bnt127LookupFn = unsafe extern "system" fn(u16) -> *mut u8;
type Bnt127PropagateFn = unsafe extern "system" fn(*mut u8, u32, u32);

#[cfg(windows)]
static BNT127_INC_REF_AT: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static BNT127_DEC_REF_AT: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static BNT127_POOL_LOOKUP_AT: AtomicUsize = AtomicUsize::new(0);
static BNT127_NULL_CHILD_WARNED: AtomicBool = AtomicBool::new(false);

#[cold]
#[inline(never)]
fn warn_bnt127_null_child_once(handle: u16, index: u32, count: u32) {
    if !BNT127_NULL_CHILD_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            handle,
            index,
            count,
            "wl7_safety: BNT-127 skipped null child from stale pool handle in +0x537b210"
        );
    }
}

/// Safe Rust equivalent of retail `1.0.2.1` `+0x537B210`: updates `arg3` (`+1`)
/// and `arg2` (`-1`) refcounts in exact title order, then walks `u16` child
/// handles skipping any handle whose `+0x5297A90` lookup returns NULL.
///
/// # Safety
/// `this` must be null or a valid node matching `+0x537B210`'s layout; helper
/// function pointers must match retail `1.0.2.1` ABI.
unsafe fn bnt127_propagate_ref_inner(
    this: *mut u8,
    arg2: u32,
    arg3: u32,
    inc_ref: Bnt127RefFn,
    dec_ref: Bnt127RefFn,
    pool_lookup: Bnt127LookupFn,
) {
    use rva::bnt127 as s;
    if this.is_null() {
        return;
    }
    // SAFETY: verified instruction order `+0x537B21F..+0x537B237` (`inc(arg3)` then `dec(arg2)`).
    unsafe {
        inc_ref(this, arg3);
        dec_ref(this, arg2);
        let count = this.byte_add(s::CHILD_COUNT_OFF).cast::<u32>().read_unaligned();
        if count == 0 {
            return;
        }
        let children = this
            .byte_add(s::CHILD_ARRAY_OFF)
            .cast::<*const u16>()
            .read_unaligned();
        if children.is_null() {
            return;
        }
        for i in 0..count as usize {
            let handle = children.add(i).read_unaligned();
            let child = pool_lookup(handle);
            if child.is_null() {
                warn_bnt127_null_child_once(handle, i as u32, count);
                continue;
            }
            let vtbl = child.cast::<*const usize>().read_unaligned();
            if vtbl.is_null() {
                warn_bnt127_null_child_once(handle, i as u32, count);
                continue;
            }
            let target = vtbl.byte_add(s::VTABLE_PROPAGATE_OFF).read_unaligned();
            if target == 0 {
                continue;
            }
            let f: Bnt127PropagateFn = std::mem::transmute(target);
            f(child, arg2, arg3);
        }
    }
}

#[cfg(windows)]
extern "system" fn bnt127_propagate_ref_guard(this: *mut u8, arg2: u32, arg3: u32) {
    let inc_at = BNT127_INC_REF_AT.load(Ordering::Acquire);
    let dec_at = BNT127_DEC_REF_AT.load(Ordering::Acquire);
    let lookup_at = BNT127_POOL_LOOKUP_AT.load(Ordering::Acquire);
    if inc_at == 0 || dec_at == 0 || lookup_at == 0 {
        return;
    }
    // SAFETY: verified retail 1.0.2.1 helper addresses stored during `install_bnt127_pool_dag`.
    unsafe {
        bnt127_propagate_ref_inner(
            this,
            arg2,
            arg3,
            std::mem::transmute::<usize, Bnt127RefFn>(inc_at),
            std::mem::transmute::<usize, Bnt127RefFn>(dec_at),
            std::mem::transmute::<usize, Bnt127LookupFn>(lookup_at),
        );
    }
}

#[cfg(windows)]
unsafe fn install_bnt127_pool_dag(base: usize, image_size: usize) -> bool {
    use rva::bnt127 as s;
    if !unsafe {
        matches_rva(base, image_size, s::PROPAGATE_RVA, &s::PROPAGATE_PROLOGUE)
            && matches_rva(base, image_size, s::INC_REF_RVA, &s::INC_REF_ENTRY)
            && matches_rva(base, image_size, s::DEC_REF_RVA, &s::DEC_REF_ENTRY)
            && matches_rva(base, image_size, s::POOL_LOOKUP_RVA, &s::POOL_LOOKUP_ENTRY)
    } {
        tracing::warn!("wl7_safety: BNT-127 bytes mismatch; skipped");
        return false;
    }
    BNT127_INC_REF_AT.store(resolve_rva(base, s::INC_REF_RVA), Ordering::Release);
    BNT127_DEC_REF_AT.store(resolve_rva(base, s::DEC_REF_RVA), Ordering::Release);
    BNT127_POOL_LOOKUP_AT.store(resolve_rva(base, s::POOL_LOOKUP_RVA), Ordering::Release);
    // SAFETY: verified 0x82-byte `.pdata` function; first 6 bytes are three whole `push` instructions.
    match unsafe {
        larp_loader::replace(
            resolve_rva(base, s::PROPAGATE_RVA),
            &s::PROPAGATE_PROLOGUE[..s::PROPAGATE_ENTRY_LEN],
            bnt127_propagate_ref_guard as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!("wl7_safety: BNT-127 stale pool handle null guard active (+0x537b210)");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: BNT-127 replace failed");
            false
        }
    }
}

// ============================================================================
// 11. `BNT-139` (null split-pointer guard at `+0x00F0_9180 -> +0x054D_3FB0`)
// ============================================================================

type Bnt139PopulateFn = unsafe extern "system" fn(*mut f32, *mut f32, *mut f32, *mut f32);
type Bnt139GrowFn = unsafe extern "system" fn(i32, u32);

#[cfg(windows)]
static BNT139_BASE: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static BNT139_POPULATE_AT: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static BNT139_GROW_AT: AtomicUsize = AtomicUsize::new(0);
static BNT139_SKIPPED_WARNED: AtomicBool = AtomicBool::new(false);

#[cold]
#[inline(never)]
fn warn_bnt139_skipped_once(reason: &'static str, index: usize, count: usize, split_ptr: u64) {
    if !BNT139_SKIPPED_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            reason,
            index,
            count,
            split_ptr = format_args!("{split_ptr:#x}"),
            "wl7_safety: BNT-139 skipped invalid split-ptr slot in +0x54d3fb0 (guarded +0xf09180)"
        );
    }
}

/// Safe Rust equivalent of retail `1.0.2.1` `+0x54D3FB0` (sole caller
/// `+0x00F09180`): guards null `[0xAB72E08]`, clamps count to `0..=1024`,
/// guards null `hi`/`lo`/`out` arrays, skips slots where
/// `(hi << 32) | lo < 0x20` (avoiding `-0x20` underflow read at
/// `+0x54D4027`), and writes the compacted count into `out_count_slot`.
///
/// # Safety
/// Global slots and callbacks must point to valid storage matching retail
/// `1.0.2.1` `+0x54D3FB0`'s ABI and layout.
unsafe fn bnt139_gather_inner(
    src_ptr_slot: *const *const u8,
    out_arr_slot: *mut *mut u8,
    out_count_slot: *mut u16,
    out_cap_slot: *const u16,
    populate: Bnt139PopulateFn,
    grow: Bnt139GrowFn,
) -> usize {
    use rva::bnt139 as s;
    // SAFETY: verified retail global slots passed by `bnt139_gather_guard` or unit tests.
    unsafe {
        let src = src_ptr_slot.read();
        if src.is_null() {
            out_count_slot.write(0);
            warn_bnt139_skipped_once("null_source_global", 0, 0, 0);
            return 0;
        }
        let raw_count = src.byte_add(s::SOURCE_COUNT_OFF).cast::<i32>().read_unaligned();
        if raw_count <= 0 {
            out_count_slot.write(0);
            return 0;
        }
        let count = (raw_count as usize).min(s::MAX_ENTRIES);
        if raw_count as usize > s::MAX_ENTRIES {
            warn_bnt139_skipped_once("count_clamped", 0, raw_count as usize, 0);
        }
        // Retail `+0xf091c0` writes all four `f32[1024]` output arrays with aligned
        // `vmovaps xmmword` stores (`r14`, `rbx`, `r8`, `rdx`), matching retail's
        // 16-byte-aligned `[rsp + 0x20/0x1020/0x2020/0x3020]` stack buffers.
        #[repr(C, align(16))]
        struct AlignedFloats([f32; rva::bnt139::MAX_ENTRIES]);
        let mut a0 = AlignedFloats([0.0f32; s::MAX_ENTRIES]);
        let mut a1 = AlignedFloats([0.0f32; s::MAX_ENTRIES]);
        let mut a2 = AlignedFloats([0.0f32; s::MAX_ENTRIES]);
        let mut a3 = AlignedFloats([0.0f32; s::MAX_ENTRIES]);
        populate(
            a0.0.as_mut_ptr(),
            a1.0.as_mut_ptr(),
            a2.0.as_mut_ptr(),
            a3.0.as_mut_ptr(),
        );
        let a0 = &a0.0;
        let a1 = &a1.0;
        let a2 = &a2.0;
        let a3 = &a3.0;
        let cap = usize::from(out_cap_slot.read());
        if count > cap {
            let old_count = u32::from(out_count_slot.read());
            grow(count as i32, old_count);
        }
        let final_cap = usize::from(out_cap_slot.read());
        let out_arr = out_arr_slot.read();
        let hi_arr = src
            .byte_add(s::SOURCE_HI_ARRAY_OFF)
            .cast::<*const u32>()
            .read_unaligned();
        let lo_arr = src
            .byte_add(s::SOURCE_LO_ARRAY_OFF)
            .cast::<*const u32>()
            .read_unaligned();
        if out_arr.is_null() || hi_arr.is_null() || lo_arr.is_null() || final_cap == 0 {
            out_count_slot.write(0);
            warn_bnt139_skipped_once("null_array_ptr", 0, count, 0);
            return 0;
        }
        let mut written = 0usize;
        for i in 0..count {
            if written >= final_cap {
                warn_bnt139_skipped_once("out_cap_short", i, count, 0);
                break;
            }
            let hi = u64::from(hi_arr.add(i).read_unaligned());
            let lo = u64::from(lo_arr.add(i).read_unaligned());
            let split_ptr = (hi << 32) | lo;
            if split_ptr < s::SPLIT_PTR_BIAS as u64 {
                warn_bnt139_skipped_once("null_split_ptr", i, count, split_ptr);
                continue;
            }
            let target = (split_ptr as usize) - s::SPLIT_PTR_BIAS;
            let val = (target as *const u64).read_unaligned() & s::PTR_ALIGN_MASK;
            let dst = out_arr.byte_add(written * s::OUT_STRIDE);
            dst.cast::<u64>().write_unaligned(val);
            dst.byte_add(s::OUT_F0_OFF).cast::<f32>().write_unaligned(a0[i]);
            dst.byte_add(s::OUT_F1_OFF).cast::<f32>().write_unaligned(a1[i]);
            dst.byte_add(s::OUT_F2_OFF).cast::<f32>().write_unaligned(a2[i]);
            dst.byte_add(s::OUT_F3_OFF).cast::<f32>().write_unaligned(a3[i]);
            written += 1;
        }
        out_count_slot.write(written as u16);
        written
    }
}

#[cfg(windows)]
extern "system" fn bnt139_gather_guard() {
    use rva::bnt139 as s;
    let base = BNT139_BASE.load(Ordering::Acquire);
    let pop_at = BNT139_POPULATE_AT.load(Ordering::Acquire);
    let grow_at = BNT139_GROW_AT.load(Ordering::Acquire);
    if base == 0 || pop_at == 0 || grow_at == 0 {
        return;
    }
    // SAFETY: verified retail 1.0.2.1 globals and helpers stored by `install_bnt139_split_ptr`.
    unsafe {
        bnt139_gather_inner(
            resolve_rva(base, s::GLOBAL_SOURCE_PTR_RVA) as *const *const u8,
            resolve_rva(base, s::GLOBAL_OUT_ARRAY_RVA) as *mut *mut u8,
            resolve_rva(base, s::GLOBAL_OUT_COUNT_RVA) as *mut u16,
            resolve_rva(base, s::GLOBAL_OUT_CAP_RVA) as *const u16,
            std::mem::transmute::<usize, Bnt139PopulateFn>(pop_at),
            std::mem::transmute::<usize, Bnt139GrowFn>(grow_at),
        );
    }
}

#[cfg(windows)]
unsafe fn install_bnt139_split_ptr(base: usize, image_size: usize) -> bool {
    use rva::bnt139 as s;
    let globals_ok = within(image_size, s::GLOBAL_SOURCE_PTR_RVA, size_of::<usize>())
        && within(image_size, s::GLOBAL_OUT_ARRAY_RVA, size_of::<usize>())
        && within(image_size, s::GLOBAL_OUT_COUNT_RVA, size_of::<u16>())
        && within(image_size, s::GLOBAL_OUT_CAP_RVA, size_of::<u16>());
    if !globals_ok
        || !unsafe {
            matches_rva(base, image_size, s::CALL_SITE_RVA, &s::CALL_SITE_ORIG)
                && matches_rva(base, image_size, s::CALLEE_RVA, &s::CALLEE_ENTRY)
                && matches_rva(base, image_size, s::POPULATE_RVA, &s::POPULATE_ENTRY)
                && matches_rva(base, image_size, s::GROW_RVA, &s::GROW_ENTRY)
        }
    {
        tracing::warn!("wl7_safety: BNT-139 bytes mismatch; skipped");
        return false;
    }
    BNT139_BASE.store(base, Ordering::Release);
    BNT139_POPULATE_AT.store(resolve_rva(base, s::POPULATE_RVA), Ordering::Release);
    BNT139_GROW_AT.store(resolve_rva(base, s::GROW_RVA), Ordering::Release);
    // SAFETY: verified sole direct `E8` call site (+0xF09180 -> +0x54D3FB0) before title threads run.
    match unsafe {
        larp_loader::call_site(
            resolve_rva(base, s::CALL_SITE_RVA),
            &s::CALL_SITE_ORIG,
            bnt139_gather_guard as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!("wl7_safety: BNT-139 null split-ptr guard active (+0xf09180 -> +0x54d3fb0)");
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: BNT-139 call_site patch failed");
            false
        }
    }
}

// ============================================================================
// 12. `BNT-152` (null `rsi` guard at `+0x050B_43EB -> +0x050B_43C3`)
// ============================================================================

/// Checks all six retail `1.0.2.1` windows inside `+0x050B_4170..+0x050B_4440`
/// before permitting the 7-byte intra-function sentinel-`7` redirect.
///
/// # Safety
/// `base` points to at least `image_size` readable bytes of the mapped title image.
unsafe fn bnt152_sites_match(base: usize, image_size: usize) -> bool {
    use rva::bnt152 as s;
    let checks: [(usize, &[u8]); 6] = [
        (s::JAE_OOB_RVA, &s::JAE_OOB_ORIG),
        (s::JE_EMPTY_RVA, &s::JE_EMPTY_ORIG),
        (s::DEREF_RVA, &s::DEREF_ORIG),
        (s::EPILOGUE_RVA, &s::EPILOGUE_ORIG),
        (s::SENTINEL_RVA, &s::SENTINEL_ORIG),
        (s::PATCH_RVA, &s::PATCH_ORIG),
    ];
    checks
        .iter()
        .all(|&(off, want)| unsafe { matches_rva(base, image_size, off, want) })
}

#[cfg(windows)]
unsafe fn install_bnt152_null_rsi(base: usize, image_size: usize) -> bool {
    use rva::bnt152 as s;
    // SAFETY: `base` covers `image_size` readable bytes of the title image.
    if !unsafe { bnt152_sites_match(base, image_size) } {
        tracing::warn!("wl7_safety: BNT-152 bytes mismatch; skipped");
        return false;
    }
    // SAFETY: intra-function 2-byte `jmp short` + 5 NOPs over verified 7-byte block;
    // zero cave, zero stack delta, exact `.pdata` preservation; pre-launch single-threaded.
    match unsafe {
        larp_loader::patch(
            resolve_rva(base, s::PATCH_RVA),
            &s::PATCH_ORIG,
            &s::PATCH_BYTES,
        )
    } {
        Ok(()) => {
            tracing::info!(
                "wl7_safety: BNT-152 null-rsi guard active (+0x50b43eb -> sentinel 7 at +0x50b43c3)"
            );
            true
        }
        Err(e) => {
            tracing::warn!(%e, "wl7_safety: BNT-152 patch failed");
            false
        }
    }
}

// ============================================================================
// Entry point
// ============================================================================

/// Installs all Wave 28 (`NS3-8.1 #11`) retail `1.0.2.1` crash, high-FPS save,
/// script-rate, pool, Scaleform fill/line, clean-room `WL-S06`, and `WL-A05`
/// guards. Safe to call on any build; non-retail hashes and mismatched bytes
/// fail closed cleanly.
pub fn install(blake3_hex: &str, base: usize, image_size: usize, is_series_s: bool) {
    if !BuildId::RETAIL_1_0_2_1.matches_hex(blake3_hex) || base == 0 || image_size == 0 {
        return;
    }
    #[cfg(windows)]
    {
        // SAFETY: verified retail `1.0.2.1` image mapped at `base` (`image_size` bytes),
        // invoked single-threaded before any title thread starts.
        let summary = unsafe {
            let (no_model, no_model_bit) = install_wl_s06_no_model(base, image_size);
            // Bucket 3 Lockhart fixed-heap guard (mirrors `poolfix::install_texture_room`):
            // Series S's tighter fixed game heap traps `0x80000003` at `+0x22106e0` (`rdx=0xf618`)
            // when expanding the 16-byte element pool from 40k -> 60k on top of GPU slab growth.
            let small_pool = if is_series_s {
                tracing::info!(
                    "wl7_safety: small_pool keeping stock 40k count on Series S (Lockhart fixed heap)"
                );
                false
            } else {
                install_small_pool(base, image_size)
            };
            InstallSummary {
                save_wait: install_save_wait(base, image_size),
                script_rate: install_script_rate(base, image_size),
                end_stop: install_end_stop(base, image_size),
                small_pool,
                name_sets: install_name_sets(base, image_size),
                karma_fills: install_karma_fills(base, image_size),
                wl_s06_last_queue: install_wl_s06_last_queue(base, image_size),
                wl_s06_no_model: no_model,
                wl_s06_no_model_bit: no_model_bit,
                wl_s06_object_flag: install_wl_s06_object_flag(base, image_size),
                wl_a05_cutscene: install_wl_a05_cutscene(base, image_size),
                bnt126_shop_ctx: install_bnt126_shop_ctx(base, image_size),
                bnt127_pool_dag: install_bnt127_pool_dag(base, image_size),
                bnt139_split_ptr: install_bnt139_split_ptr(base, image_size),
                bnt152_null_rsi: install_bnt152_null_rsi(base, image_size),
            }
        };
        tracing::info!(
            placed = summary.placed(),
            total = InstallSummary::TOTAL,
            ?summary,
            "wl7_safety: consolidated retail 1.0.2.1 safety pack installed"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_wait_deadlines_handle_rates_zero_and_u32_wrap() {
        assert_eq!(save_wait_deadline_after(0, 0), 0);
        assert_eq!(save_wait_deadline_after(100, 100), 5_100);
        // Wrap landing on 0 is nudged to 1 so deadline == 0 keeps meaning "no deadline".
        assert_eq!(save_wait_deadline_after(0u32.wrapping_sub(5_000), 100), 1);
        assert_eq!(save_wait_deadline_after(0, u32::MAX), 0x7FFF_FFFF);

        let start = u32::MAX - 1_000;
        let dl = save_wait_deadline_after(start, 100);
        assert_eq!(dl, 3_999);
        for elapsed in [0, 1_000, 1_001, 4_999, 5_000] {
            assert_eq!(save_wait_overdue_ms(start.wrapping_add(elapsed), dl), None);
        }
        assert_eq!(save_wait_overdue_ms(start.wrapping_add(5_001), dl), Some(1));
        assert_eq!(save_wait_overdue_ms(12_345, 0), None);
    }

    #[test]
    fn script_rate_caps_only_uncapped_targets_over_300() {
        assert_eq!(script_reported_fps(1_000), 60);
        assert_eq!(script_reported_fps(301), 60);
        assert_eq!(script_reported_fps(300), 300);
        assert_eq!(script_reported_fps(120), 120);
        assert_eq!(script_reported_fps(60), 60);
        assert_eq!(script_reported_fps(30), 30);
    }

    #[test]
    fn small_pool_scaling_and_maker_call_finder() {
        assert_eq!(scaled_small_pool(1_000), 4_000);
        assert_eq!(scaled_small_pool(40_000), rva::small_pool::MAX_ELEMENTS);
        assert_eq!(scaled_small_pool(65_000), 65_000);
        assert!(rva::small_pool::MAX_ELEMENTS < 0xFFFE);

        let len = rva::small_pool::MAKER_END_RVA - rva::small_pool::MAKER_START_RVA;
        let mut maker = vec![0x90u8; len];
        let call_off = rva::small_pool::MAKER_CALL_RVA - rva::small_pool::MAKER_START_RVA;
        maker[8..12].copy_from_slice(&rva::small_pool::POOL_NAME_HASH.to_le_bytes());
        maker[call_off..call_off + 5].copy_from_slice(&rva::small_pool::MAKER_CALL_ORIG);
        assert_eq!(small_pool_call_in(&maker), Some(rva::small_pool::MAKER_CALL_ORIG));

        // Corrupt hash -> rejected.
        maker[8] ^= 1;
        assert_eq!(small_pool_call_in(&maker), None);
    }

    #[test]
    fn name_sets_stub_encoding_and_full_handler() {
        let handler = 0x1122_3344_5566_7788usize;
        let epilogue = 0x8877_6655_4433_2211usize;
        let stub = build_name_sets_stub(handler, epilogue);
        assert!(stub.len() <= 48, "must fit larp_loader::call_stub slot");
        assert_eq!(stub[10], rva::name_sets::CALLER_RSP_OFFSET);
        assert_eq!(&stub[15..17], &[0x48, 0xB8]);
        assert_eq!(u64::from_le_bytes(stub[17..25].try_into().unwrap()), handler as u64);
        assert_eq!(&stub[27..31], &[0x48, 0x83, 0xC4, 0x28]);
        assert_eq!(&stub[31..37], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(u64::from_le_bytes(stub[37..45].try_into().unwrap()), epilogue as u64);

        let mut place = NamePlace {
            groups: 1,
            end: 1,
            at: 1,
            new: true,
        };
        let ret = name_set_full(&raw mut place, 2, 0x2000, 0x3000);
        assert_eq!(ret, &raw mut place);
        assert_eq!(
            place,
            NamePlace {
                groups: 0x2000,
                end: 32,
                at: 32,
                new: false,
            }
        );
    }

    #[test]
    fn karma_fills_bounds_and_safe_release() {
        static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        static RELEASED: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn mock_let_go(obj: usize) {
            RELEASED.fetch_add(obj, Ordering::Relaxed);
        }
        unsafe extern "system" fn mock_orig(_: usize, number: u32, out: *mut u8) {
            // SAFETY: valid test output buffer.
            unsafe { out.cast::<u32>().write(number) };
        }

        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!karma_index_in_bounds(0, 3));
        assert!(karma_index_in_bounds(1, 3));
        assert!(karma_index_in_bounds(3, 3));
        assert!(!karma_index_in_bounds(4, 3));
        assert!(!karma_index_in_bounds(1, 0));

        RELEASED.store(0, Ordering::Relaxed);
        KARMA_LET_GO_AT.store(mock_let_go as *const () as usize, Ordering::Release);
        KARMA_FILL_ORIG.store(mock_orig as *const () as usize, Ordering::Release);
        KARMA_LINE_ORIG.store(mock_orig as *const () as usize, Ordering::Release);

        let mut list = [0u32; 16];
        list[rva::karma_fills::FILL_COUNT_OFF / 4] = 3;
        list[rva::karma_fills::LINE_COUNT_OFF / 4] = 2;

        // Fill: in-bounds passes through, OOB zeroes + releases +8.
        let mut fill_out = [7u64, 0x40, 9];
        karma_fill_hook(list.as_ptr() as usize, 3, fill_out.as_mut_ptr().cast());
        assert_eq!((fill_out[0] as u32, fill_out[1], RELEASED.load(Ordering::Relaxed)), (3, 0x40, 0));
        karma_fill_hook(list.as_ptr() as usize, 258, fill_out.as_mut_ptr().cast());
        assert_eq!((fill_out[0] as u32, fill_out[1], fill_out[2], RELEASED.load(Ordering::Relaxed)), (0, 0, 9, 0x40));

        // Line: OOB zeroes 0x14 plain bytes and releases both held slots at +0x18 and +0x20.
        RELEASED.store(0, Ordering::Relaxed);
        let mut line_out = [0xAAu64, 0xBB, 0xCC, 0x100, 0x200, 0x999];
        karma_line_hook(list.as_ptr() as usize, 99, line_out.as_mut_ptr().cast());
        assert_eq!(line_out[0], 0);
        assert_eq!(line_out[1], 0);
        assert_eq!(line_out[2] as u32, 0);
        assert_eq!((line_out[3], line_out[4], line_out[5]), (0, 0, 0x999));
        assert_eq!(RELEASED.load(Ordering::Relaxed), 0x300);
    }

    #[test]
    fn wl_s06_object_flag_guard_handles_null_and_extracts_bit_6() {
        static LOOKUP_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        static TARGET_BUF: std::sync::Mutex<[u8; 0xF00]> = std::sync::Mutex::new([0u8; 0xF00]);
        static TARGET_PTR: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn mock_lookup(id: u32) -> *const u8 {
            if id == 0xDEAD {
                std::ptr::null()
            } else {
                TARGET_PTR.load(Ordering::Acquire) as *const u8
            }
        }

        let _guard = LOOKUP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut buf = TARGET_BUF.lock().unwrap_or_else(|e| e.into_inner());
        TARGET_PTR.store(buf.as_ptr() as usize, Ordering::Release);
        OBJ_FLAG_LOOKUP_AT.store(mock_lookup as *const () as usize, Ordering::Release);

        assert_eq!(wl_s06_object_flag_guard(std::ptr::null()), 0);
        let mut obj = [0u8; 0xB0];
        obj[rva::wl_s06::OBJ_FLAG_ID_OFF..rva::wl_s06::OBJ_FLAG_ID_OFF + 4]
            .copy_from_slice(&0xDEADu32.to_le_bytes());
        assert_eq!(wl_s06_object_flag_guard(obj.as_ptr()), 0);

        obj[rva::wl_s06::OBJ_FLAG_ID_OFF..rva::wl_s06::OBJ_FLAG_ID_OFF + 4]
            .copy_from_slice(&42u32.to_le_bytes());
        buf[rva::wl_s06::OBJ_FLAG_BYTE_OFF] = 0xBF;
        assert_eq!(wl_s06_object_flag_guard(obj.as_ptr()), 0);
        buf[rva::wl_s06::OBJ_FLAG_BYTE_OFF] = 0x40;
        assert_eq!(wl_s06_object_flag_guard(obj.as_ptr()), 1);
        buf[rva::wl_s06::OBJ_FLAG_BYTE_OFF] = 0xFF;
        assert_eq!(wl_s06_object_flag_guard(obj.as_ptr()), 1);
    }

    #[cfg(windows)]
    #[test]
    fn wl_s06_last_queue_patch_exits_when_count_hits_zero() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        fn run_snippet(bytes: &[u8], count: u32) -> (bool, u32, u32) {
            const FROM: usize = 0x60;
            // push rsi; mov rsi, rcx; jmp FROM
            let mut code = vec![0x56, 0x48, 0x89, 0xCE, 0xEB, (FROM - 6) as u8];
            // Loop target 0x47 bytes before FROM (matching 0x053F_EB7B - 0x053F_EB34 == 0x47):
            // bts rax, 32; pop rsi; ret
            code.resize(FROM - 0x47, 0xCC);
            code.extend([0x48, 0x0F, 0xBA, 0xE8, 0x20, 0x5E, 0xC3]);
            code.resize(FROM, 0xCC);
            code.extend_from_slice(bytes);
            // Epilogue immediately behind snippet: pop rsi; ret
            code.extend([0x5E, 0xC3]);
            let mut list = [64u32, count];
            // SAFETY: executable test page holding balanced push/pop code.
            let out = unsafe {
                let page = VirtualAlloc(
                    std::ptr::null(),
                    code.len(),
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                );
                assert!(!page.is_null());
                std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast::<u8>(), code.len());
                let func: extern "system" fn(*mut [u32; 2]) -> u64 = std::mem::transmute(page);
                let out = func(&raw mut list);
                VirtualFree(page, 0, MEM_RELEASE);
                out
            };
            assert_eq!(list[0], 64);
            ((out >> 32) == 1, out as u32, list[1])
        }

        for count in [64, 3, 2] {
            assert_eq!(run_snippet(&rva::wl_s06::LAST_QUEUE_ORIG, count), (true, count - 1, count - 1));
            assert_eq!(run_snippet(&rva::wl_s06::LAST_QUEUE_PATCH, count), (true, count - 1, count - 1));
        }
        assert_eq!(run_snippet(&rva::wl_s06::LAST_QUEUE_ORIG, 1), (true, 0, 0));
        assert_eq!(run_snippet(&rva::wl_s06::LAST_QUEUE_PATCH, 1), (false, 0, 0));
    }

    #[cfg(windows)]
    #[test]
    fn wl_s06_no_model_loaded_patch_returns_zero_for_invalid_sentinel() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        // Replicate exact retail function layout `0x04E6_8560..0x04E6_85C8` (104 bytes)
        // with patched sentinel branch `NO_MODEL_SITE_PATCH` at `+0x61`.
        let mut func = vec![0xCCu8; 0x68];
        func[0..22].copy_from_slice(&rva::wl_s06::NO_MODEL_ENTRY_ORIG);
        // Valid-id body (+0x16..+0x35): return 1 via epilogue at +0x35.
        func[0x16..0x1D].copy_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xEB, 0x18]);
        let epil_off = rva::wl_s06::NO_MODEL_EPILOGUE_RVA - rva::wl_s06::NO_MODEL_ENTRY_RVA;
        assert_eq!(epil_off, 0x35);
        func[epil_off..epil_off + 7].copy_from_slice(&rva::wl_s06::NO_MODEL_EPILOGUE_ORIG);
        let site_off = rva::wl_s06::NO_MODEL_SITE_RVA - rva::wl_s06::NO_MODEL_ENTRY_RVA;
        assert_eq!(site_off, 0x61);
        func[site_off..site_off + 7].copy_from_slice(&rva::wl_s06::NO_MODEL_SITE_PATCH);

        // SAFETY: self-contained executable test page with exact retail stack frame.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            );
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(func.as_ptr(), page.cast::<u8>(), func.len());
            let is_loaded: extern "system" fn(u32) -> u8 = std::mem::transmute(page);
            assert_eq!(is_loaded(0x0FFF_FFFF), 0);
            assert_eq!(is_loaded(0xFFFF_FFFF), 0);
            assert_eq!(is_loaded(0x0000_0042), 1);
            VirtualFree(page, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn wl_a05_cutscene_predicate_and_non_retail_install_are_fail_closed() {
        assert!(!can_query_cutscene(false, || 0));
        assert!(can_query_cutscene(false, || 0x1000));
        assert!(can_query_cutscene(true, || unreachable!("active cutscene short-circuits script lookup")));

        // Wrong build hash or empty image never dereferences `base`.
        install("not-retail-build", 0, 0, false);
        install(BuildId::RETAIL_1_0_2_1.blake3_hex, 0, 0, true);
    }

    #[test]
    fn bnt126_null_grc_context_predicate_skips_missing_tls_or_ctx() {
        assert!(should_skip_bnt126_call(0, |_| unreachable!("null tls skips read")));
        assert!(should_skip_bnt126_call(0x1000, |_| 0));
        assert!(!should_skip_bnt126_call(0x1000, |blk| {
            assert_eq!(blk, 0x1000);
            0x2000
        }));
    }

    #[test]
    fn bnt127_propagate_ref_skips_null_child_and_invokes_valid_children() {
        use std::sync::Mutex;

        #[repr(C)]
        struct FakeChild {
            vtbl: *const usize,
            id: u32,
        }
        #[repr(C, align(8))]
        struct FakeNode([u8; 0x28]);

        static TEST_LOCK: Mutex<()> = Mutex::new(());
        static EVENTS: Mutex<Vec<(u8, u32, u32)>> = Mutex::new(Vec::new());
        static CHILD_A: AtomicUsize = AtomicUsize::new(0);
        static CHILD_B: AtomicUsize = AtomicUsize::new(0);
        static CHILD_NULL_VTBL: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn mock_inc(_this: *mut u8, arg3: u32) -> u32 {
            EVENTS.lock().unwrap().push((1, arg3, 0));
            1
        }
        unsafe extern "system" fn mock_dec(_this: *mut u8, arg2: u32) -> u32 {
            EVENTS.lock().unwrap().push((2, arg2, 0));
            0
        }
        unsafe extern "system" fn mock_lookup(handle: u16) -> *mut u8 {
            match handle {
                10 => CHILD_A.load(Ordering::Acquire) as *mut u8,
                20 => CHILD_B.load(Ordering::Acquire) as *mut u8,
                30 => CHILD_NULL_VTBL.load(Ordering::Acquire) as *mut u8,
                _ => std::ptr::null_mut(),
            }
        }
        unsafe extern "system" fn mock_child_propagate(child: *mut u8, arg2: u32, arg3: u32) {
            // SAFETY: valid test `FakeChild`.
            let id = unsafe { (*child.cast::<FakeChild>()).id };
            EVENTS.lock().unwrap().push((3, id, (arg2 << 16) | arg3));
        }

        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        EVENTS.lock().unwrap().clear();

        let mut vtbl = [0usize; 12];
        vtbl[rva::bnt127::VTABLE_PROPAGATE_OFF / size_of::<usize>()] =
            mock_child_propagate as *const () as usize;
        let mut child_a = FakeChild { vtbl: vtbl.as_ptr(), id: 100 };
        let mut child_b = FakeChild { vtbl: vtbl.as_ptr(), id: 200 };
        let mut child_null_vtbl = FakeChild { vtbl: std::ptr::null(), id: 300 };
        CHILD_A.store((&raw mut child_a) as usize, Ordering::Release);
        CHILD_B.store((&raw mut child_b) as usize, Ordering::Release);
        CHILD_NULL_VTBL.store((&raw mut child_null_vtbl) as usize, Ordering::Release);

        // Null `this` is a safe no-op.
        unsafe {
            bnt127_propagate_ref_inner(std::ptr::null_mut(), 2, 5, mock_inc, mock_dec, mock_lookup);
        }
        assert!(EVENTS.lock().unwrap().is_empty());

        // Non-zero count with null children array updates refcounts and exits cleanly.
        let mut node = FakeNode([0u8; 0x28]);
        unsafe {
            node.0
                .as_mut_ptr()
                .byte_add(rva::bnt127::CHILD_COUNT_OFF)
                .cast::<u32>()
                .write_unaligned(3);
            bnt127_propagate_ref_inner(node.0.as_mut_ptr(), 2, 5, mock_inc, mock_dec, mock_lookup);
        }
        assert_eq!(*EVENTS.lock().unwrap(), vec![(1, 5, 0), (2, 2, 0)]);

        // Mixed handles: valid (10), stale null (0x1234), null vtable (30), valid (20).
        EVENTS.lock().unwrap().clear();
        let handles: [u16; 4] = [10, 0x1234, 30, 20];
        unsafe {
            node.0
                .as_mut_ptr()
                .byte_add(rva::bnt127::CHILD_COUNT_OFF)
                .cast::<u32>()
                .write_unaligned(handles.len() as u32);
            node.0
                .as_mut_ptr()
                .byte_add(rva::bnt127::CHILD_ARRAY_OFF)
                .cast::<*const u16>()
                .write_unaligned(handles.as_ptr());
            bnt127_propagate_ref_inner(node.0.as_mut_ptr(), 3, 7, mock_inc, mock_dec, mock_lookup);
        }
        assert_eq!(
            *EVENTS.lock().unwrap(),
            vec![
                (1, 7, 0),
                (2, 3, 0),
                (3, 100, (3 << 16) | 7),
                (3, 200, (3 << 16) | 7),
            ]
        );
    }

    #[test]
    fn bnt139_gather_skips_null_split_ptr_compacts_output_and_clamps_count() {
        use std::sync::Mutex;

        static TEST_LOCK: Mutex<()> = Mutex::new(());
        static POP_CALLS: AtomicU32 = AtomicU32::new(0);
        static GROW_CALLS: AtomicU32 = AtomicU32::new(0);
        static OUT_SLOT_PTR: AtomicUsize = AtomicUsize::new(0);
        static CAP_SLOT_PTR: AtomicUsize = AtomicUsize::new(0);
        static GROW_BACKING_PTR: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn mock_populate(
            a0: *mut f32,
            a1: *mut f32,
            a2: *mut f32,
            a3: *mut f32,
        ) {
            POP_CALLS.fetch_add(1, Ordering::Relaxed);
            for (name, p) in [("a0", a0), ("a1", a1), ("a2", a2), ("a3", a3)] {
                assert_eq!((p as usize) % 16, 0, "{name} must be 16-byte aligned for vmovaps");
            }
            // SAFETY: caller passes 16-byte-aligned `[f32; 1024]` arrays.
            unsafe {
                for i in 0..4usize {
                    a0.add(i).write(10.0 + i as f32);
                    a1.add(i).write(20.0 + i as f32);
                    a2.add(i).write(30.0 + i as f32);
                    a3.add(i).write(40.0 + i as f32);
                }
            }
        }
        unsafe extern "system" fn mock_grow(new_count: i32, _old_count: u32) {
            GROW_CALLS.fetch_add(1, Ordering::Relaxed);
            let out_slot = OUT_SLOT_PTR.load(Ordering::Acquire) as *mut *mut u8;
            let cap_slot = CAP_SLOT_PTR.load(Ordering::Acquire) as *mut u16;
            let backing = GROW_BACKING_PTR.load(Ordering::Acquire) as *mut u8;
            // SAFETY: valid test slots and backing buffer held for the test scope.
            unsafe {
                out_slot.write(backing);
                cap_slot.write(new_count as u16);
            }
        }

        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        POP_CALLS.store(0, Ordering::Relaxed);
        GROW_CALLS.store(0, Ordering::Relaxed);

        let mut out_arr: *mut u8 = std::ptr::null_mut();
        let mut out_count: u16 = 99;
        let mut out_cap: u16 = 0;
        let mut backing = vec![0xAAu8; rva::bnt139::OUT_STRIDE * 4];
        OUT_SLOT_PTR.store((&raw mut out_arr) as usize, Ordering::Release);
        CAP_SLOT_PTR.store((&raw mut out_cap) as usize, Ordering::Release);
        GROW_BACKING_PTR.store(backing.as_mut_ptr() as usize, Ordering::Release);

        // 1. Null source global zeroes out_count and skips populate/grow.
        let mut src_ptr: *const u8 = std::ptr::null();
        let n = unsafe {
            bnt139_gather_inner(
                &raw const src_ptr,
                &raw mut out_arr,
                &raw mut out_count,
                &raw const out_cap,
                mock_populate,
                mock_grow,
            )
        };
        assert_eq!((n, out_count, POP_CALLS.load(Ordering::Relaxed), GROW_CALLS.load(Ordering::Relaxed)), (0, 0, 0, 0));

        // 2. Mixed valid + null (0) + underflow (0x10) + valid split pointers compact cleanly.
        let mut obj_a = [0u64; 8];
        let mut obj_b = [0u64; 8];
        obj_a[0] = 0x1122_3344_5566_778F; // low nibble cleared by PTR_ALIGN_MASK
        obj_b[0] = 0x99AA_BBCC_DDEE_FF13;
        let split_a = (&raw const obj_a as usize + rva::bnt139::SPLIT_PTR_BIAS) as u64;
        let split_b = (&raw const obj_b as usize + rva::bnt139::SPLIT_PTR_BIAS) as u64;
        let hi: [u32; 4] = [(split_a >> 32) as u32, 0, 0, (split_b >> 32) as u32];
        let lo: [u32; 4] = [split_a as u32, 0, 0x10, split_b as u32];

        let mut src_obj = [0u8; 0x60];
        unsafe {
            src_obj
                .as_mut_ptr()
                .byte_add(rva::bnt139::SOURCE_HI_ARRAY_OFF)
                .cast::<*const u32>()
                .write_unaligned(hi.as_ptr());
            src_obj
                .as_mut_ptr()
                .byte_add(rva::bnt139::SOURCE_LO_ARRAY_OFF)
                .cast::<*const u32>()
                .write_unaligned(lo.as_ptr());
            src_obj
                .as_mut_ptr()
                .byte_add(rva::bnt139::SOURCE_COUNT_OFF)
                .cast::<i32>()
                .write_unaligned(4);
        }
        src_ptr = src_obj.as_ptr();
        let n = unsafe {
            bnt139_gather_inner(
                &raw const src_ptr,
                &raw mut out_arr,
                &raw mut out_count,
                &raw const out_cap,
                mock_populate,
                mock_grow,
            )
        };
        assert_eq!((n, out_count, out_cap, POP_CALLS.load(Ordering::Relaxed), GROW_CALLS.load(Ordering::Relaxed)), (2, 2, 4, 1, 1));
        unsafe {
            let e0 = backing.as_ptr();
            let e1 = backing.as_ptr().byte_add(rva::bnt139::OUT_STRIDE);
            assert_eq!(e0.cast::<u64>().read_unaligned(), 0x1122_3344_5566_7780);
            assert_eq!(e0.byte_add(rva::bnt139::OUT_F0_OFF).cast::<f32>().read_unaligned(), 10.0);
            assert_eq!(e0.byte_add(rva::bnt139::OUT_F3_OFF).cast::<f32>().read_unaligned(), 40.0);
            // Trailing 8 bytes (+0x18..+0x20) left untouched matching retail.
            assert_eq!(e0.byte_add(0x18).read(), 0xAA);
            assert_eq!(e1.cast::<u64>().read_unaligned(), 0x99AA_BBCC_DDEE_FF10);
            assert_eq!(e1.byte_add(rva::bnt139::OUT_F0_OFF).cast::<f32>().read_unaligned(), 13.0);
            assert_eq!(e1.byte_add(rva::bnt139::OUT_F3_OFF).cast::<f32>().read_unaligned(), 43.0);
        }

        // 3. Negative count zeroes out_count and exits before populate/grow.
        unsafe {
            src_obj
                .as_mut_ptr()
                .byte_add(rva::bnt139::SOURCE_COUNT_OFF)
                .cast::<i32>()
                .write_unaligned(-5);
        }
        let n = unsafe {
            bnt139_gather_inner(
                &raw const src_ptr,
                &raw mut out_arr,
                &raw mut out_count,
                &raw const out_cap,
                mock_populate,
                mock_grow,
            )
        };
        assert_eq!((n, out_count, POP_CALLS.load(Ordering::Relaxed), GROW_CALLS.load(Ordering::Relaxed)), (0, 0, 1, 1));
    }

    #[test]
    fn bnt152_site_matcher_and_patch_fail_closed_on_any_mismatch() {
        use rva::bnt152 as s;
        let span = s::FN_END_RVA - s::FN_START_RVA;
        let mut fake = vec![0xCCu8; span];
        for (off, bytes) in [
            (s::JAE_OOB_RVA, &s::JAE_OOB_ORIG[..]),
            (s::JE_EMPTY_RVA, &s::JE_EMPTY_ORIG[..]),
            (s::DEREF_RVA, &s::DEREF_ORIG[..]),
            (s::EPILOGUE_RVA, &s::EPILOGUE_ORIG[..]),
            (s::SENTINEL_RVA, &s::SENTINEL_ORIG[..]),
            (s::PATCH_RVA, &s::PATCH_ORIG[..]),
        ] {
            let rel = off - s::FN_START_RVA;
            fake[rel..rel + bytes.len()].copy_from_slice(bytes);
        }
        // Shift base so `resolve_rva(fake_base, off)` lands inside `fake`.
        let fake_base = fake.as_ptr() as usize - s::FN_START_RVA;
        let fake_size = s::FN_END_RVA;
        // SAFETY: `bnt152_sites_match` only reads the six verified ranges inside `fake`.
        assert!(unsafe { bnt152_sites_match(fake_base, fake_size) });

        // Truncated image size must fail closed.
        assert!(!unsafe { bnt152_sites_match(fake_base, s::PATCH_RVA + 6) });

        // Any 1-byte mutation in any checked site must fail closed.
        for off in [
            s::JAE_OOB_RVA,
            s::JE_EMPTY_RVA,
            s::DEREF_RVA,
            s::EPILOGUE_RVA,
            s::SENTINEL_RVA,
            s::PATCH_RVA,
        ] {
            let idx = off - s::FN_START_RVA;
            fake[idx] ^= 0x01;
            assert!(!unsafe { bnt152_sites_match(fake_base, fake_size) });
            fake[idx] ^= 0x01;
        }
        assert!(unsafe { bnt152_sites_match(fake_base, fake_size) });

        // Confirm `PATCH_BYTES` encodes `jmp short +0x50b43c3; nop x5`.
        let target = (s::PATCH_RVA + 2).wrapping_add_signed(s::PATCH_BYTES[1] as i8 as isize);
        assert_eq!(s::PATCH_BYTES[0], 0xEB);
        assert_eq!(target, s::SENTINEL_RVA);
        assert_eq!(&s::PATCH_BYTES[2..], &[0x90; 5]);
    }
}
