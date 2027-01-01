// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from `20-tequila @ 69ede667` (`dd-drs`), GPL-3.0-or-later.
// Rewritten with `.pdata`-safe `.seh_proc` `global_asm!` thunks (zero naked functions)
// and default-ON single-path behavior (stripped `LARP_RT_STEADY_OBJECTS`).

//! Keeps objects at the edge of the ray-traced reflection angular-size cutoff
//! from flickering in and out with camera sway (`W37-A11`).
//!
//! Moving objects (people and vehicles) stay until their apparent angle falls
//! below [`STAY`] (85%, 15% hysteresis) of the engine's cutoff; static objects
//! stay until [`STAY_STILL`] (92%, 8% hysteresis). Nothing enters the RT scene
//! earlier or farther away than the engine permits. Static objects are only
//! tracked inside the narrow band `[STAY_STILL * LONG_GONE, FAR_FROM_IT]` so
//! thousands of far/near static props add negligible overhead.
//!
//! All retail `1.0.2.1` RVAs, offsets, and instruction byte guards live in
//! `larp_titledb::rvadb::steady_reflections`. Fails closed on any build hash
//! or byte mismatch.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

use larp_loader::larp_titledb::RETAIL_1_0_2_1_BLAKE3;
use larp_loader::larp_titledb::rvadb::{resolve_rva, steady_reflections as spec};

const KINDS: usize = spec::KIND_MASK.count_ones() as usize;

/// How much of the engine's angle is enough to stay for cars and people (15% hysteresis).
const STAY: f32 = 0.85;
/// The same for static objects (8% hysteresis).
const STAY_STILL: f32 = 0.92;
/// Static objects at or above this share of the cutoff are not tracked.
const FAR_FROM_IT: f32 = 1.15;
/// Static objects below this share of [`STAY_STILL`] are not looked up.
const LONG_GONE: f32 = 0.8;
/// How many frames an object counts as having been present recently.
const MOMENT: u64 = 8;

const SETS: usize = 2048;
const WAYS: usize = 4;
const FRAME_BITS: u32 = 14;
const FRAMES: u64 = (1 << FRAME_BITS) - 1;

struct Memory([AtomicU64; SETS * WAYS]);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Who(u64);

impl Who {
    /// Object addresses have 47 bits and are aligned to 16 bytes.
    fn new(object: usize, call: usize, phase_bit: u32) -> Self {
        let whose = (object as u64 >> 4) << 7 | (call as u64 & 1) << 6 | u64::from(phase_bit & 63);
        Self(whose << FRAME_BITS)
    }

    /// MurmurHash3 finalizer spreads evenly-spaced pool addresses across sets.
    fn set(self) -> usize {
        let mut mixed = self.0 ^ (self.0 >> 33);
        mixed = mixed.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        mixed ^= mixed >> 33;
        mixed = mixed.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        (mixed ^ (mixed >> 33)) as usize % SETS
    }
}

fn age(entry: u64, now: u64) -> u64 {
    now.wrapping_sub(entry) & FRAMES
}

impl Memory {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; SETS * WAYS])
    }

    fn places(&self, who: Who) -> &[AtomicU64] {
        &self.0[who.set() * WAYS..][..WAYS]
    }

    fn was_there(&self, who: Who, now: u64) -> bool {
        self.places(who)
            .iter()
            .map(|place| place.load(Relaxed))
            .any(|entry| (entry & !FRAMES) == who.0 && age(entry, now) <= MOMENT)
    }

    fn is_gone(&self, who: Who) {
        for place in self.places(who) {
            let entry = place.load(Relaxed);
            if (entry & !FRAMES) == who.0 {
                let _ = place.compare_exchange(entry, 0, Relaxed, Relaxed);
            }
        }
    }

    fn is_there(&self, who: Who, now: u64) {
        let new = who.0 | (now & FRAMES);
        let mut oldest: Option<(&AtomicU64, u64)> = None;
        for place in self.places(who) {
            let entry = place.load(Relaxed);
            if (entry & !FRAMES) == who.0 {
                return place.store(new, Relaxed);
            }
            let older = |than: u64| than != 0 && (entry == 0 || age(entry, now) > age(than, now));
            if oldest.is_none_or(|(_, than)| older(than)) {
                oldest = Some((place, entry));
            }
        }
        if let Some((place, entry)) = oldest {
            let _ = place.compare_exchange(entry, new, Relaxed, Relaxed);
        }
    }
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static MEMORY: Memory = Memory::new();
static HELD: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
struct Edges {
    stay: f32,
    far_from_it: f32,
    long_gone: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum At {
    Elsewhere,
    TheEdge,
    Below,
}

impl Edges {
    fn new(kind: usize, angle: f32) -> Self {
        let of = |share: f32| (angle * share).clamp(0.0, 80.0).to_radians().tan();
        if spec::MOVING_KINDS.contains(&kind) {
            return Self {
                stay: of(STAY),
                far_from_it: f32::INFINITY,
                long_gone: 0.0,
            };
        }
        Self {
            stay: of(STAY_STILL),
            far_from_it: of(FAR_FROM_IT),
            long_gone: of(STAY_STILL * LONG_GONE),
        }
    }

    fn at(self, radius: f32, distance: f32) -> At {
        let large = |edge: f32| radius >= distance * edge;
        if radius <= 0.0 || !large(self.long_gone) || large(self.far_from_it) {
            At::Elsewhere
        } else if large(self.stay) {
            At::TheEdge
        } else {
            At::Below
        }
    }
}

type TestFn = unsafe extern "system" fn(usize, usize, *const f32, i32);

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "C" {
    fn larp_steady_refl_from_camera();
    fn larp_steady_refl_through_openings();
}

// .pdata-safe Win64 thunks called via `larp_loader::call_site` at `spec::CALLS`.
// On entry `rsp` points to the return address into the visibility scan (`rsp % 16 == 8`).
// After `sub rsp, 0x28` (`rsp % 16 == 0`, 32-byte shadow space), `[rsp + 0x30]` equals
// `entry_rsp + 8`, which is the scan's stack frame base passed as `rcx` while preserving
// `rdx` (`batch`), `r8` (`distances`), and `r9d` (`groups`).
#[cfg(all(windows, target_arch = "x86_64"))]
std::arch::global_asm!(
    "
    .globl larp_steady_refl_from_camera
    .def larp_steady_refl_from_camera; .scl 2; .type 32; .endef
    .seh_proc larp_steady_refl_from_camera
larp_steady_refl_from_camera:
    sub rsp, 0x28
    .seh_stackalloc 0x28
    .seh_endprologue
    lea rcx, [rsp + 0x30]
    call {with_distances}
    add rsp, 0x28
    ret
    .seh_endproc

    .globl larp_steady_refl_through_openings
    .def larp_steady_refl_through_openings; .scl 2; .type 32; .endef
    .seh_proc larp_steady_refl_through_openings
larp_steady_refl_through_openings:
    sub rsp, 0x28
    .seh_stackalloc 0x28
    .seh_endprologue
    lea rcx, [rsp + 0x30]
    call {with_ways}
    add rsp, 0x28
    ret
    .seh_endproc
    ",
    with_distances = sym with_distances,
    with_ways = sym with_ways,
);

#[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
unsafe extern "system" fn with_distances(
    scan: usize,
    batch: usize,
    distances: *const f32,
    groups: i32,
) {
    // SAFETY: scan frame and original arguments forwarded from `spec::CALLS[0]`.
    unsafe { test(0, scan, batch, distances, groups) }
}

#[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
unsafe extern "system" fn with_ways(
    scan: usize,
    batch: usize,
    distances: *const f32,
    groups: i32,
) {
    // SAFETY: scan frame and original arguments forwarded from `spec::CALLS[1]`.
    unsafe { test(1, scan, batch, distances, groups) }
}

/// # Safety
/// Arguments are those of a call to `spec::TEST_RVA` with `scan` in place of `phase`.
unsafe fn test(call: usize, scan: usize, batch: usize, distances: *const f32, groups: i32) {
    let base = BASE.load(Acquire);
    // SAFETY: verified retail image base, original callee, and frame counter global.
    unsafe {
        let engines: TestFn = std::mem::transmute(resolve_rva(base, spec::TEST_RVA));
        let phase = ((scan + spec::SCAN_PHASE) as *const usize).read();
        let now = u64::from((resolve_rva(base, spec::FRAME_RVA) as *const u32).read_volatile());
        let lists = Lists::of(scan, batch, distances, groups);
        hold(&MEMORY, call, now, lists, || {
            engines(phase, batch, distances, groups)
        });
    }
}

struct Lists {
    entries: usize,
    phase_bit: u32,
    angles: *const f32,
    kinds: *const u32,
    radii: *const f32,
    left_out: *mut u64,
    places: *const u32,
    distances: *const f32,
    numbers: *const u32,
    objects: usize,
    first: usize,
    apart: usize,
}

impl Lists {
    /// # Safety
    /// `scan` is the visibility scan frame and other arguments match `spec::TEST_RVA`.
    unsafe fn of(scan: usize, batch: usize, distances: *const f32, groups: i32) -> Option<Self> {
        let entries = usize::try_from(groups).ok().filter(|groups| *groups > 0)? * 4;
        // SAFETY: by contract.
        unsafe {
            let at = |of: usize, field: usize| {
                (of != 0)
                    .then(|| ((of + field) as *const usize).read())
                    .filter(|to| *to != 0)
            };
            let (phase, given, task) = (
                at(scan, spec::SCAN_PHASE)?,
                at(scan, spec::SCAN_GIVEN)?,
                at(scan, spec::SCAN_TASK)?,
            );
            let container = at(task, spec::CONTAINER)?;
            let (objects, apart) =
                if ((container + spec::CONTAINER_FORM) as *const u8).read() & 1 != 0 {
                    (at(container, spec::CONTAINER_OBJECTS)?, size_of::<usize>())
                } else {
                    (at(container, spec::CONTAINER_ENTRIES)?, spec::ENTRY_STRIDE)
                };
            Some(Self {
                entries,
                phase_bit: u32::from(((phase + spec::PHASE_BIT) as *const u8).read()) & 63,
                angles: (phase + spec::PHASE_ANGLES) as *const f32,
                kinds: at(batch, spec::KIND_BITS)? as *const u32,
                radii: at(batch, spec::RADII)? as *const f32,
                left_out: at(batch, spec::LEFT_OUT)? as *mut u64,
                places: at(batch, spec::PLACES)? as *const u32,
                distances: (!distances.is_null()).then_some(distances)?,
                numbers: at(given, spec::NUMBERS)? as *const u32,
                objects: ((task + spec::OBJECTS) as *const u32).read() as usize,
                first: objects + ((task + spec::FIRST) as *const u32).read() as usize * apart,
                apart,
            })
        }
    }

    /// # Safety
    /// As for [`Self::of`], and `i < self.entries`.
    unsafe fn is_out(&self, i: usize) -> bool {
        // SAFETY: by contract.
        unsafe { self.left_out.add(i).read() & (1 << self.phase_bit) != 0 }
    }

    /// # Safety
    /// As for [`Self::is_out`].
    unsafe fn kind(&self, i: usize) -> Option<usize> {
        // SAFETY: by contract.
        unsafe {
            if self.is_out(i) {
                return None;
            }
            let kinds = (self.kinds.add(i).read() & spec::KIND_MASK) >> spec::KIND_BIT;
            kinds.checked_ilog2().map(|kind| kind as usize)
        }
    }

    /// # Safety
    /// As for [`Self::is_out`], and entry `i` is not left out.
    unsafe fn at(&self, i: usize, edges: Edges) -> At {
        // SAFETY: by contract.
        unsafe {
            let place = self.places.add(i).read() as usize;
            if place >= self.objects {
                return At::Elsewhere;
            }
            edges.at(self.radii.add(i).read(), self.distances.add(place).read())
        }
    }

    /// # Safety
    /// As for [`Self::at`].
    unsafe fn who(&self, i: usize, call: usize) -> Option<Who> {
        // SAFETY: by contract.
        unsafe {
            let known = |of: u32| Some(of as usize).filter(|of| *of < self.objects);
            let place = known(self.places.add(i).read())?;
            let number = known(self.numbers.add(place).read())?;
            let object = ((self.first + number * self.apart) as *const usize).read();
            (object != 0).then(|| Who::new(object, call, self.phase_bit))
        }
    }
}

/// # Safety
/// `lists` belong to `engines` and are exclusively owned by the calling thread.
unsafe fn hold(
    memory: &Memory,
    call: usize,
    now: u64,
    lists: Option<Lists>,
    engines: impl FnOnce(),
) {
    const MOST: usize = 128;
    let Some(lists) = lists else {
        return engines();
    };
    let mut of_kinds = [None; KINDS];
    let (mut edge, mut n) = ([(0usize, Who(0), false); MOST], 0);
    // SAFETY: by contract, and each `i < lists.entries`.
    unsafe {
        for i in 0..lists.entries {
            let Some(kind) = lists.kind(i) else { continue };
            let edges = *of_kinds[kind]
                .get_or_insert_with(|| Edges::new(kind, lists.angles.add(kind).read()));
            let at = lists.at(i, edges);
            if at == At::Elsewhere {
                continue;
            }
            let Some(who) = lists.who(i, call) else {
                continue;
            };
            if at == At::Below {
                memory.is_gone(who);
            } else if n < MOST {
                edge[n] = (i, who, memory.was_there(who, now));
                n += 1;
            }
        }
        engines();
        for &(i, who, was_there) in &edge[..n] {
            if lists.is_out(i) {
                if !was_there {
                    continue;
                }
                let place = lists.left_out.add(i);
                place.write(place.read() & !(1 << lists.phase_bit));
                let held = HELD.fetch_add(1, Relaxed) + 1;
                if held.is_power_of_two() {
                    tracing::info!(
                        held,
                        "steady_reflections: object held at RT reflection angle edge"
                    );
                }
            }
            memory.is_there(who, now);
        }
    }
}

#[inline]
fn within(image_size: usize, rva: usize, len: usize) -> bool {
    rva.checked_add(len).is_some_and(|end| end <= image_size)
}

/// # Safety
/// `base` points to `image_size` readable bytes of the mapped title image.
unsafe fn matches_rva(base: usize, image_size: usize, rva: usize, code: &[u8]) -> bool {
    if !within(image_size, rva, code.len()) {
        return false;
    }
    let addr = resolve_rva(base, rva);
    // SAFETY: bounds checked against `image_size` above.
    unsafe { std::slice::from_raw_parts(addr as *const u8, code.len()) == code }
}

/// Installs default-ON RT reflection angle-cutoff hysteresis (`W37-A11`).
///
/// # Safety
/// The retail `1.0.2.1` image is mapped at `base` with `image_size` bytes and
/// no title thread is executing yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) unsafe fn install(hash: &str, base: usize, image_size: usize) {
    if hash != RETAIL_1_0_2_1_BLAKE3 {
        return;
    }
    let calls = spec::CALLS.iter().map(|(rva, code)| (*rva, &code[..]));
    let frame_ok = within(image_size, spec::FRAME_RVA, 4);
    let bad = !frame_ok
        || spec::GUARDS
            .iter()
            .copied()
            .chain(calls)
            .any(|(rva, code)| !unsafe { matches_rva(base, image_size, rva, code) });
    if bad {
        tracing::warn!(
            "steady_reflections: retail 1.0.2.1 guards mismatch; RT reflection hysteresis skipped"
        );
        return;
    }
    BASE.store(base, Release);
    let thunks = [
        larp_steady_refl_from_camera as *const () as usize,
        larp_steady_refl_through_openings as *const () as usize,
    ];
    let mut patched: Vec<(usize, [u8; 5])> = Vec::with_capacity(spec::CALLS.len());
    for ((rva, code), thunk) in spec::CALLS.iter().zip(thunks) {
        let target = resolve_rva(base, *rva);
        // SAFETY: verified 5-byte `call rel32` site; no title thread runs yet.
        match unsafe { larp_loader::call_site(target, code, thunk) } {
            Ok(()) => patched.push((target, *code)),
            Err(why) => {
                for (prev_target, prev_orig) in patched {
                    let mut current = [0u8; 5];
                    // SAFETY: readable mapped code just patched above.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            prev_target as *const u8,
                            current.as_mut_ptr(),
                            5,
                        );
                        let _ = larp_loader::patch(prev_target, &current, &prev_orig);
                    }
                }
                tracing::warn!(
                    rva = format_args!("{rva:#x}"),
                    error = %why,
                    "steady_reflections: call_site patch failed; rolled back"
                );
                return;
            }
        }
    }
    tracing::info!(
        "steady_reflections: installed default-ON RT reflection hysteresis (15% moving, 8% static)"
    );
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub(crate) unsafe fn install(_hash: &str, _base: usize, _image_size: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_a_moment_ago_and_no_longer() {
        let (memory, who) = (Memory::new(), Who::new(0x1_4000_1230, 0, 5));
        assert!(!memory.was_there(who, 0));
        memory.is_there(who, 100);
        assert!(memory.was_there(who, 100) && memory.was_there(who, 100 + MOMENT));
        assert!(!memory.was_there(who, 101 + MOMENT));
        memory.is_there(who, FRAMES);
        assert!(memory.was_there(who, FRAMES + 1 + 3));
        assert!(!memory.was_there(who, FRAMES + 1 + MOMENT));
        memory.is_there(who, 200);
        memory.is_gone(who);
        assert!(!memory.was_there(who, 200));
    }

    #[test]
    fn others_are_others() {
        let memory = Memory::new();
        let who = Who::new(0x7FFF_FFFF_FFF0, 0, 5);
        memory.is_there(who, 7);
        for other in [
            Who::new(0x7FFF_FFFF_FFE0, 0, 5),
            Who::new(0x7FFF_FFFF_FFF0, 1, 5),
            Who::new(0x7FFF_FFFF_FFF0, 0, 6),
            Who::new(0x3FFF_FFFF_FFF0, 0, 5),
        ] {
            assert_ne!(other, who);
            assert!(!memory.was_there(other, 7));
        }
        assert!(memory.was_there(who, 7));
    }

    #[test]
    fn there_is_room() {
        for apart in [0x10, 0x800, 0x1230, 0x1FF0, 0x2B40, 0x3000, 0x8000] {
            let memory = Memory::new();
            for (from, now) in [(0x2_0000_0000, 50), (0x3_0000_0000, 60)] {
                let all: Vec<_> = (0..512).map(|i| Who::new(from + i * apart, 0, 9)).collect();
                all.iter().for_each(|who| memory.is_there(*who, now));
                let there = all.iter().filter(|who| memory.was_there(**who, now)).count();
                assert!(there >= 508, "{there}, {apart:#x} apart");
            }
        }
    }

    #[test]
    fn stays_down_to_its_share_of_the_angle() {
        // Three degrees, a car of 2.3 m: engine drops at 43.9 m, held until 51.7 m.
        let car = |distance| Edges::new(4, 3.0).at(2.3, distance);
        assert_eq!([1.0, 38.0, 44.5, 51.5].map(car), [At::TheEdge; 4]);
        assert_eq!([52.0, 60.0, 400.0].map(car), [At::Below; 3]);
        // Static post of 0.618 m at 1.5 deg: engine drops at 23.6 m, held until 25.7 m.
        let post = |distance| Edges::new(2, 1.5).at(0.618, distance);
        assert_eq!([20.7, 23.5, 23.7, 25.6].map(post), [At::TheEdge; 4]);
        assert_eq!([25.8, 32.0].map(post), [At::Below; 2]);
        assert_eq!([0.0, 20.0, 33.0].map(post), [At::Elsewhere; 3]);
        let of = |radius, distance, angle| Edges::new(2, angle).at(radius, distance);
        for nothing in [
            of(0.0, 1.0, 3.0),
            of(f32::NAN, 1.0, 3.0),
            of(2.3, f32::NAN, 3.0),
            of(2.3, 44.0, f32::NAN),
            of(2.3, 44.0, 0.0),
        ] {
            assert_eq!(nothing, At::Elsewhere);
        }
    }

    #[derive(Clone, Copy)]
    #[repr(align(64))]
    struct Line(#[expect(dead_code, reason = "read and written by address")] [u8; 64]);

    struct Block(Vec<Line>);

    impl Block {
        fn new(bytes: usize) -> Self {
            Self(vec![Line([0; 64]); bytes.div_ceil(64)])
        }

        fn at(&self) -> usize {
            self.0.as_ptr() as usize
        }

        fn set<T: Copy>(&mut self, at: usize, to: T) {
            assert!(at + size_of::<T>() <= self.0.len() * 64);
            // SAFETY: bounds asserted above.
            unsafe {
                self.0
                    .as_mut_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<T>()
                    .write_unaligned(to)
            }
        }

        fn get<T: Copy>(&self, at: usize) -> T {
            assert!(at + size_of::<T>() <= self.0.len() * 64);
            // SAFETY: bounds asserted above.
            unsafe {
                self.0
                    .as_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<T>()
                    .read_unaligned()
            }
        }
    }

    struct Batch {
        head: Block,
        lists: Vec<Block>,
    }

    impl Batch {
        fn new(objects: usize) -> Self {
            let mut batch = Self {
                head: Block::new(0xD0),
                lists: Vec::new(),
            };
            for field in (0x08..=0xC0).step_by(8) {
                batch.lists.push(Block::new(objects * 8));
                batch.head.set(field, batch.lists.last().unwrap().at());
            }
            batch
        }

        fn list(&mut self, field: usize) -> &mut Block {
            &mut self.lists[field / 8 - 1]
        }
    }

    struct Call {
        scan: Block,
        task: Block,
        container: Block,
        objects: Block,
        phase: Block,
        given: Batch,
        batch: Batch,
    }

    impl Call {
        const BIT: u8 = 40;
        const FIRST: usize = 8;
        const OBJECTS: usize = 14;
        const GROUPS: i32 = 4;

        fn object(number: usize) -> usize {
            0x2_0000_0000 + number * 0x1230
        }

        fn new(listed: bool) -> Self {
            let apart = if listed { 8 } else { spec::ENTRY_STRIDE };
            let mut call = Self {
                scan: Block::new(0x1340),
                task: Block::new(0x290),
                container: Block::new(0x100),
                objects: Block::new((Self::FIRST + Self::OBJECTS) * apart),
                phase: Block::new(0xB50),
                given: Batch::new(16),
                batch: Batch::new(16),
            };
            for number in 0..Self::OBJECTS {
                call.objects
                    .set((Self::FIRST + number) * apart, Self::object(number));
            }
            call.container.set(spec::CONTAINER_FORM, u16::from(listed));
            let objects = call.objects.at();
            call.container.set(
                if listed {
                    spec::CONTAINER_OBJECTS
                } else {
                    spec::CONTAINER_ENTRIES
                },
                objects,
            );
            call.task.set(spec::CONTAINER, call.container.at());
            call.task.set(spec::OBJECTS, Self::OBJECTS as u32);
            call.task.set(spec::FIRST, Self::FIRST as u32);
            call.phase.set(spec::PHASE_BIT, Self::BIT);
            (0..KINDS).for_each(|kind| call.phase.set(spec::PHASE_ANGLES + 4 * kind, 2.0f32));
            call.scan.set(spec::SCAN_GIVEN, call.given.head.at());
            call.scan.set(spec::SCAN_TASK, call.task.at());
            call.scan.set(spec::SCAN_PHASE, call.phase.at());
            [0x08, 0x10, 0x18]
                .into_iter()
                .for_each(|field| call.batch.head.set(field, 0usize));
            for i in 0..16 {
                let there = i < Self::OBJECTS;
                let place = if there { Self::place(i) } else { 0 };
                call.batch.list(spec::KIND_BITS).set(
                    4 * i,
                    (1u32 << (spec::KIND_BIT + if i == 3 { 0 } else { 4 })) | 0x123,
                );
                call.batch.list(spec::RADII).set(4 * i, 2.3f32);
                call.batch
                    .list(spec::PLACES)
                    .set(4 * i, if there { place as u32 } else { u32::MAX });
                call.batch
                    .list(spec::LEFT_OUT)
                    .set(8 * i, if there { 1 } else { u64::MAX });
                if there {
                    call.given
                        .list(spec::NUMBERS)
                        .set(4 * place, Self::number(place) as u32);
                }
            }
            call
        }

        fn place(i: usize) -> usize {
            Self::OBJECTS - 1 - i
        }

        fn number(place: usize) -> usize {
            (place + 5) % Self::OBJECTS
        }

        fn lists(&self, distances: &[f32; 16], groups: i32) -> Option<Lists> {
            // SAFETY: all memory belongs to `self`.
            unsafe {
                Lists::of(
                    self.scan.at(),
                    self.batch.head.at(),
                    distances.as_ptr(),
                    groups,
                )
            }
        }
    }

    #[test]
    fn who_an_entry_is_comes_from_the_container() {
        let near = [1.0; 16];
        for listed in [true, false] {
            let made = Call::new(listed);
            let lists = made.lists(&near, Call::GROUPS).unwrap();
            for i in 0..16 {
                // SAFETY: `i < 16` matches allocated entry count.
                let (kind, who) = unsafe {
                    let kind = lists.kind(i);
                    (kind, kind.and_then(|_| lists.who(i, 1)))
                };
                let object = Call::object(Call::number(if i < 14 { Call::place(i) } else { 0 }));
                let is = Who::new(object, 1, Call::BIT.into());
                assert_eq!(kind, (i < 14).then_some(if i == 3 { 0 } else { 4 }));
                assert_eq!(who, (i < 14).then_some(is));
            }
        }
    }

    #[test]
    fn a_container_without_levels_of_detail_holds_moving_and_static() {
        let (memory, mut made) = (Memory::new(), Call::new(true));
        assert_eq!(made.batch.head.get::<usize>(0x08), 0);
        // 2 deg, 2.3 m: engine drops at 65.9 m, cars stay to 77.5 m, static house to 71.6 m.
        let mut frame = |now, distance: f32| {
            let distances = [distance; 16];
            let lists = made.lists(&distances, Call::GROUPS);
            assert!(lists.is_some());
            let left_out = made.batch.head.get::<usize>(spec::LEFT_OUT) as *mut u64;
            let engines = || {
                for i in 0..Call::OBJECTS {
                    let small = distance > 65.9;
                    // SAFETY: test-owned list buffer.
                    unsafe { *left_out.add(i) |= u64::from(small) << Call::BIT };
                }
            };
            // SAFETY: test-owned lists.
            unsafe { hold(&memory, 0, now, lists, engines) };
            let list = made.batch.list(spec::LEFT_OUT);
            let there = (0..16)
                .filter(|i| list.get::<u64>(8 * i) & (1 << Call::BIT) == 0)
                .count();
            (0..Call::OBJECTS).for_each(|i| list.set(8 * i, 1u64));
            there
        };
        assert_eq!(
            [
                frame(1, 65.0),
                frame(2, 67.0),
                frame(3, 65.0),
                frame(4, 71.0),
                frame(5, 77.0),
                frame(6, 71.0),
            ],
            [14, 14, 14, 14, 13, 13]
        );
        assert_eq!(
            [
                frame(7, 78.0),
                frame(8, 67.0),
                frame(9, 65.0),
                frame(10, 67.0),
            ],
            [0, 0, 14, 14]
        );
    }

    #[test]
    fn with_anything_missing_the_engines_test_is_all_there_is() {
        let alone = |lists: Option<Lists>, what: &str| {
            assert!(lists.is_none(), "{what}");
            let mut tests = 0;
            // SAFETY: `lists` is `None`.
            unsafe { hold(&Memory::new(), 0, 1, lists, || tests += 1) };
            assert_eq!(tests, 1, "{what}");
        };
        let near = [1.0; 16];
        for listed in [true, false] {
            let made = Call::new(listed);
            assert!(made.lists(&near, Call::GROUPS).is_some());
            alone(made.lists(&near, 0), "no group");
            alone(made.lists(&near, -1), "less than no group");
            // SAFETY: test-owned buffers; nulls exercised intentionally.
            unsafe {
                alone(
                    Lists::of(made.scan.at(), made.batch.head.at(), std::ptr::null(), 4),
                    "no distances",
                );
                alone(Lists::of(made.scan.at(), 0, near.as_ptr(), 4), "no batch");
            }
            for field in [spec::SCAN_PHASE, spec::SCAN_GIVEN, spec::SCAN_TASK] {
                let mut made = Call::new(listed);
                made.scan.set(field, 0usize);
                alone(made.lists(&near, Call::GROUPS), "the frame");
            }
            for field in [spec::KIND_BITS, spec::RADII, spec::LEFT_OUT, spec::PLACES] {
                let mut made = Call::new(listed);
                made.batch.head.set(field, 0usize);
                alone(made.lists(&near, Call::GROUPS), "a list of the batch");
            }
            let mut made = Call::new(listed);
            made.given.head.set(spec::NUMBERS, 0usize);
            alone(made.lists(&near, Call::GROUPS), "the numbers");
            let mut made = Call::new(listed);
            made.task.set(spec::CONTAINER, 0usize);
            alone(made.lists(&near, Call::GROUPS), "the container");
            let mut made = Call::new(listed);
            made.container.set(
                if listed {
                    spec::CONTAINER_OBJECTS
                } else {
                    spec::CONTAINER_ENTRIES
                },
                0usize,
            );
            alone(made.lists(&near, Call::GROUPS), "the container's objects");
            let mut made = Call::new(listed);
            made.batch.list(spec::PLACES).set(0, Call::OBJECTS as u32);
            made.given.list(spec::NUMBERS).set(4 * Call::place(1), u32::MAX);
            let lists = made.lists(&near, Call::GROUPS).unwrap();
            // SAFETY: `i < 3` within allocated list.
            let ours = |i| unsafe { lists.who(i, 0) }.is_some();
            assert_eq!([0, 1, 2].map(ours), [false, false, true]);
        }
    }
}
