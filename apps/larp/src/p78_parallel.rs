//! `V3-2.1` — Multi-threaded parallelization & software prefetching of `phase 78`
//! (`title+0x3261FD0`, RT visibility / instance-gather & material staging, `~5.4 ms/f`).
//!
//! Full `.pdata`-exact static closure + live anatomy proved `title+0x3261FD0` has:
//! - 0 indirect jumps across all 12 cloned regions (`~95 KiB` per worker) covering
//!   `title+0x3261FD0..title+0x326C771` and every transitive callee touching the static
//!   scratch structs `[title+0x840DCD0 .. title+0x84207B0)` or `d918` / `647e` / `644c` / `dc54`.
//! - Static `atFixedArray` scratch `[title+0x840DCD0 .. title+0x84207B0)` (~76.5 KiB):
//!   constructor-initialized capacities are snapshotted once on first entry into each
//!   worker's private 128 KiB data slice.
//! - Three early-read-before-bump GPU staging arrays (`title+0x840D918`, `title+0x840647E`,
//!   `title+0x840644C`) partitioned cleanly across workers (100% lock-free).
//! - One contiguous 72-byte staging array (`title+0x840DC54`, 11 sites) atomized in place
//!   with lock-free `lock xadd`.
//! - Low-frequency shared mutators (`title+0x4E93BD0`, `title+0x0291A00`, `title+0x503B340`,
//!   `title+0x326BE60`, `title+0x840D894`, `title+0x840647A`, `title+0x840647C`, `title+0x840DB10`, and
//!   9 external helpers) serialized via zero-stack-shift Win64 spinlock wrappers.
//! - Software prefetching (`prefetcht0`) 4 entries ahead at `title+0x32626FF` attacks the
//!   `CPI = 29.10` entity-pointer-chase stall measured by AMD uProf.
//! - `LARP_P78_PARALLEL=0` disables cleanly (zero-overhead stock fallback).

#![cfg(all(windows, target_arch = "x86_64"))]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, OpKind};
use larp_loader::larp_titledb::rvadb::{resolve_rva, w24::low_rt_corners as rt_corners};
use larp_loader::larp_titledb::{RETAIL_1_0_2_1_BLAKE3, SymbolId, TitleDb};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, INFINITE, SetThreadPriority,
    THREAD_PRIORITY_ABOVE_NORMAL, WaitOnAddress, WakeByAddressAll, WakeByAddressSingle,
};

/// Build 1.0.2.1 BLAKE3 prefix (same build guard as `subrender_lpt.rs`).
const BUILD_1021: &str = "b99f876b74d4a77f";

// Workers `0..active` dynamically steal chunks of each bucket (`0` = caller, `1..active` =
// persistent OS threads `larp-p78-1..`). Compiled capacity supports up to `MAX_WORKERS = 8`:
// - Default `8` (`DEFAULT_HIGH_CORE_WORKERS`) on `>= 16` logical-thread CPUs (e.g. 8C/16T
//   `7700X`, 16C/24T `14650HX`, X3D) — paired A/B on `7700X` with `768`-slot wide `d918` slabs
//   and `CHUNK=48` cut `dt_us` `-24%` (`860..1002 -> 700..710`), `w1..w7 <= 0.50 ms`, `fallback_6w=0`.
// - Mid-tier budget fallback `6` (`MID_FALLBACK_WORKERS`) when staging headroom cannot grant 8 slabs.
// - Default `4` (`FALLBACK_WORKERS`) on `< 16` logical-thread CPUs (e.g. 4C/8T, 6C/12T).
// - Optional env override `LARP_P78_WORKERS=4..=8` (or `=1` serial kill-switch).
// - Optional env override `LARP_P78_CHUNK=16..=96` (default `48`), clamped to keep
//   `D918_REFILL_HEADROOM` (`384`) safe mid-chunk against per-worker `FN_D918_CAP`.
// - Per-frame graceful `d918` / `647e` / `644c` budget fallback `8 -> 6 -> 4 -> serial` when
//   remaining staging capacity cannot grant every worker a full `d918_slab_for_workers` slab
//   (`768` for `W=7..=8`, `1024` for `W<=6`).
//
// Bucket-overlap (`b0` concurrent with `b1`) remains unsafe and disabled:
// - `title+0x4E93BD0` (`FN_BUCKET_APPEND`, `title+0x4E93C39` -> `title+0x4E940B5`) recursively appends
//   forwarded instances from `b0` into `b0->+0xE0` (`b1`), so `b1`'s epilogue (`title+0x3265E57`,
//   scanning `b1+0x38[0..b1+0x10C]` outside `LOCK_BUCKET`) would race with slice workers' appends.
// - `title+0x06A8870` (`R_H1`, `title+0x06AB0FB..title+0x06AB112`) executes an unlocked
//   `inc dword ptr [b1+0x110]` while `title+0x3262946..title+0x3262970` compares `[b1+0x110]` against
//   `[b1+0x330]`.
const MAX_WORKERS: usize = 8;
const DEFAULT_HIGH_CORE_WORKERS: usize = 8;
const MID_FALLBACK_WORKERS: usize = 6;
const FALLBACK_WORKERS: usize = 4;
const HIGH_CORE_THREADS_THRESHOLD: usize = 16;
const DISPATCH_SEQ_MASK: u32 = 0x0FFF_FFFF;
const DISPATCH_ACTIVE_MASK: u32 = 0x0F;
// Keep workers in userspace across the ~80 us `b0 -> b1` gap (`FOLLOWUP`) and
// slice join instead of paying kernel `WaitOnAddress` / `WakeByAddress*`
// round-trips (`NS3-4.2`), while parking promptly after the final bucket (`IDLE`)
// so idle worker threads free cores for the rest of the frame.
const JOIN_SPIN_ITERS: u32 = 2048;
const WORKER_FOLLOWUP_SPIN_ITERS: u32 = 6144;
const WORKER_IDLE_SPIN_ITERS: u32 = 256;
const MIN_SLICE_ITEMS: u32 = 96;
const MIN_CHUNK_SIZE: u32 = 16;
const DEFAULT_CHUNK_SIZE: u32 = 24;
const MAX_CHUNK_SIZE: u32 = 96;
// Sized so a chunk never hits the per-worker `FN_D918_CAP` ceiling
// mid-chunk (the root cause of the coastal condo `STATE R <-> M` / `OVER`
// BLAS-eviction storm when slabs were 256/64). Refilled only at chunk
// boundaries (`stub_slice_bounds` / `stub_chunk_next`), never inside
// `stub_prefetch` (refilling at `0x0326_26FF` repeatedly evicted `0x1d..92700-96500`).
const D918_SLAB_SIZE: u32 = 1024;
// Wide pools (`W=7..=8`) use a `768`-slot initial slab so `8 * 768 = 6144` fits on
// `cap_d918 = 8192` with `pre_used >= 1` while keeping `2x` `D918_REFILL_HEADROOM` (`384`)
// and `~1,750` shared dynamic refill slots.
const D918_SLAB_SIZE_WIDE: u32 = 768;
const D918_MID_SLAB_SIZE: u32 = 512;
const D918_TAIL_SLAB_SIZE: u32 = 256;
const D918_MID_THRESHOLD: u32 = 4096;
const D918_TAIL_THRESHOLD: u32 = 1536;
const D918_REFILL_HEADROOM: u32 = 384;
// Bounds `LARP_P78_CHUNK` so `D918_REFILL_HEADROOM` guarantees at least 4 d918
// staging slots per entity (`384 / 4 = 96`) and stays strictly `<= 127` for `add eax, imm8`.
const D918_SAFE_SLOTS_PER_ENTITY: u32 = 4;
const D918_HEADROOM_MAX_CHUNK: u32 = D918_REFILL_HEADROOM / D918_SAFE_SLOTS_PER_ENTITY;

// Cloned code regions (RVAs from image base; verified 0 indirect jumps via full `.pdata` closure).
const R_MAIN_START: usize = 0x0326_1FD0;
const R_MAIN_END: usize = 0x0326_6D09; // main loop + 3 small unlocked helpers (6060, 6270, 64a0)
const R_H1_START: usize = 0x006A_8870;
const R_H1_END: usize = 0x006A_B770;
const R_H2_START: usize = 0x04ED_F6C0;
const R_H2_END: usize = 0x04EE_01AB;
const R_H3_START: usize = 0x0503_B340; // SwissTable A + 634c + 0075230 (LOCK_SWISS_A + LOCK_ITEMS)
const R_H3_END: usize = 0x0503_CA90;
const R_H4_START: usize = 0x0515_F6E0;
const R_H4_END: usize = 0x0516_0CAC;
const R_H5_START: usize = 0x0326_D570;
const R_H5_END: usize = 0x0326_D8F1;
const R_H6_START: usize = 0x006A_8720;
const R_H6_END: usize = 0x006A_87B5;
const R_H7_START: usize = 0x04DA_1300;
const R_H7_END: usize = 0x04DA_1354;
const R_H8_START: usize = 0x0029_1A00; // SwissTable B seqlock fast-path + LOCK_SWISS_B + leaf LOCK_ITEMS
const R_H8_END: usize = 0x0029_3AE5;
const R_H9_START: usize = 0x0536_D5F0;
const R_H9_END: usize = 0x0536_F76B;
const R_H10_START: usize = 0x0552_D4C0; // SwissTable A seqlock fast-path + LOCK_SWISS_A + leaf LOCK_ITEMS
const R_H10_END: usize = 0x0552_E370;
const R_H11_START: usize = 0x0557_58B0;
const R_H11_END: usize = 0x0557_6525;
const R_H12_START: usize = 0x0326_9CD0; // SwissTable A seqlock + unlocked material build + double-check LOCK_SWISS_A
const R_H12_END: usize = 0x0326_AD0F;
const R_H13_START: usize = 0x0326_AD60; // unlocked small internal helper
const R_H13_END: usize = 0x0326_B1D6;
const R_H14_START: usize = 0x0326_B1E0; // SwissTable A mutator (LOCK_SWISS_A + leaf LOCK_ITEMS)
const R_H14_END: usize = 0x0326_BE53;
const R_H15_START: usize = 0x0326_BE60; // SwissTable B epilogue helper (LOCK_SWISS_B + leaf LOCK_ITEMS)
const R_H15_END: usize = 0x0326_C771;
const R_H16_START: usize = 0x0326_6D10; // SwissTable A helper calling title+0x0180D00 + title+0x4EE12F0 (LOCK_SWISS_A)
const R_H16_END: usize = 0x0326_847C;
const R_H17_START: usize = 0x0326_8480; // unlocked helper calling title+0x0291A00
const R_H17_END: usize = 0x0326_8D2B;
const R_H18_START: usize = 0x0326_8D30; // SwissTable A helper calling title+0x4EE2B60 + title+0x4EE12F0 (LOCK_SWISS_A)
const R_H18_END: usize = 0x0326_94D3;
const R_H19_START: usize = 0x0326_94E0; // SwissTable A helper (LOCK_SWISS_A)
const R_H19_END: usize = 0x0326_9CC5;

const NUM_REGIONS: usize = 20;
const REGIONS: [(usize, usize); NUM_REGIONS] = [
    (R_MAIN_START, R_MAIN_END),
    (R_H1_START, R_H1_END),
    (R_H2_START, R_H2_END),
    (R_H3_START, R_H3_END),
    (R_H4_START, R_H4_END),
    (R_H5_START, R_H5_END),
    (R_H6_START, R_H6_END),
    (R_H7_START, R_H7_END),
    (R_H8_START, R_H8_END),
    (R_H9_START, R_H9_END),
    (R_H10_START, R_H10_END),
    (R_H11_START, R_H11_END),
    (R_H12_START, R_H12_END),
    (R_H13_START, R_H13_END),
    (R_H14_START, R_H14_END),
    (R_H15_START, R_H15_END),
    (R_H16_START, R_H16_END),
    (R_H17_START, R_H17_END),
    (R_H18_START, R_H18_END),
    (R_H19_START, R_H19_END),
];

// Near-image hint offset for `VirtualAlloc` proximity (not a title symbol).
const NEAR_DATA_HINT_OFF: usize = 0x0400_0000;
#[cfg(test)]
const BSS_SCRATCH_17244: usize = 0x0841_7244;

// Global `.bss` RVAs.
const BSS_SCRATCH_START: usize = 0x0840_DCD0;
const BSS_SCRATCH_END: usize = 0x0842_07B0; // covers both dcd0..16e34 and 17240..203a4 (right before 0x0842_07C0!)
const BSS_SCRATCH_LEN: usize = BSS_SCRATCH_END - BSS_SCRATCH_START; // 0x12AE0 = 76,512 B
const BSS_D918: usize = 0x0840_D918;
const BSS_647E: usize = 0x0840_647E;
const BSS_647C: usize = 0x0840_647C;
const BSS_647A: usize = 0x0840_647A;
const BSS_6448: usize = 0x0840_6448;
const BSS_644C: usize = 0x0840_644C;
const BSS_D894: usize = 0x0840_D894;
const BSS_DB10: usize = 0x0840_DB10;
const BSS_DC54: usize = 0x0840_DC54;
const BSS_BUCKETS_ARRAY: usize = 0x0840_A500;
const BSS_DCB0_CAP: usize = 0x0840_DCA8; // u32 capacity of title+0x840DCB0 array
const BSS_DCB0_LEN: usize = 0x0840_DCAC; // u32 length of title+0x840DCB0 array
const BSS_SWISS_B_ARRAY: usize = 0x0840_D850; // 2× 16B double-buffered SwissTable B
const BSS_SWISS_A_ARRAY: usize = 0x0840_D870; // 2× 16B double-buffered SwissTable A
const BUCKET_STRIDE: usize = 0x460;

// External callee RVAs.
const FN_D918_CAP: usize = 0x04EE_01B0;
const FN_647E_CAP: usize = 0x0554_F7C0;
const FN_647C_ALLOC: usize = 0x055B_B6A0;
const FN_BUCKET_APPEND: usize = 0x04E9_3BD0;
const FN_SWISS_A_REHASH: usize = 0x0200_AB10;
const FN_SWISS_B_REHASH: usize = 0x0200_A950;
const FN_DCB0_GROW: usize = 0x05D4_25E0;

// External callees split strictly by lock domain (strict deadlock-free hierarchy:
// `LOCK_SWISS_A` or `LOCK_SWISS_B` (never both!) -> `LOCK_ITEMS` -> `LOCK_BUCKET`).
const SWISS_A_EXT_CALLEES: [usize; 3] = [
    0x04EE_1950, // db10 + d900 + SwissTable A move
    0x04EE_2B60, // SwissTable A find-or-insert
    0x0018_0D00, // SwissTable A find-or-insert variant
];
const SWISS_B_EXT_CALLEES: [usize; 1] = [
    0x055B_B360, // SwissTable B find-or-insert
];
const ITEMS_EXT_CALLEES: [usize; 10] = [
    0x04EE_12F0, // items_634c + d8ec + a4b0 + title+0x0075240
    rt_corners::TAKE_CORNERS_RVA, // d90c + dc50 (`low_rt_corners` TAKE_CORNERS)
    0x0007_5240, // 6358/635c/6360 + d8f8 + db10 + BLAS free
    0x0007_5230, // RT BLAS allocator
    0x00BF_AFA0, // RT BLAS free (title+0x0093420 hook)
    0x04FA_F600, // RT compaction query free
    0x04EE_02D0, // d90c
    0x04EE_03D0, // d900
    0x04E9_4180, // 647a SwissTable insert
    0x05D4_2850, // d898 realloc
];

// Near-image per-worker data layout (128 KiB per worker in `DATA_SLAB`).
const WORKER_DATA_STRIDE: usize = 0x2_0000;
const OFF_SCRATCH: usize = 0x0000; // 0x12AE0 bytes ([title+0x840DCD0 .. title+0x84207B0))
const OFF_D918: usize = 0x1_5000; // u16
const OFF_D918_CAP: usize = 0x1_5004; // u32
const OFF_647E: usize = 0x1_5008; // u16
const OFF_647E_CAP: usize = 0x1_500C; // u32
const OFF_644C: usize = 0x1_5010; // u32
const OFF_644C_CAP: usize = 0x1_5014; // u32
const OFF_RET_SWISS_A: usize = 0x1_5020; // u64
const OFF_RET_SWISS_B: usize = 0x1_5028; // u64
const OFF_RET_ITEMS: usize = 0x1_5030; // u64
const OFF_RET_BUCKET: usize = 0x1_5038; // u64
const OFF_HOLDS_SWISS_A: usize = 0x1_5040; // u8 (1 while this worker holds LOCK_SWISS_A)
const OFF_HOLDS_SWISS_B: usize = 0x1_5041; // u8 (1 while this worker holds LOCK_SWISS_B)
const OFF_HOLDS_ITEMS: usize = 0x1_5042; // u8 (1 while this worker holds LOCK_ITEMS)
const OFF_SEQ_A_TMP: usize = 0x1_5044; // u32 seqlock snapshot for SwissTable A probe
const OFF_SEQ_B_TMP: usize = 0x1_5048; // u32 seqlock snapshot for SwissTable B probe
const OFF_RET_9CD0_A567: usize = 0x1_5050; // u64 return save for R12 0x0326_A567 acquire+reprobe

// Shared data region at the end of `DATA_SLAB` (offset `MAX_WORKERS * WORKER_DATA_STRIDE`,
// strictly 64B cacheline-separated across hot writers and read-mostly fields).
const SHARED_DATA_OFF: usize = MAX_WORKERS * WORKER_DATA_STRIDE;
const SHARED_DATA_BYTES: usize = 0x1000;
const OFF_LOCK_BUCKET: usize = 0x0000; // u8 dedicated spinlock for title+0x4E93BD0 ONLY (CL 0)
const OFF_LOCK_SWISS_B: usize = 0x0040; // u8 spinlock for SwissTable B (`title+0x840D850`) (CL 1)
const OFF_SEQ_SWISS_B: usize = 0x0080; // u32 seqlock counter (odd = write, even = clean; dedicated CL 2)
const OFF_LOCK_SWISS_A: usize = 0x00C0; // u8 spinlock for SwissTable A (`title+0x840D870`) (CL 3)
const OFF_SEQ_SWISS_A: usize = 0x0100; // u32 seqlock counter (odd = write, even = clean; dedicated CL 4)
const OFF_LOCK_ITEMS: usize = 0x0140; // u8 leaf spinlock for items_634c/635c, RT alloc/free, d900/d90c (CL 5)
const OFF_LOCK_D894: usize = 0x0180; // u8 spinlock (CL 6)
const OFF_LOCK_647A: usize = 0x01C0; // u8 spinlock (CL 7)
const OFF_PROLOGUE_254: usize = 0x0200; // u32 (CL 8: written once per bucket by W0, read by workers)
const OFF_PROLOGUE_258: usize = 0x0204; // u32
const OFF_PROLOGUE_EPOCH: usize = 0x0208; // u32
const OFF_TARGET_EPOCH: usize = 0x020C; // u32
const OFF_CHUNK_NEXT: usize = 0x0240; // u32 hot `lock xadd` next-chunk cursor (dedicated CL 9)
const OFF_D918_NEXT: usize = 0x0280; // u32 hot `lock cmpxchg` d918 slab cursor (dedicated CL 10)
const OFF_CHUNK_TOTAL: usize = 0x02C0; // u32 read-mostly entity count for current sliced bucket (CL 11)
const OFF_D918_GLOBAL_CAP: usize = 0x02C4; // u32 read-mostly global ceiling for d918 slabs (CL 11)

const DATA_SLAB_BYTES: usize = SHARED_DATA_OFF + SHARED_DATA_BYTES; // 1028 KiB (8 * 128 KiB + 4 KiB)
const CODE_SLAB_BYTES: usize = 0x14_0000; // 1.25 MiB (8 * ~101 KiB + 3-domain wrappers & seqlock stubs; fits in 2 MiB stub_slab)

const _: () = assert!(MAX_WORKERS <= DISPATCH_ACTIVE_MASK as usize);
const _: () = assert!(OFF_D918_GLOBAL_CAP + size_of::<u32>() <= SHARED_DATA_BYTES);
const _: () = assert!(OFF_SEQ_SWISS_B / 64 != OFF_LOCK_SWISS_B / 64);
const _: () = assert!(OFF_SEQ_SWISS_A / 64 != OFF_LOCK_SWISS_A / 64);
const _: () = assert!(OFF_SEQ_SWISS_A / 64 != OFF_SEQ_SWISS_B / 64);
const _: () = assert!(OFF_CHUNK_TOTAL / 64 != OFF_CHUNK_NEXT / 64);
const _: () = assert!(OFF_D918_GLOBAL_CAP / 64 != OFF_D918_NEXT / 64);
const _: () = assert!(OFF_CHUNK_NEXT / 64 != OFF_D918_NEXT / 64);
const _: () = assert!(OFF_CHUNK_TOTAL / 64 == OFF_D918_GLOBAL_CAP / 64);
const _: () = assert!(D918_SLAB_SIZE_WIDE >= 2 * D918_REFILL_HEADROOM);
const _: () = assert!(D918_REFILL_HEADROOM >= DEFAULT_CHUNK_SIZE * 8);
const _: () = assert!(DEFAULT_CHUNK_SIZE <= MAX_CHUNK_SIZE && MAX_CHUNK_SIZE <= 127);
/// Conservative span covering the entire build 1.0.2.1 PE image (`SizeOfImage = 0xB06_D000`)
/// for RIP-relative `disp32` reach verification when placing `CODE_SLAB` in `stub_slab`.
const IMAGE_REL32_SPAN: usize = 0x1000_0000;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static DATA_SLAB: AtomicUsize = AtomicUsize::new(0);
static SCRATCH_SEEDED: AtomicBool = AtomicBool::new(false);
static WORKER_ENTRIES: [AtomicUsize; MAX_WORKERS] = [const { AtomicUsize::new(0) }; MAX_WORKERS];

// Dispatch coordination between Worker 0 (main p78 thread) and persistent workers 1..configured.
// `DISPATCH_EPOCH` packs `(seq << 4) | (active_workers & 0xF)` in a single `AtomicU32` so
// inactive workers (`w >= active_workers` on a `6 -> 4` fallback frame) can never observe a
// mismatched `active_workers` from a subsequent frame and double-run a slice.
static DISPATCH_EPOCH: AtomicU32 = AtomicU32::new(0);
static EXPECTED_SLICE_WORKERS: AtomicU32 = AtomicU32::new((FALLBACK_WORKERS - 1) as u32);
static LAST_ACTIVE_WORKERS: AtomicU32 = AtomicU32::new(0);
static B0_SLICES_DONE: AtomicU32 = AtomicU32::new(0);
static B0_SLICED_ACTIVE: AtomicBool = AtomicBool::new(false);
static WORKERS_PARKED: AtomicU32 = AtomicU32::new(0);
static W0_JOIN_PARKED: AtomicBool = AtomicBool::new(false);
static DISPATCH_EXPECT_FOLLOWUP: AtomicBool = AtomicBool::new(false);

static DISPATCH_BUCKET_B0: AtomicUsize = AtomicUsize::new(0);
static DISPATCH_TLS_1448: AtomicU64 = AtomicU64::new(0);
static DISPATCH_MXCSR: AtomicU32 = AtomicU32::new(0);

// Diagnostics / telemetry counters.
static WARN_TIGHT_ONCE: AtomicBool = AtomicBool::new(false);
static PARALLEL_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static PARALLEL_SMALL_SKIPPED: AtomicU64 = AtomicU64::new(0);
static PARALLEL_TIGHT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static PARALLEL_FALLBACK_6W: AtomicU64 = AtomicU64::new(0);
static PARALLEL_FALLBACK_4W: AtomicU64 = AtomicU64::new(0);

/// Pure gate recording why a bucket chose single-threaded vs 4-way execution (`NS3-4.2`).
#[inline]
const fn can_parallelize_bucket(total: u32, min_slice_items: u32) -> bool {
    total >= min_slice_items
}

// Per-callee lock profiling (active ONLY when `LARP_P78_LOCK_PROF=1`, zero cost otherwise).
const PROF_SLOTS: usize = 24;
const PROF_NAMES: [&str; PROF_SLOTS] = [
    "3266d10", "3268d30", "32694e0", "326b1e0", "326be60", "503b340",
    "4e93bd0",
    "4ee1950", "4ee2b60", "0180d00", "55bb360",
    "4ee12f0", "00751c0", "0075240", "0075230", "0bfafa0", "4faf600",
    "4ee02d0", "4ee03d0", "4e94180", "5d42850",
    "0291_slow", "552d_slow", "9cd0_slow",
];
// Lock domain IDs for `p78_prof_lock_enter` / `p78_prof_lock_exit`:
// 0 = LOCK_SWISS_A (+SEQ_SWISS_A), 1 = LOCK_SWISS_B (+SEQ_SWISS_B), 2 = LOCK_ITEMS, 3 = LOCK_BUCKET.
const DOM_SWISS_A: u32 = 0;
const DOM_SWISS_B: u32 = 1;
const DOM_ITEMS: u32 = 2;
const DOM_BUCKET: u32 = 3;

static PROF_CALLS: [AtomicU64; PROF_SLOTS] = [const { AtomicU64::new(0) }; PROF_SLOTS];
static PROF_HOLD_TSC: [AtomicU64; PROF_SLOTS] = [const { AtomicU64::new(0) }; PROF_SLOTS];
static PROF_WAIT_TSC: [AtomicU64; PROF_SLOTS] = [const { AtomicU64::new(0) }; PROF_SLOTS];
static PROF_SPINS: [AtomicU64; PROF_SLOTS] = [const { AtomicU64::new(0) }; PROF_SLOTS];
static PROF_WORKER_TSC: [AtomicU64; MAX_WORKERS] = [const { AtomicU64::new(0) }; MAX_WORKERS];
static PROF_DOM_ENTERS: [[AtomicU64; MAX_WORKERS]; 4] =
    [const { [const { AtomicU64::new(0) }; MAX_WORKERS] }; 4];

fn domain_lock_seq(dom: u32) -> (usize, Option<usize>) {
    match dom {
        DOM_SWISS_A => (OFF_LOCK_SWISS_A, Some(OFF_SEQ_SWISS_A)),
        DOM_SWISS_B => (OFF_LOCK_SWISS_B, Some(OFF_SEQ_SWISS_B)),
        DOM_ITEMS => (OFF_LOCK_ITEMS, None),
        _ => (OFF_LOCK_BUCKET, None),
    }
}

extern "win64" fn p78_prof_lock_enter(slot_dom: u32, w: u32) {
    let slot = slot_dom & 0xFFFF;
    let dom = (slot_dom >> 16) & 3;
    let t0 = crate::subrender_order::rdtsc_now();
    let (lock_off, seq_off) = domain_lock_seq(dom);
    let lock = unsafe { &*(shared_data_addr(lock_off) as *const AtomicBool) };
    loop {
        if lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            break;
        }
        while lock.load(Ordering::Relaxed) {
            std::hint::spin_loop();
        }
    }
    if let Some(so) = seq_off {
        let seq = unsafe { &*(shared_data_addr(so) as *const AtomicU32) };
        seq.fetch_add(1, Ordering::Release);
    }
    let t1 = crate::subrender_order::rdtsc_now();
    let s = (slot as usize).min(PROF_SLOTS - 1);
    PROF_CALLS[s].fetch_add(1, Ordering::Relaxed);
    PROF_WAIT_TSC[s].fetch_add(t1.wrapping_sub(t0), Ordering::Relaxed);
    PROF_DOM_ENTERS[dom as usize][(w as usize).min(MAX_WORKERS - 1)].store(t1, Ordering::Relaxed);
}

extern "win64" fn p78_prof_lock_exit(slot_dom: u32, w: u32) {
    let slot = slot_dom & 0xFFFF;
    let dom = (slot_dom >> 16) & 3;
    let t2 = crate::subrender_order::rdtsc_now();
    let wi = (w as usize).min(MAX_WORKERS - 1);
    let (lock_off, seq_off) = domain_lock_seq(dom);
    let t1 = PROF_DOM_ENTERS[dom as usize][wi].load(Ordering::Relaxed);
    let s = (slot as usize).min(PROF_SLOTS - 1);
    PROF_HOLD_TSC[s].fetch_add(t2.wrapping_sub(t1), Ordering::Relaxed);
    if let Some(so) = seq_off {
        let seq = unsafe { &*(shared_data_addr(so) as *const AtomicU32) };
        seq.fetch_add(1, Ordering::Release);
    }
    let lock = unsafe { &*(shared_data_addr(lock_off) as *const AtomicBool) };
    lock.store(false, Ordering::Release);
}

/// Exact SwissTable A (`title+0x840D870[cur]`) lookup used for the double-checked re-probe
/// inside `R12` (`title+0x3269CD0`) at `0x0326_A567` under `LOCK_SWISS_A`.
/// Returns `&entry.value` (`group + 0x18 + slot * 0x78`) if `key` is already in `cur`, else `0`.
extern "win64" fn p78_swiss_a_find_cur(key: u64) -> usize {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let Some(cur_idx_addr) = TitleDb::retail_1_0_2_1().resolve(base, SymbolId::P78SwissCurIdx) else {
        return 0;
    };
    unsafe { swiss_find_in_table(base + BSS_SWISS_A_ARRAY, (cur_idx_addr as *const u32).read(), key) }
}

unsafe fn swiss_find_in_table(array_addr: usize, cur_idx: u32, key: u64) -> usize {
    let tbl = array_addr + ((cur_idx & 1) as usize) * 16;
    let groups_count = unsafe { (tbl as *const u32).read() };
    if groups_count == 0 {
        return 0;
    }
    let groups_ptr = unsafe { ((tbl + 8) as *const usize).read() };
    let mut h = key ^ (key >> 33);
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    let h2 = (h & 0x7F) as u8;
    let mask = groups_count - 1;
    let mut g = ((h as u32) >> 7) & mask;
    loop {
        let grp = groups_ptr + (g as usize) * 0x790;
        let ctrl = unsafe { std::slice::from_raw_parts(grp as *const u8, 16) };
        let mut saw_empty = false;
        for (slot, &b) in ctrl.iter().enumerate() {
            if b == h2 {
                let k = unsafe { ((grp + 0x10 + slot * 0x78) as *const u64).read() };
                if k == key {
                    return grp + 0x18 + slot * 0x78;
                }
            } else if b == 0x80 {
                saw_empty = true;
            }
        }
        if saw_empty {
            return 0;
        }
        g = (g.wrapping_add(1)) & mask;
    }
}

#[inline(always)]
unsafe fn get_mxcsr() -> u32 {
    let mut v = 0u32;
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags));
    }
    v
}

#[inline(always)]
unsafe fn set_mxcsr(v: u32) {
    unsafe {
        std::arch::asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, preserves_flags));
    }
}

/// Resolves the target p78 slice-worker count from logical thread count and
/// optional `LARP_P78_WORKERS` override (`1` = serial kill-switch, `4..=8` =
/// active pool size; values outside `4..=8` clamp to `4..=8`; unset/invalid
/// defaults to `8` (`DEFAULT_HIGH_CORE_WORKERS`) on `>= 16` logical threads,
/// else `4`, with per-frame `8 -> 6 -> 4 -> serial` staging budget fallback).
fn resolve_configured_workers(logical_threads: usize, raw_env: Option<&str>) -> usize {
    if let Some(raw) = raw_env
        && let Ok(n) = raw.trim().parse::<usize>()
    {
        if n == 1 {
            return 1;
        }
        if n >= 2 {
            return n.clamp(FALLBACK_WORKERS, MAX_WORKERS);
        }
    }
    if logical_threads >= HIGH_CORE_THREADS_THRESHOLD {
        DEFAULT_HIGH_CORE_WORKERS
    } else {
        FALLBACK_WORKERS
    }
}

fn configured_workers() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(FALLBACK_WORKERS);
        let raw = std::env::var("LARP_P78_WORKERS").ok();
        resolve_configured_workers(threads, raw.as_deref())
    })
}

/// Resolves the dynamic chunk-steal size from optional `LARP_P78_CHUNK`
/// (`16..=96`, default `24`), clamped to keep `D918_REFILL_HEADROOM` (`384`)
/// strictly safe mid-chunk against per-worker `FN_D918_CAP`.
fn resolve_configured_chunk(raw_env: Option<&str>) -> u32 {
    let max_safe = MAX_CHUNK_SIZE.min(D918_HEADROOM_MAX_CHUNK.max(MIN_CHUNK_SIZE));
    if let Some(raw) = raw_env
        && let Ok(n) = raw.trim().parse::<u32>()
        && n > 0
    {
        return n.clamp(MIN_CHUNK_SIZE, max_safe);
    }
    DEFAULT_CHUNK_SIZE.clamp(MIN_CHUNK_SIZE, max_safe)
}

fn configured_chunk_size() -> u32 {
    static CHUNK: OnceLock<u32> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        let raw = std::env::var("LARP_P78_CHUNK").ok();
        resolve_configured_chunk(raw.as_deref())
    })
}

#[inline]
const fn pack_dispatch_word(seq: u32, active_workers: usize) -> u32 {
    (seq << 4) | ((active_workers as u32) & DISPATCH_ACTIVE_MASK)
}

#[inline]
const fn unpack_dispatch_active(word: u32) -> usize {
    (word & DISPATCH_ACTIVE_MASK) as usize
}

#[inline]
const fn next_dispatch_seq(prev_word: u32) -> u32 {
    let next = ((prev_word >> 4).wrapping_add(1)) & DISPATCH_SEQ_MASK;
    if next == 0 { 1 } else { next }
}

/// Returns the initial per-worker `d918` staging slab size (`768` for `W=7..=8`,
/// `1024` for `W<=6`) so wide pools unlock `W=8` on `cap_d918 = 8192` while
/// preserving `2x` `D918_REFILL_HEADROOM` (`384`) per worker.
#[inline]
const fn d918_slab_for_workers(active_workers: usize) -> u32 {
    if active_workers > MID_FALLBACK_WORKERS {
        D918_SLAB_SIZE_WIDE
    } else {
        D918_SLAB_SIZE
    }
}

/// Selects the active slice-worker count for one bucket dispatch, falling back
/// gracefully `8 -> 6 -> 4 -> None (serial)` when staging headroom is tighter than
/// `active_workers * d918_slab_for_workers(active_workers)` (or `647e` / `644c` floors).
#[inline]
const fn choose_active_workers_for_budget(
    configured: usize,
    avail_d918: u32,
    avail_647e: u32,
    cap_644c: u32,
    avail_644c: u32,
) -> Option<usize> {
    let c = configured as u32;
    let c_d918 = d918_slab_for_workers(configured);
    if configured >= 2
        && avail_d918 >= c * c_d918
        && avail_647e >= c * 256
        && (cap_644c == 0 || avail_644c >= c * 32)
    {
        return Some(configured);
    }
    let mid = MID_FALLBACK_WORKERS as u32;
    let mid_d918 = d918_slab_for_workers(MID_FALLBACK_WORKERS);
    if configured > MID_FALLBACK_WORKERS
        && avail_d918 >= mid * mid_d918
        && avail_647e >= mid * 256
        && (cap_644c == 0 || avail_644c >= mid * 32)
    {
        return Some(MID_FALLBACK_WORKERS);
    }
    let fb = FALLBACK_WORKERS as u32;
    let fb_d918 = d918_slab_for_workers(FALLBACK_WORKERS);
    if configured > FALLBACK_WORKERS
        && avail_d918 >= fb * fb_d918
        && avail_647e >= fb * 256
        && (cap_644c == 0 || avail_644c >= fb * 32)
    {
        return Some(FALLBACK_WORKERS);
    }
    None
}

/// Computes disjoint contiguous initial `[start, end)` `d918` staging slabs of
/// `slab_size` (`d918_slab_for_workers(active_workers)`) across `active_workers`,
/// returning `(starts, ends, next_cursor)` where `next_cursor <= d918_slice_cap`
/// begins the shared tapered dynamic refill pool.
#[inline]
fn compute_d918_initial_ranges(
    active_workers: usize,
    cur_d918: u16,
    d918_slice_cap: u32,
    slab_size: u32,
) -> ([u16; MAX_WORKERS], [u32; MAX_WORKERS], u32) {
    let mut starts = [0u16; MAX_WORKERS];
    let mut ends = [0u32; MAX_WORKERS];
    let mut cursor = u32::from(cur_d918);
    let count = active_workers.min(MAX_WORKERS);
    for w in 0..count {
        let s = cursor;
        let e = s.saturating_add(slab_size).min(d918_slice_cap);
        debug_assert!(s <= u32::from(u16::MAX));
        starts[w] = s as u16;
        ends[w] = e;
        cursor = e;
    }
    (starts, ends, cursor)
}

/// Computes disjoint contiguous `[start, end)` partition ranges for `647e` and
/// `644c` across `active_workers` (`<= MAX_WORKERS`), giving the final active
/// worker any integer-division remainder up to exact ceiling.
#[inline]
fn compute_partition_ranges(
    active_workers: usize,
    cur_647e: u16,
    cap_647e: u32,
    cur_644c: u32,
    cap_644c: u32,
) -> ([u16; MAX_WORKERS], [u32; MAX_WORKERS], [u32; MAX_WORKERS], [u32; MAX_WORKERS]) {
    let div = active_workers.max(1) as u32;
    let avail_647e = cap_647e.saturating_sub(u32::from(cur_647e));
    let avail_644c = cap_644c.saturating_sub(cur_644c);
    let stride_647e = avail_647e / div;
    let stride_644c = avail_644c / div;

    let mut e_starts = [0u16; MAX_WORKERS];
    let mut e_ends = [0u32; MAX_WORKERS];
    let mut c_starts = [0u32; MAX_WORKERS];
    let mut c_ends = [0u32; MAX_WORKERS];
    for w in 0..active_workers.min(MAX_WORKERS) {
        let wu = w as u32;
        let es = u32::from(cur_647e) + wu * stride_647e;
        let ee = if w + 1 == active_workers { cap_647e } else { es + stride_647e };
        let cs = cur_644c + wu * stride_644c;
        let ce = if w + 1 == active_workers { cap_644c } else { cs + stride_644c };
        e_starts[w] = es as u16;
        e_ends[w] = ee;
        c_starts[w] = cs;
        c_ends[w] = ce;
    }
    (e_starts, e_ends, c_starts, c_ends)
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_P78_PARALLEL").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO")
        ) && configured_workers() >= 2
    })
}

/// Opt-in heavy per-lock XMM-saving instrumentation (`LARP_P78_LOCK_PROF=1`).
/// Kept strictly separate from `LARP_P78_PROFILE=1` so timing profiles run full-speed spinlocks.
fn lock_prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_P78_LOCK_PROF").ok().as_deref().map(str::trim),
            Some("1" | "true" | "on" | "yes" | "TRUE" | "ON" | "YES")
        )
    })
}

#[inline(always)]
fn worker_data_addr(w: usize, off: usize) -> usize {
    DATA_SLAB.load(Ordering::Relaxed) + w * WORKER_DATA_STRIDE + off
}

#[inline(always)]
fn shared_data_addr(off: usize) -> usize {
    DATA_SLAB.load(Ordering::Relaxed) + SHARED_DATA_OFF + off
}

/// Lock-free atomic replacement for `title+0x55BB6A0` (`title+0x840647C` u16 bump <= 0x8000).
extern "win64" fn p78_atomic_647c(count: u16) -> u16 {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let cell = unsafe { &*((base + BSS_647C) as *const AtomicU16) };
    let add = u32::from(count);
    let mut cur = cell.load(Ordering::Relaxed);
    loop {
        let next = u32::from(cur) + add;
        if next > 0x8000 {
            return u16::MAX;
        }
        match cell.compare_exchange_weak(cur, next as u16, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return cur,
            Err(actual) => cur = actual,
        }
    }
}

/// Spins briefly (`spin_iters`) and then sleeps on Win32 `WaitOnAddress` until `*atom >= target`.
///
/// When `parked_flag` is supplied, uses a `SeqCst` Dekker handshake so writers can skip
/// `WakeByAddressSingle` completely when the waiter is still spinning in userspace (zero
/// lost wakeups: either `parked_flag.store(true, SeqCst)` precedes the writer's
/// `parked_flag.load(SeqCst)`, or the writer's `atom.fetch_add(1, SeqCst)` precedes our
/// `atom.load(SeqCst)` re-check).
#[inline]
fn wait_u32_at_least(
    atom: &AtomicU32,
    target: u32,
    spin_iters: u32,
    parked_flag: Option<&AtomicBool>,
) {
    let mut cur = atom.load(Ordering::Acquire);
    if cur >= target {
        return;
    }
    for _ in 0..spin_iters {
        std::hint::spin_loop();
        cur = atom.load(Ordering::Acquire);
        if cur >= target {
            return;
        }
    }
    if let Some(parked) = parked_flag {
        parked.store(true, Ordering::SeqCst);
        cur = atom.load(Ordering::SeqCst);
    }
    while cur < target {
        // SAFETY: `atom` and `cur` are aligned 4-byte integers live for the call.
        unsafe {
            let _ = WaitOnAddress(
                (atom as *const AtomicU32).cast::<c_void>(),
                (&cur as *const u32).cast::<c_void>(),
                size_of::<u32>(),
                INFINITE,
            );
        }
        cur = atom.load(Ordering::Acquire);
    }
    if let Some(parked) = parked_flag {
        parked.store(false, Ordering::Release);
    }
}

/// Resolves `title+0x3261FD0` via `TitleDb::retail_1_0_2_1()` (`SymbolId::P78RtVis`).
#[inline]
fn resolve_p78_rt_vis(base: usize) -> usize {
    TitleDb::retail_1_0_2_1()
        .resolve(base, SymbolId::P78RtVis)
        .unwrap_or(base + R_MAIN_START)
}

/// Returns `true` iff every RIP-relative `disp32` from `[from_base, from_base + from_len]`
/// to `[to_base, to_base + to_len]` fits in a signed 32-bit integer.
#[inline]
fn span_within_rel32(from_base: usize, from_len: usize, to_base: usize, to_len: usize) -> bool {
    let Some(from_end) = from_base.checked_add(from_len) else {
        return false;
    };
    let Some(to_end) = to_base.checked_add(to_len) else {
        return false;
    };
    let low = (to_base as i128) - (from_end as i128);
    let high = (to_end as i128) - (from_base as i128);
    i32::try_from(low).is_ok() && i32::try_from(high).is_ok()
}

/// Called by Worker 0 right at `title+0x3265E57` (end of `b0`'s main loop, BEFORE running
/// `b0`'s epilogue) to guarantee Workers 1..3 have finished appending all `b0` instances.
/// Clears `B0_SLICED_ACTIVE` once all workers have reported done so the post-`w0_entry`
/// defensive call in `p78_hook_3261fd0_entry` exits in 1 ns without opening a duplicate zone.
extern "win64" fn p78_w0_join_b0_slices() {
    if !B0_SLICED_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    #[cfg(feature = "tracy")]
    let _zone = larp_tracy::zone!("p78: join_b0_slices");
    wait_u32_at_least(
        &B0_SLICES_DONE,
        EXPECTED_SLICE_WORKERS.load(Ordering::Acquire),
        JOIN_SPIN_ITERS,
        Some(&W0_JOIN_PARKED),
    );
    B0_SLICED_ACTIVE.store(false, Ordering::Release);
}

/// Adaptive hysteresis tracking whether `buckets[1]` met `MIN_SLICE_ITEMS` on the prior frame.
/// Prevents `ABOVE_NORMAL` `larp-p78-*` workers from spinning 6,144 `pause` iterations
/// (~150 us per worker) after `b0` when `b1` runs unsliced (`total < MIN_SLICE_ITEMS`).
static LAST_B1_WAS_SLICED: AtomicBool = AtomicBool::new(false);

#[inline]
const fn expect_sliced_followup(bidx: usize, last_b1_sliced: bool) -> bool {
    bidx == 0 && last_b1_sliced
}

struct TtasPatch {
    try_pc: usize,
    jne_init_pos: usize,
    jnz_retry_pos: usize,
}

/// Emits the straight-line fast head of a read-first TTAS spinlock acquire
/// (`cmp byte ptr [lock], 0` before any RFO `xchg`) using either `r10b`
/// (`use_r10 = true`) or `al` (`use_r10 = false`). Pair with
/// [`emit_ttas_cold_tail`] placed after the critical section / `jmp`/`ret`
/// so the uncontended acquire path executes with zero taken branches and no
/// cold `pause` bytes between `xchg` and the critical section.
fn emit_ttas_fast_head(
    cw: &mut CodeWriter,
    lock_addr: usize,
    use_r10: bool,
) -> anyhow::Result<TtasPatch> {
    let d_init = cw.rel32_to(lock_addr, 7)?;
    cw.emit(&[0x80, 0x3D]);
    cw.emit(&d_init.to_le_bytes());
    cw.emit(&[0x00]); // cmp byte ptr [lock], 0
    let jne_init_pos = cw.buf.len();
    cw.emit(&[0x75, 0x00]); // jne .spin_cold

    let try_pc = cw.pc();
    if use_r10 {
        cw.emit(&[0x41, 0xB2, 0x01]); // mov r10b, 1
        cw.emit_rel32_at(&[0x44, 0x86, 0x15], lock_addr)?; // xchg [lock], r10b
        cw.emit(&[0x45, 0x84, 0xD2]); // test r10b, r10b
    } else {
        cw.emit(&[0xB0, 0x01]); // mov al, 1
        cw.emit_rel32_at(&[0x86, 0x05], lock_addr)?; // xchg [lock], al
        cw.emit(&[0x84, 0xC0]); // test al, al
    }
    let jnz_retry_pos = cw.buf.len();
    cw.emit(&[0x75, 0x00]); // jnz .spin_cold
    Ok(TtasPatch { try_pc, jne_init_pos, jnz_retry_pos })
}

/// Emits the cold read-spin tail paired with [`emit_ttas_fast_head`], failing
/// cleanly if either `rel8` displacement exceeds signed 8-bit range.
fn emit_ttas_cold_tail(
    cw: &mut CodeWriter,
    lock_addr: usize,
    patch: TtasPatch,
) -> anyhow::Result<()> {
    let spin_off = cw.buf.len();
    let d_init = i8::try_from(spin_off as isize - (patch.jne_init_pos + 2) as isize)
        .map_err(|_| anyhow::anyhow!("p78_parallel: TTAS init rel8 overflow"))?;
    let d_retry = i8::try_from(spin_off as isize - (patch.jnz_retry_pos + 2) as isize)
        .map_err(|_| anyhow::anyhow!("p78_parallel: TTAS retry rel8 overflow"))?;
    cw.buf[patch.jne_init_pos + 1] = d_init as u8;
    cw.buf[patch.jnz_retry_pos + 1] = d_retry as u8;

    let spin_read = cw.pc();
    cw.emit(&[0xF3, 0x90]); // pause
    let d_cmp = cw.rel32_to(lock_addr, 7)?;
    cw.emit(&[0x80, 0x3D]);
    cw.emit(&d_cmp.to_le_bytes());
    cw.emit(&[0x00]); // cmp byte ptr [lock], 0
    let jne_spin = i8::try_from(spin_read as isize - (cw.pc() as isize + 2))
        .map_err(|_| anyhow::anyhow!("p78_parallel: TTAS spin rel8 overflow"))?;
    cw.emit(&[0x75, jne_spin as u8]); // jne .spin_cold
    let jmp_try = patch.try_pc as isize - (cw.pc() as isize + 2);
    if let Ok(rel8) = i8::try_from(jmp_try) {
        cw.emit(&[0xEB, rel8 as u8]); // jmp .try_xchg
    } else {
        cw.emit_jmp_rel32(patch.try_pc)?; // jmp rel32 .try_xchg
    }
    Ok(())
}

struct InlineLockPatch {
    ttas: TtasPatch,
    spin_counter_addr: Option<usize>,
}

/// Emits the straight-line register-preserving (`r10` saved/restored) fast head
/// of a read-first TTAS inline lock acquire. Pair with [`emit_inline_lock_cold_tail`]
/// emitted after the stub's exiting `jmp`/`ret` so uncontended acquires execute
/// with zero taken branches and no cold `pause` loop bytes on the hot path.
fn emit_inline_lock_head(
    cw: &mut CodeWriter,
    lock_addr: usize,
    seq_addr: Option<usize>,
    holds_addr: Option<usize>,
    call_counter_addr: Option<usize>,
    spin_counter_addr: Option<usize>,
) -> anyhow::Result<InlineLockPatch> {
    cw.emit(&[0x41, 0x52]); // push r10
    let ttas = emit_ttas_fast_head(cw, lock_addr, true)?;
    if let Some(sa) = seq_addr {
        cw.emit_rel32_at(&[0xFF, 0x05], sa)?; // inc dword ptr [seq] (now odd!)
    }
    if let Some(cnt_addr) = call_counter_addr {
        cw.emit(&[0x49, 0xBA]); // mov r10, imm64
        cw.emit_u64(cnt_addr as u64);
        cw.emit(&[0xF0, 0x49, 0xFF, 0x02]); // lock inc qword ptr [r10]
    }
    if let Some(ha) = holds_addr {
        let d_set = cw.rel32_to(ha, 7)?;
        cw.emit(&[0xC6, 0x05]);
        cw.emit(&d_set.to_le_bytes());
        cw.emit(&[0x01]);
    }
    cw.emit(&[0x41, 0x5A]); // pop r10
    Ok(InlineLockPatch { ttas, spin_counter_addr })
}

/// Emits the out-of-line cold contended spin loop paired with [`emit_inline_lock_head`].
/// `r10` remains saved on the stack across the spin loop and retry jump, and
/// falls back cleanly from `EB rel8` to `E9 rel32` if a stub + prof counter
/// pushes the backward jump past `-128` bytes.
fn emit_inline_lock_cold_tail(
    cw: &mut CodeWriter,
    lock_addr: usize,
    patch: InlineLockPatch,
) -> anyhow::Result<()> {
    let Some(sp_addr) = patch.spin_counter_addr else {
        return emit_ttas_cold_tail(cw, lock_addr, patch.ttas);
    };
    let spin_off = cw.buf.len();
    let d_init = i8::try_from(spin_off as isize - (patch.ttas.jne_init_pos + 2) as isize)
        .map_err(|_| anyhow::anyhow!("p78_parallel: inline TTAS init rel8 overflow"))?;
    let d_retry = i8::try_from(spin_off as isize - (patch.ttas.jnz_retry_pos + 2) as isize)
        .map_err(|_| anyhow::anyhow!("p78_parallel: inline TTAS retry rel8 overflow"))?;
    cw.buf[patch.ttas.jne_init_pos + 1] = d_init as u8;
    cw.buf[patch.ttas.jnz_retry_pos + 1] = d_retry as u8;

    let spin_read = cw.pc();
    cw.emit(&[0xF3, 0x90]); // pause
    cw.emit(&[0x49, 0xBA]); // mov r10, imm64
    cw.emit_u64(sp_addr as u64);
    cw.emit(&[0xF0, 0x49, 0xFF, 0x02]); // lock inc qword ptr [r10]
    let d_cmp = cw.rel32_to(lock_addr, 7)?;
    cw.emit(&[0x80, 0x3D]);
    cw.emit(&d_cmp.to_le_bytes());
    cw.emit(&[0x00]); // cmp byte ptr [lock], 0
    let jne_spin = i8::try_from(spin_read as isize - (cw.pc() as isize + 2))
        .map_err(|_| anyhow::anyhow!("p78_parallel: inline TTAS spin rel8 overflow"))?;
    cw.emit(&[0x75, jne_spin as u8]); // jne .spin_cold
    let jmp_try = patch.ttas.try_pc as isize - (cw.pc() as isize + 2);
    if let Ok(rel8) = i8::try_from(jmp_try) {
        cw.emit(&[0xEB, rel8 as u8]); // jmp .try_xchg
    } else {
        cw.emit_jmp_rel32(patch.ttas.try_pc)?; // jmp rel32 .try_xchg
    }
    Ok(())
}

/// Emits a zero-RFO-bounce read-first TTAS spinlock + `movzx eax, word ptr [bss_647a]` stub (`NS3-4.2`)
/// replacing the contended `xchg` TAS loop on `OFF_LOCK_647A`.
fn emit_647a_ttas_lock_and_load(
    cw: &mut CodeWriter,
    lock_647a: usize,
    bss_647a: usize,
) -> anyhow::Result<usize> {
    cw.align(16);
    let entry = cw.pc();
    let ttas = emit_ttas_fast_head(cw, lock_647a, false)?;
    cw.emit_rel32_at(&[0x0F, 0xB7, 0x05], bss_647a)?; // movzx eax, word ptr [bss_647a]
    cw.emit(&[0xC3]);
    emit_ttas_cold_tail(cw, lock_647a, ttas)?;
    Ok(entry)
}

/// Pure gating helper (`NS3-4.2`) ensuring default-ON `LARP_P78_RETAINED_SOA` and
/// verify-only runs (`LARP_P78_DELTA_VERIFY=1` / `LARP_RT_SOA_VERIFY=1`) do NOT run
/// dead `UPSTREAM_INBOX` frustum math, cursor reads, or exit hooks when both
/// `LARP_RT_UPSTREAM_SOA=0` and `LARP_P78_UPSTREAM_BYPASS=0`.
#[inline]
const fn upstream_hook_needs(upstream_soa: bool, bypass: bool, _verify: bool) -> (bool, bool) {
    let active = upstream_soa || bypass;
    (active, active)
}

/// Pure gating helper (`NS3-4.2`) for registering `p78_upstream_snapshot_tap`:
/// active ONLY when upstream SoA, upstream bypass, or `LARP_RT_SOA_VERIFY=1` needs it,
/// keeping `UPSTREAM_SNAPSHOT_TAP == 0` on default Release and `LARP_P78_DELTA_VERIFY=1`.
#[inline]
const fn snapshot_tap_needed(upstream_soa: bool, bypass: bool, soa_verify: bool) -> bool {
    upstream_soa || bypass || soa_verify
}

/// Pure spin-budget selector for persistent `larp-p78-1..3` workers: spin long enough to
/// ride out the ~80 us `b0 -> b1` gap in userspace (0 kernel wakes), then park promptly
/// after the final bucket so idle workers free cores for the rest of the frame.
#[inline]
const fn worker_wait_spin_budget(expect_followup: bool) -> u32 {
    if expect_followup {
        WORKER_FOLLOWUP_SPIN_ITERS
    } else {
        WORKER_IDLE_SPIN_ITERS
    }
}

/// Small x86-64 machine-code emitter into `CODE_SLAB`.
struct CodeWriter {
    base: usize,
    buf: Vec<u8>,
}

impl CodeWriter {
    fn new(base: usize, cap: usize) -> Self {
        Self { base, buf: Vec::with_capacity(cap) }
    }

    fn pc(&self) -> usize {
        self.base + self.buf.len()
    }

    fn align(&mut self, a: usize) {
        while !self.buf.len().is_multiple_of(a) {
            self.buf.push(0xCC);
        }
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn rel32_to(&self, target: usize, insn_len: usize) -> anyhow::Result<i32> {
        let next_rip = (self.pc() + insn_len) as i64;
        i32::try_from(target as i64 - next_rip).map_err(|_| {
            anyhow::anyhow!(
                "p78_parallel: target {target:#x} out of rel32 reach from {:#x}",
                self.pc()
            )
        })
    }

    fn emit_rel32_at(&mut self, prefix: &[u8], target: usize) -> anyhow::Result<()> {
        let disp = self.rel32_to(target, prefix.len() + 4)?;
        self.emit(prefix);
        self.emit(&disp.to_le_bytes());
        Ok(())
    }

    fn emit_jmp_rel32(&mut self, target: usize) -> anyhow::Result<()> {
        self.emit_rel32_at(&[0xE9], target)
    }

    fn emit_call_rel32(&mut self, target: usize) -> anyhow::Result<()> {
        self.emit_rel32_at(&[0xE8], target)
    }

    fn emit_abs_jmp(&mut self, target: usize) {
        // jmp qword ptr [rip+0]; dq target
        self.emit(&[0xFF, 0x25, 0, 0, 0, 0]);
        self.emit_u64(target as u64);
    }
}

fn patch_rel32_in_clone(
    code: &mut [u8],
    clone_base: usize,
    off: usize,
    slot_len: usize,
    opcode: u8,
    target: usize,
    expected_prefix: &[u8],
) -> anyhow::Result<()> {
    if off + slot_len > code.len() || slot_len < 5 {
        anyhow::bail!("p78_parallel: patch out of range off={off:#x} len={slot_len}");
    }
    if !code[off..].starts_with(expected_prefix) {
        anyhow::bail!(
            "p78_parallel: unexpected bytes at +{off:#x}: got {:02x?}, expected {:02x?}",
            &code[off..off + expected_prefix.len()],
            expected_prefix
        );
    }
    let patch_va = clone_base + off;
    let disp = i32::try_from(target as i64 - (patch_va + 5) as i64).map_err(|_| {
        anyhow::anyhow!("p78_parallel: rel32 overflow at {patch_va:#x} -> {target:#x}")
    })?;
    code[off] = opcode;
    code[off + 1..off + 5].copy_from_slice(&disp.to_le_bytes());
    for b in &mut code[off + 5..off + slot_len] {
        *b = 0x90;
    }
    Ok(())
}

fn patch_nops_in_clone(
    code: &mut [u8],
    off: usize,
    len: usize,
    expected_prefix: &[u8],
) -> anyhow::Result<()> {
    if off + len > code.len() {
        anyhow::bail!("p78_parallel: nop patch out of range off={off:#x} len={len}");
    }
    if !code[off..].starts_with(expected_prefix) {
        anyhow::bail!(
            "p78_parallel: unexpected bytes for nop at +{off:#x}: got {:02x?}, expected {:02x?}",
            &code[off..off + expected_prefix.len()],
            expected_prefix
        );
    }
    for b in &mut code[off..off + len] {
        *b = 0x90;
    }
    Ok(())
}

/// Emits a zero-stack-shift Win64 TTAS spinlock wrapper (`r10b` scratch only),
/// optionally reentrant via `holds_addr` (tail-jumps straight to `target_addr` when this
/// worker already holds the domain lock!) and optionally bumping `seq_addr` odd/even.
fn emit_spinlock_call_wrapper(
    cw: &mut CodeWriter,
    lock_addr: usize,
    seq_addr: Option<usize>,
    holds_addr: Option<usize>,
    ret_save_addr: usize,
    target_addr: usize,
    prof_relays: Option<(usize, usize, u32, u32, u32)>,
) -> anyhow::Result<usize> {
    cw.align(16);
    let entry = cw.pc();
    if let Some(ha) = holds_addr {
        let d_chk = cw.rel32_to(ha, 7)?;
        cw.emit(&[0x80, 0x3D]);
        cw.emit(&d_chk.to_le_bytes());
        cw.emit(&[0x00]); // cmp byte ptr [holds], 0
        cw.emit(&[0x74, 0x05]); // je +5 (skip 5B jmp target_addr)
        cw.emit_jmp_rel32(target_addr)?; // reentrant fast tail-jump (0 stack shift!)
    }
    if let Some((enter_relay, exit_relay, slot, dom, w)) = prof_relays {
        let slot_dom = (dom << 16) | (slot & 0xFFFF);
        cw.emit_rel32_at(&[0x8F, 0x05], ret_save_addr)?;
        cw.emit(&[0x51, 0x52, 0x41, 0x50, 0x41, 0x51]); // push rcx, rdx, r8, r9
        cw.emit(&[0x48, 0x83, 0xEC, 0x60]); // sub rsp, 0x60
        cw.emit(&[0xC5, 0xF8, 0x29, 0x44, 0x24, 0x20]);
        cw.emit(&[0xC5, 0xF8, 0x29, 0x4C, 0x24, 0x30]);
        cw.emit(&[0xC5, 0xF8, 0x29, 0x54, 0x24, 0x40]);
        cw.emit(&[0xC5, 0xF8, 0x29, 0x5C, 0x24, 0x50]);
        cw.emit(&[0xC5, 0xF8, 0x77]);
        cw.emit(&[0xB9]);
        cw.emit(&slot_dom.to_le_bytes());
        cw.emit(&[0xBA]);
        cw.emit(&w.to_le_bytes());
        cw.emit_call_rel32(enter_relay)?;
        if let Some(ha) = holds_addr {
            let d_set = cw.rel32_to(ha, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_set.to_le_bytes());
            cw.emit(&[0x01]);
        }
        cw.emit(&[0xC5, 0xF8, 0x28, 0x44, 0x24, 0x20]);
        cw.emit(&[0xC5, 0xF8, 0x28, 0x4C, 0x24, 0x30]);
        cw.emit(&[0xC5, 0xF8, 0x28, 0x54, 0x24, 0x40]);
        cw.emit(&[0xC5, 0xF8, 0x28, 0x5C, 0x24, 0x50]);
        cw.emit(&[0x48, 0x83, 0xC4, 0x60]);
        cw.emit(&[0x41, 0x59, 0x41, 0x58, 0x5A, 0x59]);
        cw.emit_call_rel32(target_addr)?;
        if let Some(ha) = holds_addr {
            let d_clr = cw.rel32_to(ha, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_clr.to_le_bytes());
            cw.emit(&[0x00]);
        }
        cw.emit(&[0x50]);
        cw.emit(&[0x48, 0x83, 0xEC, 0x38]);
        cw.emit(&[0xC5, 0xF8, 0x29, 0x44, 0x24, 0x20]);
        cw.emit(&[0xC5, 0xF8, 0x77]);
        cw.emit(&[0xB9]);
        cw.emit(&slot_dom.to_le_bytes());
        cw.emit(&[0xBA]);
        cw.emit(&w.to_le_bytes());
        cw.emit_call_rel32(exit_relay)?;
        cw.emit(&[0xC5, 0xF8, 0x28, 0x44, 0x24, 0x20]);
        cw.emit(&[0x48, 0x83, 0xC4, 0x38]);
        cw.emit(&[0x58]);
        cw.emit_rel32_at(&[0xFF, 0x25], ret_save_addr)?;
        return Ok(entry);
    }
    // Save caller return address outside the critical section using volatile `r10`
    // (avoids microcoded `pop qword ptr [mem]` while holding the lock; `ret_save` is
    // per-worker and unaliased past the `holds_addr` reentrant guard above).
    cw.emit(&[0x4C, 0x8B, 0x14, 0x24]); // mov r10, qword ptr [rsp]
    cw.emit_rel32_at(&[0x4C, 0x89, 0x15], ret_save_addr)?; // mov qword ptr [ret_save], r10
    cw.emit(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8

    // Read-first TTAS spinlock with straight-line uncontended fast path (cold `pause`
    // loop parked after `jmp qword ptr [ret_save]`): zero RFO ping-pong on Zen 4 and
    // zero taken branches between acquire and `call target_addr`.
    let ttas = emit_ttas_fast_head(cw, lock_addr, true)?;
    if let Some(sa) = seq_addr {
        cw.emit_rel32_at(&[0xFF, 0x05], sa)?; // inc dword ptr [seq] (now odd!)
    }
    if let Some(ha) = holds_addr {
        let d_set = cw.rel32_to(ha, 7)?;
        cw.emit(&[0xC6, 0x05]);
        cw.emit(&d_set.to_le_bytes());
        cw.emit(&[0x01]);
    }
    cw.emit_call_rel32(target_addr)?; // call target
    if let Some(ha) = holds_addr {
        let d_clr = cw.rel32_to(ha, 7)?;
        cw.emit(&[0xC6, 0x05]);
        cw.emit(&d_clr.to_le_bytes());
        cw.emit(&[0x00]);
    }
    if let Some(sa) = seq_addr {
        cw.emit_rel32_at(&[0xFF, 0x05], sa)?; // inc dword ptr [seq] (now even!)
    }
    let disp_unlock = cw.rel32_to(lock_addr, 7)?;
    cw.emit(&[0xC6, 0x05]); // mov byte ptr [lock], 0
    cw.emit(&disp_unlock.to_le_bytes());
    cw.emit(&[0x00]);
    cw.emit_rel32_at(&[0xFF, 0x25], ret_save_addr)?; // jmp qword ptr [ret_save]
    emit_ttas_cold_tail(cw, lock_addr, ttas)?;
    Ok(entry)
}

/// Emits a per-worker cold refill helper for `d918` material staging (`V5-A4`):
/// - Clobbers only `eax` and `EFLAGS` (saves/restores `rcx`, `rdx`, `r8`, `r9`;
///   zero XMM touches and stack-alignment-agnostic).
/// - Adaptive slab tapering (`1024` -> `512` below 4096 remaining -> `256` below
///   1536 remaining), clamped to `min(slab, remaining)` via `lock cmpxchg` so
///   `[d918_next]` NEVER overshoots `[d918_gcap]` (`16384` on build 1.0.2.1).
/// - Contiguous in-place extension when `[w_d918_cap] == [d918_next]` (`0`
///   abandoned slots).
/// - Tail-preservation guard: never abandons `have` slots in the current slab
///   to take a non-contiguous tail slab with `grant <= have`.
fn emit_d918_refill_fn(
    cw: &mut CodeWriter,
    d918_next_addr: usize,
    d918_gcap_addr: usize,
    w_d918_addr: usize,
    w_d918_cap_addr: usize,
) -> anyhow::Result<usize> {
    cw.align(16);
    let entry = cw.pc();

    cw.emit(&[0x51, 0x52, 0x41, 0x50, 0x41, 0x51]); // push rcx, rdx, r8, r9
    cw.emit_rel32_at(&[0x44, 0x8B, 0x05], w_d918_cap_addr)?; // mov r8d, [w_cap]
    cw.emit_rel32_at(&[0x44, 0x0F, 0xB7, 0x0D], w_d918_addr)?; // movzx r9d, word ptr [w_cur]

    // r9d = have = cap_w.saturating_sub(cur_w)
    cw.emit(&[0x44, 0x89, 0xC0]); // mov eax, r8d
    cw.emit(&[0x44, 0x29, 0xC8]); // sub eax, r9d
    cw.emit(&[0x73, 0x02]); // jnb +2
    cw.emit(&[0x31, 0xC0]); // xor eax, eax
    cw.emit(&[0x41, 0x89, 0xC1]); // mov r9d, eax

    // Re-check headroom (keeps standalone calls & fast-path consistent; imm32 for >=128).
    cw.emit(&[0x41, 0x81, 0xF9]);
    cw.emit(&D918_REFILL_HEADROOM.to_le_bytes()); // cmp r9d, 256
    let jae_done_headroom = cw.buf.len();
    cw.emit(&[0x0F, 0x83, 0, 0, 0, 0]); // jae .done

    cw.emit_rel32_at(&[0x8B, 0x05], d918_next_addr)?; // mov eax, [d918_next]

    let retry_pc = cw.pc();
    cw.emit_rel32_at(&[0x8B, 0x0D], d918_gcap_addr)?; // mov ecx, [d918_gcap]
    cw.emit(&[0x39, 0xC8]); // cmp eax, ecx (next >= gcap?)
    let jae_done_full = cw.buf.len();
    cw.emit(&[0x0F, 0x83, 0, 0, 0, 0]); // jae .done
    cw.emit(&[0x29, 0xC1]); // sub ecx, eax (ecx = rem = gcap - next > 0)

    // Adaptive slab taper in edx: 1024 (>= 4096), 512 (1536..4096), 256 (< 1536).
    cw.emit(&[0xBA]);
    cw.emit(&D918_SLAB_SIZE.to_le_bytes()); // mov edx, 256
    cw.emit(&[0x81, 0xF9]);
    cw.emit(&D918_MID_THRESHOLD.to_le_bytes()); // cmp ecx, 2048
    let jae_slab_1 = cw.buf.len();
    cw.emit(&[0x73, 0x00]); // jae .slab_chosen
    cw.emit(&[0xBA]);
    cw.emit(&D918_MID_SLAB_SIZE.to_le_bytes()); // mov edx, 128
    cw.emit(&[0x81, 0xF9]);
    cw.emit(&D918_TAIL_THRESHOLD.to_le_bytes()); // cmp ecx, 512
    let jae_slab_2 = cw.buf.len();
    cw.emit(&[0x73, 0x00]); // jae .slab_chosen
    cw.emit(&[0xBA]);
    cw.emit(&D918_TAIL_SLAB_SIZE.to_le_bytes()); // mov edx, 64

    let slab_chosen_off = cw.buf.len();
    cw.buf[jae_slab_1 + 1] = (slab_chosen_off - (jae_slab_1 + 2)) as u8;
    cw.buf[jae_slab_2 + 1] = (slab_chosen_off - (jae_slab_2 + 2)) as u8;

    // ecx = grant = min(rem, slab)  (1 <= grant <= rem)
    cw.emit(&[0x39, 0xD1]); // cmp ecx, edx
    cw.emit(&[0x76, 0x02]); // jbe +2
    cw.emit(&[0x89, 0xD1]); // mov ecx, edx

    // Contiguous check: cap_w != 0 && cap_w == next
    cw.emit(&[0x45, 0x85, 0xC0]); // test r8d, r8d
    let jz_non_contig = cw.buf.len();
    cw.emit(&[0x74, 0x00]); // jz .non_contig
    cw.emit(&[0x41, 0x39, 0xC0]); // cmp r8d, eax
    let jne_non_contig = cw.buf.len();
    cw.emit(&[0x75, 0x00]); // jne .non_contig

    // Contiguous extension: extend [w_cur .. next + grant) with 0 abandoned slots.
    cw.emit(&[0x8D, 0x14, 0x08]); // lea edx, [rax + rcx]
    cw.emit_rel32_at(&[0xF0, 0x0F, 0xB1, 0x15], d918_next_addr)?; // lock cmpxchg [d918_next], edx
    cw.emit_rel32_at(&[0x0F, 0x85], retry_pc)?; // jne .retry
    cw.emit_rel32_at(&[0x89, 0x15], w_d918_cap_addr)?; // mov [w_cap], edx
    let jmp_done_contig = cw.buf.len();
    cw.emit(&[0xE9, 0, 0, 0, 0]); // jmp .done

    let non_contig_off = cw.buf.len();
    cw.buf[jz_non_contig + 1] = (non_contig_off - (jz_non_contig + 2)) as u8;
    cw.buf[jne_non_contig + 1] = (non_contig_off - (jne_non_contig + 2)) as u8;

    // Non-contiguous: refuse to abandon `have` slots for `grant <= have`.
    cw.emit(&[0x44, 0x39, 0xC9]); // cmp ecx, r9d (grant <= have?)
    let jbe_done_keep = cw.buf.len();
    cw.emit(&[0x0F, 0x86, 0, 0, 0, 0]); // jbe .done
    cw.emit(&[0x8D, 0x14, 0x08]); // lea edx, [rax + rcx]
    cw.emit_rel32_at(&[0xF0, 0x0F, 0xB1, 0x15], d918_next_addr)?; // lock cmpxchg [d918_next], edx
    cw.emit_rel32_at(&[0x0F, 0x85], retry_pc)?; // jne .retry
    cw.emit_rel32_at(&[0x66, 0x89, 0x05], w_d918_addr)?; // mov [w_cur], ax
    cw.emit_rel32_at(&[0x89, 0x15], w_d918_cap_addr)?; // mov [w_cap], edx

    let done_off = cw.buf.len();
    for pos in [jae_done_headroom, jae_done_full, jbe_done_keep] {
        let rel = (done_off as i64 - (pos + 6) as i64) as i32;
        cw.buf[pos + 2..pos + 6].copy_from_slice(&rel.to_le_bytes());
    }
    let rel_contig = (done_off as i64 - (jmp_done_contig + 5) as i64) as i32;
    cw.buf[jmp_done_contig + 1..jmp_done_contig + 5].copy_from_slice(&rel_contig.to_le_bytes());

    cw.emit(&[0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0xC3]); // pop r9, r8, rdx, rcx; ret
    Ok(entry)
}

/// Clones `[orig_start .. orig_end)` to `clone_base`, rewriting every RIP-relative
/// memory operand and near relative branch/call via `iced-x86`.
#[allow(clippy::too_many_arguments)]
fn clone_and_relocate_region(
    src: &[u8],
    orig_start: usize,
    clone_base: usize,
    base: usize,
    w: usize,
    region_clones: &[usize; NUM_REGIONS],
    call_redirects: &[(usize, usize)],
) -> anyhow::Result<Vec<u8>> {
    let mut dst = src.to_vec();
    let orig_end = orig_start + src.len();
    let scratch_orig_start = base + BSS_SCRATCH_START;
    let scratch_orig_end = base + BSS_SCRATCH_END;
    let scratch_dst = worker_data_addr(w, OFF_SCRATCH);
    let d918_orig = base + BSS_D918;
    let d918_dst = worker_data_addr(w, OFF_D918);
    let c647e_orig = base + BSS_647E;
    let c647e_dst = worker_data_addr(w, OFF_647E);
    let c644c_orig = base + BSS_644C;
    let c644c_dst = worker_data_addr(w, OFF_644C);
    let c6448_orig = base + BSS_6448;
    let c6448_dst = worker_data_addr(w, OFF_644C_CAP);

    let mut decoder = Decoder::with_ip(64, src, orig_start as u64, DecoderOptions::NONE);
    let mut instr = Instruction::default();
    while decoder.can_decode() {
        let off = decoder.position();
        decoder.decode_out(&mut instr);
        if instr.is_invalid() {
            anyhow::bail!(
                "p78_parallel: invalid instruction at {:#x} (off {off:#x})",
                orig_start + off
            );
        }
        let len = instr.len();
        let clone_next = clone_base + off + len;

        // 1. Rewrite RIP-relative memory operand `[rip + disp32]`.
        if instr.is_ip_rel_memory_operand() {
            let co = decoder.get_constant_offsets(&instr);
            if co.displacement_size() != 4 {
                anyhow::bail!("p78_parallel: non-4B RIP disp at {:#x}", orig_start + off);
            }
            let target = instr.ip_rel_memory_address() as usize;
            let new_target = if (scratch_orig_start..scratch_orig_end).contains(&target) {
                scratch_dst + (target - scratch_orig_start)
            } else if target == d918_orig {
                d918_dst
            } else if target == c647e_orig {
                c647e_dst
            } else if target == c644c_orig {
                c644c_dst
            } else if target == c6448_orig {
                c6448_dst
            } else {
                target
            };
            let new_disp = i32::try_from(new_target as i64 - clone_next as i64).map_err(|_| {
                anyhow::anyhow!(
                    "p78_parallel: RIP disp32 overflow at {:#x} -> {new_target:#x}",
                    clone_base + off
                )
            })?;
            let doff = off + co.displacement_offset();
            dst[doff..doff + 4].copy_from_slice(&new_disp.to_le_bytes());
        }

        // 2. Rewrite near relative calls and branches (`E8`, `E9`, `0F 8x`).
        let fc = instr.flow_control();
        if matches!(
            fc,
            FlowControl::Call | FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
        ) && instr.op0_kind() == OpKind::NearBranch64
        {
            let target = instr.near_branch64() as usize;
            let co = decoder.get_constant_offsets(&instr);
            if co.immediate_size() == 1 {
                if !(orig_start..orig_end).contains(&target) {
                    anyhow::bail!(
                        "p78_parallel: rel8 branch escapes region at {:#x} -> {target:#x}",
                        orig_start + off
                    );
                }
            } else if co.immediate_size() == 4 {
                let mut redirected = None;
                if fc == FlowControl::Call {
                    for &(orig_fn, new_fn) in call_redirects {
                        if target == orig_fn {
                            redirected = Some(new_fn);
                            break;
                        }
                    }
                }
                let new_target = if let Some(r) = redirected {
                    r
                } else if (orig_start..orig_end).contains(&target) {
                    continue;
                } else {
                    let mut found_reg = None;
                    for (ri, &(rs, _re)) in REGIONS.iter().enumerate() {
                        if target == base + rs {
                            found_reg = Some(region_clones[ri]);
                            break;
                        }
                    }
                    found_reg.unwrap_or(target)
                };
                let new_rel =
                    i32::try_from(new_target as i64 - clone_next as i64).map_err(|_| {
                        anyhow::anyhow!(
                            "p78_parallel: branch rel32 overflow at {:#x} -> {new_target:#x}",
                            clone_base + off
                        )
                    })?;
                let ioff = off + co.immediate_offset();
                dst[ioff..ioff + 4].copy_from_slice(&new_rel.to_le_bytes());
            }
        }
    }
    Ok(dst)
}

/// Builds all `MAX_WORKERS` (8) per-worker cloned code instances & shared atomic/lock stubs in `CODE_SLAB`.
fn build_cloned_code(base: usize) -> anyhow::Result<[usize; MAX_WORKERS]> {
    let db = TitleDb::retail_1_0_2_1();
    let swiss_cur_idx = db
        .resolve(base, SymbolId::P78SwissCurIdx)
        .ok_or_else(|| anyhow::anyhow!("TitleDb missing P78SwissCurIdx"))?;
    let items_635c = db
        .resolve(base, SymbolId::P78Items635c)
        .ok_or_else(|| anyhow::anyhow!("TitleDb missing P78Items635c"))?;
    // `DATA_SLAB` stays read-write in `near_data` (the loader's trailing `stub_slab` is sealed
    // `PAGE_EXECUTE_READ` by `LoadedImage::finalize_large_page_protections`).
    let data_slab = larp_loader::near_data(base + NEAR_DATA_HINT_OFF, DATA_SLAB_BYTES)
        .map_err(|e| anyhow::anyhow!("near_data(DATA_SLAB) failed: {e}"))?;
    DATA_SLAB.store(data_slab, Ordering::Release);

    // `V4-E2`: prefer the loader's trailing `2 MiB MEM_LARGE_PAGES` stub slab when available and
    // within `rel32` reach of both the image and `DATA_SLAB` (saves ~98 4 KiB iTLB entries).
    // Note: `p78_parallel::install` runs before `finalize_large_page_protections()`, so when
    // `code_from_stub_slab` is `true` the slab is currently RWX and sealed RX as a whole by the
    // loader (calling `VirtualProtect` on a sub-2MiB slice would fail on `MEM_LARGE_PAGES`).
    let (code_slab, code_from_stub_slab) = match larp_loader::alloc_from_stub_slab(CODE_SLAB_BYTES, 64) {
        Some(addr)
            if span_within_rel32(addr, CODE_SLAB_BYTES, data_slab, DATA_SLAB_BYTES)
                && span_within_rel32(addr, CODE_SLAB_BYTES, base, IMAGE_REL32_SPAN) =>
        {
            (addr, true)
        }
        _ => {
            let addr = larp_loader::near_data(base + NEAR_DATA_HINT_OFF, CODE_SLAB_BYTES)
                .map_err(|e| anyhow::anyhow!("near_data(CODE_SLAB) failed: {e}"))?;
            (addr, false)
        }
    };
    let mut cw = CodeWriter::new(code_slab, CODE_SLAB_BYTES);

    // ---- Shared stubs (used by all workers) ----
    cw.align(16);
    let stub_lock_add_db10 = cw.pc();
    cw.emit_rel32_at(&[0xF0, 0x48, 0x01, 0x05], base + BSS_DB10)?;
    cw.emit(&[0xC3]);

    cw.align(16);
    let stub_lock_add_db10_rdi = cw.pc();
    cw.emit_rel32_at(&[0xF0, 0x48, 0x01, 0x3D], base + BSS_DB10)?;
    cw.emit(&[0xC3]);

    cw.align(16);
    let stub_xadd_dc54_1 = cw.pc();
    cw.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
    cw.emit_rel32_at(&[0xF0, 0x0F, 0xC1, 0x05], base + BSS_DC54)?;
    cw.emit(&[0xC3]);

    cw.align(16);
    let stub_xadd_dc54_2 = cw.pc();
    cw.emit(&[0xB8, 0x02, 0x00, 0x00, 0x00]);
    cw.emit_rel32_at(&[0xF0, 0x0F, 0xC1, 0x05], base + BSS_DC54)?;
    cw.emit(&[0xC3]);

    cw.align(16);
    let stub_xadd_dc54_r13d = cw.pc();
    cw.emit(&[0x44, 0x89, 0xE8]);
    cw.emit_rel32_at(&[0xF0, 0x0F, 0xC1, 0x05], base + BSS_DC54)?;
    cw.emit(&[0xC3]);

    cw.align(16);
    let relay_atomic_647c = cw.pc();
    cw.emit_abs_jmp(p78_atomic_647c as *const () as usize);

    cw.align(16);
    let relay_w0_join = cw.pc();
    cw.emit_abs_jmp(p78_w0_join_b0_slices as *const () as usize);

    cw.align(16);
    let relay_swiss_a_find_cur = cw.pc();
    cw.emit_abs_jmp(p78_swiss_a_find_cur as *const () as usize);

    let prof_lock = lock_prof_enabled();
    cw.align(16);
    let relay_prof_enter = cw.pc();
    cw.emit_abs_jmp(p78_prof_lock_enter as *const () as usize);
    cw.align(16);
    let relay_prof_exit = cw.pc();
    cw.emit_abs_jmp(p78_prof_lock_exit as *const () as usize);

    let lock_d894 = shared_data_addr(OFF_LOCK_D894);
    cw.align(16);
    let stub_d894_lock_and_load = cw.pc();
    {
        let ttas = emit_ttas_fast_head(&mut cw, lock_d894, false)?;
        cw.emit_rel32_at(&[0x8B, 0x05], base + BSS_D894)?;
        cw.emit(&[0xC3]);
        emit_ttas_cold_tail(&mut cw, lock_d894, ttas)?;
    }

    cw.align(16);
    let stub_d894_store_and_unlock = cw.pc();
    {
        cw.emit(&[0x41, 0x89, 0x6C, 0x00, 0x08]);
        let d = cw.rel32_to(lock_d894, 7)?;
        cw.emit(&[0xC6, 0x05]);
        cw.emit(&d.to_le_bytes());
        cw.emit(&[0x00, 0xC3]);
    }

    let lock_647a = shared_data_addr(OFF_LOCK_647A);
    let stub_647a_lock_and_load =
        emit_647a_ttas_lock_and_load(&mut cw, lock_647a, base + BSS_647A)?;

    cw.align(16);
    let stub_647a_write_and_unlock = cw.pc();
    {
        cw.emit_rel32_at(&[0x66, 0x89, 0x15], base + BSS_647A)?;
        cw.emit(&[0x41, 0x89, 0x04, 0x88]);
        let d = cw.rel32_to(lock_647a, 7)?;
        cw.emit(&[0xC6, 0x05]);
        cw.emit(&d.to_le_bytes());
        cw.emit(&[0x00, 0xC3]);
    }

    let lock_bucket = shared_data_addr(OFF_LOCK_BUCKET);
    let lock_swiss_b = shared_data_addr(OFF_LOCK_SWISS_B);
    let seq_swiss_b = shared_data_addr(OFF_SEQ_SWISS_B);
    let lock_swiss_a = shared_data_addr(OFF_LOCK_SWISS_A);
    let seq_swiss_a = shared_data_addr(OFF_SEQ_SWISS_A);
    let lock_items = shared_data_addr(OFF_LOCK_ITEMS);
    let mut entries = [0usize; MAX_WORKERS];

    // ---- Per-worker clones & per-worker stubs ----
    for w in 0..MAX_WORKERS {
        let ret_swiss_a = worker_data_addr(w, OFF_RET_SWISS_A);
        let ret_swiss_b = worker_data_addr(w, OFF_RET_SWISS_B);
        let ret_items = worker_data_addr(w, OFF_RET_ITEMS);
        let ret_bucket = worker_data_addr(w, OFF_RET_BUCKET);
        let holds_swiss_a = worker_data_addr(w, OFF_HOLDS_SWISS_A);
        let holds_swiss_b = worker_data_addr(w, OFF_HOLDS_SWISS_B);
        let holds_items = worker_data_addr(w, OFF_HOLDS_ITEMS);
        let seq_a_tmp = worker_data_addr(w, OFF_SEQ_A_TMP);
        let seq_b_tmp = worker_data_addr(w, OFF_SEQ_B_TMP);
        let ret_9cd0_a567 = worker_data_addr(w, OFF_RET_9CD0_A567);
        let dcd4_addr = worker_data_addr(w, OFF_SCRATCH + 4);
        let s17244_addr = worker_data_addr(w, OFF_SCRATCH + (0x0841_7244 - BSS_SCRATCH_START));

        cw.align(16);
        let stub_xadd_dcd4 = cw.pc();
        cw.emit_rel32_at(&[0x8B, 0x05], dcd4_addr)?;
        cw.emit_rel32_at(&[0xF0, 0x0F, 0xC1, 0x05], base + BSS_DC54)?;
        cw.emit(&[0xC3]);

        cw.align(16);
        let stub_xadd_17244 = cw.pc();
        cw.emit_rel32_at(&[0x8B, 0x05], s17244_addr)?;
        cw.emit_rel32_at(&[0xF0, 0x0F, 0xC1, 0x05], base + BSS_DC54)?;
        cw.emit(&[0xC3]);

        cw.align(16);
        let stub_d918_cap = cw.pc();
        cw.emit_rel32_at(&[0x8B, 0x05], worker_data_addr(w, OFF_D918_CAP))?;
        cw.emit(&[0xC3]);

        cw.align(16);
        let stub_647e_cap = cw.pc();
        cw.emit_rel32_at(&[0x8B, 0x05], worker_data_addr(w, OFF_647E_CAP))?;
        cw.emit(&[0xC3]);

        // Pre-reserve aligned slots for all 20 cloned regions so we know their exact addresses first!
        let mut region_clones = [0usize; NUM_REGIONS];
        let mut region_buf_offsets = [0usize; NUM_REGIONS];
        for (ri, &(rs, re)) in REGIONS.iter().enumerate() {
            cw.align(16);
            region_clones[ri] = cw.pc();
            region_buf_offsets[ri] = cw.buf.len();
            cw.buf.resize(cw.buf.len() + (re - rs), 0xCC);
        }
        entries[w] = region_clones[0];

        // Leaf `LOCK_BUCKET` wrapper (`title+0x4E93BD0`).
        let wrap_bucket_append = emit_spinlock_call_wrapper(
            &mut cw,
            lock_bucket,
            None,
            None,
            ret_bucket,
            base + FN_BUCKET_APPEND,
            prof_lock.then_some((relay_prof_enter, relay_prof_exit, 6, DOM_BUCKET, w as u32)),
        )?;

        // Leaf `LOCK_ITEMS` wrappers (reentrant via `holds_items`; used from ALL regions!).
        let mut items_wrappers: Vec<(usize, usize)> = Vec::with_capacity(ITEMS_EXT_CALLEES.len());
        let mut wrap_items_00751c0 = 0usize;
        for (idx, &rva) in ITEMS_EXT_CALLEES.iter().enumerate() {
            let pr = prof_lock.then_some((relay_prof_enter, relay_prof_exit, (11 + idx) as u32, DOM_ITEMS, w as u32));
            let wfn = emit_spinlock_call_wrapper(&mut cw, lock_items, None, Some(holds_items), ret_items, base + rva, pr)?;
            if rva == rt_corners::TAKE_CORNERS_RVA {
                wrap_items_00751c0 = wfn;
            }
            items_wrappers.push((base + rva, wfn));
        }

        // Redirects for unlocked regions (`R0, R1, R2, R4, R5, R6, R7, R9, R11, R13, R17`):
        // - R8 (`0291a00`), R10 (`552d4c0`), R12 (`3269cd0`) enter 100% LOCK-FREE with seqlock + double-check!
        // - R16, R18, R19, R14 hold `LOCK_SWISS_A`; R3 holds `LOCK_SWISS_A -> LOCK_ITEMS`; R15 holds `LOCK_SWISS_B`.
        // - All domain wrappers are per-worker reentrant (`holds_swiss_a/b/items`), so nested calls like
        //   `R16 -> R2 -> title+0x4EE1950` tail-jump cleanly without deadlocking!
        let mut call_redirects_normal: Vec<(usize, usize)> = Vec::with_capacity(32);
        call_redirects_normal.push((base + FN_D918_CAP, stub_d918_cap));
        call_redirects_normal.push((base + FN_647E_CAP, stub_647e_cap));
        call_redirects_normal.push((base + FN_647C_ALLOC, relay_atomic_647c));
        call_redirects_normal.push((base + FN_BUCKET_APPEND, wrap_bucket_append));
        call_redirects_normal.extend_from_slice(&items_wrappers);

        // Whole-function SwissA regions: R16 (0), R18 (1), R19 (2), R14 (3).
        for &(slot, ri, rva) in &[
            (0u32, 16usize, R_H16_START),
            (1, 18, R_H18_START),
            (2, 19, R_H19_START),
            (3, 14, R_H14_START),
        ] {
            let pr = prof_lock.then_some((relay_prof_enter, relay_prof_exit, slot, DOM_SWISS_A, w as u32));
            call_redirects_normal.push((
                base + rva,
                emit_spinlock_call_wrapper(&mut cw, lock_swiss_a, Some(seq_swiss_a), Some(holds_swiss_a), ret_swiss_a, region_clones[ri], pr)?,
            ));
        }
        // Whole-function SwissB region: R15 (slot 4).
        {
            let pr = prof_lock.then_some((relay_prof_enter, relay_prof_exit, 4, DOM_SWISS_B, w as u32));
            call_redirects_normal.push((
                base + R_H15_START,
                emit_spinlock_call_wrapper(&mut cw, lock_swiss_b, Some(seq_swiss_b), Some(holds_swiss_b), ret_swiss_b, region_clones[15], pr)?,
            ));
        }
        // Whole-function SwissA + Items region: R3 (`0x0503_B340`, slot 5, touches both SwissA and inline 634c).
        {
            let r3_inner = emit_spinlock_call_wrapper(&mut cw, lock_items, None, Some(holds_items), ret_items, region_clones[3], None)?;
            let pr = prof_lock.then_some((relay_prof_enter, relay_prof_exit, 5, DOM_SWISS_A, w as u32));
            call_redirects_normal.push((
                base + R_H3_START,
                emit_spinlock_call_wrapper(&mut cw, lock_swiss_a, Some(seq_swiss_a), Some(holds_swiss_a), ret_swiss_a, r3_inner, pr)?,
            ));
        }
        // External SwissA callees (slots 7..9).
        for (idx, &rva) in SWISS_A_EXT_CALLEES.iter().enumerate() {
            let pr = prof_lock.then_some((relay_prof_enter, relay_prof_exit, (7 + idx) as u32, DOM_SWISS_A, w as u32));
            call_redirects_normal.push((
                base + rva,
                emit_spinlock_call_wrapper(&mut cw, lock_swiss_a, Some(seq_swiss_a), Some(holds_swiss_a), ret_swiss_a, base + rva, pr)?,
            ));
        }
        // External SwissB callee (slot 10).
        for (idx, &rva) in SWISS_B_EXT_CALLEES.iter().enumerate() {
            let pr = prof_lock.then_some((relay_prof_enter, relay_prof_exit, (10 + idx) as u32, DOM_SWISS_B, w as u32));
            call_redirects_normal.push((
                base + rva,
                emit_spinlock_call_wrapper(&mut cw, lock_swiss_b, Some(seq_swiss_b), Some(holds_swiss_b), ret_swiss_b, base + rva, pr)?,
            ));
        }

        // Redirects for regions ALREADY executing under `LOCK_SWISS_A` or `LOCK_SWISS_B`
        // (keep leaf `LOCK_ITEMS` + `LOCK_BUCKET`!).
        let mut call_redirects_swiss: Vec<(usize, usize)> = Vec::with_capacity(4 + items_wrappers.len());
        call_redirects_swiss.push((base + FN_D918_CAP, stub_d918_cap));
        call_redirects_swiss.push((base + FN_647E_CAP, stub_647e_cap));
        call_redirects_swiss.push((base + FN_647C_ALLOC, relay_atomic_647c));
        call_redirects_swiss.push((base + FN_BUCKET_APPEND, wrap_bucket_append));
        call_redirects_swiss.extend_from_slice(&items_wrappers);

        // Redirects for R3 (already holds BOTH `LOCK_SWISS_A` and `LOCK_ITEMS`!).
        let call_redirects_r3: [(usize, usize); 4] = [
            (base + FN_D918_CAP, stub_d918_cap),
            (base + FN_647E_CAP, stub_647e_cap),
            (base + FN_647C_ALLOC, relay_atomic_647c),
            (base + FN_BUCKET_APPEND, wrap_bucket_append),
        ];

        // ---- Optional lock-prof counter addresses for split read-first TTAS inline locks ----
        let prof_call_addr = |slot: Option<u32>| -> Option<usize> {
            prof_lock
                .then_some(slot)
                .flatten()
                .map(|s| (&raw const PROF_CALLS[s as usize]) as usize)
        };
        let prof_spin_addr = |slot: Option<u32>| -> Option<usize> {
            prof_lock
                .then_some(slot)
                .flatten()
                .map(|s| (&raw const PROF_SPINS[s as usize]) as usize)
        };

        // ---- 1) R8 (`0x0029_1A00`, SwissTable B): seqlock cur-probe + LOCK_SWISS_B + leaf LOCK_ITEMS ----
        // Seqlock read-begin at `0x0029_1C5E` (`mov eax, [title+0x840D8A8]`, 6B; eax is dead!).
        cw.align(16);
        let stub_0291_probe_begin = cw.pc();
        {
            let d_chk = cw.rel32_to(holds_swiss_b, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_held = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            let spin_seq = cw.pc();
            cw.emit_rel32_at(&[0x8B, 0x05], seq_swiss_b)?; // mov eax, [seq_swiss_b]
            cw.emit(&[0xA8, 0x01]); // test al, 1
            let jz_even = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit(&[0xF3, 0x90]); // pause
            let back = spin_seq as isize - (cw.pc() as isize + 2);
            cw.emit(&[0xEB, back as i8 as u8]);
            let even_off = cw.buf.len();
            cw.buf[jz_even + 1] = (even_off - (jz_even + 2)) as u8;
            cw.emit_rel32_at(&[0x89, 0x05], seq_b_tmp)?; // mov [seq_b_tmp], eax
            let held_off = cw.buf.len();
            cw.buf[jne_held + 1] = (held_off - (jne_held + 2)) as u8;
            cw.emit_rel32_at(&[0x8B, 0x05], swiss_cur_idx)?; // mov eax, [title+0x840D8A8]
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_1C64 - R_H8_START))?;
        }

        // Seqlock verify on `cur` hit at `0x0029_1F14` (`add r12, 8; jmp 0x0029_312E`, 9B; eax is dead!).
        cw.align(16);
        let stub_0291_hit_verify = cw.pc();
        {
            let d_chk = cw.rel32_to(holds_swiss_b, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_ok = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            cw.emit_rel32_at(&[0x8B, 0x05], seq_swiss_b)?;
            cw.emit_rel32_at(&[0x3B, 0x05], seq_b_tmp)?;
            let je_ok = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit(&[0x4C, 0x8B, 0xAD, 0xF8, 0x00, 0x00, 0x00]); // mov r13, [rbp+0xf8]
            cw.emit(&[0x8A, 0x9D, 0x67, 0x01, 0x00, 0x00]); // mov bl, [rbp+0x167]
            cw.emit_jmp_rel32(stub_0291_probe_begin)?;
            let ok_off = cw.buf.len();
            cw.buf[jne_ok + 1] = (ok_off - (jne_ok + 2)) as u8;
            cw.buf[je_ok + 1] = (ok_off - (je_ok + 2)) as u8;
            cw.emit(&[0x49, 0x83, 0xC4, 0x08]); // add r12, 8
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_312E - R_H8_START))?;
        }

        // Seqlock verify on `cur` null-BLAS hit at `0x0029_1EB2` (`je 0x0029_312B`, 6B; eax is dead!).
        cw.align(16);
        let stub_0291_null_verify = cw.pc();
        {
            cw.emit_rel32_at(&[0x0F, 0x85], region_clones[8] + (0x0029_1EB8 - R_H8_START))?; // jne 1eb8
            let d_chk = cw.rel32_to(holds_swiss_b, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_ok = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            cw.emit_rel32_at(&[0x8B, 0x05], seq_swiss_b)?;
            cw.emit_rel32_at(&[0x3B, 0x05], seq_b_tmp)?;
            let je_ok = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit(&[0x4C, 0x8B, 0xAD, 0xF8, 0x00, 0x00, 0x00]);
            cw.emit(&[0x8A, 0x9D, 0x67, 0x01, 0x00, 0x00]);
            cw.emit_jmp_rel32(stub_0291_probe_begin)?;
            let ok_off = cw.buf.len();
            cw.buf[jne_ok + 1] = (ok_off - (jne_ok + 2)) as u8;
            cw.buf[je_ok + 1] = (ok_off - (je_ok + 2)) as u8;
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_312B - R_H8_START))?;
        }

        cw.align(16);
        let stub_0291_miss = cw.pc();
        {
            let d_chk = cw.rel32_to(holds_swiss_b, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_already = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            let lock_patch = emit_inline_lock_head(
                &mut cw,
                lock_swiss_b,
                Some(seq_swiss_b),
                Some(holds_swiss_b),
                prof_call_addr(Some(21)),
                prof_spin_addr(Some(21)),
            )?;
            cw.emit(&[0x4C, 0x8B, 0xAD, 0xF8, 0x00, 0x00, 0x00]); // mov r13, [rbp+0xf8]
            cw.emit(&[0x8A, 0x9D, 0x67, 0x01, 0x00, 0x00]); // mov bl, [rbp+0x167]
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_1C5E - R_H8_START))?;
            let already_off = cw.buf.len();
            cw.buf[jne_already + 1] = (already_off - (jne_already + 2)) as u8;
            cw.emit(&[0xB9, 0x01, 0x00, 0x00, 0x00]); // mov ecx, 1
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_1DD0 - R_H8_START))?;
            emit_inline_lock_cold_tail(&mut cw, lock_swiss_b, lock_patch)?;
        }

        cw.align(16);
        let stub_0291_unlock_2665 = cw.pc();
        {
            let d_clr = cw.rel32_to(holds_swiss_b, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_clr.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit_rel32_at(&[0xFF, 0x05], seq_swiss_b)?; // inc [seq_swiss_b] (now even!)
            let d_ul = cw.rel32_to(lock_swiss_b, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_ul.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit(&[0x80, 0xBD, 0x20, 0x01, 0x00, 0x00, 0x00]); // cmp byte ptr [rbp+0x120], 0
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_266C - R_H8_START))?;
        }

        cw.align(16);
        let stub_0291_ed0 = cw.pc();
        {
            let d_chk = cw.rel32_to(holds_swiss_b, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_do = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            let lock_patch = emit_inline_lock_head(
                &mut cw,
                lock_swiss_b,
                Some(seq_swiss_b),
                Some(holds_swiss_b),
                prof_call_addr(Some(21)),
                prof_spin_addr(Some(21)),
            )?;
            cw.emit(&[0x49, 0x8B, 0x44, 0x24, 0x18]); // mov rax, [r12+0x18]
            cw.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
            cw.emit_rel32_at(&[0x0F, 0x88], region_clones[8] + (0x0029_1F14 - R_H8_START))?;
            let do_off = cw.buf.len();
            cw.buf[jne_do + 1] = (do_off - (jne_do + 2)) as u8;
            cw.emit(&[0x41, 0x81, 0x4C, 0x24, 0x08, 0x00, 0x00, 0xFF, 0xFF]);
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_1ED9 - R_H8_START))?;
            emit_inline_lock_cold_tail(&mut cw, lock_swiss_b, lock_patch)?;
        }

        cw.align(16);
        let stub_0291_ret = cw.pc();
        {
            cw.emit(&[0x5D, 0xC5, 0xF8, 0x77]); // pop rbp; vzeroupper
            let d_chk = cw.rel32_to(holds_swiss_b, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let je_ret = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            let d_clr = cw.rel32_to(holds_swiss_b, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_clr.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit_rel32_at(&[0xFF, 0x05], seq_swiss_b)?; // inc [seq_swiss_b] (now even!)
            let d_ul = cw.rel32_to(lock_swiss_b, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_ul.to_le_bytes());
            cw.emit(&[0x00]);
            let ret_off = cw.buf.len();
            cw.buf[je_ret + 1] = (ret_off - (je_ret + 2)) as u8;
            cw.emit(&[0xC3]);
        }

        // Leaf `LOCK_ITEMS` around R8's inline `title+0x840634c` (`371d..37dd`) and `title+0x840635c` (`39bb..3ac1`) pushes.
        cw.align(16);
        let stub_r8_634c_lock = cw.pc();
        {
            let lock_patch = emit_inline_lock_head(&mut cw, lock_items, None, None, None, None)?;
            cw.emit(&[0x49, 0x8B, 0x5C, 0x24, 0x08]); // mov rbx, [r12+8]
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_3722 - R_H8_START))?;
            emit_inline_lock_cold_tail(&mut cw, lock_items, lock_patch)?;
        }
        cw.align(16);
        let stub_r8_634c_unlock = cw.pc();
        {
            cw.emit(&[0xC6, 0x44, 0x06, 0x08, 0x00]); // mov byte ptr [rsi+rax+8], 0
            let d_ul = cw.rel32_to(lock_items, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_ul.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_37E2 - R_H8_START))?;
        }
        cw.align(16);
        let stub_r8_635c_lock = cw.pc();
        {
            let lock_patch = emit_inline_lock_head(&mut cw, lock_items, None, None, None, None)?;
            cw.emit_rel32_at(&[0x44, 0x8B, 0x35], items_635c)?; // mov r14d, [title+0x0840_635c]
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_39C2 - R_H8_START))?;
            emit_inline_lock_cold_tail(&mut cw, lock_items, lock_patch)?;
        }
        cw.align(16);
        let stub_r8_635c_unlock = cw.pc();
        {
            cw.emit(&[0xC6, 0x44, 0x06, 0x08, 0x00]); // mov byte ptr [rsi+rax+8], 0
            let d_ul = cw.rel32_to(lock_items, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_ul.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit_jmp_rel32(region_clones[8] + (0x0029_3AC6 - R_H8_START))?;
        }

        // R0 inline SwissTable B probe seqlock (`0x0326_4114` begin, `0x0326_4222` verify; eax dead at both!).
        cw.align(16);
        let stub_r0_4114_begin = cw.pc();
        {
            let spin_seq = cw.pc();
            cw.emit_rel32_at(&[0x8B, 0x05], seq_swiss_b)?;
            cw.emit(&[0xA8, 0x01]);
            let jz_even = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit(&[0xF3, 0x90]);
            let back = spin_seq as isize - (cw.pc() as isize + 2);
            cw.emit(&[0xEB, back as i8 as u8]);
            let even_off = cw.buf.len();
            cw.buf[jz_even + 1] = (even_off - (jz_even + 2)) as u8;
            cw.emit_rel32_at(&[0x89, 0x05], seq_b_tmp)?;
            cw.emit_rel32_at(&[0x8B, 0x05], swiss_cur_idx)?;
            cw.emit_jmp_rel32(region_clones[0] + (0x0326_411A - R_MAIN_START))?;
        }
        cw.align(16);
        let stub_r0_4222_verify = cw.pc();
        {
            cw.emit_rel32_at(&[0x8B, 0x05], seq_swiss_b)?;
            cw.emit_rel32_at(&[0x3B, 0x05], seq_b_tmp)?;
            let je_ok = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit_jmp_rel32(stub_r0_4114_begin)?;
            let ok_off = cw.buf.len();
            cw.buf[je_ok + 1] = (ok_off - (je_ok + 2)) as u8;
            cw.emit(&[0x48, 0x8B, 0xBC, 0x24, 0x38, 0x01, 0x00, 0x00]); // mov rdi, [rsp+0x138]
            cw.emit_jmp_rel32(region_clones[0] + (0x0326_422A - R_MAIN_START))?;
        }

        // ---- 2) R10 (`0x0552_D4C0`, SwissTable A): seqlock cur-probe + double-checked LOCK_SWISS_A ----
        cw.align(16);
        let stub_552d_probe_begin = cw.pc();
        {
            let d_chk = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_held = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            let spin_seq = cw.pc();
            cw.emit_rel32_at(&[0x8B, 0x05], seq_swiss_a)?;
            cw.emit(&[0xA8, 0x01]);
            let jz_even = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit(&[0xF3, 0x90]);
            let back = spin_seq as isize - (cw.pc() as isize + 2);
            cw.emit(&[0xEB, back as i8 as u8]);
            let even_off = cw.buf.len();
            cw.buf[jz_even + 1] = (even_off - (jz_even + 2)) as u8;
            cw.emit_rel32_at(&[0x89, 0x05], seq_a_tmp)?;
            let held_off = cw.buf.len();
            cw.buf[jne_held + 1] = (held_off - (jne_held + 2)) as u8;
            cw.emit(&[0x4C, 0x89, 0xC1, 0x48, 0xC1, 0xE1, 0x04]); // mov rcx, r8; shl rcx, 4
            cw.emit_jmp_rel32(region_clones[10] + (0x0552_D528 - R_H10_START))?;
        }

        cw.align(16);
        let stub_552d_hit_verify = cw.pc();
        {
            // Replaces 6B at `0x0552_D5E1..0x0552_D5E7` (`je 0x0552_D63E; add rax, 8`),
            // leaving the `0x0552_D5E7` shared epilogue branch target 100% untouched!
            cw.emit_rel32_at(&[0x0F, 0x84], region_clones[10] + (0x0552_D63E - R_H10_START))?;
            let d_chk = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_ok = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            cw.emit_rel32_at(&[0x8B, 0x0D], seq_swiss_a)?; // mov ecx, [seq_swiss_a] (rax live, ecx dead!)
            cw.emit_rel32_at(&[0x3B, 0x0D], seq_a_tmp)?;
            let je_ok = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit(&[0x48, 0x8B, 0x54, 0x24, 0x78]); // mov rdx, [rsp+0x78]
            cw.emit_jmp_rel32(stub_552d_probe_begin)?;
            let ok_off = cw.buf.len();
            cw.buf[jne_ok + 1] = (ok_off - (jne_ok + 2)) as u8;
            cw.buf[je_ok + 1] = (ok_off - (je_ok + 2)) as u8;
            cw.emit(&[0x48, 0x83, 0xC0, 0x08]); // add rax, 8
            cw.emit_jmp_rel32(region_clones[10] + (0x0552_D5E7 - R_H10_START))?;
        }

        cw.align(16);
        let stub_552d_miss = cw.pc();
        {
            let d_chk = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_already = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            let lock_patch = emit_inline_lock_head(
                &mut cw,
                lock_swiss_a,
                Some(seq_swiss_a),
                Some(holds_swiss_a),
                prof_call_addr(Some(22)),
                prof_spin_addr(Some(22)),
            )?;
            cw.emit(&[0x48, 0x8B, 0x54, 0x24, 0x78]); // mov rdx, [rsp+0x78]
            cw.emit_jmp_rel32(region_clones[10] + (0x0552_D521 - R_H10_START))?;
            let already_off = cw.buf.len();
            cw.buf[jne_already + 1] = (already_off - (jne_already + 2)) as u8;
            cw.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
            cw.emit_jmp_rel32(region_clones[10] + (0x0552_D643 - R_H10_START))?;
            emit_inline_lock_cold_tail(&mut cw, lock_swiss_a, lock_patch)?;
        }

        cw.align(16);
        let stub_552d_ret = cw.pc();
        {
            cw.emit(&[0x41, 0x5F, 0xC5, 0xF8, 0x77]); // pop r15; vzeroupper
            let d_chk = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let je_ret = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            let d_clr = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_clr.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit_rel32_at(&[0xFF, 0x05], seq_swiss_a)?; // inc [seq_swiss_a] (now even!)
            let d_ul = cw.rel32_to(lock_swiss_a, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_ul.to_le_bytes());
            cw.emit(&[0x00]);
            let ret_off = cw.buf.len();
            cw.buf[je_ret + 1] = (ret_off - (je_ret + 2)) as u8;
            cw.emit(&[0xC3]);
        }

        // ---- 3) R12 (`0x0326_9CD0`, SwissTable A): seqlock cur-probe + UNLOCKED material build
        //         + double-checked LOCK_SWISS_A at `0x0326_A567`! ----
        cw.align(16);
        let stub_9cd0_probe_begin = cw.pc();
        {
            let d_chk = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_held = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            let spin_seq = cw.pc();
            cw.emit_rel32_at(&[0x8B, 0x15], seq_swiss_a)?; // mov edx, [seq_swiss_a] (edx dead!)
            cw.emit(&[0xF6, 0xC2, 0x01]); // test dl, 1
            let jz_even = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit(&[0xF3, 0x90]);
            let back = spin_seq as isize - (cw.pc() as isize + 2);
            cw.emit(&[0xEB, back as i8 as u8]);
            let even_off = cw.buf.len();
            cw.buf[jz_even + 1] = (even_off - (jz_even + 2)) as u8;
            cw.emit_rel32_at(&[0x89, 0x15], seq_a_tmp)?;
            let held_off = cw.buf.len();
            cw.buf[jne_held + 1] = (held_off - (jne_held + 2)) as u8;
            cw.emit_rel32_at(&[0x8B, 0x15], swiss_cur_idx)?; // mov edx, [title+0x0840_D8A8]
            cw.emit_jmp_rel32(region_clones[12] + (0x0326_9FB9 - R_H12_START))?;
        }

        cw.align(16);
        let stub_9cd0_hit_verify = cw.pc();
        {
            cw.emit(&[0x4C, 0x8D, 0x44, 0x10, 0x18]); // lea r8, [rax+rdx+0x18]
            let d_chk = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let jne_ok = cw.buf.len();
            cw.emit(&[0x75, 0x00]);
            cw.emit_rel32_at(&[0x8B, 0x05], seq_swiss_a)?; // mov eax, [seq_swiss_a] (eax/edx dead!)
            cw.emit_rel32_at(&[0x3B, 0x05], seq_a_tmp)?;
            let je_ok = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit_jmp_rel32(stub_9cd0_probe_begin)?;
            let ok_off = cw.buf.len();
            cw.buf[jne_ok + 1] = (ok_off - (jne_ok + 2)) as u8;
            cw.buf[je_ok + 1] = (ok_off - (je_ok + 2)) as u8;
            cw.emit_jmp_rel32(region_clones[12] + (0x0326_A0C7 - R_H12_START))?;
        }

        cw.align(16);
        let stub_9cd0_a567 = cw.pc();
        {
            // Pop return address (`0x0326_A56C`) so rsp matches R12 frame (0 mod 16!).
            cw.emit_rel32_at(&[0x8F, 0x05], ret_9cd0_a567)?;
            let lock_patch = emit_inline_lock_head(
                &mut cw,
                lock_swiss_a,
                Some(seq_swiss_a),
                Some(holds_swiss_a),
                prof_call_addr(Some(23)),
                prof_spin_addr(Some(23)),
            )?;
            // Double-check SwissTable A `cur` for `r14` (preserving ecx/edx = args to title+0x00751c0!).
            cw.emit(&[0x51, 0x52]); // push rcx; push rdx (rsp still 0 mod 16!)
            cw.emit(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 0x20
            cw.emit(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
            cw.emit(&[0xC5, 0xF8, 0x77]); // vzeroupper
            cw.emit_call_rel32(relay_swiss_a_find_cur)?;
            cw.emit(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 0x20
            cw.emit(&[0x5A, 0x59]); // pop rdx; pop rcx
            cw.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
            let jz_miss = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            // Another worker already inserted `r14` while we extracted materials!
            // Restore exact `0x0326_A0C7` register state and jump straight to `title+0x4E93BD0` + return!
            cw.emit(&[0x49, 0x89, 0xC0]); // mov r8, rax
            cw.emit(&[0x4C, 0x8D, 0x8C, 0x24, 0xD0, 0x00, 0x00, 0x00]); // lea r9, [rsp+0xd0]
            cw.emit(&[0x48, 0x8B, 0xB4, 0x24, 0xC0, 0x02, 0x00, 0x00]); // mov rsi, [rsp+0x2c0]
            cw.emit(&[0x40, 0x8A, 0xBC, 0x24, 0xC8, 0x02, 0x00, 0x00]); // mov dil, [rsp+0x2c8]
            cw.emit(&[0x8B, 0xAC, 0x24, 0xA4, 0x00, 0x00, 0x00]); // mov ebp, [rsp+0xa4]
            cw.emit(&[0x31, 0xC9]); // xor ecx, ecx
            cw.emit_jmp_rel32(region_clones[12] + (0x0326_A0C7 - R_H12_START))?;
            let miss_off = cw.buf.len();
            cw.buf[jz_miss + 1] = (miss_off - (jz_miss + 2)) as u8;
            // Still missing -> call `title+0x00751C0` under leaf `LOCK_ITEMS`, keep `LOCK_SWISS_A` held until ret!
            cw.emit_call_rel32(wrap_items_00751c0)?;
            cw.emit_rel32_at(&[0xFF, 0x25], ret_9cd0_a567)?;
            emit_inline_lock_cold_tail(&mut cw, lock_swiss_a, lock_patch)?;
        }

        cw.align(16);
        let stub_9cd0_ret = cw.pc();
        {
            cw.emit(&[0x41, 0x5F, 0xC5, 0xF8, 0x77]); // pop r15; vzeroupper
            let d_chk = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0x80, 0x3D]);
            cw.emit(&d_chk.to_le_bytes());
            cw.emit(&[0x00]);
            let je_ret = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            let d_clr = cw.rel32_to(holds_swiss_a, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_clr.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit_rel32_at(&[0xFF, 0x05], seq_swiss_a)?; // inc [seq_swiss_a] (now even!)
            let d_ul = cw.rel32_to(lock_swiss_a, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d_ul.to_le_bytes());
            cw.emit(&[0x00]);
            let ret_off = cw.buf.len();
            cw.buf[je_ret + 1] = (ret_off - (je_ret + 2)) as u8;
            cw.emit(&[0xC3]);
        }

        // Per-worker `647a` unlock trampolines.
        cw.align(16);
        let stub_647a_unlock_404e = cw.pc();
        {
            let d = cw.rel32_to(lock_647a, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit_jmp_rel32(region_clones[0] + (0x0326_404E - R_MAIN_START))?;
        }

        cw.align(16);
        let stub_647a_unlock_477b = cw.pc();
        {
            let d = cw.rel32_to(lock_647a, 7)?;
            cw.emit(&[0xC6, 0x05]);
            cw.emit(&d.to_le_bytes());
            cw.emit(&[0x00]);
            cw.emit(&[0x45, 0x31, 0xD2]);
            cw.emit_jmp_rel32(region_clones[0] + (0x0326_477B - R_MAIN_START))?;
        }

        // Shared per-worker `d918` refill stub + fast check (chunk boundaries only).
        let d918_next_addr = shared_data_addr(OFF_D918_NEXT);
        let d918_gcap_addr = shared_data_addr(OFF_D918_GLOBAL_CAP);
        let w_d918_addr = worker_data_addr(w, OFF_D918);
        let w_d918_cap_addr = worker_data_addr(w, OFF_D918_CAP);
        let stub_d918_refill = emit_d918_refill_fn(
            &mut cw,
            d918_next_addr,
            d918_gcap_addr,
            w_d918_addr,
            w_d918_cap_addr,
        )?;
        let emit_d918_refill = |cw: &mut CodeWriter| -> anyhow::Result<()> {
            cw.emit_rel32_at(&[0x0F, 0xB7, 0x05], w_d918_addr)?; // movzx eax, word ptr [w_d918]
            cw.emit(&[0x05]);
            cw.emit(&D918_REFILL_HEADROOM.to_le_bytes()); // add eax, 384
            cw.emit_rel32_at(&[0x3B, 0x05], w_d918_cap_addr)?; // cmp eax, [w_d918_cap]
            cw.emit(&[0x76, 0x05]); // jbe +5 (skip 5-byte call when headroom >= 384)
            cw.emit_call_rel32(stub_d918_refill)?;
            Ok(())
        };

        // Per-worker software prefetch stub at `title+0x32626FF`.
        cw.align(16);
        let stub_prefetch = cw.pc();
        {
            cw.emit(&[0x4A, 0x8B, 0x0C, 0xF7]);
            cw.emit(&[0x48, 0x89, 0x8C, 0x24, 0xA0, 0x00, 0x00, 0x00]);
            cw.emit(&[0x41, 0x8D, 0x45, 0x04]);
            cw.emit(&[0x3B, 0x44, 0x24, 0x6C]);
            let jae_done_1 = cw.buf.len();
            cw.emit(&[0x73, 0x00]);
            cw.emit(&[0x41, 0x39, 0xED]);
            let jae_do_pf = cw.buf.len();
            cw.emit(&[0x73, 0x00]);
            cw.emit(&[0x39, 0xE8]);
            let jae_done_2 = cw.buf.len();
            cw.emit(&[0x73, 0x00]);

            let do_pf_off = cw.buf.len();
            cw.buf[jae_do_pf + 1] = (do_pf_off - (jae_do_pf + 2)) as u8;
            cw.emit(&[0x42, 0x0F, 0x18, 0x4C, 0xF7, 0x60]);
            cw.emit(&[0x4A, 0x8B, 0x44, 0xF7, 0x30]);
            cw.emit(&[0x48, 0x85, 0xC0]);
            let jz_done = cw.buf.len();
            cw.emit(&[0x74, 0x00]);
            cw.emit(&[0x0F, 0x18, 0x48, 0x08]);
            cw.emit(&[0x0F, 0x18, 0x88, 0xC0, 0x00, 0x00, 0x00]);
            cw.emit(&[0x0F, 0x18, 0x88, 0x20, 0x01, 0x00, 0x00]);

            let done_off = cw.buf.len();
            cw.buf[jae_done_1 + 1] = (done_off - (jae_done_1 + 2)) as u8;
            cw.buf[jae_done_2 + 1] = (done_off - (jae_done_2 + 2)) as u8;
            cw.buf[jz_done + 1] = (done_off - (jz_done + 2)) as u8;
            cw.emit_jmp_rel32(region_clones[0] + (0x0326_270B - R_MAIN_START))?;
        }

        // Dynamic `AtomicU32` chunk-stealing stubs at `title+0x3262640` (first chunk, preserves `rax`)
        // and `title+0x3262907` (next chunk when current chunk finishes; jumps directly to `title+0x32626DD`).
        let (stub_slice_bounds, stub_chunk_next) = {
            let chunk_size = configured_chunk_size();
            assert!(
                (MIN_CHUNK_SIZE..=MAX_CHUNK_SIZE).contains(&chunk_size),
                "chunk_size {chunk_size} out of safe imm8/d918 range"
            );
            let chunk_next_addr = shared_data_addr(OFF_CHUNK_NEXT);
            let chunk_total_addr = shared_data_addr(OFF_CHUNK_TOTAL);
            let ep_target = if w == 0 {
                region_clones[0] + (0x0326_5E57 - R_MAIN_START)
            } else {
                region_clones[0] + (0x0326_5FEA - R_MAIN_START)
            };

            cw.align(16);
            let p_first = cw.pc();
            {
                cw.emit(&[0x50]); // push rax (live across title+0x3262640 -> title+0x3262645!)
                cw.emit(&[0xB8]);
                cw.emit(&chunk_size.to_le_bytes()); // mov eax, chunk_size
                cw.emit_rel32_at(&[0xF0, 0x0F, 0xC1, 0x05], chunk_next_addr)?; // lock xadd [chunk_next], eax
                cw.emit_rel32_at(&[0x3B, 0x05], chunk_total_addr)?; // cmp eax, [chunk_total]
                let jae_done = cw.buf.len();
                cw.emit(&[0x73, 0x00]);
                cw.emit(&[0x41, 0x89, 0xC5]); // mov r13d, eax
                cw.emit(&[0x83, 0xC0, chunk_size as u8]); // add eax, chunk_size (<= 96 <= 127)
                cw.emit_rel32_at(&[0x3B, 0x05], chunk_total_addr)?; // cmp eax, [chunk_total]
                cw.emit(&[0x76, 0x06]); // jbe +6 (skip 6B mov)
                cw.emit_rel32_at(&[0x8B, 0x05], chunk_total_addr)?; // mov eax, [chunk_total]
                cw.emit(&[0x41, 0x89, 0xC7]); // mov r15d, eax
                emit_d918_refill(&mut cw)?;
                cw.emit(&[0x58]); // pop rax
                cw.emit(&[0x44, 0x89, 0x7C, 0x24, 0x6C]); // mov [rsp+0x6c], r15d
                cw.emit_jmp_rel32(region_clones[0] + (0x0326_2645 - R_MAIN_START))?;
                let done_off = cw.buf.len();
                cw.buf[jae_done + 1] = (done_off - (jae_done + 2)) as u8;
                cw.emit(&[0x58]); // pop rax
                cw.emit_jmp_rel32(ep_target)?;
            }

            cw.align(16);
            let p_next = cw.pc();
            {
                cw.emit(&[0xB8]);
                cw.emit(&chunk_size.to_le_bytes()); // mov eax, chunk_size
                cw.emit_rel32_at(&[0xF0, 0x0F, 0xC1, 0x05], chunk_next_addr)?; // lock xadd [chunk_next], eax
                cw.emit_rel32_at(&[0x3B, 0x05], chunk_total_addr)?; // cmp eax, [chunk_total]
                let jae_done = cw.buf.len();
                cw.emit(&[0x73, 0x00]);
                cw.emit(&[0x41, 0x89, 0xC5]); // mov r13d, eax
                cw.emit(&[0x83, 0xC0, chunk_size as u8]); // add eax, chunk_size (<= 96 <= 127)
                cw.emit_rel32_at(&[0x3B, 0x05], chunk_total_addr)?; // cmp eax, [chunk_total]
                cw.emit(&[0x76, 0x06]); // jbe +6
                cw.emit_rel32_at(&[0x8B, 0x05], chunk_total_addr)?; // mov eax, [chunk_total]
                cw.emit(&[0x41, 0x89, 0xC7]); // mov r15d, eax
                emit_d918_refill(&mut cw)?;
                cw.emit(&[0x44, 0x89, 0x7C, 0x24, 0x6C]); // mov [rsp+0x6c], r15d
                cw.emit_jmp_rel32(region_clones[0] + (0x0326_26DD - R_MAIN_START))?;
                let done_off = cw.buf.len();
                cw.buf[jae_done + 1] = (done_off - (jae_done + 2)) as u8;
                cw.emit_jmp_rel32(ep_target)?;
            }

            (p_first, p_next)
        };

        let (stub_w0_pub, stub_w0_join) = if w == 0 {
            cw.align(16);
            let p_pub = cw.pc();
            cw.emit(&[0x89, 0xAC, 0x24, 0x58, 0x02, 0x00, 0x00]);
            cw.emit(&[0x8B, 0x84, 0x24, 0x54, 0x02, 0x00, 0x00]);
            cw.emit_rel32_at(&[0x89, 0x05], shared_data_addr(OFF_PROLOGUE_254))?;
            cw.emit_rel32_at(&[0x89, 0x2D], shared_data_addr(OFF_PROLOGUE_258))?;
            cw.emit_rel32_at(&[0x8B, 0x05], shared_data_addr(OFF_TARGET_EPOCH))?;
            cw.emit_rel32_at(&[0x89, 0x05], shared_data_addr(OFF_PROLOGUE_EPOCH))?;
            cw.emit_jmp_rel32(region_clones[0] + (0x0326_25EB - R_MAIN_START))?;

            cw.align(16);
            let p_join = cw.pc();
            cw.emit(&[0xC5, 0xF8, 0x77]);
            cw.emit(&[0x48, 0x83, 0xEC, 0x20]);
            cw.emit_call_rel32(relay_w0_join)?;
            cw.emit(&[0x48, 0x83, 0xC4, 0x20]);
            cw.emit(&[0x48, 0x89, 0xF1]);
            cw.emit(&[0xC5, 0xF8, 0x77]);
            cw.emit_jmp_rel32(region_clones[0] + (0x0326_5E5D - R_MAIN_START))?;
            (Some(p_pub), Some(p_join))
        } else {
            (None, None)
        };

        let stub_slice_skip = if w >= 1 {
            cw.align(16);
            let p = cw.pc();
            cw.emit_rel32_at(&[0x8B, 0x05], shared_data_addr(OFF_TARGET_EPOCH))?;
            let spin = cw.pc();
            cw.emit_rel32_at(&[0x3B, 0x05], shared_data_addr(OFF_PROLOGUE_EPOCH))?;
            cw.emit(&[0x74, 0x04]);
            cw.emit(&[0xF3, 0x90]);
            let back = spin as isize - (cw.pc() as isize + 2);
            cw.emit(&[0xEB, back as i8 as u8]);
            cw.emit_rel32_at(&[0x8B, 0x05], shared_data_addr(OFF_PROLOGUE_254))?;
            cw.emit(&[0x89, 0x84, 0x24, 0x54, 0x02, 0x00, 0x00]);
            cw.emit_rel32_at(&[0x8B, 0x05], shared_data_addr(OFF_PROLOGUE_258))?;
            cw.emit(&[0x89, 0x84, 0x24, 0x58, 0x02, 0x00, 0x00]);
            cw.emit_jmp_rel32(region_clones[0] + (0x0326_25EB - R_MAIN_START))?;
            Some(p)
        } else {
            None
        };

        // Clone, relocate, and patch all 20 regions for worker `w`.
        for (ri, &(rs, re)) in REGIONS.iter().enumerate() {
            let src = unsafe { std::slice::from_raw_parts((base + rs) as *const u8, re - rs) };
            let redirects: &[(usize, usize)] = match ri {
                3 => &call_redirects_r3,
                8 | 10 | 12 | 14 | 15 | 16 | 18 | 19 => &call_redirects_swiss,
                _ => &call_redirects_normal,
            };
            let mut cloned = clone_and_relocate_region(
                src,
                base + rs,
                region_clones[ri],
                base,
                w,
                &region_clones,
                redirects,
            )?;
            let cb = region_clones[ri];

            match ri {
                0 => {
                    // `0x0326_1FD0..0x0326_6D09`: main loop + 3 small unlocked helpers
                    // 1× `d894` spinlock
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_5A68 - rs, 6, 0xE8, stub_d894_lock_and_load, &[0x8B, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_5AB5 - rs, 5, 0xE8, stub_d894_store_and_unlock, &[0x41, 0x89, 0x6C, 0x00, 0x08])?;

                    // 1× `647a` spinlock (all 3 exits; preserves `0x0326_404E: mov al, 4`)
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_3EB9 - rs, 7, 0xE8, stub_647a_lock_and_load, &[0x0F, 0xB7, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_3F97 - rs, 5, 0xE9, stub_647a_unlock_404e, &[0xE9])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_3FA9 - rs, 8, 0xE9, stub_647a_unlock_477b, &[0x45, 0x31, 0xD2, 0xE9])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_4043 - rs, 11, 0xE8, stub_647a_write_and_unlock, &[0x66, 0x89, 0x15])?;

                    // Seqlock on inline SwissTable B read (`0x0326_4114..0x0326_4222`)
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_4114 - rs, 6, 0xE9, stub_r0_4114_begin, &[0x8B, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_4222 - rs, 8, 0xE9, stub_r0_4222_verify, &[0x48, 0x8B, 0xBC, 0x24, 0x38, 0x01, 0x00, 0x00])?;

                    // 4-ahead software prefetch at `0x0326_26FF`
                    patch_rel32_in_clone(
                        &mut cloned,
                        cb,
                        0x0326_26FF - rs,
                        12,
                        0xE9,
                        stub_prefetch,
                        &[0x4A, 0x8B, 0x0C, 0xF7, 0x48, 0x89, 0x8C, 0x24, 0xA0, 0x00, 0x00, 0x00],
                    )?;

                    // Dynamic chunk-stealing hooks
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_2640 - rs, 5, 0xE9, stub_slice_bounds, &[0x44, 0x89, 0x7C, 0x24, 0x6C])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_2907 - rs, 5, 0xE9, stub_chunk_next, &[0xE9, 0x4B, 0x35, 0x00, 0x00])?;
                    if let Some(pub_s) = stub_w0_pub {
                        patch_rel32_in_clone(&mut cloned, cb, 0x0326_25E4 - rs, 7, 0xE9, pub_s, &[0x89, 0xAC, 0x24, 0x58, 0x02, 0x00, 0x00])?;
                    }
                    if let Some(join_s) = stub_w0_join {
                        patch_rel32_in_clone(&mut cloned, cb, 0x0326_5E57 - rs, 6, 0xE9, join_s, &[0x48, 0x89, 0xF1, 0xC5, 0xF8, 0x77])?;
                    }
                    if let Some(skip_s) = stub_slice_skip {
                        patch_rel32_in_clone(&mut cloned, cb, 0x0326_22E1 - rs, 6, 0xE9, skip_s, &[0x41, 0xBE, 0xFF, 0xFF, 0xFF, 0xFF])?;
                        patch_rel32_in_clone(
                            &mut cloned,
                            cb,
                            0x0326_5E57 - rs,
                            6,
                            0xE9,
                            cb + (0x0326_5FEA - rs),
                            &[0x48, 0x89, 0xF1, 0xC5, 0xF8, 0x77],
                        )?;
                    }
                }
                1 => {
                    patch_rel32_in_clone(&mut cloned, cb, 0x006A_B332 - rs, 6, 0xE8, stub_xadd_dc54_r13d, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x006A_B34E - rs, 6, &[0x89, 0x05])?;
                }
                2 => {
                    patch_rel32_in_clone(&mut cloned, cb, 0x04ED_FE9D - rs, 6, 0xE8, stub_xadd_dcd4, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x04ED_FEBE - rs, 6, &[0x89, 0x05])?;
                }
                3 => {
                    for rva in [0x0503_C22C, 0x0503_C82B] {
                        patch_rel32_in_clone(&mut cloned, cb, rva - rs, 7, 0xE8, stub_lock_add_db10, &[0x48, 0x01, 0x05])?;
                    }
                }
                4 => {
                    patch_rel32_in_clone(&mut cloned, cb, 0x0516_0162 - rs, 6, 0xE8, stub_xadd_dcd4, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0516_0183 - rs, 6, &[0x89, 0x05])?;
                }
                5 | 6 | 7 | 13 | 17 => {}
                8 => {
                    // `0x0029_1A00..0x0029_3AE5`: seqlock cur-probe + LOCK_SWISS_B + leaf LOCK_ITEMS!
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_1C5E - rs, 6, 0xE9, stub_0291_probe_begin, &[0x8B, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_1EB2 - rs, 6, 0xE9, stub_0291_null_verify, &[0x0F, 0x84])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_1F14 - rs, 9, 0xE9, stub_0291_hit_verify, &[0x49, 0x83, 0xC4, 0x08, 0xE9])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_1DCB - rs, 5, 0xE9, stub_0291_miss, &[0xB9, 0x01, 0x00, 0x00, 0x00])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_1ED0 - rs, 9, 0xE9, stub_0291_ed0, &[0x41, 0x81, 0x4C, 0x24, 0x08, 0x00, 0x00, 0xFF, 0xFF])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_2665 - rs, 7, 0xE9, stub_0291_unlock_2665, &[0x80, 0xBD, 0x20, 0x01, 0x00, 0x00, 0x00])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_3153 - rs, 5, 0xE9, stub_0291_ret, &[0x5D, 0xC5, 0xF8, 0x77, 0xC3])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_3707 - rs, 7, 0xE8, stub_lock_add_db10_rdi, &[0x48, 0x01, 0x3D])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_39C2 - rs, 7, 0xE8, stub_lock_add_db10, &[0x48, 0x01, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_371D - rs, 5, 0xE9, stub_r8_634c_lock, &[0x49, 0x8B, 0x5C, 0x24, 0x08])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_37DD - rs, 5, 0xE9, stub_r8_634c_unlock, &[0xC6, 0x44, 0x06, 0x08, 0x00])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_39BB - rs, 7, 0xE9, stub_r8_635c_lock, &[0x44, 0x8B, 0x35])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_3AC1 - rs, 5, 0xE9, stub_r8_635c_unlock, &[0xC6, 0x44, 0x06, 0x08, 0x00])?;
                }
                9 => {
                    patch_rel32_in_clone(&mut cloned, cb, 0x0536_E4D6 - rs, 6, 0xE8, stub_xadd_dcd4, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0536_E4F7 - rs, 6, &[0x89, 0x15])?;
                }
                10 => {
                    // `0x0552_D4C0..0x0552_E370`: seqlock cur-probe + double-checked LOCK_SWISS_A + dc54/db10!
                    patch_rel32_in_clone(&mut cloned, cb, 0x0552_D521 - rs, 7, 0xE9, stub_552d_probe_begin, &[0x4C, 0x89, 0xC1, 0x48, 0xC1, 0xE1, 0x04])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0552_D5E1 - rs, 6, 0xE9, stub_552d_hit_verify, &[0x74, 0x5B, 0x48, 0x83, 0xC0, 0x08])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0552_D63E - rs, 5, 0xE9, stub_552d_miss, &[0xB8, 0x01, 0x00, 0x00, 0x00])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0552_D61C - rs, 6, 0xE9, stub_552d_ret, &[0x41, 0x5F, 0xC5, 0xF8, 0x77, 0xC3])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0552_E159 - rs, 6, 0xE8, stub_xadd_dc54_2, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0552_E18A - rs, 6, &[0x89, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0552_D78D - rs, 7, 0xE8, stub_lock_add_db10, &[0x48, 0x01, 0x05])?;
                }
                11 => {
                    patch_rel32_in_clone(&mut cloned, cb, 0x0557_6097 - rs, 6, 0xE8, stub_xadd_17244, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0557_60C3 - rs, 6, &[0x89, 0x0D])?;
                }
                12 => {
                    // `0x0326_9CD0..0x0326_AD0F`: seqlock cur-probe + UNLOCKED material build + double-checked LOCK_SWISS_A!
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_9FB3 - rs, 6, 0xE9, stub_9cd0_probe_begin, &[0x8B, 0x15])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_A0C2 - rs, 5, 0xE9, stub_9cd0_hit_verify, &[0x4C, 0x8D, 0x44, 0x10, 0x18])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_A567 - rs, 5, 0xE8, stub_9cd0_a567, &[0xE8])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_A827 - rs, 6, 0xE9, stub_9cd0_ret, &[0x41, 0x5F, 0xC5, 0xF8, 0x77, 0xC3])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_A959 - rs, 6, 0xE8, stub_xadd_dcd4, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0326_A97A - rs, 6, &[0x89, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_A725 - rs, 7, 0xE8, stub_lock_add_db10, &[0x48, 0x01, 0x05])?;
                }
                14 => {
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_BAB7 - rs, 6, 0xE8, stub_xadd_dc54_2, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0326_BAE8 - rs, 6, &[0x89, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_B6F3 - rs, 7, 0xE8, stub_lock_add_db10, &[0x48, 0x01, 0x05])?;
                }
                15 => {
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_C043 - rs, 7, 0xE8, stub_lock_add_db10, &[0x48, 0x01, 0x05])?;
                }
                16 => {
                    // `0x0326_6D10..0x0326_847C` (LOCK_SWISS_A): `dc54`
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_8201 - rs, 6, 0xE8, stub_xadd_dcd4, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0326_8248 - rs, 6, &[0x89, 0x05])?;
                }
                18 => {
                    // `0x0326_8D30..0x0326_94D3` (LOCK_SWISS_A): `dc54`
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_93EC - rs, 6, 0xE8, stub_xadd_dcd4, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0326_940D - rs, 6, &[0x89, 0x05])?;
                }
                19 => {
                    // `0x0326_94E0..0x0326_9CC5` (LOCK_SWISS_A): `dc54`
                    patch_rel32_in_clone(&mut cloned, cb, 0x0326_9C03 - rs, 6, 0xE8, stub_xadd_dc54_1, &[0x8B, 0x05])?;
                    patch_nops_in_clone(&mut cloned, 0x0326_9C2B - rs, 6, &[0x89, 0x05])?;
                }
                _ => unreachable!(),
            }

            let bo = region_buf_offsets[ri];
            cw.buf[bo..bo + cloned.len()].copy_from_slice(&cloned);
        }
    }

    if cw.buf.len() > CODE_SLAB_BYTES {
        anyhow::bail!("p78_parallel: CODE_SLAB overflow ({} > {CODE_SLAB_BYTES})", cw.buf.len());
    }

    unsafe {
        std::ptr::copy_nonoverlapping(cw.buf.as_ptr(), code_slab as *mut u8, cw.buf.len());
        if !code_from_stub_slab {
            let mut old = 0u32;
            if VirtualProtect(code_slab as *const c_void, CODE_SLAB_BYTES, PAGE_EXECUTE_READ, &mut old) == 0 {
                anyhow::bail!("p78_parallel: VirtualProtect(RX) failed");
            }
        }
        FlushInstructionCache(GetCurrentProcess(), code_slab as *const c_void, cw.buf.len());
    }

    tracing::info!(
        code_bytes = cw.buf.len(),
        data_bytes = DATA_SLAB_BYTES,
        max_workers = MAX_WORKERS,
        configured_workers = configured_workers(),
        chunk_size = configured_chunk_size(),
        regions = NUM_REGIONS,
        from_stub_slab = code_from_stub_slab,
        code_slab = format_args!("{code_slab:#x}"),
        data_slab = format_args!("{data_slab:#x}"),
        "p78_parallel: built {MAX_WORKERS} cloned RT visibility instances (title+0x3261FD0 + 19 helper regions)"
    );
    Ok(entries)
}

/// Copies the title's constructor-initialized `.bss` scratch template
/// `[title+0x0840_DCD0 .. title+0x0842_07B0)` (including all inline `atFixedArray`
/// capacity fields like `title+0x840DCD0`, `title+0x840F8E0`, `title+0x8417240`) into every
/// worker's private scratch slice once on the very first in-world dispatch.
#[inline]
unsafe fn ensure_scratch_seeded(base: usize) {
    if SCRATCH_SEEDED.load(Ordering::Acquire) {
        return;
    }
    let src = (base + BSS_SCRATCH_START) as *const u8;
    for w in 0..MAX_WORKERS {
        let dst = worker_data_addr(w, OFF_SCRATCH) as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, BSS_SCRATCH_LEN);
        }
    }
    SCRATCH_SEEDED.store(true, Ordering::Release);
}

fn spawn_workers(target_workers: usize) {
    static SPAWNED: OnceLock<()> = OnceLock::new();
    SPAWNED.get_or_init(|| {
        for w in 1..target_workers.min(MAX_WORKERS) {
            let name = format!("larp-p78-{w}");
            let _ = std::thread::Builder::new()
                .name(name)
                .stack_size(2 * 1024 * 1024)
                .spawn(move || worker_loop(w));
        }
    });
}

fn worker_loop(w: usize) {
    // Register with `recordside` (`larp-p78-*` -> `Class::Recorder`) so lockstep
    // slice workers share CCD0 / reserved P-cores with Worker 0 before raising priority.
    larp_hle::modules::placement::frame_thread();
    // Match `subrender_lpt` recording worker priority so `W0` (`ABOVE_NORMAL`) never
    // suffers OS priority inversion on spinlocks or slice joins during saturated city frames.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
    larp_loader::init_title_tls_current_thread();
    let entry: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(WORKER_ENTRIES[w].load(Ordering::Acquire)) };
    let mut last_word = 0u32;
    let mut last_was_active = false;

    loop {
        let mut cur = DISPATCH_EPOCH.load(Ordering::Acquire);
        if cur == last_word {
            let spin_iters = worker_wait_spin_budget(
                last_was_active && DISPATCH_EXPECT_FOLLOWUP.load(Ordering::Relaxed),
            );
            for _ in 0..spin_iters {
                std::hint::spin_loop();
                cur = DISPATCH_EPOCH.load(Ordering::Acquire);
                if cur != last_word {
                    break;
                }
            }
        }
        if cur == last_word {
            WORKERS_PARKED.fetch_add(1, Ordering::SeqCst);
            cur = DISPATCH_EPOCH.load(Ordering::SeqCst);
            while cur == last_word {
                unsafe {
                    let _ = larp_hle::wait_on_address(
                        (&raw const DISPATCH_EPOCH).cast::<c_void>(),
                        (&raw const last_word).cast::<c_void>(),
                        4,
                        50,
                    );
                }
                cur = DISPATCH_EPOCH.load(Ordering::Acquire);
            }
            WORKERS_PARKED.fetch_sub(1, Ordering::Release);
        }
        last_word = cur;
        let active = unpack_dispatch_active(cur);
        if w >= active {
            // Frame fell back below this worker's slot (e.g. `6 -> 4` on tight `d918` budget);
            // skip without touching `B0_SLICES_DONE` and park promptly.
            last_was_active = false;
            continue;
        }
        last_was_active = true;
        let expected = active.saturating_sub(1) as u32;

        unsafe {
            set_mxcsr(DISPATCH_MXCSR.load(Ordering::Relaxed));
            let tls = larp_loader::current_title_tls_block();
            if tls != 0 {
                ((tls + 0x1448) as *mut u64).write(DISPATCH_TLS_1448.load(Ordering::Relaxed));
            }
        }

        if B0_SLICED_ACTIVE.load(Ordering::Acquire) {
            #[cfg(feature = "tracy")]
            let _zone = larp_tracy::zone!("p78: worker_slice");
            let prof = crate::subrender_lpt::p78_profile_enabled();
            let wt0 = if prof { crate::subrender_order::rdtsc_now() } else { 0 };
            let bucket = DISPATCH_BUCKET_B0.load(Ordering::Acquire);
            entry(bucket);
            if prof {
                PROF_WORKER_TSC[w].fetch_add(
                    crate::subrender_order::rdtsc_now().wrapping_sub(wt0),
                    Ordering::Relaxed,
                );
            }
            // `SeqCst` pairs with `W0_JOIN_PARKED.store(true, SeqCst)` so `WakeByAddressSingle`
            // is skipped completely when `W0` is still working or spinning in userspace.
            if B0_SLICES_DONE.fetch_add(1, Ordering::SeqCst) + 1 >= expected
                && W0_JOIN_PARKED.load(Ordering::SeqCst)
            {
                unsafe {
                    WakeByAddressSingle((&raw const B0_SLICES_DONE).cast::<c_void>());
                }
            }
        }
    }
}

/// Pure auto-tier gate for `NS3-8.2 #6b` (`20-tequila f98d88b1`, `GPL-3.0-or-later`,
/// adapted from `Ememas07/tequila ff6eb5b0`): raises the Low-RT moving-object corner
/// cap (`0x10_0000 -> 0x30_0000`, +40 MiB VRAM) strictly on retail `1.0.2.1` when ray
/// tracing is expected active and dedicated VRAM is `>= 10 GiB` (no new env flags;
/// fails closed when VRAM is unknown).
#[inline]
fn should_raise_low_rt_corners(blake3_hex: &str, rt_active: bool, vram_bytes: Option<u64>) -> bool {
    blake3_hex.eq_ignore_ascii_case(RETAIL_1_0_2_1_BLAKE3)
        && rt_active
        && vram_bytes.is_some_and(|vram| vram >= rt_corners::MIN_VRAM_BYTES)
}

/// Bounds-checked retail byte verification for `low_rt_corners`.
///
/// # Safety
/// `base` points to at least `image_size` readable bytes of the mapped title image.
#[inline]
unsafe fn rva_bytes_match(base: usize, image_size: usize, rva: usize, expected: &[u8]) -> bool {
    let Some(end) = rva.checked_add(expected.len()) else {
        return false;
    };
    if end > image_size {
        return false;
    }
    let addr = resolve_rva(base, rva);
    // SAFETY: range `[rva, rva + expected.len())` verified within `image_size`.
    unsafe { std::slice::from_raw_parts(addr as *const u8, expected.len()) == expected }
}

/// Applies `NS3-8.2 #6b` at `LOW_IMM_RVA` inside `SETUP_FN_RVA`, leaving
/// `p78_parallel`'s `LOCK_ITEMS` wrapper around `TAKE_CORNERS_RVA` intact.
///
/// # Safety
/// `base` points to a mapped retail `1.0.2.1` image of `image_size` bytes before
/// title launch (`spawn_main`), with no title thread executing.
unsafe fn apply_low_rt_corners_inner(
    blake3_hex: &str,
    base: usize,
    image_size: usize,
    rt_active: bool,
    vram_bytes: Option<u64>,
) -> bool {
    if !should_raise_low_rt_corners(blake3_hex, rt_active, vram_bytes) || base == 0 {
        return false;
    }
    for &(off, expected) in rt_corners::VERIFY_SITES {
        // SAFETY: caller guarantees `base..base + image_size` is readable pre-launch.
        if !unsafe { rva_bytes_match(base, image_size, off, expected) } {
            tracing::warn!(
                rva = format_args!("{off:#x}"),
                "low_rt_corners: skipped (fail-closed retail byte mismatch)"
            );
            return false;
        }
    }
    let target = resolve_rva(base, rt_corners::LOW_IMM_RVA);
    // SAFETY: all 8 retail sites (including `LOW_IMM_ORIG` and `TAKE_CORNERS_ORIG`)
    // verified above; single-threaded pre-launch before `finalize_large_page_protections`.
    match unsafe {
        larp_loader::patch(target, &rt_corners::LOW_IMM_ORIG, &rt_corners::LOW_IMM_PATCH)
    } {
        Ok(()) => {
            let vram_gib = vram_bytes.unwrap_or(0) >> 30;
            tracing::info!(
                vram_gib,
                from = rt_corners::LOW_CORNERS,
                to = rt_corners::MEDIUM_CORNERS,
                "low_rt_corners: raised Low-RT corner cap 1M -> 3M (+40 MiB VRAM; TAKE_CORNERS reconciled with p78 LOCK_ITEMS)"
            );
            true
        }
        Err(why) => {
            tracing::warn!(%why, "low_rt_corners: patch failed; keeping retail 1M corner cap");
            false
        }
    }
}

/// Queries live RT & dedicated VRAM state and applies `NS3-8.2 #6b` when eligible.
fn install_low_rt_corners(blake3_hex: &str, base: usize) -> bool {
    if base == 0 || !blake3_hex.eq_ignore_ascii_case(RETAIL_1_0_2_1_BLAKE3) {
        return false;
    }
    let rt_active = larp_hle::settings::rt_expected_active();
    if !rt_active {
        return false;
    }
    let vram_bytes = larp_hle::modules::d3d12x::probe_max_vram_bytes();
    if !should_raise_low_rt_corners(blake3_hex, rt_active, vram_bytes) {
        return false;
    }
    let Some(image_size) = larp_loader::mapped_image_size(base) else {
        tracing::warn!("low_rt_corners: skipped (mapped_image_size unavailable)");
        return false;
    };
    // SAFETY: `p78_parallel::install` runs strictly single-threaded before `spawn_main`.
    unsafe { apply_low_rt_corners_inner(blake3_hex, base, image_size, rt_active, vram_bytes) }
}

/// Installs `build_b` (`title+0x3260DB0`) opt-in native recompilation
/// (`LARP_RECOMP_BUILD_B=1`) and/or sub-loop profiling (`LARP_P78_PROFILE=1` /
/// Tracy), `NS3-8.2 #6b` Low-RT corner lift (`>= 10 GiB` VRAM, RT active),
/// plus the `V3-2.1` parallel hook at `SymbolId::P78CallSite`
/// (`call title+0x3261FD0`).
pub fn install(blake3_hex: &str, base: usize) -> bool {
    if !blake3_hex.starts_with(BUILD_1021) {
        return false;
    }
    IMAGE_BASE.store(base, Ordering::Release);
    if let Some(vp) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.viewports) {
        let _ = UPSTREAM_VIEWPORTS.set(vp);
    }
    let upstream_on = upstream_soa_enabled();
    let bypass_on = upstream_bypass_enabled();
    let soa_verify = soa_verify_enabled();
    let delta_verify = p78_delta_verify_enabled();
    if any_p78_verify_active(soa_verify, delta_verify) {
        tracing::info!(
            soa_verify,
            delta_verify,
            "p78_parallel: retained-SoA parity verification enabled"
        );
    }
    unsafe {
        if snapshot_tap_needed(upstream_on, bypass_on, soa_verify) {
            larp_rt_soa_set_snapshot_tap(Some(p78_upstream_snapshot_tap));
        }
        // Only hook the default-ON `emit_tlas_instances_p78_retained_soa` delta tap when
        // `LARP_P78_UPSTREAM_BYPASS=1` so default Release pays a single zero check.
        if bypass_on {
            larp_rt_soa_set_delta_tap(Some(p78_upstream_delta_tap));
        }
    }
    install_build_b_recomp_and_prof(blake3_hex, base);
    let _ = install_low_rt_corners(blake3_hex, base);
    if !enabled() {
        return false;
    }
    match build_cloned_code(base) {
        Ok(entries) => {
            for (w, &e) in entries.iter().enumerate() {
                WORKER_ENTRIES[w].store(e, Ordering::Release);
            }
            const P78_3261FD0_OLD: [u8; 5] = [0xE8, 0x15, 0x25, 0xB7, 0x01];
            let db = TitleDb::retail_1_0_2_1();
            let Some(call_site_addr) = db.resolve(base, SymbolId::P78CallSite) else {
                tracing::warn!("p78_parallel: P78CallSite missing from TitleDb, falling back to stock");
                return false;
            };
            match unsafe {
                larp_loader::call_site(
                    call_site_addr,
                    &P78_3261FD0_OLD,
                    p78_hook_3261fd0_entry as *const () as usize,
                )
            } {
                Ok(()) => {
                    let workers = configured_workers();
                    let chunk_size = configured_chunk_size();
                    tracing::info!(
                        workers,
                        chunk_size,
                        default_high_core_workers = DEFAULT_HIGH_CORE_WORKERS,
                        max_workers = MAX_WORKERS,
                        fallback_workers = FALLBACK_WORKERS,
                        "p78_parallel: installed V3-2.1 {workers}-way dynamic chunk slicing (chunk={chunk_size}) + 4-ahead prefetch at 0x016E_FAB6"
                    );
                    true
                }
                Err(err) => {
                    tracing::warn!(%err, "p78_parallel: call_site hook failed, falling back to stock title+0x3261FD0");
                    false
                }
            }
        }
        Err(err) => {
            tracing::warn!(%err, "p78_parallel: code clone failed, falling back to stock title+0x3261FD0");
            false
        }
    }
}

#[inline]
unsafe fn setup_worker_partitions(
    base: usize,
    configured: usize,
    cap_d918: u32,
    cap_647e: u32,
    cap_644c: u32,
) -> Option<(usize, u32, [u16; MAX_WORKERS], [u16; MAX_WORKERS], [u32; MAX_WORKERS])> {
    let cur_d918 = unsafe { ((base + BSS_D918) as *const u16).read() };
    let cur_647e = unsafe { ((base + BSS_647E) as *const u16).read() };
    let cur_644c = unsafe { ((base + BSS_644C) as *const u32).read() };

    let d918_slice_cap = cap_d918.min(u32::from(u16::MAX));
    let avail_d918 = d918_slice_cap.saturating_sub(u32::from(cur_d918));
    let avail_647e = cap_647e.saturating_sub(u32::from(cur_647e));
    let avail_644c = cap_644c.saturating_sub(cur_644c);

    let active_workers = choose_active_workers_for_budget(
        configured,
        avail_d918,
        avail_647e,
        cap_644c,
        avail_644c,
    )?;

    // Pre-grant each active worker an initial contiguous `d918` slab sized for the
    // active pool (`768` for `W=7..=8`, `1024` for `W<=6`), leaving remaining slots
    // above `d918_next_init` in the shared tapered CAS-clamped refill pool.
    let init_d918_slab = d918_slab_for_workers(active_workers);
    let (d918_starts, d918_ends, d918_next_init) =
        compute_d918_initial_ranges(active_workers, cur_d918, d918_slice_cap, init_d918_slab);
    unsafe {
        (shared_data_addr(OFF_D918_NEXT) as *mut u32).write(d918_next_init);
        (shared_data_addr(OFF_D918_GLOBAL_CAP) as *mut u32).write(d918_slice_cap);
    }

    let (c647e_starts, c647e_ends, c644c_starts, c644c_ends) =
        compute_partition_ranges(active_workers, cur_647e, cap_647e, cur_644c, cap_644c);

    for w in 0..active_workers {
        unsafe {
            (worker_data_addr(w, OFF_D918) as *mut u16).write(d918_starts[w]);
            (worker_data_addr(w, OFF_D918_CAP) as *mut u32).write(d918_ends[w]);
            (worker_data_addr(w, OFF_647E) as *mut u16).write(c647e_starts[w]);
            (worker_data_addr(w, OFF_647E_CAP) as *mut u32).write(c647e_ends[w]);
            (worker_data_addr(w, OFF_644C) as *mut u32).write(c644c_starts[w]);
            (worker_data_addr(w, OFF_644C_CAP) as *mut u32).write(c644c_ends[w]);
        }
    }
    Some((active_workers, d918_slice_cap, d918_starts, c647e_starts, c644c_starts))
}

#[inline]
unsafe fn merge_worker_partitions(
    base: usize,
    active_workers: usize,
    d918_slice_cap: u32,
    d918_starts: &[u16; MAX_WORKERS],
    c647e_starts: &[u16; MAX_WORKERS],
    c644c_starts: &[u32; MAX_WORKERS],
) {
    let mut max_d918 = unsafe { ((base + BSS_D918) as *const u16).read() };
    let mut max_647e = unsafe { ((base + BSS_647E) as *const u16).read() };
    let mut max_644c = unsafe { ((base + BSS_644C) as *const u32).read() };

    let next_d918 = unsafe { (shared_data_addr(OFF_D918_NEXT) as *const u32).read() };
    for w in 0..active_workers {
        unsafe {
            let d = (worker_data_addr(w, OFF_D918) as *const u16).read();
            let d_clamped = u32::from(d).min(d918_slice_cap) as u16;
            if d > d918_starts[w] && d_clamped > max_d918 {
                max_d918 = d_clamped;
            }
            let e = (worker_data_addr(w, OFF_647E) as *const u16).read();
            if e > c647e_starts[w] && e > max_647e {
                max_647e = e;
            }
            let c = (worker_data_addr(w, OFF_644C) as *const u32).read();
            if c > c644c_starts[w] && c > max_644c {
                max_644c = c;
            }
        }
    }
    if next_d918 >= d918_slice_cap && !WARN_TIGHT_ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            next = next_d918,
            used = max_d918,
            cap = d918_slice_cap,
            "p78_parallel: dynamic d918 slab pool reached ceiling"
        );
    }
    unsafe {
        ((base + BSS_D918) as *mut u16).write(max_d918);
        ((base + BSS_647E) as *mut u16).write(max_647e);
        ((base + BSS_644C) as *mut u32).write(max_644c);
    }
}

/// Hook entry installed at `SymbolId::P78CallSite` replacing `call title+0x03261FD0`.
extern "system" fn p78_hook_3261fd0_entry(bucket: usize) -> u64 {
    #[cfg(feature = "tracy")]
    let _zone = larp_tracy::zone!("p78: 3261fd0");
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let arr_base = base + BSS_BUCKETS_ARRAY;
    let bidx = if bucket >= arr_base {
        ((bucket - arr_base) / BUCKET_STRIDE).min(3)
    } else {
        3
    };
    #[cfg(feature = "tracy")]
    let _bzone = match bidx {
        0 => larp_tracy::zone!("p78: b0"),
        1 => larp_tracy::zone!("p78: b1"),
        2 => larp_tracy::zone!("p78: b2"),
        _ => larp_tracy::zone!("p78: b3"),
    };

    let upstream_on = upstream_soa_enabled();
    let bypass_on = upstream_bypass_enabled();
    let verify_on = any_p78_verify_active(soa_verify_enabled(), p78_delta_verify_enabled());
    let prof = crate::subrender_lpt::p78_profile_enabled();
    let (want_frustum, want_cursors) = upstream_hook_needs(upstream_on, bypass_on, verify_on);

    let frustum_state = if want_frustum && bidx == 0 {
        let epoch = UPSTREAM_FRAME_EPOCH.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let st = read_upstream_frustum(base, epoch);
        if upstream_on && let Some(ref f) = st {
            unsafe { larp_rt_soa_set_frustum(f) };
        }
        st
    } else if bypass_on {
        let epoch = UPSTREAM_FRAME_EPOCH.load(Ordering::Relaxed);
        read_upstream_frustum(base, epoch)
    } else {
        None
    };

    let pre_cursors = if want_cursors {
        unsafe { read_staging_cursors(base) }
    } else {
        UpstreamBypassCursors::default()
    };
    let pre_side = if bypass_on {
        unsafe { read_side_cursors(base, bucket) }
    } else {
        UpstreamSideCursors::default()
    };

    let (n0, n1) = unsafe {
        (
            ((bucket + 0x9C) as *const u32).read(),
            ((bucket + 0xAC) as *const u32).read(),
        )
    };
    let total = n0.saturating_add(n1);
    if bidx == 1 {
        LAST_B1_WAS_SLICED.store(total >= MIN_SLICE_ITEMS, Ordering::Relaxed);
    }

    let bypass_key = if bypass_on {
        let snap = snapshot_upstream_meta();
        frustum_state
            .as_ref()
            .filter(|f| f.valid != 0)
            .map(|f| (
                UpstreamBypassKey {
                    bidx,
                    bucket_ptr: bucket,
                    n0,
                    n1,
                    pre: pre_cursors,
                    frustum_hash: frustum_fingerprint(f),
                    entity_hash: snap.snapshot_hash,
                    tlas_dest_key: snap.tlas_dest_key,
                },
                snap.snapshot_count,
                snap.last_mut_count,
            ))
    } else {
        None
    };

    let mut verify_expected: Option<UpstreamBypassEntry> = None;
    let mut miss_counted = false;
    if bypass_on && bypass_key.is_none() {
        record_bypass_miss(bidx, BypassMissReason::NoFrustum);
        miss_counted = true;
    } else if let Some((key, snap_count, last_mut_count)) = bypass_key {
        let eval = UPSTREAM_BYPASS_CACHE.with_borrow(|c| {
            c.evaluate_detailed(key, snap_count, last_mut_count, verify_on)
        });
        if eval.would_hit_ignoring_pre {
            P78_BYPASS_WOULD_HIT_IGN_PRE.fetch_add(1, Ordering::Relaxed);
        }
        if eval.would_hit_ignoring_muts {
            P78_BYPASS_WOULD_HIT_IGN_MUTS.fetch_add(1, Ordering::Relaxed);
        }
        match eval.decision {
            BypassDecision::Hit(entry) => {
                // SAFETY: `try_replay_staging_cursors` fails closed while
                // `PAYLOAD_REPLAY_VERIFIED` is `false` so `title+0x3261FD0` is never skipped
                // without restoring staging payloads, `bucket+0x38`, `b1`, and `dcb0`.
                if unsafe { try_replay_staging_cursors(base, pre_cursors, entry.deltas) } {
                    P78_BYPASS_HITS.fetch_add(1, Ordering::Relaxed);
                    P78_BYPASS_SAVED_US.fetch_add(entry.last_exec_us, Ordering::Relaxed);
                    maybe_log_upstream_bypass();
                    if prof {
                        crate::subrender_lpt::record_p78_3261fd0_profile(bidx, 0);
                    }
                    return entry.ret_val;
                }
                record_bypass_miss(bidx, BypassMissReason::PayloadUnverified);
                miss_counted = true;
                verify_expected = Some(entry);
            }
            BypassDecision::VerifyHit(entry) => {
                P78_BYPASS_VERIFY_HITS.fetch_add(1, Ordering::Relaxed);
                verify_expected = Some(entry);
            }
            BypassDecision::Miss => {
                let reason = eval.miss_reason.unwrap_or(BypassMissReason::KeyNew);
                if reason == BypassMissReason::Mutated {
                    record_last_mut_stat(last_mut_count);
                }
                record_bypass_miss(bidx, reason);
                miss_counted = true;
            }
        }
    }

    let bypass_t0 = if bypass_on { crate::subrender_order::rdtsc_now() } else { 0 };
    let t0 = if prof {
        if bypass_on { bypass_t0 } else { crate::subrender_order::rdtsc_now() }
    } else {
        0
    };

    if !can_parallelize_bucket(total, MIN_SLICE_ITEMS) {
        #[cfg(feature = "tracy")]
        let _sz = larp_tracy::zone!("p78: small_serial");
        PARALLEL_SMALL_SKIPPED.fetch_add(1, Ordering::Relaxed);
        let orig: extern "system" fn(usize) -> u64 =
            unsafe { std::mem::transmute(resolve_p78_rt_vis(base)) };
        let r = orig(bucket);
        if want_cursors {
            finish_upstream_bucket_exit(
                base,
                bucket,
                bidx,
                total,
                pre_cursors,
                pre_side,
                r,
                bypass_key.map(|(k, _, _)| k),
                verify_expected,
                miss_counted,
                bypass_t0,
                verify_on,
            );
        }
        if prof {
            let dt = crate::subrender_order::tsc_delta_us(
                crate::subrender_order::rdtsc_now().wrapping_sub(t0),
            );
            crate::subrender_lpt::record_p78_3261fd0_profile(bidx, dt);
        }
        return r;
    }

    {
        #[cfg(feature = "tracy")]
        let _pg = larp_tracy::zone!("p78: pre_grow");
        unsafe { ensure_scratch_seeded(base) };
        // Pre-grow double-buffered SwissTables A (`title+0x840D870`) and B (`title+0x840D850`) on Worker 0
        // BEFORE waking Workers 1..3 so `groups` pointers never reallocate during unlocked inline probes!
        unsafe {
            let rehash_a: extern "win64" fn(*mut u8, u32) = std::mem::transmute(base + FN_SWISS_A_REHASH);
            let rehash_b: extern "win64" fn(*mut u8, u32) = std::mem::transmute(base + FN_SWISS_B_REHASH);
            for &(arr_rva, rehash_fn) in &[(BSS_SWISS_A_ARRAY, rehash_a), (BSS_SWISS_B_ARRAY, rehash_b)] {
                for slot in 0..2usize {
                    let tbl = (base + arr_rva + slot * 16) as *mut u8;
                    let gc = (tbl as *const u32).read();
                    let len = (tbl.add(4) as *const u32).read();
                    let thresh = (((u64::from(gc.wrapping_mul(0x570))).wrapping_mul(0x51eb_851f)) >> 37) as u32;
                    if gc == 0 || len.saturating_add(512) >= thresh {
                        let want = len.saturating_add(1024).max(256);
                        rehash_fn(tbl, want);
                    }
                }
            }
            // Also pre-grow `title+0x840DCB0` (`cap` at `title+0x840DCA8`, `len` at `title+0x840DCAC`) so `title+0x0291A00`
            // never reallocates `title+0x840DCB0` while `title+0x4E93BD0` reads it under separate `LOCK_BUCKET`!
            let dcb0_cap = ((base + BSS_DCB0_CAP) as *const u32).read();
            let dcb0_len = ((base + BSS_DCB0_LEN) as *const u32).read();
            if dcb0_cap < dcb0_len.saturating_add(1024) {
                let grow_dcb0: extern "win64" fn(u32) = std::mem::transmute(base + FN_DCB0_GROW);
                grow_dcb0(dcb0_len.saturating_add(2048).max(2048));
            }
        }
    }
    let target_workers = configured_workers();
    spawn_workers(target_workers);

    let (cap_d918, cap_647e, cap_644c) = unsafe {
        let f_d918: extern "win64" fn() -> u32 = std::mem::transmute(base + FN_D918_CAP);
        let f_647e: extern "win64" fn() -> u32 = std::mem::transmute(base + FN_647E_CAP);
        (f_d918(), f_647e(), ((base + BSS_6448) as *const u32).read())
    };

    let Some((active_workers, d918_slice_cap, d918_starts, c647e_starts, c644c_starts)) =
        (unsafe { setup_worker_partitions(base, target_workers, cap_d918, cap_647e, cap_644c) })
    else {
        #[cfg(feature = "tracy")]
        let _tf = larp_tracy::zone!("p78: tight_fallback");
        PARALLEL_TIGHT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        let orig: extern "system" fn(usize) -> u64 =
            unsafe { std::mem::transmute(resolve_p78_rt_vis(base)) };
        let r = orig(bucket);
        if want_cursors {
            finish_upstream_bucket_exit(
                base,
                bucket,
                bidx,
                total,
                pre_cursors,
                pre_side,
                r,
                bypass_key.map(|(k, _, _)| k),
                verify_expected,
                miss_counted,
                bypass_t0,
                verify_on,
            );
        }
        if prof {
            let dt = crate::subrender_order::tsc_delta_us(
                crate::subrender_order::rdtsc_now().wrapping_sub(t0),
            );
            crate::subrender_lpt::record_p78_3261fd0_profile(bidx, dt);
        }
        return r;
    };

    if target_workers > MID_FALLBACK_WORKERS && active_workers == MID_FALLBACK_WORKERS {
        PARALLEL_FALLBACK_6W.fetch_add(1, Ordering::Relaxed);
    } else if target_workers > FALLBACK_WORKERS && active_workers == FALLBACK_WORKERS {
        PARALLEL_FALLBACK_4W.fetch_add(1, Ordering::Relaxed);
    }
    LAST_ACTIVE_WORKERS.store(active_workers as u32, Ordering::Relaxed);

    unsafe {
        (shared_data_addr(OFF_CHUNK_NEXT) as *mut u32).write(0);
        (shared_data_addr(OFF_CHUNK_TOTAL) as *mut u32).write(total);
    }

    unsafe {
        let main_tls = larp_loader::current_title_tls_block();
        let tls_1448 = if main_tls != 0 {
            ((main_tls + 0x1448) as *const u64).read()
        } else {
            0
        };
        DISPATCH_TLS_1448.store(tls_1448, Ordering::Relaxed);
        DISPATCH_MXCSR.store(get_mxcsr(), Ordering::Relaxed);
    }

    let next_seq = next_dispatch_seq(DISPATCH_EPOCH.load(Ordering::Relaxed));
    let next_word = pack_dispatch_word(next_seq, active_workers);
    unsafe {
        (shared_data_addr(OFF_TARGET_EPOCH) as *mut u32).write(next_seq);
        (shared_data_addr(OFF_PROLOGUE_EPOCH) as *mut u32).write(0);
    }
    EXPECTED_SLICE_WORKERS.store((active_workers - 1) as u32, Ordering::Relaxed);
    B0_SLICES_DONE.store(0, Ordering::Relaxed);
    B0_SLICED_ACTIVE.store(true, Ordering::Release);
    DISPATCH_EXPECT_FOLLOWUP.store(
        expect_sliced_followup(bidx, LAST_B1_WAS_SLICED.load(Ordering::Relaxed)),
        Ordering::Relaxed,
    );
    DISPATCH_BUCKET_B0.store(bucket, Ordering::Release);

    // `SeqCst` pairs with `WORKERS_PARKED.fetch_add(1, SeqCst)` in `worker_loop` so
    // `WakeByAddressAll` is skipped completely whenever all spawned workers are already
    // spinning in userspace (e.g. across the ~80 us `b0 -> b1` gap).
    DISPATCH_EPOCH.store(next_word, Ordering::SeqCst);
    if WORKERS_PARKED.load(Ordering::SeqCst) != 0 {
        unsafe {
            WakeByAddressAll((&raw const DISPATCH_EPOCH).cast::<c_void>());
        }
    }

    let wt0 = if prof { crate::subrender_order::rdtsc_now() } else { 0 };
    {
        #[cfg(feature = "tracy")]
        let _w0z = larp_tracy::zone!("p78: w0_slice");
        let w0_entry: extern "win64" fn(usize) =
            unsafe { std::mem::transmute(WORKER_ENTRIES[0].load(Ordering::Acquire)) };
        w0_entry(bucket);
    }
    if prof {
        PROF_WORKER_TSC[0].fetch_add(
            crate::subrender_order::rdtsc_now().wrapping_sub(wt0),
            Ordering::Relaxed,
        );
    }

    // `p78_w0_join_b0_slices` guarantees `B0_SLICED_ACTIVE` is cleared with `Release`
    // once all workers complete, avoiding a redundant cache-line-dirtying store here.
    p78_w0_join_b0_slices();

    {
        #[cfg(feature = "tracy")]
        let _mz = larp_tracy::zone!("p78: merge_partitions");
        unsafe {
            merge_worker_partitions(
                base,
                active_workers,
                d918_slice_cap,
                &d918_starts,
                &c647e_starts,
                &c644c_starts,
            );
        }
    }
    if want_cursors {
        finish_upstream_bucket_exit(
            base,
            bucket,
            bidx,
            total,
            pre_cursors,
            pre_side,
            0,
            bypass_key.map(|(k, _, _)| k),
            verify_expected,
            miss_counted,
            bypass_t0,
            verify_on,
        );
    }

    let n_disp = PARALLEL_DISPATCHES.fetch_add(1, Ordering::Relaxed) + 1;
    if prof {
        let dt = crate::subrender_order::tsc_delta_us(
            crate::subrender_order::rdtsc_now().wrapping_sub(t0),
        );
        crate::subrender_lpt::record_p78_3261fd0_profile(bidx, dt);
        if bidx == 0 && n_disp % 240 == 0 {
            let mut top = String::new();
            let d = n_disp as f64;
            for i in 0..PROF_SLOTS {
                let c = PROF_CALLS[i].load(Ordering::Relaxed);
                let sp = PROF_SPINS[i].load(Ordering::Relaxed);
                if c > 0 || sp > 0 {
                    let h_us = crate::subrender_order::tsc_delta_us(PROF_HOLD_TSC[i].load(Ordering::Relaxed) / n_disp);
                    let w_us = crate::subrender_order::tsc_delta_us(PROF_WAIT_TSC[i].load(Ordering::Relaxed) / n_disp);
                    if h_us >= 15 || w_us >= 15 || i >= 21 || sp > 0 {
                        use std::fmt::Write;
                        if sp > 0 {
                            let _ = write!(top, "{}({:.0}x,sp={:.0}) ", PROF_NAMES[i], c as f64 / d, sp as f64 / d);
                        } else {
                            let _ = write!(top, "{}({:.0}x,h={}us,w={}us) ", PROF_NAMES[i], c as f64 / d, h_us, w_us);
                        }
                    }
                }
            }
            let mut w_us_str = String::new();
            for wi in 0..target_workers {
                use std::fmt::Write;
                if wi > 0 {
                    w_us_str.push('/');
                }
                let wu = crate::subrender_order::tsc_delta_us(
                    PROF_WORKER_TSC[wi].load(Ordering::Relaxed) / n_disp,
                );
                let _ = write!(w_us_str, "{wu}");
            }
            tracing::info!(
                dispatches = n_disp,
                workers = target_workers,
                chunk_size = configured_chunk_size(),
                last_active = LAST_ACTIVE_WORKERS.load(Ordering::Relaxed),
                fallback_6w = PARALLEL_FALLBACK_6W.load(Ordering::Relaxed),
                fallback_4w = PARALLEL_FALLBACK_4W.load(Ordering::Relaxed),
                small_skip = PARALLEL_SMALL_SKIPPED.load(Ordering::Relaxed),
                tight_fb = PARALLEL_TIGHT_FALLBACKS.load(Ordering::Relaxed),
                total,
                dt_us = dt,
                w_us = %w_us_str,
                locks = %top,
                "p78_parallel: lock anatomy (LARP_P78_PROFILE=1)"
            );
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_writer_rel32_and_spinlock_wrapper_decode_cleanly() {
        let slab = larp_loader::near_data(
            0x1_0000_0000usize.min(&p78_atomic_647c as *const _ as usize),
            0x4000,
        )
        .unwrap_or(0x2000_0000usize);
        let base = slab;
        let mut cw = CodeWriter::new(base, 0x1000);
        let lock_addr = base + 0x800;
        let seq_addr = base + 0x804;
        let holds_addr = base + 0x808;
        let ret_save = base + 0x840;
        let target = base + 0x900;
        let entry = emit_spinlock_call_wrapper(&mut cw, lock_addr, Some(seq_addr), Some(holds_addr), ret_save, target, None).unwrap();
        assert_eq!(entry, base);
        let mut dec = Decoder::with_ip(64, &cw.buf, base as u64, DecoderOptions::NONE);
        let mut instr = Instruction::default();
        let mut count = 0usize;
        let mut saw_cmp_before_xchg = false;
        let mut saw_xchg = false;
        while dec.can_decode() {
            dec.decode_out(&mut instr);
            assert!(!instr.is_invalid(), "invalid insn in spinlock wrapper at {:#x}", instr.ip());
            if instr.mnemonic() == iced_x86::Mnemonic::Cmp && !saw_xchg {
                saw_cmp_before_xchg = true;
            } else if instr.mnemonic() == iced_x86::Mnemonic::Xchg {
                saw_xchg = true;
            }
            count += 1;
        }
        assert!(count >= 14, "expected >= 14 insns in read-first TTAS seqlocked wrapper, got {count}");
        assert!(saw_cmp_before_xchg && saw_xchg, "expected read-first cmp before xchg");
    }

    #[test]
    fn spinlock_wrapper_saves_ret_outside_lock_and_preserves_win64_abi() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        extern "win64" fn callee(a: u64, b: u64, c: u64, d: u64, e: u64) -> u64 {
            a.wrapping_add(b).wrapping_add(c).wrapping_add(d).wrapping_add(e)
        }
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);
        let lock_addr = page + 0x800;
        let seq_addr = page + 0x804;
        let holds_addr = page + 0x808;
        let ret_leaf = page + 0x840;
        let ret_seq = page + 0x848;
        let relay = page + 0x900;

        let mut cw = CodeWriter::new(page, 0x800);
        let wrap_leaf = emit_spinlock_call_wrapper(&mut cw, lock_addr, None, None, ret_leaf, relay, None).unwrap();
        let wrap_seq = emit_spinlock_call_wrapper(&mut cw, lock_addr, Some(seq_addr), Some(holds_addr), ret_seq, relay, None).unwrap();
        assert!(cw.buf.len() <= 0x800);

        // Verify straight-line uncontended fast path: `ret_save` stored BEFORE `xchg`,
        // `pause` parked AFTER `jmp qword ptr [ret_save]` (zero taken jumps before `call`),
        // and no invalid instructions.
        for (name, start, end, ret_slot) in [
            ("leaf", wrap_leaf - page, wrap_seq - page, ret_leaf),
            ("seqlock", wrap_seq - page, cw.buf.len(), ret_seq),
        ] {
            let mut dec = Decoder::with_ip(64, &cw.buf[start..end], (page + start) as u64, DecoderOptions::NONE);
            let mut saw_ret_store = false;
            let mut saw_xchg = false;
            let mut saw_call = false;
            let mut saw_jmp_ret = false;
            let mut saw_pause = false;
            while dec.can_decode() {
                let ins = dec.decode();
                assert!(!ins.is_invalid(), "invalid insn in {name} wrapper at {:#x}", ins.ip());
                match ins.mnemonic() {
                    iced_x86::Mnemonic::Pop => panic!("unexpected microcoded pop in {name} wrapper"),
                    iced_x86::Mnemonic::Mov
                        if ins.is_ip_rel_memory_operand()
                            && ins.ip_rel_memory_address() as usize == ret_slot =>
                    {
                        assert!(!saw_xchg, "{name}: ret_save must be written before xchg");
                        saw_ret_store = true;
                    }
                    iced_x86::Mnemonic::Xchg => {
                        assert!(saw_ret_store, "{name}: xchg before ret_save store");
                        saw_xchg = true;
                    }
                    iced_x86::Mnemonic::Call => {
                        assert!(saw_xchg && !saw_pause, "{name}: pause must sit after jmp [ret_save]");
                        saw_call = true;
                    }
                    iced_x86::Mnemonic::Jmp if ins.op0_kind() == OpKind::Memory => {
                        assert_eq!(ins.ip_rel_memory_address() as usize, ret_slot);
                        saw_jmp_ret = true;
                    }
                    iced_x86::Mnemonic::Pause => {
                        assert!(saw_jmp_ret, "{name}: pause appeared on hot path before jmp [ret_save]");
                        saw_pause = true;
                    }
                    _ => {}
                }
            }
            assert!(saw_ret_store && saw_xchg && saw_call && saw_jmp_ret && saw_pause, "{name} incomplete");
        }

        // Write wrapper code + absolute relay to `callee`.
        let mut rcw = CodeWriter::new(relay, 32);
        rcw.emit_abs_jmp(callee as *const () as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(cw.buf.as_ptr(), page as *mut u8, cw.buf.len());
            std::ptr::copy_nonoverlapping(rcw.buf.as_ptr(), relay as *mut u8, rcw.buf.len());
            FlushInstructionCache(GetCurrentProcess(), page as *const c_void, 0x920);
            (lock_addr as *mut u8).write(0);
            (seq_addr as *mut u32).write(0);
            (holds_addr as *mut u8).write(0);
        }

        let f_leaf: extern "win64" fn(u64, u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(wrap_leaf) };
        let f_seq: extern "win64" fn(u64, u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(wrap_seq) };
        assert_eq!(f_leaf(1, 2, 3, 4, 5), 15);
        assert_eq!(unsafe { (lock_addr as *const u8).read() }, 0);
        assert_eq!(f_seq(10, 20, 30, 40, 50), 150);
        assert_eq!(unsafe { (lock_addr as *const u8).read() }, 0);
        assert_eq!(unsafe { (seq_addr as *const u32).read() }, 2);
        assert_eq!(unsafe { (holds_addr as *const u8).read() }, 0);

        // Reentrant path (`holds == 1`) tail-jumps without clobbering `ret_seq` or `seq`.
        unsafe {
            (holds_addr as *mut u8).write(1);
            (ret_seq as *mut u64).write(0xDEAD_BEEF_CAFE_BABEu64);
        }
        assert_eq!(f_seq(1, 10, 100, 1000, 10000), 11111);
        assert_eq!(unsafe { (ret_seq as *const u64).read() }, 0xDEAD_BEEF_CAFE_BABEu64);
        assert_eq!(unsafe { (seq_addr as *const u32).read() }, 2);
        assert_eq!(unsafe { (holds_addr as *const u8).read() }, 1);
        unsafe { (holds_addr as *mut u8).write(0) };

        // Contended execution on leaf wrapper across threads.
        unsafe { (lock_addr as *mut u8).write(1) };
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            unsafe { (*(lock_addr as *const AtomicBool)).store(false, Ordering::Release) };
        });
        assert_eq!(f_leaf(7, 8, 9, 10, 11), 45);
        assert_eq!(unsafe { (lock_addr as *const u8).read() }, 0);
        releaser.join().unwrap();

        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
    }

    #[test]
    fn ttas_647a_stub_executes_uncontended_and_contended() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);
        let lock_addr = page + 0x800;
        let val_addr = page + 0x804;
        let mut cw = CodeWriter::new(page, 0x400);
        let entry = emit_647a_ttas_lock_and_load(&mut cw, lock_addr, val_addr).unwrap();
        assert_eq!(entry, page);
        unsafe {
            std::ptr::copy_nonoverlapping(cw.buf.as_ptr(), page as *mut u8, cw.buf.len());
            FlushInstructionCache(GetCurrentProcess(), page as *const c_void, cw.buf.len());
            (lock_addr as *mut u8).write(0);
            (val_addr as *mut u16).write(0x1234);
        }
        let f: extern "win64" fn() -> u16 = unsafe { std::mem::transmute(entry) };
        assert_eq!(f(), 0x1234);
        assert_eq!(unsafe { (lock_addr as *const u8).read() }, 1);

        // Contended: background thread holds lock briefly, then updates value and releases.
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            unsafe {
                (val_addr as *mut u16).write(0x5678);
                (*(lock_addr as *const AtomicBool)).store(false, Ordering::Release);
            }
        });
        assert_eq!(f(), 0x5678);
        assert_eq!(unsafe { (lock_addr as *const u8).read() }, 1);
        releaser.join().unwrap();
        unsafe {
            let _ = VirtualFree(page as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn swiss_find_in_table_matches_hash_tombstone_and_empty() {
        let mut groups = vec![0x80u8; 2 * 0x790];
        let key: u64 = 0x1234_5678_9ABC_DEF0;
        let mut h = key ^ (key >> 33);
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        h ^= h >> 33;
        let h2 = (h & 0x7F) as u8;
        let g = ((h as u32) >> 7) & 1;
        let grp_off = (g as usize) * 0x790;
        // Put a tombstone (0xFF) in slot 0, our key in slot 3.
        groups[grp_off] = 0xFF;
        groups[grp_off + 3] = h2;
        groups[grp_off + 0x10 + 3 * 0x78..grp_off + 0x18 + 3 * 0x78]
            .copy_from_slice(&key.to_le_bytes());

        #[repr(C)]
        struct Tbl {
            groups_count: u32,
            len: u32,
            groups_ptr: usize,
        }
        let arr = [
            Tbl { groups_count: 2, len: 1, groups_ptr: groups.as_ptr() as usize },
            Tbl { groups_count: 0, len: 0, groups_ptr: 0 },
        ];
        let found = unsafe { swiss_find_in_table(arr.as_ptr() as usize, 0, key) };
        let expected = groups.as_ptr() as usize + grp_off + 0x18 + 3 * 0x78;
        assert_eq!(found, expected);
        assert_eq!(unsafe { swiss_find_in_table(arr.as_ptr() as usize, 0, key ^ 1) }, 0);
        assert_eq!(unsafe { swiss_find_in_table(arr.as_ptr() as usize, 1, key) }, 0);
    }

    #[test]
    fn clone_and_relocate_rewrites_rip_rel_scratch_and_d918() {
        let base = 0x1_4000_0000usize;
        let orig_start = base + R_MAIN_START;
        let fake_data = 0x1_5000_0000usize;
        DATA_SLAB.store(fake_data, Ordering::Release);
        let clone_base = 0x1_5100_0000usize;

        let mut src = Vec::new();
        let scratch4 = base + BSS_SCRATCH_START + 4;
        let d1 = (scratch4 as i64 - (orig_start + 6) as i64) as i32;
        src.extend_from_slice(&[0x8B, 0x05]);
        src.extend_from_slice(&d1.to_le_bytes());

        let d918 = base + BSS_D918;
        let d2 = (d918 as i64 - (orig_start + 6 + 7) as i64) as i32;
        src.extend_from_slice(&[0x0F, 0xB7, 0x0D]);
        src.extend_from_slice(&d2.to_le_bytes());

        // Extended scratch at title+0x0841_7244 (Region 11)
        let s17244 = TitleDb::retail_1_0_2_1()
            .resolve(base, SymbolId::P78ScratchExt17244)
            .unwrap_or(base + BSS_SCRATCH_17244);
        let d3 = (s17244 as i64 - (orig_start + 6 + 7 + 6) as i64) as i32;
        src.extend_from_slice(&[0x8B, 0x0D]);
        src.extend_from_slice(&d3.to_le_bytes());
        src.push(0xC3);

        let clones = [clone_base; NUM_REGIONS];
        let out = clone_and_relocate_region(&src, orig_start, clone_base, base, 2, &clones, &[]).unwrap();
        let mut dec = Decoder::with_ip(64, &out, clone_base as u64, DecoderOptions::NONE);
        let i0 = dec.decode();
        let i1 = dec.decode();
        let i2 = dec.decode();
        assert_eq!(i0.ip_rel_memory_address() as usize, fake_data + 2 * WORKER_DATA_STRIDE + OFF_SCRATCH + 4);
        assert_eq!(i1.ip_rel_memory_address() as usize, fake_data + 2 * WORKER_DATA_STRIDE + OFF_D918);
        assert_eq!(
            i2.ip_rel_memory_address() as usize,
            fake_data + 2 * WORKER_DATA_STRIDE + OFF_SCRATCH + (0x0841_7244 - BSS_SCRATCH_START)
        );
    }

    #[test]
    fn worker_count_scales_to_8_and_rel32_span_check() {
        assert_eq!(MAX_WORKERS, 8);
        assert_eq!(DEFAULT_HIGH_CORE_WORKERS, 8);
        assert_eq!(MID_FALLBACK_WORKERS, 6);
        assert_eq!(FALLBACK_WORKERS, 4);
        assert_eq!(CODE_SLAB_BYTES, 0x14_0000);
        assert_eq!(SHARED_DATA_OFF, 8 * WORKER_DATA_STRIDE);
        assert_eq!(DATA_SLAB_BYTES, 8 * WORKER_DATA_STRIDE + SHARED_DATA_BYTES);

        // Runtime policy: >= 16 logical threads => 8 (proven -24% dt_us with 768-slot wide slabs),
        // < 16 => 4, explicit env overrides 4..=8 honored.
        assert_eq!(resolve_configured_workers(8, None), 4);
        assert_eq!(resolve_configured_workers(12, None), 4);
        assert_eq!(resolve_configured_workers(15, None), 4);
        assert_eq!(resolve_configured_workers(16, None), 8);
        assert_eq!(resolve_configured_workers(24, None), 8);
        assert_eq!(resolve_configured_workers(32, None), 8);
        assert_eq!(resolve_configured_workers(16, Some("1")), 1);
        assert_eq!(resolve_configured_workers(16, Some(" 4 ")), 4);
        assert_eq!(resolve_configured_workers(8, Some("5")), 5);
        assert_eq!(resolve_configured_workers(8, Some("6")), 6);
        assert_eq!(resolve_configured_workers(16, Some("7")), 7);
        assert_eq!(resolve_configured_workers(16, Some("8")), 8);
        assert_eq!(resolve_configured_workers(16, Some("2")), 4);
        assert_eq!(resolve_configured_workers(16, Some("12")), 8);
        assert_eq!(resolve_configured_workers(16, Some("bogus")), 8);
        assert_eq!(resolve_configured_workers(12, Some("0")), 4);

        // Dispatch word packing + 28-bit wrap skipping 0.
        assert_eq!(next_dispatch_seq(0), 1);
        let w8 = pack_dispatch_word(1, 8);
        assert_eq!(unpack_dispatch_active(w8), 8);
        assert_eq!(next_dispatch_seq(w8), 2);
        let w6 = pack_dispatch_word(2, 6);
        assert_eq!(unpack_dispatch_active(w6), 6);
        let w_max = pack_dispatch_word(DISPATCH_SEQ_MASK, 4);
        assert_eq!(unpack_dispatch_active(w_max), 4);
        assert_eq!(next_dispatch_seq(w_max), 1);

        let img_origin = 0x1_4000_0000usize;
        let stub = img_origin.wrapping_add(0x0B20_0000);
        let data_below = (img_origin + NEAR_DATA_HINT_OFF) - 0x4000_0000;
        assert!(span_within_rel32(stub, CODE_SLAB_BYTES, data_below, DATA_SLAB_BYTES));
        assert!(span_within_rel32(stub, CODE_SLAB_BYTES, img_origin, IMAGE_REL32_SPAN));
        assert!(!span_within_rel32(stub, CODE_SLAB_BYTES, stub + 0x8000_0000, DATA_SLAB_BYTES));
        assert!(!span_within_rel32(usize::MAX - 8, 64, img_origin, DATA_SLAB_BYTES));
    }

    #[test]
    fn shared_data_cache_lines_are_disjoint_and_in_bounds() {
        let lines = [
            OFF_LOCK_BUCKET / 64,
            OFF_LOCK_SWISS_B / 64,
            OFF_SEQ_SWISS_B / 64,
            OFF_LOCK_SWISS_A / 64,
            OFF_SEQ_SWISS_A / 64,
            OFF_LOCK_ITEMS / 64,
            OFF_LOCK_D894 / 64,
            OFF_LOCK_647A / 64,
            OFF_PROLOGUE_254 / 64,
            OFF_CHUNK_NEXT / 64,
            OFF_D918_NEXT / 64,
            OFF_CHUNK_TOTAL / 64,
        ];
        let unique: std::collections::HashSet<usize> = lines.into_iter().collect();
        assert_eq!(unique.len(), lines.len(), "shared data cache lines collide: {lines:?}");

        assert_ne!(OFF_SEQ_SWISS_B / 64, OFF_LOCK_SWISS_B / 64);
        assert_ne!(OFF_SEQ_SWISS_A / 64, OFF_LOCK_SWISS_A / 64);
        assert_ne!(OFF_CHUNK_TOTAL / 64, OFF_CHUNK_NEXT / 64);
        assert_ne!(OFF_D918_GLOBAL_CAP / 64, OFF_D918_NEXT / 64);
        assert_eq!(OFF_CHUNK_TOTAL / 64, OFF_D918_GLOBAL_CAP / 64);

        for (off, sz) in [
            (OFF_LOCK_BUCKET, 1usize),
            (OFF_LOCK_SWISS_B, 1),
            (OFF_SEQ_SWISS_B, 4),
            (OFF_LOCK_SWISS_A, 1),
            (OFF_SEQ_SWISS_A, 4),
            (OFF_LOCK_ITEMS, 1),
            (OFF_LOCK_D894, 1),
            (OFF_LOCK_647A, 1),
            (OFF_PROLOGUE_254, 4),
            (OFF_PROLOGUE_258, 4),
            (OFF_PROLOGUE_EPOCH, 4),
            (OFF_TARGET_EPOCH, 4),
            (OFF_CHUNK_NEXT, 4),
            (OFF_D918_NEXT, 4),
            (OFF_CHUNK_TOTAL, 4),
            (OFF_D918_GLOBAL_CAP, 4),
        ] {
            assert!(off + sz <= SHARED_DATA_BYTES, "offset {off:#x}+{sz} overflows SHARED_DATA_BYTES");
        }
        assert_eq!(OFF_PROLOGUE_254 % 64, 0);
        assert_eq!(OFF_PROLOGUE_258 / 64, OFF_PROLOGUE_254 / 64);
        assert_eq!(OFF_PROLOGUE_EPOCH / 64, OFF_PROLOGUE_254 / 64);
        assert_eq!(OFF_TARGET_EPOCH / 64, OFF_PROLOGUE_254 / 64);
    }

    #[test]
    fn chunk_size_clamps_to_safe_d918_headroom_range() {
        assert_eq!(resolve_configured_chunk(None), 24);
        assert_eq!(resolve_configured_chunk(Some("0")), 24);
        assert_eq!(resolve_configured_chunk(Some("bogus")), 24);
        assert_eq!(resolve_configured_chunk(Some("1")), 16);
        assert_eq!(resolve_configured_chunk(Some("8")), 16);
        assert_eq!(resolve_configured_chunk(Some("16")), 16);
        assert_eq!(resolve_configured_chunk(Some("24")), 24);
        assert_eq!(resolve_configured_chunk(Some(" 48 ")), 48);
        assert_eq!(resolve_configured_chunk(Some("64")), 64);
        assert_eq!(resolve_configured_chunk(Some("96")), 96);
        assert_eq!(resolve_configured_chunk(Some("128")), 96);
        assert_eq!(resolve_configured_chunk(Some("999999")), 96);
        assert!(MAX_CHUNK_SIZE * D918_SAFE_SLOTS_PER_ENTITY <= D918_REFILL_HEADROOM);
        assert!(DEFAULT_CHUNK_SIZE * 8 <= D918_REFILL_HEADROOM);
        assert!(MAX_CHUNK_SIZE <= 127, "add eax, imm8 requires chunk <= 127");
    }

    #[test]
    fn inline_lock_fast_head_and_cold_tail_decode_and_execute() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);

        let lock_addr = page + 0x800;
        let seq_addr = page + 0x804;
        let holds_addr = page + 0x808;
        let calls_addr = page + 0x810;
        let spins_addr = page + 0x818;

        for (name, slot_off, is_prof) in [("plain", 0usize, false), ("prof", 0x200usize, true)] {
            let entry = page + slot_off;
            let mut cw = CodeWriter::new(entry, 0x200);
            let call_arg = is_prof.then_some(calls_addr);
            let spin_arg = is_prof.then_some(spins_addr);
            let lock_patch = emit_inline_lock_head(
                &mut cw,
                lock_addr,
                Some(seq_addr),
                Some(holds_addr),
                call_arg,
                spin_arg,
            )
            .unwrap();
            // 80-byte body matching `stub_9cd0_a567` worst-case rel8/rel32 reach.
            let body_start = cw.buf.len();
            cw.buf.resize(body_start + 80, 0x90);
            cw.emit(&[0xC3]); // ret
            emit_inline_lock_cold_tail(&mut cw, lock_addr, lock_patch).unwrap();
            assert!(cw.buf.len() <= 0x200);

            let mut dec = Decoder::with_ip(64, &cw.buf, entry as u64, DecoderOptions::NONE);
            let mut saw_cmp_before_xchg = false;
            let mut saw_xchg = false;
            let mut saw_ret = false;
            let mut saw_pause = false;
            let mut saw_lock_inc_spin = false;
            let mut saw_back_jmp_rel32 = false;
            while dec.can_decode() {
                let ins = dec.decode();
                assert!(!ins.is_invalid(), "{name}: invalid insn at {:#x}", ins.ip());
                match ins.mnemonic() {
                    iced_x86::Mnemonic::Cmp if !saw_xchg => saw_cmp_before_xchg = true,
                    iced_x86::Mnemonic::Xchg => saw_xchg = true,
                    iced_x86::Mnemonic::Ret => saw_ret = true,
                    iced_x86::Mnemonic::Pause => {
                        assert!(saw_ret, "{name}: pause appeared on hot path before ret");
                        saw_pause = true;
                    }
                    iced_x86::Mnemonic::Inc
                        if saw_ret
                            && ins.has_lock_prefix()
                            && ins.memory_base() == iced_x86::Register::R10 =>
                    {
                        saw_lock_inc_spin = true;
                    }
                    iced_x86::Mnemonic::Jmp if saw_ret && ins.len() == 5 => {
                        saw_back_jmp_rel32 = true;
                    }
                    _ => {}
                }
            }
            assert!(
                saw_cmp_before_xchg && saw_xchg && saw_ret && saw_pause,
                "{name}: incomplete decode"
            );
            assert_eq!(saw_lock_inc_spin, is_prof, "{name}: spin counter mismatch");
            assert_eq!(saw_back_jmp_rel32, is_prof, "{name}: rel32 fallback mismatch");

            unsafe {
                std::ptr::copy_nonoverlapping(cw.buf.as_ptr(), entry as *mut u8, cw.buf.len());
                FlushInstructionCache(GetCurrentProcess(), entry as *const c_void, cw.buf.len());
                (lock_addr as *mut u8).write(0);
                (seq_addr as *mut u32).write(0);
                (holds_addr as *mut u8).write(0);
                (calls_addr as *mut u64).write(0);
                (spins_addr as *mut u64).write(0);
            }

            let invoke = || -> u64 {
                let r10_out: u64;
                unsafe {
                    std::arch::asm!(
                        "call {f}",
                        f = in(reg) entry,
                        inout("r10") 0xCAFE_BABE_1234_5678u64 => r10_out,
                    );
                }
                r10_out
            };

            // Uncontended acquire: preserves r10, bumps seq once (odd), sets holds=1.
            assert_eq!(invoke(), 0xCAFE_BABE_1234_5678u64);
            assert_eq!(unsafe { (lock_addr as *const u8).read() }, 1);
            assert_eq!(unsafe { (seq_addr as *const u32).read() }, 1);
            assert_eq!(unsafe { (holds_addr as *const u8).read() }, 1);
            if is_prof {
                assert_eq!(unsafe { (calls_addr as *const u64).read() }, 1);
                assert_eq!(unsafe { (spins_addr as *const u64).read() }, 0);
            }

            // Contended acquire: spins in cold tail until released, preserves r10, bumps counters.
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(2));
                unsafe {
                    (*(lock_addr as *const AtomicBool)).store(false, Ordering::Release);
                }
            });
            assert_eq!(invoke(), 0xCAFE_BABE_1234_5678u64);
            releaser.join().unwrap();
            assert_eq!(unsafe { (lock_addr as *const u8).read() }, 1);
            assert_eq!(unsafe { (seq_addr as *const u32).read() }, 2);
            assert_eq!(unsafe { (holds_addr as *const u8).read() }, 1);
            if is_prof {
                assert_eq!(unsafe { (calls_addr as *const u64).read() }, 2);
                assert!(unsafe { (spins_addr as *const u64).read() } >= 1);
            }
        }

        unsafe {
            let _ = VirtualFree(page as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn d918_budget_fallback_8_to_6_to_4_to_serial_and_partition_parity() {
        assert_eq!(d918_slab_for_workers(4), 1024);
        assert_eq!(d918_slab_for_workers(6), 1024);
        assert_eq!(d918_slab_for_workers(7), 768);
        assert_eq!(d918_slab_for_workers(8), 768);
        assert!(D918_SLAB_SIZE_WIDE >= 2 * D918_REFILL_HEADROOM);

        // 8-worker configured uses 768-slot initial slabs (`8 * 768 = 6144`):
        // 7900 (`cap=8192` minus `pre_used=292`) -> 8, 6144 -> 8, 6143 -> 4, 4096 -> 4, 4095 -> None.
        assert_eq!(choose_active_workers_for_budget(8, 8192, 8 * 256, 1024, 8 * 32), Some(8));
        assert_eq!(choose_active_workers_for_budget(8, 7900, 8 * 256, 1024, 8 * 32), Some(8));
        assert_eq!(choose_active_workers_for_budget(8, 6144, 8 * 256, 1024, 8 * 32), Some(8));
        assert_eq!(choose_active_workers_for_budget(8, 6143, 8 * 256, 1024, 8 * 32), Some(4));
        assert_eq!(choose_active_workers_for_budget(8, 5000, 8 * 256, 1024, 8 * 32), Some(4));
        assert_eq!(choose_active_workers_for_budget(8, 4096, 8 * 256, 1024, 8 * 32), Some(4));
        assert_eq!(choose_active_workers_for_budget(8, 4095, 8 * 256, 1024, 8 * 32), None);
        // Tight `647e` or `644c` for 8 steps down 8 -> 6 -> 4 -> None.
        assert_eq!(choose_active_workers_for_budget(8, 7900, 7 * 256, 0, 0), Some(6));
        assert_eq!(choose_active_workers_for_budget(8, 7900, 5 * 256, 0, 0), Some(4));
        assert_eq!(choose_active_workers_for_budget(8, 7900, 3 * 256, 0, 0), None);
        assert_eq!(choose_active_workers_for_budget(8, 7900, 4096, 512, 7 * 32), Some(6));
        assert_eq!(choose_active_workers_for_budget(8, 7900, 4096, 512, 5 * 32), Some(4));
        assert_eq!(choose_active_workers_for_budget(8, 7900, 4096, 512, 3 * 32), None);
        // 7-worker configured uses 768-slot slabs (`7 * 768 = 5376`) and falls back 7 -> 4 -> None.
        assert_eq!(choose_active_workers_for_budget(7, 5376, 4096, 0, 0), Some(7));
        assert_eq!(choose_active_workers_for_budget(7, 5375, 4096, 0, 0), Some(4));
        assert_eq!(choose_active_workers_for_budget(7, 4095, 4096, 0, 0), None);
        // 6-worker configured: 6144 -> 6, 6143 -> 4, 4096 -> 4, 4095 -> None.
        assert_eq!(choose_active_workers_for_budget(6, 6144, 6 * 256, 1024, 6 * 32), Some(6));
        assert_eq!(choose_active_workers_for_budget(6, 6143, 6 * 256, 1024, 6 * 32), Some(4));
        assert_eq!(choose_active_workers_for_budget(6, 5000, 6 * 256, 1024, 6 * 32), Some(4));
        assert_eq!(choose_active_workers_for_budget(6, 4096, 6 * 256, 1024, 6 * 32), Some(4));
        assert_eq!(choose_active_workers_for_budget(6, 4095, 6 * 256, 1024, 6 * 32), None);
        // 4-worker configured stays 4 at 5000.
        assert_eq!(choose_active_workers_for_budget(4, 5000, 4096, 0, 0), Some(4));
        assert_eq!(choose_active_workers_for_budget(4, 4095, 4096, 0, 0), None);

        // Verify disjoint, contiguous initial `d918` slabs and exact-ceiling `647e`/`644c`
        // partitions for 4, 6, and 8 active workers (zero overlap with dynamic refill pool).
        for active in [FALLBACK_WORKERS, MID_FALLBACK_WORKERS, MAX_WORKERS] {
            let slab = d918_slab_for_workers(active);
            let (ds, de, dnext) = compute_d918_initial_ranges(active, 292, 8192, slab);
            assert_eq!(ds[0], 292);
            for w in 0..active {
                assert_eq!(de[w] - u32::from(ds[w]), slab);
                assert!(de[w] - u32::from(ds[w]) >= 2 * D918_REFILL_HEADROOM);
                if w + 1 < active {
                    assert_eq!(de[w], u32::from(ds[w + 1]));
                } else {
                    assert_eq!(de[w], dnext);
                }
            }
            assert_eq!(dnext, 292 + (active as u32) * slab);
            assert!(dnext <= 8192);
            for w in active..MAX_WORKERS {
                assert_eq!(ds[w], 0);
                assert_eq!(de[w], 0);
            }

            let (es, ee, cs, ce) = compute_partition_ranges(active, 17, 4099, 101, 2003);
            assert_eq!(es[0], 17);
            assert_eq!(cs[0], 101);
            for w in 0..active {
                assert!(ee[w] > u32::from(es[w]));
                assert!(ce[w] > cs[w]);
                if w + 1 < active {
                    assert_eq!(ee[w], u32::from(es[w + 1]));
                    assert_eq!(ce[w], cs[w + 1]);
                } else {
                    assert_eq!(ee[w], 4099);
                    assert_eq!(ce[w], 2003);
                }
            }
            for w in active..MAX_WORKERS {
                assert_eq!(es[w], 0);
                assert_eq!(ee[w], 0);
                assert_eq!(cs[w], 0);
                assert_eq!(ce[w], 0);
            }
        }
        // Exact-fit `W=8` boundary (`cur_d918=2048, cap=8192`): zero dynamic remainder, still disjoint.
        let (ds, de, dnext) = compute_d918_initial_ranges(8, 2048, 8192, D918_SLAB_SIZE_WIDE);
        assert_eq!(ds[0], 2048);
        assert_eq!(de[7], 8192);
        assert_eq!(dnext, 8192);
        for w in 0..7 {
            assert_eq!(de[w], u32::from(ds[w + 1]));
        }
    }

    #[test]
    fn eight_worker_code_slab_and_data_slab_fit_and_decode_all_8_instances() {
        let img_origin = 0x1_4000_0000usize;
        let fake_data = img_origin + 0x0400_0000;
        let code_slab = img_origin + 0x0B20_0000;
        assert!(span_within_rel32(code_slab, CODE_SLAB_BYTES, fake_data, DATA_SLAB_BYTES));
        assert!(span_within_rel32(code_slab, CODE_SLAB_BYTES, img_origin, IMAGE_REL32_SPAN));

        let mut cw = CodeWriter::new(code_slab, CODE_SLAB_BYTES);
        let shared = fake_data + SHARED_DATA_OFF;
        let mut stub_spans: Vec<(usize, usize)> = Vec::new();
        let mut entries = [0usize; MAX_WORKERS];

        for w in 0..MAX_WORKERS {
            let wd = fake_data + w * WORKER_DATA_STRIDE;
            // Reserve aligned space matching every exact `REGIONS` length (0x90 nop + RIP-rel scratch + ret).
            for (ri, &(rs, re)) in REGIONS.iter().enumerate() {
                cw.align(16);
                let len = re - rs;
                let r_va = cw.pc();
                if ri == 0 {
                    entries[w] = r_va;
                }
                let mut src = vec![0x90u8; len];
                let scratch_va = img_origin + BSS_SCRATCH_START + w * 4;
                let d = (scratch_va as i64 - (img_origin + rs + 6) as i64) as i32;
                src[0..2].copy_from_slice(&[0x8B, 0x05]);
                src[2..6].copy_from_slice(&d.to_le_bytes());
                src[len - 1] = 0xC3;
                let clones = [r_va; NUM_REGIONS];
                let prev = DATA_SLAB.swap(fake_data, Ordering::AcqRel);
                let cloned = clone_and_relocate_region(&src, img_origin + rs, r_va, img_origin, w, &clones, &[]).unwrap();
                DATA_SLAB.store(prev, Ordering::Release);
                assert_eq!(cloned.len(), len);
                cw.emit(&cloned);
            }

            // Emit representative per-worker TTAS wrappers + `d918` refill + `647a` stub and decode all.
            let s0 = cw.buf.len();
            let _ = emit_spinlock_call_wrapper(
                &mut cw,
                shared + OFF_LOCK_BUCKET,
                None,
                None,
                wd + OFF_RET_BUCKET,
                img_origin + FN_BUCKET_APPEND,
                None,
            )
            .unwrap();
            let _ = emit_spinlock_call_wrapper(
                &mut cw,
                shared + OFF_LOCK_SWISS_A,
                Some(shared + OFF_SEQ_SWISS_A),
                Some(wd + OFF_HOLDS_SWISS_A),
                wd + OFF_RET_SWISS_A,
                entries[w],
                None,
            )
            .unwrap();
            let _ = emit_d918_refill_fn(
                &mut cw,
                shared + OFF_D918_NEXT,
                shared + OFF_D918_GLOBAL_CAP,
                wd + OFF_D918,
                wd + OFF_D918_CAP,
            )
            .unwrap();
            let _ = emit_647a_ttas_lock_and_load(
                &mut cw,
                shared + OFF_LOCK_647A,
                img_origin + BSS_647A,
            )
            .unwrap();
            stub_spans.push((s0, cw.buf.len()));
        }

        // Exact 8-worker footprint leaves generous headroom inside 1.25 MiB `CODE_SLAB_BYTES`.
        assert!(
            cw.buf.len() + 8 * 4096 < CODE_SLAB_BYTES,
            "8-worker code slab too tight: {} bytes vs {CODE_SLAB_BYTES}",
            cw.buf.len()
        );
        for w in 1..MAX_WORKERS {
            assert!(entries[w] > entries[w - 1]);
            assert!((entries[w] - entries[w - 1]) >= 0x1_0000);
        }
        for (wi, &(s0, s1)) in stub_spans.iter().enumerate() {
            let mut dec = Decoder::with_ip(64, &cw.buf[s0..s1], (code_slab + s0) as u64, DecoderOptions::NONE);
            let mut decoded = 0usize;
            while dec.can_decode() {
                let ins = dec.decode();
                assert!(!ins.is_invalid(), "worker {wi} invalid stub insn at {:#x}", ins.ip());
                decoded += 1;
            }
            assert!(decoded >= 50, "worker {wi} decoded too few stub insns: {decoded}");
        }
    }

    #[test]
    fn wait_u32_at_least_wakes_without_lost_wakeup() {
        use std::sync::{Arc, Barrier};

        let epoch = Arc::new(AtomicU32::new(0));
        let done = Arc::new(AtomicU32::new(0));
        let parked_workers = Arc::new(AtomicU32::new(0));
        let join_parked = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(MAX_WORKERS));
        let mut handles = Vec::new();
        for w in 1..MAX_WORKERS {
            let epoch = Arc::clone(&epoch);
            let done = Arc::clone(&done);
            let parked_workers = Arc::clone(&parked_workers);
            let join_parked = Arc::clone(&join_parked);
            let stop = Arc::clone(&stop);
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                start.wait();
                let mut seen = 0u32;
                loop {
                    let mut cur = epoch.load(Ordering::Acquire);
                    if cur == seen {
                        parked_workers.fetch_add(1, Ordering::SeqCst);
                        cur = epoch.load(Ordering::SeqCst);
                        while cur == seen {
                            wait_u32_at_least(&epoch, seen + 1, 0, None);
                            cur = epoch.load(Ordering::Acquire);
                        }
                        parked_workers.fetch_sub(1, Ordering::Release);
                    }
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    seen = cur;
                    let active = unpack_dispatch_active(cur);
                    if w >= active {
                        // Must NOT participate or bump `done` on fallback `6 -> 4` frames.
                        continue;
                    }
                    let expected = (active - 1) as u32;
                    if done.fetch_add(1, Ordering::SeqCst) + 1 >= expected
                        && join_parked.load(Ordering::SeqCst)
                    {
                        unsafe {
                            WakeByAddressSingle(Arc::as_ptr(&done).cast::<c_void>());
                        }
                    }
                }
            }));
        }
        start.wait();
        let mut prev_word = 0u32;
        for round in 1..=256u32 {
            // Dynamically alternate between `6` and `4` active workers across frames.
            let active = if round % 3 == 0 { FALLBACK_WORKERS } else { MAX_WORKERS };
            let expected = (active - 1) as u32;
            let next_word = pack_dispatch_word(next_dispatch_seq(prev_word), active);
            prev_word = next_word;
            done.store(0, Ordering::Relaxed);
            epoch.store(next_word, Ordering::SeqCst);
            if parked_workers.load(Ordering::SeqCst) != 0 {
                unsafe {
                    WakeByAddressAll(Arc::as_ptr(&epoch).cast::<c_void>());
                }
            }
            // Alternate `0` (immediate `WaitOnAddress` w/ `join_parked`) and `JOIN_SPIN_ITERS`.
            wait_u32_at_least(
                &done,
                expected,
                if round & 1 == 0 { 0 } else { JOIN_SPIN_ITERS },
                Some(&join_parked),
            );
            assert_eq!(done.load(Ordering::Acquire), expected, "round {round} active={active}");
        }
        stop.store(true, Ordering::Release);
        epoch.store(pack_dispatch_word(next_dispatch_seq(prev_word), MAX_WORKERS), Ordering::SeqCst);
        if parked_workers.load(Ordering::SeqCst) != 0 {
            unsafe {
                WakeByAddressAll(Arc::as_ptr(&epoch).cast::<c_void>());
            }
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn build_b_prof_stubs_decode_with_exact_targets_and_balanced_stack() {
        let base = 0x1_4000_0000usize;
        let stub_base = 0x1_4B20_0000usize;
        let probe_addr = 0x7FF6_1234_5678usize;
        let mut buf = Vec::new();
        let mut patches = Vec::new();

        build_b_emit_all_stubs(base, stub_base, probe_addr, &mut buf, &mut patches).unwrap();
        assert_eq!(patches.len(), BUILD_B_RIP_SITES.len() + BUILD_B_VTBL_SITES.len());
        assert!(buf.len() <= BUILD_B_STUB_BYTES);

        // Verify every RIP-relative boundary patch decodes cleanly and preserves its target VA.
        for (i, site) in BUILD_B_RIP_SITES.iter().enumerate() {
            let (site_va, ref patch_bytes) = patches[i];
            assert_eq!(site_va, base + site.rva);
            assert_eq!(patch_bytes.len(), site.orig.len());
            assert_eq!(patch_bytes[0], 0xE9);
            let rel = i32::from_le_bytes(patch_bytes[1..5].try_into().unwrap());
            let stub_va = ((site_va + 5) as i64 + i64::from(rel)) as usize;
            let off = stub_va - stub_base;

            let mut dec = Decoder::with_ip(64, &buf[off..], stub_va as u64, DecoderOptions::NONE);
            let mut found_rip_target = false;
            let mut jumped_back = false;
            let mut stack_delta: i64 = 0;
            for _ in 0..32 {
                let ins = dec.decode();
                assert!(!ins.is_invalid(), "invalid insn at {:#x}", ins.ip());
                match ins.flow_control() {
                    FlowControl::UnconditionalBranch => {
                        assert_eq!(ins.near_branch_target() as usize, base + site.rva + site.orig.len());
                        assert_eq!(stack_delta, 0, "unbalanced stack in stub {i}");
                        jumped_back = true;
                        break;
                    }
                    _ => {
                        if ins.is_ip_rel_memory_operand() {
                            assert_eq!(ins.ip_rel_memory_address() as usize, base + site.target_rva);
                            found_rip_target = true;
                        }
                        if ins.mnemonic() == iced_x86::Mnemonic::Push || ins.mnemonic() == iced_x86::Mnemonic::Pushfq {
                            stack_delta -= 8;
                        } else if ins.mnemonic() == iced_x86::Mnemonic::Pop || ins.mnemonic() == iced_x86::Mnemonic::Popfq {
                            stack_delta += 8;
                        } else if ins.mnemonic() == iced_x86::Mnemonic::Sub
                            && ins.op0_register() == iced_x86::Register::RSP
                        {
                            stack_delta -= ins.immediate(1) as i64;
                        } else if ins.mnemonic() == iced_x86::Mnemonic::Add
                            && ins.op0_register() == iced_x86::Register::RSP
                        {
                            stack_delta += ins.immediate(1) as i64;
                        } else if ins.mnemonic() == iced_x86::Mnemonic::Call {
                            assert_eq!(stack_delta.rem_euclid(16), 0, "misaligned probe call in stub {i}");
                        }
                    }
                }
            }
            assert!(found_rip_target && jumped_back, "stub {i} incomplete");
        }

        // Verify vtable call stubs restore `rsp` (stack_delta == 0) before the indirect call
        // so Win64 stack args `[rsp+0x20..0x38]` remain untouched.
        for (k, site) in BUILD_B_VTBL_SITES.iter().enumerate() {
            let idx = BUILD_B_RIP_SITES.len() + k;
            let (site_va, ref patch_bytes) = patches[idx];
            assert_eq!(site_va, base + site.rva);
            let rel = i32::from_le_bytes(patch_bytes[1..5].try_into().unwrap());
            let stub_va = ((site_va + 5) as i64 + i64::from(rel)) as usize;
            let off = stub_va - stub_base;

            let mut dec = Decoder::with_ip(64, &buf[off..], stub_va as u64, DecoderOptions::NONE);
            let mut stack_delta: i64 = 0;
            let mut indirect_calls = 0usize;
            let mut jumped_back = false;
            for _ in 0..64 {
                let ins = dec.decode();
                assert!(!ins.is_invalid(), "invalid insn in vtbl stub {k} at {:#x}", ins.ip());
                if ins.flow_control() == FlowControl::UnconditionalBranch {
                    assert_eq!(ins.near_branch_target() as usize, base + site.rva + site.orig.len());
                    assert_eq!(stack_delta, 0);
                    jumped_back = true;
                    break;
                }
                if ins.mnemonic() == iced_x86::Mnemonic::Push || ins.mnemonic() == iced_x86::Mnemonic::Pushfq {
                    stack_delta -= 8;
                } else if ins.mnemonic() == iced_x86::Mnemonic::Pop || ins.mnemonic() == iced_x86::Mnemonic::Popfq {
                    stack_delta += 8;
                } else if ins.mnemonic() == iced_x86::Mnemonic::Sub
                    && ins.op0_register() == iced_x86::Register::RSP
                {
                    stack_delta -= ins.immediate(1) as i64;
                } else if ins.mnemonic() == iced_x86::Mnemonic::Add
                    && ins.op0_register() == iced_x86::Register::RSP
                {
                    stack_delta += ins.immediate(1) as i64;
                } else if ins.mnemonic() == iced_x86::Mnemonic::Call && ins.op0_kind() == OpKind::Memory {
                    assert_eq!(stack_delta, 0, "vtbl stub {k} shifted rsp before indirect call");
                    indirect_calls += 1;
                }
            }
            assert_eq!(indirect_calls, 1);
            assert!(jumped_back);
        }
    }

    #[test]
    fn d918_refill_fn_decodes_cleanly_tapers_and_clamps_to_exact_cap() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);

        let next_addr = page + 0x800;
        let gcap_addr = page + 0x804;
        let w_cur_addr = page + 0x808;
        let w_cap_addr = page + 0x80C;

        let mut cw = CodeWriter::new(page, 0x400);
        let entry = emit_d918_refill_fn(&mut cw, next_addr, gcap_addr, w_cur_addr, w_cap_addr).unwrap();
        assert_eq!(entry, page);
        assert!(cw.buf.len() <= 0x400);

        // Decode every instruction via `iced-x86` to verify clean x86-64 encodings.
        let mut dec = Decoder::with_ip(64, &cw.buf, page as u64, DecoderOptions::NONE);
        let mut instr = Instruction::default();
        let mut insn_count = 0usize;
        while dec.can_decode() {
            dec.decode_out(&mut instr);
            assert!(!instr.is_invalid(), "invalid insn in d918 refill fn at {:#x}", instr.ip());
            insn_count += 1;
        }
        assert!(insn_count >= 25);

        unsafe {
            std::ptr::copy_nonoverlapping(cw.buf.as_ptr(), page as *mut u8, cw.buf.len());
            FlushInstructionCache(GetCurrentProcess(), page as *const c_void, cw.buf.len());
        }

        // Invoke through inline asm verifying `rcx`, `rdx`, `r8`, `r9`, and `rsp` are preserved.
        let call_refill = || unsafe {
            let (c_out, d_out, r8_out, r9_out, rsp_in, rsp_out): (u64, u64, u64, u64, u64, u64);
            std::arch::asm!(
                "mov {ri}, rsp",
                "call {f}",
                "mov {ro}, rsp",
                f = in(reg) entry,
                ri = out(reg) rsp_in,
                ro = out(reg) rsp_out,
                inout("rcx") 0x1111_2222_3333_4444u64 => c_out,
                inout("rdx") 0x5555_6666_7777_8888u64 => d_out,
                inout("r8")  0x9999_AAAA_BBBB_CCCCu64 => r8_out,
                inout("r9")  0xDDDD_EEEE_FFFF_0001u64 => r9_out,
                out("rax") _,
            );
            assert_eq!(c_out, 0x1111_2222_3333_4444u64);
            assert_eq!(d_out, 0x5555_6666_7777_8888u64);
            assert_eq!(r8_out, 0x9999_AAAA_BBBB_CCCCu64);
            assert_eq!(r9_out, 0xDDDD_EEEE_FFFF_0001u64);
            assert_eq!(rsp_out, rsp_in);
        };

        let set_state = |next: u32, gcap: u32, cur: u16, cap: u32| unsafe {
            (next_addr as *mut u32).write(next);
            (gcap_addr as *mut u32).write(gcap);
            (w_cur_addr as *mut u16).write(cur);
            (w_cap_addr as *mut u32).write(cap);
        };
        let get_state = || unsafe {
            (
                (next_addr as *const u32).read(),
                (w_cur_addr as *const u16).read(),
                (w_cap_addr as *const u32).read(),
            )
        };

        // 1. Initial claim far from cap (`next=4, gcap=16384`): full 1024 slab.
        set_state(4, 16384, 0, 0);
        call_refill();
        assert_eq!(get_state(), (1028, 4, 1028));

        // 2. Sufficient headroom (`have == 384`): no refill.
        set_state(1028, 16384, 644, 1028);
        call_refill();
        assert_eq!(get_state(), (1028, 644, 1028));

        // 3. Contiguous in-place extension (`w_cap == next`): extends without abandoning unused slots!
        set_state(1028, 16384, 780, 1028);
        call_refill();
        assert_eq!(get_state(), (2052, 780, 2052));

        // 4. Mid taper (`rem = 3384 < 4096`, non-contiguous): grants 512 slab.
        set_state(13000, 16384, 10000, 10020);
        call_refill();
        assert_eq!(get_state(), (13512, 13000, 13512));

        // 5. Tail taper (`rem = 1084 < 1536`, non-contiguous): grants 256 slab.
        set_state(15300, 16384, 14000, 14010);
        call_refill();
        assert_eq!(get_state(), (15556, 15300, 15556));

        // 6. Tail-preservation guard: never abandon 100 slots just to claim 64 remaining slots!
        set_state(16320, 16384, 15000, 15100);
        call_refill();
        assert_eq!(get_state(), (16320, 15000, 15100));

        // 7. Exact cap clamping (`rem = 20`, `have = 0`): advances `next` to EXACTLY 16384.
        set_state(16364, 16384, 16200, 16200);
        call_refill();
        assert_eq!(get_state(), (16384, 16364, 16384));

        // 8. Contiguous near exact cap (`rem = 12`, `have = 72`): extends to 16384 with 0 slots wasted!
        set_state(16372, 16384, 16300, 16372);
        call_refill();
        assert_eq!(get_state(), (16384, 16300, 16384));

        // 9. Saturated cap (`next == 16384`): no-op, never overflows cap or clobbers worker slab.
        set_state(16384, 16384, 16372, 16384);
        call_refill();
        assert_eq!(get_state(), (16384, 16372, 16384));

        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
    }

    #[test]
    fn d918_refill_fn_concurrent_workers_saturate_cap_without_overflow_or_overlap() {
        use std::sync::atomic::AtomicU8;
        use std::sync::{Arc, Barrier};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        const CAP: usize = 8192;
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 8192, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);

        let next_addr = page + 0x1000;
        let gcap_addr = page + 0x1004;
        let mut cw = CodeWriter::new(page, 0x1000);
        let mut entries = [0usize; MAX_WORKERS];
        let mut w_cur_addrs = [0usize; MAX_WORKERS];
        let mut w_cap_addrs = [0usize; MAX_WORKERS];
        for w in 0..MAX_WORKERS {
            w_cur_addrs[w] = page + 0x1100 + w * 64;
            w_cap_addrs[w] = page + 0x1104 + w * 64;
            entries[w] = emit_d918_refill_fn(
                &mut cw,
                next_addr,
                gcap_addr,
                w_cur_addrs[w],
                w_cap_addrs[w],
            )
            .unwrap();
        }
        unsafe {
            std::ptr::copy_nonoverlapping(cw.buf.as_ptr(), page as *mut u8, cw.buf.len());
            FlushInstructionCache(GetCurrentProcess(), page as *const c_void, cw.buf.len());
        }

        for start_next in [0u32, 4, 7900, 8191, 8192] {
            unsafe {
                (next_addr as *mut u32).write(start_next);
                (gcap_addr as *mut u32).write(CAP as u32);
                for w in 0..MAX_WORKERS {
                    (w_cur_addrs[w] as *mut u16).write(0);
                    (w_cap_addrs[w] as *mut u32).write(0);
                }
            }
            let claimed: Arc<Vec<AtomicU8>> =
                Arc::new((0..CAP).map(|_| AtomicU8::new(0)).collect());
            let barrier = Arc::new(Barrier::new(MAX_WORKERS));
            let mut handles = Vec::with_capacity(MAX_WORKERS);

            for w in 0..MAX_WORKERS {
                let entry = entries[w];
                let cur_a = w_cur_addrs[w];
                let cap_a = w_cap_addrs[w];
                let claimed = Arc::clone(&claimed);
                let barrier = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    let f: extern "C" fn() = unsafe { std::mem::transmute(entry) };
                    barrier.wait();
                    let mut prev_end = 0u32;
                    for step in 0..256u32 {
                        f();
                        let cur = unsafe { (cur_a as *const u16).read() } as u32;
                        let cap = unsafe { (cap_a as *const u32).read() };
                        assert!(cap <= CAP as u32, "worker {w} w_cap={cap} exceeded cap={CAP}");
                        assert!(cur <= cap, "worker {w} w_cur={cur} > w_cap={cap}");
                        // Claim any newly granted sub-range `[max(cur, prev_end) .. cap)` in bitmap.
                        let mark_from = cur.max(prev_end);
                        for idx in mark_from..cap {
                            let prev = claimed[idx as usize].fetch_add(1, Ordering::Relaxed);
                            assert_eq!(prev, 0, "slot {idx} double-claimed by worker {w}");
                        }
                        if cap > prev_end {
                            prev_end = cap;
                        }
                        // Simulate consuming a chunk of 17..35 entries from the worker's slab.
                        let consume = 17 + ((step + w as u32 * 7) % 19);
                        let new_cur = cur.saturating_add(consume).min(cap);
                        unsafe { (cur_a as *mut u16).write(new_cur as u16) };
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            let final_next = unsafe { (next_addr as *const u32).read() };
            assert!(
                final_next <= CAP as u32,
                "start={start_next}: d918_next={final_next} overflowed cap={CAP}"
            );
            assert_eq!(
                final_next, CAP as u32,
                "start={start_next}: expected exact saturation at cap={CAP}"
            );
            // Verify every single slot in `[start_next .. CAP)` was claimed exactly once.
            for idx in (start_next as usize)..CAP {
                assert_eq!(claimed[idx].load(Ordering::Relaxed), 1, "start={start_next} slot {idx}");
            }
        }

        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
    }
}

// ---------------------------------------------------------------------------
// `V4-E1`: `build_b` (`title+0x3260DB0`) sub-loop instrumentation & opt-in recomp
// ---------------------------------------------------------------------------

use larp_recomp::rt_build::{
    STAGE_COUNT as BB_STAGE_COUNT, STAGE_L1 as BB_L1, STAGE_L2 as BB_L2, STAGE_L3 as BB_L3,
    STAGE_L4 as BB_L4, STAGE_L5 as BB_L5, STAGE_PRE as BB_PRE, STAGE_RT_2E0_BLAS as BB_2E0_BLAS,
    STAGE_RT_2E0_TLAS as BB_2E0_TLAS, STAGE_RT_2E8 as BB_2E8, STAGE_RT_2F0 as BB_2F0,
};

const BUILD_B_STUB_BYTES: usize = 2048;

struct BuildBRipSite {
    rva: usize,
    orig: &'static [u8],
    disp_off: usize,
    target_rva: usize,
    stage: u8,
}

struct BuildBVtblSite {
    rva: usize,
    orig: &'static [u8],
    enter_stage: u8,
    after_stage: u8,
}

const BUILD_B_RIP_SITES: [BuildBRipSite; 5] = [
    // `mov ebx, dword ptr [rip + 0x51a5314]` -> `title+0x840634c`
    BuildBRipSite { rva: 0x0326_1032, orig: &[0x8B, 0x1D, 0x14, 0x53, 0x1A, 0x05], disp_off: 2, target_rva: 0x0840_634C, stage: BB_L1 },
    // `mov r13d, dword ptr [rip + 0x51a4c38]` -> `title+0x840635c`
    BuildBRipSite { rva: 0x0326_171D, orig: &[0x44, 0x8B, 0x2D, 0x38, 0x4C, 0x1A, 0x05], disp_off: 3, target_rva: 0x0840_635C, stage: BB_L2 },
    // `mov rax, qword ptr [rip + 0x51bef3b]` -> `title+0x84207b0`
    BuildBRipSite { rva: 0x0326_186E, orig: &[0x48, 0x8B, 0x05, 0x3B, 0xEF, 0x1B, 0x05], disp_off: 3, target_rva: 0x0842_07B0, stage: BB_L3 },
    // `mov rax, qword ptr [rip + 0x51abf27]` -> `title+0x840dac0`
    BuildBRipSite { rva: 0x0326_1B92, orig: &[0x48, 0x8B, 0x05, 0x27, 0xBF, 0x1A, 0x05], disp_off: 3, target_rva: 0x0840_DAC0, stage: BB_L4 },
    // `cmp byte ptr [rip + 0x51abbfa], 0x0` -> `title+0x840d8e3`
    BuildBRipSite { rva: 0x0326_1CE2, orig: &[0x80, 0x3D, 0xFA, 0xBB, 0x1A, 0x05, 0x00], disp_off: 2, target_rva: 0x0840_D8E3, stage: BB_L5 },
];

const BUILD_B_VTBL_SITES: [BuildBVtblSite; 4] = [
    // `call qword ptr [rax + 0x2e8]`
    BuildBVtblSite { rva: 0x0326_1864, orig: &[0xFF, 0x90, 0xE8, 0x02, 0x00, 0x00], enter_stage: BB_2E8, after_stage: BB_L2 },
    // `call qword ptr [r10 + 0x2e0]` (BLAS, flag=1)
    BuildBVtblSite { rva: 0x0326_1B0A, orig: &[0x41, 0xFF, 0x92, 0xE0, 0x02, 0x00, 0x00], enter_stage: BB_2E0_BLAS, after_stage: BB_L3 },
    // `call qword ptr [rax + 0x2f0]` (rehydrate)
    BuildBVtblSite { rva: 0x0326_1B32, orig: &[0xFF, 0x90, 0xF0, 0x02, 0x00, 0x00], enter_stage: BB_2F0, after_stage: BB_L3 },
    // `call qword ptr [r11 + 0x2e0]` (TLAS, flag=0)
    BuildBVtblSite { rva: 0x0326_1B87, orig: &[0x41, 0xFF, 0x93, 0xE0, 0x02, 0x00, 0x00], enter_stage: BB_2E0_TLAS, after_stage: BB_L3 },
];

static BUILD_B_PROF_HOOKED: AtomicBool = AtomicBool::new(false);
static BUILD_B_PROF_CALLS: AtomicU64 = AtomicU64::new(0);
static BUILD_B_STAGE_TSC: [AtomicU64; BB_STAGE_COUNT] = [const { AtomicU64::new(0) }; BB_STAGE_COUNT];

struct BuildBProfTls {
    active: bool,
    stage: u8,
    t0: u64,
    #[cfg(feature = "tracy")]
    zone: Option<larp_tracy::Zone>,
}

impl Default for BuildBProfTls {
    fn default() -> Self {
        Self {
            active: false,
            stage: BB_PRE,
            t0: 0,
            #[cfg(feature = "tracy")]
            zone: None,
        }
    }
}

thread_local! {
    static BUILD_B_PROF_TLS: std::cell::RefCell<BuildBProfTls> = std::cell::RefCell::new(BuildBProfTls::default());
}

#[cfg(feature = "tracy")]
#[inline]
fn open_build_b_zone(stage: u8) -> Option<larp_tracy::Zone> {
    Some(match stage {
        BB_PRE => larp_tracy::zone!("build_b: pre"),
        BB_L1 => larp_tracy::zone!("build_b: loop1"),
        BB_L2 => larp_tracy::zone!("build_b: loop2"),
        BB_2E8 => larp_tracy::zone!("build_b: vtbl+0x2E8"),
        BB_L3 => larp_tracy::zone!("build_b: loop3"),
        BB_2E0_BLAS => larp_tracy::zone!("build_b: vtbl+0x2E0 BLAS"),
        BB_2F0 => larp_tracy::zone!("build_b: vtbl+0x2F0 rehyd"),
        BB_2E0_TLAS => larp_tracy::zone!("build_b: vtbl+0x2E0 TLAS"),
        BB_L4 => larp_tracy::zone!("build_b: loop4"),
        BB_L5 => larp_tracy::zone!("build_b: loop5"),
        _ => return None,
    })
}

#[inline]
pub(crate) fn build_b_prof_begin() {
    if !BUILD_B_PROF_HOOKED.load(Ordering::Relaxed) {
        return;
    }
    let want_tsc = crate::subrender_lpt::p78_profile_enabled();
    BUILD_B_PROF_TLS.with(|cell| {
        if let Ok(mut st) = cell.try_borrow_mut() {
            st.active = true;
            st.stage = BB_PRE;
            st.t0 = if want_tsc { crate::subrender_order::rdtsc_now() } else { 0 };
            #[cfg(feature = "tracy")]
            {
                st.zone = None;
                st.zone = open_build_b_zone(BB_PRE);
            }
        }
    });
}

pub(crate) extern "win64" fn build_b_prof_stage(next: u8) {
    if (next as usize) >= BB_STAGE_COUNT {
        return;
    }
    let want_tsc = crate::subrender_lpt::p78_profile_enabled();
    BUILD_B_PROF_TLS.with(|cell| {
        if let Ok(mut st) = cell.try_borrow_mut() {
            if !st.active || st.stage == next {
                return;
            }
            if want_tsc {
                let now = crate::subrender_order::rdtsc_now();
                BUILD_B_STAGE_TSC[st.stage as usize].fetch_add(now.wrapping_sub(st.t0), Ordering::Relaxed);
                st.t0 = now;
            }
            st.stage = next;
            #[cfg(feature = "tracy")]
            {
                st.zone = None;
                st.zone = open_build_b_zone(next);
            }
        }
    });
}

#[inline]
pub(crate) fn build_b_prof_end() {
    if !BUILD_B_PROF_HOOKED.load(Ordering::Relaxed) {
        return;
    }
    let want_tsc = crate::subrender_lpt::p78_profile_enabled();
    BUILD_B_PROF_TLS.with(|cell| {
        if let Ok(mut st) = cell.try_borrow_mut() {
            if !st.active {
                return;
            }
            st.active = false;
            if want_tsc {
                let now = crate::subrender_order::rdtsc_now();
                BUILD_B_STAGE_TSC[st.stage as usize].fetch_add(now.wrapping_sub(st.t0), Ordering::Relaxed);
                BUILD_B_PROF_CALLS.fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "tracy")]
            {
                st.zone = None;
            }
        }
    });
}

/// Formats cumulative per-stage `build_b` averages in ms per frame (`frames`
/// denominator matching `subrender_lpt::log_p78_breakdown_if_due`).
pub(crate) fn build_b_prof_summary(frames: f64) -> Option<String> {
    if frames <= 0.0 || BUILD_B_PROF_CALLS.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let us_per_gtick = crate::subrender_order::tsc_delta_us(1_000_000_000).max(1) as f64;
    let ms = |idx: usize| -> f64 {
        let ticks = BUILD_B_STAGE_TSC[idx].load(Ordering::Relaxed) as f64;
        (ticks * us_per_gtick / 1e12) / frames
    };
    let mut ind_batches = 0u64;
    let mut ind_items = 0u64;
    let mut ind_fallbacks = 0u64;
    let mut default_ind_calls = 0u64;
    let mut multislice_batches = 0u64;
    let mut zero_stall_copies = 0u64;
    let mut delta_patched = 0u64;
    let mut delta_skipped = 0u64;
    let mut verify_mismatches = 0u64;
    // SAFETY: valid local stack pointers for cumulative atomic counters.
    unsafe {
        larp_rt_build_b_indirect_stats(
            &mut ind_batches,
            &mut ind_items,
            &mut ind_fallbacks,
            &mut default_ind_calls,
            &mut multislice_batches,
            &mut zero_stall_copies,
        );
        larp_rt_p78_delta_stats(&mut delta_patched, &mut delta_skipped, &mut verify_mismatches);
    };
    Some(format!(
        "pre={:.2} l1={:.2} l2={:.2} 2e8={:.2} l3={:.2} 2e0b={:.2} 2f0={:.2} 2e0t={:.2} l4={:.2} l5={:.2} rt_build_indirect_batches={ind_batches} rt_build_indirect_items={ind_items} rt_build_indirect_fallbacks={ind_fallbacks} rt_build_b_default_indirect_calls={default_ind_calls} rt_build_b_multislice_batches={multislice_batches} rt_build_b_zero_stall_copies={zero_stall_copies} p78_delta_patched={delta_patched} p78_delta_skipped={delta_skipped} p78_verify_mismatches={verify_mismatches}",
        ms(BB_PRE as usize),
        ms(BB_L1 as usize),
        ms(BB_L2 as usize),
        ms(BB_2E8 as usize),
        ms(BB_L3 as usize),
        ms(BB_2E0_BLAS as usize),
        ms(BB_2F0 as usize),
        ms(BB_2E0_TLAS as usize),
        ms(BB_L4 as usize),
        ms(BB_L5 as usize),
    ))
}

fn emit_build_b_probe_call(buf: &mut Vec<u8>, stage: u8, probe_addr: usize) {
    // Save all volatile GPRs + RFLAGS (8 qwords = 64 B) + 32 B shadow space -> keeps 16 B alignment.
    buf.extend_from_slice(&[
        0x50, 0x51, 0x52, // push rax, rcx, rdx
        0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, // push r8..r11
        0x9C, // pushfq
        0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
        0xB9, // mov ecx, imm32
    ]);
    buf.extend_from_slice(&u32::from(stage).to_le_bytes());
    buf.extend_from_slice(&[0x48, 0xB8]); // mov rax, imm64
    buf.extend_from_slice(&(probe_addr as u64).to_le_bytes());
    buf.extend_from_slice(&[
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
        0x9D, // popfq
        0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, // pop r11..r8
        0x5A, 0x59, 0x58, // pop rdx, rcx, rax
    ]);
}

fn emit_rel32_jmp(buf: &mut Vec<u8>, stub_base: usize, target: usize) -> Result<(), &'static str> {
    let from = stub_base + buf.len();
    let jmp = larp_recomp::rel32_jump(from, target).ok_or("build_b stub jmp out of rel32 range")?;
    buf.extend_from_slice(&jmp);
    Ok(())
}

fn build_b_emit_all_stubs(
    base: usize,
    stub_base: usize,
    probe_addr: usize,
    buf: &mut Vec<u8>,
    patches: &mut Vec<(usize, Vec<u8>)>,
) -> Result<(), &'static str> {
    for site in &BUILD_B_RIP_SITES {
        while !buf.len().is_multiple_of(16) {
            buf.push(0xCC);
        }
        let stub_va = stub_base + buf.len();
        let site_va = base + site.rva;
        let jmp = larp_recomp::rel32_jump(site_va, stub_va).ok_or("build_b site jmp out of rel32 range")?;
        let mut patch = jmp.to_vec();
        patch.resize(site.orig.len(), 0x90);
        patches.push((site_va, patch));

        emit_build_b_probe_call(buf, site.stage, probe_addr);
        let ins_start = buf.len();
        buf.extend_from_slice(site.orig);
        let next_rip = stub_base + buf.len();
        let target_va = base + site.target_rva;
        let disp = i32::try_from((target_va as i128) - (next_rip as i128))
            .map_err(|_| "build_b RIP operand out of rel32 range")?;
        buf[ins_start + site.disp_off..ins_start + site.disp_off + 4].copy_from_slice(&disp.to_le_bytes());
        emit_rel32_jmp(buf, stub_base, site_va + site.orig.len())?;
    }
    for site in &BUILD_B_VTBL_SITES {
        while !buf.len().is_multiple_of(16) {
            buf.push(0xCC);
        }
        let stub_va = stub_base + buf.len();
        let site_va = base + site.rva;
        let jmp = larp_recomp::rel32_jump(site_va, stub_va).ok_or("build_b vtbl site jmp out of rel32 range")?;
        let mut patch = jmp.to_vec();
        patch.resize(site.orig.len(), 0x90);
        patches.push((site_va, patch));

        emit_build_b_probe_call(buf, site.enter_stage, probe_addr);
        // Execute the exact indirect `call [reg + disp32]` with original `rsp` intact.
        buf.extend_from_slice(site.orig);
        emit_build_b_probe_call(buf, site.after_stage, probe_addr);
        emit_rel32_jmp(buf, stub_base, site_va + site.orig.len())?;
    }
    if buf.len() > BUILD_B_STUB_BYTES {
        return Err("build_b profiling stubs exceeded slab");
    }
    Ok(())
}

fn install_build_b_recomp_and_prof(blake3_hex: &str, base: usize) {
    // SAFETY: pre-launch single-threaded init before `spawn_main`.
    let recomp_active = unsafe { larp_recomp::rt_build::install(blake3_hex, base) };
    if recomp_active {
        // Wire 4-slot ping-pong `D3D12_HEAP_TYPE_DEFAULT` VRAM ExecuteIndirect batching for
        // Loop 1 & Loop 5 (`NS3-4.2`, `rt::build_b`; kill-switch `LARP_RT_BUILD_INDIRECT=0`).
        extern "C" fn batch_cb(
            cmd_list: *mut u8,
            title_pso: usize,
            title_ridx: u32,
            num_consts: u32,
            items: *const larp_recomp::rt_build::RtBuildDispatchItem,
            count: usize,
        ) -> u32 {
            // SAFETY: `larp_recomp::rt_build` passes verified live pointers and `count` items.
            unsafe {
                larp_rt_build_b_dispatch_batch(
                    cmd_list,
                    title_pso,
                    title_ridx,
                    num_consts,
                    items,
                    count,
                )
            }
        }
        larp_recomp::rt_build::set_batch_dispatch_cb(Some(batch_cb));
    }
    // W11C-10d (`58-lmb-biscuit 6b63303`, Utkarsh Mahajan): stamp exact `ebx * 64`
    // written byte range into the RT instance-ring unlock struct at `+0x758DB`.
    let _ = unsafe { larp_recomp::rt_ring::install(blake3_hex, base) };
    let want_prof = cfg!(feature = "tracy") || crate::subrender_lpt::p78_profile_enabled();
    // Gate interior `build_b` profiling trampolines strictly on profiling/Tracy so
    // default Release AND verify-only runs (`LARP_P78_DELTA_VERIFY=1`) pay zero hook tax.
    if !want_prof {
        return;
    }
    if recomp_active {
        larp_recomp::rt_build::set_stage_probe(Some(build_b_prof_stage));
        BUILD_B_PROF_HOOKED.store(true, Ordering::Release);
        tracing::info!("p78_parallel: attached build_b sub-loop stage probe to native rt_build");
        return;
    }
    let bytes_ok = unsafe {
        BUILD_B_RIP_SITES
            .iter()
            .all(|s| std::slice::from_raw_parts((base + s.rva) as *const u8, s.orig.len()) == s.orig)
            && BUILD_B_VTBL_SITES
                .iter()
                .all(|s| std::slice::from_raw_parts((base + s.rva) as *const u8, s.orig.len()) == s.orig)
    };
    if !bytes_ok {
        tracing::warn!("p78_parallel: build_b sub-loop probe byte mismatch, skipping interior hooks");
        return;
    }
    let Some(stub_base) = larp_loader::alloc_from_stub_slab(BUILD_B_STUB_BYTES, 64) else {
        tracing::warn!("p78_parallel: no stub_slab room for build_b sub-loop probe");
        return;
    };
    let mut buf = Vec::with_capacity(BUILD_B_STUB_BYTES);
    let mut patches = Vec::with_capacity(BUILD_B_RIP_SITES.len() + BUILD_B_VTBL_SITES.len());
    if let Err(why) = build_b_emit_all_stubs(base, stub_base, build_b_prof_stage as *const () as usize, &mut buf, &mut patches) {
        tracing::warn!(why, "p78_parallel: build_b sub-loop probe emission failed");
        return;
    }
    let span_start = base + BUILD_B_RIP_SITES[0].rva;
    let span_end = base + BUILD_B_RIP_SITES[BUILD_B_RIP_SITES.len() - 1].rva
        + BUILD_B_RIP_SITES[BUILD_B_RIP_SITES.len() - 1].orig.len();
    let span_len = span_end - span_start;
    unsafe {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), stub_base as *mut u8, buf.len());
        FlushInstructionCache(GetCurrentProcess(), stub_base as *const c_void, buf.len());
        let mut old = 0u32;
        if !larp_loader::protect_for_patch(
            span_start,
            span_len,
            windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE,
            &mut old,
        ) {
            tracing::warn!("p78_parallel: protect_for_patch failed for build_b probe span");
            return;
        }
        for (site_va, patch) in &patches {
            std::ptr::copy_nonoverlapping(patch.as_ptr(), *site_va as *mut u8, patch.len());
        }
        larp_loader::restore_after_patch(span_start, span_len, old);
        FlushInstructionCache(GetCurrentProcess(), span_start as *const c_void, span_len);
    }
    BUILD_B_PROF_HOOKED.store(true, Ordering::Release);
    tracing::info!(
        sites = patches.len(),
        stub_bytes = buf.len(),
        "p78_parallel: installed build_b (title+0x3260DB0) sub-loop profiling hooks"
    );
}

// ---------------------------------------------------------------------------
// `V6-E4` Phase 2: Opt-in Upstream SoA Frustum/Delta Tap (`LARP_RT_UPSTREAM_SOA=0|1`)
// and Serial-vs-SoA Parity Verification Tap (`LARP_RT_SOA_VERIFY=0|1`).
//
// Zero fabricated guest struct offsets:
// - Camera matrix / near / far / FOV / aspect come from `larp_game::hooks::Viewports`
//   (the exact verified retail 1.0.2.1 viewport table used by `hooks.rs` / `dlssfg`).
// - Bucket counters (`n0=+0x9C`, `n1=+0xAC`) and staging cursors (`d918`, `647e`, `644c`)
//   come from the verified `p78_parallel` hook sites above.
// - Matches `crates/larp-gpu/src/rt/scene_graph.rs` C ABI byte-for-byte.

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct RawGuestInstDesc([u32; 16]);

unsafe extern "C" {
    fn larp_rt_soa_upstream_enabled() -> u32;
    fn larp_rt_soa_verify_enabled() -> u32;
    fn larp_rt_p78_delta_verify_enabled() -> u32;
    fn larp_rt_p78_delta_stats(
        out_patched: *mut u64,
        out_skipped: *mut u64,
        out_verify_mismatches: *mut u64,
    );
    fn larp_rt_soa_submit_mutations(
        ptr: *const UpstreamEntityMutation,
        len: usize,
        frame_epoch: u64,
    );
    fn larp_rt_soa_set_frustum(frustum: *const UpstreamFrustumState);
    fn larp_rt_soa_verify_serial(frame_epoch: u64, serial_count: u32, serial_hash: u64);
    fn larp_rt_soa_set_snapshot_tap(
        cb: Option<extern "C" fn(*const RawGuestInstDesc, usize, u64)>,
    );
    fn larp_rt_soa_set_delta_tap(
        cb: Option<extern "C" fn(u64, u64, usize, u64, u64)>,
    );
    fn larp_rt_soa_instance_set_hash(
        ptr: *const RawGuestInstDesc,
        len: usize,
        out_count: *mut u32,
        out_hash: *mut u64,
    );
    fn larp_rt_build_b_dispatch_batch(
        cmd_list: *mut u8,
        title_pso: usize,
        title_ridx: u32,
        num_consts: u32,
        items: *const larp_recomp::rt_build::RtBuildDispatchItem,
        count: usize,
    ) -> u32;
    fn larp_rt_build_b_indirect_stats(
        out_batches: *mut u64,
        out_items: *mut u64,
        out_fallbacks: *mut u64,
        out_default_calls: *mut u64,
        out_multislice_batches: *mut u64,
        out_zero_stall_copies: *mut u64,
    );
}

const UPSTREAM_MUT_SPAWN: u32 = 0;
const UPSTREAM_MUT_UPDATE_TRANSFORM: u32 = 1;
const UPSTREAM_MUT_UPDATE_LOD_BLAS: u32 = 2;
const UPSTREAM_MUT_DESTROY_BY_KEY: u32 = 4;

const UPSTREAM_LOD_HAS_ID_MASK: u32 = 1 << 0;
const UPSTREAM_LOD_HAS_FLAGS_SBT: u32 = 1 << 1;
const UPSTREAM_LOD_HAS_COPY_OFFSET: u32 = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct UpstreamEntityMutation {
    kind: u32,
    update_mask: u32,
    entity_key: u64,
    aabb_min: [f32; 3],
    _pad1: f32,
    aabb_max: [f32; 3],
    _pad2: f32,
    row0: [f32; 4],
    row1: [f32; 4],
    row2: [f32; 4],
    blas_gpu_va: u64,
    instance_id_mask: u32,
    flags_sbt: u32,
    copy_offset: u32,
    _pad3: u32,
    frame_epoch: u64,
}

const _: () = assert!(std::mem::size_of::<UpstreamEntityMutation>() == 128);
const _: () = assert!(std::mem::align_of::<UpstreamEntityMutation>() == 8);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, entity_key) == 8);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, aabb_min) == 16);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, aabb_max) == 32);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, row0) == 48);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, blas_gpu_va) == 96);
const _: () = assert!(std::mem::offset_of!(UpstreamEntityMutation, frame_epoch) == 120);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct UpstreamFrustumState {
    valid: u32,
    _pad: u32,
    frame_epoch: u64,
    planes: [[f32; 4]; 6],
    cam_pos: [f32; 3],
    max_dist: f32,
}

const _: () = assert!(std::mem::size_of::<UpstreamFrustumState>() == 128);
const _: () = assert!(std::mem::align_of::<UpstreamFrustumState>() == 8);
const _: () = assert!(std::mem::offset_of!(UpstreamFrustumState, planes) == 16);
const _: () = assert!(std::mem::offset_of!(UpstreamFrustumState, cam_pos) == 112);
const _: () = assert!(std::mem::offset_of!(UpstreamFrustumState, max_dist) == 124);

static UPSTREAM_SOA_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static UPSTREAM_BYPASS_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static SOA_VERIFY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static P78_DELTA_VERIFY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static UPSTREAM_VIEWPORTS: OnceLock<larp_game::hooks::Viewports> = OnceLock::new();
static UPSTREAM_FRAME_EPOCH: AtomicU64 = AtomicU64::new(0);

// `FN2-GFX.5` Part A Stage 0 counters for opt-in `LARP_P78_UPSTREAM_BYPASS=1` (default OFF).
//
// Soundness proof (`PAYLOAD_REPLAY_VERIFIED = false`):
// `title+0x3261FD0(bucket)` mutates far more than the 4 staging cursor integers in
// `UpstreamBypassCursors`:
//   1. Backing staging arrays for `d918` (material staging), `647e`, `644c`, and `dc54`
//      (72-byte staging array) — base pointer RVAs & element strides are not yet verified
//      in this repo.
//   2. `title+0x840DCB0` (`cap` at `0x0840_DCA8`, `len` at `0x0840_DCAC`, grown by `title+0x5D425E0`),
//      written by `title+0x0291A00` and read by `title+0x4E93BD0` — pointer-vs-inline layout and
//      element stride are not yet verified in this repo (so blind memcpy is unsafe).
//   3. Forwarded instances in `bucket+0x38` (`+0x24`, `+0x10C`) and `b0->+0xE0 == b1`
//      (`+0x110` in `R_H1`) via `FN_BUCKET_APPEND` (`title+0x4E93BD0`).
//   4. Shared SwissTable A (`title+0x840D870`), SwissTable B (`title+0x840D850`), `title+0x840647A`,
//      `title+0x840647C`, `title+0x840D894`, `title+0x840DB10`, `title+0x840634C`, and `title+0x840635C`.
// Until full backing-payload replay is proven from verified retail 1.0.2.1 RVAs,
// `try_replay_staging_cursors` fails closed so `LARP_P78_UPSTREAM_BYPASS=1` runs purely
// as an exact Stage 0 shadow-telemetry / parity probe without skipping `title+0x3261FD0`.
const PAYLOAD_REPLAY_VERIFIED: bool = false;

static P78_BYPASS_HITS: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_VERIFY_HITS: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_VERIFY_OK: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_MISSES: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_SAVED_US: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_VERIFY_SAVED_US: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_DCB0_REFUSED: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_DCB0_DELTA_SUM: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_DCB0_DELTA_MAX: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_DCB0_BY_B: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static P78_BYPASS_MISS_BY_B: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static P78_BYPASS_SIDE_MUTS_OBS: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_WOULD_HIT_IGN_PRE: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_WOULD_HIT_IGN_MUTS: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_LAST_MUT_MAX: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_DELTA_TAP_CALLS: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_LAST_LOG: AtomicU64 = AtomicU64::new(0);
static P78_BYPASS_WARNED: AtomicU32 = AtomicU32::new(0);

const MISS_REASON_COUNT: usize = 10;
static P78_BYPASS_MISS_REASONS: [AtomicU64; MISS_REASON_COUNT] =
    [const { AtomicU64::new(0) }; MISS_REASON_COUNT];

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BypassMissReason {
    NoFrustum = 0,
    SnapEmpty = 1,
    Mutated = 2,
    KeyNew = 3,
    Frustum = 4,
    Entity = 5,
    Tlas = 6,
    BucketCount = 7,
    PreCursor = 8,
    PayloadUnverified = 9,
}

#[inline]
fn record_bypass_miss(bidx: usize, reason: BypassMissReason) {
    P78_BYPASS_MISSES.fetch_add(1, Ordering::Relaxed);
    P78_BYPASS_MISS_REASONS[reason as usize].fetch_add(1, Ordering::Relaxed);
    P78_BYPASS_MISS_BY_B[bidx.min(3)].fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn record_last_mut_stat(mut_count: u64) {
    let mut prev = P78_BYPASS_LAST_MUT_MAX.load(Ordering::Relaxed);
    while mut_count > prev {
        match P78_BYPASS_LAST_MUT_MAX.compare_exchange_weak(
            prev,
            mut_count,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => prev = actual,
        }
    }
}

#[inline]
fn record_dcb0_delta_stat(bidx: usize, delta: u32) {
    let d = u64::from(delta);
    P78_BYPASS_DCB0_REFUSED.fetch_add(1, Ordering::Relaxed);
    P78_BYPASS_DCB0_DELTA_SUM.fetch_add(d, Ordering::Relaxed);
    P78_BYPASS_DCB0_BY_B[bidx.min(3)].fetch_add(1, Ordering::Relaxed);
    let mut prev = P78_BYPASS_DCB0_DELTA_MAX.load(Ordering::Relaxed);
    while d > prev {
        match P78_BYPASS_DCB0_DELTA_MAX.compare_exchange_weak(
            prev,
            d,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => prev = actual,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UpstreamSnapshotMeta {
    frame_epoch: u64,
    snapshot_count: u64,
    snapshot_hash: u64,
    tlas_dest_key: u64,
    last_mut_count: u64,
}

static UPSTREAM_SNAPSHOT_META: std::sync::Mutex<UpstreamSnapshotMeta> =
    std::sync::Mutex::new(UpstreamSnapshotMeta {
        frame_epoch: 0,
        snapshot_count: 0,
        snapshot_hash: 0,
        tlas_dest_key: 0,
        last_mut_count: u64::MAX,
    });

#[inline]
fn publish_upstream_meta(meta: UpstreamSnapshotMeta) {
    *UPSTREAM_SNAPSHOT_META
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = meta;
}

#[inline]
fn upstream_bypass_enabled() -> bool {
    match UPSTREAM_BYPASS_MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = matches!(
                std::env::var("LARP_P78_UPSTREAM_BYPASS")
                    .ok()
                    .map(|v| v.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("1" | "on" | "true" | "yes")
            );
            UPSTREAM_BYPASS_MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            if on {
                register_upstream_bypass_exit_log();
                tracing::info!(
                    payload_replay_verified = PAYLOAD_REPLAY_VERIFIED,
                    "p78_parallel: LARP_P78_UPSTREAM_BYPASS=1 enabled (shadow-verify telemetry; fail-closed until staging/dcb0 payload RVAs are verified)"
                );
            }
            on
        }
    }
}

fn register_upstream_bypass_exit_log() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        unsafe extern "C" {
            fn atexit(func: extern "C" fn()) -> std::ffi::c_int;
        }
        extern "C" fn log_at_exit() {
            log_upstream_bypass_stage0();
        }
        unsafe {
            let _ = atexit(log_at_exit);
        }
    });
}

fn log_upstream_bypass_stage0() {
    let hits = P78_BYPASS_HITS.load(Ordering::Relaxed);
    let verify_hits = P78_BYPASS_VERIFY_HITS.load(Ordering::Relaxed);
    let verify_ok = P78_BYPASS_VERIFY_OK.load(Ordering::Relaxed);
    let misses = P78_BYPASS_MISSES.load(Ordering::Relaxed);
    let mismatches = P78_BYPASS_VERIFY_MISMATCHES.load(Ordering::Relaxed);
    let saved_us = P78_BYPASS_SAVED_US.load(Ordering::Relaxed);
    let verify_saved_us = P78_BYPASS_VERIFY_SAVED_US.load(Ordering::Relaxed);
    let dcb0_refused = P78_BYPASS_DCB0_REFUSED.load(Ordering::Relaxed);
    let dcb0_sum = P78_BYPASS_DCB0_DELTA_SUM.load(Ordering::Relaxed);
    let dcb0_max = P78_BYPASS_DCB0_DELTA_MAX.load(Ordering::Relaxed);
    let side_muts = P78_BYPASS_SIDE_MUTS_OBS.load(Ordering::Relaxed);
    let ign_pre = P78_BYPASS_WOULD_HIT_IGN_PRE.load(Ordering::Relaxed);
    let ign_muts = P78_BYPASS_WOULD_HIT_IGN_MUTS.load(Ordering::Relaxed);
    let mut_max = P78_BYPASS_LAST_MUT_MAX.load(Ordering::Relaxed);
    let delta_taps = P78_BYPASS_DELTA_TAP_CALLS.load(Ordering::Relaxed);
    if hits > 0 || verify_hits > 0 || misses > 0 || mismatches > 0 || dcb0_refused > 0 {
        let mr = |r: BypassMissReason| P78_BYPASS_MISS_REASONS[r as usize].load(Ordering::Relaxed);
        tracing::info!(
            "p78_upstream_bypass: p78_upstream_bypass_hits={hits} p78_upstream_bypass_verify_hits={verify_hits} p78_upstream_bypass_verify_ok={verify_ok} p78_upstream_bypass_misses={misses} p78_upstream_bypass_verify_mismatches={mismatches} p78_upstream_bypass_saved_us={saved_us} p78_upstream_bypass_verify_saved_us={verify_saved_us} p78_upstream_bypass_dcb0_refused={dcb0_refused} dcb0_sum={dcb0_sum} dcb0_max={dcb0_max} dcb0_b={}/{}/{}/{} miss_b={}/{}/{}/{} miss_no_frustum={} miss_snap_empty={} miss_mutated={} miss_key_new={} miss_frustum={} miss_entity={} miss_tlas={} miss_bucket={} miss_pre={} miss_payload_unverified={} would_hit_ign_pre={ign_pre} would_hit_ign_muts={ign_muts} last_mut_max={mut_max} side_muts_obs={side_muts} delta_taps={delta_taps}",
            P78_BYPASS_DCB0_BY_B[0].load(Ordering::Relaxed),
            P78_BYPASS_DCB0_BY_B[1].load(Ordering::Relaxed),
            P78_BYPASS_DCB0_BY_B[2].load(Ordering::Relaxed),
            P78_BYPASS_DCB0_BY_B[3].load(Ordering::Relaxed),
            P78_BYPASS_MISS_BY_B[0].load(Ordering::Relaxed),
            P78_BYPASS_MISS_BY_B[1].load(Ordering::Relaxed),
            P78_BYPASS_MISS_BY_B[2].load(Ordering::Relaxed),
            P78_BYPASS_MISS_BY_B[3].load(Ordering::Relaxed),
            mr(BypassMissReason::NoFrustum),
            mr(BypassMissReason::SnapEmpty),
            mr(BypassMissReason::Mutated),
            mr(BypassMissReason::KeyNew),
            mr(BypassMissReason::Frustum),
            mr(BypassMissReason::Entity),
            mr(BypassMissReason::Tlas),
            mr(BypassMissReason::BucketCount),
            mr(BypassMissReason::PreCursor),
            mr(BypassMissReason::PayloadUnverified),
        );
    }
}

#[inline]
fn maybe_log_upstream_bypass() {
    let total = P78_BYPASS_HITS
        .load(Ordering::Relaxed)
        .saturating_add(P78_BYPASS_VERIFY_HITS.load(Ordering::Relaxed))
        .saturating_add(P78_BYPASS_MISSES.load(Ordering::Relaxed));
    let last = P78_BYPASS_LAST_LOG.load(Ordering::Relaxed);
    if total >= last.saturating_add(240)
        && P78_BYPASS_LAST_LOG
            .compare_exchange(last, total, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        log_upstream_bypass_stage0();
    }
}

#[inline]
fn snapshot_upstream_meta() -> UpstreamSnapshotMeta {
    *UPSTREAM_SNAPSHOT_META
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn hash_mix_u64(h: u64, v: u64) -> u64 {
    let mut x = h ^ v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 27)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UpstreamBypassCursors {
    d918: u16,
    c647e: u16,
    c644c: u32,
    dc54: u32,
    dcb0_len: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UpstreamBypassDeltas {
    d918: u16,
    c647e: u16,
    c644c: u32,
    dc54: u32,
    dcb0_len: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UpstreamSideCursors {
    out_inst: u32,
    c647a: u16,
    c647c: u16,
    d894: u32,
    c634c: u32,
    c635c: u32,
    db10: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UpstreamSideDeltas {
    out_inst: u32,
    c647a: u16,
    c647c: u16,
    d894: u32,
    c634c: u32,
    c635c: u32,
    db10: u64,
}

impl UpstreamSideDeltas {
    #[inline]
    fn from_pre_post(pre: UpstreamSideCursors, post: UpstreamSideCursors) -> Self {
        Self {
            out_inst: post.out_inst.wrapping_sub(pre.out_inst),
            c647a: post.c647a.wrapping_sub(pre.c647a),
            c647c: post.c647c.wrapping_sub(pre.c647c),
            d894: post.d894.wrapping_sub(pre.d894),
            c634c: post.c634c.wrapping_sub(pre.c634c),
            c635c: post.c635c.wrapping_sub(pre.c635c),
            db10: post.db10.wrapping_sub(pre.db10),
        }
    }

    #[inline]
    fn any_nonzero(self) -> bool {
        self.out_inst != 0
            || self.c647a != 0
            || self.c647c != 0
            || self.d894 != 0
            || self.c634c != 0
            || self.c635c != 0
            || self.db10 != 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UpstreamBypassKey {
    bidx: usize,
    bucket_ptr: usize,
    n0: u32,
    n1: u32,
    pre: UpstreamBypassCursors,
    frustum_hash: u64,
    entity_hash: u64,
    tlas_dest_key: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UpstreamBypassEntry {
    key: UpstreamBypassKey,
    deltas: UpstreamBypassDeltas,
    side_deltas: UpstreamSideDeltas,
    ret_val: u64,
    last_exec_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BypassDecision {
    Hit(UpstreamBypassEntry),
    VerifyHit(UpstreamBypassEntry),
    Miss,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BypassEval {
    decision: BypassDecision,
    miss_reason: Option<BypassMissReason>,
    would_hit_ignoring_pre: bool,
    would_hit_ignoring_muts: bool,
}

/// Per-bucket (`bidx = 0..4`) retained cursor-delta cache & Stage 0 telemetry probe
/// for opt-in `LARP_P78_UPSTREAM_BYPASS=1`. Fails closed whenever `dcb0_len` grows,
/// any mutation occurred, the frustum/entity/TLAS fingerprint changed, or any cursor
/// delta overflows; actual skipping is additionally gated on `PAYLOAD_REPLAY_VERIFIED`.
#[derive(Default)]
struct UpstreamBypassCache {
    slots: [Option<UpstreamBypassEntry>; 4],
}

impl UpstreamBypassCache {
    #[inline]
    fn core_key_matches(a: UpstreamBypassKey, b: UpstreamBypassKey) -> bool {
        a.bidx == b.bidx
            && a.bucket_ptr == b.bucket_ptr
            && a.n0 == b.n0
            && a.n1 == b.n1
            && a.frustum_hash == b.frustum_hash
            && a.entity_hash == b.entity_hash
            && a.tlas_dest_key == b.tlas_dest_key
    }

    fn evaluate_detailed(
        &self,
        key: UpstreamBypassKey,
        snapshot_count: u64,
        last_mut_count: u64,
        verify_on: bool,
    ) -> BypassEval {
        let slot_entry = self.slots.get(key.bidx).and_then(|s| *s);
        let would_hit_ignoring_muts = slot_entry
            .is_some_and(|e| e.key == key && e.deltas.dcb0_len == 0 && last_mut_count != 0);
        let would_hit_ignoring_pre = slot_entry.is_some_and(|e| {
            e.deltas.dcb0_len == 0
                && snapshot_count > 0
                && last_mut_count == 0
                && Self::core_key_matches(e.key, key)
                && e.key.pre != key.pre
        });
        if snapshot_count == 0 {
            return BypassEval {
                decision: BypassDecision::Miss,
                miss_reason: Some(BypassMissReason::SnapEmpty),
                would_hit_ignoring_pre: false,
                would_hit_ignoring_muts: false,
            };
        }
        if last_mut_count != 0 {
            return BypassEval {
                decision: BypassDecision::Miss,
                miss_reason: Some(BypassMissReason::Mutated),
                would_hit_ignoring_pre: false,
                would_hit_ignoring_muts,
            };
        }
        let Some(entry) = slot_entry else {
            return BypassEval {
                decision: BypassDecision::Miss,
                miss_reason: Some(BypassMissReason::KeyNew),
                would_hit_ignoring_pre: false,
                would_hit_ignoring_muts: false,
            };
        };
        if entry.deltas.dcb0_len != 0 {
            return BypassEval {
                decision: BypassDecision::Miss,
                miss_reason: Some(BypassMissReason::KeyNew),
                would_hit_ignoring_pre: false,
                would_hit_ignoring_muts: false,
            };
        }
        if entry.key != key {
            let reason = if entry.key.frustum_hash != key.frustum_hash {
                BypassMissReason::Frustum
            } else if entry.key.entity_hash != key.entity_hash {
                BypassMissReason::Entity
            } else if entry.key.tlas_dest_key != key.tlas_dest_key {
                BypassMissReason::Tlas
            } else if entry.key.n0 != key.n0
                || entry.key.n1 != key.n1
                || entry.key.bucket_ptr != key.bucket_ptr
            {
                BypassMissReason::BucketCount
            } else {
                BypassMissReason::PreCursor
            };
            return BypassEval {
                decision: BypassDecision::Miss,
                miss_reason: Some(reason),
                would_hit_ignoring_pre,
                would_hit_ignoring_muts: false,
            };
        }
        BypassEval {
            decision: if verify_on {
                BypassDecision::VerifyHit(entry)
            } else {
                BypassDecision::Hit(entry)
            },
            miss_reason: None,
            would_hit_ignoring_pre: false,
            would_hit_ignoring_muts: false,
        }
    }

    #[cfg(test)]
    fn evaluate(
        &self,
        key: UpstreamBypassKey,
        snapshot_count: u64,
        last_mut_count: u64,
        verify_on: bool,
    ) -> BypassDecision {
        self.evaluate_detailed(key, snapshot_count, last_mut_count, verify_on)
            .decision
    }

    fn verify_against(
        &mut self,
        expected: UpstreamBypassEntry,
        actual_deltas: UpstreamBypassDeltas,
        actual_side: UpstreamSideDeltas,
        actual_ret: u64,
        exec_us: u64,
    ) -> bool {
        let ok = expected.deltas == actual_deltas
            && expected.side_deltas == actual_side
            && expected.ret_val == actual_ret;
        if actual_deltas.dcb0_len != 0 {
            self.slots[expected.key.bidx] = None;
        } else {
            self.slots[expected.key.bidx] = Some(UpstreamBypassEntry {
                key: expected.key,
                deltas: actual_deltas,
                side_deltas: actual_side,
                ret_val: actual_ret,
                last_exec_us: exec_us,
            });
        }
        ok
    }

    fn record_miss(
        &mut self,
        key: UpstreamBypassKey,
        deltas: UpstreamBypassDeltas,
        side_deltas: UpstreamSideDeltas,
        ret_val: u64,
        exec_us: u64,
    ) -> bool {
        let slot = match self.slots.get_mut(key.bidx) {
            Some(s) => s,
            None => return false,
        };
        if deltas.dcb0_len != 0 {
            *slot = None;
            return false;
        }
        *slot = Some(UpstreamBypassEntry {
            key,
            deltas,
            side_deltas,
            ret_val,
            last_exec_us: exec_us,
        });
        true
    }
}

thread_local! {
    static UPSTREAM_BYPASS_CACHE: std::cell::RefCell<UpstreamBypassCache> =
        std::cell::RefCell::new(UpstreamBypassCache::default());
}

#[inline]
unsafe fn read_staging_cursors(base: usize) -> UpstreamBypassCursors {
    unsafe {
        UpstreamBypassCursors {
            d918: ((base + BSS_D918) as *const u16).read(),
            c647e: ((base + BSS_647E) as *const u16).read(),
            c644c: ((base + BSS_644C) as *const u32).read(),
            dc54: ((base + BSS_DC54) as *const u32).read(),
            dcb0_len: ((base + BSS_DCB0_LEN) as *const u32).read(),
        }
    }
}

#[inline]
unsafe fn read_side_cursors(base: usize, bucket: usize) -> UpstreamSideCursors {
    unsafe {
        UpstreamSideCursors {
            out_inst: if bucket != 0 {
                ((bucket + 0x24) as *const u32).read()
            } else {
                0
            },
            c647a: ((base + BSS_647A) as *const u16).read(),
            c647c: ((base + BSS_647C) as *const u16).read(),
            d894: ((base + BSS_D894) as *const u32).read(),
            c634c: TitleDb::retail_1_0_2_1()
                .resolve(base, SymbolId::P78Items634c)
                .map_or(0, |a| (a as *const u32).read()),
            c635c: TitleDb::retail_1_0_2_1()
                .resolve(base, SymbolId::P78Items635c)
                .map_or(0, |a| (a as *const u32).read()),
            db10: ((base + BSS_DB10) as *const u64).read(),
        }
    }
}

#[inline]
unsafe fn try_replay_staging_cursors(
    base: usize,
    pre: UpstreamBypassCursors,
    deltas: UpstreamBypassDeltas,
) -> bool {
    if !PAYLOAD_REPLAY_VERIFIED || deltas.dcb0_len != 0 {
        return false;
    }
    let Some(next_d918) = pre.d918.checked_add(deltas.d918) else { return false };
    let Some(next_647e) = pre.c647e.checked_add(deltas.c647e) else { return false };
    let Some(next_644c) = pre.c644c.checked_add(deltas.c644c) else { return false };
    let Some(next_dc54) = pre.dc54.checked_add(deltas.dc54) else { return false };
    unsafe {
        ((base + BSS_D918) as *mut u16).write(next_d918);
        ((base + BSS_647E) as *mut u16).write(next_647e);
        ((base + BSS_644C) as *mut u32).write(next_644c);
        ((base + BSS_DC54) as *mut u32).write(next_dc54);
    }
    true
}

#[inline]
fn frustum_fingerprint(f: &UpstreamFrustumState) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64;
    for plane in &f.planes {
        for &c in plane {
            // Canonicalize -0.0 -> +0.0 before hashing bits.
            let q = if c == 0.0 { 0u32 } else { c.to_bits() };
            h = hash_mix_u64(h, u64::from(q));
        }
    }
    for &c in &f.cam_pos {
        let q = if c == 0.0 { 0u32 } else { c.to_bits() };
        h = hash_mix_u64(h, u64::from(q));
    }
    let md = if f.max_dist == 0.0 { 0u32 } else { f.max_dist.to_bits() };
    hash_mix_u64(h, u64::from(md))
}

#[inline]
fn upstream_soa_enabled() -> bool {
    match UPSTREAM_SOA_MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = unsafe { larp_rt_soa_upstream_enabled() != 0 };
            UPSTREAM_SOA_MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[inline]
fn soa_verify_enabled() -> bool {
    match SOA_VERIFY_MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = unsafe { larp_rt_soa_verify_enabled() != 0 };
            SOA_VERIFY_MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[inline]
fn p78_delta_verify_enabled() -> bool {
    match P78_DELTA_VERIFY_MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = unsafe { larp_rt_p78_delta_verify_enabled() != 0 };
            P78_DELTA_VERIFY_MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[inline]
const fn any_p78_verify_active(soa_verify: bool, delta_verify: bool) -> bool {
    soa_verify || delta_verify
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn make_norm_plane(n: [f32; 3], point: [f32; 3], dist_bias: f32) -> Option<[f32; 4]> {
    let len_sq = dot3(n, n);
    if !(len_sq.is_finite() && len_sq > 1e-10) {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    let nn = [n[0] * inv, n[1] * inv, n[2] * inv];
    let d = -dot3(nn, point) + dist_bias;
    if !(nn[0].is_finite() && nn[1].is_finite() && nn[2].is_finite() && d.is_finite()) {
        return None;
    }
    Some([nn[0], nn[1], nn[2], d])
}

/// Extracts 6 normalized inward-facing frustum planes (`dot(n, p) + d >= 0`) from
/// RAGE's camera-to-world matrix (rows: `right`, `up`, `back`, `pos` per `dlssfg.rs`)
/// and perspective `(near, far, fov_degrees, aspect)`.
fn extract_frustum_from_camera(
    matrix: [[f32; 4]; 4],
    near: f32,
    far: f32,
    fov_degrees: f32,
    aspect: f32,
    frame_epoch: u64,
) -> UpstreamFrustumState {
    let invalid = UpstreamFrustumState {
        valid: 0,
        frame_epoch,
        ..Default::default()
    };
    if !(near.is_finite()
        && far.is_finite()
        && fov_degrees.is_finite()
        && aspect.is_finite()
        && near >= 0.0
        && far > near
        && fov_degrees > 1.0
        && fov_degrees < 179.0
        && aspect > 0.05
        && aspect < 20.0)
    {
        return invalid;
    }
    let right = [matrix[0][0], matrix[0][1], matrix[0][2]];
    let up = [matrix[1][0], matrix[1][1], matrix[1][2]];
    let forward = [-matrix[2][0], -matrix[2][1], -matrix[2][2]];
    let pos = [matrix[3][0], matrix[3][1], matrix[3][2]];
    if !pos.iter().all(|v| v.is_finite()) {
        return invalid;
    }
    let tan_half_y = (fov_degrees.to_radians() * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;
    let Some(p_near) = make_norm_plane(forward, pos, -near) else {
        return invalid;
    };
    let Some(p_far) = make_norm_plane([-forward[0], -forward[1], -forward[2]], pos, far) else {
        return invalid;
    };
    let Some(p_left) = make_norm_plane(
        [
            right[0] + forward[0] * tan_half_x,
            right[1] + forward[1] * tan_half_x,
            right[2] + forward[2] * tan_half_x,
        ],
        pos,
        0.0,
    ) else {
        return invalid;
    };
    let Some(p_right) = make_norm_plane(
        [
            -right[0] + forward[0] * tan_half_x,
            -right[1] + forward[1] * tan_half_x,
            -right[2] + forward[2] * tan_half_x,
        ],
        pos,
        0.0,
    ) else {
        return invalid;
    };
    let Some(p_bottom) = make_norm_plane(
        [
            up[0] + forward[0] * tan_half_y,
            up[1] + forward[1] * tan_half_y,
            up[2] + forward[2] * tan_half_y,
        ],
        pos,
        0.0,
    ) else {
        return invalid;
    };
    let Some(p_top) = make_norm_plane(
        [
            -up[0] + forward[0] * tan_half_y,
            -up[1] + forward[1] * tan_half_y,
            -up[2] + forward[2] * tan_half_y,
        ],
        pos,
        0.0,
    ) else {
        return invalid;
    };
    UpstreamFrustumState {
        valid: 1,
        _pad: 0,
        frame_epoch,
        planes: [p_left, p_right, p_bottom, p_top, p_near, p_far],
        cam_pos: pos,
        max_dist: far,
    }
}

fn read_upstream_frustum(base: usize, frame_epoch: u64) -> Option<UpstreamFrustumState> {
    let v = UPSTREAM_VIEWPORTS.get()?;
    // SAFETY: mirrors `apps/larp/src/hooks.rs::camera()` using the exact verified
    // `larp_game::hooks::Viewports` offsets for retail 1.0.2.1.
    let state = unsafe {
        let block = larp_loader::current_title_tls_block();
        if block == 0 {
            return None;
        }
        let flags = ((block + v.thread_flags) as *const u32).read_unaligned();
        let index =
            ((base + v.index[usize::from(flags & v.thread_mask != 0)]) as *const i32).read_volatile();
        if !(0..16).contains(&index) {
            return None;
        }
        let record = base + v.table + index as usize * v.record;
        let matrix = ((record + v.camera) as *const [[f32; 4]; 4]).read_volatile();
        let [near, far, fov_degrees, aspect] =
            ((record + v.perspective) as *const [f32; 4]).read_volatile();
        extract_frustum_from_camera(matrix, near, far, fov_degrees, aspect, frame_epoch)
    };
    (state.valid != 0).then_some(state)
}

#[allow(clippy::too_many_arguments)]
fn finish_upstream_bucket_exit(
    base: usize,
    bucket: usize,
    bidx: usize,
    total: u32,
    pre: UpstreamBypassCursors,
    pre_side: UpstreamSideCursors,
    ret_val: u64,
    bypass_key: Option<UpstreamBypassKey>,
    verify_expected: Option<UpstreamBypassEntry>,
    miss_counted: bool,
    bypass_t0: u64,
    verify_on: bool,
) {
    let post = unsafe { read_staging_cursors(base) };
    let deltas = UpstreamBypassDeltas {
        d918: post.d918.saturating_sub(pre.d918),
        c647e: post.c647e.saturating_sub(pre.c647e),
        c644c: post.c644c.saturating_sub(pre.c644c),
        dc54: post.dc54.saturating_sub(pre.dc54),
        dcb0_len: post.dcb0_len.saturating_sub(pre.dcb0_len),
    };
    if let Some(key) = bypass_key {
        let side_deltas = UpstreamSideDeltas::from_pre_post(
            pre_side,
            unsafe { read_side_cursors(base, bucket) },
        );
        if side_deltas.any_nonzero() {
            P78_BYPASS_SIDE_MUTS_OBS.fetch_add(1, Ordering::Relaxed);
        }
        let exec_us = u64::from(crate::subrender_order::tsc_delta_us(
            crate::subrender_order::rdtsc_now().wrapping_sub(bypass_t0),
        ));
        if deltas.dcb0_len != 0 {
            record_dcb0_delta_stat(bidx, deltas.dcb0_len);
        }
        if let Some(expected) = verify_expected {
            let ok = UPSTREAM_BYPASS_CACHE.with_borrow_mut(|c| {
                c.verify_against(expected, deltas, side_deltas, ret_val, exec_us)
            });
            if ok {
                if !miss_counted {
                    P78_BYPASS_VERIFY_OK.fetch_add(1, Ordering::Relaxed);
                    P78_BYPASS_VERIFY_SAVED_US.fetch_add(expected.last_exec_us, Ordering::Relaxed);
                }
            } else {
                let n = P78_BYPASS_VERIFY_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
                if P78_BYPASS_WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        bidx,
                        total,
                        exp_d918 = expected.deltas.d918,
                        got_d918 = deltas.d918,
                        exp_647e = expected.deltas.c647e,
                        got_647e = deltas.c647e,
                        exp_644c = expected.deltas.c644c,
                        got_644c = deltas.c644c,
                        exp_dc54 = expected.deltas.dc54,
                        got_dc54 = deltas.dc54,
                        exp_dcb0 = expected.deltas.dcb0_len,
                        got_dcb0 = deltas.dcb0_len,
                        exp_out_inst = expected.side_deltas.out_inst,
                        got_out_inst = side_deltas.out_inst,
                        exp_647a = expected.side_deltas.c647a,
                        got_647a = side_deltas.c647a,
                        exp_647c = expected.side_deltas.c647c,
                        got_647c = side_deltas.c647c,
                        exp_d894 = expected.side_deltas.d894,
                        got_d894 = side_deltas.d894,
                        exp_634c = expected.side_deltas.c634c,
                        got_634c = side_deltas.c634c,
                        exp_635c = expected.side_deltas.c635c,
                        got_635c = side_deltas.c635c,
                        exp_db10 = expected.side_deltas.db10,
                        got_db10 = side_deltas.db10,
                        exp_ret = expected.ret_val,
                        got_ret = ret_val,
                        mismatches = n,
                        "p78_upstream_bypass: verify mismatch against live title+0x3261FD0 (first 8)"
                    );
                }
            }
        } else {
            let _ = UPSTREAM_BYPASS_CACHE.with_borrow_mut(|c| {
                c.record_miss(key, deltas, side_deltas, ret_val, exec_us)
            });
        }
        maybe_log_upstream_bypass();
    } else if miss_counted {
        maybe_log_upstream_bypass();
    }
    let _ = verify_on;
}

/// Snapshot entry tracked by [`UpstreamMutationBatcher`] to emit delta-only
/// `SceneMutation` batches without re-walking static world geometry every frame.
#[derive(Clone, Copy, Debug, PartialEq)]
struct UpstreamSnapshotEntry {
    entity_key: u64,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    row0: [f32; 4],
    row1: [f32; 4],
    row2: [f32; 4],
    blas_gpu_va: u64,
    instance_id_mask: u32,
    flags_sbt: u32,
    copy_offset: u32,
}

/// Zero-lock retained snapshot differ producing minimal `Spawn` /
/// `UpdateTransform` / `UpdateLodBlas` / `DestroyByKey` batches for `larp-gpu`.
#[derive(Default)]
struct UpstreamMutationBatcher {
    prev: std::collections::HashMap<u64, UpstreamSnapshotEntry>,
    seen: std::collections::HashSet<u64>,
    staged: Vec<UpstreamEntityMutation>,
}

impl UpstreamMutationBatcher {
    fn diff_frame(&mut self, current: &[UpstreamSnapshotEntry], frame_epoch: u64) -> &[UpstreamEntityMutation] {
        self.staged.clear();
        self.seen.clear();
        for cur in current {
            if cur.entity_key == 0 {
                continue;
            }
            self.seen.insert(cur.entity_key);
            match self.prev.get(&cur.entity_key).copied() {
                None => {
                    self.staged.push(UpstreamEntityMutation {
                        kind: UPSTREAM_MUT_SPAWN,
                        entity_key: cur.entity_key,
                        aabb_min: cur.aabb_min,
                        aabb_max: cur.aabb_max,
                        row0: cur.row0,
                        row1: cur.row1,
                        row2: cur.row2,
                        blas_gpu_va: cur.blas_gpu_va,
                        instance_id_mask: cur.instance_id_mask,
                        flags_sbt: cur.flags_sbt,
                        copy_offset: cur.copy_offset,
                        frame_epoch,
                        ..Default::default()
                    });
                    self.prev.insert(cur.entity_key, *cur);
                }
                Some(old) => {
                    let xform_changed = old.row0 != cur.row0
                        || old.row1 != cur.row1
                        || old.row2 != cur.row2
                        || old.aabb_min != cur.aabb_min
                        || old.aabb_max != cur.aabb_max;
                    if xform_changed {
                        self.staged.push(UpstreamEntityMutation {
                            kind: UPSTREAM_MUT_UPDATE_TRANSFORM,
                            entity_key: cur.entity_key,
                            aabb_min: cur.aabb_min,
                            aabb_max: cur.aabb_max,
                            row0: cur.row0,
                            row1: cur.row1,
                            row2: cur.row2,
                            frame_epoch,
                            ..Default::default()
                        });
                    }
                    let mut mask = 0u32;
                    if old.instance_id_mask != cur.instance_id_mask {
                        mask |= UPSTREAM_LOD_HAS_ID_MASK;
                    }
                    if old.flags_sbt != cur.flags_sbt {
                        mask |= UPSTREAM_LOD_HAS_FLAGS_SBT;
                    }
                    if old.copy_offset != cur.copy_offset {
                        mask |= UPSTREAM_LOD_HAS_COPY_OFFSET;
                    }
                    if old.blas_gpu_va != cur.blas_gpu_va || mask != 0 {
                        self.staged.push(UpstreamEntityMutation {
                            kind: UPSTREAM_MUT_UPDATE_LOD_BLAS,
                            update_mask: mask,
                            entity_key: cur.entity_key,
                            blas_gpu_va: cur.blas_gpu_va,
                            instance_id_mask: cur.instance_id_mask,
                            flags_sbt: cur.flags_sbt,
                            copy_offset: cur.copy_offset,
                            frame_epoch,
                            ..Default::default()
                        });
                    }
                    if xform_changed || old.blas_gpu_va != cur.blas_gpu_va || mask != 0 {
                        self.prev.insert(cur.entity_key, *cur);
                    }
                }
            }
        }
        let removed: Vec<u64> = self
            .prev
            .keys()
            .copied()
            .filter(|k| !self.seen.contains(k))
            .collect();
        for key in removed {
            self.prev.remove(&key);
            self.staged.push(UpstreamEntityMutation {
                kind: UPSTREAM_MUT_DESTROY_BY_KEY,
                entity_key: key,
                frame_epoch,
                ..Default::default()
            });
        }
        &self.staged
    }

    fn flush(&self, frame_epoch: u64) {
        if !self.staged.is_empty() {
            unsafe {
                larp_rt_soa_submit_mutations(self.staged.as_ptr(), self.staged.len(), frame_epoch);
            }
        }
    }
}

/// Converts verified 64-byte guest `D3D12_RAYTRACING_INSTANCE_DESC` records into
/// [`UpstreamSnapshotEntry`] rows with deterministic collision-safe keys.
fn raw_descs_to_snapshot_entries(
    descs: &[RawGuestInstDesc],
    out: &mut Vec<UpstreamSnapshotEntry>,
    occ: &mut std::collections::HashMap<u64, u32>,
) {
    out.clear();
    out.reserve(descs.len());
    occ.clear();
    for d in descs {
        let w = d.0;
        let blas_gpu_va = u64::from(w[14]) | (u64::from(w[15]) << 32);
        let id24 = w[12] & 0x00FF_FFFF;
        let base_key = (blas_gpu_va.rotate_left(17) ^ u64::from(id24).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
        let count = occ.entry(base_key).or_insert(0);
        let entity_key = if *count == 0 {
            base_key
        } else {
            (base_key ^ (u64::from(*count).wrapping_mul(0xBF58_476D_1CE4_E5B9))) | 1
        };
        *count = count.wrapping_add(1);
        let row0 = [
            f32::from_bits(w[0]),
            f32::from_bits(w[1]),
            f32::from_bits(w[2]),
            f32::from_bits(w[3]),
        ];
        let row1 = [
            f32::from_bits(w[4]),
            f32::from_bits(w[5]),
            f32::from_bits(w[6]),
            f32::from_bits(w[7]),
        ];
        let row2 = [
            f32::from_bits(w[8]),
            f32::from_bits(w[9]),
            f32::from_bits(w[10]),
            f32::from_bits(w[11]),
        ];
        let pos = [row0[3], row1[3], row2[3]];
        out.push(UpstreamSnapshotEntry {
            entity_key,
            aabb_min: pos,
            aabb_max: pos,
            row0,
            row1,
            row2,
            blas_gpu_va,
            instance_id_mask: w[12],
            flags_sbt: w[13] & 0x0FFF_FFFF,
            copy_offset: u32::MAX,
        });
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UpstreamTlasDeltaSlot {
    tlas_dest: u64,
    last_epoch: u64,
    count: u64,
    deltas: u64,
    content_hash: u64,
}

const MAX_UPSTREAM_TLAS_SLOTS: usize = 16;
const UPSTREAM_TLAS_STALE_EPOCHS: u64 = 8;

/// Aggregates per-`tlas_dest` delta reports from default-ON
/// `emit_tlas_instances_p78_retained_soa` without cross-TLAS thrashing.
#[derive(Default)]
struct UpstreamTlasAggregator {
    slots: Vec<UpstreamTlasDeltaSlot>,
}

impl UpstreamTlasAggregator {
    fn update(
        &mut self,
        tlas_dest: u64,
        frame_epoch: u64,
        count: u64,
        deltas: u64,
        content_hash: u64,
    ) -> UpstreamSnapshotMeta {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.tlas_dest == tlas_dest) {
            slot.last_epoch = frame_epoch;
            slot.count = count;
            slot.deltas = deltas;
            slot.content_hash = content_hash;
        } else if self.slots.len() < MAX_UPSTREAM_TLAS_SLOTS {
            self.slots.push(UpstreamTlasDeltaSlot {
                tlas_dest,
                last_epoch: frame_epoch,
                count,
                deltas,
                content_hash,
            });
        } else if let Some((oldest_idx, _)) = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.last_epoch)
        {
            self.slots[oldest_idx] = UpstreamTlasDeltaSlot {
                tlas_dest,
                last_epoch: frame_epoch,
                count,
                deltas,
                content_hash,
            };
        }
        self.slots
            .retain(|s| frame_epoch.saturating_sub(s.last_epoch) <= UPSTREAM_TLAS_STALE_EPOCHS);
        self.slots.sort_unstable_by_key(|s| s.tlas_dest);

        let mut total_count = 0u64;
        let mut total_deltas = 0u64;
        let mut snap_hash = 0x9E37_79B9_7F4A_7C15u64;
        let mut tlas_key = 0xBF58_476D_1CE4_E5B9u64;
        for s in &self.slots {
            total_count = total_count.saturating_add(s.count);
            total_deltas = total_deltas.saturating_add(s.deltas);
            snap_hash = hash_mix_u64(snap_hash, s.tlas_dest);
            snap_hash = hash_mix_u64(snap_hash, s.content_hash);
            tlas_key = hash_mix_u64(tlas_key, s.tlas_dest);
        }
        UpstreamSnapshotMeta {
            frame_epoch,
            snapshot_count: total_count,
            snapshot_hash: snap_hash,
            tlas_dest_key: tlas_key,
            last_mut_count: total_deltas,
        }
    }
}

static UPSTREAM_TLAS_AGG: std::sync::Mutex<UpstreamTlasAggregator> =
    std::sync::Mutex::new(UpstreamTlasAggregator { slots: Vec::new() });

/// Lightweight per-`tlas_dest` callback invoked by default-ON
/// `emit_tlas_instances_p78_retained_soa` when `LARP_P78_UPSTREAM_BYPASS=1`.
/// Fixes the `UPSTREAM_SNAPSHOT_COUNT == 0` blind spot without cross-TLAS thrashing
/// or a redundant `HashMap` diff.
extern "C" fn p78_upstream_delta_tap(
    tlas_dest: u64,
    frame_epoch: u64,
    guest_count: usize,
    deltas: u64,
    content_hash: u64,
) {
    if guest_count == 0 || !upstream_bypass_enabled() {
        return;
    }
    P78_BYPASS_DELTA_TAP_CALLS.fetch_add(1, Ordering::Relaxed);
    let meta = UPSTREAM_TLAS_AGG
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .update(tlas_dest, frame_epoch, guest_count as u64, deltas, content_hash);
    publish_upstream_meta(meta);
}

#[derive(Default)]
struct UpstreamTapState {
    batcher: UpstreamMutationBatcher,
    entries: Vec<UpstreamSnapshotEntry>,
    occ: std::collections::HashMap<u64, u32>,
}

thread_local! {
    static UPSTREAM_TAP_TLS: std::cell::RefCell<UpstreamTapState> =
        std::cell::RefCell::new(UpstreamTapState::default());
}

/// Live production callback registered with `larp-gpu::rt::scene_graph` so
/// `UpstreamMutationBatcher` emits minimal delta batches from real RT snapshots.
extern "C" fn p78_upstream_snapshot_tap(
    ptr: *const RawGuestInstDesc,
    len: usize,
    frame_epoch: u64,
) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let bypass_on = upstream_bypass_enabled();
    let soa_on = upstream_soa_enabled();
    let verify_on = any_p78_verify_active(soa_verify_enabled(), p78_delta_verify_enabled());
    if !(soa_on || bypass_on || verify_on) {
        return;
    }
    // SAFETY: `larp-gpu` guarantees `ptr` references `len` initialized `RawGuestInstDesc` items.
    let descs = unsafe { std::slice::from_raw_parts(ptr, len) };
    if soa_on || bypass_on {
        UPSTREAM_TAP_TLS.with_borrow_mut(|st| {
            raw_descs_to_snapshot_entries(descs, &mut st.entries, &mut st.occ);
            let mut_count = st.batcher.diff_frame(&st.entries, frame_epoch).len() as u64;
            if bypass_on {
                let mut snap_hash = 0x9E37_79B9_7F4A_7C15u64;
                let mut tlas_key = 0xBF58_476D_1CE4_E5B9u64;
                for e in &st.entries {
                    snap_hash = hash_mix_u64(snap_hash, e.entity_key);
                    snap_hash = hash_mix_u64(snap_hash, e.blas_gpu_va);
                    tlas_key = hash_mix_u64(tlas_key, e.blas_gpu_va);
                }
                publish_upstream_meta(UpstreamSnapshotMeta {
                    frame_epoch,
                    snapshot_count: st.entries.len() as u64,
                    snapshot_hash: snap_hash,
                    tlas_dest_key: tlas_key,
                    last_mut_count: mut_count,
                });
            }
            if soa_on {
                st.batcher.flush(frame_epoch);
            }
        });
    }
    if verify_on {
        let mut serial_count = 0u32;
        let mut serial_hash = 0u64;
        unsafe {
            larp_rt_soa_instance_set_hash(
                ptr,
                len,
                &mut serial_count,
                &mut serial_hash,
            );
            larp_rt_soa_verify_serial(frame_epoch, serial_count, serial_hash);
        }
    }
}

#[cfg(test)]
mod upstream_soa_tests {
    use super::*;

    #[test]
    fn upstream_frustum_extraction_matches_camera_basis_and_rejects_invalid() {
        // Identity camera at origin looking along -Z (`back = +Z`, `forward = -Z`).
        let mat = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let f = extract_frustum_from_camera(mat, 1.0, 100.0, 90.0, 16.0 / 9.0, 42);
        assert_eq!(f.valid, 1);
        assert_eq!(f.frame_epoch, 42);
        assert_eq!(f.cam_pos, [0.0, 0.0, 0.0]);
        assert_eq!(f.max_dist, 100.0);

        let inside = |p: [f32; 3]| {
            f.planes
                .iter()
                .all(|pl| pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3] >= 0.0)
        };
        assert!(inside([0.0, 0.0, -10.0]));
        assert!(!inside([0.0, 0.0, -0.5])); // behind near (z = -1)
        assert!(!inside([0.0, 0.0, -105.0])); // beyond far (z = -100)
        assert!(!inside([0.0, 11.0, -10.0])); // above top (90 deg fov => y_max = 10 at z = -10)
        assert!(inside([0.0, 9.5, -10.0]));
        assert!(!inside([19.0, 0.0, -10.0])); // outside right (x_max = 10 * 16/9 = 17.78)
        assert!(inside([17.0, 0.0, -10.0]));

        // Rejects degenerate / NaN perspective inputs.
        assert_eq!(extract_frustum_from_camera(mat, 10.0, 5.0, 90.0, 1.5, 1).valid, 0);
        assert_eq!(extract_frustum_from_camera(mat, 1.0, f32::NAN, 90.0, 1.5, 1).valid, 0);
        assert_eq!(extract_frustum_from_camera(mat, 1.0, 100.0, 0.0, 1.5, 1).valid, 0);
    }

    #[test]
    fn upstream_mutation_batcher_emits_minimal_deltas() {
        let mut batcher = UpstreamMutationBatcher::default();
        let e1 = UpstreamSnapshotEntry {
            entity_key: 1,
            aabb_min: [-1.0; 3],
            aabb_max: [1.0; 3],
            row0: [1.0, 0.0, 0.0, 0.0],
            row1: [0.0, 1.0, 0.0, 0.0],
            row2: [0.0, 0.0, 1.0, 0.0],
            blas_gpu_va: 0x1000,
            instance_id_mask: 0xFF00_0001,
            flags_sbt: 0x0100_0000,
            copy_offset: 16,
        };
        let mut e2 = e1;
        e2.entity_key = 2;
        e2.blas_gpu_va = 0x2000;

        // Frame 1: 2 spawns.
        let m1 = batcher.diff_frame(&[e1, e2], 1);
        assert_eq!(m1.len(), 2);
        assert_eq!(m1[0].kind, UPSTREAM_MUT_SPAWN);
        assert_eq!(m1[1].kind, UPSTREAM_MUT_SPAWN);

        // Frame 2: identical => 0 mutations (static geometry not re-walked!).
        assert!(batcher.diff_frame(&[e1, e2], 2).is_empty());

        // Frame 3: move e1, swap LOD/mask on e2.
        let mut e1_moved = e1;
        e1_moved.row0[3] = 5.0;
        let mut e2_lod = e2;
        e2_lod.blas_gpu_va = 0x3000;
        e2_lod.instance_id_mask = 0x7F00_0002;
        let m3 = batcher.diff_frame(&[e1_moved, e2_lod], 3);
        assert_eq!(m3.len(), 2);
        assert_eq!(m3[0].kind, UPSTREAM_MUT_UPDATE_TRANSFORM);
        assert_eq!(m3[0].entity_key, 1);
        assert_eq!(m3[1].kind, UPSTREAM_MUT_UPDATE_LOD_BLAS);
        assert_eq!(m3[1].entity_key, 2);
        assert_eq!(m3[1].update_mask, UPSTREAM_LOD_HAS_ID_MASK);

        // Frame 4: remove e1 => 1 destroy.
        let m4 = batcher.diff_frame(&[e2_lod], 4);
        assert_eq!(m4.len(), 1);
        assert_eq!(m4[0].kind, UPSTREAM_MUT_DESTROY_BY_KEY);
        assert_eq!(m4[0].entity_key, 1);

        // Collision-safe key conversion for duplicate (instance_id_24, blas_gpu_va) pairs.
        let mut raw = [0u32; 16];
        raw[0] = 1.0f32.to_bits();
        raw[3] = 42.0f32.to_bits();
        raw[5] = 1.0f32.to_bits();
        raw[10] = 1.0f32.to_bits();
        raw[12] = 0xFF00_0007;
        raw[13] = 0xF100_0002;
        raw[14] = 0x4000;
        let d = RawGuestInstDesc(raw);
        let mut entries = Vec::new();
        let mut occ = std::collections::HashMap::new();
        raw_descs_to_snapshot_entries(&[d, d], &mut entries, &mut occ);
        assert_eq!(entries.len(), 2);
        assert_ne!(entries[0].entity_key, 0);
        assert_ne!(entries[0].entity_key, entries[1].entity_key);
        assert_eq!(entries[0].flags_sbt, 0x0100_0002);
        assert_eq!(entries[0].aabb_min[0], 42.0);
    }

    #[test]
    fn upstream_bypass_cache_hit_miss_dcb0_and_verify() {
        let mut cache = UpstreamBypassCache::default();
        let pre = UpstreamBypassCursors { d918: 4, c647e: 2, c644c: 8, dc54: 1, dcb0_len: 10 };
        let key = UpstreamBypassKey {
            bidx: 0,
            bucket_ptr: 0x1_4840_A500,
            n0: 120,
            n1: 30,
            pre,
            frustum_hash: 0xDEAD_BEEF,
            entity_hash: 0xCAFE_BABE,
            tlas_dest_key: 0x1234_5678,
        };
        let deltas = UpstreamBypassDeltas { d918: 16, c647e: 6, c644c: 24, dc54: 3, dcb0_len: 0 };
        let side = UpstreamSideDeltas { out_inst: 12, c647a: 2, c647c: 1, d894: 4, c634c: 3, c635c: 1, db10: 64 };

        // Cold bucket misses with KeyNew.
        let cold = cache.evaluate_detailed(key, 100, 0, false);
        assert_eq!(cold.decision, BypassDecision::Miss);
        assert_eq!(cold.miss_reason, Some(BypassMissReason::KeyNew));

        // Populated steady bucket hits when mutation count == 0 and snapshot_count > 0.
        assert!(cache.record_miss(key, deltas, side, 0x55, 850));
        match cache.evaluate(key, 100, 0, false) {
            BypassDecision::Hit(e) => {
                assert_eq!(e.deltas, deltas);
                assert_eq!(e.side_deltas, side);
                assert_eq!(e.ret_val, 0x55);
                assert_eq!(e.last_exec_us, 850);
            }
            other => panic!("expected Hit, got {other:?}"),
        }

        // Exact miss-reason classification for every invalidation axis.
        let ev_mut = cache.evaluate_detailed(key, 100, 1, false);
        assert_eq!(ev_mut.decision, BypassDecision::Miss);
        assert_eq!(ev_mut.miss_reason, Some(BypassMissReason::Mutated));
        assert!(ev_mut.would_hit_ignoring_muts);

        let ev_empty = cache.evaluate_detailed(key, 0, 0, false);
        assert_eq!(ev_empty.decision, BypassDecision::Miss);
        assert_eq!(ev_empty.miss_reason, Some(BypassMissReason::SnapEmpty));

        let mut changed_frustum = key;
        changed_frustum.frustum_hash ^= 1;
        assert_eq!(
            cache.evaluate_detailed(changed_frustum, 100, 0, false).miss_reason,
            Some(BypassMissReason::Frustum)
        );

        let mut changed_entity = key;
        changed_entity.entity_hash ^= 1;
        assert_eq!(
            cache.evaluate_detailed(changed_entity, 100, 0, false).miss_reason,
            Some(BypassMissReason::Entity)
        );

        let mut changed_tlas = key;
        changed_tlas.tlas_dest_key ^= 1;
        assert_eq!(
            cache.evaluate_detailed(changed_tlas, 100, 0, false).miss_reason,
            Some(BypassMissReason::Tlas)
        );

        let mut changed_n0 = key;
        changed_n0.n0 += 1;
        assert_eq!(
            cache.evaluate_detailed(changed_n0, 100, 0, false).miss_reason,
            Some(BypassMissReason::BucketCount)
        );

        let mut changed_pre = key;
        changed_pre.pre.d918 += 1;
        let ev_pre = cache.evaluate_detailed(changed_pre, 100, 0, false);
        assert_eq!(ev_pre.miss_reason, Some(BypassMissReason::PreCursor));
        assert!(ev_pre.would_hit_ignoring_pre);

        // Verify mode returns VerifyHit and detects drift in both staging and side outputs.
        let entry = match cache.evaluate(key, 100, 0, true) {
            BypassDecision::VerifyHit(e) => e,
            other => panic!("expected VerifyHit, got {other:?}"),
        };
        assert!(cache.verify_against(entry, deltas, side, 0x55, 900));
        let mut drifted = deltas;
        drifted.dc54 += 1;
        assert!(!cache.verify_against(entry, drifted, side, 0x55, 910));
        let mut drifted_side = side;
        drifted_side.out_inst += 1;
        assert!(!cache.verify_against(entry, deltas, drifted_side, 0x55, 915));

        // Buckets that append to title+0x840DCB0 refuse bypass and clear slot.
        let mut dcb0_mut = deltas;
        dcb0_mut.dcb0_len = 2;
        assert!(!cache.record_miss(key, dcb0_mut, side, 0, 700));
        assert_eq!(cache.evaluate(key, 100, 0, false), BypassDecision::Miss);

        // Soundness gate: cursor-only replay stays fail-closed until payload RVAs are verified.
        assert!(!PAYLOAD_REPLAY_VERIFIED);
        assert!(!unsafe { try_replay_staging_cursors(0, pre, deltas) });
    }

    #[test]
    fn upstream_tlas_aggregator_tracks_per_tlas_without_thrashing() {
        let mut agg = UpstreamTlasAggregator::default();
        // Frame 1: two distinct TLASes spawn independently.
        let m1 = agg.update(0x2000, 1, 100, 100, 0xAA);
        assert_eq!(m1.snapshot_count, 100);
        assert_eq!(m1.last_mut_count, 100);
        let m2 = agg.update(0x1000, 1, 50, 50, 0xBB);
        assert_eq!(m2.snapshot_count, 150);
        assert_eq!(m2.last_mut_count, 150);

        // Frame 2: both TLASes unchanged in reversed submission order => deterministic hash & 0 muts!
        let _ = agg.update(0x1000, 2, 50, 0, 0xBB);
        let m4 = agg.update(0x2000, 2, 100, 0, 0xAA);
        assert_eq!(m4.snapshot_count, 150);
        assert_eq!(m4.last_mut_count, 0);
        assert_eq!(m4.snapshot_hash, m2.snapshot_hash);
        assert_eq!(m4.tlas_dest_key, m2.tlas_dest_key);

        // Frame 3: single TLAS delta marks aggregate mutated without forgetting the other TLAS.
        let m5 = agg.update(0x1000, 3, 50, 3, 0xCC);
        assert_eq!(m5.snapshot_count, 150);
        assert_eq!(m5.last_mut_count, 3);
        assert_ne!(m5.snapshot_hash, m4.snapshot_hash);

        // Frame 20: stale TLAS 0x2000 pruned (> 8 epochs old) so dead TLAS cannot pin muts > 0.
        let m6 = agg.update(0x1000, 20, 50, 0, 0xCC);
        assert_eq!(m6.snapshot_count, 50);
        assert_eq!(m6.last_mut_count, 0);
    }

    #[test]
    fn upstream_bypass_frustum_fingerprint_canonicalizes_neg_zero() {
        let mut f1 = UpstreamFrustumState {
            valid: 1,
            cam_pos: [0.0, 1.0, 2.0],
            max_dist: 100.0,
            ..Default::default()
        };
        let mut f2 = f1;
        f2.cam_pos[0] = -0.0;
        assert_eq!(frustum_fingerprint(&f1), frustum_fingerprint(&f2));
        f1.cam_pos[0] = 0.25;
        assert_ne!(frustum_fingerprint(&f1), frustum_fingerprint(&f2));
    }

    #[test]
    fn ns3_4_2_p78_delta_verify_combines_with_soa_verify() {
        assert!(!any_p78_verify_active(false, false));
        assert!(any_p78_verify_active(true, false));
        assert!(any_p78_verify_active(false, true));
        assert!(any_p78_verify_active(true, true));
    }

    #[test]
    fn ns3_4_2_ttas_647a_stub_decodes_and_default_release_skips_upstream_tap() {
        // Default Release and verify-only runs (`upstream_soa=false, bypass=false`) skip
        // dead frustum planes, inbox locks, and staging cursor reads completely.
        assert_eq!(upstream_hook_needs(false, false, false), (false, false));
        assert_eq!(upstream_hook_needs(false, false, true), (false, false));
        assert_eq!(upstream_hook_needs(true, false, false), (true, true));
        assert_eq!(upstream_hook_needs(false, true, false), (true, true));

        // Snapshot tap stays unregistered (0) on default Release and `LARP_P78_DELTA_VERIFY=1`
        // (which verifies bit-exact parity inside `scene_graph.rs`), activating only for
        // explicit `LARP_RT_SOA_VERIFY=1` / upstream bypass.
        assert!(!snapshot_tap_needed(false, false, false));
        assert!(snapshot_tap_needed(false, false, true));
        assert!(snapshot_tap_needed(false, true, false));
        assert!(snapshot_tap_needed(true, false, false));

        // Bucket-aware worker spin keeps workers hot across `b0 -> b1` only when `b1` actually
        // sliced, avoiding ~150 us × 3 P-core busy-spin waste when `b1 < MIN_SLICE_ITEMS`.
        assert_eq!(worker_wait_spin_budget(true), WORKER_FOLLOWUP_SPIN_ITERS);
        assert_eq!(worker_wait_spin_budget(false), WORKER_IDLE_SPIN_ITERS);
        assert!(WORKER_FOLLOWUP_SPIN_ITERS > WORKER_IDLE_SPIN_ITERS);
        assert!(expect_sliced_followup(0, true));
        assert!(!expect_sliced_followup(0, false));
        assert!(!expect_sliced_followup(1, true));
        assert!(!expect_sliced_followup(2, true));

        // `p78_w0_join_b0_slices` clears `B0_SLICED_ACTIVE` once workers are done so the
        // post-`w0_entry` defensive join is an immediate idempotent no-op.
        EXPECTED_SLICE_WORKERS.store((MAX_WORKERS - 1) as u32, Ordering::Release);
        B0_SLICES_DONE.store((MAX_WORKERS - 1) as u32, Ordering::Release);
        B0_SLICED_ACTIVE.store(true, Ordering::Release);
        p78_w0_join_b0_slices();
        assert!(!B0_SLICED_ACTIVE.load(Ordering::Acquire));
        p78_w0_join_b0_slices();
        assert!(!B0_SLICED_ACTIVE.load(Ordering::Acquire));

        // `P78RtVis` resolves via `TitleDb::retail_1_0_2_1()` to `R_MAIN_START` (0 raw RVAs).
        assert_eq!(
            TitleDb::retail_1_0_2_1().get(SymbolId::P78RtVis).unwrap().rva as usize,
            R_MAIN_START
        );
        assert_eq!(resolve_p78_rt_vis(0x1_4000_0000), 0x1_4000_0000 + R_MAIN_START);

        // Verify `stub_647a_lock_and_load` uses TTAS (`cmp [lock], 0` read-spin before `xchg`)
        // and decodes cleanly with zero invalid instructions.
        let stub_va = 0x1_4000_0000usize;
        let mut cw = CodeWriter::new(stub_va, 0x200);
        let lock_addr = stub_va + 0x1000;
        let bss_addr = stub_va + 0x2000;
        let entry = emit_647a_ttas_lock_and_load(&mut cw, lock_addr, bss_addr).unwrap();
        assert_eq!(entry, stub_va);
        let mut dec = Decoder::with_ip(64, &cw.buf, stub_va as u64, DecoderOptions::NONE);
        let mut saw_xchg = false;
        let mut saw_cmp = false;
        let mut saw_pause = false;
        let mut saw_movzx = false;
        while dec.can_decode() {
            let ins = dec.decode();
            assert!(!ins.is_invalid(), "invalid insn in 647a TTAS stub at {:#x}", ins.ip());
            match ins.mnemonic() {
                iced_x86::Mnemonic::Xchg => saw_xchg = true,
                iced_x86::Mnemonic::Cmp => saw_cmp = true,
                iced_x86::Mnemonic::Pause => saw_pause = true,
                iced_x86::Mnemonic::Movzx => {
                    assert_eq!(ins.ip_rel_memory_address() as usize, bss_addr);
                    saw_movzx = true;
                }
                _ => {}
            }
        }
        assert!(saw_xchg && saw_cmp && saw_pause && saw_movzx);
    }

    #[test]
    fn ns3_8_2_low_rt_corners_tiering_and_reconciliation() {
        const GIB: u64 = 1 << 30;
        // Strictly inactive when RT is OFF, VRAM < 10 GiB, VRAM unknown, or non-retail build.
        assert!(!should_raise_low_rt_corners(RETAIL_1_0_2_1_BLAKE3, false, Some(12 * GIB)));
        assert!(!should_raise_low_rt_corners(RETAIL_1_0_2_1_BLAKE3, true, Some(3 * GIB)));
        assert!(!should_raise_low_rt_corners(RETAIL_1_0_2_1_BLAKE3, true, Some(8 * GIB)));
        assert!(!should_raise_low_rt_corners(RETAIL_1_0_2_1_BLAKE3, true, Some(10 * GIB - 1)));
        assert!(!should_raise_low_rt_corners(RETAIL_1_0_2_1_BLAKE3, true, None));
        assert!(!should_raise_low_rt_corners("other", true, Some(12 * GIB)));

        // Active on >= 10 GiB VRAM GPUs when retail 1.0.2.1 and RT is active.
        assert!(should_raise_low_rt_corners(RETAIL_1_0_2_1_BLAKE3, true, Some(10 * GIB)));
        assert!(should_raise_low_rt_corners(RETAIL_1_0_2_1_BLAKE3, true, Some(12 * GIB)));
        assert!(should_raise_low_rt_corners(RETAIL_1_0_2_1_BLAKE3, true, Some(24 * GIB)));

        // Bounds-checked byte matching fails closed on short images, mismatches, and overflow.
        let sample = rt_corners::TAKE_CORNERS_ORIG;
        let ptr = sample.as_ptr() as usize;
        assert!(unsafe { rva_bytes_match(ptr, sample.len(), 0, &sample) });
        assert!(!unsafe { rva_bytes_match(ptr, sample.len() - 1, 0, &sample) });
        assert!(!unsafe { rva_bytes_match(ptr, sample.len(), 1, &sample) });
        assert!(!unsafe { rva_bytes_match(ptr, usize::MAX, usize::MAX - 2, &sample) });
        let mut flipped = sample;
        flipped[0] ^= 0xFF;
        assert!(!unsafe { rva_bytes_match(ptr, sample.len(), 0, &flipped) });

        // `apply_low_rt_corners_inner` fails closed without writing on mismatched/short buffers.
        let tiny = vec![0xCCu8; 0x100];
        assert!(!unsafe {
            apply_low_rt_corners_inner(
                RETAIL_1_0_2_1_BLAKE3,
                tiny.as_ptr() as usize,
                tiny.len(),
                true,
                Some(12 * GIB),
            )
        });
        assert!(!unsafe {
            apply_low_rt_corners_inner(
                RETAIL_1_0_2_1_BLAKE3,
                tiny.as_ptr() as usize,
                tiny.len(),
                false,
                Some(12 * GIB),
            )
        });
        assert!(!unsafe {
            apply_low_rt_corners_inner(
                RETAIL_1_0_2_1_BLAKE3,
                tiny.as_ptr() as usize,
                tiny.len(),
                true,
                Some(8 * GIB),
            )
        });

        // Reconciled cleanly with p78_parallel's `LOCK_ITEMS` wrapper around `TAKE_CORNERS_RVA`
        // and strictly disjoint from all 20 cloned regions.
        assert!(ITEMS_EXT_CALLEES.contains(&rt_corners::TAKE_CORNERS_RVA));
        let low_end = rt_corners::LOW_IMM_RVA + rt_corners::LOW_IMM_ORIG.len();
        for &(start, end) in &REGIONS {
            assert!(
                low_end <= start || rt_corners::LOW_IMM_RVA >= end,
                "low_rt_corners patch overlaps cloned p78 region [{start:#x}..{end:#x})"
            );
        }
    }
}
