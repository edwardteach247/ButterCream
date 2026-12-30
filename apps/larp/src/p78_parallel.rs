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
const DEFAULT_CHUNK_SIZE: u32 = 48;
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
const BSS_DCB0_PTR: usize = 0x0840_DCB0; // ptr to array of *const [[f32; 4]; 3] transforms
const BSS_SWISS_B_ARRAY: usize = 0x0840_D850; // 2× 16B double-buffered SwissTable B
const BSS_SWISS_A_ARRAY: usize = 0x0840_D870; // 2× 16B double-buffered SwissTable A
const BUCKET_STRIDE: usize = 0x460;

// External callee RVAs.
const FN_D918_CAP: usize = 0x04EE_01B0;
const FN_647E_CAP: usize = 0x0554_F7C0;
const FN_647C_ALLOC: usize = 0x055B_B6A0;
const FN_BUCKET_APPEND: usize = 0x04E9_3BD0;
const FN_BUCKET_FWD_INFO: usize = 0x04DB_8000;
const FN_BUCKET_IDX_GROW: usize = 0x052F_EBE0;
const FN_SWISS_A_REHASH: usize = 0x0200_AB10;
const FN_SWISS_B_REHASH: usize = 0x0200_A950;
const FN_DCB0_GROW: usize = 0x05D4_25E0;

// `title+0x4E93BD0` (`FN_BUCKET_APPEND`) split-lock fast-path constants (verified against 1.0.2.1).
const BUCKET_SLOT_BYTES: usize = 0x60;
const BUCKET_MASK_VALID_BITS: u64 = 0x000F_FFFF_FFFE_0000;
const BUCKET_MASK_FIELD_MASK: u64 = 0x0007_FFFF_FFFF; // 35 bits from `bextrq 0x2311, [rdx+8]`
const BUCKET_SLOT48_MASK_FIELD: u64 = 0x07FF_FFFF_FF00_0000; // bits 24..59
const BUCKET_ALPHA_SCALE_BITS: u32 = 0x3CE0_E0E2; // 7.0 / 255.0 (~0.027450982f32)
const MAX_BUCKET_FWD_DEPTH: usize = 4;
const BUCKET_LOCK_SLOTS: usize = 4;
const PROF_SLOT_BUCKET_APPEND: usize = 6;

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
#[cfg(test)]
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
const OFF_LOCK_BUCKET: usize = 0x0000; // u8 dedicated spinlock for bucket 0 (CL 0)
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
const OFF_LOCK_BUCKET_1: usize = 0x0300; // u8 dedicated spinlock for bucket 1 (CL 12)
const OFF_LOCK_BUCKET_2: usize = 0x0340; // u8 dedicated spinlock for bucket 2 (CL 13)
const OFF_LOCK_BUCKET_3: usize = 0x0380; // u8 dedicated spinlock for bucket 3 (CL 14)
const BUCKET_LOCK_OFFS: [usize; BUCKET_LOCK_SLOTS] = [
    OFF_LOCK_BUCKET,
    OFF_LOCK_BUCKET_1,
    OFF_LOCK_BUCKET_2,
    OFF_LOCK_BUCKET_3,
];

const DATA_SLAB_BYTES: usize = SHARED_DATA_OFF + SHARED_DATA_BYTES; // 1028 KiB (8 * 128 KiB + 4 KiB)
const CODE_SLAB_BYTES: usize = 0x14_0000; // 1.25 MiB (8 * ~101 KiB + 3-domain wrappers & seqlock stubs; fits in 2 MiB stub_slab)

const _: () = assert!(MAX_WORKERS <= DISPATCH_ACTIVE_MASK as usize);
const _: () = assert!(OFF_D918_GLOBAL_CAP + size_of::<u32>() <= SHARED_DATA_BYTES);
const _: () = assert!(OFF_LOCK_BUCKET_3 + size_of::<u8>() <= SHARED_DATA_BYTES);
const _: () = assert!(OFF_SEQ_SWISS_B / 64 != OFF_LOCK_SWISS_B / 64);
const _: () = assert!(OFF_SEQ_SWISS_A / 64 != OFF_LOCK_SWISS_A / 64);
const _: () = assert!(OFF_SEQ_SWISS_A / 64 != OFF_SEQ_SWISS_B / 64);
const _: () = assert!(OFF_CHUNK_TOTAL / 64 != OFF_CHUNK_NEXT / 64);
const _: () = assert!(OFF_D918_GLOBAL_CAP / 64 != OFF_D918_NEXT / 64);
const _: () = assert!(OFF_CHUNK_NEXT / 64 != OFF_D918_NEXT / 64);
const _: () = assert!(OFF_CHUNK_TOTAL / 64 == OFF_D918_GLOBAL_CAP / 64);
const _: () = assert!(OFF_LOCK_BUCKET_1 / 64 != OFF_D918_GLOBAL_CAP / 64);
const _: () = assert!(OFF_LOCK_BUCKET_1 / 64 != OFF_LOCK_BUCKET_2 / 64);
const _: () = assert!(OFF_LOCK_BUCKET_2 / 64 != OFF_LOCK_BUCKET_3 / 64);
const _: () = assert!(D918_SLAB_SIZE_WIDE >= 2 * D918_REFILL_HEADROOM);
const _: () = assert!(D918_REFILL_HEADROOM >= DEFAULT_CHUNK_SIZE * 8);
const _: () = assert!(DEFAULT_CHUNK_SIZE <= MAX_CHUNK_SIZE && MAX_CHUNK_SIZE <= 127);
/// Conservative span covering the entire build 1.0.2.1 PE image (`SizeOfImage = 0xB06_D000`)
/// for RIP-relative `disp32` reach verification when placing `CODE_SLAB` in `stub_slab`.
const IMAGE_REL32_SPAN: usize = 0x1000_0000;

/// Isolates hot cross-core coordination atomics onto dedicated 64-byte cache lines
/// so worker polling, completion `lock xadd`, and W0 dispatch stores do not false-share.
#[repr(align(64))]
struct CacheAligned<T>(T);

impl<T> std::ops::Deref for CacheAligned<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static SWISS_A_ARRAY_ADDR: AtomicUsize = AtomicUsize::new(0);
static SWISS_CUR_IDX_ADDR: AtomicUsize = AtomicUsize::new(0);
static DATA_SLAB: AtomicUsize = AtomicUsize::new(0);
static SCRATCH_SEEDED: AtomicBool = AtomicBool::new(false);
static WORKER_ENTRIES: [AtomicUsize; MAX_WORKERS] = [const { AtomicUsize::new(0) }; MAX_WORKERS];

// Dispatch coordination between Worker 0 (main p78 thread) and persistent workers 1..configured.
// `DISPATCH_EPOCH` packs `(seq << 4) | (active_workers & 0xF)` in a single `AtomicU32` so
// inactive workers (`w >= active_workers` on a `6 -> 4` fallback frame) can never observe a
// mismatched `active_workers` from a subsequent frame and double-run a slice.
// Hot cross-core atomics live on dedicated 64B cache lines to eliminate false sharing.
static DISPATCH_EPOCH: CacheAligned<AtomicU32> = CacheAligned(AtomicU32::new(0));
static B0_SLICES_DONE: CacheAligned<AtomicU32> = CacheAligned(AtomicU32::new(0));
static B0_SLICED_ACTIVE: CacheAligned<AtomicBool> = CacheAligned(AtomicBool::new(false));
static WORKERS_PARKED: CacheAligned<AtomicU32> = CacheAligned(AtomicU32::new(0));
static W0_JOIN_PARKED: CacheAligned<AtomicBool> = CacheAligned(AtomicBool::new(false));
static EXPECTED_SLICE_WORKERS: AtomicU32 = AtomicU32::new((FALLBACK_WORKERS - 1) as u32);
static LAST_ACTIVE_WORKERS: AtomicU32 = AtomicU32::new(0);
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
// 0 = LOCK_SWISS_A (+SEQ_SWISS_A), 1 = LOCK_SWISS_B (+SEQ_SWISS_B), 2 = LOCK_ITEMS.
// `4e93bd0` (`PROF_SLOT_BUCKET_APPEND`) profiles directly inside `p78_bucket_append_fast::<true>`.
const DOM_SWISS_A: u32 = 0;
const DOM_SWISS_B: u32 = 1;
const DOM_ITEMS: u32 = 2;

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

#[inline]
fn cache_swiss_a_addrs(array_addr: usize, cur_idx_addr: usize) {
    SWISS_A_ARRAY_ADDR.store(array_addr, Ordering::Relaxed);
    SWISS_CUR_IDX_ADDR.store(cur_idx_addr, Ordering::Release);
}

#[inline]
fn cached_swiss_a_addrs(
    cur_idx_cache: &AtomicUsize,
    array_cache: &AtomicUsize,
) -> Option<(usize, usize)> {
    let cur_idx_addr = cur_idx_cache.load(Ordering::Acquire);
    if cur_idx_addr == 0 {
        return None;
    }
    let array_addr = array_cache.load(Ordering::Relaxed);
    if array_addr == 0 {
        return None;
    }
    Some((array_addr, cur_idx_addr))
}

#[cold]
fn resolve_and_cache_swiss_a_addrs(
    cur_idx_cache: &AtomicUsize,
    array_cache: &AtomicUsize,
    base: usize,
) -> Option<(usize, usize)> {
    let cur_idx_addr = TitleDb::retail_1_0_2_1().resolve(base, SymbolId::P78SwissCurIdx)?;
    let array_addr = base.checked_add(BSS_SWISS_A_ARRAY)?;
    array_cache.store(array_addr, Ordering::Relaxed);
    cur_idx_cache.store(cur_idx_addr, Ordering::Release);
    Some((array_addr, cur_idx_addr))
}

/// Exact SwissTable A (`title+0x840D870[cur]`) lookup used for the double-checked re-probe
/// inside `R12` (`title+0x3269CD0`) at `0x0326_A567` under `LOCK_SWISS_A`.
/// Uses init-time cached addresses so workers never run a linear `TitleDb` scan while
/// holding `LOCK_SWISS_A`.
/// Returns `&entry.value` (`group + 0x18 + slot * 0x78`) if `key` is already in `cur`, else `0`.
extern "win64" fn p78_swiss_a_find_cur(key: u64) -> usize {
    let Some((array_addr, cur_idx_addr)) =
        cached_swiss_a_addrs(&SWISS_CUR_IDX_ADDR, &SWISS_A_ARRAY_ADDR).or_else(|| {
            resolve_and_cache_swiss_a_addrs(
                &SWISS_CUR_IDX_ADDR,
                &SWISS_A_ARRAY_ADDR,
                IMAGE_BASE.load(Ordering::Relaxed),
            )
        })
    else {
        return 0;
    };
    // SAFETY: `array_addr` and `cur_idx_addr` point to mapped retail 1.0.2.1 BSS globals.
    unsafe { swiss_find_in_table(array_addr, (cur_idx_addr as *const u32).read(), key) }
}

unsafe fn swiss_find_in_table(array_addr: usize, cur_idx: u32, key: u64) -> usize {
    use core::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
    };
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
    unsafe {
        let needle = _mm_set1_epi8(h2 as i8);
        let empty = _mm_set1_epi8(0x80u8 as i8);
        for _ in 0..groups_count {
            let grp = groups_ptr + (g as usize) * 0x790;
            let ctrl = _mm_loadu_si128(grp as *const __m128i);
            let mut matches = _mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, needle)) as u32;
            while matches != 0 {
                let slot = matches.trailing_zeros() as usize;
                let k = ((grp + 0x10 + slot * 0x78) as *const u64).read();
                if k == key {
                    return grp + 0x18 + slot * 0x78;
                }
                matches &= matches - 1;
            }
            if _mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, empty)) != 0 {
                return 0;
            }
            g = (g.wrapping_add(1)) & mask;
        }
    }
    0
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
/// (`16..=96`, default `48`), clamped to keep `D918_REFILL_HEADROOM` (`384`)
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

// ---------------------------------------------------------------------------
// `NS3-4.2`: Split-lock + per-bucket lock fast path for `FN_BUCKET_APPEND` (`title+0x4E93BD0`).
//
// Disassembly proof (retail 1.0.2.1):
// - Deferred W0 replay (Option A) is UNSOUND: `R0 @ 0x0326_578C` (`0x0326_5839`),
//   `R0 @ 0x0326_5D75` via `R9 @ 0x0536_E706` (`0x0326_5DD0`), and `R0 @ 0x0326_4DDF`
//   via `R12 @ 0x0326_A107` / `0x0326_AA6B` (`0x0326_4ECE`) store the exact mid-dispatch
//   `eax` slot index into `[bucket+0xD0][idx].slot` and clear prior slots using it.
// - `FN_BUCKET_FWD_INFO` (`title+0x04DB_8000`) is a pure TLS-flag offset getter returning
//   `fwd + 0x140` or `fwd + 0x2B0` (no shared mutation); safe to call lock-free.
// - `FN_BUCKET_IDX_GROW` (`title+0x052F_EBE0`) only reallocates `[bucket+0x40..0x48]`.
// - `title+0x0840_DCB0` is pre-grown on W0 before workers wake, so reading `dcb0[r15]`
//   and computing the 3x3 matrix multiply + packed metadata + 96B slot write OUTSIDE the
//   per-bucket leaf lock cuts critical-section hold time from full recursive double-append
//   + L3 pointer-chase matrix mul down to slot claim + sparse `tzcnt` pass-counter bump +
//   `u16` index append + `|= 0xED`, while holding at most one bucket lock at a time
//   (iterative reverse-chain loop over `b0->+0xE0`, strictly deadlock-free).

#[inline]
const fn bucket_lock_index(bucket: usize, buckets_base: usize) -> usize {
    if bucket >= buckets_base {
        let off = bucket - buckets_base;
        if off % BUCKET_STRIDE == 0 {
            let idx = off / BUCKET_STRIDE;
            if idx < BUCKET_LOCK_SLOTS {
                return idx;
            }
        }
    }
    ((bucket >> 6) ^ (bucket >> 12)) & (BUCKET_LOCK_SLOTS - 1)
}

#[inline]
fn transform_instance_matrix(raw: [[f32; 4]; 4], m: &[[f32; 4]; 3]) -> [[f32; 4]; 4] {
    let r0 = raw[0];
    let r1 = raw[1];
    let r2 = raw[2];
    let mut out = raw;
    for i in 0..3 {
        let a = m[i][0];
        let b = m[i][1];
        let c = m[i][2];
        out[i] = [
            a * r0[0] + b * r1[0] + c * r2[0],
            a * r0[1] + b * r1[1] + c * r2[1],
            a * r0[2] + b * r1[2] + c * r2[2],
            a * r0[3] + b * r1[3] + c * r2[3],
        ];
    }
    out
}

#[inline]
fn pack_bucket_slot_fields(
    e9: u8,
    eb: u8,
    e8: u8,
    d0_12e: Option<u16>,
    d10: u32,
    a5_r12: u32,
    a6_r11: u8,
    a7_r10: u8,
    a8_r13: u32,
    a10_r14: u8,
    a11_r15: u8,
    a13_rbp: u8,
) -> (u32, u32, u64) {
    let flag = (e9 | a13_rbp) & 1;
    let (word_40_low, low24_48) = if flag != 0 {
        let r13 = if let Some(v) = d0_12e {
            (u32::from(a11_r15) << 23) | (u32::from(v) << 10) | (a8_r13 & 0x3FF)
        } else {
            a8_r13
        };
        (r13 & 0x00FF_FFFF, a5_r12 & 0x00FF_FFFF)
    } else {
        let w = (a8_r13 & 0x7F).wrapping_add((d10 & 0x001F_FFF0) << 3);
        let l = (a5_r12 & 0x3FFF) | ((d10 & 0x0F) << 20);
        (w & 0x00FF_FFFF, l & 0x00FF_FFFF)
    };
    let high_bit2 = (d10 >> 22) & 2;
    let high_bit4 = if ((a10_r14 ^ 1) & eb) != 0 { 4u32 } else { 0u32 };
    let high5_48 = u64::from(high_bit2 | u32::from(a6_r11) | high_bit4) << 59;
    let dil = if e8 != 0 {
        let low7 = if (d10 & (1 << 22)) != 0 {
            let f = ((d10 >> 24) as f32) * f32::from_bits(BUCKET_ALPHA_SCALE_BITS);
            let sh = (f as i32 as u32) & 31;
            (u32::MAX.wrapping_shl(sh) as u8) & 0x7F
        } else {
            0u8
        };
        (low7 | (a7_r10 & 0x80)) ^ 0x7F
    } else {
        a7_r10
    };
    let word_40 = word_40_low | (u32::from(dil) << 24);
    (word_40, low24_48, high5_48)
}

/// Sparse `tzcnt`-driven bump of `[bucket+0x38]` and `[bucket+0x58]` pass counters
/// against `[bucket+0x88]` caps, clearing saturated bits from `mask`.
///
/// # Safety
/// Caller holds the exclusive bucket lock for `bucket`, and `bucket` has valid
/// `+0x10C` count and `+0x38/+0x58/+0x88` array pointers covering `pass_count` elements.
#[inline]
unsafe fn bump_bucket_pass_counters(bucket: *mut u8, mut mask: u64) -> u64 {
    let pass_count = unsafe { (bucket.byte_add(0x10C) as *const u32).read() };
    if pass_count == 0 {
        return mask;
    }
    let cur_arr = unsafe { (bucket.byte_add(0x38) as *const *mut u32).read() };
    let delta_arr = unsafe { (bucket.byte_add(0x58) as *const *mut u32).read() };
    let cap_arr = unsafe { (bucket.byte_add(0x88) as *const *const u32).read() };
    if cur_arr.is_null() || delta_arr.is_null() || cap_arr.is_null() {
        return mask;
    }
    if pass_count <= 64 {
        let valid = if pass_count == 64 {
            u64::MAX
        } else {
            (1u64 << pass_count) - 1
        };
        let mut rem = mask & valid;
        let mut dropped = 0u64;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let c = unsafe { cur_arr.add(i).read() };
            if c >= unsafe { cap_arr.add(i).read() } {
                dropped |= 1u64 << i;
            } else {
                unsafe {
                    cur_arr.add(i).write(c.wrapping_add(1));
                    let d = delta_arr.add(i).read();
                    delta_arr.add(i).write(d.wrapping_add(1));
                }
            }
        }
        return mask & !dropped;
    }
    let mut i = 0u32;
    while i < unsafe { (bucket.byte_add(0x10C) as *const u32).read() } {
        let bit = 1u64 << (i & 63);
        if (mask & bit) != 0 {
            let idx = i as usize;
            let c = unsafe { cur_arr.add(idx).read() };
            if c >= unsafe { cap_arr.add(idx).read() } {
                mask &= !bit;
            } else {
                unsafe {
                    cur_arr.add(idx).write(c.wrapping_add(1));
                    let d = delta_arr.add(idx).read();
                    delta_arr.add(idx).write(d.wrapping_add(1));
                }
            }
        }
        i += 1;
    }
    mask
}

/// Read-first TTAS acquire on a single cacheline-isolated bucket spinlock.
/// When `PROF == true`, accumulates `PROF_CALLS`/`PROF_WAIT_TSC` for `4e93bd0`
/// (keeping `PROF_SPINS == 0` so `LARP_P78_LOCK_PROF=1` prints `h=Xus,w=Yus`).
///
/// # Safety
/// `lock_addr` points to a valid 1-byte `AtomicBool` in shared memory.
#[inline(always)]
unsafe fn acquire_bucket_lock<const PROF: bool>(lock_addr: usize) -> u64 {
    let lock = unsafe { &*(lock_addr as *const AtomicBool) };
    let t0 = if PROF {
        crate::subrender_order::rdtsc_now()
    } else {
        0
    };
    if lock.load(Ordering::Relaxed) || lock.swap(true, Ordering::Acquire) {
        loop {
            while lock.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
            if !lock.swap(true, Ordering::Acquire) {
                break;
            }
        }
    }
    if PROF {
        let t1 = crate::subrender_order::rdtsc_now();
        PROF_CALLS[PROF_SLOT_BUCKET_APPEND].fetch_add(1, Ordering::Relaxed);
        PROF_WAIT_TSC[PROF_SLOT_BUCKET_APPEND].fetch_add(t1.wrapping_sub(t0), Ordering::Relaxed);
        t1
    } else {
        0
    }
}

/// Releases a bucket spinlock acquired by [`acquire_bucket_lock`].
///
/// # Safety
/// Caller currently holds the lock at `lock_addr`.
#[inline(always)]
unsafe fn release_bucket_lock<const PROF: bool>(lock_addr: usize, t1: u64) {
    if PROF {
        let t2 = crate::subrender_order::rdtsc_now();
        PROF_HOLD_TSC[PROF_SLOT_BUCKET_APPEND].fetch_add(t2.wrapping_sub(t1), Ordering::Relaxed);
    }
    let lock = unsafe { &*(lock_addr as *const AtomicBool) };
    lock.store(false, Ordering::Release);
}

/// Follows `bucket->+0xE0` forward links lock-free, returning `None` if a cycle
/// or chain deeper than `MAX_BUCKET_FWD_DEPTH` is encountered.
///
/// # Safety
/// `bucket`, `ent_info`, `mat_entry`, and every followed `fwd` pointer must be readable.
#[inline]
unsafe fn collect_bucket_chain(
    root: *mut u8,
    ent_info: *const u8,
    mat_entry: *const u8,
    a7_r10: u8,
    fwd_info_fn: extern "win64" fn(*mut u8, u32) -> *const u8,
) -> Option<([*mut u8; MAX_BUCKET_FWD_DEPTH], usize)> {
    let mut chain = [std::ptr::null_mut::<u8>(); MAX_BUCKET_FWD_DEPTH];
    chain[0] = root;
    let mut len = 1usize;
    let fwd_flag = (unsafe { ent_info.byte_add(9).read() } & 0x80) != 0;
    if !fwd_flag {
        return Some((chain, len));
    }
    let edi = unsafe { (mat_entry as *const u32).read_unaligned() };
    let mut cur = root;
    loop {
        let fwd = unsafe { (cur.byte_add(0xE0) as *const *mut u8).read() };
        if fwd.is_null() {
            break;
        }
        let info = fwd_info_fn(fwd, edi);
        if info.is_null() {
            break;
        }
        let pass1 = (a7_r10 & 1) == 0 || unsafe { info.byte_add(0x62).read() } == 1;
        let pass2 = (edi & 0xF).wrapping_sub(9) > 1
            || (unsafe { info.byte_add(0x15A).read() } & 0xFD) != 0;
        let pass3 = (edi & 0x40) == 0 || unsafe { info.byte_add(0x61).read() } == 1;
        if !(pass1 && pass2 && pass3) {
            break;
        }
        if len >= MAX_BUCKET_FWD_DEPTH || chain[..len].contains(&fwd) {
            return None;
        }
        chain[len] = fwd;
        len += 1;
        cur = fwd;
    }
    Some((chain, len))
}

#[derive(Clone, Copy)]
struct BucketAppendArgs {
    bucket: *mut u8,
    ent_info: *const u8,
    mat_entry: *const u8,
    matrix: *const [f32; 4],
    a5_r12: u32,
    a6_r11: u8,
    a7_r10: u8,
    a8_r13: u32,
    a9_mask: u64,
    a10_r14: u8,
    a11_r15: u8,
    a12_skip: u8,
    a13_rbp: u8,
}

type BucketAppendFn = extern "win64" fn(
    *mut u8,
    *const u8,
    *const u8,
    *const [f32; 4],
    u32,
    u8,
    u8,
    u32,
    u64,
    u8,
    u8,
    u8,
    u8,
) -> u32;

/// Split-lock per-bucket implementation of `FN_BUCKET_APPEND` (`title+0x4E93BD0`).
///
/// # Safety
/// All pointers in `args` and `dcb0_slot_ptr` must follow the retail 1.0.2.1 contract,
/// `shared_base` must point to at least `SHARED_DATA_BYTES` zero-initialized bytes, and
/// `buckets_base` must be the base of the bucket array (for lock-slot selection).
unsafe fn bucket_append_impl<const PROF: bool>(
    shared_base: usize,
    buckets_base: usize,
    dcb0_slot_ptr: *const *const *const [[f32; 4]; 3],
    fwd_info_fn: extern "win64" fn(*mut u8, u32) -> *const u8,
    grow_idx_fn: extern "win64" fn(*mut u8, u32),
    stock_append_fn: BucketAppendFn,
    args: BucketAppendArgs,
) -> u32 {
    if args.bucket.is_null()
        || args.ent_info.is_null()
        || args.mat_entry.is_null()
        || args.matrix.is_null()
    {
        return u32::MAX;
    }

    // Common read-only early exits (identical for root and all forwarded buckets;
    // zero locks, zero `0x4DB8000` calls, zero matrix loads).
    let mat20 = unsafe { (args.mat_entry.byte_add(0x20) as *const usize).read_unaligned() };
    let mat18 = unsafe { (args.mat_entry.byte_add(0x18) as *const usize).read_unaligned() };
    let mat_ptr = if mat20 != 0 { mat20 } else { mat18 };
    if mat_ptr == 0 {
        return u32::MAX;
    }
    let d8 = unsafe { (args.ent_info.byte_add(0x08) as *const u64).read_unaligned() };
    if (d8 & BUCKET_MASK_VALID_BITS) == 0 {
        return u32::MAX;
    }

    let Some((chain, chain_len)) = (unsafe {
        collect_bucket_chain(
            args.bucket,
            args.ent_info,
            args.mat_entry,
            args.a7_r10,
            fwd_info_fn,
        )
    }) else {
        // Defensive fallback for unexpected cyclic/deep forward chains.
        let lock_addr = shared_base + OFF_LOCK_BUCKET;
        let t1 = unsafe { acquire_bucket_lock::<PROF>(lock_addr) };
        let r = stock_append_fn(
            args.bucket,
            args.ent_info,
            args.mat_entry,
            args.matrix,
            args.a5_r12,
            args.a6_r11,
            args.a7_r10,
            args.a8_r13,
            args.a9_mask,
            args.a10_r14,
            args.a11_r15,
            args.a12_skip,
            args.a13_rbp,
        );
        unsafe { release_bucket_lock::<PROF>(lock_addr, t1) };
        return r;
    };

    let d10 = unsafe { (args.ent_info.byte_add(0x10) as *const u32).read_unaligned() };
    let default_mask = (d8 >> 17) & BUCKET_MASK_FIELD_MASK;
    let dcb0_idx =
        (unsafe { (args.mat_entry.byte_add(0x38) as *const u64).read_unaligned() } >> 48) as u16;
    let mut prepared_mat: Option<[[f32; 4]; 4]> = None;
    let mut root_ret = u32::MAX;

    // Reverse iteration matches retail forwarding order: deepest target first, root last.
    // Holds at most ONE per-bucket lock at a time (strictly deadlock-free).
    for idx in (0..chain_len).rev() {
        let cur = chain[idx];
        let is_root = idx == 0;
        let skip = if is_root { args.a12_skip } else { 0 };
        if skip != 0 {
            continue;
        }
        let e9 = unsafe { cur.byte_add(0xE9).read() };
        let d0_12e = if (e9 | args.a13_rbp) == 1 {
            let d0 = unsafe { (args.ent_info as *const *const u8).read_unaligned() };
            if !d0.is_null() {
                let v = unsafe { (d0.byte_add(0x12E) as *const u16).read_unaligned() };
                if v == u16::MAX {
                    continue;
                }
                Some(v)
            } else {
                None
            }
        } else {
            None
        };

        let cap20 = unsafe { (cur.byte_add(0x20) as *const u32).read() };
        let len_atom = unsafe { AtomicU32::from_ptr(cur.byte_add(0x24) as *mut u32) };
        if len_atom.load(Ordering::Relaxed) >= cap20 {
            continue;
        }

        // Compute `dcb0[r15]` 3x3 matrix multiply ONCE outside all locks (shared by b1 + b0).
        let mat = *prepared_mat.get_or_insert_with(|| {
            let raw = unsafe { (args.matrix as *const [[f32; 4]; 4]).read_unaligned() };
            if dcb0_idx != u16::MAX && !dcb0_slot_ptr.is_null() {
                let arr = unsafe { dcb0_slot_ptr.read() };
                if !arr.is_null() {
                    let m_ptr = unsafe { arr.add(usize::from(dcb0_idx)).read() };
                    if !m_ptr.is_null() {
                        let m = unsafe { m_ptr.read_unaligned() };
                        return transform_instance_matrix(raw, &m);
                    }
                }
            }
            raw
        });

        let eb = unsafe { cur.byte_add(0xEB).read() };
        let e8 = unsafe { cur.byte_add(0xE8).read() };
        let (word_40, low24_48, high5_48) = pack_bucket_slot_fields(
            e9,
            eb,
            e8,
            d0_12e,
            d10,
            args.a5_r12,
            args.a6_r11,
            args.a7_r10,
            args.a8_r13,
            args.a10_r14,
            args.a11_r15,
            args.a13_rbp,
        );
        let mask_in = if is_root && args.a9_mask != 0 {
            args.a9_mask
        } else {
            default_mask
        };

        let lock_addr = shared_base + BUCKET_LOCK_OFFS[bucket_lock_index(cur as usize, buckets_base)];
        let t1 = unsafe { acquire_bucket_lock::<PROF>(lock_addr) };
        let slot = len_atom.load(Ordering::Relaxed);
        let slots_base = unsafe { (cur.byte_add(0x28) as *const *mut u8).read() };
        if slot >= cap20 || slots_base.is_null() {
            unsafe { release_bucket_lock::<PROF>(lock_addr, t1) };
            continue;
        }
        len_atom.store(slot.wrapping_add(1), Ordering::Relaxed);
        let mask_out = unsafe { bump_bucket_pass_counters(cur, mask_in) };

        let len44 = unsafe { (cur.byte_add(0x44) as *const u32).read() };
        let cap40 = unsafe { (cur.byte_add(0x40) as *const u32).read() };
        if len44 == cap40 {
            let grow = if len44 >= 2 { len44 >> 1 } else { 1 };
            grow_idx_fn(unsafe { cur.byte_add(0x40) }, len44.wrapping_add(grow));
        }
        let len44_now = unsafe { (cur.byte_add(0x44) as *const u32).read() };
        let arr48 = unsafe { (cur.byte_add(0x48) as *const *mut u16).read() };
        if !arr48.is_null() {
            unsafe { arr48.add(len44_now as usize).write(dcb0_idx) };
        }
        unsafe {
            (cur.byte_add(0x44) as *mut u32).write(len44_now.wrapping_add(1));
            let ed_ptr = cur.byte_add(0xED);
            ed_ptr.write(ed_ptr.read() | args.a10_r14);
            release_bucket_lock::<PROF>(lock_addr, t1);
        }

        // Write 96-byte slot payload OUTSIDE the bucket lock (slot index is uniquely owned).
        let word_48 =
            u64::from(low24_48) | ((mask_out << 24) & BUCKET_SLOT48_MASK_FIELD) | high5_48;
        unsafe {
            let slot_ptr = slots_base.add((slot as usize) * BUCKET_SLOT_BYTES);
            std::ptr::copy_nonoverlapping(mat.as_ptr().cast::<u8>(), slot_ptr, 64);
            (slot_ptr.byte_add(0x40) as *mut u32).write_unaligned(word_40);
            (slot_ptr.byte_add(0x48) as *mut u64).write_unaligned(word_48);
            (slot_ptr.byte_add(0x50) as *mut usize).write_unaligned(mat_ptr);
        }

        if is_root {
            root_ret = slot;
        }
    }

    root_ret
}

#[allow(clippy::too_many_arguments)]
extern "win64" fn p78_bucket_append_fast<const PROF: bool>(
    bucket: *mut u8,
    ent_info: *const u8,
    mat_entry: *const u8,
    matrix: *const [f32; 4],
    a5_r12: u32,
    a6_r11: u8,
    a7_r10: u8,
    a8_r13: u32,
    a9_mask: u64,
    a10_r14: u8,
    a11_r15: u8,
    a12_skip: u8,
    a13_rbp: u8,
) -> u32 {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let shared_base = DATA_SLAB.load(Ordering::Relaxed) + SHARED_DATA_OFF;
    // SAFETY: `base` and `DATA_SLAB` are published before any worker hook executes,
    // and target RVAs are verified retail 1.0.2.1 Win64 functions.
    unsafe {
        let fwd_info_fn: extern "win64" fn(*mut u8, u32) -> *const u8 =
            std::mem::transmute(base + FN_BUCKET_FWD_INFO);
        let grow_idx_fn: extern "win64" fn(*mut u8, u32) =
            std::mem::transmute(base + FN_BUCKET_IDX_GROW);
        let stock_append_fn: BucketAppendFn = std::mem::transmute(base + FN_BUCKET_APPEND);
        let dcb0_slot_ptr = (base + BSS_DCB0_PTR) as *const *const *const [[f32; 4]; 3];
        bucket_append_impl::<PROF>(
            shared_base,
            base + BSS_BUCKETS_ARRAY,
            dcb0_slot_ptr,
            fwd_info_fn,
            grow_idx_fn,
            stock_append_fn,
            BucketAppendArgs {
                bucket,
                ent_info,
                mat_entry,
                matrix,
                a5_r12,
                a6_r11,
                a7_r10,
                a8_r13,
                a9_mask,
                a10_r14,
                a11_r15,
                a12_skip,
                a13_rbp,
            },
        )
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
        &B0_SLICES_DONE.0,
        EXPECTED_SLICE_WORKERS.load(Ordering::Relaxed),
        JOIN_SPIN_ITERS,
        Some(&W0_JOIN_PARKED.0),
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

/// Emits R8's atomic delta replacement for `0x0029_2019` (`BNT-069`): recomputes
/// `delta = size_28 + size_20` directly from `[r14]` (matching `0x0029_1FB1..0x0029_1FEE`)
/// and executes `lock add qword ptr [bss_db10], rdx` so concurrent `LOCK_SWISS_A`
/// additions between `0x0029_1FF1` and `0x0029_2019` are never lost.
/// Preserves all registers except `rdx` and `RFLAGS` (both overwritten at `0x0029_2020`).
fn emit_db10_add_from_r14(cw: &mut CodeWriter, bss_db10: usize) -> anyhow::Result<usize> {
    cw.align(16);
    let entry = cw.pc();
    cw.emit(&[0x50]); // push rax
    cw.emit(&[0x31, 0xD2]); // xor edx, edx
    cw.emit(&[0x49, 0x83, 0x7E, 0x28, 0x00]); // cmp qword ptr [r14 + 0x28], 0
    let je_skip_28_a = cw.buf.len();
    cw.emit(&[0x74, 0x00]);
    cw.emit(&[0x41, 0xF6, 0x46, 0x09, 0x04]); // test byte ptr [r14 + 0x09], 4
    let je_skip_28_b = cw.buf.len();
    cw.emit(&[0x74, 0x00]);
    cw.emit(&[0x48, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00]); // mov rax, 0x0000_FFFF_FFFF_FFFF
    cw.emit(&[0x49, 0x23, 0x46, 0x40]); // and rax, qword ptr [r14 + 0x40]
    cw.emit(&[0x48, 0x89, 0xC2]); // mov rdx, rax
    let skip_28 = cw.buf.len();
    cw.buf[je_skip_28_a + 1] = u8::try_from(skip_28 - (je_skip_28_a + 2))?;
    cw.buf[je_skip_28_b + 1] = u8::try_from(skip_28 - (je_skip_28_b + 2))?;
    cw.emit(&[0x49, 0x83, 0x7E, 0x20, 0x00]); // cmp qword ptr [r14 + 0x20], 0
    let je_skip_20 = cw.buf.len();
    cw.emit(&[0x74, 0x00]);
    cw.emit(&[0x41, 0x8B, 0x46, 0x38]); // mov eax, dword ptr [r14 + 0x38]
    cw.emit(&[0x48, 0x01, 0xC2]); // add rdx, rax
    let skip_20 = cw.buf.len();
    cw.buf[je_skip_20 + 1] = u8::try_from(skip_20 - (je_skip_20 + 2))?;
    cw.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
    let jz_done = cw.buf.len();
    cw.emit(&[0x74, 0x00]);
    cw.emit_rel32_at(&[0xF0, 0x48, 0x01, 0x15], bss_db10)?; // lock add qword ptr [rip + bss_db10], rdx
    let done = cw.buf.len();
    cw.buf[jz_done + 1] = u8::try_from(done - (jz_done + 2))?;
    cw.emit(&[0x58, 0xC3]); // pop rax; ret
    Ok(entry)
}

/// Emits R8's atomic unsigned ceiling-raise stub for `0x0029_205F` and `0x0029_3615`
/// (`BNT-069`): atomically sets `[bss_db10] = max([bss_db10], rax)` via `lock cmpxchg`
/// so concurrent `LOCK_SWISS_A` additions are serialized and never overwritten downward.
/// Preserves `rax` and `rcx` (targets `0x0029_312b`/`0x0029_312e` do not read `RFLAGS`).
fn emit_db10_max_rax(cw: &mut CodeWriter, bss_db10: usize) -> anyhow::Result<usize> {
    cw.align(16);
    let entry = cw.pc();
    cw.emit(&[0x50, 0x51]); // push rax; push rcx
    cw.emit(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    cw.emit_rel32_at(&[0x48, 0x8B, 0x05], bss_db10)?; // mov rax, qword ptr [rip + bss_db10]
    let cmp_off = cw.buf.len();
    cw.emit(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
    let jae_done = cw.buf.len();
    cw.emit(&[0x73, 0x00]); // jae done
    cw.emit_rel32_at(&[0xF0, 0x48, 0x0F, 0xB1, 0x0D], bss_db10)?; // lock cmpxchg [rip + bss_db10], rcx
    let jne_retry = cw.buf.len();
    let rel_retry = i8::try_from(cmp_off as isize - (jne_retry + 2) as isize)?;
    cw.emit(&[0x75, rel_retry as u8]); // jne cmp_off (reuses rax loaded by cmpxchg)
    let done = cw.buf.len();
    cw.buf[jae_done + 1] = u8::try_from(done - (jae_done + 2))?;
    cw.emit(&[0x59, 0x58, 0xC3]); // pop rcx; pop rax; ret
    Ok(entry)
}

/// Pure gating helper (`NS3-4.2`) for registering `p78_upstream_snapshot_tap`:
/// active ONLY when `LARP_RT_SOA_VERIFY=1` needs it, keeping
/// `UPSTREAM_SNAPSHOT_TAP == 0` on default Release and `LARP_P78_DELTA_VERIFY=1`.
#[inline]
const fn snapshot_tap_needed(soa_verify: bool) -> bool {
    soa_verify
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
    cache_swiss_a_addrs(base + BSS_SWISS_A_ARRAY, swiss_cur_idx);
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
    // `BSS_DB10` (`title+0x0840_DB10`) MUST stay immediately visible in `.bss` (cannot be
    // deferred to `merge_worker_partitions`): `R8` reads it mid-dispatch against the RT/BLAS
    // memory ceiling (`p78_0291_mid.asm:140291ff1`, `p78_0291_tail.asm:140293857`) and
    // updates it atomically at `140292019` (delta `lock add`), `14029205f`, and `140293615`
    // (unsigned `lock cmpxchg` ceiling raise) (`BNT-069`).
    cw.align(16);
    let stub_lock_add_db10 = cw.pc();
    cw.emit_rel32_at(&[0xF0, 0x48, 0x01, 0x05], base + BSS_DB10)?;
    cw.emit(&[0xC3]);

    cw.align(16);
    let stub_lock_add_db10_rdi = cw.pc();
    cw.emit_rel32_at(&[0xF0, 0x48, 0x01, 0x3D], base + BSS_DB10)?;
    cw.emit(&[0xC3]);

    let stub_lock_add_db10_from_r14 = emit_db10_add_from_r14(&mut cw, base + BSS_DB10)?;
    let stub_max_db10_rax = emit_db10_max_rax(&mut cw, base + BSS_DB10)?;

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
    let relay_bucket_append_fast = cw.pc();
    let bucket_append_fn: usize = if prof_lock {
        p78_bucket_append_fast::<true> as *const () as usize
    } else {
        p78_bucket_append_fast::<false> as *const () as usize
    };
    cw.emit_abs_jmp(bucket_append_fn);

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

        // Leaf `LOCK_ITEMS` wrappers (reentrant via `holds_items`; used from ALL regions!).
        // `FN_BUCKET_APPEND` (`title+0x4E93BD0`) routes directly to the shared split-lock
        // per-bucket fast path (`relay_bucket_append_fast`).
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
        call_redirects_normal.push((base + FN_BUCKET_APPEND, relay_bucket_append_fast));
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
        call_redirects_swiss.push((base + FN_BUCKET_APPEND, relay_bucket_append_fast));
        call_redirects_swiss.extend_from_slice(&items_wrappers);

        // Redirects for R3 (already holds BOTH `LOCK_SWISS_A` and `LOCK_ITEMS`!).
        let call_redirects_r3: [(usize, usize); 4] = [
            (base + FN_D918_CAP, stub_d918_cap),
            (base + FN_647E_CAP, stub_647e_cap),
            (base + FN_647C_ALLOC, relay_atomic_647c),
            (base + FN_BUCKET_APPEND, relay_bucket_append_fast),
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

        // Note (`NS3-4.2`, verified against retail 1.0.2.1 `0x0029_1DCB..0x0029_264A`):
        // SwissTable B `prev` (`title+0x840D850[1 - cur]`) is mutated in place on `prev -> cur`
        // migrations (`[r14+0x8/+0x18/+0x46]` updates at `0x0029_2082..0x0029_2113` and
        // Robin-Hood back-shift deletion + `0x80` tombstone at `0x0029_2375..0x0029_2644`),
        // so `prev` cannot be probed read-only outside `OFF_LOCK_SWISS_B`. Unlocking across
        // `0x0029_27A3..0x0029_2F39` also requires proving transitive purity of `0x04EE_0570`
        // + in-flight bit-63 handling at `0x0029_1EF4`, so keep `LOCK_SWISS_B` held here.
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
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_2019 - rs, 7, 0xE8, stub_lock_add_db10_from_r14, &[0x48, 0x89, 0x15])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_205F - rs, 7, 0xE8, stub_max_db10_rax, &[0x48, 0x89, 0x05])?;
                    patch_rel32_in_clone(&mut cloned, cb, 0x0029_3615 - rs, 7, 0xE8, stub_max_db10_rax, &[0x48, 0x89, 0x05])?;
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
            // Dekker Store-Load handshake with W0's `DISPATCH_EPOCH.store(SeqCst)` +
            // `WORKERS_PARKED.load(SeqCst)`: `SeqCst` cannot relax to `Release` on x86-64 TSO
            // without risking a lost wakeup (50 ms stall).
            WORKERS_PARKED.fetch_add(1, Ordering::SeqCst);
            cur = DISPATCH_EPOCH.load(Ordering::SeqCst);
            while cur == last_word {
                unsafe {
                    let _ = larp_hle::wait_on_address(
                        (&raw const DISPATCH_EPOCH.0).cast::<c_void>(),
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
            let bucket = DISPATCH_BUCKET_B0.load(Ordering::Relaxed);
            entry(bucket);
            if prof {
                PROF_WORKER_TSC[w].fetch_add(
                    crate::subrender_order::rdtsc_now().wrapping_sub(wt0),
                    Ordering::Relaxed,
                );
            }
            // `SeqCst` pairs with `W0_JOIN_PARKED.store(true, SeqCst)` so `WakeByAddressSingle`
            // is skipped completely when `W0` is still working or spinning in userspace
            // (cannot relax on x86-64 TSO without risking an `INFINITE` lost-wakeup hang).
            if B0_SLICES_DONE.fetch_add(1, Ordering::SeqCst) + 1 >= expected
                && W0_JOIN_PARKED.load(Ordering::SeqCst)
            {
                unsafe {
                    WakeByAddressSingle((&raw const B0_SLICES_DONE.0).cast::<c_void>());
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
    let soa_verify = soa_verify_enabled();
    let delta_verify = p78_delta_verify_enabled();
    if any_p78_verify_active(soa_verify, delta_verify) {
        tracing::info!(
            soa_verify,
            delta_verify,
            "p78_parallel: retained-SoA parity verification enabled"
        );
    }
    if snapshot_tap_needed(soa_verify) {
        unsafe {
            larp_rt_soa_set_snapshot_tap(Some(p78_upstream_snapshot_tap));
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

    let prof = crate::subrender_lpt::p78_profile_enabled();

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

    let t0 = if prof {
        crate::subrender_order::rdtsc_now()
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
            // never reallocates `title+0x840DCB0` while `p78_bucket_append_fast` reads it outside bucket locks!
            let dcb0_cap = ((base + BSS_DCB0_CAP) as *const u32).read();
            let dcb0_len = ((base + BSS_DCB0_LEN) as *const u32).read();
            if dcb0_cap < dcb0_len.saturating_add(4096) {
                let grow_dcb0: extern "win64" fn(u32) = std::mem::transmute(base + FN_DCB0_GROW);
                grow_dcb0(dcb0_len.saturating_add(8192).max(4096));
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
            WakeByAddressAll((&raw const DISPATCH_EPOCH.0).cast::<c_void>());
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
    fn swiss_find_in_table_sse2_handles_high_slot_collision_and_wrap() {
        let mut groups = vec![0xFFu8; 2 * 0x790];
        let key: u64 = 0xDEAD_BEEF_0123_4567;
        let mut h = key ^ (key >> 33);
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        h ^= h >> 33;
        let h2 = (h & 0x7F) as u8;
        let g0 = ((h as u32) >> 7) & 1;
        let g1 = g0 ^ 1;
        let grp0 = (g0 as usize) * 0x790;
        let grp1 = (g1 as usize) * 0x790;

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

        // All tombstones (no 0x80 empty markers) must terminate and return 0.
        assert_eq!(unsafe { swiss_find_in_table(arr.as_ptr() as usize, 0, key) }, 0);

        // Home group has an h2 collision at slot 2 with a different key and no empty bytes,
        // so probing must wrap to `g1` and match `key` at slot 15 (bit 15 of movemask).
        groups[grp0 + 2] = h2;
        groups[grp0 + 0x10 + 2 * 0x78..grp0 + 0x18 + 2 * 0x78]
            .copy_from_slice(&(key ^ 0xFF00).to_le_bytes());
        groups[grp1..grp1 + 16].fill(0x80);
        groups[grp1 + 15] = h2;
        groups[grp1 + 0x10 + 15 * 0x78..grp1 + 0x18 + 15 * 0x78]
            .copy_from_slice(&key.to_le_bytes());
        let expected = groups.as_ptr() as usize + grp1 + 0x18 + 15 * 0x78;
        assert_eq!(unsafe { swiss_find_in_table(arr.as_ptr() as usize, 0, key) }, expected);

        // An empty slot (0x80) in the home group stops probing before visiting `g1`.
        groups[grp0 + 7] = 0x80;
        assert_eq!(unsafe { swiss_find_in_table(arr.as_ptr() as usize, 0, key) }, 0);
    }

    #[test]
    fn swiss_a_addr_cache_resolves_once_and_fails_closed_on_null_base() {
        let cur_idx_cache = AtomicUsize::new(0);
        let array_cache = AtomicUsize::new(0);
        assert_eq!(cached_swiss_a_addrs(&cur_idx_cache, &array_cache), None);
        assert_eq!(resolve_and_cache_swiss_a_addrs(&cur_idx_cache, &array_cache, 0), None);
        assert_eq!(cached_swiss_a_addrs(&cur_idx_cache, &array_cache), None);

        let img_origin = 0x1_4000_0000usize;
        let expected_cur =
            TitleDb::retail_1_0_2_1().resolve(img_origin, SymbolId::P78SwissCurIdx).unwrap();
        let expected_arr = img_origin + BSS_SWISS_A_ARRAY;
        assert_eq!(
            resolve_and_cache_swiss_a_addrs(&cur_idx_cache, &array_cache, img_origin),
            Some((expected_arr, expected_cur))
        );
        // Subsequent fast-path lookups read cached addresses directly without consulting TitleDb.
        assert_eq!(
            cached_swiss_a_addrs(&cur_idx_cache, &array_cache),
            Some((expected_arr, expected_cur))
        );
    }

    #[test]
    fn dispatch_hot_atomics_live_on_disjoint_cache_lines() {
        assert_eq!(std::mem::align_of::<CacheAligned<AtomicU32>>(), 64);
        assert_eq!(std::mem::align_of::<CacheAligned<AtomicBool>>(), 64);
        let addrs = [
            (&raw const DISPATCH_EPOCH.0) as usize,
            (&raw const B0_SLICES_DONE.0) as usize,
            (&raw const B0_SLICED_ACTIVE.0) as usize,
            (&raw const WORKERS_PARKED.0) as usize,
            (&raw const W0_JOIN_PARKED.0) as usize,
        ];
        for &a in &addrs {
            assert_eq!(a % 64, 0, "hot dispatch atomic {a:#x} not 64B-aligned");
        }
        let lines: std::collections::HashSet<usize> = addrs.into_iter().map(|a| a / 64).collect();
        assert_eq!(lines.len(), addrs.len(), "hot dispatch atomics share a cache line: {addrs:#x?}");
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
            OFF_LOCK_BUCKET_1 / 64,
            OFF_LOCK_BUCKET_2 / 64,
            OFF_LOCK_BUCKET_3 / 64,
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
            (OFF_LOCK_BUCKET_1, 1),
            (OFF_LOCK_BUCKET_2, 1),
            (OFF_LOCK_BUCKET_3, 1),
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
        assert_eq!(resolve_configured_chunk(None), 48);
        assert_eq!(resolve_configured_chunk(Some("0")), 48);
        assert_eq!(resolve_configured_chunk(Some("bogus")), 48);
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

    #[repr(align(16))]
    struct FakeBucket {
        bytes: [u8; 0x120],
    }

    impl FakeBucket {
        fn new(cap: u32, slots_ptr: *mut u8, idx_ptr: *mut u16, idx_cap: u32) -> Self {
            let mut b = Self { bytes: [0u8; 0x120] };
            b.write_u32(0x20, cap);
            b.write_usize(0x28, slots_ptr as usize);
            b.write_u32(0x40, idx_cap);
            b.write_usize(0x48, idx_ptr as usize);
            b
        }
        fn write_u32(&mut self, off: usize, v: u32) {
            self.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        fn read_u32(&self, off: usize) -> u32 {
            u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap())
        }
        fn write_usize(&mut self, off: usize, v: usize) {
            self.bytes[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        fn as_mut_ptr(&mut self) -> *mut u8 {
            self.bytes.as_mut_ptr()
        }
    }

    static TEST_FWD_BYTES: [std::sync::atomic::AtomicU8; 0x200] =
        [const { std::sync::atomic::AtomicU8::new(0) }; 0x200];
    static TEST_STOCK_FALLBACK_CALLS: AtomicU32 = AtomicU32::new(0);
    static TEST_GROW_CALLS: AtomicU32 = AtomicU32::new(0);
    static TEST_GROW_BUF: std::sync::Mutex<Vec<u16>> = std::sync::Mutex::new(Vec::new());

    extern "win64" fn fake_fwd_info(_fwd: *mut u8, _edi: u32) -> *const u8 {
        TEST_FWD_BYTES.as_ptr().cast::<u8>()
    }

    extern "win64" fn fake_grow_idx(arr_hdr: *mut u8, new_cap: u32) {
        TEST_GROW_CALLS.fetch_add(1, Ordering::Relaxed);
        let len = unsafe { (arr_hdr.byte_add(4) as *const u32).read() } as usize;
        let old_ptr = unsafe { (arr_hdr.byte_add(8) as *const *const u16).read() };
        let mut g = TEST_GROW_BUF.lock().unwrap();
        g.clear();
        g.resize(new_cap as usize, 0);
        if !old_ptr.is_null() && len > 0 {
            unsafe { std::ptr::copy_nonoverlapping(old_ptr, g.as_mut_ptr(), len) };
        }
        unsafe {
            (arr_hdr as *mut u32).write(new_cap);
            (arr_hdr.byte_add(8) as *mut *mut u16).write(g.as_mut_ptr());
        }
    }

    #[allow(clippy::too_many_arguments)]
    extern "win64" fn fake_stock_append(
        _bucket: *mut u8,
        _ent_info: *const u8,
        _mat_entry: *const u8,
        _matrix: *const [f32; 4],
        _a5: u32,
        _a6: u8,
        _a7: u8,
        _a8: u32,
        _a9: u64,
        _a10: u8,
        _a11: u8,
        _a12: u8,
        _a13: u8,
    ) -> u32 {
        TEST_STOCK_FALLBACK_CALLS.fetch_add(1, Ordering::Relaxed);
        0xCAFE
    }

    #[test]
    fn ns3_4_2_bucket_lock_index_and_matrix_and_pack_helpers() {
        let base = 0x1_0000_0000usize;
        for i in 0..BUCKET_LOCK_SLOTS {
            assert_eq!(bucket_lock_index(base + i * BUCKET_STRIDE, base), i);
        }
        assert!(bucket_lock_index(base + 7 * BUCKET_STRIDE, base) < BUCKET_LOCK_SLOTS);
        assert!(bucket_lock_index(base + 13, base) < BUCKET_LOCK_SLOTS);
        assert!(bucket_lock_index(0x5000, base) < BUCKET_LOCK_SLOTS);

        // `transform_instance_matrix`: 90-degree Z rotation scaled by 2, preserving row 3.
        let raw = [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ];
        let m = [
            [0.0, -2.0, 0.0, 99.0],
            [2.0, 0.0, 0.0, 88.0],
            [0.0, 0.0, 1.0, 77.0],
        ];
        let out = transform_instance_matrix(raw, &m);
        assert_eq!(out[0], [-10.0, -12.0, -14.0, -16.0]);
        assert_eq!(out[1], [2.0, 4.0, 6.0, 8.0]);
        assert_eq!(out[2], [9.0, 10.0, 11.0, 12.0]);
        assert_eq!(out[3], [13.0, 14.0, 15.0, 16.0]);

        // `pack_bucket_slot_fields`: flag=1 with `d0_12e = Some(0x15)` and `d10` bit 23 -> high_bit2 = 2.
        let (w40, l48, h48) = pack_bucket_slot_fields(
            1, 1, 0, Some(0x15), 1 << 23, 0x00AB_CDEF, 1, 0x42, 0x3FF, 0, 1, 0,
        );
        assert_eq!(w40, (0x42 << 24) | (1 << 23) | (0x15 << 10) | 0x3FF);
        assert_eq!(l48, 0x00AB_CDEF);
        assert_eq!(h48, u64::from(2u32 | 1 | 4) << 59);

        // `pack_bucket_slot_fields`: flag=0 + `e8 != 0` alpha mask shift (bit 22 ON vs OFF, bit 23 OFF).
        let d10_on = (255u32 << 24) | (1 << 22) | 0x30 | 0x05;
        let (w40_on, l48_on, h48_on) = pack_bucket_slot_fields(
            0, 0, 1, None, d10_on, 0x1234, 0, 0x80, 0x11, 1, 0, 0,
        );
        // 255 * 0.027450982f32 = 7.0 -> (!0u32 << 7) & 0x7f == 0 -> (0 | 0x80) ^ 0x7f == 0xFF
        assert_eq!(w40_on >> 24, 0xFF);
        assert_eq!(w40_on & 0x00FF_FFFF, 0x11 + (0x30 << 3));
        assert_eq!(l48_on, 0x1234 | (0x05 << 20));
        assert_eq!(h48_on, 0);

        let (w40_off, _, _) = pack_bucket_slot_fields(
            0, 0, 1, None, 0x30, 0, 0, 0x00, 0, 0, 0, 0,
        );
        assert_eq!(w40_off >> 24, 0x7F);
    }

    #[test]
    fn ns3_4_2_bump_bucket_pass_counters_sparse_cap_and_wide_fallback() {
        let mut cur = [0u32, 5, 1, 0];
        let mut delta = [10u32, 20, 30, 40];
        let cap = [2u32, 5, 9, 1];
        let mut b = FakeBucket::new(8, std::ptr::null_mut(), std::ptr::null_mut(), 0);
        b.write_u32(0x10C, 4);
        b.write_usize(0x38, cur.as_mut_ptr() as usize);
        b.write_usize(0x58, delta.as_mut_ptr() as usize);
        b.write_usize(0x88, cap.as_ptr() as usize);

        // Bit 0: 0->1, bit 1: 5>=5 (cleared!), bit 2: 1->2, bit 3: unset, bit 4: beyond pass_count (untouched).
        let out_mask = unsafe { bump_bucket_pass_counters(b.as_mut_ptr(), 0b1_0111) };
        assert_eq!(out_mask, 0b1_0101);
        assert_eq!(cur, [1, 5, 2, 0]);
        assert_eq!(delta, [11, 20, 31, 40]);

        // `pass_count == 0` leaves mask untouched.
        b.write_u32(0x10C, 0);
        assert_eq!(unsafe { bump_bucket_pass_counters(b.as_mut_ptr(), 0x55) }, 0x55);

        // `pass_count > 64` fallback matches x86 `btq` wrap behavior.
        let mut cur_w = vec![0u32; 66];
        let mut delta_w = vec![0u32; 66];
        let cap_w = vec![2u32; 66];
        b.write_u32(0x10C, 66);
        b.write_usize(0x38, cur_w.as_mut_ptr() as usize);
        b.write_usize(0x58, delta_w.as_mut_ptr() as usize);
        b.write_usize(0x88, cap_w.as_ptr() as usize);
        let out_w = unsafe { bump_bucket_pass_counters(b.as_mut_ptr(), 1u64 << 0) };
        assert_eq!(out_w, 1u64);
        assert_eq!(cur_w[0], 1);
        assert_eq!(cur_w[64], 1); // bit (64 & 63) == 0 wrapped!
        assert_eq!(delta_w[0], 1);
        assert_eq!(delta_w[64], 1);
    }

    #[test]
    fn ns3_4_2_bucket_append_impl_early_exits_fwd_chain_grow_and_prof() {
        let mut shared = vec![0u8; SHARED_DATA_BYTES];
        let shared_base = shared.as_mut_ptr() as usize;

        let mut b0_slots = vec![0xAAu8; 4 * BUCKET_SLOT_BYTES];
        let mut b1_slots = vec![0xBBu8; 4 * BUCKET_SLOT_BYTES];
        let mut b0_idx = vec![0u16; 1];
        let mut b1_idx = vec![0u16; 4];
        let mut b0 = FakeBucket::new(4, b0_slots.as_mut_ptr(), b0_idx.as_mut_ptr(), 1);
        let mut b1 = FakeBucket::new(4, b1_slots.as_mut_ptr(), b1_idx.as_mut_ptr(), 4);
        b0.write_usize(0xE0, b1.as_mut_ptr() as usize);
        b0.bytes[0xE9] = 1;

        let mut ent = [0u8; 0x20];
        let mut d0 = [0u8; 0x140];
        d0[0x12E..0x130].copy_from_slice(&0x0012u16.to_le_bytes());
        ent[0..8].copy_from_slice(&(d0.as_ptr() as usize).to_le_bytes());
        ent[8..16].copy_from_slice(&(1u64 << 17).to_le_bytes());
        ent[9] |= 0x80; // enable forwarding
        ent[0x10..0x14].copy_from_slice(&0x0000_0003u32.to_le_bytes());

        let m: [[f32; 4]; 3] = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
        ];
        let dcb0_entries: [*const [[f32; 4]; 3]; 1] = [&m as *const _];
        let dcb0_ptr: *const *const [[f32; 4]; 3] = dcb0_entries.as_ptr();

        let mut mat_entry = [0u8; 0x40];
        mat_entry[0..4].copy_from_slice(&0x49u32.to_le_bytes()); // type 9 + bit 0x40 + bit 0x01
        mat_entry[0x18..0x20].copy_from_slice(&0x1234_5678usize.to_le_bytes());
        mat_entry[0x38..0x40].copy_from_slice(&(0u64 << 48).to_le_bytes());

        let matrix: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [5.0, 6.0, 7.0, 1.0],
        ];
        let base_args = BucketAppendArgs {
            bucket: b0.as_mut_ptr(),
            ent_info: ent.as_ptr(),
            mat_entry: mat_entry.as_ptr(),
            matrix: matrix.as_ptr(),
            a5_r12: 0x111,
            a6_r11: 0,
            a7_r10: 1,
            a8_r13: 0x22,
            a9_mask: 0b101,
            a10_r14: 1,
            a11_r15: 0,
            a12_skip: 0,
            a13_rbp: 0,
        };

        // Enable all 3 fwd_info gate bytes (`+0x61`, `+0x62`, `+0x15a`).
        TEST_FWD_BYTES[0x61].store(1, Ordering::Relaxed);
        TEST_FWD_BYTES[0x62].store(1, Ordering::Relaxed);
        TEST_FWD_BYTES[0x15A].store(0x01, Ordering::Relaxed);
        let calls_before = PROF_CALLS[PROF_SLOT_BUCKET_APPEND].load(Ordering::Relaxed);
        let spins_before = PROF_SPINS[PROF_SLOT_BUCKET_APPEND].load(Ordering::Relaxed);
        let slot0 = unsafe {
            bucket_append_impl::<true>(
                shared_base,
                b0.as_mut_ptr() as usize,
                &dcb0_ptr,
                fake_fwd_info,
                fake_grow_idx,
                fake_stock_append,
                base_args,
            )
        };
        assert_eq!(slot0, 0);
        assert_eq!(b0.read_u32(0x24), 1);
        assert_eq!(b1.read_u32(0x24), 1);
        assert_eq!(b0.bytes[0xED], 1);
        assert_eq!(b1.bytes[0xED], 1);
        assert!(PROF_CALLS[PROF_SLOT_BUCKET_APPEND].load(Ordering::Relaxed) >= calls_before + 2);
        assert_eq!(PROF_SPINS[PROF_SLOT_BUCKET_APPEND].load(Ordering::Relaxed), spins_before);
        // Verify transformed matrix + row 3 + mat_ptr + mask_override(b0=0b101, b1=default=0b1).
        let read_f32 = |buf: &[u8], off: usize| f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        assert_eq!(read_f32(&b0_slots, 0), 2.0);
        assert_eq!(read_f32(&b0_slots, 0x14), 3.0);
        assert_eq!(read_f32(&b0_slots, 0x28), 4.0);
        assert_eq!(read_f32(&b0_slots, 0x30), 5.0);
        assert_eq!(read_f32(&b1_slots, 0), 2.0);
        let b0_w48 = u64::from_le_bytes(b0_slots[0x48..0x50].try_into().unwrap());
        let b1_w48 = u64::from_le_bytes(b1_slots[0x48..0x50].try_into().unwrap());
        assert_eq!((b0_w48 >> 24) & BUCKET_MASK_FIELD_MASK, 0b101);
        assert_eq!((b1_w48 >> 24) & BUCKET_MASK_FIELD_MASK, 0b1);

        // `a12_skip = 1` on root still forwards to `b1`, returns `u32::MAX`, and triggers `grow_idx_fn` on `b0` next.
        let mut skip_args = base_args;
        skip_args.a12_skip = 1;
        let skip_ret = unsafe {
            bucket_append_impl::<false>(
                shared_base,
                b0.as_mut_ptr() as usize,
                &dcb0_ptr,
                fake_fwd_info,
                fake_grow_idx,
                fake_stock_append,
                skip_args,
            )
        };
        assert_eq!(skip_ret, u32::MAX);
        assert_eq!(b1.read_u32(0x24), 2);
        assert_eq!(b0.read_u32(0x24), 1);

        // Second append to `b0` triggers `fake_grow_idx` (cap 1 -> 2).
        let grows_before = TEST_GROW_CALLS.load(Ordering::Relaxed);
        let slot1 = unsafe {
            bucket_append_impl::<false>(
                shared_base,
                b0.as_mut_ptr() as usize,
                &dcb0_ptr,
                fake_fwd_info,
                fake_grow_idx,
                fake_stock_append,
                base_args,
            )
        };
        assert_eq!(slot1, 1);
        assert_eq!(TEST_GROW_CALLS.load(Ordering::Relaxed), grows_before + 1);
        assert_eq!(b0.read_u32(0x40), 2);
        assert_eq!(b0.read_u32(0x44), 2);

        // Early exits: `mat_ptr == 0`, `mask_valid == 0`, and `d0_12e == 0xffff` return `u32::MAX` without mutating.
        let mut zero_mat = mat_entry;
        zero_mat[0x18..0x20].fill(0);
        let mut a_zm = base_args;
        a_zm.mat_entry = zero_mat.as_ptr();
        assert_eq!(
            unsafe {
                bucket_append_impl::<false>(
                    shared_base, b0.as_mut_ptr() as usize, &dcb0_ptr,
                    fake_fwd_info, fake_grow_idx, fake_stock_append, a_zm,
                )
            },
            u32::MAX
        );
        d0[0x12E..0x130].copy_from_slice(&0xFFFFu16.to_le_bytes());
        assert_eq!(
            unsafe {
                bucket_append_impl::<false>(
                    shared_base, b0.as_mut_ptr() as usize, &dcb0_ptr,
                    fake_fwd_info, fake_grow_idx, fake_stock_append, base_args,
                )
            },
            u32::MAX
        );
        assert_eq!(b0.read_u32(0x24), 2);

        // Forwarding cycle (`b0 -> b0`) falls back cleanly to `stock_append_fn`.
        let fb_before = TEST_STOCK_FALLBACK_CALLS.load(Ordering::Relaxed);
        let b0_self = b0.as_mut_ptr() as usize;
        b0.write_usize(0xE0, b0_self);
        d0[0x12E..0x130].copy_from_slice(&0x0012u16.to_le_bytes());
        let cyc_ret = unsafe {
            bucket_append_impl::<false>(
                shared_base, b0.as_mut_ptr() as usize, &dcb0_ptr,
                fake_fwd_info, fake_grow_idx, fake_stock_append, base_args,
            )
        };
        assert_eq!(cyc_ret, 0xCAFE);
        assert_eq!(TEST_STOCK_FALLBACK_CALLS.load(Ordering::Relaxed), fb_before + 1);
    }

    #[test]
    fn ns3_4_2_bucket_append_impl_concurrent_8_threads_disjoint_slots() {
        use std::sync::{Arc, Barrier};

        const THREADS: usize = MAX_WORKERS;
        const PER_THREAD: usize = 64;
        const TOTAL: usize = THREADS * PER_THREAD;

        let mut shared = vec![0u8; SHARED_DATA_BYTES];
        let mut slots = vec![0u8; TOTAL * BUCKET_SLOT_BYTES];
        let mut idxs = vec![0u16; TOTAL];
        let mut cur_cnt = [0u32; 2];
        let mut delta_cnt = [0u32; 2];
        let cap_cnt = [TOTAL as u32; 2];
        let mut bucket = FakeBucket::new(
            TOTAL as u32,
            slots.as_mut_ptr(),
            idxs.as_mut_ptr(),
            TOTAL as u32,
        );
        bucket.write_u32(0x10C, 2);
        bucket.write_usize(0x38, cur_cnt.as_mut_ptr() as usize);
        bucket.write_usize(0x58, delta_cnt.as_mut_ptr() as usize);
        bucket.write_usize(0x88, cap_cnt.as_ptr() as usize);
        let b_ptr = bucket.as_mut_ptr() as usize;
        let shared_base = shared.as_mut_ptr() as usize;
        let barrier = Arc::new(Barrier::new(THREADS));
        let seen: Arc<Vec<AtomicU32>> = Arc::new((0..TOTAL).map(|_| AtomicU32::new(0)).collect());

        let mut handles = Vec::with_capacity(THREADS);
        for t in 0..THREADS {
            let barrier = Arc::clone(&barrier);
            let seen = Arc::clone(&seen);
            handles.push(std::thread::spawn(move || {
                let mut ent = [0u8; 0x20];
                ent[8..16].copy_from_slice(&(0b11u64 << 17).to_le_bytes());
                let mut mat_entry = [0u8; 0x40];
                mat_entry[0x18..0x20].copy_from_slice(&((t + 1) * 0x1000).to_le_bytes());
                mat_entry[0x38..0x40].copy_from_slice(&(u64::from(u16::MAX) << 48).to_le_bytes());
                let mat: [[f32; 4]; 4] = [[t as f32; 4]; 4];
                let dcb0_null: *const *const [[f32; 4]; 3] = std::ptr::null();
                barrier.wait();
                for j in 0..PER_THREAD {
                    let s = unsafe {
                        bucket_append_impl::<false>(
                            shared_base,
                            b_ptr,
                            &dcb0_null,
                            fake_fwd_info,
                            fake_grow_idx,
                            fake_stock_append,
                            BucketAppendArgs {
                                bucket: b_ptr as *mut u8,
                                ent_info: ent.as_ptr(),
                                mat_entry: mat_entry.as_ptr(),
                                matrix: mat.as_ptr(),
                                a5_r12: (t * 100 + j) as u32,
                                a6_r11: 0,
                                a7_r10: 0,
                                a8_r13: 0,
                                a9_mask: 0,
                                a10_r14: 0,
                                a11_r15: 0,
                                a12_skip: 0,
                                a13_rbp: 0,
                            },
                        )
                    };
                    assert!((s as usize) < TOTAL, "bad slot {s}");
                    assert_eq!(seen[s as usize].fetch_add(1, Ordering::Relaxed), 0, "dup slot {s}");
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(bucket.read_u32(0x24), TOTAL as u32);
        assert_eq!(bucket.read_u32(0x44), TOTAL as u32);
        assert_eq!(cur_cnt[0], TOTAL as u32);
        assert_eq!(cur_cnt[1], TOTAL as u32);
        assert_eq!(delta_cnt[0], TOTAL as u32);
        assert_eq!(delta_cnt[1], TOTAL as u32);
        for (i, c) in seen.iter().enumerate() {
            assert_eq!(c.load(Ordering::Relaxed), 1, "slot {i} count");
            let off = i * BUCKET_SLOT_BYTES;
            let mat_ptr = usize::from_le_bytes(slots[off + 0x50..off + 0x58].try_into().unwrap());
            assert!(mat_ptr >= 0x1000 && mat_ptr <= THREADS * 0x1000 && mat_ptr % 0x1000 == 0);
            let t = (mat_ptr / 0x1000) - 1;
            let m0 = f32::from_le_bytes(slots[off..off + 4].try_into().unwrap());
            assert_eq!(m0, t as f32, "slot {i} matrix torn");
            let w48 = u64::from_le_bytes(slots[off + 0x48..off + 0x50].try_into().unwrap());
            assert_eq!((w48 >> 24) & BUCKET_MASK_FIELD_MASK, 0b11);
            assert_eq!((w48 & 0x3FFF) / 100, t as u64);
        }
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
// `V6-E4` / `NS3-4.2`: RT scene-graph FFI bridge + `LARP_RT_SOA_VERIFY=0|1`
// snapshot parity tap. Dead fail-closed `LARP_P78_UPSTREAM_BYPASS` and retired
// `LARP_RT_UPSTREAM_SOA` plumbing were deleted in `NS3-4.2`/`NS3-4.4`.

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct RawGuestInstDesc([u32; 16]);

unsafe extern "C" {
    fn larp_rt_soa_verify_enabled() -> u32;
    fn larp_rt_p78_delta_verify_enabled() -> u32;
    fn larp_rt_p78_delta_stats(
        out_patched: *mut u64,
        out_skipped: *mut u64,
        out_verify_mismatches: *mut u64,
    );
    fn larp_rt_soa_verify_serial(frame_epoch: u64, serial_count: u32, serial_hash: u64);
    fn larp_rt_soa_set_snapshot_tap(
        cb: Option<extern "C" fn(*const RawGuestInstDesc, usize, u64)>,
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

static SOA_VERIFY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static P78_DELTA_VERIFY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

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

/// Live parity-verification callback registered with `larp-gpu::rt::scene_graph`
/// only when `LARP_RT_SOA_VERIFY=1`.
extern "C" fn p78_upstream_snapshot_tap(
    ptr: *const RawGuestInstDesc,
    len: usize,
    frame_epoch: u64,
) {
    if ptr.is_null() || len == 0 || !soa_verify_enabled() {
        return;
    }
    let mut serial_count = 0u32;
    let mut serial_hash = 0u64;
    // SAFETY: `larp-gpu` guarantees `ptr` references `len` initialized `RawGuestInstDesc` items.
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

#[cfg(test)]
mod upstream_soa_tests {
    use super::*;

    #[test]
    fn ns3_4_2_p78_delta_verify_combines_with_soa_verify() {
        assert!(!any_p78_verify_active(false, false));
        assert!(any_p78_verify_active(true, false));
        assert!(any_p78_verify_active(false, true));
        assert!(any_p78_verify_active(true, true));
    }

    #[test]
    fn ns3_4_2_ttas_647a_stub_decodes_and_default_release_skips_upstream_tap() {
        // Snapshot tap stays unregistered (0) on default Release and `LARP_P78_DELTA_VERIFY=1`,
        // activating only for explicit `LARP_RT_SOA_VERIFY=1`.
        assert!(!snapshot_tap_needed(false));
        assert!(snapshot_tap_needed(true));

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
    fn bnt_069_r8_db10_atomic_stubs_decode_with_locked_rmw_and_exact_targets() {
        let stub_va = 0x1_4000_0000usize;
        let bss_addr = stub_va + 0x2000;

        // 1. `emit_db10_add_from_r14` (`0x0029_2019`): locked delta add to `bss_addr`.
        let mut cw = CodeWriter::new(stub_va, 0x100);
        let add_entry = emit_db10_add_from_r14(&mut cw, bss_addr).unwrap();
        assert_eq!(add_entry, stub_va);
        let add_end = stub_va + cw.buf.len();
        let mut dec = Decoder::with_ip(64, &cw.buf, stub_va as u64, DecoderOptions::NONE);
        let mut saw_lock_add = false;
        let mut saw_ret = false;
        while dec.can_decode() {
            let ins = dec.decode();
            assert!(!ins.is_invalid(), "invalid insn in db10 add stub at {:#x}", ins.ip());
            if ins.mnemonic() == iced_x86::Mnemonic::Add && ins.has_lock_prefix() {
                assert_eq!(ins.ip_rel_memory_address() as usize, bss_addr);
                saw_lock_add = true;
            }
            if ins.mnemonic() == iced_x86::Mnemonic::Je {
                let target = ins.near_branch_target() as usize;
                assert!(target > ins.ip() as usize && target < add_end);
            }
            if ins.mnemonic() == iced_x86::Mnemonic::Ret {
                saw_ret = true;
            }
        }
        assert!(saw_lock_add && saw_ret);

        // 2. `emit_db10_max_rax` (`0x0029_205F` / `0x0029_3615`): locked unsigned max CAS loop.
        let mut cw2 = CodeWriter::new(stub_va, 0x100);
        let max_entry = emit_db10_max_rax(&mut cw2, bss_addr).unwrap();
        assert_eq!(max_entry, stub_va);
        let max_end = stub_va + cw2.buf.len();
        let mut dec2 = Decoder::with_ip(64, &cw2.buf, stub_va as u64, DecoderOptions::NONE);
        let mut saw_lock_cmpxchg = false;
        let mut saw_jae = false;
        let mut saw_jne = false;
        let mut cmp_ip = 0usize;
        while dec2.can_decode() {
            let ins = dec2.decode();
            assert!(!ins.is_invalid(), "invalid insn in db10 max stub at {:#x}", ins.ip());
            match ins.mnemonic() {
                iced_x86::Mnemonic::Cmp => cmp_ip = ins.ip() as usize,
                iced_x86::Mnemonic::Cmpxchg if ins.has_lock_prefix() => {
                    assert_eq!(ins.ip_rel_memory_address() as usize, bss_addr);
                    saw_lock_cmpxchg = true;
                }
                iced_x86::Mnemonic::Jae => {
                    let target = ins.near_branch_target() as usize;
                    assert!(target > ins.ip() as usize && target < max_end);
                    saw_jae = true;
                }
                iced_x86::Mnemonic::Jne => {
                    assert_eq!(ins.near_branch_target() as usize, cmp_ip);
                    saw_jne = true;
                }
                _ => {}
            }
        }
        assert!(saw_lock_cmpxchg && saw_jae && saw_jne);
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
