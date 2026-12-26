//! Native compute (Mangrove DC-NATIVE-1..3): console compute programs whose ALGORITHM is
//! reimplemented for the host GPU, selected per dispatch where the runtime contract is proven,
//! falling back to the translated shader everywhere else.
//!
//! Switches (read once at launch): `LARP_NATIVE_<HASH8>` (`LARP_NATIVE_F8425D3C`,
//! `LARP_NATIVE_87DF9971`, `LARP_NATIVE_915ED81E`, `LARP_NATIVE_8BBCBDA6`):
//! - `0` (default): off — dispatch path stays untouched.
//! - `1` / `on` / `fused`: native fused/CBank form.
//! - `exact`: bit-exact / group-shared control variant.
//! - `check` / `check-exact`: runs both native & translated passes into scratch, comparing
//!   results in-place and logging per-frame error counts (`native compute` in the log).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use larp_shader::RootType;

include!(concat!(env!("OUT_DIR"), "/native_programs.rs"));

/// What a program's switch says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Fused,
    Exact,
    Check,
    CheckExact,
}

impl Mode {
    fn parse(v: Option<&str>) -> Mode {
        match v.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("1" | "on" | "fused") => Mode::Fused,
            Some("exact") => Mode::Exact,
            Some("check") => Mode::Check,
            Some("check-exact") => Mode::CheckExact,
            _ => Mode::Off,
        }
    }

    fn variant(self) -> &'static str {
        match self {
            Mode::Fused | Mode::Off => "fused",
            Mode::Exact => "exact",
            Mode::Check => "check",
            Mode::CheckExact => "check-exact",
        }
    }

    fn compare(self) -> Option<&'static str> {
        match self {
            Mode::Check => Some("compare"),
            Mode::CheckExact => Some("compare-exact"),
            _ => None,
        }
    }

    pub(crate) fn checks(self) -> bool {
        matches!(self, Mode::Check | Mode::CheckExact)
    }

    /// DC-NATIVE-3: whether this mode's variant reads the prepass's constant buffer.
    pub(crate) fn konst(self) -> bool {
        matches!(self, Mode::Fused | Mode::Check)
    }
}

/// Check-mode tolerance for fused FP16 GEMM (`NATIVE_TOL`, `build.rs`).
pub(crate) const FUSED_TOL_ULP: u32 = 8;

/// How a program's check mode compares.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CheckKind {
    /// Native writes to scratch, translation runs, then compare pass counts differences.
    Half { tol_ulp: u32 },
    /// Translation runs first, then native check compares in-place and restores (`native_check.hlsli`).
    Texel { dword: u32, tol_rel: f32, tol_abs: f32 },
}

/// Static interface contract checked once per host pipeline before admitting native code.
pub(crate) struct Contract {
    pub(crate) user_data: &'static [(u32, RootType, u8, u32)],
    pub(crate) root_srvs: &'static [u8],
    pub(crate) half_places: &'static [(u8, u32)],
    pub(crate) threads: [u32; 3],
    pub(crate) samplers: &'static [[u32; 4]],
    pub(crate) global_samplers_mask: u32,
    pub(crate) konst: Option<u32>,
    pub(crate) tables: &'static [u8],
    pub(crate) check: CheckKind,
}

/// A native compute program shipped in `shaders/native/`.
pub(crate) struct Native {
    pub(crate) hash: &'static str,
    pub(crate) switch: &'static str,
    pub(crate) contract: Contract,
}

/// The 4 unreplaced Mangrove native compute programs shipped in ButterCream
/// (`34fb51b8`, `940c2635`, `2dc364df` already have faster BC HLSL replacements in `shaders/replace/`).
pub(crate) static NATIVES: &[Native] = &[
    // DC-NATIVE-1: FP16 GEMM (16x16 threads, native HMUL2/HFMA2/HADD packed half2 math).
    Native {
        hash: "f8425d3c03df62a0",
        switch: "LARP_NATIVE_F8425D3C",
        contract: Contract {
            user_data: &[(4, RootType::Table, 0, 0)],
            root_srvs: &[larp_shader::emit::SLOT_TABLES],
            half_places: &[(0, 0), (0, 8), (0, 16)],
            threads: [16, 16, 1],
            samplers: &[],
            tables: &[0],
            global_samplers_mask: 0,
            konst: None,
            check: CheckKind::Half { tol_ulp: FUSED_TOL_ULP },
        },
    },
    // DC-NATIVE-3: volumetric scattering gathers (CS_Gather_Classified_19 / _3 / _2) with
    // 1-thread CBank prepass hoisting dispatch-uniform march prologue values out of VGPRs.
    Native { hash: "87df99711607dd60", switch: "LARP_NATIVE_87DF9971", contract: FOG_WAVE },
    Native { hash: "915ed81ea580a276", switch: "LARP_NATIVE_915ED81E", contract: FOG_WAVE },
    Native { hash: "8bbcbda6008eaa37", switch: "LARP_NATIVE_8BBCBDA6", contract: FOG_8X4 },
];

const FOG_USER_DATA: &[(u32, RootType, u8, u32)] = &[
    (4, RootType::Table, 0, 0),
    (5, RootType::Table, 1, 0),
    (7, RootType::Other(larp_shader::emit::USER_GROUP_BASE), 0, 0),
];
const FOG_WAVE: Contract = Contract {
    user_data: FOG_USER_DATA,
    root_srvs: &[larp_shader::emit::SLOT_TABLES, larp_shader::emit::SLOT_SHIFTS],
    half_places: &[],
    // Console CS header is (8, 4, 1); `87df9971`/`915ed81e` only read `SV_GroupIndex` (0..31).
    threads: [8, 4, 1],
    samplers: &[],
    tables: &[0, 1],
    global_samplers_mask: 0x234f,
    konst: Some(6),
    check: CheckKind::Texel { dword: 3, tol_rel: 0.0, tol_abs: 0.0 },
};
const FOG_8X4: Contract = Contract { threads: [8, 4, 1], ..FOG_WAVE };

/// Why a dispatch of a native candidate ran the translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Refusal {
    Interface = 0,
    Replaced,
    Pipeline,
    Table,
    NoView,
    Format,
    Shape,
    Scratch,
    TooLarge,
    Konst,
}

const REFUSALS: usize = 10;
const REFUSAL_NAMES: [&str; REFUSALS] = [
    "interface",
    "replaced",
    "pipeline",
    "table",
    "no view",
    "format",
    "shape",
    "scratch",
    "too large",
    "constants",
];

struct Counts {
    candidates: AtomicU64,
    native: AtomicU64,
    checked: AtomicU64,
    refused: [AtomicU64; REFUSALS],
}

static COUNTS: [Counts; NATIVES.len()] = [const {
    Counts {
        candidates: AtomicU64::new(0),
        native: AtomicU64::new(0),
        checked: AtomicU64::new(0),
        refused: [const { AtomicU64::new(0) }; REFUSALS],
    }
}; NATIVES.len()];

fn index_of(hash: &str) -> Option<usize> {
    NATIVES.iter().position(|n| n.hash == hash)
}

/// The switch of program `i`, read once.
pub(crate) fn mode(i: usize) -> Mode {
    static MODES: OnceLock<Vec<Mode>> = OnceLock::new();
    MODES.get_or_init(|| {
        NATIVES
            .iter()
            .map(|n| {
                let m = Mode::parse(std::env::var(n.switch).ok().as_deref());
                if m != Mode::Off {
                    tracing::info!(program = n.hash, switch = n.switch, mode = ?m, "native compute: on");
                }
                m
            })
            .collect()
    })[i]
}

/// Whether any native program is switched on (fast check so default-off adds zero overhead).
#[inline]
pub(crate) fn any_on() -> bool {
    static ANY: OnceLock<bool> = OnceLock::new();
    *ANY.get_or_init(|| (0..NATIVES.len()).any(|i| mode(i) != Mode::Off))
}

/// Fast non-counting predicate for excluding active native compute pipelines from MDEI batching.
#[inline]
pub(crate) fn is_candidate_enabled(p: &crate::pipeline::host::HostPipeline) -> bool {
    if !p.compute || !any_on() {
        return false;
    }
    p.stages
        .first()
        .and_then(|s| index_of(&s.shader.hash))
        .is_some_and(|i| mode(i) != Mode::Off)
}

/// Whether `t`'s translation lays the program out as `c` requires.
pub(crate) fn interface_holds(c: &Contract, t: &larp_shader::emit::HostShader) -> bool {
    let mut ud: Vec<(u32, RootType, u8, u32)> = t
        .user_data
        .iter()
        .map(|u| (u.index, u.root, u.slot, u.dword))
        .collect();
    ud.sort_by_key(|u| u.0);
    let mut half = t.half_views.clone();
    half.sort_unstable();
    let mut want_half = c.half_places.to_vec();
    want_half.sort_unstable();
    // Accept either `t.root_srvs == c.root_srvs` or `c.root_srvs` subset when BC's
    // `LARP_PACKED_T252` eliminated `SLOT_SHIFTS` (`t253`) on the translated shader
    // (GlobalCompute always binds `t253` at param 0 so native HLSL reads it safely).
    let srvs_ok = t.root_srvs == c.root_srvs
        || (t.packed_t252
            && c.root_srvs == [larp_shader::emit::SLOT_TABLES, larp_shader::emit::SLOT_SHIFTS]
            && t.root_srvs == [larp_shader::emit::SLOT_TABLES]);
    ud == c.user_data
        && srvs_ok
        && t.root_cbvs.is_empty()
        && t.root_uavs.is_empty()
        && t.root_indexed_views.is_empty()
        && half == want_half
        && t.samplers == c.samplers
        && t.static_samplers.is_empty()
        && t.global_samplers_mask == c.global_samplers_mask
        && (c.global_samplers_mask == 0 || larp_shader::emit::global_root_sig_enabled())
}

/// Returns candidate index if `p` is an active native compute program, and increments candidates.
pub(crate) fn candidate(p: &crate::pipeline::host::HostPipeline) -> Option<usize> {
    if !p.compute {
        return None;
    }
    let stage = p.stages.first()?;
    let i = index_of(&stage.shader.hash)?;
    if mode(i) == Mode::Off {
        return None;
    }
    COUNTS[i].candidates.fetch_add(1, Relaxed);
    report(false);
    Some(i)
}

pub(crate) fn refused(i: usize, why: Refusal) {
    COUNTS[i].refused[why as usize].fetch_add(1, Relaxed);
    let n = COUNTS[i].refused[why as usize].load(Relaxed);
    if n == 1 {
        tracing::info!(
            program = NATIVES[i].hash,
            why = REFUSAL_NAMES[why as usize],
            "native compute: a dispatch ran the translation (first of its reason)"
        );
    }
}

pub(crate) fn ran_native(i: usize) {
    COUNTS[i].native.fetch_add(1, Relaxed);
}

/// Static keys checked once per `(pso, root)` pair.
pub(crate) fn static_keys(i: usize, p: &crate::pipeline::host::HostPipeline) -> Result<(), Refusal> {
    static KEYED: Mutex<Vec<(usize, usize, Result<(), Refusal>)>> = Mutex::new(Vec::new());
    let key = (p.pso.as_raw() as usize, p.root.as_raw() as usize);
    let mut keyed = KEYED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(k) = keyed.iter().find(|k| (k.0, k.1) == key) {
        return k.2;
    }
    let found = static_keys_of(i, p);
    keyed.push((key.0, key.1, found));
    found
}

fn static_keys_of(i: usize, p: &crate::pipeline::host::HostPipeline) -> Result<(), Refusal> {
    let t = p.stages[0].translated();
    if t.replaced {
        return Err(Refusal::Replaced);
    }
    if !interface_holds(&NATIVES[i].contract, &t.host) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                program = NATIVES[i].hash,
                user_data = ?t.host.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect::<Vec<_>>(),
                root_srvs = ?t.host.root_srvs,
                root_cbvs = ?t.host.root_cbvs,
                root_uavs = ?t.host.root_uavs,
                root_indexed_views = ?t.host.root_indexed_views,
                half_views = ?t.host.half_views,
                samplers = t.host.samplers.len(),
                static_samplers = t.host.static_samplers.len(),
                global_samplers_mask = format_args!("{:#x}", t.host.global_samplers_mask),
                packed_t252 = t.host.packed_t252,
                global_root_sig = larp_shader::emit::global_root_sig_enabled(),
                "native compute: the translation's interface is not the one the native code was written against; the translation runs"
            );
        });
        return Err(Refusal::Interface);
    }
    if t.threads.is_some_and(|g| g != NATIVES[i].contract.threads) {
        return Err(Refusal::Interface);
    }
    Ok(())
}

struct Made {
    pso_of: usize,
    root_of: usize,
    variant: &'static str,
    pso: ID3D12PipelineState,
    first_bind: std::sync::Arc<crate::pipeline::host::FirstBind>,
    _root: ID3D12RootSignature,
}

// SAFETY: D3D12 pipeline states and root signatures are free-threaded objects.
unsafe impl Send for Made {}

static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());

fn dxil(i: usize, variant: &str) -> Option<&'static [u8]> {
    let heap = larp_shader::emit::view_heap_limit().wrapping_add(1);
    PROGRAMS
        .iter()
        .find(|(h, v, s, _)| *h == NATIVES[i].hash && *v == variant && *s == heap)
        .map(|(.., d)| *d)
}

/// `LARP_NATIVE_AHEAD` (default ON; `0`/`off`/`false`/`no` disables): prebuild
/// enabled native compute PSO variants off-thread during host pipeline creation
/// (`Mangrove 5765dd7`), eliminating first-dispatch shader compile hitches.
#[inline]
pub(crate) fn ahead_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_NATIVE_AHEAD").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// Program `i`'s `variant` as a PSO with host pipeline `p`'s root signature, cached for the run.
/// Releases `MADE` across `CreateComputePipelineState` so background `ahead()` builds never
/// block recording threads looking up already-built native PSOs.
pub(crate) fn pso(
    i: usize,
    variant: &'static str,
    p: &crate::pipeline::host::HostPipeline,
) -> Option<(ID3D12PipelineState, std::sync::Arc<crate::pipeline::host::FirstBind>)> {
    let (pso_of, root_of) = (p.pso.as_raw() as usize, p.root.as_raw() as usize);
    {
        let made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = made.iter().find(|m| m.pso_of == pso_of && m.root_of == root_of && m.variant == variant) {
            return Some((m.pso.clone(), std::sync::Arc::clone(&m.first_bind)));
        }
    }
    let code = dxil(i, variant)?;
    let host = crate::host::host()?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: borrowed pointer never released by D3D12_COMPUTE_PIPELINE_STATE_DESC.
        pRootSignature: unsafe { std::mem::transmute_copy(&p.root) },
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    // SAFETY: live device and bytecode slice.
    match unsafe { host.device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) } {
        Ok(pso) => {
            let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = made.iter().find(|m| m.pso_of == pso_of && m.root_of == root_of && m.variant == variant) {
                return Some((m.pso.clone(), std::sync::Arc::clone(&m.first_bind)));
            }
            tracing::info!(
                program = NATIVES[i].hash,
                variant,
                size = code.len(),
                pipeline = %p.name,
                "native compute: pipeline made"
            );
            let first_bind = std::sync::Arc::new(crate::pipeline::host::FirstBind::default());
            made.push(Made {
                pso_of,
                root_of,
                variant,
                pso: pso.clone(),
                first_bind: std::sync::Arc::clone(&first_bind),
                _root: p.root.clone(),
            });
            Some((pso, first_bind))
        }
        Err(e) => {
            tracing::warn!(
                program = NATIVES[i].hash,
                variant,
                error = %e,
                "native compute: the driver refused the pipeline; the translation runs"
            );
            None
        }
    }
}

/// Prebuild enabled native compute PSO variants for `p` off the render thread
/// when `LARP_NATIVE_AHEAD` is on.
pub(crate) fn ahead(p: &crate::pipeline::host::HostPipeline) {
    if !p.compute || !ahead_on() || !any_on() {
        return;
    }
    let Some(stage) = p.stages.first() else {
        return;
    };
    let Some(i) = index_of(&stage.shader.hash) else {
        return;
    };
    if mode(i) == Mode::Off {
        return;
    }
    if static_keys(i, p).is_err() {
        return;
    }
    let _ = pso(i, variant(i), p);
    if let Some(cmp) = compare_variant(i) {
        let _ = pso(i, cmp, p);
    }
}

pub(crate) fn compare_variant(i: usize) -> Option<&'static str> {
    mode(i).compare()
}

pub(crate) enum Indirect {
    No,
    Run {
        i: usize,
        pso: ID3D12PipelineState,
        first_bind: std::sync::Arc<crate::pipeline::host::FirstBind>,
    },
    Check {
        i: usize,
        pso: ID3D12PipelineState,
        first_bind: std::sync::Arc<crate::pipeline::host::FirstBind>,
        param: u32,
        dword: u32,
        word: u32,
        number: u32,
        scratch: ID3D12Resource,
    },
}

pub(crate) fn variant(i: usize) -> &'static str {
    mode(i).variant()
}

// --- Check mode ------------------------------------------------------------------------------

pub(crate) const SCRATCH_BYTES: u64 = 64 << 20;
const RECORDS: u64 = 1024;
const RECORD_BYTES: u64 = 64;
pub(crate) const GROUP_BYTES: u64 = 256 * 4 * 8;

struct Scratch {
    buffer: ID3D12Resource,
    data: usize,
}
unsafe impl Send for Scratch {}
unsafe impl Sync for Scratch {}

static SCRATCH: OnceLock<Option<Scratch>> = OnceLock::new();

pub(crate) fn scratch() -> Option<ID3D12Resource> {
    SCRATCH
        .get_or_init(|| {
            let host = crate::host::host()?;
            let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Diagnostics, SCRATCH_BYTES)?;
            // SAFETY: fresh scratch mapping; zero record header region.
            unsafe { std::ptr::write_bytes(data, 0, (RECORDS * RECORD_BYTES) as usize) };
            Some(Scratch { buffer, data: data as usize })
        })
        .as_ref()
        .map(|s| s.buffer.clone())
}

// --- Prepass constants ring (DC-NATIVE-3) ----------------------------------------------------

pub(crate) const KONST_BYTES: u64 = 4096;
const KONST_REGIONS: u64 = 4096;

static KONST: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
static KONST_NEXT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn konst_region() -> Option<(ID3D12Resource, u64)> {
    let buffer = KONST
        .get_or_init(|| crate::host::host()?.uav_buffer(crate::hostmem::Pool::Diagnostics, KONST_BYTES * KONST_REGIONS))
        .clone()?;
    let n = KONST_NEXT.fetch_add(1, Relaxed) % KONST_REGIONS;
    Some((buffer, n * KONST_BYTES))
}

pub(crate) struct Konst {
    pub(crate) prepass: ID3D12PipelineState,
    pub(crate) prepass_first_bind: std::sync::Arc<crate::pipeline::host::FirstBind>,
    pub(crate) buffer: ID3D12Resource,
    pub(crate) uav: u32,
    pub(crate) cbv: u32,
    pub(crate) dword: u32,
}

pub(crate) fn fits(x: u32, y: u32) -> bool {
    RECORDS * RECORD_BYTES + u64::from(x) * u64::from(y) * GROUP_BYTES <= SCRATCH_BYTES
}

struct Pending {
    program: usize,
    number: u32,
    groups: u32,
    at: u64,
}

#[derive(Default, Clone, Copy)]
struct Seen {
    read: u64,
    unlanded: u64,
    incomplete: u64,
    elements: u64,
    equal: u64,
    within: u64,
    beyond: u64,
    classes: u64,
    payloads: u64,
    max_ulp: u32,
    max_rel: f32,
    max_abs: f32,
}

struct CheckState {
    next: u32,
    pending: std::collections::VecDeque<Pending>,
    seen: [Seen; NATIVES.len()],
    total: [Seen; NATIVES.len()],
}

const ZERO_SEEN: Seen = Seen {
    read: 0,
    unlanded: 0,
    incomplete: 0,
    elements: 0,
    equal: 0,
    within: 0,
    beyond: 0,
    classes: 0,
    payloads: 0,
    max_ulp: 0,
    max_rel: 0.0,
    max_abs: 0.0,
};

static CHECKS: Mutex<CheckState> = Mutex::new(CheckState {
    next: 0,
    pending: std::collections::VecDeque::new(),
    seen: [ZERO_SEEN; NATIVES.len()],
    total: [ZERO_SEEN; NATIVES.len()],
});

const READ_AFTER: u64 = 8;

pub(crate) fn check_number(_i: usize) -> u32 {
    let mut c = CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    let n = c.next;
    c.next = c.next.wrapping_add(1);
    if let Some(Some(s)) = SCRATCH.get() {
        let at = (u64::from(n) % RECORDS * RECORD_BYTES) as usize;
        // SAFETY: inside scratch record ring.
        unsafe { std::ptr::write_bytes((s.data + at) as *mut u8, 0, RECORD_BYTES as usize) };
    }
    n
}

pub(crate) fn checked(i: usize, number: u32, groups: u32) {
    COUNTS[i].checked.fetch_add(1, Relaxed);
    let mut c = CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    c.pending.push_back(Pending {
        program: i,
        number,
        groups,
        at: crate::queue::presented(),
    });
}

fn read_records(c: &mut CheckState, now: u64) {
    let Some(Some(s)) = SCRATCH.get() else { return };
    while let Some(p) = c.pending.front() {
        if p.at + READ_AFTER > now && c.pending.len() < RECORDS as usize / 2 {
            break;
        }
        let p = c.pending.pop_front().expect("front");
        let at = (u64::from(p.number) % RECORDS * RECORD_BYTES) as usize;
        let mut r = [0u32; 16];
        for (k, w) in r.iter_mut().enumerate() {
            // SAFETY: inside scratch record ring.
            *w = unsafe { std::ptr::read_volatile((s.data + at + 4 * k) as *const u32) };
        }
        if r[0] != p.number.wrapping_add(1) {
            c.seen[p.program].unlanded += 1;
            continue;
        }
        if (p.groups != 0 && r[1] != p.groups) || (p.groups == 0 && r[1] == 0) {
            c.seen[p.program].incomplete += 1;
            continue;
        }
        let seen = &mut c.seen[p.program];
        seen.read += 1;
        seen.elements += u64::from(r[2]);
        seen.equal += u64::from(r[3]);
        seen.within += u64::from(r[4]);
        seen.beyond += u64::from(r[5]);
        seen.classes += u64::from(r[6]);
        match NATIVES[p.program].contract.check {
            CheckKind::Half { .. } => seen.max_ulp = seen.max_ulp.max(r[7]),
            CheckKind::Texel { .. } => seen.max_rel = seen.max_rel.max(f32::from_bits(r[7])),
        }
        seen.max_abs = seen.max_abs.max(f32::from_bits(r[8]));
        seen.payloads += u64::from(r[9]);
    }
}

fn report(force: bool) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static LAST_LOG: AtomicU64 = AtomicU64::new(0);
    const NON_CHECK_LOG_INTERVAL: u64 = 600;
    let now = crate::queue::presented();
    let last = LAST.load(Relaxed);
    if !force && now == last {
        return;
    }
    if LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let any_check = (0..NATIVES.len()).any(|i| mode(i).checks());
    let log_non_check = if force {
        true
    } else {
        let prev = LAST_LOG.load(Relaxed);
        if now.saturating_sub(prev) >= NON_CHECK_LOG_INTERVAL
            && LAST_LOG.compare_exchange(prev, now, Relaxed, Relaxed).is_ok()
        {
            true
        } else {
            false
        }
    };
    if !force && !any_check && !log_non_check {
        return;
    }
    let mut c = CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    read_records(&mut c, now);
    let seen_all = std::mem::replace(&mut c.seen, [ZERO_SEEN; NATIVES.len()]);
    for i in 0..NATIVES.len() {
        let s = seen_all[i];
        let t = &mut c.total[i];
        t.read += s.read;
        t.unlanded += s.unlanded;
        t.incomplete += s.incomplete;
        t.elements += s.elements;
        t.equal += s.equal;
        t.within += s.within;
        t.beyond += s.beyond;
        t.classes += s.classes;
        t.payloads += s.payloads;
        t.max_ulp = t.max_ulp.max(s.max_ulp);
        t.max_rel = t.max_rel.max(s.max_rel);
        t.max_abs = t.max_abs.max(s.max_abs);
    }
    let total_all = c.total;
    drop(c);
    for (i, n) in NATIVES.iter().enumerate() {
        let m = mode(i);
        if m == Mode::Off || (!force && !m.checks() && !log_non_check) {
            continue;
        }
        let s = seen_all[i];
        let t = total_all[i];
        let k = &COUNTS[i];
        let candidates = k.candidates.load(Relaxed);
        let native = k.native.load(Relaxed);
        let checked = k.checked.load(Relaxed);
        let refused: Vec<u64> = k.refused.iter().map(|r| r.load(Relaxed)).collect();
        let refused_sum: u64 = refused.iter().sum();
        let unaccounted = candidates as i64 - (native + checked + refused_sum) as i64;
        let reasons: Vec<String> = refused
            .iter()
            .zip(REFUSAL_NAMES)
            .filter(|(r, _)| **r > 0)
            .map(|(r, w)| format!("{w} {r}"))
            .collect();
        let check = if m.checks() {
            match n.contract.check {
                CheckKind::Half { tol_ulp } => format!(
                    "; check frame {now}: records read {} (not landed {}, incomplete {}), halves {} equal {} within {} beyond {} \
                     (class changes {}, NaN payloads {}), max ulp {} max abs {:e}; run: records {} halves {} beyond {} max ulp {} (tolerance {})",
                    s.read,
                    s.unlanded,
                    s.incomplete,
                    s.elements,
                    s.equal,
                    s.within,
                    s.beyond,
                    s.classes,
                    s.payloads,
                    s.max_ulp,
                    s.max_abs,
                    t.read,
                    t.elements,
                    t.beyond,
                    t.max_ulp,
                    if m == Mode::CheckExact { 0 } else { tol_ulp }
                ),
                CheckKind::Texel { tol_rel, tol_abs, .. } => format!(
                    "; check frame {now}: records read {} (not landed {}, incomplete {}), values {} equal {} within {} beyond {} \
                     (class changes {}, both NaN {}), max rel {:e} max abs {:e}; run: records {} values {} beyond {} max rel {:e} (tolerance rel {:e} abs {:e})",
                    s.read,
                    s.unlanded,
                    s.incomplete,
                    s.elements,
                    s.equal,
                    s.within,
                    s.beyond,
                    s.classes,
                    s.payloads,
                    s.max_rel,
                    s.max_abs,
                    t.read,
                    t.elements,
                    t.beyond,
                    t.max_rel,
                    if m == Mode::CheckExact { 0.0 } else { tol_rel },
                    if m == Mode::CheckExact { 0.0 } else { tol_abs }
                ),
            }
        } else {
            String::new()
        };
        tracing::info!(
            "native compute {} ({:?}): candidates {candidates} = native {native} + checked {checked} + translation {refused_sum} [{}], unaccounted {unaccounted}{check}",
            n.hash,
            m,
            reasons.join(", ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("garbage")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::Fused);
        assert_eq!(Mode::parse(Some(" EXACT ")), Mode::Exact);
        assert_eq!(Mode::parse(Some("check")), Mode::Check);
        assert_eq!(Mode::parse(Some("check-exact")), Mode::CheckExact);
        assert_eq!(Mode::Check.compare(), Some("compare"));
        assert_eq!(Mode::Fused.compare(), None);
    }

    #[test]
    fn every_variant_is_built() {
        for n in NATIVES {
            let variants: &[&str] = match n.contract.check {
                CheckKind::Half { .. } => &["fused", "exact", "check", "check-exact", "compare", "compare-exact"],
                CheckKind::Texel { .. } => &["fused", "exact", "check", "check-exact"],
            };
            let prepass: &[&str] = if n.contract.konst.is_some() { &["prepass"] } else { &[] };
            for v in variants.iter().chain(prepass) {
                for heap in [1_000_000u32, 2_097_152] {
                    let d = PROGRAMS.iter().find(|(h, w, s, _)| *h == n.hash && *w == *v && *s == heap);
                    let d = d.unwrap_or_else(|| panic!("{} {v} {heap}: not built", n.hash));
                    assert_eq!(&d.3[..4], b"DXBC", "{} {v} {heap}: not a container", n.hash);
                }
            }
        }
    }

    #[test]
    fn interface_check_refuses_another_layout() {
        let c = &NATIVES[0].contract;
        let mut t = larp_shader::emit::HostShader {
            stage: larp_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: vec![larp_shader::emit::UserData {
                index: 4,
                slot: 0,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            global_samplers_mask: 0,
            root_cbvs: Vec::new(),
            root_srvs: vec![larp_shader::emit::SLOT_TABLES],
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: vec![(0, 16), (0, 0), (0, 8)],
            half_accesses: 16,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            user_data_reg: 0,
            packed_t252: true,
            direct_constants: Vec::new(),
            direct_manifest: None,
        };
        assert!(interface_holds(c, &t));
        t.half_views.pop();
        assert!(!interface_holds(c, &t), "a missing half place");
        t.half_views.push((0, 8));
        t.user_data[0].index = 5;
        assert!(!interface_holds(c, &t), "the table at another dword");
        t.user_data[0].index = 4;
        t.root_uavs.push(3);
        assert!(!interface_holds(c, &t), "a root UAV");
    }

    #[test]
    fn fog_contract_refuses_another_layout() {
        for (k, n) in NATIVES.iter().enumerate().filter(|(_, n)| n.contract.konst.is_some()) {
            let c = &n.contract;
            let mut t = larp_shader::emit::HostShader {
                stage: larp_shader::HwStage::Cs,
                dxil: Vec::new(),
                user_data: vec![
                    larp_shader::emit::UserData { index: 4, slot: 0, root: RootType::Table, dword: 0 },
                    larp_shader::emit::UserData { index: 5, slot: 1, root: RootType::Table, dword: 0 },
                    larp_shader::emit::UserData {
                        index: 7,
                        slot: 0,
                        root: RootType::Other(larp_shader::emit::USER_GROUP_BASE),
                        dword: 0,
                    },
                ],
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                global_samplers_mask: 0x234f,
                root_cbvs: Vec::new(),
                root_srvs: vec![larp_shader::emit::SLOT_TABLES],
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
                user_data_reg: 0,
                packed_t252: true,
                direct_constants: Vec::new(),
                direct_manifest: None,
            };
            assert!(interface_holds(c, &t), "{}", n.hash);
            let CheckKind::Texel { dword, tol_rel, tol_abs } = c.check else { panic!("{} checks texels", n.hash) };
            assert_eq!((tol_rel, tol_abs), (0.0, 0.0), "{}: bit for bit", n.hash);
            for free in [dword, c.konst.expect("konst")] {
                assert!(
                    !t.user_data.iter().any(|u| u.index == free),
                    "{}: dword {free} is read by the translation",
                    n.hash
                );
            }
            assert_ne!(dword, c.konst.expect("konst"));
            t.global_samplers_mask = 0x234e;
            assert!(!interface_holds(c, &t), "{}: wrong canonical sampler mask", n.hash);
            t.global_samplers_mask = 0x234f;
            t.user_data[2].index = 6;
            assert!(!interface_holds(c, &t), "{}: the group base at another dword", n.hash);
            let _ = k;
        }
    }

    #[test]
    fn every_refusal_is_named() {
        assert_eq!(REFUSAL_NAMES.len(), REFUSALS);
        assert_eq!(Refusal::Konst as usize, REFUSALS - 1);
    }

    #[test]
    fn konst_modes() {
        assert!(Mode::Fused.konst() && Mode::Check.konst());
        assert!(!Mode::Exact.konst() && !Mode::CheckExact.konst() && !Mode::Off.konst());
        assert_eq!(KONST_BYTES % 256, 0);
    }

    #[test]
    fn scratch_fits() {
        assert!(fits(64, 64));
        assert!(!fits(128, 128));
    }

    /// Diagnostic helper: inspects cached containers in `LARP_INSPECT_SHADERS`
    /// (`created-shaders.bin`) to print translated `HostShader` interface details
    /// for all shipped `NATIVES`.
    #[test]
    #[ignore = "offline cache inspector; set LARP_INSPECT_SHADERS=<path to created-shaders.bin>"]
    fn inspect_cached_native_contracts() {
        let path = std::env::var("LARP_INSPECT_SHADERS").expect("set LARP_INSPECT_SHADERS");
        let bytes = std::fs::read(&path).expect("read created-shaders.bin");
        let tag = b"VICPSHD1";
        assert!(bytes.starts_with(tag), "unexpected created-shaders.bin header");
        let mut pos = tag.len();
        while pos + 4 <= bytes.len() {
            let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > bytes.len() {
                break;
            }
            let c = &bytes[pos..pos + len];
            pos += len;
            let h = blake3::hash(c).to_hex()[..16].to_owned();
            if NATIVES.iter().any(|n| n.hash == h) {
                let threads = larp_shader::Container::parse(c)
                    .ok()
                    .and_then(|cont| cont.part(larp_shader::FourCC::DXIL).and_then(|p| larp_shader::native_programs(p.data).ok()))
                    .and_then(|progs| {
                        progs.iter().find_map(|p| match p.io {
                            larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
                            _ => None,
                        })
                    });
                match larp_shader::emit::translate(c) {
                    Ok(t) => {
                        println!(
                            "HASH={h} threads={threads:?} ud={:?} srvs={:?} half={:?} samplers={} static={} gmask={:#x} packed_t252={}",
                            t.user_data
                                .iter()
                                .map(|u| (u.index, u.root, u.slot, u.dword))
                                .collect::<Vec<_>>(),
                            t.root_srvs,
                            t.half_views,
                            t.samplers.len(),
                            t.static_samplers.len(),
                            t.global_samplers_mask,
                            t.packed_t252,
                        );
                        for (idx, s) in t.static_samplers.iter().enumerate() {
                            println!("  s{idx} (space0) canonical={:?} words={:?}", s.canonical_index(), t.samplers[idx]);
                        }
                    }
                    Err(e) => println!("HASH={h} translate err={e}"),
                }
            }
        }
    }
}
