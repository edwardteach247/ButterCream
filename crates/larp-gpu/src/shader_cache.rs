//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use larp_pipeline::{Cache, CacheKey};
use larp_shader::emit::{HostShader, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

/// On-disk encoding version of [`HostShader`] (`encode` / `decode` below).
/// Bump whenever the encoded layout changes instead of hashing `shader_cache.rs`
/// source text (which would unnecessarily invalidate the entire shader cache on
/// unrelated edits to lookup logic or comments).
const FORMAT_VERSION: u32 = 4;
/// Converter version for [`CacheKey`] (version 1 did not distinguish wave32 hosts).
const CACHE_VERSION: u32 = 2;

static CACHE: OnceLock<Cache> = OnceLock::new();
static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static DISK_PAUSED: AtomicBool = AtomicBool::new(false);
static DISK_CHECK_COUNT: AtomicU64 = AtomicU64::new(0);

/// Minimum free disk space reserved before shader-cache writes pause (`4 GiB` default,
/// `LARP_CACHE_MIN_FREE_MIB=0` disables; 512 MiB hysteresis before resuming).
const DEFAULT_MIN_FREE_MIB: u64 = 4096;
const HYSTERESIS_BYTES: u64 = 512 << 20;

fn min_free_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mib = std::env::var("LARP_CACHE_MIN_FREE_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_MIN_FREE_MIB);
        mib.saturating_mul(1 << 20)
    })
}

fn free_disk_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut avail = 0u64;
    // SAFETY: valid NUL-terminated UTF-16 directory path and writable out-pointer.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut avail,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(avail)
}

fn update_disk_pause(paused: bool, avail: u64, floor: u64) -> bool {
    if floor == 0 {
        return false;
    }
    if paused {
        avail < floor.saturating_add(HYSTERESIS_BYTES)
    } else {
        avail < floor
    }
}

fn disk_space_allows_write() -> bool {
    let floor = min_free_bytes();
    if floor == 0 {
        return true;
    }
    let Some(dir) = CACHE_DIR.get() else {
        return true;
    };
    let n = DISK_CHECK_COUNT.fetch_add(1, Ordering::Relaxed);
    let was_paused = DISK_PAUSED.load(Ordering::Relaxed);
    // Re-check every 32 writes when healthy, or at most every 5 s while paused.
    static LAST_CHECK: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    if !was_paused && n % 32 != 0 {
        return true;
    }
    let now = Instant::now();
    {
        let mut last = LAST_CHECK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = *last
            && now.duration_since(prev) < Duration::from_secs(if was_paused { 5 } else { 1 })
        {
            return !was_paused;
        }
        *last = Some(now);
    }
    let Some(avail) = free_disk_bytes(dir) else {
        return !was_paused;
    };
    let now_paused = update_disk_pause(was_paused, avail, floor);
    if now_paused != was_paused {
        DISK_PAUSED.store(now_paused, Ordering::Relaxed);
        if now_paused {
            tracing::warn!(
                free_mib = avail >> 20,
                reserve_mib = floor >> 20,
                dir = %dir.display(),
                "shader cache: free disk space below reserve; pausing cache writes until {} MiB free",
                (floor.saturating_add(HYSTERESIS_BYTES)) >> 20
            );
        } else {
            tracing::info!(
                free_mib = avail >> 20,
                "shader cache: free disk space recovered; resuming cache writes"
            );
        }
    }
    !now_paused
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    let _ = CACHE_DIR.set(dir.clone());
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Configured translated-shader cache folder, if any.
pub(crate) fn dir() -> Option<PathBuf> {
    CACHE_DIR.get().cloned()
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// the package version, and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `LARP_` switch a translation reads, `larp_shader::SWITCHES`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        for source in larp_shader::sources().iter().copied() {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(&FORMAT_VERSION.to_le_bytes());
        hash.update(env!("CARGO_PKG_VERSION").as_bytes());
        hash.update(&limit.to_le_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then), host max wave, float bits, and whether the host GPU
        // is NVIDIA (for `#2811` `USER_ZERO` & NVIDIA uniform handle path).
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
        hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
        hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
        hash.update(&[u8::from(larp_shader::emit::host_amd())]);
        hash.update(&[u8::from(larp_shader::emit::host_native_16bit())]);
        hash.update(&[u8::from(larp_shader::emit::dxc_opt_active())]);
        if larp_shader::emit::ps_keep_waterfall_enabled() {
            hash.update(b"ps_keep_waterfall");
        }
        if let Some(key) = larp_shader::emit::no_live_quads_key() {
            hash.update(b"no_live_quads=");
            hash.update(key.as_bytes());
        }
        hash.update(&[u8::from(larp_shader::emit::join_edges())]);
        hash.update(&[u8::from(larp_shader::emit::postfx_grid_enabled())]);
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        for name in larp_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        // And which clean-up passes ran over the translated code.
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        *hash.finalize().as_bytes()
    })
}

/// Byte offset of raw DXIL bytes inside an encoded `VSH1` cache file:
/// `MAGIC` (4 B) + `stage` (`u32`, 4 B) + `dxil.len()` (`u32`, 4 B) = 12 B.
pub(crate) const DXIL_OFFSET: u64 = 12;

/// The translation of a console shader container, from the cache when
/// there is one.
#[allow(dead_code)]
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_cached(container).map(|(s, _)| s)
}

/// Like [`host_shader`], also returning the immutable on-disk cache path when
/// the translation is backed by `shader_cache` (for zero-I/O post-warmup RAM eviction).
pub(crate) fn host_shader_cached(container: &[u8]) -> Result<(HostShader, Option<PathBuf>), String> {
    host_shader_cached_opts(container, false)
}

/// Like [`host_shader_cached`], optionally forcing `space0` immediate samplers
/// so pre-compiled `shader-replace` DXIL files binding `s<n> space0` validate.
pub(crate) fn host_shader_cached_opts(
    container: &[u8],
    force_space0: bool,
) -> Result<(HostShader, Option<PathBuf>), String> {
    if force_space0 {
        let translate = |c: &[u8]| {
            larp_shader::emit::with_space0_samplers(|| larp_shader::emit::translate(c)).map_err(|e| e.to_string())
        };
        translation(container, "shader-s0.dxil", translate)
    } else {
        let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
        translation(container, "shader.dxil", translate)
    }
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
#[allow(dead_code)]
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    host_shader_quad_masked_cached(container).map(|(s, _)| s)
}

/// Like [`host_shader_quad_masked`], also returning the immutable on-disk cache path.
pub(crate) fn host_shader_quad_masked_cached(container: &[u8]) -> Result<(HostShader, Option<PathBuf>), String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<(HostShader, Option<PathBuf>), String> {
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            container,
            translate,
        ),
        None => translate(container).map(|s| (s, None)),
    }
}

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<(HostShader, Option<PathBuf>), String> {
    let flags = [u8::from(wave32), u8::from(diagnostics)];
    let path = {
        let _zone = larp_tracy::zone!("shader cache: look up");
        let key = CacheKey::from_parts(id, CACHE_VERSION, &[&build[..], &flags[..], &rules[..], container]);
        cache.path_for(&key)
    };
    if path.is_file() {
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok().and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            HITS.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: from the cache");
            return Ok((shader, Some(path)));
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    let shader = translate(container)?;
    let encoded = {
        let _zone = larp_tracy::zone!("shader cache: encode");
        encode(&shader)
    };
    let stored = if disk_space_allows_write() {
        match cache.store_at(&path, &encoded) {
            Ok(()) => Some(path.clone()),
            Err(e) => {
                tracing::debug!(path = %path.display(), error = %e, "shader cache: write skipped");
                None
            }
        }
    } else {
        None
    };
    MISSES.fetch_add(1, Ordering::Relaxed);
    tracing::trace!(path = %path.display(), "shader cache: translated and cached");
    Ok((shader, stored))
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    word(&mut out, s.global_samplers_mask);
    word(&mut out, u32::from(s.user_data_reg) | (u32::from(s.packed_t252) << 8));
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let global_samplers_mask = r.word()?;
    let meta = r.word()?;
    let user_data_reg = (meta & 0xFF) as u8;
    let packed_t252 = (meta >> 8) & 1 != 0;
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        user_data_reg,
        packed_t252,
        samplers,
        static_samplers,
        global_samplers_mask,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
    })
}

#[cfg(test)]
#[test]
fn encoded_dxil_starts_at_fixed_dxil_offset() {
    let payload: Vec<u8> = (0u8..=255).cycle().take(512).collect();
    let hs = HostShader {
        stage: HwStage::Ps,
        dxil: payload.clone(),
        user_data: Vec::new(),
        user_data_reg: larp_shader::emit::PS_USER_DATA_REG as u8,
        packed_t252: true,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    let enc = encode(&hs);
    let off = DXIL_OFFSET as usize;
    assert_eq!(&enc[0..4], MAGIC);
    assert_eq!(u32::from_le_bytes(enc[8..12].try_into().unwrap()) as usize, payload.len());
    assert_eq!(&enc[off..off + payload.len()], payload.as_slice());
    let dec = decode(&enc).expect("decode round-trip");
    assert_eq!(dec.dxil, payload);
    assert_eq!(u32::from(dec.user_data_reg), larp_shader::emit::PS_USER_DATA_REG);
    assert!(dec.packed_t252);
}

#[cfg(test)]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics(container),
            &emit::rules_for(container),
            container,
            translate,
        )
        .expect("load shader translation")
        .0
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}
