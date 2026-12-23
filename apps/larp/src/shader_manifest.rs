//! Offline verified output-digest shader manifest and 2-pass determinism gate.
//!
//! Adapted from `01-vodka` (`apps/larp/src/shader_manifest.rs` and
//! `apps/larp/src/translate/digests.rs`, GPL-3.0-or-later; manifest framework
//! adapted from ka1qux / Clancy). Complements ButterCream's runtime
//! `created-*.idx` boot scan and build-time `larp_shader::SCOPED_DIGESTS`
//! without altering runtime shader loading or pipeline creation.
//!
//! Each profile fixture runs inside an isolated child process:
//! - Pass 1 (forward order, validated against `ValidationCache` keyed by
//!   `BLAKE3(dxil.dll)` and `BLAKE3(DXIL)`) checks every base/quad output.
//! - Pass 2 (reversed order, unvalidated child process) re-translates every
//!   program and must produce byte-identical output digests and facts.
//!
//! Coordinator CLI glue in `apps/larp/src/main.rs` is a single subcommand arm
//! forwarding `translate::shader_manifest::ManifestArgs` to [`run_args`].

use crate::shader::{MAX_FILE, Source, sources};
use crate::translate::lock;
use crate::translate::validation_cache::{
    Fingerprints, ValidationCache, file_blake3_hex, load_fingerprint_set, save_fingerprint_set,
    validate_dxil, validation_header,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use larp_shader::emit::{self, HostShader, validator::Validator};
use larp_shader::{Container, FourCC, HwStage, RootType, ShaderError, native_programs};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub const MANIFEST_FORMAT: u32 = 1;
pub const BODY_FORMAT: u32 = 5;
pub const PROFILES: [&str; 5] = ["nvidia", "amd", "amd-rdna2", "amd-rdna4", "amd-wine"];

const NVIDIA_VENDOR: u32 = 0x10DE;
const AMD_VENDOR: u32 = 0x1002;
const NULL_SLOT: u32 = 999_999;

const EMULATION_SWITCHES: &[&str] = &[
    "LARP_VIEW_LIMIT",
    "LARP_HOST_MAX_WAVE",
    "LARP_HOST_NVIDIA",
    "LARP_HOST_AMD",
    "LARP_HOST_RDNA2",
    "LARP_UNCAPPED_VIEWS",
    "LARP_WARP",
];

const STAGES: [HwStage; 4] = [HwStage::Vs, HwStage::Ps, HwStage::Cs, HwStage::Ms];

#[derive(Args, Debug, Clone)]
pub(crate) struct ManifestArgs {
    /// Verify 2-pass determinism and compare against the existing manifest in `--out`.
    #[arg(long, conflicts_with = "write")]
    pub check: bool,
    /// Run 2-pass determinism verification and write canonical manifest files into `--out`.
    #[arg(long, conflicts_with = "check")]
    pub write: bool,
    /// Output directory (for `--write`) or baseline manifest directory (for `--check`).
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Worker threads per pass (default: available CPU parallelism).
    #[arg(long)]
    pub jobs: Option<usize>,
    /// Persistent DXIL validation cache (`validated-dxil.bin`) shared across profiles.
    #[arg(long, value_name = "FILE", conflicts_with = "worker")]
    pub validation_cache: Option<PathBuf>,
    /// Internal single-profile worker mode.
    #[arg(long, hide = true, value_name = "PROFILE")]
    pub worker: Option<String>,
    /// Internal per-worker path to `validated-dxil.bin`.
    #[arg(long, hide = true, value_name = "FILE", requires = "worker")]
    pub validated_cache: Option<PathBuf>,
    /// Internal reversed-order child pass output path.
    #[arg(long, hide = true, value_name = "FILE", requires = "worker")]
    pub child_out: Option<PathBuf>,
    /// Internal flag: reverse input order for the determinism child pass.
    #[arg(long, hide = true, requires = "child_out")]
    pub reverse: bool,
    /// Paths to shader containers, SGD5 archives, or a complete game root.
    #[arg(last = true)]
    pub paths: Vec<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TranslationProfile {
    Nvidia,
    Amd,
    AmdRdna2,
    AmdRdna4,
    AmdWine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TranslationFixture {
    pub vendor_id: u32,
    pub device_id: u32,
    pub wine: bool,
    pub max_wave: u32,
    pub null_slot: u32,
}

impl TranslationProfile {
    pub const ALL: [Self; 5] = [
        Self::Nvidia,
        Self::Amd,
        Self::AmdRdna2,
        Self::AmdRdna4,
        Self::AmdWine,
    ];

    pub fn name(self) -> &'static str {
        PROFILES[self as usize]
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }

    pub fn fixture(self) -> TranslationFixture {
        let (vendor_id, device_id, max_wave) = match self {
            Self::Nvidia => (NVIDIA_VENDOR, 0x2484, 32),
            Self::Amd | Self::AmdWine => (AMD_VENDOR, 0x744C, 64),
            Self::AmdRdna2 => (AMD_VENDOR, 0x73DF, 64),
            Self::AmdRdna4 => (AMD_VENDOR, 0x7550, 64),
        };
        TranslationFixture {
            vendor_id,
            device_id,
            wine: self == Self::AmdWine,
            max_wave,
            null_slot: NULL_SLOT,
        }
    }
}

static FIXTURE: OnceLock<TranslationProfile> = OnceLock::new();

pub(crate) fn publish_profile(profile: &str) -> Result<TranslationProfile> {
    let selected = TranslationProfile::parse(profile).context("unknown translation profile")?;
    for name in EMULATION_SWITCHES {
        ensure!(std::env::var_os(name).is_none(), "unexpected {name}");
    }
    FIXTURE
        .set(selected)
        .map_err(|_| anyhow::anyhow!("profile already selected"))?;
    let f = selected.fixture();
    emit::set_host_vendor(f.vendor_id);
    emit::set_host_nvidia(f.vendor_id == NVIDIA_VENDOR);
    emit::set_host_amd(f.vendor_id == AMD_VENDOR);
    emit::set_host_rdna2(selected == TranslationProfile::AmdRdna2);
    emit::set_host_rdna4(selected == TranslationProfile::AmdRdna4);
    emit::set_host_max_wave(f.max_wave);
    emit::set_host_native_16bit(true);
    larp_hle::translate_as_host(f.null_slot);
    Ok(selected)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Covered {
    Base,
    Quad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Expected {
    Digest(u64),
    TranslationError,
}

impl Expected {
    fn parse(word: &str) -> Result<Self, String> {
        if word == "E" {
            return Ok(Self::TranslationError);
        }
        match u64::from_be_bytes(unhex(word)?) {
            0 | 1 => Err("reserved digest".into()),
            d => Ok(Self::Digest(d)),
        }
    }

    fn word(self) -> u64 {
        match self {
            Self::Digest(d) => d,
            Self::TranslationError => 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Profile {
    pub name: String,
    pub signature: [u8; 16],
    pub settings: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    pub container: [u8; 32],
    pub base: Expected,
    pub quad: Option<Expected>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Manifest {
    pub sources: String,
    pub profiles: Vec<Profile>,
    pub programs: usize,
    packed: Vec<u8>,
    ids: Vec<[u8; 32]>,
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(text, "{b:02x}").unwrap();
    }
    text
}

fn lower_hex(s: &str) -> bool {
    s.bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

pub(crate) fn unhex<const N: usize>(s: &str) -> Result<[u8; N], String> {
    if s.len() != 2 * N || !lower_hex(s) {
        return Err("invalid hex".into());
    }
    Ok(std::array::from_fn(|i| {
        u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()
    }))
}

pub(crate) fn hash_text(text: &str) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"buttercream translator settings\0");
    hash.update(text.as_bytes());
    *hash.finalize().as_bytes()
}

pub(crate) fn short(full: &[u8; 32]) -> u64 {
    u64::from_be_bytes(full[..8].try_into().unwrap())
}

fn hash32_hex(full: [u8; 32]) -> String {
    blake3::Hash::from_bytes(full).to_hex().to_string()
}

fn scoped_digests_hex() -> String {
    let mut entries: Vec<_> = larp_shader::SCOPED_DIGESTS.to_vec();
    entries.sort_by_key(|(name, _)| *name);
    let mut h = blake3::Hasher::new();
    h.update(b"buttercream scoped digests\0");
    for (name, digest) in entries {
        h.update(&(name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(&digest);
    }
    h.finalize().to_hex().to_string()
}

fn root_code(root: RootType) -> u32 {
    match root {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn encode_body(s: &HostShader, include_dxil: bool) -> Vec<u8> {
    let mut out = b"BCSD".to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    if include_dxil {
        word(&mut out, s.dxil.len() as u32);
        out.extend(&s.dxil);
    } else {
        word(&mut out, 0);
    }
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
        for v in [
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
        ] {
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
    word(
        &mut out,
        u32::from(s.user_data_reg) | (u32::from(s.packed_t252) << 8),
    );
    word(&mut out, s.direct_constants.len() as u32);
    for d in &s.direct_constants {
        word(&mut out, u32::from(d.root_slot));
        word(&mut out, u32::from(d.table_param));
        word(&mut out, d.entry);
        word(&mut out, d.end);
    }
    out
}

pub(crate) fn body_digest(shader: &HostShader) -> u64 {
    let mut hash = blake3::Hasher::new();
    hash.update(b"buttercream translation body\0");
    hash.update(&BODY_FORMAT.to_le_bytes());
    hash.update(&encode_body(shader, true));
    u64::from_be_bytes(hash.finalize().as_bytes()[..8].try_into().unwrap())
}

pub(crate) fn abi_digest(shader: &HostShader) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"buttercream translation abi\0");
    hash.update(&encode_body(shader, false));
    *hash.finalize().as_bytes()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct EffectiveSettings {
    diagnostics: bool,
    max_wave: u32,
    wave32: bool,
    amd: bool,
    rdna2: bool,
    rdna4: bool,
    wine: bool,
    nvidia: bool,
    float_bits: u32,
    view_heap: u32,
    view_title: u32,
    loop_limit: u32,
    loop_report: bool,
    shader_opt: u32,
    native_16bit: bool,
    no_live_quads: Option<String>,
    kills: Option<String>,
    switches: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

fn effective_settings() -> EffectiveSettings {
    let fixture = FIXTURE.get().copied();
    let max_wave = emit::host_max_wave();
    EffectiveSettings {
        diagnostics: cfg!(feature = "diagnostics"),
        max_wave,
        wave32: emit::host_uses_wave32() || max_wave == 32,
        amd: emit::host_amd(),
        rdna2: emit::host_rdna2(),
        rdna4: fixture == Some(TranslationProfile::AmdRdna4),
        wine: fixture == Some(TranslationProfile::AmdWine),
        nvidia: emit::host_nvidia(),
        float_bits: emit::host_float_bits(),
        view_heap: emit::view_heap_limit(),
        view_title: emit::view_title_limit(),
        loop_limit: emit::loop_limit(),
        loop_report: emit::loop_report(),
        shader_opt: emit::shader_opt(),
        native_16bit: emit::host_native_16bit(),
        no_live_quads: emit::no_live_quads_key(),
        kills: emit::kills_go_on_key(),
        switches: larp_shader::SWITCHES
            .iter()
            .map(|&name| (name, std::env::var_os(name)))
            .collect(),
    }
}

impl EffectiveSettings {
    fn custom(&self) -> bool {
        self.switches.iter().any(|(_, v)| v.is_some())
            || EMULATION_SWITCHES
                .iter()
                .any(|name| std::env::var_os(name).is_some())
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = 1u32.to_le_bytes().to_vec();
        let bytes = |out: &mut Vec<u8>, v: &[u8]| {
            out.extend((v.len() as u64).to_le_bytes());
            out.extend(v);
        };
        out.extend(
            [
                self.diagnostics,
                self.wave32,
                self.amd,
                self.rdna2,
                self.rdna4,
                self.wine,
                self.nvidia,
                self.loop_report,
                self.native_16bit,
            ]
            .map(u8::from),
        );
        for n in [
            self.max_wave,
            self.float_bits,
            self.view_heap,
            self.view_title,
            self.loop_limit,
            self.shader_opt,
        ] {
            out.extend(n.to_le_bytes());
        }
        for opt in [&self.no_live_quads, &self.kills] {
            out.push(u8::from(opt.is_some()));
            if let Some(v) = opt {
                bytes(&mut out, v.as_bytes());
            }
        }
        out.extend((self.switches.len() as u64).to_le_bytes());
        for (name, value) in &self.switches {
            bytes(&mut out, name.as_bytes());
            out.push(u8::from(value.is_some()));
            if let Some(v) = value {
                bytes(&mut out, v.as_encoded_bytes());
            }
        }
        out
    }

    fn text(&self) -> String {
        format!("settings=1 data={}", hex(&self.encode()))
    }
}

pub(crate) fn parse_rows(text: &str) -> Result<Vec<Row>, String> {
    let mut rows = Vec::new();
    let mut last = None;
    if !text.ends_with('\n') {
        return Err("missing final LF".into());
    }
    for line in text.lines() {
        let (fields, full) = line.split_once(" # ").ok_or("missing full ID")?;
        let container = unhex(full)?;
        let mut fields = fields.split(' ');
        let id = u64::from_be_bytes(unhex(fields.next().unwrap())?);
        if short(&container) != id || last.is_some_and(|prev| id <= prev) {
            return Err("mismatched, duplicate or unsorted ID".into());
        }
        last = Some(id);
        let base = Expected::parse(fields.next().ok_or("missing digest")?)?;
        let quad = fields.next().map(Expected::parse).transpose()?;
        if fields.next().is_some() {
            return Err("trailing data".into());
        }
        rows.push(Row {
            container,
            base,
            quad,
        });
    }
    if rows.is_empty() {
        return Err("empty table".into());
    }
    Ok(rows)
}

fn table_checksum(header: &str, packed: &[u8], ids: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"buttercream translation table\0");
    h.update(header.as_bytes());
    h.update(packed);
    h.update(ids);
    h.finalize().to_hex().to_string()
}

pub(crate) fn assemble(header: &str, files: &[String]) -> Result<(String, Vec<u8>, Vec<u8>), String> {
    if files.len() != PROFILES.len() {
        return Err("missing profile".into());
    }
    let columns = files
        .iter()
        .map(|f| parse_rows(f))
        .collect::<Result<Vec<_>, _>>()?;
    let first = &columns[0];
    let count = u32::try_from(first.len()).map_err(|e| e.to_string())?;
    let mut packed = b"VTD1".to_vec();
    packed.extend((PROFILES.len() as u32).to_le_bytes());
    packed.extend(count.to_le_bytes());
    let mut ids = Vec::new();
    for r in first {
        packed.extend(short(&r.container).to_le_bytes());
        ids.extend(r.container);
    }
    for col in &columns {
        if col.len() != first.len() {
            return Err("unequal populations".into());
        }
        for (row, orig) in col.iter().zip(first) {
            if row.container != orig.container || row.quad.is_some() != orig.quad.is_some() {
                return Err("inconsistent program or quad".into());
            }
            packed.extend(row.base.word().to_le_bytes());
        }
    }
    packed.extend((first.iter().filter(|r| r.quad.is_some()).count() as u32).to_le_bytes());
    for (i, r) in first.iter().enumerate() {
        if r.quad.is_some() {
            packed.extend((i as u32).to_le_bytes());
            for col in &columns {
                packed.extend(col[i].quad.unwrap().word().to_le_bytes());
            }
        }
    }
    let text = format!("{header}table {}\n", table_checksum(header, &packed, &ids));
    Manifest::parse(&text, &packed, &ids)?;
    Ok((text, packed, ids))
}

pub(crate) fn pack(text: &str, files: &[String]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let text = text.replace("\r\n", "\n");
    let (header, _) = text.rsplit_once("table ").ok_or("missing checksum")?;
    let (canonical, packed, ids) = assemble(header, files)?;
    if text != canonical {
        return Err("table checksum mismatch".into());
    }
    Ok((packed, ids))
}

pub(crate) fn read_directory(dir: &Path) -> Result<(String, Vec<u8>, Vec<u8>), String> {
    let read = |file: &str| fs::read_to_string(dir.join(file)).map_err(|e| format!("{file}: {e}"));
    let text = read("manifest.txt")?.replace("\r\n", "\n");
    let files = PROFILES
        .iter()
        .map(|p| read(&format!("{p}.digests")))
        .collect::<Result<Vec<_>, _>>()?;
    let (packed, ids) = pack(&text, &files)?;
    Ok((text, packed, ids))
}

const P: usize = PROFILES.len();
const QUAD_SIZE: usize = 4 + 8 * P;

fn read_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

fn read_index(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
}

impl Manifest {
    pub fn parse(text: &str, packed: &[u8], ids: &[u8]) -> Result<Self, String> {
        let text = text.replace("\r\n", "\n");
        let (header, tail) = text.rsplit_once("table ").ok_or("missing table")?;
        if !header.ends_with('\n') || tail != format!("{}\n", table_checksum(header, packed, ids)) {
            return Err("table checksum mismatch".into());
        }
        let mut lines = header.lines();
        if lines.next() != Some(format!("format {MANIFEST_FORMAT}").as_str()) {
            return Err("unknown format".into());
        }
        let sources = lines
            .next()
            .and_then(|s| s.strip_prefix("sources "))
            .ok_or("missing sources")?;
        unhex::<32>(sources)?;
        let mut profiles = Vec::<Profile>::new();
        for name in PROFILES {
            let (sig, settings) = lines
                .next()
                .and_then(|line| line.strip_prefix(&format!("profile {name} ")))
                .and_then(|s| s.split_once(' '))
                .ok_or("missing or reordered profile")?;
            let data = settings
                .strip_prefix("settings=1 data=")
                .ok_or("unknown settings")?;
            let signature = unhex::<16>(sig)?;
            if !data.starts_with("01000000")
                || !data.len().is_multiple_of(2)
                || !lower_hex(data)
                || hash_text(settings)[..16] != signature
                || profiles.iter().any(|p| p.signature == signature)
            {
                return Err("invalid or duplicate settings signature".into());
            }
            profiles.push(Profile {
                name: name.into(),
                signature,
                settings: settings.into(),
            });
        }
        let count = lines
            .next()
            .and_then(|s| s.strip_prefix("programs "))
            .ok_or("missing count")?;
        let n = count.parse::<u32>().map_err(|e| e.to_string())? as usize;
        if n == 0 || n.to_string() != count || lines.next().is_some() {
            return Err("invalid programs".into());
        }
        let qstart = n
            .checked_mul(8 * (1 + P))
            .and_then(|v| v.checked_add(16))
            .ok_or("size overflow")?;
        if n.checked_mul(32) != Some(ids.len())
            || packed.len() < qstart
            || &packed[..4] != b"VTD1"
            || read_index(&packed[4..]) != P
            || read_index(&packed[8..]) != n
        {
            return Err("bad table header".into());
        }
        let q = read_index(&packed[qstart - 4..]);
        if q > n
            || q.checked_mul(QUAD_SIZE)
                .and_then(|size| qstart.checked_add(size))
                != Some(packed.len())
        {
            return Err("bad quad length".into());
        }
        let mut previous = None;
        let ids = ids
            .chunks_exact(32)
            .enumerate()
            .map(|(i, bytes)| {
                let full: [u8; 32] = bytes.try_into().unwrap();
                let id = short(&full);
                if previous.is_some_and(|last| id <= last) || read_u64(&packed[12 + i * 8..]) != id {
                    return Err("bad packed ID");
                }
                previous = Some(id);
                Ok(full)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut successes = [false; P];
        for (i, cell) in packed[12 + 8 * n..qstart - 4].chunks_exact(8).enumerate() {
            if read_u64(cell) == 0 {
                return Err("empty base cell".into());
            }
            successes[i / n] |= read_u64(cell) > 1;
        }
        let mut last = None;
        for record in packed[qstart..].chunks_exact(QUAD_SIZE) {
            let i = read_index(record);
            if i >= n || last.is_some_and(|prev| i <= prev) {
                return Err("invalid quad index".into());
            }
            last = Some(i);
            for (p, cell) in record[4..].chunks_exact(8).enumerate() {
                if read_u64(cell) == 0 {
                    return Err("empty quad cell".into());
                }
                successes[p] |= read_u64(cell) > 1;
            }
        }
        if successes.contains(&false) {
            return Err("profile has no successful translations".into());
        }
        Ok(Self {
            sources: sources.into(),
            profiles,
            programs: n,
            packed: packed.to_vec(),
            ids,
        })
    }

    pub fn ids(&self) -> &[[u8; 32]] {
        &self.ids
    }

    pub fn expected(&self, profile: u16, container: &[u8; 32], v: Covered) -> Option<Expected> {
        let p = usize::from(profile);
        if p >= P {
            return None;
        }
        let i = self.ids.binary_search(container).ok()?;
        let n = self.ids.len();
        let value = match v {
            Covered::Base => read_u64(&self.packed[12 + 8 * (n * (1 + p) + i)..]),
            Covered::Quad => {
                let rows = &self.packed[16 + 8 * n * (1 + P)..];
                let mut lo = 0;
                let mut hi = rows.len() / QUAD_SIZE;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if read_index(&rows[mid * QUAD_SIZE..]) < i {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let record = rows.get(lo * QUAD_SIZE..(lo + 1) * QUAD_SIZE)?;
                if read_index(record) != i {
                    return None;
                }
                read_u64(&record[4 + p * 8..])
            }
        };
        Some(if value == 1 {
            Expected::TranslationError
        } else {
            Expected::Digest(value)
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Form {
    Base,
    Quad,
    BaseLean,
    QuadLean,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Quad => "quad",
            Self::BaseLean => "base-lean",
            Self::QuadLean => "quad-lean",
        }
    }

    fn for_stage(stage: Option<HwStage>, promoted_only: bool) -> &'static [Self] {
        match stage {
            Some(HwStage::Ps) if promoted_only => &[Self::Base, Self::Quad],
            Some(_) if promoted_only => &[Self::Base],
            Some(HwStage::Ps) => &[Self::Base, Self::Quad, Self::BaseLean, Self::QuadLean],
            Some(_) => &[Self::Base, Self::BaseLean],
            None => &[Self::Base],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Status {
    Ok,
    NotDxbc,
    Malformed,
    Isa,
    Unsupported,
}

impl From<ShaderError> for Status {
    fn from(error: ShaderError) -> Self {
        match error {
            ShaderError::NotDxbc => Self::NotDxbc,
            ShaderError::Malformed(_) => Self::Malformed,
            ShaderError::Isa { .. } => Self::Isa,
            ShaderError::Unsupported { .. } => Self::Unsupported,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Validation {
    Pass,
    Fail,
    Off,
    Na,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Observation {
    pub full: [u8; 32],
    pub stage: Option<HwStage>,
    pub form: Form,
    pub status: Status,
    pub dxil: Option<[u8; 32]>,
    pub abi: Option<[u8; 32]>,
    pub body: Option<u64>,
    pub validation: Validation,
    pub live_fallback: bool,
}

#[derive(Default)]
pub(crate) struct Metadata {
    pub facts: BTreeMap<String, String>,
    pub details: BTreeMap<String, String>,
}

pub(crate) struct Inventory {
    pub rows: Vec<Observation>,
    pub meta: Metadata,
    /// Loaded from `validated-dxil.bin`; never serialized into inventory facts
    /// or passed to the reversed child process.
    prior_validation: Fingerprints,
}

fn format_kv_lines(map: &BTreeMap<String, String>) -> String {
    map.iter()
        .map(|(k, v)| format!("{}={}\n", k.escape_default(), v.escape_default()))
        .collect()
}

pub(crate) fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

impl Inventory {
    /// Persist verified DXIL output digests only after primary validation and
    /// independent reversed-order child comparison succeed.
    pub fn finish_validation(&mut self, path: Option<&Path>) -> Result<(usize, usize)> {
        let mut prior = std::mem::take(&mut self.prior_validation);
        let mut new = Vec::new();
        let mut reused = 0usize;
        for row in &self.rows {
            if let Some(dxil) = row.dxil {
                ensure!(row.validation == Validation::Pass, "unvalidated DXIL");
                if prior.contains(&dxil) {
                    reused += 1;
                } else {
                    new.push(dxil);
                }
            }
        }
        let count = new.len();
        if let Some(path) = path {
            let dll = self
                .meta
                .facts
                .get("validator")
                .context("missing validator hash")?;
            prior.extend(new);
            if prior.len() > crate::translate::validation_cache::MAX_FINGERPRINTS {
                prior.clear();
                prior.extend(self.rows.iter().filter_map(|row| row.dxil));
            }
            let mut sorted: Vec<_> = prior.iter().collect();
            sorted.sort_unstable();
            save_fingerprint_set(path, &validation_header(dll)?, sorted.into_iter())
                .with_context(|| format!("saving DXIL validation cache {}", path.display()))?;
        }
        Ok((count, reused))
    }

    pub fn tsv(&self) -> String {
        let mut out = String::new();
        for r in &self.rows {
            let full = hash32_hex(r.full);
            let stage = r
                .stage
                .map(|s| format!("{s:?}").to_lowercase())
                .unwrap_or_else(|| "-".into());
            let opt_hash = |h: Option<[u8; 32]>| h.map(hash32_hex).unwrap_or_else(|| "-".into());
            writeln!(
                out,
                "{}\t{full}\t{stage}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                &full[..16],
                r.form.name(),
                format!("{:?}", r.status).to_lowercase(),
                opt_hash(r.dxil),
                opt_hash(r.abi),
                r.body
                    .map(|h| format!("{h:016x}"))
                    .unwrap_or_else(|| "-".into()),
                format!("{:?}", r.validation).to_lowercase(),
                u8::from(r.live_fallback)
            )
            .unwrap();
        }
        out
    }

    pub fn facts(&self) -> String {
        format_kv_lines(&self.meta.facts)
    }

    pub fn write(&self, out: &Path) -> Result<()> {
        fs::write(sidecar(out, ".facts"), self.facts())?;
        fs::write(sidecar(out, ".meta"), format_kv_lines(&self.meta.details))?;
        fs::write(out, self.tsv())?;
        Ok(())
    }
}

fn translation_stage(container: &[u8]) -> Option<HwStage> {
    let c = Container::parse(container).ok()?;
    let dxil = c.part(FourCC::DXIL)?;
    native_programs(dxil.data)
        .ok()?
        .into_iter()
        .find(|p| STAGES.contains(&p.stage))
        .map(|p| p.stage)
}

fn observe(
    c: &[u8],
    full: [u8; 32],
    promoted_only: bool,
    validator: &mut Option<Validator>,
    prior: &Fingerprints,
    details: &mut BTreeMap<String, String>,
) -> Vec<Observation> {
    let stage = translation_stage(c);
    Form::for_stage(stage, promoted_only)
        .iter()
        .map(|&form| {
            let _ = emit::live_quads_fell_back();
            let shader = emit::with_postfx_strips(emit::Strips::default(), || match form {
                Form::Base => emit::translate(c),
                Form::Quad => emit::translate_quad_masked(c),
                Form::BaseLean => emit::translate_with_lists(c),
                Form::QuadLean => emit::translate_quad_masked_with_lists(c),
            });
            let live_fallback = emit::live_quads_fell_back().is_some();
            let mut row = Observation {
                full,
                stage,
                form,
                status: Status::Ok,
                dxil: None,
                abi: None,
                body: None,
                validation: Validation::Na,
                live_fallback,
            };
            match shader {
                Ok(shader) => {
                    let digest = *blake3::hash(&shader.dxil).as_bytes();
                    row.dxil = Some(digest);
                    row.abi = Some(abi_digest(&shader));
                    row.body = Some(body_digest(&shader));
                    row.validation = match validator {
                        None if promoted_only => Validation::Na,
                        None => Validation::Off,
                        Some(v) => match validate_dxil(prior, &digest, &shader.dxil, |bytes| {
                            v.validate(bytes)
                        }) {
                            Ok(_) => Validation::Pass,
                            Err(error) => {
                                details.insert(format!("{}.{}", hash32_hex(full), form.name()), error);
                                Validation::Fail
                            }
                        },
                    };
                }
                Err(e) => {
                    details.insert(format!("{}.{}", hash32_hex(full), form.name()), e.to_string());
                    row.status = e.into();
                }
            }
            row
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) struct CollectOptions<'a> {
    pub validated_cache: Option<&'a Path>,
    pub validate: bool,
    pub jobs: usize,
    pub promoted_only: bool,
    pub reverse: bool,
}

fn spawn_pool(threads: usize, work: impl Fn() -> Result<()> + Sync) -> Result<()> {
    let failure = OnceLock::new();
    std::thread::scope(|scope| {
        for i in 0..threads.max(1) {
            std::thread::Builder::new()
                .name(format!("larp-manifest-{i}"))
                .stack_size(8 << 20)
                .spawn_scoped(scope, || {
                    if let Err(err) = work() {
                        let _ = failure.set(err);
                    }
                })?;
        }
        Ok::<(), std::io::Error>(())
    })?;
    failure.into_inner().map_or(Ok(()), Err)
}

pub(crate) fn collect_with(paths: &[PathBuf], options: CollectOptions<'_>) -> Result<Inventory> {
    let CollectOptions {
        validate,
        jobs,
        promoted_only,
        reverse,
        validated_cache,
    } = options;
    ensure!(
        validated_cache.is_none() || (validate && promoted_only && !reverse),
        "invalid validation cache mode"
    );
    ensure!(jobs > 0, "jobs must be positive");
    let selected = FIXTURE.get().copied().context("missing profile")?;
    let f = selected.fixture();
    let dll = validate
        .then(|| Validator::default_path().context("set LARP_DXIL to the validator DLL"))
        .transpose()?;
    // Fingerprint before loading the validator; refuse a changed DLL after measurement.
    let validator_hash = dll
        .as_deref()
        .map(file_blake3_hex)
        .transpose()?
        .unwrap_or_default();
    let prior_validation = if let Some(path) = validated_cache {
        let prior = load_fingerprint_set(path, &validation_header(&validator_hash)?);
        tracing::info!(
            "loaded {} DXIL validation fingerprints from {}",
            prior.len(),
            path.display()
        );
        prior
    } else {
        Fingerprints::new()
    };
    let mut rows = Vec::new();
    let mut meta = Metadata::default();
    let counts = Mutex::new(BTreeMap::<[u8; 32], u64>::new());
    let mut files = 0usize;
    for root in paths {
        for entry in walkdir::WalkDir::new(root).sort_by_file_name() {
            let entry = entry?;
            if entry.file_type().is_dir() {
                continue;
            }
            let path = entry.path();
            ensure!(
                entry.file_type().is_file() && entry.metadata()?.len() <= MAX_FILE,
                "unsupported or oversized input {}",
                path.display()
            );
            let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
            files += 1;
            let inputs = sources(&data);
            if larp_game::sgd5::is_sgd5(&data) {
                let packed_count = inputs.iter().filter(|s| matches!(s, Source::Packed(_))).count();
                ensure!(
                    packed_count > 0 || !data.starts_with(b"SGD5"),
                    "damaged archive {}",
                    path.display()
                );
            }
            if inputs.is_empty() {
                ensure!(
                    path != root && !data.starts_with(b"DXBC"),
                    "no valid records in {}",
                    path.display()
                );
                continue;
            }
            let next = AtomicUsize::new(0);
            let results = Mutex::new(Vec::new());
            spawn_pool(jobs.min(inputs.len()), || {
                let mut validator = validate
                    .then(|| Validator::load(dll.as_deref()))
                    .transpose()
                    .map_err(anyhow::Error::msg)?;
                let mut batch = Vec::new();
                let mut details = BTreeMap::new();
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= inputs.len() {
                        break;
                    }
                    let input = &inputs[if reverse { inputs.len() - 1 - idx } else { idx }];
                    let c = input
                        .bytes()
                        .with_context(|| format!("corrupt record {}{}", path.display(), input.label()))?;
                    let full = *blake3::hash(&c).as_bytes();
                    {
                        let mut seen = lock(&counts);
                        let n = seen.entry(full).or_default();
                        *n += 1;
                        if *n > 1 {
                            continue;
                        }
                    }
                    let observed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        observe(
                            &c,
                            full,
                            promoted_only,
                            &mut validator,
                            &prior_validation,
                            &mut details,
                        )
                    }))
                    .map_err(|_| anyhow::anyhow!("translator panic for {}", hash32_hex(full)))?;
                    batch.extend(observed);
                }
                lock(&results).push((batch, details));
                Ok(())
            })?;
            for (batch, details) in results.into_inner().unwrap() {
                rows.extend(batch);
                meta.details.extend(details);
            }
        }
    }
    ensure!(!rows.is_empty(), "empty inventory");
    rows.sort_unstable_by_key(|r| (r.full, r.form));
    let counts = counts.into_inner().unwrap();
    let mut corpus = blake3::Hasher::new();
    let mut previous = None;
    for (full, n) in &counts {
        ensure!(
            previous != Some(&full[..8]),
            "ambiguous program ID {}",
            hash32_hex(*full)
        );
        previous = Some(&full[..8]);
        corpus.update(full);
        corpus.update(&n.to_le_bytes());
    }
    let occurrences = counts.values().sum::<u64>();
    let mut environment = blake3::Hasher::new();
    for name in larp_shader::SWITCHES.iter().chain(EMULATION_SWITCHES) {
        if let Some(value) = std::env::var_os(name) {
            environment.update(name.as_bytes());
            environment.update(&[0]);
            environment.update(value.as_encoded_bytes());
            environment.update(&[0]);
        }
    }
    if let Some(path) = &dll {
        ensure!(
            file_blake3_hex(path)? == validator_hash,
            "validator changed during measurement"
        );
    }
    let scoped = scoped_digests_hex();
    let facts = &mut meta.facts;
    macro_rules! record {
        ($($name:literal => $value:expr),* $(,)?) => {
            $(facts.insert($name.into(), ($value).to_string());)*
        };
    }
    record!(
        "profile" => selected.name(),
        "vendor" => f.vendor_id,
        "device" => f.device_id,
        "wine" => f.wine,
        "amd" => emit::host_amd(),
        "nvidia" => emit::host_nvidia(),
        "rdna2" => emit::host_rdna2(),
        "rdna4" => selected == TranslationProfile::AmdRdna4,
        "max_wave" => emit::host_max_wave(),
        "wave32" => emit::host_uses_wave32(),
        "heap" => emit::view_heap_limit(),
        "title" => emit::view_title_limit(),
        "float" => emit::host_float_bits(),
        "passes" => emit::shader_opt(),
        "kills" => emit::kills_go_on_key().unwrap_or_default(),
        "no_live" => emit::no_live_quads_key().unwrap_or_default(),
        "native_16bit" => emit::host_native_16bit(),
        "loop_limit" => emit::loop_limit(),
        "loop_report" => emit::loop_report(),
        "environment" => environment.finalize().to_hex(),
        "toolchain" => include_str!("../../../rust-toolchain.toml").replace("\r\n", "\n"),
        "diagnostics" => cfg!(feature = "diagnostics"),
        "debug" => cfg!(debug_assertions),
        "validator" => validator_hash,
        "files" => files,
        "occurrences" => occurrences,
        "duplicates" => occurrences - counts.len() as u64,
        "programs" => counts.len(),
        "errors" => rows.iter().filter(|r| r.status != Status::Ok).count(),
        "skips" => 0,
        "fallbacks" => rows.iter().filter(|r| r.live_fallback).count(),
        "corpus" => corpus.finalize().to_hex(),
        "scoped" => scoped,
    );
    meta.details
        .insert("sources".into(), larp_shader::SOURCES.into());
    meta.details
        .insert("rules_tables".into(), larp_shader::RULES_TABLES_DIGEST.into());
    meta.details.insert("jobs".into(), jobs.to_string());
    meta.details
        .insert("binary".into(), file_blake3_hex(&std::env::current_exe()?)?);
    meta.details.insert(
        "validator_path".into(),
        dll.unwrap_or_default().display().to_string(),
    );
    Ok(Inventory {
        rows,
        meta,
        prior_validation,
    })
}

fn check_environment(
    release: bool,
    diagnostics: bool,
    present: impl Fn(&str) -> bool,
) -> Result<()> {
    ensure!(
        release && !diagnostics,
        "requires a release host build without diagnostics"
    );
    for name in larp_shader::SWITCHES.iter().chain(EMULATION_SWITCHES) {
        ensure!(!present(name), "unexpected translator control {name}");
    }
    Ok(())
}

fn release_environment() -> Result<()> {
    check_environment(!cfg!(debug_assertions), cfg!(feature = "diagnostics"), |n| {
        std::env::var_os(n).is_some()
    })
}

fn checked_equal(rows: &str, facts: &str, other: &str, other_facts: &str) -> Result<()> {
    ensure!(
        rows.ends_with('\n') && other.ends_with('\n'),
        "incomplete inventory"
    );
    let mut child = other.split_terminator('\n');
    for row in rows.split_terminator('\n') {
        let mut fields: Vec<_> = row.split('\t').collect();
        ensure!(fields.len() == 10, "invalid inventory row");
        let id = fields[0];
        let expected = if fields[4] == "ok" { "pass" } else { "na" };
        ensure!(fields[8] == expected, "unexpected validation result for {id}");
        fields[8] = "na";
        let line = child.next().context("missing child translation")?;
        ensure!(
            fields.into_iter().eq(line.split('\t')),
            "different translation for {id}"
        );
    }
    ensure!(child.next().is_none(), "extra child translation");

    // Only the primary loads and fingerprints the validator DLL.
    fn comparable(facts: &str) -> impl Iterator<Item = &str> {
        facts
            .split_inclusive('\n')
            .filter(|line| !line.starts_with("validator="))
    }
    ensure!(
        facts.lines().any(|line| line.starts_with("corpus="))
            && comparable(facts).eq(comparable(other_facts)),
        "different translation facts"
    );
    Ok(())
}

fn require_stage_coverage(inventory: &Inventory) -> Result<()> {
    for stage in STAGES {
        ensure!(
            inventory.rows.iter().any(|row| {
                row.stage == Some(stage)
                    && row.form == Form::Base
                    && row.validation == Validation::Pass
            }),
            "missing validated {stage:?} coverage"
        );
    }
    Ok(())
}

type Population = Vec<([u8; 32], String)>;

fn pack_rows(tsv: &str) -> Result<(Population, String)> {
    ensure!(
        tsv.ends_with('\n') && tsv.is_ascii() && !tsv.contains('\r'),
        "noncanonical inventory"
    );
    let full_inventory = tsv.contains("\tbase-lean\t");
    let mut lines = tsv.lines();
    let mut programs = Vec::<([u8; 32], String)>::new();
    let mut text = String::new();
    let mut successes = 0usize;
    while let Some(first) = lines.next() {
        let mut first_fields = first.split('\t');
        let id = first_fields.next().unwrap();
        let full = first_fields.next().context("missing full ID")?;
        let hash = unhex::<32>(full).map_err(anyhow::Error::msg)?;
        ensure!(
            id == &full[..16]
                && programs
                    .last()
                    .is_none_or(|(last, _)| short(last) < short(&hash)),
            "duplicate or mismatched ID {id}"
        );
        let stage = first_fields.next().context("missing stage")?;
        let forms: &[&str] = match stage {
            "ps" if full_inventory => &["base", "quad", "base-lean", "quad-lean"],
            "vs" | "cs" | "ms" if full_inventory => &["base", "base-lean"],
            "ps" => &["base", "quad"],
            "vs" | "cs" | "ms" | "-" => &["base"],
            _ => anyhow::bail!("unknown stage {stage}"),
        };
        programs.push((hash, stage.into()));
        text.push_str(id);
        for (i, form) in forms.iter().enumerate() {
            let line = if i == 0 {
                first
            } else {
                lines.next().context("missing translation form")?
            };
            let fields: Vec<_> = line.split('\t').collect();
            ensure!(
                fields.len() == 10
                    && fields[..4] == [id, full, stage, *form]
                    && matches!(fields[9], "0" | "1"),
                "invalid form for {id}"
            );
            let value = match fields[4] {
                "ok" => {
                    ensure!(
                        stage != "-" && fields[8] == "pass",
                        "unvalidated translation {id}"
                    );
                    for digest_hex in &fields[5..7] {
                        unhex::<32>(digest_hex).map_err(anyhow::Error::msg)?;
                    }
                    let d = unhex::<8>(fields[7]).map_err(anyhow::Error::msg)?;
                    ensure!(u64::from_be_bytes(d) > 1, "reserved digest {id}");
                    successes += 1;
                    fields[7]
                }
                "unsupported" => {
                    ensure!(
                        fields[5..9] == ["-", "-", "-", "na"],
                        "invalid error {id}"
                    );
                    "E"
                }
                status => anyhow::bail!("unreviewed {status} for {id}"),
            };
            if !form.ends_with("-lean") {
                write!(text, " {value}")?;
            }
        }
        writeln!(text, " # {full}")?;
    }
    ensure!(successes > 0, "no successful translations");
    Ok((programs, text))
}

fn unique_directory(parent: &Path) -> Result<PathBuf> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let dir = parent.join(format!("bc-manifest-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir)?;
    Ok(dir)
}

fn publish_set(out: &Path, header: &str, files: &[String]) -> Result<()> {
    let (manifest, _, _) = assemble(header, files).map_err(anyhow::Error::msg)?;
    fs::create_dir_all(out)?;
    let staging = unique_directory(out)?;
    let mut names = Vec::new();
    for (name, data) in PROFILES.iter().zip(files) {
        let file = format!("{name}.digests");
        fs::write(staging.join(&file), data)?;
        names.push(file);
    }
    fs::write(staging.join("manifest.txt"), &manifest)?;
    read_directory(&staging).map_err(anyhow::Error::msg)?;
    names.push("manifest.txt".into());
    for name in names {
        fs::rename(staging.join(&name), out.join(name))?;
    }
    fs::remove_dir(staging)?;
    let (written, _, _) = read_directory(out).map_err(anyhow::Error::msg)?;
    ensure!(
        written == manifest,
        "another writer changed the translation table"
    );
    Ok(())
}

fn manifest_inputs(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut inputs = Vec::new();
    for path in paths {
        if path.is_dir() {
            let containers = [path.join("game_scarlett_master.exe"), path.join("shaders.rpf")];
            if containers.iter().all(|p| p.is_file()) {
                inputs.extend(containers);
                continue;
            }
        }
        inputs.push(path);
    }
    inputs
}

pub(crate) fn compare(old: &Manifest, new: &Manifest) -> bool {
    if old.sources != new.sources {
        println!("sources {} -> {}", old.sources, new.sources);
    }
    let all: BTreeSet<_> = old.ids().iter().chain(new.ids()).collect();
    for (p, (a, b)) in old.profiles.iter().zip(&new.profiles).enumerate() {
        if a != b {
            println!(
                "{} signature {} -> {}",
                a.name,
                hex(&a.signature),
                hex(&b.signature)
            );
        }
        for id in &all {
            for form in [Covered::Base, Covered::Quad] {
                let left = old.expected(p as u16, id, form);
                let right = new.expected(p as u16, id, form);
                if left != right {
                    let change = match (left, right) {
                        (None, _) => "added",
                        (_, None) => "removed",
                        (Some(Expected::TranslationError), _)
                        | (_, Some(Expected::TranslationError)) => "status",
                        _ => "changed",
                    };
                    println!(
                        "{} {} {form:?} {change} {left:?} -> {right:?}",
                        a.name,
                        hex(*id)
                    );
                }
            }
        }
    }
    old == new
}

pub(crate) fn check_profile(
    paths: &[PathBuf],
    profile: &str,
    jobs: usize,
    scratch: &Path,
    validated_cache: Option<&Path>,
) -> Result<Inventory> {
    release_environment()?;
    ensure!(jobs > 0 && !paths.is_empty(), "missing paths or zero jobs");
    let selected = publish_profile(profile)?;
    let index = TranslationProfile::ALL
        .iter()
        .position(|&p| p == selected)
        .context("unknown profile")?
        + 1;
    let label = format!("[{index}/{}] {profile}", TranslationProfile::ALL.len());
    let start = Instant::now();
    eprintln!("{label}: pass 1/2 ({jobs} threads, validated)...");
    let mut primary = collect_with(
        paths,
        CollectOptions {
            validate: true,
            validated_cache,
            jobs,
            promoted_only: true,
            reverse: false,
        },
    )?;
    let rows = primary.tsv();
    pack_rows(&rows)?;
    require_stage_coverage(&primary)?;

    let child_jobs = jobs.saturating_sub(1).max(2);
    eprintln!("{label}: pass 2/2 ({child_jobs} threads, reversed child)...");
    fs::create_dir_all(scratch)?;
    let out = scratch.join(format!("{profile}.tsv"));
    let child = sidecar(&out, ".child");
    let status = Command::new(std::env::current_exe()?)
        .args([
            "shader-manifest",
            "--check",
            "--worker",
            profile,
            "--out",
        ])
        .arg(scratch)
        .arg("--child-out")
        .arg(&child)
        .args(["--reverse", "--jobs"])
        .arg(child_jobs.to_string())
        .arg("--")
        .args(paths)
        .status()?;
    ensure!(status.success(), "independent measurement failed for {profile}");
    checked_equal(
        &rows,
        &primary.facts(),
        &fs::read_to_string(&child)?,
        &fs::read_to_string(sidecar(&child, ".facts"))?,
    )?;
    ensure!(
        fs::read_to_string(sidecar(&child, ".meta"))?
            .lines()
            .filter_map(|line| line.strip_prefix("sources="))
            .eq([larp_shader::SOURCES]),
        "child source mismatch"
    );
    primary.write(&out)?;
    let settings = effective_settings();
    ensure!(!settings.custom(), "unexpected translation override");
    fs::write(
        sidecar(&out, ".settings"),
        format!("{}\n{}", larp_shader::SOURCES, settings.text()),
    )?;
    let (validated_new, validated_reused) = primary.finish_validation(validated_cache)?;
    eprintln!(
        "{label}: done in {:.1}s (validated {validated_new} new, {validated_reused} reused)",
        start.elapsed().as_secs_f64()
    );
    Ok(primary)
}

fn run_child(paths: &[PathBuf], profile: &str, jobs: usize, out: &Path, reverse: bool) -> Result<()> {
    release_environment()?;
    ensure!(jobs > 0 && !paths.is_empty(), "missing paths or zero jobs");
    publish_profile(profile)?;
    let inventory = collect_with(
        paths,
        CollectOptions {
            validated_cache: None,
            validate: false,
            jobs,
            promoted_only: true,
            reverse,
        },
    )?;
    inventory.write(out)?;
    Ok(())
}

pub(crate) fn run_args(args: ManifestArgs) -> Result<()> {
    if let Some(profile) = args.worker {
        let jobs = args
            .jobs
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, usize::from));
        let paths = manifest_inputs(crate::default_paths(args.paths)?);
        if let Some(child_out) = args.child_out {
            return run_child(&paths, &profile, jobs, &child_out, args.reverse);
        }
        check_profile(
            &paths,
            &profile,
            jobs,
            &args.out,
            args.validated_cache.as_deref(),
        )?;
        return Ok(());
    }
    ensure!(
        args.check || args.write,
        "shader-manifest requires --check or --write"
    );
    run(args.paths, args.out, args.write, args.jobs, args.validation_cache)
}

pub(crate) fn run(
    paths: Vec<PathBuf>,
    out: PathBuf,
    write: bool,
    jobs: Option<usize>,
    validation_cache: Option<PathBuf>,
) -> Result<()> {
    release_environment()?;
    let jobs = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, usize::from));
    ensure!(jobs > 0, "jobs must be positive");
    let paths = manifest_inputs(crate::default_paths(paths)?);
    let scratch = unique_directory(&std::env::temp_dir())?;
    eprintln!("checked inventories: {}", scratch.display());
    let validated = ValidationCache::new(validation_cache, &scratch, &paths)?;
    let mut header = format!(
        "format {MANIFEST_FORMAT}\nsources {}\n",
        larp_shader::SOURCES
    );
    let mut population = None;
    let mut files = Vec::new();
    let exe = std::env::current_exe()?;
    for profile in TranslationProfile::ALL {
        let name = profile.name();
        let status = Command::new(&exe)
            .args(["shader-manifest", "--check", "--worker", name, "--jobs"])
            .arg(jobs.to_string())
            .arg("--out")
            .arg(&scratch)
            .arg("--validated-cache")
            .arg(validated.path())
            .arg("--")
            .args(&paths)
            .status()
            .with_context(|| format!("running worker for {name}"))?;
        ensure!(status.success(), "profile check failed for {name}");
        let path = scratch.join(format!("{name}.tsv"));
        let settings = fs::read_to_string(sidecar(&path, ".settings"))?;
        let (sources, text) = settings.split_once('\n').context("missing settings")?;
        ensure!(sources == larp_shader::SOURCES, "worker source mismatch");
        let sig = hex(&hash_text(text)[..16]);
        writeln!(header, "profile {name} {sig} {text}")?;
        let (current, rows) = pack_rows(&fs::read_to_string(&path)?)?;
        let facts = fs::read_to_string(sidecar(&path, ".facts"))?;
        let corpus = facts
            .lines()
            .find_map(|line| line.strip_prefix("corpus="))
            .context("missing corpus hash")?;
        let current = (current, corpus.to_owned());
        if let Some(previous) = &population {
            ensure!(previous == &current, "unequal profile populations");
        } else {
            population = Some(current);
        }
        files.push(rows);
    }
    let (programs, _) = population.context("missing profiles")?;
    writeln!(header, "programs {}", programs.len())?;
    if write {
        publish_set(&out, &header, &files)
    } else {
        let (manifest_text, packed, ids) = assemble(&header, &files).map_err(anyhow::Error::msg)?;
        let expected = Manifest::parse(&manifest_text, &packed, &ids).map_err(anyhow::Error::msg)?;
        let (old_text, old_packed, old_ids) =
            read_directory(&out).map_err(anyhow::Error::msg)?;
        let previous = Manifest::parse(&old_text, &old_packed, &old_ids).map_err(anyhow::Error::msg)?;
        ensure!(compare(&previous, &expected), "manifest comparison failed");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestCli {
        #[command(subcommand)]
        cmd: TestCmd,
    }

    #[derive(clap::Subcommand)]
    enum TestCmd {
        ShaderManifest(ManifestArgs),
    }

    fn rows() -> String {
        let id = "12".repeat(32);
        ["base", "quad", "base-lean", "quad-lean"]
            .iter()
            .enumerate()
            .map(|(i, form)| {
                format!(
                    "{}\t{id}\tps\t{form}\tok\t{id}\t{id}\t{:016x}\tpass\t0\n",
                    &id[..16],
                    i + 2
                )
            })
            .collect()
    }

    #[test]
    fn digests_text_round_trips_and_packs() {
        let (ids, text) = pack_rows(&rows()).unwrap();
        assert_eq!(ids.len(), 1);
        let parsed = parse_rows(&text).unwrap();
        assert_eq!(parsed[0].base, Expected::Digest(2));
        assert_eq!(parsed[0].quad, Some(Expected::Digest(3)));
        let mut header = format!(
            "format {MANIFEST_FORMAT}\nsources {}\n",
            larp_shader::SOURCES
        );
        for (index, name) in PROFILES.iter().enumerate() {
            let mut settings = effective_settings();
            settings.float_bits = index as u32;
            let text_settings = settings.text();
            writeln!(
                header,
                "profile {name} {} {text_settings}",
                hex(&hash_text(&text_settings)[..16])
            )
            .unwrap();
        }
        header.push_str("programs 1\n");
        let dir = unique_directory(&std::env::temp_dir()).unwrap();
        assert!(read_directory(&dir).is_err());
        let files = vec![text; PROFILES.len()];
        publish_set(&dir, &header, &files).unwrap();
        publish_set(&dir, &header, &files).unwrap();
        let (text, packed, ids) = read_directory(&dir).unwrap();
        let table = Manifest::parse(&text, &packed, &ids).unwrap();
        assert!(compare(&table, &table));

        // Mismatch detection on changed digest.
        let mut changed_files = files.clone();
        changed_files[0] = changed_files[0].replace("0000000000000002", "0000000000000009");
        let (other_text, other_packed, other_ids) = assemble(&header, &changed_files).unwrap();
        let other = Manifest::parse(&other_text, &other_packed, &other_ids).unwrap();
        assert!(!compare(&table, &other));

        fs::remove_file(dir.join("amd.digests")).unwrap();
        assert!(read_directory(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn promoted_and_full_inventories_pack_identically() {
        let mut full = rows();
        for (byte, stage) in [("34", "vs"), ("56", "cs"), ("78", "ms")] {
            let id = byte.repeat(32);
            for form in ["base", "base-lean"] {
                let short = &id[..16];
                writeln!(
                    full,
                    "{short}\t{id}\t{stage}\t{form}\tok\t{id}\t{id}\t0000000000000002\tpass\t0"
                )
                .unwrap();
            }
        }
        let promoted: String = full
            .split_inclusive('\n')
            .filter(|line| !line.contains("-lean"))
            .collect();
        assert_eq!(pack_rows(&full).unwrap(), pack_rows(&promoted).unwrap());
        assert!(pack_rows(promoted.split_inclusive('\n').next().unwrap()).is_err());
        assert!(pack_rows(&full.split_inclusive('\n').take(3).collect::<String>()).is_err());
    }

    #[test]
    fn duplicate_program_id_bails() {
        assert!(pack_rows(&rows().repeat(2)).is_err());
        assert!(pack_rows("").is_err());
        assert!(pack_rows(&rows().replace("base-lean", "quad-lean")).is_err());
        for bad in ["fail", "off", "na"] {
            assert!(pack_rows(&rows().replace("pass", bad)).is_err());
        }
        for status in ["skipped", "isa", "malformed", "panic", "unsupported"] {
            assert!(pack_rows(&rows().replace("\tok\t", &format!("\t{status}\t"))).is_err());
        }
    }

    #[test]
    fn refuses_translator_environment_and_diagnostics() {
        for name in larp_shader::SWITCHES.iter().chain(EMULATION_SWITCHES) {
            assert!(check_environment(true, false, |n| n == *name).is_err(), "{name}");
        }
        assert!(check_environment(true, false, |n| n == "LARP_ASYNC_CLOSE").is_ok());
        assert!(check_environment(true, true, |_| false).is_err());
        assert!(check_environment(false, false, |_| false).is_err());
    }

    #[test]
    fn check_child_mismatch_bails() {
        let mut primary: String = rows().split_inclusive('\n').take(2).collect();
        let id = "34".repeat(32);
        writeln!(
            primary,
            "{}\t{id}\tcs\tbase\tunsupported\t-\t-\t-\tna\t0",
            &id[..16]
        )
        .unwrap();
        pack_rows(&primary).unwrap();
        let child = primary.replace("\tpass\t", "\tna\t");
        let facts = "corpus=abc\nprofile=amd\nvalidator=123\n";
        let child_facts = "corpus=abc\nprofile=amd\nvalidator=\n";
        let check = |other: &str| checked_equal(&primary, facts, other, child_facts);
        check(&child).unwrap();
        for column in 0..10 {
            let (first, rest) = child.split_once('\n').unwrap();
            let mut fields: Vec<_> = first.split('\t').collect();
            fields[column] = if column == 9 { "1" } else { "changed" };
            let changed = format!("{}\n{rest}", fields.join("\t"));
            assert!(check(&changed).is_err(), "accepted mismatch in column {column}");
        }
        for bad in ["fail", "off", "na"] {
            let invalid = primary.replacen("pass", bad, 1);
            assert!(checked_equal(&invalid, facts, &child, child_facts).is_err());
        }
        for bad in ["corpus=xyz\nprofile=amd\n", "corpus=abc\nprofile=nvidia\n", ""] {
            assert!(checked_equal(&primary, facts, &child, bad).is_err());
        }
        assert!(check(&child.repeat(2)).is_err());
        assert!(check(child.split_inclusive('\n').next().unwrap()).is_err());
        assert!(check(child.trim_end()).is_err());
        assert!(checked_equal("", facts, "", facts).is_err());
    }

    #[test]
    fn worker_cache_flag_is_internal_to_profile_workers() {
        let parse = |extra: &[&str]| {
            TestCli::try_parse_from(
                ["larp", "shader-manifest", "--check", "--out", "scratch", "--validated-cache", "file"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
        };
        assert!(parse(&[]).is_err());
        assert!(parse(&["--worker", "amd"]).is_ok());
        assert!(parse(&["--worker", "amd", "--validation-cache", "other"]).is_err());
        let parsed = TestCli::try_parse_from([
            "larp",
            "shader-manifest",
            "--write",
            "--out",
            "scratch",
            "--validation-cache",
            "cache.bin",
        ])
        .unwrap();
        let TestCmd::ShaderManifest(args) = parsed.cmd;
        assert!(args.write && !args.check);
        assert_eq!(args.validation_cache.as_deref(), Some(Path::new("cache.bin")));
        assert!(TestCli::try_parse_from([
            "larp",
            "shader-manifest",
            "--write",
            "--check",
            "--out",
            "scratch",
        ])
        .is_err());
    }

    #[test]
    fn forms_and_output_digests_are_well_formed() {
        assert_eq!(
            Form::for_stage(Some(HwStage::Ps), false),
            [Form::Base, Form::Quad, Form::BaseLean, Form::QuadLean]
        );
        assert_eq!(Form::for_stage(Some(HwStage::Ps), true), [Form::Base, Form::Quad]);
        for stage in [HwStage::Vs, HwStage::Cs, HwStage::Ms] {
            assert_eq!(Form::for_stage(Some(stage), false), [Form::Base, Form::BaseLean]);
            assert_eq!(Form::for_stage(Some(stage), true), [Form::Base]);
        }
        assert_eq!(Form::for_stage(None, true), [Form::Base]);

        let a = emit::host::stub_ps();
        let mut b = a.clone();
        b.dxil.push(0);
        assert_ne!(body_digest(&a), body_digest(&b));
        assert_eq!(abi_digest(&a), abi_digest(&b));
        b.global_samplers_mask ^= 1;
        assert_ne!(abi_digest(&a), abi_digest(&b));
    }

    #[test]
    fn game_root_and_explicit_inputs_preserve_order() {
        let dir = unique_directory(&std::env::temp_dir()).unwrap();
        let archive = dir.join("shaders.rpf");
        let exe = dir.join("game_scarlett_master.exe");
        fs::write(&archive, []).unwrap();
        fs::write(&exe, []).unwrap();
        fs::File::create(dir.join("anim.rpf"))
            .unwrap()
            .set_len(MAX_FILE + 1)
            .unwrap();
        fs::create_dir(dir.join("XboxGDK")).unwrap();
        fs::write(dir.join("XboxGDK/foo.zip"), []).unwrap();
        assert_eq!(manifest_inputs(vec![dir.clone()]), [exe.clone(), archive.clone()]);
        let explicit = vec![archive.clone(), exe, archive];
        assert_eq!(manifest_inputs(explicit.clone()), explicit);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn digests_deterministic_across_jobs_and_reversed_order() {
        const CHILD: &str = "BC_TEST_INVENTORY_WORKER";
        if std::env::var_os(CHILD).is_none() {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            for name in larp_shader::SWITCHES.iter().chain(EMULATION_SWITCHES) {
                cmd.env_remove(name);
            }
            let test = std::thread::current();
            let result = cmd
                .args(["--exact", test.name().unwrap()])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(result.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }
        publish_profile("amd").unwrap();
        let a = unhex::<172>(
            "445842430000000000000000000000000000000001000000ac00000001000000240000004458494c800000000000000000000000000000000000000000000000000000005844415401000000240000000d0000003000000050000000584243480300000038000000000000001401000000000000789c730b0ef66564646060616400033608c5f07edfda7ba460a83638c0259e016340ed6341925340574c2300b21a863141e37e00d8763027",
        )
        .unwrap();
        let mut b = a;
        b[4] = 1;
        let dir = unique_directory(&std::env::temp_dir()).unwrap();
        let file = dir.join("synthetic.bin");
        fs::write(&file, [a, b, a, b].concat()).unwrap();
        let measure = |jobs, promoted_only, reverse| {
            collect_with(
                std::slice::from_ref(&file),
                CollectOptions {
                    validated_cache: None,
                    validate: false,
                    jobs,
                    promoted_only,
                    reverse,
                },
            )
        };
        let single = measure(1, false, false).unwrap();
        let many = measure(4, false, false).unwrap();
        let nested = dir.join("nested");
        fs::create_dir(&nested).unwrap();
        fs::write(nested.join("duplicate.bin"), a).unwrap();
        let walked = collect_with(
            &manifest_inputs(vec![dir.clone()]),
            CollectOptions {
                validated_cache: None,
                validate: false,
                jobs: 2,
                promoted_only: false,
                reverse: false,
            },
        )
        .unwrap();
        assert_eq!(walked.tsv(), single.tsv());
        assert_eq!(walked.meta.facts["files"], "2");
        assert_eq!(walked.meta.facts["duplicates"], "3");
        assert_eq!(single.rows.len(), 4);
        assert!(require_stage_coverage(&single).is_err());
        assert_eq!(single.meta.facts["duplicates"], "2");
        assert_eq!(single.tsv(), many.tsv());
        assert_eq!(single.facts(), many.facts());
        assert!(single.rows.iter().all(|r| r.validation == Validation::Off));

        let forward = measure(1, true, false).unwrap();
        let reversed = measure(4, true, true).unwrap();
        assert_eq!(forward.rows.len(), 2);
        assert!(
            forward
                .rows
                .iter()
                .all(|r| r.form == Form::Base && r.validation == Validation::Na)
        );
        assert_eq!(forward.tsv(), reversed.tsv());
        assert_eq!(forward.facts(), reversed.facts());
        fs::write(&file, b"SGD5").unwrap();
        assert!(measure(1, false, false).is_err());
        fs::remove_dir_all(dir).unwrap();
        assert!(measure(1, false, false).is_err());
    }

    #[test]
    fn finish_validation_tracks_new_and_reused_entries() {
        let dir = unique_directory(&std::env::temp_dir()).unwrap();
        let path = dir.join("validated-dxil.bin");
        let dxil_a = b"shader-a";
        let dxil_b = b"shader-b";
        let dig_a = *blake3::hash(dxil_a).as_bytes();
        let dig_b = *blake3::hash(dxil_b).as_bytes();
        let dll = blake3::hash(b"dxil-dll-v1").to_hex().to_string();
        let mut meta = Metadata::default();
        meta.facts.insert("validator".into(), dll.clone());
        let row_a = Observation {
            full: [1; 32],
            stage: Some(HwStage::Cs),
            form: Form::Base,
            status: Status::Ok,
            dxil: Some(dig_a),
            abi: None,
            body: None,
            validation: Validation::Pass,
            live_fallback: false,
        };
        let mut inv = Inventory {
            rows: vec![row_a.clone()],
            meta,
            prior_validation: Fingerprints::new(),
        };
        assert_eq!(inv.finish_validation(Some(&path)).unwrap(), (1, 0));
        let prior = load_fingerprint_set(&path, &validation_header(&dll).unwrap());
        inv.prior_validation = prior;
        let mut row_b = row_a;
        row_b.full = [2; 32];
        row_b.dxil = Some(dig_b);
        row_b.validation = Validation::Fail;
        inv.rows.push(row_b);
        assert!(inv.finish_validation(Some(&path)).is_err());
        let prior = load_fingerprint_set(&path, &validation_header(&dll).unwrap());
        assert!(!prior.contains(&dig_b));
        inv.prior_validation = prior;
        inv.rows[1].validation = Validation::Pass;
        assert_eq!(inv.finish_validation(Some(&path)).unwrap(), (1, 1));
        assert_eq!(
            load_fingerprint_set(&path, &validation_header(&dll).unwrap()),
            Fingerprints::from([dig_a, dig_b])
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
