//! Replay just the successful attempt of a costly search (`50-larp-nerr 54ea8fa`, W9D-13).
//!
//! The embedded table (`replay.txt`) is strictly an optimization sealed by the compile-time
//! `crate::SOURCES` + `crate::SCOPED_DIGESTS` hashes. Any change to any core or scoped translator
//! source disables the table cleanly until regenerated, and every miss — including any rule or
//! output digest mismatch — falls back directly to the full `translate_structured` search.

use super::*;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

type Digest = [u8; 32];
type Table = BTreeMap<Digest, Vec<Hint>>;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Form {
    Threaded { split: bool },
    Wide(Vec<usize>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Hint {
    pub(super) rules: Digest,
    pub(super) output: Digest,
    pub(super) form: Form,
    pub(super) hosts: u8,
}

static RECORDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static RECORDS: Mutex<Table> = Mutex::new(Table::new());

/// One bit per standard ButterCream runtime host configuration (`PORTABLE_VIEWS = 1_000_000`,
/// `SINGLES = 1 << 15`, `STAGED = 3 << 16`, default `shader_opt` & `SWITCHES`).
/// Non-default limits, opt masks, or active `SWITCHES` env overrides return `None` and fall back
/// directly to the full `translate_structured` search.
pub(super) fn host() -> Option<u8> {
    if any_switch_env_set() {
        return None;
    }
    const PORTABLE_VIEWS: u32 = 1_000_000;
    const SINGLES: u32 = 1 << 15;
    const STAGED: u32 = 3 << 16;
    if view_heap_limit() != PORTABLE_VIEWS - 1
        || view_title_limit() != PORTABLE_VIEWS - 2 - SINGLES - STAGED
        || !shader::indirection_table_enabled()
        || shader_opt() != parse_shader_opt(None)
        || loop_limit() != lower::LOOP_LIMIT
        || loop_report()
        || host_intel_windows()
        || host_ultra_gi_reflections()
        || bitcode::opt::scene_opt_enabled()
        || lower::exchange_pair_enabled()
    {
        return None;
    }
    let wave32 = host_uses_wave32();
    let f16 = host_native_16bit();
    let bit = match (
        host_nvidia(),
        host_amd_windows(),
        wave32,
        f16,
        HOST_BLACKWELL.load(std::sync::atomic::Ordering::Relaxed),
        host_rdna2(),
    ) {
        (false, false, false, false, false, false) => 0,
        (false, false, true, false, false, false) => 1,
        (true, false, true, false, false, false) => 2,
        (true, false, true, true, false, false) => 3,
        (false, true, false, true, false, false) => 4,
        (false, true, true, true, false, false) => 5,
        (true, false, true, true, true, false) => 6,
        (false, true, false, true, false, true) => 7,
        _ => return None,
    };
    Some(1 << bit)
}

fn any_switch_env_set() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| {
        crate::SWITCHES
            .iter()
            .any(|name| std::env::var_os(name).is_some())
    })
}

/// Native wave32 compute has no wave64 alternatives, pixel quad variants, mesh corners, or
/// graphics user-zero modes. Exclude ray-query substituted programs.
pub(super) fn eligible(c: &Container, native: &NativeProgram) -> bool {
    native.stage == HwStage::Cs
        && !native.wave64
        && native.code.len() >= 32 * 1024
        && !sites::listed(by_hash::hash(c))
}

/// Seals `body` against the compile-time `SOURCES` digest and all `SCOPED_DIGESTS`.
pub(super) fn seal(body: &str) -> blake3::Hash {
    let mut h = blake3::Hasher::new_derive_key("ButterCream shader replay v1");
    h.update(crate::SOURCES.as_bytes());
    for &(name, digest) in crate::SCOPED_DIGESTS {
        h.update(name.as_bytes());
        h.update(&digest);
    }
    h.update(body.as_bytes()).finalize()
}

pub(super) fn parse(text: &str) -> Option<Table> {
    let text = text.replace("\r\n", "\n");
    let (header, body) = text.split_once('\n')?;
    if blake3::Hash::from_hex(header).ok()? != seal(body) {
        return None;
    }
    let mut table = Table::new();
    for line in body.lines() {
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split_ascii_whitespace();
        let key = blake3::Hash::from_hex(fields.next()?).ok()?;
        let hosts = fields.next()?.parse::<u8>().ok()?;
        let rules = match fields.next()? {
            "-" => by_hash::NO_RULES,
            hash => *blake3::Hash::from_hex(hash).ok()?.as_bytes(),
        };
        let output = *blake3::Hash::from_hex(fields.next()?).ok()?.as_bytes();
        let form = match fields.next()? {
            "thread" => Form::Threaded { split: false },
            "split" => Form::Threaded { split: true },
            list => {
                let wide = list
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()
                    .ok()?;
                if wide.is_empty() || !wide.is_sorted_by(|a, b| a < b) {
                    return None;
                }
                Form::Wide(wide)
            }
        };
        let entries = table.entry(*key.as_bytes()).or_default();
        if fields.next().is_some()
            || hosts == 0
            || entries.iter().any(|h| h.hosts & hosts != 0)
        {
            return None;
        }
        entries.push(Hint {
            rules,
            output,
            form,
            hosts,
        });
    }
    Some(table)
}

fn table() -> Option<&'static Table> {
    static TABLE: OnceLock<Option<Table>> = OnceLock::new();
    TABLE
        .get_or_init(|| parse(include_str!("replay.txt")))
        .as_ref()
}

pub(super) fn try_emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
) -> Option<HostShader> {
    if RECORDING.load(std::sync::atomic::Ordering::Relaxed) || !eligible(c, native) {
        return None;
    }
    let host = host()?;
    let hints = table()?.get(blake3::hash(c.raw).as_bytes())?;
    let hint = hints.iter().find(|hint| hint.hosts & host != 0)?;
    verified(c, native, p, hint)
}

fn verified(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    hint: &Hint,
) -> Option<HostShader> {
    if hint.rules != by_hash::rules_for(c.raw) {
        return None;
    }
    reset_lowering();
    let result = with_rules(c, || {
        lower::with_idle_lds_reads(false, || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                attempt(c, native, p, &hint.form)
            }))
        })
    });
    reset_lowering();
    let shader = result.ok()??;
    if digest(&shader) != hint.output {
        return None;
    }
    Some(shader)
}

fn attempt(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    form: &Form,
) -> Option<HostShader> {
    let threaded;
    let (p, st, split) = match form {
        Form::Wide(branches) => {
            for &b in branches {
                if !matches!(p.blocks.get(b)?.exit, ir::Exit::Branch { .. }) {
                    return None;
                }
            }
            let wide: std::collections::HashSet<usize> = branches.iter().copied().collect();
            let st = structure::structure_wide(p, &wide).ok()?;
            if st.wide != wide {
                return None;
            }
            (p, st, false)
        }
        Form::Threaded { split } => {
            let st = structure::structure(p).ok()?;
            let edges = threading::constant_edges(p, &st);
            if edges.is_empty() {
                return None;
            }
            threaded = ir::thread_edges(p, &edges).ok()?;
            (&threaded, structure::structure(&threaded).ok()?, *split)
        }
    };
    let io = io::raise(p, native).ok()?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).ok()?;
    let emit = || emit_program(c, native, p, &st, &io, &res);
    let (shader, _) = if split {
        lower::with_split_joins(emit)
    } else {
        emit()
    }
    .ok()?;
    Some(shader)
}

/// Records a discovered form during offline replay table regeneration.
pub(super) fn record_if_active(
    c: &Container,
    native: &NativeProgram,
    shader: &HostShader,
    mut form: Form,
) {
    if !RECORDING.load(std::sync::atomic::Ordering::Relaxed)
        || !eligible(c, native)
        || lower::measured_on()
    {
        return;
    }
    let Some(mask) = host() else { return };
    if let Form::Wide(branches) = &mut form {
        branches.sort_unstable();
        branches.dedup();
        if branches.is_empty() {
            return;
        }
    }
    let hint = Hint {
        rules: by_hash::rules_for(c.raw),
        output: digest(shader),
        form,
        hosts: mask,
    };
    let key = *blake3::hash(c.raw).as_bytes();
    let mut guard = RECORDS.lock().unwrap();
    let rows = guard.entry(key).or_default();
    if let Some(existing) = rows
        .iter_mut()
        .find(|h| h.rules == hint.rules && h.form == hint.form && h.output == hint.output)
    {
        existing.hosts |= mask;
    } else if !rows.iter().any(|h| h.hosts & mask != 0) {
        rows.push(hint);
        rows.sort_unstable();
    }
}

/// Formats and seals a replay table body against the current `SOURCES` and `SCOPED_DIGESTS`.
pub(super) fn format_table(entries: &Table) -> String {
    let mut body = String::new();
    for (key, hints) in entries {
        for Hint {
            rules,
            form,
            output,
            hosts,
        } in hints
        {
            let rules = if *rules == by_hash::NO_RULES {
                "-".to_owned()
            } else {
                blake3::Hash::from(*rules).to_string()
            };
            let form = match form {
                Form::Threaded { split: false } => "thread".to_owned(),
                Form::Threaded { split: true } => "split".to_owned(),
                Form::Wide(branches) => branches
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            };
            body += &format!(
                "{} {hosts} {rules} {} {form}\n",
                blake3::Hash::from(*key),
                blake3::Hash::from(*output)
            );
        }
    }
    format!("{}\n{body}", seal(&body))
}

/// Runs `f` with replay recording active and returns the formatted, sealed `replay.txt`.
pub fn record_session(f: impl FnOnce()) -> String {
    RECORDS.lock().unwrap().clear();
    RECORDING.store(true, std::sync::atomic::Ordering::Relaxed);
    f();
    RECORDING.store(false, std::sync::atomic::Ordering::Relaxed);
    let captured = std::mem::take(&mut *RECORDS.lock().unwrap());
    format_table(&captured)
}

/// Exhaustive digest of every field of [`HostShader`] so any binding change invalidates replay.
fn digest(shader: &HostShader) -> Digest {
    let HostShader {
        stage,
        dxil,
        user_data,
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
        user_data_reg,
        packed_t252,
        direct_constants,
        direct_manifest: _,
    } = shader;
    let mut f = by_hash::Feed(blake3::Hasher::new_derive_key("ButterCream HostShader v1"));
    f.u8(*stage as u8);
    f.usize(dxil.len());
    f.0.update(dxil);
    f.list(
        user_data,
        |f,
         &UserData {
             index,
             slot,
             root,
             dword,
         }| {
            f.u32(index);
            f.u8(slot);
            match root {
                RootType::Constants => f.u8(0),
                RootType::Descriptor => f.u8(1),
                RootType::Table => f.u8(2),
                RootType::ImmediateSampler => f.u8(3),
                RootType::ResourceHeap => f.u8(4),
                RootType::SamplerHeap => f.u8(5),
                RootType::Other(n) => {
                    f.u8(6);
                    f.u32(n);
                }
            }
            f.u32(dword);
        },
    );
    f.list(samplers, |f, words| {
        for &w in words {
            f.u32(w);
        }
    });
    f.list(
        static_samplers,
        |f,
         &StaticSampler {
             filter,
             address,
             mip_lod_bias,
             max_anisotropy,
             comparison,
             border,
             min_lod,
             max_lod,
         }| {
            f.u32(filter);
            for a in address {
                f.u32(a);
            }
            f.u32(mip_lod_bias.to_bits());
            f.u32(max_anisotropy);
            f.u32(comparison);
            f.u32(border);
            f.u32(min_lod.to_bits());
            f.u32(max_lod.to_bits());
        },
    );
    f.u32(*global_samplers_mask);
    for slots in [root_cbvs, root_srvs, root_uavs] {
        f.list(slots, |f, &slot| f.u8(slot));
    }
    f.list(
        root_indexed_views,
        |f,
         &resource::RootIndexedView {
             table_slot,
             constant_slot,
             constant_dword,
             byte_offset,
             shift,
         }| {
            f.u8(table_slot);
            f.u8(constant_slot);
            f.u32(constant_dword);
            f.u32(byte_offset);
            f.u8(shift);
        },
    );
    f.list(half_views, |f, &(slot, entry)| {
        f.u8(slot);
        f.u32(entry);
    });
    f.u32(*half_accesses);
    for &n in lds_meetings {
        f.u32(n);
    }
    f.list(constant_reads, |f, &(slot, dword, end, computed)| {
        f.u8(slot);
        f.u32(dword);
        f.u32(end);
        f.u32(computed);
    });
    f.list(slot_views, |f, &(slot, entry)| {
        f.u8(slot);
        f.u32(entry);
    });
    f.u8(*user_data_reg);
    f.bool(*packed_t252);
    f.list(
        direct_constants,
        |f,
         &DirectConstant {
             root_slot,
             table_param,
             entry,
             end,
         }| {
            f.u8(root_slot);
            f.u8(table_param);
            f.u32(entry);
            f.u32(end);
        },
    );
    *f.0.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    #[test]
    fn embedded_replay_table_is_sealed_to_current_sources() {
        assert!(
            table().is_some(),
            "replay.txt seal is stale — regenerate replay.txt after final source edits"
        );
    }

    #[test]
    fn reject_changed_truncated_or_ambiguous_tables() {
        let key = blake3::hash(b"container");
        let output = blake3::hash(b"result");
        let row = format!("{key} 8 - {output} 2,29,34\n");
        let checked = |body: &str| parse(&format!("{}\n{body}", seal(body)));
        assert_eq!(checked(&row).unwrap().len(), 1);
        assert!(parse(&format!("{}\n{}", seal(&row), row.trim_end())).is_none());
        assert!(checked(&row.repeat(2)).is_none());
        let mask = |bits| row.replace(" 8 ", &format!(" {bits} "));
        assert!(checked(&mask(0)).is_none());
        assert!(checked(&mask(256)).is_none());
        assert!(checked(&mask(255)).is_some());
        assert!(checked(&format!("{row}{}", mask(128))).is_some());
        assert!(checked(&format!("{}{}", mask(128), mask(136))).is_none());
        for bad in ["", "2,2", "3,2", "1,", "1,2 3", "bad"] {
            assert!(checked(&row.replace("2,29,34", bad)).is_none());
        }
    }

    #[test]
    fn reject_bad_branches_and_wrong_output_then_search_normally() {
        let c = Container {
            digest: [0; 16],
            version: (1, 0),
            size: 0,
            parts: vec![],
            raw: &[],
        };
        // s_cbranch_execz past a nop to s_endpgm.
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 1,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [32, 1, 1],
            }),
            code: [0xbf88_0001u32, 0xbf80_0000, 0xbf81_0000]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        };
        let p = ir::build(&native.code, false, 1).unwrap();
        let original = translate_built(&c, &native, &p).unwrap();
        let mut h = Hint {
            rules: by_hash::rules_for(c.raw),
            output: [0; 32],
            form: Form::Wide(vec![0]),
            hosts: 1,
        };
        let mut shader = attempt(&c, &native, &p, &h.form).unwrap();
        h.output = digest(&shader);
        assert_eq!(verified(&c, &native, &p, &h), Some(shader.clone()));
        shader.dxil[0] ^= 1;
        assert_ne!(digest(&shader), h.output);
        shader.dxil[0] ^= 1;
        shader.root_srvs.push(7);
        h.output = digest(&shader);
        assert!(verified(&c, &native, &p, &h).is_none());
        for b in [1, p.blocks.len(), usize::MAX] {
            h.form = Form::Wide(vec![b]);
            assert!(attempt(&c, &native, &p, &h.form).is_none());
        }
        assert!(lower::take_needs().is_empty());
        assert_eq!(lower::take_live_quads(), [0, 0]);
        assert_eq!(translate_built(&c, &native, &p).unwrap(), original);
    }

    /// Offline generator: seals `src/emit/replay.txt` against final `SOURCES` + `SCOPED_DIGESTS`
    /// and captures verified replay hints from any `.cdxil` containers in `LARP_REPLAY_DIR`
    /// across standard ButterCream NVIDIA (wave32 + native F16) and AMD Windows (wave64 + F16)
    /// host profiles.
    #[test]
    #[ignore = "offline replay.txt generator; run with --ignored"]
    fn regenerate_replay_txt() {
        const PORTABLE_VIEWS: u32 = 1_000_000;
        const SINGLES: u32 = 1 << 15;
        const STAGED: u32 = 3 << 16;

        let dir = std::env::var("LARP_REPLAY_DIR").ok();
        let out_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("emit")
            .join("replay.txt");

        let mut files = Vec::new();
        if let Some(dir) = dir {
            fn collect(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
                if let Ok(rd) = std::fs::read_dir(dir) {
                    for entry in rd.flatten() {
                        let path = entry.path();
                        if path.is_dir() {
                            collect(&path, out);
                        } else if path.extension().is_some_and(|e| e == "cdxil") {
                            out.push(path);
                        }
                    }
                }
            }
            collect(std::path::Path::new(&dir), &mut files);
            files.sort();
        }
        let containers: Vec<Vec<u8>> = files
            .iter()
            .filter_map(|p| std::fs::read(p).ok())
            .collect();

        let prev_heap = view_heap_limit();
        let prev_title = view_title_limit();
        let prev_nv = host_nvidia();
        let prev_amd = host_amd();
        let prev_f16 = host_native_16bit();

        set_view_heap_limit(PORTABLE_VIEWS - 1);
        set_view_title_limit(PORTABLE_VIEWS - 2 - SINGLES - STAGED);
        set_host_native_16bit(true);

        let text = record_session(|| {
            // NVIDIA wave32 + native F16 (RTX 20/30/40/50)
            set_host_nvidia(true);
            set_host_amd(false);
            set_host_max_wave(32);
            for bytes in &containers {
                let _ = translate(bytes);
            }
            // AMD Windows wave64 + native F16 (RDNA 3/4)
            set_host_nvidia(false);
            set_host_amd(true);
            set_host_max_wave(64);
            for bytes in &containers {
                let _ = translate(bytes);
            }
        });

        set_view_heap_limit(prev_heap);
        set_view_title_limit(prev_title);
        set_host_nvidia(prev_nv);
        set_host_amd(prev_amd);
        set_host_native_16bit(prev_f16);
        set_host_max_wave(0);

        assert!(parse(&text).is_some(), "generated replay.txt failed parse");
        std::fs::write(&out_path, &text).expect("write replay.txt");
        let lines = text.lines().count().saturating_sub(1);
        eprintln!(
            "Wrote {} ({lines} replay hints from {} containers)",
            out_path.display(),
            containers.len()
        );
    }
}
