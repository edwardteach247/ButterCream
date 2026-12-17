//! The processors this process may run on, and how many threads each of
//! the layer's pools gets from them (`LARP_THREADS_AUTO`, default ON).
//!
//! `std::thread::available_parallelism` counts every processor of the PC on
//! Windows, also where the process was started on fewer (a launcher's or a
//! job's affinity, `start /affinity`): pools sized by it put more threads
//! than processors on that share of the PC. [`usable`] counts the process's
//! own processors; [`Topology::detect`] reads its cores (SMT, a hybrid's P-
//! and E-cores) within them.

use std::sync::OnceLock;

/// The logical processors in the process's affinity mask, at least 1; the
/// PC's count where the system does not say. Asked once.
pub fn usable() -> usize {
    process_mask().1
}

/// The process's affinity mask (0: not told) and its processor count.
fn process_mask() -> (usize, usize) {
    static MASK: OnceLock<(usize, usize)> = OnceLock::new();
    *MASK.get_or_init(|| {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
        let all = std::thread::available_parallelism().map_or(4, |n| n.get());
        let (mut process, mut system) = (0usize, 0usize);
        // SAFETY: out pointers to locals; the pseudo handle needs no closing.
        let told = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } != 0;
        let usable = in_mask(told.then_some(process), all);
        if usable < all {
            tracing::info!("processors: process started on {usable} of {all} logical CPUs; sizing pools by affinity mask");
        }
        (if told { process } else { 0 }, usable)
    })
}

fn in_mask(mask: Option<usize>, all: usize) -> usize {
    match mask {
        Some(mask) if mask != 0 => (mask.count_ones() as usize).min(all).max(1),
        _ => all.max(1),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Topology {
    pub fast_cores: usize,
    pub slow_cores: usize,
    pub logical: usize,
    pub smt: bool,
}

impl Topology {
    pub fn of(fast: usize, slow: usize, smt: bool) -> Topology {
        let fast = fast.max(1);
        Topology {
            fast_cores: fast,
            slow_cores: slow,
            logical: fast * (1 + usize::from(smt)) + slow,
            smt,
        }
    }

    fn from_cores(cores: &[(u8, u64)], allowed: u64) -> Option<Topology> {
        let mine: Vec<(u8, u32)> = cores
            .iter()
            .map(|&(class, mask)| (class, (if allowed == 0 { mask } else { mask & allowed }).count_ones()))
            .filter(|&(_, n)| n > 0)
            .collect();
        let best = mine.iter().map(|c| c.0).max()?;
        let fast: Vec<_> = mine.iter().filter(|c| c.0 == best).collect();
        Some(Topology {
            fast_cores: fast.len(),
            slow_cores: mine.len() - fast.len(),
            logical: mine.iter().map(|c| c.1 as usize).sum(),
            smt: fast.iter().any(|c| c.1 > 1),
        })
    }

    pub fn detect() -> Topology {
        let mask = process_mask().0 as u64;
        match system_cores().and_then(|cores| Topology::from_cores(&cores, mask)) {
            Some(t) => t,
            None => {
                let logical = usable();
                Topology {
                    fast_cores: (logical / 2).max(1),
                    slow_cores: 0,
                    logical,
                    smt: logical > 1,
                }
            }
        }
    }

    pub fn describe(&self) -> String {
        let kinds = if self.slow_cores > 0 {
            format!("{}P + {}E", self.fast_cores, self.slow_cores)
        } else {
            "all alike".to_owned()
        };
        format!(
            "{} cores / {} threads ({kinds}{})",
            self.fast_cores + self.slow_cores,
            self.logical,
            if self.smt { ", SMT" } else { "" }
        )
    }
}

pub fn this_pc() -> &'static Topology {
    static PC: OnceLock<Topology> = OnceLock::new();
    PC.get_or_init(Topology::detect)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pool {
    Pipelines,
    Wide,
    Storage,
    Recording,
}

impl Pool {
    pub const ALL: [Pool; 4] = [Pool::Pipelines, Pool::Wide, Pool::Storage, Pool::Recording];

    fn name(self) -> &'static str {
        match self {
            Pool::Pipelines => "pipelines",
            Pool::Wide => "wide",
            Pool::Storage => "storage",
            Pool::Recording => "recording",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub pc: Topology,
    pub title_cores: usize,
    pub spare: usize,
}

impl Budget {
    pub fn of(pc: &Topology) -> Budget {
        let fast = pc.fast_cores.max(1);
        let title_cores = (fast / 2).clamp(2, 4);
        Budget {
            pc: *pc,
            title_cores,
            spare: fast.saturating_sub(1 + title_cores).max(1),
        }
    }

    pub fn threads(&self, pool: Pool) -> usize {
        let logical = self.pc.logical.max(1);
        match pool {
            Pool::Pipelines => (logical * 3 / 4).clamp(2, 24),
            Pool::Wide => (self.spare + 1).clamp(2, 6),
            Pool::Storage => (logical / 2).clamp(2, 8),
            // Wave B.1 + C.2 + V3-2.7 + GitHub #3 fix: 8C/16T (7700X) keeps optimal 8
            // recording workers. Cap `>= 24T` at 10 (not 12/14): retail `1.0.2.1`
            // initializes a second 16-bit context-slot mask `0x1475E7EB8 = 0x0FFF`
            // (12 slots `0..=11`, `title+0x247116e`). Exceeding 12 concurrent contexts
            // (`12 workers + 1 render = 13`) causes `title+0x5eb21b0` to store
            // `0xFFFFFFFF` into `[grcContext + 0x12190]` and crash at `title+0x4dbce6e`.
            // 10 workers + 1 render thread = 11 <= 12 (1 spare slot) until all 473
            // references to `[grcContext + 0x12190]` and `0x14a943ac0` are audited.
            Pool::Recording => match logical {
                0..=11 => 5,
                12..=15 => 6,
                16..=23 => 8,
                _ => 10,
            },
        }
    }
}

fn before(pool: Pool, usable: usize) -> usize {
    match pool {
        Pool::Pipelines => (usable * 3 / 4).clamp(2, 24),
        Pool::Wide => (usable / 4).clamp(2, 6),
        Pool::Storage => (usable / 2).clamp(4, 8),
        Pool::Recording => 8,
    }
}

pub fn auto() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_THREADS_AUTO").map_or(true, |v| v.trim() != "0"))
}

pub fn threads(pool: Pool) -> usize {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| tracing::info!("threads: {}", line()));
    if auto() {
        Budget::of(this_pc()).threads(pool)
    } else {
        before(pool, usable())
    }
}

/// Caps DirectStorage worker threads at 4 on `2048..=8704 MiB` (2–8 GiB class,
/// including DXGI-reported `~8192`–`8704 MiB`) discrete GPUs so concurrent
/// staging does not oversubscribe tight VRAM budgets (`26-mandy`). UMA/APU
/// adapters and GPUs outside that range keep `base`.
pub fn storage_threads_for_vram(base: usize, dedicated_vram_mib: u64, is_uma: bool) -> usize {
    if !is_uma && (2048..=8704).contains(&dedicated_vram_mib) {
        base.min(4)
    } else {
        base
    }
}

fn line() -> String {
    let budget = Budget::of(this_pc());
    let pools = Pool::ALL
        .iter()
        .map(|&p| {
            let (rule, old) = (budget.threads(p), before(p, usable()));
            if auto() || rule == old {
                format!("{} {rule}", p.name())
            } else {
                format!("{} {old} (the rule: {rule})", p.name())
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "this process: {}; kept 1 core to submit, {} for the title; pools {}: {pools}",
        budget.pc.describe(),
        budget.title_cores,
        if auto() { "by the PC" } else { "as before (LARP_THREADS_AUTO=0)" }
    )
}

fn system_cores() -> Option<Vec<(u8, u64)>> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
    };
    let mut len = 0u32;
    // SAFETY: a null buffer asks for the size.
    unsafe {
        GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut len)
    };
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: the buffer holds `len` bytes.
    if len == 0
        || unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                words.as_mut_ptr().cast(),
                &mut len,
            )
        } == 0
    {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    parse_cores(&bytes)
}

fn parse_cores(buf: &[u8]) -> Option<Vec<(u8, u64)>> {
    let word = |at: usize, n: usize| buf[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b));
    let mut cores = Vec::new();
    let mut at = 0;
    while at + 8 <= buf.len() {
        let size = word(at + 4, 4) as usize;
        if size < 48 || at + size > buf.len() {
            return None;
        }
        if word(at, 4) == 0 {
            if word(at + 30, 2) != 1 || word(at + 40, 2) != 0 {
                return None;
            }
            cores.push((buf[at + 9], word(at + 32, 8)));
        }
        at += size;
    }
    (!cores.is_empty()).then_some(cores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_the_mask() {
        assert_eq!(in_mask(Some(0xffff), 16), 16);
        assert_eq!(in_mask(Some(0x3f), 16), 6);
        assert_eq!(in_mask(Some(0x555), 16), 6);
        assert_eq!(in_mask(None, 12), 12);
        assert_eq!(in_mask(Some(0), 12), 12);
        assert_eq!(in_mask(Some(usize::MAX), 32), 32);
        assert_eq!(in_mask(None, 0), 1);
    }

    fn sizes(pc: Topology) -> [usize; 4] {
        let b = Budget::of(&pc);
        Pool::ALL.map(|p| b.threads(p))
    }

    #[test]
    fn the_rule_on_testers_pcs() {
        let cases = [
            (Topology::of(4, 0, true), [6, 2, 4, 5]),
            (Topology::of(6, 0, false), [4, 3, 3, 5]),
            (Topology::of(6, 0, true), [9, 3, 6, 6]),
            (Topology::of(8, 0, true), [12, 4, 8, 8]),
            (Topology::of(12, 0, true), [18, 6, 8, 10]),
            (Topology::of(16, 0, true), [24, 6, 8, 10]),
            (Topology::of(6, 8, true), [15, 3, 8, 8]),
            (Topology::of(3, 0, true), [4, 2, 3, 5]),
        ];
        for (pc, want) in cases {
            assert_eq!(sizes(pc), want, "{}", pc.describe());
        }
        // GitHub #3: hybrid 8P+8E (24T) must stay <= 10 so 10 + 1 render <= 12-bit 0x1475E7EB8 mask.
        assert_eq!(Budget::of(&Topology::of(8, 8, true)).threads(Pool::Recording), 10);
    }

    fn record(class: u8, smt: bool, mask: u64) -> Vec<u8> {
        let mut r = vec![0u8; 48];
        r[4..8].copy_from_slice(&48u32.to_le_bytes());
        r[8] = u8::from(smt);
        r[9] = class;
        r[30..32].copy_from_slice(&1u16.to_le_bytes());
        r[32..40].copy_from_slice(&mask.to_le_bytes());
        r
    }

    #[test]
    fn records_are_read_into_a_topology() {
        let mut buf = Vec::new();
        buf.extend(record(1, true, 0b11));
        buf.extend(record(1, true, 0b1100));
        for i in 0..3 {
            buf.extend(record(0, false, 1 << (4 + i)));
        }
        let cores = parse_cores(&buf).unwrap();
        let t = Topology::from_cores(&cores, 0).unwrap();
        assert_eq!(t, Topology { fast_cores: 2, slow_cores: 3, logical: 7, smt: true });
        assert_eq!(t.describe(), "5 cores / 7 threads (2P + 3E, SMT)");
        assert_eq!(
            Topology::from_cores(&cores, 0b1_0101).unwrap(),
            Topology { fast_cores: 2, slow_cores: 1, logical: 3, smt: false }
        );
        assert!(parse_cores(&buf[..40]).is_none());
        assert!(parse_cores(&[]).is_none());
    }

    #[test]
    fn storage_threads_capped_only_for_small_discrete_vram() {
        for mib in [0, 512, 2047, 8705, 12_288, 16_384, 24_576] {
            assert_eq!(storage_threads_for_vram(8, mib, false), 8, "discrete {mib} MiB");
        }
        for mib in [2048, 3072, 4096, 6144, 8192, 8704] {
            assert_eq!(storage_threads_for_vram(8, mib, false), 4, "discrete {mib} MiB");
            assert_eq!(storage_threads_for_vram(4, mib, false), 4, "discrete {mib} MiB base 4");
            assert_eq!(storage_threads_for_vram(3, mib, false), 3, "discrete {mib} MiB base 3");
            assert_eq!(storage_threads_for_vram(0, mib, false), 0, "discrete {mib} MiB base 0");
            assert_eq!(storage_threads_for_vram(8, mib, true), 8, "UMA {mib} MiB uncapped");
        }
    }

    #[test]
    fn this_process() {
        let n = usable();
        assert!(n >= 1 && n <= std::thread::available_parallelism().map_or(usize::MAX, |n| n.get()));
        let pc = Topology::detect();
        assert!(pc.fast_cores >= 1 && pc.logical >= pc.fast_cores + pc.slow_cores && pc.logical <= n);
    }
}
