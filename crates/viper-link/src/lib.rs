// Attribution (GPL-3.0-or-later, section 7(b)):
// Uses `viper-layout` from VIper Framework (`viper-community/viper` v0.3.12).
// In-process section linker and PE parser derived from Z-ROX (`zrox-patch`) by
// KLVS and Z-ROX. See `CREDITS.md` and `NOTICE-ZROX.md`.

//! In-process `.viper` section linker for ButterCream.
//!
//! Validates the target Xbox executable against [`layout::game::SUPPORTED`]
//! (headers, every signature byte site, vtable slot, and optional import slot),
//! maps one or more freestanding `no_std` VIper mod DLLs (such as
//! `viper_bench.dll`) into a contiguous `.viper` section buffer, fills each
//! mod's [`layout::Link`] block with the game's own IAT slots, builds the hook
//! trampoline, and returns the exact section bytes + relocation list + hook
//! bytes without duplicating the 115 MB game executable in memory.

pub use viper_layout as layout;
pub mod pe;

use std::collections::BTreeSet;

use layout::{
    ABI_VERSION, Build, CONFIG_SIZE, HOOK_EXPORT, HookKind, IMPORTS, Image, LINK_EXPORT,
    LINK_MAGIC, Mismatch, SECTION_NAME, link_offsets as lo,
};
use pe::{Error, Pe, Result, align_up, dir, fail, hex, put_u32, put_u64, u32_at, u64_at};

/// Most mods one executable can carry.
pub const MAX_MODS: usize = 64;

/// One mod to link: its DLL bytes, display name, and embedded `viper.toml` text.
#[derive(Debug, Clone)]
pub struct ModInput<'a> {
    pub name: String,
    pub dll: &'a [u8],
    pub config: String,
}

/// Where [`link_section`] placed one mod inside the `.viper` section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedMod {
    pub name: String,
    pub rva: u32,
    pub size: u32,
    pub hook_entry: u32,
}

/// In-memory output ready to be rebased to `actual_base`, copied into a +2 GiB
/// RWX allocation at `actual_base + section_rva`, and activated by patching
/// `actual_base + hook_site` from `hook_old` to `hook_new`.
#[derive(Debug, Clone)]
pub struct LinkedSection {
    pub image_base: u64,
    pub size_of_image: u32,
    pub section_rva: u32,
    pub section: Vec<u8>,
    /// RVAs of 64-bit pointers inside `section` built for `image_base`.
    pub new_relocs: Vec<u32>,
    pub hook_site: u32,
    pub hook_old: Vec<u8>,
    pub hook_new: Vec<u8>,
    pub hook_entry: u32,
    pub hook_resume: u32,
    pub mods: Vec<LinkedMod>,
    pub imports_resolved: usize,
    pub unwind_entries_added: usize,
}

impl LinkedSection {
    /// Rebases all 64-bit pointers inside `self.section` from `self.image_base`
    /// to `actual_base` in place.
    pub fn rebase_to(&mut self, actual_base: u64) -> Result<()> {
        let delta = actual_base.wrapping_sub(self.image_base);
        if delta == 0 {
            return Ok(());
        }
        for &rva in &self.new_relocs {
            let off = rva
                .checked_sub(self.section_rva)
                .ok_or_else(|| {
                    Error(format!(
                        "relocation RVA {rva:#x} before section {:#x}",
                        self.section_rva
                    ))
                })? as usize;
            let v = u64_at(&self.section, off)?;
            put_u64(&mut self.section, off, v.wrapping_add(delta));
        }
        self.image_base = actual_base;
        Ok(())
    }
}

struct FileImage<'a> {
    pe: &'a Pe,
    bytes: &'a [u8],
}

impl Image for FileImage<'_> {
    fn read(&self, rva: u32, len: usize) -> Option<&[u8]> {
        self.pe.bytes(self.bytes, rva, len).ok()
    }
}

fn describe_mismatch(m: Mismatch, build: &Build, img: &FileImage<'_>) -> String {
    match m {
        Mismatch::Timestamp { found } => format!(
            "unsupported game build: timestamp {found:#010x} (supported: {}, timestamp {:#010x})",
            build.name, build.timestamp
        ),
        Mismatch::SizeOfImage { found } => format!(
            "unsupported game build: image size {found:#x} (supported: {}, image size {:#x})",
            build.name, build.size_of_image
        ),
        Mismatch::ImageBase { found } => {
            format!("unexpected image base {found:#x} (expected {:#x})", build.preferred_base)
        }
        Mismatch::Site(s) => {
            let found = img
                .read(s.rva, s.bytes.len())
                .map(hex)
                .unwrap_or_else(|| "nothing (not in the file)".into());
            format!(
                "{} at RVA {:#x}: expected {}, found {found} (a different or modified game build?)",
                s.name,
                s.rva,
                hex(s.bytes)
            )
        }
        Mismatch::VtableSlot { slot, found } => format!(
            "vtable {:#x} +{:#x} ({}) holds {found:#x}, expected {:#x}",
            slot.vtable,
            slot.slot,
            slot.name,
            build.preferred_base + slot.target as u64
        ),
        Mismatch::HookShape(s) => {
            format!("{} at RVA {:#x} is not a `call`/`jmp rel32`", s.name, s.rva)
        }
    }
}

/// Checks that `exe` matches `build` across headers, every signature site,
/// vtable slot, and optional import slot.
pub fn check_game(exe: &[u8], build: &Build) -> Result<Pe> {
    let pe = Pe::parse(exe)?;
    if pe.machine != pe::MACHINE_AMD64 {
        return fail("not an x86-64 executable");
    }
    if pe.sections.iter().any(|s| s.name == SECTION_NAME) {
        return fail("executable already carries a .viper section");
    }
    let img = FileImage { pe: &pe, bytes: exe };
    build
        .check_headers(pe.timestamp, pe.size_of_image, pe.image_base)
        .map_err(|m| Error(describe_mismatch(m, build, &img)))?;
    if pe.dir(exe, dir::SECURITY)?.0 != 0 {
        return fail("executable carries a signature block; expected unsigned retail build");
    }
    build
        .verify(&img)
        .map_err(|m| Error(describe_mismatch(m, build, &img)))?;
    check_optional_imports(&pe, exe, layout::game::optional_imports(build.timestamp))?;
    Ok(pe)
}

fn check_optional_imports(pe: &Pe, exe: &[u8], slots: &[layout::ImportSlot]) -> Result<()> {
    if slots.is_empty() {
        return Ok(());
    }
    let all = pe.imports(exe)?;
    for s in slots {
        let found = all.iter().find(|(_, _, rva)| *rva == s.rva);
        match found {
            Some((d, n, _)) if d.eq_ignore_ascii_case(s.dll) && n == s.name => {}
            Some((d, n, _)) => {
                return fail(format!(
                    "import slot {:#x} is {d}!{n}, not {}!{} as VIper expects",
                    s.rva, s.dll, s.name
                ));
            }
            None => {
                return fail(format!(
                    "import slot {:#x} ({}!{}) is not in the game's import table",
                    s.rva, s.dll, s.name
                ));
            }
        }
    }
    Ok(())
}

/// Resolves every required VIper import slot RVA in `exe`.
pub fn resolve_imports(pe: &Pe, exe: &[u8]) -> Result<Vec<(String, String, u32)>> {
    let all = pe.imports(exe)?;
    IMPORTS
        .iter()
        .map(|(dll, f)| {
            let hits: Vec<_> = all
                .iter()
                .filter(|(d, n, _)| d.eq_ignore_ascii_case(dll) && n == f)
                .collect();
            match hits.as_slice() {
                [one] => Ok((*one).clone()),
                [] => fail(format!(
                    "game does not import {dll}!{f}, which VIper runtime requires"
                )),
                _ => fail(format!("game imports {dll}!{f} more than once")),
            }
        })
        .collect()
}

struct ModImage {
    pe: Pe,
    image: Vec<u8>,
    relocs: Vec<(u32, u16)>,
    link_rva: u32,
    hook_rva: u32,
    pdata: (u32, u32),
}

fn load_mod(dll: &[u8]) -> Result<ModImage> {
    let pe = Pe::parse(dll).map_err(|e| Error(format!("mod: {e}")))?;
    if pe.machine != pe::MACHINE_AMD64 {
        return fail("mod: not an x86-64 DLL");
    }
    if pe.entry != 0 {
        return fail("mod: has an entry point (must link with /NOENTRY)");
    }
    if !pe.imports(dll)?.is_empty() {
        return fail("mod: imports external DLLs; VIper mods must be freestanding");
    }
    if pe.dir(dll, dir::TLS)?.0 != 0 {
        return fail("mod: uses TLS, which an injected .viper section cannot carry");
    }
    let exports = pe.exports(dll)?;
    let export = |n: &str| {
        exports
            .iter()
            .find(|(e, _)| e == n)
            .map(|(_, r)| *r)
            .ok_or_else(|| {
                Error(format!(
                    "mod: missing `{n}` export (is `viper::register!` used?)"
                ))
            })
    };
    let link_rva = export(LINK_EXPORT)?;
    let hook_rva = export(HOOK_EXPORT)?;
    let image = pe.map(dll)?;
    if u64_at(&image, link_rva as usize + lo::MAGIC)? != LINK_MAGIC {
        return fail("mod: VIPER_LINK block has wrong magic");
    }
    if u32_at(&image, link_rva as usize + lo::ABI)? != ABI_VERSION {
        return fail("mod: VIPER_LINK ABI version mismatch");
    }
    if link_rva as usize + lo::SIZE > image.len() {
        return fail("mod: VIPER_LINK block runs past image end");
    }
    let relocs = pe.relocs(dll)?;
    let pdata = pe.dir(dll, dir::EXCEPTION)?;
    Ok(ModImage {
        pe,
        image,
        relocs,
        link_rva,
        hook_rva,
        pdata,
    })
}

fn fix_unwind(
    img: &mut [u8],
    u: u32,
    delta: u32,
    seen: &mut BTreeSet<u32>,
    stripped: &mut usize,
) -> Result<()> {
    if !seen.insert(u) {
        return Ok(());
    }
    let o = u as usize;
    let head = *img
        .get(o)
        .ok_or_else(|| Error(format!("mod: unwind info {u:#x} out of range")))?;
    let (version, flags) = (head & 7, head >> 3);
    if !(1..=2).contains(&version) {
        return fail(format!("mod: unwind info {u:#x} has version {version}"));
    }
    let codes = *img
        .get(o + 2)
        .ok_or_else(|| Error("mod: truncated unwind info".into()))? as usize;
    if flags & 0x3 != 0 {
        img[o] = head & !(0x3 << 3);
        *stripped += 1;
    }
    if flags & 0x4 != 0 {
        let c = o + 4 + 2 * (codes + (codes & 1));
        let chained = u32_at(img, c + 8)?;
        for k in 0..3 {
            let v = u32_at(img, c + 4 * k)?;
            put_u32(img, c + 4 * k, v + delta);
        }
        fix_unwind(img, chained, delta, seen, stripped)?;
    }
    Ok(())
}

/// Computes the minimum section size needed for `mods` (before reserving VA space).
pub fn estimate_section_size(mods: &[ModInput<'_>]) -> Result<usize> {
    if mods.is_empty() {
        return fail("no mod to link");
    }
    let mut end = 0usize;
    for m in mods {
        let pe = Pe::parse(m.dll)?;
        end = end.next_multiple_of(0x1000) + pe.size_of_image as usize;
    }
    // Add room for trampoline + alignment slack.
    Ok((end + 0x10_000).next_multiple_of(0x1_0000))
}

/// Links `mods` against `exe` for placement at `section_rva` (section-aligned
/// past the game image, within +2 GiB of `image.base()`). Does NOT copy `exe`.
pub fn link_section(
    exe: &[u8],
    mods: &[ModInput<'_>],
    build: &Build,
    section_rva: u32,
) -> Result<LinkedSection> {
    if mods.is_empty() {
        return fail("no mod to link");
    }
    if mods.len() > MAX_MODS {
        return fail(format!("{} mods; at most {MAX_MODS} supported", mods.len()));
    }
    let pe = check_game(exe, build)?;
    if !build.input_dispatch.is_known() {
        return fail(format!(
            "input dispatch site not identified for {}",
            build.name
        ));
    }
    let imports = resolve_imports(&pe, exe)?;
    let mut loaded = Vec::with_capacity(mods.len());
    for input in mods {
        let named = |e: Error| {
            if mods.len() > 1 {
                Error(format!("{}: {}", input.name, e.0))
            } else {
                e
            }
        };
        let m = load_mod(input.dll).map_err(named)?;
        if input.config.len() >= CONFIG_SIZE {
            return Err(named(Error(format!(
                "config is {} bytes; max {} fit",
                input.config.len(),
                CONFIG_SIZE - 1
            ))));
        }
        if input.config.as_bytes().contains(&0) {
            return Err(named(Error("config contains a NUL byte".into())));
        }
        loaded.push(m);
    }

    let last_end = pe
        .sections
        .iter()
        .map(|s| s.virtual_address + align_up(s.virtual_size.max(s.raw_size), pe.section_alignment))
        .max()
        .unwrap_or(0);
    let after = align_up(pe.size_of_image.max(last_end), pe.section_alignment);
    if section_rva < after || section_rva % pe.section_alignment != 0 {
        return fail(format!(
            "section RVA {section_rva:#x} must be section-aligned past image end ({after:#x})"
        ));
    }

    let base = build.preferred_base;
    let mut new_relocs: Vec<u32> = Vec::new();
    let mut offsets = Vec::with_capacity(loaded.len());
    let mut end = 0usize;
    for m in &loaded {
        let off = end.next_multiple_of(pe.section_alignment as usize);
        offsets.push(off);
        end = off + m.image.len();
    }
    let entries: Vec<u32> = loaded
        .iter()
        .zip(&offsets)
        .map(|(m, &o)| section_rva + o as u32 + m.hook_rva)
        .collect();

    let hook = build.input_dispatch;
    let site = hook.site.rva;
    let site_off = pe.offset(site)?;
    let entry = entries[0];
    let tramp_off = end.next_multiple_of(16);
    let (resume, trampoline, hook_old, hook_new) = match hook.kind {
        HookKind::Branch => {
            let old = exe[site_off..site_off + 5].to_vec();
            let orig_rel = i32::from_le_bytes(old[1..5].try_into().unwrap());
            let resume = (site as i64 + 5 + orig_rel as i64) as u32;
            let rel = i32::try_from(entry as i64 - (site as i64 + 5))
                .map_err(|_| Error("hook entry out of rel32 range".into()))?;
            let mut new = old.clone();
            new[1..5].copy_from_slice(&rel.to_le_bytes());
            (resume, None, old, new)
        }
        HookKind::Prologue { len } => {
            let len = len as usize;
            let tramp_rva = section_rva + tramp_off as u32;
            let old = exe[site_off..site_off + len].to_vec();
            let mut t = old.clone();
            let back = (site as i64 + len as i64) - (tramp_rva as i64 + len as i64 + 5);
            t.push(0xE9);
            t.extend_from_slice(
                &i32::try_from(back)
                    .map_err(|_| Error("trampoline return out of rel32 range".into()))?
                    .to_le_bytes(),
            );
            let rel = i32::try_from(entry as i64 - (site as i64 + 5))
                .map_err(|_| Error("hook entry out of rel32 range".into()))?;
            let mut new = vec![0xCCu8; len];
            new[0] = 0xE9;
            new[1..5].copy_from_slice(&rel.to_le_bytes());
            (tramp_rva, Some(t), old, new)
        }
    };

    let mut unwind_added = 0usize;
    let mut stripped = 0usize;
    let count = loaded.len() as u32;
    for (k, m) in loaded.iter_mut().enumerate() {
        let m_rva = section_rva + offsets[k] as u32;
        let delta = (base + m_rva as u64).wrapping_sub(m.pe.image_base);
        for &(r, ty) in &m.relocs {
            match ty {
                pe::REL_ABSOLUTE => {}
                pe::REL_DIR64 => {
                    let v = u64_at(&m.image, r as usize)?;
                    put_u64(&mut m.image, r as usize, v.wrapping_add(delta));
                    new_relocs.push(m_rva + r);
                }
                t => {
                    return fail(format!(
                        "{}: unsupported relocation type {t} at {r:#x}",
                        mods[k].name
                    ));
                }
            }
        }

        let next = entries.get(k + 1).copied().unwrap_or(resume);
        let l = m.link_rva as usize;
        put_u32(&mut m.image, l + lo::LINKED, 1);
        for (field, value) in [(lo::GAME_BASE, base), (lo::HOOK_RESUME, base + next as u64)] {
            put_u64(&mut m.image, l + field, value);
            new_relocs.push(m_rva + (l + field) as u32);
        }
        put_u32(&mut m.image, l + lo::PAYLOAD_RVA, m_rva);
        put_u32(&mut m.image, l + lo::PAYLOAD_SIZE, m.pe.size_of_image);
        put_u32(&mut m.image, l + lo::GAME_TIMESTAMP, pe.timestamp);
        put_u32(&mut m.image, l + lo::MODS, k as u32 | (count << 16));
        for (i, (_, _, slot)) in imports.iter().enumerate() {
            let at = l + lo::IMPORTS + 8 * i;
            put_u64(&mut m.image, at, base + *slot as u64);
            new_relocs.push(m_rva + at as u32);
        }
        let config = &mods[k].config;
        let cfg = &mut m.image[l + lo::CONFIG..l + lo::CONFIG + CONFIG_SIZE];
        cfg.fill(0);
        cfg[..config.len()].copy_from_slice(config.as_bytes());

        let mut functions = Vec::new();
        for i in 0..(m.pdata.1 / 12) as usize {
            let e = m.pdata.0 as usize + 12 * i;
            let f = (
                u32_at(&m.image, e)?,
                u32_at(&m.image, e + 4)?,
                u32_at(&m.image, e + 8)?,
            );
            if f.0 != 0 || f.1 != 0 {
                functions.push(f);
            }
        }
        let mut seen = BTreeSet::new();
        for &(_, _, unwind) in &functions {
            fix_unwind(&mut m.image, unwind, m_rva, &mut seen, &mut stripped)?;
        }
        unwind_added += functions.len();
    }

    let mut sec = Vec::with_capacity(tramp_off + 0x1000);
    for (m, &o) in loaded.iter().zip(&offsets) {
        sec.resize(o, 0);
        sec.extend_from_slice(&m.image);
    }
    sec.resize(tramp_off, 0);
    if let Some(t) = &trampoline {
        sec.extend_from_slice(t);
    }
    sec.resize(sec.len().next_multiple_of(0x1000), 0);

    let linked_mods = loaded
        .iter()
        .zip(&offsets)
        .zip(mods)
        .zip(&entries)
        .map(|(((m, &o), input), &e)| LinkedMod {
            name: input.name.clone(),
            rva: section_rva + o as u32,
            size: m.pe.size_of_image,
            hook_entry: e,
        })
        .collect();

    Ok(LinkedSection {
        image_base: base,
        size_of_image: pe.size_of_image,
        section_rva,
        section: sec,
        new_relocs,
        hook_site: site,
        hook_old,
        hook_new,
        hook_entry: entry,
        hook_resume: resume,
        mods: linked_mods,
        imports_resolved: imports.len(),
        unwind_entries_added: unwind_added,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_build_tables_are_consistent() {
        let b = &layout::game::SUPPORTED;
        assert_eq!(b.timestamp, 0x6AF7_83D4);
        assert!(b.input_dispatch.is_known());
        assert!(b.input_dispatch.shape_ok());
        assert_eq!(b.input_dispatch.site.rva, 0x01BA_E8B0);
        assert_eq!(layout::ABI_VERSION, 2);
        assert_eq!(layout::LINK_MAGIC, u64::from_le_bytes(*b"VIPRLNK1"));
        assert_eq!(layout::LINK_EXPORT, "VIPER_LINK");
        assert_eq!(layout::HOOK_EXPORT, "viper_input_hook");
        assert_eq!(layout::SECTION_NAME, *b".viper\0\0");
    }

    #[test]
    fn rebase_section_updates_relocated_pointers_in_place() {
        let mut linked = LinkedSection {
            image_base: 0x1_4000_0000,
            size_of_image: 0x0B06_D000,
            section_rva: 0x0B07_0000,
            section: vec![0u8; 0x1000],
            new_relocs: vec![0x0B07_0010, 0x0B07_0028],
            hook_site: 0x01BA_E8B0,
            hook_old: vec![0; 5],
            hook_new: vec![0; 5],
            hook_entry: 0x0B07_0100,
            hook_resume: 0x0B07_0800,
            mods: Vec::new(),
            imports_resolved: 23,
            unwind_entries_added: 0,
        };
        put_u64(&mut linked.section, 0x10, 0x1_4000_1234);
        put_u64(&mut linked.section, 0x28, 0x1_4B07_0500);

        linked.rebase_to(0x7FF6_1000_0000).unwrap();
        assert_eq!(linked.image_base, 0x7FF6_1000_0000);
        assert_eq!(u64_at(&linked.section, 0x10).unwrap(), 0x7FF6_1000_1234);
        assert_eq!(u64_at(&linked.section, 0x28).unwrap(), 0x7FF6_1B07_0500);
    }
}
