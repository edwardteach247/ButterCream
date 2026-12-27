//! x86-64 function safety analyzer, direct call-graph extractor, and bit-exact
//! `disp32`/`rel32` function relocator using `iced-x86`.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, bail};
use iced_x86::{Code, Decoder, DecoderOptions, FlowControl};

use crate::pdata::RuntimeFunction;
use crate::pinned::Dir64Slot;

/// Minimum and maximum sizes for functions eligible for `.text.hot` packing.
pub const MIN_FUNC_BYTES: u32 = 16;
pub const MAX_FUNC_BYTES: u32 = 32 * 1024;

/// Static analysis summary of one candidate `.pdata` function.
#[derive(Debug, Clone)]
pub struct AnalyzedFunction {
    pub func_idx: usize,
    pub begin_rva: u32,
    pub end_rva: u32,
    pub unwind_rva: u32,
    /// Direct `call rel32` / `jmp rel32` external target RVAs discovered inside this function.
    pub external_targets: Vec<u32>,
    /// `true` iff every instruction decoded cleanly and passes all relocation safety invariants.
    pub movable: bool,
}

/// Analyzes one `.pdata` function `[begin_rva..end_rva)` in `.text`.
///
/// Safety invariants required for `movable == true`:
/// 1. `simple_unwind` (no `EHANDLER`, `UHANDLER`, or `CHAININFO`, and not a chain parent).
/// 2. Size in `[MIN_FUNC_BYTES, MAX_FUNC_BYTES]`.
/// 3. Full sequential x86-64 decode ends cleanly at `end_rva` with zero `Code::INVALID`.
/// 4. No indirect branch (`FlowControl::IndirectBranch` — avoids switch jump tables).
/// 5. No `Xbegin/Xabort/Xend`.
/// 6. Every `RIP`-relative memory operand targets OUTSIDE `[begin_rva, end_rva)` and has
///    a 4-byte (`disp32`) constant offset.
/// 7. Every internal branch targets an exact instruction boundary inside `[begin_rva, end_rva)`.
/// 8. Every external near branch/call has a 4-byte (`rel32`) immediate offset (no escaping `rel8`/`rel16`).
pub fn analyze_function(
    func_idx: usize,
    func: RuntimeFunction,
    code: &[u8],
    image_base: u64,
    text_rva: u32,
    text_end: u32,
    mid_function_targets: &mut HashSet<u32>,
) -> AnalyzedFunction {
    let size = func.size();
    let mut result = AnalyzedFunction {
        func_idx,
        begin_rva: func.begin_rva,
        end_rva: func.end_rva,
        unwind_rva: func.unwind_rva,
        external_targets: Vec::new(),
        movable: false,
    };
    if !func.simple_unwind || size < MIN_FUNC_BYTES || size > MAX_FUNC_BYTES {
        return result;
    }
    let Some(rel_off) = func.begin_rva.checked_sub(text_rva).map(|o| o as usize) else {
        return result;
    };
    let Some(bytes) = code.get(rel_off..rel_off + size as usize) else {
        return result;
    };

    let start_va = image_base + u64::from(func.begin_rva);
    let end_va = image_base + u64::from(func.end_rva);
    let mut decoder = Decoder::with_ip(64, bytes, start_va, DecoderOptions::NONE);
    let mut insn_starts: Vec<u32> = Vec::with_capacity((size as usize / 4).max(8));
    let mut internal_targets: Vec<u32> = Vec::new();
    let mut ok = true;

    while decoder.can_decode() {
        let ins = decoder.decode();
        if ins.code() == Code::INVALID {
            ok = false;
            break;
        }
        let rva = (ins.ip() - image_base) as u32;
        insn_starts.push(rva);

        match ins.flow_control() {
            FlowControl::IndirectBranch | FlowControl::XbeginXabortXend => {
                ok = false;
                break;
            }
            FlowControl::UnconditionalBranch
            | FlowControl::ConditionalBranch
            | FlowControl::Call => {
                let target_va = ins.near_branch_target();
                if target_va != 0 {
                    if target_va >= start_va && target_va < end_va {
                        internal_targets.push((target_va - image_base) as u32);
                    } else {
                        let co = decoder.get_constant_offsets(&ins);
                        if !co.has_immediate() || co.immediate_size() != 4 {
                            // Short rel8/rel16 branch escaping function boundaries: skip safely.
                            ok = false;
                            break;
                        }
                        if let Some(trva) =
                            target_va.checked_sub(image_base).and_then(|v| u32::try_from(v).ok())
                            && trva >= text_rva
                            && trva < text_end
                        {
                            result.external_targets.push(trva);
                            if ins.flow_control() != FlowControl::Call {
                                // Track non-call cross-function jump targets so any function
                                // jumped into mid-body is flagged non-movable.
                                mid_function_targets.insert(trva);
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        if ins.is_ip_rel_memory_operand() {
            let target_va = ins.ip_rel_memory_address();
            if target_va >= start_va && target_va < end_va {
                // Embedded jump table / literal pool inside the function body: skip safely.
                ok = false;
                break;
            }
            let co = decoder.get_constant_offsets(&ins);
            if !co.has_displacement() || co.displacement_size() != 4 {
                ok = false;
                break;
            }
            if let Some(trva) = target_va
                .checked_sub(image_base)
                .and_then(|v| u32::try_from(v).ok())
                && trva >= text_rva
                && trva < text_end
            {
                // If this references a mid-function RVA in another function, `lib.rs` will pin it.
                mid_function_targets.insert(trva);
            }
        }
    }

    if !ok || decoder.ip() != end_va {
        return result;
    }

    // Verify all internal branch targets land on decoded instruction boundaries.
    for target in internal_targets {
        if insn_starts.binary_search(&target).is_err() {
            return result;
        }
    }

    result.movable = true;
    result
}

/// Copies and relocates one verified function from `old_rva` to `new_rva`,
/// patching every `RIP`-relative `disp32` and every external `rel32` call/branch.
/// Hot-to-hot calls/branches whose target is present in `moved_targets` (`old_rva -> new_rva`)
/// are retargeted **directly** into `.text.hot` (bypassing the 5-byte stub!).
pub fn relocate_function(
    orig_bytes: &[u8],
    old_rva: u32,
    new_rva: u32,
    image_base: u64,
    moved_targets: &HashMap<u32, u32>,
) -> Result<Vec<u8>> {
    let mut out = orig_bytes.to_vec();
    let old_start_va = image_base + u64::from(old_rva);
    let old_end_va = old_start_va + orig_bytes.len() as u64;
    let mut decoder = Decoder::with_ip(64, orig_bytes, old_start_va, DecoderOptions::NONE);

    while decoder.can_decode() {
        let ins = decoder.decode();
        if ins.code() == Code::INVALID {
            bail!("unexpected invalid instruction at rva {old_rva:#x}");
        }
        let ins_rel = (ins.ip() - old_start_va) as usize;
        let next_rel = (ins.next_ip() - old_start_va) as usize;
        let new_next_va = image_base + u64::from(new_rva) + next_rel as u64;

        if ins.is_ip_rel_memory_operand() {
            let co = decoder.get_constant_offsets(&ins);
            if !co.has_displacement() || co.displacement_size() != 4 {
                bail!("missing disp32 at rva {:#x}", old_rva + ins_rel as u32);
            }
            let target_va = ins.ip_rel_memory_address();
            let disp_i128 = i128::from(target_va) - i128::from(new_next_va);
            let disp = i32::try_from(disp_i128).map_err(|_| {
                anyhow::anyhow!(
                    "RIP-relative disp32 overflow moving {old_rva:#x} -> {new_rva:#x}"
                )
            })?;
            let off = ins_rel + co.displacement_offset();
            out[off..off + 4].copy_from_slice(&disp.to_le_bytes());
        }

        match ins.flow_control() {
            FlowControl::UnconditionalBranch
            | FlowControl::ConditionalBranch
            | FlowControl::Call => {
                let target_va = ins.near_branch_target();
                if target_va != 0 && (target_va < old_start_va || target_va >= old_end_va) {
                    let co = decoder.get_constant_offsets(&ins);
                    if !co.has_immediate() || co.immediate_size() != 4 {
                        bail!("non-rel32 external branch at rva {:#x}", old_rva + ins_rel as u32);
                    }
                    let final_target_va = target_va
                        .checked_sub(image_base)
                        .and_then(|v| u32::try_from(v).ok())
                        .and_then(|old_target_rva| moved_targets.get(&old_target_rva).copied())
                        .map_or(target_va, |new_target_rva| {
                            image_base.wrapping_add(u64::from(new_target_rva))
                        });
                    let rel_i128 = i128::from(final_target_va) - i128::from(new_next_va);
                    let rel = i32::try_from(rel_i128).map_err(|_| {
                        anyhow::anyhow!(
                            "branch rel32 overflow moving {old_rva:#x} -> {new_rva:#x}"
                        )
                    })?;
                    let off = ins_rel + co.immediate_offset();
                    out[off..off + 4].copy_from_slice(&rel.to_le_bytes());
                }
            }
            _ => {}
        }
    }

    Ok(out)
}

/// Emits a 5-byte `E9 rel32` trampoline stub at `old_rva` jumping to `new_rva`,
/// filling the remaining `[5 .. func_size)` dead body bytes with `0xCC` (`int3`)
/// so scanners (`move_data`, `tls::redirect`, `rage_opt`) never double-match
/// moved code bytes.
pub fn write_stub_and_poison_tail(
    orig_slot: &mut [u8],
    old_rva: u32,
    new_rva: u32,
) -> Result<()> {
    if orig_slot.len() < 5 {
        bail!("function at {old_rva:#x} too small for 5-byte jmp stub");
    }
    let rel = i32::try_from(i64::from(new_rva) - (i64::from(old_rva) + 5))
        .map_err(|_| anyhow::anyhow!("stub rel32 overflow at {old_rva:#x} -> {new_rva:#x}"))?;
    orig_slot[0] = 0xE9;
    orig_slot[1..5].copy_from_slice(&rel.to_le_bytes());
    orig_slot[5..].fill(0xCC);
    Ok(())
}

/// Retargets direct `call rel32` / `jmp rel32` / `jcc rel32` sites inside an
/// unmoved, non-pinned `.text` function so calls to moved functions jump
/// **directly** into `.texthot`, bypassing the 5-byte `E9` trampoline stubs
/// (eliminating double L1i/L2i/iTLB misses across `.text` + `.texthot`!).
///
/// Only patches functions that decode cleanly from `begin_rva` to `end_rva`
/// with zero invalid instructions, guaranteeing literal pools / jump-table
/// data are never misdecoded as code.
pub fn retarget_unmoved_function(
    func_bytes: &mut [u8],
    begin_rva: u32,
    image_base: u64,
    moved_targets: &HashMap<u32, u32>,
) -> usize {
    if func_bytes.len() < 5 || moved_targets.is_empty() {
        return 0;
    }
    let start_va = image_base + u64::from(begin_rva);
    let end_va = start_va + func_bytes.len() as u64;
    let mut patches: Vec<(usize, i32)> = Vec::new();

    {
        let mut decoder = Decoder::with_ip(64, func_bytes, start_va, DecoderOptions::NONE);
        while decoder.can_decode() {
            let ins = decoder.decode();
            if ins.code() == Code::INVALID {
                return 0;
            }
            match ins.flow_control() {
                FlowControl::Call
                | FlowControl::UnconditionalBranch
                | FlowControl::ConditionalBranch => {
                    let target_va = ins.near_branch_target();
                    if target_va != 0 && (target_va < start_va || target_va >= end_va) {
                        let Some(old_target_rva) = target_va
                            .checked_sub(image_base)
                            .and_then(|v| u32::try_from(v).ok())
                        else {
                            continue;
                        };
                        let Some(&new_target_rva) = moved_targets.get(&old_target_rva) else {
                            continue;
                        };
                        let co = decoder.get_constant_offsets(&ins);
                        if !co.has_immediate() || co.immediate_size() != 4 {
                            continue;
                        }
                        let ins_rel = (ins.ip() - start_va) as usize;
                        let next_rva = begin_rva + (ins.next_ip() - start_va) as u32;
                        let Ok(rel) = i32::try_from(i64::from(new_target_rva) - i64::from(next_rva))
                        else {
                            continue;
                        };
                        patches.push((ins_rel + co.immediate_offset(), rel));
                    }
                }
                _ => {}
            }
        }
        if decoder.ip() != end_va {
            return 0;
        }
    }

    for (off, rel) in &patches {
        func_bytes[*off..*off + 4].copy_from_slice(&rel.to_le_bytes());
    }
    patches.len()
}

/// Scans one `.pdata` function to discover:
/// - `mid_function_targets`: external non-call branch targets and `RIP`-relative
///   `.text` references (callers filter `trva != func.begin_rva` to pin any
///   function referenced mid-body).
/// - `jump_table_hints`: `.rdata` `RIP`-relative addresses referenced by functions
///   that execute an indirect branch (`FlowControl::IndirectBranch`, i.e. switch
///   jump tables), so [`crate::pinned::collect_jump_table_slots`] keeps those
///   contiguous `DIR64` runs untouched.
#[allow(clippy::too_many_arguments)]
pub fn collect_jump_table_hints(
    func_bytes: &[u8],
    begin_rva: u32,
    image_base: u64,
    text_rva: u32,
    text_end: u32,
    rdata_range: Option<(u32, u32)>,
    mid_function_targets: &mut HashSet<u32>,
    jump_table_hints: &mut HashSet<u32>,
) {
    if func_bytes.is_empty() {
        return;
    }
    let start_va = image_base + u64::from(begin_rva);
    let end_va = start_va + func_bytes.len() as u64;
    let mut decoder = Decoder::with_ip(64, func_bytes, start_va, DecoderOptions::NONE);
    let mut has_indirect_branch = false;
    let mut local_rdata_refs: Vec<u32> = Vec::new();

    while decoder.can_decode() {
        let ins = decoder.decode();
        if ins.code() == Code::INVALID {
            break;
        }
        match ins.flow_control() {
            FlowControl::IndirectBranch => {
                has_indirect_branch = true;
            }
            FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => {
                let target_va = ins.near_branch_target();
                if target_va != 0
                    && (target_va < start_va || target_va >= end_va)
                    && let Some(trva) = target_va
                        .checked_sub(image_base)
                        .and_then(|v| u32::try_from(v).ok())
                    && trva >= text_rva
                    && trva < text_end
                {
                    mid_function_targets.insert(trva);
                }
            }
            _ => {}
        }
        if ins.is_ip_rel_memory_operand()
            && let Some(trva) = ins
                .ip_rel_memory_address()
                .checked_sub(image_base)
                .and_then(|v| u32::try_from(v).ok())
        {
            if trva >= text_rva
                && trva < text_end
                && (trva < begin_rva || trva >= begin_rva.saturating_add(func_bytes.len() as u32))
            {
                mid_function_targets.insert(trva);
            }
            if let Some((rs, re)) = rdata_range
                && trva >= rs
                && trva < re
            {
                local_rdata_refs.push(trva);
            }
        }
    }

    if has_indirect_branch {
        jump_table_hints.extend(local_rdata_refs);
    }
}

/// Retargets `.rdata` `IMAGE_REL_BASED_DIR64` vtable and function-pointer slots
/// pointing to relocated hot functions so indirect/virtual calls enter `.texthot`
/// directly without bouncing through 5-byte `E9` stubs. The existing `.reloc`
/// entry remains intact so Windows ASLR rebases the new VA automatically.
///
/// Strictly skips:
/// - non-`.rdata` slots (`.data`, `.tls`, etc.),
/// - slots classified as switch jump-table entries (`jump_table_slots`),
/// - slots targeting pinned functions (`pinned_target_rvas`), and
/// - `.rdata` slots referenced literally in ButterCream's source (`pinned_slot_rvas`).
///
/// Returns `(retargeted_count, skipped_jump_table_count)`.
pub fn retarget_rdata_dir64(
    pe: &mut [u8],
    info: &larp_pe::ImageInfo,
    slots: &[Dir64Slot],
    jump_table_slots: &HashSet<u32>,
    pinned_target_rvas: &HashSet<u32>,
    pinned_slot_rvas: &HashSet<u32>,
    moved_map: &HashMap<u32, u32>,
) -> (usize, usize) {
    let mut retargeted = 0usize;
    let mut skipped_jt = 0usize;
    for slot in slots {
        if !slot.in_rdata {
            continue;
        }
        if jump_table_slots.contains(&slot.slot_rva) {
            if moved_map.contains_key(&slot.target_rva) {
                skipped_jt += 1;
            }
            continue;
        }
        if pinned_target_rvas.contains(&slot.target_rva)
            || pinned_slot_rvas.contains(&slot.slot_rva)
        {
            continue;
        }
        let Some(&new_rva) = moved_map.get(&slot.target_rva) else {
            continue;
        };
        let Some(fo) = info.rva_to_file_offset(slot.slot_rva).map(|o| o as usize) else {
            continue;
        };
        if fo + 8 > pe.len() {
            continue;
        }
        let Some(old_va) = info.image_base.checked_add(u64::from(slot.target_rva)) else {
            continue;
        };
        let Some(new_va) = info.image_base.checked_add(u64::from(new_rva)) else {
            continue;
        };
        if pe[fo..fo + 8] != old_va.to_le_bytes() {
            continue;
        }
        pe[fo..fo + 8].copy_from_slice(&new_va.to_le_bytes());
        retargeted += 1;
    }
    (retargeted, skipped_jt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_titledb::rvadb::{RETAIL_1_0_2_1_IMAGE_BASE_U64, resolve_rva_u64};

    #[test]
    fn relocates_rip_relative_and_external_call_accurately() {
        // Function at RVA 0x1000 (image_base = RETAIL_1_0_2_1_IMAGE_BASE_U64):
        //   +0x00: 48 8b 05 fa 0f 00 00  mov rax, [rip + 0xffa] -> RVA 0x2001
        //   +0x07: e8 f4 0f 00 00        call +0xff4 -> RVA 0x2000 (moved to 0xB20_0100)
        //   +0x0c: 74 02                 je +2 -> +0x10 (internal rel8)
        //   +0x0e: 31 c0                 xor eax, eax
        //   +0x10: c3                    ret
        let orig: [u8; 17] = [
            0x48, 0x8B, 0x05, 0xFA, 0x0F, 0x00, 0x00,
            0xE8, 0xF4, 0x0F, 0x00, 0x00,
            0x74, 0x02,
            0x31, 0xC0,
            0xC3,
        ];
        let image_base = RETAIL_1_0_2_1_IMAGE_BASE_U64;
        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1011,
            unwind_rva: 0x5000,
            simple_unwind: true,
        };
        let mut mid = HashSet::new();
        let a = analyze_function(0, rf, &orig, image_base, 0x1000, 0x3000, &mut mid);
        assert!(a.movable);
        assert_eq!(a.external_targets, vec![0x2000]);

        let mut moved = HashMap::new();
        moved.insert(0x1000, 0x0B20_0000);
        moved.insert(0x2000, 0x0B20_0100);
        let reloc = relocate_function(&orig, 0x1000, 0x0B20_0000, image_base, &moved).unwrap();

        // Decode relocated bytes at RVA 0x0B20_0000 and verify exact target VAs!
        let mut dec = Decoder::with_ip(
            64,
            &reloc,
            resolve_rva_u64(image_base, 0x0B20_0000),
            DecoderOptions::NONE,
        );
        let i0 = dec.decode();
        assert_eq!(i0.ip_rel_memory_address(), resolve_rva_u64(image_base, 0x2001));
        let i1 = dec.decode();
        assert_eq!(i1.near_branch_target(), resolve_rva_u64(image_base, 0x0B20_0100));
        let i2 = dec.decode();
        assert_eq!(i2.near_branch_target(), resolve_rva_u64(image_base, 0x0B20_0010));

        // Verify unmoved caller retargeting patches direct call in-place straight to `.texthot`.
        let mut unmoved = orig;
        let patched = retarget_unmoved_function(&mut unmoved, 0x1000, image_base, &moved);
        assert_eq!(patched, 1);
        let mut udec = Decoder::with_ip(
            64,
            &unmoved,
            resolve_rva_u64(image_base, 0x1000),
            DecoderOptions::NONE,
        );
        let _ = udec.decode();
        let u1 = udec.decode();
        assert_eq!(u1.near_branch_target(), resolve_rva_u64(image_base, 0x0B20_0100));
    }

    #[test]
    fn indirect_branch_and_non_simple_unwind_stay_unmovable() {
        let image_base = RETAIL_1_0_2_1_IMAGE_BASE_U64;
        // `lea rax, [rip + 0x1ff9]` (-> 0x3000 in .rdata); `jmp rax`; padded with `nop`s to 16 B.
        let mut switch_fn = [0x90u8; 16];
        switch_fn[0..7].copy_from_slice(&[0x48, 0x8D, 0x05, 0xF9, 0x1F, 0x00, 0x00]);
        switch_fn[7..9].copy_from_slice(&[0xFF, 0xE0]); // jmp rax
        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1010,
            unwind_rva: 0x5000,
            simple_unwind: true,
        };
        let mut mid = HashSet::new();
        let a = analyze_function(0, rf, &switch_fn, image_base, 0x1000, 0x2000, &mut mid);
        assert!(!a.movable, "indirect branch (switch jump table) must stay unmovable");

        let mut hints = HashSet::new();
        collect_jump_table_hints(
            &switch_fn,
            0x1000,
            image_base,
            0x1000,
            0x2000,
            Some((0x3000, 0x4000)),
            &mut mid,
            &mut hints,
        );
        assert!(hints.contains(&0x3000));

        // Clean `nop; ...; ret` function with `simple_unwind = false` (SEH handler) must stay unmovable.
        let mut seh_fn = [0x90u8; 16];
        seh_fn[15] = 0xC3;
        let rf_seh = RuntimeFunction {
            simple_unwind: false,
            ..rf
        };
        let a_seh = analyze_function(0, rf_seh, &seh_fn, image_base, 0x1000, 0x2000, &mut mid);
        assert!(!a_seh.movable, "SEH/CHAININFO function must stay unmovable");
    }
}
