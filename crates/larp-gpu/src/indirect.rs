//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! Each clamp of a recording writes a place of the list's scratch buffer
//! of its own (`HostList::indirect_slot`), which stays in the common state
//! as the host copies do: what orders the record's write before the
//! clamp's read is the title's barrier to execute-indirect, widened to the
//! clamp's compute read (`crate::barriers` `Read::widen`), and the clamp's
//! write before the fetch one global barrier after it
//! (`crate::barriers::Wait::ClampAfter`). The budget's words are touched
//! by atomics only (in the source below), between clamps unordered. The
//! executions that read the scratch record no barrier of their own.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! A draw record of 2^23 or more vertices or indices an instance, and a
//! mesh record over 65,535 groups, is a slot the title has not filled (it
//! leaves all ones there): such a record runs empty and charges nothing.
//!
//! shortcut: the bounds (below 2^23 vertices an instance, 2^26 vertex
//! instances, 65,535 groups per dimension and 2^20 per dispatch,
//! one-dimensional mesh dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_SHADER_MACRO, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{PCSTR, s};

use crate::host::{HostList, host};

#[inline(always)]
fn pod_skip_worker_com(list_id: u64) -> bool {
    crate::host::cmd_sink::pod_only_active(list_id)
}

#[inline(always)]
fn pod_queue_id(list: &HostList) -> u32 {
    if list.alloc_kind() == crate::allocators::COMPUTE {
        crate::queues::COMPUTE as u32
    } else {
        crate::queues::GRAPHICS as u32
    }
}

#[inline]
fn pod_push_borrowed_buffer_barrier(
    out: &mut Vec<(ID3D12Resource, u32, u32, u32, u32, u64, u64)>,
    raw: usize,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> bool {
    use windows::core::Interface;
    if crate::heapfeed::is_l0_buffer_raw(raw) {
        return true;
    }
    let ptr = raw as *mut std::ffi::c_void;
    // SAFETY: caller guarantees `raw` is a live `ID3D12Resource` held by the list.
    let Some(res) = (unsafe { ID3D12Resource::from_raw_borrowed(&ptr) }) else {
        return false;
    };
    out.push((
        res.clone(),
        sync_before.0 as u32,
        sync_after.0 as u32,
        access_before.0 as u32,
        access_after.0 as u32,
        0,
        u64::MAX,
    ));
    true
}

#[inline]
fn pod_record_dispatch_op(list_id: u64, queue_id: u32, groups_x: u32, groups_y: u32, groups_z: u32) {
    crate::host::frame_compiler::pod_record_dispatch(
        list_id,
        queue_id,
        crate::host::frame_arena::DispatchOp {
            pso_id: 0,
            groups_x,
            groups_y,
            groups_z,
            pass_id: 0,
            flags: 0,
        },
    );
}

// Written for both compilers `D3DCompile` may be: Microsoft's and, under
// Wine, vkd3d-shader's, which lacks `ByteAddressBuffer`/`RWByteAddressBuffer`
// methods, `[allow_uav_condition]`, and embedded `[RootSignature(...)]`.
// Root SRVs/UAVs take structured word buffers identically.
const SOURCE: &str = r#"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 2: one dispatch,
    // written as SPLIT records of at most 65,535 groups in x each. Bit 3:
    // the check below. Bit 4: zero-GS TOPO(19) DRAW expansion (3 -> 6
    // vertices/rect). Bit 5: zero-GS TOPO(19) DRAW_INDEXED -> packed
    // 16-byte DRAW expansion. Bit 6: console DispatchMeshX records written
    // as (x, 1, 1) (`67-moist-larp` `8f421d76`). Bit 7: normalize 1D indirect
    // DispatchMesh (x > 0, 0, 0) -> (x, 1, 1) (`WL-A7`, `66-native-runtime-amd`
    // `e84e67cc`). Bit 8: Tier-A Corner Mesh 3-dword `[gx, gy, gz]` -> 4-dword
    // `D3D12_DRAW_ARGUMENTS` `[verts_per_group, gx, 0, 0]` (`NM-2c`; uses bit 8
    // because bits 6 and 7 are already assigned). Bit 10: budget-free Tier-A
    // Corner Mesh fast rewrite (paired with bit 8, skips `budget` atomics and
    // group sync while keeping `count_buf`, `MAX_MESH_1D`, 1D normalization, and
    // a per-record `verts_per_group * gx <= BUDGET` TDR guard).
    uint has_count;
    // (In the check: the program's tag.)
    uint count_offset;
    // Tier-A Corner Mesh (`has_count & 256u`): vertices per mesh group (`max_primitives * 3`).
    uint verts_per_group;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWStructuredBuffer<uint> budget : register(u1);
static const uint BUDGET = 1u << 29;
static const uint SPLIT = 8;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record, and in memory the CPU maps (where the
// budget was) every atomic crosses the bus on a card of its own.
#ifndef FITS
#define FITS 1
#endif
#ifndef DIAG_STATS
#define DIAG_STATS 0
#endif
#ifndef SINGLE_RECORD
#define SINGLE_RECORD 0
#endif
#if SINGLE_RECORD
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint gi = 0u;
#else
groupshared uint costs[64];
groupshared uint fits[64];
#if FITS
groupshared uint group_all_fit;
#endif
#if DIAG_STATS
groupshared uint largest_asked;
groupshared uint all_asked;
#endif
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
#endif
    uint eff_count = records;
    // Bit 3: the check of one dispatch record executed as made (one group,
    // diagnostics): budget word 7 counts a record that asks more than
    // 65,535 groups in a dimension, word 8 takes the largest x, word 9 the
    // tag of a program whose record did. No record is active then: nothing
    // else is charged or written.
    if ((has_count & 8u) != 0) {
        if (id.x == 0) {
            uint at = args_offset / 4u;
            uint3 given = uint3(src_args[at], src_args[at + 1u], src_args[at + 2u]);
            uint was;
            if (max(given.x, max(given.y, given.z)) > 65535u) {
                InterlockedAdd(budget[7], 1u, was);
                InterlockedMax(budget[9], count_offset, was);
            }
            InterlockedMax(budget[8], given.x, was);
        }
        eff_count = 0;
    }
    // Bits 4 and 5 (uniform across the dispatch): zero-GS TOPO(19)
    // rectangle-list indirect argument expansion (3 vertices/rect -> 6
    // triangle-list vertices/rect). No budget atomics or group sync.
    if ((has_count & 48u) != 0) {
        if ((has_count & 1u) != 0) {
            eff_count = min(eff_count, count_buf[count_offset / 4u]);
        }
        if (id.x < eff_count) {
            uint stride_words = stride / 4u;
            uint src_at = (args_offset / 4u) + id.x * stride_words;
            uint vcount = (src_args[src_at] / 3u) * 6u;
            uint icount = src_args[src_at + 1u];
            uint svert = (src_args[src_at + 2u] / 3u) * 6u;
            if ((has_count & 32u) != 0) {
                uint dst_at = id.x * 4u;
                dst_args[dst_at] = vcount;
                dst_args[dst_at + 1u] = icount;
                dst_args[dst_at + 2u] = svert;
                dst_args[dst_at + 3u] = src_args[src_at + 4u];
            } else {
                uint dst_at = id.x * stride_words;
                dst_args[dst_at] = vcount;
                dst_args[dst_at + 1u] = icount;
                dst_args[dst_at + 2u] = svert;
                dst_args[dst_at + 3u] = src_args[src_at + 3u];
                for (uint off = 4u; off < stride_words; off += 1u) {
                    dst_args[dst_at + off] = src_args[src_at + off];
                }
            }
        }
        return;
    }
    // Bit 8 + Bit 10 (uniform across the dispatch): Tier-A Corner Mesh fast
    // rewrite without cross-dispatch budget atomics or group sync. Still
    // validates `count_buf`, `MAX_MESH_1D`, 1D normalization (`64u`/`128u`), and
    // per-record `verts_per_group * gx <= BUDGET` so garbage records cannot TDR.
    if ((has_count & 1280u) == 1280u) {
        if ((has_count & 1u) != 0) {
            eff_count = min(eff_count, count_buf[count_offset / 4u]);
        }
        if (id.x < eff_count) {
            uint stride_words = stride / 4u;
            uint src_at = (args_offset / 4u) + id.x * stride_words;
            uint3 g = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
            if (g.x > MAX_MESH_1D || verts_per_group == 0u || g.x > (BUDGET / max(verts_per_group, 1u))) {
                g = uint3(0u, 0u, 0u);
            } else if ((has_count & 64u) != 0 && g.x != 0u) {
                g = uint3(g.x, 1u, 1u);
            } else if ((has_count & 128u) != 0 && g.x != 0u && g.y == 0u && g.z == 0u) {
                g = uint3(g.x, 1u, 1u);
            } else if (g.y == 0u || g.z == 0u) {
                g = uint3(0u, 0u, 0u);
            }
            uint draw_at = id.x * 4u;
            uint gx = g.x;
            uint vpg = (gx == 0u) ? 0u : verts_per_group;
            dst_args[draw_at] = vpg;
            dst_args[draw_at + 1u] = gx;
            dst_args[draw_at + 2u] = 0u;
            dst_args[draw_at + 3u] = 0u;
        }
        return;
    }
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf[count_offset / 4u]);
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint stride_words = stride / 4u;
    uint src_at = (args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;
    uint rkind = kind;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
#if !SINGLE_RECORD
    if (gi == 0) {
#if FITS
        group_all_fit = 0;
#endif
#if DIAG_STATS
        largest_asked = 0;
        all_asked = 0;
#endif
    }
#endif
    if (active && rkind <= 1) {
        // Draws: vertex or index count, then instances. Total draw work stays
        // bounded by 2^26 (obsolete 2^23 single-instance vertex cap removed).
        uint2 want = uint2(src_args[src_at], src_args[src_at + 1u]);
        uint count = want.x;
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && rkind == 2) {
        uint3 given = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        uint3 g = uint3(0, 0, 0);
        // Reject out-of-range y/z cleanly with zero cost; obsolete 2^20 total-group
        // cap removed in favour of overflow-safe BUDGET check (`e00adc3`).
        if (given.y <= 65535u && given.z <= 65535u) {
            g = uint3(min(given.x, 65535u), given.y, given.z);
            // In parts: one dimension, and not the garbage of an argument
            // nothing wrote.
            if (split && g.y <= 1u && g.z <= 1u && given.x <= SPLIT * 65535u) {
                g.x = given.x;
            }
        }
        uint max_groups = BUDGET / 64u;
        if (g.x == 0 || g.y == 0 || g.z == 0) {
            cost = 0u;
        } else if (g.x > max_groups / g.y || (g.x * g.y) > max_groups / g.z) {
            // Exceeds what fits the list's budget (avoids 32-bit overflow in x*y*z*64).
            cost = BUDGET + 1u;
        } else {
            cost = g.x * g.y * g.z * 64u;
        }
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        // A record over the most a dispatch runs is a slot the title has
        // not filled (all ones): empty, and not counted as asked either.
        // Honor Agility SDK `D3D12_OPTIONS22.Max1DDispatchMeshSize` (`V3-1.1.5`).
        if (g.x > MAX_MESH_1D) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        if ((has_count & 64u) != 0 && g.x != 0u) {
            // Console DispatchMeshX: only x counts, ignore y/z (67-moist-larp 8f421d76).
            g = uint3(g.x, 1u, 1u);
        } else if ((has_count & 128u) != 0 && g.x != 0u && g.y == 0u && g.z == 0u) {
            // 1D indirect DispatchMesh (x > 0, 0, 0) -> (x, 1, 1) (WL-A7, 66-native-runtime-amd e84e67cc).
            g = uint3(g.x, 1u, 1u);
        } else {
            g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
            if (g.y == 0u || g.z == 0u) {
                g = uint3(0, 0, 0);
            }
        }
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
#if SINGLE_RECORD
    // A count buffer can suppress even the only record (`02-larpcity #514`).
    if (!active) {
        if ((has_count & 512u) != 0) {
            // Zero both dispatch (+0) and draw (+16) args for Tier-B indirect mesh.
            for (uint z = 0u; z < 8u; z += 1u) {
                dst_args[z] = 0u;
            }
        }
        return;
    }
    bool over = false;
    if (cost != 0u) {
        uint before;
        InterlockedOr(budget[0], 0u, before);
        if (before < BUDGET && cost <= 0x00100000u) {
            InterlockedAdd(budget[0], cost, before);
            over = before >= BUDGET || cost > BUDGET - before;
        } else {
            while (before < BUDGET) {
                uint next = (BUDGET - before <= cost) ? BUDGET : (before + cost);
                uint prev;
                InterlockedCompareExchange(budget[0], before, next, prev);
                if (prev == before) {
                    break;
                }
                before = prev;
            }
            over = before >= BUDGET || cost > BUDGET - before;
        }
    }
#if DIAG_STATS
    if (rkind > 2) {
        uint was;
        InterlockedMax(budget[1], asked, was);
        InterlockedAdd(budget[2], min(asked, 1u << 24), was);
    }
#endif
#else
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
#if DIAG_STATS
    if (active && rkind > 2) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
#endif
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
#if FITS
        // Single-CAS group-sum fast path (larpcity 81f6c0e): sum the group's
        // costs once; when the whole group fits in remaining budget, charge it
        // in one CAS and skip both inner record loops and per-lane `fits[]`.
        uint total = 0;
        for (uint i = 0; i < n; i++) {
            uint c = costs[i];
            if (c > BUDGET - total) {
                total = BUDGET + 1u;
                break;
            }
            total += c;
        }
        bool all_fit = false;
#endif
        // What the records charge, from `before` on, in lane order: a
        // record that does not fit whole runs empty and takes the rest.
        // Only the group's own records are walked.
        uint before;
        InterlockedOr(budget[0], 0, before);
#if FITS
        // Wait-free single-atomic fast path for normal groups (`total <= 1M` work units):
        // avoids L2 CAS spin-loop contention across concurrent clamp groups while remaining
        // strictly u32 wrap-proof (`before < BUDGET = 2^29`, max 65,535 groups * 2^20 cannot wrap).
        if (before < BUDGET && total > 0u && total <= 0x00100000u) {
            InterlockedAdd(budget[0], total, before);
            all_fit = (before < BUDGET) && (total <= BUDGET - before);
        } else if (before < BUDGET && total == 0u) {
            all_fit = true;
        } else
#endif
        while (before < BUDGET) {
            uint next = before;
#if FITS
            all_fit = total <= BUDGET - before;
            if (all_fit) {
                next = before + total;
            } else
#endif
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next <= c) ? BUDGET : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            InterlockedCompareExchange(budget[0], before, next, prev);
            if (prev == before) break;
            before = prev;
        }
#if FITS
        if (all_fit && before < BUDGET) {
            group_all_fit = 1u;
        } else
#endif
        {
            uint at = before;
            for (uint k = 0; k < n; k++) {
                uint c = costs[k];
                uint fit = 1;
                if (c > 0) {
                    fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                    at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
                }
                fits[k] = fit;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
#if DIAG_STATS
    if (gi == 0 && n > 0) {
        uint was;
        InterlockedMax(budget[1], largest_asked, was);
        InterlockedAdd(budget[2], all_asked, was);
    }
#endif
    if (!active) {
        return;
    }
#if FITS
    bool over = (group_all_fit == 0u) && (fits[gi] == 0u);
#else
    bool over = fits[gi] == 0u;
#endif
#endif
#if DIAG_STATS
    {
        // Diagnostics, budget words 5 and 6: the records whose counts
        // leave here other than the title wrote them (5), all (6).
        bool changed;
        if (rkind <= 1) {
            uint2 out2 = over ? uint2(0, 0) : draw_counts;
            changed = out2.x != src_args[src_at] || out2.y != src_args[src_at + 1u];
        } else {
            uint3 out3 = over ? uint3(0, 0, 0) : groups;
            changed = out3.x != src_args[src_at] || out3.y != src_args[src_at + 1u] || out3.z != src_args[src_at + 2u];
        }
        uint noted;
        InterlockedAdd(budget[6], 1u, noted);
        if (changed) {
            InterlockedAdd(budget[5], 1u, noted);
        }
    }
#endif
    if (rkind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args[dst_at] = draw_counts.x;
        dst_args[dst_at + 1u] = draw_counts.y;
        for (uint off = 2u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if ((has_count & 512u) != 0) {
            // Tier-B ExpandedCs indirect (single record, GH #36): `verts_per_group`
            // packs `(max_groups << 12) | (verts & 0xFFF)`. Writes D3D12_DISPATCH_ARGUMENTS
            // at +0 ([gx, 1, 1, 0]) and D3D12_DRAW_ARGUMENTS at +16 ([verts, gx, 0, 0]).
            uint max_g = verts_per_group >> 12u;
            uint vpg_only = verts_per_group & 0xFFFu;
            uint gx = min(groups.x, max_g);
            uint act = (gx == 0u || vpg_only == 0u) ? 0u : 1u;
            uint ogx = (act == 0u) ? 0u : gx;
            dst_args[0] = ogx;
            dst_args[1] = act;
            dst_args[2] = act;
            dst_args[3] = 0u;
            dst_args[4] = (act == 0u) ? 0u : vpg_only;
            dst_args[5] = ogx;
            dst_args[6] = 0u;
            dst_args[7] = 0u;
            return;
        }
        if ((has_count & 256u) != 0) {
            // Tier-A Corner Mesh rewrite: 3-dword [gx, gy, gz] -> 4-dword
            // D3D12_DRAW_ARGUMENTS [verts_per_group, clamped_gx, 0, 0] (0s when empty/over).
            uint draw_at = id.x * 4u;
            uint gx = groups.x;
            uint vpg = (gx == 0u) ? 0u : verts_per_group;
            dst_args[draw_at] = vpg;
            dst_args[draw_at + 1u] = gx;
            dst_args[draw_at + 2u] = 0u;
            dst_args[draw_at + 3u] = 0u;
            return;
        }
        if (split) {
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * 65535u;
                uint x = groups.x > before ? min(groups.x - before, 65535u) : 0u;
                dst_args[dst_at + part * 3u] = x;
                dst_args[dst_at + part * 3u + 1u] = groups.y;
                dst_args[dst_at + part * 3u + 2u] = groups.z;
            }
            return;
        }
        dst_args[dst_at] = groups.x;
        dst_args[dst_at + 1u] = groups.y;
        dst_args[dst_at + 2u] = groups.z;
        for (uint off = 3u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    single: Option<ID3D12PipelineState>,
}

#[inline]
fn select_pipeline<T>(records: u32, general: T, single: Option<T>) -> T {
    if records == 1 {
        single.unwrap_or(general)
    } else {
        general
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

/// The clamp's pipeline: one of our own that any run can make, for what
/// the host says of itself in a pipeline's cached blob
/// (`crate::pipeline::blobs`).
pub(crate) fn own_pipeline() -> Option<&'static ID3D12PipelineState> {
    clamp().map(|c| &c.pso)
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, SOURCE)
}

/// Default ON (`LARP_CLAMP_FITS=0` disables): enables the single-CAS group-sum
/// fast path in the indirect-argument clamp compute shader.
fn clamp_fits_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_CLAMP_FITS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            diag_stats = cfg!(feature = "diagnostics"),
            "indirect: clamp group-sum fast path (LARP_CLAMP_FITS)"
        );
        on
    })
}

/// Default ON (`LARP_INDIRECT_SINGLE_RECORD=0` disables): specializes
/// `records == 1` indirect clamps with `[numthreads(1, 1, 1)]` to drop
/// groupshared reduction and both group barriers (`02-larpcity #514`).
#[inline(always)]
const fn single_record_enabled() -> bool {
    true
}

#[inline]
fn parse_bool_default_on(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn max_mesh_1d_define() -> std::ffi::CString {
    std::ffi::CString::new(format!(
        "{}u",
        crate::hostcaps::max_1d_dispatch_mesh_size().max(PART)
    ))
    .unwrap_or_else(|_| std::ffi::CString::new("65535u").unwrap())
}

fn compile_source(
    source: &str,
    fits: bool,
    diag_stats: bool,
    single_record: bool,
) -> Result<ID3DBlob, (windows::core::Error, Option<String>)> {
    let max_mesh_str = max_mesh_1d_define();
    let defines = [
        D3D_SHADER_MACRO {
            Name: s!("FITS"),
            Definition: if fits { s!("1") } else { s!("0") },
        },
        D3D_SHADER_MACRO {
            Name: s!("DIAG_STATS"),
            Definition: if diag_stats { s!("1") } else { s!("0") },
        },
        D3D_SHADER_MACRO {
            Name: s!("SINGLE_RECORD"),
            Definition: if single_record { s!("1") } else { s!("0") },
        },
        D3D_SHADER_MACRO {
            Name: s!("MAX_MESH_1D"),
            Definition: PCSTR(max_mesh_str.as_ptr().cast()),
        },
        D3D_SHADER_MACRO {
            Name: PCSTR::null(),
            Definition: PCSTR::null(),
        },
    ];
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: source, macro array, and entry strings live through the call.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            Some(defines.as_ptr()),
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        let text = errors.map(|b| {
            // SAFETY: valid D3DBlob memory.
            let slice = unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) };
            String::from_utf8_lossy(slice).into_owned()
        });
        return Err((e, text));
    }
    code.ok_or_else(|| (windows::core::Error::empty(), None))
}

fn compile_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    source: &str,
    single_record: bool,
) -> windows::core::Result<ID3D12PipelineState> {
    let code = match compile_source(source, clamp_fits_enabled(), cfg!(feature = "diagnostics"), single_record) {
        Ok(c) => c,
        Err((e, text)) => {
            if let Some(text) = text {
                tracing::warn!(
                    single_record,
                    "argument clamp: its shader did not compile: {text}"
                );
            }
            return Err(e);
        }
    };
    // SAFETY: the blob's own bytes.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })
    }
}

/// The clamp compiled from `source`.
fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let root = root_signature(device)?;
    let pso = compile_pso(device, &root, source, false)?;
    let single = if single_record_enabled() {
        match compile_pso(device, &root, source, true) {
            Ok(s) => Some(s),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "argument clamp: single-record PSO unavailable, falling back to general clamp PSO (said once)"
                );
                None
            }
        }
    } else {
        None
    };
    Ok(Clamp { root, pso, single })
}

/// Constants b0 (seven words), SRVs t0..t1, and UAVs u0..u1.
fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 7),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// The parts [`bound_split`] makes of a dispatch, the most groups of each,
/// and the bytes between them (`SPLIT = 8` covers up to 524,280 groups at 4K+
/// per JAXE `82b5623`).
pub(crate) const SPLIT: u32 = 8;
pub(crate) const PART: u32 = 65_535;
pub(crate) const PART_BYTES: u64 = 12;

/// Effective render pixel threshold above which unread indirect dispatches are
/// also split into [`SPLIT`] parts (above ~1440p / 4K Quality, e.g. 4K native
/// or 4K Ultra Quality / DLAA).
const BIG_RENDER: u64 = 4_000_000;

#[inline]
fn big_render_for(w: u32, h: u32, scale: f32) -> bool {
    let s = f64::from(scale.max(0.0));
    (f64::from(w) * s) * (f64::from(h) * s) > BIG_RENDER as f64
}

/// Whether the current render target exceeds [`BIG_RENDER`] effective pixels
/// (above ~1440p / 4K Quality, e.g. 4K native or 4K Ultra Quality / DLAA).
pub(crate) fn big_render() -> bool {
    let (w, h) = larp_core::NATIVE_OUTPUT.get().copied().unwrap_or((3840, 2160));
    big_render_for(w, h, crate::dlss::effective_scale())
}

/// `LARP_SPLIT_UNREAD=1` (opt-in, default OFF; `W9A-2` / `09-darner bf9947db`):
/// splits `Bound::Unread` indirect dispatches into multiple parts even though
/// no bound was read for them. Off by default so particle/batch-builder
/// dispatches run directly without ~5 ms/frame of clamp+barrier overhead at 4K,
/// while [`OVER`] and [`OVER_Q3`] (when `q3_split() || big_render()`) stay split.
pub(crate) fn split_unread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_SPLIT_UNREAD").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
        });
        tracing::info!(
            on,
            "indirect: split Bound::Unread dispatches into parts (LARP_SPLIT_UNREAD=1)"
        );
        on
    })
}

/// Validates a supported single-argument indirect command signature and returns
/// the total byte range `stride * max` (`W9C-6` / `50-larp-nerr 32382ef`).
pub(crate) fn record_bytes(args: &[[u32; 4]], stride: u32, max: u32) -> Option<u64> {
    let [[kind, ..]] = args else {
        return None;
    };
    let minimum = match *kind {
        0 => 16,            // draw
        1 => 20,            // indexed draw
        2 | 10 | 105 => 12, // dispatch, mesh, single-pass dispatch
        _ => return None,
    };
    if max == 0 || stride < minimum || !stride.is_multiple_of(4) {
        return None;
    }
    u64::from(stride).checked_mul(u64::from(max))
}

/// Keeps the original indirect argument resource window through reflection
/// record shift corrections (`+64` / `-64`), because a host shadow can be
/// wider than the title's argument resource or span adjacent buffers
/// (`W9C-6` / `50-larp-nerr 32382ef`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Records {
    base: u64,
    width: u64,
    offset: u64,
    pub(crate) bytes: u64,
}

impl Records {
    /// Builds a validated resource-bounded record window.
    pub(crate) fn new(base: u64, width: u64, offset: u64, bytes: u64) -> Option<Self> {
        let records = Self { base, width, offset, bytes };
        records.address(0, 0)?;
        Some(records)
    }

    /// Builds a validated raw virtual-address window (for `execute_indirect_gfx_va`
    /// where the caller supplies a validated virtual address without a resource width).
    pub(crate) fn from_va(address: u64, bytes: u64) -> Option<Self> {
        if address == 0 || bytes == 0 || !address.is_multiple_of(4) {
            return None;
        }
        address.checked_add(bytes)?;
        Some(Self { base: address, width: bytes, offset: 0, bytes })
    }

    /// Resolves the shifted virtual address after applying `(forward, back)` byte
    /// adjustments while enforcing 4-byte alignment and original resource bounds.
    pub(crate) fn address(self, forward: u64, back: u64) -> Option<u64> {
        let offset = self.offset.checked_add(forward)?.checked_sub(back)?;
        if self.bytes == 0 || !offset.is_multiple_of(4) || offset.checked_add(self.bytes)? > self.width {
            return None;
        }
        let address = self.base.checked_add(offset)?;
        address.checked_add(self.bytes)?;
        (self.base != 0 && address.is_multiple_of(4)).then_some(address)
    }
}

/// Number of `ExecuteIndirect` parts to issue for a generic split dispatch:
/// `2` at `<=4M` effective pixels (131,070 groups) and `SPLIT` (`8`, 524,280
/// groups) at `>4M` pixels (4K+).
pub(crate) fn split_parts() -> u32 {
    if big_render() { SPLIT } else { 2 }
}

/// How an [`OVER`] program's indirect dispatch X group count scales with output
/// resolution, for Loom C53 (`LARP_SMART_SPLIT`, default ON): elides clamp
/// dispatches, clamp barriers, and extra `ExecuteIndirect` parts whenever the
/// resolution upper bound fits within [`PART`] (65,535) groups!
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum OverKind {
    /// One group per 8x8 tile (`ceil(W/8) * ceil(H/8)`):
    /// 32,400 @ 1080p (1 part), 57,600 @ 1440p (1 part!), 129,600 @ 2160p (2 parts).
    Tile8x8,
    /// FinalGather: 8 groups per 16x16 tile (`ceil(W/16) * ceil(H/16) * 8`):
    /// 65,280 @ 1080p (1 part!), 115,200 @ 1440p (2 parts), 259,200 @ 2160p (4 parts).
    FinalGather16x16x8,
    /// Depends on scene content rather than screen tiles: keep full [`SPLIT`].
    ByContent,
}

/// Active output size `(width << 32) | height` for Loom C53 (`LARP_SMART_SPLIT`).
/// `0` before swapchain/present size is known (conservative fallback to [`SPLIT`]).
static OUTPUT_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Records active swapchain/output dimensions for Loom C53 (`LARP_SMART_SPLIT`).
pub(crate) fn set_output_size(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let packed = (u64::from(width) << 32) | u64::from(height);
        OUTPUT_SIZE.store(packed, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether `LARP_SMART_SPLIT` (Atlas Loom C53) is active (default ON; `=0` disables).
#[inline(always)]
pub(crate) const fn smart_split() -> bool {
    true
}

/// Number of `max_1d_groups`-group parts needed for `kind` at output `width x height`
/// (`1` means guaranteed `<= max_1d_groups` groups: no clamp and no split needed).
/// Wave B.5 (Wall V2-25): when Agility SDK `D3D12_OPTIONS22.Max1DDispatchSize`
/// covers the full dispatch upper bound (`>= SPLIT * PART` = 524,280 groups),
/// even `ByContent` runs in 1 native `ExecuteIndirect` with zero `bound_split`!
#[inline]
pub(crate) fn split_parts_for_limit(kind: OverKind, width: u32, height: u32, max_1d_groups: u32) -> u32 {
    let limit = u64::from(max_1d_groups.max(PART));
    if limit >= u64::from(SPLIT) * u64::from(PART) {
        return 1;
    }
    if width == 0 || height == 0 {
        return SPLIT;
    }
    let max_groups = match kind {
        OverKind::ByContent => return SPLIT,
        OverKind::Tile8x8 => u64::from(width.div_ceil(8)) * u64::from(height.div_ceil(8)),
        OverKind::FinalGather16x16x8 => {
            u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16)) * 8
        }
    };
    if max_groups <= limit {
        1
    } else {
        max_groups.div_ceil(u64::from(PART)).clamp(1, u64::from(SPLIT)) as u32
    }
}

/// Number of [`PART`]-group parts needed for `kind` at output `width x height`
/// (`1` means guaranteed `<= 65,535` groups: no clamp and no split needed).
#[cfg(test)]
#[inline]
pub(crate) fn split_parts_for(kind: OverKind, width: u32, height: u32) -> u32 {
    split_parts_for_limit(kind, width, height, PART)
}

#[inline]
fn output_dimensions() -> (u32, u32) {
    let packed = OUTPUT_SIZE.load(std::sync::atomic::Ordering::Relaxed);
    if packed != 0 {
        return ((packed >> 32) as u32, packed as u32);
    }
    larp_core::NATIVE_OUTPUT.get().copied().unwrap_or((0, 0))
}

/// Records, in `list`, the non-destructive clamp of the record at `src` of
/// one dispatch that a program with a group base runs
/// (`larp_shader::emit::USER_GROUP_BASE`), one of [`OVER`], into a
/// device-local scratch buffer ([`record_clamp_at`]): [`SPLIT`]
/// records follow each
/// other in the scratch buffer, of which the first has the first [`PART`]
/// groups in x and the next the ones after (empty if there are none). The
/// console runs 115,200 groups in one dispatch (the title's final
/// gather of indirect light: 8 for each 16x16 tile of 2560x1440); clamped
/// to what the host runs, the tiles at the bottom of the screen kept what
/// they showed before. The scratch buffer, and where in it the records are.
/// Stage 0 counter: split invocations recorded by [`bound_split`] (`W20A-2`).
static RAY_LIST_SPLITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn bound_split(list: &HostList, src: (&ID3D12Resource, u64)) -> Option<(ID3D12Resource, u64)> {
    let spec = (2, 12, 1);
    validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let bytes = u64::from(SPLIT) * PART_BYTES;
    let (dst, at) = list.indirect_slot(bytes)?;
    let ok = clamp_into_at(list, c, (&dst, at), budget, src, None, spec, IN_PARTS);
    if ok {
        RAY_LIST_SPLITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    ok.then_some((dst, at))
}

/// Records, in `list`, the clamp of one console mesh record at `src`
/// (an indirect `DispatchMeshX`, `crate::draw::MESH_X`) into the list's scratch
/// buffer as `(x, 1, 1)` (`W14A-15`, `67-moist-larp` `8f421d76`).
pub(crate) fn bound_mesh_x(list: &HostList, src: (&ID3D12Resource, u64)) -> Option<(ID3D12Resource, u64)> {
    let spec = (10, MESH_RECORD_BYTES, 1);
    let bytes = validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let (dst, at) = list.indirect_slot(bytes)?;
    clamp_into_at(list, c, (&dst, at), budget, src, None, spec, ONE_DIM_MESH).then_some((dst, at))
}

/// Normalizes a 1D indirect `DispatchMesh` record `(x > 0, 0, 0) -> (x, 1, 1)`
/// while preserving `(0, 0, 0)`, sentinels (`x > MAX_MESH_1D`), and `(x, 0, 1)` /
/// `(x, 1, 0)` as zero (`WL-A7`, `66-native-runtime-amd` `e84e67cc`).
/// Controlled by `LARP_MESH_1D_INDIRECT` (default ON; `0|off|false|no` disables).
#[cfg_attr(not(test), allow(dead_code))] // Awaits adaptive PipelineClampCell auto-probe before unconditional `kind == MESH` routing.
pub(crate) fn parse_mesh_1d_indirect(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

#[allow(dead_code)] // Awaits adaptive PipelineClampCell auto-probe before unconditional `kind == MESH` routing.
pub(crate) fn mesh_1d_indirect_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_mesh_1d_indirect(std::env::var("LARP_MESH_1D_INDIRECT").ok().as_deref());
        tracing::info!(
            on,
            "indirect: normalize 1D DispatchMesh (x>0,0,0)->(x,1,1) (LARP_MESH_1D_INDIRECT)"
        );
        on
    })
}

/// Records, in `list`, the clamp/normalization pass for a single indirect
/// `DispatchMesh` record using [`MESH_1D_ZERO_YZ`] when `LARP_MESH_1D_INDIRECT` is on.
#[allow(dead_code)] // Awaits adaptive PipelineClampCell auto-probe before unconditional `kind == MESH` routing.
pub(crate) fn bound_mesh_1d(list: &HostList, src: (&ID3D12Resource, u64)) -> Option<(ID3D12Resource, u64)> {
    let spec = (10, MESH_RECORD_BYTES, 1);
    let bytes = validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let (dst, at) = list.indirect_slot(bytes)?;
    let how = if mesh_1d_indirect_enabled() { MESH_1D_ZERO_YZ } else { 0 };
    clamp_into_at(list, c, (&dst, at), budget, src, None, spec, how).then_some((dst, at))
}

/// Byte stride of a 3-word mesh dispatch record `(x, y, z)`.
pub(crate) const MESH_RECORD_BYTES: u32 = 12;

/// Bits of the clamp's `has_count`.
const IN_PARTS: u32 = 4;
/// The check of a record executed as made ([`record_check`]).
#[cfg(feature = "diagnostics")]
const CHECK: u32 = 8;
/// Zero-GS `TOPO(19)` indirect `DRAW` expansion (`3 -> 6` vertices per rect).
const RECT_EXPAND_DRAW: u32 = 16;
/// Zero-GS `TOPO(19)` indirect `DRAW_INDEXED` -> packed 16-byte `DRAW` expansion.
const RECT_EXPAND_INDEXED: u32 = 32;
/// Console `DispatchMeshX` records: written as `(x, 1, 1)` when `x > 0` (`67-moist-larp` `8f421d76`).
const ONE_DIM_MESH: u32 = 64;
/// 1D indirect `DispatchMesh` `(x > 0, 0, 0) -> (x, 1, 1)` normalization (`66-native-runtime-amd` `e84e67cc`).
#[cfg_attr(not(test), allow(dead_code))]
const MESH_1D_ZERO_YZ: u32 = 128;
/// Tier-A Corner Mesh rewrite: 3-dword `[gx, gy, gz]` -> 4-dword `D3D12_DRAW_ARGUMENTS`
/// `[verts_per_group, clamped_gx, 0, 0]` (`NM-2c`; bit 8 since bits 6 and 7 are taken).
pub(crate) const CORNER_MESH_EXPAND: u32 = 256;
/// Tier-B ExpandedCs indirect mesh rewrite (single record, GH #36): writes
/// `D3D12_DISPATCH_ARGUMENTS` `[gx, 1, 1, 0]` at +0 and `D3D12_DRAW_ARGUMENTS`
/// `[verts_per_group, gx, 0, 0]` at +16, clamping `gx <= max_groups`.
pub(crate) const EXPANDED_MESH_INDIRECT: u32 = 512;
/// Fast Tier-A Corner Mesh rewrite without cross-dispatch `budget` atomics or
/// group sync (`LARP_CORNER_INDIRECT_OPT`, default ON; paired with
/// [`CORNER_MESH_EXPAND`]).
pub(crate) const CORNER_MESH_NO_BUDGET: u32 = 1024;

static CORNER_TOPO_ELIDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CORNER_INDIRECT_CACHE_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_INDIRECT_NO_BUDGET: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_MDEI_BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CORNER_MDEI_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CORNER_PREPASS_BATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_PREPASS_SOLO_DRAWS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_PREPASS_MDEI_DRAWS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_PREPASS_STATE_SKIPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_PREPASS_ROOT_ARG_SKIPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_MIDPASS_CHUNKS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_MIDPASS_DRAWS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_MIDPASS_OVERFLOW_FLUSHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum CornerMdeiReject {
    MaxGt1 = 0,
    HasCount = 1,
    UavOrStores = 2,
    FsrReactive = 3,
    Layout = 4,
    Line1127Fallback = 5,
    Other = 6,
    UploadBlocks = 7,
    QuadMask = 8,
    GatherNotReady = 9,
}
const CORNER_MDEI_REJECT_COUNT: usize = 10;
static CORNER_MDEI_REJECTS: [std::sync::atomic::AtomicU64; CORNER_MDEI_REJECT_COUNT] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static CORNER_QUAD_WHOLE_ADMITTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_QUAD_PIX_VARIANT_ADMITTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_QUAD_PIX_FALLBACK_ADMITTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CORNER_QUAD_PIX_MASK: [std::sync::atomic::AtomicU64; 5] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static CORNER_QUAD_PIX_PARTIAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Stage 0 rejection counters explaining why a `corner_mdei` draw did not enter `PrePass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum CornerPrepassReject {
    Drawn = 0,
    Epoch = 1,
    KillOrUav = 2,
    StateExtra = 3,
    StateWords = 4,
    StateVpSc = 5,
    StateVrsDirty = 6,
    StateQueue = 7,
    StateOther = 8,
    Stage = 9,
}

const CORNER_PREPASS_REJECT_COUNT: usize = 10;
static CORNER_PREPASS_REJECTS: [std::sync::atomic::AtomicU64; CORNER_PREPASS_REJECT_COUNT] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Burn-in kill-switch for hoisting `CornerVs` indirect arg-expansion (both solo
/// `n == 1` and multi-draw `n >= 2`) into `PrePass` / `PassGatherBatch`
/// (`LARP_CORNER_PREPASS=0|off|false|no` disables; default ON when
/// [`corner_mdei_enabled`] and [`mdei_pass_hoist_enabled`]).
#[inline(always)]
pub(crate) fn corner_prepass_enabled() -> bool {
    if !corner_mdei_enabled() || !mdei_pass_hoist_enabled() {
        return false;
    }
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on =
                parse_bool_default_on(std::env::var("LARP_CORNER_PREPASS").ok().as_deref());
            tracing::info!(
                on,
                "indirect: hoist CornerVs arg-expand into PrePass (LARP_CORNER_PREPASS, Cycle 6C)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        on
    }
    init()
}

/// Burn-in kill-switch allowing indirect MDEI and `CornerVs` `PrePass` batching when
/// `self.quad_mask` is set but classifies as `Quad::Whole` (complete no-op; `LARP_MDEI_QUAD_WHOLE=0`
/// restores the conservative `self.quad_mask.is_none()` guard; default ON).
#[inline(always)]
pub(crate) fn mdei_quad_whole_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = !std::env::var("LARP_MDEI_QUAD_WHOLE").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(
            on,
            "indirect: allow MDEI / CornerVs PrePass when quad_mask is Quad::Whole (LARP_MDEI_QUAD_WHOLE)"
        );
        on
    }
    init()
}

/// Burn-in kill-switch allowing `CornerVs` indirect draws with `Quad::Pixels(nonzero, _)`
/// to pre-resolve `State::quad_pipeline` and enter `corner_mdei` / `PrePass`
/// (`LARP_MDEI_QUAD_PIXELS=0` restores solo fallback for `Quad::Pixels`; default ON).
#[inline(always)]
pub(crate) fn mdei_quad_pixels_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = !std::env::var("LARP_MDEI_QUAD_PIXELS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(
            on,
            "indirect: allow CornerVs MDEI / PrePass for Quad::Pixels via pre-resolved quad_pipeline (LARP_MDEI_QUAD_PIXELS)"
        );
        on
    }
    init()
}

/// Burn-in kill-switch allowing `CornerVs` indirect draws that write UAVs/stores
/// to enter **non-reordered** `inline_gather` `corner_mdei` batches (strictly kept
/// OUT of `PrePass` reordering; `n == 1` stays identical to solo expansion).
/// (`LARP_CORNER_MDEI_UAV_INLINE=0` restores solo-only fallback; default ON.)
#[inline(always)]
pub(crate) fn mdei_corner_uav_inline_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = !std::env::var("LARP_CORNER_MDEI_UAV_INLINE").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(
            on,
            "indirect: allow CornerVs UAV/store draws into non-reordered inline_gather MDEI (LARP_CORNER_MDEI_UAV_INLINE)"
        );
        on
    }
    init()
}

/// Burn-in kill-switch for mid-pass chunked `CornerVs` prepass batching
/// (`LARP_CORNER_MIDPASS=0|off|false|no` restores the `!pass_has_drawn` gate
/// so post-Draw-#0 `CornerVs` draws fall back to per-run `inline_gather`;
/// default ON when [`corner_prepass_enabled`] is active).
#[inline(always)]
pub(crate) fn corner_midpass_enabled() -> bool {
    if !corner_prepass_enabled() {
        return false;
    }
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on =
                parse_bool_default_on(std::env::var("LARP_CORNER_MIDPASS").ok().as_deref());
            tracing::info!(
                on,
                "indirect: mid-pass chunked CornerVs prepass batching (LARP_CORNER_MIDPASS)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        on
    }
    init()
}

/// Burn-in kill-switch for diff-skipping redundant D3D12 state and root-arg
/// rebinds between consecutive entries in `flush_prepass_queue_inner`
/// (`LARP_PREPASS_DIFF_REBIND=0|off|false|no` restores unconditional rebinds; default ON).
#[inline(always)]
pub(crate) fn prepass_diff_rebind_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = parse_bool_default_on(
                std::env::var("LARP_PREPASS_DIFF_REBIND").ok().as_deref(),
            );
            tracing::info!(
                on,
                "indirect: diff-skip redundant PrePass state/root rebinds (LARP_PREPASS_DIFF_REBIND, Cycle 8)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        on
    }
    init()
}

/// Default ON (`LARP_CORNER_MDEI=0|off|false|no` restores per-draw `CornerVs`
/// indirect expansion). Requires [`corner_indirect_opt_enabled`] and [`mdei_enabled`].
#[inline(always)]
pub(crate) fn corner_mdei_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on =
                parse_bool_default_on(std::env::var("LARP_CORNER_MDEI").ok().as_deref());
            tracing::info!(
                on,
                "indirect: batched CornerVs arg-expand MDEI (LARP_CORNER_MDEI)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        on
    }
    init()
}

/// Default ON (`LARP_CORNER_INDIRECT_OPT=0|off|false|no` disables both the
/// same-list MRU cache and budget-free `CORNER_MESH_NO_BUDGET` clamp fast path).
#[inline(always)]
pub(crate) fn corner_indirect_opt_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = parse_bool_default_on(
                std::env::var("LARP_CORNER_INDIRECT_OPT").ok().as_deref(),
            );
            tracing::info!(
                on,
                "indirect: corner mesh MRU cache & budget-free rewrite (LARP_CORNER_INDIRECT_OPT)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        on
    }
    init()
}

/// Stage 0 counter: redundant `IASetPrimitiveTopology(TRIANGLELIST)` elided on `CornerVs`.
#[inline]
pub(crate) fn note_corner_topo_elided() {
    let n = CORNER_TOPO_ELIDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(500_000) {
        report_corner_indirect_stats();
    }
}

/// Stage 0 counter: indirect `CornerVs` same-list MRU cache hits.
#[inline]
pub(crate) fn note_corner_indirect_cache_hit() {
    let n = CORNER_INDIRECT_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(500_000) {
        report_corner_indirect_stats();
    }
}

/// Stage 0 counter: indirect `CornerVs` expansions routed via budget-free `CORNER_MESH_NO_BUDGET`.
#[inline]
pub(crate) fn note_corner_indirect_no_budget() {
    let n = CORNER_INDIRECT_NO_BUDGET.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(500_000) {
        report_corner_indirect_stats();
    }
}

/// Stage 0 counter: batched `CornerVs` MDEI gather dispatches and draws compacted.
#[inline]
pub(crate) fn note_corner_mdei_batch(draws: u64) {
    let b = CORNER_MDEI_BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    CORNER_MDEI_DRAWS.fetch_add(draws, std::sync::atomic::Ordering::Relaxed);
    if b == 1 || b.is_multiple_of(50_000) {
        report_corner_indirect_stats();
    }
}

/// Snapshot of `(corner_topo_elided, corner_indirect_cache_hits, corner_indirect_no_budget)`.
pub(crate) fn corner_indirect_stats() -> (u64, u64, u64) {
    (
        CORNER_TOPO_ELIDED.load(std::sync::atomic::Ordering::Relaxed),
        CORNER_INDIRECT_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed),
        CORNER_INDIRECT_NO_BUDGET.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Snapshot of `(corner_mdei_batches, corner_mdei_draws)`.
pub(crate) fn corner_mdei_stats() -> (u64, u64) {
    (
        CORNER_MDEI_BATCHES.load(std::sync::atomic::Ordering::Relaxed),
        CORNER_MDEI_DRAWS.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Stage 0 counter: `PrePass` hoisted gather batches containing `CornerVs` draws,
/// plus total solo (`n == 1`) and multi-draw MDEI (`n >= 2`) `CornerVs` draws hoisted.
#[inline]
pub(crate) fn note_corner_prepass_batch(solo_draws: u64, mdei_draws: u64) {
    if solo_draws == 0 && mdei_draws == 0 {
        return;
    }
    let b = CORNER_PREPASS_BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if solo_draws > 0 {
        CORNER_PREPASS_SOLO_DRAWS.fetch_add(solo_draws, std::sync::atomic::Ordering::Relaxed);
    }
    if mdei_draws > 0 {
        CORNER_PREPASS_MDEI_DRAWS.fetch_add(mdei_draws, std::sync::atomic::Ordering::Relaxed);
    }
    if b == 1 || b.is_multiple_of(50_000) {
        report_corner_indirect_stats();
    }
}

/// Snapshot of `(corner_prepass_batches, corner_prepass_solo_draws, corner_prepass_mdei_draws)`.
pub(crate) fn corner_prepass_stats() -> (u64, u64, u64) {
    (
        CORNER_PREPASS_BATCHES.load(std::sync::atomic::Ordering::Relaxed),
        CORNER_PREPASS_SOLO_DRAWS.load(std::sync::atomic::Ordering::Relaxed),
        CORNER_PREPASS_MDEI_DRAWS.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Stage 0 counter: D3D12 state and graphics root-arg rebinds skipped by
/// `LARP_PREPASS_DIFF_REBIND` inside `flush_prepass_queue_inner`.
#[inline]
pub(crate) fn note_corner_prepass_rebind_skips(state_skips: u64, root_arg_skips: u64) {
    if state_skips > 0 {
        CORNER_PREPASS_STATE_SKIPS.fetch_add(state_skips, std::sync::atomic::Ordering::Relaxed);
    }
    if root_arg_skips > 0 {
        CORNER_PREPASS_ROOT_ARG_SKIPS
            .fetch_add(root_arg_skips, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Snapshot of `(corner_prepass_state_skips, corner_prepass_root_arg_skips)`.
pub(crate) fn corner_prepass_rebind_skip_stats() -> (u64, u64) {
    (
        CORNER_PREPASS_STATE_SKIPS.load(std::sync::atomic::Ordering::Relaxed),
        CORNER_PREPASS_ROOT_ARG_SKIPS.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Stage 0 counter: mid-pass chunked `CornerVs` batches flushed after Draw #0.
#[inline]
pub(crate) fn note_corner_midpass_chunk(draws: u64) {
    if draws == 0 {
        return;
    }
    let c = CORNER_MIDPASS_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    CORNER_MIDPASS_DRAWS.fetch_add(draws, std::sync::atomic::Ordering::Relaxed);
    if c == 1 || c.is_multiple_of(50_000) {
        report_corner_indirect_stats();
    }
}

/// Stage 0 counter: mid-pass `CornerVs` chunk flushed cleanly on `PassGatherBatch` capacity overflow.
#[inline]
pub(crate) fn note_corner_midpass_overflow() {
    CORNER_MIDPASS_OVERFLOW_FLUSHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Stage 0 counter: records why a `CornerVs` indirect draw bypassed `corner_mdei`.
#[inline]
pub(crate) fn note_corner_mdei_reject(reason: CornerMdeiReject) {
    CORNER_MDEI_REJECTS[reason as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Stage 0 counter: `CornerVs` indirect draw admitted into `corner_mdei` because `quad_mask` classified as `Quad::Whole`.
#[inline]
pub(crate) fn note_corner_quad_whole() {
    CORNER_QUAD_WHOLE_ADMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

static CORNER_MDEI_UAV_ADMITTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Stage 0 counter: `CornerVs` indirect draw with UAV/store writes admitted into non-reordered `inline_gather` MDEI.
#[inline]
pub(crate) fn note_corner_mdei_uav_admitted() {
    CORNER_MDEI_UAV_ADMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Stage 0 counter: `CornerVs` indirect draw with `Quad::Pixels(nonzero, _)` admitted into `corner_mdei`
/// (`variant == true` when `quad_pipeline` returned a distinct quad-masked PSO, `false` when it fell back whole).
#[inline]
pub(crate) fn note_corner_quad_pixels_admitted(variant: bool) {
    if variant {
        CORNER_QUAD_PIX_VARIANT_ADMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        CORNER_QUAD_PIX_FALLBACK_ADMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Stage 0 counter: `CornerVs` indirect draw rejected with `Quad::Pixels(pixels, partial)`.
#[inline]
pub(crate) fn note_corner_quad_pixels(pixels: u32, partial: bool) {
    let idx = (pixels.count_ones() as usize).min(4);
    CORNER_QUAD_PIX_MASK[idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if partial {
        CORNER_QUAD_PIX_PARTIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Snapshot of `(corner_midpass_chunks, corner_midpass_draws, corner_midpass_overflow_flushes)`.
pub(crate) fn corner_midpass_stats() -> (u64, u64, u64) {
    (
        CORNER_MIDPASS_CHUNKS.load(std::sync::atomic::Ordering::Relaxed),
        CORNER_MIDPASS_DRAWS.load(std::sync::atomic::Ordering::Relaxed),
        CORNER_MIDPASS_OVERFLOW_FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Stage 0 counter: records why a `corner_mdei` draw did not enter `PrePass`.
#[inline]
pub(crate) fn note_corner_prepass_reject(reason: CornerPrepassReject) {
    let n = CORNER_PREPASS_REJECTS[reason as usize]
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        + 1;
    if n == 1 || n.is_multiple_of(500_000) {
        report_corner_indirect_stats();
    }
}

/// Snapshot of rejection counts indexed by [`CornerPrepassReject`] `as usize`.
pub(crate) fn corner_prepass_reject_stats() -> [u64; CORNER_PREPASS_REJECT_COUNT] {
    std::array::from_fn(|i| CORNER_PREPASS_REJECTS[i].load(std::sync::atomic::Ordering::Relaxed))
}

#[cold]
#[inline(never)]
pub(crate) fn report_corner_indirect_stats() {
    let (corner_topo_elided, corner_indirect_cache_hits, corner_indirect_no_budget) =
        corner_indirect_stats();
    let (corner_mdei_batches, corner_mdei_draws) = corner_mdei_stats();
    let (corner_prepass_batches, corner_prepass_solo_draws, corner_prepass_mdei_draws) =
        corner_prepass_stats();
    let (corner_prepass_state_skips, corner_prepass_root_arg_skips) =
        corner_prepass_rebind_skip_stats();
    let (corner_midpass_chunks, corner_midpass_draws, corner_midpass_overflows) =
        corner_midpass_stats();
    let rej = corner_prepass_reject_stats();
    tracing::info!(
        corner_topo_elided,
        corner_indirect_cache_hits,
        corner_indirect_no_budget,
        corner_mdei_batches,
        corner_mdei_draws,
        corner_prepass_batches,
        corner_prepass_solo_draws,
        corner_prepass_mdei_draws,
        corner_prepass_state_skips,
        corner_prepass_root_arg_skips,
        corner_midpass_chunks,
        corner_midpass_draws,
        corner_midpass_overflows,
        corner_prepass_rej_drawn = rej[CornerPrepassReject::Drawn as usize],
        corner_prepass_rej_epoch = rej[CornerPrepassReject::Epoch as usize],
        corner_prepass_rej_kill = rej[CornerPrepassReject::KillOrUav as usize],
        corner_prepass_rej_state_extra = rej[CornerPrepassReject::StateExtra as usize],
        corner_prepass_rej_state_words = rej[CornerPrepassReject::StateWords as usize],
        corner_prepass_rej_state_vp_sc = rej[CornerPrepassReject::StateVpSc as usize],
        corner_prepass_rej_state_vrs_dirty = rej[CornerPrepassReject::StateVrsDirty as usize],
        corner_prepass_rej_state_queue = rej[CornerPrepassReject::StateQueue as usize],
        corner_prepass_rej_state_other = rej[CornerPrepassReject::StateOther as usize],
        corner_prepass_rej_stage = rej[CornerPrepassReject::Stage as usize],
        corner_mdei_rej_max = CORNER_MDEI_REJECTS[CornerMdeiReject::MaxGt1 as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_count = CORNER_MDEI_REJECTS[CornerMdeiReject::HasCount as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_uav = CORNER_MDEI_REJECTS[CornerMdeiReject::UavOrStores as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_fsr = CORNER_MDEI_REJECTS[CornerMdeiReject::FsrReactive as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_layout = CORNER_MDEI_REJECTS[CornerMdeiReject::Layout as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_post = CORNER_MDEI_REJECTS[CornerMdeiReject::Line1127Fallback as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_upload_blocks = CORNER_MDEI_REJECTS[CornerMdeiReject::UploadBlocks as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_quad_mask = CORNER_MDEI_REJECTS[CornerMdeiReject::QuadMask as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_gather = CORNER_MDEI_REJECTS[CornerMdeiReject::GatherNotReady as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_rej_other = CORNER_MDEI_REJECTS[CornerMdeiReject::Other as usize].load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_whole = CORNER_QUAD_WHOLE_ADMITTED.load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_pix_variant = CORNER_QUAD_PIX_VARIANT_ADMITTED.load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_pix_fallback = CORNER_QUAD_PIX_FALLBACK_ADMITTED.load(std::sync::atomic::Ordering::Relaxed),
        corner_mdei_uav_admitted = CORNER_MDEI_UAV_ADMITTED.load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_p0 = CORNER_QUAD_PIX_MASK[0].load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_p1 = CORNER_QUAD_PIX_MASK[1].load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_p2 = CORNER_QUAD_PIX_MASK[2].load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_p3 = CORNER_QUAD_PIX_MASK[3].load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_p4 = CORNER_QUAD_PIX_MASK[4].load(std::sync::atomic::Ordering::Relaxed),
        corner_quad_partial = CORNER_QUAD_PIX_PARTIAL.load(std::sync::atomic::Ordering::Relaxed),
        mdei_prepass_hoisted = MDEI_PREPASS_HOISTED.load(std::sync::atomic::Ordering::Relaxed),
        mdei_solo_snapshots_avoided = MDEI_SOLO_SNAPSHOTS_AVOIDED.load(std::sync::atomic::Ordering::Relaxed),
        "corner mesh indirect opt counters (LARP_CORNER_INDIRECT_OPT / LARP_CORNER_MDEI / LARP_CORNER_PREPASS / LARP_MDEI_PASS_HOIST)"
    );
}

#[inline]
const fn corner_mesh_expand_how(no_budget: bool) -> u32 {
    if no_budget {
        CORNER_MESH_EXPAND | CORNER_MESH_NO_BUDGET | ONE_DIM_MESH
    } else {
        CORNER_MESH_EXPAND | ONE_DIM_MESH
    }
}

/// Packs `(verts_per_group, max_groups)` into `verts_per_group` root constant for
/// [`EXPANDED_MESH_INDIRECT`]: low 12 bits hold `verts_per_group` (`<= 3,069`),
/// high 20 bits hold `max_groups` (`<= 1,048,575`).
#[inline]
pub(crate) fn pack_expanded_mesh_indirect_arg(verts_per_group: u32, max_groups: u32) -> Option<u32> {
    if verts_per_group == 0 || verts_per_group > 0xFFF || max_groups == 0 {
        return None;
    }
    let capped_g = max_groups.min(0xF_FFFF);
    Some((capped_g << 12) | verts_per_group)
}

/// Pure reference model of [`EXPANDED_MESH_INDIRECT`] matching `SOURCE` word-for-word.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn rewrite_expanded_mesh_record(
    src: [u32; 3],
    verts_per_group: u32,
    max_groups: u32,
    max_mesh_1d: u32,
    over_budget: bool,
    one_dim_x: bool,
) -> ([u32; 4], [u32; 4]) {
    if over_budget || src[0] == 0 || src[0] > max_mesh_1d || verts_per_group == 0 || max_groups == 0 {
        return ([0, 0, 0, 0], [0, 0, 0, 0]);
    }
    if !one_dim_x && (src[1] == 0 || src[2] == 0) {
        return ([0, 0, 0, 0], [0, 0, 0, 0]);
    }
    let gx = src[0].min(max_groups.min(0xF_FFFF));
    ([gx, 1, 1, 0], [verts_per_group & 0xFFF, gx, 0, 0])
}

/// Records, in `list`, a 1-record `cs_5_1` clamp+rewrite pass converting a 3-dword
/// indirect mesh record `[gx, gy, gz]` (respecting optional `count_buf` and per-list
/// budget) into `[gx, 1, 1, 0]` (`DISPATCH` at `+0`) and `[verts_per_group, gx, 0, 0]`
/// (`DRAW` at `+16`) clamped to `gx <= max_groups` (`GH #36`), emitting `clamp_after`'s
/// `COMPUTE UAV -> EXECUTE_INDIRECT` buffer barrier together with `reuse_barrier` in a
/// single `ID3D12GraphicsCommandList7::Barrier` call (`NM-4`).
pub(crate) fn expand_tier_b_mesh_args_with_barrier(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    stride: u32,
    verts_per_group: u32,
    max_groups: u32,
    reuse_barrier: D3D12_GLOBAL_BARRIER,
) -> Option<(ID3D12Resource, u64)> {
    let spec = (10, stride, 1);
    validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    let packed = pack_expanded_mesh_indirect_arg(verts_per_group, max_groups)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let (dst, at) = list.indirect_slot(32)?;
    crate::barriers::clamp_before(list, src.0, count.map(|(b, _)| b));
    let recorded = record_clamp_at_with_verts(
        c,
        Some(list),
        &list.list,
        (&dst, at),
        budget,
        src,
        count,
        spec,
        EXPANDED_MESH_INDIRECT | ONE_DIM_MESH,
        packed,
    );
    if !recorded {
        return None;
    }
    list.note_compute_stage();
    list.mark_gpu_clamp_work();
    let pod_only = pod_skip_worker_com(list.id());
    if pod_only && !list.has_unrecorded_barriers() {
        crate::host::frame_compiler::pod_record_enhanced_barriers(
            list.id(),
            pod_queue_id(list),
            &[reuse_barrier],
            &[(
                dst.clone(),
                D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32,
                0,
                u64::MAX,
            )],
        );
    } else {
        if pod_only {
            list.materialize_pod_prefix(
                crate::host::frame_compiler::PodFallbackReason::Indirect,
            );
        }
        // SAFETY: `dst` stays alive for the duration of `Barrier` (held in `indirect_slot`),
        // and both stack barrier structs remain valid through the call. Merging the dst
        // buffer transition and ring-reuse global barrier avoids two back-to-back driver
        // `Barrier()` calls with zero intervening GPU work.
        unsafe {
            let buf_barrier = D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                pResource: std::mem::transmute_copy(&dst),
                Offset: 0,
                Size: u64::MAX,
            };
            let groups = [
                D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: &buf_barrier,
                    },
                },
                D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pGlobalBarriers: &reuse_barrier,
                    },
                },
            ];
            list.list7.Barrier(&groups);
        }
    }
    Some((dst, at))
}

/// Cached immortal 1-argument `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH` command signature
/// (`ByteStride = 16`, `pRootSignature = None`) for Tier-B indirect mesh expansion (`GH #36`).
pub(crate) fn expanded_mesh_dispatch_signature() -> Option<&'static ID3D12CommandSignature> {
    static SIG: std::sync::OnceLock<Option<SendCommandSignature>> = std::sync::OnceLock::new();
    SIG.get_or_init(|| {
        let device = &host()?.device;
        let arg = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0::default(),
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 16,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg,
            NodeMask: 0,
        };
        let mut out: Option<ID3D12CommandSignature> = None;
        // SAFETY: `arg` lives on stack; `pRootSignature = None` as required for pure DISPATCH.
        unsafe {
            device
                .CreateCommandSignature(&desc, None, &mut out)
                .ok()?;
        }
        out.map(SendCommandSignature)
    })
    .as_ref()
    .map(|s| &s.0)
}

/// Pure reference model of `CORNER_MESH_EXPAND` matching `SOURCE` word-for-word.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn rewrite_corner_mesh_record(
    src: [u32; 3],
    verts_per_group: u32,
    max_mesh_1d: u32,
    over_budget: bool,
    one_dim_x: bool,
) -> [u32; 4] {
    if over_budget || src[0] == 0 || src[0] > max_mesh_1d || verts_per_group == 0 {
        return [0, 0, 0, 0];
    }
    let gx = if one_dim_x {
        src[0]
    } else if src[1] == 0 || src[2] == 0 {
        return [0, 0, 0, 0];
    } else {
        src[0]
    };
    [verts_per_group, gx, 0, 0]
}

/// Pure reference model of `CORNER_MESH_EXPAND | CORNER_MESH_NO_BUDGET` matching
/// `SOURCE`'s `has_count & 1280u == 1280u` branch word-for-word.
#[cfg(test)]
pub(crate) fn rewrite_corner_mesh_no_budget_record(
    src: [u32; 3],
    verts_per_group: u32,
    max_mesh_1d: u32,
    one_dim_x: bool,
) -> [u32; 4] {
    const BUDGET: u32 = 1u32 << 29;
    let over_record_cap =
        verts_per_group == 0 || src[0] > (BUDGET / verts_per_group.max(1));
    rewrite_corner_mesh_record(src, verts_per_group, max_mesh_1d, over_record_cap, one_dim_x)
}

/// Records, in `list`, a `cs_5_1` clamp+rewrite pass converting `records` 3-dword mesh
/// records `[gx, gy, gz]` (respecting `count_buf`, `MAX_MESH_1D`, and per-record or
/// per-list budget limits) into 4-dword `D3D12_DRAW_ARGUMENTS`
/// `[verts_per_group, clamped_gx, 0, 0]` (`NM-2c`).
pub(crate) fn expand_corner_mesh_draw(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    stride: u32,
    records: u32,
    verts_per_group: u32,
) -> Option<(ID3D12Resource, u64)> {
    let spec = (10, stride, records);
    validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    if records == 0 || verts_per_group == 0 {
        return None;
    }
    let no_budget = !cfg!(feature = "diagnostics") && corner_indirect_opt_enabled();
    let how = corner_mesh_expand_how(no_budget);
    let c = clamp()?;
    let dst_bytes = u64::from(records).checked_mul(16)?;
    let (dst, at) = list.indirect_slot(dst_bytes)?;
    let budget = if no_budget {
        debug_assert!(!clamp_uses_budget(how));
        note_corner_indirect_no_budget();
        // Neither `SOURCE` (`has_count & 1280u == 1280u`) nor the caller reads or
        // writes `budget` (`u1`) on this path. Bind the live 4B-aligned scratch UAV
        // address instead of calling `list.budget()` to avoid `WriteBufferImmediate`,
        // legacy transitions, and list-close GPU->CPU budget readback copies.
        // SAFETY: `dst` is a live device-local scratch UAV buffer returned by `indirect_slot`.
        unsafe { dst.GetGPUVirtualAddress() }.checked_add(at)?
    } else {
        list.budget()?
    };
    clamp_into_at_with_verts(
        list,
        c,
        (&dst, at),
        budget,
        src,
        count,
        spec,
        how,
        verts_per_group,
    )
    .then_some((dst, at))
}

/// Cached immortal 1-argument `D3D12_INDIRECT_ARGUMENT_TYPE_DRAW` command signature
/// (`ByteStride = 16`, `pRootSignature = None` per D3D12 Error ID 741) for Tier-A
/// Corner Mesh indirect draws (`NM-2c`).
pub(crate) fn corner_mesh_draw_signature() -> Option<&'static ID3D12CommandSignature> {
    static SIG: std::sync::OnceLock<Option<SendCommandSignature>> = std::sync::OnceLock::new();
    SIG.get_or_init(|| {
        let device = &host()?.device;
        let arg = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0::default(),
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 16,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg,
            NodeMask: 0,
        };
        let mut out: Option<ID3D12CommandSignature> = None;
        // SAFETY: `arg` lives on stack; `pRootSignature = None` as required for pure DRAW.
        unsafe {
            device
                .CreateCommandSignature(&desc, None, &mut out)
                .ok()?;
        }
        out.map(SendCommandSignature)
    })
    .as_ref()
    .map(|s| &s.0)
}

/// Whether clamp mode `how` reads or writes the per-`HostList` `budget` UAV (`u1`).
/// Zero-GS `TOPO(19)` rect expansion (`RECT_EXPAND_DRAW | RECT_EXPAND_INDEXED`) and
/// budget-free Tier-A Corner Mesh expansion (`CORNER_MESH_EXPAND | CORNER_MESH_NO_BUDGET`)
/// return before touching `budget`, so skipping `HostList::budget()` eliminates lazy
/// `WriteBufferImmediate` + legacy `ResourceBarrier` + list-close readback copies.
#[inline]
pub(crate) const fn clamp_uses_budget(how: u32) -> bool {
    (how & (RECT_EXPAND_DRAW | RECT_EXPAND_INDEXED)) == 0
        && (how & (CORNER_MESH_EXPAND | CORNER_MESH_NO_BUDGET))
            != (CORNER_MESH_EXPAND | CORNER_MESH_NO_BUDGET)
}

/// Scales a console `TOPO(19)` (`RECTANGLES`) vertex/index count or start offset
/// (3 vertices per rectangle) to a host `TRIANGLELIST` count (6 vertices per
/// rectangle, 2 triangles).
pub(crate) fn expand_rect_vertices(count: u32) -> u32 {
    (count / 3).saturating_mul(6)
}

/// Records, in `list`, a fast zero-GS compute pass that expands `TOPO(19)`
/// indirect `DRAW` (`kind == 0`) or `DRAW_INDEXED` (`kind == 1`) argument
/// records (`3 -> 6` vertices per rectangle) into device-local scratch memory
/// followed by a scoped buffer barrier (`clamp_after`). Returns the scratch
/// buffer, byte offset, and resulting `DRAW` record stride.
pub(crate) fn expand_rect_draw(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    kind: u32,
    stride: u32,
    records: u32,
) -> Option<(ID3D12Resource, u64, u32)> {
    let (how, dst_stride) = match kind {
        0 => (RECT_EXPAND_DRAW, stride),
        1 => (RECT_EXPAND_INDEXED, 16),
        _ => return None,
    };
    let spec = (kind, stride, records);
    validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    if records == 0 {
        return Some((src.0.clone(), src.1, dst_stride));
    }
    let c = clamp()?;
    let dst_bytes = u64::from(dst_stride).checked_mul(u64::from(records))?;
    let (dst, at) = list.indirect_slot(dst_bytes)?;
    debug_assert!(!clamp_uses_budget(how));
    // Neither `SOURCE` (`has_count & 48 != 0`) nor `IndirectClampSplitNode` reads
    // or writes `budget` (`u1`/`g_dst1`) during rect expansion. Bind the live
    // 4B-aligned scratch UAV address instead of calling `list.budget()` so lists
    // that only expand rects avoid `WriteBufferImmediate`, legacy `ResourceBarrier`s,
    // and list-close GPU->CPU budget readback copies.
    // SAFETY: `dst` is a live device-local scratch UAV buffer returned by `indirect_slot`.
    let unused_budget = unsafe { dst.GetGPUVirtualAddress() }.checked_add(at)?;
    clamp_into_at(list, c, (&dst, at), unused_budget, src, count, spec, how)
        .then_some((dst, at, dst_stride))
}

/// Why an indirect dispatch of a program with a group base is executed as
/// the title made it, not in parts ([`bounded`]): what keeps its record at
/// or below [`PART`] groups in x at every render size the layer gives (at
/// most 3840x2160: 240 x 136 tiles of 16 pixels), or that nothing read
/// says it can pass them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The CPU writes the count and caps it: the batch cull's blocks
    /// (at most 17 and 1,024).
    Cpu = 0,
    /// The writer adds a fixed amount once per group of a dispatch of its
    /// own (the classified gathers, at most 9,180 at 2160p; the
    /// reconstruction, 1,170 at 1080p; the water simulation, 1,024).
    Writer = 1,
    /// The writer adds once per 16x16 tile of the screen (at most 32,640).
    Screen = 2,
    /// No bound is read for it, and nothing read says its record can pass
    /// the limit (it is not one of [`OVER`]); a diagnostics build checks
    /// every such record ([`record_check`]).
    Unread = 3,
}

/// The programs whose indirect dispatches can pass [`PART`] groups in x
/// ([`bound_split`]), paired with how their bound scales with resolution
/// (Atlas Loom C53). By hash, in order.
const OVER: &[(&str, OverKind)] = &[
    ("002e93a6cc2aa355", OverKind::ByContent),          // TraceShadowRays_Half: by content (W15B-2, 72-kittygasm-mogasmic 1714fc3)
    ("07c93bfb77fecebb", OverKind::ByContent),          // TraceShadowRays_Full: by content (W15B-2, 72-kittygasm-mogasmic 1714fc3)
    ("08e50a381bf0a55d", OverKind::ByContent),          // Ray-list dispatch split >65,535 groups (NS3-1.2 / W20A-2)
    ("0e64f14fae060d04", OverKind::ByContent),          // TraceShadowRays_Quarter: by content (W15B-2, 72-kittygasm-mogasmic 1714fc3)
    ("0ea6fac38d096770", OverKind::ByContent),          // DenoiseShadowMaskLDSPacked: by content
    ("0f303afc7d91c03a", OverKind::ByContent),          // TrailMapBlitBlurCombineFade: 65,536 groups during world entry
    ("1a90e86251be0059", OverKind::ByContent),          // IndirectApplyDiffusionInScattering: 130,680 at 2160p (W14A-3, 02-larpcity #426)
    ("1f1fbd86759b3da2", OverKind::Tile8x8),            // ProjDecalReduceClassification_Scalarized: 129,600 at 2160p
    ("2dc364df5d3278b8", OverKind::FinalGather16x16x8), // FinalGather_0_1_1_0: 115,200 at 1440p
    ("34992f2b65a789a5", OverKind::Tile8x8),            // TemporalResolve1_Alpha: 129,600 at 2160p
    ("3592426e3e9142d8", OverKind::ByContent),          // Primary_GatherVBuffer_WithFar ray-list split (NS3-1.2 / W20A-2)
    ("4e816e1ef600ddcf", OverKind::ByContent),          // TraceShadowRays_Fullres: by content (W15B-2, 72-kittygasm-mogasmic 1714fc3)
    ("559d9f0184e15fe3", OverKind::ByContent),          // TraceShadowRays_Checkerboard: by content
    ("71883e40620a567a", OverKind::Tile8x8),            // TemporalResolve2_Opaque_FrameStatistics: 129,600 at 2160p
    ("731a39171b568298", OverKind::ByContent),          // IndirectApplyDiffusionInScattering_HeatHaze: 130,680 at 2160p (W14A-3, 02-larpcity #426)
    ("8e5d070d8d4793ea", OverKind::ByContent),          // Ray-list dispatch split >65,535 groups (NS3-1.2 / W20A-2)
    ("940c2635dc1312f4", OverKind::FinalGather16x16x8), // FinalGather_1_1_1_0: 115,200 at 1440p
    ("96ccb14ef981fd85", OverKind::ByContent),          // TraceShadowRays_Eighth: by content (W15B-2, 72-kittygasm-mogasmic 1714fc3)
    ("a41f0b553a07e79d", OverKind::ByContent),          // Ray-list dispatch split >65,535 groups (NS3-1.2 / W20A-2)
    ("a74a0746279f960d", OverKind::ByContent),          // Ray-list dispatch split >65,535 groups (NS3-1.2 / W20A-2)
    ("a7ea75e2653e54d1", OverKind::ByContent),          // DenoiseShadowMaskLDS: by content (W15B-2, 72-kittygasm-mogasmic 1714fc3)
    ("aeb93e0888250bd3", OverKind::ByContent),          // Primary_GatherVBuffer ray-list split (NS3-1.2 / W20A-2)
    ("b1eb5db361c10621", OverKind::ByContent),          // DenoiseShadowMaskPoissonDisc: by content (W15B-2, 72-kittygasm-mogasmic 1714fc3)
    ("b96880482a17f632", OverKind::Tile8x8),            // ProjDecalReduceClassification_Vectorized
    ("c4183d3cbee28e8e", OverKind::Tile8x8),            // ProjDecalResolve_Vectorized
    ("cad2edef5ecea3ba", OverKind::Tile8x8),            // Transmission: 129,600 at 2160p
    ("dbdbf36298727135", OverKind::ByContent),          // TraceShadowRays_FullAdaptive: by content (W15B-2, 72-kittygasm-mogasmic 1714fc3)
    ("e4a9f58e3acfcf7b", OverKind::Tile8x8),            // ProjDecalResolve_Scalarized
];

/// The programs whose record's bound is read ([`Bound`]), by hash, in
/// order.
const BOUNDED: &[(&str, Bound)] = &[
    ("0184869d6e47e5fa", Bound::Writer), // Gather_Classified_8
    ("037ba4fa5aecbf89", Bound::Writer), // Gather_Classified_15
    ("06796b9a23b4a7b1", Bound::Writer), // GatherRaymarchedLocalLightsClassified13
    ("0a4eca09cad151c0", Bound::Writer), // Gather_Classified_31
    ("0d6e8ac93ccea91b", Bound::Writer), // GatherRaymarchedLocalLightsClassified6
    ("13f18b271bfdaca6", Bound::Writer), // GatherRaymarchedLocalLightsClassified28
    ("1ac5f63486c4698b", Bound::Writer), // GatherRaymarchedLocalLightsClassified30
    ("20ab5ea44cad8dca", Bound::Writer), // GatherRaymarchedLocalLightsClassified3
    ("26cf79a814c4a7c8", Bound::Writer), // Gather_Classified_25
    ("2854b7f2e22168ed", Bound::Screen), // NearPlaneTileClassificationSingleRender_UseEarlyOut
    ("2862e80ae0bfbd1f", Bound::Writer), // Gather_Classified_5
    ("2d1a812e23c2b70f", Bound::Writer), // GatherRaymarchedLocalLightsClassified11
    ("2dc1a06791036e46", Bound::Writer), // GatherRaymarchedLocalLightsClassified8
    ("374e035a642e7955", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    ("38c735dff962d023", Bound::Writer), // Sweep
    ("3b471c122be79b3e", Bound::Cpu), // BatchCullMeshlets
    ("481d8caa494c661c", Bound::Writer), // Gather_Classified_22
    ("4a88a9732b2f30c4", Bound::Writer), // GatherRaymarchedLocalLightsClassified10
    ("4c97c2ac777ebc3c", Bound::Writer), // GatherRaymarchedLocalLightsClassified5
    ("4c9cd93d98b9347f", Bound::Writer), // GatherRaymarchedLocalLightsClassified15
    ("4fed4bf6248dbea2", Bound::Writer), // GatherRaymarchedLocalLightsClassified29
    ("542917a7b1af4dcd", Bound::Writer), // GatherRaymarchedLocalLightsClassified21
    ("5b919f378a79b1a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified19
    ("5d31643ffcd84085", Bound::Writer), // Gather_Classified_27
    ("5d6ccbb896943e8f", Bound::Screen), // NearPlaneTileClassificationSingleRender
    ("5e197ce95da2d6ad", Bound::Writer), // GatherRaymarchedLocalLightsClassified22
    ("63381c3250b287fa", Bound::Screen), // SpatialFilter_Std
    ("6697dff15287e544", Bound::Writer), // GatherRaymarchedLocalLightsClassified16
    ("6f47c21364591991", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck
    ("7398df71d31fc190", Bound::Writer), // GatherRaymarchedLocalLightsClassified4
    ("756fa3f4e4b4e935", Bound::Writer), // Gather_Classified_29
    ("764ca63daec9c616", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows
    ("776d835da5ffa646", Bound::Writer), // Gather_Classified_18
    ("782e8e19cfa21ce1", Bound::Writer), // GatherRaymarchedLocalLightsClassified12
    ("7a071f906f98311b", Bound::Writer), // GatherRaymarchedLocalLightsClassified20
    ("7c1419b5888b6d38", Bound::Writer), // Gather_Classified_4
    ("7cd148448c6f5f5e", Bound::Screen), // ClearTileSingleRender
    ("84eafa50504bc9ef", Bound::Writer), // Gather_Classified_16
    ("85f8e9aba7fde2a6", Bound::Writer), // Gather_Classified_20
    ("87df99711607dd60", Bound::Writer), // Gather_Classified_19
    ("8a7b68076089f7a8", Bound::Writer), // Gather_Classified_17
    ("8bbcbda6008eaa37", Bound::Writer), // Gather_Classified_2
    ("8d0899ce5fcf72a7", Bound::Writer), // GatherRaymarchedLocalLightsClassified9
    ("90f66a7ce8cd6085", Bound::Writer), // Gather_Classified_7
    ("9146291b38ea9ce1", Bound::Cpu), // BatchCullInitArgs
    ("915ed81ea580a276", Bound::Writer), // Gather_Classified_3
    ("919bafe017d59512", Bound::Writer), // Gather_Classified_11
    ("95233550c259a69e", Bound::Writer), // GatherRaymarchedLocalLightsClassified31
    ("962a7cfc5520cf4f", Bound::Writer), // GatherRaymarchedLocalLightsClassified7
    ("982f3cccd5c04294", Bound::Writer), // ReconstructRaymarchClassifiedNoAlpha
    ("9c15f00bc28065f6", Bound::Writer), // GatherRaymarchedLocalLightsClassified0
    ("9c6637ef8c1f1d96", Bound::Writer), // Gather_Classified_13
    ("a76402b7158613cf", Bound::Writer), // Gather_Classified_23
    ("a9983f75e1e974a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified14
    ("aa1b3f9d32f16240", Bound::Screen), // FillTileSingleRender
    ("ab8bd5a9904baf76", Bound::Writer), // GatherRaymarchedLocalLightsClassified2
    ("b3077d23eaff71b8", Bound::Writer), // Gather_Classified_14
    ("b461734931c923ed", Bound::Writer), // GatherRaymarchedLocalLightsClassified18
    ("b4939788e50c1ed7", Bound::Writer), // Gather_Classified_12
    ("b90ad53ea8b086b0", Bound::Writer), // GatherRaymarchedLocalLightsClassified26
    ("bba90b2f0ff2eada", Bound::Writer), // Gather_Classified_9
    ("bc6ca78d5425c179", Bound::Writer), // Gather_Classified_1
    ("c33149466b5352ed", Bound::Writer), // Gather_Classified_28
    ("c5c4a7e31b5aa399", Bound::Writer), // GatherRaymarchedLocalLightsClassified27
    ("c7feccae4e01e454", Bound::Writer), // Gather_Classified_0
    ("ce30cb330ef34306", Bound::Writer), // Gather_Classified_10
    ("d1934235b4c1a802", Bound::Writer), // GatherRaymarchedLocalLightsClassified17
    ("d6328cc01ebc6026", Bound::Screen), // FillTileSingleRender_BoundsCheck
    ("d650520811a54b13", Bound::Screen), // ClearTileSingleRender_BoundsCheck
    ("d9978c76c746d809", Bound::Writer), // ReconstructRaymarchClassifiedFull
    ("dafaedf3b3cf3c09", Bound::Writer), // GatherRaymarchedLocalLightsClassified1
    ("db18772fff8e2c62", Bound::Writer), // Gather_Classified_21
    ("dd1a1a8167ae636e", Bound::Writer), // Gather_Classified_24
    ("df3aef23e6df0b24", Bound::Writer), // Gather_Classified_6
    ("e1efefa86dc88889", Bound::Writer), // ComputeTimestep
    ("e5008781a83e9e6d", Bound::Writer), // Gather_Classified_26
    ("e510f34f4e2abadb", Bound::Writer), // GatherRaymarchedLocalLightsClassified23
    ("e71c92f2a86c8760", Bound::Writer), // GatherRaymarchedLocalLightsClassified24
    ("e8dae012dd07a9ba", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows_Prev
    ("ede59e0c382bd4d9", Bound::Writer), // Gather_Classified_30
    ("fb251bdc3c450bd3", Bound::Writer), // GatherRaymarchedLocalLightsClassified25
    ("fc5e66f8f873d3bb", Bound::Cpu), // BatchCullMeshlets_Prev
    ("ff6fdf23ce0b9048", Bound::Screen), // SpatialFilter
];

/// Additional SR and RTGI programs whose indirect dispatches can pass [`PART`]
/// groups in x only when GI Ultra (Q3) runs full-resolution stochastic
/// reflections (4x tile count vs Q0-Q2 half-res) or 8 px ScreenProbes at
/// 1440p and up. Gated by [`Q3_SPLIT`] so Q0-Q2 pays zero extra clamp passes
/// or global barriers (`DropItLikeItsHot` PR #282 / sov87). By hash, in order.
const OVER_Q3: &[&str] = &[
    "03e3e26783a5799b", // CS_RayBudgeting_Cull_RayBinning (Q3 full-res SR)
    "0873f80dd84a3c5c", // CS_RaytraceShadows_Mixed: 116,177 at 2160p GI Ultra (W14A-3, 37-legend 1fcedc3)
    "09a73f5bcb3ee2e8", // CS_RayBudgeting_Fill: 80,172 at 2160p GI Ultra (W14A-3, 37-legend 1fcedc3)
    "4031c6c05fa7ec48", // CS_TemporalResolveOpaque_FrameStatistics: 80,172 at 2160p GI Ultra (W14A-3, 37-legend 1fcedc3)
    "63381c3250b287fa", // SpatialFilter_Std (4x larger at Q3 full-res SR)
    "6d7fe7745ab9c6d8", // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar (Q3 full-res SR)
    "7168dd781ca7efb9", // CS_RayPrePass_Opaque_SSR (Q3 full-res SR)
    "d2b169b82f67ec5b", // CS_RayPrePass_Alpha (Q3 full-res SR)
    "dd411d22d78b3625", // CS_GenerateRayBins (Q3 full-res SR)
    "f22a76fcb967ee59", // ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar (8px/Q3)
    "f41afb810c1e29c6", // CS_GenerateShaderBins_Tiled: 160,344 at 2160p, 66,360 at 1440p GI Ultra (W14A-3, 37-legend 1fcedc3)
    "ff6fdf23ce0b9048", // SpatialFilter (4x larger at Q3 full-res SR)
];

/// Armed by `larp_hle::rt_clarity` while GI Ultra (Q3) full-res SR is active.
static Q3_SPLIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enables or disables indirect dispatch splitting for [`OVER_Q3`].
pub(crate) fn set_q3_split(on: bool) {
    Q3_SPLIT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`OVER_Q3`] is split now.
pub(crate) fn q3_split() -> bool {
    Q3_SPLIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Precomputed static classification of a shader hash for [`bounded`], stored on
/// immutable `HostPipeline` so `State::execute_indirect` never runs `&str` binary
/// searches across `OVER`/`OVER_Q3`/`BOUNDED` (~25M/run).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BoundClass {
    Over(OverKind),
    OverIfQ3(Option<Bound>),
    Bounded(Bound),
    Unread,
}

impl BoundClass {
    pub(crate) fn classify(hash: &str) -> Self {
        if let Ok(idx) = OVER.binary_search_by_key(&hash, |&(h, _)| h) {
            return Self::Over(OVER[idx].1);
        }
        let bounded = BOUNDED.binary_search_by(|(h, _)| (*h).cmp(hash)).ok().map(|i| BOUNDED[i].1);
        if OVER_Q3.binary_search(&hash).is_ok() {
            return Self::OverIfQ3(bounded);
        }
        match bounded {
            Some(b) => Self::Bounded(b),
            None => Self::Unread,
        }
    }

    /// Resolves `(exempt_bound, split_part_count)` for an indirect dispatch at the
    /// live output resolution. When `exempt_bound` is `Some(_)`, the dispatch is
    /// guaranteed `<= PART` groups and runs directly with zero clamp/split.
    #[inline(always)]
    pub(crate) fn resolve_with_parts(self) -> (Option<Bound>, u32) {
        if let Self::Bounded(b) = self {
            return (Some(b), 1);
        }
        let hw_limit = crate::hostcaps::max_1d_dispatch_size().max(PART);
        let hw_covers_all = u64::from(hw_limit) >= u64::from(SPLIT) * u64::from(PART);
        match self {
            Self::Bounded(b) => (Some(b), 1),
            Self::Over(kind) => {
                if hw_covers_all {
                    return (Some(Bound::Screen), 1);
                }
                if !smart_split() {
                    return (None, split_parts());
                }
                let (w, h) = output_dimensions();
                // Account for super-sampling (>1.0 scale) if active; never shrink below output size.
                let scale = crate::dlss::effective_scale();
                let (ew, eh) = if scale > 1.0 && w != 0 && h != 0 {
                    (
                        (f64::from(w) * f64::from(scale)).ceil() as u32,
                        (f64::from(h) * f64::from(scale)).ceil() as u32,
                    )
                } else {
                    (w, h)
                };
                let n = split_parts_for_limit(kind, ew, eh, hw_limit);
                if n <= 1 {
                    (Some(Bound::Screen), 1)
                } else {
                    (None, n)
                }
            }
            Self::OverIfQ3(fallback) => {
                if hw_covers_all {
                    return (Some(Bound::Screen), 1);
                }
                if q3_split() || big_render() {
                    (None, split_parts())
                } else if let Some(b) = fallback {
                    (Some(b), 1)
                } else if split_unread() {
                    (None, split_parts())
                } else {
                    (Some(Bound::Unread), 1)
                }
            }
            Self::Unread => {
                if hw_covers_all || !split_unread() {
                    (Some(Bound::Unread), 1)
                } else {
                    (None, split_parts())
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn resolve(self) -> Option<Bound> {
        self.resolve_with_parts().0
    }
}

#[cfg(test)]
fn bounded_at(hash: &str, q3: bool, big: bool, unread_split: bool) -> Option<Bound> {
    if OVER.binary_search_by_key(&hash, |&(h, _)| h).is_ok()
        || ((q3 || big) && OVER_Q3.binary_search(&hash).is_ok())
    {
        return None;
    }
    match BOUNDED.binary_search_by(|(h, _)| (*h).cmp(hash)) {
        Ok(i) => Some(BOUNDED[i].1),
        Err(_) => (!unread_split).then_some(Bound::Unread),
    }
}

/// Whether an indirect dispatch of program `hash` is executed as the title
/// made it, and why: every program but those of [`OVER`] (and [`OVER_Q3`]
/// when GI Ultra full-res SR is active), plus unread programs when rendering
/// above [`BIG_RENDER`] effective pixels (`big_render()`).
#[allow(dead_code)]
pub(crate) fn bounded(hash: &str) -> Option<Bound> {
    BoundClass::classify(hash).resolve()
}

/// Diagnostics: in `list`, before the execution of the record at `src` of a
/// program [`bounded`] exempts, one group of the clamp's pipeline that reads
/// the record and notes in the list's budget words whether a dimension
/// passes [`PART`] (word 7) and the largest x (word 8). It writes no record
/// and charges no budget: no barrier after it. The title's barrier that
/// orders the clamp's read of a record (`crate::barriers` `Read::widen`)
/// orders it. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). False, with nothing recorded, if the
/// record or the clamp is not there.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(list: &HostList, (src, src_offset): (&ID3D12Resource, u64), tag: u32) -> bool {
    let Some(bytes) = validate_layout((2, 12, 1), src_offset, None) else { return false };
    let (Some(c), Some(budget)) = (clamp(), list.budget()) else { return false };
    // SAFETY: a live D3D12 buffer resource.
    let base = unsafe { src.GetGPUVirtualAddress() };
    let Some((src_gpu, args_offset)) = resolve_clamp_va_window(base, src_offset, bytes) else {
        return false;
    };
    if !budget.is_multiple_of(4) {
        return false;
    }
    list.note_op(|| "check (ours, the group counts of a record executed as made by its count's bound)".to_owned());
    crate::barriers::clamp_before(list, src, None);
    let constants = [2u32, 12, 1, args_offset, CHECK, tag, 0];
    let pso = select_pipeline(1, &c.pso, c.single.as_ref());
    let pod_only = pod_skip_worker_com(list.id());
    if crate::host::frame_compiler::enabled() {
        let id = list.id();
        let q = pod_queue_id(list);
        crate::host::frame_compiler::pod_record_root_sig(id, q, true, &c.root);
        crate::host::frame_compiler::pod_record_pso(id, q, pso);
        crate::host::frame_compiler::pod_record_bind_table(
            id,
            q,
            crate::host::frame_compiler::BIND_CMP_UAV,
            4,
            budget,
        );
        crate::host::frame_compiler::pod_record_root_constants(id, q, true, 0, 0, &constants);
        crate::host::frame_compiler::pod_record_bind_table(
            id,
            q,
            crate::host::frame_compiler::BIND_CMP_SRV,
            1,
            src_gpu,
        );
        crate::host::frame_compiler::pod_record_bind_table(
            id,
            q,
            crate::host::frame_compiler::BIND_CMP_SRV,
            2,
            src_gpu,
        );
        crate::host::frame_compiler::pod_record_bind_table(
            id,
            q,
            crate::host::frame_compiler::BIND_CMP_UAV,
            3,
            budget,
        );
        pod_record_dispatch_op(id, q, 1, 1, 1);
    }
    if !pod_only {
        // SAFETY: an open list; our root signature and pipeline; the record's
        // buffer and the list's budget words, live. Nothing is written but the
        // budget's words 7 and 8, by atomics.
        unsafe {
            let l = &list.list;
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(pso);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.SetComputeRoot32BitConstants(0, 7, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, src_gpu);
            // Not written in the check mode.
            l.SetComputeRootUnorderedAccessView(3, budget);
            l.Dispatch(1, 1, 1);
        }
    }
    true
}

/// Diagnostics, from the budget words of a list's last run (word 7: exempt
/// records that asked more than [`PART`] groups in a dimension; word 8: the
/// largest x one asked; word 9: the tag of a program one of them was of,
/// its hash's first eight digits), since the last report.
#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The clamp into `list`'s scratch buffer `dst` from `at` bytes on, a place
/// no earlier clamp of the recording wrote (`HostList::indirect_slot`):
/// the scratch stays common, nothing orders the clamp's write after earlier
/// work (the title's barrier, widened, orders the record it reads), and one
/// global barrier orders it before the fetch.
/// Whether `IndirectClampSplitNode` inside D3D12 Work Graphs 1.0 supports `how`
/// (all clamp/split/rect-expand modes; diagnostic check bit 3 falls back to `Clamp` CS).
#[inline]
pub(crate) const fn workgraph_clamp_eligible(how: u32) -> bool {
    (how & (8 | CORNER_MESH_EXPAND | EXPANDED_MESH_INDIRECT)) == 0
}

#[allow(clippy::too_many_arguments)]
fn clamp_into_at(
    list: &HostList,
    c: &Clamp,
    dst: (&ID3D12Resource, u64),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
) -> bool {
    clamp_into_at_with_verts(list, c, dst, budget, src, count, spec, how, 0)
}

#[allow(clippy::too_many_arguments)]
fn clamp_into_at_with_verts(
    list: &HostList,
    c: &Clamp,
    (dst, at): (&ID3D12Resource, u64),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
    verts_per_group: u32,
) -> bool {
    crate::barriers::clamp_before(list, src.0, count.map(|(b, _)| b));
    let recorded = record_clamp_at_with_verts(
        c,
        Some(list),
        &list.list,
        (dst, at),
        budget,
        src,
        count,
        spec,
        how,
        verts_per_group,
    );
    if recorded {
        list.note_compute_stage();
        crate::barriers::clamp_after(list, dst);
    }
    recorded
}

/// Computes the output scratch byte span written by `record_clamp_at` for
/// clamp mode `how` (`IN_PARTS`, `RECT_EXPAND_INDEXED`, `CORNER_MESH_EXPAND`, or in-stride copy).
#[inline]
fn clamp_dst_bytes(how: u32, src_bytes: u64, records: u32) -> Option<u64> {
    if (how & EXPANDED_MESH_INDIRECT) != 0 {
        Some(32)
    } else if (how & IN_PARTS) != 0 {
        u64::from(records).checked_mul(u64::from(SPLIT) * PART_BYTES)
    } else if (how & (RECT_EXPAND_INDEXED | CORNER_MESH_EXPAND)) != 0 {
        u64::from(records).checked_mul(16)
    } else {
        Some(src_bytes)
    }
}

/// Resolves `(gpu_base, byte_offset_u32)` for a 4-byte-aligned indirect clamp
/// source or count GPU VA window, rejecting zero bases, misaligned addresses,
/// and any `u64` address wrap across `[base + offset, base + offset + bytes)`
/// (`W12A-12`, `18-larpcity-neo 61e20ca`, `#154`, `Assaf112`, GPL-3.0-or-later).
#[inline]
fn resolve_clamp_va_window(base: u64, offset: u64, bytes: u64) -> Option<(u64, u32)> {
    if base == 0 || !base.is_multiple_of(4) || !offset.is_multiple_of(4) {
        return None;
    }
    let abs_start = base.checked_add(offset)?;
    abs_start.checked_add(bytes)?;
    match offset.checked_add(bytes).filter(|&end| end <= u64::from(u32::MAX)) {
        Some(_) => Some((base, offset as u32)),
        None => Some((abs_start, 0)),
    }
}

/// Resolves the 4-byte-aligned destination GPU VA `dst_base + dst_at` for
/// `record_clamp_at`, rejecting zero bases, misalignment, and any `u64` wrap
/// across `[dst_base + dst_at, dst_base + dst_at + dst_bytes)` (`W12A-12`).
#[inline]
fn resolve_clamp_dst_va(dst_base: u64, dst_at: u64, dst_bytes: u64) -> Option<u64> {
    if dst_base == 0 || !dst_base.is_multiple_of(4) || !dst_at.is_multiple_of(4) {
        return None;
    }
    let dst_gpu = dst_base.checked_add(dst_at)?;
    dst_gpu.checked_add(dst_bytes)?;
    Some(dst_gpu)
}

/// Records the clamp, the records written from `dst_at` bytes into `dst`,
/// with no barrier and no transition ([`record_passes`]). `how`:
/// [`IN_PARTS`], one dispatch in parts ([`bound_split`]); 0, not. False,
/// with nothing recorded, if the layout or the addresses do not fit the
/// clamp.
#[allow(clippy::too_many_arguments)]
fn record_clamp_at_with_verts(
    c: &Clamp,
    host_list: Option<&HostList>,
    l: &ID3D12GraphicsCommandList,
    (dst, dst_at): (&ID3D12Resource, u64),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
    verts_per_group: u32,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    let Some(dst_bytes) = clamp_dst_bytes(how, bytes, records) else {
        return false;
    };
    if !budget.is_multiple_of(4) {
        return false;
    }
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_base) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    let Some(dst_gpu) = resolve_clamp_dst_va(dst_base, dst_at, dst_bytes) else {
        return false;
    };
    let Some((src_gpu, args_offset)) = resolve_clamp_va_window(src_base, src_offset, bytes) else {
        return false;
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            let Some((gpu, c_off)) = resolve_clamp_va_window(base, off, 4) else {
                return false;
            };
            (gpu, 1u32, c_off)
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let pod_only_clamp = host_list.is_some_and(|hl| pod_skip_worker_com(hl.id()));
    if records > 0
        && !pod_only_clamp
        && workgraph_clamp_eligible(how)
        && crate::host::workgraphs::ready()
        && let Some(hl) = host_list
        && crate::host::workgraphs::dispatch_indirect_clamp(
            hl,
            kind,
            stride,
            records,
            args_offset,
            has_count | how,
            count_offset,
            crate::hostcaps::max_1d_dispatch_size().max(PART),
            src_gpu,
            count_gpu,
            dst_gpu,
            budget,
        )
    {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
        return true;
    }
    let constants = [kind, stride, records, args_offset, has_count | how, count_offset, verts_per_group];
    record_passes(c, l, budget, &[(src_gpu, count_gpu, dst_gpu, constants, records)], host_list);
    true
}

/// One pass of the clamp: the source, count (or table) and destination
/// GPU addresses, its constants, and its records.
type Pass = (u64, u64, u64, [u32; 7], u32);

/// Records `passes` into `l`, the passes alone (the caller orders them,
/// [`clamp_into_at`]). When `pod_host` is in `PodOnly` mode, records the
/// exact compute clamp ops into POD and skips native COM calls.
fn record_passes(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    budget: u64,
    passes: &[Pass],
    pod_host: Option<&HostList>,
) {
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    let pod_only = pod_host.is_some_and(|hl| pod_skip_worker_com(hl.id()));
    if let Some(hl) = pod_host
        && pod_only
    {
        let id = hl.id();
        let q = pod_queue_id(hl);
        let mut bound = false;
        for &(src_gpu, count_gpu, dst_gpu, constants, records) in passes {
            if records == 0 {
                continue;
            }
            if !bound {
                crate::host::frame_compiler::pod_record_root_sig(id, q, true, &c.root);
                crate::host::frame_compiler::pod_record_bind_table(
                    id,
                    q,
                    crate::host::frame_compiler::BIND_CMP_UAV,
                    4,
                    budget,
                );
                bound = true;
            }
            let pso = select_pipeline(records, &c.pso, c.single.as_ref());
            crate::host::frame_compiler::pod_record_pso(id, q, pso);
            crate::host::frame_compiler::pod_record_root_constants(id, q, true, 0, 0, &constants);
            crate::host::frame_compiler::pod_record_bind_table(
                id,
                q,
                crate::host::frame_compiler::BIND_CMP_SRV,
                1,
                src_gpu,
            );
            crate::host::frame_compiler::pod_record_bind_table(
                id,
                q,
                crate::host::frame_compiler::BIND_CMP_SRV,
                2,
                count_gpu,
            );
            crate::host::frame_compiler::pod_record_bind_table(
                id,
                q,
                crate::host::frame_compiler::BIND_CMP_UAV,
                3,
                dst_gpu,
            );
            pod_record_dispatch_op(id, q, records.div_ceil(64), 1, 1);
        }
        return;
    }
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion, and the
    // scratch destination stays `COMMON`, as the host copies do.
    unsafe {
        let mut bound = false;
        for &(src_gpu, count_gpu, dst_gpu, constants, records) in passes {
            if records == 0 {
                continue;
            }
            if !bound {
                l.SetComputeRootSignature(&c.root);
                l.SetComputeRootUnorderedAccessView(4, budget);
                bound = true;
            }
            l.SetPipelineState(select_pipeline(records, &c.pso, c.single.as_ref()));
            l.SetComputeRoot32BitConstants(0, 7, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
    }
}

// ============================================================================
// Phase 18B: Prelude-Hoisted Zero-Switch Multi-Draw ExecuteIndirect (MDEI)
// ============================================================================

/// Default ON (`LARP_MDEI=0` disables): compacts consecutive same-PSO
/// `ExecuteIndirect(max=1)` calls that vary only in root constants (`b0`) and/or
/// Root SRVs (`t2`/`t3`) into batched root-argument `ExecuteIndirect(N)` calls,
/// hoisting the GPU argument gather into `Host::submit`'s coalesced prelude so
/// zero Graphics<->Compute context switches occur inside render passes.
#[inline(always)]
pub(crate) fn mdei_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = !std::env::var("LARP_MDEI").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            tracing::info!(
                on,
                min_run = mdei_min_run(),
                compute = mdei_compute_enabled(),
                "indirect: prelude-hoisted Multi-Draw ExecuteIndirect compaction (LARP_MDEI)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// Minimum consecutive eligible indirect calls before emitting a batched MDEI
/// command signature (`LARP_MDEI_MIN_RUN`, default `4`, clamped `2..=64`).
#[inline]
pub(crate) fn mdei_min_run() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("LARP_MDEI_MIN_RUN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(2, 64)
    })
}

/// Minimum consecutive eligible direct draws (`DrawInstanced`/`DrawIndexedInstanced`)
/// before emitting a zero-prelude ReBAR Direct MDEI `ExecuteIndirect(N)` batch
/// (`LARP_MDEI_DIRECT_MIN_RUN`, default `2`, clamped `2..=64`).
#[inline]
pub(crate) fn mdei_direct_min_run() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("LARP_MDEI_DIRECT_MIN_RUN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(2, 64)
    })
}

/// Whether `DISPATCH` indirect runs are also compacted by MDEI (`LARP_MDEI_COMPUTE`,
/// Stage 3.2 default ON; `0`/`off`/`false`/`no` disables).
#[inline(always)]
pub(crate) fn mdei_compute_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = true;
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

#[inline]
fn parse_bool_default_off(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// Whether native `DISPATCH_MESH` MDEI is opted in on AMD GPUs (`LARP_AMD_MESH_MDEI`,
/// default OFF; `1|on|true|yes` enables for live testing on RDNA).
#[inline(always)]
pub(crate) fn amd_mesh_mdei_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = parse_bool_default_off(std::env::var("LARP_AMD_MESH_MDEI").ok().as_deref());
            tracing::info!(
                on,
                "indirect: native mesh MDEI on AMD (LARP_AMD_MESH_MDEI, Cycle 12 default OFF)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// Stage 0 counter for native mesh MDEI candidates gated off on AMD when
/// `LARP_AMD_MESH_MDEI` is unset/false.
static AMD_MESH_MDEI_GATED_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Records one native mesh MDEI batch gated off on AMD, logging once on hit #1.
#[inline(always)]
pub(crate) fn note_amd_mesh_mdei_gated() {
    let prev = AMD_MESH_MDEI_GATED_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if prev == 0 {
        amd_mesh_mdei_gated_log_once();
    }
}

#[cold]
#[inline(never)]
fn amd_mesh_mdei_gated_log_once() {
    tracing::info!(
        amd_mesh_mdei_gated = 1u64,
        "indirect: amd_mesh_mdei_gated skipped native mesh MDEI batch on AMD (set LARP_AMD_MESH_MDEI=1 to opt in)"
    );
}

/// `V3-4.2` / `NS3-3.2`: In-line mid-list `gather_cs` mode (`LARP_MDEI_INLINE`):
/// - `0` / `off` (DEFAULT): Pure prelude-hoisted MDEI + range-exact `written_ranges`
///   + `IBV`/`VBV`/`CBV`/`UAV`/`SRV`/`CONSTANT` signatures. Profile-first 4-Bucket
///   triage on RTX 3080 Ti `1440p` proved mid-list `gather_cs` + 2 buffer barriers
///   causes `-3.6 FPS` (`all`: 73 Gfx<->Compute WFI drains/f) and `-1.0 FPS` (`compute`:
///   drains concurrent compute wave overlap), whereas pure prelude-hoisted holds
///   `36.9 FPS` with `Pan 0.1% +3.1 FPS` and `-161 MiB` VRAM.
///   Cross-GPU confirmation (`gtx1080-lead`, Pascal): `LARP_MDEI_INLINE=compute` is
///   Bucket 4 (`96.0%` / `6.40M` wasted `n == 1` `icmp` solo runs, `1.4%` `inline_draws`,
///   `CT sum_mean +1.55 ms` worse, `table_roll_breaks 0->20`) — DO NOT promote!
/// - `compute`: Opt-in Compute-only (`DISPATCH`) in-line gather (Bucket 4).
/// - `all` / `1` / `on`: Opt-in Graphics + Compute in-line gather.
#[inline(always)]
pub(crate) fn mdei_inline_mode() -> u8 {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s - 1;
    }
    #[cold]
    #[inline(never)]
    fn init() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| {
            let mode = match std::env::var("LARP_MDEI_INLINE")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("compute" | "cs") => 1u8,
                Some("1" | "all" | "on" | "true" | "yes") => 2u8,
                _ => 0u8, // default: off (pure prelude-hoisted; zero mid-list WFI drains!)
            };
            tracing::info!(
                mode = match mode { 0 => "off", 1 => "compute", _ => "all" },
                gfx_min = mdei_inline_min_run(),
                compute_min = mdei_inline_compute_min_run(),
                "indirect: in-line mid-list Mega-MDEI gather + IBV/VBV/CBV/UAV signatures (LARP_MDEI_INLINE)"
            );
            mode
        });
        STATE.store(mode + 1, Relaxed);
        mode
    }
    init()
}

/// Returns whether in-line mid-list `gather_cs` is allowed for `is_compute`.
#[inline(always)]
pub(crate) fn mdei_inline_allowed(is_compute: bool) -> bool {
    match mdei_inline_mode() {
        0 => false,
        1 => is_compute,
        _ => true,
    }
}

/// Minimum run length for Graphics in-line mid-list MDEI (`LARP_MDEI_INLINE_MIN_RUN`,
/// default `16`, amortizing Gfx<->Compute switch + scoped barriers when opted in via `=all`).
#[inline]
pub(crate) fn mdei_inline_min_run() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("LARP_MDEI_INLINE_MIN_RUN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16)
            .clamp(2, 64)
    })
}

/// Minimum run length for Compute in-line mid-list MDEI (`LARP_MDEI_INLINE_COMPUTE_MIN_RUN`,
/// default `8`, zero Gfx<->Compute switch, amortizing 2 compute buffer barriers).
#[inline]
pub(crate) fn mdei_inline_compute_min_run() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("LARP_MDEI_INLINE_COMPUTE_MIN_RUN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(2, 64)
    })
}

/// Global shared fence-guarded 32 MiB (4 × 8 MiB quadrant) MDEI destination
/// (device-local UAV) and upload (persistently mapped CPU-write) rings.
/// Quadrant wrap checks `host::last_landed_frame()` so 144–300 FPS pipelining
/// with 2–3 frames in flight and 34k+ direct+indirect draws NEVER overwrites
/// in-flight GPU command arguments.
const MDEI_RING_BYTES: u64 = 32 << 20;
const MDEI_QUADRANTS: usize = 4;
const MDEI_RING_ALIGN: u64 = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MdeiRingReject {
    Empty,
    Oversize {
        size: u64,
        max_alloc: u64,
    },
    QuadrantBusy {
        quad: usize,
        cur_frame: u64,
        landed_frame: u64,
        retire_frame: u64,
    },
}

impl MdeiRingReject {
    #[inline]
    fn reason(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Oversize { .. } => "oversize",
            Self::QuadrantBusy { .. } => "quadrant_busy",
        }
    }
}

impl std::fmt::Display for MdeiRingReject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Empty => f.write_str("empty allocation (0 bytes)"),
            Self::Oversize { size, max_alloc } => {
                write!(f, "oversize ({size} bytes > quadrant half-cap {max_alloc} bytes)")
            }
            Self::QuadrantBusy {
                quad,
                cur_frame,
                landed_frame,
                retire_frame,
            } => write!(
                f,
                "quadrant {quad} busy (cur_frame={cur_frame}, landed_frame={landed_frame} < retire_frame={retire_frame})"
            ),
        }
    }
}

#[repr(align(64))]
struct GuardedRing {
    /// Monotonically advancing byte position across `MDEI_QUADRANTS` quadrants.
    cursor: std::sync::atomic::AtomicU64,
    /// `frame::current() + 1` stamped when allocation exits quadrant `q` (`0` = unused).
    /// Quadrant `q` cannot be reused until `last_landed_frame >= quad_retire_frame[q]`.
    quad_retire_frame: [std::sync::atomic::AtomicU64; MDEI_QUADRANTS],
}

impl GuardedRing {
    const fn new() -> Self {
        Self {
            cursor: std::sync::atomic::AtomicU64::new(0),
            quad_retire_frame: [const { std::sync::atomic::AtomicU64::new(0) }; MDEI_QUADRANTS],
        }
    }

    #[inline]
    fn retire_frames(&self) -> [u64; MDEI_QUADRANTS] {
        use std::sync::atomic::Ordering::Acquire;
        std::array::from_fn(|i| self.quad_retire_frame[i].load(Acquire))
    }

    #[inline]
    fn try_alloc_with(
        &self,
        cap: u64,
        size: u64,
        align: u64,
        cur_frame: u64,
        landed_frame: u64,
    ) -> Result<u64, MdeiRingReject> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        debug_assert!(align.is_power_of_two());
        let quad_size = cap / MDEI_QUADRANTS as u64;
        let max_alloc = quad_size / 2;
        if size == 0 {
            return Err(MdeiRingReject::Empty);
        }
        if size > max_alloc {
            return Err(MdeiRingReject::Oversize { size, max_alloc });
        }
        let mask = align - 1;
        let mut pos = self.cursor.load(Relaxed);
        loop {
            let cur_quad_abs = pos / quad_size;
            let cur_quad = (cur_quad_abs as usize) & (MDEI_QUADRANTS - 1);
            let cur_off = pos % cap;
            let quad_end = (cur_quad as u64 + 1) * quad_size;
            let aligned = (cur_off + mask) & !mask;
            let (start, target_quad, next_pos) = if aligned + size <= quad_end {
                let delta = (aligned - cur_off) + size;
                (aligned, cur_quad, pos + delta)
            } else {
                let next_quad = (cur_quad + 1) & (MDEI_QUADRANTS - 1);
                let next_quad_start = next_quad as u64 * quad_size;
                let next_abs = (cur_quad_abs + 1) * quad_size + size;
                (next_quad_start, next_quad, next_abs)
            };
            // Check target quadrant's GPU fence whenever handing out byte 0 of a quadrant
            // (covers both exact-boundary fill of the previous quadrant and straddle wrap!).
            if start == target_quad as u64 * quad_size {
                let retire = self.quad_retire_frame[target_quad].load(Acquire);
                if retire != 0 && landed_frame < retire {
                    return Err(MdeiRingReject::QuadrantBusy {
                        quad: target_quad,
                        cur_frame,
                        landed_frame,
                        retire_frame: retire,
                    });
                }
            }
            let exited_cur_quad = (next_pos / quad_size) > cur_quad_abs;
            match self.cursor.compare_exchange_weak(pos, next_pos, AcqRel, Relaxed) {
                Ok(_) => {
                    if exited_cur_quad {
                        // Use `fetch_max` so a stalled thread exiting an older frame can
                        // never regress a newer quadrant retire fence.
                        self.quad_retire_frame[cur_quad]
                            .fetch_max(cur_frame.saturating_add(1), AcqRel);
                    }
                    return Ok(start);
                }
                Err(actual) => pos = actual,
            }
        }
    }

    #[cfg(test)]
    #[inline]
    fn alloc_with(&self, cap: u64, size: u64, align: u64, cur_frame: u64, landed_frame: u64) -> Option<u64> {
        self.try_alloc_with(cap, size, align, cur_frame, landed_frame).ok()
    }

    #[inline]
    fn alloc(&self, cap: u64, size: u64, align: u64) -> Option<u64> {
        self.try_alloc_with(
            cap,
            size,
            align,
            crate::frame::current(),
            crate::host::last_landed_frame(),
        )
        .ok()
    }
}

#[inline(always)]
fn flush_wc_writes() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence()` is safe on all x86_64 CPUs and drains write-combining
    // store buffers before GPU-visible flags or commands are published.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

#[inline]
fn should_log_mdei_fallback(count: u64) -> bool {
    count <= 4 || count.is_multiple_of(256)
}

#[inline]
fn alloc_upload_with_fallback<T>(
    ring: &GuardedRing,
    cap: u64,
    bytes: u64,
    align: u64,
    cur_frame: u64,
    landed_frame: u64,
    on_ring: impl FnOnce(u64) -> T,
    on_fallback: impl FnOnce(MdeiRingReject, [u64; MDEI_QUADRANTS]) -> Result<T, String>,
) -> Result<T, String> {
    match ring.try_alloc_with(cap, bytes, align, cur_frame, landed_frame) {
        Ok(off) => Ok(on_ring(off)),
        Err(MdeiRingReject::Empty) => Err("empty MDEI upload slice".to_owned()),
        Err(reject) => on_fallback(reject, ring.retire_frames()),
    }
}

struct MdeiRings {
    dst_buf: ID3D12Resource,
    dst_cap: u64,
    dst_ring: GuardedRing,
    upload_buf: ID3D12Resource,
    upload_ptr: *mut u32,
    upload_gpu: u64,
    upload_cap: u64,
    upload_ring: GuardedRing,
}
// SAFETY: D3D12 resources are free-threaded; ring cursors hand out disjoint
// 256-byte-aligned sub-ranges via lock-free CAS guarded by per-quadrant GPU
// landed-frame fences, and `upload_ptr` is a persistent write-only CPU mapping.
unsafe impl Send for MdeiRings {}
unsafe impl Sync for MdeiRings {}

/// Effective MDEI ring capacity (power-of-two multiple of `4 MiB`):
/// caps to `card_heap_bytes` so `heaps::buffer(Kind::Card, ...)` never silently
/// returns `None` on `ultra_low_vram` (`8 MiB` heaps) or `LARP_HEAP_SMALL_16MB=1`
/// (`16 MiB` heaps), while saving `24 MiB` of VRAM on `<= 4 GB` cards.
#[inline]
const fn mdei_ring_bytes_for(card_heap_bytes: u64) -> u64 {
    const MIN_RING: u64 = 4 << 20;
    if card_heap_bytes >= MDEI_RING_BYTES {
        MDEI_RING_BYTES
    } else if card_heap_bytes >= MIN_RING {
        card_heap_bytes
    } else {
        MIN_RING
    }
}

fn mdei_rings() -> Option<&'static MdeiRings> {
    static RINGS: std::sync::OnceLock<Option<MdeiRings>> = std::sync::OnceLock::new();
    RINGS
        .get_or_init(|| {
            let h = host()?;
            let device = &h.device;
            let ring_bytes = mdei_ring_bytes_for(crate::heaps::heap_size(crate::heaps::Kind::Card));
            let dst_buf = crate::heaps::buffer(
                device,
                crate::heaps::Kind::Card,
                crate::hostmem::Pool::Bind,
                ring_bytes,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
            .or_else(|| h.uav_buffer(crate::hostmem::Pool::Bind, ring_bytes))?;
            crate::host::name(&dst_buf, || format!("mdei dst ring {ring_bytes:#x}"));
            // Wave D.3: promote `MdeiRings::upload_buf` to ReBAR `GPU_UPLOAD` VRAM
            // (`host.card_mapped_buffer`, `COMMON` state with implicit promote/decay
            // to `INDIRECT_ARGUMENT`/`NON_PIXEL_SHADER_RESOURCE`) so Direct MDEI
            // `ExecuteIndirect(N)` and prelude gathers read local VRAM instead of PCIe.
            let (upload_buf, mapped_ptr) = if let Some((buf, ptr)) =
                h.card_mapped_buffer(crate::hostmem::Pool::Bind, ring_bytes)
            {
                crate::host::name(&buf, || format!("mdei gpu-upload ring {ring_bytes:#x}"));
                (buf, ptr.cast::<u32>())
            } else {
                let (upload_buf, ptr) =
                    h.upload_buffer(crate::hostmem::Pool::Bind, ring_bytes)?;
                if ptr.is_null() {
                    return None;
                }
                crate::host::name(&upload_buf, || format!("mdei upload ring {ring_bytes:#x}"));
                (upload_buf, ptr.cast::<u32>())
            };
            // SAFETY: live D3D12 buffer.
            let upload_gpu = unsafe { upload_buf.GetGPUVirtualAddress() };
            tracing::info!(
                ring_mb = ring_bytes >> 20,
                card_heap_mb = crate::heaps::heap_size(crate::heaps::Kind::Card) >> 20,
                "mdei: allocated command rings"
            );
            Some(MdeiRings {
                dst_buf,
                dst_cap: ring_bytes,
                dst_ring: GuardedRing::new(),
                upload_buf,
                upload_ptr: mapped_ptr,
                upload_gpu,
                upload_cap: ring_bytes,
                upload_ring: GuardedRing::new(),
            })
        })
        .as_ref()
}

/// Allocates a disjoint 256-byte-aligned slice inside the shared device-local
/// fence-guarded 32 MiB MDEI destination command buffer ring.
pub(crate) fn mdei_alloc_dst(size: u64, align: u64) -> Option<(&'static ID3D12Resource, u64)> {
    let rings = mdei_rings()?;
    let eff_align = align.max(MDEI_RING_ALIGN);
    let off = rings.dst_ring.alloc(rings.dst_cap, size, eff_align)?;
    Some((&rings.dst_buf, off))
}

static MDEI_UPLOAD_FALLBACK_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn mdei_alloc_upload_fallback(
    words: &[u32],
    bytes: u64,
    reason: &'static str,
    reject_detail: &str,
    retire_frames: [u64; MDEI_QUADRANTS],
) -> Result<(ID3D12Resource, u64), String> {
    let cur_frame = crate::frame::current();
    let landed_frame = crate::host::last_landed_frame();
    let count = MDEI_UPLOAD_FALLBACK_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let res = (|| -> Result<(ID3D12Resource, u64), String> {
        let byte_len =
            usize::try_from(bytes).map_err(|_| format!("byte length overflow: {bytes}"))?;
        let host = host().ok_or_else(|| "host device unavailable".to_owned())?;
        let (buf, ptr) = host
            .upload_buffer(crate::hostmem::Pool::Bind, bytes)
            .ok_or_else(|| format!("host.upload_buffer({bytes}) failed"))?;
        if ptr.is_null() {
            return Err("host.upload_buffer returned null mapping".to_owned());
        }
        // SAFETY: `upload_buffer` mapped at least `bytes` writable bytes; `words` spans `byte_len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr, byte_len);
        }
        flush_wc_writes();
        let written = D3D12_RANGE {
            Begin: 0,
            End: byte_len,
        };
        // SAFETY: `buf` was mapped for CPU writes across `[0, byte_len)`; unmap after WC fence.
        unsafe { buf.Unmap(0, Some(&written)) };
        // SAFETY: live D3D12 buffer.
        let gpu_va = unsafe { buf.GetGPUVirtualAddress() };
        if gpu_va == 0 {
            return Err("fallback upload buffer returned GPU VA 0".to_owned());
        }
        crate::host::name(&buf, || format!("mdei upload fallback {bytes:#x}"));
        Ok((buf, gpu_va))
    })();
    if should_log_mdei_fallback(count) {
        tracing::warn!(
            count,
            reason,
            detail = reject_detail,
            words = words.len(),
            bytes,
            cur_frame,
            landed_frame,
            quad_retire_frame = ?retire_frames,
            fallback_ok = res.is_ok(),
            "mdei: upload ring fallback engaged"
        );
    }
    res
}

/// Copies CPU-packed MDEI prefix words and gather job headers into a disjoint
/// 256-byte-aligned slice of the shared persistently-mapped 32 MiB upload ring
/// and returns `(upload_buf, slice_gpu_va)`.
pub(crate) fn mdei_alloc_upload(words: &[u32]) -> Option<(&'static ID3D12Resource, u64)> {
    let bytes = (words.len() as u64).checked_mul(4)?;
    let rings = mdei_rings()?;
    let off = rings.upload_ring.alloc(rings.upload_cap, bytes, MDEI_RING_ALIGN)?;
    // SAFETY: `GuardedRing::alloc` hands out a disjoint 256-byte-aligned range within
    // `rings.upload_cap`; `rings.upload_ptr` is permanently mapped for CPU writes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            words.as_ptr(),
            rings.upload_ptr.add((off / 4) as usize),
            words.len(),
        );
    }
    flush_wc_writes();
    Some((&rings.upload_buf, rings.upload_gpu + off))
}

/// Copies CPU-packed MDEI prefix words and gather job headers into the shared
/// 32 MiB upload ring, falling back to a one-shot `D3D12_HEAP_TYPE_UPLOAD`
/// buffer if the ring overflows (`> 4 MiB`), all quadrants remain in flight, or
/// the ring is unavailable.
///
/// The caller owns the returned `ID3D12Resource` handle and must keep it alive
/// until the GPU fence for the referencing command list lands.
pub(crate) fn mdei_alloc_upload_or_fallback(words: &[u32]) -> Result<(ID3D12Resource, u64), String> {
    let bytes = (words.len() as u64)
        .checked_mul(4)
        .ok_or_else(|| format!("MDEI upload word count overflow: {}", words.len()))?;
    if let Some(rings) = mdei_rings() {
        let cur_frame = crate::frame::current();
        let landed_frame = crate::host::last_landed_frame();
        alloc_upload_with_fallback(
            &rings.upload_ring,
            rings.upload_cap,
            bytes,
            MDEI_RING_ALIGN,
            cur_frame,
            landed_frame,
            |off| {
                // SAFETY: `GuardedRing` hands out a disjoint 256-byte-aligned range within
                // `rings.upload_cap`; `rings.upload_ptr` is permanently mapped for CPU writes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        words.as_ptr(),
                        rings.upload_ptr.add((off / 4) as usize),
                        words.len(),
                    );
                }
                flush_wc_writes();
                (rings.upload_buf.clone(), rings.upload_gpu + off)
            },
            |reject, retire_frames| {
                mdei_alloc_upload_fallback(
                    words,
                    bytes,
                    reject.reason(),
                    &reject.to_string(),
                    retire_frames,
                )
            },
        )
    } else if bytes == 0 {
        Err("empty MDEI upload slice".to_owned())
    } else {
        mdei_alloc_upload_fallback(
            words,
            bytes,
            "ring_unavailable",
            "mdei_rings() returned None",
            [0; MDEI_QUADRANTS],
        )
    }
}

/// Copies CPU-packed direct-draw MDEI command records `[prefix, draw_args]`
/// into the shared persistently-mapped 32 MiB upload ring (in `GENERIC_READ`
/// state, valid for `ExecuteIndirect` with ZERO prelude compute dispatch and
/// ZERO resource barriers!) and returns `(upload_buf, byte_offset)`.
pub(crate) fn mdei_alloc_upload_offset(words: &[u32], align: u64) -> Option<(&'static ID3D12Resource, u64)> {
    let bytes = (words.len() as u64).checked_mul(4)?;
    let rings = mdei_rings()?;
    let eff_align = align.max(MDEI_RING_ALIGN);
    let off = rings.upload_ring.alloc(rings.upload_cap, bytes, eff_align)?;
    // SAFETY: disjoint 256-byte-aligned slice inside persistently-mapped upload ring.
    unsafe {
        std::ptr::copy_nonoverlapping(
            words.as_ptr(),
            rings.upload_ptr.add((off / 4) as usize),
            words.len(),
        );
    }
    flush_wc_writes();
    Some((&rings.upload_buf, off))
}

/// SM 5.1 HLSL compute shader packing `[cpu_prefix_dwords, gpu_indirect_args]`
/// into contiguous MDEI command buffers. Zero atomics, zero LDS, zero heap slots.
const MDEI_GATHER_SOURCE: &str = r#"
cbuffer Header : register(b0) {
    uint job_count;
    uint jobs_offset_dw;
    uint _pad0;
    uint _pad1;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> upload_buf : register(t1);
RWStructuredBuffer<uint> dst_cmds : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x;
    if (idx >= job_count) {
        return;
    }
    uint j = jobs_offset_dw + idx * 5u;
    uint dst_dw = upload_buf[j];
    uint src_dw = upload_buf[j + 1u];
    uint pre_dw = upload_buf[j + 2u];
    uint pre_len = upload_buf[j + 3u];
    uint arg_len = upload_buf[j + 4u];
    uint i = 0u;
    [loop]
    for (; i + 3u < pre_len; i += 4u) {
        uint v0 = upload_buf[pre_dw + i];
        uint v1 = upload_buf[pre_dw + i + 1u];
        uint v2 = upload_buf[pre_dw + i + 2u];
        uint v3 = upload_buf[pre_dw + i + 3u];
        dst_cmds[dst_dw + i] = v0;
        dst_cmds[dst_dw + i + 1u] = v1;
        dst_cmds[dst_dw + i + 2u] = v2;
        dst_cmds[dst_dw + i + 3u] = v3;
    }
    [loop]
    for (; i < pre_len; i += 1u) {
        dst_cmds[dst_dw + i] = upload_buf[pre_dw + i];
    }
    [unroll]
    for (uint k = 0u; k < 5u; k += 1u) {
        if (k < arg_len) {
            dst_cmds[dst_dw + pre_len + k] = src_args[src_dw + k];
        }
    }
}
"#;

struct MdeiGather {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: D3D12 root signatures and PSOs are immutable and free-threaded.
unsafe impl Send for MdeiGather {}
unsafe impl Sync for MdeiGather {}

/// SM 5.1 HLSL compute shader combining `MDEI_GATHER_SOURCE` prefix packing with
/// `CORNER_MESH_EXPAND | CORNER_MESH_NO_BUDGET` (`SOURCE`'s `has_count & 1280u == 1280u`
/// branch) so `N` consecutive `CornerVs` indirect draws execute in ONE compute dispatch,
/// ONE `COMPUTE -> EXECUTE_INDIRECT` barrier, and ONE `ExecuteIndirect(N)`.
const CORNER_MDEI_GATHER_SOURCE: &str = r#"
cbuffer Header : register(b0) {
    uint job_count;
    uint jobs_offset_dw;
    uint verts_per_group;
    uint how_flags;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> upload_buf : register(t1);
RWStructuredBuffer<uint> dst_cmds : register(u0);
static const uint BUDGET = 1u << 29;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x;
    if (idx >= job_count) {
        return;
    }
    uint j = jobs_offset_dw + idx * 5u;
    uint dst_dw = upload_buf[j];
    uint src_dw = upload_buf[j + 1u];
    uint pre_dw = upload_buf[j + 2u];
    uint pre_len = upload_buf[j + 3u];
    uint i = 0u;
    [loop]
    for (; i + 3u < pre_len; i += 4u) {
        uint v0 = upload_buf[pre_dw + i];
        uint v1 = upload_buf[pre_dw + i + 1u];
        uint v2 = upload_buf[pre_dw + i + 2u];
        uint v3 = upload_buf[pre_dw + i + 3u];
        dst_cmds[dst_dw + i] = v0;
        dst_cmds[dst_dw + i + 1u] = v1;
        dst_cmds[dst_dw + i + 2u] = v2;
        dst_cmds[dst_dw + i + 3u] = v3;
    }
    [loop]
    for (; i < pre_len; i += 1u) {
        dst_cmds[dst_dw + i] = upload_buf[pre_dw + i];
    }
    uint3 g = uint3(src_args[src_dw], src_args[src_dw + 1u], src_args[src_dw + 2u]);
    if (g.x > MAX_MESH_1D || verts_per_group == 0u || g.x > (BUDGET / max(verts_per_group, 1u))) {
        g = uint3(0u, 0u, 0u);
    } else if ((how_flags & 64u) != 0u && g.x != 0u) {
        g = uint3(g.x, 1u, 1u);
    } else if ((how_flags & 128u) != 0u && g.x != 0u && g.y == 0u && g.z == 0u) {
        g = uint3(g.x, 1u, 1u);
    } else if (g.y == 0u || g.z == 0u) {
        g = uint3(0u, 0u, 0u);
    }
    uint gx = g.x;
    uint vpg = (gx == 0u) ? 0u : verts_per_group;
    uint draw_at = dst_dw + pre_len;
    dst_cmds[draw_at] = vpg;
    dst_cmds[draw_at + 1u] = gx;
    dst_cmds[draw_at + 2u] = 0u;
    dst_cmds[draw_at + 3u] = 0u;
}
"#;

/// Encodes `b0` constants for `CORNER_MDEI_GATHER_SOURCE`, matching
/// `corner_mesh_expand_how(true)` (`ONE_DIM_MESH` = `64u`).
#[inline]
const fn corner_mdei_header(job_count: u32, jobs_offset_dw: u32, verts_per_group: u32) -> [u32; 4] {
    [job_count, jobs_offset_dw, verts_per_group, ONE_DIM_MESH]
}

fn compile_corner_mdei_gather() -> Result<ID3DBlob, (windows::core::Error, Option<String>)> {
    let max_mesh_str = max_mesh_1d_define();
    let defines = [
        D3D_SHADER_MACRO {
            Name: s!("MAX_MESH_1D"),
            Definition: PCSTR(max_mesh_str.as_ptr().cast()),
        },
        D3D_SHADER_MACRO {
            Name: PCSTR::null(),
            Definition: PCSTR::null(),
        },
    ];
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source string and stack-live macro array; blobs read before dropping.
    let hr = unsafe {
        D3DCompile(
            CORNER_MDEI_GATHER_SOURCE.as_ptr().cast(),
            CORNER_MDEI_GATHER_SOURCE.len(),
            s!("corner_mdei_gather"),
            Some(defines.as_ptr()),
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = hr {
        let msg = errors.map(|b| unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(
                b.GetBufferPointer().cast::<u8>(),
                b.GetBufferSize(),
            ))
            .into_owned()
        });
        return Err((e, msg));
    }
    code.ok_or_else(|| (windows::core::Error::empty(), None))
}

fn build_mdei_gather_pipeline(
    code: ID3DBlob,
    label: &str,
) -> Option<MdeiGather> {
    let device = &host()?.device;
    let root = match crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 4),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    ) {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!(error = %e, label, "mdei: gather root signature failed");
            return None;
        }
    };
    let pso: ID3D12PipelineState = match unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.GetBufferPointer(),
                BytecodeLength: code.GetBufferSize(),
            },
            ..Default::default()
        })
    } {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(error = %e, label, "mdei: gather PSO creation failed");
            return None;
        }
    };
    Some(MdeiGather { root, pso })
}

fn corner_mdei_gather() -> Option<&'static MdeiGather> {
    static GATHER: std::sync::OnceLock<Option<MdeiGather>> = std::sync::OnceLock::new();
    GATHER
        .get_or_init(|| {
            let code = match compile_corner_mdei_gather() {
                Ok(c) => c,
                Err((e, msg)) => {
                    tracing::warn!(error = %e, msg = ?msg, "mdei: corner gather compute shader did not compile");
                    return None;
                }
            };
            build_mdei_gather_pipeline(code, "corner_mdei_gather")
        })
        .as_ref()
}

/// Fast readiness probe so `draw.rs` never defers `CornerVs` expansion when
/// `CORNER_MDEI_GATHER_SOURCE` failed to compile or create its PSO.
#[inline(always)]
pub(crate) fn corner_mdei_gather_ready() -> bool {
    corner_mdei_gather().is_some()
}

fn compile_mdei_gather() -> Result<ID3DBlob, (windows::core::Error, Option<String>)> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source string; blobs are read before dropping.
    let hr = unsafe {
        D3DCompile(
            MDEI_GATHER_SOURCE.as_ptr().cast(),
            MDEI_GATHER_SOURCE.len(),
            PCSTR::null(),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = hr {
        let msg = errors.map(|b| unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(
                b.GetBufferPointer().cast::<u8>(),
                b.GetBufferSize(),
            ))
            .into_owned()
        });
        return Err((e, msg));
    }
    code.ok_or_else(|| (windows::core::Error::empty(), None))
}

fn mdei_gather() -> Option<&'static MdeiGather> {
    static GATHER: std::sync::OnceLock<Option<MdeiGather>> = std::sync::OnceLock::new();
    GATHER
        .get_or_init(|| {
            let code = match compile_mdei_gather() {
                Ok(c) => c,
                Err((e, msg)) => {
                    tracing::warn!(error = %e, msg = ?msg, "mdei: gather compute shader did not compile");
                    return None;
                }
            };
            build_mdei_gather_pipeline(code, "mdei_gather")
        })
        .as_ref()
}

/// Cache key for a root-argument MDEI `ID3D12CommandSignature`.
/// Layout inside each command record (D3D12 requires root parameters in strictly
/// Canonical key for a root+input-argument MDEI `ID3D12CommandSignature` (`V3-4.2`).
///
/// Argument layout inside each record (strictly honoring D3D12 `CreateCommandSignature`
/// ascending `RootParameterIndex` order & 8-byte alignment for 64-bit GPU VAs):
///   1. Optional `INDEX_BUFFER_VIEW` (4 dw = 16 B, always at offset 0 -> 8B aligned).
///   2. `vbv_slots[..vbv_count]` `VERTEX_BUFFER_VIEW`s (sorted ascending, 4 dw each -> 8B aligned).
///   3. `desc_params[..desc_count]` (`SRV` / `CBV` / `UAV`, sorted ascending, 2 dw each) and
///      `const_params[..const_count]` (`CONSTANT`, sorted ascending) merged in strictly
///      ascending `RootParameterIndex` order.
///   4. Terminal indirect op (`DRAW`=16B, `DRAW_INDEXED`=20B, `DISPATCH`=12B, `DISPATCH_MESH`=12B).
///   5. Optional 4-byte trailing pad when `has_64bit()` so `ByteStride % 8 == 0`.
pub(crate) const MDEI_MAX_DESCS: usize = 4;
pub(crate) const MDEI_MAX_CONSTS: usize = 3;
pub(crate) const MDEI_MAX_VBVS: usize = 4;

pub(crate) const MDEI_DESC_SRV: u8 = 0;
pub(crate) const MDEI_DESC_CBV: u8 = 1;
pub(crate) const MDEI_DESC_UAV: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct MdeiSigKey {
    pub root_raw: usize,
    pub kind: u32,
    pub has_ibv: bool,
    pub vbv_count: u8,
    pub vbv_slots: [u8; MDEI_MAX_VBVS],
    pub desc_count: u8,
    pub desc_params: [u8; MDEI_MAX_DESCS],
    pub desc_kinds: [u8; MDEI_MAX_DESCS],
    pub const_count: u8,
    pub const_params: [u8; MDEI_MAX_CONSTS],
    pub const_offsets: [u8; MDEI_MAX_CONSTS],
    pub const_lens: [u8; MDEI_MAX_CONSTS],
}

/// One root argument in canonical ascending `RootParameterIndex` order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MdeiMergedArg {
    Desc(usize),
    Const(usize),
}

impl MdeiSigKey {
    /// Returns the merged root arguments in strictly ascending `RootParameterIndex`
    /// order (matching D3D12 `CreateCommandSignature` ordering rules) and count.
    #[inline]
    pub(crate) fn merged_args(&self) -> ([MdeiMergedArg; MDEI_MAX_DESCS + MDEI_MAX_CONSTS], usize) {
        let mut out = [MdeiMergedArg::Desc(0); MDEI_MAX_DESCS + MDEI_MAX_CONSTS];
        let mut n = 0usize;
        let mut di = 0usize;
        let mut ci = 0usize;
        let dc = usize::from(self.desc_count);
        let cc = usize::from(self.const_count);
        while di < dc || ci < cc {
            let take_desc = match (di < dc, ci < cc) {
                (true, true) => self.desc_params[di] < self.const_params[ci],
                (true, false) => true,
                (false, true) => false,
                (false, false) => unreachable!(),
            };
            if take_desc {
                out[n] = MdeiMergedArg::Desc(di);
                di += 1;
            } else {
                out[n] = MdeiMergedArg::Const(ci);
                ci += 1;
            }
            n += 1;
        }
        (out, n)
    }

    #[inline]
    pub(crate) const fn has_64bit(&self) -> bool {
        self.has_ibv || self.vbv_count > 0 || self.desc_count > 0
    }

    /// Dword count of the terminal draw/dispatch argument (`3`, `4`, or `5`).
    #[inline]
    pub(crate) const fn args_dwords(&self) -> u32 {
        match self.kind {
            0 => 4,      // DRAW
            1 => 5,      // DRAW_INDEXED
            2 | 10 => 3, // DISPATCH | DISPATCH_MESH
            _ => 0,
        }
    }

    /// Dword count of the CPU-written prefix (`IBV` + `VBVs` + `SRV/CBV/UAV`s + `CONSTANT` slices).
    #[inline]
    pub(crate) const fn prefix_dwords(&self) -> u32 {
        let mut dw = if self.has_ibv { 4 } else { 0 };
        dw += (self.vbv_count as u32) * 4;
        dw += (self.desc_count as u32) * 2;
        if self.const_count >= 1 {
            dw += self.const_lens[0] as u32;
        }
        if self.const_count >= 2 {
            dw += self.const_lens[1] as u32;
        }
        if self.const_count >= 3 {
            dw += self.const_lens[2] as u32;
        }
        dw
    }

    /// Command record stride in dwords (8-byte aligned whenever `has_64bit()`).
    #[inline]
    pub(crate) const fn stride_dwords(&self) -> u32 {
        let total = self.prefix_dwords() + self.args_dwords();
        if self.has_64bit() && (total & 1) != 0 {
            total + 1
        } else {
            total
        }
    }

    /// Command record stride in bytes.
    #[inline]
    pub(crate) const fn byte_stride(&self) -> u32 {
        self.stride_dwords() * 4
    }
}

struct SendCommandSignature(ID3D12CommandSignature);
// SAFETY: D3D12 command signatures are immutable and free-threaded.
unsafe impl Send for SendCommandSignature {}
unsafe impl Sync for SendCommandSignature {}

fn create_mdei_signature(key: MdeiSigKey, root_sig: &ID3D12RootSignature) -> Option<ID3D12CommandSignature> {
    let args_dw = key.args_dwords();
    if args_dw == 0
        || usize::from(key.vbv_count) > MDEI_MAX_VBVS
        || usize::from(key.desc_count) > MDEI_MAX_DESCS
        || usize::from(key.const_count) > MDEI_MAX_CONSTS
    {
        return None;
    }
    // VBV / IBV are valid only for graphics DRAW (0) / DRAW_INDEXED (1).
    if (key.has_ibv || key.vbv_count > 0) && !matches!(key.kind, 0 | 1) {
        return None;
    }
    let mut descs =
        [D3D12_INDIRECT_ARGUMENT_DESC::default(); 1 + MDEI_MAX_VBVS + MDEI_MAX_DESCS + MDEI_MAX_CONSTS + 1];
    let mut n = 0usize;
    if key.has_ibv {
        descs[n] = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0::default(),
        };
        n += 1;
    }
    for vi in 0..usize::from(key.vbv_count) {
        descs[n] = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                VertexBuffer: D3D12_INDIRECT_ARGUMENT_DESC_0_0 {
                    Slot: u32::from(key.vbv_slots[vi]),
                },
            },
        };
        n += 1;
    }
    let (merged, merged_n) = key.merged_args();
    for &arg in &merged[..merged_n] {
        match arg {
            MdeiMergedArg::Desc(i) => {
                let param = u32::from(key.desc_params[i]);
                descs[n] = match key.desc_kinds[i] {
                    MDEI_DESC_CBV => D3D12_INDIRECT_ARGUMENT_DESC {
                        Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
                        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                            ConstantBufferView: D3D12_INDIRECT_ARGUMENT_DESC_0_2 {
                                RootParameterIndex: param,
                            },
                        },
                    },
                    MDEI_DESC_UAV => D3D12_INDIRECT_ARGUMENT_DESC {
                        Type: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
                        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                            UnorderedAccessView: D3D12_INDIRECT_ARGUMENT_DESC_0_4 {
                                RootParameterIndex: param,
                            },
                        },
                    },
                    _ => D3D12_INDIRECT_ARGUMENT_DESC {
                        Type: D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
                        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                            ShaderResourceView: D3D12_INDIRECT_ARGUMENT_DESC_0_3 {
                                RootParameterIndex: param,
                            },
                        },
                    },
                };
            }
            MdeiMergedArg::Const(i) => {
                descs[n] = D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                        Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                            RootParameterIndex: u32::from(key.const_params[i]),
                            DestOffsetIn32BitValues: u32::from(key.const_offsets[i]),
                            Num32BitValuesToSet: u32::from(key.const_lens[i]),
                        },
                    },
                };
            }
        }
        n += 1;
    }
    descs[n] = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(key.kind as i32),
        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0::default(),
    };
    n += 1;
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: key.byte_stride(),
        NumArgumentDescs: n as u32,
        pArgumentDescs: descs.as_ptr(),
        NodeMask: 0,
    };
    let mut out: Option<ID3D12CommandSignature> = None;
    // D3D12 Error ID 741: `pRootSignature` MUST be `None` whenever no root
    // arguments are modified (including VBV/IBV-only command signatures!).
    let rs = if key.desc_count == 0 && key.const_count == 0 {
        None
    } else {
        Some(root_sig)
    };
    // SAFETY: `desc` points to stack-live `descs[..n]`; `rs` matches D3D12 root-sig requirement.
    unsafe {
        host()?
            .device
            .CreateCommandSignature(&desc, rs, &mut out)
            .ok()?;
    }
    out
}

/// Returns a raw pointer to an immortal cached MDEI `ID3D12CommandSignature`
/// (TLS fast-path backed by a global `RwLock` cache).
pub(crate) fn mdei_command_signature_raw(
    key: MdeiSigKey,
    root_sig: &ID3D12RootSignature,
) -> Option<*mut std::ffi::c_void> {
    use windows::core::Interface;

    static GLOBAL: std::sync::OnceLock<
        std::sync::RwLock<crate::host::FastMap<MdeiSigKey, Option<SendCommandSignature>>>,
    > = std::sync::OnceLock::new();
    thread_local! {
        static LOCAL: std::cell::RefCell<crate::host::FastMap<MdeiSigKey, usize>> =
            std::cell::RefCell::new(crate::host::FastMap::default());
    }
    if let Some(raw) = LOCAL.with(|m| m.borrow().get(&key).copied()) {
        return (raw != 0).then_some(raw as *mut std::ffi::c_void);
    }
    let global = GLOBAL.get_or_init(|| std::sync::RwLock::new(crate::host::FastMap::default()));
    let raw = if let Some(hit) = global.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        hit.as_ref().map_or(0, |s| s.0.as_raw() as usize)
    } else {
        let created = create_mdei_signature(key, root_sig).map(SendCommandSignature);
        let mut w = global.write().unwrap_or_else(|e| e.into_inner());
        let entry = w.entry(key).or_insert(created);
        entry.as_ref().map_or(0, |s| s.0.as_raw() as usize)
    };
    LOCAL.with(|m| {
        m.borrow_mut().insert(key, raw);
    });
    (raw != 0).then_some(raw as *mut std::ffi::c_void)
}

/// One raw draw gather entry accumulated during `HostList` recording before
/// `finalize_mdei_uploads()` groups by `(src_buf_idx, dst_buf_idx)`.
#[derive(Clone, Copy)]
pub(crate) struct MdeiRawJob {
    pub src_buf_idx: u16,
    pub dst_buf_idx: u16,
    pub dst_dw: u32,
    pub src_dw: u32,
    pub prefix_dw: u32,
    pub prefix_len: u32,
    pub args_len: u32,
}

/// One finalized compute gather dispatch batch produced by `HostList::finalize_mdei_uploads`
/// and executed inside `Host::submit`'s coalesced prelude.
#[derive(Clone)]
pub(crate) struct MdeiDispatchBatch {
    pub src_buf: ID3D12Resource,
    pub dst_buf: ID3D12Resource,
    #[allow(dead_code)]
    pub upload_buf: ID3D12Resource,
    pub upload_gpu: u64,
    pub jobs_offset_dw: u32,
    pub job_count: u32,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for MdeiDispatchBatch {}

const MDEI_INLINE_BARRIER_CAP: usize = 16;

/// Collects unique non-zero buffer raw pointers from `raws` into `stack`
/// (zero heap allocation for `<= MDEI_INLINE_BARRIER_CAP`), spilling into
/// `overflow` only when more than `MDEI_INLINE_BARRIER_CAP` distinct buffers exist.
#[inline]
fn collect_unique_buffer_raws(
    raws: impl IntoIterator<Item = usize>,
    stack: &mut [usize; MDEI_INLINE_BARRIER_CAP],
    overflow: &mut Vec<usize>,
) -> usize {
    let mut n = 0usize;
    for raw in raws {
        if raw == 0 {
            continue;
        }
        if overflow.is_empty() {
            if stack[..n].contains(&raw) {
                continue;
            }
            if n < MDEI_INLINE_BARRIER_CAP {
                stack[n] = raw;
                n += 1;
            } else {
                overflow.reserve(MDEI_INLINE_BARRIER_CAP * 2);
                overflow.extend_from_slice(&stack[..n]);
                overflow.push(raw);
            }
        } else if !overflow.contains(&raw) {
            overflow.push(raw);
        }
    }
    if overflow.is_empty() { n } else { overflow.len() }
}

/// Emits one `D3D12_BARRIER_TYPE_BUFFER` group across `raws` using stack storage
/// for `<= MDEI_INLINE_BARRIER_CAP` entries and borrowed `ManuallyDrop` COM
/// pointers (zero heap allocations and zero `AddRef`/`Release` atomics).
///
/// # Safety
/// `list7` must be open for recording and every entry in `raws` must be a live,
/// non-null `ID3D12Resource` pointer for the duration of the call.
unsafe fn emit_borrowed_buffer_barriers(
    list7: &ID3D12GraphicsCommandList7,
    raws: &[usize],
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) {
    use windows::core::Interface;

    if raws.is_empty() {
        return;
    }
    let make = |raw: usize| {
        // SAFETY: caller guarantees `raw` is a live `ID3D12Resource`; never dropped via `ManuallyDrop`.
        let borrowed = unsafe { ID3D12Resource::from_raw(raw as *mut std::ffi::c_void) };
        D3D12_BUFFER_BARRIER {
            SyncBefore: sync_before,
            SyncAfter: sync_after,
            AccessBefore: access_before,
            AccessAfter: access_after,
            pResource: std::mem::ManuallyDrop::new(Some(borrowed)),
            Offset: 0,
            Size: u64::MAX,
        }
    };
    if raws.len() <= MDEI_INLINE_BARRIER_CAP {
        let mut buf = [const { std::mem::MaybeUninit::<D3D12_BUFFER_BARRIER>::uninit() }; MDEI_INLINE_BARRIER_CAP];
        let mut n = 0usize;
        for &raw in raws {
            if crate::heapfeed::is_l0_buffer_raw(raw) {
                continue;
            }
            buf[n].write(make(raw));
            n += 1;
        }
        if n == 0 {
            return;
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: n as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
            },
        };
        // SAFETY: `buf[..n]` is initialized with live borrowed resources.
        unsafe { list7.Barrier(&[group]) };
    } else {
        let buf: Vec<D3D12_BUFFER_BARRIER> = raws
            .iter()
            .copied()
            .filter(|&raw| !crate::heapfeed::is_l0_buffer_raw(raw))
            .map(make)
            .collect();
        if buf.is_empty() {
            return;
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buf.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf.as_ptr(),
            },
        };
        // SAFETY: `buf` contains live borrowed resources wrapped in `ManuallyDrop`.
        unsafe { list7.Barrier(&[group]) };
    }
}

/// Exact Enhanced Barrier transition for destination MDEI scratch buffers
/// before `gather_cs` / `MdeiGatherNode` writes (`EXECUTE_INDIRECT INDIRECT_ARGUMENT`
/// -> `COMPUTE_SHADING UNORDERED_ACCESS` WAR), matching `record_mdei_gather_inline`
/// and `PassGatherBatch::build_plan`.
#[inline]
const fn mdei_dst_war_barrier_state() -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_ACCESS,
) {
    (
        D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    )
}

/// Filters `dst_raws` to non-zero buffers not already present in `src_raws`,
/// preventing duplicate same-resource entries inside a single Enhanced Barrier group.
#[inline]
fn filter_disjoint_war_dst_raws(
    src_raws: &[usize],
    dst_raws: &[usize],
    stack: &mut [usize; MDEI_INLINE_BARRIER_CAP],
    overflow: &mut Vec<usize>,
) -> usize {
    let mut n = 0usize;
    for &raw in dst_raws {
        if raw == 0 || src_raws.contains(&raw) {
            continue;
        }
        if overflow.is_empty() {
            if stack[..n].contains(&raw) {
                continue;
            }
            if n < MDEI_INLINE_BARRIER_CAP {
                stack[n] = raw;
                n += 1;
            } else {
                overflow.reserve(MDEI_INLINE_BARRIER_CAP * 2);
                overflow.extend_from_slice(&stack[..n]);
                overflow.push(raw);
            }
        } else if !overflow.contains(&raw) {
            overflow.push(raw);
        }
    }
    if overflow.is_empty() { n } else { overflow.len() }
}

/// Emits ONE coalesced Enhanced Barrier group containing all `src_raws`
/// (`sync_before/access_before -> COMPUTE_SHADING SHADER_RESOURCE`) and all
/// disjoint `dst_raws` (`EXECUTE_INDIRECT INDIRECT_ARGUMENT -> COMPUTE_SHADING
/// UNORDERED_ACCESS` WAR).
///
/// # Safety
/// `list7` must be open for recording and every entry in `src_raws`/`dst_raws`
/// must be a live, non-null `ID3D12Resource` pointer for the duration of the call.
unsafe fn emit_mdei_gather_pre_barriers(
    list7: &ID3D12GraphicsCommandList7,
    src_raws: &[usize],
    dst_raws: &[usize],
    src_sync_before: D3D12_BARRIER_SYNC,
    src_access_before: D3D12_BARRIER_ACCESS,
) {
    use windows::core::Interface;

    let mut war_stack = [0usize; MDEI_INLINE_BARRIER_CAP];
    let mut war_overflow = Vec::new();
    let war_n = filter_disjoint_war_dst_raws(src_raws, dst_raws, &mut war_stack, &mut war_overflow);
    debug_assert_eq!(
        war_n,
        dst_raws.len(),
        "mdei gather src_buf and dst_buf must be disjoint"
    );
    let war_dst_raws = if war_overflow.is_empty() {
        &war_stack[..war_n]
    } else {
        &war_overflow
    };
    let total = src_raws.len() + war_dst_raws.len();
    if total == 0 {
        return;
    }
    let (dst_sync_before, dst_sync_after, dst_access_before, dst_access_after) =
        mdei_dst_war_barrier_state();
    let make = |raw: usize,
                sync_before: D3D12_BARRIER_SYNC,
                sync_after: D3D12_BARRIER_SYNC,
                access_before: D3D12_BARRIER_ACCESS,
                access_after: D3D12_BARRIER_ACCESS| {
        // SAFETY: caller guarantees `raw` is a live `ID3D12Resource`; never dropped via `ManuallyDrop`.
        let borrowed = unsafe { ID3D12Resource::from_raw(raw as *mut std::ffi::c_void) };
        D3D12_BUFFER_BARRIER {
            SyncBefore: sync_before,
            SyncAfter: sync_after,
            AccessBefore: access_before,
            AccessAfter: access_after,
            pResource: std::mem::ManuallyDrop::new(Some(borrowed)),
            Offset: 0,
            Size: u64::MAX,
        }
    };
    if total <= MDEI_INLINE_BARRIER_CAP * 2 {
        let mut buf = [const { std::mem::MaybeUninit::<D3D12_BUFFER_BARRIER>::uninit() };
            MDEI_INLINE_BARRIER_CAP * 2];
        let mut i = 0usize;
        for &raw in src_raws {
            if crate::heapfeed::is_l0_buffer_raw(raw) {
                continue;
            }
            buf[i].write(make(
                raw,
                src_sync_before,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                src_access_before,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            ));
            i += 1;
        }
        for &raw in war_dst_raws {
            if crate::heapfeed::is_l0_buffer_raw(raw) {
                continue;
            }
            buf[i].write(make(
                raw,
                dst_sync_before,
                dst_sync_after,
                dst_access_before,
                dst_access_after,
            ));
            i += 1;
        }
        if i == 0 {
            return;
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: i as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
            },
        };
        // SAFETY: `buf[..i]` is initialized with live borrowed resources.
        unsafe { list7.Barrier(&[group]) };
    } else {
        let mut buf = Vec::with_capacity(total);
        for &raw in src_raws {
            if crate::heapfeed::is_l0_buffer_raw(raw) {
                continue;
            }
            buf.push(make(
                raw,
                src_sync_before,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                src_access_before,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            ));
        }
        for &raw in war_dst_raws {
            if crate::heapfeed::is_l0_buffer_raw(raw) {
                continue;
            }
            buf.push(make(
                raw,
                dst_sync_before,
                dst_sync_after,
                dst_access_before,
                dst_access_after,
            ));
        }
        if buf.is_empty() {
            return;
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buf.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf.as_ptr(),
            },
        };
        // SAFETY: `buf` contains live borrowed resources wrapped in `ManuallyDrop`.
        unsafe { list7.Barrier(&[group]) };
    }
}

/// Records multiple hoisted MDEI gather groups (each from a contiguous read-only
/// `HostList` in `Host::submit`'s prelude, writing disjoint `MdeiRings::dst_buf`
/// slices) in ONE fused pass: ONE deduplicated pre-barrier across all unique
/// `src_buf`s, ONE Work Graph / CS program bind, batches sorted by
/// `(src_buf, dst_buf, upload_gpu)` to maximize root-descriptor dedup and
/// `MdeiGatherNode` inline record batching, and ONE deduplicated post-barrier
/// across all unique `dst_buf`s (eliminating `groups.len() - 1` redundant
/// pre/post Enhanced Barriers and RS/PSO rebinds with zero mid-pass WFI).
pub(crate) fn record_mdei_gather_groups(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    list10: Option<&ID3D12GraphicsCommandList10>,
    is_compute_queue: bool,
    groups: &[std::sync::Arc<Vec<MdeiDispatchBatch>>],
) {
    use windows::core::Interface;

    match groups {
        [] => return,
        [single] => {
            record_mdei_gather_batches(list, list7, list10, is_compute_queue, single);
            return;
        }
        _ => {}
    }
    thread_local! {
        static FLAT: std::cell::RefCell<Vec<MdeiDispatchBatch>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    struct ClearGuard(Vec<MdeiDispatchBatch>);
    impl Drop for ClearGuard {
        fn drop(&mut self) {
            self.0.clear();
            if self.0.capacity() > 128 {
                self.0.shrink_to(32);
            }
            let taken = std::mem::take(&mut self.0);
            let _ = FLAT.try_with(|c| {
                if let Ok(mut slot) = c.try_borrow_mut() {
                    *slot = taken;
                }
            });
        }
    }
    let mut flat = FLAT.try_with(|c| std::mem::take(&mut *c.borrow_mut())).unwrap_or_default();
    let total: usize = groups.iter().map(|g| g.len()).sum();
    flat.reserve(total);
    let mut guard = ClearGuard(flat);
    for g in groups {
        for b in g.iter() {
            if b.job_count > 0 {
                guard.0.push(b.clone());
            }
        }
    }
    if guard.0.len() > 1 {
        guard.0.sort_unstable_by_key(|b| {
            (b.src_buf.as_raw() as usize, b.dst_buf.as_raw() as usize, b.upload_gpu)
        });
    }
    record_mdei_gather_batches(list, list7, list10, is_compute_queue, &guard.0);
}

/// Records all MDEI gather dispatches in `batches` onto `list` / `list7` with
/// ONE batched pre-barrier (`src_buf`s `writer -> COMPUTE SRV` + `dst_buf`s
/// `EXECUTE_INDIRECT INDIRECT_ARGUMENT -> COMPUTE UAV` WAR), ONE Work Graph
/// (`MdeiGatherNode`) or CS RS+PSO bind, and ONE batched `clamp_after`
/// (`UAV -> INDIRECT_ARGUMENT`) barrier across all unique `dst_buf`s.
unsafe fn emit_borrowed_buffer_barriers_pod(
    pod_host: Option<&HostList>,
    list7: &ID3D12GraphicsCommandList7,
    raws: &[usize],
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) {
    if raws.is_empty() {
        return;
    }
    if let Some(hl) = pod_host
        && pod_skip_worker_com(hl.id())
    {
        if !hl.has_unrecorded_barriers() {
            let mut pod_bufs = Vec::with_capacity(raws.len());
            if raws.iter().all(|&raw| {
                pod_push_borrowed_buffer_barrier(
                    &mut pod_bufs,
                    raw,
                    sync_before,
                    sync_after,
                    access_before,
                    access_after,
                )
            }) {
                if !pod_bufs.is_empty() {
                    crate::host::frame_compiler::pod_record_enhanced_barriers(
                        hl.id(),
                        pod_queue_id(hl),
                        &[],
                        &pod_bufs,
                    );
                }
                return;
            }
        }
        hl.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::Indirect);
    }
    unsafe {
        emit_borrowed_buffer_barriers(
            list7,
            raws,
            sync_before,
            sync_after,
            access_before,
            access_after,
        );
    }
}

unsafe fn emit_mdei_gather_pre_barriers_pod(
    pod_host: Option<&HostList>,
    list7: &ID3D12GraphicsCommandList7,
    src_raws: &[usize],
    dst_raws: &[usize],
    src_sync_before: D3D12_BARRIER_SYNC,
    src_access_before: D3D12_BARRIER_ACCESS,
) {
    if let Some(hl) = pod_host
        && pod_skip_worker_com(hl.id())
    {
        if !hl.has_unrecorded_barriers() {
            let mut war_stack = [0usize; MDEI_INLINE_BARRIER_CAP];
            let mut war_overflow = Vec::new();
            let war_n =
                filter_disjoint_war_dst_raws(src_raws, dst_raws, &mut war_stack, &mut war_overflow);
            let war_dst_raws = if war_overflow.is_empty() {
                &war_stack[..war_n]
            } else {
                &war_overflow
            };
            let (dst_sync_before, dst_sync_after, dst_access_before, dst_access_after) =
                mdei_dst_war_barrier_state();
            let mut pod_bufs = Vec::with_capacity(src_raws.len() + war_dst_raws.len());
            let srcs_ok = src_raws.iter().all(|&raw| {
                pod_push_borrowed_buffer_barrier(
                    &mut pod_bufs,
                    raw,
                    src_sync_before,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    src_access_before,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                )
            });
            let dsts_ok = war_dst_raws.iter().all(|&raw| {
                pod_push_borrowed_buffer_barrier(
                    &mut pod_bufs,
                    raw,
                    dst_sync_before,
                    dst_sync_after,
                    dst_access_before,
                    dst_access_after,
                )
            });
            if srcs_ok && dsts_ok {
                if !pod_bufs.is_empty() {
                    crate::host::frame_compiler::pod_record_enhanced_barriers(
                        hl.id(),
                        pod_queue_id(hl),
                        &[],
                        &pod_bufs,
                    );
                }
                return;
            }
        }
        hl.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::Indirect);
    }
    unsafe {
        emit_mdei_gather_pre_barriers(
            list7,
            src_raws,
            dst_raws,
            src_sync_before,
            src_access_before,
        );
    }
}

pub(crate) fn record_mdei_gather_batches(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    list10: Option<&ID3D12GraphicsCommandList10>,
    is_compute_queue: bool,
    batches: &[MdeiDispatchBatch],
) {
    record_mdei_gather_batches_inner(list, list7, list10, is_compute_queue, batches, None);
}

fn record_mdei_gather_batches_inner(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    list10: Option<&ID3D12GraphicsCommandList10>,
    is_compute_queue: bool,
    batches: &[MdeiDispatchBatch],
    pod_host: Option<&HostList>,
) {
    use windows::core::Interface;

    if !batches.iter().any(|b| b.job_count > 0) {
        return;
    }
    let pod_only = pod_host.is_some_and(|hl| pod_skip_worker_com(hl.id()));
    let wg_ready = !pod_only && crate::host::workgraphs::ready() && list10.is_some();
    let cs_fallback = if wg_ready { None } else { mdei_gather() };
    if !wg_ready && cs_fallback.is_none() {
        return;
    }

    // 1. Batched pre-barrier across all unique source indirect-argument buffers
    //    and destination scratch buffers (WAR: `INDIRECT_ARGUMENT -> UAV`).
    let mut src_stack = [0usize; MDEI_INLINE_BARRIER_CAP];
    let mut src_overflow = Vec::new();
    let src_n = collect_unique_buffer_raws(
        batches.iter().filter(|b| b.job_count > 0).map(|b| b.src_buf.as_raw() as usize),
        &mut src_stack,
        &mut src_overflow,
    );
    let src_raws = if src_overflow.is_empty() { &src_stack[..src_n] } else { &src_overflow };
    let mut dst_stack = [0usize; MDEI_INLINE_BARRIER_CAP];
    let mut dst_overflow = Vec::new();
    let dst_n = collect_unique_buffer_raws(
        batches.iter().filter(|b| b.job_count > 0).map(|b| b.dst_buf.as_raw() as usize),
        &mut dst_stack,
        &mut dst_overflow,
    );
    let dst_raws = if dst_overflow.is_empty() { &dst_stack[..dst_n] } else { &dst_overflow };
    let sync_before = if is_compute_queue {
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    } else {
        D3D12_BARRIER_SYNC_ALL_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    };
    let access_before = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;
    // SAFETY: open command list; every `src_buf` and `dst_buf` stays alive inside `batches`.
    unsafe {
        emit_mdei_gather_pre_barriers_pod(
            pod_host,
            list7,
            src_raws,
            dst_raws,
            sync_before,
            access_before,
        );
    }

    // 2. Dispatch all batches via D3D12 Work Graphs 1.0 (`MdeiGatherNode`) when
    //    ready, falling back seamlessly to `mdei_gather` compute PSO otherwise.
    let used_wg = wg_ready
        && crate::host::workgraphs::dispatch_mdei_gather(list, list10, is_compute_queue, batches);
    if !used_wg
        && let Some(g) = cs_fallback.or_else(mdei_gather)
    {
        if let Some(hl) = pod_host
            && pod_skip_worker_com(hl.id())
        {
            let id = hl.id();
            let q = pod_queue_id(hl);
            crate::host::frame_compiler::pod_record_root_sig(id, q, true, &g.root);
            crate::host::frame_compiler::pod_record_pso(id, q, &g.pso);
            let mut last_src_gpu = u64::MAX;
            let mut last_upload_gpu = u64::MAX;
            let mut last_dst_gpu = u64::MAX;
            for b in batches {
                if b.job_count == 0 {
                    continue;
                }
                let src_gpu = unsafe { b.src_buf.GetGPUVirtualAddress() };
                let dst_gpu = unsafe { b.dst_buf.GetGPUVirtualAddress() };
                let header = [b.job_count, b.jobs_offset_dw, 0u32, 0u32];
                crate::host::frame_compiler::pod_record_root_constants(id, q, true, 0, 0, &header);
                if src_gpu != last_src_gpu {
                    crate::host::frame_compiler::pod_record_bind_table(
                        id,
                        q,
                        crate::host::frame_compiler::BIND_CMP_SRV,
                        1,
                        src_gpu,
                    );
                    last_src_gpu = src_gpu;
                }
                if b.upload_gpu != last_upload_gpu {
                    crate::host::frame_compiler::pod_record_bind_table(
                        id,
                        q,
                        crate::host::frame_compiler::BIND_CMP_SRV,
                        2,
                        b.upload_gpu,
                    );
                    last_upload_gpu = b.upload_gpu;
                }
                if dst_gpu != last_dst_gpu {
                    crate::host::frame_compiler::pod_record_bind_table(
                        id,
                        q,
                        crate::host::frame_compiler::BIND_CMP_UAV,
                        3,
                        dst_gpu,
                    );
                    last_dst_gpu = dst_gpu;
                }
                pod_record_dispatch_op(id, q, b.job_count.div_ceil(64), 1, 1);
            }
        } else {
            // SAFETY: open command list; `g.root` and `g.pso` are immortal; all batch buffers are live.
            unsafe {
                list.SetComputeRootSignature(&g.root);
                list.SetPipelineState(&g.pso);
                let mut last_src_gpu = u64::MAX;
                let mut last_upload_gpu = u64::MAX;
                let mut last_dst_gpu = u64::MAX;
                for b in batches {
                    if b.job_count == 0 {
                        continue;
                    }
                    let src_gpu = b.src_buf.GetGPUVirtualAddress();
                    let dst_gpu = b.dst_buf.GetGPUVirtualAddress();
                    let header = [b.job_count, b.jobs_offset_dw, 0u32, 0u32];
                    list.SetComputeRoot32BitConstants(0, 4, header.as_ptr().cast(), 0);
                    if src_gpu != last_src_gpu {
                        list.SetComputeRootShaderResourceView(1, src_gpu);
                        last_src_gpu = src_gpu;
                    }
                    if b.upload_gpu != last_upload_gpu {
                        list.SetComputeRootShaderResourceView(2, b.upload_gpu);
                        last_upload_gpu = b.upload_gpu;
                    }
                    if dst_gpu != last_dst_gpu {
                        list.SetComputeRootUnorderedAccessView(3, dst_gpu);
                        last_dst_gpu = dst_gpu;
                    }
                    list.Dispatch(b.job_count.div_ceil(64), 1, 1);
                }
            }
        }
    }

    // 3. Batched post-barrier (`COMPUTE_SHADING UAV -> EXECUTE_INDIRECT INDIRECT_ARGUMENT`)
    //    across all unique destination scratch buffers (reusing `dst_raws` collected above).
    // SAFETY: open command list; every `dst_buf` stays alive inside `batches`.
    unsafe {
        emit_borrowed_buffer_barriers_pod(
            pod_host,
            list7,
            dst_raws,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        );
    }
}

/// Appends a 16-byte-aligned 12-dword [`crate::host::workgraphs::IndirectClampRecord`]
/// onto an MDEI upload word buffer (`g_src1`) for `MDEI_FLAG_CHAIN_CLAMP` chaining,
/// returning the dword offset (`clamp_record_off_dw`) or `None` if `words` would
/// exceed `u32` byte-offset range.
#[allow(dead_code)]
pub(crate) fn mdei_pack_chained_clamp(
    words: &mut Vec<u32>,
    clamp: crate::host::workgraphs::IndirectClampRecord,
) -> Option<u32> {
    let aligned_len = words.len().checked_add(3)? & !3;
    let end_bytes = aligned_len.checked_add(12)?.checked_mul(4)?;
    if end_bytes > u32::MAX as usize {
        return None;
    }
    words.resize(aligned_len, 0);
    let off_dw = aligned_len as u32;
    words.extend_from_slice(&clamp.to_dwords());
    Some(off_dw)
}

/// Records an MDEI gather batch chained with a disjoint `IndirectClampSplitNode`
/// clamp on the same `(src_buf, dst_buf)` pair (`V5-B3`):
/// - When D3D12 Work Graphs 1.0 are active (`list10.is_some()`), emits ONE fused
///   `DispatchGraph` using `MDEI_FLAG_CHAIN_CLAMP` (`MdeiGatherNode -> IndirectClampSplitNode`)
///   with ONE pre-barrier on `src_buf` and ONE post-barrier on `dst_buf`.
/// - Otherwise falls back cleanly to standard `record_mdei_gather_batches` +
///   `record_passes` CS clamp.
#[allow(dead_code)]
pub(crate) fn record_mdei_gather_with_chained_clamp(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    list10: Option<&ID3D12GraphicsCommandList10>,
    is_compute_queue: bool,
    batch: &MdeiDispatchBatch,
    chained: &crate::host::workgraphs::MdeiChainedClampSpec,
    pod_host: Option<&HostList>,
) -> bool {
    use windows::core::Interface;

    if batch.job_count == 0 {
        return false;
    }
    let pod_only = pod_host.is_some_and(|hl| pod_skip_worker_com(hl.id()));
    let wg_ready = !pod_only && crate::host::workgraphs::ready() && list10.is_some();
    if wg_ready
        && crate::host::workgraphs::build_mdei_gather_record(batch.job_count, batch.jobs_offset_dw, Some(chained))
            .is_some()
    {
        let src_raw = [batch.src_buf.as_raw() as usize];
        let sync_before = if is_compute_queue {
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
                | D3D12_BARRIER_SYNC_COPY
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
        } else {
            D3D12_BARRIER_SYNC_ALL_SHADING
                | D3D12_BARRIER_SYNC_COPY
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
        };
        let access_before = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;
        // SAFETY: open command list; `batch.src_buf` stays alive across the call.
        unsafe {
            emit_borrowed_buffer_barriers(
                list7,
                &src_raw,
                sync_before,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                access_before,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            );
        }
        if crate::host::workgraphs::dispatch_mdei_gather_chained(
            list,
            list10,
            is_compute_queue,
            batch,
            chained,
        ) {
            let dst_raw = [batch.dst_buf.as_raw() as usize];
            // SAFETY: open command list; `batch.dst_buf` stays alive across the call.
            unsafe {
                emit_borrowed_buffer_barriers(
                    list7,
                    &dst_raw,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                );
            }
            return true;
        }
    }

    // Seamless fallback when Work Graphs are off/unavailable: run MDEI gather, then CS clamp.
    let Some(c) = clamp() else {
        return false;
    };
    let rec = chained.clamp;
    if rec.records == 0 || (rec.has_count & 1) != 0 || !workgraph_clamp_eligible(rec.has_count) {
        return false;
    }
    let Some(bytes) = validate_layout(
        (rec.kind, rec.stride, rec.records),
        u64::from(rec.args_offset),
        None,
    ) else {
        return false;
    };
    let Some(dst_bytes) = clamp_dst_bytes(rec.has_count, bytes, rec.records) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources inside `batch`.
    let (src_base, dst_base) = unsafe { (batch.src_buf.GetGPUVirtualAddress(), batch.dst_buf.GetGPUVirtualAddress()) };
    let Some((src_gpu, args_offset)) = resolve_clamp_va_window(src_base, u64::from(rec.args_offset), bytes) else {
        return false;
    };
    let Some(dst_gpu) = resolve_clamp_dst_va(dst_base, 0, dst_bytes) else {
        return false;
    };
    let budget = if clamp_uses_budget(rec.has_count) {
        if chained.budget_gpu == 0 {
            return false;
        }
        chained.budget_gpu
    } else if chained.budget_gpu != 0 {
        chained.budget_gpu
    } else {
        dst_gpu
    };
    if !budget.is_multiple_of(4) {
        return false;
    }
    record_mdei_gather_batches_inner(
        list,
        list7,
        list10,
        is_compute_queue,
        std::slice::from_ref(batch),
        pod_host,
    );
    let dst_raw = [batch.dst_buf.as_raw() as usize];
    // SAFETY: open command list; `batch.dst_buf` stays alive across the call.
    // `record_mdei_gather_batches` transitioned `dst_buf` to `INDIRECT_ARGUMENT`; transition
    // back to `UNORDERED_ACCESS` before `record_passes` writes the disjoint clamped range.
    unsafe {
        emit_borrowed_buffer_barriers_pod(
            pod_host,
            list7,
            &dst_raw,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        );
    }
    let constants = [rec.kind, rec.stride, rec.records, args_offset, rec.has_count, rec.count_offset, 0];
    record_passes(c, list, budget, &[(src_gpu, src_gpu, dst_gpu, constants, rec.records)], pod_host);
    // SAFETY: open command list; `batch.dst_buf` stays alive across the call.
    unsafe {
        emit_borrowed_buffer_barriers_pod(
            pod_host,
            list7,
            &dst_raw,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        );
    }
    true
}

/// Maximum distinct source indirect argument buffers supported in one stack-only
/// in-line mid-list MDEI gather dispatch (`record_mdei_gather_inline` / `record_corner_mdei_gather_inline`).
pub(crate) const MDEI_MAX_INLINE_SRCS: usize = 16;

/// `V3-4.2`: Records an **in-line mid-list** `gather_cs` compaction directly on
/// `list` / `list7` right before `ExecuteIndirect(N)` (unlocking `skip_prior_write`
/// draws produced earlier on the same `HostList`!).
///
/// Enforces compute-queue-safe `SyncBefore` masks AND includes a `dst_buf` WAR
/// barrier (`EXECUTE_INDIRECT INDIRECT_ARGUMENT -> COMPUTE_SHADING UNORDERED_ACCESS`)
/// inside the pre-barrier group so consecutive in-line/prelude batches across the
/// same `ExecuteCommandLists` submission stay 100% D3D12 Debug Layer clean.
/// Caller is responsible for restoring title PSO (and Compute Root Sig + args on
/// compute runs) immediately after this returns `true`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_mdei_gather_inline(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    is_compute_queue: bool,
    src_raws: &[usize],
    dst_buf: &ID3D12Resource,
    upload_gpu: u64,
    jobs_per_src: &[(usize, u32, u32)],
    pod_host: Option<&HostList>,
) -> bool {
    let Some(g) = mdei_gather() else {
        return false;
    };
    record_mdei_gather_inline_inner(
        list,
        list7,
        is_compute_queue,
        g,
        src_raws,
        dst_buf,
        upload_gpu,
        jobs_per_src,
        None,
        pod_host,
    )
}

/// Records one batched **in-line** `CORNER_MDEI_GATHER_SOURCE` compaction directly on
/// `list` / `list7`, emitting `[verts_per_group, clamped_gx, 0, 0]` for all `N`
/// batched `CornerVs` draws with ONE pre-barrier group, ONE RS/PSO bind, ONE compute
/// dispatch per unique source buffer, and ONE `COMPUTE -> EXECUTE_INDIRECT` post-barrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_corner_mdei_gather_inline(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    is_compute_queue: bool,
    src_raws: &[usize],
    dst_buf: &ID3D12Resource,
    upload_gpu: u64,
    jobs_per_src: &[(usize, u32, u32)],
    verts_per_group: u32,
    pod_host: Option<&HostList>,
) -> bool {
    if verts_per_group == 0 {
        return false;
    }
    let Some(g) = corner_mdei_gather() else {
        return false;
    };
    record_mdei_gather_inline_inner(
        list,
        list7,
        is_compute_queue,
        g,
        src_raws,
        dst_buf,
        upload_gpu,
        jobs_per_src,
        Some(verts_per_group),
        pod_host,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_mdei_gather_inline_inner(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    is_compute_queue: bool,
    g: &MdeiGather,
    src_raws: &[usize],
    dst_buf: &ID3D12Resource,
    upload_gpu: u64,
    jobs_per_src: &[(usize, u32, u32)],
    corner_verts_per_group: Option<u32>,
    pod_host: Option<&HostList>,
) -> bool {
    use windows::core::Interface;

    if jobs_per_src.is_empty() || jobs_per_src.len() > MDEI_MAX_INLINE_SRCS {
        return false;
    }

    // 1. Batched pre-barrier: unique `src_buf`s (producer -> COMPUTE SRV) +
    //    `dst_buf` WAR (`EXECUTE_INDIRECT INDIRECT_ARGUMENT -> COMPUTE UAV`).
    //    Zero heap allocations and zero COM AddRef/Release atomics for <= 16 sources.
    let sync_before = if is_compute_queue {
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    } else {
        D3D12_BARRIER_SYNC_ALL_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    };
    let access_before = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;
    let mut pre_barriers = [const { std::mem::MaybeUninit::<D3D12_BUFFER_BARRIER>::uninit() }; MDEI_MAX_INLINE_SRCS + 1];
    let mut pre_n = 0usize;
    let mut src_gpus = [(0u64, 0u32, 0u32); MDEI_MAX_INLINE_SRCS];
    let mut src_n = 0usize;
    for &(src_idx, jobs_off_dw, job_count) in jobs_per_src {
        if job_count == 0 {
            continue;
        }
        let raw = src_raws[src_idx] as *mut std::ffi::c_void;
        // SAFETY: all `src_raws` are held alive on `HostList` until reset; borrowing
        // raw COM pointer inside `ManuallyDrop` (never dropped) avoids AddRef/Release atomics.
        let Some(src_res) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else {
            return false;
        };
        let src_gpu = unsafe { src_res.GetGPUVirtualAddress() };
        src_gpus[src_n] = (src_gpu, jobs_off_dw, job_count);
        src_n += 1;
        if crate::heapfeed::is_l0_buffer_raw(src_raws[src_idx]) {
            continue;
        }
        let borrowed_res = unsafe { ID3D12Resource::from_raw(raw) };
        pre_barriers[pre_n].write(D3D12_BUFFER_BARRIER {
            SyncBefore: sync_before,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: access_before,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            pResource: std::mem::ManuallyDrop::new(Some(borrowed_res)),
            Offset: 0,
            Size: u64::MAX,
        });
        pre_n += 1;
    }
    if src_n == 0 {
        return false;
    }
    // SAFETY: `dst_buf` is immortal `&'static ID3D12Resource`; never dropped via `ManuallyDrop`.
    let dst_borrowed = unsafe { ID3D12Resource::from_raw(dst_buf.as_raw()) };
    pre_barriers[pre_n].write(D3D12_BUFFER_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        pResource: std::mem::ManuallyDrop::new(Some(dst_borrowed)),
        Offset: 0,
        Size: u64::MAX,
    });
    pre_n += 1;
    let pre_group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: pre_n as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: pre_barriers.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
        },
    };
    let dst_gpu = unsafe { dst_buf.GetGPUVirtualAddress() };
    let pod_only = pod_host.is_some_and(|hl| pod_skip_worker_com(hl.id()));
    if let Some(hl) = pod_host
        && pod_only
    {
        if !hl.has_unrecorded_barriers() {
            let id = hl.id();
            let q = pod_queue_id(hl);
            let mut pod_pre = Vec::with_capacity(src_n + 1);
            let mut ok = true;
            for &(src_idx, _, job_count) in jobs_per_src {
                if job_count == 0 {
                    continue;
                }
                if !pod_push_borrowed_buffer_barrier(
                    &mut pod_pre,
                    src_raws[src_idx],
                    sync_before,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    access_before,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                ) {
                    ok = false;
                    break;
                }
            }
            if ok {
                pod_pre.push((
                    dst_buf.clone(),
                    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    0,
                    u64::MAX,
                ));
                crate::host::frame_compiler::pod_record_enhanced_barriers(id, q, &[], &pod_pre);
                crate::host::frame_compiler::pod_record_root_sig(id, q, true, &g.root);
                crate::host::frame_compiler::pod_record_pso(id, q, &g.pso);
                crate::host::frame_compiler::pod_record_bind_table(
                    id,
                    q,
                    crate::host::frame_compiler::BIND_CMP_SRV,
                    2,
                    upload_gpu,
                );
                crate::host::frame_compiler::pod_record_bind_table(
                    id,
                    q,
                    crate::host::frame_compiler::BIND_CMP_UAV,
                    3,
                    dst_gpu,
                );
                for &(src_gpu, jobs_off_dw, job_count) in &src_gpus[..src_n] {
                    let header = match corner_verts_per_group {
                        Some(vpg) => corner_mdei_header(job_count, jobs_off_dw, vpg),
                        None => [job_count, jobs_off_dw, 0u32, 0u32],
                    };
                    crate::host::frame_compiler::pod_record_root_constants(
                        id, q, true, 0, 0, &header,
                    );
                    crate::host::frame_compiler::pod_record_bind_table(
                        id,
                        q,
                        crate::host::frame_compiler::BIND_CMP_SRV,
                        1,
                        src_gpu,
                    );
                    pod_record_dispatch_op(id, q, job_count.div_ceil(64), 1, 1);
                }
                crate::host::frame_compiler::pod_record_enhanced_barriers(
                    id,
                    q,
                    &[],
                    &[(
                        dst_buf.clone(),
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                        D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                        D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32,
                        0,
                        u64::MAX,
                    )],
                );
                return true;
            }
        }
        hl.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::Indirect);
    }

    // SAFETY: open list; `pre_barriers[..pre_n]` initialized with live borrowed COM pointers.
    unsafe { list7.Barrier(&[pre_group]) };

    // 2. Bind gather CS once and dispatch per unique source buffer.
    // SAFETY: open list; `g.root`/`g.pso`/`dst_buf` are immortal; `upload_gpu` is fence-guarded.
    unsafe {
        list.SetComputeRootSignature(&g.root);
        list.SetPipelineState(&g.pso);
        list.SetComputeRootShaderResourceView(2, upload_gpu);
        list.SetComputeRootUnorderedAccessView(3, dst_gpu);
        for &(src_gpu, jobs_off_dw, job_count) in &src_gpus[..src_n] {
            let header = match corner_verts_per_group {
                Some(vpg) => corner_mdei_header(job_count, jobs_off_dw, vpg),
                None => [job_count, jobs_off_dw, 0u32, 0u32],
            };
            list.SetComputeRoot32BitConstants(0, 4, header.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, src_gpu);
            list.Dispatch(job_count.div_ceil(64), 1, 1);
        }
    }

    // 3. Post-barrier (`COMPUTE_SHADING UAV -> EXECUTE_INDIRECT INDIRECT_ARGUMENT`).
    let dst_borrowed2 = unsafe { ID3D12Resource::from_raw(dst_buf.as_raw()) };
    let post_barrier = D3D12_BUFFER_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        pResource: std::mem::ManuallyDrop::new(Some(dst_borrowed2)),
        Offset: 0,
        Size: u64::MAX,
    };
    let post_group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: &post_barrier,
        },
    };
    // SAFETY: open list; `dst_buf` is immortal, borrowed via `ManuallyDrop` (zero COM atomics).
    unsafe {
        list7.Barrier(&[post_group]);
    }
    true
}

// ============================================================================
// V5-D3: Render-Pass-Boundary Hoisted MDEI Gather (`PassGatherBatch` / `hoist_pass_gathers`)
// ============================================================================

/// Maximum total indirect draw gather jobs coalesced into a single render-pass
/// boundary compute pass (`1,024` 64-thread groups, well below D3D12's `65,535` X cap).
pub(crate) const PASS_GATHER_MAX_JOBS: u32 = 65_536;

/// Maximum distinct source/destination buffers tracked per render-pass gather batch.
pub(crate) const PASS_GATHER_MAX_BUFS: usize = 64;

/// Maximum single upload allocation accepted by [`GuardedRing`] (`quad_size / 2 = 4 MiB`).
const PASS_GATHER_MAX_UPLOAD_WORDS: usize =
    ((MDEI_RING_BYTES / (MDEI_QUADRANTS as u64 * 2)) / 4) as usize;

/// Stage 0 counter: indirect runs hoisted before Draw #0 via resource-scoped hazard
/// checking past disjoint mid-pass UAV writes (`LARP_MDEI_SCOPED_HAZARD=1`).
static MDEI_RESOURCE_SCOPED_SAVED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Stage 0 counter: total indirect draw jobs hoisted into `PrePass` `PassGatherBatch`
/// dispatches (`NS3-3.2`, `LARP_MDEI_PASS_HOIST=prepass`).
static MDEI_PREPASS_HOISTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Stage 0 counter: wasted `n == 1` solo direct-MDEI `[dir]` snapshots avoided
/// (`gtx1080-lead`: `+63.3..+189.7/f` wasted solo `[dir]` snapshots for `0.0..0.5/f`
/// `vbv_ibv_batches`!).
static MDEI_SOLO_SNAPSHOTS_AVOIDED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Returns cumulative indirect runs rescued past disjoint mid-pass draws.
#[inline]
pub(crate) fn mdei_resource_scoped_saved() -> u64 {
    MDEI_RESOURCE_SCOPED_SAVED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Records `jobs` indirect draw jobs hoisted by `hoist_pass_gathers`.
#[inline]
pub(crate) fn note_mdei_prepass_hoisted(jobs: u64) {
    if jobs != 0 {
        MDEI_PREPASS_HOISTED.fetch_add(jobs, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Records one avoided `n == 1` solo direct-MDEI `[dir]` snapshot.
#[inline]
pub(crate) fn note_mdei_solo_snapshot_avoided() {
    MDEI_SOLO_SNAPSHOTS_AVOIDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Stage 0 snapshot: `(mdei_prepass_hoisted, mdei_solo_snapshots_avoided)`.
#[inline]
#[allow(dead_code)]
pub(crate) fn mdei_stage0_stats() -> (u64, u64) {
    (
        MDEI_PREPASS_HOISTED.load(std::sync::atomic::Ordering::Relaxed),
        MDEI_SOLO_SNAPSHOTS_AVOIDED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Burn-in kill-switch (`LARP_MDEI_DIRECT_NO_SOLO`, default ON; `=0` restores
/// eager snapshot-on-Draw-#0 `[dir]` behavior for A/B).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn mdei_direct_no_solo_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = !std::env::var("LARP_MDEI_DIRECT_NO_SOLO").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// Lightweight 2-draw hysteresis gate preventing wasted `n == 1` solo direct-MDEI
/// `[dir]` snapshots: Draw #0 records only its compact key + args (`0` heap/snapshot
/// work). If Draw #1 breaks `(pso_raw, root_raw, kind)`, Draw #0 emits verbatim and
/// increments `mdei_solo_snapshots_avoided`. Only consecutive `n >= 2` runs promote
/// into full MDEI coalescing (`NS3-3.2`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum DirectMdeiRunGate {
    #[default]
    Idle,
    Armed {
        pso_raw: usize,
        root_raw: usize,
        kind: u32,
        args: [u32; 5],
    },
    Coalescing {
        pso_raw: usize,
        root_raw: usize,
        kind: u32,
    },
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectGateAction {
    /// Draw #0 stashed cleanly with zero `[dir]` snapshot taken.
    DeferSolo,
    /// Previous solo Draw #0 broke run; emit verbatim (`mdei_solo_snapshots_avoided += 1`).
    FlushSoloThenDefer([u32; 5], u32),
    /// Second consecutive matching draw arrived; promote pair into MDEI (`n >= 2`).
    PromotePair {
        first_args: [u32; 5],
        second_args: [u32; 5],
        kind: u32,
    },
    /// Already inside an active `>= 2` coalescing run.
    Append,
}

#[allow(dead_code)]
impl DirectMdeiRunGate {
    #[inline]
    pub(crate) fn observe(
        &mut self,
        pso_raw: usize,
        root_raw: usize,
        kind: u32,
        args: [u32; 5],
        min_run: usize,
    ) -> DirectGateAction {
        let min_r = min_run.max(2);
        match *self {
            Self::Idle => {
                *self = Self::Armed { pso_raw, root_raw, kind, args };
                DirectGateAction::DeferSolo
            }
            Self::Armed {
                pso_raw: p0,
                root_raw: r0,
                kind: k0,
                args: a0,
            } => {
                if p0 == pso_raw && r0 == root_raw && k0 == kind && min_r <= 2 {
                    *self = Self::Coalescing { pso_raw, root_raw, kind };
                    DirectGateAction::PromotePair {
                        first_args: a0,
                        second_args: args,
                        kind,
                    }
                } else {
                    note_mdei_solo_snapshot_avoided();
                    *self = Self::Armed { pso_raw, root_raw, kind, args };
                    DirectGateAction::FlushSoloThenDefer(a0, k0)
                }
            }
            Self::Coalescing {
                pso_raw: p0,
                root_raw: r0,
                kind: k0,
            } => {
                if p0 == pso_raw && r0 == root_raw && k0 == kind {
                    DirectGateAction::Append
                } else {
                    *self = Self::Armed { pso_raw, root_raw, kind, args };
                    DirectGateAction::DeferSolo
                }
            }
        }
    }

    #[inline]
    pub(crate) fn flush_pending(&mut self) -> Option<([u32; 5], u32)> {
        match std::mem::take(self) {
            Self::Armed { args, kind, .. } => {
                note_mdei_solo_snapshot_avoided();
                Some((args, kind))
            }
            _ => None,
        }
    }
}

/// Pure helper determining whether an indirect draw may hoist into `PassGatherBatch`
/// ahead of Draw #0 of the current RenderGraph pass without risking a mid-pass
/// `gather_cs` WFI switch (`NS3-3.2`).
#[inline]
pub(crate) const fn pass_gather_prepass_hoist_allowed(
    pass_hoist_on: bool,
    scoped_hazard_on: bool,
    pass_boundary_epoch: u64,
    cur_ind_epoch: u64,
    pass_has_drawn: bool,
    prepass_pending: bool,
) -> bool {
    if !pass_hoist_on {
        return false;
    }
    let epoch_ok = pass_boundary_epoch == u64::MAX || cur_ind_epoch == pass_boundary_epoch;
    if !epoch_ok {
        return false;
    }
    !pass_has_drawn || (scoped_hazard_on && prepass_pending)
}

fn parse_mdei_scoped_hazard(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Kill-switch (`LARP_MDEI_SCOPED_HAZARD`, default ON; `=0` reverts to blanket
/// `pass_has_drawn` rejection).
#[inline(always)]
pub(crate) fn mdei_scoped_hazard_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = parse_mdei_scoped_hazard(
                std::env::var("LARP_MDEI_SCOPED_HAZARD").ok().as_deref(),
            );
            tracing::info!(
                on,
                "indirect: resource-scoped MDEI hazard hoisting (LARP_MDEI_SCOPED_HAZARD, FN2-GFX.2)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// Byte-range UAV/buffer write emitted by an earlier draw inside the same render pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScopedBufferWrite {
    pub buf_raw: usize,
    pub start: u64,
    pub end: u64,
    pub write_epoch: u64,
}

/// Kill switch for render-pass-boundary hoisted MDEI gathers (`LARP_MDEI_PASS_HOIST`:
/// `prepass` (default: multi-PSO coalesced strictly before Draw #0) / `legacy` /
/// `multirun` (deprecated A/B bisection) / `0` (off)).
/// `LARP_MDEI_INLINE` remains strictly default OFF (Bucket 4 on RTX 3080 Ti & Pascal).
#[inline(always)]
pub(crate) fn mdei_pass_hoist_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    if !mdei_enabled() {
        return false;
    }
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = !std::env::var("LARP_MDEI_PASS_HOIST").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// Reason [`PassGatherBatch::push_run`] rejected a deferred gather request.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassGatherReject {
    /// Run contained zero draws.
    Empty,
    /// Source buffer was written AFTER the pass boundary (`src_write_epoch > pass_boundary_epoch`);
    /// hoisting before the render pass would read stale arguments.
    MidPassWrite,
    /// Source and destination resolved to the same raw buffer pointer (self-alias hazard).
    AliasHazard,
    /// Invalid `args_len`, `stride_dw`, buffer pointer, alignment, or `prefix_words` length.
    InvalidLayout,
    /// Byte or dword offset overflowed `u32` (shader index limit) or `u64` GPU VA range.
    OffsetOverflow,
    /// Destination `[dst_off, dst_off + dst_bytes)` overlaps an already-queued run on the same `dst_buf`.
    DstOverlap,
    /// Batch exceeded [`PASS_GATHER_MAX_JOBS`], [`PASS_GATHER_MAX_BUFS`], or upload ring quadrant limit.
    CapacityExceeded,
}

/// Optional clamp VA validation metadata for an indirect draw run queued into [`PassGatherBatch`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassGatherClampCheck {
    pub kind: u32,
    pub stride: u32,
    pub records: u32,
    pub src_gpu_base: u64,
    pub src_offset: u64,
    pub dst_gpu_base: u64,
    pub dst_offset: u64,
    pub count_gpu_and_offset: Option<(u64, u64)>,
    pub budget_gpu: u64,
    pub how: u32,
}

impl PassGatherClampCheck {
    /// Validates layout, alignment, `u32` shader-offset window, and non-wrapping 64-bit
    /// GPU virtual addresses for a clamped indirect run (`W12A-12` + `V5-D3`).
    #[allow(dead_code)]
    pub(crate) fn validate(&self) -> Result<u64, PassGatherReject> {
        let src_bytes = validate_layout(
            (self.kind, self.stride, self.records),
            self.src_offset,
            self.count_gpu_and_offset.map(|(_, off)| off),
        )
        .ok_or(PassGatherReject::InvalidLayout)?;
        let dst_bytes = clamp_dst_bytes(self.how, src_bytes, self.records)
            .ok_or(PassGatherReject::OffsetOverflow)?;
        if clamp_uses_budget(self.how) && (self.budget_gpu == 0 || !self.budget_gpu.is_multiple_of(4)) {
            return Err(PassGatherReject::InvalidLayout);
        }
        resolve_clamp_va_window(self.src_gpu_base, self.src_offset, src_bytes)
            .ok_or(PassGatherReject::OffsetOverflow)?;
        resolve_clamp_dst_va(self.dst_gpu_base, self.dst_offset, dst_bytes)
            .ok_or(PassGatherReject::OffsetOverflow)?;
        if let Some((count_base, count_off)) = self.count_gpu_and_offset {
            resolve_clamp_va_window(count_base, count_off, 4)
                .ok_or(PassGatherReject::OffsetOverflow)?;
        }
        Ok(dst_bytes)
    }
}

/// Borrowed descriptor for one deferred MDEI gather run collected during a render pass.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassGatherRunDesc<'a> {
    /// Raw live `ID3D12Resource` pointer of the title's indirect-argument source buffer.
    pub src_buf_raw: usize,
    /// Raw live `ID3D12Resource` pointer of the MDEI destination scratch ring slice.
    pub dst_buf_raw: usize,
    /// Byte offset inside `dst_buf_raw` allocated for this run's compacted command records.
    pub dst_off: u64,
    /// Stride of each compacted MDEI command record in dwords (`>= prefix_dw + args_len`).
    pub stride_dw: u32,
    /// Number of CPU-packed root/IBV/VBV prefix dwords per draw.
    pub prefix_dw: u32,
    /// Number of GPU-copied indirect argument dwords per draw (`3` = Dispatch/Mesh, `4` = Draw, `5` = DrawIndexed).
    pub args_len: u32,
    /// Last command-list write epoch touching `src_buf_raw` (`0` = written on a prior list;
    /// `<= pass_boundary_epoch` = prior write resolved before the render pass started).
    pub src_write_epoch: u64,
    /// Per-draw byte offsets inside `src_buf_raw`.
    pub src_offsets: &'a [u64],
    /// Contiguous CPU-packed prefix words (`src_offsets.len() * prefix_dw` dwords).
    pub prefix_words: &'a [u32],
    /// Non-zero for Tier-A `CornerVs` arg-expansion (`corner_mdei_gather()` using
    /// [`corner_mdei_header`]); `0` selects regular `mdei_gather()`.
    pub corner_vpg: u32,
}

/// Role of one buffer barrier in a [`PassGatherPlan`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassGatherBarrierRole {
    /// Pre-gather source read readiness: prior UAV/Copy writer -> `COMPUTE_SHADING / SHADER_RESOURCE`.
    SrcReadReady,
    /// Pre-gather destination WAR guard: `EXECUTE_INDIRECT / INDIRECT_ARGUMENT` -> `COMPUTE_SHADING / UNORDERED_ACCESS`.
    DstWriteWar,
    /// Post-gather indirect fetch readiness: `COMPUTE_SHADING / UNORDERED_ACCESS` -> `EXECUTE_INDIRECT / INDIRECT_ARGUMENT`.
    DstIndirectReady,
}

/// Exact D3D12 Enhanced Buffer Barrier specification emitted by [`hoist_pass_gathers`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassGatherBarrierSpec {
    pub buf_raw: usize,
    pub role: PassGatherBarrierRole,
    pub sync_before: D3D12_BARRIER_SYNC,
    pub sync_after: D3D12_BARRIER_SYNC,
    pub access_before: D3D12_BARRIER_ACCESS,
    pub access_after: D3D12_BARRIER_ACCESS,
}

/// One coalesced `gather_cs` / `corner_mdei_gather` compute dispatch covering all
/// pass draws sharing `(src_buf_raw, dst_buf_raw, corner_vpg)`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassGatherDispatchSpec {
    pub src_buf_raw: usize,
    pub dst_buf_raw: usize,
    pub jobs_offset_dw: u32,
    pub job_count: u32,
    pub groups_x: u32,
    /// `0` = regular `mdei_gather()`, `> 0` = `corner_mdei_gather()` with `corner_mdei_header`.
    pub corner_vpg: u32,
}

/// Deterministic compiled execution plan for one render-pass-boundary hoisted MDEI gather.
/// Ordering invariant: `pre_barriers` (1 barrier group) -> `dispatches` (1 RS+PSO bind,
/// 1 coalesced `Dispatch` per unique `(src_buf, dst_buf)`) -> `post_barriers` (1 barrier group),
/// emitted immediately BEFORE the render pass starts (ZERO mid-pass Gfx<->Compute switches).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct PassGatherPlan {
    pub pre_barriers: Vec<PassGatherBarrierSpec>,
    pub dispatches: Vec<PassGatherDispatchSpec>,
    pub post_barriers: Vec<PassGatherBarrierSpec>,
    pub upload_words: Vec<u32>,
    pub total_jobs: u32,
    pub prior_write_jobs: u32,
}

#[derive(Clone, Copy)]
struct PassGatherDstRange {
    dst_idx: u16,
    start: u64,
    end: u64,
}

#[derive(Clone, Copy)]
struct PassGatherJob {
    raw: MdeiRawJob,
    corner_vpg: u32,
}

/// Reusable render-pass-boundary MDEI gather batcher (`V5-D3` / Cycle 6C `CornerVs`).
///
/// Collects deferred `gather_cs` and `corner_mdei_gather` argument-copy requests across
/// all eligible indirect draw runs of a render pass (including prior-write-resolved slots
/// whose source writes occurred earlier on the same `HostList` before `pass_boundary_epoch`,
/// eliminating `skip_prior_write` and mid-pass `CornerVs` Gfx<->Compute WFI switches).
#[allow(dead_code)]
#[derive(Default)]
pub(crate) struct PassGatherBatch {
    pass_boundary_epoch: u64,
    src_bufs: Vec<usize>,
    dst_bufs: Vec<usize>,
    dst_ranges: Vec<PassGatherDstRange>,
    prefix_words: Vec<u32>,
    jobs: Vec<PassGatherJob>,
    has_corner_jobs: bool,
    run_count: usize,
    prior_write_jobs: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PassGatherCheckpoint {
    src_bufs: usize,
    dst_bufs: usize,
    dst_ranges: usize,
    prefix_words: usize,
    jobs: usize,
    has_corner_jobs: bool,
    run_count: usize,
    prior_write_jobs: u32,
}

#[allow(dead_code)]
impl PassGatherBatch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Captures the current lengths/counters so multi-run staging can roll back atomically on overflow.
    #[inline]
    pub(crate) fn checkpoint(&self) -> PassGatherCheckpoint {
        PassGatherCheckpoint {
            src_bufs: self.src_bufs.len(),
            dst_bufs: self.dst_bufs.len(),
            dst_ranges: self.dst_ranges.len(),
            prefix_words: self.prefix_words.len(),
            jobs: self.jobs.len(),
            has_corner_jobs: self.has_corner_jobs,
            run_count: self.run_count,
            prior_write_jobs: self.prior_write_jobs,
        }
    }

    /// Restores the batch to a previously captured [`PassGatherCheckpoint`].
    #[inline]
    pub(crate) fn rollback(&mut self, cp: PassGatherCheckpoint) {
        self.src_bufs.truncate(cp.src_bufs);
        self.dst_bufs.truncate(cp.dst_bufs);
        self.dst_ranges.truncate(cp.dst_ranges);
        self.prefix_words.truncate(cp.prefix_words);
        self.jobs.truncate(cp.jobs);
        self.has_corner_jobs = cp.has_corner_jobs;
        self.run_count = cp.run_count;
        self.prior_write_jobs = cp.prior_write_jobs;
    }

    /// Resets and arms the batch for a new render pass starting at `pass_boundary_epoch`.
    pub(crate) fn begin_pass(&mut self, pass_boundary_epoch: u64) {
        self.clear();
        self.pass_boundary_epoch = pass_boundary_epoch;
    }

    /// Clears queued jobs while retaining allocated backing capacity for zero-alloc reuse.
    pub(crate) fn clear(&mut self) {
        self.src_bufs.clear();
        self.dst_bufs.clear();
        self.dst_ranges.clear();
        self.prefix_words.clear();
        self.jobs.clear();
        self.has_corner_jobs = false;
        self.run_count = 0;
        self.prior_write_jobs = 0;
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    #[inline]
    pub(crate) fn job_count(&self) -> u32 {
        self.jobs.len() as u32
    }

    #[inline]
    pub(crate) fn run_count(&self) -> usize {
        self.run_count
    }

    #[inline]
    pub(crate) fn prior_write_jobs(&self) -> u32 {
        self.prior_write_jobs
    }

    #[inline]
    pub(crate) fn pass_boundary_epoch(&self) -> u64 {
        self.pass_boundary_epoch
    }

    /// Validates and appends one deferred MDEI draw run to this render pass's hoisted
    /// gather batch. Leaves `self` completely unmodified on any `Err`.
    pub(crate) fn push_run(&mut self, desc: PassGatherRunDesc<'_>) -> Result<u32, PassGatherReject> {
        let count = desc.src_offsets.len();
        if count == 0 {
            return Err(PassGatherReject::Empty);
        }
        if desc.src_write_epoch > self.pass_boundary_epoch {
            return Err(PassGatherReject::MidPassWrite);
        }
        if desc.src_buf_raw == 0 || desc.dst_buf_raw == 0 {
            return Err(PassGatherReject::InvalidLayout);
        }
        if desc.src_buf_raw == desc.dst_buf_raw {
            return Err(PassGatherReject::AliasHazard);
        }
        if desc.corner_vpg != 0 {
            if desc.args_len != 4 {
                return Err(PassGatherReject::InvalidLayout);
            }
        } else if !(3..=5).contains(&desc.args_len) {
            return Err(PassGatherReject::InvalidLayout);
        }
        let min_stride = desc
            .prefix_dw
            .checked_add(desc.args_len)
            .ok_or(PassGatherReject::OffsetOverflow)?;
        if desc.stride_dw < min_stride {
            return Err(PassGatherReject::InvalidLayout);
        }
        let expected_prefix = count
            .checked_mul(desc.prefix_dw as usize)
            .ok_or(PassGatherReject::OffsetOverflow)?;
        if desc.prefix_words.len() != expected_prefix {
            return Err(PassGatherReject::InvalidLayout);
        }
        let count_u32 = u32::try_from(count).map_err(|_| PassGatherReject::CapacityExceeded)?;
        let new_jobs = self
            .job_count()
            .checked_add(count_u32)
            .ok_or(PassGatherReject::CapacityExceeded)?;
        if new_jobs > PASS_GATHER_MAX_JOBS {
            return Err(PassGatherReject::CapacityExceeded);
        }
        if !desc.dst_off.is_multiple_of(4) {
            return Err(PassGatherReject::InvalidLayout);
        }
        let dst_bytes = u64::from(count_u32)
            .checked_mul(u64::from(desc.stride_dw))
            .and_then(|dw| dw.checked_mul(4))
            .ok_or(PassGatherReject::OffsetOverflow)?;
        let dst_end = desc
            .dst_off
            .checked_add(dst_bytes)
            .ok_or(PassGatherReject::OffsetOverflow)?;
        if dst_end > u64::from(u32::MAX) {
            return Err(PassGatherReject::OffsetOverflow);
        }
        // `CORNER_MDEI_GATHER_SOURCE` reads 3 dwords (12 B) from `src_args` and writes 4 dwords (16 B) to `dst_cmds`.
        let arg_bytes = if desc.corner_vpg != 0 {
            12
        } else {
            u64::from(desc.args_len) * 4
        };
        for &src_off in desc.src_offsets {
            if !src_off.is_multiple_of(4) {
                return Err(PassGatherReject::InvalidLayout);
            }
            let src_end = src_off
                .checked_add(arg_bytes)
                .ok_or(PassGatherReject::OffsetOverflow)?;
            if src_end > u64::from(u32::MAX) {
                return Err(PassGatherReject::OffsetOverflow);
            }
        }
        // Check upload ring single-alloc quadrant budget (`prefixes + 5-dw headers`).
        let new_prefix_len = self
            .prefix_words
            .len()
            .checked_add(desc.prefix_words.len())
            .ok_or(PassGatherReject::CapacityExceeded)?;
        let header_words = (new_jobs as usize)
            .checked_mul(5)
            .ok_or(PassGatherReject::CapacityExceeded)?;
        let total_upload_words = new_prefix_len
            .checked_add(header_words)
            .ok_or(PassGatherReject::CapacityExceeded)?;
        if total_upload_words > PASS_GATHER_MAX_UPLOAD_WORDS
            || total_upload_words.saturating_mul(4) > u32::MAX as usize
        {
            return Err(PassGatherReject::CapacityExceeded);
        }

        // Check source/dest distinct buffer caps & destination slice non-overlap BEFORE mutating.
        let src_existing = self.src_bufs.iter().position(|&r| r == desc.src_buf_raw);
        if src_existing.is_none() && self.src_bufs.len() >= PASS_GATHER_MAX_BUFS {
            return Err(PassGatherReject::CapacityExceeded);
        }
        let dst_existing = self.dst_bufs.iter().position(|&r| r == desc.dst_buf_raw);
        if dst_existing.is_none() && self.dst_bufs.len() >= PASS_GATHER_MAX_BUFS {
            return Err(PassGatherReject::CapacityExceeded);
        }
        if let Some(di) = dst_existing {
            let di_u16 = di as u16;
            if self
                .dst_ranges
                .iter()
                .any(|r| r.dst_idx == di_u16 && desc.dst_off < r.end && r.start < dst_end)
            {
                return Err(PassGatherReject::DstOverlap);
            }
        }

        // All validation passed — commit atomically.
        let src_idx = match src_existing {
            Some(i) => i as u16,
            None => {
                let i = self.src_bufs.len() as u16;
                self.src_bufs.push(desc.src_buf_raw);
                i
            }
        };
        let dst_idx = match dst_existing {
            Some(i) => i as u16,
            None => {
                let i = self.dst_bufs.len() as u16;
                self.dst_bufs.push(desc.dst_buf_raw);
                i
            }
        };
        self.dst_ranges.push(PassGatherDstRange {
            dst_idx,
            start: desc.dst_off,
            end: dst_end,
        });
        let base_prefix_dw = self.prefix_words.len() as u32;
        self.prefix_words.extend_from_slice(desc.prefix_words);
        let dst_base_dw = (desc.dst_off / 4) as u32;
        self.jobs.reserve(count);
        for (draw_i, &src_off) in desc.src_offsets.iter().enumerate() {
            let draw_u32 = draw_i as u32;
            self.jobs.push(PassGatherJob {
                raw: MdeiRawJob {
                    src_buf_idx: src_idx,
                    dst_buf_idx: dst_idx,
                    dst_dw: dst_base_dw + draw_u32 * desc.stride_dw,
                    src_dw: (src_off / 4) as u32,
                    prefix_dw: base_prefix_dw + draw_u32 * desc.prefix_dw,
                    prefix_len: desc.prefix_dw,
                    args_len: desc.args_len,
                },
                corner_vpg: desc.corner_vpg,
            });
        }
        if desc.corner_vpg != 0 {
            self.has_corner_jobs = true;
        }
        if desc.src_write_epoch > 0 {
            self.prior_write_jobs = self.prior_write_jobs.saturating_add(count_u32);
        }
        self.run_count += 1;
        Ok(count_u32)
    }

    /// Resource-scoped cross-draw pass-boundary hoisting (`FN2-GFX.2`).
    ///
    /// Unlike a blanket `pass_has_drawn` latch, allows an indirect batch to hoist
    /// before Draw #0 even when earlier draws touched **disjoint** UAVs/buffers —
    /// strictly rejecting (`MidPassWrite`) when:
    /// - `scoped_hazard_on` is `false` (`LARP_MDEI_SCOPED_HAZARD=0`) and any prior
    ///   draw wrote after `pass_boundary_epoch`, OR
    /// - any earlier draw wrote an overlapping byte range of `desc.src_buf_raw` or
    ///   `count_buf_raw` after `pass_boundary_epoch`.
    pub(crate) fn hoist_prepass_over_dag(
        &mut self,
        desc: PassGatherRunDesc<'_>,
        count_buf_raw: Option<usize>,
        prior_draw_writes: &[ScopedBufferWrite],
        scoped_hazard_on: bool,
    ) -> Result<u32, PassGatherReject> {
        let has_mid_pass_draw = prior_draw_writes
            .iter()
            .any(|w| w.write_epoch > self.pass_boundary_epoch);
        if has_mid_pass_draw {
            if !scoped_hazard_on {
                return Err(PassGatherReject::MidPassWrite);
            }
            let arg_bytes = u64::from(desc.args_len).saturating_mul(4);
            let src_conflicts = prior_draw_writes.iter().any(|w| {
                if w.write_epoch <= self.pass_boundary_epoch || w.buf_raw != desc.src_buf_raw {
                    return false;
                }
                desc.src_offsets.iter().any(|&off| {
                    let end = off.saturating_add(arg_bytes);
                    off < w.end && w.start < end
                })
            });
            let count_conflicts = count_buf_raw.is_some_and(|cb| {
                prior_draw_writes
                    .iter()
                    .any(|w| w.write_epoch > self.pass_boundary_epoch && w.buf_raw == cb)
            });
            if src_conflicts || count_conflicts {
                return Err(PassGatherReject::MidPassWrite);
            }
        }
        let pushed = self.push_run(desc)?;
        if has_mid_pass_draw {
            MDEI_RESOURCE_SCOPED_SAVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(pushed)
    }

    /// Compiles all queued pass draws into a single coalesced [`PassGatherPlan`]:
    /// - ONE deduplicated pre-barrier group (`src_buf`s `writer->COMPUTE SRV` +
    ///   `dst_buf`s `EXECUTE_INDIRECT->COMPUTE UAV` WAR),
    /// - ONE coalesced compute dispatch per unique `(src_buf, dst_buf)` pair
    ///   (1 single `Dispatch` when all runs in the pass share `(src_buf, dst_buf)`),
    /// - ONE deduplicated post-barrier group (`dst_buf`s `COMPUTE UAV -> EXECUTE_INDIRECT`).
    pub(crate) fn build_plan(&self, is_compute_queue: bool) -> Option<PassGatherPlan> {
        if self.jobs.is_empty() {
            return None;
        }
        let sync_before = if is_compute_queue {
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
                | D3D12_BARRIER_SYNC_COPY
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
        } else {
            D3D12_BARRIER_SYNC_ALL_SHADING
                | D3D12_BARRIER_SYNC_COPY
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
        };
        let access_before = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;

        let mut pre_barriers = Vec::with_capacity(self.src_bufs.len() + self.dst_bufs.len());
        for &src_raw in &self.src_bufs {
            pre_barriers.push(PassGatherBarrierSpec {
                buf_raw: src_raw,
                role: PassGatherBarrierRole::SrcReadReady,
                sync_before,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                access_before,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            });
        }
        let mut post_barriers = Vec::with_capacity(self.dst_bufs.len());
        for &dst_raw in &self.dst_bufs {
            pre_barriers.push(PassGatherBarrierSpec {
                buf_raw: dst_raw,
                role: PassGatherBarrierRole::DstWriteWar,
                sync_before: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                access_before: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            });
            post_barriers.push(PassGatherBarrierSpec {
                buf_raw: dst_raw,
                role: PassGatherBarrierRole::DstIndirectReady,
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            });
        }

        // Group jobs with all regular (`corner_vpg == 0`) first and all `CornerVs`
        // (`corner_vpg != 0`) second, then by `(src_buf_idx, dst_buf_idx, corner_vpg)`,
        // so each gather PSO binds at most once and consecutive dispatches reuse t0/u0.
        let mut sorted: Vec<PassGatherJob> = self.jobs.clone();
        if self.src_bufs.len() > 1 || self.dst_bufs.len() > 1 || self.has_corner_jobs {
            sorted.sort_unstable_by_key(|j| {
                (
                    j.corner_vpg != 0,
                    j.raw.src_buf_idx,
                    j.raw.dst_buf_idx,
                    j.corner_vpg,
                )
            });
        }

        let mut upload_words = Vec::with_capacity(self.prefix_words.len() + sorted.len() * 5);
        upload_words.extend_from_slice(&self.prefix_words);
        let mut dispatches = Vec::with_capacity(self.src_bufs.len().max(1));
        let mut idx = 0usize;
        while idx < sorted.len() {
            let key = (
                sorted[idx].raw.src_buf_idx,
                sorted[idx].raw.dst_buf_idx,
                sorted[idx].corner_vpg,
            );
            let jobs_offset_dw = upload_words.len() as u32;
            let mut job_count = 0u32;
            while idx < sorted.len()
                && (
                    sorted[idx].raw.src_buf_idx,
                    sorted[idx].raw.dst_buf_idx,
                    sorted[idx].corner_vpg,
                ) == key
            {
                let j = sorted[idx].raw;
                upload_words.extend_from_slice(&[
                    j.dst_dw,
                    j.src_dw,
                    j.prefix_dw,
                    j.prefix_len,
                    j.args_len,
                ]);
                job_count += 1;
                idx += 1;
            }
            dispatches.push(PassGatherDispatchSpec {
                src_buf_raw: self.src_bufs[usize::from(key.0)],
                dst_buf_raw: self.dst_bufs[usize::from(key.1)],
                jobs_offset_dw,
                job_count,
                groups_x: job_count.div_ceil(64),
                corner_vpg: key.2,
            });
        }

        Some(PassGatherPlan {
            pre_barriers,
            dispatches,
            post_barriers,
            upload_words,
            total_jobs: self.jobs.len() as u32,
            prior_write_jobs: self.prior_write_jobs,
        })
    }
}

/// Emits a mixed-role `D3D12_BARRIER_TYPE_BUFFER` group from `specs` using stack
/// storage for `<= MDEI_INLINE_BARRIER_CAP` entries and borrowed `ManuallyDrop` COM
/// pointers (zero heap allocations on steady state and zero COM `AddRef`/`Release`).
///
/// # Safety
/// `list7` must be open and every `spec.buf_raw` must be a live, non-null `ID3D12Resource`.
#[allow(dead_code)]
unsafe fn emit_pass_gather_barriers(
    list7: &ID3D12GraphicsCommandList7,
    specs: &[PassGatherBarrierSpec],
) {
    use windows::core::Interface;

    if specs.is_empty() {
        return;
    }
    let make = |s: &PassGatherBarrierSpec| {
        // SAFETY: caller guarantees `s.buf_raw` is a live `ID3D12Resource`; never dropped via `ManuallyDrop`.
        let borrowed = unsafe { ID3D12Resource::from_raw(s.buf_raw as *mut std::ffi::c_void) };
        D3D12_BUFFER_BARRIER {
            SyncBefore: s.sync_before,
            SyncAfter: s.sync_after,
            AccessBefore: s.access_before,
            AccessAfter: s.access_after,
            pResource: std::mem::ManuallyDrop::new(Some(borrowed)),
            Offset: 0,
            Size: u64::MAX,
        }
    };
    if specs.len() <= MDEI_INLINE_BARRIER_CAP {
        let mut buf =
            [const { std::mem::MaybeUninit::<D3D12_BUFFER_BARRIER>::uninit() }; MDEI_INLINE_BARRIER_CAP];
        let mut n = 0usize;
        for s in specs {
            if crate::heapfeed::is_l0_buffer_raw(s.buf_raw) {
                continue;
            }
            buf[n].write(make(s));
            n += 1;
        }
        if n == 0 {
            return;
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: n as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
            },
        };
        // SAFETY: `buf[..n]` is initialized with live borrowed resources.
        unsafe { list7.Barrier(&[group]) };
    } else {
        let buf: Vec<D3D12_BUFFER_BARRIER> = specs
            .iter()
            .filter(|s| !crate::heapfeed::is_l0_buffer_raw(s.buf_raw))
            .map(make)
            .collect();
        if buf.is_empty() {
            return;
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buf.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf.as_ptr(),
            },
        };
        // SAFETY: `buf` contains live borrowed resources wrapped in `ManuallyDrop`.
        unsafe { list7.Barrier(&[group]) };
    }
}

/// Records a compiled [`PassGatherPlan`] immediately BEFORE a render pass begins:
/// 1. ONE pre-barrier group (`plan.pre_barriers`),
/// 2. `mdei_gather` RS+PSO bind once for all `corner_vpg == 0` dispatches, then
///    `corner_mdei_gather` RS+PSO bind once for all `corner_vpg != 0` dispatches,
/// 3. ONE post-barrier group (`plan.post_barriers`: `COMPUTE UAV -> EXECUTE_INDIRECT`).
///
/// Caller is responsible for ensuring all raw `ID3D12Resource` pointers in `plan` stay
/// alive on the command list until fence landing and restoring title PSO/root state before
/// the render pass's first draw.
#[allow(dead_code)]
unsafe fn emit_pass_gather_barriers_pod(
    pod_host: Option<&HostList>,
    list7: &ID3D12GraphicsCommandList7,
    specs: &[PassGatherBarrierSpec],
) {
    if specs.is_empty() {
        return;
    }
    if let Some(hl) = pod_host
        && pod_skip_worker_com(hl.id())
    {
        if !hl.has_unrecorded_barriers() {
            let mut pod_bufs = Vec::with_capacity(specs.len());
            if specs.iter().all(|s| {
                pod_push_borrowed_buffer_barrier(
                    &mut pod_bufs,
                    s.buf_raw,
                    s.sync_before,
                    s.sync_after,
                    s.access_before,
                    s.access_after,
                )
            }) {
                if !pod_bufs.is_empty() {
                    crate::host::frame_compiler::pod_record_enhanced_barriers(
                        hl.id(),
                        pod_queue_id(hl),
                        &[],
                        &pod_bufs,
                    );
                }
                return;
            }
        }
        hl.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::Indirect);
    }
    unsafe { emit_pass_gather_barriers(list7, specs) };
}

#[allow(dead_code)]
pub(crate) fn record_pass_gather_plan(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    plan: &PassGatherPlan,
    pod_host: Option<&HostList>,
) -> bool {
    use windows::core::Interface;

    if plan.dispatches.is_empty() || plan.total_jobs == 0 {
        return false;
    }
    let need_regular = plan.dispatches.iter().any(|d| d.corner_vpg == 0);
    let need_corner = plan.dispatches.iter().any(|d| d.corner_vpg != 0);
    let regular_g = if need_regular {
        let Some(g) = mdei_gather() else {
            return false;
        };
        Some(g)
    } else {
        None
    };
    let corner_g = if need_corner {
        let Some(g) = corner_mdei_gather() else {
            return false;
        };
        Some(g)
    } else {
        None
    };
    let Some((_upload_buf, upload_gpu)) = mdei_alloc_upload(&plan.upload_words) else {
        return false;
    };
    // Resolve all GPU virtual addresses up front before emitting any barriers or dispatches
    // so failure cannot leave an unmatched pre-barrier on the list.
    let mut resolved: Vec<(u64, u64, u32, u32, u32, u32)> =
        Vec::with_capacity(plan.dispatches.len());
    for d in &plan.dispatches {
        let src_ptr = d.src_buf_raw as *mut std::ffi::c_void;
        let dst_ptr = d.dst_buf_raw as *mut std::ffi::c_void;
        // SAFETY: caller guarantees live `ID3D12Resource` pointers held by `HostList`.
        let (Some(src_res), Some(dst_res)) = (
            unsafe { ID3D12Resource::from_raw_borrowed(&src_ptr) },
            unsafe { ID3D12Resource::from_raw_borrowed(&dst_ptr) },
        ) else {
            return false;
        };
        let (src_gpu, dst_gpu) =
            unsafe { (src_res.GetGPUVirtualAddress(), dst_res.GetGPUVirtualAddress()) };
        if src_gpu == 0 || dst_gpu == 0 {
            return false;
        }
        resolved.push((
            src_gpu,
            dst_gpu,
            d.jobs_offset_dw,
            d.job_count,
            d.groups_x,
            d.corner_vpg,
        ));
    }

    // 1. ONE deduplicated pre-barrier group (sources -> COMPUTE SRV, dsts -> COMPUTE UAV WAR).
    // SAFETY: open command list; every buffer pointer in `plan` is live and validated above.
    unsafe { emit_pass_gather_barriers_pod(pod_host, list7, &plan.pre_barriers) };

    // 2. Bind each gather PSO at most once (resetting root SRV/UAV caches on root sig switch).
    if let Some(hl) = pod_host
        && pod_skip_worker_com(hl.id())
    {
        let id = hl.id();
        let q = pod_queue_id(hl);
        let mut bound_corner: Option<bool> = None;
        let mut last_src_gpu = u64::MAX;
        let mut last_dst_gpu = u64::MAX;
        for &(src_gpu, dst_gpu, jobs_off_dw, job_count, groups_x, corner_vpg) in &resolved {
            let is_corner = corner_vpg != 0;
            if bound_corner != Some(is_corner) {
                let g = if is_corner {
                    corner_g.expect("validated corner_g")
                } else {
                    regular_g.expect("validated regular_g")
                };
                crate::host::frame_compiler::pod_record_root_sig(id, q, true, &g.root);
                crate::host::frame_compiler::pod_record_pso(id, q, &g.pso);
                crate::host::frame_compiler::pod_record_bind_table(
                    id,
                    q,
                    crate::host::frame_compiler::BIND_CMP_SRV,
                    2,
                    upload_gpu,
                );
                last_src_gpu = u64::MAX;
                last_dst_gpu = u64::MAX;
                bound_corner = Some(is_corner);
            }
            let header = if is_corner {
                corner_mdei_header(job_count, jobs_off_dw, corner_vpg)
            } else {
                [job_count, jobs_off_dw, 0u32, 0u32]
            };
            crate::host::frame_compiler::pod_record_root_constants(id, q, true, 0, 0, &header);
            if src_gpu != last_src_gpu {
                crate::host::frame_compiler::pod_record_bind_table(
                    id,
                    q,
                    crate::host::frame_compiler::BIND_CMP_SRV,
                    1,
                    src_gpu,
                );
                last_src_gpu = src_gpu;
            }
            if dst_gpu != last_dst_gpu {
                crate::host::frame_compiler::pod_record_bind_table(
                    id,
                    q,
                    crate::host::frame_compiler::BIND_CMP_UAV,
                    3,
                    dst_gpu,
                );
                last_dst_gpu = dst_gpu;
            }
            pod_record_dispatch_op(id, q, groups_x, 1, 1);
        }
    } else {
        // SAFETY: open command list; `regular_g`/`corner_g` are immortal; `upload_gpu` is fence-guarded.
        unsafe {
            let mut bound_corner: Option<bool> = None;
            let mut last_src_gpu = u64::MAX;
            let mut last_dst_gpu = u64::MAX;
            for &(src_gpu, dst_gpu, jobs_off_dw, job_count, groups_x, corner_vpg) in &resolved {
                let is_corner = corner_vpg != 0;
                if bound_corner != Some(is_corner) {
                    let g = if is_corner {
                        corner_g.expect("validated corner_g")
                    } else {
                        regular_g.expect("validated regular_g")
                    };
                    list.SetComputeRootSignature(&g.root);
                    list.SetPipelineState(&g.pso);
                    list.SetComputeRootShaderResourceView(2, upload_gpu);
                    // Switching root signatures invalidates all compute root args.
                    last_src_gpu = u64::MAX;
                    last_dst_gpu = u64::MAX;
                    bound_corner = Some(is_corner);
                }
                let header = if is_corner {
                    corner_mdei_header(job_count, jobs_off_dw, corner_vpg)
                } else {
                    [job_count, jobs_off_dw, 0u32, 0u32]
                };
                list.SetComputeRoot32BitConstants(0, 4, header.as_ptr().cast(), 0);
                if src_gpu != last_src_gpu {
                    list.SetComputeRootShaderResourceView(1, src_gpu);
                    last_src_gpu = src_gpu;
                }
                if dst_gpu != last_dst_gpu {
                    list.SetComputeRootUnorderedAccessView(3, dst_gpu);
                    last_dst_gpu = dst_gpu;
                }
                list.Dispatch(groups_x, 1, 1);
            }
        }
    }

    // 3. ONE deduplicated post-barrier group (`COMPUTE UAV -> EXECUTE_INDIRECT INDIRECT_ARGUMENT`).
    // SAFETY: open command list; every `dst_buf` pointer in `plan` is live and validated above.
    unsafe { emit_pass_gather_barriers_pod(pod_host, list7, &plan.post_barriers) };
    true
}

/// Compiles and emits ONE render-pass-boundary hoisted MDEI gather compute pass
/// (`pre-barrier -> coalesced gather_cs dispatch -> post-barrier`) immediately BEFORE
/// the render pass starts, clearing `batch` on completion (`V5-D3`).
///
/// Ready for `draw.rs` / `list.rs` render-pass boundary hookup with ZERO mid-pass
/// Graphics<->Compute context switches (keeping `LARP_MDEI_INLINE` strictly default OFF).
#[allow(dead_code)]
pub(crate) fn hoist_pass_gathers(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    is_compute_queue: bool,
    batch: &mut PassGatherBatch,
    pod_host: Option<&HostList>,
) -> bool {
    if !mdei_pass_hoist_enabled() || batch.is_empty() {
        batch.clear();
        return false;
    }
    let Some(plan) = batch.build_plan(is_compute_queue) else {
        batch.clear();
        return false;
    };
    let ok = record_pass_gather_plan(list, list7, &plan, pod_host);
    if ok {
        note_mdei_prepass_hoisted(u64::from(plan.total_jobs));
    }
    batch.clear();
    ok
}

/// Fast readiness probe so `draw.rs` `LARP_MDEI_PASS_HOIST=prepass` never defers
/// indirect draws when the `gather_cs` compute pipeline is unavailable.
#[inline(always)]
pub(crate) fn mdei_gather_ready() -> bool {
    mdei_gather().is_some()
}

// ---------------------------------------------------------------------------
// GPU-2d: `rt_build` Loop 1 & Loop 5 `ExecuteIndirect(RootConstants+Dispatch)`
// ---------------------------------------------------------------------------

/// C-ABI dispatch item mirroring `larp_recomp::rt_build::RtBuildDispatchItem`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtBuildDispatchItem {
    pub consts: [u32; 4],
    pub groups_x: u32,
}

static RT_BUILD_INDIRECT_BATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static RT_BUILD_INDIRECT_ITEMS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static RT_BUILD_INDIRECT_FALLBACKS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static RT_BUILD_DEFAULT_INDIRECT_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Default capacity of the dedicated `D3D12_HEAP_TYPE_DEFAULT` VRAM ring backing
/// `rt_build` Loop 1/5 `ExecuteIndirect` arguments (`ACCESS_INDIRECT_ARGUMENT`).
const RT_BUILD_DEFAULT_RING_BYTES: u64 = 4 << 20;

struct RtBuildDefaultRing {
    buf: ID3D12Resource,
    cap: u64,
    ring: GuardedRing,
}
// SAFETY: D3D12 resources are free-threaded; `GuardedRing` hands out disjoint
// 256-byte-aligned sub-ranges guarded by per-quadrant GPU landed-frame fences.
unsafe impl Send for RtBuildDefaultRing {}
unsafe impl Sync for RtBuildDefaultRing {}

fn rt_build_default_ring() -> Option<&'static RtBuildDefaultRing> {
    static RING: std::sync::OnceLock<Option<RtBuildDefaultRing>> = std::sync::OnceLock::new();
    RING.get_or_init(|| {
        let h = host()?;
        let cap = RT_BUILD_DEFAULT_RING_BYTES;
        let buf = crate::heaps::buffer(
            &h.device,
            crate::heaps::Kind::Card,
            crate::hostmem::Pool::Bind,
            cap,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_NONE,
        )
        .or_else(|| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: cap,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain committed `D3D12_HEAP_TYPE_DEFAULT` VRAM buffer creation.
            let res = unsafe {
                h.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut made,
                )
            };
            match res {
                Ok(()) => made.inspect(|b| {
                    crate::hostmem::committed(crate::hostmem::Pool::Bind, &heap, b);
                }),
                Err(e) => {
                    tracing::warn!(error = %e, cap, "indirect: rt_build DEFAULT VRAM ring allocation failed");
                    None
                }
            }
        })?;
        crate::host::name(&buf, || format!("rt_build default indirect ring {cap:#x}"));
        tracing::info!(
            ring_mb = cap >> 20,
            "indirect: allocated DEFAULT VRAM ring for rt_build Loop 1/5 ExecuteIndirect (LARP_RT_BUILD_INDIRECT=0 disables)"
        );
        Some(RtBuildDefaultRing {
            buf,
            cap,
            ring: GuardedRing::new(),
        })
    })
    .as_ref()
}

fn rt_build_alloc_default(size: u64, align: u64) -> Option<(&'static ID3D12Resource, u64)> {
    let ring = rt_build_default_ring()?;
    let eff_align = align.max(MDEI_RING_ALIGN);
    let off = ring.ring.alloc(ring.cap, size, eff_align)?;
    Some((&ring.buf, off))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RtBuildDefaultBarrierSpec {
    pub(crate) sync_before: D3D12_BARRIER_SYNC,
    pub(crate) sync_after: D3D12_BARRIER_SYNC,
    pub(crate) access_before: D3D12_BARRIER_ACCESS,
    pub(crate) access_after: D3D12_BARRIER_ACCESS,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

/// Pre-copy Enhanced Barrier into the `D3D12_HEAP_TYPE_DEFAULT` `rt_build` indirect ring.
#[inline]
pub(crate) const fn rt_build_default_pre_copy_barrier(
    same_list_reused: bool,
) -> RtBuildDefaultBarrierSpec {
    if same_list_reused {
        RtBuildDefaultBarrierSpec {
            sync_before: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            sync_after: D3D12_BARRIER_SYNC_COPY,
            access_before: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            access_after: D3D12_BARRIER_ACCESS_COPY_DEST,
            offset: 0,
            size: u64::MAX,
        }
    } else {
        RtBuildDefaultBarrierSpec {
            sync_before: D3D12_BARRIER_SYNC_NONE,
            sync_after: D3D12_BARRIER_SYNC_COPY,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_COPY_DEST,
            offset: 0,
            size: u64::MAX,
        }
    }
}

/// Post-copy Enhanced Barrier publishing `DEFAULT`-VRAM indirect arguments to `ExecuteIndirect`.
#[inline]
pub(crate) const fn rt_build_default_post_copy_barrier() -> RtBuildDefaultBarrierSpec {
    RtBuildDefaultBarrierSpec {
        sync_before: D3D12_BARRIER_SYNC_COPY,
        sync_after: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
        access_after: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        offset: 0,
        size: u64::MAX,
    }
}

#[inline]
pub(crate) fn rt_build_default_arg_bytes(stride_dw: u32, count: usize) -> Option<u64> {
    u64::from(stride_dw).checked_mul(4)?.checked_mul(count as u64)
}

#[inline]
pub(crate) fn parse_rt_build_indirect_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Default ON (`NS3-4.2`; `LARP_RT_BUILD_INDIRECT=0|off|false|no` burn-in kill-switch):
/// stages `rt_build` Loop 1/5 indirect argument records into `D3D12_HEAP_TYPE_DEFAULT` VRAM
/// via `CopyBufferRegion` + Enhanced Barrier (`ACCESS_INDIRECT_ARGUMENT`, zero PCIe stalls!).
pub(crate) fn rt_build_indirect_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_rt_build_indirect_enabled(
            std::env::var("LARP_RT_BUILD_INDIRECT").ok().as_deref(),
        );
        tracing::info!(
            on,
            "indirect: rt_build Loop 1/5 DEFAULT-VRAM ExecuteIndirect batching (LARP_RT_BUILD_INDIRECT=0 disables)"
        );
        on
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RtBuildConstPlan {
    /// Shader ignores `title_ridx`; pure 1-arg `DISPATCH` (`ByteStride = 16`).
    PureDispatch,
    /// `title_ridx` maps to one contiguous slice inside `user_data` (`ByteStride = (len + 3) * 4`).
    SingleConstSlice {
        dest_off: u8,
        len: u8,
        src_dwords: [u8; 8],
    },
}

/// Pure planner mapping `title_ridx` dwords (`0..num_consts`) into the host
/// `user_data` root constant parameter layout. Rejects disjoint multi-slices,
/// duplicates, or out-of-range offsets so the caller falls back cleanly.
pub(crate) fn plan_rt_build_const_layout(
    user_data: &[larp_shader::emit::UserData],
    title_ridx: u8,
    num_consts: u32,
    host_param_dwords: u32,
) -> Option<RtBuildConstPlan> {
    if host_param_dwords == 0 || host_param_dwords > 64 || num_consts == 0 || num_consts > 4 {
        return None;
    }
    let mut entries = [(0u32, 0u8); 8];
    let mut n = 0usize;
    for u in user_data {
        if u.root == larp_shader::RootType::Constants && u.slot == title_ridx {
            if n >= entries.len() || u.dword >= num_consts || u.index >= host_param_dwords {
                return None;
            }
            entries[n] = (u.index, u.dword as u8);
            n += 1;
        }
    }
    if n == 0 {
        return Some(RtBuildConstPlan::PureDispatch);
    }
    entries[..n].sort_unstable_by_key(|&(dst, _)| dst);
    let base = entries[0].0;
    let mut src_dwords = [0u8; 8];
    src_dwords[0] = entries[0].1;
    for i in 1..n {
        let prev = entries[i - 1].0;
        let cur = entries[i].0;
        if cur != prev + 1 {
            return None;
        }
        src_dwords[i] = entries[i].1;
    }
    Some(RtBuildConstPlan::SingleConstSlice {
        dest_off: u8::try_from(base).ok()?,
        len: u8::try_from(n).ok()?,
        src_dwords,
    })
}

/// Packs `items` into contiguous D3D12 indirect command records matching
/// either `expanded_mesh_dispatch_signature()` (`PureDispatch`) or the
/// 1-constant + `DISPATCH` `MdeiSigKey` (`SingleConstSlice`).
/// Returns the command stride in dwords.
pub(crate) fn pack_rt_build_indirect_words(
    plan: &RtBuildConstPlan,
    items: &[RtBuildDispatchItem],
    tiny_sim: bool,
    out: &mut Vec<u32>,
) -> Result<u32, &'static str> {
    if items.len() < 2 {
        return Err("count_lt_2");
    }
    out.clear();
    let stride_dw = match *plan {
        RtBuildConstPlan::PureDispatch => {
            out.reserve(items.len().checked_mul(4).ok_or("overflow")?);
            for it in items {
                if it.groups_x == 0 || it.groups_x > PART {
                    return Err("bad_groups_x");
                }
                let gx = if tiny_sim { 1 } else { it.groups_x };
                out.extend_from_slice(&[gx, 1, 1, 0]);
            }
            4
        }
        RtBuildConstPlan::SingleConstSlice { len, src_dwords, .. } => {
            let l = usize::from(len);
            let sd = u32::from(len) + 3;
            out.reserve(items.len().checked_mul(sd as usize).ok_or("overflow")?);
            for it in items {
                if it.groups_x == 0 || it.groups_x > PART {
                    return Err("bad_groups_x");
                }
                for &dw in &src_dwords[..l] {
                    out.push(it.consts[usize::from(dw)]);
                }
                let gx = if tiny_sim { 1 } else { it.groups_x };
                out.extend_from_slice(&[gx, 1, 1]);
            }
            sd
        }
    };
    Ok(stride_dw)
}

#[inline]
fn rt_build_mdei_key(root_raw: usize, host_param: u8, dest_off: u8, len: u8) -> MdeiSigKey {
    MdeiSigKey {
        root_raw,
        kind: 2,
        has_ibv: false,
        vbv_count: 0,
        vbv_slots: [0; MDEI_MAX_VBVS],
        desc_count: 0,
        desc_params: [0; MDEI_MAX_DESCS],
        desc_kinds: [0; MDEI_MAX_DESCS],
        const_count: 1,
        const_params: [host_param, 0, 0],
        const_offsets: [dest_off, 0, 0],
        const_lens: [len, 0, 0],
    }
}

/// C-ABI bridge returning cumulative Stage 0 counters for `build_b_prof_summary`.
#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_build_indirect_stats(
    out_batches: *mut u64,
    out_items: *mut u64,
    out_fallbacks: *mut u64,
) {
    use std::sync::atomic::Ordering::Relaxed;
    // SAFETY: nullable output pointers checked before write.
    unsafe {
        if !out_batches.is_null() {
            *out_batches = RT_BUILD_INDIRECT_BATCHES.load(Relaxed);
        }
        if !out_items.is_null() {
            *out_items = RT_BUILD_INDIRECT_ITEMS.load(Relaxed);
        }
        if !out_fallbacks.is_null() {
            *out_fallbacks = RT_BUILD_INDIRECT_FALLBACKS.load(Relaxed);
        }
    }
}

/// C-ABI bridge returning cumulative `DEFAULT`-VRAM `build_b` `ExecuteIndirect` calls.
#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_build_default_indirect_calls() -> u64 {
    RT_BUILD_DEFAULT_INDIRECT_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// C-ABI bridge invoked by `larp-recomp::rt_build` Loop 1 & Loop 5 to emit
/// `items[0..count]` as one `ExecuteIndirect` call after the anchor dispatch.
/// Returns `1` on success, `0` when the caller must fall back per-item.
#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_build_dispatch_batch(
    cmd_list: *mut std::ffi::c_void,
    title_pso: usize,
    title_ridx: u32,
    num_consts: u32,
    items: *const RtBuildDispatchItem,
    count: usize,
) -> u32 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use windows::core::Interface;

    static RT_BUILD_FB_REASONS: [AtomicU64; 11] = [
        AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
        AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
        AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    ];
    let fail = |reason: usize| -> u32 {
        RT_BUILD_FB_REASONS[reason.min(10)].fetch_add(1, Relaxed);
        let total = RT_BUILD_INDIRECT_FALLBACKS.fetch_add(1, Relaxed) + 1;
        if total == 100 {
            tracing::info!(
                args = RT_BUILD_FB_REASONS[0].load(Relaxed),
                vtbl = RT_BUILD_FB_REASONS[1].load(Relaxed),
                split = RT_BUILD_FB_REASONS[2].load(Relaxed),
                no_pso = RT_BUILD_FB_REASONS[3].load(Relaxed),
                pso_flags = RT_BUILD_FB_REASONS[4].load(Relaxed),
                struct_idx = RT_BUILD_FB_REASONS[5].load(Relaxed),
                no_user_data = RT_BUILD_FB_REASONS[6].load(Relaxed),
                const_plan = RT_BUILD_FB_REASONS[7].load(Relaxed),
                upload = RT_BUILD_FB_REASONS[8].load(Relaxed),
                sig = RT_BUILD_FB_REASONS[9].load(Relaxed),
                bind = RT_BUILD_FB_REASONS[10].load(Relaxed),
                title_ridx,
                num_consts,
                count,
                "indirect: rt_build_indirect first-100 fallback reason breakdown"
            );
        }
        0
    };
    if !rt_build_indirect_enabled()
        || cmd_list.is_null()
        || title_pso == 0
        || title_ridx > u8::MAX as u32
        || !(1..=4).contains(&num_consts)
        || items.is_null()
        || count < 2
        || count > u32::MAX as usize
    {
        return fail(0);
    }
    let hooks = crate::list::direct_list_hooks();
    // SAFETY: title command lists are COM objects whose first word is their vtable pointer.
    let vtbl = unsafe { cmd_list.cast::<usize>().read() };
    if vtbl != hooks.vtable_std && vtbl != hooks.vtable_newer {
        return fail(1);
    }
    // `list.rs::tests::state_cell_dirty_tracking_and_list_hot_layout` locks
    // `offset_of!(List, split_active) == 0x980`; never bypass an active split encoder.
    let split_active = unsafe { cmd_list.cast::<u8>().add(0x980).read() != 0 };
    if split_active {
        return fail(2);
    }
    let _ = title_pso; // RAGE grcPipelineState* wrapper; resolve real host PSO from `State` bound by the anchor dispatch.
    let ridx_u8 = title_ridx as u8;
    // SAFETY: caller supplies `count` initialized `RtBuildDispatchItem` records.
    let slice = unsafe { std::slice::from_raw_parts(items, count) };
    let tiny_sim = crate::draw::infinite_gpu_sim() == crate::draw::InfiniteGpuSim::Tiny;

    let mut emitted = false;
    let mut reason = 3usize;
    crate::list::with_state(cmd_list.cast::<crate::object::Object>(), |list, state| {
        let Some(p) = state.resolve_pipeline() else {
            reason = 3;
            return;
        };
        let group_base_overflow =
            p.group_base.is_some() && slice.iter().any(|it| it.groups_x > crate::indirect::PART);
        if !p.compute
            || p.stages.len() != 1
            || p.ser.is_some()
            || group_base_overflow
            || p.window_visibility_barrier
            || p.post_temporal_barrier
            || p.rt_gather_primary_far
            || p.rt_gather_irradiance_far
            || crate::native::is_candidate_enabled(p)
            || crate::gametaa::follows(p)
            || crate::barriers::exposure_wait_active()
            || crate::pipeline::spec::mode() != crate::pipeline::spec::Mode::Off
        {
            reason = 4;
            return;
        }
        let stage = &p.stages[0];
        if stage
            .plan
            .structure_user
            .iter()
            .any(|opt| opt.is_some_and(|(s, _)| s == ridx_u8))
            || stage
                .plan
                .tables
                .iter()
                .any(|tb| tb.indexed.iter().any(|ix| ix.constant_slot == ridx_u8))
        {
            reason = 5;
            return;
        }
        let Some((host_param, host_dwords)) = stage.user_data else {
            reason = 6;
            return;
        };
        let Ok(host_param_u8) = u8::try_from(host_param) else {
            reason = 6;
            return;
        };
        let Some(plan) = plan_rt_build_const_layout(
            &stage.translated().host.user_data,
            ridx_u8,
            num_consts,
            host_dwords,
        ) else {
            reason = 7;
            return;
        };
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let packed = SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            let stride_dw = pack_rt_build_indirect_words(&plan, slice, tiny_sim, &mut buf).ok()?;
            let arg_bytes = rt_build_default_arg_bytes(stride_dw, count)?;
            let (upload_buf, upload_off) = mdei_alloc_upload_offset(&buf, 4)?;
            let (default_buf, default_off) = rt_build_alloc_default(arg_bytes, 4)?;
            Some((upload_buf, upload_off, default_buf, default_off, arg_bytes))
        });
        let Some((upload_buf, upload_off, default_buf, default_off, arg_bytes)) = packed else {
            reason = 8;
            return;
        };
        let sig_raw = match plan {
            RtBuildConstPlan::PureDispatch => {
                let Some(sig) = expanded_mesh_dispatch_signature() else {
                    reason = 9;
                    return;
                };
                sig.as_raw()
            }
            RtBuildConstPlan::SingleConstSlice { dest_off, len, .. } => {
                let key = rt_build_mdei_key(p.root.as_raw() as usize, host_param_u8, dest_off, len);
                let Some(raw) = mdei_command_signature_raw(key, &p.root) else {
                    reason = 9;
                    return;
                };
                raw
            }
        };
        // SAFETY: immortal TLS/global cached command signature.
        let Some(sig) = (unsafe { ID3D12CommandSignature::from_raw_borrowed(&sig_raw) }) else {
            reason = 9;
            return;
        };
        if !state.bind(list, p, true) {
            reason = 10;
            return;
        }
        list.keep(upload_buf);
        list.keep(default_buf);
        let pre = rt_build_default_pre_copy_barrier(true);
        let post = rt_build_default_post_copy_barrier();
        let id = list.id();
        let q = pod_queue_id(list);
        let mut use_pod = pod_skip_worker_com(id);
        if use_pod && list.has_unrecorded_barriers() {
            list.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::Indirect);
            use_pod = false;
        }
        if use_pod {
            crate::host::frame_compiler::pod_record_enhanced_barriers(
                id,
                q,
                &[],
                &[(
                    default_buf.clone(),
                    pre.sync_before.0 as u32,
                    pre.sync_after.0 as u32,
                    pre.access_before.0 as u32,
                    pre.access_after.0 as u32,
                    pre.offset,
                    pre.size,
                )],
            );
            crate::host::frame_compiler::pod_record_copy_buffer_region(
                id,
                q,
                default_buf,
                default_off,
                upload_buf,
                upload_off,
                arg_bytes,
            );
            crate::host::frame_compiler::pod_record_enhanced_barriers(
                id,
                q,
                &[],
                &[(
                    default_buf.clone(),
                    post.sync_before.0 as u32,
                    post.sync_after.0 as u32,
                    post.access_before.0 as u32,
                    post.access_after.0 as u32,
                    post.offset,
                    post.size,
                )],
            );
            crate::barriers::loom_dispatch(list);
            crate::host::frame_compiler::pod_record_execute_indirect(
                id,
                q,
                sig,
                count as u32,
                default_buf,
                default_off,
                None,
            );
        } else {
            // SAFETY: open command list; `default_buf` is immortal in `DEFAULT` VRAM and
            // `ManuallyDrop` borrows without COM AddRef/Release.
            unsafe {
                let pre_borrowed = ID3D12Resource::from_raw(default_buf.as_raw());
                let pre_b = D3D12_BUFFER_BARRIER {
                    SyncBefore: pre.sync_before,
                    SyncAfter: pre.sync_after,
                    AccessBefore: pre.access_before,
                    AccessAfter: pre.access_after,
                    pResource: std::mem::ManuallyDrop::new(Some(pre_borrowed)),
                    Offset: pre.offset,
                    Size: pre.size,
                };
                let pre_g = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: &pre_b,
                    },
                };
                list.list7.Barrier(&[pre_g]);
                list.list.CopyBufferRegion(
                    default_buf,
                    default_off,
                    upload_buf,
                    upload_off,
                    arg_bytes,
                );
                let post_borrowed = ID3D12Resource::from_raw(default_buf.as_raw());
                let post_b = D3D12_BUFFER_BARRIER {
                    SyncBefore: post.sync_before,
                    SyncAfter: post.sync_after,
                    AccessBefore: post.access_before,
                    AccessAfter: post.access_after,
                    pResource: std::mem::ManuallyDrop::new(Some(post_borrowed)),
                    Offset: post.offset,
                    Size: post.size,
                };
                let post_g = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: &post_b,
                    },
                };
                list.list7.Barrier(&[post_g]);
            }
            crate::barriers::loom_dispatch(list);
            // SAFETY: open command list; `sig`, `default_buf` (`DEFAULT` VRAM, now in
            // `ACCESS_INDIRECT_ARGUMENT`), and `default_off` are fence-guarded and sized.
            unsafe {
                list.list
                    .ExecuteIndirect(sig, count as u32, default_buf, default_off, None, 0);
            }
        }
        list.note_compute_work();
        list.note_prior_indirect_hazard();
        let last = slice[slice.len() - 1];
        state.set_constants(true, title_ridx, &last.consts[..num_consts as usize], 0);
        // `ExecuteIndirect` mutated host root constants outside `State::sent`;
        // force the next dispatch/draw to re-bind root sig/PSO (`sent.begin(true)`).
        state.host_compute_lost();
        emitted = true;
    });
    if emitted {
        let batches = RT_BUILD_INDIRECT_BATCHES.fetch_add(1, Relaxed) + 1;
        let total_items = RT_BUILD_INDIRECT_ITEMS.fetch_add(count as u64, Relaxed) + count as u64;
        let default_calls = RT_BUILD_DEFAULT_INDIRECT_CALLS.fetch_add(1, Relaxed) + 1;
        if batches == 1 {
            tracing::info!(
                batches,
                total_items,
                rt_build_b_default_indirect_calls = default_calls,
                "indirect: rt_build DEFAULT-VRAM ExecuteIndirect batching active (first batch emitted)"
            );
        }
        1
    } else {
        fail(reason)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mdei_gather_hlsl_compiles_cleanly() {
        match compile_mdei_gather() {
            Ok(code) => assert!(unsafe { code.GetBufferSize() } > 0),
            Err((e, msg)) => panic!("MDEI_GATHER_SOURCE failed to compile: {e} {msg:?}"),
        }
    }

    #[test]
    fn mdei_sig_key_layout_and_eight_byte_srv_alignment() {
        // Mesh (3 dw) + 1 SRV (2 dw) + 4 const dw => 9 dw -> padded to 10 dw (40 B) for 8-byte SRV alignment.
        let k1 = MdeiSigKey {
            root_raw: 1,
            kind: 10,
            has_ibv: false,
            vbv_count: 0,
            vbv_slots: [0; MDEI_MAX_VBVS],
            desc_count: 1,
            desc_params: [6, 0, 0, 0],
            desc_kinds: [MDEI_DESC_SRV; MDEI_MAX_DESCS],
            const_count: 1,
            const_params: [7, 0, 0],
            const_offsets: [0, 0, 0],
            const_lens: [4, 0, 0],
        };
        assert_eq!(k1.prefix_dwords(), 6);
        assert_eq!(k1.args_dwords(), 3);
        assert_eq!(k1.stride_dwords(), 10);
        assert_eq!(k1.byte_stride(), 40);

        // Indexed (5 dw) + 0 descs/VBV/IBV + 3 const dw => 8 dw (32 B), no 8-byte padding required.
        let k2 = MdeiSigKey {
            root_raw: 1,
            kind: 1,
            has_ibv: false,
            vbv_count: 0,
            vbv_slots: [0; MDEI_MAX_VBVS],
            desc_count: 0,
            desc_params: [0; MDEI_MAX_DESCS],
            desc_kinds: [0; MDEI_MAX_DESCS],
            const_count: 1,
            const_params: [7, 0, 0],
            const_offsets: [2, 0, 0],
            const_lens: [3, 0, 0],
        };
        assert_eq!(k2.prefix_dwords(), 3);
        assert_eq!(k2.args_dwords(), 5);
        assert_eq!(k2.stride_dwords(), 8);
        assert_eq!(k2.byte_stride(), 32);

        // Indexed (5 dw) + IBV (4 dw) + 2 VBVs (8 dw) + CBV+UAV (4 dw) + 2 consts (7 dw) => 28 dw (112 B, even).
        let k3 = MdeiSigKey {
            root_raw: 2,
            kind: 1,
            has_ibv: true,
            vbv_count: 2,
            vbv_slots: [0, 2, 0, 0],
            desc_count: 2,
            desc_params: [5, 6, 0, 0],
            desc_kinds: [MDEI_DESC_CBV, MDEI_DESC_UAV, 0, 0],
            const_count: 2,
            const_params: [7, 8, 0],
            const_offsets: [0, 4, 0],
            const_lens: [5, 2, 0],
        };
        assert_eq!(k3.prefix_dwords(), 23);
        assert_eq!(k3.args_dwords(), 5);
        assert_eq!(k3.stride_dwords(), 28);
        assert_eq!(k3.byte_stride(), 112);

        // Interleaved root parameters (e.g. CBV p5, const p7, UAV p11, const p14) merge in strictly increasing order.
        let k4 = MdeiSigKey {
            root_raw: 3,
            kind: 10,
            has_ibv: false,
            vbv_count: 0,
            vbv_slots: [0; MDEI_MAX_VBVS],
            desc_count: 2,
            desc_params: [5, 11, 0, 0],
            desc_kinds: [MDEI_DESC_CBV, MDEI_DESC_UAV, 0, 0],
            const_count: 2,
            const_params: [7, 14, 0],
            const_offsets: [0, 0, 0],
            const_lens: [4, 2, 0],
        };
        let (merged, n) = k4.merged_args();
        assert_eq!(n, 4);
        assert_eq!(
            &merged[..n],
            &[
                MdeiMergedArg::Desc(0),  // p5 (CBV)
                MdeiMergedArg::Const(0), // p7
                MdeiMergedArg::Desc(1),  // p11 (UAV)
                MdeiMergedArg::Const(1), // p14
            ]
        );
    }

    #[test]
    fn mdei_ring_alloc_aligns_wraps_and_rejects_oversized() {
        let ring = GuardedRing::new();
        let cap = 4096u64; // 4 x 1024-byte quadrants; max single alloc = 512 (quad_size / 2)
        assert_eq!(ring.alloc_with(cap, 0, 256, 1, 1), None);
        assert_eq!(
            ring.try_alloc_with(cap, 0, 256, 1, 1),
            Err(MdeiRingReject::Empty)
        );
        assert_eq!(ring.alloc_with(cap, 513, 256, 1, 1), None); // > quad_size/2
        assert_eq!(
            ring.try_alloc_with(cap, 513, 256, 1, 1),
            Err(MdeiRingReject::Oversize {
                size: 513,
                max_alloc: 512,
            })
        );
        assert_eq!(MdeiRingReject::Oversize { size: 513, max_alloc: 512 }.reason(), "oversize");
        assert_eq!(ring.alloc_with(cap, 40, 256, 1, 1), Some(0));
        assert_eq!(ring.alloc_with(cap, 40, 256, 1, 1), Some(256));
        assert_eq!(ring.alloc_with(cap, 512, 256, 1, 1), Some(512));
        // Crossing into Q1 starts cleanly at 1024.
        assert_eq!(ring.alloc_with(cap, 64, 256, 1, 1), Some(1024));
    }

    #[test]
    fn mdei_ring_rejects_busy_quadrant_and_routes_to_fallback() {
        let ring = GuardedRing::new();
        let cap = 4096u64; // 4 x 1024-byte quadrants; max single alloc = 512
        // Oversize (> quad_size / 2) routes to fallback with exact classification.
        let mut seen_oversize = None;
        let res = alloc_upload_with_fallback(
            &ring,
            cap,
            513,
            256,
            10,
            10,
            |off| ("ring", off),
            |reject, retire| {
                seen_oversize = Some((reject, retire));
                Ok(("fallback", 99))
            },
        );
        assert_eq!(res, Ok(("fallback", 99)));
        assert_eq!(
            seen_oversize,
            Some((
                MdeiRingReject::Oversize {
                    size: 513,
                    max_alloc: 512,
                },
                [0, 0, 0, 0],
            ))
        );

        // Empty slice fails cleanly without invoking fallback.
        let mut called_fallback = false;
        let empty_res = alloc_upload_with_fallback(
            &ring,
            cap,
            0,
            256,
            10,
            10,
            |off| off,
            |_, _| {
                called_fallback = true;
                Ok(0)
            },
        );
        assert!(empty_res.is_err());
        assert!(!called_fallback);

        // Fill Q0, Q1, Q2, and Q3 completely at frame 10 (`retire_frame = 11` for each exited quad).
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 10), Some(0));
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 10), Some(512)); // exits Q0 -> retire[0]=11
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 10), Some(1024));
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 10), Some(1536)); // exits Q1 -> retire[1]=11
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 10), Some(2048));
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 10), Some(2560)); // exits Q2 -> retire[2]=11
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 10), Some(3072));
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 10), Some(3584)); // exits Q3 -> retire[3]=11

        // Wrapping back into Q0 while `landed_frame == 10 < retire_frame == 11` fails with QuadrantBusy.
        let expected_reject = MdeiRingReject::QuadrantBusy {
            quad: 0,
            cur_frame: 10,
            landed_frame: 10,
            retire_frame: 11,
        };
        assert_eq!(expected_reject.reason(), "quadrant_busy");
        assert_eq!(ring.alloc_with(cap, 256, 256, 10, 10), None);
        assert_eq!(ring.try_alloc_with(cap, 256, 256, 10, 10), Err(expected_reject));

        let mut seen_busy = None;
        let busy_res = alloc_upload_with_fallback(
            &ring,
            cap,
            256,
            256,
            10,
            10,
            |off| ("ring", off),
            |reject, retire| {
                seen_busy = Some((reject, retire));
                Ok(("fallback", 123))
            },
        );
        assert_eq!(busy_res, Ok(("fallback", 123)));
        assert_eq!(seen_busy, Some((expected_reject, [11, 11, 11, 11])));

        // Once frame 11 lands, Q0 reopens on the ring without hitting fallback.
        let ok_res = alloc_upload_with_fallback(
            &ring,
            cap,
            512,
            256,
            11,
            11,
            |off| ("ring", off),
            |_, _| Err("fallback must not run".to_owned()),
        );
        assert_eq!(ok_res, Ok(("ring", 0)));

        // Stalled older frame exiting Q0 must not regress `quad_retire_frame[0]` below 11.
        assert_eq!(ring.alloc_with(cap, 512, 256, 5, 11), Some(512));
        assert_eq!(ring.retire_frames()[0], 11);
    }

    #[test]
    fn expand_rect_vertices_scales_three_to_six() {
        assert_eq!(expand_rect_vertices(0), 0);
        assert_eq!(expand_rect_vertices(1), 0);
        assert_eq!(expand_rect_vertices(2), 0);
        assert_eq!(expand_rect_vertices(3), 6);
        assert_eq!(expand_rect_vertices(6), 12);
        assert_eq!(expand_rect_vertices(9), 18);
        assert_eq!(expand_rect_vertices(300), 600);
        assert_eq!(expand_rect_vertices(u32::MAX), u32::MAX);
    }

    #[test]
    fn validate_layout_accepts_draw_and_indexed_rect_expand() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 4, Some(8)), Some(80));
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(2)), None);
    }

    #[test]
    fn indirect_clamp_source_compiles_with_rect_expand() {
        for (fits, diag, single) in [
            (true, false, false),
            (true, true, false),
            (false, false, false),
            (false, true, false),
            (true, false, true),
            (true, true, true),
            (false, false, true),
            (false, true, true),
        ] {
            match compile_source(SOURCE, fits, diag, single) {
                Ok(code) => assert!(unsafe { code.GetBufferSize() } > 0),
                Err((e, msg)) => panic!(
                    "indirect SOURCE failed (fits={fits}, diag={diag}, single={single}): {e} {msg:?}"
                ),
            }
        }
    }

    #[test]
    fn corner_mesh_expand_uses_distinct_mode_bit_and_rewrites_3_to_4_dwords() {
        // Bits 6 and 7 are already taken by ONE_DIM_MESH and MESH_1D_ZERO_YZ.
        assert_eq!(CORNER_MESH_EXPAND & (ONE_DIM_MESH | MESH_1D_ZERO_YZ | IN_PARTS | RECT_EXPAND_DRAW | RECT_EXPAND_INDEXED | 8 | 1), 0);
        assert!(!workgraph_clamp_eligible(CORNER_MESH_EXPAND));
        assert_eq!(clamp_dst_bytes(CORNER_MESH_EXPAND, 12 * 10, 10), Some(160));
        assert_eq!(clamp_dst_bytes(CORNER_MESH_EXPAND | ONE_DIM_MESH, 12 * 4, 4), Some(64));
        assert_eq!(EXPANDED_MESH_INDIRECT & (CORNER_MESH_EXPAND | ONE_DIM_MESH | MESH_1D_ZERO_YZ | IN_PARTS | RECT_EXPAND_DRAW | RECT_EXPAND_INDEXED | 8 | 1), 0);
        assert!(!workgraph_clamp_eligible(EXPANDED_MESH_INDIRECT));
        assert_eq!(clamp_dst_bytes(EXPANDED_MESH_INDIRECT | ONE_DIM_MESH, 12, 1), Some(32));
        let packed = pack_expanded_mesh_indirect_arg(768, 2048).expect("pack");
        assert_eq!(packed & 0xFFF, 768);
        assert_eq!(packed >> 12, 2048);
        assert_eq!(pack_expanded_mesh_indirect_arg(0, 10), None);
        assert_eq!(pack_expanded_mesh_indirect_arg(4096, 10), None);
        assert_eq!(pack_expanded_mesh_indirect_arg(12, 0), None);
        assert_eq!(
            rewrite_expanded_mesh_record([64, 0, 0], 768, 100, 65535, false, true),
            ([64, 1, 1, 0], [768, 64, 0, 0])
        );
        assert_eq!(
            rewrite_expanded_mesh_record([500, 1, 1], 768, 100, 65535, false, true),
            ([100, 1, 1, 0], [768, 100, 0, 0])
        );
        assert_eq!(
            rewrite_expanded_mesh_record([64, 1, 1], 768, 100, 65535, true, true),
            ([0, 0, 0, 0], [0, 0, 0, 0])
        );
        assert_eq!(
            rewrite_expanded_mesh_record([u32::MAX, 1, 1], 768, 100, 65535, false, true),
            ([0, 0, 0, 0], [0, 0, 0, 0])
        );
        assert_eq!(rewrite_corner_mesh_record([32, 1, 1], 384, 65_535, false, true), [384, 32, 0, 0]);
        assert_eq!(rewrite_corner_mesh_record([32, 0, 0], 384, 65_535, false, true), [384, 32, 0, 0]);
        assert_eq!(rewrite_corner_mesh_record([32, 0, 1], 384, 65_535, false, false), [0, 0, 0, 0]);
        assert_eq!(rewrite_corner_mesh_record([0, 1, 1], 384, 65_535, false, true), [0, 0, 0, 0]);
        assert_eq!(rewrite_corner_mesh_record([32, 1, 1], 384, 65_535, true, true), [0, 0, 0, 0]);
        assert_eq!(rewrite_corner_mesh_record([u32::MAX, 1, 1], 384, 65_535, false, true), [0, 0, 0, 0]);
        assert_eq!(rewrite_corner_mesh_record([32, 1, 1], 0, 65_535, false, true), [0, 0, 0, 0]);
    }

    #[test]
    fn big_render_threshold_handles_1440p_4k_and_upscaler_scales() {
        assert!(!big_render_for(2560, 1440, 1.0));
        assert!(!big_render_for(3840, 2160, 0.667));
        assert!(big_render_for(3840, 2160, 0.77));
        assert!(big_render_for(3840, 2160, 1.0));
    }

    #[test]
    fn split_constants_cover_half_million_groups() {
        assert_eq!(SPLIT, 8);
        assert!(u64::from(SPLIT) * u64::from(PART) >= 524_280);
        assert_eq!(u64::from(SPLIT) * PART_BYTES, 96);
    }

    #[test]
    fn trail_map_runs_the_last_group_in_a_second_dispatch() {
        assert!(OVER.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(bounded_at("0f303afc7d91c03a", false, false, false), None);
        assert_eq!(bounded_at("1a90e86251be0059", false, false, false), None);
        assert_eq!(bounded_at("731a39171b568298", false, false, false), None);
        assert_eq!(bounded_at("0f303afc7d91c03b", false, false, false), Some(Bound::Unread));
    }

    #[test]
    fn shadow_ray_and_denoise_passes_split_in_over_and_stay_disjoint() {
        assert!(OVER.windows(2).all(|w| w[0].0 < w[1].0), "OVER must stay sorted");
        for h in [
            "002e93a6cc2aa355",
            "07c93bfb77fecebb",
            "0e64f14fae060d04",
            "4e816e1ef600ddcf",
            "96ccb14ef981fd85",
            "a7ea75e2653e54d1",
            "b1eb5db361c10621",
            "dbdbf36298727135",
        ] {
            assert!(OVER.binary_search_by_key(&h, |&(k, _)| k).is_ok(), "{h} missing from OVER");
            assert!(OVER_Q3.binary_search(&h).is_err(), "{h} must not duplicate OVER_Q3");
            assert!(BOUNDED.binary_search_by_key(&h, |&(k, _)| k).is_err(), "{h} must not duplicate BOUNDED");
            assert_eq!(bounded_at(h, false, false, false), None, "{h} must split");
        }
    }

    #[test]
    fn ray_dispatch_split_65535_covers_all_seven_ray_list_hashes() {
        assert!(OVER.windows(2).all(|w| w[0].0 < w[1].0), "OVER must stay sorted");
        for h in [
            "08e50a381bf0a55d",
            "3592426e3e9142d8",
            "8e5d070d8d4793ea",
            "a41f0b553a07e79d",
            "a74a0746279f960d",
            "aeb93e0888250bd3",
        ] {
            assert!(OVER.binary_search_by_key(&h, |&(k, _)| k).is_ok(), "{h} missing from OVER");
            assert!(OVER_Q3.binary_search(&h).is_err(), "{h} must not duplicate OVER_Q3");
            assert!(BOUNDED.binary_search_by_key(&h, |&(k, _)| k).is_err(), "{h} must not duplicate BOUNDED");
            assert_eq!(bounded_at(h, false, false, false), None, "{h} must split at 65,535 limit");
        }
        // 7th ray-list hash (`6d7fe7745ab9c6d8`) splits in OVER_Q3 when Q3/4K active.
        assert!(OVER_Q3.binary_search(&"6d7fe7745ab9c6d8").is_ok());
        assert_eq!(bounded_at("6d7fe7745ab9c6d8", true, false, false), None);
        assert_eq!(split_parts_for(OverKind::ByContent, 2560, 1440), SPLIT);
    }

    #[test]
    fn mesh_1d_and_console_mesh_x_bits_do_not_collide_and_parse_env() {
        assert_eq!(IN_PARTS, 4);
        assert_eq!(RECT_EXPAND_DRAW, 16);
        assert_eq!(RECT_EXPAND_INDEXED, 32);
        assert_eq!(ONE_DIM_MESH, 64);
        assert_eq!(MESH_1D_ZERO_YZ, 128);
        assert!(SOURCE.contains("if ((has_count & 64u) != 0 && g.x != 0u)"));
        assert!(SOURCE.contains("else if ((has_count & 128u) != 0 && g.x != 0u && g.y == 0u && g.z == 0u)"));
        assert!(SOURCE.contains("if (g.y == 0u || g.z == 0u)"));
        assert!(parse_mesh_1d_indirect(None));
        assert!(parse_mesh_1d_indirect(Some("1")));
        assert!(!parse_mesh_1d_indirect(Some("0")));
        assert!(!parse_mesh_1d_indirect(Some("off")));
        assert!(clamp_uses_budget(ONE_DIM_MESH));
        assert!(clamp_uses_budget(MESH_1D_ZERO_YZ));
    }

    #[test]
    fn over_q3_includes_gi_ultra_splits_in_order() {
        assert_eq!(OVER_Q3.len(), 12);
        for h in [
            "0873f80dd84a3c5c",
            "09a73f5bcb3ee2e8",
            "4031c6c05fa7ec48",
            "f41afb810c1e29c6",
        ] {
            assert!(OVER_Q3.binary_search(&h).is_ok(), "{h} missing from OVER_Q3");
            assert_eq!(bounded_at(h, false, false, false), Some(Bound::Unread), "{h} below Ultra");
            assert_eq!(bounded_at(h, true, false, false), None, "{h} split at Ultra");
        }
    }

    #[test]
    fn over_q3_is_sorted_disjoint_from_over_and_gated() {
        assert!(OVER.windows(2).all(|w| w[0].0 < w[1].0), "OVER must stay sorted");
        assert!(OVER_Q3.windows(2).all(|w| w[0] < w[1]), "OVER_Q3 must stay sorted");
        assert!(BOUNDED.windows(2).all(|w| w[0].0 < w[1].0), "BOUNDED must stay sorted");
        for &h in OVER_Q3 {
            assert!(OVER.binary_search_by_key(&h, |&(k, _)| k).is_err(), "{h} is already in OVER");
            assert_ne!(bounded_at(h, false, false, false), None, "{h} is not split below GI Ultra / 4K");
            assert_eq!(bounded_at(h, true, false, false), None, "{h} must split when Q3 is active");
            assert_eq!(bounded_at(h, false, true, false), None, "{h} must split at 4K (big_render)");
        }
        // W9A-2: Bound::Unread stays unsplit at 4K by default unless LARP_SPLIT_UNREAD=1.
        assert_eq!(bounded_at("deadbeef00000001", false, true, false), Some(Bound::Unread));
        assert_eq!(bounded_at("deadbeef00000001", true, true, false), Some(Bound::Unread));
        assert_eq!(bounded_at("deadbeef00000001", false, false, true), None);
    }

    #[test]
    fn indirect_records_require_a_supported_aligned_signature() {
        let bytes = |kind, stride, count| record_bytes(&[[kind, 0, 0, 0]], stride, count);
        for (kind, minimum) in [(0, 16), (1, 20), (2, 12), (10, 12), (105, 12)] {
            assert_eq!(bytes(kind, minimum, 3), Some(3 * u64::from(minimum)));
            assert_eq!(bytes(kind, 32, 2), Some(64));
            assert_eq!(bytes(kind, minimum - 4, 1), None);
            assert_eq!(bytes(kind, minimum + 1, 1), None);
            assert_eq!(bytes(kind, minimum, 0), None);
        }
        assert_eq!(bytes(99, 16, 1), None);
        assert_eq!(record_bytes(&[[0; 4]; 2], 32, 1), None);
        assert_eq!(bytes(2, 16, u32::MAX), Some(16 * u64::from(u32::MAX)));
    }

    #[test]
    fn indirect_offsets_stay_in_the_original_argument_and_count_buffers() {
        let at = |offset, len| Records::new(0x1000, 76, offset, len);
        let first = at(0, 12).unwrap();
        let last = at(64, 12).unwrap();
        assert_eq!(first.address(64, 0), Some(0x1040));
        assert_eq!(last.address(0, 64), Some(0x1000));
        assert_eq!(first.address(0, 64), None);
        assert_eq!(last.address(64, 0), None);
        assert_eq!(last.address(u64::MAX, 0), None);
        assert!(at(64, 24).is_none());
        assert!(at(72, 4).is_some());
        for offset in [2, 73, 76, u64::MAX - 3] {
            assert!(at(offset, 4).is_none());
        }
        assert!(Records::new(0x1001, 4, 0, 4).is_none());
        assert!(Records::new(u64::MAX - 7, 16, 8, 4).is_none());
        assert!(Records::new(u64::MAX - 3, 4, 0, 4).is_none());
    }

    #[test]
    fn smart_split_parts_elides_tile8x8_at_1440p_and_trims_4k() {
        assert_eq!(split_parts_for(OverKind::Tile8x8, 0, 0), SPLIT);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 0, 0), SPLIT);
        assert_eq!(split_parts_for(OverKind::ByContent, 1920, 1080), SPLIT);
        assert_eq!(split_parts_for(OverKind::Tile8x8, 1280, 720), 1);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 1280, 720), 1);
        assert_eq!(split_parts_for(OverKind::Tile8x8, 1920, 1080), 1);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 1920, 1080), 1);
        assert_eq!(split_parts_for(OverKind::Tile8x8, 2560, 1440), 1);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 2560, 1440), 2);
        assert_eq!(split_parts_for(OverKind::Tile8x8, 2960, 1664), 2);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 2960, 1664), 3);
        assert_eq!(split_parts_for(OverKind::Tile8x8, 3840, 2160), 2);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 3840, 2160), 4);
        assert_eq!(split_parts_for(OverKind::Tile8x8, 5120, 1440), 2);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 5120, 1440), 4);
        // Wave B.5 (Wall V2-25): OPTIONS22.Max1DDispatchSize eliminates split & clamp!
        assert_eq!(split_parts_for_limit(OverKind::FinalGather16x16x8, 3840, 2160, 16_777_215), 1);
        assert_eq!(split_parts_for_limit(OverKind::ByContent, 3840, 2160, 16_777_215), 1);
        assert_eq!(split_parts_for_limit(OverKind::FinalGather16x16x8, 2560, 1440, 131_072), 1);
        assert_eq!(split_parts_for_limit(OverKind::FinalGather16x16x8, 3840, 2160, 131_072), 4);
    }

    #[test]
    fn guarded_ring_respects_quadrant_fences_and_wraps_cleanly() {
        let ring = GuardedRing::new();
        let cap = 4096u64; // 4 x 1024-byte quadrants
        // Fill Q0 (frame 10) -> cross to Q1 (stamps Q0 retire=11) -> Q2 -> Q3.
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 5), Some(0));
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 5), Some(512));
        // Crossing into Q1 succeeds (Q1 unused) and stamps Q0 retire = 11.
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 5), Some(1024));
        assert_eq!(ring.alloc_with(cap, 512, 256, 10, 5), Some(1536));
        assert_eq!(ring.alloc_with(cap, 512, 256, 11, 5), Some(2048));
        assert_eq!(ring.alloc_with(cap, 512, 256, 11, 5), Some(2560));
        assert_eq!(ring.alloc_with(cap, 512, 256, 12, 5), Some(3072));
        assert_eq!(ring.alloc_with(cap, 512, 256, 12, 5), Some(3584));
        // Next alloc wants Q0 whose retire is 11, while GPU landed_frame is still 10 -> MUST block!
        assert_eq!(ring.alloc_with(cap, 512, 256, 13, 10), None);
        // Once GPU lands frame 11, Q0 opens cleanly at offset 0!
        assert_eq!(ring.alloc_with(cap, 512, 256, 13, 11), Some(0));

        // Also test non-exact straddle wrap (e.g. 384B allocs inside 1024B quadrants).
        let ring2 = GuardedRing::new();
        assert_eq!(ring2.alloc_with(cap, 384, 256, 20, 10), Some(0));
        assert_eq!(ring2.alloc_with(cap, 384, 256, 20, 10), Some(512));
        // 512+384=896 -> next 256-aligned = 1024 -> straddles into Q1, stamps Q0 retire=21!
        assert_eq!(ring2.alloc_with(cap, 384, 256, 20, 10), Some(1024));
        assert_eq!(ring2.alloc_with(cap, 512, 256, 21, 10), Some(1536)); // exact-fills Q1
        assert_eq!(ring2.alloc_with(cap, 512, 256, 22, 10), Some(2048));
        assert_eq!(ring2.alloc_with(cap, 512, 256, 22, 10), Some(2560));
        assert_eq!(ring2.alloc_with(cap, 512, 256, 23, 10), Some(3072));
        assert_eq!(ring2.alloc_with(cap, 512, 256, 23, 10), Some(3584));
        assert_eq!(ring2.alloc_with(cap, 256, 256, 24, 20), None);
        assert_eq!(ring2.alloc_with(cap, 256, 256, 24, 21), Some(0));
    }

    #[test]
    fn workgraph_clamp_eligibility_accepts_split_and_rect_but_defers_diag_check() {
        assert!(workgraph_clamp_eligible(0));
        assert!(workgraph_clamp_eligible(IN_PARTS));
        assert!(workgraph_clamp_eligible(16));
        assert!(workgraph_clamp_eligible(32));
        assert!(!workgraph_clamp_eligible(8));
        assert!(!workgraph_clamp_eligible(IN_PARTS | 8));
    }

    #[test]
    fn clamp_uses_budget_skips_budget_for_rect_expand_modes() {
        assert!(clamp_uses_budget(0));
        assert!(clamp_uses_budget(IN_PARTS));
        assert!(clamp_uses_budget(CORNER_MESH_EXPAND));
        assert!(clamp_uses_budget(CORNER_MESH_EXPAND | ONE_DIM_MESH));
        assert!(clamp_uses_budget(CORNER_MESH_NO_BUDGET));
        assert!(!clamp_uses_budget(RECT_EXPAND_DRAW));
        assert!(!clamp_uses_budget(RECT_EXPAND_INDEXED));
        assert!(!clamp_uses_budget(CORNER_MESH_EXPAND | CORNER_MESH_NO_BUDGET));
        assert!(!clamp_uses_budget(corner_mesh_expand_how(true)));
        assert!(clamp_uses_budget(corner_mesh_expand_how(false)));
        // Rect-expand fast path in HLSL must return before touching `budget`.
        let fast_start = SOURCE.find("if ((has_count & 48u) != 0)").expect("rect-expand block");
        let fast_end = SOURCE[fast_start..].find("return;").expect("rect-expand early return");
        assert!(!SOURCE[fast_start..fast_start + fast_end].contains("budget"));
        // Corner-mesh budget-free fast path must return before touching `budget`
        // while keeping `count_buf`, `MAX_MESH_1D`, 1D normalization, and per-record cap.
        assert_eq!(
            CORNER_MESH_NO_BUDGET
                & (CORNER_MESH_EXPAND
                    | EXPANDED_MESH_INDIRECT
                    | ONE_DIM_MESH
                    | MESH_1D_ZERO_YZ
                    | IN_PARTS
                    | RECT_EXPAND_DRAW
                    | RECT_EXPAND_INDEXED
                    | 8
                    | 1),
            0
        );
        assert!(!workgraph_clamp_eligible(corner_mesh_expand_how(true)));
        let c_start = SOURCE
            .find("if ((has_count & 1280u) == 1280u)")
            .expect("corner-mesh no-budget block");
        let c_end = SOURCE[c_start..]
            .find("return;")
            .expect("corner-mesh no-budget early return");
        let c_block = &SOURCE[c_start..c_start + c_end];
        assert!(!c_block.contains("budget"));
        assert!(c_block.contains("MAX_MESH_1D"));
        assert!(c_block.contains("count_buf"));
        assert!(c_block.contains("has_count & 64u"));
        assert!(c_block.contains("has_count & 128u"));
        assert!(c_block.contains("BUDGET / max(verts_per_group, 1u)"));
        assert_eq!(
            rewrite_corner_mesh_no_budget_record([32, 1, 1], 384, 65_535, true),
            [384, 32, 0, 0]
        );
        assert_eq!(
            rewrite_corner_mesh_no_budget_record([32, 0, 0], 384, 65_535, true),
            [384, 32, 0, 0]
        );
        assert_eq!(
            rewrite_corner_mesh_no_budget_record([65_535, 1, 1], 384, 65_535, true),
            [384, 65_535, 0, 0]
        );
        assert_eq!(
            rewrite_corner_mesh_no_budget_record([65_536, 1, 1], 384, 65_535, true),
            [0, 0, 0, 0]
        );
        assert_eq!(
            rewrite_corner_mesh_no_budget_record([2_000_000, 1, 1], 384, 16_777_215, true),
            [0, 0, 0, 0]
        );
        assert_eq!(
            rewrite_corner_mesh_no_budget_record([32, 0, 1], 384, 65_535, false),
            [0, 0, 0, 0]
        );
        assert_eq!(
            rewrite_corner_mesh_no_budget_record([32, 1, 1], 0, 65_535, true),
            [0, 0, 0, 0]
        );
        assert!(parse_bool_default_on(None));
        assert!(parse_bool_default_on(Some("1")));
        assert!(!parse_bool_default_on(Some("0")));
        assert!(!parse_bool_default_on(Some("off")));
        let _ = corner_indirect_stats();
    }

    #[test]
    fn collect_unique_buffer_raws_dedups_inline_and_spills_past_cap() {
        let mut stack = [0usize; MDEI_INLINE_BARRIER_CAP];
        let mut overflow = Vec::new();
        let n = collect_unique_buffer_raws([0, 0x10, 0x20, 0x10, 0, 0x30, 0x20], &mut stack, &mut overflow);
        assert_eq!(n, 3);
        assert!(overflow.is_empty());
        assert_eq!(&stack[..n], &[0x10, 0x20, 0x30]);

        // Exactly at cap stays strictly on stack (zero heap allocation).
        let mut stack_cap = [0usize; MDEI_INLINE_BARRIER_CAP];
        let mut overflow_cap = Vec::new();
        let n_cap = collect_unique_buffer_raws(1..=MDEI_INLINE_BARRIER_CAP, &mut stack_cap, &mut overflow_cap);
        assert_eq!(n_cap, MDEI_INLINE_BARRIER_CAP);
        assert!(overflow_cap.is_empty());

        // Past cap spills cleanly without duplicates or losing earlier entries.
        let mut stack_big = [0usize; MDEI_INLINE_BARRIER_CAP];
        let mut overflow_big = Vec::new();
        let input = (1..=20).chain([1, 5, 16, 17, 20, 0, 21]);
        let n_big = collect_unique_buffer_raws(input, &mut stack_big, &mut overflow_big);
        assert_eq!(n_big, 21);
        assert_eq!(overflow_big, (1..=21).collect::<Vec<_>>());
    }

    #[test]
    fn clamp_va_guards_reject_wrapped_and_misaligned_gpu_ranges() {
        // Normal window within u32 offset keeps original base.
        assert_eq!(resolve_clamp_va_window(0x1000, 64, 128), Some((0x1000, 64)));
        // Offset + bytes > u32::MAX rebases cleanly onto `base + offset`.
        let big_off = u64::from(u32::MAX) - 3;
        assert_eq!(
            resolve_clamp_va_window(0x1_0000_0000, big_off, 16),
            Some((0x1_0000_0000 + big_off, 0))
        );
        // Wrapped `base + offset` or `base + offset + bytes` MUST be rejected (`W12A-12`).
        assert_eq!(resolve_clamp_va_window(u64::MAX - 15, 16, 4), None);
        assert_eq!(resolve_clamp_va_window(u64::MAX - 15, 8, 12), None);
        assert_eq!(resolve_clamp_va_window(u64::MAX - 3, 0, 4), None);
        // Zero base or misaligned base/offset rejected.
        assert_eq!(resolve_clamp_va_window(0, 0, 16), None);
        assert_eq!(resolve_clamp_va_window(0x1002, 0, 16), None);
        assert_eq!(resolve_clamp_va_window(0x1000, 2, 16), None);

        // Destination VA span guards (`dst_base + dst_at + dst_bytes`).
        assert_eq!(resolve_clamp_dst_va(0x2000, 256, 96), Some(0x2100));
        assert_eq!(resolve_clamp_dst_va(u64::MAX - 15, 16, 12), None);
        assert_eq!(resolve_clamp_dst_va(u64::MAX - 15, 4, 16), None);
        assert_eq!(resolve_clamp_dst_va(0, 0, 16), None);
        assert_eq!(resolve_clamp_dst_va(0x2000, 2, 16), None);

        // Destination byte sizing for normal, split, and indexed rect-expand modes.
        assert_eq!(clamp_dst_bytes(0, 64, 4), Some(64));
        assert_eq!(clamp_dst_bytes(IN_PARTS, 12, 1), Some(u64::from(SPLIT) * PART_BYTES));
        assert_eq!(clamp_dst_bytes(RECT_EXPAND_INDEXED, 80, 4), Some(64));
    }

    #[test]
    fn mdei_pack_chained_clamp_aligns_and_encodes_twelve_dwords() {
        let mut words = vec![0xAAu32, 0xBB, 0xCC];
        let clamp = crate::host::workgraphs::IndirectClampRecord::new(2, 12, 129, 64, IN_PARTS, 0, PART, 16_777_215);
        let off_dw = mdei_pack_chained_clamp(&mut words, clamp).expect("packed chained clamp");
        assert_eq!(off_dw, 4, "must pad to 16-byte (4-dword) boundary for Load4");
        assert_eq!(words[3], 0);
        assert_eq!(&words[off_dw as usize..off_dw as usize + 12], &clamp.to_dwords());
    }

    #[test]
    fn pass_gather_batch_coalesces_pass_runs_into_one_dispatch_with_exact_barrier_ordering() {
        // Guardrail: LARP_MDEI_INLINE must remain default OFF (zero mid-pass switches).
        if std::env::var_os("LARP_MDEI_INLINE").is_none() {
            assert_eq!(mdei_inline_mode(), 0);
            assert!(!mdei_inline_allowed(false));
            assert!(!mdei_inline_allowed(true));
        }

        let mut batch = PassGatherBatch::new();
        // Render pass starts at boundary epoch 12 (after a compute culling pass wrote src at epoch 10).
        batch.begin_pass(12);
        assert!(batch.is_empty());

        // Run 1: 4 draws from src 0x1000 written at epoch 0 (prior list), 2 prefix dwords each, stride 8 dw.
        let p1 = [10u32, 11, 20, 21, 30, 31, 40, 41];
        let o1 = [0u64, 16, 32, 48];
        assert_eq!(
            batch.push_run(PassGatherRunDesc {
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 0,
                stride_dw: 8,
                prefix_dw: 2,
                args_len: 4,
                src_write_epoch: 0,
                src_offsets: &o1,
                prefix_words: &p1,
                corner_vpg: 0,
            }),
            Ok(4)
        );
        // Run 2: 65 draws from the SAME src 0x1000 written earlier on THIS list (epoch 10 <= 12:
        // previously dropped by `skip_prior_write`, now rescued at pass boundary!), disjoint dst_off=256.
        let p2: Vec<u32> = (0..65 * 3).map(|i| 1000 + i as u32).collect();
        let o2: Vec<u64> = (0..65).map(|i| 1024 + (i as u64) * 20).collect();
        assert_eq!(
            batch.push_run(PassGatherRunDesc {
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 256,
                stride_dw: 8,
                prefix_dw: 3,
                args_len: 5,
                src_write_epoch: 10,
                src_offsets: &o2,
                prefix_words: &p2,
                corner_vpg: 0,
            }),
            Ok(65)
        );
        assert_eq!(batch.run_count(), 2);
        assert_eq!(batch.job_count(), 69);
        assert_eq!(batch.prior_write_jobs(), 65);

        // Compile plan for a Direct list: MUST coalesce both runs into ONE single dispatch!
        let plan = batch.build_plan(false).expect("non-empty plan");
        assert_eq!(plan.total_jobs, 69);
        assert_eq!(plan.prior_write_jobs, 65);
        assert_eq!(plan.dispatches.len(), 1, "all pass runs sharing (src, dst) coalesce into 1 dispatch");
        assert_eq!(plan.dispatches[0].src_buf_raw, 0x1000);
        assert_eq!(plan.dispatches[0].dst_buf_raw, 0x9000);
        assert_eq!(plan.dispatches[0].job_count, 69);
        assert_eq!(plan.dispatches[0].groups_x, 2, "ceil(69 / 64) == 2 threadgroups");
        assert_eq!(plan.dispatches[0].corner_vpg, 0);

        // Verify barrier ordering & exact D3D12 sync/access masks:
        // Pre-barrier group: [src 0x1000 writer -> COMPUTE SRV, dst 0x9000 EXECUTE_INDIRECT -> COMPUTE UAV WAR].
        assert_eq!(plan.pre_barriers.len(), 2);
        assert_eq!(plan.pre_barriers[0].buf_raw, 0x1000);
        assert_eq!(plan.pre_barriers[0].role, PassGatherBarrierRole::SrcReadReady);
        assert_eq!(
            plan.pre_barriers[0].sync_before,
            D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
        );
        assert_eq!(plan.pre_barriers[0].sync_after, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(plan.pre_barriers[0].access_after, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        assert_eq!(plan.pre_barriers[1].buf_raw, 0x9000);
        assert_eq!(plan.pre_barriers[1].role, PassGatherBarrierRole::DstWriteWar);
        assert_eq!(plan.pre_barriers[1].sync_before, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(plan.pre_barriers[1].sync_after, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(plan.pre_barriers[1].access_before, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
        assert_eq!(plan.pre_barriers[1].access_after, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        // Post-barrier group: ONE barrier transitioning dst 0x9000 COMPUTE UAV -> EXECUTE_INDIRECT INDIRECT_ARGUMENT.
        assert_eq!(plan.post_barriers.len(), 1);
        assert_eq!(plan.post_barriers[0].buf_raw, 0x9000);
        assert_eq!(plan.post_barriers[0].role, PassGatherBarrierRole::DstIndirectReady);
        assert_eq!(plan.post_barriers[0].sync_before, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(plan.post_barriers[0].sync_after, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(plan.post_barriers[0].access_before, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert_eq!(plan.post_barriers[0].access_after, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);

        // Verify compute-queue plan never emits D3D12_BARRIER_SYNC_ALL_SHADING.
        let cmp_plan = batch.build_plan(true).expect("compute plan");
        assert_eq!(cmp_plan.pre_barriers[0].sync_before.0 & D3D12_BARRIER_SYNC_ALL_SHADING.0, 0);
        assert_ne!(cmp_plan.pre_barriers[0].sync_before.0 & D3D12_BARRIER_SYNC_COMPUTE_SHADING.0, 0);

        // Verify packed 5-dword job headers match MDEI_GATHER_SOURCE layout `[dst_dw, src_dw, pre_dw, pre_len, arg_len]`.
        let j0 = plan.dispatches[0].jobs_offset_dw as usize;
        assert_eq!(j0, p1.len() + p2.len());
        assert_eq!(&plan.upload_words[j0..j0 + 5], &[0, 0, 0, 2, 4]);
        let j4 = j0 + 4 * 5;
        assert_eq!(&plan.upload_words[j4..j4 + 5], &[64, 256, 8, 3, 5]);
        assert_eq!(&plan.upload_words[0..p1.len()], &p1);
        assert_eq!(&plan.upload_words[p1.len()..p1.len() + p2.len()], &p2[..]);
    }

    #[test]
    fn hoist_prepass_over_dag_rescues_disjoint_uavs_and_blocks_overlapping_writes() {
        let mut batch = PassGatherBatch::new();
        batch.begin_pass(10);
        let p = [1u32, 2];
        let o = [64u64];
        let desc = PassGatherRunDesc {
            src_buf_raw: 0x2000,
            dst_buf_raw: 0x9000,
            dst_off: 0,
            stride_dw: 8,
            prefix_dw: 2,
            args_len: 4,
            src_write_epoch: 5,
            src_offsets: &o,
            prefix_words: &p,
            corner_vpg: 0,
        };
        let disjoint_writes = [
            ScopedBufferWrite { buf_raw: 0x3000, start: 0, end: 4096, write_epoch: 12 },
            ScopedBufferWrite { buf_raw: 0x2000, start: 1024, end: 2048, write_epoch: 13 },
        ];
        // Kill-switch OFF rejects on any mid-pass write.
        assert_eq!(
            batch.hoist_prepass_over_dag(desc, Some(0x4000), &disjoint_writes, false),
            Err(PassGatherReject::MidPassWrite)
        );
        assert!(!parse_mdei_scoped_hazard(Some("0")));
        assert!(parse_mdei_scoped_hazard(None));

        // Scoped hazard ON rescues the run past disjoint UAV & disjoint byte range!
        let before = mdei_resource_scoped_saved();
        assert_eq!(
            batch.hoist_prepass_over_dag(desc, Some(0x4000), &disjoint_writes, true),
            Ok(1)
        );
        assert!(mdei_resource_scoped_saved() >= before + 1);

        // Overlapping arg byte range on `src_buf_raw` MUST fail closed.
        let overlap_src = [ScopedBufferWrite { buf_raw: 0x2000, start: 64, end: 80, write_epoch: 14 }];
        assert_eq!(
            batch.hoist_prepass_over_dag(desc, None, &overlap_src, true),
            Err(PassGatherReject::MidPassWrite)
        );

        // Write to `count_buf_raw` MUST fail closed.
        let overlap_count = [ScopedBufferWrite { buf_raw: 0x4000, start: 0, end: 4, write_epoch: 15 }];
        assert_eq!(
            batch.hoist_prepass_over_dag(desc, Some(0x4000), &overlap_count, true),
            Err(PassGatherReject::MidPassWrite)
        );
    }

    #[test]
    fn direct_mdei_run_gate_skips_n1_solo_snapshots_and_coalesces_pairs() {
        let mut gate = DirectMdeiRunGate::default();
        let (hoist0, solo0) = mdei_stage0_stats();
        let a0 = [3, 1, 0, 0, 0];
        let a1 = [6, 1, 3, 0, 0];
        // Solo Draw #0 followed by different PSO breaks without snapshotting!
        assert_eq!(gate.observe(0x100, 0x200, 0, a0, 2), DirectGateAction::DeferSolo);
        assert_eq!(
            gate.observe(0x111, 0x200, 0, a1, 2),
            DirectGateAction::FlushSoloThenDefer(a0, 0)
        );
        // Matching pair promotes into MDEI (`n >= 2`).
        assert_eq!(
            gate.observe(0x111, 0x200, 0, a0, 2),
            DirectGateAction::PromotePair {
                first_args: a1,
                second_args: a0,
                kind: 0,
            }
        );
        assert_eq!(gate.observe(0x111, 0x200, 0, a1, 2), DirectGateAction::Append);
        assert_eq!(gate.flush_pending(), None);
        // Pending solo draw flushes cleanly at end of pass.
        assert_eq!(gate.observe(0x222, 0x300, 1, a0, 2), DirectGateAction::DeferSolo);
        assert_eq!(gate.flush_pending(), Some((a0, 1)));

        note_mdei_prepass_hoisted(4);
        let (hoist1, solo1) = mdei_stage0_stats();
        assert!(hoist1 >= hoist0 + 4);
        assert!(solo1 >= solo0 + 2);
        assert_eq!(mdei_inline_mode(), 0, "LARP_MDEI_INLINE must stay default OFF (Bucket 4)");
        assert!(pass_gather_prepass_hoist_allowed(true, true, 5, 5, true, true));
        assert!(!pass_gather_prepass_hoist_allowed(true, true, 5, 6, true, true));
        assert!(!pass_gather_prepass_hoist_allowed(true, false, 5, 5, true, true));
        assert!(!pass_gather_prepass_hoist_allowed(false, true, 5, 5, false, false));
    }

    #[test]
    fn pass_gather_batch_rejects_mid_pass_writes_overlaps_overflows_and_bad_clamps() {
        let mut batch = PassGatherBatch::new();
        batch.begin_pass(20);
        let pre = [1u32, 2];
        let base_desc = PassGatherRunDesc {
            src_buf_raw: 0x1000,
            dst_buf_raw: 0x9000,
            dst_off: 0,
            stride_dw: 8,
            prefix_dw: 2,
            args_len: 4,
            src_write_epoch: 20,
            src_offsets: &[0],
            prefix_words: &pre,
            corner_vpg: 0,
        };

        // Mid-pass write (`src_write_epoch > pass_boundary_epoch`) MUST be rejected!
        assert_eq!(
            batch.push_run(PassGatherRunDesc { src_write_epoch: 21, ..base_desc }),
            Err(PassGatherReject::MidPassWrite)
        );
        // Empty, self-alias, bad args_len, bad stride, prefix mismatch, misaligned offset.
        assert_eq!(
            batch.push_run(PassGatherRunDesc { src_offsets: &[], prefix_words: &[], ..base_desc }),
            Err(PassGatherReject::Empty)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc { dst_buf_raw: 0x1000, ..base_desc }),
            Err(PassGatherReject::AliasHazard)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc { args_len: 6, ..base_desc }),
            Err(PassGatherReject::InvalidLayout)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc { stride_dw: 5, ..base_desc }),
            Err(PassGatherReject::InvalidLayout)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc { prefix_words: &[1], ..base_desc }),
            Err(PassGatherReject::InvalidLayout)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc { dst_off: 2, ..base_desc }),
            Err(PassGatherReject::InvalidLayout)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc { src_offsets: &[6], ..base_desc }),
            Err(PassGatherReject::InvalidLayout)
        );
        // u32 shader-index overflow on src_off or dst_off MUST be rejected!
        assert_eq!(
            batch.push_run(PassGatherRunDesc { src_offsets: &[u64::from(u32::MAX) - 7], ..base_desc }),
            Err(PassGatherReject::OffsetOverflow)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc { dst_off: u64::from(u32::MAX) - 15, ..base_desc }),
            Err(PassGatherReject::OffsetOverflow)
        );
        assert!(batch.is_empty(), "rejected pushes must leave batch unmodified");

        // Valid push occupies [0, 32) on dst 0x9000; overlapping [16, 48) MUST be rejected!
        assert_eq!(batch.push_run(base_desc), Ok(1));
        assert_eq!(
            batch.push_run(PassGatherRunDesc { dst_off: 16, ..base_desc }),
            Err(PassGatherReject::DstOverlap)
        );
        // Adjacent non-overlapping [32, 64) succeeds cleanly.
        assert_eq!(
            batch.push_run(PassGatherRunDesc { dst_off: 32, ..base_desc }),
            Ok(1)
        );
        assert_eq!(batch.job_count(), 2);

        // Clamp VA safety helper rejects wrapped/misaligned GPU VAs and zero budgets.
        let good_clamp = PassGatherClampCheck {
            kind: 1,
            stride: 20,
            records: 4,
            src_gpu_base: 0x10_0000,
            src_offset: 64,
            dst_gpu_base: 0x20_0000,
            dst_offset: 256,
            count_gpu_and_offset: Some((0x30_0000, 16)),
            budget_gpu: 0x40_0000,
            how: 0,
        };
        assert_eq!(good_clamp.validate(), Ok(80));
        assert_eq!(
            PassGatherClampCheck { src_gpu_base: u64::MAX - 15, src_offset: 16, ..good_clamp }.validate(),
            Err(PassGatherReject::OffsetOverflow)
        );
        assert_eq!(
            PassGatherClampCheck { dst_gpu_base: u64::MAX - 31, dst_offset: 0, ..good_clamp }.validate(),
            Err(PassGatherReject::OffsetOverflow)
        );
        assert_eq!(
            PassGatherClampCheck { budget_gpu: 0, ..good_clamp }.validate(),
            Err(PassGatherReject::InvalidLayout)
        );
        // Rect-expand mode does not touch budget -> budget_gpu == 0 is legal!
        assert_eq!(
            PassGatherClampCheck { how: RECT_EXPAND_INDEXED, budget_gpu: 0, ..good_clamp }.validate(),
            Ok(64)
        );
    }

    #[test]
    fn single_record_selector_and_shader_compile() {
        for records in [0, 1, 2, 64, 65, u32::MAX] {
            assert_eq!(
                super::select_pipeline(records, 0u32, Some(1u32)),
                u32::from(records == 1)
            );
            assert_eq!(super::select_pipeline(records, 0u32, None), 0u32);
        }
        assert!(super::parse_bool_default_on(None));
        assert!(super::parse_bool_default_on(Some("1")));
        assert!(!super::parse_bool_default_on(Some("0")));
        assert!(!super::parse_bool_default_on(Some("off")));
        for fits in [false, true] {
            for diag in [false, true] {
                for single in [false, true] {
                    super::compile_source(super::SOURCE, fits, diag, single)
                        .unwrap_or_else(|(e, msg)| {
                            panic!("clamp compile failed (fits={fits} diag={diag} single={single}): {e}: {msg:?}")
                        });
                }
            }
        }
    }

    #[test]
    fn rt_build_indirect_layout_planning_and_packing() {
        use super::{
            RtBuildConstPlan, RtBuildDispatchItem, pack_rt_build_indirect_words,
            plan_rt_build_const_layout, rt_build_mdei_key,
        };
        use larp_shader::RootType;
        use larp_shader::emit::UserData;

        assert_eq!(std::mem::size_of::<RtBuildDispatchItem>(), 20);
        assert_eq!(std::mem::align_of::<RtBuildDispatchItem>(), 4);
        assert_eq!(std::mem::offset_of!(RtBuildDispatchItem, consts), 0);
        assert_eq!(std::mem::offset_of!(RtBuildDispatchItem, groups_x), 16);

        // Single contiguous slice at offset 2 (preceded by unrelated Table entry).
        let ud = [
            UserData { index: 0, slot: 1, root: RootType::Table, dword: 0 },
            UserData { index: 4, slot: 0, root: RootType::Constants, dword: 2 },
            UserData { index: 2, slot: 0, root: RootType::Constants, dword: 0 },
            UserData { index: 5, slot: 0, root: RootType::Constants, dword: 3 },
            UserData { index: 3, slot: 0, root: RootType::Constants, dword: 1 },
        ];
        let plan = plan_rt_build_const_layout(&ud, 0, 4, 8).expect("single contiguous slice");
        assert_eq!(
            plan,
            RtBuildConstPlan::SingleConstSlice {
                dest_off: 2,
                len: 4,
                src_dwords: [0, 1, 2, 3, 0, 0, 0, 0],
            }
        );

        let items = [
            RtBuildDispatchItem { consts: [10, 11, 12, 13], groups_x: 7 },
            RtBuildDispatchItem { consts: [20, 21, 22, 23], groups_x: 9 },
        ];
        let mut words = Vec::new();
        let stride_dw = pack_rt_build_indirect_words(&plan, &items, false, &mut words).unwrap();
        assert_eq!(stride_dw, 7);
        assert_eq!(
            words,
            vec![10, 11, 12, 13, 7, 1, 1, 20, 21, 22, 23, 9, 1, 1]
        );
        let key = rt_build_mdei_key(0x1234, 3, 2, 4);
        assert_eq!(key.stride_dwords(), stride_dw);
        assert_eq!(key.byte_stride(), stride_dw * 4);
        assert!(!key.has_64bit());

        // Count < 2 rejected cleanly.
        assert_eq!(
            pack_rt_build_indirect_words(&plan, &items[..1], false, &mut words),
            Err("count_lt_2")
        );
        // Zero / over-limit groups_x rejected cleanly.
        let bad = [
            items[0],
            RtBuildDispatchItem { consts: [1, 2, 3, 4], groups_x: 0 },
        ];
        assert_eq!(
            pack_rt_build_indirect_words(&plan, &bad, false, &mut words),
            Err("bad_groups_x")
        );
        let over = [
            items[0],
            RtBuildDispatchItem { consts: [1, 2, 3, 4], groups_x: super::PART + 1 },
        ];
        assert_eq!(
            pack_rt_build_indirect_words(&plan, &over, false, &mut words),
            Err("bad_groups_x")
        );
        // PureDispatch fallback when title_ridx is unused (16-byte stride).
        let pure = plan_rt_build_const_layout(&ud, 9, 4, 8).unwrap();
        assert_eq!(pure, RtBuildConstPlan::PureDispatch);
        let pure_stride = pack_rt_build_indirect_words(&pure, &items, false, &mut words).unwrap();
        assert_eq!(pure_stride, 4);
        assert_eq!(words, vec![7, 1, 1, 0, 9, 1, 1, 0]);
        // Disjoint slices rejected so caller falls back cleanly.
        let gap = [
            UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 },
            UserData { index: 2, slot: 0, root: RootType::Constants, dword: 1 },
        ];
        assert_eq!(plan_rt_build_const_layout(&gap, 0, 4, 8), None);
        // Out-of-range dword rejected.
        let oob = [UserData { index: 0, slot: 0, root: RootType::Constants, dword: 4 }];
        assert_eq!(plan_rt_build_const_layout(&oob, 0, 4, 8), None);
    }

    #[test]
    fn ns3_4_2_rt_build_default_indirect_barrier_layout_and_kill_switch() {
        use super::{
            MDEI_RING_ALIGN, RT_BUILD_DEFAULT_RING_BYTES, parse_rt_build_indirect_enabled,
            rt_build_default_arg_bytes, rt_build_default_post_copy_barrier,
            rt_build_default_pre_copy_barrier,
        };

        assert!(parse_rt_build_indirect_enabled(None));
        assert!(parse_rt_build_indirect_enabled(Some("1")));
        assert!(parse_rt_build_indirect_enabled(Some("ON")));
        assert!(parse_rt_build_indirect_enabled(Some("true")));
        for off in ["0", "off", " FALSE ", "no"] {
            assert!(!parse_rt_build_indirect_enabled(Some(off)));
        }
        assert_eq!(RT_BUILD_DEFAULT_RING_BYTES, 4 << 20);
        assert_eq!(RT_BUILD_DEFAULT_RING_BYTES % MDEI_RING_ALIGN, 0);
        assert_eq!(rt_build_default_arg_bytes(7, 10), Some(280));
        assert_eq!(rt_build_default_arg_bytes(4, 3), Some(48));

        let pre_first = rt_build_default_pre_copy_barrier(false);
        assert_eq!(pre_first.sync_before, D3D12_BARRIER_SYNC_NONE);
        assert_eq!(pre_first.sync_after, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(pre_first.access_before, D3D12_BARRIER_ACCESS_NO_ACCESS);
        assert_eq!(pre_first.access_after, D3D12_BARRIER_ACCESS_COPY_DEST);
        assert_eq!((pre_first.offset, pre_first.size), (0, u64::MAX));

        let pre_reuse = rt_build_default_pre_copy_barrier(true);
        assert_eq!(pre_reuse.sync_before, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(pre_reuse.sync_after, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(pre_reuse.access_before, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
        assert_eq!(pre_reuse.access_after, D3D12_BARRIER_ACCESS_COPY_DEST);
        assert_eq!((pre_reuse.offset, pre_reuse.size), (0, u64::MAX));

        let post = rt_build_default_post_copy_barrier();
        assert_eq!(post.sync_before, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(post.sync_after, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(post.access_before, D3D12_BARRIER_ACCESS_COPY_DEST);
        assert_eq!(post.access_after, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
        assert_eq!((post.offset, post.size), (0, u64::MAX));
    }

    #[test]
    fn corner_mdei_gather_source_compiles_and_matches_no_budget_semantics() {
        let blob = compile_corner_mdei_gather().expect("corner_mdei_gather cs_5_1 compile");
        assert!(unsafe { blob.GetBufferSize() } > 0);
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("MAX_MESH_1D"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("static const uint BUDGET = 1u << 29;"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("BUDGET / max(verts_per_group, 1u)"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("(how_flags & 64u) != 0u"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("(how_flags & 128u) != 0u"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("uint vpg = (gx == 0u) ? 0u : verts_per_group;"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("dst_cmds[draw_at] = vpg;"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("dst_cmds[draw_at + 1u] = gx;"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("dst_cmds[draw_at + 2u] = 0u;"));
        assert!(CORNER_MDEI_GATHER_SOURCE.contains("dst_cmds[draw_at + 3u] = 0u;"));
        assert!(!CORNER_MDEI_GATHER_SOURCE.contains("budget["));

        assert_eq!(corner_mdei_header(46, 12, 384), [46, 12, 384, ONE_DIM_MESH]);

        // Cross-check D3D12_DRAW_ARGUMENTS layout & clamping against `CORNER_MESH_EXPAND | CORNER_MESH_NO_BUDGET`.
        const BUDGET: u32 = 1u32 << 29;
        let max_mesh = 65_535u32;
        let vpg = 384u32;
        let cap = BUDGET / vpg; // 1_398_101 (> max_mesh)
        assert_eq!(rewrite_corner_mesh_no_budget_record([0, 1, 1], vpg, max_mesh, true), [0, 0, 0, 0]);
        assert_eq!(rewrite_corner_mesh_no_budget_record([0, 0, 0], vpg, max_mesh, true), [0, 0, 0, 0]);
        assert_eq!(rewrite_corner_mesh_no_budget_record([1, 1, 1], vpg, max_mesh, true), [vpg, 1, 0, 0]);
        assert_eq!(rewrite_corner_mesh_no_budget_record([32, 0, 0], vpg, max_mesh, true), [vpg, 32, 0, 0]);
        assert_eq!(rewrite_corner_mesh_no_budget_record([32, 5, 7], vpg, max_mesh, true), [vpg, 32, 0, 0]);
        assert_eq!(rewrite_corner_mesh_no_budget_record([max_mesh, 1, 1], vpg, max_mesh, true), [vpg, max_mesh, 0, 0]);
        assert_eq!(rewrite_corner_mesh_no_budget_record([max_mesh + 1, 1, 1], vpg, max_mesh, true), [0, 0, 0, 0]);
        assert_eq!(rewrite_corner_mesh_no_budget_record([32, 1, 1], 0, max_mesh, true), [0, 0, 0, 0]);
        // High verts_per_group where 1<<29 cap is tighter than MAX_MESH_1D.
        let big_vpg = 16_384u32;
        let tight_cap = BUDGET / big_vpg; // 32_768
        assert!(tight_cap < cap && tight_cap < max_mesh);
        assert_eq!(rewrite_corner_mesh_no_budget_record([tight_cap, 1, 1], big_vpg, max_mesh, true), [big_vpg, tight_cap, 0, 0]);
        assert_eq!(rewrite_corner_mesh_no_budget_record([tight_cap + 1, 1, 1], big_vpg, max_mesh, true), [0, 0, 0, 0]);
    }

    #[test]
    fn corner_mdei_kill_switch_and_counters() {
        // LARP_CORNER_MDEI uses parse_bool_default_on: default ON, 0|off|false|no disable.
        for on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes"), Some("TRUE")] {
            assert!(parse_bool_default_on(on), "expected ON for {on:?}");
        }
        for off in [Some("0"), Some("off"), Some("false"), Some("no"), Some(" OFF "), Some("False")] {
            assert!(!parse_bool_default_on(off), "expected OFF for {off:?}");
        }
        let (b0, d0) = corner_mdei_stats();
        note_corner_mdei_batch(46);
        note_corner_mdei_batch(20);
        let (b1, d1) = corner_mdei_stats();
        assert_eq!(b1 - b0, 2);
        assert_eq!(d1 - d0, 66);

        let (pb0, ps0, pm0) = corner_prepass_stats();
        note_corner_prepass_batch(0, 0);
        assert_eq!(corner_prepass_stats(), (pb0, ps0, pm0));
        note_corner_prepass_batch(3, 12);
        note_corner_prepass_batch(1, 0);
        let (pb1, ps1, pm1) = corner_prepass_stats();
        assert_eq!(pb1 - pb0, 2);
        assert_eq!(ps1 - ps0, 4);
        assert_eq!(pm1 - pm0, 12);

        let (sk0, rk0) = corner_prepass_rebind_skip_stats();
        note_corner_prepass_rebind_skips(0, 0);
        assert_eq!(corner_prepass_rebind_skip_stats(), (sk0, rk0));
        note_corner_prepass_rebind_skips(11, 7);
        note_corner_prepass_rebind_skips(3, 0);
        let (sk1, rk1) = corner_prepass_rebind_skip_stats();
        assert_eq!(sk1 - sk0, 14);
        assert_eq!(rk1 - rk0, 7);

        let r0 = corner_prepass_reject_stats();
        let all = [
            CornerPrepassReject::Drawn,
            CornerPrepassReject::Epoch,
            CornerPrepassReject::KillOrUav,
            CornerPrepassReject::StateExtra,
            CornerPrepassReject::StateWords,
            CornerPrepassReject::StateVpSc,
            CornerPrepassReject::StateVrsDirty,
            CornerPrepassReject::StateQueue,
            CornerPrepassReject::StateOther,
            CornerPrepassReject::Stage,
        ];
        for (idx, reason) in all.iter().copied().enumerate() {
            for _ in 0..=idx {
                note_corner_prepass_reject(reason);
            }
        }
        let r1 = corner_prepass_reject_stats();
        for (idx, reason) in all.iter().copied().enumerate() {
            assert_eq!(r1[reason as usize] - r0[reason as usize], (idx + 1) as u64, "mismatch for {reason:?}");
        }
    }

    #[test]
    fn pass_gather_batch_groups_mixed_regular_and_corner_vpg_with_single_barriers() {
        let mut batch = PassGatherBatch::new();
        batch.begin_pass(5);

        // Interleave CornerVs vpg=384 solo, regular, CornerVs vpg=192 MDEI, CornerVs vpg=384 MDEI
        // sharing (src=0x1000, dst=0x9000), plus a second CornerVs source 0x2000.
        assert_eq!(
            batch.push_run(PassGatherRunDesc {
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 0,
                stride_dw: 4,
                prefix_dw: 0,
                args_len: 4,
                src_write_epoch: 4,
                src_offsets: &[12],
                prefix_words: &[],
                corner_vpg: 384,
            }),
            Ok(1)
        );
        let reg_pre = [10u32, 11, 20, 21];
        assert_eq!(
            batch.push_run(PassGatherRunDesc {
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 256,
                stride_dw: 6,
                prefix_dw: 2,
                args_len: 4,
                src_write_epoch: 0,
                src_offsets: &[64, 80],
                prefix_words: &reg_pre,
                corner_vpg: 0,
            }),
            Ok(2)
        );
        let c192_pre = [30u32, 31, 40, 41];
        assert_eq!(
            batch.push_run(PassGatherRunDesc {
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 512,
                stride_dw: 6,
                prefix_dw: 2,
                args_len: 4,
                src_write_epoch: 5,
                src_offsets: &[128, 140],
                prefix_words: &c192_pre,
                corner_vpg: 192,
            }),
            Ok(2)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc {
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 768,
                stride_dw: 4,
                prefix_dw: 0,
                args_len: 4,
                src_write_epoch: 5,
                src_offsets: &[160, 172],
                prefix_words: &[],
                corner_vpg: 384,
            }),
            Ok(2)
        );
        assert_eq!(
            batch.push_run(PassGatherRunDesc {
                src_buf_raw: 0x2000,
                dst_buf_raw: 0x9000,
                dst_off: 1024,
                stride_dw: 4,
                prefix_dw: 0,
                args_len: 4,
                src_write_epoch: 0,
                src_offsets: &[0],
                prefix_words: &[],
                corner_vpg: 384,
            }),
            Ok(1)
        );

        let plan = batch.build_plan(false).expect("mixed plan");
        assert_eq!(plan.total_jobs, 8);
        assert_eq!(plan.prior_write_jobs, 5);
        // ONE shared pre-barrier group (2 unique srcs + 1 unique dst) & ONE post-barrier group (1 unique dst).
        assert_eq!(plan.pre_barriers.len(), 3);
        assert_eq!(
            plan.pre_barriers.iter().filter(|b| b.role == PassGatherBarrierRole::SrcReadReady).count(),
            2
        );
        assert_eq!(
            plan.pre_barriers.iter().filter(|b| b.role == PassGatherBarrierRole::DstWriteWar).count(),
            1
        );
        assert_eq!(plan.post_barriers.len(), 1);
        assert_eq!(plan.post_barriers[0].role, PassGatherBarrierRole::DstIndirectReady);

        // Regular (`corner_vpg == 0`) first, then `CornerVs` grouped by `(src_buf_raw, dst_buf_raw, corner_vpg)`.
        assert_eq!(plan.dispatches.len(), 4);
        assert_eq!(
            (plan.dispatches[0].src_buf_raw, plan.dispatches[0].dst_buf_raw, plan.dispatches[0].corner_vpg, plan.dispatches[0].job_count),
            (0x1000, 0x9000, 0, 2)
        );
        assert_eq!(
            (plan.dispatches[1].src_buf_raw, plan.dispatches[1].dst_buf_raw, plan.dispatches[1].corner_vpg, plan.dispatches[1].job_count),
            (0x1000, 0x9000, 192, 2)
        );
        assert_eq!(
            (plan.dispatches[2].src_buf_raw, plan.dispatches[2].dst_buf_raw, plan.dispatches[2].corner_vpg, plan.dispatches[2].job_count),
            (0x1000, 0x9000, 384, 3)
        );
        assert_eq!(
            (plan.dispatches[3].src_buf_raw, plan.dispatches[3].dst_buf_raw, plan.dispatches[3].corner_vpg, plan.dispatches[3].job_count),
            (0x2000, 0x9000, 384, 1)
        );
        // Header encoding matches `corner_mdei_header` for every corner dispatch.
        for d in &plan.dispatches[1..] {
            assert_eq!(
                corner_mdei_header(d.job_count, d.jobs_offset_dw, d.corner_vpg),
                [d.job_count, d.jobs_offset_dw, d.corner_vpg, ONE_DIM_MESH]
            );
        }
        // Solo CornerVs vpg=384 job 0 from src=0x1000 packs `[dst_dw=0, src_dw=3, pre_dw=0, pre_len=0, args_len=4]`.
        // The later two vpg=384 jobs were pushed after 8 prefix dwords (reg_pre + c192_pre); `pre_len=0` skips reading `pre_dw`.
        let j_384 = plan.dispatches[2].jobs_offset_dw as usize;
        assert_eq!(&plan.upload_words[j_384..j_384 + 5], &[0, 3, 0, 0, 4]);
        assert_eq!(&plan.upload_words[j_384 + 5..j_384 + 10], &[192, 40, 8, 0, 4]);
        assert_eq!(&plan.upload_words[j_384 + 10..j_384 + 15], &[196, 43, 8, 0, 4]);

        // CornerVs validates 12-byte (3-dword) source reads and 16-byte (4-dword) dest writes.
        // At `u32::MAX - 15` (0xFFFF_FFF0): +12 = 0xFFFF_FFFC fits (CornerVs Ok), while +16 overflows (regular Err).
        let mut corner_edge = PassGatherBatch::new();
        corner_edge.begin_pass(1);
        let ok_corner = PassGatherRunDesc {
            src_buf_raw: 0x3000,
            dst_buf_raw: 0x9000,
            dst_off: 0,
            stride_dw: 4,
            prefix_dw: 0,
            args_len: 4,
            src_write_epoch: 0,
            src_offsets: &[u64::from(u32::MAX) - 15],
            prefix_words: &[],
            corner_vpg: 256,
        };
        assert_eq!(corner_edge.push_run(ok_corner), Ok(1));
        assert_eq!(
            corner_edge.push_run(PassGatherRunDesc {
                dst_off: 256,
                corner_vpg: 0,
                ..ok_corner
            }),
            Err(PassGatherReject::OffsetOverflow)
        );
        assert_eq!(
            corner_edge.push_run(PassGatherRunDesc {
                dst_off: 256,
                src_offsets: &[u64::from(u32::MAX) - 11],
                ..ok_corner
            }),
            Err(PassGatherReject::OffsetOverflow)
        );
        assert_eq!(
            corner_edge.push_run(PassGatherRunDesc { dst_off: 256, args_len: 3, ..ok_corner }),
            Err(PassGatherReject::InvalidLayout)
        );
        assert_eq!(
            corner_edge.push_run(PassGatherRunDesc { dst_off: 256, args_len: 5, ..ok_corner }),
            Err(PassGatherReject::InvalidLayout)
        );
        assert_eq!(
            corner_edge.push_run(PassGatherRunDesc { dst_off: 256, stride_dw: 3, ..ok_corner }),
            Err(PassGatherReject::InvalidLayout)
        );
        assert_eq!(corner_edge.job_count(), 1);
    }

    #[test]
    fn mdei_ring_bytes_fits_ultra_low_and_small_card_heaps() {
        assert_eq!(mdei_ring_bytes_for(8 << 20), 8 << 20);
        assert_eq!(mdei_ring_bytes_for(16 << 20), 16 << 20);
        assert_eq!(mdei_ring_bytes_for(32 << 20), 32 << 20);
        assert_eq!(mdei_ring_bytes_for(64 << 20), 32 << 20);
        assert_eq!(mdei_ring_bytes_for(2 << 20), 4 << 20);
    }

    #[test]
    fn parse_bool_default_off_handles_amd_mesh_mdei_values() {
        for off in [None, Some(""), Some("0"), Some("false"), Some("no"), Some("off"), Some(" OFF ")] {
            assert!(!parse_bool_default_off(off), "expected false for {off:?}");
        }
        for on in [Some("1"), Some("on"), Some("true"), Some("yes"), Some(" TRUE "), Some("On")] {
            assert!(parse_bool_default_off(on), "expected true for {on:?}");
        }
    }

    #[test]
    fn mdei_gather_war_pre_barrier_matches_pass_gather_and_dedups_disjoint_dsts() {
        let (sync_before, sync_after, access_before, access_after) = mdei_dst_war_barrier_state();
        assert_eq!(sync_before, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(sync_after, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(access_before, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
        assert_eq!(access_after, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        // Must match `PassGatherBatch::build_plan`'s `DstWriteWar` barrier verbatim.
        let mut batch = PassGatherBatch::new();
        batch.begin_pass(1);
        assert_eq!(
            batch.push_run(PassGatherRunDesc {
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 0,
                stride_dw: 4,
                prefix_dw: 0,
                args_len: 4,
                src_write_epoch: 0,
                src_offsets: &[0],
                prefix_words: &[],
                corner_vpg: 0,
            }),
            Ok(1)
        );
        let plan = batch.build_plan(false).unwrap();
        let war = plan
            .pre_barriers
            .iter()
            .find(|b| b.role == PassGatherBarrierRole::DstWriteWar)
            .unwrap();
        assert_eq!(
            (war.sync_before, war.sync_after, war.access_before, war.access_after),
            (sync_before, sync_after, access_before, access_after)
        );

        // Filters zeroes, src/dst overlaps, and duplicates while spilling > MDEI_INLINE_BARRIER_CAP.
        let mut stack = [0usize; MDEI_INLINE_BARRIER_CAP];
        let mut overflow = Vec::new();
        let n = filter_disjoint_war_dst_raws(
            &[0x1000, 0x2000],
            &[0, 0x1000, 0x9000, 0x9000, 0x2000, 0xA000],
            &mut stack,
            &mut overflow,
        );
        assert!(overflow.is_empty());
        assert_eq!(&stack[..n], &[0x9000, 0xA000]);

        let many: Vec<usize> = (1..=(MDEI_INLINE_BARRIER_CAP + 4)).map(|i| 0x5000 + i).collect();
        let mut stack2 = [0usize; MDEI_INLINE_BARRIER_CAP];
        let mut overflow2 = Vec::new();
        let n2 = filter_disjoint_war_dst_raws(&[0x5002], &many, &mut stack2, &mut overflow2);
        assert_eq!(n2, MDEI_INLINE_BARRIER_CAP + 3);
        assert_eq!(overflow2.len(), n2);
        assert!(!overflow2.contains(&0x5002));
    }

    #[test]
    fn pod_skip_worker_com_delegates_to_cmd_sink() {
        let id = 0x1BD1_0051u64;
        assert_eq!(
            super::pod_skip_worker_com(id),
            crate::host::cmd_sink::pod_only_active(id)
        );
    }
}
