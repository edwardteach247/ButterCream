//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

#[cfg(test)]
thread_local! {
    /// `(sampler, nonuniform)` of each view-heap handle made on this thread
    /// ([`Shader::heap_handle`]), for tests.
    pub(crate) static HEAP_HANDLES: std::cell::RefCell<Vec<(bool, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Where the shader reads its user data: `b0` in this space (or `b1` for
/// Pixel Shaders under unified `GlobalGfx`, [`PS_USER_DATA_REG`]).
pub const USER_DATA_SPACE: u32 = 0;
/// Pixel Shader user-data CBV register (`b1, space0`) under unified `GlobalGfx`
/// (`LARP_GLOBAL_GFX_RS=1`), disjoint from VS/MS `b0, space0` so NVIDIA drivers
/// never alias MS and PS constant banks (LarpCity #2811).
pub const PS_USER_DATA_REG: u32 = 1;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;
/// Where canonical global static samplers (`CANONICAL_SAMPLERS[0..27]`) are
/// bound (`s0..s26, space2`) for unified global root signatures (`LARP_GLOBAL_ROOT_SIG=1`).
pub const GLOBAL_SAMPLER_SPACE: u32 = 2;
/// Layer constants root CBV (`b13, space50`) for [`super::hdr_join`] (RenoDX / LMB `W9D-15`).
pub const LAYER_CONSTANTS_REGISTER: u32 = 13;
pub const LAYER_CONSTANTS_SPACE: u32 = 50;
pub const LAYER_CONSTANTS_BYTES: u32 = 128;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] (fused `SLOT_META`):
/// a raw buffer of [`SLOT_STRIDES_COUNT`] dwords the host keeps per view heap
/// slot:
/// - bits `0..25` ([`VIEW_STRIDE_BITS`]): bytes per element of the buffer view
///   (0: none or not a buffer; console strides fit in 14 bits);
/// - bit `26` ([`VIEW_CONSTANT`]): slot holds a constant buffer view (`CBV`);
/// - bits `27..28` ([`VIEW_SHIFT_MASK`]): `(raw_view_shift >> 2)` in `0..3`
///   (`0, 4, 8, or 12` bytes by which a raw view begins before the console view);
/// - bit `29` ([`VIEW_STRUCTURE`]): slot holds a host ray-tracing structure;
/// - bit `30` ([`VIEW_SIGNED`]): signed (`SINT`) typed integer buffer view;
/// - bit `31` ([`VIEW_INTEGER`]): typed integer buffer view (`UINT`/`SINT`).
/// Opt-in `LARP_FMF_ARCP=1` (`04-jaxe 9d68a0d7`): emits LLVM 3.7 `arcp` (`1 << 4`)
/// on non-strict float divisions while preserving `strict_fp_insts()`.
fn fmf_arcp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FMF_ARCP")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

pub const SLOT_STRIDES: u8 = 255;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// Low bits of each [`SLOT_STRIDES`] dword holding the element stride (up to 64 MiB).
pub const VIEW_STRIDE_BITS: u32 = (1 << 26) - 1;
/// Bit of [`SLOT_STRIDES`] (`SLOT_META`) marking a constant buffer view (`CBV`),
/// preventing `s_buffer_load` from misinterpreting a live `T#` texture or null slot as a `V#` (`17-revive`).
pub const VIEW_CONSTANT: u32 = 1 << 26;
/// Bit position of the 2-bit `(shift >> 2)` field inside [`SLOT_STRIDES`] (`SLOT_META`).
pub const VIEW_SHIFT_SHIFT: u32 = 27;
/// Mask of the 2-bit `(shift >> 2)` field inside [`SLOT_STRIDES`] (`SLOT_META`).
pub const VIEW_SHIFT_MASK: u32 = 3 << VIEW_SHIFT_SHIFT;
/// Bit of [`SLOT_STRIDES`] (`SLOT_META`) marking a host ray-tracing structure slot.
pub const VIEW_STRUCTURE: u32 = 1 << 29;
/// High bit of a [`SLOT_STRIDES`] dword: typed integer buffer view (`UINT`/`SINT`).
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) integer buffer format.
pub const VIEW_SIGNED: u32 = 1 << 30;

/// The root SRV `t<SLOT_SHIFTS>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads a buffer through a descriptor from a table or the view heap: a raw
/// buffer of [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the
/// bytes (0, 4, 8 or 12) by which the raw view at host view heap slot `i`
/// begins before the console's view it was made from (0 for any other
/// kind of view). D3D12 requires a raw view to begin on 16 bytes; the
/// console's untyped views (structured and raw) begin on any dword (the
/// instance culling's index lists), so the host makes each from
/// the 16 bytes at or below its start. The shader adds the dword to every
/// byte offset through such a view, except where the sum passes 2^32 (an
/// offset the console finds outside the view stays outside it), and takes
/// it from the bytes a size query reports. Root views have their own
/// dword for it ([`USER_VIEW_BIAS`]).
///
/// A slot that shows a host ray-tracing structure has [`SHIFT_STRUCTURE`]
/// there instead.
pub const SLOT_SHIFTS: u8 = 253;

/// The [`SLOT_SHIFTS`] dword of a host view heap slot that shows a host
/// ray-tracing structure (`larp_gpu::rt::show`), and of no other slot. A
/// replacement that picks a structure from the view heap by a slot it reads
/// from memory (a light record's) traces only a slot with it
/// (`shaders/replace/trace_shadow_rays.hlsli` `shows_structure`): any other
/// descriptor read as a structure is undefined, and on AMD RDNA 2 the walk
/// took its bytes as a node address, page-faulted in the descriptor range
/// and removed the device, or never ended and hung the GPU, at the world's
/// first frames. No raw read goes through such a slot, so no offset takes it.
pub const SHIFT_STRUCTURE: u32 = 0x80;

/// With `LARP_LOAD_GROUPS` (`26-mandy` W9D+-3): bits kept from `SLOT_SHIFTS` (`t253`),
/// preserving 0, 4, 8, 12 and [`SHIFT_STRUCTURE`] (`0x80`) while proving `shift <= 252`
/// and 4-byte alignment for raw load coalescing (`bitcode::groups`).
pub const SHIFT_MASK: u32 = 0xfc;

/// With `LARP_LOAD_GROUPS` (`26-mandy` W9D+-3): bits kept for 16-byte unit offsets in
/// [`CONSTANTS_IN_HEAP`] / [`BYTES_IN_HEAP`] words, covering every byte up to
/// [`CONSTANTS_REACH`] (`0x7fff_0000`, `0x07ff_f000 <= 0x07ff_ffff` 16-byte units) while
/// proving byte offsets stay strictly below `2^31` (leaving room for `+16` without wrap).
pub const IN_HEAP_UNITS: u32 = 0x07ff_ffff;

/// `t<SLOT_TABLES>` in [`ROOT_CBV_SPACE`] is a raw buffer of host view
/// slots the host binds for the stage: a view table's user-data dword is
/// the byte offset of the table's list there times 8, and the descriptor at
/// byte `b` of the table (its address as the console code computes it) is
/// the view at the heap slot in dword `b / 32` of the list. A stage that
/// reads a view table's descriptor lists the slot in
/// [`super::HostShader::root_srvs`]. Sampler tables are not read through
/// lists.
///
/// The dword of a constant view says where its constants lie, and the
/// shader reads them as raw bytes: with [`CONSTANTS_IN_HEAP`] set, at the
/// offset in its low 28 bits, in units of 16 bytes, of the raw view at
/// heap slot [`heap_view_slot`]; otherwise at byte 0 of the raw view at the
/// heap slot the dword names.
///
/// The dword of a buffer view may say the same of the view's bytes
/// ([`BYTES_IN_HEAP`]), except where the shader takes the dword as a slot
/// alone ([`super::HostShader::slot_views`]): the host then makes no view
/// of them.
pub const SLOT_TABLES: u8 = 252;
/// Pixel Shader's table-list SRV (`t247, space1`) under unified `GlobalGfx`
/// (`LARP_GLOBAL_GFX_RS=1`), disjoint from primary stage `t252` and RTAS
/// `t248..t251` so one `GlobalGfx` root signature serves both VS+PS and MS+PS.
pub const SLOT_TABLES_PS: u8 = 247;
/// Logical root-SRV slot for the unbounded view-heap SRV descriptor table
/// (`t0..u32::MAX, space5`, `80-vcrr abdd565`), disjoint from `SLOT_TABLES_PS = 247`
/// and `SLOT_RTAS = 248`.
pub const SLOT_HEAP_VIEWS: u8 = 246;
/// Register space for the unbounded view-heap SRV descriptor table (`t0..u32::MAX, space5`),
/// disjoint from `USER_DATA_SPACE = 0`, `ROOT_CBV_SPACE = 1`, `GLOBAL_SAMPLER_SPACE = 2`,
/// `SAMPLER_DATA_SPACE = 4`, and `LAYER_CONSTANTS_SPACE = 50`.
pub const HEAP_VIEWS_SPACE: u32 = 5;

thread_local! {
    static HEAP_VIEWS_TAKEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Returns and clears whether the shader last finished on this thread takes raw
/// buffer views from [`HEAP_VIEWS_SPACE`].
pub(crate) fn take_heap_views_taken() -> bool {
    HEAP_VIEWS_TAKEN.replace(false)
}

/// Low 28 bits of a [`SLOT_TABLES`] / [`SLOT_TABLES_PS`] word: heap slot
/// (when bit 31 is clear) or 16-byte heap offset (when bit 31 is set).
pub const TABLE_SLOT_MASK: u32 = (1 << 28) - 1;
/// Bit position of the 2-bit `(raw_view_shift >> 2)` packed into non-heap
/// [`SLOT_TABLES`] words (`LARP_PACKED_T252=1`), eliminating dependent `t253` loads.
pub const TABLE_SHIFT_SHIFT: u32 = 28;
/// Bit 30 of a non-heap [`SLOT_TABLES`] word: marks a host ray-tracing structure slot.
pub const TABLE_STRUCTURE: u32 = 1 << 30;

/// `t<SLOT_DIRECT_BASE + k>` (or `b<SLOT_DIRECT_BASE + k>` with `LARP_DIRECT_CBV`) in
/// [`ROOT_CBV_SPACE`]: a root view the host binds directly at the constants/bytes of a
/// table view read only at fixed offsets (`Mangrove` / `larpcity/larp #3458`).
pub const SLOT_DIRECT_BASE: u8 = 128;
/// How many [`SLOT_DIRECT_BASE`] slots a single stage may take.
pub const MAX_DIRECT_SLOTS: u8 = 16;

/// Whether root SRV/CBV `slot` is a direct table-view slot ([`SLOT_DIRECT_BASE`]).
pub const fn is_direct_constant_slot(slot: u8) -> bool {
    slot >= SLOT_DIRECT_BASE && slot < SLOT_DIRECT_BASE + MAX_DIRECT_SLOTS
}

/// Where the bytes a root SRV/CBV of a table's constant view reads lie (`larp-gpu`'s
/// `crate::draw::Constants`), for [`direct_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectSource {
    Heap,
    Card,
    Copied,
    Cpu,
}

/// How a root view of a table's constant view reads `end` bytes ([`direct_plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectPlan {
    InPlace,
    Padded { copy: u64, on_card: bool },
}

/// How a root SRV of a table's constant view of `size` bytes reads `end` bytes,
/// `room` of them in its buffer from the view's first (`Mangrove` `DirectConstant`).
pub fn direct_plan(source: DirectSource, room: u64, size: u32, end: u32) -> DirectPlan {
    let (size, end) = (u64::from(size), u64::from(end));
    let readable = match source {
        DirectSource::Heap => room,
        DirectSource::Card | DirectSource::Copied | DirectSource::Cpu => {
            room.min(size.next_multiple_of(256))
        }
    };
    if end <= readable {
        DirectPlan::InPlace
    } else {
        DirectPlan::Padded {
            copy: size.min(end),
            on_card: source != DirectSource::Cpu,
        }
    }
}

/// The bit of a constant view's dword in a table's list ([`SLOT_TABLES`])
/// that says its constants lie in title memory the card reads in place.
pub const CONSTANTS_IN_HEAP: u32 = 1 << 31;

/// The bit of a buffer view's dword in a table's list ([`SLOT_TABLES`])
/// that says its bytes lie in title memory the card reads in place, in the
/// form of [`CONSTANTS_IN_HEAP`]: the view's first byte is at the offset in
/// the dword's low 28 bits, in units of 16 bytes, of the raw view at heap
/// slot [`heap_view_slot`]. The view has no end there: a read past its
/// bytes reads what lies after them in the title's memory. At no entry of
/// [`super::HostShader::slot_views`].
pub const BYTES_IN_HEAP: u32 = CONSTANTS_IN_HEAP;

/// Bits 28–29 of a [`BYTES_IN_HEAP`] dword carry the 4-byte offset (`0/4/8/12`)
/// inside the 16-byte unit named by bits 0..27 (`W8D-3` / `#6846`).
pub const BYTES_PLACE: u32 = 0x3000_0000;

/// The most bytes the view at [`heap_view_slot`] may show: a list's dword
/// names an offset in 28 bits of 16 bytes ([`CONSTANTS_IN_HEAP`]), and the
/// translation keeps the byte offset of every raw load below 2^31 - 64.
pub const CONSTANTS_REACH: u64 = 0x7fff_0000;

/// The view-heap slot of the raw view of the title memory the card reads
/// in place (the title's graphics heap), which a table's constants are
/// read through by offset ([`CONSTANTS_IN_HEAP`]): the first slot past the
/// null slot that ends the title's slots ([`view_title_limit`]), the same
/// in every shader translated under one limit. The host makes the view
/// there once and never again.
pub fn heap_view_slot() -> u32 {
    view_title_limit() + 1
}

/// Entries of the loop report's buffer ([`loop_report_slot`]), a power of
/// two; an entry is four dwords.
pub const LOOP_REPORT_ENTRIES: u32 = 1 << 16;

/// The view-heap slot of the loop report's buffer ([`super::loop_report`]):
/// the slot after [`heap_view_slot`], the same in every shader translated
/// under one limit. The host shows the buffer there, writable; where it
/// does not, the slot is null and the stores do nothing.
pub fn loop_report_slot() -> u32 {
    heap_view_slot() + 1
}

/// What the loop at console offset `offset` of program `hash` stores when a
/// lane of it is stopped by the iteration limit: the entry it stores to,
/// and the entry's dwords (the hash's halves, the offset, and the three
/// exclusive-ored with a mark, by which [`loop_report_read`] tells an entry
/// two programs wrote at once from a whole one).
pub fn loop_report_entry(hash: u64, offset: u32) -> (u32, [u32; 4]) {
    let (hi, lo) = ((hash >> 32) as u32, hash as u32);
    let entry = (lo ^ offset.wrapping_mul(0x9e37_79b1)) & (LOOP_REPORT_ENTRIES - 1);
    (entry, [hi, lo, offset, hi ^ lo ^ offset ^ LOOP_REPORT_MARK])
}

const LOOP_REPORT_MARK: u32 = 0x4c4f_4f50;

/// The program and loop offset of a loop report entry, if it is whole
/// ([`loop_report_entry`]).
pub fn loop_report_read(d: [u32; 4]) -> Option<(u64, u32)> {
    (d[3] == d[0] ^ d[1] ^ d[2] ^ LOOP_REPORT_MARK).then(|| (u64::from(d[0]) << 32 | u64::from(d[1]), d[2]))
}

/// Buckets of the mesh count report's buffer ([`mesh_report_slot`]): a
/// group adds to bucket `group id & 63`, which keeps the atomics apart.
pub const MESH_REPORT_BUCKETS: u32 = 64;
/// Dwords of one bucket of the mesh count report: the cells of
/// [`mesh_report_cell`], the rest unused.
pub const MESH_REPORT_DWORDS: u32 = 16;

/// The cells of a bucket of the mesh count report (`LARP_MESH_EXACT=report`
/// or `verify`, [`super::mesh_exact`]): dword offsets in the bucket, each a
/// running sum (u32, wrapping) the host reads and differences.
pub mod mesh_report_cell {
    /// Groups of programs with a count plan, thread 0 of each.
    pub const GROUPS: u32 = 0;
    /// The program's own vertex count (clamped to the declared maximum).
    pub const VERTICES: u32 = 1;
    /// The declared maximum vertex count (what the host is told today).
    pub const VERTICES_DECLARED: u32 = 2;
    /// The program's own primitive count (clamped).
    pub const PRIMITIVES: u32 = 3;
    /// The declared maximum primitive count.
    pub const PRIMITIVES_DECLARED: u32 = 4;
    /// Verify: a count above the declared maximum before the clamp.
    pub const OVER_MAX: u32 = 5;
    /// Verify: a host wave whose lanes hold different counts.
    pub const UNEQUAL: u32 = 6;
    /// Verify: a lane at or past the primitive count exported a primitive that is not culled.
    pub const CUT_PRIMITIVES: u32 = 7;
    /// Verify: a lane at or past the vertex count exported a position.
    pub const CUT_VERTICES: u32 = 8;
    /// Verify: a primitive that is not culled names a vertex at or past the vertex count.
    pub const CUT_INDICES: u32 = 9;
    /// Groups of mesh programs without a count plan (the fallback class).
    pub const FALLBACK_GROUPS: u32 = 10;
    /// Cells in use.
    pub const USED: u32 = 11;
}

/// Maximum virtual bindless view slots supported by the `V3-5.1` IndirectionTable
/// (`1,245,184` slots; index `VIRTUAL_VIEWS_MAX` holds the permanent `title_null` sentinel).
pub const VIRTUAL_VIEWS_MAX: u32 = 1_245_184;

static INDIRECTION_TABLE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// Enables or disables virtual-to-physical `IndirectionTable` indirection in
/// translated shaders (`V3-5.1` Option B, `dynamic_base + 3`, 0 root-sig dwords).
pub fn set_indirection_table(on: bool) {
    INDIRECTION_TABLE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether translated shaders indirect `RootType::ResourceHeap` virtual indices
/// through [`indirection_view_slot`]. Defaults ON since Wave C (`V4-C3`) unless
/// `LARP_INDIRECTION_TABLE=0` or disabled by the host via [`set_indirection_table`].
pub fn indirection_table_enabled() -> bool {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *ENV.get_or_init(|| {
        match std::env::var("LARP_INDIRECTION_TABLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("1" | "on" | "true") => Some(true),
            Some("0" | "off" | "false") => Some(false),
            _ => None,
        }
    });
    ov.unwrap_or_else(|| INDIRECTION_TABLE.load(std::sync::atomic::Ordering::Relaxed))
}

/// View-heap slot of the permanent `IndirectionTable` raw SRV (`dynamic_base + 3`,
/// `V3-5.1` Option B — zero root-signature dwords).
pub fn indirection_view_slot() -> u32 {
    heap_view_slot() + 3
}

/// The view-heap slot of the mesh count report's buffer: four past
/// [`heap_view_slot`] (after `+0 heap_view`, `+1 loop_report`, `+2 slot_table_ring`,
/// `+3 indirection_view`, fixing the `+2` collision in `V3-5.1`).
pub fn mesh_report_slot() -> u32 {
    heap_view_slot() + 4
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV, and for the root SRVs of programs with
/// a spilled user-data table.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host sets: the number of
/// the first thread group in x. The console dispatches any number of groups
/// in one dimension; the host at most 65,535, so a larger dispatch runs in
/// parts, each with the groups before it here. Asked for by compute programs
/// that are told the x number alone (the one-dimensional ones).
pub const USER_GROUP_BASE: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets: the pixels of
/// a 2 x 2 quad the draw enables (the title's quad sample mask), bit
/// `(x & 1) | (y & 1) << 1` for the pixel at window position (x, y). Asked
/// for by the quad mask variant of a pixel program
/// (`super::translate_quad_masked`) and by the pixel stage a pipeline
/// without one gets in its variant (`super::quad_mask_ps`).
/// (`sites::USER_RTAS` takes 0x105 to 0x108.)
pub const USER_QUAD_MASK: u32 = 0x109;
/// `RootType::Other` code of a user-data dword the host sets to 0. On NVIDIA,
/// every other user-data read of a graphics stage adds it to its row
/// (`lower.rs` `user_at`, `user_zero_wanted`), so the
/// row is one the driver cannot know when it compiles the program: NVIDIA
/// drivers (seen on generations 20 to 50, drivers 566 to 621) return stale
/// values for some reads of root constants at a row the code names, in pixel
/// programs of mesh-shader pipelines (objects drawn black or flashing). The
/// same rows read at an unknown row are always right. Ported from LarpCity #2811.
pub const USER_ZERO: u32 = 0x10a;
/// `RootType::Other` code of the user-data dwords the host sets for the programs of the reflections
/// (`LARP_REFLECTION_QUALITY`, `super::lower::reflections`).
pub const USER_REFLECTIONS: u32 = 0x10b;
/// `RootType::Other` code of the host word controlling packed compute groups
/// (`LARP_PACK_COMPUTE_GROUPS`, `bitcode::pack::PackedShape`).
pub const USER_PACKED_GROUPS: u32 = 0x10d;
/// The dwords of [`USER_REFLECTIONS`]: the frame's number.
pub const REFLECTION_FRAME: u32 = 0;
/// Sampling rates of the three layers (0: opaque, 4: glass, 8: water; 0 keeps title's budget).
pub const REFLECTION_RATES: u32 = 1;
/// Size of the opaque resolve's images (`width | (height << 16)`); 0 falls back to title's store.
pub const REFLECTION_OPAQUE_SIZE: u32 = 2;
/// Size of the glass and water resolve's images (`width | (height << 16)`).
pub const REFLECTION_LAYER_SIZE: u32 = 3;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    /// ForceEarlyDepthStencil (no `SFI0` bit).
    pub const EARLY_DEPTH: u64 = 1 << 3;
    /// Enable11_1ShaderExtensions (`m_bEnable11_1ShaderExtensions`, bit 7):
    /// required by `dx.op.tertiary.i32(50, ...)` (`Msad`), `SFI0` bit `0x40`.
    pub const SHADER_EXTENSIONS_11_1: u64 = 1 << 7;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// UAVs in non-pixel, non-compute stages (`VS`/`GS`/`MS` root UAVs), `SFI0` bit `0x4`
    /// (`65-sixmoon cb3acd4` / `VIctory-7900XTX 9a6c829`, `W12D-5d`).
    pub const UAVS_EVERY_STAGE: u64 = 1 << 16;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    /// SM 6.2+ native 16-bit shader types (`UseNativeLowPrecision | EnableMinPrecision`).
    pub const NATIVE_16BIT: u64 = (1 << 23) | (1 << 5);
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    /// Inline ray queries (`crate::emit::sites`).
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    /// Rasterizer-ordered views (`Shader::ordered_views`).
    pub const ROVS: u64 = 1 << 18;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The end of the title's slots in the host's view heap, itself a null
/// slot (0: none). The host's own regions lie past it,
/// so an index a program computes into the heap (root type `ResourceHeap`)
/// is clamped to it; indices read from a table's list are not.
static TITLE_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`TITLE_LIMIT`].
pub fn set_view_title_limit(null_slot: u32) {
    TITLE_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`TITLE_LIMIT`].
pub fn view_title_limit() -> u32 {
    TITLE_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Bitmask of canonical static samplers (`0..27`) bound in [`GLOBAL_SAMPLER_SPACE`].
    pub global_samplers: u32,
    /// Bit n: canonical global sampler n is used for comparison sampling.
    pub global_cmp_samplers: u32,
    /// Immediate sampler handles cached in `self.entry`, by `(slot, is_cmp)` (`09-darner d776246a`).
    sampler_handles: Vec<(u32, bool, V)>,
    /// Canonical global static sampler handles cached in `self.entry`, by `(idx, is_cmp)` (`09-darner d776246a`).
    global_sampler_handles: Vec<(u32, bool, V)>,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Optional layer constants CBV (`b13, space50`) for [`super::hdr_join`].
    layer_cbv: Option<V>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    /// Extra raw SRVs/UAVs in dedicated non-`ROOT_CBV_SPACE` spaces (e.g. `space2` for
    /// `legacy::mesh_expand` scratch buffers; empty on 100% of native shaders).
    extra_srvs: Vec<(u32, u8, V)>,
    extra_uavs: Vec<(u32, u8, V)>,
    /// Lazy `(counter_handle, store_handle)` pair for NVIDIA NVAPI extension
    /// `RWStructuredBuffer<NvMagic>` at `u127, space99` (`S-19`).
    nvapi_handles: Option<(V, V)>,
    pub flags: u64,
    /// Every UAV heap handle is rasterizer ordered (`by_hash::ORDERED_VIEWS`).
    pub ordered_views: bool,
    /// Dynamic descriptor-heap handles in this shader are forced non-uniform
    /// (`LARP_HEAP_NONUNIFORM` / `RDNA2_HEAP_NONUNIFORM`, `04-jaxe 7509446`, `W12D-1`).
    force_nonuniform: bool,
    /// The pixel stage of a quad-mask variant (`lower.rs` `QUAD_MASK`): it
    /// kills by the mask and never gets early depth (`12-funk-larp 0ea0850e`).
    pub quad_mask: bool,
    /// The console declares the pixel program may kill or export depth,
    /// stencil or a mask (`DB_SHADER_CONTROL` bits 0..=2, 6, 8): never gets
    /// recovered early depth (`12-funk-larp 0ea0850e`).
    pub console_late_only: bool,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// True if a compute shader reads `USER_GROUP_BASE` (`widen_32_groups` skips it).
    pub group_base: bool,
    /// Flatten 2D/3D compute thread groups to `[group, 1, 1]` even when `t[0] % wave == 0`
    /// so every 32-lane host warp holds consecutive `flattenedThreadIdInGroup` indices
    /// without a `wave_base()` LDS counter/barrier (`LARP_WAVE32_NATIVE=1`).
    pub force_flat_group: bool,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
    /// Minimum DXIL shader model minor version required by emitted ops (`6`..=`10`, `V3-5.3`).
    pub min_sm_minor: u32,
    /// True when building a single-pass `MeshCorner` `vs_6_6` lowered from `HwStage::Ms`:
    /// retains [`super::bitcode::opt::JUMPS`] without altering native non-compute shaders.
    pub(crate) corner_mesh: bool,
    /// Post-DCE wave/quad op usage recorded in [`Self::prepare_with`] (captured before
    /// `skip_gates` may inject host-only `dx.op.waveAnyTrue` on `corner_mesh` shaders).
    pub(crate) post_dce_wave_ops: bool,
    /// Pre-clear `strict_outputs` IDs preserved across `outputs.clear()` for
    /// compute-stage expanded-mesh lowering (`lower::Lower::run_expanded_mesh`, `BNT-053`).
    strict_outputs_saved: Option<Vec<u32>>,
    /// Constant-index uniform heap handles hoisted into `entry` and reused across blocks.
    const_handles: std::collections::HashMap<(V, bool, (u32, u32)), V>,
}

impl Shader {
    /// Whether a compute shader's thread group is declared as one row (see
    /// [`Shader::host_threads`]).
    pub fn flat_group(&self) -> bool {
        match (self.threads, self.wave_size, self.mesh) {
            (Some(t), Some(wave), None) => {
                let prod = t.iter().product::<u32>();
                wave != 0
                    && prod % wave == 0
                    && (t[0] % wave != 0 || (self.force_flat_group && (t[1] > 1 || t[2] > 1)))
            }
            _ => false,
        }
    }

    /// The thread group the DXIL declares: the console's, except that a
    /// compute shader requiring a wave size its group's width is not a
    /// multiple of (8x4 threads in waves of 32) declares the same threads
    /// in one row, and takes each thread's place in the console's group
    /// from its flat index.
    ///
    /// Such a shader takes a host wave to hold a wave-aligned run of the
    /// group's flat thread indices (`Lower::thread_id`). D3D12 drivers form
    /// waves that way. Vulkan promises full subgroups only to a compute
    /// shader whose group width is a multiple of the subgroup size, and
    /// vkd3d-proton asks for them only then (`state.c`: `cs_workgroup_size[0]
    /// % subgroup_size_alignment`); otherwise the lanes of a wave are the
    /// driver's choice, two threads can take the same place in the group,
    /// and the title's ray-tracing programs, which keep a stack per thread
    /// in shared memory, never finish (seen
    /// under Proton on an NVIDIA GPU: the submission stood on
    /// the card until the title's watchdog ended the run).
    pub fn host_threads(&self) -> Option<[u32; 3]> {
        let t = self.threads?;
        Some(if self.flat_group() { [t.iter().product(), 1, 1] } else { t })
    }

    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        super::bitcode::opt::reset_wave4_notes();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            global_samplers: 0,
            global_cmp_samplers: 0,
            sampler_handles: Vec::new(),
            global_sampler_handles: Vec::new(),
            root_cbvs: Vec::new(),
            layer_cbv: None,
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            extra_srvs: Vec::new(),
            extra_uavs: Vec::new(),
            nvapi_handles: None,
            flags: 0,
            ordered_views: false,
            force_nonuniform: super::lower::heap_nonuniform_here(),
            quad_mask: false,
            console_late_only: false,
            threads: None,
            wave_size: None,
            group_base: false,
            force_flat_group: false,
            lds_dwords: 0,
            lds: None,
            main,
            entry,
            min_sm_minor: 6,
            corner_mesh: false,
            post_dce_wave_ops: false,
            strict_outputs_saved: None,
            const_handles: std::collections::HashMap::new(),
        }
    }

    /// Returns the hoisted entry-block raw-SRV handle for the `V3-5.1` Option B
    /// `IndirectionTable` (`ResourceDescriptorHeap[indirection_view_slot()]`, 0 root-sig dwords).
    pub fn indirection_table_handle(&mut self) -> V {
        let idx = self.m.i32(indirection_view_slot());
        self.heap_handle(self.entry, idx, false, false, (11, 0))
    }

    /// DXIL 1.10 (SM 6.10) opcode for `dx.op.rayQuery_CommittedTriangleObjectPosition.f32`
    /// (`DirectXShaderCompiler` `DxilConstants.h` / `utils/hct/hctdb.py`: overload `f`,
    /// `ro`, returns `$vec9` = `<9 x float>` `[p0.xyz, p1.xyz, p2.xyz]`).
    pub(super) const DXOP_RAY_QUERY_COMMITTED_TRIANGLE_OBJECT_POSITION: u32 = 320;

    /// Effective DXIL shader model minor version (`6`..=`10`, `V3-5.3`).
    /// Auto defaults stay clamped `<= 9` (matching bundled `dxil.dll 1.9`) unless
    /// an SM 6.10 op (`min_sm_minor >= 10`) is emitted or `LARP_TARGET_SM=6.10` is
    /// explicitly requested.
    pub fn effective_sm_minor(&self) -> u32 {
        let target = super::lower::target_shader_model() & 0xF;
        target.max(self.min_sm_minor).clamp(6, 10)
    }

    fn sm610_posfetch_allowed_for(target_sm: u32, host_sm610: bool) -> bool {
        host_sm610 || (target_sm & 0xF) >= 10
    }

    /// Pure-Rust SM 6.10 emitter for `dx.op.rayQuery_CommittedTriangleObjectPosition.f32`
    /// (opcode [`Self::DXOP_RAY_QUERY_COMMITTED_TRIANGLE_OBJECT_POSITION`] = `320`,
    /// `NS3-4.2`).
    ///
    /// Returns `None` without bumping `min_sm_minor` or `flags` (preserving SM 6.6–6.9
    /// output bit-for-bit) unless the host supports SM 6.10 or `LARP_TARGET_SM=6.10`.
    /// When enabled, declares and calls `<9 x float> @dx.op.rayQuery_CommittedTriangleObjectPosition.f32(i32 320, i32 %rq)`
    /// (`Attr::ReadOnly`), sets `min_sm_minor >= 10` (`dx.version` / `dx.valver` = `1.10`,
    /// `dx.shaderModel` = `6.10`) and `flags::RAYTRACING_TIER_1_1` (`SFI0 = 0x10_0000`),
    /// and extracts `[p0.xyz, p1.xyz, p2.xyz]` via LLVM 3.7 `extractelement` (code `6`).
    pub(super) fn ray_query_committed_triangle_positions(
        &mut self,
        block: usize,
        rq: V,
    ) -> Option<[V; 9]> {
        if !Self::sm610_posfetch_allowed_for(
            super::lower::target_shader_model(),
            super::lower::host_supports_sm610(),
        ) {
            return None;
        }
        Some(self.emit_ray_query_committed_triangle_positions(block, rq))
    }

    pub(super) fn emit_ray_query_committed_triangle_positions(
        &mut self,
        block: usize,
        rq: V,
    ) -> [V; 9] {
        self.min_sm_minor = self.min_sm_minor.max(10);
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let vec9 = self.m.vector(9, self.t.f32);
        let packed = self.op(
            block,
            "rayQuery_CommittedTriangleObjectPosition.f32",
            Attr::ReadOnly,
            vec9,
            Self::DXOP_RAY_QUERY_COMMITTED_TRIANGLE_OBJECT_POSITION,
            &[rq],
        );
        std::array::from_fn(|k| {
            let idx = self.m.i32(k as u32);
            self.m.extract_element(block, packed, idx)
        })
    }

    /// A compute shader written for waves of 64 lanes, rewritten for host waves of 32 whose
    /// threads each carry console lanes `n` and `n + 32` ([`super::bitcode`]'s lane pairs): it
    /// then requires waves of 32 and declares half the console's threads, in one row (a
    /// width that is a multiple of the wave size, so the host fills its waves). A group of
    /// several console waves gets one dword of group memory, from which its host waves take
    /// their console wave's number behind a group barrier of `mode` in the entry block.
    pub fn pair_lanes(&mut self, mode: u32) -> Result<(), &'static str> {
        let threads = self.threads.map(|t| t.iter().product::<u32>());
        let group = match (threads, self.wave_size, self.mesh) {
            (Some(g), Some(64), None) if g % 64 == 0 => g,
            _ => return Err("lane pairs: not a compute program of whole 64-lane waves"),
        };
        let counter = if group > 64 {
            if self.lds_dwords >= 8192 {
                return Err("lane pairs: group shared memory full");
            }
            let (lds, slot) = if self.lds.is_some() {
                let arr = self.m.array(1, self.t.i32);
                self.lds_dwords += 1;
                (self.m.global("pairs", arr, 3), 0)
            } else {
                let slot = self.lds_dwords;
                self.lds_dwords += 1;
                (self.lds(), slot)
            };
            Some((lds, slot, mode))
        } else {
            None
        };
        self.m.pair_lanes(counter)?;
        self.m.lane_pairs = true;
        self.threads = Some([group / 2, 1, 1]);
        self.wave_size = Some(32);
        self.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Updates `@lds` and every GEP referencing it if `lds_dwords` grew after `@lds` was first
    /// materialized (e.g., per-site dedicated exchange slots from `alloc_exchange_slot`).
    pub fn sync_lds_size(&mut self) {
        if let Some(g) = self.lds {
            self.m.resize_global_array(g, self.lds_dwords);
        }
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        // A buffer offset or element index stays below 2 GiB of bytes.
        // Offsets the title computes from data wrap to near 2^32 (a record
        // before the first, `(x - 1) * stride`); the console reads zeros
        // there and so does a host that bounds the access, but NVIDIA's
        // card under vkd3d-proton adds such an offset to the buffer's
        // address without bounding it: an MMU fault on memory that is no
        // buffer's, a submission that never ends, and the title's watchdog
        // (its breadcrumbs named a different program every run; the base
        // project's pull requests 526 and 542 measured the same on an RTX
        // 5090). Clamped, the access is still past every host buffer, which
        // is bounded as before.
        // An f16's bits widened to f32 (`legacyF16ToF32`) as a native `half`
        // extended (`fpext`), where the host runs native 16-bit operations
        // (`G5`, JAXE `OPT_F16_WIDEN`): bit-exact for every half, and lets the
        // host driver fuse packed 16-bit arithmetic chains.
        if opcode == 131
            && args.len() == 1
            && self.m.type_of(args[0]) == self.t.i32
            && super::f16_widen_opt()
            && super::f16_native_opt()
        {
            let (half, i16t) = (self.m.half(), self.m.int(16));
            let bits = self.m.cast(block, super::bitcode::Cast::Trunc, args[0], i16t);
            let h = self.m.cast(block, super::bitcode::Cast::Bitcast, bits, half);
            self.flags |= flags::NATIVE_16BIT;
            return self.m.cast(block, super::bitcode::Cast::FpExt, h, ret);
        }
        let mut bounded_stack = [V::Const(0); 16];
        let bounded_heap: Vec<V>;
        let args = match opcode {
            // rawBufferLoad, rawBufferStore: bytes. bufferLoad, bufferStore:
            // elements of at most 16 bytes. atomicCompareExchange, atomicBinOp:
            // the first coordinate. Only required under Wine/vkd3d-proton (or when
            // `LARP_BUFFER_BOUND_CLAMP=1`); native Windows D3D12 hardware bounds-checks
            // all buffer descriptors natively. Constants already `<= most` skip clamping too.
            139 | 140 | 68 | 69 | 79 | 78 if super::buffer_bound_clamp() => {
                let at = if opcode == 78 { 2 } else { 1 };
                let most = if matches!(opcode, 68 | 69) { 0x07ff_ffff } else { 0x7fff_ffc0 };
                let i32t = self.t.i32;
                let already_bounded = args
                    .get(at)
                    .and_then(|&v| self.m.int_k(v))
                    .is_some_and(|(_, k)| k <= u64::from(most));
                if !already_bounded && args.len() > at && self.m.type_of(args[at]) == i32t {
                    let last = self.m.i32(most);
                    let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[args[at], last]);
                    if args.len() <= bounded_stack.len() {
                        bounded_stack[..args.len()].copy_from_slice(args);
                        bounded_stack[at] = v;
                        &bounded_stack[..args.len()]
                    } else {
                        let mut all = args.to_vec();
                        all[at] = v;
                        bounded_heap = all;
                        &bounded_heap[..]
                    }
                } else {
                    args
                }
            }
            _ => args,
        };
        self.dx_op(block, name, attr, ret, opcode, args)
    }

    /// Calls `dx.op.<name>` directly without clamping buffer byte offsets
    /// (required by NVIDIA NVAPI `op98` where the unmodified `bufferUpdateCounter`
    /// token is passed as the raw store index, `S-19`).
    pub fn dx_op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let f = if let Some(f) = self.m.existing_dx_op(name, ret, self.t.i32, args) {
            f
        } else {
            let mut params = Vec::with_capacity(1 + args.len());
            params.push(self.t.i32);
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            self.m
                .function(&format!("dx.op.{name}"), fty, Some(attr), false)
        };
        let mut all = Vec::with_capacity(1 + args.len());
        all.push(self.m.i32(opcode));
        all.extend_from_slice(args);
        self.m.call(block, f, all)
    }

    /// The user-data CBV register in [`USER_DATA_SPACE`] (`b1` for Pixel Shaders
    /// under unified `GlobalGfx`, `b0` for all other stages).
    #[inline]
    pub fn user_data_reg(&self) -> u32 {
        if self.pixel && super::global_gfx_rs_enabled() {
            PS_USER_DATA_REG
        } else {
            0
        }
    }

    /// The table-list root SRV register in [`ROOT_CBV_SPACE`] (`t247` for Pixel
    /// Shaders under unified `GlobalGfx`, `t252` for all other stages).
    #[inline]
    pub fn tables_slot(&self) -> u8 {
        if self.pixel && super::global_gfx_rs_enabled() {
            SLOT_TABLES_PS
        } else {
            SLOT_TABLES
        }
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let reg = self.user_data_reg();
        let r = self.m.i32(reg);
        let bind = [
            r,
            r,
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let f = self.m.bool(false);
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the layer's constants, `b13 space50` (the HDR tone mapping's settings,
    /// larp-gpu `tonemap`: a root CBV the host adds to the pipelines of a program translated
    /// with [`super::hdr_join`]), made in the entry block.
    pub fn layer_constants_handle(&mut self) -> V {
        if let Some(h) = self.layer_cbv {
            return h;
        }
        let r = self.m.i32(LAYER_CONSTANTS_REGISTER);
        let bind = [r, r, self.m.i32(LAYER_CONSTANTS_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, LAYER_CONSTANTS_BYTES);
        self.layer_cbv = Some(h);
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the host ray-tracing structure `t<slot>` in [`ROOT_CBV_SPACE`]
    /// (`crate::emit::sites::SLOT_RTAS`), made in the entry block.
    pub fn rtas_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // (shape 16: a ray-tracing structure)
        let h = self.annotate(block, h, 16, 0);
        self.flags |= flags::RAW_BUFFERS | flags::RAYTRACING_TIER_1_1;
        self.root_srvs.push((slot, h));
        h
    }

    /// The acceleration structure in a directly indexed descriptor heap slot.
    pub fn rtas_heap_handle(&mut self, block: usize, index: V) -> V {
        let h = self.heap_handle(block, index, false, false, (16, 0));
        self.flags |= flags::RAW_BUFFERS | flags::RAYTRACING_TIER_1_1;
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        let store_flags = if slot == SLOT_FAULTS {
            super::StoreProvenance::STORES_FAULT_RING
        } else {
            super::StoreProvenance::STORES_ROOT_UAV
        };
        self.m.note_store_handle(
            h,
            super::StoreProvenance {
                store_flags,
                ..super::StoreProvenance::no_stores()
            },
        );
        h
    }

    /// Raw SRV handle `t<slot>` in an explicit register `space` (used by `legacy::mesh_expand`
    /// for `t0, space2`). Empty on native shaders.
    pub(crate) fn raw_srv_handle_in_space(&mut self, space: u32, slot: u8) -> V {
        if let Some(&(_, _, h)) = self.extra_srvs.iter().find(|r| r.0 == space && r.1 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(space), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(block, "createHandleFromBinding", Attr::ReadNone, self.t.handle, 217, &[bind, r, f]);
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.extra_srvs.push((space, slot, h));
        h
    }

    /// Raw UAV handle `u<slot>` in an explicit register `space` (used by `legacy::mesh_expand`
    /// for `u0`/`u1, space2`). Empty on native shaders.
    pub(crate) fn raw_uav_handle_in_space(&mut self, space: u32, slot: u8) -> V {
        if let Some(&(_, _, h)) = self.extra_uavs.iter().find(|r| r.0 == space && r.1 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(space), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(block, "createHandleFromBinding", Attr::ReadNone, self.t.handle, 217, &[bind, r, f]);
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.extra_uavs.push((space, slot, h));
        h
    }

    /// Lazy `(counter_handle, store_handle)` pair for NVIDIA NVAPI extension
    /// `RWStructuredBuffer<NvMagic>` at `u127, space99` (`S-19`).
    #[allow(dead_code)] // Wired by `S-19` `Cache: SCOPED` runtime activation in `rayquery.rs`.
    pub(super) fn nvapi_handles(&mut self) -> (V, V) {
        if let Some(handles) = self.nvapi_handles {
            return handles;
        }
        let reg = self.m.i32(super::sites::NVAPI_REGISTER);
        let bind = [reg, reg, self.m.i32(super::sites::NVAPI_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let uniform = self.m.bool(false);
        let h = self.op(
            self.entry,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, reg, uniform],
        );
        // RWStructuredBuffer, log2(alignment)=2, stride 256. Only the
        // IncrementCounter annotation carries the HasCounter property.
        let counter = self.annotate(self.entry, h, 0x920c, 256);
        let stores = self.annotate(self.entry, h, 0x120c, 256);
        self.nvapi_handles = Some((counter, stores));
        (counter, stores)
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set), cached once in `self.entry` (`09-darner d776246a`).
    pub fn sampler_handle(&mut self, _block: usize, n: u32) -> V {
        let is_cmp = n < u64::BITS && self.cmp_samplers >> n & 1 != 0;
        if let Some(&(_, _, h)) = self
            .sampler_handles
            .iter()
            .find(|&&(slot, cmp, _)| slot == n && cmp == is_cmp)
        {
            return h;
        }
        let block = self.entry;
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if is_cmp { 0x8000 } else { 0 };
        let annotated = self.annotate(block, h, 14 | cmp, 0);
        self.sampler_handles.push((n, is_cmp, annotated));
        annotated
    }

    /// The handle of canonical global static sampler `idx` (`0..27`) in
    /// [`GLOBAL_SAMPLER_SPACE`], cached once in `self.entry` (`09-darner d776246a`).
    pub fn global_sampler_handle(&mut self, _block: usize, idx: u32, cmp: bool) -> V {
        debug_assert!(idx < 32);
        self.global_samplers |= 1u32 << idx;
        if cmp {
            self.global_cmp_samplers |= 1u32 << idx;
        }
        if let Some(&(_, _, h)) = self
            .global_sampler_handles
            .iter()
            .find(|&&(slot, c, _)| slot == idx && c == cmp)
        {
            return h;
        }
        let block = self.entry;
        let bind = [
            self.m.i32(idx),
            self.m.i32(idx),
            self.m.i32(GLOBAL_SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(idx), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let annotated = self.annotate(block, h, 14 | if cmp { 0x8000 } else { 0 }, 0);
        self.global_sampler_handles.push((idx, cmp, annotated));
        annotated
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.heap_handle_with_amd(
            block,
            index,
            sampler,
            nonuniform,
            props,
            super::heap_first_lane(),
            super::lower::heap_nonuniform_here(),
        )
    }

    /// [`Self::heap_handle`], with `first_lane` (`LARP_HEAP_FIRST_LANE`, default ON
    /// on native Windows AMD) and `force_nonuniform` (`LARP_HEAP_NONUNIFORM`, default
    /// RDNA 2 list `[0x3e28ebd6128bd351]` on native Windows AMD RDNA 2).
    fn heap_handle_with_amd(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
        first_lane: bool,
        force_nonuniform: bool,
    ) -> V {
        let nonuniform = nonuniform || (!matches!(index, V::Const(_)) && force_nonuniform);
        if force_nonuniform {
            self.force_nonuniform = true;
        }
        let index = if first_lane
            && self.pixel
            && !nonuniform
            && !matches!(index, V::Const(_))
            && !super::lower::in_lane_pairs()
        {
            self.flags |= flags::WAVE_OPS;
            let i32t = self.t.i32;
            self.op(block, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[index])
        } else {
            index
        };
        let hoist = matches!(index, V::Const(_)) && !nonuniform;
        if hoist
            && let Some(&cached) = self.const_handles.get(&(index, sampler, props))
        {
            return cached;
        }
        let emit_block = if hoist { self.entry } else { block };
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        let limit = VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed);
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(emit_block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(emit_block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        #[cfg(test)]
        HEAP_HANDLES.with(|h| h.borrow_mut().push((sampler, nonuniform)));
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            emit_block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        // a UAV (bit 12) of a program of ordered views: rasterizer ordered (bit 13)
        let props0 = if self.ordered_views && props.0 & 0x1000 != 0 {
            self.flags |= flags::ROVS;
            props.0 | 0x2000
        } else {
            props.0
        };
        let annotated = self.annotate(emit_block, h, props0, props.1);
        if hoist {
            self.const_handles.insert((index, sampler, props), annotated);
        }
        annotated
    }

    /// Stores, in `block`, the loop report's entry of the loop at console
    /// offset `offset` of program `hash` ([`loop_report_entry`]) through the
    /// view at [`loop_report_slot`]. Every lane that gets here stores the
    /// same dwords.
    pub fn report_loop(&mut self, block: usize, hash: u64, offset: u32) {
        let (entry, d) = loop_report_entry(hash, offset);
        let slot = self.m.i32(loop_report_slot());
        let (s, n) = (self.m.bool(false), self.m.bool(false));
        let h = self.op(block, "createHandleFromHeap", Attr::ReadNone, self.t.handle, 218, &[slot, s, n]);
        // (a raw buffer, writable)
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RESOURCE_HEAP | flags::RAW_BUFFERS;
        let at = self.m.i32(entry * 16);
        let undef = self.m.undef(self.t.i32);
        let [d0, d1, d2, d3] = d.map(|x| self.m.i32(x));
        let (all, align) = (self.m.i8(15), self.m.i32(4));
        let void = self.t.void;
        self.op(block, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, at, undef, d0, d1, d2, d3, all, align]);
    }

    /// The mesh count report's buffer ([`mesh_report_slot`]) as a writable
    /// raw buffer, made in `block`.
    pub fn mesh_report_handle(&mut self, block: usize) -> V {
        let slot = self.m.i32(mesh_report_slot());
        let (s, n) = (self.m.bool(false), self.m.bool(false));
        let h = self.op(block, "createHandleFromHeap", Attr::ReadNone, self.t.handle, 218, &[slot, s, n]);
        // (a raw buffer, writable)
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RESOURCE_HEAP | flags::RAW_BUFFERS;
        h
    }

    /// Kills the pixel in `block` when its bit of `mask` (a [`USER_QUAD_MASK`]
    /// dword) is clear: bit `(x & 1) | (y & 1) << 1` of its window position,
    /// read from input element `position` (`SV_Position`, the pixel's
    /// centre). A killed pixel goes on as a helper of its quad: it writes no
    /// target, no depth or stencil and stores nothing.
    pub fn kill_by_quad_mask(&mut self, block: usize, position: usize, mask: V) {
        use super::bitcode::{Bin, Cast, pred};
        self.inputs[position].usage |= 0b11;
        let one = self.m.i32(1);
        let parity = |s: &mut Self, col: u8| {
            let args = [s.m.i32(position as u32), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
            let f = s.op(block, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            let i = s.m.cast(block, Cast::FpToUi, f, s.t.i32);
            s.m.bin(block, Bin::And, i, one)
        };
        let x = parity(self, 0);
        let y = parity(self, 1);
        let y = self.m.bin(block, Bin::Shl, y, one);
        let bit = self.m.bin(block, Bin::Or, x, y);
        let shifted = self.m.bin(block, Bin::LShr, mask, bit);
        let keep = self.m.bin(block, Bin::And, shifted, one);
        let zero = self.m.i32(0);
        let kill = self.m.cmp(block, pred::EQ, keep, zero);
        self.op(block, "discard", Attr::NoUnwind, self.t.void, 82, &[kill]);
    }

    /// `W14-MESH-WORKGROUP-FOLD` + `W14-MESH-WORKGROUP-FOLD-V2` (`57-larp-more-better` W9D+-2):
    /// on Wave32 hosts, folds a 64/96/128-lane mesh shader whose lanes never interact
    /// into a single 32-lane warp looping `threads / 32` times, then hoists every-iteration
    /// lane-free reads into block 0 while preserving occupancy.
    pub(crate) fn try_fold_mesh_wave32(&mut self, passes: u32) -> bool {
        use super::by_hash::tune_table::MeshFoldMode;
        let tune_mf = super::by_hash::tune_table::current_tune().and_then(|tv| tv.mesh_fold);
        let enable_fold = match tune_mf {
            Some(MeshFoldMode::Off) => false,
            Some(MeshFoldMode::V1 | MeshFoldMode::V1DynTrip | MeshFoldMode::V2UniformHoist) => true,
            None => super::w14_mesh_workgroup_fold_enabled(),
        };
        if passes & super::bitcode::opt::FOLD == 0
            || !enable_fold
            || !super::host_uses_wave32()
        {
            return false;
        }
        let Some(mesh) = self.mesh else {
            return false;
        };
        if mesh.topology != 2 || self.lds_dwords != 0 || self.lds.is_some() {
            return false;
        }
        if self.wave_size.is_some_and(|w| w != 32) {
            return false;
        }
        let Some([threads, 1, 1]) = self.threads else {
            return false;
        };
        if threads <= 32 || threads % 32 != 0 || threads > 128 {
            return false;
        }
        let fold_passes = threads / 32;
        if let Some((preheader, header, latch)) = self.m.fold_mesh_wave32_ex(fold_passes, self.t.i32) {
            let do_v2 = match tune_mf {
                Some(MeshFoldMode::V2UniformHoist) => true,
                Some(MeshFoldMode::Off | MeshFoldMode::V1 | MeshFoldMode::V1DynTrip) => false,
                None => super::w14_mesh_workgroup_fold_v2_enabled(),
            };
            if do_v2 {
                self.m.hoist_folded_mesh_reads_at(preheader, header, latch);
            }
            if super::mesh_fold_dyn() {
                let post = passes
                    & (super::bitcode::opt::FOLD
                        | super::bitcode::opt::DEAD
                        | super::bitcode::opt::LOADS);
                if post != 0 {
                    self.m.optimise_cleanup(post);
                }
            }
            self.threads = Some([32, 1, 1]);
            true
        } else {
            false
        }
    }

    /// The finished container.
    pub fn finish(self) -> Vec<u8> {
        self.finish_inner(None)
    }

    /// Finished container recording static and post-optimization UAV store provenance
    /// (`57-larp-more-better`, W9D+-5).
    #[allow(dead_code)]
    pub fn finish_with_stores(self, stores: &mut super::StoreProvenance) -> Vec<u8> {
        self.finish_inner(Some(stores))
    }

    fn finish_inner(mut self, stores: Option<&mut super::StoreProvenance>) -> Vec<u8> {
        let stores = stores.map(|stores| {
            *stores = self.m.store_provenance();
            stores
        });
        let (ud_size, opt_summary) = self.prepare();
        if let Some(stores) = stores {
            stores.merge(&self.m.store_provenance());
            stores.written_table_uavs.sort_unstable();
            stores.written_table_uavs.dedup();
        }
        self.serialize(ud_size, opt_summary)
    }

    /// Finished container with optional `mesh_link` stage interface specialization
    /// (`37-legend fc9bb4c`, `W8D-5`).
    #[allow(dead_code)]
    pub fn finish_stage(self) -> Result<Vec<u8>, &'static str> {
        self.finish_stage_inner(None)
    }

    pub fn finish_stage_with_stores(
        self,
        stores: &mut super::StoreProvenance,
    ) -> Result<Vec<u8>, &'static str> {
        self.finish_stage_inner(Some(stores))
    }

    fn finish_stage_inner(
        mut self,
        stores: Option<&mut super::StoreProvenance>,
    ) -> Result<Vec<u8>, &'static str> {
        let stores = stores.map(|stores| {
            *stores = self.m.store_provenance();
            stores
        });
        let (ud_size, opt_summary) = self.prepare();
        if self.corner_mesh && self.post_dce_wave_ops {
            return Err("wave ops in MeshCorner shader");
        }
        if self.pixel || self.mesh.is_some() {
            super::mesh_link::apply(&mut self)?;
        }
        if let Some(stores) = stores {
            stores.merge(&self.m.store_provenance());
            stores.written_table_uavs.sort_unstable();
            stores.written_table_uavs.dedup();
        }
        Ok(self.serialize(ud_size, opt_summary))
    }

    fn should_place_shared(&self) -> bool {
        self.threads.is_some()
            && self.mesh.is_none()
            && super::lower::host_amd()
            && super::bitcode::opt::place_values()
    }

    /// Whether any wave/quad op survived optimization/DCE in [`Self::prepare_with`]
    /// (excluding host-only `dx.op.waveAnyTrue` added later by `skip_gates` on `corner_mesh`).
    #[allow(dead_code)]
    pub(crate) fn used_wave_ops(&self) -> bool {
        self.post_dce_wave_ops
    }

    fn prepare_passes(&self, is_compute: bool) -> u32 {
        let mut passes = super::shader_opt()
            & (super::bitcode::opt::MODULE | super::bitcode::opt::GUARDED_FACTS);
        // `JUMPS` (`17-revive` / `Edynu`) runs on compute shaders (and `CornerVs` lowered
        // from MS) by default unless `JUMPS_ALL` is set.
        if !is_compute
            && !self.corner_mesh
            && super::shader_opt() & super::bitcode::opt::JUMPS_ALL == 0
        {
            passes &= !super::bitcode::opt::JUMPS;
        }
        passes
    }

    pub(super) fn strict_output_ids(&self) -> Vec<u32> {
        self.outputs
            .iter()
            .enumerate()
            .filter(|(_, el)| matches!(el.kind, 3 | 4 | 5 | 17 | 18 | 19))
            .map(|(id, _)| id as u32)
            .collect()
    }

    /// Saves [`Self::strict_output_ids`] before clearing `outputs` for compute-stage
    /// expanded-mesh serialization (`BNT-053`).
    pub(super) fn preserve_strict_outputs(&mut self) {
        self.strict_outputs_saved = Some(self.strict_output_ids());
    }

    fn prepare(&mut self) -> (u32, super::bitcode::opt::OptSummary) {
        self.prepare_with(super::early_depth_recover_enabled())
    }

    fn prepare_with(&mut self, recover_early_depth: bool) -> (u32, super::bitcode::opt::OptSummary) {
        HEAP_VIEWS_TAKEN.set(false);
        if self.pixel {
            align_unread_pixel_inputs(&mut self.inputs);
        }
        let mut ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let fast_fp = super::shader_opt() & super::FAST_FP != 0;
        self.m.set_fast_fp(fast_fp);
        self.m.set_allow_arcp(fmf_arcp_enabled());
        let strict_outputs = self
            .strict_outputs_saved
            .clone()
            .unwrap_or_else(|| self.strict_output_ids());
        self.m.set_strict_outputs(strict_outputs);
        self.m.set_allow_fmad_contract(fast_fp);
        self.m.set_threads(self.threads);
        self.m
            .set_cap_heap_handle_hoist(self.pixel && super::cap_handle_hoist_on());
        let amd_heap_forms = super::heap_first_lane();
        let force_nonuniform = self.force_nonuniform || super::lower::heap_nonuniform_here();
        self.m.set_keep_first_lane(amd_heap_forms && self.pixel);
        self.m.set_keep_non_uniform(amd_heap_forms || force_nonuniform);
        let is_compute = self.threads.is_some() && self.mesh.is_none() && self.geometry.is_none();
        let mut passes = self.prepare_passes(is_compute);
        // On native Windows AMD D3D12, pixel shaders with no whole-quad ops never run
        // helper lanes (`17-revive` `99dafbf` / `Edynu/larp-amd-rdna` `171fe5e0`).
        let helpers = self.pixel && super::host_native_amd() && self.m.helpers_never_run() > 0;
        let mut opt_summary = super::bitcode::opt::OptSummary::default();
        if passes != 0 || helpers {
            if passes != 0
                && super::shader_d2()
                && super::by_hash::opt_passes_of(super::by_hash::current_hash()).is_none()
            {
                passes |= super::bitcode::opt::D2;
            }
            let ctx = super::bitcode::opt::OptContext {
                is_compute,
                is_mesh: self.mesh.is_some(),
                pixel_stage: self.pixel,
                threads: self.threads,
                wave_size: self.wave_size,
                host_wave: if super::host_uses_wave32() { 32 } else { 64 },
                title_lds_dwords: self.lds_dwords,
                total_lds_dwords: self.lds_dwords,
            };
            self.m.set_pixel(self.pixel);
            self.m.set_wave_size(self.wave_size);
            // `LARP_STRUCTURED_EXITS` (`44-lumegx-rdna1 6548792`, W9D+-4): split SESE
            // regions whose joins share tails with outside code on the cleaned module,
            // then run the main optimization pass on the structured CFG.
            if super::structured_exits_here() {
                if passes != 0 {
                    let _ = self.m.optimise_with(passes, &ctx);
                }
                if self.m.split_joins() > 0 {
                    self.m.verify_after("split_joins");
                }
            }
            opt_summary = self
                .m
                .optimise_with_placement(passes, &ctx, self.should_place_shared());
            self.m.verify_after("optimise");
            if self.m.roomy_addresses() {
                self.m.verify_after("roomy_addresses");
            }
            if self.m.join_field_rows(true) {
                self.m.verify_after("join_field_rows");
            }
            if self.m.turn_field_rows() {
                self.m.verify_after("turn_field_rows");
            }
            if self.pixel && self.m.hoist_quad_reads() {
                self.m.verify_after("hoist_quad_reads");
            }
            // Route measured NVIDIA compute shaders' raw buffer heap views through the
            // unbounded view-heap mirror table (`t0..u32::MAX, space5`, `SLOT_HEAP_VIEWS = 246`).
            // Compute-only so `GlobalGfx` stays strictly within its 64-DW root-signature cap.
            if is_compute
                && super::lower::host_nvidia()
                && super::bitcode::heap_views::views_from_table(super::by_hash::current_hash())
            {
                let raw = [self.m.i32(11), self.m.i32(0)];
                let raw = self.m.aggregate(self.t.props, &raw);
                let bind = [
                    self.m.i32(0),
                    self.m.i32(u32::MAX),
                    self.m.i32(HEAP_VIEWS_SPACE),
                    self.m.i8(0),
                ];
                let bind = self.m.aggregate(self.t.bind, &bind);
                if self.m.raw_views_from_table(raw, bind, self.t.handle) {
                    self.m.verify_after("raw_views_from_table");
                    self.flags |= flags::RAW_BUFFERS;
                    if !self.root_srvs.iter().any(|&(s, _)| s == SLOT_HEAP_VIEWS) {
                        let none = self.m.i32(0);
                        self.root_srvs.push((SLOT_HEAP_VIEWS, none));
                    }
                    HEAP_VIEWS_TAKEN.set(true);
                }
            }
            let cleanup = passes & (super::bitcode::opt::DEAD | super::bitcode::opt::FOLD);
            if super::load_groups_enabled()
                && passes & super::bitcode::opt::LOADS != 0
                && self.m.group_raw_loads() > 0
            {
                if passes & super::bitcode::opt::DEAD != 0 {
                    self.m.optimise_cleanup(super::bitcode::opt::DEAD);
                }
                self.m.verify_after("group_raw_loads");
            }
            if self.mesh.is_some()
                && passes & super::bitcode::opt::FOLD != 0
                && super::mesh_guard_merge()
                && self.m.checked_rewrite(|m| m.merge_mesh_guards())
            {
                self.m.optimise_cleanup(cleanup);
                self.m.verify_after("merge_mesh_guards");
                self.sync_lds_size();
            }
            let lanes = super::by_hash::lanes_in_one(super::by_hash::current_hash());
            let woven = if lanes > 1
                && self.mesh.is_some()
                && !self.corner_mesh
                && self.wave_size.is_none_or(|w| w == 32)
                && let Some([threads, 1, 1]) = self.threads
                && self.m.weave(lanes, threads).is_ok()
            {
                self.threads = Some([threads / lanes as u32, 1, 1]);
                self.m.set_threads(self.threads);
                if passes != 0 {
                    let mut woven_ctx = ctx;
                    woven_ctx.threads = self.threads;
                    let _ = self.m.optimise_with(passes, &woven_ctx);
                }
                self.m.verify_after("weave");
                true
            } else {
                false
            };
            let exact = self.m.exact_mesh_counts
                && !self.m.lane_pairs
                && self.mesh.is_some_and(|mesh| mesh.topology == 2)
                && passes & super::bitcode::opt::FOLD != 0;
            let mesh_folded = !woven && self.try_fold_mesh_wave32(passes);
            if mesh_folded {
                self.m.verify_after("fold_mesh_wave32");
            }
            if exact
                && !woven
                && !mesh_folded
                && self.threads == Some([128, 1, 1])
                && self.lds_dwords == 0
                && super::w4_early_counts_for_current()
                && self.m.checked_rewrite(|m| m.early_mesh_counts())
            {
                self.m.optimise_cleanup(cleanup);
                self.m.verify_after("early_mesh_counts");
            }
            if self.mesh.is_some()
                && !self.corner_mesh
                && super::lower::host_amd()
                && let Some([t, ..]) = self.threads
                && self.m.write_mesh_outputs_once(t)
            {
                self.m.verify_after("write_mesh_outputs_once");
            }
            let mut pre_skip_wave_ops = None;
            if !self.pixel && super::skip_gates_enabled() {
                // Capture surviving console wave ops before `skip_gates` may inject host-only
                // `dx.op.waveAnyTrue` on `corner_mesh` so Lane 2 never false-rejects gated VS.
                if self.corner_mesh {
                    pre_skip_wave_ops = Some(self.m.usage().wave_ops);
                }
                self.m.skip_gates();
                self.m.verify_after("skip_gates");
            }
            if let Some(threads) = self.threads
                && !self.pixel
                && self.mesh.is_none()
                && self.geometry.is_none()
                && self.wave_size.is_none()
                && self.lds_dwords == 0
                && self.lds.is_none()
                && super::bitcode::opt::widen_32_groups()
                && let Some(host) = self.m.widen_thread_groups(threads, self.group_base)
            {
                self.threads = Some(host);
                self.m.verify_after("widen_thread_groups");
            }
            // After cleanup so dead wave/quad/LDS uses no longer block 2D/3D -> 1D linearization.
            if is_compute
                && self.wave_size.is_none()
                && self.lds_dwords == 0
                && self.lds.is_none()
                && super::row_groups()
                && let Some(threads) = self.threads
                && self.m.one_row(threads)
            {
                self.threads = Some([threads.iter().product::<u32>(), 1, 1]);
                self.m.set_threads(self.threads);
                self.m.verify_after("one_row");
            }
            let used = self.m.usage();
            self.post_dce_wave_ops = pre_skip_wave_ops.unwrap_or(used.wave_ops);
            let recover = recover_early_depth && self.can_recover_early_depth(&used);
            for (flag, used) in [
                (flags::ROVS, used.rovs),
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::NATIVE_16BIT, used.native_16bit),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
            if used.wave_ops {
                self.flags |= flags::WAVE_OPS;
            }
            if used.native_16bit {
                self.flags |= flags::NATIVE_16BIT;
            }
            if recover {
                self.flags |= flags::EARLY_DEPTH;
            }
        } else {
            // After cleanup so dead wave/quad/LDS uses no longer block 2D/3D -> 1D linearization.
            if is_compute
                && self.wave_size.is_none()
                && self.lds_dwords == 0
                && self.lds.is_none()
                && super::row_groups()
                && let Some(threads) = self.threads
                && self.m.one_row(threads)
            {
                self.threads = Some([threads.iter().product::<u32>(), 1, 1]);
                self.m.set_threads(self.threads);
                self.m.verify_after("one_row");
            }
            let used = self.m.usage();
            self.post_dce_wave_ops = used.wave_ops;
            if used.native_16bit {
                self.flags |= flags::NATIVE_16BIT;
            }
        }
        if let Some(new_ud_size) = self.pack_compute_groups_pass(ud_size) {
            ud_size = new_ud_size;
        }
        (ud_size, opt_summary)
    }

    /// Final IR pass for opt-in `LARP_PACK_COMPUTE_GROUPS=2|4` (`WL3-D1.1` / `NS3-7.3`).
    /// Strictly disabled by default (`0`), on AMD Wave64, and on non-compute stages.
    fn pack_compute_groups_pass(&mut self, old_ud_size: u32) -> Option<u32> {
        let groups = super::pack_compute_groups();
        if groups < 2 || self.pixel || self.mesh.is_some() || self.geometry.is_some() {
            return None;
        }
        if self.wave_size == Some(64) {
            super::note_packed_groups_refusal("requires wave64");
            return None;
        }
        let threads = self.host_threads()?;
        let p = super::bitcode::pack::Packing {
            groups,
            axis: 0,
            apart: 0,
            threads,
            fences: false,
        };
        let plan = match self.m.pack_plan(&p) {
            Ok(plan) => plan,
            Err(why) => {
                super::note_packed_groups_refusal(why);
                return None;
            }
        };
        let word_idx = self.user_data;
        self.user_data += 1;
        let new_ud_size = (self.user_data * 4).next_multiple_of(16);
        if old_ud_size > 0 && new_ud_size != old_ud_size {
            let old = [self.m.i32(13), self.m.i32(old_ud_size)];
            let old_props = self.m.aggregate(self.t.props, &old);
            let new = [self.m.i32(13), self.m.i32(new_ud_size)];
            let new_props = self.m.aggregate(self.t.props, &new);
            self.m.replace_const(old_props, new_props);
        }
        let prologue = self.m.new_block();
        let ud_reg = self.user_data_reg();
        let reg_v = self.m.i32(ud_reg);
        let space = self.m.i32(USER_DATA_SPACE);
        let cbv = self.m.i8(2);
        let bind = self.m.aggregate(self.t.bind, &[reg_v, reg_v, space, cbv]);
        let no = self.m.bool(false);
        let h = self.op(
            prologue,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, reg_v, no],
        );
        self.m.pack_dedup_user_data_handle(bind, h);
        let h = self.annotate(prologue, h, 13, new_ud_size);
        let row_idx = self.m.i32(word_idx / 4);
        let row = self.op(
            prologue,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.t.cbuf_ret,
            59,
            &[h, row_idx],
        );
        let word = self.m.extract(prologue, row, word_idx % 4);
        let flat = self.op(
            prologue,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.t.i32,
            96,
            &[],
        );
        let along = self.m.i32(p.axis);
        let host = self.op(
            prologue,
            "groupId.i32",
            Attr::ReadNone,
            self.t.i32,
            94,
            &[along],
        );
        let zero = self.m.i32(0);
        let across = if plan.across {
            self.op(
                prologue,
                "groupId.i32",
                Attr::ReadNone,
                self.t.i32,
                94,
                &[zero],
            )
        } else {
            zero
        };
        self.m.pack_apply(&p, &plan, prologue, [word, flat, host, across]);
        self.threads = Some([threads.iter().product::<u32>() * groups, 1, 1]);
        self.m.set_threads(self.threads);
        self.lds_dwords = self.lds_dwords.saturating_mul(groups);
        if plan.waves {
            self.wave_size = Some(32);
            self.m.set_wave_size(self.wave_size);
            self.flags |= flags::WAVE_OPS;
        }
        let shape = super::PackedShape {
            by: groups.trailing_zeros(),
            axis: p.axis,
            apart: p.apart,
        };
        super::note_packed_groups(word_idx, shape);
        self.m.verify_after("pack_groups");
        Some(new_ud_size)
    }

    /// Whether a pixel program the console tests late (`DB_SHADER_CONTROL` without
    /// `DEPTH_BEFORE_SHADER`) can safely declare `ForceEarlyDepthStencil` (`12-funk-larp 0ea0850e`,
    /// `WL-S04` `09-darner 7d588130`).
    /// Rejects real shader kills (while permitting synthetic `loop_limit_guards` safety aborts),
    /// quad mask, console kill/export flags, UAV/ROV writes, depth/stencil/coverage exports,
    /// input coverage reads, and wave/quad ops (protecting lane membership).
    fn can_recover_early_depth(&self, used: &super::bitcode::opt::Usage) -> bool {
        self.pixel
            && self.mesh.is_none()
            && self.geometry.is_none()
            && !self.quad_mask
            && !self.console_late_only
            && !used.real_discard
            && !used.uav_writes
            && !used.rovs
            && !used.coverage_in
            && !used.wave_ops
            && !self.ordered_views
            && self.flags & (flags::ROVS | flags::STENCIL_REF) == 0
            && !self.outputs.iter().any(|o| matches!(o.kind, 14 | 17 | 18 | 19 | 20))
    }

    fn serialize(mut self, ud_size: u32, opt_summary: super::bitcode::opt::OptSummary) -> Vec<u8> {
        self.m.verify_after("final");
        // Unordered views outside pixel and compute programs (root UAVs for memory by
        // address), as DXIL / DXC requires (`65-sixmoon cb3acd4` / `VIctory-7900XTX 9a6c829`,
        // `W12D-5d`).
        let compute = self.threads.is_some() && self.mesh.is_none() && self.geometry.is_none();
        if (!self.root_uavs.is_empty() || self.nvapi_handles.is_some()) && !self.pixel && !compute {
            self.flags |= flags::UAVS_EVERY_STAGE;
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || self.layer_cbv.is_some()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
            || !self.extra_srvs.is_empty()
            || !self.extra_uavs.is_empty()
            || self.nvapi_handles.is_some()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let ud_reg = self.user_data_reg();
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, ud_reg)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: ud_reg,
                    upper: ud_reg,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    upper: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if self.layer_cbv.is_some() {
                let blob = self.m.array(LAYER_CONSTANTS_BYTES / 4, self.t.i32);
                let ty = self.m.named_struct("LayerConstants", vec![blob]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, LAYER_CONSTANTS_SPACE)),
                    Some(i32c(&mut self, LAYER_CONSTANTS_REGISTER)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, LAYER_CONSTANTS_BYTES)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: LAYER_CONSTANTS_SPACE,
                    register: LAYER_CONSTANTS_REGISTER,
                    upper: LAYER_CONSTANTS_REGISTER,
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty() || !self.extra_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                let mut srv_id = 0u32;
                for (slot, _) in self.root_srvs.clone() {
                    // A host ray-tracing structure (`crate::emit::sites`): shape 16, its element
                    // type (tag 0) i32 (4), as the HLSL compiler declares one.
                    let rtas = super::sites::is_rtas_slot(slot);
                    let (u, shape, extra) = if rtas {
                        let ty = self.m.named_struct("struct.RaytracingAccelerationStructure", vec![self.t.i32]);
                        let p = self.m.ptr(ty);
                        let extra = vec![Some(i32c(&mut self, 0)), Some(i32c(&mut self, 4))];
                        (self.m.undef(p), 16, Some(self.m.md_node(extra)))
                    } else {
                        (u, 11, None)
                    };
                    let (space, register, count) = match slot {
                        SLOT_HEAP_VIEWS => (HEAP_VIEWS_SPACE, 0, u32::MAX),
                        _ => (ROOT_CBV_SPACE, u32::from(slot), 1),
                    };
                    let ops = vec![
                        Some(i32c(&mut self, srv_id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, space)),
                        Some(i32c(&mut self, register)),
                        Some(i32c(&mut self, count)),
                        Some(i32c(&mut self, shape)),
                        Some(i32c(&mut self, 0)),
                        extra,
                    ];
                    srv_id += 1;
                    list.push(Some(self.m.md_node(ops)));
                    let upper = if count == u32::MAX {
                        u32::MAX
                    } else {
                        register.saturating_add(count.saturating_sub(1))
                    };
                    bindings.push(Binding {
                        kind: 4,
                        space,
                        register,
                        upper,
                        dxil_kind: shape,
                    });
                }
                for (space, slot, _) in self.extra_srvs.clone() {
                    let ops = vec![
                        Some(i32c(&mut self, srv_id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, space)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    srv_id += 1;
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space,
                        register: u32::from(slot),
                        upper: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty()
                || !self.extra_uavs.is_empty()
                || self.nvapi_handles.is_some()
            {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                let mut uav_id = 0u32;
                for (slot, _) in self.root_uavs.clone() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, uav_id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    uav_id += 1;
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        upper: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                for (space, slot, _) in self.extra_uavs.clone() {
                    let ops = vec![
                        Some(i32c(&mut self, uav_id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, space)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    uav_id += 1;
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space,
                        register: u32::from(slot),
                        upper: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                if self.nvapi_handles.is_some() {
                    let data = self.m.array(64, self.t.i32);
                    let element = self.m.named_struct("NvMagic", vec![data]);
                    let buffer = self
                        .m
                        .named_struct("class.RWStructuredBuffer<NvMagic>", vec![element]);
                    let ptr = self.m.ptr(buffer);
                    let undef = self.m.undef(ptr);
                    let counter = self.m.bool(true);
                    let extra = vec![Some(i32c(&mut self, 1)), Some(i32c(&mut self, 256))];
                    let extra = self.m.md_node(extra);
                    let ops = vec![
                        Some(i32c(&mut self, uav_id)),
                        Some(self.m.md_value(undef)),
                        Some(empty),
                        Some(i32c(&mut self, super::sites::NVAPI_SPACE)),
                        Some(i32c(&mut self, super::sites::NVAPI_REGISTER)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 12)),
                        Some(no),
                        Some(self.m.md_value(counter)),
                        Some(no),
                        Some(extra),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 9,
                        space: super::sites::NVAPI_SPACE,
                        register: super::sites::NVAPI_REGISTER,
                        upper: super::sites::NVAPI_REGISTER,
                        dxil_kind: 12,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 || self.global_samplers != 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                let mut next_id = 0u32;
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, next_id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    next_id += 1;
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        upper: n,
                        dxil_kind: 14,
                    });
                }
                let mut gmask = self.global_samplers;
                while gmask != 0 {
                    let idx = gmask.trailing_zeros();
                    gmask &= gmask - 1;
                    let kind = (self.global_cmp_samplers >> idx & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, next_id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, GLOBAL_SAMPLER_SPACE)),
                        Some(i32c(&mut self, idx)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    next_id += 1;
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: GLOBAL_SAMPLER_SPACE,
                        register: idx,
                        upper: idx,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            // Both raw UAVs (`kind=7`) and structured-with-counter UAVs (`kind=9`, e.g. NVAPI
            // `u127, space99`) belong in the UAV band (`3`) after SRVs (`2`).
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 | 9 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        let mut exact_view_id: Option<Vec<u32>> = None;
        if graphics {
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            // Compute tight sound input->output dependency matrix for VS/PS so host
            // drivers can strip dead VS->PS interpolators; fall back to all-ones for GS/unknown.
            if self.mesh.is_none()
                && self.geometry.is_none()
                && let Some(exact) = self.m.view_id_deps(&self.inputs, &self.outputs, ni, no)
            {
                view.extend_from_slice(&exact);
                exact_view_id = Some(exact);
            } else {
                for _ in 0..ni {
                    for k in 0..no.div_ceil(32) {
                        let bits = (no - 32 * k).min(32);
                        view.push(if bits == 32 {
                            u32::MAX
                        } else {
                            (1 << bits) - 1
                        });
                    }
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        if self.pixel {
            reconcile_row_interp(&mut self.inputs);
        }
        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        let has_stencil_ref = self.pixel && self.outputs.iter().any(|o| o.kind == 20);
        if has_stencil_ref {
            self.flags |= flags::STENCIL_REF;
        }
        let has_bary_input = self
            .inputs
            .iter()
            .any(|e| e.name.eq_ignore_ascii_case("SV_Barycentrics"));

        // (`LARP_JOIN_EDGES`, ported from `JAXE` / `cool_fox` `1e316adbe`: one exit block
        // for a loop whose exits all lead to one join, before latches are unified. Restricted
        // strictly to the 64 classified light-gather compute programs in `JOIN_EDGE_PROGRAMS`.)
        if super::join_edges()
            && JOIN_EDGE_PROGRAMS
                .binary_search(&super::by_hash::current_hash())
                .is_ok()
        {
            self.m.skip_empty_edges();
        }
        if !opt_summary.had_fold_and_dead && super::loop_guard_break_enabled() {
            self.m.break_loop_guard_aborts();
        }
        // dxil-spirv's structurizer (vkd3d-proton v3.1-83 and later) takes
        // the module as the lowering made it, once every loop has one latch.
        // On native Windows AMD D3D12 (`host_native_amd`), skip extra multi-latch
        // unification blocks (`17-revive` `99dafbf` / `Edynu/larp-amd-rdna`).
        self.m.single_latches(!super::host_native_amd());
        // Opt-in DXC-style loop structurization for Linux/vkd3d-proton (`Whiskey`, `LARP_LOOP_SHAPE=1`).
        self.m.shape_loops();

        // Fold dominated NAND ballot conditions before `rust_dxil_finalize()` so ADCE/GlobalDCE
        // prunes any dead guard `select`/`xor` ops cleanly.
        let nand_folds = self.m.fold_dom_false_nand_ballots();
        if nand_folds > 0 {
            self.m.verify_after("fold_dom_false_nand_ballots");
            static FOLD_DOM_NAND_BALLOTS_HITS: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let prev = FOLD_DOM_NAND_BALLOTS_HITS
                .fetch_add(u64::from(nand_folds), std::sync::atomic::Ordering::Relaxed);
            if prev == 0 {
                larp_core::out::stderr(format_args!(
                    "larp-shader: stage0 fold_dom_false_nand_ballots first_hash={:016x} folded={nand_folds}\n",
                    super::by_hash::current_hash(),
                ));
            }
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        // Pure-Rust finalization (`opt::rust_dxil_finalize()`) handles ADCE + GlobalDCE +
        // dead `dx.resources` pruning + exact `SFI0` flags in a single `self.m.write()`.
        let report = self.m.rust_dxil_finalize(
            self.flags,
            self.pixel,
            compute,
            has_stencil_ref,
            has_bary_input,
        );
        self.flags = report.flags;
        let atomic_groupshared64 = report.atomic_groupshared64;
        if !report.pruned_bindings.is_empty() {
            bindings.retain(|b| {
                !report
                    .pruned_bindings
                    .contains(&(b.kind as u8, b.space, b.register))
            });
            // Clear `resources` if `rust_dxil_finalize` removed all 4 resource classes.
            if bindings.is_empty() {
                resources = None;
            }
        }
        super::dxc_opt::note_rust_finalized();
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            let md = self.m.md_value(f);
            props.push(md);
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.host_threads() {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        let sm_minor = self.effective_sm_minor();
        if let Some(n) = self.wave_size {
            if sm_minor >= 8 {
                // DXIL 1.8+ (SM 6.8/6.9) uses `kDxilWaveRangeTag` (23): `{min, max, pref}`
                // (`kDxilWaveSizeTag = 11` is rejected by `dxil.dll` outside SM 6.6/6.7).
                props.push(i32c(&mut self, 23));
                let vals = [n, n, 0].map(|v| Some(i32c(&mut self, v)));
                props.push(self.m.md_node(vals.to_vec()));
            } else {
                props.push(i32c(&mut self, 11));
                let n = Some(i32c(&mut self, n));
                props.push(self.m.md_node(vec![n]));
            }
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("larp");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let minor_md = i32c(&mut self, sm_minor);
        let version = self.m.md_node(vec![Some(one), Some(minor_md)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(minor_md)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        let bitcode = self.m.write();
        let sm_word = kind << 16 | (0x60 | sm_minor);
        let dxil_ver = 0x100u32 | sm_minor;
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend(sm_word.to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(dxil_ver.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let features = super::dxc_opt::sfi0_from_flags(self.flags, atomic_groupshared64);
        let sfi0 = features.to_le_bytes();
        let isg1 = program_signature(&self.inputs, true);
        let osg1 = program_signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let mesh_psv = self.mesh.map(|m| {
            let declared_bytes = self.lds_dwords.saturating_mul(4);
            let live_bytes = container::bitcode_live_lds_bytes(&bitcode).unwrap_or(declared_bytes);
            if declared_bytes > 0 && live_bytes == 0 {
                super::dxc_opt::note_mesh_lds_psv0_zeroed();
            }
            (m, live_bytes)
        });
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: mesh_psv,
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.host_threads().unwrap_or_default(),
            wave_size: self.wave_size,
            view_id: exact_view_id.as_deref(),
            sm_minor,
        });
        let hash = [0u8; 20];
        let psg1 = program_signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

/// A per-vertex fetch can make a packed float constant during lowering
/// (`37-legend 1b44365`, `W8D-5`). DXIL requires a single interpolation mode for
/// the row, so align unread generic linear floats with unambiguous flat siblings.
fn align_unread_pixel_inputs(inputs: &mut [SigElement]) {
    for i in 0..inputs.len() {
        let field = &inputs[i];
        let Some(row) = field.row else { continue };
        if field.kind != 0 || field.comp != 9 || field.usage != 0 || field.interp != 2 {
            continue;
        }
        let mut reads = inputs.iter().filter(|e| e.row == Some(row) && e.usage != 0);
        if reads.next().is_some_and(|e| e.interp == 1) && reads.all(|e| e.interp == 1) {
            inputs[i].interp = 1;
        }
    }
}

/// Ensures every element sharing a pixel-input row carries a compatible DXIL interpolation
/// mode: any integer or `SV_IsFrontFace` (`kind == 13`) element forces the row constant (`1`),
/// otherwise unread siblings adopt the first read element's mode
/// (`57-larp-more-better` `af6892c`, W11D+-3).
fn reconcile_row_interp(elems: &mut [SigElement]) {
    let mut rows: std::collections::HashMap<u32, (bool, Option<u8>)> =
        std::collections::HashMap::new();
    for e in elems.iter().filter(|e| e.interp != 0) {
        let Some(row) = e.row else { continue };
        let entry = rows.entry(row).or_insert((false, None));
        if e.kind == 13 || !matches!(e.comp, 8 | 9) {
            entry.0 = true;
        } else if e.usage != 0 && entry.1.is_none() {
            entry.1 = Some(e.interp);
        }
    }
    for e in elems.iter_mut().filter(|e| e.interp != 0) {
        let Some(&(constant, used)) = e.row.and_then(|row| rows.get(&row)) else {
            continue;
        };
        if constant {
            e.interp = 1;
        } else if let Some(mode) = used.filter(|_| e.usage == 0) {
            e.interp = mode;
        }
    }
}

fn program_signature(elements: &[SigElement], input: bool) -> Vec<u8> {
    let mut signature = container::signature(elements, input);
    const HEADER_SIZE: usize = 8;
    const ROW_SIZE: usize = 32;
    let rows = &mut signature[HEADER_SIZE..HEADER_SIZE + elements.len() * ROW_SIZE];
    let (rows, []) = rows.as_chunks_mut::<ROW_SIZE>() else {
        unreachable!()
    };
    // The validator orders elements packed in the same register by their
    // semantic-name offsets. The names themselves stay in metadata order.
    rows.sort_by_key(|row| {
        let field = |start| u32::from_le_bytes(row[start..start + 4].try_into().unwrap());
        (field(20), field(4))
    });
    signature
}

#[cfg(test)]
#[test]
fn packed_signature_rows_follow_semantic_name_offsets() {
    let element = |name: &str, row, col| SigElement {
        name: name.into(),
        index: 0,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col,
        cols: 1,
        usage: 1,
        half: false,
    };
    let elements = [
        element("COLUMN_Y", 1, 1),
        element("LATER_REGISTER", 2, 0),
        element("COLUMN_X", 1, 0),
    ];
    for input in [true, false] {
        let sig = program_signature(&elements, input);
        let name_start = 8 + 32 * elements.len();
        let mask = |row: usize| sig[8 + 32 * row + 24];
        let name_offset = |row: usize| {
            let at = 8 + 32 * row + 4;
            u32::from_le_bytes(sig[at..at + 4].try_into().unwrap()) as usize
        };
        assert_eq!([mask(0), mask(1), mask(2)], [2, 1, 1]);
        assert_eq!(name_offset(0), name_start);
        assert_eq!(name_offset(1), name_start + 9 + 15);
        assert_eq!(name_offset(2), name_start + 9);
        assert_eq!(&sig[name_start..], b"COLUMN_Y\0LATER_REGISTER\0COLUMN_X\0");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Bin, Term};

    fn slow_op(
        s: &mut Shader,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let mut params = vec![s.t.i32];
        params.extend(args.iter().map(|&a| s.m.type_of(a)));
        let fty = s.m.func_ty(ret, params);
        s.m.ptr(fty);
        let f = s.m.function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![s.m.i32(opcode)];
        all.extend(args);
        s.m.call(block, f, all)
    }

    fn build_shader(use_fast: bool) -> Vec<u8> {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let undef = s.m.undef(s.t.i32);
        let four = s.m.i32(4);
        let mask = s.m.i8(15);
        let i32t = s.t.i32;
        let res_ret = s.t.res_ret;
        let voidt = s.t.void;
        let mut acc = zero;
        for step in 0..16u32 {
            let off = s.m.i32(step * 4);
            let loaded = if use_fast {
                s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret, 139, &[h_srv, off, undef, mask, four])
            } else {
                // Constant offsets `step * 4 <= 0x7fff_ffc0` never emit a redundant UMin clamp.
                slow_op(&mut s, b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret, 139, &[h_srv, off, undef, mask, four])
            };
            let v0 = s.m.extract(b, loaded, 0);
            let sum = if use_fast {
                s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[v0, acc])
            } else {
                slow_op(&mut s, b, "binary.i32", Attr::ReadNone, i32t, 40, &[v0, acc])
            };
            acc = s.m.bin(b, Bin::Add, sum, one);
        }
        let store_off = s.m.i32(64);
        if use_fast {
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, store_off, undef, acc, acc, acc, acc, mask, four]);
        } else {
            slow_op(&mut s, b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, store_off, undef, acc, acc, acc, acc, mask, four]);
        }
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    #[test]
    fn shader_op_fast_path_matches_slow_path_bit_exact() {
        assert_eq!(build_shader(true), build_shader(false));
    }

    #[test]
    fn view_id_state_computes_tight_independent_dependencies_and_validates() {
        use crate::emit::validator::Validator;
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let voidt = s.t.void;
        let undef_i32 = s.m.undef(s.t.i32);
        // Two independent float4 inputs (row 0 = POS, row 1 = UV) -> two independent outputs.
        s.inputs.push(SigElement {
            name: "POSITION".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(1),
            col: 0,
            cols: 2,
            usage: 0x3,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(1),
            col: 0,
            cols: 2,
            usage: 0x3,
            half: false,
        });
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        for c in 0..4u32 {
            let col = s.m.i8(c as u8);
            let v = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &[zero, zero, col, undef_i32]);
            s.op(b, "storeOutput.f32", Attr::NoUnwind, voidt, 5, &[zero, zero, col, v]);
        }
        for c in 0..2u32 {
            let col = s.m.i8(c as u8);
            let v = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &[one, zero, col, undef_i32]);
            s.op(b, "storeOutput.f32", Attr::NoUnwind, voidt, 5, &[one, zero, col, v]);
        }
        s.m.terminate(b, Term::Ret);
        let deps = s.m.view_id_deps(&s.inputs, &s.outputs, 6, 6).expect("exact deps");
        assert_eq!(deps, vec![1, 2, 4, 8, 16, 32], "each scalar depends solely on its matching input");
        let mut container = s.finish();
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut container).expect("exact dx.viewIdState failed dxil.dll validation!");
        }
    }

    #[test]
    fn dynamic_sm_66_through_69_validate_against_dxil_dll() {
        use crate::emit::validator::Validator;
        let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) else {
            return;
        };
        for sm_minor in [6u32, 7, 8, 9] {
            for wave_size in [None, Some(32u32)] {
                let mut s = Shader::new(false);
                s.threads = Some([64, 1, 1]);
                s.wave_size = wave_size;
                s.min_sm_minor = sm_minor;
                let b = s.entry;
                let i32t = s.t.i32;
                let zero = s.m.i32(0);
                let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
                let h = s.indirection_table_handle();
                let undef = s.m.undef(i32t);
                let two = s.m.i32(2);
                let byte_off = s.m.bin(b, Bin::Shl, tid, two);
                let mask = s.m.i8(1);
                let align = s.m.i32(4);
                let res_ret = s.t.res_ret;
                let ld = s.op(
                    b,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    res_ret,
                    139,
                    &[h, byte_off, undef, mask, align],
                );
                let val = s.m.extract(b, ld, 0);
                let undef_f32 = s.m.undef(s.t.f32);
                let h_uav = s.root_uav_handle(0);
                let voidt = s.t.void;
                s.op(
                    b,
                    "rawBufferStore.f32",
                    Attr::NoUnwind,
                    voidt,
                    140,
                    &[h_uav, byte_off, undef, val, undef_f32, undef_f32, undef_f32, mask, align],
                );
                s.m.terminate(b, Term::Ret);
                let mut container = s.finish();
                v.validate(&mut container).unwrap_or_else(|e| {
                    panic!(
                        "SM 6.{sm_minor} (wave_size={wave_size:?}) compute shader failed dxil.dll validation: {e}"
                    )
                });
            }
        }
    }

    #[test]
    fn sm610_posfetch_gate_is_fail_closed_and_preserves_sm66_output() {
        assert_eq!(Shader::DXOP_RAY_QUERY_COMMITTED_TRIANGLE_OBJECT_POSITION, 320);
        assert!(!Shader::sm610_posfetch_allowed_for(0x66, false));
        assert!(!Shader::sm610_posfetch_allowed_for(0x69, false));
        assert!(Shader::sm610_posfetch_allowed_for(0x6a, false));
        assert!(Shader::sm610_posfetch_allowed_for(0x66, true));
        assert!(Shader::sm610_posfetch_allowed_for(0x6a, true));

        let build = |probe: bool| {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let rq = s.m.i32(0);
            if probe {
                let before_insts = s.m.inst_count();
                assert!(s.ray_query_committed_triangle_positions(b, rq).is_none());
                assert_eq!(s.m.inst_count(), before_insts);
                assert_eq!(s.min_sm_minor, 6);
                assert_eq!(s.flags, 0);
            }
            s.m.terminate(b, Term::Ret);
            s.finish()
        };
        assert_eq!(build(false), build(true), "fail-closed posfetch probe must not alter SM 6.6 DXIL");
    }

    #[test]
    fn sm610_posfetch_emits_vec9_extractelt_and_validates_with_dxil_1_10() {
        struct Br<'a> {
            b: &'a [u8],
            pos: usize,
        }
        impl<'a> Br<'a> {
            fn read(&mut self, n: u32) -> u64 {
                let mut v = 0u64;
                for i in 0..n {
                    let byte = self.b[self.pos / 8];
                    v |= u64::from((byte >> (self.pos % 8)) & 1) << i;
                    self.pos += 1;
                }
                v
            }
            fn vbr(&mut self, w: u32) -> u64 {
                let mut v = 0u64;
                let mut shift = 0u32;
                let hi = 1u64 << (w - 1);
                loop {
                    let c = self.read(w);
                    v |= (c & (hi - 1)) << shift;
                    if c & hi == 0 {
                        return v;
                    }
                    shift += w - 1;
                }
            }
            fn align32(&mut self) {
                let rem = self.pos % 32;
                if rem != 0 {
                    self.pos += 32 - rem;
                }
            }
        }
        fn walk(
            r: &mut Br<'_>,
            bid: u64,
            w: u32,
            end: usize,
            vec9_records: &mut Vec<Vec<u64>>,
            extractelt_records: &mut Vec<Vec<u64>>,
            named_md: &mut Vec<String>,
            strtab_names: &mut Vec<String>,
        ) {
            while r.pos < end {
                let code = r.read(w);
                match code {
                    0 => {
                        r.align32();
                        return;
                    }
                    1 => {
                        let sub = r.vbr(8);
                        let sw = r.vbr(4) as u32;
                        r.align32();
                        let words = r.read(32) as usize;
                        let sub_end = r.pos + words * 32;
                        if matches!(sub, 8 | 12 | 14 | 15 | 17) {
                            walk(
                                r,
                                sub,
                                sw,
                                sub_end,
                                vec9_records,
                                extractelt_records,
                                named_md,
                                strtab_names,
                            );
                        }
                        r.pos = sub_end;
                    }
                    3 => {
                        let rc = r.vbr(6);
                        let nops = r.vbr(6) as usize;
                        let ops: Vec<u64> = (0..nops).map(|_| r.vbr(6)).collect();
                        if bid == 17 && rc == 12 {
                            vec9_records.push(ops);
                        } else if bid == 12 && rc == 6 {
                            extractelt_records.push(ops);
                        } else if bid == 14 && rc == 1 && ops.len() > 1 {
                            let s: String = ops[1..].iter().map(|&x| x as u8 as char).collect();
                            strtab_names.push(s);
                        } else if bid == 15 && rc == 4 {
                            let s: String = ops.iter().map(|&x| x as u8 as char).collect();
                            named_md.push(s);
                        }
                    }
                    _ => panic!("unexpected abbrev code {code} in larp-shader bitstream"),
                }
            }
        }

        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let e = s.entry;
        let hit = s.m.new_block();
        let done = s.m.new_block();
        let (i1, i32t, f32t, void) = (s.t.i1, s.t.i32, s.t.f32, s.t.void);
        let tlas = s.rtas_handle(0);
        let uav = s.root_uav_handle(0);
        let zero_i = s.m.i32(0);
        let zero_f = s.m.f32(0.0f32.to_bits());
        let one_f = s.m.f32(1.0f32.to_bits());
        let tmax = s.m.f32(100.0f32.to_bits());
        let mask = s.m.i32(0xff);
        let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero_i]);
        let rq = s.op(e, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[zero_i]);
        s.op(
            e,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &[
                rq, tlas, zero_i, mask, zero_f, zero_f, zero_f, zero_f, zero_f, zero_f, one_f,
                tmax,
            ],
        );
        let _ = s.op(e, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let status = s.op(e, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        let one_i = s.m.i32(1);
        let is_hit = s.m.cmp(e, crate::emit::bitcode::pred::EQ, status, one_i);
        s.m.terminate(e, Term::CondBr(is_hit, hit, done));

        let pos = s.emit_ray_query_committed_triangle_positions(hit, rq);
        assert_eq!(s.effective_sm_minor(), 10);
        assert_ne!(s.flags & flags::RAYTRACING_TIER_1_1, 0);
        let mut sum = pos[0];
        for &p in &pos[1..] {
            sum = s.m.bin(hit, Bin::Add, sum, p);
        }
        let four_i = s.m.i32(4);
        let byte = s.m.bin(hit, Bin::Mul, tid, four_i);
        let undef_i = s.m.undef(i32t);
        let undef_f = s.m.undef(f32t);
        let mask1 = s.m.i8(1);
        let align4 = s.m.i32(4);
        s.op(
            hit,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, byte, undef_i, sum, undef_f, undef_f, undef_f, mask1, align4],
        );
        s.m.terminate(hit, Term::Br(done));
        s.m.terminate(done, Term::Ret);
        assert!(s.m.verify().is_ok(), "SM 6.10 posfetch IR failed Module::verify()");

        let mut dxil = s.finish();
        let container = crate::dxbc::Container::parse(&dxil).expect("parse DXBC");
        let sfi0 = u64::from_le_bytes(
            container.part(crate::dxbc::FourCC::SFI0).expect("SFI0").data[..8]
                .try_into()
                .unwrap(),
        );
        assert_eq!(sfi0 & 0x10_0000, 0x10_0000, "SFI0 must declare RAYTRACING_TIER_1_1 (0x100000)");
        let part = container.part(crate::dxbc::FourCC::DXIL).expect("DXIL part");
        let sm_word = u32::from_le_bytes(part.data[0..4].try_into().unwrap());
        let dxil_ver = u32::from_le_bytes(part.data[12..16].try_into().unwrap());
        assert_eq!(sm_word, (5 << 16) | 0x6a, "expected cs_6_10 program version");
        assert_eq!(dxil_ver, 0x10a, "expected DXIL 1.10");

        let bc_off = u32::from_le_bytes(part.data[16..20].try_into().unwrap()) as usize + 8;
        let bc = &part.data[bc_off..];
        assert!(bc.starts_with(b"BC\xC0\xDE"));
        let mut vec9_records = Vec::new();
        let mut extractelt_records = Vec::new();
        let mut named_md = Vec::new();
        let mut strtab_names = Vec::new();
        walk(
            &mut Br { b: bc, pos: 32 },
            0,
            2,
            bc.len() * 8,
            &mut vec9_records,
            &mut extractelt_records,
            &mut named_md,
            &mut strtab_names,
        );
        assert!(
            vec9_records.iter().any(|r| r.len() == 2 && r[0] == 9),
            "expected TYPE_CODE_VECTOR (12) with 9 elements, got {vec9_records:?}"
        );
        assert_eq!(
            extractelt_records.len(),
            9,
            "expected 9 FUNC_CODE_INST_EXTRACTELT (6) records, got {extractelt_records:?}"
        );
        assert!(
            extractelt_records.iter().all(|r| r.len() == 2),
            "each EXTRACTELT record must encode [rel_vec, rel_idx], got {extractelt_records:?}"
        );
        assert!(
            strtab_names
                .iter()
                .any(|n| n == "dx.op.rayQuery_CommittedTriangleObjectPosition.f32"),
            "missing dx.op.rayQuery_CommittedTriangleObjectPosition.f32 in symtab: {strtab_names:?}"
        );
        assert!(
            named_md.iter().any(|n| n == "dx.valver"),
            "missing dx.valver metadata: {named_md:?}"
        );

        let local_app_data = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from);
        let dxil_110 = local_app_data
            .map(|p| p.join(r"dilih\sm610-preview\dxc\bin\x64\dxil.dll"))
            .filter(|p| p.exists());
        if let Some(path) = dxil_110 {
            let mut validator = super::super::validator::Validator::load(Some(&path))
                .expect("load dxil.dll 1.10");
            validator
                .validate(&mut dxil)
                .expect("dxil.dll 1.10 must validate pure-Rust cs_6_10 posfetch DXIL");
        }
    }

    #[test]
    fn sampler_and_global_sampler_handles_cache_in_entry() {
        let mut s = Shader::new(true);
        let b1 = s.m.new_block();
        let b2 = s.m.new_block();
        let before = s.m.inst_count();
        let h0 = s.sampler_handle(b1, 0);
        let h0_again = s.sampler_handle(b2, 0);
        assert_eq!(h0, h0_again);
        assert_eq!(s.m.inst_count() - before, 2);

        s.cmp_samplers |= 1 << 0;
        let h0_cmp = s.sampler_handle(b2, 0);
        assert_ne!(h0, h0_cmp);
        assert_eq!(s.sampler_handle(b1, 0), h0_cmp);

        let g0 = s.global_sampler_handle(b1, 3, false);
        let g0_again = s.global_sampler_handle(b2, 3, false);
        assert_eq!(g0, g0_again);
        let g0_cmp = s.global_sampler_handle(b2, 3, true);
        assert_ne!(g0, g0_cmp);
        assert_eq!(s.global_sampler_handle(b1, 3, true), g0_cmp);
    }

    #[test]
    fn store_provenance_scans_injected_stores_and_ignores_a_read_only_root() {
        use crate::emit::StoreProvenance as Stores;
        let build = |write| {
            let mut shader = Shader::new(false);
            shader.threads = Some([1, 1, 1]);
            let block = shader.entry;
            let handle = shader.root_uav_handle(0);
            let zero = shader.m.i32(0);
            let unused = shader.m.undef(shader.t.i32);
            let mask = shader.m.i8(1);
            let align = shader.m.i32(4);
            if write {
                shader.op(
                    block,
                    "rawBufferStore.i32",
                    Attr::NoUnwind,
                    shader.t.void,
                    140,
                    &[handle, zero, unused, zero, unused, unused, unused, mask, align],
                );
            }
            shader.m.terminate(block, Term::Ret);
            let mut stores = Stores::no_stores();
            let bytes = shader.finish_with_stores(&mut stores);
            (bytes, stores)
        };
        let (reader, stores) = build(false);
        assert!(stores.is_read_only());
        assert!(Stores::scan_dxil(&reader).is_read_only());
        let (writer, stores) = build(true);
        assert_eq!(stores.store_flags, Stores::STORES_ROOT_UAV);
        assert!(stores.accesses_resources);
        assert_eq!(
            Stores::scan_dxil(&writer).store_flags,
            Stores::STORES_ROOT_UAV | Stores::STORES_DYNAMIC_HEAP_BUF
        );
        assert_eq!(
            Stores::scan_dxil(&writer[..writer.len() - 1]),
            Stores::unknown()
        );
    }

    mod early_depth_recovery {
        use super::*;
        use crate::emit::bitcode::{Bin, Term, pred};

        fn target(kind: u8, row: u32) -> SigElement {
            let (name, comp, cols) = match kind {
                16 => ("SV_Target", 9, 4),
                17 => ("SV_Depth", 9, 1),
                18 => ("SV_DepthLessEqual", 9, 1),
                19 => ("SV_DepthGreaterEqual", 9, 1),
                20 => ("SV_StencilRef", 1, 1),
                _ => ("SV_Coverage", 1, 1),
            };
            SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp,
                interp: 0,
                row: (kind == 16).then_some(row),
                col: 0,
                cols,
                usage: 0,
                half: false,
            }
        }

        fn recovered(
            pixel: bool,
            on: bool,
            setup: impl FnOnce(&mut Shader),
            extra: impl FnOnce(&mut Shader, usize, V) -> V,
            extra_out: Option<u8>,
        ) -> bool {
            let mut s = Shader::new(pixel);
            if pixel {
                s.outputs.push(target(16, 0));
                if let Some(kind) = extra_out {
                    s.outputs.push(target(kind, 1));
                }
            } else {
                s.threads = Some([8, 8, 1]);
            }
            setup(&mut s);
            let b = s.entry;
            let h = s.user_data_handle();
            s.user_data = 1;
            let row = s.m.i32(0);
            let r = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
            let x = s.m.extract(b, r, 0);
            let x = extra(&mut s, b, x);
            if pixel {
                let (id, zero) = (s.m.i32(0), s.m.i32(0));
                let col = s.m.i8(0);
                let voidt = s.t.void;
                s.op(b, "storeOutput.i32", Attr::NoUnwind, voidt, 5, &[id, zero, col, x]);
            }
            s.m.terminate(b, Term::Ret);
            s.prepare_with(on);
            s.flags & flags::EARLY_DEPTH != 0
        }

        fn plain(pixel: bool, on: bool) -> bool {
            recovered(pixel, on, |_| {}, |_, _, x| x, None)
        }

        #[test]
        fn a_clean_pixel_program_gets_early_depth() {
            assert!(plain(true, true));
            let mut s = Shader::new(true);
            s.outputs.push(target(16, 0));
            let b = s.entry;
            let (id, zero, col) = (s.m.i32(0), s.m.i32(0), s.m.i8(0));
            let voidt = s.t.void;
            s.op(b, "storeOutput.i32", Attr::NoUnwind, voidt, 5, &[id, zero, col, zero]);
            s.m.terminate(b, Term::Ret);
            assert_eq!(&s.finish()[..4], b"DXBC");
        }

        #[test]
        fn the_switch_off_and_other_stages_get_none() {
            assert!(!plain(true, false), "LARP_EARLY_DEPTH_RECOVER=0");
            assert!(!plain(false, true), "a compute program");
        }

        #[test]
        fn discard_and_the_quad_mask_reject_it() {
            let discard = |s: &mut Shader, b: usize, x: V| {
                let zero = s.m.i32(0);
                let kill = s.m.cmp(b, pred::EQ, x, zero);
                let voidt = s.t.void;
                s.op(b, "discard", Attr::NoUnwind, voidt, 82, &[kill]);
                x
            };
            assert!(!recovered(true, true, |_| {}, discard, None), "discard");
            assert!(!recovered(true, true, |s| s.quad_mask = true, |_, _, x| x, None), "quad mask");
            assert!(
                !recovered(true, true, |s| s.console_late_only = true, |_, _, x| x, None),
                "console kill/export"
            );
        }

        #[test]
        fn loop_limit_safety_discard_recovers_early_depth_but_unguarded_or_mixed_rejects_it() {
            let build = |mark_guard: bool, mix_real_pred: bool| -> bool {
                let mut s = Shader::new(true);
                s.inputs.push(SigElement {
                    name: "TEXCOORD".into(),
                    index: 0,
                    kind: 0,
                    comp: 4,
                    interp: 1,
                    row: Some(0),
                    col: 0,
                    cols: 1,
                    usage: 1,
                    half: false,
                });
                s.outputs.push(target(16, 0));
                let entry = s.entry;
                let hdr = s.m.new_block();
                let latch = s.m.new_block();
                let abort = s.m.new_block();
                let exit = s.m.new_block();
                let (zero, one, lim, col) = (s.m.i32(0), s.m.i32(1), s.m.i32(8), s.m.i8(0));
                let voidt = s.t.void;
                let undef = s.m.undef(s.t.i32);
                let x = s.op(entry, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[zero, zero, col, undef]);
                if mix_real_pred {
                    let real_kill = s.m.cmp(entry, pred::EQ, x, zero);
                    s.m.terminate(entry, Term::CondBr(real_kill, abort, hdr));
                } else {
                    s.m.terminate(entry, Term::Br(hdr));
                }
                let cnt = s.m.phi(hdr, s.t.i32);
                let next = s.m.bin(hdr, Bin::Add, cnt, one);
                let ok = s.m.cmp(hdr, pred::IULT, next, lim);
                if mark_guard {
                    s.m.mark_loop_limit_guard(ok);
                }
                s.m.set_phi(cnt, vec![(zero, entry), (next, latch)]);
                s.m.terminate(hdr, Term::CondBr(ok, latch, abort));
                let done = s.m.cmp(latch, pred::EQ, next, x);
                s.m.terminate(latch, Term::CondBr(done, exit, hdr));
                let t = s.m.bool(true);
                s.op(abort, "discard", Attr::NoUnwind, voidt, 82, &[t]);
                s.m.terminate(abort, Term::Ret);
                s.op(exit, "storeOutput.i32", Attr::NoUnwind, voidt, 5, &[zero, zero, col, next]);
                s.m.terminate(exit, Term::Ret);
                assert!(s.m.verify().is_ok());
                s.prepare_with(true);
                s.flags & flags::EARLY_DEPTH != 0
            };
            assert!(build(true, false), "pure loop-limit abort block must recover EARLY_DEPTH");
            assert!(!build(false, false), "unguarded discard(true); ret must stay late-Z");
            assert!(!build(true, true), "abort block shared with a real kill must stay late-Z");
        }

        #[test]
        fn unordered_writes_and_ordered_views_reject_it() {
            let store = |s: &mut Shader, b: usize, x: V| {
                let h = s.root_uav_handle(0);
                let (zero, undef) = (s.m.i32(0), s.m.undef(s.t.i32));
                let (mask, four) = (s.m.i8(1), s.m.i32(4));
                let voidt = s.t.void;
                s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h, zero, undef, x, x, x, x, mask, four]);
                x
            };
            assert!(!recovered(true, true, |_| {}, store, None), "UAV store");
            let atomic = |s: &mut Shader, b: usize, x: V| {
                let h = s.root_uav_handle(0);
                let (add, zero, undef) = (s.m.i32(0), s.m.i32(0), s.m.undef(s.t.i32));
                let i32t = s.t.i32;
                s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, add, zero, undef, undef, x])
            };
            assert!(!recovered(true, true, |_| {}, atomic, None), "UAV atomic");
            assert!(!recovered(true, true, |s| s.ordered_views = true, |_, _, x| x, None), "ROVs");
            assert!(!recovered(true, true, |s| s.flags |= flags::ROVS, |_, _, x| x, None), "ROV flag");
        }

        #[test]
        fn wave_ops_and_coverage_reject_it() {
            let wave = |s: &mut Shader, b: usize, x: V| {
                let i32t = s.t.i32;
                let lane = s.op(b, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
                s.m.bin(b, Bin::Add, x, lane)
            };
            assert!(!recovered(true, true, |_| {}, wave, None), "wave op");
            let coverage = |s: &mut Shader, b: usize, x: V| {
                let i32t = s.t.i32;
                let c = s.op(b, "coverage.i32", Attr::ReadNone, i32t, 91, &[]);
                s.m.bin(b, Bin::Add, x, c)
            };
            assert!(!recovered(true, true, |_| {}, coverage, None), "input coverage");
        }

        #[test]
        fn depth_stencil_and_coverage_exports_reject_it() {
            for kind in [14u8, 17, 18, 19, 20] {
                assert!(!recovered(true, true, |_| {}, |_, _, x| x, Some(kind)), "output kind {kind}");
            }
            assert!(!recovered(true, true, |s| s.flags |= flags::STENCIL_REF, |_, _, x| x, None), "stencil ref");
        }
    }
}

/// The 64 classified light-gather compute programs (`LARP_JOIN_EDGES`, ported from
/// `JAXE` / `cool_fox` `1e316adbe`), sorted by hash.
const JOIN_EDGE_PROGRAMS: &[u64] = &[
    0x0184869d6e47e5fa,
    0x037ba4fa5aecbf89,
    0x06796b9a23b4a7b1,
    0x0a4eca09cad151c0,
    0x0d6e8ac93ccea91b,
    0x13f18b271bfdaca6,
    0x1ac5f63486c4698b,
    0x20ab5ea44cad8dca,
    0x26cf79a814c4a7c8,
    0x2862e80ae0bfbd1f,
    0x2d1a812e23c2b70f,
    0x2dc1a06791036e46,
    0x481d8caa494c661c,
    0x4a88a9732b2f30c4,
    0x4c97c2ac777ebc3c,
    0x4c9cd93d98b9347f,
    0x4fed4bf6248dbea2,
    0x542917a7b1af4dcd,
    0x5b919f378a79b1a1,
    0x5d31643ffcd84085,
    0x5e197ce95da2d6ad,
    0x6697dff15287e544,
    0x7398df71d31fc190,
    0x756fa3f4e4b4e935,
    0x776d835da5ffa646,
    0x782e8e19cfa21ce1,
    0x7a071f906f98311b,
    0x7c1419b5888b6d38,
    0x84eafa50504bc9ef,
    0x85f8e9aba7fde2a6,
    0x87df99711607dd60,
    0x8a7b68076089f7a8,
    0x8bbcbda6008eaa37,
    0x8d0899ce5fcf72a7,
    0x90f66a7ce8cd6085,
    0x915ed81ea580a276,
    0x919bafe017d59512,
    0x95233550c259a69e,
    0x962a7cfc5520cf4f,
    0x9c15f00bc28065f6,
    0x9c6637ef8c1f1d96,
    0xa76402b7158613cf,
    0xa9983f75e1e974a1,
    0xab8bd5a9904baf76,
    0xb3077d23eaff71b8,
    0xb461734931c923ed,
    0xb4939788e50c1ed7,
    0xb90ad53ea8b086b0,
    0xbba90b2f0ff2eada,
    0xbc6ca78d5425c179,
    0xc33149466b5352ed,
    0xc5c4a7e31b5aa399,
    0xc7feccae4e01e454,
    0xce30cb330ef34306,
    0xd1934235b4c1a802,
    0xdafaedf3b3cf3c09,
    0xdb18772fff8e2c62,
    0xdd1a1a8167ae636e,
    0xdf3aef23e6df0b24,
    0xe5008781a83e9e6d,
    0xe510f34f4e2abadb,
    0xe71c92f2a86c8760,
    0xede59e0c382bd4d9,
    0xfb251bdc3c450bd3,
];

#[cfg(test)]
mod w12d_tests {
    use super::*;

    #[test]
    fn shared_values_only_for_radeon_compute() {
        // Each child gets a fresh `LARP_PLACE_VALUES` switch cache.
        const CHILD: &str = "TEST_PLACE_VALUES";
        if let Ok(mode) = std::env::var(CHILD) {
            let mut compute = Shader::new(false);
            compute.threads = Some([64, 1, 1]);
            for amd in [false, true] {
                let prev_amd = super::super::lower::TEST_HOST_AMD.replace(Some(amd));
                assert_eq!(compute.should_place_shared(), amd && mode == "default");
                assert!(!Shader::new(true).should_place_shared());
                assert!(!Shader::new(false).should_place_shared());
                super::super::lower::TEST_HOST_AMD.set(prev_amd);
            }
            return;
        }
        for mode in ["default", "disabled"] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                "emit::shader::w12d_tests::shared_values_only_for_radeon_compute",
            ])
            .env(CHILD, mode)
            .env_remove("LARP_PLACE_VALUES");
            if mode == "disabled" {
                cmd.env("LARP_PLACE_VALUES", "0");
            }
            let output = cmd.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout} {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    #[test]
    fn force_nonuniform_keeps_nonuniform_flag_when_heap_first_lane_is_off() {
        let prev_rdna2 = super::super::lower::TEST_HOST_RDNA2.replace(Some(true));
        let progs = super::super::lower::heap_nonuniform_programs();
        assert!(progs.contains(&0x3e28_ebd6_128b_d351));
        assert!(progs.contains(&0x3e7c_51f5_a390_d0f0));

        // Simulate `heap_first_lane() == false` (default on non-AMD test thread) while
        // `0x3e7c_51f5_a390_d0f0` forces dynamic heap handles non-uniform.
        let mut s = Shader::new(false);
        s.threads = Some([8, 4, 1]);
        let b = s.entry;
        // Load a uniform dynamic index from user data (so uniformity analysis WOULD strip
        // `NonUniformResourceIndex` if `set_keep_non_uniform` were false).
        let ud = s.user_data_handle();
        s.user_data = 4;
        let zero = s.m.i32(0);
        let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud, zero]);
        let idx = s.m.extract(b, row, 0);
        let h = s.heap_handle_with_amd(b, idx, false, false, (11 | 0x1000, 0), false, true);
        let iu = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, iu, idx, iu, iu, iu, mask, align],
        );
        s.m.terminate(b, super::super::bitcode::Term::Ret);
        let dxil = s.finish();
        super::super::lower::TEST_HOST_RDNA2.set(prev_rdna2);

        if let Some(ir) = super::super::dxc_opt::disassemble_dxil(&dxil) {
            assert!(
                ir.contains("createHandleFromHeap") && ir.contains("i1 false, i1 true)"),
                "expected NonUniformResourceIndex (i1 true) preserved even with heap_first_lane=false:\n{ir}"
            );
        }
    }

    #[test]
    fn uavs_every_stage_set_on_vs_ms_gs_and_omitted_on_ps_cs() {
        let sfi0_flags = |dxil: &[u8]| -> u64 {
            let c = crate::dxbc::Container::parse(dxil).expect("parse DXBC");
            let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
            u64::from_le_bytes(sfi0.data[..8].try_into().unwrap())
        };
        let build_with_root_uav = |pixel: bool, threads: Option<[u32; 3]>, mesh: bool| {
            let mut s = Shader::new(pixel);
            s.threads = threads;
            if mesh {
                s.mesh = Some(Mesh {
                    max_vertices: 3,
                    max_primitives: 1,
                    topology: 2,
                });
            }
            if !pixel && threads.is_none() {
                s.outputs.push(super::super::container::SigElement {
                    name: "SV_Position".into(),
                    index: 0,
                    kind: 3,
                    comp: 9,
                    interp: 0,
                    row: Some(0),
                    col: 0,
                    cols: 4,
                    usage: 0xF,
                    half: false,
                });
            }
            let b = s.entry;
            let h = s.root_uav_handle(0);
            let zero = s.m.i32(0);
            let iu = s.m.undef(s.t.i32);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h, zero, iu, zero, iu, iu, iu, mask, align],
            );
            if !pixel && threads.is_none() {
                let zf = s.m.f32(0);
                for c in 0..4u8 {
                    let col = s.m.i8(c);
                    s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[zero, zero, col, zf]);
                }
            }
            s.m.terminate(b, super::super::bitcode::Term::Ret);
            let mut dxil = s.finish();
            if !mesh
                && let Ok(mut v) = super::super::validator::Validator::load(
                    super::super::validator::Validator::default_path().as_deref(),
                )
            {
                v.validate(&mut dxil).expect("DXIL validation failed");
            }
            dxil
        };
        // VS with root UAV -> sets UAVS_EVERY_STAGE (SFI0 |= 0x4) and validates via dxil.dll.
        let vs = build_with_root_uav(false, None, false);
        assert_ne!(sfi0_flags(&vs) & 0x4, 0, "VS with root UAV must set SFI0 0x4");
        // MS with root UAV -> sets UAVS_EVERY_STAGE (SFI0 |= 0x4).
        let ms = build_with_root_uav(false, Some([32, 1, 1]), true);
        assert_ne!(sfi0_flags(&ms) & 0x4, 0, "MS with root UAV must set SFI0 0x4");
        // CS with root UAV -> must NOT set UAVS_EVERY_STAGE.
        let cs = build_with_root_uav(false, Some([1, 1, 1]), false);
        assert_eq!(sfi0_flags(&cs) & 0x4, 0, "CS with root UAV must not set SFI0 0x4");
        // PS with root UAV -> must NOT set UAVS_EVERY_STAGE.
        let ps = build_with_root_uav(true, None, false);
        assert_eq!(sfi0_flags(&ps) & 0x4, 0, "PS with root UAV must not set SFI0 0x4");
    }
}

#[cfg(test)]
mod wave64_min_lanes_gate {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use super::super::bitcode::{Bin, Term};
    use super::super::by_hash::{Rule, tune_table};
    use super::super::dxc_opt::{self, DxcOptMode};
    use super::super::lower::TEST_HOST_WAVE32;
    use super::super::validator::Validator;
    use crate::dxbc::{Container, FourCC, u32_at};

    const WHOLE: &[(u64, Rule)] = include!("by_hash/whole.rs");

    struct HostWaveGuard(Option<bool>);
    impl Drop for HostWaveGuard {
        fn drop(&mut self) {
            TEST_HOST_WAVE32.set(self.0);
        }
    }

    fn build_wave64_cs(sm_minor: u32, threads: [u32; 3], use_extra_srv_space4: bool) -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some(threads);
        s.wave_size = Some(64);
        s.min_sm_minor = sm_minor;
        let b = s.entry;
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
        let lane = s.op(b, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
        let val = s.m.bin(b, Bin::Add, tid, lane);
        let h_srv = if use_extra_srv_space4 {
            let h0 = s.raw_srv_handle_in_space(4, 0);
            let h1 = s.raw_srv_handle_in_space(4, 0);
            assert_eq!(h0, h1, "raw_srv_handle_in_space(4, 0) must deduplicate");
            h0
        } else {
            s.root_srv_handle(0)
        };
        let undef = s.m.undef(i32t);
        let two = s.m.i32(2);
        let byte_off = s.m.bin(b, Bin::Shl, tid, two);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let ld = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h_srv, byte_off, undef, mask, align]);
        let loaded = s.m.extract(b, ld, 0);
        let out = s.m.bin(b, Bin::Add, val, loaded);
        let h_uav = s.root_uav_handle(0);
        let voidt = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            voidt,
            140,
            &[h_uav, byte_off, undef, out, undef, undef, undef, mask, align],
        );
        s.m.terminate(b, Term::Ret);
        s
    }

    fn parse_psv_wave_and_bindings(dxil: &[u8]) -> (u32, u32, u8, [u32; 3], Vec<(u8, u32, u32)>) {
        let c = Container::parse(dxil).expect("parse DXBC");
        let psv = c.part(FourCC(*b"PSV0")).expect("PSV0").data;
        let info_sz = u32_at(psv, 0).expect("PSV0 info_sz") as usize;
        assert!(info_sz >= 48 && 4 + info_sz <= psv.len(), "PSV0 info size {info_sz} invalid");
        let info = &psv[4..4 + info_sz];
        let min_wave = u32_at(info, 16).expect("PSV0 min_wave");
        let max_wave = u32_at(info, 20).expect("PSV0 max_wave");
        let stage = info[24];
        let threads = [
            u32_at(info, 36).expect("tx"),
            u32_at(info, 40).expect("ty"),
            u32_at(info, 44).expect("tz"),
        ];
        let mut pos = 4 + info_sz;
        let res_cnt = u32_at(psv, pos).expect("PSV0 res_cnt") as usize;
        pos += 4;
        let mut bindings = Vec::with_capacity(res_cnt);
        if res_cnt > 0 {
            let res_sz = u32_at(psv, pos).expect("PSV0 res_sz") as usize;
            pos += 4;
            for i in 0..res_cnt {
                let b = &psv[pos + i * res_sz..pos + (i + 1) * res_sz];
                let kind = u32_at(b, 0).expect("res kind") as u8;
                let space = u32_at(b, 4).expect("res space");
                let lower = u32_at(b, 8).expect("res lower");
                bindings.push((kind, space, lower));
            }
        }
        (min_wave, max_wave, stage, threads, bindings)
    }

    fn parse_md_i32_list(body: &str) -> Vec<u32> {
        body.split(',')
            .filter_map(|tok| tok.trim().strip_prefix("i32 ").and_then(|n| n.trim().parse::<u32>().ok()))
            .collect()
    }

    fn parse_entry_props(ir: &str) -> HashMap<u32, Vec<u32>> {
        let mut nodes = HashMap::new();
        for line in ir.lines() {
            let line = line.trim();
            if !line.starts_with('!') {
                continue;
            }
            if let Some((lhs, rhs)) = line.split_once(" = ")
                && let Some(body) = rhs.strip_prefix("!{").and_then(|s| s.strip_suffix('}'))
            {
                nodes.insert(lhs.to_string(), body.to_string());
            }
        }
        let ep_ref = nodes
            .get("!dx.entryPoints")
            .expect("!dx.entryPoints missing")
            .trim()
            .to_string();
        let ep_node = nodes.get(&ep_ref).expect("entry point node missing");
        let ep_elems: Vec<&str> = ep_node.split(',').map(str::trim).collect();
        assert!(ep_elems.len() >= 5, "entry point node malformed: {ep_node}");
        let props_ref = ep_elems[4];
        assert!(props_ref.starts_with('!'), "entry properties node missing: {ep_node}");
        let props_body = nodes.get(props_ref).expect("props node body missing");
        let tokens: Vec<&str> = props_body.split(',').map(str::trim).collect();
        assert_eq!(tokens.len() % 2, 0, "entry props must be tag/value pairs: {props_body}");
        let mut out = HashMap::new();
        for pair in tokens.chunks_exact(2) {
            if let Some(tag) = pair[0].strip_prefix("i32 ").and_then(|s| s.trim().parse::<u32>().ok()) {
                let vals = if let Some(body) = nodes.get(pair[1]) {
                    parse_md_i32_list(body)
                } else {
                    parse_md_i32_list(pair[1])
                };
                out.insert(tag, vals);
            }
        }
        out
    }

    #[test]
    fn sm66_67_emit_wave_size_tag_11_with_64_lanes() {
        let _wave64 = HostWaveGuard(TEST_HOST_WAVE32.replace(Some(false)));
        assert_eq!(super::super::lower::host_max_wave(), 64);
        assert!(!super::super::lower::host_uses_wave32());
        let mut validator = Validator::load(Validator::default_path().as_deref()).ok();
        for sm_minor in [6u32, 7] {
            for threads in [[64u32, 1, 1], [8, 8, 1]] {
                let s = build_wave64_cs(sm_minor, threads, false);
                assert_eq!(s.effective_sm_minor(), sm_minor);
                assert_eq!(s.host_threads(), Some([64, 1, 1]));
                let mut dxil = dxc_opt::with_rust_dxc_opt(true, || {
                    dxc_opt::with_rust_finalize(true, || s.finish())
                });
                let (min_w, max_w, stage, psv_threads, _) = parse_psv_wave_and_bindings(&dxil);
                assert_eq!(stage, 5, "SM 6.{sm_minor} expected compute stage");
                assert_eq!(psv_threads, [64, 1, 1]);
                assert_eq!((min_w, max_w), (64, 64), "SM 6.{sm_minor} PSV0 wave lanes must be 64");
                assert!(min_w >= 64, "SM 6.{sm_minor} min_wave_lanes regressed below 64: {min_w}");
                if let Some(ir) = dxc_opt::disassemble_dxil(&dxil) {
                    let props = parse_entry_props(&ir);
                    assert_eq!(
                        props.get(&11),
                        Some(&vec![64]),
                        "SM 6.{sm_minor} must emit kDxilWaveSizeTag (11) = {{64}}, got {props:?}"
                    );
                    assert!(
                        !props.contains_key(&23),
                        "SM 6.{sm_minor} must not emit kDxilWaveRangeTag (23), got {props:?}"
                    );
                }
                if let Some(v) = validator.as_mut() {
                    v.validate(&mut dxil).unwrap_or_else(|e| {
                        panic!("SM 6.{sm_minor} Wave64 ({threads:?}) failed dxil.dll validation: {e}")
                    });
                }
            }
        }
    }

    #[test]
    fn sm68_69_emit_wave_range_tag_23_with_64_64_0() {
        let _wave64 = HostWaveGuard(TEST_HOST_WAVE32.replace(Some(false)));
        let mut validator = Validator::load(Validator::default_path().as_deref()).ok();
        for sm_minor in [8u32, 9] {
            for threads in [[64u32, 1, 1], [8, 8, 1]] {
                let s = build_wave64_cs(sm_minor, threads, false);
                assert_eq!(s.effective_sm_minor(), sm_minor);
                assert_eq!(s.host_threads(), Some([64, 1, 1]));
                let mut dxil = dxc_opt::with_rust_dxc_opt(true, || {
                    dxc_opt::with_rust_finalize(true, || s.finish())
                });
                let (min_w, max_w, stage, psv_threads, _) = parse_psv_wave_and_bindings(&dxil);
                assert_eq!(stage, 5, "SM 6.{sm_minor} expected compute stage");
                assert_eq!(psv_threads, [64, 1, 1]);
                assert_eq!((min_w, max_w), (64, 64), "SM 6.{sm_minor} PSV0 wave lanes must be 64");
                assert!(min_w >= 64, "SM 6.{sm_minor} min_wave_lanes regressed below 64: {min_w}");
                if let Some(ir) = dxc_opt::disassemble_dxil(&dxil) {
                    let props = parse_entry_props(&ir);
                    assert_eq!(
                        props.get(&23),
                        Some(&vec![64, 64, 0]),
                        "SM 6.{sm_minor} must emit kDxilWaveRangeTag (23) = {{64, 64, 0}}, got {props:?}"
                    );
                    assert!(
                        !props.contains_key(&11),
                        "SM 6.{sm_minor} must not emit kDxilWaveSizeTag (11), got {props:?}"
                    );
                }
                if let Some(v) = validator.as_mut() {
                    v.validate(&mut dxil).unwrap_or_else(|e| {
                        panic!("SM 6.{sm_minor} Wave64 ({threads:?}) failed dxil.dll validation: {e}")
                    });
                }
            }
        }
    }

    #[test]
    fn by_hash_wave_wide_and_lane_pairs_never_regress_to_wave32_on_wave64_host() {
        let _wave64 = HostWaveGuard(TEST_HOST_WAVE32.replace(Some(false)));
        assert_eq!(super::super::lower::host_max_wave(), 64);
        assert!(!super::super::lower::host_uses_wave32());

        let mut seen = HashSet::new();
        let mut wave_wide = 0usize;
        let mut wave_wide_made = 0usize;
        let mut lane_pairs = 0usize;
        for &(hash, rule) in WHOLE {
            assert!(seen.insert(hash), "duplicate hash {hash:#018x} in by_hash/whole.rs");
            match rule {
                Rule::WaveWide => wave_wide += 1,
                Rule::WaveWideMade => wave_wide_made += 1,
                Rule::LanePairs => lane_pairs += 1,
                Rule::ConsoleBranches | Rule::LocalWaves => continue,
            }
            // No tune_table override may downgrade a WaveWide / WaveWideMade / LanePairs shader.
            if let Some(wm) = tune_table::tune_for(hash).and_then(|tv| tv.wave_mode) {
                assert!(
                    matches!(
                        wm,
                        tune_table::WaveMode::WaveWide
                            | tune_table::WaveMode::WaveWideMade
                            | tune_table::WaveMode::LanePairs
                    ),
                    "tune_table downgraded Wave64 rule {rule:?} on {hash:#018x} to {wm:?}"
                );
            }
        }
        assert!(wave_wide > 0 && wave_wide_made > 0 && lane_pairs > 0);
        // NVIDIA-special-cased shadow cascade hash must likewise remain Wave64-safe.
        let nv_cascade = 0x922e_1d0e_e1e1_9a85u64;
        if let Some(wm) = tune_table::tune_for(nv_cascade).and_then(|tv| tv.wave_mode) {
            assert_ne!(wm, tune_table::WaveMode::LocalWaves, "NVIDIA cascade must not downgrade");
        }
        // `pair_lanes` must reject shaders that are not already 64-lane compute waves.
        let mut s32 = Shader::new(false);
        s32.threads = Some([64, 1, 1]);
        s32.wave_size = Some(32);
        assert!(s32.pair_lanes(0).is_err(), "pair_lanes must reject non-Wave64 shaders");
    }

    #[test]
    fn rust_finalize_emits_valid_sfi0_psv0_and_extra_srv_space4_without_dxc() {
        // Pure-Rust finalization is unconditional post-NS3-5.1 (zero `dxcompiler.dll` fallback).
        assert!(!dxc_opt::enabled());
        assert!(!dxc_opt::active());
        for used_remat in [false, true] {
            let mode = dxc_opt::select_mode(used_remat);
            let expected = if used_remat {
                DxcOptMode::SkipPostRemat
            } else {
                DxcOptMode::RustFinalize
            };
            assert_eq!(mode, expected);
            assert!(mode.pass_names().is_empty());
        }

        let before = dxc_opt::finalize_stats();
        let mut s = build_wave64_cs(6, [64, 1, 1], true);
        let _dead_cbv = s.root_cbv_handle(2);
        let mut dxil = dxc_opt::with_rust_dxc_opt(true, || {
            dxc_opt::with_rust_finalize(true, || s.finish())
        });
        let after = dxc_opt::finalize_stats();
        assert!(after.0 > before.0, "rust_finalized must increment ({} -> {})", before.0, after.0);
        assert_eq!(after.1, before.1, "dxc_fallback must stay 0");

        let c = Container::parse(&dxil).expect("parse DXBC");
        let sfi0 = c.part(FourCC(*b"SFI0")).expect("SFI0 missing").data;
        assert_eq!(sfi0.len(), 8, "SFI0 must be 8 bytes");
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x4000, 0, "SFI0 must report WAVE_OPS (0x4000), got {features:#x}");

        let (min_w, max_w, stage, threads, bindings) = parse_psv_wave_and_bindings(&dxil);
        assert_eq!((min_w, max_w, stage, threads), (64, 64, 5, [64, 1, 1]));
        assert!(
            bindings.contains(&(4, 4, 0)),
            "PSV0 must include raw_srv_handle_in_space(4, 0) as (kind=4, space=4, reg=0), got {bindings:?}"
        );
        assert!(
            !bindings.iter().any(|&(kind, _, reg)| kind == 1 && reg == 2),
            "dead CBV b2 must be pruned by rust_dxil_finalize, got {bindings:?}"
        );

        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut dxil)
                .expect("RustFinalize Wave64 shader with t0,space4 failed dxil.dll validation");
        }
    }

    fn build_corner_test_vs(corner_mesh: bool) -> (Shader, V) {
        let mut s = Shader::new(false);
        s.corner_mesh = corner_mesh;
        s.inputs = vec![SigElement {
            name: "SV_VertexID".into(),
            index: 0,
            kind: 1,
            comp: 5,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        }];
        s.outputs = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        let e = s.entry;
        let (zero, col0, undef) = (s.m.i32(0), s.m.i8(0), s.m.undef(s.t.i32));
        let vid = s.op(e, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[zero, zero, col0, undef]);
        (s, vid)
    }

    fn store_pos_x_and_ret(s: &mut Shader, block: usize, x_i32: V) {
        let xf = s.m.cast(block, super::super::bitcode::Cast::UiToFp, x_i32, s.t.f32);
        let (zero, fzero, fone) = (s.m.i32(0), s.m.f32(0), s.m.f32(1.0_f32.to_bits()));
        for (col, val) in [xf, fzero, fzero, fone].into_iter().enumerate() {
            let col_v = s.m.i8(col as u8);
            s.op(block, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[zero, zero, col_v, val]);
        }
        s.m.terminate(block, Term::Ret);
    }

    #[test]
    fn corner_mesh_retains_jumps_without_affecting_native_vs() {
        use super::super::bitcode::{opt, pred};
        let build_with_empty_fwd = |corner_mesh: bool| {
            let (mut s, vid) = build_corner_test_vs(corner_mesh);
            let e = s.entry;
            let (zero, one, two) = (s.m.i32(0), s.m.i32(1), s.m.i32(2));
            let cond = s.m.cmp(e, pred::IUGT, vid, one);
            let fwd = s.m.new_block();
            let alt = s.m.new_block();
            let join = s.m.new_block();
            s.m.terminate(e, Term::CondBr(cond, fwd, alt));
            // Empty jump-only forwarding block on a multi-pred join (`join`).
            s.m.terminate(fwd, Term::Br(join));
            // Store inside `alt` prevents diamond-to-select folding, isolating `forward()`.
            let alt_val = s.m.bin(alt, Bin::Add, vid, two);
            let alt_f = s.m.cast(alt, super::super::bitcode::Cast::UiToFp, alt_val, s.t.f32);
            let col1 = s.m.i8(1);
            s.op(alt, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[zero, zero, col1, alt_f]);
            s.m.terminate(alt, Term::Br(join));
            let phi = s.m.phi(join, s.t.i32);
            s.m.set_phi(phi, vec![(vid, fwd), (alt_val, alt)]);
            let xf = s.m.cast(join, super::super::bitcode::Cast::UiToFp, phi, s.t.f32);
            let (fzero, fone) = (s.m.f32(0), s.m.f32(1.0_f32.to_bits()));
            for (col, val) in [(0u8, xf), (2u8, fzero), (3u8, fone)] {
                let col_v = s.m.i8(col);
                s.op(join, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[zero, zero, col_v, val]);
            }
            s.m.terminate(join, Term::Ret);
            s
        };

        let native_vs = build_with_empty_fwd(false);
        assert_eq!(
            native_vs.prepare_passes(false) & opt::JUMPS,
            0,
            "corner_mesh=false non-compute VS must still omit JUMPS"
        );
        let corner_vs = build_with_empty_fwd(true);
        assert_ne!(
            corner_vs.prepare_passes(false) & opt::JUMPS,
            0,
            "corner_mesh=true VS must retain JUMPS"
        );

        let mut native_dxil = native_vs.finish();
        let mut corner_dxil = corner_vs.finish();
        if let (Some(native_ir), Some(corner_ir)) = (
            dxc_opt::disassemble_dxil(&native_dxil),
            dxc_opt::disassemble_dxil(&corner_dxil),
        ) {
            let count_labels = |ir: &str| {
                let Some(start) = ir.find("define void @main()") else {
                    return 0usize;
                };
                ir[start..].lines().filter(|l| l.starts_with("; <label>:")).count()
            };
            assert!(
                count_labels(&corner_ir) < count_labels(&native_ir),
                "JUMPS must collapse empty forwarding block on corner_mesh:\nnative:\n{native_ir}\ncorner:\n{corner_ir}"
            );
            assert!(
                corner_ir.contains("phi i32"),
                "PHI node must survive forwarding on corner_mesh:\n{corner_ir}"
            );
        }
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut native_dxil).expect("native VS failed dxil.dll validation");
            v.validate(&mut corner_dxil).expect("corner_mesh VS failed dxil.dll validation");
        }
    }

    #[test]
    fn post_dce_wave_ops_tracks_surviving_ops_only() {
        use super::super::bitcode::pred;
        // 1. Dead wave op eliminated by DCE -> `used_wave_ops() == false`, `finish_stage` succeeds.
        let (mut dead, vid) = build_corner_test_vs(true);
        let e = dead.entry;
        dead.flags |= flags::WAVE_OPS;
        let _dead_wave = dead.op(e, "waveReadLaneFirst.i32", Attr::ReadNone, dead.t.i32, 118, &[vid]);
        store_pos_x_and_ret(&mut dead, e, vid);
        let (ud, sum) = dead.prepare();
        assert!(!dead.used_wave_ops(), "dead wave op must not mark post_dce_wave_ops");
        assert!(!dead.post_dce_wave_ops);
        assert_eq!(dead.flags & flags::WAVE_OPS, 0, "dead WAVE_OPS flag must be cleared");
        let mut dead_dxil = dead.serialize(ud, sum);
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut dead_dxil).expect("corner VS with eliminated wave op failed validation");
        }

        // 2. Live wave op surviving DCE -> `used_wave_ops() == true`, `finish_stage` rejects.
        let (mut live, vid) = build_corner_test_vs(true);
        let e = live.entry;
        live.flags |= flags::WAVE_OPS;
        let w = live.op(e, "waveReadLaneFirst.i32", Attr::ReadNone, live.t.i32, 118, &[vid]);
        store_pos_x_and_ret(&mut live, e, w);
        let _ = live.prepare();
        assert!(live.used_wave_ops(), "live wave op must mark post_dce_wave_ops");
        assert!(live.post_dce_wave_ops);
        assert_ne!(live.flags & flags::WAVE_OPS, 0);

        let (mut live_stage, vid) = build_corner_test_vs(true);
        let e = live_stage.entry;
        live_stage.flags |= flags::WAVE_OPS;
        let w = live_stage.op(e, "waveReadLaneFirst.i32", Attr::ReadNone, live_stage.t.i32, 118, &[vid]);
        store_pos_x_and_ret(&mut live_stage, e, w);
        assert_eq!(
            live_stage.finish_stage(),
            Err("wave ops in MeshCorner shader"),
            "finish_stage must reject surviving post-DCE wave ops in corner_mesh"
        );

        // 3. Heavy select cone gated by `skip_gates` (`dx.op.waveAnyTrue`) on a console-wave-free
        //    `corner_mesh` VS must NOT trigger `post_dce_wave_ops`, while still declaring WAVE_OPS.
        let (mut gated, vid) = build_corner_test_vs(true);
        let e = gated.entry;
        let i32t = gated.t.i32;
        let res_i32 = gated.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let (one, four, mask1, undef) = (gated.m.i32(1), gated.m.i32(4), gated.m.i8(1), gated.m.undef(i32t));
        let cond = gated.m.cmp(e, pred::IUGT, vid, one);
        let mut acc = gated.m.i32(0);
        // Distinct SRV handles prevent `LOADS`/`WIDE` from coalescing the cone below `LEAST_WEIGHT` (24).
        for k in 0..7u8 {
            let h_srv = gated.root_srv_handle(k);
            let k256 = gated.m.i32(u32::from(k) * 256);
            let off = gated.m.bin(e, Bin::Add, vid, k256);
            let ld = gated.op(e, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h_srv, off, undef, mask1, four]);
            let x = gated.m.extract(e, ld, 0);
            acc = gated.m.bin(e, Bin::Add, acc, x);
        }
        let sel = gated.m.select(e, cond, acc, vid);
        store_pos_x_and_ret(&mut gated, e, sel);
        let (ud, sum) = gated.prepare();
        assert!(!gated.used_wave_ops(), "skip_gates waveAnyTrue must not false-reject corner_mesh");
        if super::super::skip_gates_enabled() {
            assert_ne!(
                gated.flags & flags::WAVE_OPS,
                0,
                "DXIL flags must still declare WAVE_OPS when skip_gates emits waveAnyTrue"
            );
        }
        let mut gated_dxil = gated.serialize(ud, sum);
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut gated_dxil).expect("skip_gates corner VS failed validation");
        }
    }

    #[test]
    fn mesh_psv0_zeroes_unused_lds_and_preserves_live_lds() {
        use crate::dxbc::{Container, FourCC};

        fn psv0_mesh_shared_bytes(dxil: &[u8]) -> u32 {
            let c = Container::parse(dxil).expect("parse DXBC");
            let psv = c.part(FourCC::PSV0).expect("PSV0").data;
            assert_eq!(psv.get(28), Some(&13), "expected mesh stage in PSV0");
            u32::from_le_bytes(psv[4..8].try_into().unwrap())
        }

        fn build_mesh(lds_dwords: u32, mode: u8) -> Vec<u8> {
            let mut s = Shader::new(false);
            s.threads = Some([32, 1, 1]);
            s.mesh = Some(Mesh {
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
            });
            s.outputs.push(SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            });
            s.lds_dwords = lds_dwords;
            let b = s.entry;
            let voidt = s.t.void;
            let i32t = s.t.i32;
            let three = s.m.i32(3);
            let one = s.m.i32(1);
            let zero = s.m.i32(0);
            let c0 = s.m.i8(0);
            let f_one = s.m.f32(1.0f32.to_bits());
            s.op(b, "setMeshOutputCounts", Attr::NoUnwind, voidt, 168, &[three, one]);
            let mut pos_w = f_one;
            match mode {
                // mode 0: lds_dwords > 0, never materialized.
                0 => {}
                // mode 1: @lds materialized with dead store only (pruned by rust_dxil_finalize).
                1 => {
                    let lds = s.lds();
                    let p0 = s.m.element(b, lds, zero);
                    s.m.store(b, p0, one);
                }
                // mode 2: @lds live (store + barrier + load feeds SV_Position.w).
                2 => {
                    let lds = s.lds();
                    let p0 = s.m.element(b, lds, zero);
                    s.m.store(b, p0, one);
                    let bm = s.m.i32(9);
                    s.op(b, "barrier", Attr::NoDuplicate, voidt, 80, &[bm]);
                    let loaded = s.m.load(b, p0);
                    pos_w = s.m.cast(b, super::super::bitcode::Cast::SiToFp, loaded, s.t.f32);
                }
                _ => unreachable!(),
            }
            for col in 0..4u8 {
                let c = s.m.i8(col);
                let val = if col == 3 { pos_w } else { f_one };
                s.op(
                    b,
                    "storeVertexOutput.f32",
                    Attr::NoUnwind,
                    voidt,
                    171,
                    &[zero, zero, c, val, zero],
                );
            }
            let two = s.m.i32(2);
            s.op(b, "emitIndices", Attr::NoUnwind, voidt, 169, &[zero, zero, one, two]);
            let _ = (i32t, c0);
            s.m.terminate(b, super::super::bitcode::Term::Ret);
            s.finish()
        }

        let before = super::super::dxc_opt::tls_phase4_stats();

        // 1. lds_dwords = 16, @lds never materialized -> PSV0 shared bytes = 0, zeroed += 1.
        let mut ms_unmat = build_mesh(16, 0);
        assert_eq!(psv0_mesh_shared_bytes(&ms_unmat), 0);
        assert_eq!(
            super::super::dxc_opt::tls_phase4_stats().mesh_lds_psv0_zeroed,
            before.mesh_lds_psv0_zeroed + 1
        );
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut ms_unmat).expect("mesh with unmaterialized LDS failed validation");
        }

        // 2. lds_dwords = 64, dead store to @lds pruned -> PSV0 shared bytes = 0, zeroed += 2.
        let mut ms_dead = build_mesh(64, 1);
        assert_eq!(psv0_mesh_shared_bytes(&ms_dead), 0);
        assert_eq!(
            super::super::dxc_opt::tls_phase4_stats().mesh_lds_psv0_zeroed,
            before.mesh_lds_psv0_zeroed + 2
        );
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut ms_dead).expect("mesh with dead LDS failed validation");
        }

        // 3. lds_dwords = 64, live LDS load/store -> PSV0 shared bytes = 256, zeroed unchanged.
        let mut ms_live = build_mesh(64, 2);
        assert_eq!(psv0_mesh_shared_bytes(&ms_live), 256);
        assert_eq!(
            super::super::dxc_opt::tls_phase4_stats().mesh_lds_psv0_zeroed,
            before.mesh_lds_psv0_zeroed + 2
        );
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut ms_live).expect("mesh with live LDS failed validation");
        }

        // 4. Compute shader with dead @lds -> zero addrspace(3) globals in finalized bitcode.
        let mut cs = Shader::new(false);
        cs.threads = Some([64, 1, 1]);
        cs.lds_dwords = 32;
        let lds = cs.lds();
        let z = cs.m.i32(0);
        let p = cs.m.element(cs.entry, lds, z);
        cs.m.store(cs.entry, p, z);
        let h_uav = cs.root_uav_handle(0);
        let u = cs.m.undef(cs.t.i32);
        let m1 = cs.m.i8(1);
        let four = cs.m.i32(4);
        let voidt = cs.t.void;
        cs.op(
            cs.entry,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            voidt,
            140,
            &[h_uav, z, u, z, u, u, u, m1, four],
        );
        cs.m.terminate(cs.entry, super::super::bitcode::Term::Ret);
        let cs_dxil = cs.finish();
        let c_cs = Container::parse(&cs_dxil).expect("parse CS DXBC");
        let dxil_part = c_cs.part(FourCC::DXIL).expect("DXIL").data;
        assert_eq!(container::bitcode_live_lds_bytes(&dxil_part[24..]), Some(0));
    }

    #[test]
    fn preserve_strict_outputs_survives_clear_and_prepare() {
        let make_el = |name: &str, kind: u8, row: u32, cols: u8| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 4,
            row: Some(row),
            col: 0,
            cols,
            usage: (1u8 << cols) - 1,
            half: false,
        };
        let build = |preserve: bool| -> (Shader, usize, usize) {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.inputs = vec![make_el("TEXCOORD", 16, 0, 3)];
            s.outputs = vec![
                make_el("SV_Position", 3, 0, 4),
                make_el("TEXCOORD", 16, 1, 4),
                make_el("SV_ClipDistance", 4, 2, 1),
            ];
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let c0 = s.m.i8(0);
            let c1 = s.m.i8(1);
            let c2 = s.m.i8(2);
            let undef = s.m.undef(s.t.i32);
            let a = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &[k0, k0, c0, undef]);
            let x = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &[k0, k0, c1, undef]);
            let c = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &[k0, k0, c2, undef]);
            let pos_add = s.m.bin(b, Bin::Add, a, x);
            let tex_add = s.m.bin(b, Bin::Add, x, c);
            let voidt = s.t.void;
            s.op(b, "storeOutput.f32", Attr::NoUnwind, voidt, 5, &[k0, k0, c0, pos_add]);
            s.op(b, "storeOutput.f32", Attr::NoUnwind, voidt, 5, &[k1, k0, c0, tex_add]);
            s.m.terminate(b, Term::Ret);
            if preserve {
                s.preserve_strict_outputs();
            }
            s.outputs.clear();
            s.prims.clear();
            s.prepare_with(false);
            let V::Inst(pos_id) = pos_add else {
                panic!("pos_add unexpectedly folded");
            };
            let V::Inst(tex_id) = tex_add else {
                panic!("tex_add unexpectedly folded");
            };
            (s, pos_id as usize, tex_id as usize)
        };

        let (kept, pos_id, tex_id) = build(true);
        assert_eq!(kept.strict_outputs_saved, Some(vec![0, 2]));
        let kept_precise = kept.m.precise_fp_insts();
        assert!(kept_precise.get(pos_id).copied().unwrap_or(false));
        assert!(!kept_precise.get(tex_id).copied().unwrap_or(false));

        let (dropped, _, _) = build(false);
        assert!(dropped.strict_outputs_saved.is_none());
        assert!(dropped.m.precise_fp_insts().is_empty());
    }
}
