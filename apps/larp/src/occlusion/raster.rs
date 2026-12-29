//! A software occlusion rasterizer for AVX-512.
//!
//! A game draws simple occluder meshes on the CPU into a small depth buffer and tests objects against it. [`mesh`]
//! turns a mesh into triangle records, sorted into lists by the tile of the buffer they may touch; [`raster_small`] and
//! [`raster_large`] draw a tile's lists into its part of the buffer. The game's own functions are replaced while it
//! runs, so the layouts in memory, the calling convention and every bit of the results are fixed. In particular, the
//! order of the terms of a sum and which of them are fused must stay as they are here.
//!
//! # The depth buffer
//!
//! x and y count *cells* of 2 x 2 samples. A tile is 32 x 24 cells, and the buffer 4 x 3 tiles. The samples of a cell
//! stand at (0, 0), (0.5, 0), (0, 0.5) and (0.5, 0.5) and are adjacent in memory in that order, so a tile is 24 rows of
//! 128 floats, and a 512-bit vector holds four cells of one row. Larger is nearer, and the buffer keeps the maximum.
//!
//! # A triangle record
//!
//! 16 floats, one 512-bit vector: `C[4]`, `A[4]`, `B[4]`, `(min_x, max_x, min_y, max_y)`. Lanes 0 to 2 of `A`, `B` and
//! `C` are the edges: a sample at (x, y) is inside one when `B * x - A * y < C`. Lane 3 is the depth plane: the depth
//! there is `C - B * x + A * y`. Rasterizing splits these into `E`, which depends on the column of the cell, and `T`,
//! which depends on its row and on the sample within the cell: inside is `T < E`, and the depth is `E - T`.
//!
//! # The `Graph`
//!
//! One block of memory, whose offsets are in [`graph`]. It is aligned to 4 bytes only.
//!
//! # NaN
//!
//! `_mm512_min_ps` and `_mm512_max_ps` give their second operand when either is NaN, and the ordered compares used
//! throughout are then false. The order of operands matters wherever a vertex with `w = 0` may lead.

// The loops here run over edges, lanes and tiles, whose number picks from several arrays at once.
#![allow(clippy::needless_range_loop)]

use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

/// Byte offsets in a `Graph`.
pub mod graph {
    /// `i32[12]`: the entries at the start of each tile's list, its large triangles. Grows up.
    pub const LARGE_COUNT: usize = 0x00;
    /// `i32[12]`: the next free entry at the end of each tile's list, which holds its small triangles. Grows down.
    pub const SMALL_NEXT: usize = 0x30;
    /// `f32[4][4]`, by rows.
    pub const MATRIX: usize = 0x60;
    pub const Z_SCALE: usize = 0xcc;
    pub const Z_LIMIT: usize = 0xf0;
    /// `u32`: bits 0 to 2 turn on the three rejections of tiny triangles.
    pub const FLAGS: usize = 0xf4;
    /// `i32`: the records written so far.
    pub const TRI_COUNT: usize = 0xf8;
    /// `u16[0x700]` a tile: numbers of triangle records.
    pub const LISTS: usize = 0xfc;
    /// Bytes from one tile's list to the next.
    pub const LIST_SIZE: usize = 0xe00;
    /// The triangle records, 64 bytes each.
    pub const RECORDS: usize = 0xa900;
    /// Pointer to the first scratch buffer of points, for triangles that cross an edge of the view.
    pub const CLIP_A: usize = 0x26900;
    /// Pointer to the second, of the same size.
    pub const CLIP_B: usize = 0x26908;
    /// `f32[4]`, added to the projected points of clipped meshes.
    pub const OFFSET: usize = 0x26910;
}

/// Records a graph has room for.
const MAX_TRIANGLES: i32 = 0x700;
/// Indices are bytes.
const MAX_VERTICES: usize = 256;
/// Points already queued for the cutters above which a triangle is no longer added.
const MAX_QUEUED: i32 = 0x2f4;

/// Cuts triangles (three points each) by a plane: `cut(src, points, dst, plane)` gives the points written to `dst`.
pub type Cut =
    unsafe extern "win64" fn(*const [f32; 4], i32, *mut [f32; 4], *const [f32; 4]) -> i32;

static CUTTERS: OnceLock<[Cut; 5]> = OnceLock::new();

/// Sets the game's functions that cut triangles by the planes of the view: near (outcode bit 16), left (1), right (2),
/// top (4) and bottom (8). Only the first call counts. It must come before the first clipped mesh is drawn.
pub fn set_cutters(cutters: [Cut; 5]) {
    let _ = CUTTERS.set(cutters);
}

/// Whether this processor can run the AVX-512 functions below.
pub fn supported() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("fma")
}

/// Whether this processor can run the bit-exact AVX2+FMA occlusion tier.
pub fn supported_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Widest SIMD occlusion tier supported by the current CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Avx512,
    Avx2Fma,
}

/// Selects the widest supported SIMD tier (`avx512 -> avx2+fma -> None`).
pub fn detect_tier() -> Option<Tier> {
    if supported() {
        Some(Tier::Avx512)
    } else if supported_avx2() {
        Some(Tier::Avx2Fma)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Pieces shared by the functions
// ---------------------------------------------------------------------------------------------------------------------

/// The bits set in a byte. `popcnt` is not among the instructions these functions may need.
static BITS: [u8; 256] = {
    let mut bits = [0; 256];
    let mut i = 1;
    while i < 256 {
        bits[i] = bits[i / 2] + (i % 2) as u8;
        i += 1;
    }
    bits
};

#[inline(always)]
fn count_bits(mask: u16) -> usize {
    BITS[(mask & 0xff) as usize] as usize + BITS[(mask >> 8) as usize] as usize
}

/// The low `n` bits.
#[inline(always)]
fn low_bits(n: usize) -> u64 {
    if n >= 64 { !0 } else { (1 << n) - 1 }
}

#[inline(always)]
unsafe fn read<T>(base: *const u8, offset: usize) -> T {
    unsafe { base.add(offset).cast::<T>().read_unaligned() }
}

/// The reciprocal: the 12-bit estimate of `rcpps` and two Newton steps. AVX-512's own estimate has another table and
/// would give other bits, so the estimate is made in two halves.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn reciprocal(x: __m512) -> __m512 {
    let low = _mm256_rcp_ps(_mm512_castps512_ps256(x));
    let high = _mm256_rcp_ps(_mm512_extractf32x8_ps::<1>(x));
    let mut r = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(low), high);
    for _ in 0..2 {
        let error = _mm512_fmsub_ps(r, x, _mm512_set1_ps(1.0));
        r = _mm512_fnmadd_ps(error, r, r);
    }
    r
}

/// Four lanes, repeated.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn load_four(at: *const f32) -> __m512 {
    unsafe { _mm512_broadcast_f32x4(_mm_loadu_ps(at)) }
}

// ---------------------------------------------------------------------------------------------------------------------
// Vertices
// ---------------------------------------------------------------------------------------------------------------------

/// One value of every vertex of a mesh, small enough to be looked up in registers instead of gathered.
struct Table(MaybeUninit<[__m512; MAX_VERTICES / 16]>);

impl Table {
    #[inline(always)]
    fn new() -> Self {
        Table(MaybeUninit::uninit())
    }

    /// The values of vertices `16 * n` to `16 * n + 15`.
    #[inline(always)]
    fn at(&self, n: usize) -> *const __m512 {
        self.0.as_ptr().cast::<__m512>().wrapping_add(n)
    }

    #[inline(always)]
    fn at_mut(&mut self, n: usize) -> *mut __m512 {
        self.0.as_mut_ptr().cast::<__m512>().wrapping_add(n)
    }
}

struct Vertices {
    /// x, y and z on the screen.
    screen: [Table; 3],
    /// x, y, z and w before the projection. Clipped meshes only, as the outcodes.
    clip: [Table; 4],
    /// [`outcode`], integers.
    code: Table,
}

/// Up to 16 vertices, as x, y and z. The lanes past the last vertex are 0, and nothing is read there.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn load_vertices(vertices: *const [f32; 4], left: usize) -> [__m512; 3] {
    unsafe {
        let mask = low_bits(4 * left);
        let at = vertices.cast::<f32>();
        let v0 = _mm512_maskz_loadu_ps(mask as u16, at);
        let v1 = _mm512_maskz_loadu_ps((mask >> 16) as u16, at.wrapping_add(16));
        let v2 = _mm512_maskz_loadu_ps((mask >> 32) as u16, at.wrapping_add(32));
        let v3 = _mm512_maskz_loadu_ps((mask >> 48) as u16, at.wrapping_add(48));
        let xy = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
        let zz = _mm512_setr_epi32(2, 6, 10, 14, 18, 22, 26, 30, 2, 6, 10, 14, 18, 22, 26, 30);
        let xy0 = _mm512_permutex2var_ps(v0, xy, v1);
        let xy1 = _mm512_permutex2var_ps(v2, xy, v3);
        let z0 = _mm512_permutex2var_ps(v0, zz, v1);
        let z1 = _mm512_permutex2var_ps(v2, zz, v3);
        [
            _mm512_shuffle_f32x4::<0x44>(xy0, xy1),
            _mm512_shuffle_f32x4::<0xee>(xy0, xy1),
            _mm512_mask_blend_ps(0xff00, z0, z1),
        ]
    }
}

/// From the mesh's space to the screen's.
struct Transform {
    /// Each number of the matrix in all lanes.
    matrix: [[__m512; 4]; 4],
    z_scale: __m512,
    offset: [__m512; 3],
}

impl Transform {
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    unsafe fn new(graph: *const u8) -> Self {
        unsafe {
            let from: [[f32; 4]; 4] = read(graph, graph::MATRIX);
            let mut matrix = [[_mm512_setzero_ps(); 4]; 4];
            for row in 0..4 {
                for lane in 0..4 {
                    matrix[row][lane] = _mm512_set1_ps(from[row][lane]);
                }
            }
            let [x, y, z, _]: [f32; 4] = read(graph, graph::OFFSET);
            Transform {
                matrix,
                z_scale: _mm512_set1_ps(read(graph, graph::Z_SCALE)),
                offset: [_mm512_set1_ps(x), _mm512_set1_ps(y), _mm512_set1_ps(z)],
            }
        }
    }

    /// To clip space.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    fn apply(&self, [x, y, z]: [__m512; 3]) -> [__m512; 4] {
        let m = &self.matrix;
        let mut p = [_mm512_setzero_ps(); 4];
        for lane in 0..4 {
            let sum = _mm512_fmadd_ps(x, m[0][lane], m[3][lane]);
            let sum = _mm512_fmadd_ps(y, m[1][lane], sum);
            p[lane] = _mm512_fmadd_ps(z, m[2][lane], sum);
        }
        p
    }

    /// From clip space to the screen. Only clipped meshes add the offset.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    fn project<const CLIP: bool>(&self, [x, y, z, w]: [__m512; 4]) -> [__m512; 3] {
        let iw = reciprocal(w);
        let (x, y, z) = (
            _mm512_mul_ps(iw, x),
            _mm512_mul_ps(iw, y),
            _mm512_mul_ps(z, self.z_scale),
        );
        if !CLIP {
            return [x, y, z];
        }
        [
            _mm512_add_ps(x, self.offset[0]),
            _mm512_add_ps(y, self.offset[1]),
            _mm512_add_ps(z, self.offset[2]),
        ]
    }
}

/// The planes of the view a point is outside of, or on: 1 left, 2 right, 4 top, 8 bottom, 16 near.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn outcode([x, y, z, w]: [__m512; 4]) -> __m512i {
    let minus_w = _mm512_xor_ps(w, _mm512_set1_ps(-0.0));
    let left = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(x, minus_w);
    let right = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(_mm512_mul_ps(_mm512_set1_ps(129.0), w), x);
    let top = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(y, minus_w);
    let bottom = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(_mm512_mul_ps(_mm512_set1_ps(73.0), w), y);
    let near = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(z, _mm512_set1_ps(1e-4));
    let code = _mm512_maskz_set1_epi32(left, 1);
    let code = _mm512_mask_or_epi32(code, right, code, _mm512_set1_epi32(2));
    let code = _mm512_mask_or_epi32(code, top, code, _mm512_set1_epi32(4));
    let code = _mm512_mask_or_epi32(code, bottom, code, _mm512_set1_epi32(8));
    _mm512_mask_or_epi32(code, near, code, _mm512_set1_epi32(16))
}

/// Fills the tables: the vertices, then zeros up to the `2 * PAIRS` vectors that [`Corner::fetch`] looks in.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn transform_vertices<const PAIRS: usize, const CLIP: bool>(
    transform: &Transform,
    vertices: *const [f32; 4],
    count: usize,
    out: &mut Vertices,
) {
    unsafe {
        for n in 0..2 * PAIRS {
            let first = 16 * n;
            let mut clip = [_mm512_setzero_ps(); 4];
            let mut screen = [_mm512_setzero_ps(); 3];
            let mut code = _mm512_setzero_si512();
            if first < count {
                clip = transform.apply(load_vertices(vertices.add(first), count - first));
                screen = transform.project::<CLIP>(clip);
                if CLIP {
                    code = outcode(clip);
                }
            }
            for i in 0..3 {
                out.screen[i].at_mut(n).write(screen[i]);
            }
            if CLIP {
                for i in 0..4 {
                    out.clip[i].at_mut(n).write(clip[i]);
                }
                out.code.at_mut(n).write(_mm512_castsi512_ps(code));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Triangles from indices
// ---------------------------------------------------------------------------------------------------------------------

/// Up to 16 triangles: a lane is `a | b << 8 | c << 16`. Nothing is read past the last triangle.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn load_triangles(indices: *const u8, left: usize) -> __m512i {
    unsafe {
        let bytes = _mm512_maskz_loadu_epi8(low_bits(3 * left.min(16)), indices.cast());
        // Twelve bytes, four triangles, to each 128-bit lane; then three bytes to each 32-bit one.
        let quads = _mm512_setr_epi32(0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11);
        let spread = _mm512_broadcast_i32x4(_mm_setr_epi8(
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
        ));
        _mm512_shuffle_epi8(_mm512_permutexvar_epi32(quads, bytes), spread)
    }
}

/// The vertex numbers of one corner of 16 triangles.
///
/// A two-vector permutation looks up 32 vertices by the low 5 bits of the number and ignores the rest, so the numbers
/// need no masking; blends by the higher bits choose among up to 8 such pairs. `PAIRS` is how many the mesh needs (1,
/// 2, 4 or 8): most have fewer than 64 vertices.
struct Corner {
    number: __m512i,
    bit5: __mmask16,
    bit6: __mmask16,
    bit7: __mmask16,
}

impl Corner {
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    fn new<const PAIRS: usize>(number: __m512i) -> Self {
        Corner {
            number,
            bit5: if PAIRS > 1 {
                _mm512_test_epi32_mask(number, _mm512_set1_epi32(1 << 5))
            } else {
                0
            },
            bit6: if PAIRS > 2 {
                _mm512_test_epi32_mask(number, _mm512_set1_epi32(1 << 6))
            } else {
                0
            },
            bit7: if PAIRS > 4 {
                _mm512_test_epi32_mask(number, _mm512_set1_epi32(1 << 7))
            } else {
                0
            },
        }
    }

    /// The three corners of packed triangles.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    fn of<const PAIRS: usize>(triangles: __m512i) -> [Self; 3] {
        [
            Corner::new::<PAIRS>(triangles),
            Corner::new::<PAIRS>(_mm512_srli_epi32::<8>(triangles)),
            Corner::new::<PAIRS>(_mm512_srli_epi32::<16>(triangles)),
        ]
    }

    /// The 16 vertices' values.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    unsafe fn fetch<const PAIRS: usize>(&self, table: &Table) -> __m512 {
        unsafe {
            let pair = |n: usize| {
                _mm512_permutex2var_ps(*table.at(2 * n), self.number, *table.at(2 * n + 1))
            };
            let two = |n: usize| _mm512_mask_blend_ps(self.bit5, pair(n), pair(n + 1));
            let four = |n: usize| _mm512_mask_blend_ps(self.bit6, two(n), two(n + 2));
            match PAIRS {
                1 => pair(0),
                2 => two(0),
                4 => four(0),
                _ => _mm512_mask_blend_ps(self.bit7, four(0), four(4)),
            }
        }
    }
}

/// One value at the three corners of 16 triangles.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn fetch<const PAIRS: usize>(corners: &[Corner; 3], table: &Table) -> [__m512; 3] {
    unsafe {
        [
            corners[0].fetch::<PAIRS>(table),
            corners[1].fetch::<PAIRS>(table),
            corners[2].fetch::<PAIRS>(table),
        ]
    }
}

/// The triangles that face the viewer. For a plain mesh this is the first test of [`Output::add`] made early: with so
/// little to look up, most triangles are gone before their depths are touched. For a clipped mesh it is a test of its
/// own, in clip space.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn facing<const PAIRS: usize, const CLIP: bool>(
    vertices: &Vertices,
    triangles: __m512i,
) -> __mmask16 {
    unsafe {
        let corners = Corner::of::<PAIRS>(triangles);
        if !CLIP {
            let [ax, bx, cx] = fetch::<PAIRS>(&corners, &vertices.screen[0]);
            let [ay, by, cy] = fetch::<PAIRS>(&corners, &vertices.screen[1]);
            let (dx0, dy0) = (_mm512_sub_ps(ax, bx), _mm512_sub_ps(ay, by));
            let (dx2, dy2) = (_mm512_sub_ps(cx, ax), _mm512_sub_ps(cy, ay));
            let area = _mm512_fmsub_ps(dx0, dy2, _mm512_mul_ps(dy0, dx2));
            return _mm512_cmp_ps_mask::<_CMP_GT_OQ>(area, _mm512_setzero_ps());
        }
        let [ax, bx, cx] = fetch::<PAIRS>(&corners, &vertices.clip[0]);
        let [ay, by, cy] = fetch::<PAIRS>(&corners, &vertices.clip[1]);
        let [aw, bw, cw] = fetch::<PAIRS>(&corners, &vertices.clip[3]);
        let p = _mm512_mul_ps(_mm512_mul_ps(bx, cy), aw);
        let p = _mm512_fmadd_ps(ax, _mm512_mul_ps(cw, by), p);
        let p = _mm512_fmadd_ps(ay, _mm512_mul_ps(bw, cx), p);
        let n = _mm512_mul_ps(_mm512_mul_ps(by, cx), aw);
        let n = _mm512_fmadd_ps(ay, _mm512_mul_ps(cw, bx), n);
        let n = _mm512_fmadd_ps(ax, _mm512_mul_ps(bw, cy), n);
        _mm512_cmp_ps_mask::<_CMP_LT_OQ>(p, n)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The mesh function
// ---------------------------------------------------------------------------------------------------------------------

/// Draws a mesh into a graph's records and lists. `clip` is not 0 when the mesh may cross the edges of the view.
///
/// Most triangles are rejected, nearly all for facing away. So the triangles go through [`facing`] sixteen at a time,
/// those left are packed together, in order, and only they go through the rest, again in sixteens.
///
/// Up to 256 vertices are used, whatever `vert_count` says, and `index_count` is rounded up to a multiple of 3.
///
/// # Safety
///
/// - The processor must be [`supported`].
/// - `graph` must be a block laid out as in [`graph`], with a `TRI_COUNT` of 0 or more and counts in keeping with it,
///   used by no other thread meanwhile.
/// - `verts` and `indices` must be readable for their counts, and each index less than `vert_count`.
/// - If `clip` is not 0, the graph's scratch buffers must be as large as [`set_cutters`]' functions need. If a triangle
///   then crosses the edge of the view and [`set_cutters`] was never called, the process ends with a message.
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
pub unsafe extern "win64" fn mesh(
    graph: *mut u8,
    verts: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    clip: u8,
) {
    unsafe {
        let number: i32 = read(graph, graph::TRI_COUNT);
        if number > MAX_TRIANGLES - 3 || index_count <= 0 {
            return;
        }
        let vert_count = vert_count.clamp(0, MAX_VERTICES as i32) as usize;
        let triangles = (index_count as usize).div_ceil(3);
        match (vert_count, clip != 0) {
            (..=32, false) => draw_mesh::<1, false>(graph, verts, vert_count, indices, triangles),
            (..=64, false) => draw_mesh::<2, false>(graph, verts, vert_count, indices, triangles),
            (..=128, false) => draw_mesh::<4, false>(graph, verts, vert_count, indices, triangles),
            (_, false) => draw_mesh::<8, false>(graph, verts, vert_count, indices, triangles),
            (..=32, true) => draw_mesh::<1, true>(graph, verts, vert_count, indices, triangles),
            (..=64, true) => draw_mesh::<2, true>(graph, verts, vert_count, indices, triangles),
            (..=128, true) => draw_mesh::<4, true>(graph, verts, vert_count, indices, triangles),
            (_, true) => draw_mesh::<8, true>(graph, verts, vert_count, indices, triangles),
        }
    }
}

/// [`mesh`] for up to `32 * PAIRS` vertices.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn draw_mesh<const PAIRS: usize, const CLIP: bool>(
    graph: *mut u8,
    verts: *const [f32; 4],
    vert_count: usize,
    indices: *const u8,
    triangle_count: usize,
) {
    /// Triangles looked at before those that face the viewer are set up.
    const CHUNK: usize = 256;
    unsafe {
        let transform = Transform::new(graph);
        let mut vertices = Vertices {
            screen: [Table::new(), Table::new(), Table::new()],
            clip: [Table::new(), Table::new(), Table::new(), Table::new()],
            code: Table::new(),
        };
        transform_vertices::<PAIRS, CLIP>(&transform, verts, vert_count, &mut vertices);
        let mut out = Output {
            graph,
            number: read(graph, graph::TRI_COUNT),
            z_limit: read(graph, graph::Z_LIMIT),
            flags: read(graph, graph::FLAGS),
        };
        let mut crossing = Crossing {
            points: read(graph, graph::CLIP_A),
            queued: 0,
            planes: 0,
        };

        // The packing writes whole vectors.
        let mut kept = MaybeUninit::<[u32; CHUNK + 16]>::uninit();
        let kept = kept.as_mut_ptr().cast::<u32>();
        let mut next = 0;
        while next < triangle_count {
            let end = triangle_count.min(next + CHUNK);
            let mut kept_count = 0;
            while next < end {
                let triangles = load_triangles(indices.add(3 * next), end - next);
                let keep = facing::<PAIRS, CLIP>(&vertices, triangles)
                    & low_bits((end - next).min(16)) as u16;
                _mm512_storeu_epi32(
                    kept.add(kept_count).cast(),
                    _mm512_maskz_compress_epi32(keep, triangles),
                );
                kept_count += count_bits(keep);
                next += 16;
            }
            for first in (0..kept_count).step_by(16) {
                let mut valid = low_bits((kept_count - first).min(16)) as u16;
                let triangles = _mm512_maskz_loadu_epi32(valid, kept.add(first).cast());
                let corners = Corner::of::<PAIRS>(triangles);
                if CLIP {
                    let [a, b, c] = fetch::<PAIRS>(&corners, &vertices.code);
                    let (a, b, c) = (
                        _mm512_castps_si512(a),
                        _mm512_castps_si512(b),
                        _mm512_castps_si512(c),
                    );
                    let any = _mm512_ternarylogic_epi32::<0xfe>(a, b, c);
                    let all = _mm512_ternarylogic_epi32::<0x80>(a, b, c);
                    let not_inside = _mm512_mask_test_epi32_mask(valid, any, any);
                    let outside = _mm512_test_epi32_mask(all, all);
                    if not_inside & !outside != 0 {
                        crossing.push(&vertices, triangles, any, not_inside & !outside);
                    }
                    valid &= !not_inside;
                }
                let screen = Screen {
                    x: fetch::<PAIRS>(&corners, &vertices.screen[0]),
                    y: fetch::<PAIRS>(&corners, &vertices.screen[1]),
                    z: fetch::<PAIRS>(&corners, &vertices.screen[2]),
                };
                out.add(&screen, valid);
            }
        }
        if CLIP && crossing.queued != 0 {
            crossing.draw(&transform, &mut out);
        }
        graph
            .add(graph::TRI_COUNT)
            .cast::<i32>()
            .write_unaligned(out.number);
    }
}

/// The triangles of a clipped mesh that cross planes of the view. They are rare, and are cut and drawn after the others.
struct Crossing {
    /// The graph's first scratch buffer.
    points: *mut [f32; 4],
    queued: i32,
    /// The planes crossed by any of them, as bits of [`outcode`].
    planes: i32,
}

impl Crossing {
    /// Adds the triangles in `which`, whose corners' outcodes joined are `codes`. Those there is no room for still count
    /// among the planes crossed.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    unsafe fn push(
        &mut self,
        vertices: &Vertices,
        triangles: __m512i,
        codes: __m512i,
        which: __mmask16,
    ) {
        unsafe {
            self.planes |= _mm512_mask_reduce_or_epi32(which, codes);
            let mut triangle = [0u32; 16];
            _mm512_storeu_si512(triangle.as_mut_ptr().cast(), triangles);
            for (lane, triangle) in triangle.iter().enumerate() {
                if which >> lane & 1 == 0 || self.queued > MAX_QUEUED {
                    continue;
                }
                for corner in 0..3 {
                    let vertex = (triangle >> (8 * corner) & 0xff) as usize;
                    let mut point = [0.0; 4];
                    for i in 0..4 {
                        point[i] = vertices.clip[i].at(0).cast::<f32>().add(vertex).read();
                    }
                    self.points.add(self.queued as usize).write_unaligned(point);
                    self.queued += 1;
                }
            }
        }
    }

    /// Has the game cut the triangles by each plane any of them crosses, and draws what is left.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    unsafe fn draw(&self, transform: &Transform, out: &mut Output) {
        const LOW: [f32; 4] = [-1.0, -1.0, 0.001, -1.0];
        const HIGH: [f32; 4] = [129.0, 73.0, 0.0, 129.0];
        const PLANES: [(i32, &[f32; 4]); 5] =
            [(16, &LOW), (1, &LOW), (2, &HIGH), (4, &LOW), (8, &HIGH)];
        unsafe {
            let cutters = CUTTERS
                .get()
                .expect("a mesh crosses the edge of the view before set_cutters was called");
            let mut src = self.points;
            let mut dst: *mut [f32; 4] = read(out.graph, graph::CLIP_B);
            let mut points = self.queued;
            for (cut, (bit, plane)) in cutters.iter().zip(PLANES) {
                if self.planes & bit != 0 {
                    points = cut(src, points, dst, plane);
                    (src, dst) = (dst, src);
                }
            }
            let triangles = points.max(0) as usize / 3;
            for first in (0..triangles).step_by(16) {
                if out.number >= MAX_TRIANGLES {
                    break;
                }
                let batch = (triangles - first).min(16);
                let zero = _mm512_setzero_ps();
                let mut screen = Screen {
                    x: [zero; 3],
                    y: [zero; 3],
                    z: [zero; 3],
                };
                for corner in 0..3 {
                    let mut lanes = [[0.0f32; 16]; 4];
                    for n in 0..batch {
                        let point = src.add(3 * (first + n) + corner).read_unaligned();
                        for i in 0..4 {
                            lanes[i][n] = point[i];
                        }
                    }
                    let mut p = [zero; 4];
                    for i in 0..4 {
                        p[i] = _mm512_loadu_ps(lanes[i].as_ptr());
                    }
                    [screen.x[corner], screen.y[corner], screen.z[corner]] =
                        transform.project::<true>(p);
                }
                out.add(&screen, low_bits(batch) as u16);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Triangle setup
// ---------------------------------------------------------------------------------------------------------------------

/// The corners of 16 triangles on the screen.
struct Screen {
    x: [__m512; 3],
    y: [__m512; 3],
    z: [__m512; 3],
}

/// What the records of 16 triangles are made of: `edges.a[i]` is lane `i` of each triangle's `A`.
struct Edges {
    a: [__m512; 4],
    b: [__m512; 4],
    c: [__m512; 4],
}

/// The boxes of 16 triangles. The minima are rounded down, the maxima are not rounded.
struct Bounds {
    min_x: __m512,
    max_x: __m512,
    min_y: __m512,
    max_y: __m512,
}

/// Where the accepted triangles go.
struct Output {
    graph: *mut u8,
    /// The next record's.
    number: i32,
    z_limit: f32,
    flags: u32,
}

impl Output {
    /// Sets up the triangles in `valid` and adds those that may be seen, in order, to the records and the tiles' lists,
    /// as far as there is room.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    unsafe fn add(&mut self, screen: &Screen, valid: __mmask16) {
        let Screen { x, y, z } = *screen;
        let dx = [
            _mm512_sub_ps(x[0], x[1]),
            _mm512_sub_ps(x[1], x[2]),
            _mm512_sub_ps(x[2], x[0]),
        ];
        let dy = [
            _mm512_sub_ps(y[0], y[1]),
            _mm512_sub_ps(y[1], y[2]),
            _mm512_sub_ps(y[2], y[0]),
        ];
        let area = _mm512_fmsub_ps(dx[0], dy[2], _mm512_mul_ps(dy[0], dx[2]));
        let mut accept = _mm512_mask_cmp_ps_mask::<_CMP_GT_OQ>(valid, area, _mm512_setzero_ps());

        const DOWN: i32 = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
        let bounds = Bounds {
            min_x: _mm512_roundscale_ps::<DOWN>(_mm512_min_ps(_mm512_min_ps(x[0], x[1]), x[2])),
            max_x: _mm512_max_ps(_mm512_max_ps(x[0], x[1]), x[2]),
            min_y: _mm512_roundscale_ps::<DOWN>(_mm512_min_ps(_mm512_min_ps(y[0], y[1]), y[2])),
            max_y: _mm512_max_ps(_mm512_max_ps(y[0], y[1]), y[2]),
        };
        let (width, height) = (
            _mm512_sub_ps(bounds.max_x, bounds.min_x),
            _mm512_sub_ps(bounds.max_y, bounds.min_y),
        );
        let size = _mm512_max_ps(width, height);
        let small = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(size, _mm512_set1_ps(4.0));
        let tiny = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(size, _mm512_set1_ps(2.0));
        if self.flags & 1 != 0 {
            accept &= !all_beyond(tiny, &z, self.z_limit);
        }
        if self.flags & 2 != 0 {
            accept &= !on_one_corner(tiny, &x, &y);
        }

        let q = [reciprocal(z[0]), reciprocal(z[1]), reciprocal(z[2])];
        let dq0 = _mm512_sub_ps(q[0], q[1]);
        let dq2 = _mm512_sub_ps(q[2], q[0]);
        let ia = reciprocal(area);
        let zx = _mm512_mul_ps(ia, _mm512_fmsub_ps(dy[0], dq2, _mm512_mul_ps(dy[2], dq0)));
        let zy = _mm512_mul_ps(ia, _mm512_fmsub_ps(dx[2], dq0, _mm512_mul_ps(dq2, dx[0])));
        let z0 = _mm512_fmadd_ps(zy, y[0], _mm512_fmadd_ps(zx, x[0], q[0]));
        let edges = Edges {
            a: [dx[0], dx[1], dx[2], _mm512_xor_ps(zy, _mm512_set1_ps(-0.0))],
            b: [dy[0], dy[1], dy[2], zx],
            c: [
                _mm512_fnmadd_ps(y[0], dx[0], _mm512_mul_ps(dy[0], x[0])),
                _mm512_fnmadd_ps(y[1], dx[1], _mm512_mul_ps(dy[1], x[1])),
                _mm512_fnmadd_ps(y[2], dx[2], _mm512_mul_ps(dy[2], x[2])),
                z0,
            ],
        };
        if self.flags & 4 != 0 && tiny & accept != 0 {
            accept &= !covers_nothing(tiny & accept, &edges, &bounds);
        }
        if accept == 0 {
            return;
        }

        let tiles = touched_tiles(accept, &edges, &bounds);
        accept = tiles.any;
        let mut accepted = count_bits(accept) as i32;
        while accepted > MAX_TRIANGLES - self.number {
            // The last of them goes.
            accept &= !(1 << (15 - accept.leading_zeros()));
            accepted -= 1;
        }
        if accept == 0 {
            return;
        }
        unsafe {
            self.write_records(accept, &edges, &bounds);
            self.write_lists(accept, small, &tiles);
        }
        self.number += accepted;
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    unsafe fn write_records(&self, accept: __mmask16, edges: &Edges, bounds: &Bounds) {
        let records = to_records(edges, bounds);
        let mut left = u32::from(accept);
        unsafe {
            let mut at = self.graph.add(graph::RECORDS + 64 * self.number as usize);
            while left != 0 {
                _mm512_storeu_ps(at.cast(), records[left.trailing_zeros() as usize]);
                at = at.add(64);
                left &= left - 1;
            }
        }
    }

    /// Enters the triangles in the list of each tile they touch: the small ones at its end, the others at its start.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
    unsafe fn write_lists(&self, accept: __mmask16, small: __mmask16, tiles: &Tiles) {
        const _: () = assert!(graph::LARGE_COUNT == 0 && graph::SMALL_NEXT == 48);
        // The number of each accepted triangle, in its own lane.
        let lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let in_order = _mm512_add_epi32(lanes, _mm512_set1_epi32(self.number));
        let mut numbers = [0i32; 16];
        unsafe {
            _mm512_storeu_epi32(
                numbers.as_mut_ptr(),
                _mm512_maskz_expand_epi32(accept, in_order),
            );
            for row in 0..3 {
                let mut left = tiles.rows[row] & (u64::from(accept) * 0x0001_0001_0001_0001);
                while left != 0 {
                    let bit = left.trailing_zeros() as usize;
                    left &= left - 1;
                    let (tile, lane) = (4 * row + bit / 16, bit % 16);
                    // Which of the two counters, without a branch: small and large come in no order.
                    let is_small = u32::from(small) >> lane & 1;
                    let counter = self
                        .graph
                        .add(48 * is_small as usize + 4 * tile)
                        .cast::<i32>();
                    let slot = counter.read_unaligned();
                    counter.write_unaligned(slot + 1 - 2 * is_small as i32);
                    let list = self
                        .graph
                        .add(graph::LISTS + graph::LIST_SIZE * tile)
                        .cast::<u16>();
                    list.offset(slot as isize)
                        .write_unaligned(numbers[lane] as u16);
                }
            }
        }
    }
}

/// Which of the triangles in `which` have all three corners beyond the limit.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn all_beyond(which: __mmask16, z: &[__m512; 3], limit: f32) -> __mmask16 {
    let limit = _mm512_set1_ps(limit);
    let beyond = _mm512_mask_cmp_ps_mask::<_CMP_GT_OQ>(which, z[0], limit);
    let beyond = _mm512_mask_cmp_ps_mask::<_CMP_GT_OQ>(beyond, z[1], limit);
    _mm512_mask_cmp_ps_mask::<_CMP_GT_OQ>(beyond, z[2], limit)
}

/// Which of the triangles in `which` have all three corners nearest the same corner of a cell.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn on_one_corner(which: __mmask16, x: &[__m512; 3], y: &[__m512; 3]) -> __mmask16 {
    const TRUNCATE: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
    let half = _mm512_set1_ps(0.5);
    let mut same = which;
    for v in [x, y] {
        let first = _mm512_roundscale_ps::<TRUNCATE>(_mm512_add_ps(v[0], half));
        for i in 1..3 {
            let other = _mm512_roundscale_ps::<TRUNCATE>(_mm512_add_ps(v[i], half));
            same = _mm512_mask_cmp_ps_mask::<_CMP_EQ_OQ>(same, first, other);
        }
    }
    same
}

/// Which of the tiny triangles in `which` cover none of the samples of the 2 x 4 cells at the corner of their box.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn covers_nothing(which: __mmask16, edges: &Edges, bounds: &Bounds) -> __mmask16 {
    let Edges { a, b, c } = edges;
    let zero = _mm512_setzero_ps();
    let half = _mm512_set1_ps(0.5);
    let two = _mm512_set1_ps(2.0);
    // Meant to compare the sides of the box, no doubt, but this is what the game does. The others pass untested.
    let which = _mm512_mask_cmp_ps_mask::<_CMP_LE_OQ>(
        which,
        _mm512_sub_ps(bounds.min_y, bounds.min_x),
        two,
    );
    let which = _mm512_mask_cmp_ps_mask::<_CMP_LE_OQ>(
        which,
        _mm512_sub_ps(bounds.max_y, bounds.max_x),
        two,
    );

    let mut t = [[zero; 3]; 4];
    let mut e = [[zero; 3]; 2];
    for i in 0..3 {
        for s in 0..4 {
            let (dx, dy) = (
                if s & 1 != 0 { half } else { zero },
                if s & 2 != 0 { half } else { zero },
            );
            let from_corner = _mm512_fnmadd_ps(dx, b[i], _mm512_mul_ps(a[i], dy));
            t[s][i] = _mm512_xor_ps(from_corner, _mm512_set1_ps(-0.0));
        }
        let corner = _mm512_fnmadd_ps(
            b[i],
            bounds.min_x,
            _mm512_fmadd_ps(bounds.min_y, a[i], c[i]),
        );
        e[0][i] = _mm512_fnmadd_ps(b[i], zero, corner);
        e[1][i] = _mm512_fnmadd_ps(b[i], _mm512_set1_ps(1.0), corner);
    }
    let mut covered = 0;
    for _row in 0..4 {
        for t in &mut t {
            for e in &e {
                let inside = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(which, t[0], e[0]);
                let inside = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(inside, t[1], e[1]);
                covered |= _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(inside, t[2], e[2]);
            }
            for i in 0..3 {
                t[i] = _mm512_sub_ps(t[i], a[i]);
            }
        }
    }
    which & !covered
}

struct Tiles {
    /// By row of tiles: bit `16 * column + lane` is set when the triangle in that lane touches the tile.
    rows: [u64; 3],
    /// The triangles that touch any tile.
    any: __mmask16,
}

/// The tiles that the triangles in `which` may touch.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn touched_tiles(which: __mmask16, edges: &Edges, bounds: &Bounds) -> Tiles {
    let Edges { a, b, c } = edges;
    let zero = _mm512_setzero_ps();
    let (width, height) = (_mm512_set1_ps(32.0), _mm512_set1_ps(24.0));
    let left = [
        zero,
        width,
        _mm512_set1_ps(64.0),
        _mm512_set1_ps(96.0),
        _mm512_set1_ps(128.0),
    ];
    let top = [zero, height, _mm512_set1_ps(48.0), _mm512_set1_ps(72.0)];

    // An edge leaves out a tile when the tile's corner most inside it is outside. `corner` goes down with the rows.
    let mut corner = [zero; 3];
    let mut row_step = [zero; 3];
    let mut limit = [[zero; 3]; 4];
    for i in 0..3 {
        let x = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(b[i], zero), width);
        let y = _mm512_mask_mov_ps(height, _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a[i], zero), zero);
        corner[i] = _mm512_fmsub_ps(b[i], x, _mm512_mul_ps(a[i], y));
        row_step[i] = _mm512_mul_ps(height, a[i]);
        for column in 0..4 {
            limit[column][i] = _mm512_fnmadd_ps(left[column], b[i], c[i]);
        }
    }
    let mut columns = [0; 4];
    for column in 0..4 {
        let reached = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(which, left[column], bounds.max_x);
        columns[column] =
            _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(reached, bounds.min_x, left[column + 1]);
    }
    let mut tiles = Tiles {
        rows: [0; 3],
        any: 0,
    };
    for row in 0..3 {
        let reached = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(top[row], bounds.max_y);
        let reached = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(reached, bounds.min_y, top[row + 1]);
        for column in 0..4 {
            let mut touched = reached & columns[column];
            for i in 0..3 {
                touched =
                    _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(touched, corner[i], limit[column][i]);
            }
            tiles.rows[row] |= u64::from(touched) << (16 * column);
            tiles.any |= touched;
        }
        for i in 0..3 {
            corner[i] = _mm512_sub_ps(corner[i], row_step[i]);
        }
    }
    tiles
}

/// The records of 16 triangles: a transposition of 16 x 16 floats.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn to_records(edges: &Edges, bounds: &Bounds) -> [__m512; 16] {
    let zero = _mm512_setzero_ps();
    let c = transpose_fours(&edges.c);
    let a = transpose_fours(&edges.a);
    let b = transpose_fours(&edges.b);
    let box_ = transpose_fours(&[bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y]);
    let mut records = [zero; 16];
    for n in 0..4 {
        let ca0 = _mm512_shuffle_f32x4::<0x44>(c[n], a[n]);
        let ca1 = _mm512_shuffle_f32x4::<0xee>(c[n], a[n]);
        let bb0 = _mm512_shuffle_f32x4::<0x44>(b[n], box_[n]);
        let bb1 = _mm512_shuffle_f32x4::<0xee>(b[n], box_[n]);
        records[n] = _mm512_shuffle_f32x4::<0x88>(ca0, bb0);
        records[n + 4] = _mm512_shuffle_f32x4::<0xdd>(ca0, bb0);
        records[n + 8] = _mm512_shuffle_f32x4::<0x88>(ca1, bb1);
        records[n + 12] = _mm512_shuffle_f32x4::<0xdd>(ca1, bb1);
    }
    records
}

/// Transposes 4 x 4 floats in each 128-bit lane.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn transpose_fours(v: &[__m512; 4]) -> [__m512; 4] {
    let t0 = _mm512_castps_pd(_mm512_unpacklo_ps(v[0], v[1]));
    let t1 = _mm512_castps_pd(_mm512_unpackhi_ps(v[0], v[1]));
    let t2 = _mm512_castps_pd(_mm512_unpacklo_ps(v[2], v[3]));
    let t3 = _mm512_castps_pd(_mm512_unpackhi_ps(v[2], v[3]));
    [
        _mm512_castpd_ps(_mm512_unpacklo_pd(t0, t2)),
        _mm512_castpd_ps(_mm512_unpackhi_pd(t0, t2)),
        _mm512_castpd_ps(_mm512_unpacklo_pd(t1, t3)),
        _mm512_castpd_ps(_mm512_unpackhi_pd(t1, t3)),
    ]
}

// ---------------------------------------------------------------------------------------------------------------------
// Drawing small triangles
// ---------------------------------------------------------------------------------------------------------------------

/// Floats in a row of a tile.
const ROW: usize = 128;

/// Entries of a list prepared before any of them is drawn.
///
/// Both raster functions work in passes over a chunk of the list: what a triangle needs is worked out for the whole
/// chunk and kept, then read back to draw. The processor so sees far enough ahead to work on many triangles at once,
/// where one triangle at a time is a chain of steps that each wait for the last.
const CHUNK: usize = 16;

/// What the first passes of [`raster_small`] leave for the last one.
#[repr(C, align(64))]
struct SmallChunk {
    /// Where each entry's block of cells starts: lane 0 is its byte offset in the tile, the others are leftovers.
    start: [[u32; 4]; CHUNK],
    /// `E` at the first column of the block.
    e: [[f32; 4]; CHUNK],
    /// `T` at the first row of the block, by lane of the record, then by sample.
    t: [[[f32; 4]; 4]; CHUNK],
}

/// Draws triangles whose box is at most 4 cells wide and high: a block of 4 x 4 cells each, one vector a row.
///
/// # Safety
///
/// - The processor must be [`supported`].
/// - `list` must hold `count` numbers of records (`count` is taken as signed: below 0 is none), 64 bytes each from
///   `records` on.
/// - `depth` must be a tile's 3072 floats, used by no other thread meanwhile, and `origin` its place in cells.
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
pub unsafe extern "win64" fn raster_small(
    list: *const u16,
    count: u32,
    records: *const u8,
    depth: *mut f32,
    origin: *const [f32; 4],
) {
    unsafe {
        // A row of the block: lane `4 * column + sample`. The samples of a row of `T`: lane `4 * i + sample`.
        let columns = _mm512_setr_ps(
            0., 0., 0., 0., 1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.,
        );
        let sample_x = _mm512_broadcast_f32x4(_mm_setr_ps(0.0, 0.5, 0.0, 0.5));
        let sample_y = _mm512_broadcast_f32x4(_mm_setr_ps(0.0, 0.0, 0.5, 0.5));
        let spread = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        // x, y, x, y of the first and the last cell a block may start at.
        let origin = _mm_loadu_ps(origin.cast());
        let origin = _mm_movelh_ps(origin, origin);
        let last = _mm512_broadcast_f32x4(_mm_add_ps(origin, _mm_setr_ps(28.0, 20.0, 28.0, 20.0)));
        let origin = _mm512_broadcast_f32x4(origin);
        // Bytes from a cell to the next, and from a row to the next.
        let to_bytes = _mm512_set1_epi32(16 | (4 * ROW as i32) << 16);

        let mut prepared = MaybeUninit::<SmallChunk>::uninit();
        let prepared = prepared.as_mut_ptr();
        let entries = (count as i32).max(0) as usize;
        for first in (0..entries).step_by(CHUNK) {
            let chunk = (entries - first).min(CHUNK);
            let record = |n: usize| {
                records
                    .add(64 * list.add(first + n).read_unaligned() as usize)
                    .cast::<f32>()
            };

            // Where the blocks start, and `E` there, four entries at a time. A group cut short repeats its last entry.
            for n in (0..chunk).step_by(4) {
                let r0 = _mm512_loadu_ps(record(n));
                let r1 = _mm512_loadu_ps(record((n + 1).min(chunk - 1)));
                let r2 = _mm512_loadu_ps(record((n + 2).min(chunk - 1)));
                let r3 = _mm512_loadu_ps(record((n + 3).min(chunk - 1)));
                let ca0 = _mm512_shuffle_f32x4::<0x44>(r0, r1);
                let bb0 = _mm512_shuffle_f32x4::<0xee>(r0, r1);
                let ca1 = _mm512_shuffle_f32x4::<0x44>(r2, r3);
                let bb1 = _mm512_shuffle_f32x4::<0xee>(r2, r3);
                let c = _mm512_shuffle_f32x4::<0x88>(ca0, ca1);
                let a = _mm512_shuffle_f32x4::<0xdd>(ca0, ca1);
                let b = _mm512_shuffle_f32x4::<0x88>(bb0, bb1);
                let box_ = _mm512_shuffle_f32x4::<0xdd>(bb0, bb1);
                // (min_x, min_y) twice. A NaN there becomes the origin, so the block always is in the tile.
                let corner =
                    _mm512_min_ps(_mm512_max_ps(_mm512_permute_ps::<0x88>(box_), origin), last);
                let cell = _mm512_cvttps_epi32(_mm512_sub_ps(corner, origin));
                let start = _mm512_madd_epi16(_mm512_packs_epi32(cell, cell), to_bytes);
                _mm512_store_si512((&raw mut (*prepared).start[n]).cast(), start);
                let e = _mm512_fmadd_ps(_mm512_permute_ps::<0x55>(corner), a, c);
                let e = _mm512_fnmadd_ps(b, _mm512_permute_ps::<0x00>(corner), e);
                _mm512_store_ps((&raw mut (*prepared).e[n]).cast(), e);
            }
            for n in 0..chunk {
                let a = _mm512_permutexvar_ps(
                    spread,
                    _mm512_castps128_ps512(_mm_loadu_ps(record(n).add(4))),
                );
                let b = _mm512_permutexvar_ps(
                    spread,
                    _mm512_castps128_ps512(_mm_loadu_ps(record(n).add(8))),
                );
                let from_corner = _mm512_fnmadd_ps(sample_x, b, _mm512_mul_ps(a, sample_y));
                let t = _mm512_xor_ps(from_corner, _mm512_set1_ps(-0.0));
                _mm512_store_ps((&raw mut (*prepared).t[n]).cast(), t);
            }
            for n in 0..chunk {
                let record = record(n);
                let b = load_four(record.add(8));
                let e = _mm512_fnmadd_ps(b, columns, load_four((*prepared).e[n].as_ptr()));
                let (e0, e1) = (_mm512_permute_ps::<0x00>(e), _mm512_permute_ps::<0x55>(e));
                let (e2, e3) = (_mm512_permute_ps::<0xaa>(e), _mm512_permute_ps::<0xff>(e));
                let mut t = [_mm512_setzero_ps(); 4];
                let mut a = [_mm512_setzero_ps(); 4];
                for i in 0..4 {
                    t[i] = load_four((*prepared).t[n][i].as_ptr());
                    a[i] = _mm512_set1_ps(*record.add(4 + i));
                }
                let block = depth.byte_add((*prepared).start[n][0] as usize);
                for v in 0..4 {
                    let inside = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t[0], e0);
                    let inside = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(inside, t[1], e1);
                    let inside = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(inside, t[2], e2);
                    let new = _mm512_maskz_sub_ps(inside, e3, t[3]);
                    let row = block.add(ROW * v);
                    _mm512_storeu_ps(row, _mm512_max_ps(_mm512_loadu_ps(row), new));
                    for i in 0..4 {
                        t[i] = _mm512_sub_ps(t[i], a[i]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Drawing large triangles
// ---------------------------------------------------------------------------------------------------------------------

/// The rows and columns of cells in a block, of which a tile has 4 x 4.
const BLOCK_ROWS: usize = 6;
const BLOCK_COLUMNS: usize = 8;

/// What the blocks of one large triangle share.
#[repr(C, align(64))]
struct Large {
    /// `T` by row of a block, then by lane of the record, then by sample: all blocks have the same.
    t: [[[f32; 4]; 4]; BLOCK_ROWS],
    /// `E` at the first column of a block, by lane of the record, then by block.
    e: [[f32; 16]; 4],
    /// The record's `B`.
    b: [f32; 4],
}

/// Blocks to draw: `entry << 8 | block << 4 | edges`, where `edges` has a bit for each edge that leaves nothing of the
/// block out and so needs no compare. The entry counts from the start of the chunk. Queueing writes whole vectors.
type BlockQueue = [u32; 16 * CHUNK + 16];

/// The first and the second edge that do need a compare, by `edges` above.
static COMPARED: [[u8; 2]; 8] = [
    [0, 1],
    [1, 2],
    [0, 2],
    [2, 2],
    [0, 1],
    [1, 1],
    [0, 0],
    [0, 0],
];

/// Draws triangles of any size: the blocks of 8 x 6 cells they may touch, two vectors a row.
///
/// The compares are what a block costs most, and in most blocks some edge passes nowhere near. That is known without
/// error and at once for the 16 blocks of the tile: `E` only rises or only falls along a row, and so does `T` down the
/// rows, whatever the rounding, so an edge leaves nothing out when the largest `T` of the block is less than `E` at both
/// ends of the row. Blocks are then queued by how many edges are left to compare, and each queue has a loop of its own
/// that never has to choose. This visits the blocks in another order than the list's, which a maximum does not show.
///
/// # Safety
///
/// As for [`raster_small`].
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
pub unsafe extern "win64" fn raster_large(
    list: *const u16,
    count: i32,
    records: *const u8,
    depth: *mut f32,
    origin: *const [f32; 4],
) {
    unsafe {
        let zero = _mm512_setzero_ps();
        let (block_width, block_height) = (
            _mm512_set1_ps(BLOCK_COLUMNS as f32),
            _mm512_set1_ps(BLOCK_ROWS as f32),
        );
        let [x, y, ..] = origin.read_unaligned();
        let (origin_x, origin_y) = (_mm512_set1_ps(x), _mm512_set1_ps(y));
        // The blocks: lane `4 * row + column`.
        let column_x = _mm512_broadcast_f32x4(_mm_setr_ps(0.0, 8.0, 16.0, 24.0));
        let row_y = _mm512_setr_ps(
            0., 0., 0., 0., 6., 6., 6., 6., 12., 12., 12., 12., 18., 18., 18., 18.,
        );
        let left = _mm512_add_ps(origin_x, column_x);
        let right = _mm512_add_ps(origin_x, _mm512_add_ps(column_x, block_width));
        let top = _mm512_add_ps(origin_y, row_y);
        let bottom = _mm512_add_ps(origin_y, _mm512_add_ps(row_y, block_height));
        let block_items = _mm512_setr_epi32(
            0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240,
        );
        // The samples: lane `4 * i + sample`, `i` a lane of the record.
        let sample_x = _mm512_broadcast_f32x4(_mm_setr_ps(x, x + 0.5, x, x + 0.5));
        let sample_y = _mm512_broadcast_f32x4(_mm_setr_ps(-y, -y, -0.5 - y, -0.5 - y));
        let spread_a = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
        let spread_b = _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11);
        // The rows of blocks: lane `4 * i + row`; then from there to the lanes of the blocks, by edge.
        let row_numbers = _mm512_broadcast_f32x4(_mm_setr_ps(0.0, 1.0, 2.0, 3.0));
        let to_blocks = [
            _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
            _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7),
            _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11),
        ];
        // By the edges that need no compare: a bit for the queue of one, of two or of three to compare. A block inside
        // all three goes to the first queue, too few to be worth a loop of their own. Lanes 8 to 15 are not used.
        let queue_bits = _mm512_setr_epi32(4, 2, 2, 1, 2, 1, 1, 1, 4, 2, 2, 1, 2, 1, 1, 1);

        let mut prepared = MaybeUninit::<[Large; CHUNK]>::uninit();
        let prepared = prepared.as_mut_ptr().cast::<Large>();
        let mut queues = MaybeUninit::<[BlockQueue; 3]>::uninit();
        let queues = queues.as_mut_ptr().cast::<BlockQueue>();
        let entries = count.max(0) as usize;
        for first in (0..entries).step_by(CHUNK) {
            let mut queued = [0; 3];
            for n in 0..(entries - first).min(CHUNK) {
                let record = records
                    .add(64 * list.add(first + n).read_unaligned() as usize)
                    .cast::<f32>();
                let entry = prepared.add(n);
                let whole = _mm512_loadu_ps(record);
                let a = _mm512_permutexvar_ps(spread_a, whole);
                let b = _mm512_permutexvar_ps(spread_b, whole);
                _mm_store_ps(
                    (&raw mut (*entry).b).cast(),
                    _mm512_extractf32x4_ps::<2>(whole),
                );

                let first_row = _mm512_fmadd_ps(sample_y, a, _mm512_mul_ps(sample_x, b));
                let mut row = first_row;
                let rows = (&raw mut (*entry).t).cast::<__m512>();
                rows.write(row);
                for v in 1..BLOCK_ROWS {
                    row = _mm512_sub_ps(row, a);
                    rows.add(v).write(row);
                }
                // The largest `T` of each lane of the record.
                let largest = _mm512_max_ps(first_row, row);
                let largest = _mm512_max_ps(largest, _mm512_permute_ps::<0xb1>(largest));
                let largest = _mm512_max_ps(largest, _mm512_permute_ps::<0x4e>(largest));

                // The edges at the corner most inside them of each row of blocks.
                let corner_x =
                    _mm512_maskz_mov_ps(_mm512_movepi32_mask(_mm512_castps_si512(b)), block_width);
                let corner_y = _mm512_mask_mov_ps(
                    block_height,
                    _mm512_movepi32_mask(_mm512_castps_si512(a)),
                    zero,
                );
                let corner = _mm512_mul_ps(b, origin_x);
                let corner = _mm512_fnmadd_ps(a, origin_y, corner);
                let corner = _mm512_fnmadd_ps(a, corner_y, corner);
                let corner = _mm512_fmadd_ps(b, corner_x, corner);
                let corner = _mm512_fnmadd_ps(_mm512_mul_ps(block_height, a), row_numbers, corner);

                let visit =
                    _mm512_cmp_ps_mask::<_CMP_GT_OQ>(right, _mm512_set1_ps(*record.add(12)));
                let visit = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(
                    visit,
                    left,
                    _mm512_set1_ps(*record.add(13)),
                );
                let visit = _mm512_mask_cmp_ps_mask::<_CMP_GT_OQ>(
                    visit,
                    bottom,
                    _mm512_set1_ps(*record.add(14)),
                );
                let mut visit = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(
                    visit,
                    top,
                    _mm512_set1_ps(*record.add(15)),
                );
                let mut items = _mm512_or_si512(block_items, _mm512_set1_epi32((n << 8) as i32));
                let bounded = is_bounded(whole);
                for i in 0..4 {
                    let a = _mm512_set1_ps(*record.add(4 + i));
                    let b = _mm512_set1_ps(*record.add(8 + i));
                    let c = _mm512_set1_ps(*record.add(i));
                    let e = _mm512_fnmadd_ps(column_x, b, _mm512_fmadd_ps(a, row_y, c));
                    _mm512_store_ps((&raw mut (*entry).e[i]).cast(), e);
                    if i == 3 {
                        break;
                    }
                    let corner = _mm512_permutexvar_ps(to_blocks[i], corner);
                    let limit = _mm512_fnmadd_ps(column_x, b, c);
                    visit = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(visit, corner, limit);
                    if bounded {
                        let last_column = _mm512_set1_ps((BLOCK_COLUMNS - 1) as f32);
                        let least = _mm512_min_ps(e, _mm512_fnmadd_ps(b, last_column, e));
                        let largest = _mm512_permutexvar_ps(to_blocks[i], largest);
                        let all_inside = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(largest, least);
                        items = _mm512_mask_or_epi32(
                            items,
                            all_inside,
                            items,
                            _mm512_set1_epi32(1 << i),
                        );
                    }
                }
                let queue_bit = _mm512_permutexvar_epi32(items, queue_bits);
                for q in 0..3 {
                    let mask =
                        _mm512_mask_test_epi32_mask(visit, queue_bit, _mm512_set1_epi32(1 << q));
                    let end = queues.add(q).cast::<i32>().add(queued[q]);
                    _mm512_storeu_epi32(end, _mm512_maskz_compress_epi32(mask, items));
                    queued[q] += count_bits(mask);
                }
            }
            draw_blocks::<1>(queues.cast(), queued[0], prepared, depth);
            draw_blocks::<2>(queues.add(1).cast(), queued[1], prepared, depth);
            draw_blocks::<3>(queues.add(2).cast(), queued[2], prepared, depth);
        }
    }
}

/// Whether the edges of a record have only numbers up to 2^60, so that nothing worked out from them is infinite or NaN:
/// a maximum may lose a NaN. Others are rare: they take a vertex that all but touches `w = 0`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
fn is_bounded(record: __m512) -> bool {
    const LANES_OF_EDGES: __mmask16 = 0x0777;
    let magnitude = _mm512_and_si512(_mm512_castps_si512(record), _mm512_set1_epi32(i32::MAX));
    let limit = _mm512_set1_epi32(0x5d80_0000);
    _mm512_mask_cmpgt_epi32_mask(LANES_OF_EDGES, magnitude, limit) == 0
}

/// Draws the blocks of a queue, comparing `EDGES` edges in each.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn draw_blocks<const EDGES: usize>(
    items: *const u32,
    count: usize,
    prepared: *const Large,
    depth: *mut f32,
) {
    unsafe {
        let zero = _mm512_setzero_ps();
        for n in 0..count {
            let item = items.add(n).read() as usize;
            let entry = prepared.add(item >> 8);
            let block = item >> 4 & 15;
            let (i0, i1) = match EDGES {
                3 => (0, 1),
                _ => (
                    COMPARED[item & 7][0] as usize,
                    COMPARED[item & 7][1] as usize,
                ),
            };
            let e0 = block_e(entry, i0, block);
            let e1 = if EDGES > 1 {
                block_e(entry, i1, block)
            } else {
                [zero; 2]
            };
            let e2 = if EDGES > 2 {
                block_e(entry, 2, block)
            } else {
                [zero; 2]
            };
            let e3 = block_e(entry, 3, block);
            let corner =
                depth.add(ROW * BLOCK_ROWS * (block / 4) + 4 * BLOCK_COLUMNS * (block % 4));
            for v in 0..BLOCK_ROWS {
                let t = (&raw const (*entry).t[v]).cast::<f32>();
                let t0 = load_four(t.add(4 * i0));
                let t1 = if EDGES > 1 {
                    load_four(t.add(4 * i1))
                } else {
                    zero
                };
                let t2 = if EDGES > 2 {
                    load_four(t.add(4 * 2))
                } else {
                    zero
                };
                let t3 = load_four(t.add(4 * 3));
                for half in 0..2 {
                    let mut inside = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t0, e0[half]);
                    if EDGES > 1 {
                        inside = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(inside, t1, e1[half]);
                    }
                    if EDGES > 2 {
                        inside = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(inside, t2, e2[half]);
                    }
                    let new = _mm512_maskz_sub_ps(inside, e3[half], t3);
                    let row = corner.add(ROW * v + 16 * half);
                    _mm512_storeu_ps(row, _mm512_max_ps(_mm512_loadu_ps(row), new));
                }
            }
        }
    }
}

/// `E` of lane `i` of the record for the eight cells of a row of a block.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,fma")]
unsafe fn block_e(entry: *const Large, i: usize, block: usize) -> [__m512; 2] {
    let columns = [
        _mm512_setr_ps(
            0., 0., 0., 0., 1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.,
        ),
        _mm512_setr_ps(
            4., 4., 4., 4., 5., 5., 5., 5., 6., 6., 6., 6., 7., 7., 7., 7.,
        ),
    ];
    unsafe {
        let b = _mm512_set1_ps(*(&raw const (*entry).b).cast::<f32>().add(i));
        let e = _mm512_set1_ps(*(&raw const (*entry).e).cast::<f32>().add(16 * i + block));
        [
            _mm512_fnmadd_ps(b, columns[0], e),
            _mm512_fnmadd_ps(b, columns[1], e),
        ]
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Bit-exact AVX2+FMA tier (Zen 3, Intel 10th-14th gen, and other non-AVX-512 x86-64 CPUs)
// Clean-room layout adapted from `84-victory-ma @ 5202b23f6` (`occlusion_recomp.rs`, GPL-3.0-or-later),
// with full pure-Rust `CUTTERS` clipping, exact `_CMP_*_OQ` predicates, sparse touched-tile writes,
// and signed `count <= 0` handling so every bit matches `reference.rs`.
// ---------------------------------------------------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx2")]
fn dup_128_avx2(v: __m128) -> __m256 {
    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(v), v)
}

/// Exact 2-step Newton-Raphson reciprocal matching `rcpps` + two FMA steps.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn rcp_nr2_avx2(x: __m128, one: __m128) -> __m128 {
    let mut r = _mm_rcp_ps(x);
    for _ in 0..2 {
        let error = _mm_fmsub_ps(r, x, one);
        r = _mm_fnmadd_ps(error, r, r);
    }
    r
}

/// Transforms up to `count` (`<= MAX_VERTICES`) vertices into clip space (exact FMA row order).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn transform_clip_avx2(
    mat_ptr: *const u8,
    verts: *const [f32; 4],
    count: usize,
    out: *mut __m128,
) {
    let (r0, r1, r2, r3) = unsafe {
        (
            _mm_loadu_ps(mat_ptr.cast()),
            _mm_loadu_ps(mat_ptr.add(0x10).cast()),
            _mm_loadu_ps(mat_ptr.add(0x20).cast()),
            _mm_loadu_ps(mat_ptr.add(0x30).cast()),
        )
    };
    for i in 0..count {
        let vp = unsafe { verts.add(i).cast::<f32>() };
        let x = unsafe { _mm_broadcast_ss(&*vp) };
        let y = unsafe { _mm_broadcast_ss(&*vp.add(1)) };
        let z = unsafe { _mm_broadcast_ss(&*vp.add(2)) };
        let p = _mm_fmadd_ps(z, r2, _mm_fmadd_ps(y, r1, _mm_fmadd_ps(x, r0, r3)));
        unsafe { out.add(i).write(p) };
    }
}

/// Projects 4 clip-space vectors to screen space in one 4-lane `rcpps` + 2x NR pass.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn project_four_avx2(
    p: [__m128; 4],
    z_scale: __m128,
    offset: __m128,
    add_offset: bool,
    one: __m128,
) -> [__m128; 4] {
    let w01 = _mm_unpackhi_ps(p[0], p[1]);
    let w23 = _mm_unpackhi_ps(p[2], p[3]);
    let ws = _mm_movehl_ps(w23, w01);
    let inv_ws = rcp_nr2_avx2(ws, one);
    let iws = [
        _mm_shuffle_ps::<0x00>(inv_ws, inv_ws),
        _mm_shuffle_ps::<0x55>(inv_ws, inv_ws),
        _mm_shuffle_ps::<0xaa>(inv_ws, inv_ws),
        _mm_shuffle_ps::<0xff>(inv_ws, inv_ws),
    ];
    let mut out = [p[0]; 4];
    for k in 0..4 {
        let v = _mm_blend_ps::<0x04>(_mm_mul_ps(iws[k], p[k]), _mm_mul_ps(p[k], z_scale));
        out[k] = if add_offset { _mm_add_ps(v, offset) } else { v };
    }
    out
}

/// Transforms and projects up to `count` (`<= MAX_VERTICES`) plain-mesh vertices, 4 at a time.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn transform_project_avx2(
    mat_ptr: *const u8,
    z_scale: f32,
    verts: *const [f32; 4],
    count: usize,
    out: *mut __m128,
) {
    let (r0, r1, r2, r3) = unsafe {
        (
            _mm_loadu_ps(mat_ptr.cast()),
            _mm_loadu_ps(mat_ptr.add(0x10).cast()),
            _mm_loadu_ps(mat_ptr.add(0x20).cast()),
            _mm_loadu_ps(mat_ptr.add(0x30).cast()),
        )
    };
    let z_scale = _mm_set1_ps(z_scale);
    let one = _mm_set1_ps(1.0);
    let zero = _mm_setzero_ps();

    let mut i = 0usize;
    while i + 4 <= count {
        let mut p = [zero; 4];
        for k in 0..4 {
            let vp = unsafe { verts.add(i + k).cast::<f32>() };
            let x = unsafe { _mm_broadcast_ss(&*vp) };
            let y = unsafe { _mm_broadcast_ss(&*vp.add(1)) };
            let z = unsafe { _mm_broadcast_ss(&*vp.add(2)) };
            p[k] = _mm_fmadd_ps(z, r2, _mm_fmadd_ps(y, r1, _mm_fmadd_ps(x, r0, r3)));
        }
        let proj = project_four_avx2(p, z_scale, zero, false, one);
        for k in 0..4 {
            unsafe { out.add(i + k).write(proj[k]) };
        }
        i += 4;
    }
    while i < count {
        let vp = unsafe { verts.add(i).cast::<f32>() };
        let x = unsafe { _mm_broadcast_ss(&*vp) };
        let y = unsafe { _mm_broadcast_ss(&*vp.add(1)) };
        let z = unsafe { _mm_broadcast_ss(&*vp.add(2)) };
        let p = _mm_fmadd_ps(z, r2, _mm_fmadd_ps(y, r1, _mm_fmadd_ps(x, r0, r3)));
        let w = _mm_shuffle_ps::<0xff>(p, p);
        let iw = rcp_nr2_avx2(w, one);
        let proj = _mm_blend_ps::<0x04>(_mm_mul_ps(iw, p), _mm_mul_ps(p, z_scale));
        unsafe { out.add(i).write(proj) };
        i += 1;
    }
}

/// View-frustum outcode matching `reference.rs`: 1 left, 2 right, 4 top, 8 bottom, 16 near.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn outcode_avx2(p: __m128) -> i32 {
    let w = _mm_shuffle_ps::<0xff>(p, p);
    let neg_w = _mm_xor_ps(w, _mm_set1_ps(-0.0));
    let lo_rhs = _mm_blend_ps::<0x04>(neg_w, _mm_set1_ps(f32::from_bits(0x38d1_b717)));
    let lo = _mm_movemask_ps(_mm_cmp_ps::<_CMP_LE_OQ>(p, lo_rhs));
    let hi_lhs = _mm_mul_ps(w, _mm_setr_ps(129.0, 73.0, 0.0, 0.0));
    let hi = _mm_movemask_ps(_mm_cmp_ps::<_CMP_LE_OQ>(hi_lhs, p));
    (lo & 1) | ((hi & 1) << 1) | ((lo & 2) << 1) | ((hi & 2) << 2) | ((lo & 4) << 2)
}

/// Clip-space front-facing test matching `reference.rs` FMA term order.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn clip_facing_avx2(a: __m128, b: __m128, c: __m128) -> bool {
    let a_yx = _mm_shuffle_ps::<0x01>(a, a);
    let a_ww = _mm_shuffle_ps::<0xff>(a, a);
    let b_yx = _mm_shuffle_ps::<0x01>(b, b);
    let b_ww = _mm_shuffle_ps::<0xff>(b, b);
    let c_yx = _mm_shuffle_ps::<0x01>(c, c);
    let c_ww = _mm_shuffle_ps::<0xff>(c, c);
    let sum = _mm_mul_ps(_mm_mul_ps(b, c_yx), a_ww);
    let sum = _mm_fmadd_ps(a, _mm_mul_ps(c_ww, b_yx), sum);
    let sum = _mm_fmadd_ps(a_yx, _mm_mul_ps(b_ww, c), sum);
    let n_lane = _mm_shuffle_ps::<0x01>(sum, sum);
    (_mm_movemask_ps(_mm_cmp_ps::<_CMP_LT_OQ>(sum, n_lane)) & 1) != 0
}

/// Bit-exact AVX2+FMA tiny-triangle sample-coverage test over the 2 x 4 cell block.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn covers_a_sample_avx2(c: __m128, a: __m128, b: __m128, bbox: __m128) -> bool {
    let two = _mm_set1_ps(2.0);
    let diff = _mm_sub_ps(_mm_shuffle_ps::<0xfe>(bbox, bbox), bbox);
    let cmp = _mm_cmp_ps::<_CMP_LE_OQ>(diff, two);
    if (!_mm_movemask_ps(cmp) & 3) != 0 {
        return true;
    }

    let sub_x = _mm_set_ps(0.5, 0.0, 0.5, 0.0);
    let sub_y = _mm_set_ps(0.5, 0.5, 0.0, 0.0);
    let sign = _mm_set1_ps(-0.0);
    let sign256 = _mm256_set1_ps(-0.0);

    let a0 = _mm_shuffle_ps::<0x00>(a, a);
    let a1 = _mm_shuffle_ps::<0x55>(a, a);
    let a2 = _mm_shuffle_ps::<0xaa>(a, a);
    let b0 = _mm_shuffle_ps::<0x00>(b, b);
    let b1 = _mm_shuffle_ps::<0x55>(b, b);
    let b2 = _mm_shuffle_ps::<0xaa>(b, b);

    let off0 = dup_128_avx2(_mm_fnmadd_ps(sub_x, b0, _mm_mul_ps(a0, sub_y)));
    let off1 = dup_128_avx2(_mm_fnmadd_ps(sub_x, b1, _mm_mul_ps(a1, sub_y)));
    let off2 = dup_128_avx2(_mm_fnmadd_ps(sub_x, b2, _mm_mul_ps(a2, sub_y)));

    let neg_b = dup_128_avx2(_mm_xor_ps(b, sign));
    let bx = _mm_shuffle_ps::<0x00>(bbox, bbox);
    let by = _mm_shuffle_ps::<0xaa>(bbox, bbox);
    let base = dup_128_avx2(_mm_fnmadd_ps(b, bx, _mm_fmadd_ps(by, a, c)));
    let q01 = _mm256_fmadd_ps(
        neg_b,
        _mm256_set_ps(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
        base,
    );
    let e0 = _mm256_shuffle_ps::<0x00>(q01, q01);
    let e1 = _mm256_shuffle_ps::<0x55>(q01, q01);
    let e2 = _mm256_shuffle_ps::<0xaa>(q01, q01);

    let mut t0 = _mm256_xor_ps(off0, sign256);
    let mut t1 = _mm256_xor_ps(off1, sign256);
    let mut t2 = _mm256_xor_ps(off2, sign256);
    let m0 = _mm256_cmp_ps::<_CMP_LT_OQ>(t0, e0);
    let m1 = _mm256_cmp_ps::<_CMP_LT_OQ>(t1, e1);
    let m2 = _mm256_cmp_ps::<_CMP_LT_OQ>(t2, e2);
    if _mm256_testz_ps(_mm256_and_ps(m1, m2), m0) == 0 {
        return true;
    }

    let neg_a = _mm_xor_ps(a, sign);
    let da0 = _mm256_broadcastss_ps(neg_a);
    let da1 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(neg_a, neg_a));
    let da2 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(neg_a, neg_a));

    t0 = _mm256_sub_ps(da0, off0);
    t1 = _mm256_sub_ps(da1, off1);
    t2 = _mm256_sub_ps(da2, off2);
    for row in 1..4usize {
        let m0 = _mm256_cmp_ps::<_CMP_LT_OQ>(t0, e0);
        let m1 = _mm256_cmp_ps::<_CMP_LT_OQ>(t1, e1);
        let m2 = _mm256_cmp_ps::<_CMP_LT_OQ>(t2, e2);
        if _mm256_testz_ps(_mm256_and_ps(m1, m2), m0) == 0 {
            return true;
        }
        if row < 3 {
            t0 = _mm256_add_ps(t0, da0);
            t1 = _mm256_add_ps(t1, da1);
            t2 = _mm256_add_ps(t2, da2);
        }
    }
    false
}

/// Bit-exact AVX2+FMA setup and 4x3 tile binning for one triangle.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn setup_and_bin_one_avx2(
    graph: *mut u8,
    number: i32,
    v0: __m128,
    v1: __m128,
    v2: __m128,
    z_limit: f32,
    flags: u32,
) -> bool {
    let zero = _mm_setzero_ps();
    let t0 = _mm_unpacklo_ps(v0, v2);
    let t1 = _mm_unpacklo_ps(v1, zero);
    let xs = _mm_unpacklo_ps(t0, t1);
    let ys = _mm_unpackhi_ps(t0, t1);

    let dx = _mm_sub_ps(xs, _mm_shuffle_ps::<0xc9>(xs, xs));
    let dy = _mm_sub_ps(ys, _mm_shuffle_ps::<0xc9>(ys, ys));

    let dx0 = _mm_shuffle_ps::<0x00>(dx, dx);
    let dy0 = _mm_shuffle_ps::<0x00>(dy, dy);
    let dx2 = _mm_shuffle_ps::<0xaa>(dx, dx);
    let dy2 = _mm_shuffle_ps::<0xaa>(dy, dy);
    let area = _mm_fmsub_ps(dx0, dy2, _mm_mul_ps(dy0, dx2));
    if (_mm_movemask_ps(_mm_cmp_ps::<_CMP_GT_OQ>(area, zero)) & 1) == 0 {
        return false;
    }

    const DOWN: i32 = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
    const TRUNCATE: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
    let floor_min = _mm_round_ps::<DOWN>(_mm_min_ps(_mm_min_ps(v0, v1), v2));
    let vmax = _mm_max_ps(_mm_max_ps(v0, v1), v2);
    let extent = _mm_sub_ps(vmax, floor_min);
    let size = _mm_cvtss_f32(_mm_max_ss(extent, _mm_movehdup_ps(extent)));
    let is_small = size <= 4.0;
    let is_tiny = size <= 2.0;

    if is_tiny {
        if flags & 1 != 0 {
            let z0 = _mm_cvtss_f32(_mm_shuffle_ps::<0xaa>(v0, v0));
            let z1 = _mm_cvtss_f32(_mm_shuffle_ps::<0xaa>(v1, v1));
            let z2 = _mm_cvtss_f32(_mm_shuffle_ps::<0xaa>(v2, v2));
            if z0 > z_limit && z1 > z_limit && z2 > z_limit {
                return false;
            }
        }
        if flags & 2 != 0 {
            let half = _mm_set1_ps(0.5);
            let r0 = _mm_round_ps::<TRUNCATE>(_mm_add_ps(v0, half));
            let r1 = _mm_round_ps::<TRUNCATE>(_mm_add_ps(v1, half));
            if (!_mm_movemask_ps(_mm_cmp_ps::<_CMP_EQ_OQ>(r0, r1)) & 3) == 0 {
                let r2 = _mm_round_ps::<TRUNCATE>(_mm_add_ps(v2, half));
                if (!_mm_movemask_ps(_mm_cmp_ps::<_CMP_EQ_OQ>(r2, r1)) & 3) == 0 {
                    return false;
                }
            }
        }
    }

    let one = _mm_set1_ps(1.0);
    let sign = _mm_set1_ps(-0.0);

    let zs = _mm_unpacklo_ps(_mm_unpackhi_ps(v0, v2), _mm_unpackhi_ps(v1, zero));
    let inv_z = rcp_nr2_avx2(zs, one);
    let dz = _mm_sub_ps(inv_z, _mm_shuffle_ps::<0xc9>(inv_z, inv_z));
    let dz0 = _mm_shuffle_ps::<0x00>(dz, dz);
    let dz2 = _mm_shuffle_ps::<0xaa>(dz, dz);

    let inv_area = rcp_nr2_avx2(area, one);
    let dz_dx = _mm_mul_ps(inv_area, _mm_fmsub_ps(dy0, dz2, _mm_mul_ps(dy2, dz0)));
    let dz_dy = _mm_mul_ps(inv_area, _mm_fmsub_ps(dx2, dz0, _mm_mul_ps(dz2, dx0)));
    let z_base = _mm_fmadd_ps(
        dz_dy,
        _mm_shuffle_ps::<0x55>(v0, v0),
        _mm_fmadd_ps(dz_dx, _mm_shuffle_ps::<0x00>(v0, v0), _mm_shuffle_ps::<0x00>(inv_z, inv_z)),
    );

    let edge_c = _mm_fnmadd_ps(ys, dx, _mm_mul_ps(dy, xs));
    let tri_c = _mm_insert_ps::<0x30>(edge_c, z_base);
    let tri_a = _mm_blend_ps::<0x08>(dx, _mm_xor_ps(sign, _mm_shuffle_ps::<0x00>(dz_dy, dz_dy)));
    let tri_b = _mm_insert_ps::<0x30>(dy, dz_dx);
    let tri_bbox = _mm_unpacklo_ps(floor_min, vmax);

    if is_tiny && (flags & 4 != 0) && !covers_a_sample_avx2(tri_c, tri_a, tri_b, tri_bbox) {
        return false;
    }

    let c32 = _mm_set1_ps(32.0);
    let c24 = _mm_set1_ps(24.0);
    let corner_x = _mm_and_ps(_mm_cmp_ps::<_CMP_LT_OQ>(tri_b, zero), c32);
    let corner_y = _mm_andnot_ps(_mm_cmp_ps::<_CMP_LT_OQ>(tri_a, zero), c24);
    let step_y24 = _mm_mul_ps(tri_a, c24);
    let lhs0 = _mm_fmsub_ps(tri_b, corner_x, _mm_mul_ps(tri_a, corner_y));
    let lhs1 = _mm_sub_ps(lhs0, step_y24);
    let lhs2 = _mm_sub_ps(lhs1, step_y24);

    let col_x_lo = _mm_set_ps(96.0, 64.0, 32.0, 0.0);
    let col_x_hi = _mm_set_ps(128.0, 96.0, 64.0, 32.0);
    let rhs0 = _mm_fnmadd_ps(col_x_lo, _mm_shuffle_ps::<0x00>(tri_b, tri_b), _mm_shuffle_ps::<0x00>(tri_c, tri_c));
    let rhs1 = _mm_fnmadd_ps(col_x_lo, _mm_shuffle_ps::<0x55>(tri_b, tri_b), _mm_shuffle_ps::<0x55>(tri_c, tri_c));
    let rhs2 = _mm_fnmadd_ps(col_x_lo, _mm_shuffle_ps::<0xaa>(tri_b, tri_b), _mm_shuffle_ps::<0xaa>(tri_c, tri_c));

    let col_ok = _mm_and_ps(
        _mm_cmp_ps::<_CMP_LT_OQ>(col_x_lo, _mm_shuffle_ps::<0x00>(vmax, vmax)),
        _mm_cmp_ps::<_CMP_LT_OQ>(_mm_shuffle_ps::<0x00>(floor_min, floor_min), col_x_hi),
    );
    let min_y = _mm_shuffle_ps::<0x55>(floor_min, floor_min);
    let max_y = _mm_shuffle_ps::<0x55>(vmax, vmax);

    let mut touched = 0i32;
    for (shift, lo, hi, lhs) in [(0, 0.0f32, 24.0f32, lhs0), (4, 24.0, 48.0, lhs1), (8, 48.0, 72.0, lhs2)] {
        let r_ok = _mm_and_ps(
            _mm_cmp_ps::<_CMP_LT_OQ>(_mm_set1_ps(lo), max_y),
            _mm_cmp_ps::<_CMP_LT_OQ>(min_y, _mm_set1_ps(hi)),
        );
        let e_ok = _mm_and_ps(
            _mm_and_ps(
                _mm_cmp_ps::<_CMP_LT_OQ>(_mm_shuffle_ps::<0x00>(lhs, lhs), rhs0),
                _mm_cmp_ps::<_CMP_LT_OQ>(_mm_shuffle_ps::<0x55>(lhs, lhs), rhs1),
            ),
            _mm_cmp_ps::<_CMP_LT_OQ>(_mm_shuffle_ps::<0xaa>(lhs, lhs), rhs2),
        );
        touched |= (_mm_movemask_ps(_mm_and_ps(_mm_and_ps(e_ok, col_ok), r_ok)) & 0x0f) << shift;
    }
    if touched == 0 {
        return false;
    }

    unsafe {
        let dst = graph.add(graph::RECORDS + 64 * number as usize).cast::<f32>();
        _mm_storeu_ps(dst, tri_c);
        _mm_storeu_ps(dst.add(4), tri_a);
        _mm_storeu_ps(dst.add(8), tri_b);
        _mm_storeu_ps(dst.add(12), tri_bbox);

        let (counts_off, step) = if is_small {
            (graph::SMALL_NEXT, -1i32)
        } else {
            (graph::LARGE_COUNT, 1i32)
        };
        let counts_ptr = graph.add(counts_off).cast::<i32>();
        let tri_id = number as u16;
        while touched != 0 {
            let t = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            let counter = counts_ptr.add(t);
            let slot = counter.read_unaligned();
            counter.write_unaligned(slot + step);
            let list = graph.add(graph::LISTS + graph::LIST_SIZE * t).cast::<u16>();
            list.offset(slot as isize).write_unaligned(tri_id);
        }
    }
    true
}

/// Bit-exact AVX2+FMA clipped-mesh cutter dispatch and projection.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn draw_crossing_avx2(
    graph: *mut u8,
    base: i32,
    mut emitted: i32,
    queued: i32,
    crossed: i32,
) -> i32 {
    const LOW: [f32; 4] = [-1.0, -1.0, 0.001, -1.0];
    const HIGH: [f32; 4] = [129.0, 73.0, 0.0, 129.0];
    const PLANES: [(i32, &[f32; 4]); 5] =
        [(16, &LOW), (1, &LOW), (2, &HIGH), (4, &LOW), (8, &HIGH)];
    let cutters = CUTTERS
        .get()
        .expect("a mesh crosses the edge of the view before set_cutters was called");
    let z_scale = _mm_set1_ps(unsafe { read(graph, graph::Z_SCALE) });
    let offset = unsafe { _mm_loadu_ps(graph.add(graph::OFFSET).cast::<f32>()) };
    let z_limit: f32 = unsafe { read(graph, graph::Z_LIMIT) };
    let flags: u32 = unsafe { read(graph, graph::FLAGS) };
    let mut src: *mut [f32; 4] = unsafe { read(graph, graph::CLIP_A) };
    let mut dst: *mut [f32; 4] = unsafe { read(graph, graph::CLIP_B) };
    let mut points = queued;
    for (cut, (bit, plane)) in cutters.iter().zip(PLANES) {
        if crossed & bit != 0 {
            points = unsafe { cut(src, points, dst, plane) };
            (src, dst) = (dst, src);
        }
    }
    let one = _mm_set1_ps(1.0);
    let triangles = points.max(0) as usize / 3;
    for k in 0..triangles {
        if base + emitted >= MAX_TRIANGLES {
            break;
        }
        let mut p = [one; 4];
        for corner in 0..3 {
            p[corner] = unsafe { _mm_loadu_ps(src.add(3 * k + corner).cast::<f32>()) };
        }
        let proj = project_four_avx2(p, z_scale, offset, true, one);
        if unsafe { setup_and_bin_one_avx2(graph, base + emitted, proj[0], proj[1], proj[2], z_limit, flags) } {
            emitted += 1;
        }
    }
    emitted
}

/// Bit-exact AVX2+FMA replacement for [`mesh`] on non-AVX-512 CPUs.
///
/// # Safety
///
/// - The processor must satisfy [`supported_avx2`].
/// - Memory and alignment contracts match [`mesh`].
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "win64" fn mesh_avx2(
    graph: *mut u8,
    verts: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    clip: u8,
) {
    let base: i32 = unsafe { read(graph, graph::TRI_COUNT) };
    if base > MAX_TRIANGLES - 3 || index_count <= 0 {
        return;
    }
    let vert_count = vert_count.clamp(0, MAX_VERTICES as i32) as usize;
    let tri_count = (index_count as usize).div_ceil(3);
    let z_scale_f: f32 = unsafe { read(graph, graph::Z_SCALE) };
    let z_limit: f32 = unsafe { read(graph, graph::Z_LIMIT) };
    let flags: u32 = unsafe { read(graph, graph::FLAGS) };
    let mat_ptr = unsafe { graph.add(graph::MATRIX) };
    let mut emitted = 0i32;

    if clip == 0 {
        let mut screen = MaybeUninit::<[__m128; MAX_VERTICES]>::uninit();
        let screen_ptr = screen.as_mut_ptr().cast::<__m128>();
        unsafe { transform_project_avx2(mat_ptr, z_scale_f, verts, vert_count, screen_ptr) };
        for k in 0..tri_count {
            let (i0, i1, i2) = unsafe {
                (
                    indices.add(3 * k).read() as usize,
                    indices.add(3 * k + 1).read() as usize,
                    indices.add(3 * k + 2).read() as usize,
                )
            };
            let (v0, v1, v2) =
                unsafe { (screen_ptr.add(i0).read(), screen_ptr.add(i1).read(), screen_ptr.add(i2).read()) };
            if unsafe { setup_and_bin_one_avx2(graph, base + emitted, v0, v1, v2, z_limit, flags) } {
                emitted += 1;
            }
            if base + emitted >= MAX_TRIANGLES {
                break;
            }
        }
    } else {
        let mut clip_verts = MaybeUninit::<[__m128; MAX_VERTICES]>::uninit();
        let clip_ptr = clip_verts.as_mut_ptr().cast::<__m128>();
        let mut codes = MaybeUninit::<[i32; MAX_VERTICES]>::uninit();
        let code_ptr = codes.as_mut_ptr().cast::<i32>();
        unsafe { transform_clip_avx2(mat_ptr, verts, vert_count, clip_ptr) };
        for v in 0..vert_count {
            let p = unsafe { clip_ptr.add(v).read() };
            unsafe { code_ptr.add(v).write(outcode_avx2(p)) };
        }
        let z_scale = _mm_set1_ps(z_scale_f);
        let offset = unsafe { _mm_loadu_ps(graph.add(graph::OFFSET).cast::<f32>()) };
        let clip_a: *mut [f32; 4] = unsafe { read(graph, graph::CLIP_A) };
        let one = _mm_set1_ps(1.0);
        let mut queued = 0i32;
        let mut crossed = 0i32;
        for k in 0..tri_count {
            let (i0, i1, i2) = unsafe {
                (
                    indices.add(3 * k).read() as usize,
                    indices.add(3 * k + 1).read() as usize,
                    indices.add(3 * k + 2).read() as usize,
                )
            };
            let (c0, c1, c2) =
                unsafe { (code_ptr.add(i0).read(), code_ptr.add(i1).read(), code_ptr.add(i2).read()) };
            if c0 & c1 & c2 != 0 {
                continue;
            }
            let (a, b, c) =
                unsafe { (clip_ptr.add(i0).read(), clip_ptr.add(i1).read(), clip_ptr.add(i2).read()) };
            if !clip_facing_avx2(a, b, c) {
                continue;
            }
            let any = c0 | c1 | c2;
            if any == 0 {
                if base + emitted >= MAX_TRIANGLES {
                    continue;
                }
                let proj = project_four_avx2([a, b, c, one], z_scale, offset, true, one);
                if unsafe {
                    setup_and_bin_one_avx2(graph, base + emitted, proj[0], proj[1], proj[2], z_limit, flags)
                } {
                    emitted += 1;
                }
            } else {
                if queued <= MAX_QUEUED {
                    unsafe {
                        _mm_storeu_ps(clip_a.add(queued as usize).cast::<f32>(), a);
                        _mm_storeu_ps(clip_a.add(queued as usize + 1).cast::<f32>(), b);
                        _mm_storeu_ps(clip_a.add(queued as usize + 2).cast::<f32>(), c);
                    }
                    queued += 3;
                }
                crossed |= any;
            }
        }
        if queued != 0 {
            emitted = unsafe { draw_crossing_avx2(graph, base, emitted, queued, crossed) };
        }
    }

    unsafe {
        graph
            .add(graph::TRI_COUNT)
            .cast::<i32>()
            .write_unaligned(base + emitted);
    }
}

/// Bit-exact AVX2+FMA replacement for [`raster_small`] on non-AVX-512 CPUs.
///
/// # Safety
///
/// - The processor must satisfy [`supported_avx2`].
/// - Memory and count contracts match [`raster_small`] (`count` is treated as signed).
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "win64" fn raster_small_avx2(
    list: *const u16,
    count: u32,
    records: *const u8,
    depth: *mut f32,
    origin: *const [f32; 4],
) {
    let entries = (count as i32).max(0) as usize;
    if entries == 0 {
        return;
    }
    let orig = unsafe { _mm_loadu_ps(origin.cast()) };
    let tile_xy = _mm_permute_ps::<0x50>(orig); // [ox, ox, oy, oy]
    let tile_xy_max = _mm_add_ps(tile_xy, _mm_set_ps(20.0, 20.0, 28.0, 28.0));

    let sub_x = _mm_set_ps(0.5, 0.0, 0.5, 0.0);
    let sub_y = _mm_set_ps(0.5, 0.5, 0.0, 0.0);
    let sign = _mm_set1_ps(-0.0);
    let sign256 = _mm256_set1_ps(-0.0);
    let q01_mul = _mm256_set_ps(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    let q23_mul = _mm256_set_ps(3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0);

    for i in 0..entries {
        let tri_idx = unsafe { list.add(i).read_unaligned() as usize };
        let tp = unsafe { records.add(tri_idx << 6).cast::<f32>() };
        let (c, a, b, bbox) = unsafe {
            (
                _mm_loadu_ps(tp),
                _mm_loadu_ps(tp.add(4)),
                _mm_loadu_ps(tp.add(8)),
                _mm_loadu_ps(tp.add(12)),
            )
        };

        let off0 = dup_128_avx2(_mm_fnmadd_ps(sub_x, _mm_shuffle_ps::<0x00>(b, b), _mm_mul_ps(sub_y, _mm_shuffle_ps::<0x00>(a, a))));
        let off1 = dup_128_avx2(_mm_fnmadd_ps(sub_x, _mm_shuffle_ps::<0x55>(b, b), _mm_mul_ps(sub_y, _mm_shuffle_ps::<0x55>(a, a))));
        let off2 = dup_128_avx2(_mm_fnmadd_ps(sub_x, _mm_shuffle_ps::<0xaa>(b, b), _mm_mul_ps(sub_y, _mm_shuffle_ps::<0xaa>(a, a))));
        let offz = dup_128_avx2(_mm_fnmadd_ps(sub_x, _mm_shuffle_ps::<0xff>(b, b), _mm_mul_ps(sub_y, _mm_shuffle_ps::<0xff>(a, a))));

        let clamped = _mm_min_ps(_mm_max_ps(bbox, tile_xy), tile_xy_max);
        let offs_i = _mm_cvttps_epi32(_mm_sub_ps(clamped, tile_xy));
        let x_off = _mm_cvtsi128_si32(offs_i) as usize;
        let y_off = _mm_extract_epi32::<2>(offs_i) as usize;
        let row0_ptr = unsafe { depth.add(ROW * y_off + 4 * x_off) };

        let bx = _mm_shuffle_ps::<0x00>(clamped, clamped);
        let by = _mm_shuffle_ps::<0xaa>(clamped, clamped);
        let base = dup_128_avx2(_mm_fnmadd_ps(b, bx, _mm_fmadd_ps(by, a, c)));
        let neg_b = dup_128_avx2(_mm_xor_ps(sign, b));
        let q01 = _mm256_fmadd_ps(neg_b, q01_mul, base);
        let q23 = _mm256_fmadd_ps(neg_b, q23_mul, base);

        let (e0_lo, e1_lo) = (_mm256_shuffle_ps::<0x00>(q01, q01), _mm256_shuffle_ps::<0x55>(q01, q01));
        let (e2_lo, zz_lo) = (_mm256_shuffle_ps::<0xaa>(q01, q01), _mm256_shuffle_ps::<0xff>(q01, q01));
        let (e0_hi, e1_hi) = (_mm256_shuffle_ps::<0x00>(q23, q23), _mm256_shuffle_ps::<0x55>(q23, q23));
        let (e2_hi, zz_hi) = (_mm256_shuffle_ps::<0xaa>(q23, q23), _mm256_shuffle_ps::<0xff>(q23, q23));

        // Row 0.
        {
            let t0 = _mm256_xor_ps(sign256, off0);
            let t1 = _mm256_xor_ps(sign256, off1);
            let t2 = _mm256_xor_ps(sign256, off2);
            let m_lo = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(t0, e0_lo),
                _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(t1, e1_lo), _mm256_cmp_ps::<_CMP_LT_OQ>(t2, e2_lo)),
            );
            let m_hi = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(t0, e0_hi),
                _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(t1, e1_hi), _mm256_cmp_ps::<_CMP_LT_OQ>(t2, e2_hi)),
            );
            let d_lo = _mm256_and_ps(_mm256_add_ps(zz_lo, offz), m_lo);
            let d_hi = _mm256_and_ps(_mm256_add_ps(zz_hi, offz), m_hi);
            unsafe {
                let o_lo = _mm256_loadu_ps(row0_ptr);
                let o_hi = _mm256_loadu_ps(row0_ptr.add(8));
                _mm256_storeu_ps(row0_ptr, _mm256_max_ps(o_lo, d_lo));
                _mm256_storeu_ps(row0_ptr.add(8), _mm256_max_ps(o_hi, d_hi));
            }
        }

        let neg_a = _mm_xor_ps(sign, a);
        let da0 = _mm256_broadcastss_ps(neg_a);
        let da1 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(neg_a, neg_a));
        let da2 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(neg_a, neg_a));
        let da3 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xff>(neg_a, neg_a));

        let mut t0 = _mm256_sub_ps(da0, off0);
        let mut t1 = _mm256_sub_ps(da1, off1);
        let mut t2 = _mm256_sub_ps(da2, off2);
        let mut tz = _mm256_sub_ps(da3, offz);

        for row in 1..4usize {
            let m_lo = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(t0, e0_lo),
                _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(t1, e1_lo), _mm256_cmp_ps::<_CMP_LT_OQ>(t2, e2_lo)),
            );
            let m_hi = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(t0, e0_hi),
                _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(t1, e1_hi), _mm256_cmp_ps::<_CMP_LT_OQ>(t2, e2_hi)),
            );
            let d_lo = _mm256_and_ps(m_lo, _mm256_sub_ps(zz_lo, tz));
            let d_hi = _mm256_and_ps(m_hi, _mm256_sub_ps(zz_hi, tz));
            unsafe {
                let p = row0_ptr.add(row * ROW);
                let o_lo = _mm256_loadu_ps(p);
                let o_hi = _mm256_loadu_ps(p.add(8));
                _mm256_storeu_ps(p, _mm256_max_ps(o_lo, d_lo));
                _mm256_storeu_ps(p.add(8), _mm256_max_ps(o_hi, d_hi));
            }
            if row < 3 {
                t0 = _mm256_add_ps(t0, da0);
                t1 = _mm256_add_ps(t1, da1);
                t2 = _mm256_add_ps(t2, da2);
                tz = _mm256_add_ps(tz, da3);
            }
        }
    }
}

/// Bit-exact AVX2+FMA replacement for [`raster_large`] on non-AVX-512 CPUs.
///
/// # Safety
///
/// - The processor must satisfy [`supported_avx2`].
/// - Memory and count contracts match [`raster_large`].
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "win64" fn raster_large_avx2(
    list: *const u16,
    count: i32,
    records: *const u8,
    depth: *mut f32,
    origin: *const [f32; 4],
) {
    if count <= 0 {
        return;
    }
    let orig = unsafe { _mm_loadu_ps(origin.cast()) };
    let tile_x = _mm_shuffle_ps::<0x00>(orig, orig);
    let tile_y = _mm_shuffle_ps::<0x55>(orig, orig);

    let sub_x_base = _mm_add_ps(tile_x, _mm_set_ps(0.5, 0.0, 0.5, 0.0));
    let sub_y_neg = _mm_sub_ps(_mm_set_ps(-0.5, -0.5, -0.0, -0.0), tile_y);

    let sub_x_lo = _mm_add_ps(tile_x, _mm_set_ps(24.0, 16.0, 8.0, 0.0));
    let sub_x_hi = _mm_add_ps(tile_x, _mm_set_ps(32.0, 24.0, 16.0, 8.0));
    let sub_y_lo = _mm_add_ps(tile_y, _mm_set_ps(18.0, 12.0, 6.0, 0.0));
    let sub_y_hi = _mm_add_ps(tile_y, _mm_set_ps(24.0, 18.0, 12.0, 6.0));

    let sign = _mm_set1_ps(-0.0);
    let eight = _mm_set1_ps(8.0);
    let six = _mm_set1_ps(6.0);
    let col_offs256 = _mm256_set_ps(24.0, 16.0, 8.0, 0.0, 24.0, 16.0, 8.0, 0.0);
    let r01_mul = _mm256_set_ps(-1.0, -1.0, -1.0, -1.0, -0.0, -0.0, -0.0, -0.0);
    let r23_mul = _mm256_set_ps(-3.0, -3.0, -3.0, -3.0, -2.0, -2.0, -2.0, -2.0);
    let q01_mul = _mm256_set_ps(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    let q23_mul = _mm256_set_ps(3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0);
    let q45_mul = _mm256_set_ps(5.0, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0, 4.0);
    let q67_mul = _mm256_set_ps(7.0, 7.0, 7.0, 7.0, 6.0, 6.0, 6.0, 6.0);

    for i in 0..(count as usize) {
        let tri_idx = unsafe { list.add(i).read_unaligned() as usize };
        let tp = unsafe { records.add(tri_idx << 6).cast::<f32>() };
        let (c, a, b, bbox) = unsafe {
            (
                _mm_loadu_ps(tp),
                _mm_loadu_ps(tp.add(4)),
                _mm_loadu_ps(tp.add(8)),
                _mm_loadu_ps(tp.add(12)),
            )
        };

        let min_x = _mm_shuffle_ps::<0x00>(bbox, bbox);
        let max_x = _mm_shuffle_ps::<0x55>(bbox, bbox);
        let min_y = _mm_shuffle_ps::<0xaa>(bbox, bbox);
        let max_y = _mm_shuffle_ps::<0xff>(bbox, bbox);

        let col_ok4 = (_mm_movemask_ps(_mm_and_ps(
            _mm_cmp_ps::<_CMP_LT_OQ>(min_x, sub_x_hi),
            _mm_cmp_ps::<_CMP_LT_OQ>(sub_x_lo, max_x),
        )) & 0x0f) as u16;
        let row_ok4 = _mm_movemask_ps(_mm_and_ps(
            _mm_cmp_ps::<_CMP_LT_OQ>(min_y, sub_y_hi),
            _mm_cmp_ps::<_CMP_LT_OQ>(sub_y_lo, max_y),
        )) & 0x0f;
        let bbox_mask16 = (col_ok4 | (col_ok4 << 4) | (col_ok4 << 8) | (col_ok4 << 12))
            & ((if row_ok4 & 1 != 0 { 0x000f_u16 } else { 0 })
                | (if row_ok4 & 2 != 0 { 0x00f0_u16 } else { 0 })
                | (if row_ok4 & 4 != 0 { 0x0f00_u16 } else { 0 })
                | (if row_ok4 & 8 != 0 { 0xf000_u16 } else { 0 }));
        if bbox_mask16 == 0 {
            continue;
        }

        let neg_b = _mm_xor_ps(sign, b);
        let neg_a = _mm_xor_ps(sign, a);
        let corner_x = _mm_and_ps(_mm_cmp_ps::<_CMP_LT_OQ>(b, neg_b), eight);
        let corner_y = _mm_andnot_ps(_mm_cmp_ps::<_CMP_LT_OQ>(a, neg_a), six);

        let mut corner_e = _mm_mul_ps(b, tile_x);
        corner_e = _mm_fnmadd_ps(a, tile_y, corner_e);
        corner_e = _mm_fnmadd_ps(a, corner_y, corner_e);
        corner_e = _mm_fmadd_ps(b, corner_x, corner_e);

        let step6a = dup_128_avx2(_mm_mul_ps(six, a));
        let ce256 = dup_128_avx2(corner_e);
        let rows01 = _mm256_fmadd_ps(step6a, r01_mul, ce256);
        let rows23 = _mm256_fmadd_ps(step6a, r23_mul, ce256);

        let rhs0 = _mm256_fmadd_ps(col_offs256, _mm256_broadcastss_ps(neg_b), _mm256_broadcastss_ps(c));
        let rhs1 = _mm256_fmadd_ps(
            col_offs256,
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(neg_b, neg_b)),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(c, c)),
        );
        let rhs2 = _mm256_fmadd_ps(
            col_offs256,
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(neg_b, neg_b)),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(c, c)),
        );

        let hit01 = _mm256_movemask_ps(_mm256_and_ps(
            _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_shuffle_ps::<0x00>(rows01, rows01), rhs0),
                _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_shuffle_ps::<0x55>(rows01, rows01), rhs1),
            ),
            _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_shuffle_ps::<0xaa>(rows01, rows01), rhs2),
        )) as u16;
        let hit23 = _mm256_movemask_ps(_mm256_and_ps(
            _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_shuffle_ps::<0x00>(rows23, rows23), rhs0),
                _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_shuffle_ps::<0x55>(rows23, rows23), rhs1),
            ),
            _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_shuffle_ps::<0xaa>(rows23, rows23), rhs2),
        )) as u16;

        let mut active_mask = (hit01 | (hit23 << 8)) & bbox_mask16;
        if active_mask == 0 {
            continue;
        }

        let r0_e0 = _mm_fmadd_ps(sub_y_neg, _mm_shuffle_ps::<0x00>(a, a), _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0x00>(b, b)));
        let r0_e1 = _mm_fmadd_ps(sub_y_neg, _mm_shuffle_ps::<0x55>(a, a), _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0x55>(b, b)));
        let r0_e2 = _mm_fmadd_ps(sub_y_neg, _mm_shuffle_ps::<0xaa>(a, a), _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0xaa>(b, b)));
        let r0_zz = _mm_fmadd_ps(sub_y_neg, _mm_shuffle_ps::<0xff>(a, a), _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0xff>(b, b)));

        let da0 = _mm_shuffle_ps::<0x00>(neg_a, neg_a);
        let da1 = _mm_shuffle_ps::<0x55>(neg_a, neg_a);
        let da2 = _mm_shuffle_ps::<0xaa>(neg_a, neg_a);
        let da3 = _mm_shuffle_ps::<0xff>(neg_a, neg_a);
        let neg_b256 = dup_128_avx2(neg_b);

        while active_mask != 0 {
            let sub = active_mask.trailing_zeros() as usize;
            active_mask &= active_mask - 1;
            let sx = sub & 3;
            let sy = sub >> 2;

            let sub_ox = _mm_set1_ps((sx * BLOCK_COLUMNS) as f32);
            let sub_oy = _mm_set1_ps((sy * BLOCK_ROWS) as f32);
            let sub_base = dup_128_avx2(_mm_fnmadd_ps(sub_ox, b, _mm_fmadd_ps(a, sub_oy, c)));

            let q01 = _mm256_fmadd_ps(neg_b256, q01_mul, sub_base);
            let q23 = _mm256_fmadd_ps(neg_b256, q23_mul, sub_base);
            let q45 = _mm256_fmadd_ps(neg_b256, q45_mul, sub_base);
            let q67 = _mm256_fmadd_ps(neg_b256, q67_mul, sub_base);

            let (e0_0, e1_0, e2_0, zz_0) = (
                _mm256_shuffle_ps::<0x00>(q01, q01),
                _mm256_shuffle_ps::<0x55>(q01, q01),
                _mm256_shuffle_ps::<0xaa>(q01, q01),
                _mm256_shuffle_ps::<0xff>(q01, q01),
            );
            let (e0_1, e1_1, e2_1, zz_1) = (
                _mm256_shuffle_ps::<0x00>(q23, q23),
                _mm256_shuffle_ps::<0x55>(q23, q23),
                _mm256_shuffle_ps::<0xaa>(q23, q23),
                _mm256_shuffle_ps::<0xff>(q23, q23),
            );
            let (e0_2, e1_2, e2_2, zz_2) = (
                _mm256_shuffle_ps::<0x00>(q45, q45),
                _mm256_shuffle_ps::<0x55>(q45, q45),
                _mm256_shuffle_ps::<0xaa>(q45, q45),
                _mm256_shuffle_ps::<0xff>(q45, q45),
            );
            let (e0_3, e1_3, e2_3, zz_3) = (
                _mm256_shuffle_ps::<0x00>(q67, q67),
                _mm256_shuffle_ps::<0x55>(q67, q67),
                _mm256_shuffle_ps::<0xaa>(q67, q67),
                _mm256_shuffle_ps::<0xff>(q67, q67),
            );

            let sub_ptr = unsafe { depth.add(sy * ROW * BLOCK_ROWS + sx * 4 * BLOCK_COLUMNS) };
            let mut cur_e0 = r0_e0;
            let mut cur_e1 = r0_e1;
            let mut cur_e2 = r0_e2;
            let mut cur_zz = r0_zz;

            for row in 0..BLOCK_ROWS {
                let re0 = dup_128_avx2(cur_e0);
                let re1 = dup_128_avx2(cur_e1);
                let re2 = dup_128_avx2(cur_e2);
                let rzz = dup_128_avx2(cur_zz);
                let row_ptr = unsafe { sub_ptr.add(row * ROW) };

                for (off, e0, e1, e2, zz) in [
                    (0usize, e0_0, e1_0, e2_0, zz_0),
                    (8, e0_1, e1_1, e2_1, zz_1),
                    (16, e0_2, e1_2, e2_2, zz_2),
                    (24, e0_3, e1_3, e2_3, zz_3),
                ] {
                    let m = _mm256_and_ps(
                        _mm256_and_ps(
                            _mm256_cmp_ps::<_CMP_LT_OQ>(re0, e0),
                            _mm256_cmp_ps::<_CMP_LT_OQ>(re1, e1),
                        ),
                        _mm256_cmp_ps::<_CMP_LT_OQ>(re2, e2),
                    );
                    let d = _mm256_and_ps(m, _mm256_sub_ps(zz, rzz));
                    unsafe {
                        let p = row_ptr.add(off);
                        let old = _mm256_loadu_ps(p);
                        _mm256_storeu_ps(p, _mm256_max_ps(old, d));
                    }
                }
                if row + 1 < BLOCK_ROWS {
                    cur_e0 = _mm_add_ps(cur_e0, da0);
                    cur_e1 = _mm_add_ps(cur_e1, da1);
                    cur_e2 = _mm_add_ps(cur_e2, da2);
                    cur_zz = _mm_add_ps(cur_zz, da3);
                }
            }
        }
    }
}
