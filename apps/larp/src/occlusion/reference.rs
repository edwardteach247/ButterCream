//! The same behaviour one triangle and one sample at a time, written straight from the description and as slow as it
//! likes. The tests hold the AVX-512 code to it bit for bit.

#![allow(clippy::needless_range_loop)] // The loops keep the description's subscripts.

use super::raster::{Cut, graph};
use std::arch::x86_64::{_mm_cvtss_f32, _mm_rcp_ss, _mm_set_ss};

type Point = [f32; 4];

/// Where the four samples of a cell stand.
const SAMPLE_X: [f32; 4] = [0.0, 0.5, 0.0, 0.5];
const SAMPLE_Y: [f32; 4] = [0.0, 0.0, 0.5, 0.5];

/// One multiplication and one addition with a single rounding.
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// The x86 minimum: the second operand unless the first is smaller.
fn min(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// The x86 maximum: the second operand unless the first is larger.
fn max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// The reciprocal: the processor's 12-bit estimate and two Newton steps.
fn rcp(x: f32) -> f32 {
    // SAFETY: SSE is part of x86-64.
    let mut r = unsafe { _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x))) };
    for _ in 0..2 {
        let e = fma(r, x, -1.0);
        r = fma(-e, r, r);
    }
    r
}

unsafe fn load<T>(at: *const u8, offset: usize) -> T {
    unsafe { at.add(offset).cast::<T>().read_unaligned() }
}

unsafe fn store<T>(at: *mut u8, offset: usize, value: T) {
    unsafe { at.add(offset).cast::<T>().write_unaligned(value) }
}

/// Part 1 (and part 4 when `clip` is not 0).
pub unsafe fn mesh(
    g: *mut u8,
    verts: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    clip: u8,
    cutters: &[Cut; 5],
) {
    unsafe {
        let base: i32 = load(g, graph::TRI_COUNT);
        if base > 0x6fd {
            return;
        }
        let rows: [Point; 4] = load(g, graph::MATRIX);
        let z_scale: f32 = load(g, graph::Z_SCALE);
        let mut points = Vec::new();
        for v in 0..vert_count.max(0) as usize {
            let [x, y, z, _] = *verts.add(v);
            let mut p = [0.0; 4];
            for lane in 0..4 {
                p[lane] = fma(x, rows[0][lane], rows[3][lane]);
                p[lane] = fma(y, rows[1][lane], p[lane]);
                p[lane] = fma(z, rows[2][lane], p[lane]);
            }
            points.push(p);
        }
        let mut triangles = Vec::new();
        let mut k = 0;
        while 3 * k < index_count {
            triangles.push([0, 1, 2].map(|i| *indices.add(3 * k as usize + i) as usize));
            k += 1;
        }

        let emitted = if clip != 0 {
            clipped(g, base, &points, &triangles, cutters)
        } else {
            let screen: Vec<[f32; 3]> = points
                .iter()
                .map(|p| {
                    let iw = rcp(p[3]);
                    [iw * p[0], iw * p[1], p[2] * z_scale]
                })
                .collect();
            let mut emitted = 0;
            for t in &triangles {
                if setup(g, base + emitted, t.map(|v| screen[v])) {
                    emitted += 1;
                }
                if base + emitted >= 0x700 {
                    break;
                }
            }
            emitted
        };
        store(g, graph::TRI_COUNT, base + emitted);
    }
}

/// Part 4.
unsafe fn clipped(
    g: *mut u8,
    base: i32,
    points: &[Point],
    triangles: &[[usize; 3]],
    cutters: &[Cut; 5],
) -> i32 {
    unsafe {
        let z_scale: f32 = load(g, graph::Z_SCALE);
        let offset: Point = load(g, graph::OFFSET);
        let clip_a: *mut Point = load(g, graph::CLIP_A);
        let clip_b: *mut Point = load(g, graph::CLIP_B);
        let project = |p: Point| {
            let iw = rcp(p[3]);
            [
                iw * p[0] + offset[0],
                iw * p[1] + offset[1],
                p[2] * z_scale + offset[2],
            ]
        };
        let code = |p: Point| {
            let w = p[3];
            let mut code = 0;
            if p[0] <= -w {
                code |= 1;
            }
            if 129.0 * w <= p[0] {
                code |= 2;
            }
            if p[1] <= -w {
                code |= 4;
            }
            if 73.0 * w <= p[1] {
                code |= 8;
            }
            if p[2] <= f32::from_bits(0x38d1_b717) {
                code |= 16;
            }
            code
        };

        let mut emitted = 0;
        let mut queued = 0;
        let mut crossed = 0;
        for t in triangles {
            let [a, b, c] = t.map(|v| points[v]);
            if code(a) & code(b) & code(c) != 0 {
                continue;
            }
            const X: usize = 0;
            const Y: usize = 1;
            const W: usize = 3;
            let p = fma(
                a[Y],
                b[W] * c[X],
                fma(a[X], c[W] * b[Y], (b[X] * c[Y]) * a[W]),
            );
            let n = fma(
                a[X],
                b[W] * c[Y],
                fma(a[Y], c[W] * b[X], (b[Y] * c[X]) * a[W]),
            );
            if p < n {
                let any = code(a) | code(b) | code(c);
                if any == 0 {
                    if emitted + base > 0x6ff {
                        continue;
                    }
                    if setup(g, base + emitted, [a, b, c].map(project)) {
                        emitted += 1;
                    }
                } else {
                    if queued <= 0x2f4 {
                        for (i, p) in [a, b, c].into_iter().enumerate() {
                            clip_a.add(queued as usize + i).write_unaligned(p);
                        }
                        queued += 3;
                    }
                    crossed |= any;
                }
            }
        }

        if queued != 0 {
            let low = [-1.0, -1.0, 0.001, -1.0];
            let high = [129.0, 73.0, 0.0, 129.0];
            let (mut src, mut dst) = (clip_a, clip_b);
            let mut n = queued;
            for (cut, (bit, plane)) in
                cutters
                    .iter()
                    .zip([(16, low), (1, low), (2, high), (4, low), (8, high)])
            {
                if crossed & bit != 0 {
                    n = cut(src, n, dst, &plane);
                    (src, dst) = (dst, src);
                }
            }
            for k in 0..n as usize / 3 {
                if emitted + base >= 0x700 {
                    break;
                }
                let t = [0, 1, 2].map(|i| project(src.add(3 * k + i).read_unaligned()));
                if setup(g, base + emitted, t) {
                    emitted += 1;
                }
            }
        }
        emitted
    }
}

/// Part 2: accepts or rejects one triangle.
unsafe fn setup(g: *mut u8, number: i32, v: [[f32; 3]; 3]) -> bool {
    unsafe {
        let z_limit: f32 = load(g, graph::Z_LIMIT);
        let flags: u32 = load(g, graph::FLAGS);
        let x = v.map(|p| p[0]);
        let y = v.map(|p| p[1]);
        let z = v.map(|p| p[2]);
        let next = |i: usize| (i + 1) % 3;
        let dx = [0, 1, 2].map(|i| x[i] - x[next(i)]);
        let dy = [0, 1, 2].map(|i| y[i] - y[next(i)]);

        let area = fma(dx[0], dy[2], -(dy[0] * dx[2]));
        if area <= 0.0 || area.is_nan() {
            return false;
        }

        let min_x = min(min(x[0], x[1]), x[2]).floor();
        let min_y = min(min(y[0], y[1]), y[2]).floor();
        let max_x = max(max(x[0], x[1]), x[2]);
        let max_y = max(max(y[0], y[1]), y[2]);
        let size = max(max_x - min_x, max_y - min_y);
        let small = size <= 4.0;
        let tiny = size <= 2.0;

        if tiny && flags & 1 != 0 && z[0] > z_limit && z[1] > z_limit && z[2] > z_limit {
            return false;
        }
        if tiny && flags & 2 != 0 {
            let rx = x.map(|v| (v + 0.5).trunc());
            let ry = y.map(|v| (v + 0.5).trunc());
            if rx[0] == rx[1] && rx[1] == rx[2] && ry[0] == ry[1] && ry[1] == ry[2] {
                return false;
            }
        }

        let q = z.map(rcp);
        let dq = [0, 1, 2].map(|i| q[i] - q[next(i)]);
        let ia = rcp(area);
        let zx = ia * fma(dy[0], dq[2], -(dy[2] * dq[0]));
        let zy = ia * fma(dx[2], dq[0], -(dq[2] * dx[0]));
        let z0 = fma(zy, y[0], fma(zx, x[0], q[0]));

        let a = [dx[0], dx[1], dx[2], -zy];
        let b = [dy[0], dy[1], dy[2], zx];
        let edge = [0, 1, 2].map(|i| fma(-y[i], dx[i], dy[i] * x[i]));
        let c = [edge[0], edge[1], edge[2], z0];
        let bounds = [min_x, max_x, min_y, max_y];

        if tiny && flags & 4 != 0 && !covers_a_sample(a, b, c, bounds) {
            return false;
        }

        let mut touched = [false; 12];
        for r in 0..3 {
            for col in 0..4 {
                let (left, top) = (32.0 * col as f32, 24.0 * r as f32);
                let mut touch =
                    left < max_x && min_x < left + 32.0 && top < max_y && min_y < top + 24.0;
                for i in 0..3 {
                    let cx = if b[i] < 0.0 { 32.0 } else { 0.0 };
                    let cy = if a[i] < 0.0 { 0.0 } else { 24.0 };
                    let mut l = fma(b[i], cx, -(a[i] * cy));
                    for _ in 0..r {
                        l -= 24.0 * a[i];
                    }
                    touch &= l < fma(-left, b[i], c[i]);
                }
                touched[4 * r + col] = touch;
            }
        }
        if touched == [false; 12] {
            return false;
        }

        let record = graph::RECORDS + 64 * number as usize;
        for (field, value) in [c, a, b, bounds].into_iter().enumerate() {
            store(g, record + 16 * field, value);
        }
        for t in (0..12).filter(|&t| touched[t]) {
            let (counter, step) = if small {
                (graph::SMALL_NEXT, -1)
            } else {
                (graph::LARGE_COUNT, 1)
            };
            let at: i32 = load(g, counter + 4 * t);
            store(
                g,
                graph::LISTS + graph::LIST_SIZE * t + 2 * at as usize,
                number as u16,
            );
            store(g, counter + 4 * t, at + step);
        }
        true
    }
}

/// `S[i][s]` of the description.
fn sample_offsets(a: [f32; 4], b: [f32; 4]) -> [[f32; 4]; 4] {
    [0, 1, 2, 3].map(|i| [0, 1, 2, 3].map(|s| fma(-SAMPLE_X[s], b[i], a[i] * SAMPLE_Y[s])))
}

fn covers_a_sample(
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    [min_x, max_x, min_y, max_y]: [f32; 4],
) -> bool {
    if !(min_y - min_x <= 2.0 && max_y - max_x <= 2.0) {
        return true;
    }
    let s = sample_offsets(a, b);
    let e = |i: usize, u: usize| fma(-b[i], u as f32, fma(-b[i], min_x, fma(min_y, a[i], c[i])));
    let mut t = [[0.0; 4]; 3];
    for v in 0..4 {
        for i in 0..3 {
            for k in 0..4 {
                t[i][k] = match v {
                    0 => -s[i][k],
                    1 => -a[i] - s[i][k],
                    _ => t[i][k] + (-a[i]),
                };
            }
        }
        for u in 0..2 {
            for k in 0..4 {
                if (0..3).all(|i| t[i][k] < e(i, u)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Writes one sample: the nearer of the old depth and the new one, 0 where the triangle does not cover it.
unsafe fn write_sample(depth: *mut f32, at: usize, covered: bool, d: f32) {
    unsafe {
        let old = depth.add(at).read_unaligned();
        depth
            .add(at)
            .write_unaligned(max(old, if covered { d } else { 0.0 }));
    }
}

/// Part 3, small triangles.
pub unsafe fn raster_small(
    list: *const u16,
    count: u32,
    records: *const u8,
    depth: *mut f32,
    origin: *const [f32; 4],
) {
    unsafe {
        let [ox, oy, ..] = *origin;
        for k in 0..count as usize {
            let record = 64 * list.add(k).read_unaligned() as usize;
            let [c, a, b, bounds]: [[f32; 4]; 4] = load(records, record);
            let kx = min(max(bounds[0], ox), ox + 28.0);
            let ky = min(max(bounds[2], oy), oy + 20.0);
            let (column, row) = ((kx - ox) as usize, (ky - oy) as usize);
            let s = sample_offsets(a, b);
            let e = |i: usize, u: usize| fma(-b[i], u as f32, fma(-b[i], kx, fma(ky, a[i], c[i])));
            let mut t = [[0.0; 4]; 4];
            for v in 0..4 {
                for i in 0..4 {
                    for k in 0..4 {
                        t[i][k] = match v {
                            0 => -s[i][k],
                            1 => -a[i] - s[i][k],
                            _ => t[i][k] + (-a[i]),
                        };
                    }
                }
                for u in 0..4 {
                    for k in 0..4 {
                        let covered = (0..3).all(|i| t[i][k] < e(i, u));
                        let d = if v == 0 {
                            e(3, u) + s[3][k]
                        } else {
                            e(3, u) - t[3][k]
                        };
                        write_sample(depth, 128 * (row + v) + 4 * (column + u) + k, covered, d);
                    }
                }
            }
        }
    }
}

/// Part 3, large triangles.
pub unsafe fn raster_large(
    list: *const u16,
    count: i32,
    records: *const u8,
    depth: *mut f32,
    origin: *const [f32; 4],
) {
    unsafe {
        let [ox, oy, ..] = *origin;
        for k in 0..count.max(0) as usize {
            let record = 64 * list.add(k).read_unaligned() as usize;
            let [c, a, b, [min_x, max_x, min_y, max_y]]: [[f32; 4]; 4] = load(records, record);
            for block in 0..16 {
                let (col, r) = ((block % 4) as f32, (block / 4) as f32);
                let mut visited = min_x < ox + 8.0 * (col + 1.0)
                    && ox + 8.0 * col < max_x
                    && min_y < oy + 6.0 * (r + 1.0)
                    && oy + 6.0 * r < max_y;
                for i in 0..3 {
                    let cx = if b[i] < -b[i] { 8.0 } else { 0.0 };
                    let cy = if a[i] < -a[i] { 0.0 } else { 6.0 };
                    let mut m = b[i] * ox;
                    m = fma(-a[i], oy, m);
                    m = fma(-a[i], cy, m);
                    m = fma(b[i], cx, m);
                    visited &= fma(6.0 * a[i], -r, m) < fma(8.0 * col, -b[i], c[i]);
                }
                if !visited {
                    continue;
                }
                let e = |i: usize, u: usize| {
                    fma(
                        -b[i],
                        u as f32,
                        fma(-(8.0 * col), b[i], fma(a[i], 6.0 * r, c[i])),
                    )
                };
                let mut t = [0, 1, 2, 3].map(|i| {
                    [0, 1, 2, 3].map(|s| fma(-SAMPLE_Y[s] - oy, a[i], (ox + SAMPLE_X[s]) * b[i]))
                });
                for v in 0..6 {
                    for u in 0..8 {
                        for s in 0..4 {
                            let covered = (0..3).all(|i| t[i][s] < e(i, u));
                            let cell = 128 * (6 * (block / 4) + v) + 4 * (8 * (block % 4) + u);
                            write_sample(depth, cell + s, covered, e(3, u) - t[3][s]);
                        }
                    }
                    for i in 0..4 {
                        for s in 0..4 {
                            t[i][s] += -a[i];
                        }
                    }
                }
            }
        }
    }
}
