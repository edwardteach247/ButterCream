//! Bit-exact SIMD software occlusion rasterizer (`119-tempo 9618f24` + `032aa28`
//! AVX-512 tier, `84-victory-ma @ 5202b23f6` AVX2+FMA tier, `GPL-3.0-or-later`),
//! strictly runtime-dispatched (`avx512 -> avx2+fma -> stock`). Zero env flags,
//! zero raw RVAs: retail `1.0.2.1` RVAs come from `larp-titledb` via [`OcclusionSpec`].

pub mod raster;
#[cfg(test)]
mod reference;

use std::sync::atomic::AtomicUsize;

use larp_game::hooks::Function;

/// Parameterized retail hook spec passed from `larp-titledb` during startup.
#[derive(Clone, Copy)]
pub struct OcclusionSpec {
    pub mesh: Function,
    pub small: Function,
    pub large: Function,
    pub cutters: [usize; 5],
}

static TITLE: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// Installs the widest supported SIMD occlusion detours (`avx512 -> avx2+fma -> stock`)
/// using RVAs supplied by `larp-titledb`. Falls back cleanly (leaving the title functions
/// untouched) on CPUs without AVX-512 or AVX2+FMA.
///
/// Follows any 5-byte `0xE9 rel32` BOLT `.texthot` trampoline inside
/// `[base, base + image_len)` so cached BOLT guest PEs detour the relocated hot
/// body directly (catching both `.text` trampoline callers and rewritten `.texthot`
/// direct callers).
///
/// # Safety
/// The title image is mapped at `[base, base + image_len)` and no title threads
/// are executing yet.
pub unsafe fn install(spec: &OcclusionSpec, base: usize, image_len: usize) -> Result<(), String> {
    let Some(tier) = raster::detect_tier() else {
        tracing::info!("hook: software occlusion stays on title code (no AVX-512 or AVX2+FMA)");
        return Ok(());
    };
    // SAFETY: caller guarantees mapped image matching `spec` with signature `raster::Cut`.
    raster::set_cutters(spec.cutters.map(|rva| unsafe {
        let raw = base.wrapping_add(rva);
        let resolved = larp_loader::larp_titledb::TitleDb::follow_bolt_trampoline(
            base, image_len, raw, 5,
        )
        .unwrap_or(raw);
        std::mem::transmute::<usize, raster::Cut>(resolved)
    }));
    let hooks = match tier {
        raster::Tier::Avx512 => [
            (&spec.mesh, raster::mesh as *const () as usize),
            (&spec.small, raster::raster_small as *const () as usize),
            (&spec.large, raster::raster_large as *const () as usize),
        ],
        raster::Tier::Avx2Fma => [
            (&spec.mesh, raster::mesh_avx2 as *const () as usize),
            (&spec.small, raster::raster_small_avx2 as *const () as usize),
            (&spec.large, raster::raster_large_avx2 as *const () as usize),
        ],
    };
    let mut bolt_trampolines = 0u32;
    for ((function, hook), title) in hooks.into_iter().zip(&TITLE) {
        let raw_target = base
            .checked_add(function.rva)
            .ok_or_else(|| "occlusion RVA overflow".to_owned())?;
        // SAFETY: `[base, base + image_len)` is mapped readable code.
        let target = match unsafe {
            larp_loader::larp_titledb::TitleDb::follow_bolt_trampoline(
                base,
                image_len,
                raw_target,
                function.entry.len(),
            )
        } {
            Some(dest) => {
                bolt_trampolines += 1;
                dest
            }
            None => raw_target,
        };
        // SAFETY: caller guarantees mapped image before title execution.
        unsafe {
            larp_loader::detour(
                target,
                function.entry,
                function.rip_relative,
                hook,
                title,
            )
            .map_err(|e| format!("occlusion detour failed: {e}"))?;
        }
    }
    tracing::info!(
        ?tier,
        bolt_trampolines,
        "hook: software occlusion accelerated with bit-exact SIMD"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    // Holds the AVX-512 code to the scalar reference, bit for bit, on random input.

    use super::raster::{self as occlusion, Cut, graph};
    use super::reference;
    use std::cell::{Cell, RefCell};

    const TILE_FLOATS: usize = 3072;
    /// The bytes of a `Graph`.
    const GRAPH_SIZE: usize = 0x26920;

    /// A small generator of random numbers (xorshift64*), so that every run sees the same input.
    struct Random(u64);

    impl Random {
        fn new(seed: u64) -> Self {
            Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
        }

        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
        }

        /// From `low` to `high`, both included.
        fn int(&mut self, low: i32, high: i32) -> i32 {
            low + (self.next() % (high - low + 1) as u64) as i32
        }

        fn float(&mut self, low: f32, high: f32) -> f32 {
            low + (high - low) * (self.next() & 0xff_ffff) as f32 / 0xff_ffff as f32
        }

        fn chance(&mut self, one_in: i32) -> bool {
            self.int(1, one_in) == 1
        }

        fn pick<T: Copy>(&mut self, of: &[T]) -> T {
            of[self.int(0, of.len() as i32 - 1) as usize]
        }
    }

    /// Memory whose last byte is followed by a page that must not be touched.
    struct Fenced {
        start: *mut u8,
        pages: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(address: *mut u8, size: usize, kind: u32, protection: u32) -> *mut u8;
        fn VirtualFree(address: *mut u8, size: usize, kind: u32) -> i32;
    }

    impl Fenced {
        fn new(largest: usize) -> Self {
            let pages = largest.div_ceil(4096) * 4096;
            // SAFETY: a fresh reservation of one page more than the part made usable.
            unsafe {
                let start = VirtualAlloc(std::ptr::null_mut(), pages + 4096, 0x2000, 0x01);
                assert!(!start.is_null() && !VirtualAlloc(start, pages, 0x1000, 0x04).is_null());
                Fenced { start, pages }
            }
        }

        /// Copies `values` so that they end at the fence.
        fn put<T: Copy>(&self, values: &[T]) -> *const T {
            let size = size_of_val(values);
            assert!(size <= self.pages);
            // SAFETY: the usable part holds `size` bytes before its end.
            unsafe {
                let at = self.start.add(self.pages - size).cast::<T>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
                at
            }
        }
    }

    impl Drop for Fenced {
        fn drop(&mut self) {
            // SAFETY: the reservation made by `new`.
            unsafe { VirtualFree(self.start, 0, 0x8000) };
        }
    }

    // Stand-ins for the caller's five cutters. Each keeps the part of every triangle on one side of its plane, and notes the
    // call, so that a wrong order, count or plane is seen even where the picture would not change.

    thread_local! {
        static CUTS: RefCell<Vec<(u32, i32, [u32; 4])>> = const { RefCell::new(Vec::new()) };
        static CUT_CAPACITY: Cell<usize> = const { Cell::new(0) };
    }

    unsafe fn cut(
        which: u32,
        src: *const [f32; 4],
        count: i32,
        dst: *mut [f32; 4],
        plane: *const [f32; 4],
    ) -> i32 {
        // SAFETY: as the callers of a `Cut` promise; the output is held to the test's buffers.
        unsafe {
            let plane = *plane;
            CUTS.with_borrow_mut(|cuts| cuts.push((which, count, plane.map(f32::to_bits))));
            let inside = |p: [f32; 4]| match which {
                16 => p[2] - plane[2],
                1 => p[0] - plane[0] * p[3],
                2 => plane[0] * p[3] - p[0],
                4 => p[1] - plane[1] * p[3],
                _ => plane[1] * p[3] - p[1],
            };
            let mut written = 0;
            for k in 0..count as usize / 3 {
                let t = [0, 1, 2].map(|i| src.add(3 * k + i).read_unaligned());
                let mut polygon = Vec::new();
                for i in 0..3 {
                    let (p, q) = (t[i], t[(i + 1) % 3]);
                    let (dp, dq) = (inside(p), inside(q));
                    if dp > 0.0 {
                        polygon.push(p);
                    }
                    if (dp > 0.0) != (dq > 0.0) {
                        let part = dp / (dp - dq);
                        polygon.push([0, 1, 2, 3].map(|j| p[j] + (q[j] - p[j]) * part));
                    }
                }
                for i in 2..polygon.len() {
                    if written + 3 <= CUT_CAPACITY.get() {
                        for p in [polygon[0], polygon[i - 1], polygon[i]] {
                            dst.add(written).write_unaligned(p);
                            written += 1;
                        }
                    }
                }
            }
            written as i32
        }
    }

    macro_rules! cutters {
        ($($which:literal)*) => {
            [$({
                unsafe extern "win64" fn one(s: *const [f32; 4], n: i32, d: *mut [f32; 4], p: *const [f32; 4]) -> i32 {
                    unsafe { cut($which, s, n, d, p) }
                }
                one as Cut
            }),*]
        };
    }

    const CUTTERS: [Cut; 5] = cutters!(16 1 2 4 8);

    /// A graph with its scratch buffers, standing 4 bytes off a cache line: no more alignment is promised.
    struct Graph {
        words: Vec<u32>,
        clip_a: Vec<[f32; 4]>,
        clip_b: Vec<[f32; 4]>,
    }

    const GUARD_WORDS: usize = 33;
    const CLIP_POINTS: usize = 6000;

    impl Graph {
        fn new() -> Self {
            let words = vec![0xa5a5_a5a5; GRAPH_SIZE / 4 + 2 * GUARD_WORDS];
            Graph {
                words,
                clip_a: vec![[7.0; 4]; CLIP_POINTS],
                clip_b: vec![[7.0; 4]; CLIP_POINTS],
            }
        }

        fn ptr(&mut self) -> *mut u8 {
            self.words[GUARD_WORDS..].as_mut_ptr().cast()
        }

        fn set<T>(&mut self, offset: usize, value: T) {
            // SAFETY: every offset used stands within the block.
            unsafe { self.ptr().add(offset).cast::<T>().write_unaligned(value) }
        }

        fn get<T>(&self, offset: usize) -> T {
            // SAFETY: every offset used stands within the block.
            unsafe {
                self.words[GUARD_WORDS..]
                    .as_ptr()
                    .cast::<u8>()
                    .add(offset)
                    .cast::<T>()
                    .read_unaligned()
            }
        }

        /// The same content at another address.
        fn copy(&self) -> Self {
            Graph {
                words: self.words.clone(),
                clip_a: self.clip_a.clone(),
                clip_b: self.clip_b.clone(),
            }
        }

        fn run(&mut self, fast: bool, mesh: &Mesh, verts: *const [f32; 4], indices: *const u8) {
            self.run_mode(
                if fast { Mode::Avx512 } else { Mode::Ref },
                mesh,
                verts,
                indices,
            );
        }

        fn run_mode(&mut self, mode: Mode, mesh: &Mesh, verts: *const [f32; 4], indices: *const u8) {
            let (a, b) = (self.clip_a.as_mut_ptr(), self.clip_b.as_mut_ptr());
            self.set(graph::CLIP_A, a);
            self.set(graph::CLIP_B, b);
            CUT_CAPACITY.set(CLIP_POINTS);
            let (index_count, vert_count) = (mesh.index_count, mesh.verts.len() as i32);
            // SAFETY: the graph, the buffers and the counts belong together.
            unsafe {
                match mode {
                    Mode::Avx512 => occlusion::mesh(
                        self.ptr(),
                        verts,
                        indices,
                        index_count,
                        vert_count,
                        mesh.clip,
                    ),
                    Mode::Avx2 => occlusion::mesh_avx2(
                        self.ptr(),
                        verts,
                        indices,
                        index_count,
                        vert_count,
                        mesh.clip,
                    ),
                    Mode::Ref => reference::mesh(
                        self.ptr(),
                        verts,
                        indices,
                        index_count,
                        vert_count,
                        mesh.clip,
                        &CUTTERS,
                    ),
                }
            }
            self.set(graph::CLIP_A, 0u64);
            self.set(graph::CLIP_B, 0u64);
        }
    }

    #[derive(Clone, Copy)]
    enum Mode {
        Ref,
        Avx512,
        Avx2,
    }

    /// Equal bits, or both not a number (which one of several NaNs an operation passes on is the compiler's choice).
    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// The whole block is compared, so a write anywhere it does not belong is seen too.
    fn assert_same_graph(fast: &Graph, reference: &Graph, what: &str) {
        for (i, (a, b)) in fast.words.iter().zip(&reference.words).enumerate() {
            assert!(
                same(f32::from_bits(*a), f32::from_bits(*b)),
                "{what}: offset {:#x}: {a:#x} instead of {b:#x}",
                4 * i as isize - 4 * GUARD_WORDS as isize
            );
        }
        for (name, a, b) in [
            ("CLIP_A", &fast.clip_a, &reference.clip_a),
            ("CLIP_B", &fast.clip_b, &reference.clip_b),
        ] {
            let equal = a
                .as_flattened()
                .iter()
                .zip(b.as_flattened())
                .all(|(a, b)| same(*a, *b));
            assert!(equal, "{what}: {name}");
        }
    }

    struct Mesh {
        verts: Vec<[f32; 4]>,
        indices: Vec<u8>,
        index_count: i32,
        clip: u8,
    }

    /// What kind of vertices a mesh has.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Kind {
        /// In front of the viewer, anywhere.
        Plain,
        /// On half cells, so that edges pass exactly through samples and tile corners.
        Snapped,
        /// Some behind the viewer or exactly on the plane `w = 0`, some enormous.
        Wild,
    }

    /// The matrix of [`put_view`], in the terms of its projection.
    const FOCAL: [f32; 2] = [70.0, -65.0];
    const CENTRE: [f32; 2] = [64.0, 36.0];

    /// A perspective view: `w` is the vertex's z.
    fn put_view(g: &mut Graph, r: &mut Random, kind: Kind) {
        let mut m = [
            [FOCAL[0], 0.0, 0.0, 0.0],
            [0.0, FOCAL[1], 0.0, 0.0],
            [CENTRE[0], CENTRE[1], 0.9, 1.0],
            [0.0, 0.0, 0.1, 0.0],
        ];
        let mut offset = [0.0; 4];
        if kind != Kind::Snapped {
            for value in m.as_flattened_mut() {
                *value += r.float(-0.02, 0.02);
            }
            offset = [
                r.float(-0.5, 0.5),
                r.float(-0.5, 0.5),
                r.float(0.0, 0.01),
                r.float(-9.0, 9.0),
            ];
        }
        g.set(graph::MATRIX, m);
        g.set(graph::Z_SCALE, r.float(0.5, 2.0));
        g.set(
            graph::Z_LIMIT,
            r.pick(&[0.0, 5.0, 20.0, 60.0, f32::INFINITY]),
        );
        g.set(graph::FLAGS, r.int(0, 7) as u32 | r.pick(&[0, 0xffff_fff8]));
        g.set(graph::OFFSET, offset);
        let count = r.pick(&[
            0, 0, 0, 0, 1, 700, 0x6d0, 0x6f0, 0x6fb, 0x6fc, 0x6fd, 0x6fe, 0x700,
        ]);
        g.set(graph::TRI_COUNT, count);
        for t in 0..12 {
            g.set(graph::LARGE_COUNT + 4 * t, r.int(0, count / 2));
            g.set(graph::SMALL_NEXT + 4 * t, 0x6ff - r.int(0, count / 2));
        }
    }

    fn random_mesh(r: &mut Random, kind: Kind) -> Mesh {
        let vert_count = r
            .pick(&[
                3, 4, 16, 17, 32, 33, 60, 64, 65, 100, 128, 129, 200, 256, 300,
            ])
            .min(r.int(3, 1200));
        // The view is 128 x 72 cells; the spread makes the triangles anything from smaller than a sample to larger than it.
        let mut spread = r.pick(&[0.4, 1.0, 1.5, 2.5, 5.0, 12.0, 40.0, 150.0]);
        // Some meshes have more triangles across the edges of the view than the queue for the cutters holds.
        let crowded = r.chance(30);
        if crowded {
            spread = 150.0;
        }
        let centre = [r.float(-10.0, 138.0), r.float(-10.0, 82.0)];
        let z_centre = r.float(1.0, 60.0);
        let mut verts: Vec<[f32; 4]> = Vec::new();
        for _ in 0..vert_count {
            if !verts.is_empty() && r.chance(12) {
                verts.push(r.pick(&verts));
                continue;
            }
            let mut z = z_centre * r.float(0.8, 1.2);
            let mut screen = [0, 1].map(|i| centre[i] + r.float(-spread, spread));
            if kind == Kind::Snapped {
                z = r.pick(&[1.0, 2.0, 4.0]);
                screen = screen.map(|v| (2.0 * v).round() / 2.0);
            }
            let mut p = [
                (screen[0] - CENTRE[0]) * z / FOCAL[0],
                (screen[1] - CENTRE[1]) * z / FOCAL[1],
                z,
                r.pick(&[0.0, f32::NAN, 3.0]), // Never to be looked at.
            ];
            if kind == Kind::Wild {
                match r.int(0, 30) {
                    0..=2 => p[2] = -p[2],
                    3 => p[2] = 0.0,
                    4 => p = [0.0; 4],
                    5 => p[0] = r.pick(&[1e30, -1e30, f32::MAX, f32::INFINITY]),
                    6 => p[1] = r.pick(&[1e20, f32::NAN, -0.0]),
                    _ => {}
                }
            }
            verts.push(p);
        }
        let index_count = match r.int(0, 40) {
            _ if crowded => 1500,
            0 => r.pick(&[0, -3]),
            _ => r.int(1, 1500),
        };
        let used = vert_count.min(256);
        // Some meshes have (nearly) every triangle facing the viewer, for lists that fill up.
        let one_way = crowded || r.chance(3);
        let mut indices = Vec::new();
        for _ in 0..(index_count + 2).max(0) / 3 {
            let mut t = [0; 3].map(|_| r.int(0, used - 1) as u8);
            let [a, b, c] = t.map(|v| verts[v as usize].map(|value| value / verts[v as usize][2]));
            if one_way && (b[0] - a[0]) * (c[1] - a[1]) < (b[1] - a[1]) * (c[0] - a[0]) {
                t.swap(1, 2);
            }
            indices.extend(t);
        }
        Mesh {
            verts,
            indices,
            index_count,
            clip: r.pick(&[0, 1, 1, 0xff]),
        }
    }

    /// Runs `body` with subnormal numbers taken and given as zero, as games often set the processor.
    fn with_subnormals_off(body: impl FnOnce()) {
        let mut old = 0u32;
        let new = 0x9fc0u32;
        // SAFETY: only this function's callee runs with the changed register, and it is put back.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &mut old);
            std::arch::asm!("ldmxcsr [{}]", in(reg) &new);
            body();
            std::arch::asm!("ldmxcsr [{}]", in(reg) &old);
        }
    }

    fn rounds() -> u64 {
        if cfg!(debug_assertions) { 1500 } else { 12000 }
    }

    /// Whether there is something to test here: a processor without AVX-512 never runs this code, and
    /// each test passes over itself there.
    fn ready() -> bool {
        occlusion::set_cutters(CUTTERS);
        let supported = occlusion::supported();
        if !supported {
            eprintln!("skipped: this processor has no AVX-512");
        }
        supported
    }

    fn ready_avx2() -> bool {
        occlusion::set_cutters(CUTTERS);
        let supported = occlusion::supported_avx2();
        if !supported {
            eprintln!("skipped: this processor has no AVX2+FMA");
        }
        supported
    }

    /// How often each part of the behaviour was seen, so that a generator that misses one fails the test.
    #[derive(Default, Debug)]
    struct Seen {
        small: usize,
        large: usize,
        full: usize,
        cut: usize,
        cut_kinds: u32,
        queue_full: usize,
        rejected_all: usize,
        enormous: usize,
    }

    fn compare_meshes(kind: Kind, seed: u64, seen: &mut Seen) {
        compare_meshes_mode(Mode::Avx512, kind, seed, seen);
    }

    fn compare_meshes_mode(mode: Mode, kind: Kind, seed: u64, seen: &mut Seen) {
        let verts_at = Fenced::new(300 * 16);
        let indices_at = Fenced::new(1600);
        for round in 0..rounds() {
            let mut r = Random::new(seed + round);
            let mut fast = Graph::new();
            put_view(&mut fast, &mut r, kind);
            // Several meshes into one graph, as the caller does.
            for part in 0..r.int(1, 3) {
                let mesh = random_mesh(&mut r, kind);
                let mut slow = fast.copy();
                let before: i32 = fast.get(graph::TRI_COUNT);
                let verts = verts_at.put(&mesh.verts);
                let indices = indices_at.put(&mesh.indices);
                CUTS.take();
                let subnormals_off = r.chance(3);
                let mut run = || {
                    slow.run_mode(Mode::Ref, &mesh, verts, indices);
                    let slow_cuts = CUTS.take();
                    fast.run_mode(mode, &mesh, verts, indices);
                    assert_eq!(CUTS.take(), slow_cuts, "{kind:?} {round}.{part}: the cuts");
                    seen.cut += usize::from(!slow_cuts.is_empty());
                    seen.queue_full += usize::from(slow_cuts.first().is_some_and(|cut| cut.1 > 0x2f4));
                    seen.cut_kinds |= slow_cuts.iter().fold(0, |kinds, cut| kinds | cut.0);
                };
                if subnormals_off {
                    with_subnormals_off(run);
                } else {
                    run();
                }
                assert_same_graph(
                    &fast,
                    &slow,
                    &format!("{kind:?} {round}.{part} (clip {})", mesh.clip),
                );

                let after: i32 = fast.get(graph::TRI_COUNT);
                seen.rejected_all += usize::from(before == after);
                seen.full += usize::from(before <= 0x6fd && after == 0x700);
                for n in before..after {
                    let bounds: [f32; 4] = fast.get(graph::RECORDS + 64 * n as usize + 48);
                    let size = (bounds[1] - bounds[0]).max(bounds[3] - bounds[2]);
                    *(if size <= 4.0 {
                        &mut seen.small
                    } else {
                        &mut seen.large
                    }) += 1;
                    seen.enormous += usize::from(size > 1e6);
                }
            }
        }
    }

    #[test]
    fn meshes_of_ordinary_vertices() {
        if ready() {
            let mut seen = Seen::default();
            compare_meshes(Kind::Plain, 1, &mut seen);
            println!("{seen:?}");
            assert!(
                seen.small > 10_000 && seen.large > 10_000 && seen.full > 20 && seen.queue_full > 5,
                "{seen:?}"
            );
            assert!(
                seen.cut_kinds & 0b1111 == 0b1111 && seen.rejected_all > 20,
                "{seen:?}"
            );
        }
    }

    #[test]
    fn meshes_on_half_cells() {
        if ready() {
            let mut seen = Seen::default();
            compare_meshes(Kind::Snapped, 1_000_000, &mut seen);
            println!("{seen:?}");
            assert!(
                seen.small > 10_000 && seen.large > 10_000 && seen.cut > 100,
                "{seen:?}"
            );
        }
    }

    #[test]
    fn meshes_with_vertices_behind_and_at_infinity() {
        if ready() {
            let mut seen = Seen::default();
            compare_meshes(Kind::Wild, 2_000_000, &mut seen);
            println!("{seen:?}");
            assert!(seen.cut > 100 && seen.cut_kinds == 0b11111, "{seen:?}");
            // One in some 160 rounds, so the debug build's few rounds see few.
            assert!(seen.enormous as u64 > rounds() / 600, "{seen:?}");
        }
    }

    /// A tile's depth buffer with something around it that must stay.
    fn random_depth(r: &mut Random) -> Vec<f32> {
        let kind = r.int(0, 3);
        (0..TILE_FLOATS + 2 * GUARD_WORDS)
            .map(|_| match kind {
                0 => 0.0,
                1 => r.float(0.0, 1.0),
                _ => r.pick(&[0.0, -0.0, 0.1, -0.1, 0.02, 2.0, f32::NAN, f32::INFINITY]),
            })
            .collect()
    }

    fn compare_rasters(
        list: &[u16],
        records: *const u8,
        tile: usize,
        r: &mut Random,
        what: &str,
    ) -> usize {
        compare_rasters_mode(Mode::Avx512, list, records, tile, r, what)
    }

    fn compare_rasters_mode(
        mode: Mode,
        list: &[u16],
        records: *const u8,
        tile: usize,
        r: &mut Random,
        what: &str,
    ) -> usize {
        let origin = [
            32.0 * (tile % 4) as f32,
            24.0 * (tile / 4) as f32,
            f32::NAN,
            5.0,
        ];
        let before = random_depth(r);
        let mut changed = 0;
        for large in [false, true] {
            let (mut fast, mut slow) = (before.clone(), before.clone());
            let (fast_at, slow_at) = (
                fast[GUARD_WORDS..].as_mut_ptr(),
                slow[GUARD_WORDS..].as_mut_ptr(),
            );
            let (list_at, count) = (list.as_ptr(), list.len());
            // SAFETY: the list names records that exist; the buffers hold a tile.
            let run = || unsafe {
                match (large, mode) {
                    (true, Mode::Avx512) => {
                        reference::raster_large(list_at, count as i32, records, slow_at, &origin);
                        occlusion::raster_large(list_at, count as i32, records, fast_at, &origin);
                    }
                    (false, Mode::Avx512) => {
                        reference::raster_small(list_at, count as u32, records, slow_at, &origin);
                        occlusion::raster_small(list_at, count as u32, records, fast_at, &origin);
                    }
                    (true, Mode::Avx2) => {
                        reference::raster_large(list_at, count as i32, records, slow_at, &origin);
                        occlusion::raster_large_avx2(
                            list_at,
                            count as i32,
                            records,
                            fast_at,
                            &origin,
                        );
                    }
                    (false, Mode::Avx2) => {
                        reference::raster_small(list_at, count as u32, records, slow_at, &origin);
                        occlusion::raster_small_avx2(
                            list_at,
                            count as u32,
                            records,
                            fast_at,
                            &origin,
                        );
                    }
                    (_, Mode::Ref) => unreachable!(),
                }
            };
            if r.chance(3) {
                with_subnormals_off(run);
            } else {
                run();
            }
            for (i, (a, b)) in fast.iter().zip(&slow).enumerate() {
                let at = i as isize - GUARD_WORDS as isize;
                assert!(
                    same(*a, *b),
                    "{what}, tile {tile}, large {large}: sample {at}: {a} instead of {b}"
                );
            }
            changed += before
                .iter()
                .zip(&slow)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        changed
    }

    /// Draws the lists that meshes make. Both functions get both kinds of lists: any record is good input to either.
    #[test]
    fn rasters_of_meshes() {
        if !ready() {
            return;
        }
        let mut changed = 0;
        for round in 0..rounds() / 3 {
            let mut r = Random::new(3_000_000 + round);
            let kind = r.pick(&[Kind::Plain, Kind::Snapped, Kind::Wild]);
            let mut g = Graph::new();
            put_view(&mut g, &mut r, kind);
            g.set(graph::TRI_COUNT, 0);
            for t in 0..12 {
                g.set(graph::LARGE_COUNT + 4 * t, 0);
                g.set(graph::SMALL_NEXT + 4 * t, 0x6ff);
            }
            for _ in 0..r.int(1, 3) {
                let mesh = random_mesh(&mut r, kind);
                g.run(false, &mesh, mesh.verts.as_ptr(), mesh.indices.as_ptr());
            }
            for tile in 0..12 {
                let list: [u16; 0x700] = g.get(graph::LISTS + graph::LIST_SIZE * tile);
                let large: i32 = g.get(graph::LARGE_COUNT + 4 * tile);
                let small: i32 = g.get(graph::SMALL_NEXT + 4 * tile);
                // SAFETY: the records follow the lists in the block.
                let records = unsafe { g.ptr().add(graph::RECORDS) };
                for list in [&list[..large as usize], &list[(small + 1) as usize..]] {
                    let list = &list[..list.len().min(100)];
                    changed +=
                        compare_rasters(list, records, tile, &mut r, &format!("{kind:?} {round}"));
                }
            }
        }
        assert!(changed > 1_000_000, "{changed}");
    }

    /// Records of any numbers at all, sensible or not.
    #[test]
    fn rasters_of_random_records() {
        if !ready() {
            return;
        }
        for round in 0..rounds() {
            let mut r = Random::new(4_000_000 + round);
            let tile = r.int(0, 11) as usize;
            let scale = r.pick(&[0.5, 3.0, 40.0]);
            let snap = r.chance(2);
            let records: Vec<[f32; 16]> = (0..40)
                .map(|_| {
                    let mut record = [0.0; 16].map(|_: f32| r.float(-scale, scale));
                    for value in &mut record[..3] {
                        *value = r.float(-40.0 * scale, 60.0 * scale);
                    }
                    for (i, value) in record[12..].iter_mut().enumerate() {
                        let from = if i < 2 {
                            32 * (tile % 4)
                        } else {
                            24 * (tile / 4)
                        } as f32;
                        *value = from + r.float(-8.0, 40.0);
                    }
                    if snap {
                        record = record.map(|v| (2.0 * v).round() / 2.0);
                    }
                    if r.chance(10) {
                        record[r.int(0, 15) as usize] = r.pick(&[
                            f32::NAN,
                            f32::INFINITY,
                            -f32::INFINITY,
                            1e38,
                            -1e18,
                            0.0,
                            -0.0,
                        ]);
                    }
                    record
                })
                .collect();
            let list: Vec<u16> = (0..r.int(0, 30)).map(|_| r.int(0, 39) as u16).collect();
            compare_rasters(
                &list,
                records.as_ptr().cast(),
                tile,
                &mut r,
                &format!("random {round}"),
            );
        }
    }

    #[test]
    fn a_count_of_zero_or_less_draws_nothing() {
        if ready() {
            // SAFETY: nothing is read or written.
            unsafe {
                let origin = [0.0; 4];
                let (list, records, depth) = (std::ptr::null(), std::ptr::null(), std::ptr::null_mut());
                occlusion::raster_small(list, 0, records, depth, &origin);
                occlusion::raster_large(list, 0, records, depth, &origin);
                occlusion::raster_large(list, -4, records, depth, &origin);
            }
        }
        if ready_avx2() {
            // SAFETY: nothing is read or written (negative count cast to u32 must no-op).
            unsafe {
                let origin = [0.0; 4];
                let (list, records, depth) = (std::ptr::null(), std::ptr::null(), std::ptr::null_mut());
                occlusion::raster_small_avx2(list, 0, records, depth, &origin);
                occlusion::raster_small_avx2(list, (-4i32) as u32, records, depth, &origin);
                occlusion::raster_large_avx2(list, 0, records, depth, &origin);
                occlusion::raster_large_avx2(list, -4, records, depth, &origin);
            }
        }
    }

    #[test]
    fn detect_tier_follows_avx512_then_avx2_fma_order() {
        let expected = if occlusion::supported() {
            Some(occlusion::Tier::Avx512)
        } else if occlusion::supported_avx2() {
            Some(occlusion::Tier::Avx2Fma)
        } else {
            None
        };
        assert_eq!(occlusion::detect_tier(), expected);
    }

    #[test]
    fn avx2_meshes_of_ordinary_vertices() {
        if ready_avx2() {
            let mut seen = Seen::default();
            compare_meshes_mode(Mode::Avx2, Kind::Plain, 1, &mut seen);
            println!("{seen:?}");
            assert!(
                seen.small > 10_000 && seen.large > 10_000 && seen.full > 20 && seen.queue_full > 5,
                "{seen:?}"
            );
            assert!(
                seen.cut_kinds & 0b1111 == 0b1111 && seen.rejected_all > 20,
                "{seen:?}"
            );
        }
    }

    #[test]
    fn avx2_meshes_on_half_cells() {
        if ready_avx2() {
            let mut seen = Seen::default();
            compare_meshes_mode(Mode::Avx2, Kind::Snapped, 1_000_000, &mut seen);
            println!("{seen:?}");
            assert!(
                seen.small > 10_000 && seen.large > 10_000 && seen.cut > 100,
                "{seen:?}"
            );
        }
    }

    #[test]
    fn avx2_meshes_with_vertices_behind_and_at_infinity() {
        if ready_avx2() {
            let mut seen = Seen::default();
            compare_meshes_mode(Mode::Avx2, Kind::Wild, 2_000_000, &mut seen);
            println!("{seen:?}");
            assert!(seen.cut > 100 && seen.cut_kinds == 0b11111, "{seen:?}");
            assert!(seen.enormous as u64 > rounds() / 600, "{seen:?}");
        }
    }

    #[test]
    fn avx2_rasters_of_meshes() {
        if !ready_avx2() {
            return;
        }
        let mut changed = 0;
        for round in 0..rounds() / 3 {
            let mut r = Random::new(3_000_000 + round);
            let kind = r.pick(&[Kind::Plain, Kind::Snapped, Kind::Wild]);
            let mut g = Graph::new();
            put_view(&mut g, &mut r, kind);
            g.set(graph::TRI_COUNT, 0);
            for t in 0..12 {
                g.set(graph::LARGE_COUNT + 4 * t, 0);
                g.set(graph::SMALL_NEXT + 4 * t, 0x6ff);
            }
            for _ in 0..r.int(1, 3) {
                let mesh = random_mesh(&mut r, kind);
                g.run(false, &mesh, mesh.verts.as_ptr(), mesh.indices.as_ptr());
            }
            for tile in 0..12 {
                let list: [u16; 0x700] = g.get(graph::LISTS + graph::LIST_SIZE * tile);
                let large: i32 = g.get(graph::LARGE_COUNT + 4 * tile);
                let small: i32 = g.get(graph::SMALL_NEXT + 4 * tile);
                // SAFETY: the records follow the lists in the block.
                let records = unsafe { g.ptr().add(graph::RECORDS) };
                for list in [&list[..large as usize], &list[(small + 1) as usize..]] {
                    let list = &list[..list.len().min(100)];
                    changed += compare_rasters_mode(
                        Mode::Avx2,
                        list,
                        records,
                        tile,
                        &mut r,
                        &format!("avx2 {kind:?} {round}"),
                    );
                }
            }
        }
        assert!(changed > 1_000_000, "{changed}");
    }

    #[test]
    fn avx2_rasters_of_random_records() {
        if !ready_avx2() {
            return;
        }
        for round in 0..rounds() {
            let mut r = Random::new(4_000_000 + round);
            let tile = r.int(0, 11) as usize;
            let scale = r.pick(&[0.5, 3.0, 40.0]);
            let snap = r.chance(2);
            let records: Vec<[f32; 16]> = (0..40)
                .map(|_| {
                    let mut record = [0.0; 16].map(|_: f32| r.float(-scale, scale));
                    for value in &mut record[..3] {
                        *value = r.float(-40.0 * scale, 60.0 * scale);
                    }
                    for (i, value) in record[12..].iter_mut().enumerate() {
                        let from = if i < 2 {
                            32 * (tile % 4)
                        } else {
                            24 * (tile / 4)
                        } as f32;
                        *value = from + r.float(-8.0, 40.0);
                    }
                    if snap {
                        record = record.map(|v| (2.0 * v).round() / 2.0);
                    }
                    if r.chance(10) {
                        record[r.int(0, 15) as usize] = r.pick(&[
                            f32::NAN,
                            f32::INFINITY,
                            -f32::INFINITY,
                            1e38,
                            -1e18,
                            0.0,
                            -0.0,
                        ]);
                    }
                    record
                })
                .collect();
            let list: Vec<u16> = (0..r.int(0, 30)).map(|_| r.int(0, 39) as u16).collect();
            compare_rasters_mode(
                Mode::Avx2,
                &list,
                records.as_ptr().cast(),
                tile,
                &mut r,
                &format!("avx2 random {round}"),
            );
        }
    }

    #[test]
    fn avx2_edge_cases_degenerate_clip_ties_and_tiles() {
        if !ready_avx2() {
            return;
        }
        let identity_view = |g: &mut Graph| {
            g.set(
                graph::MATRIX,
                [
                    [1.0f32, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            );
            g.set(graph::Z_SCALE, 1.0f32);
            g.set(graph::Z_LIMIT, 10.0f32);
            g.set(graph::FLAGS, 7u32);
            g.set(graph::OFFSET, [0.0f32; 4]);
            g.set(graph::TRI_COUNT, 0i32);
            for t in 0..12 {
                g.set(graph::LARGE_COUNT + 4 * t, 0i32);
                g.set(graph::SMALL_NEXT + 4 * t, 0x6ffi32);
            }
        };

        // Degenerate (collinear, duplicate, zero-w), tile-boundary, and clip-plane triangles.
        let verts = vec![
            // 0..2: degenerate collinear
            [10.0, 10.0, 2.0, 0.0],
            [20.0, 10.0, 2.0, 0.0],
            [30.0, 10.0, 2.0, 0.0],
            // 3..5: spans exact tile boundaries x=32,64,96 and y=24,48
            [31.5, 23.5, 2.0, 0.0],
            [96.5, 23.5, 2.0, 0.0],
            [64.0, 48.5, 2.0, 0.0],
            // 6..8: w == 0 (invalid)
            [10.0, 10.0, 2.0, 0.0],
            [12.0, 10.0, 2.0, 0.0],
            [10.0, 12.0, 2.0, 0.0],
            // 9..11: crosses near + left clip planes
            [-20.0, 10.0, -1.0, 0.0],
            [40.0, 10.0, 4.0, 0.0],
            [20.0, 40.0, 4.0, 0.0],
            // 12..14: crosses right, top, and bottom clip planes
            [140.0, -10.0, 2.0, 0.0],
            [110.0, 85.0, 2.0, 0.0],
            [80.0, 40.0, 2.0, 0.0],
        ];
        // Note: with identity matrix, clip.w is taken from row 3 col 3 = 1.0 (since vertex w is ignored).
        let indices = vec![0u8, 1, 2, 0, 0, 1, 3, 4, 5, 3, 5, 4, 9, 10, 11, 12, 13, 14];
        for clip in [0u8, 1u8] {
            let mesh = Mesh {
                verts: verts.clone(),
                indices: indices.clone(),
                index_count: indices.len() as i32,
                clip,
            };
            let mut slow = Graph::new();
            let mut fast = Graph::new();
            identity_view(&mut slow);
            identity_view(&mut fast);
            CUTS.take();
            slow.run_mode(Mode::Ref, &mesh, mesh.verts.as_ptr(), mesh.indices.as_ptr());
            let slow_cuts = CUTS.take();
            fast.run_mode(Mode::Avx2, &mesh, mesh.verts.as_ptr(), mesh.indices.as_ptr());
            assert_eq!(CUTS.take(), slow_cuts, "edge-case cuts clip={clip}");
            assert_same_graph(&fast, &slow, &format!("edge-case clip={clip}"));
        }

        // Depth ties (-0.0 vs +0.0, equal depth, NaN in existing tile, border clamp 28/20).
        let rec_tie: [f32; 16] = [
            100.0, 100.0, 100.0, 0.5, // C (depth plane = 0.5)
            0.0, 0.0, 0.0, 0.0,       // A
            0.0, 0.0, 0.0, 0.0,       // B
            124.0, 128.0, 68.0, 72.0, // clamped to last 4x4 block in tile 11 (ox=96, oy=48)
        ];
        let origin = [96.0f32, 48.0, 0.0, 0.0];
        let mut before = vec![0.5f32; TILE_FLOATS + 2 * GUARD_WORDS];
        let corner = GUARD_WORDS + 128 * 20 + 4 * 28; // cell (28, 20) touched by both paths
        before[corner] = -0.0;
        before[corner + 1] = 0.0;
        before[corner + 2] = f32::NAN;
        before[corner + 3] = f32::INFINITY;
        let list = [0u16, 0u16];
        for large in [false, true] {
            let (mut slow, mut fast) = (before.clone(), before.clone());
            unsafe {
                if large {
                    reference::raster_large(
                        list.as_ptr(),
                        list.len() as i32,
                        rec_tie.as_ptr().cast(),
                        slow[GUARD_WORDS..].as_mut_ptr(),
                        &origin,
                    );
                    occlusion::raster_large_avx2(
                        list.as_ptr(),
                        list.len() as i32,
                        rec_tie.as_ptr().cast(),
                        fast[GUARD_WORDS..].as_mut_ptr(),
                        &origin,
                    );
                } else {
                    reference::raster_small(
                        list.as_ptr(),
                        list.len() as u32,
                        rec_tie.as_ptr().cast(),
                        slow[GUARD_WORDS..].as_mut_ptr(),
                        &origin,
                    );
                    occlusion::raster_small_avx2(
                        list.as_ptr(),
                        list.len() as u32,
                        rec_tie.as_ptr().cast(),
                        fast[GUARD_WORDS..].as_mut_ptr(),
                        &origin,
                    );
                }
            }
            for (i, (a, b)) in fast.iter().zip(&slow).enumerate() {
                assert!(
                    same(*a, *b),
                    "depth-tie large={large} idx={i}: {a:#x} vs {b:#x}",
                    a = a.to_bits(),
                    b = b.to_bits()
                );
            }
        }
    }

    #[test]
    fn bolt_trampoline_resolves_relocated_texthot_prologue() {
        use larp_loader::larp_titledb::{PrologueByte, Subsystem, SymbolEntry, SymbolId, TitleDb};

        let mut img = vec![0x90u8; 0x200];
        let orig_rva = 0x20usize;
        let hot_rva = 0x100usize;
        let rel = (hot_rva as isize - (orig_rva as isize + 5)) as i32;
        img[orig_rva] = 0xE9;
        img[orig_rva + 1..orig_rva + 5].copy_from_slice(&rel.to_le_bytes());
        let entry_bytes = [0x41u8, 0x57, 0x41, 0x56, 0x41, 0x55];
        img[hot_rva..hot_rva + entry_bytes.len()].copy_from_slice(&entry_bytes);

        let base = img.as_ptr() as usize;
        // SAFETY: `img` is a valid contiguous buffer of `img.len()` bytes.
        let dest = unsafe {
            TitleDb::follow_bolt_trampoline(base, img.len(), base + orig_rva, entry_bytes.len())
        };
        assert_eq!(dest, Some(base + hot_rva));

        const MASK: &[PrologueByte] = &[
            PrologueByte::Exact(0x41),
            PrologueByte::Exact(0x57),
            PrologueByte::Exact(0x41),
            PrologueByte::Exact(0x56),
            PrologueByte::Exact(0x41),
            PrologueByte::Exact(0x55),
        ];
        let sym = SymbolEntry {
            id: SymbolId::OcclusionMesh,
            name: "occlusion_mesh_test",
            rva: orig_rva as u32,
            prologue_mask: MASK,
            subsystem: Subsystem::Graphics,
        };
        let db = TitleDb::retail_1_0_2_1();
        // SAFETY: `[base, base + img.len())` is valid readable memory.
        assert!(unsafe { db.verify_prologue_in_image(base, img.len(), &sym) }.is_ok());

        // Out-of-image jump must be rejected cleanly.
        let bad_rel = 0x4000i32;
        img[orig_rva + 1..orig_rva + 5].copy_from_slice(&bad_rel.to_le_bytes());
        let bad_dest = unsafe {
            TitleDb::follow_bolt_trampoline(base, img.len(), base + orig_rva, entry_bytes.len())
        };
        assert_eq!(bad_dest, None);
    }
}
