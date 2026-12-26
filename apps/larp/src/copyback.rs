//! The title's functions that make its CPU's view of a texture the card
//! writes, replaced whole at their boundary, the title's lines in the
//! title's order, with the texture's readback buffer of the layer's where
//! the title took the texture's own memory (`larp_gpu::copyback::buffers`,
//! whose comment says what a buffer is, when it is filled and released).
//!
//! On the console the card and the CPU share the texture's memory, and the
//! title's readers read it in place two frames or more after the card
//! wrote it. Here the card writes a host texture: what reaches the CPU is
//! a copy into a readback buffer, so where the title asked for the
//! texture's memory (`tex_cpu_address_of_q`) the functions below ask for
//! the buffer, and the readers stand as they are:
//! - `tex_rtgt_cpu_view_init_q`: an ocean region map's CPU view;
//! - `tex_water_query_cpu_views_setup_q`: the query's views of the region
//!   maps (its fallbacks when a view has no address);
//! - `tex_water_uav_target_create_cpu_view_q`: a water set A or B target's
//!   CPU pointer;
//! - `tex_water_targets_a_clear_cpu_q`: set A's ten targets zeroed through
//!   their pointers; replaced by nothing, a buffer is zeros until its first
//!   copy;
//! - `tex_water_query_item_create`: a water query item, whose target has
//!   its buffer from its making (the step below reads it two calls after
//!   the first dispatch into it);
//! - the query step's one call of `tex_cpu_address_of_q`
//!   (`tex_water_query_readback_step_q`, state 3), retargeted.
//!
//! A readback item over a texture the card writes gets a block of the
//! layer's (`hooks.rs` `readback_dest`), which these replace around:
//! - `gctx_copy_from_texture_memory_q`: the copy into the item's block is
//!   recorded in the title's list where the title records its copy;
//! - `tex_readback_item_free_copy_dest_q`: the block is given back.
//!
//! A buffer the layer cannot make is said and stops the process: there is
//! no memory of the title's behind these addresses to fall back on.
//! In diagnostics builds the water's samplers and the query step judge the
//! buffers they read (`larp_gpu::copyback` `check`); in a release build
//! only the optional photo layout correction hooks CPU readers.

use std::collections::HashMap;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use larp_game::hooks::{CallSite, CopyBack, Function};
use larp_hle::copyback::buffers::{self, Case};

/// The table of the build and where the image is.
struct At {
    c: CopyBack,
    base: usize,
    /// Retail 1.0.2.1 shallow-water set A globals (`W9C-8` / `37-legend f097f56`):
    /// `([width, height] RVA, [bank_0_ptr RVA, bank_1_ptr RVA])`.
    water_set_a: Option<(usize, [usize; 2])>,
}

/// Retail 1.0.2.1 BLAKE3 prefix & verified set A globals (`37-legend f097f56`).
const RETAIL_1_0_2_1_PREFIX: &str = "b99f876b74d4a77f";
/// Full retail 1.0.2.1 BLAKE3 gating the phone-photo linear layout pitch fix (`01-vodka 0baee1c`).
const RETAIL_1_0_2_1_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const RETAIL_WATER_SIZE: usize = 0x76B_41D8;
const RETAIL_WATER_POINTERS: [usize; 2] = [0x76B_4260, 0x76B_4300];
const RETAIL_LINEAR_LAYOUT_INIT: usize = 0x1F7_A220;
const RETAIL_LINEAR_LAYOUT_INITS: [CallSite; 3] = [
    CallSite { rva: 0x249_ABBA, bytes: [0xE8, 0x61, 0xF6, 0xAD, 0xFF] },
    CallSite { rva: 0x249_C28C, bytes: [0xE8, 0x8F, 0xDF, 0xAD, 0xFF] },
    CallSite { rva: 0x249_C75B, bytes: [0xE8, 0xC0, 0xDA, 0xAD, 0xFF] },
];

static AT: OnceLock<At> = OnceLock::new();

fn at() -> &'static At {
    AT.get().expect("set before the replacements are placed")
}

/// A value of `T` at `at` (title memory, any alignment).
///
/// # Safety
/// `at` is readable for `T`.
unsafe fn get<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

/// # Safety
/// `at` is writable for `T`.
unsafe fn put<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

/// The layer could not give a texture or an item what the title reads:
/// checks whether the host GPU device was already removed (`host::fail`),
/// logs the failure to the crash log, then stops the process (`W12A-17d`).
fn stop(what: &str, why: &str) -> ! {
    let text = format!("copies back: {what}: {why}");
    tracing::error!("{text}; stopping");
    larp_hle::fail_if_device_removed(&text);
    larp_loader::log_crash(&text);
    std::process::abort()
}

impl At {
    fn f(&self, rva: usize) -> usize {
        self.base + rva
    }
    fn g(&self, rva: usize) -> usize {
        self.base + rva
    }
    /// # Safety
    /// `rva` is a title function of no argument.
    unsafe fn call0(&self, rva: usize) -> u64 {
        // SAFETY: by the caller.
        let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f()
    }
    /// # Safety
    /// `rva` is a title function of this argument.
    unsafe fn call1(&self, rva: usize, a: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a)
    }
    /// `d3dx_format_bits_per_element_q(format) -> bits`.
    fn bits(&self, format: u8) -> u32 {
        // SAFETY: the title's function of one argument.
        unsafe { self.call1(self.c.calls.bits_per_element, u64::from(format)) as u32 }
    }
    /// The calling thread's id as the title keeps it in its thread-local
    /// block (`+0x1438`, set when `+0x1440` is 1), made at the first ask as
    /// the title makes it: the flag set, then `sub_1400063F0` (the thread
    /// id).
    fn thread_id(&self) -> u64 {
        let g = &self.c.globals;
        // SAFETY: the thread's block of the title's and its fields; the
        // title's function of no argument.
        unsafe {
            let block = crate::hooks::title_tls_block();
            if get::<u8>(block + g.tls_thread_id_set) != 1 {
                put::<u8>(block + g.tls_thread_id_set, 1);
                let id = self.call0(self.c.calls.thread_id);
                put::<u64>(block + g.tls_thread_id, id);
            }
            get::<u64>(block + g.tls_thread_id)
        }
    }
}

/// The readback buffer of the texture whose resource object is
/// `resource`, where the title asked `tex_cpu_address_of_q` for the
/// texture's memory.
fn buffer_of(resource: usize, case: Case) -> u64 {
    match buffers::texture_buffer(resource, case) {
        Ok(address) => address as u64,
        Err(why) => stop(&format!("no readback buffer for a texture the CPU reads by address ({case:?})"), why),
    }
}

/// In place of `tex_rtgt_cpu_view_init_q(view, rtgt, _)` title+0x1FE2E30: the
/// view of an ocean region map (rtgt +8 the texture, +0x12 its level << 1)
/// is +0 the rtgt, +8 the texture's readback buffer, +0x10 bytes per texel,
/// +0x14 and +0x18 the level's width and height. Only caller
/// `tex_water_region_map_create_q`.
extern "system" fn view_init(view: u64, rtgt: u64, _c: u64) -> u64 {
    let t = at();
    let (view, rtgt) = (view as usize, rtgt as usize);
    let id = t.thread_id();
    if rtgt == 0 || id == u64::MAX {
        return id;
    }
    // SAFETY: the title's view, rtgt and texture, as the title reads them.
    unsafe {
        let texture = get::<usize>(rtgt + 8);
        put::<u64>(view, rtgt as u64);
        put::<u32>(view + 0x10, t.bits(get::<u8>(texture + 0x3F)) >> 3);
        let level = (get::<u8>(rtgt + 0x12) >> 1) & 0xF;
        put::<u32>(view + 0x14, (u32::from(get::<u16>(texture + 0x38)) >> level).max(1));
        put::<u32>(view + 0x18, (u32::from(get::<u16>(texture + 0x3A)) >> level).max(1));
        let address = buffer_of(get::<usize>(texture + 0x20), Case::RegionMap);
        put::<u64>(view + 8, address);
        address
    }
}

/// In place of `tex_water_query_cpu_views_setup_q(query, slots, a, b, c)`
/// title+0x4F41850: the three sampler views filled, then for each of the
/// query's three views the current (slots +0x50) and previous (+0x68)
/// region map views' addresses, sizes and layout, while every view has an
/// address. A view with no address takes its texture's readback buffer,
/// where the title took the texture's memory. Its one caller
/// (`tex_water_query_cpu_views_pick_slots`) drops the result.
extern "system" fn views_setup(query: u64, slots: u64, a: f32, b: f32, c: f32) -> u64 {
    let t = at();
    let (calls, g) = (&t.c.calls, &t.c.globals);
    let (query, slots) = (query as usize, slots as usize);
    // SAFETY: the title's functions of no argument, its globals, query and
    // slot views, as the title reads and writes them.
    unsafe {
        t.call0(calls.fill_watersystemheightmap);
        let first = get::<u64>(t.g(g.views[0])) != 0;
        t.call0(calls.fill_heightmap_bc7);
        let both = get::<u64>(t.g(g.views[1])) != 0 && first;
        t.call0(calls.fill_rgba8_256x128);
        put::<u32>(query + 0xC, 3);
        let mut ok = get::<u64>(t.g(g.views[2])) != 0 && both;
        let mut k = 0usize;
        loop {
            if !ok || get::<u32>(slots + 8 + 16 * k) == 0 {
                return 0;
            }
            let previous = get::<usize>(slots + 0x68 + 8 * k);
            let current = get::<usize>(slots + 0x50 + 8 * k);
            if current == 0 || previous == 0 {
                return 0;
            }
            let at = query + 32 * k;
            let texture = get::<usize>(get::<usize>(current + 0x10) + 8);
            if texture != 0 {
                put::<u64>(at + 0x28, get::<u64>(t.g(g.region_map_layout)));
                put::<u64>(at + 0x20, u64::from(get::<u16>(texture + 0x3A)) << 32 | u64::from(get::<u16>(texture + 0x38)));
                let mut address = get::<u64>(current + 0x18);
                if address == 0 {
                    address = buffer_of(get::<usize>(texture + 0x20), Case::RegionMap);
                }
                put::<u64>(at + 0x18, address);
            }
            let texture = get::<usize>(get::<usize>(previous + 0x10) + 8);
            let address = if texture == 0 {
                get::<u64>(at + 0x78)
            } else {
                put::<u64>(at + 0x88, get::<u64>(t.g(g.region_map_layout)));
                put::<u64>(at + 0x80, u64::from(get::<u16>(texture + 0x3A)) << 32 | u64::from(get::<u16>(texture + 0x38)));
                let mut address = get::<u64>(previous + 0x18);
                if address == 0 {
                    address = buffer_of(get::<usize>(texture + 0x20), Case::RegionMap);
                }
                put::<u64>(at + 0x78, address);
                address
            };
            ok = address != 0 && get::<u64>(at + 0x18) != 0;
            k += 1;
            if k >= get::<u32>(query + 0xC) as usize {
                break;
            }
        }
        if ok {
            put::<f32>(query + 4, a);
            put::<f32>(query + 8, b);
            put::<f32>(query, c);
            put::<u64>(query + 0xD0, t.g(g.query_sampler) as u64);
            put::<f32>(query + 0xD8, get::<f32>(t.g(g.query_scale)));
        }
        u64::from(ok)
    }
}

/// In place of `tex_water_uav_target_create_cpu_view_q(object, format,
/// width, height, cpu)` title+0x2913410: the target made
/// (`tex_water_uav_target_create_q(object, format, width, height, 0, cpu,
/// 0)`), then, unless it has one, its CPU pointer (+0x10) is the texture's
/// readback buffer. Callers `tex_water_targets_a_create_q` (set A) and
/// `tex_water_targets_b_create_q` (set B); the result is dropped.
extern "system" fn target_create(object: u64, format: u64, width: u64, height: u64, cpu: u64) -> u64 {
    let t = at();
    // SAFETY: the title's function of seven arguments, the arguments as the
    // title passes them on (the fifth a qword 0, the sixth the byte, the
    // seventh a dword 0).
    unsafe {
        let f: extern "system" fn(u64, u64, u64, u64, u64, u64, u64) -> u64 =
            std::mem::transmute(t.f(t.c.calls.uav_target_create));
        f(object, format, width, height, 0, cpu & 0xFF, 0);
    }
    let object = object as usize;
    // SAFETY: the title's object and its texture, as the title reads them.
    unsafe {
        let made = get::<usize>(object);
        let texture = if made != 0 { get::<usize>(made + 8) } else { 0 };
        if texture != 0 {
            let resource = get::<usize>(texture + 0x20);
            if resource != 0 {
                MADE_TARGETS.lock().unwrap_or_else(|e| e.into_inner()).push(resource);
            }
        }
        if get::<u64>(object + 0x10) != 0 {
            return 0;
        }
        if t.thread_id() == u64::MAX {
            return 0;
        }
        let texture = get::<usize>(get::<usize>(object) + 8);
        let address = buffers::water_target(get::<usize>(texture + 0x20), width as u32, height as u32);
        put::<u64>(object + 0x10, address as u64);
    }
    0
}

/// Set A's target count, which `tex_water_targets_a_clear_cpu_q` zeroes.
const SET_A_TARGETS: usize = 10;

/// The resource objects of the water targets made ([`target_create`])
/// since set A was last cleared, oldest first.
static MADE_TARGETS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

// Set A clear after larp-dan via DelusionFix@1aa6a9f8e65bcebf7a19d6f239d749af8185c49a and
// RicerBoy/DropItLikeItsHot@3cce94856fcf598fb5650cbaab9a08458ea77ba6 (`37-legend f097f56`, GPL-3.0-or-later).
/// In place of `tex_water_targets_a_clear_cpu_q()` title+0x5EBEA10.
/// On retail 1.0.2.1 reads the exact ten stock water target CPU pointers from the two
/// alternating banks and queues one shared GPU zero-upload via `buffers::clear_water_set`
/// (`texevents::zero_water_set`). Falls back to clearing the last ten `MADE_TARGETS` on
/// other builds. `LARP_WATER_CLEAR=0` disables.
extern "system" fn targets_a_clear() -> u64 {
    let made = std::mem::take(&mut *MADE_TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    if std::env::var("LARP_WATER_CLEAR")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
    {
        tracing::info!("water set A: GPU clear disabled (LARP_WATER_CLEAR=0)");
        return 0;
    }
    let t = at();
    if let Some((water_size, water_pointers)) = t.water_set_a {
        // SAFETY: verified retail 1.0.2.1 globals read at the exact point of the stock memset calls.
        let (size, pointers) = unsafe {
            (
                get::<[u32; 2]>(t.g(water_size)),
                std::array::from_fn(|i| get::<usize>(t.g(water_pointers[i % 2]) + (i / 2) * 0x20)),
            )
        };
        match buffers::clear_water_set(size, pointers) {
            Ok(bytes) => {
                tracing::info!(?size, bytes, "water set A: queued ten GPU clears (LARP_WATER_CLEAR)");
                return 0;
            }
            Err(why) => {
                tracing::warn!(
                    ?size,
                    why,
                    "water set A: exact pointer-bank clear failed; falling back to MADE_TARGETS zeroing"
                );
            }
        }
    }
    let set_a = &made[made.len().saturating_sub(SET_A_TARGETS)..];
    let mut bytes = 0u64;
    for &resource in set_a {
        match larp_hle::texevents::zeroed(resource) {
            Ok(n) => bytes += n,
            Err(why) => tracing::warn!(resource, why, "copies back: a water set A target not zeroed"),
        }
    }
    tracing::info!(targets = set_a.len(), made = made.len(), bytes, "copies back: water set A zeroed on the card");
    0
}

/// In place of `tex_water_query_item_create(item, layout)` title+0x29260E0:
/// the item's two fields and two plain buffers (+0, +0x18), its target
/// (`tex_water_uav_target_create_square_q(item + 0x278, 0x32, 64, 0, 0)`)
/// and the target's texture at +0x288, as the title makes them; and the
/// texture's readback buffer, made here so that every dispatch into the
/// target is followed by its copy: made at the step's first read, the
/// buffer would hold zeros for that read, the dispatch it reads sent before
/// the ask. Only caller `tex_water_query_items_init_q` (32 items).
extern "system" fn query_item_create(item: u64, layout: u64) -> u64 {
    let t = at();
    let at = item as usize;
    // SAFETY: the title's item in its making; its functions of two and of
    // five arguments (the fifth a dword 0).
    unsafe {
        put::<u32>(at + 0x38, 0);
        put::<u32>(at + 0x30, 2);
        let buffer: extern "system" fn(u64, u64) -> u64 = std::mem::transmute(t.f(t.c.calls.query_item_buffer));
        buffer(item, layout);
        buffer(item + 0x18, layout);
        let create: extern "system" fn(u64, u64, u64, u64, u64) -> u64 =
            std::mem::transmute(t.f(t.c.calls.uav_target_create_square));
        create(item + 0x278, 0x32, 0x40, 0, 0);
        let texture = get::<usize>(get::<usize>(at + 0x278) + 8);
        put::<u64>(at + 0x288, texture as u64);
        buffer_of(get::<usize>(texture + 0x20), Case::QueryTarget);
        texture as u64
    }
}

/// In place of the call of `tex_cpu_address_of_q(memory, resource)` at
/// title+0x1491356 in `tex_water_query_readback_step_q` (state 3): the query
/// target's readback buffer, which the step reads right after.
extern "system" fn query_target(_memory: u64, resource: u64) -> u64 {
    let address = buffer_of(resource as usize, Case::QueryTarget);
    #[cfg(feature = "diagnostics")]
    larp_hle::copyback::check::read_buffer(address as usize);
    address
}

/// In place of `gctx_copy_from_texture_memory_q(context, item)` title+0x0979650:
/// nothing when the item has no copy destination (+0x50); else the
/// context's list (begun if it has none), and in it the copy into the
/// destination. A block of the layer's (an item over a texture the card
/// writes) gets the copy of the item's level, rows in order at the item's
/// pitch (`buffers::item_copy`); any other destination, the title's copy of
/// the texture's memory (`CopyMemoryToMemoryX`, list vt+0x1F0, of the
/// texture's GPU address, item+0x24 bytes).
extern "system" fn copy_from_texture(context: u64, item: u64) -> u64 {
    let t = at();
    let g = &t.c.globals;
    let (context, item) = (context as usize, item as usize);
    // SAFETY: the title's context, item and list, as the title reads them;
    // its functions of one argument and the list's method of five.
    unsafe {
        let destination = get::<u64>(item + 0x50);
        if destination == 0 {
            return 0;
        }
        let mut list = get::<usize>(context + g.context_list);
        if list == 0 {
            t.call1(t.c.calls.cmdlist_begin, (context + g.context_begin) as u64);
            list = get::<usize>(context + g.context_list);
        }
        if buffers::item_copy(list, destination as usize) {
            return 0;
        }
        let size = u64::from(get::<u32>(item + 0x24));
        let source = t.call1(t.c.calls.gpu_address, get::<u64>(item + 0x30));
        let destination = get::<u64>(item + 0x50);
        let method: extern "system" fn(usize, u64, u64, u64, u32) -> u64 =
            std::mem::transmute(get::<usize>(get::<usize>(list) + 0x1F0));
        method(list, destination, source, size, 0);
    }
    0
}

/// In place of `tex_readback_item_free_copy_dest_q(item)` title+0x1F79130: the
/// item's copy destination (+0x50), if any, freed and cleared; a block of
/// the layer's goes back to it (`buffers::item_free`), any other to the
/// title's allocator (`j_j_xmem_free_any_allocator_0`).
extern "system" fn free_copy_dest(item: u64) -> u64 {
    let t = at();
    let item = item as usize;
    // SAFETY: the title's item; the title's function of one argument.
    unsafe {
        let destination = get::<u64>(item + 0x50);
        if destination != 0 {
            // Remove metadata before freeing so address reuse cannot observe stale pitch/rows.
            forget_item_layout(destination as usize);
            if !buffers::item_free(destination as usize) {
                t.call1(t.c.calls.free, destination);
            }
            put::<u64>(item + 0x50, 0);
        }
    }
    0
}

/// Active gate for the three phone-photo/thumbnail `LinearLayout` readers
/// (`01-vodka 0baee1c`); enabled only when all three call sites match and patch.
static PHOTO_LAYOUTS: AtomicBool = AtomicBool::new(false);

/// Local `(row_pitch, rows)` metadata for live layer-owned readback blocks,
/// used until `larp_gpu::copyback::buffers::item_pitch_and_rows` is exposed.
static ITEM_LAYOUTS: LazyLock<Mutex<HashMap<usize, (u32, u32)>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn compute_item_layout(pitch: u32, rows_bytes: u64, depth: u64) -> Option<(u32, u32)> {
    if pitch == 0 || !pitch.is_multiple_of(256) || rows_bytes == 0 || depth == 0 {
        return None;
    }
    let slice_bytes = u64::from(pitch).checked_mul(depth)?;
    if !rows_bytes.is_multiple_of(slice_bytes) {
        return None;
    }
    let rows = u32::try_from(rows_bytes / slice_bytes).ok()?;
    (rows > 0).then_some((pitch, rows))
}

fn record_item_layout(block: usize, pitch: u32, rows_bytes: u64, depth: u64) {
    if block == 0 {
        return;
    }
    let mut map = ITEM_LAYOUTS.lock().unwrap_or_else(|e| e.into_inner());
    match compute_item_layout(pitch, rows_bytes, depth) {
        Some(meta) => {
            map.insert(block, meta);
        }
        None => {
            map.remove(&block);
        }
    }
}

fn forget_item_layout(block: usize) {
    if block == 0 {
        return;
    }
    ITEM_LAYOUTS.lock().unwrap_or_else(|e| e.into_inner()).remove(&block);
}

fn item_pitch_and_rows(block: usize) -> Option<(u32, u32)> {
    if block == 0 {
        return None;
    }
    ITEM_LAYOUTS.lock().unwrap_or_else(|e| e.into_inner()).get(&block).copied()
}

fn linear_layout_pitches(orig_pitch: u32, orig_rows: u32, block_pitch: u32, block_rows: u32) -> Option<(u32, u32)> {
    if block_pitch > orig_pitch && block_rows == orig_rows && block_rows > 0 {
        Some((block_pitch, block_pitch.checked_mul(block_rows)?))
    } else {
        None
    }
}

fn install_photo_layouts<E: std::fmt::Display>(
    sites: &[CallSite; 3],
    matches: impl Fn(&CallSite) -> bool,
    mut install: impl FnMut(&CallSite) -> Result<(), E>,
    enabled: &AtomicBool,
) {
    if let Some(site) = sites.iter().find(|site| !matches(site)) {
        tracing::warn!(rva = format_args!("{:#x}", site.rva), "copies back: photo layout call mismatch; skipping pitch fix");
        return;
    }
    for site in sites {
        if let Err(error) = install(site) {
            tracing::warn!(rva = format_args!("{:#x}", site.rva), %error, "copies back: photo layout hook failed; pitch fix inactive");
            return;
        }
    }
    enabled.store(true, Ordering::Release);
    tracing::debug!("hook: phone photo linear layout pitch fix installed (3/3 sites)");
}

extern "system" fn linear_layout_init(layout: u64, desc: u64) -> u64 {
    let t = at();
    // SAFETY: the three verified sites invoke this two-argument initializer on
    // the reader's stack layout and the live readback item's descriptor (`item + 8`).
    unsafe {
        let original: extern "system" fn(u64, u64) -> u64 = std::mem::transmute(t.f(RETAIL_LINEAR_LAYOUT_INIT));
        init_photo_layout(layout, desc, |a, b| original(a, b), &PHOTO_LAYOUTS, item_pitch_and_rows)
    }
}

/// # Safety
/// `original` accepts `(layout, desc)`, and the caller owns the live readback
/// item through its last pixel read.
unsafe fn init_photo_layout(
    layout: u64,
    desc: u64,
    original: impl FnOnce(u64, u64) -> u64,
    enabled: &AtomicBool,
    lookup: impl FnOnce(usize) -> Option<(u32, u32)>,
) -> u64 {
    let result = original(layout, desc);
    let (layout, desc) = (layout as usize, desc as usize);
    if !enabled.load(Ordering::Acquire)
        || layout == 0
        || desc <= 8
        || layout.checked_add(0x23).is_none()
        || desc.checked_add(0x4F).is_none()
    {
        return result;
    }
    // SAFETY: `desc = item + 8`; verify `item + 0x18` still equals `item + 0x50`
    // (cleared in `free_copy_dest`) so stale/reused descriptors are ignored.
    unsafe {
        let block = get::<usize>(desc + 0x10);
        if block == 0 || block != get::<usize>(desc + 0x48) {
            return result;
        }
        if let Some((pitch, rows)) = lookup(block)
            && let Some((row, slice)) = linear_layout_pitches(get(layout + 0x18), get(layout + 0x20), pitch, rows)
        {
            for offset in [0x08, 0x18] {
                put(layout + offset, row);
                put(layout + offset + 4, slice);
            }
        }
    }
    result
}

/// Whether an item of a card-written texture was said.
static ITEM_SAID: AtomicBool = AtomicBool::new(false);

/// For `hooks.rs` `readback_dest`: whether the item's texture (its
/// resource object) is one the card writes, which gets a block.
pub(crate) fn card_written(resource: usize) -> bool {
    buffers::card_written(resource)
}

/// For `hooks.rs` `readback_dest`: an item over a texture the card writes
/// (its resource object `resource`), the title's `layout` object (the
/// getter) made for the item's description in the plain layout. Its block
/// (`buffers::item_block`) of the item's level at the item's row pitch
/// (+0x58), as large as the layout says the item is (layout vt+56, what
/// `tex_readback_item_copy_out_q` reads), is the copy's destination
/// (+0x50) and the CPU's source (+0x18); +0x24 the layout's size. The
/// layout's offset of the element at (0, 1, 0) (vt+16, what
/// `tex_readback_item_texel_address_q` asks) must be the pitch: said once
/// if not. Returns the size.
///
/// # Safety
/// `item` is the title's readback item in its making, `layout` the
/// getter just made for it.
pub(crate) unsafe fn item_block(item: usize, resource: usize, layout: usize) -> u64 {
    if layout == 0 {
        stop("no block for a readback item of a texture the card writes", "the title made no layout for its description");
    }
    // SAFETY: by the caller: the item's fields and the layout's methods.
    unsafe {
        let methods = get::<usize>(layout);
        let size: extern "system" fn(usize) -> u64 = std::mem::transmute(get::<usize>(methods + 56));
        let offset: extern "system" fn(usize, u32, u32, u32, u32) -> u64 = std::mem::transmute(get::<usize>(methods + 16));
        let pitch = get::<u32>(item + 0x58);
        let layout_size = size(layout) & 0xFFFF_FFFF;
        let row = offset(layout, 0, 1, 0, 0);
        if row != u64::from(pitch) {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "copies back: a readback item's plain layout has rows {row} bytes apart, its pitch is {pitch}; \
                     its reader finds texels where the block does not hold them"
                );
            }
        }
        let level = get::<u32>(item + 0x40);
        let slice = get::<u32>(item + 0x44);
        let rows = u64::from(get::<u32>(item + 0x24));
        let depth = if get::<u8>(item + 0xE) == 3 { u64::from(get::<u16>(item + 0xC)).max(1) } else { 1 };
        let want = layout_size.max(rows) as u32;
        let block = match buffers::item_block(resource, level, slice, pitch, want) {
            Ok(block) => block as u64,
            Err(why) => stop("no block for a readback item of a texture the card writes", why),
        };
        record_item_layout(block as usize, pitch, rows, depth);
        put::<u64>(item + 0x50, block);
        put::<u64>(item + 0x18, block);
        put::<u32>(item + 0x24, layout_size as u32);
        if !ITEM_SAID.swap(true, Ordering::Relaxed) {
            tracing::debug!(
                "copies back: the first readback item of a texture the card writes: {}x{} format {:#x} level {level}, \
                 pitch {pitch}, {layout_size} bytes, in a block of the layer's",
                get::<u16>(item + 8),
                get::<u16>(item + 0xA),
                get::<u8>(item + 0xF),
            );
        }
        layout_size
    }
}

// ----- The check's read points (diagnostics) -----

/// The read points as they were.
#[cfg(feature = "diagnostics")]
static REGION_SAMPLE: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static SET_B_SAMPLE: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static SET_A_SAMPLE: AtomicUsize = AtomicUsize::new(0);

/// In place of `tex_water_region_map_sample_q(query, out, xy)`: the check
/// judges the read of the views' buffers.
#[cfg(feature = "diagnostics")]
extern "system" fn region_sampled(query: u64, out: u64, xy: u64, d: u64) -> u64 {
    larp_hle::copyback::check::read_views(query as usize);
    // SAFETY: the function as it was; the fourth register is passed as found.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(REGION_SAMPLE.load(Ordering::Acquire)) };
    original(query, out, xy, d)
}

/// In place of `tex_water_set_b_sample_cpu(kind, cells, count, out)`: the
/// check judges the ring slot it reads, `(slot + 1) % 3`, as the function
/// picks it (kind 1, both records of the slot; a kind past 1 reads as 2).
#[cfg(feature = "diagnostics")]
extern "system" fn set_b_sampled(kind: u64, cells: u64, count: u64, out: u64) -> u64 {
    let t = at();
    let b = &t.c.set_b;
    // SAFETY: the title's globals in its mapped image; the records'
    // pointers are 8-byte fields.
    unsafe {
        let slot = (get::<u32>(t.g(b.slot)) as usize + 1) % 3;
        let (first, stride, records) = b.kinds[(kind as u32).min(2) as usize];
        for r in 0..records {
            let record = t.g(first) + slot * stride + r * b.record;
            let cpus = b.pointers.map(|p| get::<usize>(record + p));
            larp_hle::copyback::check::read_water(
                larp_hle::copyback::check::WaterSet::B,
                &cpus,
                Some(get::<u32>(record + b.written) == 1),
            );
        }
    }
    // SAFETY: the function as it was, which takes the four arguments.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(SET_B_SAMPLE.load(Ordering::Acquire)) };
    original(kind, cells, count, out)
}

/// In place of `tex_water_query_sample_set_a_q(entry, xy, out, out)`: the
/// check judges the set A targets whose CPU pointers the entry holds.
#[cfg(feature = "diagnostics")]
extern "system" fn set_a_sampled(entry: u64, xy: u64, a: u64, b: u64) -> u64 {
    let pointers = at().c.set_a_pointers;
    if entry != 0 {
        let mut cpus = [0usize; 8];
        for (cpu, &p) in cpus.iter_mut().zip(pointers.iter()) {
            // SAFETY: the title's query entry, which the function reads.
            *cpu = unsafe { get::<usize>(entry as usize + p) };
        }
        larp_hle::copyback::check::read_water(
            larp_hle::copyback::check::WaterSet::A,
            &cpus[..pointers.len().min(8)],
            None,
        );
    }
    // SAFETY: as above.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(SET_A_SAMPLE.load(Ordering::Acquire)) };
    original(entry, xy, a, b)
}

/// Replaces the functions above in the image at `base`. All or none: every
/// entry and the call site are compared before the first is written. The
/// textures the card writes and the CPU reads by address are served only
/// through their readback buffers, so a build with no table, or an image
/// whose entries are not the code the table names, is an error that stops
/// the run. In diagnostics builds the check's read points are detoured. Call before the title runs, after
/// [`crate::mips::install`].
pub fn install(blake3_hex: &str, base: usize) -> Result<(), String> {
    let Some(c) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.copy_back) else {
        return Err("no table of the copies back's functions for this build (copies back): the textures the card \
                    writes and the CPU reads by address are served only through their readback buffers"
            .into());
    };
    let replacements: [(&str, &Function, usize); 7] = [
        ("tex_water_query_item_create", &c.query_item_create, query_item_create as *const () as usize),
        ("tex_rtgt_cpu_view_init_q", &c.view_init, view_init as *const () as usize),
        ("tex_water_query_cpu_views_setup_q", &c.views_setup, views_setup as *const () as usize),
        ("tex_water_uav_target_create_cpu_view_q", &c.target_create, target_create as *const () as usize),
        ("tex_water_targets_a_clear_cpu_q", &c.targets_a_clear, targets_a_clear as *const () as usize),
        ("gctx_copy_from_texture_memory_q", &c.copy_from_texture, copy_from_texture as *const () as usize),
        ("tex_readback_item_free_copy_dest_q", &c.free_copy_dest, free_copy_dest as *const () as usize),
    ];
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = replacements
        .iter()
        .find(|(_, f, _)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f, _)) = differs {
        return Err(format!(
            "{name} at title+{:#x} is not the code the table names (copies back): the textures the card writes and \
             the CPU reads by address are served only through their readback buffers",
            f.rva
        ));
    }
    let site = c.query_read;
    // SAFETY: as above.
    if unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, 5) } != site.bytes {
        return Err(format!(
            "the water query step's call of tex_cpu_address_of_q at title+{:#x} is not the code the table names \
             (copies back)",
            site.rva
        ));
    }
    let water_set_a = blake3_hex
        .starts_with(RETAIL_1_0_2_1_PREFIX)
        .then_some((RETAIL_WATER_SIZE, RETAIL_WATER_POINTERS));
    let _ = AT.set(At { c, base, water_set_a });
    // SAFETY: a direct call of this exact image, compared above; the hook
    // has the called function's signature; no title code runs yet.
    match unsafe { larp_loader::call_site(base + site.rva, &site.bytes, query_target as *const () as usize) } {
        Ok(()) => tracing::debug!(
            "hook: the water query step's call of tex_cpu_address_of_q at title+{:#x} calls the layer (copies back)",
            site.rva
        ),
        Err(e) => panic!("the water query step's call at title+{:#x} not changed after it was compared: {e}", site.rva),
    }
    for (name, f, hook) in replacements {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, its entries compared above, and no title code runs yet.
        match unsafe { larp_loader::replace(base + f.rva, f.entry, hook) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} replaced (copies back)", f.rva),
            Err(e) => panic!(
                "{name} at title+{:#x} not replaced after its entry was compared: {e}; the copies back would be half \
                 replaced",
                f.rva
            ),
        }
    }
    // Diagnostics builds: the check's read points.
    #[cfg(feature = "diagnostics")]
    {
        let detours = [
            ("tex_water_region_map_sample_q", &c.region_sample, region_sampled as *const () as usize, &REGION_SAMPLE),
            ("tex_water_set_b_sample_cpu", &c.set_b_sample, set_b_sampled as *const () as usize, &SET_B_SAMPLE),
            ("tex_water_query_sample_set_a_q", &c.set_a_sample, set_a_sampled as *const () as usize, &SET_A_SAMPLE),
        ];
        for (name, f, hook, original) in detours {
            // SAFETY: as above.
            match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
                Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (copies back checked)", f.rva),
                Err(e) => tracing::debug!("hook: {name} at title+{:#x} not placed: {e} (copies back checked)", f.rva),
            }
        }
    }
    if blake3_hex.eq_ignore_ascii_case(RETAIL_1_0_2_1_BLAKE3) {
        install_photo_layouts(
            &RETAIL_LINEAR_LAYOUT_INITS,
            // SAFETY: full retail 1.0.2.1 BLAKE3 matched; each RVA names a 5-byte call in `.text`.
            |site| unsafe { get::<[u8; 5]>(base + site.rva) == site.bytes },
            // SAFETY: all three call sites matched; no title thread runs yet.
            |site| unsafe {
                larp_loader::call_site(base + site.rva, &site.bytes, linear_layout_init as *const () as usize)
            },
            &PHOTO_LAYOUTS,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_photo_layout_calls_decode_to_initializer() {
        for site in RETAIL_LINEAR_LAYOUT_INITS {
            assert_eq!(site.bytes[0], 0xE8);
            let rel = i32::from_le_bytes(site.bytes[1..5].try_into().unwrap());
            assert_eq!((site.rva as i64 + 5 + rel as i64) as usize, RETAIL_LINEAR_LAYOUT_INIT);
        }
    }

    #[test]
    fn photo_hooks_require_all_three_sites() {
        let sites = [0, 1, 2].map(|rva| CallSite { rva, bytes: [0; 5] });
        for fail in 0..3 {
            let enabled = AtomicBool::new(false);
            install_photo_layouts::<&str>(&sites, |s| s.rva != fail, |_| unreachable!(), &enabled);
            assert!(!enabled.load(Ordering::Relaxed));
        }
        for fail in 0..=3 {
            let enabled = AtomicBool::new(false);
            let mut tried = Vec::new();
            install_photo_layouts(
                &sites,
                |_| true,
                |s| {
                    assert!(!enabled.load(Ordering::Relaxed));
                    tried.push(s.rva);
                    if s.rva == fail { Err("fail") } else { Ok(()) }
                },
                &enabled,
            );
            assert_eq!(tried, &([0, 1, 2])[..(fail + 1).min(3)]);
            assert_eq!(enabled.load(Ordering::Acquire), fail == 3);
        }
    }

    #[test]
    fn linear_layout_and_item_metadata_helpers() {
        assert_eq!(linear_layout_pitches(3456, 536, 3584, 536), Some((3584, 1_921_024)));
        assert_eq!(linear_layout_pitches(3840, 536, 3840, 536), None);
        assert_eq!(linear_layout_pitches(3456, 536, 3584, 134), None);
        assert_eq!(linear_layout_pitches(1, 2, 1 << 31, 2), None);
        assert_eq!(compute_item_layout(3584, 3584 * 536, 1), Some((3584, 536)));
        assert_eq!(compute_item_layout(3584, 3584 * 536 * 2, 2), Some((3584, 536)));
        assert_eq!(compute_item_layout(3500, 3500 * 536, 1), None);
        assert_eq!(compute_item_layout(3584, 3584 * 536 + 1, 1), None);

        record_item_layout(0xDEAD_BEE0, 3584, 3584 * 536, 1);
        assert_eq!(item_pitch_and_rows(0xDEAD_BEE0), Some((3584, 536)));
        forget_item_layout(0xDEAD_BEE0);
        assert_eq!(item_pitch_and_rows(0xDEAD_BEE0), None);
    }

    #[test]
    fn photo_readers_update_only_pitch_pairs_when_enabled_and_live() {
        for (enabled, destination, metadata, adjust) in [
            (false, 17, Some((3584, 536)), false),
            (true, 0, Some((3584, 536)), false),
            (true, 19, Some((3584, 536)), false),
            (true, 17, None, false),
            (true, 17, Some((3456, 536)), false),
            (true, 17, Some((3584, 536)), true),
        ] {
            let mut item = [0usize; 11];
            item[3] = 17;
            item[10] = destination;
            let desc = item.as_ptr() as u64 + 8;
            let mut fields = [0xA5A5_A5A5u32; 12];
            let layout = fields.as_mut_ptr() as u64;
            let mut expected = fields;
            expected[6] = 3456;
            expected[8] = 536;
            // SAFETY: live item and layout cover every accessed offset.
            let out = unsafe {
                init_photo_layout(
                    layout,
                    desc,
                    |a, _| {
                        put(a as usize + 0x18, 3456u32);
                        put(a as usize + 0x20, 536u32);
                        42
                    },
                    &AtomicBool::new(enabled),
                    |_| metadata,
                )
            };
            if adjust {
                expected[2..4].copy_from_slice(&[3584, 1_921_024]);
                expected[6..8].copy_from_slice(&[3584, 1_921_024]);
            }
            assert_eq!(out, 42);
            assert_eq!(fields, expected);
        }
        for (a, b) in [(0, 16), (16, 0), (16, 8), (u64::MAX, 16), (16, u64::MAX)] {
            // SAFETY: closure does not dereference pointers; guard returns before deref.
            assert_eq!(unsafe { init_photo_layout(a, b, |x, y| x ^ y, &AtomicBool::new(true), |_| unreachable!()) }, a ^ b);
        }
    }
}
