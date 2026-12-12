//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so a layout whose
//! reservation the title freed is dropped here and its heap goes with the
//! last resource in it.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `larp_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_HEAP_TIER_2, ID3D12Heap,
    ID3D12Resource,
};

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
    /// If this member is a single-plane depth+UAV texture, the host description
    /// of its colour twin (`crate::resource::one_plane_twin_desc`), placed in a
    /// sibling alias heap under the exact same physical-page sharing graph.
    twin: Option<D3D12_RESOURCE_DESC>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
    /// Separate alias heap for depth+UAV colour twins of pool members, packed
    /// using the exact same `shares` graph (so a twin never aliases its own
    /// depth texture, only twins whose parent depth textures share physical pages).
    twin_heap: Option<ID3D12Heap>,
    twin_places: HashMap<usize, (u64, D3D12_RESOURCE_DESC)>,
}

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    layouts: Vec<Layout>,
    /// Reservations (with their placement) no heap could be made for: not
    /// tried again.
    refused: Vec<(usize, usize, u64)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
const PLACED_TWINS: usize = 8;
const COUNTS: usize = 9;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes, twin own bytes, twin heap bytes.
static LAST: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
/// `twin`: optional single-plane colour-twin description for depth+UAV textures.
pub(crate) fn member(
    object: usize,
    address: usize,
    end: usize,
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
    twin: Option<D3D12_RESOURCE_DESC>,
) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    state().get_or_insert_with(State::default).members.insert(address, Member { object, end, desc, casts, twin });
}

/// `object` at `address` ended.
pub(crate) fn gone(object: usize, address: usize) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    if s.members.get(&address).is_some_and(|m| m.object == object) {
        s.members.remove(&address);
    }
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    if !crate::cardmem::share_buffers() {
        return None;
    }
    let found = place(address, &buffer_desc(size));
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// Where the colour twin of the depth+UAV texture at `address` (description
/// `desc`) is placed in the sibling twin alias heap. `None` if not in the
/// alias pool, pool sharing is off, or twin placement was not laid out.
pub(crate) fn twin(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    let layout = ensure_layout(s, range, placement)?;
    let heap = layout.twin_heap.as_ref()?;
    let &(offset, ref laid) = layout.twin_places.get(&address)?;
    if !same(laid, desc) {
        return None;
    }
    COUNT[PLACED_TWINS].fetch_add(1, Relaxed);
    Some((heap.clone(), offset))
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
    const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn ensure_layout(s: &mut State, range: (usize, usize), placement: u64) -> Option<&Layout> {
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one go, and of reservations
        // the title freed: their heaps stay with what is still placed in
        // them.
        let live = crate::regions::pool_ranges();
        s.layouts.retain(|l| l.placement == placement && live.contains(&l.range));
        s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        if s.refused.contains(&(range.0, range.1, placement)) {
            return None;
        }
        match lay_out(&s.members, range, placement) {
            Ok(layout) => s.layouts.push(layout),
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(Why::NoHeap) => {
                COUNT[NO_HEAP].fetch_add(1, Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        }
    }
    s.layouts.iter().find(|l| l.range == range && l.placement == placement)
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    let layout = ensure_layout(s, range, placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    Some((layout.heaps[place.heap].clone(), place.offset))
}

enum Why {
    Busy,
    NoHeap,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment).
fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    // (The pages come in address order: `(vpage_va, physical_page)`.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(move |&(vpage, phys)| {
            let start = from.saturating_sub(vpage);
            let end = to.saturating_sub(vpage).min(PAGE);
            (phys, vpage, start, end)
        })
    };
    struct One {
        address: usize,
        bytes: u64,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
        twin: Option<D3D12_RESOURCE_DESC>,
    }
    let one_heap = crate::hostcaps::of(&host.device).heap_tier >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let share_buffers = crate::cardmem::share_buffers();
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<(usize, usize, usize, usize)>> = HashMap::new();
    for (&address, m) in members.range(range.0..range.1) {
        if !share_buffers && m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            continue;
        }
        // One the title gave no pages has no memory of the pool's.
        let mut any = false;
        for (page, vpage, start, end) in under(address, m.end) {
            if start < end {
                by_page.entry(page).or_default().push((ones.len(), vpage, start, end));
                any = true;
            }
        }
        if !any {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                by_page.values_mut().for_each(|v| v.retain(|&(idx, ..)| idx != ones.len()));
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        ones.push(One {
            address,
            bytes: (m.end - address) as u64,
            desc: m.desc,
            size,
            alignment,
            heap: if one_heap { 0 } else { kind(&m.desc) },
            twin: m.twin,
        });
    }
    let mut shares: Vec<Vec<bool>> = vec![vec![false; ones.len()]; ones.len()];
    let mut common: Vec<Vec<u64>> = vec![vec![0; ones.len()]; ones.len()];
    for there in by_page.values() {
        for &(i, va_i, s_i, e_i) in there {
            for &(j, va_j, s_j, e_j) in there {
                if i != j && page_entries_alias(va_i, s_i, e_i, va_j, s_j, e_j) {
                    shares[i][j] = true;
                    let shared = e_i.min(e_j).saturating_sub(s_i.max(s_j)) as u64;
                    common[i][j] = common[i][j].saturating_add(shared);
                }
            }
        }
    }
    let limit_overlap = alias_overlap_limit();
    // Largest first, each at the lowest offset (0, or the end of one
    // placed) where everything placed that it would overlap shares a page
    // with it (and, when `LARP_ALIAS_OVERLAP_LIMIT` is on, overlaps by no more
    // host bytes than the title's shared physical bytes allow).
    let mut order: Vec<usize> = (0..ones.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(ones[i].size), ones[i].address));
    let heaps_n = if one_heap { 1 } else { 3 };
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
    let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps_n];
    let mut offsets = vec![0u64; ones.len()];
    for &i in &order {
        let one = &ones[i];
        let there = &mut placed[one.heap];
        let at = ends[one.heap]
            .iter()
            .map(|&end| end.next_multiple_of(one.alignment))
            .find(|&at| {
                there.iter().all(|&(from, to, j)| {
                    if to <= at || from >= at + one.size {
                        return true;
                    }
                    if !shares[i][j] {
                        return false;
                    }
                    if !limit_overlap {
                        return true;
                    }
                    let overlap = to.min(at + one.size) - from.max(at);
                    overlap <= allowed_overlap(common[i][j], one.bytes, one.size, ones[j].bytes, ones[j].size)
                })
            })
            .unwrap_or(0);
        offsets[i] = at;
        there.push((at, at + one.size, i));
        let end = at + one.size;
        let ends = &mut ends[one.heap];
        if let Err(spot) = ends.binary_search(&end) {
            ends.insert(spot, end);
        }
    }
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment = there.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(alignment),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alignment,
            Flags: flags[n],
        };
        let mut heap: Option<ID3D12Heap> = None;
        let t0 = crate::hitch::enabled().then(std::time::Instant::now);
        // SAFETY: plain creation.
        let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
        if let Some(t0) = t0 {
            crate::hitch::record_extra(crate::hitch::Extra::CreateHeap, t0.elapsed().as_micros() as u64, desc.SizeInBytes);
        }
        let Some(heap) = made.as_ref().ok().and(heap) else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "alias pool: no heap for its host copies: each gets memory of its own"
            );
            return Err(Why::NoHeap);
        };
        crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Critical);
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
        crate::host::name(&heap, || format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0));
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    // Pack single-plane colour twins of depth+UAV pool members into a separate
    // sibling alias heap using the exact same physical-page `shares` graph: a
    // twin never overlaps its own depth texture (separate heap) and overlaps
    // another twin only where their parent depth textures share a physical page.
    struct TwinOne {
        one_idx: usize,
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
    }
    let mut twin_ones: Vec<TwinOne> = Vec::new();
    for (idx, o) in ones.iter().enumerate() {
        let Some(tdesc) = o.twin else { continue };
        // SAFETY: plain query on a live device.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[tdesc]) };
        if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
            continue;
        }
        twin_ones.push(TwinOne {
            one_idx: idx,
            address: o.address,
            desc: tdesc,
            size: info.SizeInBytes,
            alignment: info.Alignment.max(PAGE as u64),
        });
    }
    let mut twin_heap: Option<ID3D12Heap> = None;
    let mut twin_places: HashMap<usize, (u64, D3D12_RESOURCE_DESC)> = HashMap::new();
    let mut twin_own = 0u64;
    let mut twin_held = 0u64;
    if !twin_ones.is_empty() {
        let mut torder: Vec<usize> = (0..twin_ones.len()).collect();
        torder.sort_by_key(|&k| (std::cmp::Reverse(twin_ones[k].size), twin_ones[k].address));
        let mut tplaced: Vec<(u64, u64, usize, u64)> = Vec::new();
        let mut tends: Vec<u64> = vec![0];
        let mut toffsets = vec![0u64; twin_ones.len()];
        for &k in &torder {
            let t = &twin_ones[k];
            let i = t.one_idx;
            let at = tends
                .iter()
                .map(|&end| end.next_multiple_of(t.alignment))
                .find(|&at| {
                    tplaced.iter().all(|&(from, to, j, j_size)| {
                        if to <= at || from >= at + t.size {
                            return true;
                        }
                        if !shares[i][j] {
                            return false;
                        }
                        if !limit_overlap {
                            return true;
                        }
                        let overlap = to.min(at + t.size) - from.max(at);
                        overlap
                            <= allowed_overlap(
                                common[i][j],
                                ones[i].bytes,
                                t.size,
                                ones[j].bytes,
                                j_size,
                            )
                    })
                })
                .unwrap_or(0);
            toffsets[k] = at;
            tplaced.push((at, at + t.size, i, t.size));
            let end = at + t.size;
            if let Err(spot) = tends.binary_search(&end) {
                tends.insert(spot, end);
            }
        }
        let top = tplaced.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let talign = twin_ones.iter().map(|t| t.alignment).max().unwrap_or(PAGE as u64);
        let tdesc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(talign),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: talign,
            Flags: if one_heap { D3D12_HEAP_FLAG_NONE } else { D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES },
        };
        let mut theap: Option<ID3D12Heap> = None;
        let t0 = crate::hitch::enabled().then(std::time::Instant::now);
        // SAFETY: plain creation.
        let tmade = unsafe { host.device.CreateHeap(&tdesc, &mut theap) };
        if let Some(t0) = t0 {
            crate::hitch::record_extra(crate::hitch::Extra::CreateHeap, t0.elapsed().as_micros() as u64, tdesc.SizeInBytes);
        }
        if let Some(h) = tmade.as_ref().ok().and(theap) {
            crate::residency::set_heap(&host.device, &h, crate::residency::Priority::Critical);
            crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &h);
            crate::host::name(&h, || format!("the alias pool {:#x}+{:#x}, depth twins", range.0, range.1 - range.0));
            twin_own = twin_ones.iter().map(|t| t.size).sum();
            twin_held = tdesc.SizeInBytes;
            for (k, t) in twin_ones.iter().enumerate() {
                twin_places.insert(t.address, (toffsets[k], t.desc));
            }
            twin_heap = Some(h);
        } else {
            tracing::warn!(
                error = ?tmade.err(),
                bytes = tdesc.SizeInBytes,
                "alias pool: no heap for depth twins: each twin gets memory of its own"
            );
        }
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    LAST[3].store(twin_own, Relaxed);
    LAST[4].store(twin_held, Relaxed);
    tracing::debug!(
        "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
         own each, {} MB in {} heap(s); depth twins: {} members, {} MB with memory of its own each, {} MB in {} heap(s); \
         members overlapping only where the title has them share a page",
        range.0,
        range.1 - range.0,
        ones.len(),
        members.range(range.0..range.1).count(),
        own >> 20,
        held >> 20,
        heaps.len(),
        twin_places.len(),
        twin_own >> 20,
        twin_held >> 20,
        usize::from(twin_heap.is_some()),
    );
    let places = ones
        .iter()
        .enumerate()
        .map(|(i, o)| (o.address, Place { heap: o.heap, offset: offsets[i], desc: o.desc }))
        .collect();
    Ok(Layout { range, placement, heaps, places, twin_heap, twin_places })
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

/// Two entries mapped to the same physical 64 KiB page genuinely alias if they
/// live at different virtual pages (remapped physical page) or if their byte
/// ranges within the same virtual page overlap. Sub-64 KiB resources packed
/// side-by-side inside the same virtual page do NOT alias and can be live together.
fn page_entries_alias(va_a: usize, s_a: usize, e_a: usize, va_b: usize, s_b: usize, e_b: usize) -> bool {
    va_a != va_b || (s_a < e_b && s_b < e_a)
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps (depth twins: {} MB own -> {} MB in heap); \
         host copies placed in a heap since the start: {} textures, {} buffers, {} twins; made with memory of their own: \
         {} not in the layout (made after it), {} of another description than laid out, {} whose placement the host refused \
         (each expected 0); layouts put off because the pages' table was busy {}, heaps refused {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        LAST[3].load(Relaxed) >> 20,
        LAST[4].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[PLACED_TWINS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
    );
    shared_depth::report();
}

/// Shared-address aliasing for single-plane depth+UAV textures and their colour
/// twins outside the alias pool (e.g. the title's 104 local-light shadow-cache
/// slots, each hosting 3 mutually-exclusive shapes at the exact same
/// `Backing::Address`: 1-slice spot, 3-slice paraboloid, 6-slice cube).
///
/// Packs all multi-sibling addresses into one shared depth heap and one shared
/// twin heap (disjoint across distinct addresses; overlapping ONLY across
/// shapes registered at the exact same title address), cutting 531.5 MiB across
/// 624 committed allocations down to 236.0 MiB across 2 heaps (-295.5 MiB VRAM).
pub(crate) mod shared_depth {
    use super::*;

    struct Sibling {
        object: usize,
        desc: D3D12_RESOURCE_DESC,
        casts: Box<[u32]>,
        twin: D3D12_RESOURCE_DESC,
    }

    struct Slot {
        depth_heap: ID3D12Heap,
        depth_offset: u64,
        depth_bytes: u64,
        twin_heap: Option<ID3D12Heap>,
        twin_offset: u64,
        twin_bytes: u64,
    }

    #[derive(Default)]
    struct SharedState {
        by_addr: HashMap<usize, Vec<Sibling>>,
        slots: HashMap<usize, Slot>,
        refused: std::collections::HashSet<usize>,
    }
    // SAFETY: D3D12 heaps are free-threaded.
    unsafe impl Send for SharedState {}

    static SHARED: Mutex<Option<SharedState>> = Mutex::new(None);
    // 0=layouts, 1=addrs, 2=depth_placed, 3=twin_placed, 4=depth_own_bytes,
    // 5=depth_heap_bytes, 6=twin_own_bytes, 7=twin_heap_bytes, 8=refused
    static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    // Diagnostic barrier counters for aliased depth textures:
    // 0=undef_or_discard, 1=keep_to_dsv_write, 2=keep_to_uav
    #[cfg(feature = "diagnostics")]
    static DEPTH_BARRIERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_depth_barrier(kind: usize) {
        if let Some(c) = DEPTH_BARRIERS.get(kind) {
            c.fetch_add(1, Relaxed);
        }
    }

    fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(std::env::var("LARP_SHARE_DEPTH_ALIAS").ok().as_deref(), Some("0" | "false" | "off"))
        }) && crate::cardmem::share_pool()
    }

    /// Registers a non-poolheap single-plane depth+UAV texture object created at
    /// `address`.
    pub(crate) fn member(
        object: usize,
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        casts: Box<[u32]>,
        twin: D3D12_RESOURCE_DESC,
    ) {
        if address == 0 || crate::regions::pool_range_of(address).is_some() {
            return;
        }
        let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let st = g.get_or_insert_with(SharedState::default);
        let list = st.by_addr.entry(address).or_default();
        if !list.iter().any(|s| s.object == object) {
            list.push(Sibling { object, desc, casts, twin });
        }
    }

    /// Unregisters a released resource object at `address`.
    pub(crate) fn gone(object: usize, address: usize) {
        if address == 0 {
            return;
        }
        let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = g.as_mut() else { return };
        if let Some(list) = st.by_addr.get_mut(&address) {
            list.retain(|s| s.object != object);
            if list.is_empty() {
                st.by_addr.remove(&address);
                st.slots.remove(&address);
                st.refused.remove(&address);
            }
        }
    }

    /// Packs a set of `(addr, size, align)` groups disjointly into aligned offsets
    /// (largest first), returning `(total_bytes, max_align, Vec<(addr, offset, size)>)`.
    pub(crate) fn pack_disjoint(mut groups: Vec<(usize, u64, u64)>) -> (u64, u64, Vec<(usize, u64, u64)>) {
        groups.sort_by_key(|&(addr, size, _)| (std::cmp::Reverse(size), addr));
        let mut cursor = 0u64;
        let mut max_align = PAGE as u64;
        let mut placed = Vec::with_capacity(groups.len());
        for (addr, size, align) in groups {
            let align = align.max(PAGE as u64);
            max_align = max_align.max(align);
            let offset = cursor.next_multiple_of(align);
            placed.push((addr, offset, size));
            cursor = offset + size;
        }
        let total = cursor.max(PAGE as u64).next_multiple_of(max_align);
        (total, max_align, placed)
    }

    fn ensure_slot(st: &mut SharedState, address: usize) -> bool {
        if st.slots.contains_key(&address) {
            return true;
        }
        if st.refused.contains(&address) {
            return false;
        }
        if st.by_addr.get(&address).is_none_or(|v| v.len() < 2) {
            return false;
        }
        let Some(host) = crate::host::host() else {
            return false;
        };
        // Batch-lay-out all currently-registered multi-sibling addresses without a slot
        // so all 104 shadow-cache slots share a single depth heap + a single twin heap.
        let pending_addrs: Vec<usize> = st
            .by_addr
            .iter()
            .filter(|&(addr, v)| v.len() >= 2 && !st.slots.contains_key(addr) && !st.refused.contains(addr))
            .map(|(&addr, _)| addr)
            .collect();
        if pending_addrs.is_empty() {
            return false;
        }
        let mut depth_groups: Vec<(usize, u64, u64)> = Vec::with_capacity(pending_addrs.len());
        let mut twin_groups: Vec<(usize, u64, u64)> = Vec::with_capacity(pending_addrs.len());
        let mut depth_own_sum = 0u64;
        let mut twin_own_sum = 0u64;
        let mut sibling_total = 0usize;
        for &addr in &pending_addrs {
            let Some(sibs) = st.by_addr.get(&addr) else { continue };
            let (mut d_max_size, mut d_max_align) = (0u64, PAGE as u64);
            let (mut t_max_size, mut t_max_align) = (0u64, PAGE as u64);
            let mut ok = true;
            let mut local_d_own = 0u64;
            let mut local_t_own = 0u64;
            for s in sibs {
                // SAFETY: plain query on a live device.
                let di = unsafe { host.device.GetResourceAllocationInfo(0, &[s.desc]) };
                if di.SizeInBytes == u64::MAX || di.Alignment == 0 {
                    ok = false;
                    break;
                }
                let cast = castable_info(host, &s.desc, &s.casts);
                let ds = di.SizeInBytes.max(cast.map_or(0, |c| c.0));
                let da = di.Alignment.max(cast.map_or(0, |c| c.1)).max(PAGE as u64);
                d_max_size = d_max_size.max(ds);
                d_max_align = d_max_align.max(da);
                local_d_own += ds;

                // SAFETY: plain query on a live device.
                let ti = unsafe { host.device.GetResourceAllocationInfo(0, &[s.twin]) };
                if ti.SizeInBytes == u64::MAX || ti.Alignment == 0 {
                    ok = false;
                    break;
                }
                let ts = ti.SizeInBytes;
                let ta = ti.Alignment.max(PAGE as u64);
                t_max_size = t_max_size.max(ts);
                t_max_align = t_max_align.max(ta);
                local_t_own += ts;
            }
            if !ok || d_max_size == 0 || t_max_size == 0 {
                st.refused.insert(addr);
                continue;
            }
            depth_groups.push((addr, d_max_size, d_max_align));
            twin_groups.push((addr, t_max_size, t_max_align));
            depth_own_sum += local_d_own;
            twin_own_sum += local_t_own;
            sibling_total += sibs.len();
        }
        if depth_groups.is_empty() {
            return false;
        }
        let one_heap = crate::hostcaps::of(&host.device).heap_tier >= D3D12_RESOURCE_HEAP_TIER_2.0;
        let (depth_total, depth_align, depth_placed) = pack_disjoint(depth_groups);
        let depth_desc = D3D12_HEAP_DESC {
            SizeInBytes: depth_total,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: depth_align,
            Flags: if one_heap { D3D12_HEAP_FLAG_NONE } else { D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES },
        };
        let mut depth_heap: Option<ID3D12Heap> = None;
        let t0 = crate::hitch::enabled().then(std::time::Instant::now);
        // SAFETY: plain heap creation on our live device.
        let made_d = unsafe { host.device.CreateHeap(&depth_desc, &mut depth_heap) };
        if let Some(t0) = t0 {
            crate::hitch::record_extra(crate::hitch::Extra::CreateHeap, t0.elapsed().as_micros() as u64, depth_total);
        }
        let Some(depth_heap) = made_d.as_ref().ok().and(depth_heap) else {
            tracing::warn!(error = ?made_d.err(), bytes = depth_total, "shared-address depth alias: depth heap refused");
            for &(addr, _, _) in &depth_placed {
                st.refused.insert(addr);
            }
            STATS[8].fetch_add(1, Relaxed);
            return false;
        };
        crate::residency::set_heap(&host.device, &depth_heap, crate::residency::Priority::Critical);
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &depth_heap);
        crate::host::name(&depth_heap, || {
            format!("shared-address depth alias ({} slots, {} MiB)", depth_placed.len(), depth_total >> 20)
        });

        let (twin_total, twin_align, twin_placed) = pack_disjoint(twin_groups);
        let twin_desc = D3D12_HEAP_DESC {
            SizeInBytes: twin_total,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: twin_align,
            Flags: if one_heap { D3D12_HEAP_FLAG_NONE } else { D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES },
        };
        let mut twin_heap_opt: Option<ID3D12Heap> = None;
        let t0 = crate::hitch::enabled().then(std::time::Instant::now);
        // SAFETY: plain heap creation on our live device.
        let made_t = unsafe { host.device.CreateHeap(&twin_desc, &mut twin_heap_opt) };
        if let Some(t0) = t0 {
            crate::hitch::record_extra(crate::hitch::Extra::CreateHeap, t0.elapsed().as_micros() as u64, twin_total);
        }
        let twin_heap = match made_t.as_ref().ok().and(twin_heap_opt) {
            Some(h) => {
                crate::residency::set_heap(&host.device, &h, crate::residency::Priority::Critical);
                crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &h);
                crate::host::name(&h, || {
                    format!("shared-address depth-twin alias ({} slots, {} MiB)", twin_placed.len(), twin_total >> 20)
                });
                Some(h)
            }
            None => {
                tracing::warn!(error = ?made_t.err(), bytes = twin_total, "shared-address depth alias: twin heap refused; twins committed instead");
                STATS[8].fetch_add(1, Relaxed);
                None
            }
        };
        let twin_map: HashMap<usize, (u64, u64)> = twin_placed.into_iter().map(|(a, o, s)| (a, (o, s))).collect();
        let groups_n = depth_placed.len();
        for (addr, d_off, d_size) in depth_placed {
            let (t_off, t_size) = twin_map.get(&addr).copied().unwrap_or((0, 0));
            st.slots.insert(
                addr,
                Slot {
                    depth_heap: depth_heap.clone(),
                    depth_offset: d_off,
                    depth_bytes: d_size,
                    twin_heap: twin_heap.clone(),
                    twin_offset: t_off,
                    twin_bytes: t_size,
                },
            );
        }
        let twin_held = if twin_heap.is_some() { twin_total } else { 0 };
        STATS[0].fetch_add(1, Relaxed);
        STATS[1].fetch_add(groups_n as u64, Relaxed);
        STATS[4].fetch_add(depth_own_sum, Relaxed);
        STATS[5].fetch_add(depth_total, Relaxed);
        STATS[6].fetch_add(twin_own_sum, Relaxed);
        STATS[7].fetch_add(twin_held, Relaxed);
        tracing::info!(
            "shared-address depth alias: {groups_n} shared addresses ({sibling_total} textures): depth {} MiB -> {} MiB, \
             twins {} MiB -> {} MiB (saved {} MiB VRAM)",
            depth_own_sum >> 20,
            depth_total >> 20,
            twin_own_sum >> 20,
            twin_held >> 20,
            (depth_own_sum.saturating_sub(depth_total) + twin_own_sum.saturating_sub(twin_held)) >> 20,
        );
        st.slots.contains_key(&address)
    }

    /// Returns `(depth_heap, offset)` if `address` is a multi-sibling shared-address
    /// depth+UAV group and `desc` fits its laid-out slot.
    pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
        if address == 0 || !enabled() || (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).0 == 0 {
            return None;
        }
        let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let st = g.as_mut()?;
        if !ensure_slot(st, address) {
            return None;
        }
        let slot = st.slots.get(&address)?;
        let host = crate::host::host()?;
        // SAFETY: plain query on a live device.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[*desc]) };
        if info.SizeInBytes == u64::MAX
            || info.Alignment == 0
            || info.SizeInBytes > slot.depth_bytes
            || !slot.depth_offset.is_multiple_of(info.Alignment)
        {
            return None;
        }
        STATS[2].fetch_add(1, Relaxed);
        Some((slot.depth_heap.clone(), slot.depth_offset))
    }

    /// Returns `(twin_heap, offset)` if `address` is a multi-sibling shared-address
    /// depth+UAV group and colour-twin `desc` fits its laid-out twin slot.
    pub(crate) fn twin(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
        if address == 0 || !enabled() {
            return None;
        }
        let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let st = g.as_mut()?;
        if !ensure_slot(st, address) {
            return None;
        }
        let slot = st.slots.get(&address)?;
        let heap = slot.twin_heap.as_ref()?;
        let host = crate::host::host()?;
        // SAFETY: plain query on a live device.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[*desc]) };
        if info.SizeInBytes == u64::MAX
            || info.Alignment == 0
            || info.SizeInBytes > slot.twin_bytes
            || !slot.twin_offset.is_multiple_of(info.Alignment)
        {
            return None;
        }
        STATS[3].fetch_add(1, Relaxed);
        Some((heap.clone(), slot.twin_offset))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn report() {
        let s: [u64; 9] = std::array::from_fn(|i| STATS[i].load(Relaxed));
        if s[0] == 0 && s[2] == 0 && s[3] == 0 {
            return;
        }
        let b: [u64; 3] = std::array::from_fn(|i| DEPTH_BARRIERS[i].load(Relaxed));
        tracing::debug!(
            "shared-address depth alias (outside poolheap): {} layouts, {} shared addresses; depth placed {} ({} MiB own -> \
             {} MiB heap), twins placed {} ({} MiB own -> {} MiB heap), refused {}; aliased depth barriers: {} undef/discard, \
             {} keep->dsv_write, {} keep->uav",
            s[0],
            s[1],
            s[2],
            s[4] >> 20,
            s[5] >> 20,
            s[3],
            s[6] >> 20,
            s[7] >> 20,
            s[8],
            b[0],
            b[1],
            b[2],
        );
    }
}

/// `LARP_ALIAS_OVERLAP_LIMIT` (default ON; `=0` disables): bounds host-heap
/// overlap between partially-sharing alias-pool members by the proportion of
/// console physical bytes they actually share (`larpcity/larp#1816`).
fn alias_overlap_limit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_ALIAS_OVERLAP_LIMIT").map_or(true, |v| v.trim() != "0"))
}

/// Maximum host-heap bytes two members with `common` shared physical bytes
/// (out of `bytes_a`/`bytes_b` console bytes and `size_a`/`size_b` host bytes)
/// may overlap without clobbering unshared retained pages.
fn allowed_overlap(common: u64, bytes_a: u64, size_a: u64, bytes_b: u64, size_b: u64) -> u64 {
    let scaled = |bytes: u64, size: u64| {
        if bytes == 0 {
            0
        } else {
            (u128::from(common.min(bytes)) * u128::from(size) / u128::from(bytes)) as u64
        }
    };
    scaled(bytes_a, size_a).min(scaled(bytes_b, size_b))
}

#[cfg(test)]
mod tests {
    use super::{allowed_overlap, page_entries_alias, shared_depth};

    #[test]
    fn partial_page_sharing_caps_host_overlap_proportionally() {
        const MIB: u64 = 1 << 20;
        // Two 4 MiB textures sharing 1 MiB physically can overlap by at most 1 MiB on host.
        assert_eq!(allowed_overlap(MIB, 4 * MIB, 4 * MIB, 4 * MIB, 4 * MIB), MIB);
        // Full sharing allows full overlap up to the smaller host allocation.
        assert_eq!(allowed_overlap(4 * MIB, 4 * MIB, 4 * MIB, 4 * MIB, 6 * MIB), 4 * MIB);
        // Zero common bytes allows zero overlap.
        assert_eq!(allowed_overlap(0, 4 * MIB, 4 * MIB, 4 * MIB, 4 * MIB), 0);
    }

    #[test]
    fn sub_page_disjoint_siblings_do_not_alias() {
        assert!(!page_entries_alias(0x10000, 0x0000, 0x4000, 0x10000, 0x4000, 0x8000));
        assert!(page_entries_alias(0x10000, 0x0000, 0x5000, 0x10000, 0x4000, 0x8000));
        assert!(page_entries_alias(0x10000, 0x0000, 0x4000, 0x20000, 0x4000, 0x8000));
    }

    #[test]
    fn shared_depth_pack_disjoint_packs_shadow_cache_with_zero_waste() {
        const MIB: u64 = 1 << 20;
        const KIB_64: u64 = 64 << 10;
        let mut groups = Vec::new();
        // 4 big (8 MiB), 24 medium (2 MiB), 76 small (0.5 MiB) = 118 MiB exact.
        for i in 0..4usize {
            groups.push((0x1000_0000 + i * 0x80_0000, 8 * MIB, KIB_64));
        }
        for i in 0..24usize {
            groups.push((0x2000_0000 + i * 0x20_0000, 2 * MIB, KIB_64));
        }
        for i in 0..76usize {
            groups.push((0x3000_0000 + i * 0x8_0000, 512 << 10, KIB_64));
        }
        let (total, align, placed) = shared_depth::pack_disjoint(groups);
        assert_eq!(align, KIB_64);
        assert_eq!(total, 118 * MIB);
        assert_eq!(placed.len(), 104);
        // Verify all slots are pairwise disjoint and aligned.
        for w in placed.windows(2) {
            assert_eq!(w[0].1 % KIB_64, 0);
            assert!(w[0].1 + w[0].2 <= w[1].1);
        }
    }
}
