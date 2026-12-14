//! Frame generation and sharpening when upscaler is off (ported from `DropItLikeItsHot`,
//! GPL-3.0-or-later): captures depth, motion vectors, and output from the title's own
//! `CS_TAA2_Resolve` temporal pass so frame generation and pre-tonemap sharpening work
//! natively without DLSS/FSR.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::descriptor::TableView;
use crate::object::This;

/// Identifies the title's temporal resolve shader by its name inside the container.
pub(crate) fn is_resolve(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_TAA2_Resolve";
    memchr::memmem::find(container, NAME).is_some()
}

thread_local! {
    /// Active title command list being dispatched on this thread.
    static TITLE_LIST: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn dispatching(list: This) {
    TITLE_LIST.with(|c| c.set(list as usize));
}

pub(crate) fn frame_reset() {
    RESET.store(true, Relaxed);
    HISTORY.store(false, Relaxed);
    held(&OUTPUTS).clear();
}

static RESET: AtomicBool = AtomicBool::new(false);
static HISTORY: AtomicBool = AtomicBool::new(false);
static OUTPUTS: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());
const OUTPUTS_KEPT: usize = 4;
static SHARPENED: AtomicU64 = AtomicU64::new(0);
static GIVEN: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU32 = AtomicU32::new(0);
const LOG_LINES: u32 = 2;

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline(always)]
pub(crate) fn wanted() -> bool {
    (crate::dlssfg::generated_each() > 0 || crate::sharpen::strength() > 0.0) && !crate::dlss::answers()
}

#[inline(always)]
pub(crate) fn follows(p: &crate::pipeline::host::HostPipeline) -> bool {
    wanted() && p.stages.iter().any(|s| s.shader.taa2)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Seen {
    slot: u8,
    entry: u32,
    resource: usize,
    uav: bool,
    format: u32,
    size: [u32; 2],
}

const R16G16B16A16_FLOAT: u32 = 10;
const R10G10B10A2_UNORM: u32 = 24;
const R11G11B10_FLOAT: u32 = 26;
const R8G8B8A8_UNORM: u32 = 28;
const R16G16_FLOAT: u32 = 34;
const DEPTH: [u32; 7] = [19, 20, 39, 40, 41, 44, 45];

fn colour(format: u32) -> Option<bool> {
    match format {
        R16G16B16A16_FLOAT | R11G11B10_FLOAT => Some(true),
        R10G10B10A2_UNORM | R8G8B8A8_UNORM => Some(false),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Picked {
    output: Option<usize>,
    vectors: Option<usize>,
    depth: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Places {
    output: Option<(u8, u32)>,
    vectors: Option<(u8, u32)>,
    depth: Option<(u8, u32)>,
}

fn parse_places(text: Option<&str>) -> Places {
    let mut p = Places::default();
    for part in text.unwrap_or("").split(',') {
        let Some((name, at)) = part.split_once('=') else { continue };
        let Some((slot, entry)) = at.trim().split_once('/') else { continue };
        let (Ok(slot), Ok(entry)) = (slot.trim().parse::<u8>(), entry.trim().parse::<u32>()) else { continue };
        match name.trim() {
            "output" => p.output = Some((slot, entry)),
            "vectors" => p.vectors = Some((slot, entry)),
            "depth" => p.depth = Some((slot, entry)),
            _ => {}
        }
    }
    p
}

fn places() -> Places {
    static P: OnceLock<Places> = OnceLock::new();
    *P.get_or_init(|| parse_places(std::env::var("LARP_GAME_TAA_VIEWS").ok().as_deref()))
}

fn pick(seen: &[Seen], places: Places) -> Picked {
    let at = |place: Option<(u8, u32)>, uav: bool| {
        place.and_then(|(slot, entry)| seen.iter().position(|v| v.slot == slot && v.entry == entry && v.uav == uav))
    };
    let area = |v: &Seen| u64::from(v.size[0]) * u64::from(v.size[1]);
    let output = at(places.output, true).or_else(|| {
        let most = seen.iter().filter(|v| v.uav && colour(v.format).is_some()).map(area).max()?;
        seen.iter().position(|v| v.uav && colour(v.format).is_some() && area(v) == most)
    });
    let vectors = at(places.vectors, false).or_else(|| seen.iter().position(|v| !v.uav && v.format == R16G16_FLOAT));
    let depth = at(places.depth, false).or_else(|| {
        let size = vectors.map(|i| seen[i].size);
        seen.iter().position(|v| !v.uav && DEPTH.contains(&v.format) && size.is_none_or(|s| s == v.size))
    });
    Picked { output, vectors, depth }
}

fn seen_of(views: &[TableView]) -> Vec<Seen> {
    views
        .iter()
        .filter_map(|v| {
            let (resource, uav) = crate::descriptor::texture_of(&v.view)?;
            let texture = crate::resource::host_resource(resource as This)?;
            // SAFETY: live texture resource.
            let desc: D3D12_RESOURCE_DESC = unsafe { texture.GetDesc() };
            if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                || desc.DepthOrArraySize != 1
                || desc.SampleDesc.Count != 1
            {
                return None;
            }
            let viewed = match &v.view {
                crate::descriptor::View::Shader(_, Some(d)) | crate::descriptor::View::Unordered(_, _, Some(d)) => d[0],
                _ => 0,
            };
            let format = if viewed != 0 { viewed } else { desc.Format.0 as u32 };
            Some(Seen {
                slot: v.slot,
                entry: v.entry,
                resource,
                uav,
                format,
                size: [desc.Width as u32, desc.Height],
            })
        })
        .collect()
}

fn reads_its_output(read: &[usize], earlier: &[(usize, u64)], now: u64) -> bool {
    earlier.iter().any(|&(r, frame)| frame < now && read.contains(&r))
}

pub(crate) fn after_resolve(list: &crate::host::HostList, state: &mut crate::draw::State, views: &[TableView]) {
    let _zone = larp_tracy::zone!("game TAA: frame generation inputs and sharpening");
    let seen = seen_of(views);
    let picked = pick(&seen, places());
    let now = crate::frame::current();
    if LOGGED.fetch_add(1, Relaxed) < LOG_LINES {
        let named: Vec<String> = seen
            .iter()
            .map(|v| {
                format!(
                    "{}/{} {} fmt {} {}x{}",
                    v.slot,
                    v.entry,
                    if v.uav { "uav" } else { "srv" },
                    v.format,
                    v.size[0],
                    v.size[1]
                )
            })
            .collect();
        let at = |i: Option<usize>| i.map_or("none".to_owned(), |i| format!("{}/{}", seen[i].slot, seen[i].entry));
        tracing::info!(
            output = at(picked.output),
            motion_vectors = at(picked.vectors),
            depth = at(picked.depth),
            "game TAA: temporal pass views (LARP_GAME_TAA_VIEWS overrides): {}",
            named.join("; ")
        );
    }
    if let Some(o) = picked.output {
        let read: Vec<usize> = seen.iter().filter(|v| !v.uav).map(|v| v.resource).collect();
        let mut outputs = held(&OUTPUTS);
        if !HISTORY.load(Relaxed) && reads_its_output(&read, outputs.make_contiguous(), now) {
            HISTORY.store(true, Relaxed);
            tracing::info!(
                "game TAA: output is also read as history; skipping pre-tonemap sharpen (present-time sharpen still applies)"
            );
        }
        if outputs.back().is_none_or(|&(r, _)| r != seen[o].resource) {
            outputs.push_back((seen[o].resource, now));
        }
        while outputs.len() > OUTPUTS_KEPT {
            outputs.pop_front();
        }
    }
    frame_generation(list, &seen, picked);
    sharpen(list, state, &seen, picked);
}

fn frame_generation(list: &crate::host::HostList, seen: &[Seen], picked: Picked) {
    if crate::dlssfg::generated_each() == 0 {
        return;
    }
    let title_list = TITLE_LIST.with(Cell::get);
    let (Some(d), Some(v), Some(camera)) = (picked.depth, picked.vectors, crate::dlssfg::camera_now()) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                depth = picked.depth.is_some(),
                motion_vectors = picked.vectors.is_some(),
                "game TAA: no frame generation inputs from temporal pass; LARP_GAME_TAA_VIEWS overrides (said once)"
            );
        }
        return;
    };
    if title_list == 0 {
        return;
    }
    let (depth, vectors) = (&seen[d], &seen[v]);
    let output = picked.output.map_or(vectors.size, |o| seen[o].size);
    let (near, far) = (camera.near.min(camera.far), camera.near.max(camera.far));
    let inputs = crate::dlssfg::Dispatched {
        depth: depth.resource as This,
        vectors: vectors.resource as This,
        render: [depth.size[0].min(vectors.size[0]), depth.size[1].min(vectors.size[1])],
        upscale: output,
        vectors_scale: [1.0, 1.0],
        jitter: [0.0, 0.0],
        reset: RESET.swap(false, Relaxed),
        planes: [far, near],
        fov: camera.fov_degrees.to_radians(),
        depth_inverted: true,
        vectors_jittered: false,
        vectors_at_output: false,
    };
    crate::dlssfg::dispatched(list, title_list as This, &inputs);
    GIVEN.fetch_add(1, Relaxed);
}

fn sharpen(list: &crate::host::HostList, state: &mut crate::draw::State, seen: &[Seen], picked: Picked) {
    if crate::sharpen::strength() <= 0.0 || HISTORY.load(Relaxed) {
        return;
    }
    let Some(o) = picked.output else { return };
    let out = &seen[o];
    let Some(hdr) = colour(out.format) else { return };
    let format = DXGI_FORMAT(out.format as i32);
    if !crate::sharpen::sharpens(format) {
        return;
    }
    let Some(texture) = crate::dlss::output_resource(list, out.resource as This) else { return };
    crate::sharpen::record_as(list, state, texture.as_raw(), hdr, Some(format));
    SHARPENED.fetch_add(1, Relaxed);
}

#[allow(dead_code)]
pub(crate) fn sharpen_status(name: &str) -> String {
    if HISTORY.load(Relaxed) {
        "Not on game TAA output (history buffer); using present-time sharpening.".to_owned()
    } else if SHARPENED.load(Relaxed) > 0 {
        format!("{name} on the game's TAA picture.")
    } else {
        format!("{name} on the game's TAA picture, from its next frame.")
    }
}

#[allow(dead_code)]
pub(crate) fn inputs_given() -> bool {
    GIVEN.load(Relaxed) > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(slot: u8, entry: u32, uav: bool, format: u32, size: [u32; 2]) -> Seen {
        Seen { slot, entry, resource: (usize::from(slot) << 16) | entry as usize, uav, format, size }
    }

    #[test]
    fn the_pass_is_known_by_name() {
        assert!(is_resolve(b"..g:CS_TAA2_Resolve_df11dcd0_Wrapped.."));
        assert!(!is_resolve(b"..CS_TAA2_Sharpen_5d95d7d0_Wrapped.."));
        assert!(!is_resolve(b"CS_TemporalResolve2_Opaque"));
    }

    #[test]
    fn views_are_told_apart_by_format_and_size() {
        let (render, output) = ([1712, 960], [2560, 1440]);
        let seen = [
            v(0, 0, false, R11G11B10_FLOAT, render),
            v(0, 1, false, R11G11B10_FLOAT, output),
            v(0, 2, false, 41, [1, 1]),
            v(0, 3, false, 39, render),
            v(0, 4, false, R16G16_FLOAT, render),
            v(1, 0, true, 49, [80, 45]),
            v(1, 1, true, R11G11B10_FLOAT, output),
        ];
        assert_eq!(pick(&seen, Places::default()), Picked { output: Some(6), vectors: Some(4), depth: Some(3) });
        let named = parse_places(Some("output=0/1, depth=0/2,vectors=9/9"));
        assert_eq!(named, Places { output: Some((0, 1)), vectors: Some((9, 9)), depth: Some((0, 2)) });
        assert_eq!(pick(&seen, named), Picked { output: Some(6), vectors: Some(4), depth: Some(2) });
        assert_eq!(parse_places(None), Places::default());
    }

    #[test]
    fn an_output_read_in_a_later_frame_is_history() {
        let earlier = [(7usize, 10u64), (8, 11)];
        assert!(reads_its_output(&[1, 7], &earlier, 12));
        assert!(!reads_its_output(&[1, 2], &earlier, 12));
        assert!(!reads_its_output(&[8], &[(8, 12)], 12));
    }

    #[test]
    fn colour_formats_say_whether_they_are_linear_hdr() {
        assert_eq!(colour(R16G16B16A16_FLOAT), Some(true));
        assert_eq!(colour(R11G11B10_FLOAT), Some(true));
        assert_eq!(colour(R10G10B10A2_UNORM), Some(false));
        assert_eq!(colour(42), None);
    }
}
