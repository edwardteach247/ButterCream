// Z-ROX attribution (GPL-3.0-or-later, section 7(b)):
// Built on the Z-ROX SDK by KLVS and Z-ROX. See `NOTICE-ZROX.md`.

use crate::character::{self, PedSpec};
use alloc::string::String;
use alloc::vec::Vec;
use viper::Vec3;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CoordKind {
    Absolute,
    Current,
    Relative,
}

#[derive(Clone, Copy, PartialEq)]
pub enum CamMode {
    /// Smooth, frame-locked gentle yaw sweep around `heading_deg` (`heading_deg + deg * sin(frac * TAU)`).
    Pan(f32),
    Pan360,
    Static,
    Scout,
    /// Smoothly moves camera + streaming focus from `pos` to `pos + delta`
    /// during `pan_s`, continuously triggering heavy city streaming loads.
    Glide(Vec3),
    /// Ground-hugging street-level glide: smoothly moves camera + streaming
    /// focus from `pos` to `pos + delta` while periodically raycasting the
    /// street below (ignoring elevated tracks/rooftops) and looking near the
    /// horizon down the boulevard.
    StreetGlide(Vec3),
    /// Orbits 360 degrees around the scene/chaos center at radius `r` meters
    /// while keeping the camera aimed at the action.
    Orbit(f32),
    /// Zero-sway, ground-following high-speed glide with velocity-aware
    /// streaming focus, moving player anchor, and continuous traffic purge
    /// when `traffic=0` & `parked=0`. Future driving mode target vehicle:
    /// `Truffade Thrax` (confirmed in VIper's in-game spawn list).
    HighwayGlide(Vec3),
    /// Same as [`CamMode::HighwayGlide`], held at constant altitude
    /// (`target_pos.z + cam_dz`) so overpasses/bridges never disturb Z.
    HighwayGlideFlat(Vec3),
}

/// Optional Z-ROX city chaos & explosion stress-test parameters (column 17):
/// `chaos:<car_count>,<waves>,<interval_ms>,<radius_m>`
#[derive(Clone, Copy, PartialEq)]
pub struct ChaosSpec {
    pub car_count: u32,
    pub waves: u32,
    pub interval_ms: u32,
    pub radius_m: f32,
}

#[derive(Clone, Copy, PartialEq)]
pub struct LookSpec {
    pub rel_angle_deg: f32,
    pub dist_m: f32,
    pub look_z: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SkyfallBurstAt {
    Drop,
    Impact,
}

#[derive(Clone)]
pub struct SkyfallSpec {
    pub height_m: f32,
    pub vz_mps: f32,
    pub model_query: String,
    pub exp_count: u32,
    pub burst_at: SkyfallBurstAt,
}

#[derive(Clone)]
pub struct SceneSpec {
    pub id: String,
    pub coord_kind: CoordKind,
    pub pos: Vec3,
    pub heading_deg: f32,
    pub hour: u32,
    pub minute: u32,
    pub weather_hash: u32,
    pub rain: f32,
    pub clear_area: bool,
    pub traffic: f32,
    pub parked: f32,
    pub burst_s: u32,
    pub settle_s: u32,
    pub steady_s: u32,
    pub pan_s: u32,
    pub cam_fov: f32,
    pub cam_dz: f32,
    pub cam_pitch_deg: f32,
    pub cam_mode: CamMode,
    pub chaos: Option<ChaosSpec>,
    pub chaos_tick_interval: Option<u32>,
    pub skyfall: Option<SkyfallSpec>,
    pub ped: Option<PedSpec>,
    pub look: Option<LookSpec>,
    pub exact_z: bool,
    pub hide_player: bool,
}

fn parse_u32_hex_or_dec(s: &str) -> Option<u32> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

fn parse_f32(s: &str) -> Option<f32> {
    s.trim().parse::<f32>().ok()
}

fn parse_hm(s: &str) -> Option<(u32, u32)> {
    let mut parts = s.trim().split(':');
    let h = parts.next()?.trim().parse::<u32>().ok()?;
    let m = parts.next()?.trim().parse::<u32>().ok()?;
    if h < 24 && m < 60 { Some((h, m)) } else { None }
}

fn parse_cam_mode(s: &str) -> CamMode {
    let t = s.trim();
    if let Some(rest) = t
        .strip_prefix("hwyglideflat:")
        .or_else(|| t.strip_prefix("HWYGLIDEFLAT:"))
        .or_else(|| t.strip_prefix("highwayglideflat:"))
        .or_else(|| t.strip_prefix("HIGHWAYGLIDEFLAT:"))
    {
        let mut it = rest.split(',');
        if let (Some(x), Some(y), Some(z)) = (
            it.next().and_then(parse_f32),
            it.next().and_then(parse_f32),
            it.next().and_then(parse_f32),
        ) {
            return CamMode::HighwayGlideFlat(Vec3::new(x, y, z));
        }
    }
    if let Some(rest) = t
        .strip_prefix("hwyglide:")
        .or_else(|| t.strip_prefix("HWYGLIDE:"))
        .or_else(|| t.strip_prefix("highwayglide:"))
        .or_else(|| t.strip_prefix("HIGHWAYGLIDE:"))
    {
        let mut it = rest.split(',');
        if let (Some(x), Some(y), Some(z)) = (
            it.next().and_then(parse_f32),
            it.next().and_then(parse_f32),
            it.next().and_then(parse_f32),
        ) {
            return CamMode::HighwayGlide(Vec3::new(x, y, z));
        }
    }
    if let Some(rest) = t.strip_prefix("streetglide:").or_else(|| t.strip_prefix("STREETGLIDE:")) {
        let mut it = rest.split(',');
        if let (Some(x), Some(y), Some(z)) = (
            it.next().and_then(parse_f32),
            it.next().and_then(parse_f32),
            it.next().and_then(parse_f32),
        ) {
            return CamMode::StreetGlide(Vec3::new(x, y, z));
        }
    }
    if let Some(rest) = t.strip_prefix("glide:").or_else(|| t.strip_prefix("GLIDE:")) {
        let mut it = rest.split(',');
        if let (Some(x), Some(y), Some(z)) = (
            it.next().and_then(parse_f32),
            it.next().and_then(parse_f32),
            it.next().and_then(parse_f32),
        ) {
            return CamMode::Glide(Vec3::new(x, y, z));
        }
    }
    if let Some(rest) = t.strip_prefix("orbit:").or_else(|| t.strip_prefix("ORBIT:")) {
        if let Some(r) = parse_f32(rest) {
            return CamMode::Orbit(r.clamp(8.0, 80.0));
        }
    }
    if let Some(rest) = t.strip_prefix("pan:").or_else(|| t.strip_prefix("PAN:")) {
        if let Some(deg) = parse_f32(rest) {
            return CamMode::Pan(deg.clamp(0.5, 180.0));
        }
    }
    match t {
        "static" | "STATIC" => CamMode::Static,
        "scout" | "SCOUT" => CamMode::Scout,
        "orbit" | "ORBIT" => CamMode::Orbit(28.0),
        _ => CamMode::Pan360,
    }
}

fn parse_chaos(s: &str) -> Option<ChaosSpec> {
    let t = s.trim();
    let rest = t.strip_prefix("chaos:").or_else(|| t.strip_prefix("CHAOS:"))?;
    let mut it = rest.split(',');
    let cars = it.next().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(16).clamp(1, 32);
    let waves = it.next().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(12).clamp(0, 40);
    // Keep wave cadence >= 400 ms so the game's 8-pending / 350 ms explosion drop guard never discards blasts.
    let interval_ms = it.next().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(750).clamp(400, 5000);
    let radius_m = it.next().and_then(parse_f32).unwrap_or(22.0).clamp(10.0, 55.0);
    Some(ChaosSpec {
        car_count: cars,
        waves,
        interval_ms,
        radius_m,
    })
}

fn parse_chaos_tick(s: &str) -> Option<u32> {
    let t = s.trim();
    if t.len() < 11 || !t.as_bytes()[..11].eq_ignore_ascii_case(b"chaos_tick:") {
        return None;
    }
    t[11..].trim().parse::<u32>().ok().map(|n| n.clamp(15, 600))
}

/// Optional vehicle sky-fall crash stress column:
/// `skyfall:<height_m>,<vz_mps>[,<model_query>[,<exp_count>[,<drop|impact>]]]`
fn parse_skyfall(s: &str) -> Option<SkyfallSpec> {
    let t = s.trim();
    if t.len() < 8 || !t.as_bytes()[..8].eq_ignore_ascii_case(b"skyfall:") {
        return None;
    }
    let mut it = t[8..].split(',');
    let height_m = it.next().and_then(parse_f32).unwrap_or(220.0).clamp(15.0, 500.0);
    let vz_mps = it.next().and_then(parse_f32).unwrap_or(55.0).clamp(0.0, 150.0);
    let model_query = it
        .next()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(String::from)
        .unwrap_or_else(|| String::from("banshee"));
    let exp_count = it
        .next()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(3)
        .clamp(0, 4);
    let burst_at = match it.next().map(|v| v.trim()) {
        Some(v) if v.eq_ignore_ascii_case("drop") => SkyfallBurstAt::Drop,
        _ => SkyfallBurstAt::Impact,
    };
    Some(SkyfallSpec {
        height_m,
        vz_mps,
        model_query,
        exp_count,
        burst_at,
    })
}

fn parse_u64_hex_or_dec(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

fn parse_ped(s: &str) -> Option<PedSpec> {
    let t = s.trim();
    if t.len() < 4 || !t.as_bytes()[..4].eq_ignore_ascii_case(b"ped:") {
        return None;
    }
    let rest = t[4..].trim();
    let (model_str, outfit_str) = match rest.split_once(':') {
        Some((m, o)) => (m.trim(), Some(o.trim())),
        None => (rest, None),
    };
    let model_hash = if model_str.eq_ignore_ascii_case("lucia") {
        character::MODEL_LUCIA
    } else if model_str.eq_ignore_ascii_case("jason") {
        character::MODEL_JASON
    } else if model_str.eq_ignore_ascii_case("mandy") {
        character::MODEL_MANDY
    } else {
        parse_u64_hex_or_dec(model_str)?
    };
    let outfit_hash = match outfit_str {
        Some(o) if !o.is_empty() => Some(parse_u32_hex_or_dec(o)?),
        _ => None,
    };
    Some(PedSpec { model_hash, outfit_hash })
}

fn parse_look(s: &str) -> Option<LookSpec> {
    let t = s.trim();
    if t.len() < 5 || !t.as_bytes()[..5].eq_ignore_ascii_case(b"look:") {
        return None;
    }
    let mut it = t[5..].split(',');
    let rel_angle_deg = parse_f32(it.next()?)?;
    let dist_m = parse_f32(it.next()?).unwrap_or(2.2).clamp(0.8, 15.0);
    let look_z = it.next().and_then(parse_f32).unwrap_or(1.35).clamp(-1.0, 4.0);
    Some(LookSpec { rel_angle_deg, dist_m, look_z })
}

fn parse_pitch(s: &str) -> Option<f32> {
    let t = s.trim();
    if t.len() < 6 || !t.as_bytes()[..6].eq_ignore_ascii_case(b"pitch:") {
        return None;
    }
    parse_f32(&t[6..]).map(|deg| deg.clamp(-80.0, 80.0))
}

fn parse_coord(s: &str) -> Option<(CoordKind, Vec3)> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("CURRENT") {
        return Some((CoordKind::Current, Vec3::ZERO));
    }
    let (kind, rest) = if let Some(r) = t.strip_prefix("REL:").or_else(|| t.strip_prefix("rel:")) {
        (CoordKind::Relative, r)
    } else {
        (CoordKind::Absolute, t)
    };
    let mut it = rest.split(',');
    let x = parse_f32(it.next()?)?;
    let y = parse_f32(it.next()?)?;
    let z = parse_f32(it.next()?)?;
    Some((kind, Vec3::new(x, y, z)))
}

/// Parses ButterCream pipe-delimited `tour.txt` into a list of scenes:
/// `id | x,y,z | heading_deg | HH:MM | weather_hex | rain | clear | traffic | parked | burst_s | settle_s | steady_s | pan_s | cam_fov | cam_dz | cam_mode [| chaos:cars,waves,interval_ms,radius_m] [| chaos_tick:<ticks>] [| pitch:<deg>]`
pub fn parse_tour(text: &str) -> Vec<SceneSpec> {
    let mut scenes = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('|').map(str::trim).collect();
        if cols.len() < 16 {
            continue;
        }
        let Some((coord_kind, pos)) = parse_coord(cols[1]) else { continue };
        let Some(heading_deg) = parse_f32(cols[2]) else { continue };
        let Some((hour, minute)) = parse_hm(cols[3]) else { continue };
        let Some(weather_hash) = parse_u32_hex_or_dec(cols[4]) else { continue };
        let rain = parse_f32(cols[5]).unwrap_or(-1.0);
        let clear_area = cols[6] == "1" || cols[6].eq_ignore_ascii_case("true");
        let traffic = parse_f32(cols[7]).unwrap_or(0.5);
        let parked = parse_f32(cols[8]).unwrap_or(0.5);
        let burst_s = cols[9].parse::<u32>().unwrap_or(8);
        let settle_s = cols[10].parse::<u32>().unwrap_or(3);
        let steady_s = cols[11].parse::<u32>().unwrap_or(20);
        let pan_s = cols[12].parse::<u32>().unwrap_or(15);
        let cam_fov = parse_f32(cols[13]).unwrap_or(55.0).clamp(15.0, 110.0);
        let cam_dz = parse_f32(cols[14]).unwrap_or(2.5);
        let cam_mode = parse_cam_mode(cols[15]);
        let mut chaos = None;
        let mut chaos_tick_interval = None;
        let mut skyfall = None;
        let mut cam_pitch_deg = 0.0;
        let mut ped = None;
        let mut look = None;
        let mut exact_z = false;
        let mut hide_player = false;
        if let Some(extras) = cols.get(16..) {
            for col in extras {
                if chaos.is_none() {
                    if let Some(c) = parse_chaos(col) {
                        chaos = Some(c);
                        continue;
                    }
                }
                if chaos_tick_interval.is_none() {
                    if let Some(t) = parse_chaos_tick(col) {
                        chaos_tick_interval = Some(t);
                        continue;
                    }
                }
                if skyfall.is_none() {
                    if let Some(sf) = parse_skyfall(col) {
                        skyfall = Some(sf);
                        continue;
                    }
                }
                if ped.is_none() {
                    if let Some(p) = parse_ped(col) {
                        ped = Some(p);
                        continue;
                    }
                }
                if look.is_none() {
                    if let Some(l) = parse_look(col) {
                        look = Some(l);
                        continue;
                    }
                }
                if col.eq_ignore_ascii_case("exact_z") || col.eq_ignore_ascii_case("interior") {
                    exact_z = true;
                    continue;
                }
                if col.eq_ignore_ascii_case("hide_player") {
                    hide_player = true;
                    continue;
                }
                if let Some(p) = parse_pitch(col) {
                    cam_pitch_deg = p;
                }
            }
        }
        scenes.push(SceneSpec {
            id: String::from(cols[0]),
            coord_kind,
            pos,
            heading_deg,
            hour,
            minute,
            weather_hash,
            rain,
            clear_area,
            traffic,
            parked,
            burst_s,
            settle_s,
            steady_s,
            pan_s,
            cam_fov,
            cam_dz,
            cam_pitch_deg,
            cam_mode,
            chaos,
            chaos_tick_interval,
            skyfall,
            ped,
            look,
            exact_z,
            hide_player,
        });
    }
    scenes
}
