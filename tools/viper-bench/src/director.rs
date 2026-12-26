// Z-ROX attribution (GPL-3.0-or-later, section 7(b)):
// Built on the Z-ROX SDK by KLVS and Z-ROX. See `NOTICE-ZROX.md`.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use viper::commands::Args;
use viper::query::Hits;
use viper::{Camera, DamageType, Flow, Game, Model, Rotation, ScriptHandle, Seat, Vec3};

use crate::character::PedSwap;
use crate::ipc::{self, BenchPhase, BenchShare, CamGlideMode, CamGlideParams};
use crate::tour::{self, CamMode, ChaosSpec, CoordKind, SceneSpec, SkyfallBurstAt, SkyfallSpec};

/// SET_ENTITY_COORDS (Entity, Vector3, BOOL x4, float) for escaping interiors
/// when direct teleport snaps back (from Z-ROX `natives.rs`, KLVS and Z-ROX).
const ENTITY_COORDS_HASH: u64 = 0xF9F5_FD94_F97B_C258;

/// Verified high-impact v1.0.2.1 game explosion kinds (from Z-ROX `README.md`):
///   0  = grenade fireball + smoke + shockwave
///   6  = heavy blast
///   39 = nuke/large fireball
///   43 = mega blast
///   40 = large shockwave blast
///   18 = directed flame jet
const CHAOS_EXPLOSION_KINDS: [u32; 6] = [0, 6, 39, 43, 40, 18];

/// Curated city street car queries for variety when requesting vehicle models.
const CHAOS_CAR_QUERIES: [&str; 6] = ["banshee", "buffalo", "dominator", "police", "taxi", "sultan"];

fn set_entity_coords(g: &Game<'_>, e: &viper::Entity<'_>, to: Vec3) -> bool {
    let Ok(h) = e.handle() else { return false };
    let mut a = Args::new();
    a.handle(h)
        .vec3(to)
        .bool(false)
        .bool(false)
        .bool(false)
        .bool(false)
        .f32(-1.0);
    // SAFETY: (Entity, Vector3, BOOL x4, float) per verified v1.0.2.1 game handler table.
    unsafe { g.call_by_hash(ENTITY_COORDS_HASH, &a, 0) }.is_some()
}

fn deg_to_rad_wrapped(deg: f32) -> f32 {
    use core::f32::consts::{PI, TAU};
    let mut r = deg * (PI / 180.0);
    r = libm::fmodf(r, TAU);
    if r <= -PI {
        r += TAU;
    } else if r > PI {
        r -= TAU;
    }
    r
}

fn rad_to_deg_360(rad: f32) -> f32 {
    let mut d = libm::fmodf(rad * (180.0 / core::f32::consts::PI), 360.0);
    if d < 0.0 {
        d += 360.0;
    }
    d
}

fn horiz_forward(heading_deg: f32) -> Vec3 {
    let rad = deg_to_rad_wrapped(heading_deg);
    viper_rt::math::forward(rad)
}

fn snap_to_street(g: &Game<'_>, pt: Vec3, ref_z: f32) -> Vec3 {
    // Cast from +4.5m above street reference so we never snap vehicles/explosions
    // onto elevated Metromover tracks (z~13m) or apartment rooftops (z~18m).
    let hit = g
        .raycast(
            Vec3::new(pt.x, pt.y, ref_z + 4.5),
            Vec3::new(pt.x, pt.y, ref_z - 6.0),
            Hits::MAP,
            None,
        )
        .ok()
        .flatten();
    if let Some(h) = hit {
        if h.position.z <= ref_z + 3.5 {
            return Vec3::new(pt.x, pt.y, h.position.z);
        }
    }
    Vec3::new(pt.x, pt.y, ref_z)
}

fn push_away_from(pt: Vec3, avoid: Vec3, min_dist: f32) -> Vec3 {
    let dx = pt.x - avoid.x;
    let dy = pt.y - avoid.y;
    let d2 = dx * dx + dy * dy;
    if d2 >= min_dist * min_dist {
        return pt;
    }
    let d = libm::sqrtf(d2);
    if d < 0.01 {
        Vec3::new(avoid.x + min_dist, avoid.y, pt.z)
    } else {
        let scale = min_dist / d;
        Vec3::new(avoid.x + dx * scale, avoid.y + dy * scale, pt.z)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    WaitingForWorld,
    SetupEnv,
    Teleporting,
    EnsuringPed,
    StreamingBurst,
    Settle,
    SteadyHold,
    CameraPan,
    Done,
}

#[derive(Default)]
struct ChaosRuntime {
    active: bool,
    det_mode: bool,
    tick_interval: u32,
    setup_start_ms: u64,
    models_finalized: bool,
    steady_ticks: u32,
    last_wave_tick: Option<u32>,
    smoke_logged: bool,
    center: Vec3,
    requested_models: Vec<Model>,
    loaded_models: Vec<Model>,
    spawned_handles: Vec<(ScriptHandle, Vec3)>,
    cars_spawned: u32,
    last_spawn_ms: u64,
    waves_fired: u32,
    explosions_fired: u32,
    fires_started: u32,
    last_wave_ms: u64,
    glide_ambush_done: bool,
}

#[derive(Default)]
struct SkyfallRuntime {
    active: bool,
    requested_model: Option<Model>,
    veh_handle: Option<ScriptHandle>,
    seated: bool,
    seat_ready_ticks: u32,
    spawn_tries: u32,
    dropped: bool,
    drop_ms: u64,
    impacted: bool,
    impact_ms: u64,
    impact_pos: Vec3,
    prev_vz: f32,
    exps_fired: u32,
    last_exp_ms: u64,
    fire_started: bool,
}

#[derive(Default)]
struct HighwayRuntime {
    active: bool,
    start_us: u64,
    last_update_us: u64,
    total_gap_us: u64,
    gap_count: u64,
    max_gap_us: u32,
    last_focus_ms: u64,
    last_clear_ms: u64,
    vel_focus_active: bool,
    cam_updates: u32,
    focus_updates: u32,
    player_moves: u32,
    cars_cleared: u32,
    peds_cleared: u32,
    last_cam_pos: Vec3,
}

fn is_highway_glide(mode: CamMode) -> bool {
    matches!(mode, CamMode::HighwayGlide(_) | CamMode::HighwayGlideFlat(_))
}

fn highway_delta(mode: CamMode) -> Option<(Vec3, bool)> {
    match mode {
        CamMode::HighwayGlide(d) => Some((d, true)),
        CamMode::HighwayGlideFlat(d) => Some((d, false)),
        _ => None,
    }
}

pub struct Director {
    state: State,
    scenes: Vec<SceneSpec>,
    scene_idx: usize,
    spawn_origin: Option<Vec3>,
    target_pos: Vec3,
    phase_start_ms: u64,
    last_pin_ms: u64,
    last_glide_sync_ms: u64,
    last_ground_sample_ms: u64,
    glide_ground_z: f32,
    glide_target_z: f32,
    tp_tries: u32,
    tp_scripted: bool,
    cam: Option<Camera>,
    chaos: ChaosRuntime,
    skyfall: SkyfallRuntime,
    hwy: HighwayRuntime,
    ped_swap: PedSwap,
    hook_calls: u64,
    hook_total_us: u64,
    hook_max_us: u64,
    waiting_published: bool,
}

impl Director {
    pub fn new() -> Self {
        Self {
            state: State::WaitingForWorld,
            scenes: Vec::new(),
            scene_idx: 0,
            spawn_origin: None,
            target_pos: Vec3::ZERO,
            phase_start_ms: 0,
            last_pin_ms: 0,
            last_glide_sync_ms: 0,
            last_ground_sample_ms: 0,
            glide_ground_z: 0.0,
            glide_target_z: 0.0,
            tp_tries: 0,
            tp_scripted: false,
            cam: None,
            chaos: ChaosRuntime::default(),
            skyfall: SkyfallRuntime::default(),
            hwy: HighwayRuntime::default(),
            ped_swap: PedSwap::default(),
            hook_calls: 0,
            hook_total_us: 0,
            hook_max_us: 0,
            waiting_published: false,
        }
    }

    pub fn step(&mut self, g: &Game<'_>) -> viper::Result<Flow> {
        let t0 = viper_rt::sys::now_us();
        let Some(share) = ipc::share() else {
            return Ok(Flow::Stop);
        };
        share.heartbeat.fetch_add(1, Ordering::Relaxed);
        if share.host_cmd.load(Ordering::Acquire) == 2 {
            self.finish(g, share, BenchPhase::TourComplete);
            return Ok(Flow::Stop);
        }
        let measured = matches!(self.state, State::StreamingBurst | State::SteadyHold | State::CameraPan);
        let flow = self.step_inner(g, share);
        let dt = viper_rt::sys::now_us().saturating_sub(t0);
        if measured {
            self.hook_calls += 1;
            self.hook_total_us = self.hook_total_us.saturating_add(dt);
            if dt > self.hook_max_us {
                self.hook_max_us = dt;
            }
            let mean = (self.hook_total_us / self.hook_calls.max(1)) as u32;
            share.hook_mean_us.store(mean, Ordering::Relaxed);
            share.hook_max_us.store(self.hook_max_us as u32, Ordering::Relaxed);
        }
        Ok(flow)
    }

    fn snapshot_telemetry(&self, g: &Game<'_>, share: &BenchShare, pos: Vec3, weather_hash: u32) {
        let (h, m) = g.clock();
        share.clock_hm.store((h << 8) | (m & 0xFF), Ordering::Relaxed);
        share.weather_hash.store(weather_hash, Ordering::Relaxed);
        share.pos_x_bits.store(pos.x.to_bits(), Ordering::Relaxed);
        share.pos_y_bits.store(pos.y.to_bits(), Ordering::Relaxed);
        share.pos_z_bits.store(pos.z.to_bits(), Ordering::Relaxed);
        let heading_deg = g
            .player()
            .and_then(|p| p.heading())
            .map(rad_to_deg_360)
            .ok()
            .or_else(|| self.scenes.get(self.scene_idx).map(|s| s.heading_deg))
            .unwrap_or(0.0);
        let pitch_deg = match self.cam {
            Some(cam) if cam.exists() => {
                (g.rendered_camera().rotation.pitch * (180.0 / core::f32::consts::PI))
                    .clamp(-80.0, 80.0)
            }
            _ => self.scenes.get(self.scene_idx).map(|s| s.cam_pitch_deg).unwrap_or(0.0),
        };
        share.heading_bits.store(heading_deg.to_bits(), Ordering::Relaxed);
        share.pitch_bits.store(pitch_deg.to_bits(), Ordering::Relaxed);
        for ps in g.pool_stats() {
            match ps.kind {
                viper::EntityKind::Ped => {
                    share.ped_count.store(ps.count as u32, Ordering::Relaxed);
                    share.ped_cap.store(ps.capacity as u32, Ordering::Relaxed);
                }
                viper::EntityKind::Vehicle => {
                    share.veh_count.store(ps.count as u32, Ordering::Relaxed);
                    share.veh_cap.store(ps.capacity as u32, Ordering::Relaxed);
                }
                viper::EntityKind::Object => {
                    share.obj_count.store(ps.count as u32, Ordering::Relaxed);
                    share.obj_cap.store(ps.capacity as u32, Ordering::Relaxed);
                }
                _ => {}
            }
        }
    }

    fn pin_clock_if_due(&mut self, g: &Game<'_>, scene: &SceneSpec, now: u64) {
        if now.saturating_sub(self.last_pin_ms) >= 500 {
            let _ = g.set_clock(scene.hour, scene.minute);
            g.freeze_clock(true);
            self.last_pin_ms = now;
        }
    }

    fn destroy_camera(&mut self, g: &Game<'_>) {
        if let Some(share) = ipc::share() {
            let _ = ipc::clear_cam_glide(share);
        }
        if let Some(cam) = self.cam.take() {
            let _ = g.stop_rendering_cameras(0);
            let _ = cam.destroy();
        }
    }

    fn stop_and_log_cam_glide(&self, share: &BenchShare, scene_id: &str, mode_name: &str, dur_ms: u64) {
        let (updates, max_gap_us, hook_calls) = ipc::clear_cam_glide(share);
        if share.cam_glide.host_active.load(Ordering::Relaxed) != 0 {
            viper::log!(
                "viper_bench: cam_glide [{}]: mode={} updates={} dur_ms={} max_gap_us={} hook_calls={}",
                scene_id,
                mode_name,
                updates,
                dur_ms,
                max_gap_us,
                hook_calls
            );
        }
    }

    fn release_vel_focus(&mut self) {
        if self.hwy.vel_focus_active {
            viper_rt::engine::clear_streaming_focus();
            self.hwy.vel_focus_active = false;
        }
    }

    fn clear_highway_route_if_due(&mut self, g: &Game<'_>, scene: &SceneSpec, center: Vec3, radius: f32, now: u64) {
        if scene.traffic > 0.0 || scene.parked > 0.0 {
            return;
        }
        if self.hwy.last_clear_ms != 0 && now.saturating_sub(self.hwy.last_clear_ms) < 150 {
            return;
        }
        self.hwy.last_clear_ms = now;
        let Ok(me) = g.player() else { return };
        let ped_ptr = me.entity().address();
        let keep_ptr = me.vehicle().ok().flatten().map_or(0, |v| v.address());
        // SAFETY: `me` came from live `g.player()`, `keep_ptr` is 0 or the player's live vehicle.
        let (vehs, peds) = unsafe { viper_rt::engine::clear_area(center, radius, ped_ptr, keep_ptr) };
        self.hwy.cars_cleared = self.hwy.cars_cleared.saturating_add(vehs);
        self.hwy.peds_cleared = self.hwy.peds_cleared.saturating_add(peds);
    }

    fn start_host_cam_glide(&self, share: &BenchShare, scene: &SceneSpec, start_us: u64) {
        if scene.skyfall.is_some() {
            return;
        }
        let Some(cam) = self.cam else { return };
        let host_caps = share.cam_glide.host_active.load(Ordering::Acquire);
        let (mode, start, delta, orbit_radius) = match scene.cam_mode {
            CamMode::Glide(d) => (
                CamGlideMode::Glide,
                [self.target_pos.x, self.target_pos.y, self.target_pos.z],
                [d.x, d.y, d.z],
                0.0,
            ),
            CamMode::StreetGlide(d) => (
                CamGlideMode::StreetGlide,
                [self.target_pos.x, self.target_pos.y, self.target_pos.z],
                [d.x, d.y, d.z],
                0.0,
            ),
            CamMode::HighwayGlide(d) => {
                if (host_caps & ipc::HOST_CAP_HIGHWAY_GLIDE) == 0 {
                    return;
                }
                (
                    CamGlideMode::HighwayGlide,
                    [self.target_pos.x, self.target_pos.y, self.target_pos.z],
                    [d.x, d.y, d.z],
                    0.0,
                )
            }
            CamMode::HighwayGlideFlat(d) => {
                if (host_caps & ipc::HOST_CAP_HIGHWAY_GLIDE) == 0 {
                    return;
                }
                (
                    CamGlideMode::HighwayGlideFlat,
                    [self.target_pos.x, self.target_pos.y, self.target_pos.z],
                    [d.x, d.y, d.z],
                    0.0,
                )
            }
            CamMode::Orbit(r) => {
                let c = if self.chaos.active { self.chaos.center } else { self.target_pos };
                (CamGlideMode::Orbit, [c.x, c.y, c.z], [0.0; 3], r)
            }
            CamMode::Pan(deg) => {
                if (host_caps & ipc::HOST_CAP_PAN) == 0 {
                    return;
                }
                (
                    CamGlideMode::Pan,
                    [self.target_pos.x, self.target_pos.y, self.target_pos.z],
                    [deg, 0.0, 0.0],
                    0.0,
                )
            }
            CamMode::Pan360 => (
                CamGlideMode::Pan360,
                [self.target_pos.x, self.target_pos.y, self.target_pos.z],
                [0.0; 3],
                0.0,
            ),
            CamMode::Static | CamMode::Scout => return,
        };
        ipc::publish_cam_glide(
            share,
            &CamGlideParams {
                mode,
                cam_handle: cam.id(),
                start_us,
                dur_us: u64::from(scene.pan_s).max(1) * 1_000_000,
                start,
                delta,
                cam_dz: scene.cam_dz,
                heading_deg: scene.heading_deg,
                pitch_deg: scene.cam_pitch_deg,
                orbit_radius,
            },
        );
    }

    fn cleanup_chaos(&mut self, g: &Game<'_>, scene_id: Option<&str>) {
        if self.chaos.active {
            if let Some(id) = scene_id {
                viper::log!(
                    "viper_bench: chaos summary [{}]: cars_spawned={} waves={} explosions={} fires={}",
                    id,
                    self.chaos.cars_spawned,
                    self.chaos.waves_fired,
                    self.chaos.explosions_fired,
                    self.chaos.fires_started
                );
            }
            let _ = g.extinguish_all_fires();
            for (h, _) in self.chaos.spawned_handles.drain(..) {
                if let Ok(ent) = g.entity_from_handle(h) {
                    let _ = ent.delete();
                }
            }
            for m in self.chaos.requested_models.drain(..) {
                let _ = g.release_model(m);
            }
            self.chaos = ChaosRuntime::default();
        }
    }

    fn cleanup_skyfall(&mut self, g: &Game<'_>, scene_id: Option<&str>) {
        if !self.skyfall.active {
            return;
        }
        if let Some(id) = scene_id {
            viper::log!(
                "viper_bench: skyfall summary [{}]: seated={} dropped={} impacted={} exps={} fire={}",
                id,
                self.skyfall.seated,
                self.skyfall.dropped,
                self.skyfall.impacted,
                self.skyfall.exps_fired,
                self.skyfall.fire_started
            );
        }
        let _ = g.extinguish_all_fires();
        if let Ok(me) = g.player() {
            let _ = me.clear_tasks();
            let _ = me.entity().set_velocity(Vec3::ZERO);
        }
        if let Some(h) = self.skyfall.veh_handle.take() {
            if let Ok(ent) = g.entity_from_handle(h) {
                let _ = ent.delete();
            }
        }
        if let Some(m) = self.skyfall.requested_model.take() {
            let _ = g.release_model(m);
        }
        self.skyfall = SkyfallRuntime::default();
    }

    fn prepare_skyfall(&mut self, g: &Game<'_>, sf: &SkyfallSpec) {
        self.skyfall = SkyfallRuntime::default();
        self.skyfall.active = true;
        let mut chosen = g.find_vehicle_models(&sf.model_query).into_iter().next().map(|vm| vm.model);
        if chosen.is_none() {
            for q in CHAOS_CAR_QUERIES {
                if let Some(vm) = g.find_vehicle_models(q).into_iter().next() {
                    chosen = Some(vm.model);
                    break;
                }
            }
        }
        if chosen.is_none() {
            chosen = viper::vehicle::CHEAT_TABLE.first().copied();
        }
        if let Some(m) = chosen {
            let _ = g.request_model(m);
            self.skyfall.requested_model = Some(m);
        }
    }

    fn step_skyfall_spawn_and_seat(&mut self, g: &Game<'_>, scene: &SceneSpec, sf: &SkyfallSpec) {
        if !self.skyfall.active || self.skyfall.seated {
            return;
        }
        let Some(model) = self.skyfall.requested_model else {
            return;
        };
        if !g.is_model_loaded(model).unwrap_or(false) {
            return;
        }
        if self.skyfall.veh_handle.is_none() {
            self.skyfall.spawn_tries = self.skyfall.spawn_tries.saturating_add(1);
            let spawn_pos = self.target_pos + Vec3::new(0.0, 0.0, 1.0);
            let hdg = deg_to_rad_wrapped(scene.heading_deg);
            match g.spawn_vehicle(model, spawn_pos, hdg) {
                Ok(veh) => {
                    let _ = veh.set_engine_on(true, true, false);
                    if let Ok(h) = veh.handle() {
                        self.skyfall.veh_handle = Some(h);
                        viper::log!(
                            "viper_bench: skyfall_spawned scene={} query={} try={} pos=({:.1},{:.1},{:.1})",
                            scene.id,
                            sf.model_query,
                            self.skyfall.spawn_tries,
                            spawn_pos.x,
                            spawn_pos.y,
                            spawn_pos.z
                        );
                    }
                }
                Err(_) => {}
            }
            return;
        }
        self.skyfall.seat_ready_ticks = self.skyfall.seat_ready_ticks.saturating_add(1);
        let Some(h) = self.skyfall.veh_handle else { return };
        let Ok(ent) = g.entity_from_handle(h) else {
            self.skyfall.veh_handle = None;
            return;
        };
        let addr = ent.address();
        // SAFETY: `ent` is live from `entity_from_handle`.
        let ready = unsafe { viper_rt::engine::vehicle_seat_ready(addr) };
        if !ready && self.skyfall.seat_ready_ticks < 20 {
            return;
        }
        if let (Ok(me), Ok(near)) = (g.player(), g.nearby_vehicles(40.0)) {
            if let Some(veh) = near.into_iter().find(|v| v.address() == addr) {
                let _ = veh.set_engine_on(true, true, false);
                if me.put_in_vehicle(&veh, Seat::Driver).is_ok() {
                    self.skyfall.seated = true;
                    viper::log!(
                        "viper_bench: skyfall_seated scene={} ticks={} ready={}",
                        scene.id,
                        self.skyfall.seat_ready_ticks,
                        ready
                    );
                }
            }
        }
        if !self.skyfall.seated && self.skyfall.seat_ready_ticks >= 30 {
            viper::log!("viper_bench: skyfall_seat_timeout scene={}", scene.id);
            self.skyfall.seated = true;
        }
    }

    fn launch_skyfall(&mut self, g: &Game<'_>, scene: &SceneSpec, sf: &SkyfallSpec, now: u64) {
        if !self.skyfall.active || self.skyfall.dropped {
            return;
        }
        let fwd = horiz_forward(scene.heading_deg);
        let drop_pos = Vec3::new(self.target_pos.x, self.target_pos.y, self.target_pos.z + sf.height_m);
        let init_vel = Vec3::new(fwd.x * 18.0, fwd.y * 18.0, -sf.vz_mps);
        if let Some(h) = self.skyfall.veh_handle {
            if let Ok(ent) = g.entity_from_handle(h) {
                let _ = ent.set_position(drop_pos);
                let _ = ent.set_velocity(init_vel);
            }
        } else if let Ok(me) = g.player() {
            let _ = me.entity().set_position(drop_pos);
            let _ = me.entity().set_velocity(init_vel);
        }
        self.skyfall.dropped = true;
        self.skyfall.drop_ms = now;
        self.skyfall.prev_vz = -sf.vz_mps;
        self.update_skyfall_cam(g, scene, now);
        viper::log!(
            "viper_bench: skyfall_drop scene={} query={} start_z={:.1} ground_z={:.1} vz={:.1} exps={}",
            scene.id,
            sf.model_query,
            drop_pos.z,
            self.target_pos.z,
            sf.vz_mps,
            sf.exp_count
        );
    }

    fn skyfall_focus_pos(&self, g: &Game<'_>) -> Vec3 {
        if let Some(h) = self.skyfall.veh_handle {
            if let Ok(ent) = g.entity_from_handle(h) {
                if let Ok(p) = ent.position() {
                    return p;
                }
            }
        }
        g.player().and_then(|p| p.position()).unwrap_or(self.target_pos)
    }

    fn update_skyfall_cam(&self, g: &Game<'_>, scene: &SceneSpec, now: u64) {
        let Some(cam) = self.cam else { return };
        if !cam.exists() {
            return;
        }
        let vpos = self.skyfall_focus_pos(g);
        let fwd = horiz_forward(scene.heading_deg);
        let r = match scene.cam_mode {
            CamMode::Orbit(rad) => rad.clamp(8.0, 22.0),
            _ => 12.5,
        };
        let cp = if self.skyfall.impacted && now.saturating_sub(self.skyfall.impact_ms) >= 1_200 {
            let dt_s = (now.saturating_sub(self.skyfall.impact_ms) as f32 * 0.001).max(0.0);
            let angle = deg_to_rad_wrapped(scene.heading_deg) + dt_s * 0.85;
            Vec3::new(
                vpos.x + libm::cosf(angle) * r,
                vpos.y + libm::sinf(angle) * r,
                vpos.z + scene.cam_dz.max(2.6),
            )
        } else {
            Vec3::new(
                vpos.x - fwd.x * r,
                vpos.y - fwd.y * r,
                vpos.z + scene.cam_dz.max(4.0),
            )
        };
        let aim = vpos + Vec3::new(0.0, 0.0, 0.6);
        let _ = cam.set_position(cp);
        let _ = cam.set_rotation(viper::camera::look_at(cp, aim));
    }

    fn step_skyfall_physics_and_cam(&mut self, g: &Game<'_>, scene: &SceneSpec, sf: &SkyfallSpec, now: u64) {
        if !self.skyfall.active || !self.skyfall.dropped {
            return;
        }
        let mut vpos = self.target_pos;
        let mut vz = 0.0f32;
        let mut hp = -1.0f32;
        if let Some(h) = self.skyfall.veh_handle {
            if let Ok(ent) = g.entity_from_handle(h) {
                if let Ok(p) = ent.position() {
                    vpos = p;
                }
                if let Ok(vel) = ent.velocity() {
                    vz = vel.z;
                }
                if let Ok((cur_hp, _)) = ent.health() {
                    hp = cur_hp;
                }
            }
        } else if let Ok(me) = g.player() {
            if let Ok(p) = me.position() {
                vpos = p;
            }
            if let Ok(vel) = me.entity().velocity() {
                vz = vel.z;
            }
        }
        let elapsed = now.saturating_sub(self.skyfall.drop_ms);
        if !self.skyfall.impacted
            && elapsed >= 350
            && (vpos.z <= self.target_pos.z + 4.5
                || (self.skyfall.prev_vz < -15.0 && vz > self.skyfall.prev_vz + 12.0))
        {
            self.skyfall.impacted = true;
            self.skyfall.impact_ms = now;
            self.skyfall.impact_pos = vpos;
            viper::log!(
                "viper_bench: skyfall_impact scene={} pos=({:.1},{:.1},{:.1}) vz_prev={:.1} vz_now={:.1} elapsed_ms={} hp={:.0}",
                scene.id,
                vpos.x,
                vpos.y,
                vpos.z,
                self.skyfall.prev_vz,
                vz,
                elapsed,
                hp
            );
            if !self.skyfall.fire_started && sf.exp_count > 0 {
                let fire_pos = Vec3::new(vpos.x, vpos.y, self.target_pos.z.max(vpos.z - 0.5) + 0.25);
                if g.start_fire(fire_pos).is_ok() {
                    self.skyfall.fire_started = true;
                }
            }
        }
        self.skyfall.prev_vz = vz;

        if self.skyfall.impacted && self.skyfall.exps_fired < sf.exp_count {
            let due = self.skyfall.exps_fired == 0 || now.saturating_sub(self.skyfall.last_exp_ms) >= 450;
            if due {
                let k = CHAOS_EXPLOSION_KINDS[(self.skyfall.exps_fired as usize) % CHAOS_EXPLOSION_KINDS.len()];
                let offset_a = (self.skyfall.exps_fired as f32) * 1.9;
                let dist = if self.skyfall.exps_fired == 0 { 0.8 } else { 3.5 };
                let bp = Vec3::new(
                    vpos.x + libm::cosf(offset_a) * dist,
                    vpos.y + libm::sinf(offset_a) * dist,
                    vpos.z + 0.4,
                );
                if g.add_explosion(bp, k, 1.8, true, false, 0.35).is_ok() {
                    self.skyfall.exps_fired += 1;
                    self.skyfall.last_exp_ms = now;
                    viper::log!(
                        "viper_bench: skyfall_explosion scene={} idx={} kind={} pos=({:.1},{:.1},{:.1})",
                        scene.id,
                        self.skyfall.exps_fired - 1,
                        k,
                        bp.x,
                        bp.y,
                        bp.z
                    );
                } else {
                    self.skyfall.last_exp_ms = now;
                }
            }
        }
        let _ = g.set_streaming_focus(Some(vpos), 2500);
        self.update_skyfall_cam(g, scene, now);
    }

    fn prepare_chaos_models(&mut self, g: &Game<'_>, scene: &SceneSpec, now: u64) {
        self.chaos = ChaosRuntime::default();
        self.chaos.active = true;
        self.chaos.det_mode = scene.chaos_tick_interval.is_some();
        self.chaos.tick_interval = scene.chaos_tick_interval.unwrap_or(0);
        self.chaos.setup_start_ms = now;

        // Request curated street car models so they stream during Teleporting + StreamingBurst.
        for q in CHAOS_CAR_QUERIES {
            if self.chaos.requested_models.len() >= 6 {
                break;
            }
            if let Some(vm) = g.find_vehicle_models(q).into_iter().next() {
                if !self.chaos.requested_models.contains(&vm.model) {
                    if g.request_model(vm.model).is_ok() {
                        self.chaos.requested_models.push(vm.model);
                    }
                }
            }
        }
        // Supplement with verified built-in game cheat vehicles so we always have valid models.
        for &m in viper::vehicle::CHEAT_TABLE.iter().take(4) {
            if self.chaos.requested_models.len() >= 8 {
                break;
            }
            if !self.chaos.requested_models.contains(&m) {
                if g.request_model(m).is_ok() {
                    self.chaos.requested_models.push(m);
                }
            }
        }
    }

    fn compute_chaos_center(&self, g: &Game<'_>, scene: &SceneSpec) -> Vec3 {
        let dir = match scene.cam_mode {
            CamMode::Glide(delta) | CamMode::StreetGlide(delta) if delta.length() > 1.0 => {
                let len = delta.length();
                Vec3::new(delta.x / len, delta.y / len, 0.0)
            }
            _ => horiz_forward(scene.heading_deg),
        };
        let ahead_m = match scene.cam_mode {
            CamMode::Glide(_) | CamMode::StreetGlide(_) => 26.0,
            CamMode::Orbit(_) => 20.0,
            _ => 22.0,
        };
        let raw = Vec3::new(
            self.target_pos.x + dir.x * ahead_m,
            self.target_pos.y + dir.y * ahead_m,
            self.target_pos.z,
        );
        snap_to_street(g, raw, self.target_pos.z)
    }

    fn refresh_loaded_car_models(&mut self, g: &Game<'_>, scene_id: &str, now: u64) {
        if self.chaos.det_mode {
            if self.chaos.models_finalized {
                return;
            }
            let ready_count = self
                .chaos
                .requested_models
                .iter()
                .filter(|&&m| g.is_model_loaded(m).unwrap_or(false))
                .count();
            let all_ready = !self.chaos.requested_models.is_empty()
                && ready_count == self.chaos.requested_models.len();
            let timed_out = now.saturating_sub(self.chaos.setup_start_ms) >= 5_000;
            if !all_ready && !timed_out {
                return;
            }
            self.chaos.loaded_models.clear();
            for &m in &self.chaos.requested_models {
                if g.is_model_loaded(m).unwrap_or(false) {
                    self.chaos.loaded_models.push(m);
                }
            }
            if !self.chaos.loaded_models.is_empty() || timed_out {
                self.chaos.models_finalized = true;
                viper::log!(
                    "viper_bench: chaos_models scene={} det=true loaded={}/{} wait_ms={}",
                    scene_id,
                    self.chaos.loaded_models.len(),
                    self.chaos.requested_models.len(),
                    now.saturating_sub(self.chaos.setup_start_ms)
                );
            }
            return;
        }
        // Re-scan only while we have fewer than 4 ready models, avoiding per-tick pool scans.
        if self.chaos.loaded_models.len() >= 4 {
            return;
        }
        // 1. Prefer already-loaded ambient street vehicles in the city (instant 0ms, guaranteed road cars!).
        if let Ok(near) = g.nearby_vehicles(260.0) {
            for v in near {
                if self.chaos.loaded_models.len() >= 6 {
                    break;
                }
                if v.wheel_count().unwrap_or(4) < 2 {
                    continue;
                }
                if let Ok(m) = v.model() {
                    if !self.chaos.loaded_models.contains(&m) && g.is_model_loaded(m).unwrap_or(false) {
                        self.chaos.loaded_models.push(m);
                    }
                }
            }
        }
        // 2. Add any requested curated / cheat-table models that have finished streaming in.
        for &m in &self.chaos.requested_models {
            if self.chaos.loaded_models.len() >= 10 {
                break;
            }
            if !self.chaos.loaded_models.contains(&m) && g.is_model_loaded(m).unwrap_or(false) {
                self.chaos.loaded_models.push(m);
            }
        }
    }

    fn spawn_chaos_cars_step(&mut self, g: &Game<'_>, scene_id: &str, chaos_spec: ChaosSpec, anchor: Vec3, now: u64, max_this_tick: u32) {
        if self.chaos.cars_spawned >= chaos_spec.car_count {
            return;
        }
        if !self.chaos.det_mode && now.saturating_sub(self.chaos.last_spawn_ms) < 90 {
            return;
        }
        self.refresh_loaded_car_models(g, scene_id, now);
        if self.chaos.loaded_models.is_empty() {
            return;
        }
        self.chaos.last_spawn_ms = now;
        let player_pos = g.player().and_then(|p| p.position()).unwrap_or(self.target_pos);
        let mut spawned_now = 0u32;

        while self.chaos.cars_spawned < chaos_spec.car_count && spawned_now < max_this_tick {
            let slot = self.chaos.cars_spawned;
            let model = self.chaos.loaded_models[(slot as usize) % self.chaos.loaded_models.len()];

            // Place cars in two tight concentric rings around `anchor` for dense chain-reaction pileups.
            let (ring_r, angle) = if slot < 8 {
                let a = (slot as f32) * (core::f32::consts::TAU / 8.0) + 0.25;
                ((chaos_spec.radius_m * 0.42).max(6.5), a)
            } else {
                let outer_idx = slot - 8;
                let outer_n = (chaos_spec.car_count.saturating_sub(8)).max(1) as f32;
                let a = (outer_idx as f32) * (core::f32::consts::TAU / outer_n) + 0.55;
                ((chaos_spec.radius_m * 0.78).max(12.0), a)
            };

            let raw_xy = Vec3::new(
                anchor.x + libm::cosf(angle) * ring_r,
                anchor.y + libm::sinf(angle) * ring_r,
                anchor.z,
            );
            let safe_xy = push_away_from(raw_xy, player_pos, 8.0);
            let ground = snap_to_street(g, safe_xy, anchor.z);
            let spawn_pos = Vec3::new(ground.x, ground.y, ground.z + 0.65);
            let car_heading = deg_to_rad_wrapped((slot as f32) * 47.0);

            self.chaos.cars_spawned += 1;
            spawned_now += 1;
            if let Ok(veh) = g.spawn_vehicle(model, spawn_pos, car_heading) {
                let _ = veh.set_engine_on(true, true, false);
                if let Ok(h) = veh.handle() {
                    self.chaos.spawned_handles.push((h, spawn_pos));
                }
            }
        }
    }

    fn trigger_chaos_wave_if_due(&mut self, g: &Game<'_>, scene_id: &str, chaos_spec: ChaosSpec, active_center: Vec3, now: u64) {
        if !self.chaos.active {
            return;
        }
        if self.chaos.det_mode {
            self.chaos.steady_ticks = self.chaos.steady_ticks.saturating_add(1);
            if self.chaos.waves_fired >= chaos_spec.waves {
                if !self.chaos.smoke_logged {
                    if let Some(last_t) = self.chaos.last_wave_tick {
                        if self.chaos.steady_ticks.saturating_sub(last_t) >= (self.chaos.tick_interval / 2).max(15) {
                            self.chaos.smoke_logged = true;
                            viper::log!(
                                "viper_bench: chaos_smoke scene={} wave={} tick={} det=true explosions={} fires={} cars={}",
                                scene_id,
                                self.chaos.waves_fired.saturating_sub(1),
                                self.chaos.steady_ticks,
                                self.chaos.explosions_fired,
                                self.chaos.fires_started,
                                self.chaos.spawned_handles.len()
                            );
                        }
                    }
                }
                return;
            }
            let due = if self.chaos.waves_fired == 0 {
                self.chaos.steady_ticks == 1
            } else {
                self.chaos
                    .last_wave_tick
                    .is_some_and(|last_t| self.chaos.steady_ticks.saturating_sub(last_t) >= self.chaos.tick_interval)
            };
            if !due {
                return;
            }
            self.chaos.last_wave_tick = Some(self.chaos.steady_ticks);
        } else {
            if self.chaos.waves_fired >= chaos_spec.waves {
                return;
            }
            let interval = u64::from(chaos_spec.interval_ms.max(400));
            if self.chaos.waves_fired > 0 && now.saturating_sub(self.chaos.last_wave_ms) < interval {
                return;
            }
        }
        self.chaos.last_wave_ms = now;
        let w = self.chaos.waves_fired;
        self.chaos.waves_fired += 1;

        let player_pos = g.player().and_then(|p| p.position()).unwrap_or(self.target_pos);
        let kind_a = CHAOS_EXPLOSION_KINDS[(w as usize) % CHAOS_EXPLOSION_KINDS.len()];
        let kind_b = CHAOS_EXPLOSION_KINDS[((w as usize) + 2) % CHAOS_EXPLOSION_KINDS.len()];

        // Blast 1: directly strike one of our spawned cars (if alive) to trigger vehicle deformation,
        // flying parts, and secondary fuel-tank chain explosions!
        let mut p1 = None;
        if !self.chaos.spawned_handles.is_empty() {
            let n = self.chaos.spawned_handles.len();
            let idx = ((w as usize) * 3) % n;
            let (h, fallback_pos) = self.chaos.spawned_handles[idx];
            let live_pos = g
                .entity_from_handle(h)
                .ok()
                .and_then(|e| e.position().ok())
                .unwrap_or(fallback_pos);
            // If camera glided far away from the initial pileup, target active_center instead.
            if (live_pos - active_center).length() <= chaos_spec.radius_m * 2.2 {
                p1 = Some(live_pos);
            }
        }
        let blast1_raw = p1.unwrap_or_else(|| {
            let a = (w as f32) * 1.17;
            let r = (chaos_spec.radius_m * 0.45).max(6.0);
            snap_to_street(
                g,
                Vec3::new(active_center.x + libm::cosf(a) * r, active_center.y + libm::sinf(a) * r, active_center.z),
                active_center.z,
            ) + Vec3::new(0.0, 0.0, 0.6)
        });
        let blast1 = push_away_from(blast1_raw, player_pos, 9.0);
        if g.add_explosion(blast1, kind_a, 1.8, true, false, 0.35).is_ok() {
            self.chaos.explosions_fired += 1;
        }

        // Blast 2: opposite side of the intersection (>= 11m away so the game's 4-overlap cap never drops it!).
        let opp_angle = (w as f32) * 1.17 + core::f32::consts::PI;
        let opp_r = (chaos_spec.radius_m * 0.65).max(11.5);
        let blast2_xy = Vec3::new(
            active_center.x + libm::cosf(opp_angle) * opp_r,
            active_center.y + libm::sinf(opp_angle) * opp_r,
            active_center.z,
        );
        let blast2_safe = push_away_from(push_away_from(blast2_xy, blast1, 11.0), player_pos, 9.0);
        let blast2 = snap_to_street(g, blast2_safe, active_center.z) + Vec3::new(0.0, 0.0, 0.6);
        if g.add_explosion(blast2, kind_b, 1.5, true, false, 0.25).is_ok() {
            self.chaos.explosions_fired += 1;
        }

        // Ignite persistent street fires every 2nd wave (sustained dynamic RT/GI fire lighting & smoke).
        if w % 2 == 0 && self.chaos.fires_started < 8 {
            let fire_pos = snap_to_street(g, blast1, active_center.z) + Vec3::new(0.0, 0.0, 0.25);
            if g.start_fire(fire_pos).is_ok() {
                self.chaos.fires_started += 1;
            }
        }

        viper::log!(
            "viper_bench: chaos_wave scene={} wave={} tick={} det={} kinds={},{} explosions={} fires={} cars={}",
            scene_id,
            w,
            self.chaos.steady_ticks,
            self.chaos.det_mode,
            kind_a,
            kind_b,
            self.chaos.explosions_fired,
            self.chaos.fires_started,
            self.chaos.spawned_handles.len()
        );
    }

    fn look_camera_pose(&self, g: &Game<'_>, scene: &SceneSpec) -> Option<(Vec3, Rotation)> {
        let look = scene.look?;
        let center = g.player().and_then(|p| p.position()).unwrap_or(self.target_pos);
        let fwd = horiz_forward(scene.heading_deg + look.rel_angle_deg);
        let cp = Vec3::new(
            center.x + fwd.x * look.dist_m,
            center.y + fwd.y * look.dist_m,
            center.z + scene.cam_dz,
        );
        let aim = Vec3::new(center.x, center.y, center.z + look.look_z);
        Some((cp, viper::camera::look_at(cp, aim)))
    }

    fn ensure_camera_rendering(&mut self, g: &Game<'_>, scene: &SceneSpec) {
        match self.cam {
            Some(cam) if cam.exists() => {
                if let Some((cp, rot)) = self.look_camera_pose(g, scene) {
                    let _ = cam.set_position(cp);
                    let _ = cam.set_rotation(rot);
                    if let Ok(me) = g.player() {
                        let _ = me.set_heading(deg_to_rad_wrapped(scene.heading_deg));
                    }
                }
                if !cam.is_rendering() {
                    let _ = g.render_cameras(&cam, 0);
                }
            }
            _ => {
                self.start_camera(g, scene);
            }
        }
    }

    fn start_camera(&mut self, g: &Game<'_>, scene: &SceneSpec) {
        self.destroy_camera(g);
        let (cam_pos, rot) = if let Some(pose) = self.look_camera_pose(g, scene) {
            pose
        } else {
            match scene.cam_mode {
            CamMode::Glide(delta) if delta.length() > 1.0 => {
                let cp = self.target_pos + Vec3::new(0.0, 0.0, scene.cam_dz);
                let len = delta.length();
                let look_drop = if scene.cam_dz >= 10.0 {
                    (scene.cam_dz * 0.55).max(5.5)
                } else {
                    (scene.cam_dz * 0.30).clamp(0.5, 3.0)
                };
                let ahead = cp + delta * (60.0 / len) + Vec3::new(0.0, 0.0, -look_drop);
                (cp, viper::camera::look_at(cp, ahead))
            }
            CamMode::StreetGlide(delta) if delta.length() > 1.0 => {
                let cp = self.target_pos + Vec3::new(0.0, 0.0, scene.cam_dz);
                let len = delta.length();
                let look_drop = (scene.cam_dz * 0.25).clamp(0.4, 2.2);
                let ahead = cp + delta * (75.0 / len) + Vec3::new(0.0, 0.0, -look_drop);
                (cp, viper::camera::look_at(cp, ahead))
            }
            CamMode::HighwayGlide(delta) | CamMode::HighwayGlideFlat(delta) if delta.length() > 1.0 => {
                let cp = self.target_pos + Vec3::new(0.0, 0.0, scene.cam_dz);
                let len = delta.length();
                let look_drop = (scene.cam_dz * 0.22).clamp(0.4, 2.2);
                let ahead = cp + delta * (90.0 / len) + Vec3::new(0.0, 0.0, -look_drop);
                let mut rot = viper::camera::look_at(cp, ahead);
                if scene.cam_pitch_deg.abs() >= 0.05 {
                    rot.pitch = deg_to_rad_wrapped(scene.cam_pitch_deg);
                }
                rot.roll = 0.0;
                (cp, rot)
            }
            CamMode::Orbit(radius) => {
                let center = if self.chaos.active { self.chaos.center } else { self.target_pos };
                let fwd = horiz_forward(scene.heading_deg);
                let cp = Vec3::new(
                    center.x - fwd.x * radius,
                    center.y - fwd.y * radius,
                    center.z + scene.cam_dz,
                );
                let aim = center + Vec3::new(0.0, 0.0, 1.5);
                (cp, viper::camera::look_at(cp, aim))
            }
                _ => {
                    let cp = self.target_pos + Vec3::new(0.0, 0.0, scene.cam_dz);
                    let r = if self.chaos.active {
                        viper::camera::look_at(cp, self.chaos.center + Vec3::new(0.0, 0.0, 1.5))
                    } else {
                        Rotation {
                            pitch: deg_to_rad_wrapped(scene.cam_pitch_deg),
                            roll: 0.0,
                            yaw: deg_to_rad_wrapped(scene.heading_deg),
                        }
                    };
                    (cp, r)
                }
            }
        };
        self.glide_ground_z = self.target_pos.z;
        self.glide_target_z = self.target_pos.z;
        match g.create_camera(cam_pos, rot, scene.cam_fov) {
            Ok(cam) => {
                let _ = g.render_cameras(&cam, 0);
                self.cam = Some(cam);
            }
            Err(e) => {
                viper::log!("viper_bench: create_camera failed for {}: {:?}", scene.id, e);
            }
        }
    }

    fn finish(&mut self, g: &Game<'_>, share: &BenchShare, phase: BenchPhase) {
        let cur_id = self.scenes.get(self.scene_idx).map(|s| s.id.clone());
        self.cleanup_skyfall(g, cur_id.as_deref());
        self.cleanup_chaos(g, cur_id.as_deref());
        self.release_vel_focus();
        self.ped_swap.restore(g);
        self.destroy_camera(g);
        let _ = g.set_streaming_focus(None, 0);
        g.freeze_clock(false);
        let _ = g.set_traffic_density(None);
        let _ = g.set_parked_vehicle_density(None);
        if let Ok(me) = g.player() {
            let _ = me.entity().reset_alpha();
            let _ = me.set_invincible(false);
            let _ = me.set_proof(DamageType::EXPLOSION, false);
            let _ = me.set_proof(DamageType::FIRE, false);
            let _ = me.never_wanted(false);
            let _ = me.set_ignored_by_police(false);
        }
        let mean = (self.hook_total_us / self.hook_calls.max(1)) as u32;
        share.hook_mean_us.store(mean, Ordering::Relaxed);
        share.hook_max_us.store(self.hook_max_us as u32, Ordering::Relaxed);
        let sc = self.scenes.len() as u32;
        ipc::publish_phase(share, sc, sc, "tour_complete", phase, 0);
        viper::log!(
            "viper_bench: tour finished (calls={}, mean_us={}, max_us={})",
            self.hook_calls,
            mean,
            self.hook_max_us
        );
        self.state = State::Done;
    }

    fn step_inner(&mut self, g: &Game<'_>, share: &BenchShare) -> Flow {
        let now = g.now_ms();
        match self.state {
            State::Done => Flow::Stop,
            State::WaitingForWorld => {
                if !self.waiting_published {
                    self.waiting_published = true;
                    ipc::publish_phase(share, 0, 0, "waiting", BenchPhase::WaitingForWorld, 0);
                }
                if share.host_ready.load(Ordering::Acquire) == 0 {
                    return Flow::Continue;
                }
                let Ok(me) = g.player() else {
                    return Flow::Continue;
                };
                let Ok(pos) = me.position() else {
                    return Flow::Continue;
                };
                self.spawn_origin = Some(pos);
                let path_str = ipc::read_c_str(&share.tour_path);
                let wide = viper_rt::sys::WidePath::join(&[], path_str);
                let bytes = viper_rt::sys::read_file(&wide, 65_536);
                let Some(bytes) = bytes else {
                    viper::log!("viper_bench: failed to read tour file: {}", path_str);
                    self.finish(g, share, BenchPhase::Error);
                    return Flow::Stop;
                };
                let text = String::from_utf8_lossy(&bytes);
                self.scenes = tour::parse_tour(&text);
                if self.scenes.is_empty() {
                    viper::log!("viper_bench: tour file had 0 valid scenes: {}", path_str);
                    self.finish(g, share, BenchPhase::Error);
                    return Flow::Stop;
                }
                let chaos_scenes = self.scenes.iter().filter(|s| s.chaos.is_some()).count();
                viper::log!(
                    "viper_bench: loaded {} scene(s) ({} chaos/explosion) from {}; spawn=({:.2}, {:.2}, {:.2})",
                    self.scenes.len(),
                    chaos_scenes,
                    path_str,
                    pos.x,
                    pos.y,
                    pos.z
                );
                self.scene_idx = 0;
                self.state = State::SetupEnv;
                Flow::Continue
            }
            State::SetupEnv => {
                if self.scene_idx >= self.scenes.len() {
                    self.finish(g, share, BenchPhase::TourComplete);
                    return Flow::Stop;
                }
                let prev_id = if self.scene_idx > 0 {
                    self.scenes.get(self.scene_idx - 1).map(|s| s.id.clone())
                } else {
                    None
                };
                self.cleanup_skyfall(g, prev_id.as_deref());
                self.cleanup_chaos(g, prev_id.as_deref());
                self.release_vel_focus();
                self.hwy = HighwayRuntime::default();
                // Reset per-scene hook timing stats so chaos spawns never poison later scenes.
                self.hook_calls = 0;
                self.hook_total_us = 0;
                self.hook_max_us = 0;
                share.hook_mean_us.store(0, Ordering::Relaxed);
                share.hook_max_us.store(0, Ordering::Relaxed);

                let scene = self.scenes[self.scene_idx].clone();
                if scene.ped.is_none() && self.state == State::SetupEnv {
                    self.ped_swap.restore(g);
                }
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                if let Ok(me) = g.player() {
                    if scene.hide_player {
                        let _ = me.entity().set_alpha(0);
                    } else {
                        let _ = me.entity().reset_alpha();
                    }
                    let _ = me.set_invincible(true);
                    let _ = me.set_proof(DamageType::EXPLOSION, true);
                    let _ = me.set_proof(DamageType::FIRE, true);
                    let _ = me.never_wanted(true);
                    let _ = me.set_ignored_by_police(true);
                    let _ = me.clear_tasks();
                }
                let _ = g.set_clock(scene.hour, scene.minute);
                g.freeze_clock(true);
                self.last_pin_ms = now;
                let _ = g.set_weather(scene.weather_hash);
                let rain = if scene.rain >= 0.0 { Some(scene.rain) } else { None };
                let _ = g.set_rain_level(rain);
                let _ = g.set_traffic_density(Some(scene.traffic));
                let _ = g.set_parked_vehicle_density(Some(scene.parked));
                if scene.clear_area {
                    let _ = g.clear_area(150.0);
                }

                if scene.chaos.is_some() {
                    self.prepare_chaos_models(g, &scene, now);
                }
                if let Some(ref sf) = scene.skyfall {
                    self.prepare_skyfall(g, sf);
                }

                let cur_pos = g.player().and_then(|p| p.position()).unwrap_or(self.spawn_origin.unwrap_or(Vec3::ZERO));
                self.target_pos = match scene.coord_kind {
                    CoordKind::Absolute => scene.pos,
                    CoordKind::Current => cur_pos,
                    CoordKind::Relative => self.spawn_origin.unwrap_or(cur_pos) + scene.pos,
                };
                self.snapshot_telemetry(g, share, self.target_pos, scene.weather_hash);
                ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::SetupEnv, 2);

                if scene.cam_mode == CamMode::Scout {
                    let hdg_deg = g.player().and_then(|p| p.heading()).map(rad_to_deg_360).unwrap_or(0.0);
                    let pitch_deg = (g.rendered_camera().rotation.pitch * (180.0 / core::f32::consts::PI))
                        .clamp(-80.0, 80.0);
                    share.heading_bits.store(hdg_deg.to_bits(), Ordering::Relaxed);
                    share.pitch_bits.store(pitch_deg.to_bits(), Ordering::Relaxed);
                    let (h, m) = g.clock();
                    viper::log!(
                        "viper_bench: SCOUT pos=({:.3}, {:.3}, {:.3}) heading={:.1} pitch={:.1}",
                        cur_pos.x,
                        cur_pos.y,
                        cur_pos.z,
                        hdg_deg,
                        pitch_deg
                    );
                    if pitch_deg.abs() >= 0.05 {
                        viper::log!(
                            "viper_bench: VISUAL_TXT_LINE: {} | {:.3},{:.3},{:.3} | {:.1} | {:02}:{:02} | 0x{:08X} | 0.0 | 0 | 0.5 | 0.5 | 4 | 2 | 5 | 0 | 55.0 | 2.4 | static | pitch:{:.1}",
                            scene.id,
                            cur_pos.x,
                            cur_pos.y,
                            cur_pos.z,
                            hdg_deg,
                            h,
                            m,
                            scene.weather_hash,
                            pitch_deg
                        );
                    } else {
                        viper::log!(
                            "viper_bench: VISUAL_TXT_LINE: {} | {:.3},{:.3},{:.3} | {:.1} | {:02}:{:02} | 0x{:08X} | 0.0 | 0 | 0.5 | 0.5 | 4 | 2 | 5 | 0 | 55.0 | 2.4 | static",
                            scene.id,
                            cur_pos.x,
                            cur_pos.y,
                            cur_pos.z,
                            hdg_deg,
                            h,
                            m,
                            scene.weather_hash
                        );
                    }
                    self.scene_idx += 1;
                    self.state = State::SetupEnv;
                    return Flow::Continue;
                }

                self.phase_start_ms = now;
                self.tp_tries = 0;
                self.tp_scripted = false;
                if scene.coord_kind == CoordKind::Current {
                    if scene.chaos.is_some() {
                        self.chaos.center = self.compute_chaos_center(g, &scene);
                    }
                    if scene.ped.is_some() {
                        self.state = State::EnsuringPed;
                    } else {
                        self.start_camera(g, &scene);
                        ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::StreamingBurst, 7);
                        self.state = State::StreamingBurst;
                    }
                } else {
                    let _ = g.set_streaming_focus(Some(self.target_pos), 5000);
                    let _ = g.request_collision_at(self.target_pos);
                    if let Ok(me) = g.player() {
                        let _ = me.teleport(self.target_pos);
                        let _ = me.set_heading(deg_to_rad_wrapped(scene.heading_deg));
                        let _ = me.entity().set_velocity(Vec3::ZERO);
                    }
                    ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::Teleporting, 2);
                    self.state = State::Teleporting;
                }
                Flow::Continue
            }
            State::Teleporting => {
                let scene = self.scenes[self.scene_idx].clone();
                if scene.ped.is_none() && self.state == State::SetupEnv {
                    self.ped_swap.restore(g);
                }
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                self.pin_clock_if_due(g, &scene, now);
                let elapsed = now.saturating_sub(self.phase_start_ms);
                self.tp_tries += 1;

                let here = g.player().and_then(|p| p.position()).unwrap_or(self.target_pos);
                let away = (here - self.target_pos).length();
                if away > 5.0 && elapsed >= 300 && !self.tp_scripted {
                    if let Ok(me) = g.player() {
                        self.tp_scripted = set_entity_coords(g, &me.entity(), self.target_pos);
                        let _ = me.set_heading(deg_to_rad_wrapped(scene.heading_deg));
                        let _ = me.entity().set_velocity(Vec3::ZERO);
                    }
                } else if away > 3.0 && self.tp_tries % 6 == 0 {
                    if let Ok(me) = g.player() {
                        if self.tp_scripted {
                            let _ = set_entity_coords(g, &me.entity(), self.target_pos);
                        } else {
                            let _ = me.teleport(self.target_pos);
                        }
                        let _ = me.entity().set_velocity(Vec3::ZERO);
                    }
                }

                let ground_hit = if scene.exact_z {
                    g.raycast(
                        self.target_pos + Vec3::new(0.0, 0.0, 1.0),
                        self.target_pos - Vec3::new(0.0, 0.0, 2.5),
                        Hits::MAP,
                        None,
                    )
                    .ok()
                    .flatten()
                } else {
                    g.raycast(
                        self.target_pos + Vec3::new(0.0, 0.0, 25.0),
                        self.target_pos - Vec3::new(0.0, 0.0, 25.0),
                        Hits::MAP,
                        None,
                    )
                    .ok()
                    .flatten()
                    .or_else(|| {
                        g.raycast(
                            Vec3::new(self.target_pos.x, self.target_pos.y, 260.0),
                            Vec3::new(self.target_pos.x, self.target_pos.y, -20.0),
                            Hits::MAP,
                            None,
                        )
                        .ok()
                        .flatten()
                    })
                };
                let ground_ok = ground_hit.is_some();
                if (ground_ok && elapsed >= 2000 && away < 15.0) || elapsed >= 10_000 {
                    if scene.exact_z {
                        if let Ok(me) = g.player() {
                            let _ = me.teleport(self.target_pos);
                            let _ = me.entity().set_velocity(Vec3::ZERO);
                        }
                    } else if let Some(hit) = ground_hit {
                        self.target_pos.z = hit.position.z;
                        if let Ok(me) = g.player() {
                            let _ = me.teleport(self.target_pos + Vec3::new(0.0, 0.0, 0.5));
                            let _ = me.entity().set_velocity(Vec3::ZERO);
                        }
                    }
                    if scene.chaos.is_some() {
                        self.chaos.center = self.compute_chaos_center(g, &scene);
                    }
                    viper::log!(
                        "viper_bench: landed {} at ({:.2}, {:.2}, {:.2}) ground_ok={} elapsed_ms={} chaos={}",
                        scene.id,
                        self.target_pos.x,
                        self.target_pos.y,
                        self.target_pos.z,
                        ground_ok,
                        elapsed,
                        scene.chaos.is_some()
                    );
                    let _ = g.set_streaming_focus(None, 0);
                    if scene.ped.is_some() {
                        self.phase_start_ms = now;
                        self.state = State::EnsuringPed;
                    } else {
                        self.start_camera(g, &scene);
                        self.snapshot_telemetry(g, share, self.target_pos, scene.weather_hash);
                        let flags = u32::from(ground_ok) | 2 | (u32::from(self.cam.is_some()) << 2);
                        ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::StreamingBurst, flags);
                        self.phase_start_ms = now;
                        self.state = State::StreamingBurst;
                    }
                }
                Flow::Continue
            }
            State::EnsuringPed => {
                let scene = self.scenes[self.scene_idx].clone();
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                self.pin_clock_if_due(g, &scene, now);
                let elapsed = now.saturating_sub(self.phase_start_ms);
                let done = match scene.ped {
                    Some(spec) => match self.ped_swap.ensure_step(g, spec, self.target_pos, scene.heading_deg) {
                        Ok(true) => true,
                        Ok(false) => {
                            if elapsed >= 20_000 {
                                viper::log!(
                                    "viper_bench: ped swap timed out for {} after {}ms",
                                    scene.id,
                                    elapsed
                                );
                                self.ped_swap.release_pending();
                                true
                            } else {
                                false
                            }
                        }
                        Err(e) => {
                            viper::log!("viper_bench: ped swap failed for {}: {:?}", scene.id, e);
                            self.ped_swap.release_pending();
                            true
                        }
                    },
                    None => true,
                };
                if done {
                    if let Ok(me) = g.player() {
                        let _ = me.set_heading(deg_to_rad_wrapped(scene.heading_deg));
                        let _ = me.entity().set_velocity(Vec3::ZERO);
                    }
                    self.start_camera(g, &scene);
                    self.snapshot_telemetry(g, share, self.target_pos, scene.weather_hash);
                    let flags = 1 | 2 | (u32::from(self.cam.is_some()) << 2);
                    ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::StreamingBurst, flags);
                    self.phase_start_ms = now;
                    self.state = State::StreamingBurst;
                }
                Flow::Continue
            }
            State::StreamingBurst => {
                let scene = self.scenes[self.scene_idx].clone();
                if scene.ped.is_none() && self.state == State::SetupEnv {
                    self.ped_swap.restore(g);
                }
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                self.pin_clock_if_due(g, &scene, now);
                self.ensure_camera_rendering(g, &scene);
                if is_highway_glide(scene.cam_mode) {
                    self.clear_highway_route_if_due(g, &scene, self.target_pos, 320.0, now);
                }
                // Stage initial chaos vehicle pileup smoothly during StreamingBurst (1 car/tick).
                if let Some(cs) = scene.chaos {
                    let initial_cap = if matches!(scene.cam_mode, CamMode::Glide(_) | CamMode::StreetGlide(_)) {
                        ChaosSpec { car_count: (cs.car_count * 2 / 3).max(6), ..cs }
                    } else {
                        cs
                    };
                    self.spawn_chaos_cars_step(g, &scene.id, initial_cap, self.chaos.center, now, 1);
                }
                if let Some(ref sf) = scene.skyfall {
                    self.step_skyfall_spawn_and_seat(g, &scene, sf);
                }
                if now.saturating_sub(self.phase_start_ms) >= u64::from(scene.burst_s) * 1000 {
                    self.phase_start_ms = now;
                    let flags = 1 | 2 | (u32::from(self.cam.is_some()) << 2);
                    ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::Settle, flags);
                    self.state = State::Settle;
                }
                Flow::Continue
            }
            State::Settle => {
                let scene = self.scenes[self.scene_idx].clone();
                if scene.ped.is_none() && self.state == State::SetupEnv {
                    self.ped_swap.restore(g);
                }
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                self.pin_clock_if_due(g, &scene, now);
                self.ensure_camera_rendering(g, &scene);
                if is_highway_glide(scene.cam_mode) {
                    self.clear_highway_route_if_due(g, &scene, self.target_pos, 320.0, now);
                }
                if let Some(cs) = scene.chaos {
                    let initial_cap = if matches!(scene.cam_mode, CamMode::Glide(_) | CamMode::StreetGlide(_)) {
                        ChaosSpec { car_count: (cs.car_count * 2 / 3).max(6), ..cs }
                    } else {
                        cs
                    };
                    self.spawn_chaos_cars_step(g, &scene.id, initial_cap, self.chaos.center, now, 1);
                }
                let mut advance_steady = now.saturating_sub(self.phase_start_ms) >= u64::from(scene.settle_s) * 1000;
                if let Some(ref sf) = scene.skyfall {
                    self.step_skyfall_spawn_and_seat(g, &scene, sf);
                    if self.skyfall.seated && !self.skyfall.dropped {
                        self.launch_skyfall(g, &scene, sf, now);
                    }
                    if self.skyfall.dropped {
                        self.step_skyfall_physics_and_cam(g, &scene, sf, now);
                        let vpos = self.skyfall_focus_pos(g);
                        let drop_elapsed = now.saturating_sub(self.skyfall.drop_ms);
                        advance_steady = match sf.burst_at {
                            SkyfallBurstAt::Drop => {
                                vpos.z <= self.target_pos.z + (sf.height_m * 0.65).max(35.0)
                                    || drop_elapsed >= 600
                            }
                            SkyfallBurstAt::Impact => {
                                self.skyfall.impacted || drop_elapsed >= 12_000
                            }
                        };
                    } else if now.saturating_sub(self.phase_start_ms) >= u64::from(scene.settle_s) * 1000 + 8_000 {
                        advance_steady = true;
                    }
                }
                if advance_steady {
                    self.snapshot_telemetry(g, share, self.target_pos, scene.weather_hash);
                    self.phase_start_ms = now;
                    let flags = 1 | 2 | (u32::from(self.cam.is_some()) << 2);
                    ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::SteadyHold, flags);
                    self.state = State::SteadyHold;
                }
                Flow::Continue
            }
            State::SteadyHold => {
                let scene = self.scenes[self.scene_idx].clone();
                if scene.ped.is_none() && self.state == State::SetupEnv {
                    self.ped_swap.restore(g);
                }
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                self.pin_clock_if_due(g, &scene, now);
                self.ensure_camera_rendering(g, &scene);
                if is_highway_glide(scene.cam_mode) {
                    self.clear_highway_route_if_due(g, &scene, self.target_pos, 320.0, now);
                }
                if let Some(cs) = scene.chaos {
                    let cap = if matches!(scene.cam_mode, CamMode::Glide(_) | CamMode::StreetGlide(_)) {
                        ChaosSpec { car_count: (cs.car_count * 2 / 3).max(6), ..cs }
                    } else {
                        cs
                    };
                    self.spawn_chaos_cars_step(g, &scene.id, cap, self.chaos.center, now, 1);
                    self.trigger_chaos_wave_if_due(g, &scene.id, cs, self.chaos.center, now);
                }
                if let Some(ref sf) = scene.skyfall {
                    if !self.skyfall.dropped {
                        self.launch_skyfall(g, &scene, sf, now);
                    }
                    self.step_skyfall_physics_and_cam(g, &scene, sf, now);
                }
                let elapsed_ms = now.saturating_sub(self.phase_start_ms);
                let det_steady_done = self.chaos.det_mode
                    && scene.pan_s == 0
                    && scene.chaos.is_some_and(|cs| {
                        self.chaos.waves_fired >= cs.waves
                            && self.chaos.smoke_logged
                            && self.chaos.last_wave_tick.is_some_and(|last_t| {
                                self.chaos.steady_ticks.saturating_sub(last_t)
                                    >= self.chaos.tick_interval.saturating_mul(3) / 2
                            })
                    })
                    && elapsed_ms >= 3_000;
                if det_steady_done || elapsed_ms >= u64::from(scene.steady_s) * 1000 {
                    if scene.pan_s == 0 || scene.cam_mode == CamMode::Static {
                        self.destroy_camera(g);
                        self.scene_idx += 1;
                        self.state = State::SetupEnv;
                    } else {
                        let start_us = viper_rt::sys::now_us();
                        self.phase_start_ms = start_us / 1000;
                        self.last_glide_sync_ms = 0;
                        self.last_ground_sample_ms = 0;
                        self.glide_ground_z = self.target_pos.z;
                        self.glide_target_z = self.target_pos.z;
                        if is_highway_glide(scene.cam_mode) {
                            self.hwy.active = true;
                            self.hwy.start_us = start_us;
                            self.hwy.last_update_us = 0;
                            self.hwy.total_gap_us = 0;
                            self.hwy.gap_count = 0;
                            self.hwy.max_gap_us = 0;
                            self.hwy.last_focus_ms = 0;
                            self.hwy.cam_updates = 0;
                            self.hwy.focus_updates = 0;
                            self.hwy.player_moves = 0;
                            self.hwy.last_cam_pos = self.target_pos + Vec3::new(0.0, 0.0, scene.cam_dz);
                        }
                        if share.cam_glide.host_active.load(Ordering::Acquire) != 0 {
                            self.start_host_cam_glide(share, &scene, start_us);
                        }
                        let flags = 1 | 2 | (u32::from(self.cam.is_some()) << 2);
                        ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::CameraPan, flags);
                        self.state = State::CameraPan;
                    }
                }
                Flow::Continue
            }
            State::CameraPan => {
                let scene = self.scenes[self.scene_idx].clone();
                self.pin_clock_if_due(g, &scene, now);
                self.ensure_camera_rendering(g, &scene);
                let now_us = viper_rt::sys::now_us();
                let elapsed = now.saturating_sub(self.phase_start_ms);
                let dur_ms = (u64::from(scene.pan_s) * 1000).max(1);
                let dur_us = dur_ms * 1000;
                let (frac, done_pan) = if self.hwy.active {
                    let elapsed_us = now_us.saturating_sub(self.hwy.start_us);
                    ((elapsed_us as f32 / dur_us as f32).clamp(0.0, 1.0), elapsed_us >= dur_us)
                } else {
                    ((elapsed as f32 / dur_ms as f32).min(1.0), elapsed >= dur_ms)
                };
                let host_gliding = share.cam_glide.host_active.load(Ordering::Acquire) != 0
                    && share.cam_glide.mode.load(Ordering::Relaxed) != CamGlideMode::Off as u32;
                let mut active_chaos_center = self.chaos.center;

                if let Some((delta, follow_ground)) = highway_delta(scene.cam_mode) {
                    if self.hwy.last_update_us != 0 {
                        let gap_us = now_us.saturating_sub(self.hwy.last_update_us);
                        self.hwy.total_gap_us = self.hwy.total_gap_us.saturating_add(gap_us);
                        self.hwy.gap_count += 1;
                        let gap_u32 = gap_us.min(u64::from(u32::MAX)) as u32;
                        if gap_u32 > self.hwy.max_gap_us {
                            self.hwy.max_gap_us = gap_u32;
                        }
                    }
                    self.hwy.last_update_us = now_us;

                    let base = self.target_pos + delta * frac;
                    let cam_z = if follow_ground {
                        if self.last_ground_sample_ms == 0 || now.saturating_sub(self.last_ground_sample_ms) >= 150 {
                            let prev_ms = self.last_ground_sample_ms;
                            self.last_ground_sample_ms = now;
                            let ref_z = self.glide_target_z;
                            if let Some(hit) = g
                                .raycast(
                                    Vec3::new(base.x, base.y, ref_z + 14.0),
                                    Vec3::new(base.x, base.y, ref_z - 14.0),
                                    Hits::MAP,
                                    None,
                                )
                                .ok()
                                .flatten()
                            {
                                if hit.position.z <= ref_z + 6.5 && hit.position.z >= -1.0 {
                                    self.glide_target_z = hit.position.z.max(0.5);
                                }
                            }
                            share
                                .cam_glide
                                .ground_target_z_bits
                                .store(self.glide_target_z.to_bits(), Ordering::Release);
                            let dt_s = if prev_ms == 0 {
                                0.0
                            } else {
                                (now.saturating_sub(prev_ms) as f32 * 0.001).clamp(0.0, 1.0)
                            };
                            let alpha = if dt_s == 0.0 {
                                1.0
                            } else {
                                1.0 - libm::expf(-dt_s / 0.25)
                            };
                            self.glide_ground_z += (self.glide_target_z - self.glide_ground_z) * alpha;
                        }
                        self.glide_ground_z + scene.cam_dz
                    } else {
                        self.target_pos.z + scene.cam_dz
                    };

                    let cam_pos = Vec3::new(base.x, base.y, cam_z);
                    self.hwy.last_cam_pos = cam_pos;
                    let len = delta.length().max(1.0);
                    let dir = Vec3::new(delta.x / len, delta.y / len, delta.z / len);
                    let vel = delta * (1.0 / (u64::from(scene.pan_s).max(1) as f32));

                    // Predictive streaming focus with true velocity vector (10 Hz).
                    if self.hwy.last_focus_ms == 0 || now.saturating_sub(self.hwy.last_focus_ms) >= 100 {
                        self.hwy.last_focus_ms = now;
                        viper_rt::engine::set_streaming_focus(cam_pos, vel);
                        self.hwy.vel_focus_active = true;
                        self.hwy.focus_updates = self.hwy.focus_updates.saturating_add(1);
                    }

                    // Keep player ped 3 m behind the camera so population/LOD/audio rings travel with the glide
                    // while staying completely out of frame.
                    if let Ok(me) = g.player() {
                        let player_pos = cam_pos - dir * 3.0;
                        let yaw = viper_rt::math::heading_of(dir);
                        let _ = me.entity().set_position(player_pos);
                        let _ = me.set_heading(yaw);
                        let _ = me.entity().set_velocity(Vec3::ZERO);
                        self.hwy.player_moves = self.hwy.player_moves.saturating_add(1);
                    }

                    // Continuously purge traffic/parked cars ahead when traffic=0 & parked=0.
                    let ahead_center = cam_pos + dir * 140.0;
                    self.clear_highway_route_if_due(g, &scene, ahead_center, 320.0, now);

                    if !host_gliding {
                        if let Some(cam) = self.cam {
                            let fwd = dir * 90.0;
                            let look_drop = (scene.cam_dz * 0.22).clamp(0.4, 2.2);
                            let mut rot = viper::camera::look_at(cam_pos, cam_pos + fwd + Vec3::new(0.0, 0.0, -look_drop));
                            if scene.cam_pitch_deg.abs() >= 0.05 {
                                rot.pitch = deg_to_rad_wrapped(scene.cam_pitch_deg);
                            }
                            rot.roll = 0.0;
                            let _ = cam.set_position(cam_pos);
                            let _ = cam.set_rotation(rot);
                            self.hwy.cam_updates = self.hwy.cam_updates.saturating_add(1);
                        }
                    }
                    active_chaos_center = snap_to_street(
                        g,
                        Vec3::new(base.x + dir.x * 32.0, base.y + dir.y * 32.0, self.glide_ground_z),
                        self.glide_ground_z,
                    );
                } else {
                match scene.cam_mode {
                    CamMode::Glide(delta) => {
                        let base = self.target_pos + delta * frac;
                        let cam_pos = Vec3::new(base.x, base.y, self.target_pos.z + scene.cam_dz);
                        if now.saturating_sub(self.last_glide_sync_ms) >= 1000 {
                            self.last_glide_sync_ms = now;
                            let _ = g.set_streaming_focus(Some(cam_pos), 2500);
                        }
                        let len = delta.length().max(1.0);
                        let dir = Vec3::new(delta.x / len, delta.y / len, 0.0);
                        if !host_gliding {
                            if let Some(cam) = self.cam {
                                let fwd = delta * (60.0 / len);
                                let look_drop = if scene.cam_dz >= 10.0 {
                                    (scene.cam_dz * 0.55).max(7.5)
                                } else {
                                    (scene.cam_dz * 0.30).clamp(0.5, 3.0)
                                };
                                let sway = libm::sinf(frac * core::f32::consts::TAU) * 0.25;
                                let mut rot = viper::camera::look_at(cam_pos, cam_pos + fwd + Vec3::new(0.0, 0.0, -look_drop));
                                rot.yaw = deg_to_rad_wrapped(rot.yaw * (180.0 / core::f32::consts::PI)) + sway;
                                let _ = cam.set_position(cam_pos);
                                let _ = cam.set_rotation(rot);
                            }
                        }
                        // Keep explosions + a mid-glide ambush cluster right in front of the gliding camera!
                        active_chaos_center = snap_to_street(
                            g,
                            Vec3::new(base.x + dir.x * 32.0, base.y + dir.y * 32.0, self.target_pos.z),
                            self.target_pos.z,
                        );
                        if let Some(cs) = scene.chaos {
                            if frac >= 0.30 && !self.chaos.glide_ambush_done {
                                self.chaos.glide_ambush_done = true;
                                self.chaos.center = active_chaos_center;
                            }
                            if self.chaos.glide_ambush_done {
                                self.spawn_chaos_cars_step(g, &scene.id, cs, self.chaos.center, now, 1);
                            }
                        }
                    }
                    CamMode::StreetGlide(delta) => {
                        let base = self.target_pos + delta * frac;
                        // Sample street height deterministically (~2.8 Hz), ignoring elevated tracks/roofs.
                        if self.last_ground_sample_ms == 0 || now.saturating_sub(self.last_ground_sample_ms) >= 350 {
                            let prev_ms = self.last_ground_sample_ms;
                            self.last_ground_sample_ms = now;
                            let ref_z = self.glide_target_z;
                            if let Some(hit) = g
                                .raycast(
                                    Vec3::new(base.x, base.y, ref_z + 14.0),
                                    Vec3::new(base.x, base.y, ref_z - 14.0),
                                    Hits::MAP,
                                    None,
                                )
                                .ok()
                                .flatten()
                            {
                                // Ignore sudden roof/overpass spikes above +6.5 m and sinkholes below sea level.
                                if hit.position.z <= ref_z + 6.5 && hit.position.z >= -1.0 {
                                    self.glide_target_z = hit.position.z.max(0.5);
                                }
                            }
                            share
                                .cam_glide
                                .ground_target_z_bits
                                .store(self.glide_target_z.to_bits(), Ordering::Release);
                            // Time-weighted exponential smoothing (framerate-independent).
                            let dt_s = if prev_ms == 0 {
                                0.0
                            } else {
                                (now.saturating_sub(prev_ms) as f32 * 0.001).clamp(0.0, 1.0)
                            };
                            let alpha = if dt_s == 0.0 {
                                1.0
                            } else {
                                1.0 - libm::expf(-dt_s / 0.40)
                            };
                            self.glide_ground_z += (self.glide_target_z - self.glide_ground_z) * alpha;
                        }
                        let cam_pos = Vec3::new(base.x, base.y, self.glide_ground_z + scene.cam_dz);
                        if self.last_glide_sync_ms == 0 || now.saturating_sub(self.last_glide_sync_ms) >= 1000 {
                            self.last_glide_sync_ms = now;
                            let _ = g.set_streaming_focus(Some(cam_pos), 2500);
                        }
                        let len = delta.length().max(1.0);
                        let dir = Vec3::new(delta.x / len, delta.y / len, 0.0);
                        if !host_gliding {
                            if let Some(cam) = self.cam {
                                let fwd = Vec3::new(dir.x * 75.0, dir.y * 75.0, 0.0);
                                let look_drop = (scene.cam_dz * 0.25).clamp(0.4, 2.2);
                                let sway = libm::sinf(frac * core::f32::consts::TAU * 2.0) * 0.14;
                                let mut rot = viper::camera::look_at(cam_pos, cam_pos + fwd + Vec3::new(0.0, 0.0, -look_drop));
                                rot.yaw = deg_to_rad_wrapped(rot.yaw * (180.0 / core::f32::consts::PI)) + sway;
                                let _ = cam.set_position(cam_pos);
                                let _ = cam.set_rotation(rot);
                            }
                        }
                        active_chaos_center = snap_to_street(
                            g,
                            Vec3::new(base.x + dir.x * 32.0, base.y + dir.y * 32.0, self.glide_ground_z),
                            self.glide_ground_z,
                        );
                        if let Some(cs) = scene.chaos {
                            if frac >= 0.30 && !self.chaos.glide_ambush_done {
                                self.chaos.glide_ambush_done = true;
                                self.chaos.center = active_chaos_center;
                            }
                            if self.chaos.glide_ambush_done {
                                self.spawn_chaos_cars_step(g, &scene.id, cs, self.chaos.center, now, 1);
                            }
                        }
                    }
                    CamMode::Orbit(radius) => {
                        let center = if self.chaos.active { self.chaos.center } else { self.target_pos };
                        if !host_gliding {
                            let base_rad = deg_to_rad_wrapped(scene.heading_deg);
                            let angle = base_rad + core::f32::consts::PI + frac * core::f32::consts::TAU;
                            let offset = viper_rt::math::forward(angle) * radius;
                            let cam_pos = Vec3::new(center.x + offset.x, center.y + offset.y, center.z + scene.cam_dz);
                            if let Some(cam) = self.cam {
                                let aim = center + Vec3::new(0.0, 0.0, 1.5);
                                let rot = viper::camera::look_at(cam_pos, aim);
                                let _ = cam.set_position(cam_pos);
                                let _ = cam.set_rotation(rot);
                            }
                        }
                        active_chaos_center = center;
                    }
                    CamMode::Pan(deg) => {
                        if !host_gliding {
                            if let Some(cam) = self.cam {
                                let yaw = deg_to_rad_wrapped(
                                    scene.heading_deg + deg * libm::sinf(frac * core::f32::consts::TAU),
                                );
                                let _ = cam.set_rotation(Rotation {
                                    pitch: deg_to_rad_wrapped(scene.cam_pitch_deg),
                                    roll: 0.0,
                                    yaw,
                                });
                            }
                        }
                    }
                    _ => {
                        if !host_gliding {
                            if let Some(cam) = self.cam {
                                let yaw = deg_to_rad_wrapped(scene.heading_deg + frac * 360.0);
                                let _ = cam.set_rotation(Rotation {
                                    pitch: deg_to_rad_wrapped(scene.cam_pitch_deg),
                                    roll: 0.0,
                                    yaw,
                                });
                            }
                        }
                    }
                }
                }

                if let Some(cs) = scene.chaos {
                    self.trigger_chaos_wave_if_due(g, &scene.id, cs, active_chaos_center, now);
                }
                if let Some(ref sf) = scene.skyfall {
                    self.step_skyfall_physics_and_cam(g, &scene, sf, now);
                }

                if done_pan {
                    let mode_name = match scene.cam_mode {
                        CamMode::Glide(_) => "glide",
                        CamMode::StreetGlide(_) => "streetglide",
                        CamMode::HighwayGlide(_) => "hwyglide",
                        CamMode::HighwayGlideFlat(_) => "hwyglideflat",
                        CamMode::Orbit(_) => "orbit",
                        CamMode::Pan(_) => "pan",
                        _ => "pan360",
                    };
                    if self.hwy.active {
                        let dist_m = (self.hwy.last_cam_pos - self.target_pos).length();
                        let actual_s = (now_us.saturating_sub(self.hwy.start_us) as f32 * 1e-6).max(0.001);
                        let avg_gap_us = self.hwy.total_gap_us / self.hwy.gap_count.max(1);
                        viper::log!(
                            "viper_bench: hwy_glide [{}]: mode={} dist_m={:.1} avg_speed_mps={:.1} cam_updates={} dur_ms={} avg_gap_us={} max_gap_us={} focus_updates={} player_moves={} cars_cleared={} peds_cleared={} host_locked={}",
                            scene.id,
                            mode_name,
                            dist_m,
                            dist_m / actual_s,
                            self.hwy.cam_updates,
                            (actual_s * 1000.0) as u64,
                            avg_gap_us,
                            self.hwy.max_gap_us,
                            self.hwy.focus_updates,
                            self.hwy.player_moves,
                            self.hwy.cars_cleared,
                            self.hwy.peds_cleared,
                            host_gliding
                        );
                        // Ground player gently at destination for interactive safety.
                        let dest = snap_to_street(g, self.hwy.last_cam_pos, self.glide_ground_z);
                        if let Ok(me) = g.player() {
                            let _ = me.entity().set_position(dest + Vec3::new(0.0, 0.0, 0.6));
                            let _ = me.entity().set_velocity(Vec3::ZERO);
                        }
                        self.release_vel_focus();
                        self.hwy.active = false;
                    }
                    self.stop_and_log_cam_glide(share, &scene.id, mode_name, dur_ms);
                    let _ = g.set_streaming_focus(None, 0);
                    self.destroy_camera(g);
                    self.scene_idx += 1;
                    self.state = State::SetupEnv;
                }
                Flow::Continue
            }
        }
    }
}
