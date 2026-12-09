// Z-ROX attribution (GPL-3.0-or-later, section 7(b)):
// Built on the Z-ROX SDK by KLVS and Z-ROX. See `NOTICE-ZROX.md`.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use zrox::commands::Args;
use zrox::query::Hits;
use zrox::{Camera, Flow, Game, Rotation, Vec3};

use crate::ipc::{self, BenchPhase, BenchShare};
use crate::tour::{self, CamMode, CoordKind, SceneSpec};

/// SET_ENTITY_COORDS (Entity, Vector3, BOOL x4, float) for escaping interiors
/// when direct teleport snaps back (from Z-ROX `natives.rs`, KLVS and Z-ROX).
const ENTITY_COORDS_HASH: u64 = 0xF9F5_FD94_F97B_C258;

fn set_entity_coords(g: &Game<'_>, e: &zrox::Entity<'_>, to: Vec3) -> bool {
    let Ok(h) = e.handle() else { return false };
    let mut a = Args::new();
    a.handle(h)
        .vec3(to)
        .bool(false)
        .bool(false)
        .bool(false)
        .bool(false)
        .f32(-1.0);
    // SAFETY: (Entity, Vector3, BOOL x4, float) per verified the v1.0.2.1 game 1.0.2.1 handler table.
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    WaitingForWorld,
    SetupEnv,
    Teleporting,
    StreamingBurst,
    Settle,
    SteadyHold,
    CameraPan,
    Done,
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
    glide_ground_z: f32,
    tp_tries: u32,
    tp_scripted: bool,
    cam: Option<Camera>,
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
            glide_ground_z: 0.0,
            tp_tries: 0,
            tp_scripted: false,
            cam: None,
            hook_calls: 0,
            hook_total_us: 0,
            hook_max_us: 0,
            waiting_published: false,
        }
    }

    pub fn step(&mut self, g: &Game<'_>) -> zrox::Result<Flow> {
        let t0 = zrox_rt::sys::now_us();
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
        let dt = zrox_rt::sys::now_us().saturating_sub(t0);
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
        for ps in g.pool_stats() {
            match ps.kind {
                zrox::EntityKind::Ped => {
                    share.ped_count.store(ps.count as u32, Ordering::Relaxed);
                    share.ped_cap.store(ps.capacity as u32, Ordering::Relaxed);
                }
                zrox::EntityKind::Vehicle => {
                    share.veh_count.store(ps.count as u32, Ordering::Relaxed);
                    share.veh_cap.store(ps.capacity as u32, Ordering::Relaxed);
                }
                zrox::EntityKind::Object => {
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
        if let Some(cam) = self.cam.take() {
            let _ = g.stop_rendering_cameras(0);
            let _ = cam.destroy();
        }
    }

    fn start_camera(&mut self, g: &Game<'_>, scene: &SceneSpec) {
        self.destroy_camera(g);
        let cam_pos = self.target_pos + Vec3::new(0.0, 0.0, scene.cam_dz);
        let rot = match scene.cam_mode {
            CamMode::Glide(delta) if delta.length() > 1.0 => {
                let len = delta.length();
                let ahead = cam_pos + delta * (60.0 / len) + Vec3::new(0.0, 0.0, -5.0);
                zrox::camera::look_at(cam_pos, ahead)
            }
            _ => Rotation { pitch: 0.0, roll: 0.0, yaw: deg_to_rad_wrapped(scene.heading_deg) },
        };
        self.glide_ground_z = self.target_pos.z;
        match g.create_camera(cam_pos, rot, scene.cam_fov) {
            Ok(cam) => {
                let _ = g.render_cameras(&cam, 0);
                self.cam = Some(cam);
            }
            Err(e) => {
                zrox::log!("zrox_bench: create_camera failed for {}: {:?}", scene.id, e);
            }
        }
    }

    fn finish(&mut self, g: &Game<'_>, share: &BenchShare, phase: BenchPhase) {
        self.destroy_camera(g);
        let _ = g.set_streaming_focus(None, 0);
        g.freeze_clock(false);
        let _ = g.set_traffic_density(None);
        let _ = g.set_parked_vehicle_density(None);
        if let Ok(me) = g.player() {
            let _ = me.set_invincible(false);
            let _ = me.never_wanted(false);
            let _ = me.set_ignored_by_police(false);
        }
        let mean = (self.hook_total_us / self.hook_calls.max(1)) as u32;
        share.hook_mean_us.store(mean, Ordering::Relaxed);
        share.hook_max_us.store(self.hook_max_us as u32, Ordering::Relaxed);
        let sc = self.scenes.len() as u32;
        ipc::publish_phase(share, sc, sc, "tour_complete", phase, 0);
        zrox::log!(
            "zrox_bench: tour finished (calls={}, mean_us={}, max_us={})",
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
                let wide = zrox_rt::sys::WidePath::join(&[], path_str);
                let bytes = zrox_rt::sys::read_file(&wide, 65_536);
                let Some(bytes) = bytes else {
                    zrox::log!("zrox_bench: failed to read tour file: {}", path_str);
                    self.finish(g, share, BenchPhase::Error);
                    return Flow::Stop;
                };
                let text = String::from_utf8_lossy(&bytes);
                self.scenes = tour::parse_tour(&text);
                if self.scenes.is_empty() {
                    zrox::log!("zrox_bench: tour file had 0 valid scenes: {}", path_str);
                    self.finish(g, share, BenchPhase::Error);
                    return Flow::Stop;
                }
                zrox::log!(
                    "zrox_bench: loaded {} scene(s) from {}; spawn=({:.2}, {:.2}, {:.2})",
                    self.scenes.len(),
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
                let scene = self.scenes[self.scene_idx].clone();
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                if let Ok(me) = g.player() {
                    let _ = me.set_invincible(true);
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

                let cur_pos = g.player().and_then(|p| p.position()).unwrap_or(self.spawn_origin.unwrap_or(Vec3::ZERO));
                self.target_pos = match scene.coord_kind {
                    CoordKind::Absolute => scene.pos,
                    CoordKind::Current => cur_pos,
                    CoordKind::Relative => self.spawn_origin.unwrap_or(cur_pos) + scene.pos,
                };
                self.snapshot_telemetry(g, share, self.target_pos, scene.weather_hash);
                ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::SetupEnv, 2);

                if scene.cam_mode == CamMode::Scout {
                    let hdg = g.player().and_then(|p| p.heading()).unwrap_or(0.0);
                    zrox::log!(
                        "zrox_bench: SCOUT pos=({:.3}, {:.3}, {:.3}) heading={:.1}",
                        cur_pos.x,
                        cur_pos.y,
                        cur_pos.z,
                        hdg
                    );
                    self.scene_idx += 1;
                    self.state = State::SetupEnv;
                    return Flow::Continue;
                }

                self.phase_start_ms = now;
                self.tp_tries = 0;
                self.tp_scripted = false;
                if scene.coord_kind == CoordKind::Current {
                    // Already at spawn position; skip warp wait and go straight into burst/camera.
                    self.start_camera(g, &scene);
                    ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::StreamingBurst, 7);
                    self.state = State::StreamingBurst;
                } else {
                    let _ = g.set_streaming_focus(Some(self.target_pos), 5000);
                    let _ = g.request_collision_at(self.target_pos);
                    if let Ok(me) = g.player() {
                        let _ = me.teleport(self.target_pos);
                        let _ = me.set_heading(scene.heading_deg);
                        let _ = me.entity().set_velocity(Vec3::ZERO);
                    }
                    ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::Teleporting, 2);
                    self.state = State::Teleporting;
                }
                Flow::Continue
            }
            State::Teleporting => {
                let scene = self.scenes[self.scene_idx].clone();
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
                        let _ = me.set_heading(scene.heading_deg);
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

                let ground_hit = g
                    .raycast(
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
                    });
                let ground_ok = ground_hit.is_some();
                if (ground_ok && elapsed >= 2000 && away < 15.0) || elapsed >= 10_000 {
                    if let Some(hit) = ground_hit {
                        // Snap camera base to verified map ground height when available.
                        self.target_pos.z = hit.position.z;
                        if let Ok(me) = g.player() {
                            let _ = me.teleport(self.target_pos + Vec3::new(0.0, 0.0, 0.5));
                            let _ = me.entity().set_velocity(Vec3::ZERO);
                        }
                    }
                    zrox::log!(
                        "zrox_bench: landed {} at ({:.2}, {:.2}, {:.2}) ground_ok={} elapsed_ms={}",
                        scene.id,
                        self.target_pos.x,
                        self.target_pos.y,
                        self.target_pos.z,
                        ground_ok,
                        elapsed
                    );
                    let _ = g.set_streaming_focus(None, 0);
                    self.start_camera(g, &scene);
                    self.snapshot_telemetry(g, share, self.target_pos, scene.weather_hash);
                    let flags = u32::from(ground_ok) | 2 | (u32::from(self.cam.is_some()) << 2);
                    ipc::publish_phase(share, idx, sc, &scene.id, BenchPhase::StreamingBurst, flags);
                    self.phase_start_ms = now;
                    self.state = State::StreamingBurst;
                }
                Flow::Continue
            }
            State::StreamingBurst => {
                let scene = self.scenes[self.scene_idx].clone();
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                self.pin_clock_if_due(g, &scene, now);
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
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                self.pin_clock_if_due(g, &scene, now);
                if now.saturating_sub(self.phase_start_ms) >= u64::from(scene.settle_s) * 1000 {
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
                let sc = self.scenes.len() as u32;
                let idx = self.scene_idx as u32;
                self.pin_clock_if_due(g, &scene, now);
                if now.saturating_sub(self.phase_start_ms) >= u64::from(scene.steady_s) * 1000 {
                    if scene.pan_s == 0 || scene.cam_mode == CamMode::Static {
                        self.destroy_camera(g);
                        self.scene_idx += 1;
                        self.state = State::SetupEnv;
                    } else {
                        self.phase_start_ms = now;
                        self.last_glide_sync_ms = 0;
                        self.glide_ground_z = self.target_pos.z;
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
                let elapsed = now.saturating_sub(self.phase_start_ms);
                let dur_ms = (u64::from(scene.pan_s) * 1000).max(1);
                let frac = (elapsed as f32 / dur_ms as f32).min(1.0);
                match scene.cam_mode {
                    CamMode::Glide(delta) => {
                        let base = self.target_pos + delta * frac;
                        let cam_pos = Vec3::new(base.x, base.y, self.target_pos.z + scene.cam_dz);
                        if now.saturating_sub(self.last_glide_sync_ms) >= 1000 {
                            self.last_glide_sync_ms = now;
                            let _ = g.set_streaming_focus(Some(cam_pos), 2500);
                        }
                        if let Some(cam) = self.cam {
                            let len = delta.length().max(1.0);
                            let fwd = delta * (60.0 / len);
                            let sway = libm::sinf(frac * core::f32::consts::TAU) * 0.25;
                            let mut rot = zrox::camera::look_at(cam_pos, cam_pos + fwd + Vec3::new(0.0, 0.0, -7.5));
                            rot.yaw = deg_to_rad_wrapped(rot.yaw * (180.0 / core::f32::consts::PI)) + sway;
                            let _ = cam.set_position(cam_pos);
                            let _ = cam.set_rotation(rot);
                        }
                    }
                    _ => {
                        if let Some(cam) = self.cam {
                            let yaw = deg_to_rad_wrapped(scene.heading_deg + frac * 360.0);
                            let _ = cam.set_rotation(Rotation { pitch: 0.0, roll: 0.0, yaw });
                        }
                    }
                }
                if elapsed >= dur_ms {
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
