// Z-ROX attribution (GPL-3.0-or-later, section 7(b)):
// Built on the Z-ROX SDK by KLVS and Z-ROX (ped outfit loading/creation sites
// and logic from Z-ROX overlay `zrox-layout/game.rs` and `zrox-rt/engine.rs`).
// See `NOTICE-ZROX.md`.

//! Deterministic dressed player-character switching for `visual-guard` hair /
//! cloth / skin / bag viewpoints (`ped:<lucia|jason|mandy|0xHASH>[:0xOUTFIT]`).
//!
//! All extra retail `1.0.2.1` sites are prologue-verified against the loaded
//! game image before calling (fail-closed).

use alloc::vec::Vec;
use viper::{Error, Game, Model, Ped, Result, Vec3};
use viper_rt::engine::{self, Pool};
use viper_rt::layout::game as g;
use viper_rt::layout::game::archetype;
use viper_rt::math;

pub const MODEL_JASON: u64 = 0xFBF1_DAE4_1545_B75D;
pub const MODEL_LUCIA: u64 = 0x6B13_B6B4_3F95_9856;
pub const MODEL_MANDY: u64 = 0x9546_0BFD_B390_7738;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PedSpec {
    pub model_hash: u64,
    pub outfit_hash: Option<u32>,
}

type OutfitId = [u32; 3];

#[repr(C, align(16))]
struct IdOut([u32; 4]);

#[repr(C, align(16))]
struct Zero16([u8; 16]);

#[repr(C, align(32))]
struct Mtx([f32; 16]);

#[repr(C, align(16))]
struct ParamsBlock([u8; g::ped_params::SIZE]);

struct SiteDef {
    rva: u32,
    bytes: &'static [u8],
}

// Verified retail 1.0.2.1 prologues (Z-ROX overlay `zrox-layout/src/game.rs`).
const PED_MODEL_PICK_OUTFIT: SiteDef = SiteDef {
    rva: 0x0075_F0E0,
    bytes: &[
        0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x89, 0xd1, 0x4c,
        0x89, 0xc7, 0xe8, 0xdd, 0x38, 0x73, 0x04, 0x48, 0x85, 0xc0, 0x74, 0x24,
    ],
};
const PED_MODEL_OUTFIT_LIST: SiteDef = SiteDef {
    rva: 0x00FB_4C70,
    bytes: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0x3d,
        0xc2, 0x49, 0x8f, 0x06, 0x48, 0x85, 0xff, 0x0f, 0x94, 0xc0,
    ],
};
const PED_MODEL_OUTFIT_ID: SiteDef = SiteDef {
    rva: 0x0075_E940,
    bytes: &[
        0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0xb8, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x03, 0xff, 0x44, 0x89, 0x01, 0x48, 0x89, 0xce, 0x48, 0x89, 0x41,
    ],
};
const PED_MODEL_OUTFIT_LOADED: SiteDef = SiteDef {
    rva: 0x0032_AC60,
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x89, 0xc8, 0xf7,
        0xd0, 0xa9, 0xff, 0xff, 0x3f, 0x00, 0x74, 0x3d, 0x44, 0x89, 0xc6, 0x48,
    ],
};
const PED_PARAMS_OUTFIT_OFFSET: usize = 0x54;
const SIDE_OFFSET_M: f32 = 1.5;

fn game_addr(rva: u32) -> usize {
    viper_rt::hooks::game_base() + rva as usize
}

fn site_matches(s: &SiteDef) -> bool {
    let base = viper_rt::hooks::game_base();
    if base == 0 {
        return false;
    }
    let addr = base + s.rva as usize;
    // SAFETY: game image is loaded and mapped at `base`; `s.rva` verified for 1.0.2.1.
    unsafe { core::slice::from_raw_parts(addr as *const u8, s.bytes.len()) == s.bytes }
}

fn outfits_supported() -> bool {
    site_matches(&PED_MODEL_PICK_OUTFIT)
        && site_matches(&PED_MODEL_OUTFIT_ID)
        && site_matches(&PED_MODEL_OUTFIT_LOADED)
}

fn ped_outfit_list(model_hash: u64) -> Option<Vec<(u32, bool)>> {
    if !site_matches(&PED_MODEL_OUTFIT_LIST) {
        return None;
    }
    // SAFETY: prologue verified above for retail 1.0.2.1.
    let f: extern "C" fn(u64) -> usize = unsafe { core::mem::transmute(game_addr(PED_MODEL_OUTFIT_LIST.rva)) };
    let list = f(model_hash);
    if list == 0 || !engine::plausible(list) {
        return None;
    }
    // SAFETY: checked list pointer, count bounded to 1024, data pointer plausibility checked.
    unsafe {
        let n = core::ptr::read_unaligned((list + 4) as *const u32) as usize;
        let data = core::ptr::read_unaligned((list + 8) as *const usize);
        if n == 0 || n > 1024 || !engine::plausible(data) {
            return None;
        }
        let mut out = Vec::with_capacity(n.min(64));
        for i in 0..n {
            let entry = data + 0x20 * i;
            let h = core::ptr::read_unaligned(entry as *const u32);
            let pickable = core::ptr::read_unaligned((entry + 0x18) as *const u8) != 0;
            if h != 0 {
                out.push((h, pickable));
            }
        }
        Some(out)
    }
}

fn ped_outfit_id(model_id: u32, hash: u32) -> Option<OutfitId> {
    if !outfits_supported() {
        return None;
    }
    // SAFETY: prologue verified above.
    let f: extern "C" fn(*mut IdOut, u32, u32) -> usize =
        unsafe { core::mem::transmute(game_addr(PED_MODEL_OUTFIT_ID.rva)) };
    let mut out = IdOut([0; 4]);
    f(&mut out, model_id, hash);
    (out.0[0] != 0).then_some([out.0[0], out.0[1], out.0[2]])
}

fn ped_pick_outfit(model_id: u32) -> Option<OutfitId> {
    if !outfits_supported() {
        return None;
    }
    // SAFETY: prologue verified above.
    let f: extern "C" fn(*mut IdOut, u32, usize) -> usize =
        unsafe { core::mem::transmute(game_addr(PED_MODEL_PICK_OUTFIT.rva)) };
    let mut out = IdOut([0; 4]);
    f(&mut out, model_id, 0);
    (out.0[0] != 0).then_some([out.0[0], out.0[1], out.0[2]])
}

fn ped_outfit_loaded(model_id: u32, outfit: &OutfitId) -> bool {
    if outfit[0] == 0 || !outfits_supported() {
        return false;
    }
    // SAFETY: prologue verified above.
    let f: extern "C" fn(u32, *const IdOut, u32) -> u8 =
        unsafe { core::mem::transmute(game_addr(PED_MODEL_OUTFIT_LOADED.rva)) };
    let id = IdOut([outfit[0], outfit[1], outfit[2], 0]);
    f(model_id, &id, 0) != 0
}

fn request_model_wearing(model_id: u32, outfit: &OutfitId) -> u16 {
    let o = IdOut([outfit[0], outfit[1], outfit[2], 0]);
    // SAFETY: `g::MODEL_REQUEST` verified by Z-ROX patcher/layout for 1.0.2.1.
    let f: extern "C" fn(*mut u16, *const u32, usize, *const u32, u8, u8, u8, *const Zero16) =
        unsafe { core::mem::transmute(game_addr(g::MODEL_REQUEST.rva)) };
    let mut word = 0u16;
    let zero = 0u32;
    let extra = Zero16([0; 16]);
    f(
        &mut word,
        &model_id,
        &o as *const IdOut as usize,
        &zero,
        g::model_request::FLAGS_SCRIPT,
        1,
        1,
        &extra,
    );
    word
}

fn create_ped_wearing(model_id: u32, at: Vec3, heading: f32, outfit: Option<&OutfitId>) -> usize {
    use g::ped_params as pp;
    // SAFETY: `g::PED_PARAMS_INIT`, `CREATE_PED_FROM_PARAMS`, `PED_POST_CREATE`,
    // `STREAMING_REF_RELEASE` verified by Z-ROX layout for 1.0.2.1.
    let init: extern "C" fn(*mut u8, *const u32, *const [f32; 16]) =
        unsafe { core::mem::transmute(game_addr(g::PED_PARAMS_INIT.rva)) };
    let create: extern "C" fn(*mut u8) -> usize =
        unsafe { core::mem::transmute(game_addr(g::CREATE_PED_FROM_PARAMS.rva)) };
    let post: extern "C" fn(usize, i32, u8) =
        unsafe { core::mem::transmute(game_addr(g::PED_POST_CREATE.rva)) };
    let release_ref: extern "C" fn(usize, usize) =
        unsafe { core::mem::transmute(game_addr(g::STREAMING_REF_RELEASE.rva)) };

    let [r, f, u] = math::basis(heading);
    let m = Mtx([
        r.x, r.y, r.z, 0.0,
        f.x, f.y, f.z, 0.0,
        u.x, u.y, u.z, 0.0,
        at.x, at.y, at.z, 0.0,
    ]);
    let mut params = ParamsBlock([0u8; pp::SIZE]);
    let base = params.0.as_mut_ptr();
    let id = model_id;
    init(base, &id, &m.0);
    // SAFETY: writes strictly inside `ParamsBlock` (`pp::SIZE` bytes).
    unsafe {
        core::ptr::write_unaligned(base.add(pp::KIND) as *mut u16, pp::KIND_VALUE);
        core::ptr::write_unaligned(base.add(pp::SOURCE) as *mut u32, pp::SOURCE_VALUE);
        core::ptr::write_unaligned(base.add(pp::ENTITY_TYPE) as *mut u16, pp::ENTITY_TYPE_VALUE);
        *base.add(pp::FLAG_60) = 0u8;
        *base.add(pp::FLAG_64) = 1u8;
        *base.add(pp::FLAG_69) = 1u8;
        if let Some(o) = outfit {
            if ped_outfit_loaded(model_id, o) {
                core::ptr::write_unaligned(base.add(PED_PARAMS_OUTFIT_OFFSET) as *mut OutfitId, *o);
            }
        }
    }
    let ped = create(base);
    if ped != 0 {
        post(ped, 0, 0);
    }
    // SAFETY: release streaming ref / helper object filled into our own `ParamsBlock`.
    unsafe {
        let rf = core::ptr::read_unaligned(base.add(pp::REF) as *const usize);
        if rf != 0 {
            release_ref(rf, base.add(pp::REF) as usize);
        }
        core::ptr::write_unaligned(base.add(pp::REF) as *mut usize, 0);
        let obj = core::ptr::read_unaligned(base.add(pp::RELEASE_OBJ) as *const usize);
        if engine::plausible(obj) {
            let vt = core::ptr::read_unaligned(obj as *const usize);
            let rel: extern "C" fn(usize) =
                core::mem::transmute(core::ptr::read_unaligned((vt + pp::RELEASE_OBJ_VT_SLOT) as *const usize));
            rel(obj);
        }
    }
    ped
}

fn live_ped(slot_pair: Option<(usize, u32)>) -> Option<(usize, u32)> {
    slot_pair.filter(|&(ptr, slot)| Pool::Peds.slot_of(ptr) == Some(slot))
}

fn ped_from_ptr<'g>(g: &'g Game<'g>, ptr: usize) -> Option<Ped<'g>> {
    let slot = Pool::Peds.slot_of(ptr)?;
    g.peds().into_iter().find(|p| p.address() == ptr && p.slot() == slot)
}

/// Manages swapping the player ped into a deterministic dressed character for
/// `visual-guard` character/hair viewpoints and restoring cleanly on exit.
#[derive(Default)]
pub struct PedSwap {
    original: Option<(usize, u32)>,
    current: Option<(usize, u32)>,
    active_spec: Option<PedSpec>,
    held_req: u16,
    pending_spec: Option<PedSpec>,
    pending_model_id: u32,
    pending_outfit: Option<OutfitId>,
    pending_req: u16,
    pending_outfit_hash: u32,
    logged_list_for: u64,
}

impl PedSwap {
    pub fn ensure_step(&mut self, g: &Game<'_>, spec: PedSpec, at: Vec3, heading_deg: f32) -> Result<bool> {
        if self.active_spec == Some(spec) && live_ped(self.current).is_some() {
            return Ok(true);
        }
        if let Ok(me) = g.player() {
            if let Ok(m) = me.model() {
                if m.hash() == spec.model_hash && self.active_spec.is_none() && spec.outfit_hash.is_none() {
                    self.active_spec = Some(spec);
                    return Ok(true);
                }
            }
        }
        let info = engine::lookup_model(spec.model_hash).ok_or(Error::UnknownModel)?;
        if info.kind != archetype::TYPE_PED {
            return Err(Error::WrongModelKind);
        }
        if !outfits_supported() {
            return Err(Error::Unsupported("ped model outfits"));
        }

        if self.pending_spec != Some(spec) {
            self.release_pending();
            let mut chosen_hash = spec.outfit_hash.unwrap_or(0);
            let outfit_id = if let Some(h) = spec.outfit_hash {
                ped_outfit_id(info.id, h)
            } else {
                if self.logged_list_for != spec.model_hash {
                    self.logged_list_for = spec.model_hash;
                    if let Some(list) = ped_outfit_list(spec.model_hash) {
                        viper::log!(
                            "viper_bench: ped_outfits model=0x{:016x} count={}",
                            spec.model_hash,
                            list.len()
                        );
                        for (idx, &(h, pick)) in list.iter().take(24).enumerate() {
                            viper::log!("viper_bench:   outfit[{idx}] = 0x{h:08X} pickable={pick}");
                        }
                        if let Some(&(h, _)) = list.iter().find(|&&(_, p)| p).or_else(|| list.first()) {
                            chosen_hash = h;
                        }
                    }
                }
                if chosen_hash != 0 {
                    ped_outfit_id(info.id, chosen_hash)
                } else {
                    ped_pick_outfit(info.id)
                }
            };
            let req = match outfit_id {
                Some(ref oid) => request_model_wearing(info.id, oid),
                None => engine::request_model(info.id),
            };
            self.pending_spec = Some(spec);
            self.pending_model_id = info.id;
            self.pending_outfit = outfit_id;
            self.pending_outfit_hash = chosen_hash;
            self.pending_req = req;
            viper::log!(
                "viper_bench: requesting ped model=0x{:016x} outfit=0x{:08X} req=0x{:04x}",
                spec.model_hash,
                chosen_hash,
                req
            );
            return Ok(false);
        }

        let ready = match self.pending_outfit {
            Some(ref oid) => ped_outfit_loaded(self.pending_model_id, oid),
            None => engine::model_loaded(self.pending_model_id),
        };
        if !ready {
            return Ok(false);
        }

        let me = g.player()?;
        let heading_rad = heading_deg * (core::f32::consts::PI / 180.0);
        let side = at + math::forward(heading_rad + core::f32::consts::FRAC_PI_2) * SIDE_OFFSET_M;
        let ptr = create_ped_wearing(self.pending_model_id, side, heading_rad, self.pending_outfit.as_ref());
        let Some(new_ped) = ped_from_ptr(g, ptr) else {
            self.release_pending();
            return Err(Error::Refused("dressed ped creation"));
        };
        let old = (me.address(), me.slot());
        if let Err(e) = g.switch_player_to(&new_ped) {
            let _ = new_ped.delete();
            self.release_pending();
            return Err(e);
        }
        let _ = new_ped.teleport(at);
        let _ = new_ped.set_heading(heading_rad);
        let _ = new_ped.entity().set_velocity(Vec3::ZERO);
        let _ = new_ped.clear_tasks();

        if live_ped(self.current) == Some(old) {
            if let Some(prev) = ped_from_ptr(g, old.0) {
                let _ = prev.delete();
            }
        } else {
            self.original = Some(old);
            if let Some(orig) = ped_from_ptr(g, old.0) {
                let away = at + math::forward(heading_rad + core::f32::consts::FRAC_PI_2) * 18.0;
                let _ = orig.entity().set_alpha(0);
                let _ = orig.teleport(away);
            }
        }
        if self.held_req != 0 {
            engine::release_model_request(self.held_req);
        }
        self.held_req = self.pending_req;
        self.pending_req = 0;
        self.pending_spec = None;
        self.pending_outfit = None;
        self.current = Some((ptr, new_ped.slot()));
        self.active_spec = Some(spec);
        viper::log!(
            "viper_bench: switched player to dressed ped model=0x{:016x} outfit=0x{:08X}",
            spec.model_hash,
            self.pending_outfit_hash
        );
        let _ = Model::from_hash(spec.model_hash);
        Ok(true)
    }

    pub fn release_pending(&mut self) {
        if self.pending_req != 0 {
            engine::release_model_request(self.pending_req);
            self.pending_req = 0;
        }
        self.pending_spec = None;
        self.pending_outfit = None;
    }

    pub fn restore(&mut self, g: &Game<'_>) {
        self.release_pending();
        let orig_pair = live_ped(self.original);
        let cur_pair = live_ped(self.current);
        if let (Some((orig_ptr, _)), Ok(me)) = (orig_pair, g.player()) {
            if let Some(orig) = ped_from_ptr(g, orig_ptr) {
                let pos = me.position().unwrap_or(Vec3::ZERO);
                let hdg_rad = me.heading().unwrap_or(0.0);
                if g.switch_player_to(&orig).is_ok() {
                    let _ = orig.entity().reset_alpha();
                    let _ = orig.teleport(pos);
                    let _ = orig.set_heading(hdg_rad);
                    if let Some((cur_ptr, _)) = cur_pair {
                        if let Some(cur) = ped_from_ptr(g, cur_ptr) {
                            let _ = cur.delete();
                        }
                    }
                    viper::log!("viper_bench: restored original player ped");
                }
            }
        }
        if self.held_req != 0 {
            engine::release_model_request(self.held_req);
            self.held_req = 0;
        }
        self.original = None;
        self.current = None;
        self.active_spec = None;
    }
}
