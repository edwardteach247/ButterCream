//! Steering a vehicle with the mouse, as GTA 5 has it on PC: the settings (`bindings.ini`) for each kind of
//! vehicle, and whether the mouse steers now. The steering itself is `native_input`'s (`native_steer`).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed};

/// What the player drives, as far as the mouse steers it differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Everything on the ground but the bikes.
    Car,
    Boat,
    /// Motorcycles and bicycles.
    Bike,
    Plane,
    Helicopter,
}

impl Kind {
    pub const fn flies(self) -> bool {
        matches!(self, Self::Plane | Self::Helicopter)
    }
}

pub const KINDS: [Kind; 5] = [Kind::Car, Kind::Boat, Kind::Bike, Kind::Plane, Kind::Helicopter];

/// How fast the mouse steers, 0.1 to 1. The default is as quick as GTA 5's sliders at a quarter; past twice that
/// any move at all is the whole push, so the slider ends there.
pub const DEFAULT_SPEED: f32 = 0.5;
pub const SLOWEST: f32 = 0.1;

/// One kind's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The mouse steers with nothing held, and looks around while the key is (GTA 5's "Vehicle"); else the other
    /// way round ("Camera").
    pub always: bool,
    pub speed: f32,
    /// Left / right yaws, not rolls (aircraft).
    pub yaw: bool,
    /// Pushing the mouse forward raises the nose (aircraft).
    pub invert: bool,
    /// Pulling the mouse back leans back, pushing it forward leans forward (bikes).
    pub lean: bool,
    /// The camera swings back behind the vehicle by itself once the mouse rests a while, as GTA 5's does
    /// (with native input this row alone decides; `VehicleAutoCenter` only matters without it); else it stays where the mouse left it.
    pub returns: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { always: false, speed: DEFAULT_SPEED, yaw: false, invert: false, lean: true, returns: true }
    }
}

struct Cell {
    always: AtomicBool,
    speed: AtomicU32,
    yaw: AtomicBool,
    invert: AtomicBool,
    lean: AtomicBool,
    returns: AtomicBool,
}

static NOW: [Cell; KINDS.len()] = [const {
    Cell { always: AtomicBool::new(false), speed: AtomicU32::new(DEFAULT_SPEED.to_bits()), yaw: AtomicBool::new(false), invert: AtomicBool::new(false), lean: AtomicBool::new(true), returns: AtomicBool::new(true) }
}; KINDS.len()];

pub(crate) fn set(all: [Settings; KINDS.len()]) {
    for (cell, s) in NOW.iter().zip(all) {
        cell.always.store(s.always, Relaxed);
        cell.speed.store(s.speed.clamp(SLOWEST, 1.0).to_bits(), Relaxed);
        cell.yaw.store(s.yaw, Relaxed);
        cell.invert.store(s.invert, Relaxed);
        cell.lean.store(s.lean, Relaxed);
        cell.returns.store(s.returns, Relaxed);
    }
}

pub fn settings(kind: Kind) -> Settings {
    let cell = &NOW[kind as usize];
    Settings {
        always: cell.always.load(Relaxed),
        speed: f32::from_bits(cell.speed.load(Relaxed)),
        yaw: cell.yaw.load(Relaxed),
        invert: cell.invert.load(Relaxed),
        lean: cell.lean.load(Relaxed),
        returns: cell.returns.load(Relaxed),
    }
}

/// The mouse steers now: the camera follows behind the vehicle, whatever its own setting says.
static STEERING: AtomicBool = AtomicBool::new(false);

pub fn set_steering(on: bool) {
    STEERING.store(on, Relaxed);
}

pub(crate) fn steering() -> bool {
    STEERING.load(Relaxed)
}

/// What the player drives now; `None`: nothing, or as a passenger.
pub fn driven() -> Option<Kind> {
    static LAST: AtomicU8 = AtomicU8::new(u8::MAX);
    let kind = crate::vehicle::driven_type().map(kind_of);
    let code = kind.map_or(u8::MAX, |k| k as u8);
    if LAST.swap(code, Relaxed) != code {
        tracing::info!(?kind, "mouse steering: the vehicle driven");
    }
    kind
}

/// By `eVehicleType` (`crate::vehicle`): 1 plane, 5 helicopter, 6 blimp, 7 motorcycle, 8 bicycle,
/// 9 to 11 boats.
const fn kind_of(vehicle: u32) -> Kind {
    match vehicle {
        1 | 6 => Kind::Plane,
        5 => Kind::Helicopter,
        7 | 8 => Kind::Bike,
        9..=11 => Kind::Boat,
        _ => Kind::Car,
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, kind_of};

    #[test]
    fn each_type_is_its_kind() {
        assert_eq!([0, 1, 2, 5, 6, 7, 8, 9, 11, 12].map(kind_of), [Kind::Car, Kind::Plane, Kind::Car, Kind::Helicopter, Kind::Plane, Kind::Bike, Kind::Bike, Kind::Boat, Kind::Boat, Kind::Car]);
    }
}
