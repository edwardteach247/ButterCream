// Ported from the author's own panels for VIctory and Darner (their `hud.rs`): the palette.
//! What a painted panel is drawn from: the figures of the moment ([`Snapshot`]) and the palette.

/// The figures a painted panel is drawn from, taken every half second.
#[derive(Clone)]
pub(super) struct Snapshot {
    /// The title's frame rate, its frame time and the 1 % low's rate.
    pub(super) fps: f64,
    pub(super) frame_ms: f64,
    pub(super) low1_fps: f64,
    /// Frame generation: frames shown for each of the title's (0: off), and whether it is AMD's.
    pub(super) generation: (u32, bool),
    /// The frames a second the screen shows (generated ones included).
    pub(super) screen_fps: f64,
    /// Whether any frame counts yet (until then the figures show "--").
    pub(super) counted: bool,
    /// Latest GPU edge and hotspot temperatures in °C (when telemetry is available).
    pub(super) gpu_edge_c: Option<i32>,
    pub(super) gpu_hotspot_c: Option<i32>,
    pub(super) height: u32,
}

// Official ButterCreme Brand Palette (sRGB 0..255).
pub(super) const O_WHITE: [u8; 3] = [255, 245, 228]; // Vanilla Frosting (#FFF5E4)
pub(super) const O_LABEL: [u8; 3] = [203, 185, 166]; // Warm Oat (#CBB9A6)
#[allow(dead_code)]
pub(super) const O_ACCENT: [u8; 3] = [244, 201, 122]; // Whipped Buttercreme Gold (#F4C97A)
#[allow(dead_code)]
pub(super) const O_ACCENT2: [u8; 3] = [240, 110, 156]; // Berry Frosting Rose (#F06E9C)
pub(super) const O_COOL: [u8; 3] = [110, 231, 168]; // Mint Cream (#6EE7A8)
pub(super) const O_WARM: [u8; 3] = [245, 185, 66]; // Salted Caramel (#F5B942)
pub(super) const O_HOT: [u8; 3] = [242, 109, 125]; // Cherry Glaze (#F26D7D)
