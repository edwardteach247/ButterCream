//! The DualSense's speaker, as the PS5 build drives it.
//!
//! The PS5 build makes one more mix group than the Xbox build: `Pad`, mono,
//! made and registered just before `PadHaptics` (PS5 `0x2ddb4c0`, its
//! group kept at +0x3cd38 of the mix manager and its index at `0xe7a7dc6`).
//! A sound whose output selector is 6 goes there: the selector's group is
//! `Pad` (both of the routing's lookup tables, `0x9d47694` and `0x9d476c8`),
//! and its send is one mono send at twice the voice's gain, with no pan
//! (`0x1c5eb97`), before the haptics a flagged sound also gets. Each mixer
//! frame the output stage hands the group's 256 samples, clamped to -1..1,
//! to the pad's speaker port (`0x8388301`; the recording: mono, in the first
//! 256 floats of the port's buffer, the phone's sounds, a call, the police
//! radio). Where the pad has no speaker the routing puts selector 6 on
//! selector 2's group, the television's (PS5 and Xbox alike, `RVA 0x04de_67b0`).
//!
//! The Xbox build makes no `Pad` group, and its routing always takes that
//! fallback; its selector-6 case keeps only the haptics. Here, while a
//! DualSense is open and its USB audio is playing:
//!
//! - `Pad` is made and registered before `PadHaptics`, as on the PS5 (the
//!   call to `PadHaptics`' maker in the audio set-up, `MAKERS_CALL`);
//! - the fallback leaves selector 6 alone (`FALLBACK`);
//! - the selector's group lookup (`LOOKUP`, called at `LOOKUP_CALL`)
//!   gives `Pad` for selector 6;
//! - the selector-6 case (`SELECTOR_6`) makes the PS5's send with the
//!   title's own send (`SEND`: group, gain, the voice's sends, the
//!   channel) before the haptics;
//! - the group's frame is taken at the mixer's output step (`haptics`) and
//!   played on the speaker: the pad's 4-channel USB audio, channel 2, with
//!   the pad's output path set to its speaker (`set_report`).
//!
//! The same voice also goes to the television as it goes there without
//! the speaker: the routing's send for its group (`PAN_SEND`: the group
//! selector 2 looks up, the voice's gain, its pan from the routing's frame,
//! its sends), so the phone, calls and the police radio are heard from the
//! pad and the television at once. The television's send is never left
//! out: with the speaker off, not playing or not there, selector 6 goes to
//! the television alone, as on a PS5 whose pad has no speaker.
//! `LARP_DS_SPEAKER=1` turns on the pad's speaker (default OFF since Wave 22 `W22E-4`);
//! otherwise selector 6 stays on the television.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use larp_titledb::rvadb::{
    self,
    hle::dualsense::speaker::{
        FALLBACK, LOOKUP, LOOKUP_CALL, MAKE_GROUP, MAKERS_CALL, PAD_HAPTICS_MAKER, PAN_SEND,
        RADIO_GROUP_STORE, RADIO_UPDATE, REGISTER_GROUP, SELECTOR_6, SELECTOR_6_CASE, SEND,
        SOUND_OF_HANDLE, SOUND_STOP,
    },
};

use super::super::lock;
use super::haptics::{FRAME, GROUP_BUFFERS, GROUP_CHANNELS, GROUP_COUNT, GROUP_SIZE, GROUPS, MANAGER};

/// The call bytes to `PadHaptics`' maker at `MAKERS_CALL`.
const MAKERS_CALL_BYTES: [u8; 5] = [0xe8, 0x2e, 0x52, 0xf8, 0x03];
/// In the manager: the room for groups (u32, beside the count of groups
/// made), and the registered groups' count (of 18 places from +0x1240).
const GROUP_ROOM: usize = 0x10;
const REGISTERED: usize = 0x12d0;
const REGISTER_ROOM: u32 = 18;

/// The routing's fallback (`FALLBACK`), `mov edi, 2` (the voice's selector 6 made 2).
const FALLBACK_BYTES: [u8; 5] = [0xbf, 0x02, 0x00, 0x00, 0x00];
/// The selector's group lookup call bytes (`LOOKUP_CALL -> LOOKUP`).
const LOOKUP_CALL_BYTES: [u8; 5] = [0xe8, 0x98, 0x07, 0x00, 0x00];
/// The routing's `je` to its selector-6 case (`SELECTOR_6 -> SELECTOR_6_CASE`).
const SELECTOR_6_BYTES: [u8; 6] = [0x0f, 0x84, 0xf6, 0x03, 0x00, 0x00];
/// First bytes of `SEND`: group (ecx), gain (xmm1), voice's sends (r8), channel (r9d).
const SEND_ENTRY: [u8; 8] = [0x48, 0x83, 0xec, 0x48, 0x83, 0xf9, 0xff, 0x74];

/// First bytes of `PAN_SEND`: group (ecx), gain (xmm1), pan (r8: routing frame +0x50), sends (r9).
const PAN_SEND_ENTRY: [u8; 8] = [0x83, 0xf9, 0xff, 0x74, 0x3d, 0xc4, 0xe2, 0x79];

/// The most samples kept waiting (50 ms).
const BACKLOG: usize = 2400;

/// The output report's audio fields (SDL's `DS5EffectsState_t`): the
/// enable bits for the speaker's volume (0x20) and the audio control
/// (0x80) in byte 0, the speaker's volume (byte 5), and the output path
/// (bits 4-5 of byte 7): 3, the right channel on the speaker.
const ENABLE_SPEAKER_VOLUME: u8 = 0x20;
const ENABLE_AUDIO_CONTROL: u8 = 0x80;
const ENABLE_AUDIO_CONTROL2: u8 = 0x80;
const SPEAKER_VOLUME: u8 = 0x64;
const PATH_SPEAKER: u8 = 0x30;
const SPEAKER_PREAMP: u8 = 0x02;
const AUDIO_CONTROL2: usize = 37;

/// Bluetooth DualSense Opus speaker framing (`0x35`, 142-byte report with IEEE CRC-32;
/// `W20E-1`, clean-room protocol layout matching report `0x32` header/CRC structure).
pub(super) const BT_SPEAKER_REPORT_ID: u8 = 0x35;
pub(super) const BT_SPEAKER_REPORT_LEN: usize = 142;
pub(super) const BT_SPEAKER_MAX_OPUS: usize = 120;
const BT_SPEAKER_CRC_AT: usize = BT_SPEAKER_REPORT_LEN - 4;
/// Offset in the 47-byte `DS5EffectsState_t` block for immediate lightbar LED enable (`0x02`,
/// 0-enum mode so Bluetooth lightbar updates apply without overwriting player LEDs).
pub(super) const BT_LED_ENABLE_OFFSET: usize = 41;
pub(super) const BT_LED_ENABLE_IMMEDIATE: u8 = 0x02;

/// Frames an encoded Opus speaker packet into a 142-byte Bluetooth DualSense `0x35`
/// output report (`seq` 4-bit sequence, `counter` packet counter, IEEE CRC-32 seeded
/// with `0xA2`). Returns `None` if `opus_payload` is empty or exceeds [`BT_SPEAKER_MAX_OPUS`].
#[allow(dead_code)]
pub(super) fn bt_speaker_opus_0x35_frame(
    seq: u8,
    counter: u8,
    opus_payload: &[u8],
) -> Option<[u8; BT_SPEAKER_REPORT_LEN]> {
    if opus_payload.is_empty() || opus_payload.len() > BT_SPEAKER_MAX_OPUS {
        return None;
    }
    let mut r = [0u8; BT_SPEAKER_REPORT_LEN];
    r[0] = BT_SPEAKER_REPORT_ID;
    r[1] = (seq & 0x0f) << 4;
    // Packet 0x11 (sized, 7 bytes): audio path enabled, speaker preamp active.
    r[2] = 0x80 | 0x11;
    r[3] = 7;
    r[4] = 0xfe;
    r[9] = SPEAKER_PREAMP;
    r[10] = counter;
    // Packet 0x15 (sized Opus speaker payload).
    r[11] = 0x80 | 0x15;
    r[12] = opus_payload.len() as u8;
    r[13..13 + opus_payload.len()].copy_from_slice(opus_payload);
    let crc = super::crc32(&[&[0xa2], &r[..BT_SPEAKER_CRC_AT]]);
    r[BT_SPEAKER_CRC_AT..].copy_from_slice(&crc.to_le_bytes());
    Some(r)
}

/// Bluetooth DualSense Opus speaker framing (`0x36`, 200 B CBR 48 kHz Opus payload,
/// IEEE CRC-32 seeded with `0xA2`; `W23A-12(d)` / `Q-0.3`).
pub(super) const BT_SPEAKER_0X36_REPORT_ID: u8 = 0x36;
pub(super) const BT_SPEAKER_0X36_OPUS_BYTES: usize = 200;
pub(super) const BT_SPEAKER_0X36_REPORT_LEN: usize = 262;
const BT_SPEAKER_0X36_CRC_AT: usize = BT_SPEAKER_0X36_REPORT_LEN - 4;
/// 48 kHz mono 20 ms Opus frame size for CBR 200 B (`80 kbps`) speaker packets.
pub(super) const BT_SPEAKER_OPUS_FRAME_SAMPLES: usize = 960;

/// Encodes one mono 48 kHz PCM frame (`960` samples = 20 ms) into a fixed 200-byte CBR Opus
/// payload using `opus_pure::OpusEncoder`, zero-padding shorter packets or rejecting oversized output.
pub(super) fn encode_bt_speaker_opus_200b(
    encoder: &mut opus_pure::OpusEncoder,
    pcm_mono: &[f32; BT_SPEAKER_OPUS_FRAME_SAMPLES],
) -> Option<[u8; BT_SPEAKER_0X36_OPUS_BYTES]> {
    let mut raw = [0u8; BT_SPEAKER_0X36_OPUS_BYTES];
    let written = encoder.encode(pcm_mono, BT_SPEAKER_OPUS_FRAME_SAMPLES, &mut raw).ok()?;
    if written == 0 || written > BT_SPEAKER_0X36_OPUS_BYTES {
        return None;
    }
    Some(raw)
}

/// Frames a 200-byte CBR 48 kHz Opus speaker packet into a Bluetooth DualSense HID `0x36`
/// output report with 4-bit sequence, packet counter, and IEEE CRC-32 seeded with `0xA2`.
pub(super) fn bt_speaker_opus_0x36_frame(
    seq: u8,
    counter: u8,
    opus_cbr_200: &[u8; BT_SPEAKER_0X36_OPUS_BYTES],
) -> [u8; BT_SPEAKER_0X36_REPORT_LEN] {
    let mut r = [0u8; BT_SPEAKER_0X36_REPORT_LEN];
    r[0] = BT_SPEAKER_0X36_REPORT_ID;
    r[1] = (seq & 0x0f) << 4;
    // Packet 0x11 (sized, 7 bytes): audio path enabled, speaker preamp active.
    r[2] = 0x80 | 0x11;
    r[3] = 7;
    r[4] = 0xfe;
    r[9] = SPEAKER_PREAMP;
    r[10] = counter;
    // Packet 0x16 (sized 200 B CBR Opus speaker payload).
    r[11] = 0x80 | 0x16;
    r[12] = BT_SPEAKER_0X36_OPUS_BYTES as u8;
    r[13..13 + BT_SPEAKER_0X36_OPUS_BYTES].copy_from_slice(opus_cbr_200);
    let crc = super::crc32(&[&[0xa2], &r[..BT_SPEAKER_0X36_CRC_AT]]);
    r[BT_SPEAKER_0X36_CRC_AT..].copy_from_slice(&crc.to_le_bytes());
    r
}

/// Drains one 20 ms mono 48 kHz speaker frame (`960` samples) when available, encodes it into a
/// 200-byte CBR Opus packet, frames it as Bluetooth DualSense HID report `0x36`, and sends it via `send`.
/// Returns `true` if a `0x36` packet was transmitted (`Q-0.3`).
pub(super) fn bt_speaker_send_tick(
    encoder: &mut opus_pure::OpusEncoder,
    pcm: &mut [f32; BT_SPEAKER_OPUS_FRAME_SAMPLES],
    seq: &mut u8,
    counter: &mut u8,
    send: impl FnOnce(&[u8; BT_SPEAKER_0X36_REPORT_LEN]) -> bool,
) -> bool {
    if queued() < BT_SPEAKER_OPUS_FRAME_SAMPLES {
        return false;
    }
    let drained = drain_into(pcm);
    if drained == 0 {
        return false;
    }
    if drained < BT_SPEAKER_OPUS_FRAME_SAMPLES {
        pcm[drained..].fill(0.0);
    }
    let Some(opus_payload) = encode_bt_speaker_opus_200b(encoder, pcm) else {
        return false;
    };
    let frame = bt_speaker_opus_0x36_frame(*seq, *counter, &opus_payload);
    if !send(&frame) {
        return false;
    }
    *seq = seq.wrapping_add(1) & 0x0f;
    *counter = counter.wrapping_add(1);
    stats::PLAYED.fetch_add(drained as u64, Ordering::Relaxed);
    true
}

/// Applies 0-enum LED enable flag on Bluetooth `0x31` effect blocks whenever the
/// lightbar update flag (`block[1] & 0x04`) is set, leaving player LED bits untouched.
pub(super) fn apply_bt_zero_enum_led(block: &mut [u8]) {
    if block.len() >= super::EFFECTS && (block[1] & 0x04) != 0 {
        block[BT_LED_ENABLE_OFFSET] = BT_LED_ENABLE_IMMEDIATE;
    }
}

/// Police-radio emitter route-6 hooks (`LARP_DS_POLICE_RADIO`, default ON;
/// adapted from `57-larp-more-better` `af6892c`).
const RADIO_GROUP_STORE_BYTES: [u8; 9] = [0x66, 0x41, 0x89, 0x84, 0x24, 0x82, 0x03, 0x00, 0x00];
const RADIO_ROUTE_STORE: [u8; 9] = [0x41, 0xc6, 0x84, 0x24, 0x94, 0x03, 0x00, 0x00, 0x06];
const RADIO_UPDATE_PROLOGUE: [u8; 19] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x08,
    0x04, 0x00, 0x00,
];
const RADIO_SOUND_B: usize = 0x18;
const SOUND_OF_HANDLE_PROLOGUE: [u8; 5] = [0x44, 0x0f, 0xb6, 0x41, 0x06];
const SOUND_STOP_PROLOGUE: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const SOUND_STOP_HASH: u32 = 0x7585_d45d;
const RADIO_SEEN_MAX: usize = 64;

static BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// `Pad`: the group and its index (-1 until made).
static GROUP: AtomicUsize = AtomicUsize::new(0);
static GROUP_ID: AtomicI32 = AtomicI32::new(-1);
/// Address of the mirrored `AtomicI32` inside the `.pdata` selector-6 stub's data page.
static GROUP_ID_SLOT: AtomicUsize = AtomicUsize::new(0);
/// Read by the fallback's stub: 1 while selector 6 goes to `Pad`; and
/// whether it ever did.
static ROUTED: AtomicU32 = AtomicU32::new(0);
static EVER: AtomicBool = AtomicBool::new(false);
/// The selector's group lookup & send addresses in the image.
static LOOKUP_AT: AtomicUsize = AtomicUsize::new(0);
static SEND_AT: AtomicUsize = AtomicUsize::new(0);
static PAN_SEND_AT: AtomicUsize = AtomicUsize::new(0);
/// The television's group for the voice being routed to `Pad` (-1: none),
/// set by [`group_for`] just before [`selector_6_inner`] reads
/// it in the same routing call.
static TV_GROUP: AtomicI32 = AtomicI32::new(-1);
/// Linear gain applied to `Pad` speaker samples (`LARP_DS_SPEAKER_GAIN_DB`, default `0.0` dB).
static SPEAKER_GAIN: AtomicU32 = AtomicU32::new(0x3f80_0000);
/// 1 while the TV/main output send in [`selector_6`] should also run (fail closed = 1).
static TV_SEND_ON: AtomicU32 = AtomicU32::new(1);
/// Whether police radio routing is enabled and currently active (`RADIO_ROUTED` read by stub).
static RADIO_ENABLED: AtomicBool = AtomicBool::new(false);
static RADIO_ROUTED: AtomicU32 = AtomicU32::new(0);
static RADIO_GEN: AtomicU32 = AtomicU32::new(0);
static RADIO_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static RADIO_SEEN: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());
/// The group's samples from the mixer to the player.
static RING: Mutex<VecDeque<f32>> = Mutex::new(VecDeque::new());

/// Speaker output routing mode (`LARP_DS_SPEAKER_ROUTE`, `W19A-4` / `W19Q-1C`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpeakerRoute {
    ControllerOnly,
    Both,
    MainOnly,
}

pub(super) fn parse_speaker_route(speaker_enabled: bool, raw: Option<&str>) -> SpeakerRoute {
    if !speaker_enabled {
        return SpeakerRoute::MainOnly;
    }
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("controller" | "controller_only" | "pad" | "pad_only") => SpeakerRoute::ControllerOnly,
        Some("main" | "main_only" | "tv" | "off" | "0") => SpeakerRoute::MainOnly,
        _ => SpeakerRoute::Both,
    }
}

fn speaker_route() -> SpeakerRoute {
    parse_speaker_route(
        enabled(),
        std::env::var("LARP_DS_SPEAKER_ROUTE").ok().as_deref(),
    )
}

/// Parses DualSense 3.5 mm headphone jack presence from a raw HID input report:
/// USB report `0x01` stores `status[0]` at byte 54; Bluetooth report `0x31` stores it
/// at byte 55. Bit `0x01` indicates 3.5 mm headphones plugged in.
#[allow(dead_code)]
pub(super) fn parse_ds5_jack_plugged(report: &[u8], bluetooth: bool) -> Option<bool> {
    let idx = if bluetooth { 55 } else { 54 };
    report.get(idx).map(|&b| b & 0x01 != 0)
}

/// Hardware-ID-bound speaker owner state (`W19A-4`, concept from `01-vodka d958b287`).
/// Fails closed to main WASAPI output when the device is unknown, when multiple wired
/// DualSense pads make audio binding ambiguous, or when 3.5 mm headphones are plugged in.
struct Owner {
    device_id: Option<String>,
    usb_pad_count: usize,
    headphones_plugged: Option<bool>,
    path_confirmed: bool,
    requested: bool,
}

impl Owner {
    const fn none() -> Self {
        Self {
            device_id: None,
            usb_pad_count: 0,
            headphones_plugged: None,
            path_confirmed: false,
            requested: false,
        }
    }

    fn effective_routing(&self, route: SpeakerRoute) -> (bool, bool) {
        let single_bound = self.device_id.is_some() && self.usb_pad_count == 1;
        let hp_muted = self.headphones_plugged == Some(true);
        if route == SpeakerRoute::MainOnly || !single_bound || hp_muted {
            return (false, true);
        }
        let speaker_on = self.requested;
        let skip_main = route == SpeakerRoute::ControllerOnly
            && speaker_on
            && self.path_confirmed
            && self.headphones_plugged == Some(false);
        (speaker_on, !skip_main)
    }
}

static OWNER: Mutex<Owner> = Mutex::new(Owner::none());

#[allow(dead_code)]
pub(super) fn bind_owner(device_id: Option<String>, usb_pad_count: usize) {
    let mut owner = lock(&OWNER);
    if owner.device_id != device_id || owner.usb_pad_count != usb_pad_count {
        *owner = Owner {
            device_id,
            usb_pad_count,
            headphones_plugged: None,
            path_confirmed: false,
            requested: owner.requested,
        };
        let (speaker_on, tv_on) = owner.effective_routing(speaker_route());
        TV_SEND_ON.store(u32::from(tv_on), Ordering::Release);
        ROUTED.store(u32::from(speaker_on), Ordering::Release);
    }
}

#[allow(dead_code)]
pub(super) fn set_headphones(device_id: &str, plugged: bool) {
    let mut owner = lock(&OWNER);
    if owner.device_id.as_deref() == Some(device_id) && owner.headphones_plugged != Some(plugged) {
        owner.headphones_plugged = Some(plugged);
        let (speaker_on, tv_on) = owner.effective_routing(speaker_route());
        TV_SEND_ON.store(u32::from(tv_on), Ordering::Release);
        ROUTED.store(u32::from(speaker_on), Ordering::Release);
        tracing::info!(
            plugged,
            speaker_on,
            tv_on,
            "DualSense: speaker: 3.5mm headphone jack state changed"
        );
    }
}

#[allow(dead_code)]
pub(super) fn set_path_confirmed(device_id: &str, confirmed: bool) {
    let mut owner = lock(&OWNER);
    if owner.device_id.as_deref() == Some(device_id) && owner.path_confirmed != confirmed {
        owner.path_confirmed = confirmed;
        let (speaker_on, tv_on) = owner.effective_routing(speaker_route());
        TV_SEND_ON.store(u32::from(tv_on), Ordering::Release);
        ROUTED.store(u32::from(speaker_on), Ordering::Release);
    }
}

fn count_wired_dualsense_pads() -> (usize, Option<String>) {
    let mut ids = Vec::new();
    for p in super::super::hidwatch::paths(std::time::Duration::from_secs(1)).iter() {
        let lower = String::from_utf16_lossy(p).to_ascii_lowercase();
        if !lower.contains("{00001124-")
            && super::super::playstation::in_path(&lower)
                == Some(super::super::playstation::Sony::DualSense)
        {
            let parts: Vec<&str> = lower.split('#').collect();
            let base = parts.get(1).copied().unwrap_or(&lower).split("&mi_").next().unwrap_or(&lower);
            let inst = parts
                .get(2)
                .copied()
                .map(|s| s.rsplit_once('&').map_or(s, |(stem, _)| stem))
                .unwrap_or("");
            let id = if inst.is_empty() { base.to_owned() } else { format!("{base}#{inst}") };
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    let count = ids.len();
    let single = if count == 1 { ids.pop() } else { None };
    (count, single)
}

fn off_word(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
}

fn on_word(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
}

/// `LARP_DS_SPEAKER` defaults **OFF** (`W22E-4`, `20-tequila d598e58d`); set `1`/`on`/`true` to enable.
fn enabled_from_env(raw: Option<&str>) -> bool {
    raw.is_some_and(on_word)
}

pub(super) fn enabled() -> bool {
    enabled_from_env(std::env::var("LARP_DS_SPEAKER").ok().as_deref())
}

/// `LARP_DS_POLICE_RADIO=0` leaves police radio on the main TV output.
fn police_radio_wanted() -> bool {
    std::env::var("LARP_DS_POLICE_RADIO").map_or(true, |v| !off_word(&v))
}

fn speaker_gain_from_text(raw: Option<&str>) -> f32 {
    let db = raw
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|db| db.is_finite())
        .map(|db| db.clamp(-24.0, 24.0))
        .unwrap_or(0.0);
    10f32.powf(db / 20.0)
}



/// Places the hooks.
///
/// # Safety
/// The image of `crate::mouselook::BUILD` is mapped at `base` and no title
/// code runs yet.
pub(super) unsafe fn install(base: usize) -> Result<(), String> {
    if !enabled() {
        return Err("off (default OFF; set LARP_DS_SPEAKER=1 to enable); selector 6 stays on the television".into());
    }
    // All or none: every site is compared before any is written.
    let sites: [(usize, &[u8]); 6] = [
        (MAKERS_CALL, &MAKERS_CALL_BYTES),
        (FALLBACK, &FALLBACK_BYTES),
        (LOOKUP_CALL, &LOOKUP_CALL_BYTES),
        (SELECTOR_6, &SELECTOR_6_BYTES),
        (SEND, &SEND_ENTRY),
        (PAN_SEND, &PAN_SEND_ENTRY),
    ];
    for (rva, bytes) in sites {
        // SAFETY: the caller's; mapped code.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes {
            return Err(format!("title+{rva:#x} is not the expected code"));
        }
    }
    BASE.store(base, Ordering::Release);
    LOOKUP_AT.store(rvadb::resolve_rva(base, LOOKUP), Ordering::Release);
    SEND_AT.store(rvadb::resolve_rva(base, SEND), Ordering::Release);
    PAN_SEND_AT.store(rvadb::resolve_rva(base, PAN_SEND), Ordering::Release);
    let (selector_6_addr, group_id_slot) = emit_selector_6_stub(
        rvadb::resolve_rva(base, SELECTOR_6),
        selector_6_inner as *const () as usize,
        rvadb::resolve_rva(base, SELECTOR_6_CASE),
    )?;
    GROUP_ID_SLOT.store(group_id_slot, Ordering::Release);
    lock(&RING).reserve(BACKLOG);
    // SAFETY: the caller's; each site was compared above.
    unsafe {
        larp_loader::call_site(
            rvadb::resolve_rva(base, MAKERS_CALL),
            &MAKERS_CALL_BYTES,
            make_groups as *const () as usize,
        )
        .map_err(|e| format!("the group makers: {e}"))?;
        larp_loader::call_stub(
            rvadb::resolve_rva(base, FALLBACK),
            &FALLBACK_BYTES,
            &fallback_stub(),
        )
        .map_err(|e| format!("the routing's fallback: {e}"))?;
        larp_loader::call_site(
            rvadb::resolve_rva(base, LOOKUP_CALL),
            &LOOKUP_CALL_BYTES,
            group_for as *const () as usize,
        )
        .map_err(|e| format!("the group lookup: {e}"))?;
        jump_site_local(
            rvadb::resolve_rva(base, SELECTOR_6),
            &SELECTOR_6_BYTES,
            selector_6_addr,
        )
        .map_err(|e| format!("the selector-6 case: {e}"))?;
    }
    let gain = speaker_gain_from_text(std::env::var("LARP_DS_SPEAKER_GAIN_DB").ok().as_deref());
    SPEAKER_GAIN.store(gain.to_bits(), Ordering::Relaxed);
    INSTALLED.store(true, Ordering::Release);
    if police_radio_wanted() {
        let radio_sites: [(usize, &[u8]); 4] = [
            (RADIO_GROUP_STORE, &RADIO_GROUP_STORE_BYTES),
            (RADIO_UPDATE, &RADIO_UPDATE_PROLOGUE),
            (SOUND_OF_HANDLE, &SOUND_OF_HANDLE_PROLOGUE),
            (SOUND_STOP, &SOUND_STOP_PROLOGUE),
        ];
        // SAFETY: caller guarantees mapped build 1.0.2.1 image before title threads run.
        let radio_match = radio_sites.iter().all(|&(rva, bytes)| unsafe {
            std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) == bytes
        });
        if radio_match {
            // SAFETY: verified sites; `RADIO_UPDATE_PROLOGUE` has only pushes and `sub rsp, 0x408`.
            let hooked = unsafe {
                larp_loader::detour(
                    base + RADIO_UPDATE,
                    &RADIO_UPDATE_PROLOGUE,
                    &[],
                    radio_update as *const () as usize,
                    &RADIO_ORIGINAL,
                )
                .and_then(|()| {
                    larp_loader::call_stub(
                        base + RADIO_GROUP_STORE,
                        &RADIO_GROUP_STORE_BYTES,
                        &radio_store_stub(),
                    )
                })
            };
            match hooked {
                Ok(()) => RADIO_ENABLED.store(true, Ordering::Release),
                Err(e) => tracing::warn!(error = %e, "DualSense: speaker: police radio hook skipped"),
            }
        } else {
            tracing::debug!("DualSense: speaker: police radio hook sites differ; skipping");
        }
    }
    Ok(())
}

/// Local equivalent of `larp_loader::jump_site`: aims a 6-byte conditional
/// jump (`0F 8x disp32`) at `hook`, routing through a nearby 14-byte relay
/// when `hook` is outside ±2 GiB.
///
/// # Safety
/// `target` is mapped code whose 6 bytes equal `old`, `hook` lives for the
/// process, and no title thread is executing `target`.
unsafe fn jump_site_local(target: usize, old: &[u8; 6], hook: usize) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if old[0] != 0x0F || old[1] & 0xF0 != 0x80 {
        return Err(format!("not a 6-byte jcc at {target:#x}"));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, 6) } != old {
        return Err(format!("unexpected bytes at {target:#x}"));
    }
    let aim = |to: usize| i32::try_from(to as i64 - (target + 6) as i64).ok();
    let disp = if let Some(direct) = aim(hook) {
        direct
    } else {
        // Allocate a 14-byte absolute jump relay within ±2 GiB of `target`.
        let mut relay = larp_loader::alloc_from_stub_slab(16, 16)
            .filter(|&addr| aim(addr).is_some());
        if relay.is_none() {
            const STEP: usize = 64 * 1024;
            const MAX_DIST: usize = 0x7000_0000;
            let base_aligned = target & !(STEP - 1);
            let mut off = STEP;
            while off < MAX_DIST {
                for cand in [base_aligned.wrapping_add(off), base_aligned.wrapping_sub(off)] {
                    if cand < 0x1_0000 || aim(cand).is_none() {
                        continue;
                    }
                    // SAFETY: probing an unused 64 KiB region near `target` for a relay page.
                    let p = unsafe {
                        VirtualAlloc(
                            cand as *const _,
                            4096,
                            MEM_RESERVE | MEM_COMMIT,
                            PAGE_EXECUTE_READWRITE,
                        )
                    };
                    if !p.is_null() {
                        let addr = p as usize;
                        if aim(addr).is_some() {
                            relay = Some(addr);
                            break;
                        }
                    }
                }
                if relay.is_some() {
                    break;
                }
                off += STEP;
            }
        }
        let relay = relay.ok_or_else(|| format!("no ±2 GiB relay slot near {target:#x}"))?;
        let mut stub = [0u8; 14];
        stub[..6].copy_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        stub[6..14].copy_from_slice(&(hook as u64).to_le_bytes());
        // SAFETY: freshly allocated RWX relay slot.
        unsafe {
            std::ptr::copy_nonoverlapping(stub.as_ptr(), relay as *mut u8, stub.len());
            FlushInstructionCache(GetCurrentProcess(), relay as *const _, stub.len());
        }
        aim(relay).ok_or_else(|| format!("relay out of reach at {relay:#x}"))?
    };
    let mut new = *old;
    new[2..].copy_from_slice(&disp.to_le_bytes());
    // SAFETY: verified site and displacement.
    unsafe { larp_loader::patch(target, old, &new) }.map_err(|e| e.to_string())
}

/// In place of `mov edi, 2`: 6 (the voice's own selector) while selector 6
/// goes to `Pad`, else 2; every other register and the flags as they were.
fn fallback_stub() -> Vec<u8> {
    let mut code = vec![0x50, 0x9c]; // push rax; pushfq
    code.extend_from_slice(&[0x48, 0xb8]); // mov rax, &ROUTED
    code.extend_from_slice(&(&ROUTED as *const AtomicU32 as u64).to_le_bytes());
    code.extend_from_slice(&[0x83, 0x38, 0x00]); // cmp dword [rax], 0
    code.extend_from_slice(&[0xbf, 0x02, 0x00, 0x00, 0x00]); // mov edi, 2
    code.extend_from_slice(&[0x74, 0x05]); // je +5
    code.extend_from_slice(&[0xbf, 0x06, 0x00, 0x00, 0x00]); // mov edi, 6
    code.extend_from_slice(&[0x9d, 0x58, 0xc3]); // popfq; pop rax; ret
    code
}

/// In place of the call to `PadHaptics`' maker: `Pad` first, as the PS5
/// makes it (`0x2ddb4c0`: one channel, then registered), then `PadHaptics`.
extern "system" fn make_groups() {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: the title's mix manager, during its audio set-up, on its
    // thread; its maker and registration with the PS5's arguments.
    unsafe {
        let manager = *((base + MANAGER) as *const usize);
        if manager != 0 {
            let room = *((manager + GROUP_ROOM) as *const u32);
            let made = *((manager + GROUP_COUNT) as *const u32);
            let registered = *((manager + REGISTERED) as *const u32);
            if made < room && registered < REGISTER_ROOM {
                let make: extern "system" fn(usize, *const u8, u32, u8, u8, i32) -> usize =
                    std::mem::transmute(base + MAKE_GROUP);
                let register: extern "system" fn(usize, usize) = std::mem::transmute(base + REGISTER_GROUP);
                let group = make(manager, c"Pad".as_ptr().cast(), 1, 1, 0, -1);
                let groups = *((manager + GROUPS) as *const usize);
                if let Some(id) = index(group, groups) {
                    register(manager, group);
                    GROUP.store(group, Ordering::Release);
                    GROUP_ID.store(id, Ordering::Release);
                    let slot = GROUP_ID_SLOT.load(Ordering::Acquire);
                    if slot != 0 {
                        // SAFETY: 4-byte-aligned `AtomicI32` slot inside the stub's data page.
                        (*(slot as *const AtomicI32)).store(id, Ordering::Release);
                    }
                    tracing::info!(group = id, "DualSense: speaker: the PS5's Pad group made");
                }
            } else {
                tracing::warn!(made, room, registered, "DualSense: speaker: no room for the Pad group; selector 6 stays on the television");
            }
        }
        let original: extern "system" fn() = std::mem::transmute(base + PAD_HAPTICS_MAKER);
        original();
    }
}

/// A group's index among the manager's groups (`RVA 0x04ee_f150`).
fn index(group: usize, groups: usize) -> Option<i32> {
    let offset = group.checked_sub(groups).filter(|_| groups != 0)?;
    (offset % GROUP_SIZE == 0).then(|| i32::try_from(offset / GROUP_SIZE).ok()).flatten()
}

/// In place of the routing's call to the selector's group lookup: `Pad` for
/// selector 6 while it is routed there, as the PS5's tables give it.
extern "system" fn group_for(engine: usize, selector: u32, flag: u8) -> i32 {
    // SAFETY: the lookup as it was, with its arguments.
    let original: extern "system" fn(usize, u32, u8) -> i32 =
        unsafe { std::mem::transmute(LOOKUP_AT.load(Ordering::Relaxed)) };
    let id = GROUP_ID.load(Ordering::Relaxed);
    if selector == 6 && id >= 0 && ROUTED.load(Ordering::Relaxed) != 0 {
        // The television's group as the voice would have it without the
        // speaker (selector 2, the fallback's), for its second send.
        TV_GROUP.store(original(engine, 2, flag), Ordering::Relaxed);
        return id;
    }
    original(engine, selector, flag)
}

/// Rust body invoked by the `.pdata`-registered selector-6 stub when `r15d == Pad`:
/// emits the PS5's mono `SEND(Pad, 2 * gain, sends, 0)` and (when active) the
/// television's `PAN_SEND(TV, gain, pan, sends)`.
extern "system" fn selector_6_inner(group: i32, gain: f32, sends: usize, pan: usize) {
    // SAFETY: `SEND_AT` and `PAN_SEND_AT` were byte-verified before installing
    // the selector-6 jump; `sends` (rdi) and `pan` (routing frame +0x50) are
    // live for this routing call on the title's mixer thread.
    unsafe {
        let send: extern "system" fn(i32, f32, usize, u32) =
            std::mem::transmute(SEND_AT.load(Ordering::Relaxed));
        send(group, gain + gain, sends, 0);
        let tv = TV_GROUP.load(Ordering::Relaxed);
        if tv != -1 && TV_SEND_ON.load(Ordering::Relaxed) != 0 {
            let pan_send: extern "system" fn(i32, f32, usize, usize) =
                std::mem::transmute(PAN_SEND_AT.load(Ordering::Relaxed));
            pan_send(tv, gain, pan, sends);
        }
    }
}

/// Emits a `.pdata`-registered mid-function stub for the routing's selector-6
/// `je` (`owner_site`), chaining `UNW_FLAG_CHAININFO` to the owning routing
/// function when mapped inside `+2 GiB` above the title image.
///
/// Fast path (`r15d != Pad`): touches zero GPRs/XMMs and jumps directly to
/// `case_addr`. Active `Pad` path: reserves `0x20` shadow space (keeping the
/// routing frame's 16-byte stack alignment), calls `inner_fn(r15d, xmm6, rdi,
/// orig_rsp + 0x50)`, restores `rsp`, and jumps to `case_addr`.
/// Returns `(stub_addr, group_id_slot_addr)`.
fn emit_selector_6_stub(
    owner_site: usize,
    inner_fn: usize,
    case_addr: usize,
) -> Result<(usize, usize), String> {
    use crate::modules::waits::pdata_stub;

    let body_unwind = pdata_stub::alloc_small_unwind(4, 0x20);
    pdata_stub::emit_midfunc_chained(
        owner_site,
        24,
        |code_addr, data_addr| {
            // SAFETY: freshly carved 24-byte 8-byte-aligned slot in writable data page.
            unsafe {
                (data_addr as *mut AtomicI32).write(AtomicI32::new(-1));
                ((data_addr + 8) as *mut u64).write(inner_fn as u64);
                ((data_addr + 16) as *mut u64).write(case_addr as u64);
            }
            let mut c = Vec::with_capacity(46);
            // [0..9): zero-clobber fast check (`rsp` unchanged)
            let disp_id = i32::try_from(data_addr as i64 - (code_addr + 7) as i64)
                .expect("slab disp32");
            c.extend_from_slice(&[0x44, 0x3B, 0x3D]); // cmp r15d, dword ptr [rip + slot_id]
            c.extend_from_slice(&disp_id.to_le_bytes());
            c.extend_from_slice(&[0x75, 0x1E]); // jne exit_case (+30 -> 39)
            debug_assert_eq!(c.len(), 9);
            // [9..39): `sub rsp, 0x20` shadow frame active
            c.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 0x20
            c.extend_from_slice(&[0x44, 0x89, 0xF9]); // mov ecx, r15d
            c.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xCE]); // vmovaps xmm1, xmm6
            c.extend_from_slice(&[0x49, 0x89, 0xF8]); // mov r8, rdi
            c.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x70]); // lea r9, [rsp + 0x70]
            let disp_inner =
                i32::try_from((data_addr + 8) as i64 - (code_addr + c.len() + 6) as i64)
                    .expect("slab disp32");
            c.extend_from_slice(&[0xFF, 0x15]); // call qword ptr [rip + slot_inner]
            c.extend_from_slice(&disp_inner.to_le_bytes());
            c.push(0x90); // nop (prevents epilog classification on call return address)
            c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 0x20
            debug_assert_eq!(c.len(), 39);
            // [39..46): `rsp` restored; `3E` prefix avoids tail-call epilog mis-unwind
            let disp_case =
                i32::try_from((data_addr + 16) as i64 - (code_addr + c.len() + 7) as i64)
                    .expect("slab disp32");
            c.extend_from_slice(&[0x3E, 0xFF, 0x25]); // ds: jmp qword ptr [rip + slot_case]
            c.extend_from_slice(&disp_case.to_le_bytes());
            debug_assert_eq!(c.len(), 46);
            debug_assert!(larp_loader::whole_instructions(&c));
            c
        },
        &[
            (0, 9, &pdata_stub::LEAF_UNWIND_INFO),
            (9, 39, &body_unwind),
            (39, 46, &pdata_stub::LEAF_UNWIND_INFO),
        ],
    )
    .map_err(str::to_string)
}

/// Runs the displaced police-radio group store and, while `RADIO_ROUTED != 0`,
/// sets its output selector to 6 (`Pad`) without clobbering registers or flags.
fn radio_store_stub() -> Vec<u8> {
    let mut code = Vec::with_capacity(48);
    code.extend_from_slice(&RADIO_GROUP_STORE_BYTES);
    code.extend_from_slice(&[0x50, 0x9c]); // push rax; pushfq
    code.extend_from_slice(&[0x48, 0xb8]); // mov rax, &RADIO_ROUTED
    code.extend_from_slice(&(&RADIO_ROUTED as *const AtomicU32 as u64).to_le_bytes());
    code.extend_from_slice(&[0x83, 0x38, 0x00]); // cmp dword [rax], 0
    code.extend_from_slice(&[0x74, RADIO_ROUTE_STORE.len() as u8]); // je skip
    code.extend_from_slice(&RADIO_ROUTE_STORE); // mov byte [r12 + 0x394], 6
    code.extend_from_slice(&[0x9d, 0x58, 0xc3]); // popfq; pop rax; ret
    code
}

fn radio_needs_restart(seen: &mut Vec<(usize, u32)>, emitter: usize, generation: u32) -> bool {
    if generation == 0 {
        return false;
    }
    if let Some(entry) = seen.iter_mut().find(|(e, _)| *e == emitter) {
        if entry.1 == generation {
            return false;
        }
        entry.1 = generation;
        return true;
    }
    if seen.len() >= RADIO_SEEN_MAX {
        seen.remove(0);
    }
    seen.push((emitter, generation));
    true
}

extern "system" fn radio_update(emitter: usize, a: usize, b: usize, c: usize) -> usize {
    let generation = RADIO_GEN.load(Ordering::Relaxed);
    let restart = emitter != 0 && radio_needs_restart(&mut lock(&RADIO_SEEN), emitter, generation);
    let base = BASE.load(Ordering::Acquire);
    if restart && base != 0 {
        // SAFETY: verified `SOUND_OF_HANDLE` and `SOUND_STOP` prologues in build 1.0.2.1.
        unsafe {
            let sound_of: extern "system" fn(usize) -> usize = std::mem::transmute(base + SOUND_OF_HANDLE);
            let stop: extern "system" fn(usize, u8, u32) = std::mem::transmute(base + SOUND_STOP);
            let sound = sound_of(emitter + RADIO_SOUND_B);
            if sound != 0 {
                stop(sound, 1, SOUND_STOP_HASH);
            }
        }
    }
    // SAFETY: trampoline populated by `larp_loader::detour` before enabling the hook.
    let original: extern "system" fn(usize, usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(RADIO_ORIGINAL.load(Ordering::Acquire)) };
    original(emitter, a, b, c)
}

/// Whether selector 6 goes to `Pad` now, and the report's audio fields: set
/// by the player while it plays the pad's USB audio (the speaker's channel),
/// cleared when it stops, failing closed to main output on unknown devices,
/// ambiguous 2+ wired pads, `LARP_DS_SPEAKER_ROUTE=main_only`, or plugged-in
/// 3.5 mm headphones.
pub(super) fn route(on: bool) {
    let route_mode = speaker_route();
    let (usb_count, single_id) = if on { count_wired_dualsense_pads() } else { (0, None) };
    let (effective_on, tv_on) = {
        let mut owner = lock(&OWNER);
        owner.requested = on && INSTALLED.load(Ordering::Acquire) && GROUP_ID.load(Ordering::Acquire) >= 0;
        if on {
            if usb_count > 1 {
                tracing::warn!(
                    usb_count,
                    "DualSense: speaker: multiple wired pads detected; failing closed to main output"
                );
            }
            if owner.device_id != single_id || owner.usb_pad_count != usb_count {
                owner.device_id = single_id;
                owner.usb_pad_count = usb_count;
                owner.headphones_plugged = None;
                owner.path_confirmed = false;
            }
        } else {
            *owner = Owner::none();
        }
        owner.effective_routing(route_mode)
    };
    TV_SEND_ON.store(u32::from(tv_on), Ordering::Release);
    if ROUTED.swap(u32::from(effective_on), Ordering::AcqRel) != u32::from(effective_on) {
        let radio = u32::from(effective_on && RADIO_ENABLED.load(Ordering::Acquire));
        if RADIO_ROUTED.swap(radio, Ordering::AcqRel) != radio {
            RADIO_GEN.fetch_add(1, Ordering::Relaxed);
        }
        if effective_on {
            EVER.store(true, Ordering::Relaxed);
            tracing::info!(
                ?route_mode,
                tv_on,
                "DualSense: speaker: selector 6 bound to single wired pad"
            );
        } else {
            lock(&RING).clear();
        }
    }
}

/// Whether the speaker is playing (the report then carries its fields).
pub(super) fn routed() -> bool {
    ROUTED.load(Ordering::Relaxed) != 0
}

/// What the report says of the pad's audio.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Audio {
    /// Nothing: the pad's audio as it is.
    Untouched,
    /// The speaker's volume, and the output path to the speaker.
    Speaker,
    /// The output path back to the pad's own (headphones), once the speaker
    /// is done with.
    Restored,
}

/// The report's audio for now, after `before`: the speaker while it plays,
/// its path given back once when it stops (or on the way out, `ending`, if
/// it ever played), and otherwise nothing.
pub(super) fn audio(before: Audio, ending: bool) -> Audio {
    if !ending && routed() {
        Audio::Speaker
    } else if before == Audio::Speaker || ending && EVER.load(Ordering::Relaxed) {
        Audio::Restored
    } else {
        Audio::Untouched
    }
}

/// The report's audio fields for `audio`.
pub(super) fn set_report(e: &mut [u8], audio: Audio) {
    match audio {
        Audio::Untouched => {}
        Audio::Speaker => {
            e[0] |= ENABLE_AUDIO_CONTROL | ENABLE_SPEAKER_VOLUME;
            e[5] = SPEAKER_VOLUME;
            e[7] = (e[7] & !0x30) | PATH_SPEAKER;
            if e.len() > AUDIO_CONTROL2 {
                e[1] |= ENABLE_AUDIO_CONTROL2;
                e[AUDIO_CONTROL2] = SPEAKER_PREAMP;
            }
        }
        Audio::Restored => {
            e[0] |= ENABLE_AUDIO_CONTROL;
            e[7] &= !0x30;
        }
    }
}

/// At the mixer's output step: whether `group` is `Pad`.
pub(super) fn is_pad(group: usize) -> bool {
    group != 0 && GROUP.load(Ordering::Relaxed) == group
}

/// Copies `Pad`'s frame (channel 1, clamped as the PS5 clamps it) into the
/// ring, while routed.
///
/// # Safety
/// `group` is `Pad`, in its output step.
pub(super) unsafe fn take(group: usize) {
    if !routed() {
        return;
    }
    // SAFETY: the group's first channel buffer, of FRAME floats.
    unsafe {
        if *((group + GROUP_CHANNELS) as *const u32) == 0 {
            return;
        }
        let samples = *((group + GROUP_BUFFERS) as *const *const f32);
        if samples.is_null() {
            return;
        }
        let samples = std::slice::from_raw_parts(samples, FRAME);
        let mut ring = lock(&RING);
        if ring.is_empty() && samples.iter().all(|&s| s == 0.0) {
            return;
        }
        if super::logging() {
            stats::input(samples);
        }
        let gain = f32::from_bits(SPEAKER_GAIN.load(Ordering::Relaxed));
        ring.extend(samples.iter().map(|&s| {
            if s.is_finite() {
                (s * gain).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }));
        let over = ring.len().saturating_sub(BACKLOG);
        if over > 0 {
            ring.drain(..over);
            stats::DROPPED.fetch_add(over as u64, Ordering::Relaxed);
        }
    }
}

/// Fills `out` from the oldest samples, as far as there are: how many.
pub(super) fn drain_into(out: &mut [f32]) -> usize {
    let mut ring = lock(&RING);
    let n = out.len().min(ring.len());
    for (slot, s) in out.iter_mut().zip(ring.drain(..n)) {
        *slot = s;
    }
    n
}

/// Samples waiting.
pub(super) fn queued() -> usize {
    lock(&RING).len()
}

/// Drops the oldest `n` samples (the mixer's clock ahead of the pad's).
pub(super) fn drop_oldest(n: usize) {
    let mut ring = lock(&RING);
    let n = n.min(ring.len());
    ring.drain(..n);
    stats::DROPPED.fetch_add(n as u64, Ordering::Relaxed);
}

/// `LARP_DS_LOG`: what went to the speaker.
pub(super) mod stats {
    use super::{AtomicU32, AtomicU64, Ordering};

    pub(in super::super) static FRAMES: AtomicU64 = AtomicU64::new(0);
    pub(in super::super) static PEAK: AtomicU32 = AtomicU32::new(0);
    pub(in super::super) static PLAYED: AtomicU64 = AtomicU64::new(0);
    pub(in super::super) static DROPPED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn input(samples: &[f32]) {
        let peak = samples.iter().filter(|s| s.is_finite()).fold(0f32, |m, s| m.max(s.abs()));
        FRAMES.fetch_add(samples.len() as u64, Ordering::Relaxed);
        PEAK.fetch_max(peak.to_bits(), Ordering::Relaxed);
    }

    /// Since the last call: the samples taken from `Pad`, their peak, the
    /// samples played and dropped.
    pub(in super::super) fn take() -> (u64, f32, u64, u64) {
        (
            FRAMES.swap(0, Ordering::Relaxed),
            f32::from_bits(PEAK.swap(0, Ordering::Relaxed)),
            PLAYED.swap(0, Ordering::Relaxed),
            DROPPED.swap(0, Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sites_line_up() {
        // The pan send starts `cmp ecx, -1; je` (no group, no send).
        assert_eq!(PAN_SEND_ENTRY[..4], [0x83, 0xf9, 0xff, 0x74]);
        // The calls' displacements name the functions they call.
        let target = |site: usize, bytes: &[u8]| {
            (site + 5).wrapping_add_signed(i32::from_le_bytes(bytes[1..5].try_into().unwrap()) as isize)
        };
        assert_eq!(target(MAKERS_CALL, &MAKERS_CALL_BYTES), PAD_HAPTICS_MAKER);
        assert_eq!(target(LOOKUP_CALL, &LOOKUP_CALL_BYTES), LOOKUP);
        let je = (SELECTOR_6 + 6).wrapping_add_signed(i32::from_le_bytes(SELECTOR_6_BYTES[2..].try_into().unwrap()) as isize);
        assert_eq!(je, SELECTOR_6_CASE);
    }

    #[test]
    fn group_indices_as_the_title_counts_them() {
        assert_eq!(index(0x1000 + 3 * GROUP_SIZE, 0x1000), Some(3));
        assert_eq!(index(0x1000, 0x1000), Some(0));
        assert_eq!(index(0x1001, 0x1000), None);
        assert_eq!(index(0x800, 0x1000), None);
        assert_eq!(index(0x1000, 0), None);
    }

    #[test]
    fn the_fallback_stub_fits_a_slot_and_picks_the_selector() {
        let code = fallback_stub();
        assert!(code.len() <= 48);
        assert_eq!(code[..2], [0x50, 0x9c]);
        assert_eq!(code[code.len() - 3..], [0x9d, 0x58, 0xc3]);
        // `je` skips exactly the `mov edi, 6`.
        let je = code.iter().position(|&b| b == 0x74).unwrap();
        assert_eq!(code[je + 1], 5);
        assert_eq!(code[je + 2..je + 7], [0xbf, 0x06, 0, 0, 0]);
    }

    #[test]
    fn report_fields() {
        let mut e = [0u8; 47];
        e[0] = 0x0d;
        e[10] = 0x21;
        set_report(&mut e, Audio::Speaker);
        assert_eq!((e[0], e[1], e[5], e[7], e[10], e[AUDIO_CONTROL2]), (0x0d | 0xa0, 0x80, 0x64, 0x30, 0x21, SPEAKER_PREAMP));
        set_report(&mut e, Audio::Restored);
        assert_eq!(e[7] & 0x30, 0);
        assert_eq!(e[0] & 0x80, 0x80);
        // Untouched: the pad's audio as SDL and the pad have it.
        let mut e = [0u8; 47];
        set_report(&mut e, Audio::Untouched);
        assert!(e.iter().all(|&b| b == 0));
    }

    #[test]
    fn the_path_is_given_back_once() {
        // Not routed (no test routes it): untouched, unless the speaker
        // played in the last report.
        assert_eq!(audio(Audio::Untouched, false), Audio::Untouched);
        assert_eq!(audio(Audio::Speaker, false), Audio::Restored);
        assert_eq!(audio(Audio::Restored, false), Audio::Untouched);
    }

    #[test]
    fn speaker_gain_and_radio_stub_are_well_formed() {
        assert!((speaker_gain_from_text(None) - 1.0).abs() < 1e-6);
        assert!((speaker_gain_from_text(Some("6")) - 10f32.powf(6.0 / 20.0)).abs() < 1e-4);
        assert!((speaker_gain_from_text(Some("999")) - 10f32.powf(24.0 / 20.0)).abs() < 1e-4);
        assert!((speaker_gain_from_text(Some("-999")) - 10f32.powf(-24.0 / 20.0)).abs() < 1e-6);
        let stub = radio_store_stub();
        assert_eq!(&stub[..9], &RADIO_GROUP_STORE_BYTES);
        let end = stub.len();
        assert_eq!(&stub[end - 3..], &[0x9d, 0x58, 0xc3]);
        assert_eq!(&stub[end - 3 - RADIO_ROUTE_STORE.len()..end - 3], &RADIO_ROUTE_STORE);
        let mut seen = Vec::new();
        assert!(!radio_needs_restart(&mut seen, 0x1000, 0));
        assert!(radio_needs_restart(&mut seen, 0x1000, 1));
        assert!(!radio_needs_restart(&mut seen, 0x1000, 1));
        assert!(radio_needs_restart(&mut seen, 0x1000, 2));
    }

    #[test]
    fn speaker_route_hardware_owner_and_headphone_jack_fail_closed() {
        assert_eq!(parse_speaker_route(false, Some("both")), SpeakerRoute::MainOnly);
        assert_eq!(parse_speaker_route(true, None), SpeakerRoute::Both);
        assert_eq!(parse_speaker_route(true, Some("controller_only")), SpeakerRoute::ControllerOnly);
        assert_eq!(parse_speaker_route(true, Some("main_only")), SpeakerRoute::MainOnly);

        // DualSense 3.5 mm jack status byte: USB offset 54, BT offset 55, bit 0x01.
        let mut usb = [0u8; 64];
        assert_eq!(parse_ds5_jack_plugged(&usb, false), Some(false));
        usb[54] = 0x01;
        assert_eq!(parse_ds5_jack_plugged(&usb, false), Some(true));
        let mut bt = [0u8; 64];
        bt[55] = 0x03;
        assert_eq!(parse_ds5_jack_plugged(&bt, true), Some(true));
        assert_eq!(parse_ds5_jack_plugged(&[0u8; 10], false), None);

        // Owner fail-closed matrix.
        let mut owner = Owner::none();
        owner.requested = true;
        // Unknown device -> fail closed (speaker off, TV on).
        assert_eq!(owner.effective_routing(SpeakerRoute::ControllerOnly), (false, true));
        // Ambiguous 2 wired pads -> fail closed.
        owner.device_id = Some("vid_054c&pid_0ce6#pad1".into());
        owner.usb_pad_count = 2;
        assert_eq!(owner.effective_routing(SpeakerRoute::Both), (false, true));
        // Single bound pad, jack unknown -> Both plays both, ControllerOnly keeps TV on (fail closed).
        owner.usb_pad_count = 1;
        owner.path_confirmed = true;
        assert_eq!(owner.effective_routing(SpeakerRoute::Both), (true, true));
        assert_eq!(owner.effective_routing(SpeakerRoute::ControllerOnly), (true, true));
        // Single bound pad, jack unplugged, path confirmed -> ControllerOnly mutes TV.
        owner.headphones_plugged = Some(false);
        assert_eq!(owner.effective_routing(SpeakerRoute::ControllerOnly), (true, false));
        // 3.5 mm headphones plugged in -> auto-mute controller speaker & keep TV on.
        owner.headphones_plugged = Some(true);
        assert_eq!(owner.effective_routing(SpeakerRoute::Both), (false, true));
        assert_eq!(owner.effective_routing(SpeakerRoute::ControllerOnly), (false, true));
        // MainOnly always disables controller speaker.
        owner.headphones_plugged = Some(false);
        assert_eq!(owner.effective_routing(SpeakerRoute::MainOnly), (false, true));
    }

    #[test]
    fn bt_opus_0x35_framing_and_zero_enum_led_preserve_crc_and_bounds() {
        assert!(bt_speaker_opus_0x35_frame(0, 0, &[]).is_none());
        assert!(bt_speaker_opus_0x35_frame(0, 0, &[0u8; BT_SPEAKER_MAX_OPUS + 1]).is_none());
        let payload = [0xAAu8, 0xBB, 0xCC, 0xDD];
        let frame = bt_speaker_opus_0x35_frame(5, 9, &payload).expect("valid 0x35 frame");
        assert_eq!(frame[0], BT_SPEAKER_REPORT_ID);
        assert_eq!(frame[1], 0x50);
        assert_eq!((frame[2], frame[3], frame[4], frame[9], frame[10]), (0x91, 7, 0xfe, SPEAKER_PREAMP, 9));
        assert_eq!((frame[11], frame[12]), (0x95, 4));
        assert_eq!(&frame[13..17], &payload);
        let expected_crc = super::super::crc32(&[&[0xa2], &frame[..BT_SPEAKER_CRC_AT]]);
        assert_eq!(u32::from_le_bytes(frame[BT_SPEAKER_CRC_AT..].try_into().unwrap()), expected_crc);

        let mut block = [0u8; super::super::EFFECTS];
        apply_bt_zero_enum_led(&mut block);
        assert_eq!(block[BT_LED_ENABLE_OFFSET], 0);
        block[1] = 0x04;
        apply_bt_zero_enum_led(&mut block);
        assert_eq!(block[BT_LED_ENABLE_OFFSET], BT_LED_ENABLE_IMMEDIATE);
    }

    #[test]
    fn speaker_defaults_off_and_bt_0x36_opus_200b_cbr_frame_has_valid_crc() {
        assert!(!enabled_from_env(None));
        assert!(!enabled_from_env(Some("0")));
        assert!(!enabled_from_env(Some("off")));
        assert!(enabled_from_env(Some("1")));
        assert!(enabled_from_env(Some("on")));

        let mut enc = opus_pure::OpusEncoder::new(48_000, 1, opus_pure::Application::Audio)
            .expect("opus encoder");
        let pcm = [0.0f32; BT_SPEAKER_OPUS_FRAME_SAMPLES];
        let payload = encode_bt_speaker_opus_200b(&mut enc, &pcm).expect("200B CBR packet");
        let frame = bt_speaker_opus_0x36_frame(3, 17, &payload);
        assert_eq!(frame[0], BT_SPEAKER_0X36_REPORT_ID);
        assert_eq!(frame[1], 0x30);
        assert_eq!((frame[11], frame[12]), (0x96, BT_SPEAKER_0X36_OPUS_BYTES as u8));
        assert_eq!(&frame[13..13 + BT_SPEAKER_0X36_OPUS_BYTES], &payload);
        let expected_crc = super::super::crc32(&[&[0xa2], &frame[..BT_SPEAKER_0X36_CRC_AT]]);
        assert_eq!(u32::from_le_bytes(frame[BT_SPEAKER_0X36_CRC_AT..].try_into().unwrap()), expected_crc);

        // Verify bt_speaker_send_tick drains 960 samples, encodes 200B Opus, frames 0x36, and advances seq/counter.
        {
            let mut ring = lock(&RING);
            ring.clear();
            ring.extend(std::iter::repeat_n(0.0f32, BT_SPEAKER_OPUS_FRAME_SAMPLES));
        }
        let (mut seq, mut counter) = (2u8, 40u8);
        let mut pcm_buf = [0.0f32; BT_SPEAKER_OPUS_FRAME_SAMPLES];
        let mut sent_len = 0usize;
        let sent = bt_speaker_send_tick(&mut enc, &mut pcm_buf, &mut seq, &mut counter, |pkt| {
            sent_len = pkt.len();
            pkt[0] == BT_SPEAKER_0X36_REPORT_ID && pkt[1] == 0x20 && pkt[10] == 40
        });
        assert!(sent);
        assert_eq!(sent_len, BT_SPEAKER_0X36_REPORT_LEN);
        assert_eq!((seq, counter), (3, 41));
    }

    #[test]
    fn pdata_selector_6_stub_registers_all_regions_and_routes_pad_and_skip_paths() {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        static CALLED: AtomicU32 = AtomicU32::new(0);
        static SEEN_GROUP: AtomicI32 = AtomicI32::new(-1);
        static SEEN_GAIN: AtomicU32 = AtomicU32::new(0);
        static SEEN_SENDS: AtomicUsize = AtomicUsize::new(0);
        static SEEN_PAN_VAL: AtomicU64 = AtomicU64::new(0);

        extern "system" fn mock_inner(group: i32, gain: f32, sends: usize, pan: usize) {
            CALLED.fetch_add(1, Ordering::Relaxed);
            SEEN_GROUP.store(group, Ordering::Relaxed);
            SEEN_GAIN.store(gain.to_bits(), Ordering::Relaxed);
            SEEN_SENDS.store(sends, Ordering::Relaxed);
            // SAFETY: `pan` points to our harness stack frame at `[orig_rsp + 0x50]`.
            SEEN_PAN_VAL.store(unsafe { *(pan as *const u64) }, Ordering::Relaxed);
        }

        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);
        let case_ep = page + 0x200;
        let (stub_addr, id_slot) =
            emit_selector_6_stub(0, mock_inner as *const () as usize, case_ep)
                .expect("emit selector_6 stub");

        // All three `.pdata` regions (0, 9, 39) must be registered with Windows unwind tables.
        for off in [0usize, 9, 39] {
            let mut img = 0u64;
            let rt = unsafe {
                RtlLookupFunctionEntry((stub_addr + off) as u64, &mut img, std::ptr::null_mut())
            };
            assert!(!rt.is_null(), "selector_6 stub offset +{off} must have registered .pdata");
        }

        // Harness at `page`: extern "system" fn(stub: usize, group_id: i32) -> u64
        // Sets up a 16-byte-aligned routing frame (`sub rsp, 0x80`), writes sentinel
        // `0xDEAD_BEEF_CAFE_BABE` at `[rsp + 0x50]`, loads r15d=group_id, rdi=0x7777,
        // xmm6=0.75f, rax=0x4242 (to verify zero-clobber on skip), and `jmp rcx` (mimicking `je`).
        let mut drv = Vec::new();
        drv.extend_from_slice(&[0x57, 0x41, 0x57]); // push rdi; push r15 (2 pushes + ret = 24 => rsp%16==8)
        drv.extend_from_slice(&[0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00]); // sub rsp, 0x88 => rsp%16==0!
        drv.extend_from_slice(&[0x0F, 0x29, 0x74, 0x24, 0x70]); // movaps [rsp+0x70], xmm6
        drv.extend_from_slice(&[0x48, 0xB8]); // mov rax, 0xDEAD_BEEF_CAFE_BABE
        drv.extend_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
        drv.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x50]); // mov [rsp+0x50], rax
        drv.extend_from_slice(&[0x41, 0x89, 0xD7]); // mov r15d, edx
        drv.extend_from_slice(&[0xBF, 0x77, 0x77, 0x00, 0x00]); // mov edi, 0x7777
        drv.push(0xBA); // mov edx, 0.75f.to_bits()
        drv.extend_from_slice(&0.75f32.to_bits().to_le_bytes());
        drv.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xF2]); // movd xmm6, edx
        drv.extend_from_slice(&[0xB8, 0x42, 0x42, 0x00, 0x00]); // mov eax, 0x4242
        drv.extend_from_slice(&[0xFF, 0xE1]); // jmp rcx (enter selector_6 stub as `je`)

        // case_ep: restores xmm6 + stack frame + r15/rdi and returns `rax`.
        let case_code: [u8; 16] = [
            0x0F, 0x28, 0x74, 0x24, 0x70, // movaps xmm6, [rsp+0x70]
            0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00, // add rsp, 0x88
            0x41, 0x5F, // pop r15
            0x5F, // pop rdi
            0xC3, // ret
        ];

        unsafe {
            std::ptr::copy_nonoverlapping(drv.as_ptr(), page as *mut u8, drv.len());
            std::ptr::copy_nonoverlapping(case_code.as_ptr(), case_ep as *mut u8, case_code.len());
            let run: extern "system" fn(usize, i32) -> u64 = std::mem::transmute(page);

            // Fast skip path (`group_id_slot == -1`, `r15d == 7`): inner NOT called, `rax` untouched!
            CALLED.store(0, Ordering::Relaxed);
            assert_eq!(run(stub_addr, 7), 0x4242);
            assert_eq!(CALLED.load(Ordering::Relaxed), 0);

            // Active Pad path (`group_id_slot == 7`, `r15d == 7`): inner called with exact args & pan!
            (*(id_slot as *const AtomicI32)).store(7, Ordering::Release);
            let _ = run(stub_addr, 7);
            assert_eq!(CALLED.load(Ordering::Relaxed), 1);
            assert_eq!(SEEN_GROUP.load(Ordering::Relaxed), 7);
            assert_eq!(f32::from_bits(SEEN_GAIN.load(Ordering::Relaxed)), 0.75);
            assert_eq!(SEEN_SENDS.load(Ordering::Relaxed), 0x7777);
            assert_eq!(SEEN_PAN_VAL.load(Ordering::Relaxed), 0xDEAD_BEEF_CAFE_BABE);

            let _ = VirtualFree(page as _, 0, MEM_RELEASE);
        }
    }
}
