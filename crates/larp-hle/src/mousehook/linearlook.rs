//! PC linear mouse look (removes console stick turn-speed ramp while mouse/keyboard
//! is active): `mouse_linear_look` / `LARP_MOUSE_LINEAR_LOOK` (on by default), for
//! build 1.0.2.1 (`09-darner d1800bef` / `4bfd5327`, GPL-3.0-or-later).
//!
//! While the mouse is captured and keyboard/mouse was the last input, replaces
//! the turn scales `(a, b)` returned by `0x140a05220` (called from `0x140a051d7`)
//! with `(dt * m_x, dt * m_y)` — i.e., ramp at full 1.0 so turn rate follows
//! input linearly. Controllers keep the title's original stick ramp.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

use crate::modules::gameinput::{self, mouse};

/// `call 0x140a05220` in the turn node's update (`0x140a05140`).
const TURN_SCALE_CALL: usize = 0x00a0_51d7;
/// The turn scales `(a, b)` (`0x140a05220`).
const TURN_SCALE: usize = 0x00a0_5220;
/// Its start up to the mode test (`cmp byte [r14 + 0x1d], 1; jne`).
const TURN_SCALE_HEAD: [u8; 0x34] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x58, 0xc5, 0xf8, 0x29, 0x74, 0x24,
    0x40, 0x8b, 0x41, 0x0c, 0x48, 0x89, 0xcb, 0x48, 0x8b, 0x49, 0x10, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0xff,
    0xc8, 0x4c, 0x8b, 0x34, 0xc1, 0x41, 0x80, 0x7e, 0x1d, 0x01, 0x0f, 0x85, 0x8b, 0x00, 0x00, 0x00,
];
/// Its tail: `a *= [node + 0x60][0]`, `b *= [node + 0x60][1]`.
const TURN_SCALE_TAIL_AT: usize = 0x00a0_52ae;
const TURN_SCALE_TAIL: [u8; 0x23] = [
    0x48, 0x8b, 0x43, 0x60, 0xc5, 0xfa, 0x10, 0x07, 0xc5, 0xf8, 0x28, 0x74, 0x24, 0x40, 0xc5, 0xfa, 0x59, 0x00,
    0xc5, 0xfa, 0x11, 0x07, 0xc5, 0xfa, 0x10, 0x06, 0xc5, 0xfa, 0x59, 0x40, 0x04, 0xc5, 0xfa, 0x11, 0x06,
];
/// The caller's timer choice: `lea rax, [ENGINE_TIMER]; lea rcx, [OTHER_TIMER]; cmp byte
/// [r14 + 0x1c], 0; cmovne rcx, rax; vmovss xmm3, [rcx + 0xc]`.
const TIMER_PICK_AT: usize = 0x00a0_5171;
const TIMER_PICK: [u8; 0x1c] = [
    0x48, 0x8d, 0x05, 0xc8, 0x9d, 0x1b, 0x0a, 0x48, 0x8d, 0x0d, 0xd9, 0x31, 0xf5, 0x09, 0x41, 0x80, 0x7e, 0x1c,
    0x00, 0x48, 0x0f, 0x45, 0xc8, 0xc5, 0xfa, 0x10, 0x59, 0x0c,
];
const ENGINE_TIMER: usize = 0x0abb_ef40;
const OTHER_TIMER: usize = 0x0a95_8358;

/// The image, once the redirect is in (0: not).
static BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Calls of the turn scales under way on this thread: `(real_ret, node, a, b)`.
    static CALLS: RefCell<Vec<(u64, u64, u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// Whether the switch applies now: it is on, the mouse is captured, and the keyboard or the
/// mouse was the last input (a pad's stick keeps the title's acceleration).
fn applies(on: bool, captured: bool, last: gameinput::LastInput) -> bool {
    on && captured && last == gameinput::LastInput::KeyboardMouse
}

/// The linear `(a, b)`: the ramp at its full value (1), times the frame time and the node's
/// scales (sign kept). `None` (keep the title's) for a frame time or scales out of reason.
fn linear_scales(dt: f32, m: [f32; 2]) -> Option<[f32; 2]> {
    let sane = |v: f32| v.is_finite() && v.abs() <= 16.0;
    (dt.is_finite() && dt > 0.0 && dt <= 0.25 && sane(m[0]) && sane(m[1])).then(|| [dt * m[0], dt * m[1]])
}

unsafe extern "C" fn scale_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    if !applies(mouse::linear_look_now(), mouse::mouse_captured(), gameinput::last_input()) {
        return;
    }
    if !ptr_ok(regs.rcx) || regs.rdx == 0 || regs.r8 == 0 {
        return;
    }
    CALLS.with(|c| c.borrow_mut().push((regs.ret, regs.rcx, regs.rdx, regs.r8)));
    regs.ret = AFTER.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn scale_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, node, a, b)) = CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: `after_code`'s return-address slot on the stack.
    unsafe { *slot = ret };
    let base = BASE.load(Ordering::Relaxed);
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `node` is the turn node `0x140a05220` just read through the same fields;
        // every pointer is range-checked before dereferencing.
        unsafe {
            let count = ((node + 0x0c) as *const u32).read_unaligned() as u64;
            let inputs = ((node + 0x10) as *const u64).read_unaligned();
            if !(1..=64).contains(&count) || !ptr_ok(inputs) {
                return;
            }
            let cfg = ((inputs + (count - 1) * 8) as *const u64).read_unaligned();
            if !ptr_ok(cfg) || ((cfg + 0x1e) as *const u8).read() & 1 == 0 {
                return;
            }
            let timer = if ((cfg + 0x1c) as *const u8).read() != 0 {
                ENGINE_TIMER
            } else {
                OTHER_TIMER
            };
            let dt = ((base + timer + 0x0c) as *const f32).read_unaligned();
            let scales = ((node + 0x60) as *const u64).read_unaligned();
            if !ptr_ok(scales) {
                return;
            }
            let m = [
                (scales as *const f32).read_unaligned(),
                ((scales + 4) as *const f32).read_unaligned(),
            ];
            if let Some([la, lb]) = linear_scales(dt, m) {
                (a as *mut f32).write_unaligned(la);
                (b as *mut f32).write_unaligned(lb);
            }
        }
    });
}

/// Redirects the turn scales' call when the code around it matches build 1.0.2.1.
///
/// # Safety
/// `base` is the mapped title image, already known to be build 1.0.2.1, and no title thread runs yet.
pub unsafe fn install(base: usize, image_size: usize) {
    let read = |rva: usize, n: usize| -> Option<&'static [u8]> {
        // SAFETY: inside the mapped image bounds verified by `image_size`.
        (rva.checked_add(n).is_some_and(|end| end <= image_size))
            .then(|| unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) })
    };
    if read(TURN_SCALE, TURN_SCALE_HEAD.len()) != Some(&TURN_SCALE_HEAD[..])
        || read(TURN_SCALE_TAIL_AT, TURN_SCALE_TAIL.len()) != Some(&TURN_SCALE_TAIL[..])
        || read(TIMER_PICK_AT, TIMER_PICK.len()) != Some(&TIMER_PICK[..])
    {
        tracing::warn!("linear mouse look: the title's turn code differs (another build?): left as it is");
        return;
    }
    let stub = match callhook::after_stub(scale_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "linear mouse look: not placed (after_stub failed)");
            return;
        }
    };
    AFTER.store(stub, Ordering::Relaxed);
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `redirect_call` checks the 5 bytes are that call.
    match unsafe { callhook::redirect_call(base + TURN_SCALE_CALL, base + TURN_SCALE, scale_entered) } {
        Ok(()) => tracing::info!(
            on = mouse::linear_look(),
            "linear mouse look: turn ramp hook placed (no stick acceleration while mouse is in use)"
        ),
        Err(e) => {
            BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "linear mouse look: not placed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{applies, linear_scales};
    use crate::modules::gameinput::LastInput;

    #[test]
    fn applies_only_with_the_mouse_captured_and_keys_or_mouse_last() {
        assert!(applies(true, true, LastInput::KeyboardMouse));
        assert!(!applies(false, true, LastInput::KeyboardMouse));
        assert!(!applies(true, false, LastInput::KeyboardMouse));
        assert!(!applies(true, true, LastInput::Pad));
        assert!(!applies(true, true, LastInput::None));
    }

    #[test]
    fn linear_scales_are_the_frame_time_times_the_node_scales() {
        let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-7 && (a[1] - b[1]).abs() < 1e-7;
        assert!(near(linear_scales(1.0 / 60.0, [1.0, 1.0]).unwrap(), [1.0 / 60.0, 1.0 / 60.0]));
        assert!(near(linear_scales(0.01, [0.5, 2.0]).unwrap(), [0.005, 0.02]));
        assert_eq!(linear_scales(0.0, [1.0, 1.0]), None);
        assert_eq!(linear_scales(f32::NAN, [1.0, 1.0]), None);
        assert_eq!(linear_scales(0.5, [1.0, 1.0]), None);
        assert_eq!(linear_scales(0.01, [f32::INFINITY, 1.0]), None);
        assert_eq!(linear_scales(0.01, [1.0, 17.0]), None);
        assert!(near(linear_scales(0.01, [1.0, -1.0]).unwrap(), [0.01, -0.01]));
    }
}
