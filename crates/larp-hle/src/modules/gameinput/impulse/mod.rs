//! Xbox impulse-trigger synthesis helpers (`W20E-1`, clean-room).
//!
//! Currently houses [`wheels`] for tire-slip / ABS trigger feedback on
//! Xbox One / Series X|S / Elite pads reporting `SDL.gamepad.cap.trigger_rumble`.

pub mod wheels;
