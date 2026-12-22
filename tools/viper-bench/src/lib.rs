// Z-ROX attribution (GPL-3.0-or-later, section 7(b)):
// Built on the Z-ROX SDK by KLVS and Z-ROX. See `NOTICE-ZROX.md`.

//! Minimal freestanding `no_std` benchmark director DLL for ButterCream.
//!
//! Explicitly excludes Scaleform menus, input gates, hotkeys, and background
//! scanners so benchmark hook overhead stays well under 50 us per tick.

#![no_std]

extern crate alloc;

mod character;
mod director;
mod ipc;
mod tour;

use director::Director;

viper::register!(|m: &mut viper::Mod| {
    m.on_start(|g| {
        let mut dir = Director::new();
        g.every(1, move |g| dir.step(g));
        Ok(())
    });
});
