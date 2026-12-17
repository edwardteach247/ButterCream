// Adapted from Panzanella/linux-native (`nativ64-title/src/hooks/titlefixes.rs`,
// GPL-3.0-or-later, 13 non-weather retail build 1.0.2.1 fixes only).
// Weather fixes are intentionally omitted because ButterCreme ships `weather.rs`.

//! Retail build `1.0.2.1` gameplay/AI/physics/UI/vehicle/weapon logic fixes.
//!
//! Enabled by default on the verified `1.0.2.1` retail executable; set
//! `LARP_TITLEFIXES=0` (or `off`/`false`/`no`) to disable. Every expected byte
//! of a multi-write fix (and image bounds + stub jump reach) is verified before
//! any byte of that fix is patched, failing closed with a warning log on any
//! mismatch.

use std::sync::Mutex;

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const STUB_PAGE: usize = 0x1000;
const STUB_REACH: usize = 0x6000_0000;

enum Write {
    /// RVA, expected bytes, replacement bytes (same length).
    Bytes(u32, &'static [u8], &'static [u8]),
    /// RVA, expected bytes (`>= 5`), position-independent stub body (no RIP-relative operands)
    /// executed via `jmp rel32` before jumping back to `site + expect.len()`.
    Stub(u32, &'static [u8], &'static [u8]),
}

struct Fix {
    name: &'static str,
    writes: &'static [Write],
}

const FIXES: &[Fix] = &[
    // A buddy dropping a weapon falls back to a valid slot.
    Fix {
        name: "ai.buddy-weapon-drop-slot-fallback",
        writes: &[
            Write::Bytes(0x4aef9d1, &[0x48, 0x8d, 0x0d, 0x28, 0x6f, 0x0c, 0x06], &[0x49, 0x8b, 0x0f, 0x90, 0x90, 0x90, 0x90]),
            Write::Bytes(0x4aefa20, &[0x48, 0x8d, 0x05, 0xd9, 0x6e, 0x0c, 0x06], &[0x49, 0x8b, 0x07, 0x90, 0x90, 0x90, 0x90]),
        ],
    },
    // Combat speed controller interpolates between its two curve points instead of dividing by zero.
    Fix {
        name: "ai.combat-speed-controller-lerp",
        writes: &[
            Write::Stub(
                0x2e8152d,
                &[
                    0xc4, 0xc1, 0x7a, 0x10, 0x08, 0xc4, 0xc1, 0x7a, 0x10, 0x50, 0x04, 0x44, 0x8b, 0x41, 0x20, 0x8b,
                    0x41, 0x24, 0xc5, 0xfa, 0x5c, 0xc1, 0xc5, 0xf2, 0x5c, 0xc9, 0xc5, 0xfa, 0x5e, 0xc9, 0xc5, 0xf8,
                    0x57, 0xc0, 0xc5, 0xf2, 0x5f, 0xc8,
                ],
                &[
                    0xc4, 0xc1, 0x7a, 0x10, 0x08, 0xc4, 0xc1, 0x7a, 0x10, 0x50, 0x04, 0xc5, 0xfa, 0x10, 0x20, 0xc5,
                    0xfa, 0x10, 0x68, 0x04, 0x44, 0x8b, 0x41, 0x20, 0x8b, 0x41, 0x24, 0xc5, 0xfa, 0x5c, 0xc1, 0xc5,
                    0xda, 0x5c, 0xc9, 0xc5, 0xfa, 0x5e, 0xc9, 0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf2, 0x5f, 0xc8,
                ],
            ),
            Write::Bytes(0x2e8155b, &[0xc5, 0xea, 0x5c, 0xca], &[0xc5, 0xd2, 0x5c, 0xca]),
        ],
    },
    // Fish wander keeps its target height.
    Fix {
        name: "ai.fish-swim-wander-z",
        writes: &[Write::Bytes(0x38bcd7c, &[0x76, 0x0b], &[0xeb, 0x0b])],
    },
    // Ped memory reads elapsed time once, not twice.
    Fix {
        name: "ai.ped-memory-double-elapsed",
        writes: &[Write::Bytes(0x1a5cdd6, &[0x89, 0xc1, 0xe8, 0xe3, 0x38, 0x36, 0x03], &[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90])],
    },
    // Robbery memory reads elapsed time once, not twice.
    Fix {
        name: "ai.robbery-memory-double-elapsed",
        writes: &[Write::Bytes(0x2dfeac2, &[0x89, 0xc1, 0xe8, 0xf7, 0x1b, 0xfc, 0x01], &[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90])],
    },
    // Sports navigation timeout check with the parenthesis where it belongs.
    Fix {
        name: "ai.sports-nav-timeout",
        writes: &[Write::Bytes(
            0x2c57356,
            &[0x31, 0xd2, 0x3d, 0xe9, 0x03, 0x00, 0x00, 0x0f, 0x93, 0xc2, 0xe8, 0x6b, 0x93, 0x16, 0x02, 0xeb, 0x7a],
            &[0x89, 0xc2, 0xe8, 0x73, 0x93, 0x16, 0x02, 0x3d, 0xe9, 0x03, 0x00, 0x00, 0x73, 0x1c, 0xeb, 0x7f, 0x90],
        )],
    },
    // Wanted-level evasion sound timeout check with the parenthesis where it belongs.
    Fix {
        name: "ai.wanted-evasion-sound-timeout",
        writes: &[Write::Bytes(
            0x1b1f465,
            &[
                0x31, 0xd2, 0x3b, 0x1d, 0xe3, 0x53, 0x32, 0x08, 0x89, 0xf1, 0x0f, 0x92, 0xc2, 0xe8, 0x59, 0x12,
                0x2a, 0x03, 0x89, 0xc1, 0xb0, 0x01, 0x85, 0xc9, 0x75, 0xba, 0xeb, 0xb6,
            ],
            &[
                0x89, 0xf1, 0x89, 0xda, 0xe8, 0x62, 0x12, 0x2a, 0x03, 0x3b, 0x05, 0xdc, 0x53, 0x32, 0x08, 0x0f,
                0x92, 0xc0, 0x0f, 0xb6, 0xc0, 0xeb, 0xbd, 0x90, 0x90, 0x90, 0x90, 0x90,
            ],
        )],
    },
    // Sweat decays again after a script sets it.
    Fix {
        name: "gameplay.ped-sweat-no-lock",
        writes: &[Write::Bytes(0x214451d, &[0xc6, 0x80, 0x68, 0x03, 0x00, 0x00, 0x01], &[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90])],
    },
    // Sibling stunt jumps update their own stats.
    Fix {
        name: "gameplay.stuntjump-sibling-stats",
        writes: &[Write::Bytes(
            0x3312463,
            &[
                0x48, 0x8b, 0x7e, 0x58, 0x48, 0x8d, 0x04, 0x40, 0x48, 0x8d, 0x74, 0x24, 0x30, 0x48, 0x8d, 0x1c,
                0xc7, 0x44, 0x8b, 0x77, 0x0c, 0x4d, 0x85, 0xf6, 0x74, 0x4c, 0x4c, 0x8b, 0x7f, 0x10, 0x49, 0xc1,
                0xe6, 0x02, 0x45, 0x31, 0xe4, 0x47, 0x8b, 0x04, 0x27, 0x45, 0x85, 0xc0, 0x75, 0x0b, 0x49, 0x83,
                0xc4, 0x04, 0x4d, 0x39, 0xe6, 0x75, 0xee, 0xeb, 0x2d, 0x48, 0x89, 0xf1, 0xba, 0xef, 0xbf, 0x64,
                0x91, 0x41, 0xb9, 0x8b, 0x02, 0x09, 0xd6, 0xe8, 0x21, 0xe3, 0xe6, 0xfc, 0x48, 0x89, 0xf1, 0xe8,
                0x69, 0x0f, 0x58, 0x02, 0x8b, 0x17, 0x09, 0xc2, 0x39, 0xd0, 0x74, 0xd2, 0x48, 0x89, 0xf1, 0xe8,
                0x39, 0x1f, 0x5b, 0x02, 0xeb, 0xc8, 0x48, 0x83, 0xc7, 0x18, 0x48, 0x39, 0xdf, 0x75, 0xa2,
            ],
            &[
                0x48, 0x89, 0xfd, 0x48, 0x8b, 0x7e, 0x58, 0x48, 0x8d, 0x04, 0x40, 0x48, 0x8d, 0x1c, 0xc7, 0x44,
                0x8b, 0x77, 0x0c, 0x4d, 0x85, 0xf6, 0x74, 0x33, 0x4c, 0x8b, 0x7f, 0x10, 0x49, 0xc1, 0xe6, 0x02,
                0x45, 0x31, 0xe4, 0x43, 0x8b, 0x14, 0x27, 0x85, 0xd2, 0x74, 0x17, 0x0f, 0xb6, 0x07, 0x88, 0x44,
                0x24, 0x20, 0x48, 0x89, 0xe9, 0x44, 0x8b, 0x46, 0x18, 0x44, 0x8b, 0x4e, 0x14, 0xe8, 0xcb, 0x00,
                0x00, 0x00, 0x49, 0x83, 0xc4, 0x04, 0x4d, 0x39, 0xe6, 0x75, 0xd8, 0x48, 0x83, 0xc7, 0x18, 0x48,
                0x39, 0xdf, 0x75, 0xbb, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
                0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
            ],
        )],
    },
    // Water timecycle refresh.
    Fix {
        name: "physics.water-timecycle-refresh",
        writes: &[
            Write::Bytes(
                0x2e787e5,
                &[0xc5, 0xfa, 0x10, 0x05, 0x77, 0x2f, 0xcd, 0x07, 0x48, 0x89, 0xce, 0xc5, 0xfa, 0x11, 0x81, 0xc0, 0x16, 0x44, 0x00],
                &[0x48, 0x89, 0xce, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90],
            ),
            Write::Stub(
                0x2e78806,
                &[0xc5, 0xfa, 0x11, 0x86, 0xc0, 0x16, 0x44, 0x00, 0xc5, 0xfa, 0x5c, 0xc0],
                &[0xc5, 0xfa, 0x10, 0x96, 0xc0, 0x16, 0x44, 0x00, 0xc5, 0xfa, 0x11, 0x86, 0xc0, 0x16, 0x44, 0x00, 0xc5, 0xfa, 0x5c, 0xc2],
            ),
        ],
    },
    // GPS turn lookup passes the node index, not the slot.
    Fix {
        name: "ui.gps-turn-node-index",
        writes: &[Write::Stub(
            0x2a7b3c4,
            &[0x48, 0x8b, 0x4c, 0x24, 0x78, 0x44, 0x89, 0xfa],
            &[0x48, 0x8b, 0x4c, 0x24, 0x78, 0x48, 0x8b, 0x41, 0x78, 0x44, 0x89, 0xfa, 0x48, 0xc1, 0xe2, 0x04, 0x8b, 0x14, 0x10],
        )],
    },
    // Traffic speed ramp-down reads the right variable.
    Fix {
        name: "vehicles.traffic-speed-ramp-down",
        writes: &[Write::Bytes(
            0x51b7630,
            &[0xc5, 0xfa, 0xc2, 0xd2, 0x01, 0xc4, 0xe3, 0x79, 0x4a, 0xc1, 0x20],
            &[0xc5, 0xfa, 0x5f, 0xc2, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90],
        )],
    },
    // Turret yaw stays within its limits.
    Fix {
        name: "weapons.turret-yaw-clamp",
        writes: &[Write::Stub(
            0x12e7834,
            &[
                0xc5, 0xf8, 0x28, 0x54, 0x24, 0x20, 0xc5, 0xea, 0x5d, 0xd3, 0xc5, 0xe2, 0xc2, 0xd9, 0x01, 0xc4,
                0xe3, 0x69, 0x4a, 0xc9, 0x30,
            ],
            &[
                0xc5, 0xf8, 0x28, 0x54, 0x24, 0x20, 0xc5, 0xea, 0x5d, 0xd3, 0xc5, 0xe2, 0xc2, 0xd9, 0x01, 0xc4,
                0xe3, 0x69, 0x4a, 0xc9, 0x30, 0x0f, 0xb6, 0x86, 0xd4, 0x00, 0x00, 0x00, 0xc5, 0xd2, 0x5d, 0xac,
                0xc6, 0xc8, 0x00, 0x00, 0x00, 0xc5, 0xd2, 0x5f, 0xac, 0xc6, 0xc4, 0x00, 0x00, 0x00,
            ],
        )],
    },
];

static STUB_PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn enabled_from(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn stub_code(body: &[u8], resume: u64) -> Vec<u8> {
    let mut code = Vec::with_capacity(body.len() + 14);
    code.extend_from_slice(body);
    code.extend_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    code.extend_from_slice(&resume.to_le_bytes());
    code
}

fn jump_to(site: u64, stub: u64, len: usize) -> Option<Vec<u8>> {
    if len < 5 {
        return None;
    }
    let disp = i32::try_from(stub as i64 - (site as i64 + 5)).ok()?;
    let mut out = vec![0x90u8; len];
    out[0] = 0xe9;
    out[1..5].copy_from_slice(&disp.to_le_bytes());
    Some(out)
}

fn place_stub(site: usize, code: &[u8]) -> Result<usize, String> {
    let slot = code.len().next_multiple_of(16);
    if slot > STUB_PAGE {
        return Err(format!("stub size {} exceeds page", code.len()));
    }
    let mut pages = STUB_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let idx = match pages
        .iter()
        .position(|&(page, used)| page.abs_diff(site) <= STUB_REACH && used + slot <= STUB_PAGE)
    {
        Some(idx) => idx,
        None => {
            let page = larp_loader::near_data(site, STUB_PAGE)
                .map_err(|e| format!("no near stub page: {e}"))?;
            pages.push((page, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[idx];
    let at = page + used;
    if i32::try_from(at as i64 - (site as i64 + 5)).is_err() {
        return Err(format!("stub at {at:#x} out of rel32 reach from {site:#x}"));
    }
    // SAFETY: `page` is our exclusively allocated `STUB_PAGE`-byte slab, made RW to write then RX.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(page as *const _, STUB_PAGE, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err("VirtualProtect(RWX) failed for stub page".into());
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        if VirtualProtect(page as *const _, STUB_PAGE, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err("VirtualProtect(RX) failed for stub page".into());
        }
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    pages[idx].1 = used + slot;
    Ok(at)
}

/// Checks every write of `fix` is within `image_size` and matches expected bytes.
///
/// # Safety
/// `base` points to at least `image_size` readable bytes of the mapped title image.
unsafe fn validate_fix(fix: &Fix, base: usize, image_size: usize) -> Result<(), String> {
    for (idx, write) in fix.writes.iter().enumerate() {
        let (Write::Bytes(rva, expect, _) | Write::Stub(rva, expect, _)) = *write;
        let off = rva as usize;
        let end = off.checked_add(expect.len()).ok_or_else(|| format!("write[{idx}] overflow"))?;
        if end > image_size {
            return Err(format!("write[{idx}] title+{rva:#x}..{end:#x} exceeds image size {image_size:#x}"));
        }
        // SAFETY: bounds checked against `image_size` above.
        let actual = unsafe { std::slice::from_raw_parts((base + off) as *const u8, expect.len()) };
        if actual != expect {
            return Err(format!("write[{idx}] byte mismatch at title+{rva:#x} (len {})", expect.len()));
        }
    }
    Ok(())
}

/// Installs the 13 non-weather retail `1.0.2.1` title fixes (default ON;
/// `LARP_TITLEFIXES=0` disables). Fails closed per fix if any expected byte
/// differs or any stub cannot be placed. Returns `(placed, total)`.
pub fn install(blake3_hex: &str, base: usize, image_size: usize) -> (usize, usize) {
    let total = FIXES.len();
    if !enabled_from(std::env::var("LARP_TITLEFIXES").ok().as_deref()) {
        tracing::info!("titlefixes: disabled (LARP_TITLEFIXES=0)");
        return (0, total);
    }
    if blake3_hex != RETAIL_BUILD {
        tracing::info!("titlefixes: skipped (not retail build 1.0.2.1)");
        return (0, total);
    }
    let mut placed = 0usize;
    for fix in FIXES {
        // SAFETY: exact verified retail image of `image_size` bytes mapped at `base`.
        if let Err(why) = unsafe { validate_fix(fix, base, image_size) } {
            tracing::warn!(fix = fix.name, %why, "titlefixes: skipped (fail-closed byte check)");
            continue;
        }
        let mut prepared: Vec<(usize, &'static [u8], Vec<u8>)> = Vec::with_capacity(fix.writes.len());
        let mut ok = true;
        for write in fix.writes {
            match *write {
                Write::Bytes(rva, expect, new) => {
                    prepared.push((base + rva as usize, expect, new.to_vec()));
                }
                Write::Stub(rva, expect, body) => {
                    let site = base + rva as usize;
                    let code = stub_code(body, (site + expect.len()) as u64);
                    match place_stub(site, &code).and_then(|stub| {
                        jump_to(site as u64, stub as u64, expect.len())
                            .ok_or_else(|| format!("rel32 overflow for title+{rva:#x}"))
                    }) {
                        Ok(jump) => prepared.push((site, expect, jump)),
                        Err(why) => {
                            tracing::warn!(fix = fix.name, %why, "titlefixes: skipped (stub placement failed)");
                            ok = false;
                            break;
                        }
                    }
                }
            }
        }
        if !ok {
            continue;
        }
        let mut applied_all = true;
        for (site, expect, replacement) in &prepared {
            // SAFETY: verified retail image before any title thread starts; bytes re-checked by `patch`.
            if let Err(why) = unsafe { larp_loader::patch(*site, expect, replacement) } {
                tracing::warn!(fix = fix.name, site = format_args!("{site:#x}"), %why, "titlefixes: patch write failed");
                applied_all = false;
                break;
            }
        }
        if applied_all {
            placed += 1;
        }
    }
    tracing::info!(placed, total, "titlefixes: applied non-weather 1.0.2.1 patches");
    println!("titlefixes     {placed}/{total} non-weather 1.0.2.1 patches applied");
    (placed, total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirteen_non_weather_fixes_are_sound_and_disjoint() {
        assert_eq!(FIXES.len(), 13);
        let mut spans = Vec::new();
        for fix in FIXES {
            assert!(!fix.name.starts_with("weather."), "weather fix leaked: {}", fix.name);
            assert!(!fix.writes.is_empty(), "{}", fix.name);
            for w in fix.writes {
                let (rva, len) = match *w {
                    Write::Bytes(rva, expect, new) => {
                        assert_eq!(expect.len(), new.len(), "{}", fix.name);
                        assert_ne!(expect, new, "{}", fix.name);
                        (rva, expect.len())
                    }
                    Write::Stub(rva, expect, body) => {
                        assert!(expect.len() >= 5, "{}", fix.name);
                        assert!(!body.is_empty(), "{}", fix.name);
                        (rva, expect.len())
                    }
                };
                spans.push((rva, rva + len as u32, fix.name));
            }
        }
        spans.sort();
        for pair in spans.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "overlapping patch spans: {pair:x?}");
        }
    }

    #[test]
    fn stub_ends_with_indirect_jump_back_and_rel32_jump_pads_nops() {
        let code = stub_code(&[0x90], 0x1122_3344_5566_7788);
        assert_eq!(code, [0x90, 0xff, 0x25, 0, 0, 0, 0, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]);
        assert_eq!(jump_to(0x1000, 0x2000, 7).unwrap(), [0xe9, 0xfb, 0x0f, 0, 0, 0x90, 0x90]);
        assert!(jump_to(0x1000, 0x2000, 4).is_none());
        assert!(jump_to(0x1000, 0x1_0000_0000, 5).is_none());
    }

    #[test]
    fn enabled_defaults_on_and_honors_kill_switch() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some("on")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some("off")));
        assert!(!enabled_from(Some("false")));
        assert!(!enabled_from(Some("no")));
    }

    #[test]
    fn validate_fix_fails_closed_on_mismatch_and_bounds() {
        static MULTI: Fix = Fix {
            name: "test.multi",
            writes: &[
                Write::Bytes(0x04, &[0x11, 0x22], &[0x90, 0x90]),
                Write::Bytes(0x10, &[0x33, 0x44], &[0x90, 0x90]),
            ],
        };
        let mut buf = [0u8; 32];
        buf[0x04..0x06].copy_from_slice(&[0x11, 0x22]);
        buf[0x10..0x12].copy_from_slice(&[0x33, 0x44]);
        // SAFETY: `buf` is 32 readable bytes.
        assert!(unsafe { validate_fix(&MULTI, buf.as_ptr() as usize, buf.len()) }.is_ok());
        // Corrupt second write: entire fix must fail validation.
        buf[0x11] = 0x55;
        assert!(unsafe { validate_fix(&MULTI, buf.as_ptr() as usize, buf.len()) }.is_err());
        // Short image size: fails bounds check before reading.
        assert!(unsafe { validate_fix(&MULTI, buf.as_ptr() as usize, 0x11) }.is_err());
    }

    #[test]
    fn install_skips_wrong_build_without_dereferencing_base() {
        assert_eq!(install("not-1.0.2.1", 0, 0), (0, 13));
    }
}
