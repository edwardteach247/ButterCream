// Adapted from Panzanella/linux-native (`nativ64-title/src/hooks/titlefixes.rs`,
// GPL-3.0-or-later, 13 non-weather retail build 1.0.2.1 fixes only).
// Weather fixes are intentionally omitted because ButterCream ships `weather.rs`.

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
    let rt_active = larp_hle::settings::rt_expected_active();
    let _ = apply_ray_scene_rest_if_rt_off(blake3_hex, base, image_size, rt_active);
    let _ = rt_local_shadows::install(blake3_hex, base, image_size);
    let _ = taa2_entity_mask::install(blake3_hex, base, image_size);
    let _ = frame_number_dither::install(blake3_hex, base, image_size);
    (placed, total)
}

/// Allocates a near-image RX slot of at most `max_len` bytes, calls `build(stub_addr)`
/// to assemble position-dependent `rel32`/`disp32` code at its final address, writes
/// it RX, and flushes the instruction cache.
fn place_stub_with<F>(site: usize, max_len: usize, build: F) -> Result<usize, String>
where
    F: FnOnce(usize) -> Result<Vec<u8>, String>,
{
    let reserve = max_len.next_multiple_of(16);
    if reserve > STUB_PAGE {
        return Err(format!("stub reserve {reserve} exceeds page"));
    }
    let mut pages = STUB_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let idx = match pages
        .iter()
        .position(|&(page, used)| page.abs_diff(site) <= STUB_REACH && used + reserve <= STUB_PAGE)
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
    let code = build(at)?;
    let slot = code.len().next_multiple_of(16);
    if slot > reserve || used + slot > STUB_PAGE {
        return Err(format!("stub length {} exceeded reserve {reserve}", code.len()));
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

/// Checks `image[rva..rva+expected.len()] == expected` safely against `image_size`.
///
/// # Safety
/// `base` points to at least `image_size` readable bytes of the mapped title image.
unsafe fn matches_rva(base: usize, image_size: usize, rva: usize, expected: &[u8]) -> bool {
    let Some(end) = rva.checked_add(expected.len()) else {
        return false;
    };
    if end > image_size {
        return false;
    }
    let addr = larp_loader::larp_titledb::rvadb::resolve_rva(base, rva);
    // SAFETY: bounds verified against `image_size` above.
    unsafe { std::slice::from_raw_parts(addr as *const u8, expected.len()) == expected }
}

/// `NS3-8.2 #6a` (`20-tequila 8b057b40`, `GPL-3.0-or-later`): when ray tracing is
/// off, routes the per-frame ray-scene task down its own short menu path and
/// reports no private queue (7 bytes, byte-verified and fail-closed).
pub(crate) fn apply_ray_scene_rest_if_rt_off(
    blake3_hex: &str,
    base: usize,
    image_size: usize,
    rt_active: bool,
) -> bool {
    ray_scene_rest::apply_if_rt_off(blake3_hex, base, image_size, rt_active)
}

mod ray_scene_rest {
    use larp_loader::larp_titledb::rvadb::{resolve_rva, w24::ray_scene_rest as rva};

    use super::{RETAIL_BUILD, enabled_from, matches_rva};

    pub(super) fn should_apply(rt_active: bool, titlefixes_on: bool, retail: bool) -> bool {
        !rt_active && titlefixes_on && retail
    }

    pub(super) fn apply_if_rt_off(
        blake3_hex: &str,
        base: usize,
        image_size: usize,
        rt_active: bool,
    ) -> bool {
        let on = enabled_from(std::env::var("LARP_TITLEFIXES").ok().as_deref());
        let retail = blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD);
        if !should_apply(rt_active, on, retail) || base == 0 {
            if rt_active && retail && on {
                tracing::debug!("ray_scene_rest: inactive (ray tracing active)");
            }
            return false;
        }
        let checks: [(usize, &[u8]); 5] = [
            (rva::IN_FULL_RVA, &rva::IN_FULL_ORIG),
            (rva::IN_FULL_CALL_RVA, &rva::IN_FULL_CALL_ORIG),
            (rva::TASK_SHORT_RVA, &rva::TASK_SHORT_ORIG),
            (rva::OWN_QUEUE_RVA, &rva::OWN_QUEUE_ORIG),
            (rva::OWN_QUEUE_STORE_RVA, &rva::OWN_QUEUE_STORE_ORIG),
        ];
        for (off, expect) in checks {
            // SAFETY: caller passes mapped retail image of `image_size` bytes.
            if !unsafe { matches_rva(base, image_size, off, expect) } {
                tracing::warn!(
                    rva = format_args!("{off:#x}"),
                    "ray_scene_rest: skipped (fail-closed retail byte mismatch)"
                );
                return false;
            }
        }
        let p0 = resolve_rva(base, rva::IN_FULL_RVA);
        let p1 = resolve_rva(base, rva::OWN_QUEUE_RVA);
        // SAFETY: all 5 retail sites verified above; single-threaded pre-launch.
        let r0 = unsafe { larp_loader::patch(p0, &rva::IN_FULL_ORIG, &rva::IN_FULL_PATCH) };
        if let Err(why) = r0 {
            tracing::warn!(%why, "ray_scene_rest: IN_FULL patch failed");
            return false;
        }
        // SAFETY: as above; if the second write fails, revert the first so state stays atomic.
        let r1 = unsafe { larp_loader::patch(p1, &rva::OWN_QUEUE_ORIG, &rva::OWN_QUEUE_PATCH) };
        if let Err(why) = r1 {
            let _ = unsafe { larp_loader::patch(p0, &rva::IN_FULL_PATCH, &rva::IN_FULL_ORIG) };
            tracing::warn!(%why, "ray_scene_rest: OWN_QUEUE patch failed; reverted IN_FULL");
            return false;
        }
        tracing::info!("ray_scene_rest: RT is off; skipping per-frame ray-scene task (7 bytes)");
        true
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn gate_requires_rt_off_retail_and_enabled() {
            assert!(should_apply(false, true, true));
            assert!(!should_apply(true, true, true));
            assert!(!should_apply(false, false, true));
            assert!(!should_apply(false, true, false));
        }

        #[test]
        fn fails_closed_on_mismatched_bytes_and_short_image() {
            let buf = vec![0xCCu8; 0x100];
            assert!(!apply_if_rt_off(RETAIL_BUILD, buf.as_ptr() as usize, buf.len(), false));
            assert!(!apply_if_rt_off("other", 0, 0, false));
            assert!(!apply_if_rt_off(RETAIL_BUILD, 0x1000, 0x400_0000, true));
        }
    }
}

/// Clean-room retail `1.0.2.1` `#30` patch (`NS3-8.1 #7b`): disables
/// `g_bRTConstantCostShadows` and `g_bRTHairShadowMask` when `rt_local_shadows`
/// is above Low so local shadows stay linear `0..255` instead of `8x8` packed
/// penumbra blocks. Fully compatible with `hair.rs`'s unconditional bit-28 fix.
mod rt_local_shadows {
    use larp_loader::larp_titledb::rvadb::{resolve_rva, w24::rt_local_shadows as rva};

    use super::{RETAIL_BUILD, matches_rva};

    pub(super) fn install(blake3_hex: &str, base: usize, image_size: usize) -> bool {
        if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) || base == 0 {
            return false;
        }
        // SAFETY: mapped retail image of `image_size` bytes before title launch.
        let ok = unsafe {
            matches_rva(base, image_size, rva::XOR_ECX_RVA, &rva::XOR_ECX_ORIG)
                && matches_rva(
                    base,
                    image_size,
                    rva::CONST_COST_AND_HAIR_RVA,
                    &rva::CONST_COST_AND_HAIR_ORIG,
                )
        };
        if !ok {
            tracing::warn!("rt_local_shadows: skipped (fail-closed retail byte mismatch)");
            return false;
        }
        let target = resolve_rva(base, rva::CONST_COST_AND_HAIR_RVA);
        // SAFETY: `cl == 0` verified at `XOR_ECX_RVA` and 12-byte site verified above.
        match unsafe {
            larp_loader::patch(
                target,
                &rva::CONST_COST_AND_HAIR_ORIG,
                &rva::CONST_COST_AND_HAIR_PATCH,
            )
        } {
            Ok(()) => {
                tracing::info!(
                    "rt_local_shadows: linear 0..255 RT local shadows active (hair.rs bit-28 preserved)"
                );
                true
            }
            Err(why) => {
                tracing::warn!(%why, "rt_local_shadows: patch failed");
                false
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn rejects_wrong_build_and_short_image() {
            assert!(!install("wrong", 0, 0));
            let buf = vec![0xCCu8; 64];
            assert!(!install(RETAIL_BUILD, buf.as_ptr() as usize, buf.len()));
        }
    }
}

/// Clean-room retail `1.0.2.1` `#32(2)` patch (`NS3-8.1 #7c`): routes TAA2
/// EntityMask through the resolution-aware pass whenever render != display
/// (`is_render_ne_display() != 0`), leaving 1:1 scale 100% stock.
mod taa2_entity_mask {
    use larp_loader::larp_titledb::rvadb::{resolve_rva, w24::taa2_entity_mask as rva};

    use super::{RETAIL_BUILD, jump_to, matches_rva, place_stub_with};

    const MAX_STUB_LEN: usize = 256;

    struct CodeBuf {
        stub_addr: usize,
        bytes: Vec<u8>,
        fixups: Vec<(usize, usize)>,
        labels: Vec<Option<usize>>,
    }

    impl CodeBuf {
        fn new(stub_addr: usize) -> Self {
            Self {
                stub_addr,
                bytes: Vec::with_capacity(MAX_STUB_LEN),
                fixups: Vec::new(),
                labels: Vec::new(),
            }
        }

        fn emit(&mut self, data: &[u8]) {
            self.bytes.extend_from_slice(data);
        }

        fn label(&mut self) -> usize {
            let id = self.labels.len();
            self.labels.push(None);
            id
        }

        fn bind(&mut self, id: usize) {
            self.labels[id] = Some(self.bytes.len());
        }

        fn jcc_fwd(&mut self, short_op: u8, target: usize) {
            debug_assert!((0x70..=0x7F).contains(&short_op));
            self.bytes.push(0x0F);
            self.bytes.push(0x80 | (short_op - 0x70));
            self.fixups.push((self.bytes.len(), target));
            self.bytes.extend_from_slice(&[0; 4]);
        }

        fn jmp_fwd(&mut self, target: usize) {
            self.bytes.push(0xE9);
            self.fixups.push((self.bytes.len(), target));
            self.bytes.extend_from_slice(&[0; 4]);
        }

        fn emit_rel32(&mut self, prefix: &[u8], target_addr: usize) -> Result<(), String> {
            self.emit(prefix);
            let next_ip = self
                .stub_addr
                .checked_add(self.bytes.len() + 4)
                .ok_or("rel32 next_ip overflow")?;
            let disp = i32::try_from(target_addr as i64 - next_ip as i64)
                .map_err(|_| format!("rel32 overflow from {next_ip:#x} to {target_addr:#x}"))?;
            self.emit(&disp.to_le_bytes());
            Ok(())
        }

        fn call_rva(&mut self, base: usize, target_rva: usize) -> Result<(), String> {
            self.emit_rel32(&[0xE8], resolve_rva(base, target_rva))
        }

        fn jmp_rva(&mut self, base: usize, target_rva: usize) -> Result<(), String> {
            self.emit_rel32(&[0xE9], resolve_rva(base, target_rva))
        }

        fn rip_load_u16_eax(&mut self, base: usize, target_rva: usize) -> Result<(), String> {
            self.emit_rel32(&[0x0F, 0xB7, 0x05], resolve_rva(base, target_rva))
        }

        fn finish(mut self) -> Result<Vec<u8>, String> {
            for (pos, id) in self.fixups {
                let dst = self.labels[id].ok_or("unbound local label")?;
                let rel = i32::try_from(dst as isize - (pos as isize + 4))
                    .map_err(|_| "local rel32 overflow")?;
                self.bytes[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
            }
            Ok(self.bytes)
        }
    }

    fn emit_clear_uav_slot_r14(cb: &mut CodeBuf, base: usize, slot_rva: usize) -> Result<(), String> {
        let skip = cb.label();
        cb.rip_load_u16_eax(base, slot_rva)?;
        cb.emit(&[0x85, 0xC0]); // test eax, eax
        cb.jcc_fwd(0x74, skip); // jz skip
        cb.emit(&[0x89, 0xC2]); // mov edx, eax
        cb.emit(&[0xC1, 0xEA, 0x02]); // shr edx, 2
        // cmp qword ptr [r14 + rdx*8 + 0x39c0], 0
        cb.emit(&[0x49, 0x83, 0xBC, 0xD6, 0xC0, 0x39, 0x00, 0x00, 0x00]);
        cb.jcc_fwd(0x74, skip); // jz skip
        // mov qword ptr [r14 + rdx*8 + 0x39c0], 0
        cb.emit(&[0x49, 0xC7, 0x84, 0xD6, 0xC0, 0x39, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        // mark dirty bit (0x10 << (slot & 3)) in [r14 + 0x20]
        cb.emit(&[0x88, 0xC1]); // mov cl, al
        cb.emit(&[0x80, 0xE1, 0x03]); // and cl, 3
        cb.emit(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // mov eax, 0x10
        cb.emit(&[0x48, 0xD3, 0xE0]); // shl rax, cl
        cb.emit(&[0x49, 0x09, 0x46, 0x20]); // or qword ptr [r14 + 0x20], rax
        cb.bind(skip);
        Ok(())
    }

    fn build_site1_stub(base: usize, stub_addr: usize) -> Result<Vec<u8>, String> {
        let mut cb = CodeBuf::new(stub_addr);
        let scaled = cb.label();
        let store = cb.label();
        // `rsp % 16 == 0` inside TAA2::Dispatch; save `rcx` across `is_render_ne_display`.
        cb.emit(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30
        cb.emit(&[0x48, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp + 0x20], rcx
        cb.call_rva(base, rva::IS_RENDER_NE_DISPLAY_RVA)?;
        cb.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp + 0x20]
        cb.emit(&[0x48, 0x83, 0xC4, 0x30]); // add rsp, 0x30
        cb.emit(&[0x84, 0xC0]); // test al, al
        cb.jcc_fwd(0x75, scaled); // jnz scaled
        // 1:1 scale: stock `movzx eax, byte ptr [rsp + 0x180]`
        cb.emit(&[0x0F, 0xB6, 0x84, 0x24, 0x80, 0x01, 0x00, 0x00]);
        cb.jmp_fwd(store);
        cb.bind(scaled);
        cb.emit(&[0x31, 0xC0]); // xor eax, eax
        cb.bind(store);
        cb.emit(&[0x89, 0x87, 0x00, 0x01, 0x00, 0x00]); // mov [rdi + 0x100], eax
        cb.jmp_rva(base, rva::SITE1_RESUME_RVA)?;
        cb.finish()
    }

    fn build_site2_stub(base: usize, stub_addr: usize) -> Result<Vec<u8>, String> {
        let mut cb = CodeBuf::new(stub_addr);
        let scaled = cb.label();
        let done = cb.label();
        // `rsp % 16 == 0`, `rcx = &params`, `r14 = ctx`.
        cb.emit(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30
        cb.emit(&[0x48, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp + 0x20], rcx
        cb.call_rva(base, rva::IS_RENDER_NE_DISPLAY_RVA)?;
        cb.emit(&[0x84, 0xC0]); // test al, al
        cb.jcc_fwd(0x75, scaled); // jnz scaled
        cb.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp + 0x20]
        cb.call_rva(base, rva::BIND_COMMON_AND_MASK_RVA)?;
        cb.jmp_fwd(done);
        cb.bind(scaled);
        cb.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp + 0x20]
        cb.emit(&[0x0F, 0xB6, 0x41, 0x60]); // movzx eax, byte ptr [rcx + 0x60]
        cb.emit(&[0x88, 0x44, 0x24, 0x28]); // mov [rsp + 0x28], al
        cb.emit(&[0xC6, 0x41, 0x60, 0x00]); // mov byte ptr [rcx + 0x60], 0
        cb.call_rva(base, rva::BIND_COMMON_AND_MASK_RVA)?;
        cb.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp + 0x20]
        cb.emit(&[0x0F, 0xB6, 0x44, 0x24, 0x28]); // movzx eax, byte ptr [rsp + 0x28]
        cb.emit(&[0x88, 0x41, 0x60]); // mov byte ptr [rcx + 0x60], al
        emit_clear_uav_slot_r14(&mut cb, base, rva::EM_UAV_SLOT0_RVA)?;
        emit_clear_uav_slot_r14(&mut cb, base, rva::EM_UAV_SLOT1_RVA)?;
        cb.bind(done);
        cb.emit(&[0x48, 0x83, 0xC4, 0x30]); // add rsp, 0x30
        cb.jmp_rva(base, rva::SITE2_RESUME_RVA)?;
        cb.finish()
    }

    fn build_site3_stub(base: usize, stub_addr: usize) -> Result<Vec<u8>, String> {
        let mut cb = CodeBuf::new(stub_addr);
        let scaled = cb.label();
        let call_em = cb.label();
        let done = cb.label();
        // `rsp % 16 == 0`, `rcx = &params`, `rdi = TAA2 this`.
        cb.emit(&[0x53, 0x56]); // push rbx; push rsi
        cb.emit(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30
        cb.emit(&[0x48, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp + 0x20], rcx
        cb.call_rva(base, rva::IS_RENDER_NE_DISPLAY_RVA)?;
        cb.emit(&[0x84, 0xC0]); // test al, al
        cb.jcc_fwd(0x75, scaled); // jnz scaled
        cb.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp + 0x20]
        cb.call_rva(base, rva::COPY_ENTITY_MASK_RVA)?;
        cb.jmp_fwd(done);
        cb.bind(scaled);
        cb.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp + 0x20]
        cb.emit(&[0x80, 0x79, 0x60, 0x01]); // cmp byte ptr [rcx + 0x60], 1
        cb.jcc_fwd(0x75, done); // jnz done
        cb.emit(&[0xC7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00]); // [rdi+0x100] = 1
        cb.emit(&[0x0F, 0xB7, 0xB7, 0x6A, 0x03, 0x00, 0x00]); // movzx esi, word ptr [rdi + 0x36a]
        cb.emit(&[0x85, 0xF6]); // test esi, esi
        cb.jcc_fwd(0x74, call_em); // jz call_em
        cb.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rax, gs:[0x58]
        cb.emit(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
        cb.emit(&[0x48, 0x8B, 0x98, 0xA8, 0x12, 0x00, 0x00]); // mov rbx, [rax + 0x12a8]
        cb.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
        cb.emit(&[0x89, 0xF2]); // mov edx, esi
        cb.emit(&[0x4C, 0x8D, 0x87, 0xB8, 0x00, 0x00, 0x00]); // lea r8, [rdi + 0xb8]
        cb.emit(&[0x41, 0xB9, 0xD0, 0x00, 0x00, 0x00]); // mov r9d, 0xd0
        cb.call_rva(base, rva::ALLOC_INLINE_CB_RVA)?;
        cb.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
        cb.emit(&[0x89, 0xF2]); // mov edx, esi
        cb.emit(&[0x49, 0x89, 0xC0]); // mov r8, rax
        cb.call_rva(base, rva::BIND_INLINE_CB_RVA)?;
        cb.emit(&[0xC1, 0xEE, 0x02]); // shr esi, 2
        cb.emit(&[0x66, 0xC7, 0x84, 0x73, 0xC0, 0x70, 0x00, 0x00, 0x00, 0x00]); // [rbx+rsi*2+0x70c0] = 0
        cb.bind(call_em);
        cb.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp + 0x20]
        cb.call_rva(base, rva::RUN_FULL_ENTITY_MASK_RVA)?;
        cb.bind(done);
        cb.emit(&[0x48, 0x83, 0xC4, 0x30]); // add rsp, 0x30
        cb.emit(&[0x5E, 0x5B]); // pop rsi; pop rbx
        cb.jmp_rva(base, rva::SITE3_RESUME_RVA)?;
        cb.finish()
    }

    pub(super) fn install(blake3_hex: &str, base: usize, image_size: usize) -> bool {
        if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) || base == 0 {
            return false;
        }
        let checks: [(usize, &[u8]); 4] = [
            (rva::IS_RENDER_NE_DISPLAY_RVA, &rva::IS_RENDER_NE_DISPLAY_ORIG),
            (rva::SITE1_RVA, &rva::SITE1_ORIG),
            (rva::SITE2_RVA, &rva::SITE2_ORIG),
            (rva::SITE3_RVA, &rva::SITE3_ORIG),
        ];
        for (off, expect) in checks {
            // SAFETY: mapped retail image of `image_size` bytes before title threads start.
            if !unsafe { matches_rva(base, image_size, off, expect) } {
                tracing::warn!(
                    rva = format_args!("{off:#x}"),
                    "taa2_entity_mask: skipped (fail-closed retail byte mismatch)"
                );
                return false;
            }
        }
        // Build all 3 stubs before patching any site so failure leaves the image untouched.
        let s1 = resolve_rva(base, rva::SITE1_RVA);
        let s2 = resolve_rva(base, rva::SITE2_RVA);
        let s3 = resolve_rva(base, rva::SITE3_RVA);
        let prepared = (|| -> Result<[(usize, &'static [u8], Vec<u8>); 3], String> {
            let p1 = place_stub_with(s1, MAX_STUB_LEN, |at| build_site1_stub(base, at))?;
            let j1 = jump_to(s1 as u64, p1 as u64, rva::SITE1_ORIG.len())
                .ok_or("site1 rel32 overflow")?;
            let p2 = place_stub_with(s2, MAX_STUB_LEN, |at| build_site2_stub(base, at))?;
            let j2 = jump_to(s2 as u64, p2 as u64, rva::SITE2_ORIG.len())
                .ok_or("site2 rel32 overflow")?;
            let p3 = place_stub_with(s3, MAX_STUB_LEN, |at| build_site3_stub(base, at))?;
            let j3 = jump_to(s3 as u64, p3 as u64, rva::SITE3_ORIG.len())
                .ok_or("site3 rel32 overflow")?;
            Ok([
                (s1, &rva::SITE1_ORIG[..], j1),
                (s2, &rva::SITE2_ORIG[..], j2),
                (s3, &rva::SITE3_ORIG[..], j3),
            ])
        })();
        let writes = match prepared {
            Ok(w) => w,
            Err(why) => {
                tracing::warn!(%why, "taa2_entity_mask: skipped (stub preparation failed)");
                return false;
            }
        };
        let mut done: Vec<(usize, &'static [u8], Vec<u8>)> = Vec::with_capacity(3);
        for (site, orig, jmp) in writes {
            // SAFETY: all 3 sites verified above; single-threaded pre-launch.
            if let Err(why) = unsafe { larp_loader::patch(site, orig, &jmp) } {
                for (prev_site, prev_orig, prev_jmp) in done {
                    let _ = unsafe { larp_loader::patch(prev_site, &prev_jmp, prev_orig) };
                }
                tracing::warn!(%why, "taa2_entity_mask: patch write failed; rolled back");
                return false;
            }
            done.push((site, orig, jmp));
        }
        tracing::info!("taa2_entity_mask: scaled TAA2 EntityMask rerouted (1:1 scale untouched)");
        true
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn stubs_assemble_within_budget_and_jump_back_to_resume() {
            let base = 0x1000_0000usize;
            let stub = 0x1B00_0000usize;
            for (code, resume_rva) in [
                (build_site1_stub(base, stub).unwrap(), rva::SITE1_RESUME_RVA),
                (build_site2_stub(base, stub).unwrap(), rva::SITE2_RESUME_RVA),
                (build_site3_stub(base, stub).unwrap(), rva::SITE3_RESUME_RVA),
            ] {
                assert!(code.len() <= MAX_STUB_LEN, "stub len {} > {MAX_STUB_LEN}", code.len());
                let n = code.len();
                assert_eq!(code[n - 5], 0xE9);
                let disp = i32::from_le_bytes(code[n - 4..n].try_into().unwrap());
                let target = stub.wrapping_add(n).wrapping_add_signed(disp as isize);
                assert_eq!(target, resolve_rva(base, resume_rva));
            }
        }

        #[test]
        fn rejects_wrong_build_and_short_image() {
            assert!(!install("other", 0, 0));
            let buf = vec![0xCCu8; 64];
            assert!(!install(RETAIL_BUILD, buf.as_ptr() as usize, buf.len()));
        }
    }
}

/// Clean-room `44-lumegx PR #320` (`72e1d6a`, `NS3-8.1 #10`): advances the
/// title's shader frame-number getter modulo `576` from `g_frame_index` when
/// built-in TAA is off under an external upscaler (FSR / DLSS), preventing
/// frozen tree-fade dither dot grids.
mod frame_number_dither {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use larp_loader::larp_titledb::rvadb::{resolve_rva, w24::frame_number as rva};

    use super::RETAIL_BUILD;

    static ORIG_FN: AtomicUsize = AtomicUsize::new(0);
    static G_TAA_PTR: AtomicUsize = AtomicUsize::new(0);
    static G_FRAME_INDEX_PTR: AtomicUsize = AtomicUsize::new(0);

    #[inline]
    pub(super) fn dither_frame_from_index(raw: u64) -> u32 {
        if raw == u64::MAX {
            0
        } else {
            (raw % u64::from(rva::DITHER_PERIOD)) as u32
        }
    }

    extern "system" fn frame_number_detour() -> u32 {
        let g_taa_addr = G_TAA_PTR.load(Ordering::Acquire);
        let g_fi_addr = G_FRAME_INDEX_PTR.load(Ordering::Acquire);
        let orig_addr = ORIG_FN.load(Ordering::Acquire);
        if g_taa_addr != 0 && g_fi_addr != 0 {
            // SAFETY: pointers refer to verified `.data` globals of the live mapped retail image.
            let g_taa = unsafe { (g_taa_addr as *const u8).read_volatile() };
            if g_taa != 1 && larp_hle::dlss::external_active() {
                // SAFETY: verified `.data` `u64` frame index global.
                let raw = unsafe { (g_fi_addr as *const u64).read_volatile() };
                return dither_frame_from_index(raw);
            }
        }
        // SAFETY: initialized to detour trampoline before hook activation.
        let orig: extern "system" fn() -> u32 = unsafe { std::mem::transmute(orig_addr) };
        orig()
    }

    #[inline]
    pub(super) fn matches_cmp_g_taa(
        insn_addr: usize,
        bytes: &[u8; 7],
        expected_g_taa_addr: usize,
    ) -> bool {
        if bytes[0] != rva::FN_CMP_TAA_ORIG[0]
            || bytes[1] != rva::FN_CMP_TAA_ORIG[1]
            || bytes[6] != rva::FN_CMP_TAA_ORIG[6]
        {
            return false;
        }
        let disp = i32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]) as isize;
        insn_addr.wrapping_add(7).wrapping_add_signed(disp) == expected_g_taa_addr
    }

    pub(super) fn install(blake3_hex: &str, base: usize, image_size: usize) -> bool {
        if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) || base == 0 {
            return false;
        }
        let raw_target = resolve_rva(base, rva::FN_RVA);
        let g_taa_addr = resolve_rva(base, rva::G_TAA_RVA);
        let probe_len = rva::FN_ENTRY.len() + rva::FN_CMP_TAA_ORIG.len();
        // SAFETY: mapped retail image of `image_size` bytes before title threads start.
        let (target, bolt_followed) = match unsafe {
            larp_loader::larp_titledb::TitleDb::follow_bolt_trampoline(
                base,
                image_size,
                raw_target,
                probe_len,
            )
        } {
            Some(dest) => (dest, true),
            None => (raw_target, false),
        };
        let target_rva = match target.checked_sub(base) {
            Some(r) if r.checked_add(probe_len).is_some_and(|end| end <= image_size) => r,
            _ => {
                tracing::warn!("frame_number_dither: skipped (target out of image bounds)");
                return false;
            }
        };
        // SAFETY: `[target, target + probe_len)` is verified inside `[base, base + image_size)`.
        let ok = unsafe {
            let entry = std::slice::from_raw_parts(target as *const u8, rva::FN_ENTRY.len());
            let cmp_bytes: [u8; 7] =
                std::slice::from_raw_parts((target + rva::FN_ENTRY.len()) as *const u8, 7)
                    .try_into()
                    .unwrap_or([0; 7]);
            let cmp_ok = if bolt_followed {
                matches_cmp_g_taa(target + rva::FN_ENTRY.len(), &cmp_bytes, g_taa_addr)
            } else {
                cmp_bytes == rva::FN_CMP_TAA_ORIG
            };
            entry == rva::FN_ENTRY && cmp_ok && target_rva + probe_len <= image_size
        };
        if !ok {
            tracing::warn!("frame_number_dither: skipped (fail-closed retail byte mismatch)");
            return false;
        }
        G_TAA_PTR.store(g_taa_addr, Ordering::Release);
        G_FRAME_INDEX_PTR.store(resolve_rva(base, rva::G_FRAME_INDEX_RVA), Ordering::Release);
        // SAFETY: verified 5-byte entry prologue with zero RIP-relative bytes; single-threaded pre-launch.
        match unsafe {
            larp_loader::detour(
                target,
                &rva::FN_ENTRY,
                &[],
                frame_number_detour as *const () as usize,
                &ORIG_FN,
            )
        } {
            Ok(()) => {
                tracing::info!(
                    bolt_followed,
                    "frame_number_dither: advancing shader frame number mod 576 under external upscalers"
                );
                true
            }
            Err(why) => {
                tracing::warn!(%why, "frame_number_dither: detour failed");
                false
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn dither_frame_wraps_at_576_and_maps_sentinel_to_zero() {
            assert_eq!(dither_frame_from_index(u64::MAX), 0);
            assert_eq!(dither_frame_from_index(0), 0);
            assert_eq!(dither_frame_from_index(575), 575);
            assert_eq!(dither_frame_from_index(576), 0);
            assert_eq!(dither_frame_from_index(577), 1);
        }

        #[test]
        fn cmp_g_taa_matcher_accepts_retail_and_bolt_relocated_rip_disp() {
            let base = 0x1_4000_0000usize;
            let g_taa = resolve_rva(base, rva::G_TAA_RVA);
            assert!(matches_cmp_g_taa(
                resolve_rva(base, rva::FN_CMP_TAA_RVA),
                &rva::FN_CMP_TAA_ORIG,
                g_taa
            ));
            let bolt_insn = resolve_rva(base, 0x0B40_1234);
            let disp = (g_taa as isize - (bolt_insn + 7) as isize) as i32;
            let mut relocated = rva::FN_CMP_TAA_ORIG;
            relocated[2..6].copy_from_slice(&disp.to_le_bytes());
            assert!(matches_cmp_g_taa(bolt_insn, &relocated, g_taa));
            relocated[6] = 2;
            assert!(!matches_cmp_g_taa(bolt_insn, &relocated, g_taa));
        }

        #[test]
        fn rejects_wrong_build_and_short_image() {
            assert!(!install("other", 0, 0));
            let buf = vec![0xCCu8; 64];
            assert!(!install(RETAIL_BUILD, buf.as_ptr() as usize, buf.len()));
        }
    }
}

// ---------------------------------------------------------------------------
// Retail 1.0.2.1 NULL-pointer crash-guard detours (`W11A++-14`, `65-sixmoon`)
// ---------------------------------------------------------------------------

mod null_guards {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use super::{RETAIL_BUILD, enabled_from};

    // Guard 3: Unloaded object details NULL+0x10 detour (`+0x542fc00`, `65-sixmoon missing_info.rs`).
    const DETAILS_HELPER: usize = 0x0542_fc00;
    const DETAILS_CODE: [u8; 18] = [
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0x47, 0x85, 0xA3, 0xFF, 0x48, 0x83, 0xC0, 0x10, 0x48, 0x83,
        0xC4, 0x28, 0xC3,
    ];
    const DETAILS_LOOKUP: usize = 0x04e6_8150;

    static DETAILS_LOOKUP_AT: AtomicUsize = AtomicUsize::new(0);
    static DETAILS_MISSES: AtomicU64 = AtomicU64::new(0);
    static DETAILS_NOTHING: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];

    extern "system" fn details_guard(id: u32) -> usize {
        // SAFETY: initialized to verified retail lookup before patching `+0x542fc00`.
        let lookup: extern "system" fn(u32) -> usize =
            unsafe { std::mem::transmute(DETAILS_LOOKUP_AT.load(Ordering::Acquire)) };
        match lookup(id) {
            0 => {
                let n = DETAILS_MISSES.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(
                        id = format_args!("{id:#x}"),
                        n,
                        "title: unloaded object details lookup returned null; returning zero block (avoids +0x9679b9 crash)"
                    );
                }
                DETAILS_NOTHING.as_ptr() as usize
            }
            found => found + 0x10,
        }
    }

    fn details_jump() -> [u8; 18] {
        let mut code = [0xCC; 18];
        code[..6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
        code[6..14].copy_from_slice(&(details_guard as *const () as usize as u64).to_le_bytes());
        code
    }

    // Guard 4: Vehicle occupant missing-tasks NULL+0x650 detour (`+0x4bebb5b`, `65-sixmoon missing_tasks.rs`).
    const TASKS_SITE: usize = 0x04be_bb5b;
    const TASKS_CODE: [u8; 12] = [
        0xE8, 0x90, 0x55, 0x1B, 0x00, 0x48, 0x8B, 0x80, 0x50, 0x06, 0x00, 0x00,
    ];
    const TASKS_LOOKUP: usize = 0x04da_10f0;
    const TASKS_OFF: usize = 0x650;

    static TASKS_LOOKUP_AT: AtomicUsize = AtomicUsize::new(0);
    static TASKS_MISSES: AtomicU64 = AtomicU64::new(0);
    static TASKS_BUSY: [AtomicU64; 16] = {
        let mut t = [const { AtomicU64::new(0) }; 16];
        t[0x20 / 8] = AtomicU64::new(1);
        t
    };

    extern "system" fn tasks_guard(entity: u32) -> usize {
        // SAFETY: initialized to verified retail lookup before patching `+0x4bebb5b`.
        let lookup: extern "system" fn(u32) -> usize =
            unsafe { std::mem::transmute(TASKS_LOOKUP_AT.load(Ordering::Acquire)) };
        match lookup(entity) {
            0 => {
                let n = TASKS_MISSES.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(
                        entity = format_args!("{entity:#x}"),
                        n,
                        "title: vehicle occupant has no tasks block; treating as busy (avoids +0x4bebb60 crash)"
                    );
                }
                TASKS_BUSY.as_ptr() as usize
            }
            // SAFETY: non-null occupant returned by retail lookup; matches stock `[rax + 0x650]`.
            found => unsafe { ((found + TASKS_OFF) as *const usize).read() },
        }
    }

    fn tasks_call() -> [u8; 12] {
        let mut code = [0u8; 12];
        code[..2].copy_from_slice(&[0x48, 0xB8]);
        code[2..10].copy_from_slice(&(tasks_guard as *const () as usize as u64).to_le_bytes());
        code[10..].copy_from_slice(&[0xFF, 0xD0]);
        code
    }

    // Guard 5: GC mark-object NULL / low-sentinel / tagged cell header guard (`+0x6e03d8`, GH #71, GH #72).
    // In `gc_mark_obj` (`title+0x06e0250`), the nursery branch (`+0x6e0299`) skips to the epilogue
    // (`+0x6e039a`) on `al & 0x02 != 0` and masks/stores on `al & 0x01 != 0`, whereas the old-gen
    // branch (`+0x6e02f8`) only checks `al & 0x01` and then re-reads `mov rax, [rsi]` at `+0x6e03d8`
    // before `mov rbx, [rax + 0x8]` with no low-address or tag-bit check.
    // - GH #71 (6.11.1, vanilla): `*rsi == 0x0` -> fault reading `0x8`.
    // - GH #72 (6.11.2, frame 591166): `*rsi == 0x2` -> fault reading `0xa` inside stub `+0x08`.
    // Skip cleanly to the epilogue (`+0x6e039a`) when `rax < 0x10000` or `(rax & 0x3) != 0`.
    const GC_MARK_SITE: usize = 0x006E_03D8;
    const GC_MARK_CODE: [u8; 7] = [0x48, 0x8B, 0x06, 0x48, 0x8B, 0x58, 0x08];
    const GC_MARK_RESUME: usize = 0x006E_03DF;
    const GC_MARK_EPILOGUE: usize = 0x006E_039A;
    static GC_MARK_NULL_SKIPS: AtomicU64 = AtomicU64::new(0);

    fn gc_mark_stub(counter_addr: usize, resume_addr: usize, epilogue_addr: usize) -> [u8; 61] {
        let mut s = [0u8; 61];
        // 0x00: mov rax, [rsi]
        s[0..3].copy_from_slice(&[0x48, 0x8B, 0x06]);
        // 0x03: cmp rax, 0x10000
        s[3..9].copy_from_slice(&[0x48, 0x3D, 0x00, 0x00, 0x01, 0x00]);
        // 0x09: jb +0x16 (.skip at 0x21)
        s[9..11].copy_from_slice(&[0x72, 0x16]);
        // 0x0B: test al, 0x03
        s[11..13].copy_from_slice(&[0xA8, 0x03]);
        // 0x0D: jnz +0x12 (.skip at 0x21)
        s[13..15].copy_from_slice(&[0x75, 0x12]);
        // 0x0F: mov rbx, [rax + 0x8]
        s[15..19].copy_from_slice(&[0x48, 0x8B, 0x58, 0x08]);
        // 0x13: jmp qword ptr [rip + 0] (resume)
        s[19..25].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
        s[25..33].copy_from_slice(&(resume_addr as u64).to_le_bytes());
        // 0x21 (.skip): movabs rax, counter_addr; lock inc qword ptr [rax]; jmp [rip+0] (epilogue)
        s[33..35].copy_from_slice(&[0x48, 0xB8]);
        s[35..43].copy_from_slice(&(counter_addr as u64).to_le_bytes());
        s[43..47].copy_from_slice(&[0xF0, 0x48, 0xFF, 0x00]);
        s[47..53].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
        s[53..61].copy_from_slice(&(epilogue_addr as u64).to_le_bytes());
        s
    }

    pub(super) fn gc_mark_null_skips() -> u64 {
        GC_MARK_NULL_SKIPS.load(Ordering::Relaxed)
    }

    pub(super) fn install(blake3_hex: &str, base: usize, image_size: usize) -> (usize, usize) {
        const TOTAL: usize = 3;
        if !enabled_from(std::env::var("LARP_NULL_GUARDS").ok().as_deref()) {
            tracing::info!("null_guards: disabled (LARP_NULL_GUARDS=0)");
            return (0, TOTAL);
        }
        if blake3_hex != RETAIL_BUILD || base == 0 {
            return (0, TOTAL);
        }
        let mut placed = 0usize;
        if DETAILS_HELPER + DETAILS_CODE.len() <= image_size {
            DETAILS_LOOKUP_AT.store(base + DETAILS_LOOKUP, Ordering::Release);
            // SAFETY: verified retail image before title threads start; `patch` checks expected bytes.
            match unsafe { larp_loader::patch(base + DETAILS_HELPER, &DETAILS_CODE, &details_jump()) } {
                Ok(()) => {
                    placed += 1;
                    tracing::debug!("null_guards: unloaded object details guarded at title+0x542fc00");
                }
                Err(e) => tracing::warn!("null_guards: +0x542fc00 not guarded: {e}"),
            }
        }
        if TASKS_SITE + TASKS_CODE.len() <= image_size {
            TASKS_LOOKUP_AT.store(base + TASKS_LOOKUP, Ordering::Release);
            // SAFETY: verified retail image before title threads start; `patch` checks expected bytes.
            match unsafe { larp_loader::patch(base + TASKS_SITE, &TASKS_CODE, &tasks_call()) } {
                Ok(()) => {
                    placed += 1;
                    tracing::debug!("null_guards: vehicle occupant missing-tasks guarded at title+0x4bebb5b");
                }
                Err(e) => tracing::warn!("null_guards: +0x4bebb5b not guarded: {e}"),
            }
        }
        if GC_MARK_SITE + GC_MARK_CODE.len() <= image_size {
            let site = base + GC_MARK_SITE;
            // SAFETY: bounds checked above against `image_size`; single-threaded pre-launch.
            let actual = unsafe { std::slice::from_raw_parts(site as *const u8, GC_MARK_CODE.len()) };
            if actual != GC_MARK_CODE {
                tracing::warn!("null_guards: +0x6e03d8 not guarded: byte mismatch");
            } else {
                let code = gc_mark_stub(
                    GC_MARK_NULL_SKIPS.as_ptr() as usize,
                    base + GC_MARK_RESUME,
                    base + GC_MARK_EPILOGUE,
                );
                match super::place_stub(site, &code) {
                    Ok(stub_addr) => match super::jump_to(site as u64, stub_addr as u64, GC_MARK_CODE.len()) {
                        Some(jmp) => {
                            // SAFETY: expected bytes verified above; single-threaded pre-launch.
                            match unsafe { larp_loader::patch(site, &GC_MARK_CODE, &jmp) } {
                                Ok(()) => {
                                    placed += 1;
                                    tracing::debug!("null_guards: GC mark null-header guarded at title+0x6e03d8");
                                }
                                Err(e) => tracing::warn!("null_guards: +0x6e03d8 not guarded: {e}"),
                            }
                        }
                        None => tracing::warn!("null_guards: +0x6e03d8 stub out of rel32 reach"),
                    },
                    Err(e) => tracing::warn!("null_guards: +0x6e03d8 stub placement failed: {e}"),
                }
            }
        }
        tracing::info!(placed, total = TOTAL, "null_guards: installed 1.0.2.1 NULL-pointer detours");
        (placed, TOTAL)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        extern "system" fn mock_details_lookup(id: u32) -> usize {
            if id == 7 { 0 } else { 0x1000 + id as usize }
        }

        static MOCK_OCCUPANT: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];

        extern "system" fn mock_tasks_lookup(entity: u32) -> usize {
            if entity == 7 { 0 } else { MOCK_OCCUPANT.as_ptr() as usize }
        }

        #[test]
        fn unloaded_object_details_and_missing_tasks_guards_work_and_match_retail_rel32() {
            let d_rel = i32::from_le_bytes(DETAILS_CODE[5..9].try_into().unwrap());
            assert_eq!((DETAILS_HELPER + 9).wrapping_add_signed(d_rel as isize), DETAILS_LOOKUP);
            let t_rel = i32::from_le_bytes(TASKS_CODE[1..5].try_into().unwrap());
            assert_eq!((TASKS_SITE + 5).wrapping_add_signed(t_rel as isize), TASKS_LOOKUP);
            assert_eq!(u32::from_le_bytes(TASKS_CODE[8..].try_into().unwrap()) as usize, TASKS_OFF);

            DETAILS_LOOKUP_AT.store(mock_details_lookup as *const () as usize, Ordering::Release);
            assert_eq!(details_guard(3), 0x1013);
            let zero_ptr = details_guard(7) as *const u64;
            for i in 0..16 {
                // SAFETY: within `DETAILS_NOTHING`.
                assert_eq!(unsafe { zero_ptr.add(i).read() }, 0);
            }

            TASKS_LOOKUP_AT.store(mock_tasks_lookup as *const () as usize, Ordering::Release);
            MOCK_OCCUPANT[TASKS_OFF / 8].store(0x5678, Ordering::Release);
            assert_eq!(tasks_guard(3), 0x5678);
            let busy_ptr = tasks_guard(7) as *const u64;
            // SAFETY: within `TASKS_BUSY`; `+0x10` is 0, `+0x20` is 1 ("busy").
            unsafe {
                assert_eq!(busy_ptr.add(0x10 / 8).read(), 0);
                assert_eq!(busy_ptr.add(0x20 / 8).read(), 1);
            }
            assert_eq!(install("other-build", 0, 0), (0, 3));
        }

        #[test]
        fn gc_mark_null_guard_stub_encoding_matches_offsets() {
            assert_eq!(GC_MARK_SITE + GC_MARK_CODE.len(), GC_MARK_RESUME);
            let test_base = 0x2000_0000usize;
            let resume = test_base + GC_MARK_RESUME;
            let epilogue = test_base + GC_MARK_EPILOGUE;
            let stub = gc_mark_stub(0x1122_3344_5566_7788, resume, epilogue);
            assert_eq!(
                &stub[0..19],
                &[
                    0x48, 0x8B, 0x06, // mov rax, [rsi]
                    0x48, 0x3D, 0x00, 0x00, 0x01, 0x00, // cmp rax, 0x10000
                    0x72, 0x16, // jb .skip (0x0B + 0x16 = 0x21)
                    0xA8, 0x03, // test al, 0x03
                    0x75, 0x12, // jnz .skip (0x0F + 0x12 = 0x21)
                    0x48, 0x8B, 0x58, 0x08, // mov rbx, [rax + 0x8]
                ]
            );
            assert_eq!(11 + stub[10] as usize, 33);
            assert_eq!(15 + stub[14] as usize, 33);
            // `.skip` at 0x21 (33), where `movabs rax, counter_addr` starts.
            assert_eq!(&stub[33..35], &[0x48, 0xB8]);
            assert_eq!(u64::from_le_bytes(stub[35..43].try_into().unwrap()), 0x1122_3344_5566_7788);
            assert_eq!(&stub[43..47], &[0xF0, 0x48, 0xFF, 0x00]);
            assert_eq!(u64::from_le_bytes(stub[25..33].try_into().unwrap()), resume as u64);
            assert_eq!(u64::from_le_bytes(stub[53..61].try_into().unwrap()), epilogue as u64);
            assert_eq!(gc_mark_null_skips(), 0);
        }
    }
}

/// Installs the retail `1.0.2.1` NULL-pointer detours (`+0x542fc00` unloaded object
/// details, `+0x4bebb5b` vehicle occupant missing tasks, `+0x6e03d8` GC mark null header;
/// `W11A++-14` / GH #71).
pub fn install_null_pointer_guards(blake3_hex: &str, base: usize, image_size: usize) -> (usize, usize) {
    null_guards::install(blake3_hex, base, image_size)
}

/// Number of null/low/tagged GC cell headers skipped by the `+0x6e03d8` guard (`GH #71`, `GH #72`).
pub fn gc_mark_null_skips() -> u64 {
    null_guards::gc_mark_null_skips()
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
