//! The Adaptive Speed Limiter, as the PS5 build has it.
//!
//! Both builds' driving routine (PS5 `0x370cd00`, Xbox `RVA 0x0381_fd30`) ends
//! the same way: the player's controls update (`0x370d2f0` / `UPDATE_CONTROLS`)
//! takes, while the "limit speed" control flag (0x20) is on, the road's
//! speed limit from the vehicle's route (capped at 60 m/s), keeps it as the
//! controls' target (+0xac) and has the title's speed controller (`0x64e920`
//! / `RVA 0x0541_55c0`) set the gas below it and the brake above it (the PS5
//! recording: the target held at 20.2 m/s on the residential road, 38 m/s on
//! the highway, the gas modulated and the brake applied over it). What only
//! the PS5 has is the gate that turns the flag on (`0x370ce19`..`0x370cee1`);
//! at that point the Xbox build calls the gate's kill-switch lookup and drops
//! its answer, then stamps the re-arm time (+0x114) on every frame. The call
//! is redirected to a `.pdata`-registered stub ([`emit_limiter_stub`]), and
//! the gate runs as on the PS5:
//!
//! - the setting: the menu's Adaptive Speed Limiter (+0x27c of the PS5's
//!   settings); here a DualSense being open, unless
//!   `LARP_DS_SPEED_LIMITER=0` ([`super::limiter_setting`]; the notch
//!   follows it, as on the PS5);
//! - the vehicle's driving object (+8 of the state) has its script flag
//!   +0x14d set; accelerate below 0.88 and no brake; state +0x28 clear;
//!   the vehicle's slot-18 component without bit 0x10 of +0x12; and the
//!   re-arm time clear (the title clears it 1750 ms after it was set);
//! - the kill switch: on the PS5, while the system its lookup names is
//!   active, the gate also needs two globals to differ; the Xbox build has
//!   no counterpart of them (nothing there writes or compares them), so
//!   the lookup is called, as the Xbox code does, and not held against it.
//!
//! Three ways out, as the PS5's:
//!
//! - it passes: the flag goes on, the controls update runs, and the PS5's
//!   output block for a frame with the limiter on (`0x370cee9`.., `bl` = 1)
//!   sets the gas; the title then resumes at its target-speed cap
//!   (`RESUME`);
//! - only the re-arm time stops it (`0x370cec7`): the PS5 leaves the time as
//!   it is (`0x370cf99`), so the limiter comes back 1750 ms after the last
//!   frame that failed (the recording: 1.77 s after each kickdown or brake).
//!   Here the Xbox code resumes past its stamp (`PAST_STAMP`). 1.2 let the
//!   Xbox stamp it again on those frames too, so the time never ran out and
//!   the limiter did not come back once it had let go;
//! - anything else stops it: the Xbox code runs as it was (the stamp, as the
//!   PS5's `0x370cf88`, the controls update and the output block with
//!   `bl` = 0, which is the Xbox's own).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};

use larp_titledb::rvadb::{
    self,
    hle::dualsense::limiter::{
        CALL_SITE, DRIVER_CHECK, KILL_SWITCH, PAST_STAMP, RESUME, SET_FLAG, UPDATE_CONTROLS,
        VEHICLE_CHECK, VEHICLE_SLOT_18,
    },
};

/// The kill-switch lookup's call bytes at `CALL_SITE`.
const CALL: [u8; 5] = [0xe8, 0xa5, 0x75, 0x78, 0x01];
/// The bytes between the call and [`PAST_STAMP`]: `mov rcx, rdi` and the
/// stamp, `mov [rsi+0x114], ebp`.
const STAMP: [u8; 9] = [0x48, 0x89, 0xf9, 0x89, 0xae, 0x14, 0x01, 0x00, 0x00];

type Plain = extern "system" fn() -> u8;
type Lookup = extern "system" fn(u32) -> usize;
type SetFlag = extern "system" fn(usize, u32, u8);
type Update = extern "system" fn(usize);
type Check = extern "system" fn(usize, u8) -> u8;
type CheckId = extern "system" fn(u32, u8) -> u8;

static BASE: AtomicUsize = AtomicUsize::new(0);
/// For `LARP_DS_LOG`, the last driving frame: what the gate did
/// ([`Gate`] as u8), the controls' target speed (f32 bits), and the kill
/// switch's answer; and the frames the re-arm time held it off since the
/// last trace.
static GATE: AtomicU8 = AtomicU8::new(0);
static TARGET: AtomicU32 = AtomicU32::new(0);
static KILL: AtomicBool = AtomicBool::new(false);
static REARMING: AtomicU32 = AtomicU32::new(0);

/// What the gate did with a driving frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Gate {
    /// It failed: the Xbox code runs as it was, the re-arm stamp included.
    Failed = 0,
    /// It held: the frame is done up to the target-speed cap.
    Held = 1,
    /// Only the re-arm time stopped it: past the stamp.
    Rearming = 2,
}

/// What the driving routine holds where it is redirected, as [`stub`]
/// passes it.
#[repr(C)]
struct Frame {
    gas: *mut f32,
    brake: *mut f32,
    out: *mut f32,
    accelerate: f32,
    braking: f32,
}

/// Redirects the kill-switch call.
///
/// # Safety
/// The image of `crate::mouselook::BUILD` is mapped at `base` and no title
/// code runs yet.
pub(super) unsafe fn install(base: usize) -> Result<(), String> {
    // SAFETY: the caller's; mapped code.
    if unsafe {
        std::slice::from_raw_parts(
            rvadb::resolve_rva(base, CALL_SITE + CALL.len()) as *const u8,
            STAMP.len(),
        )
    } != STAMP
    {
        return Err(format!("title+{:#x} is not the expected code", CALL_SITE + CALL.len()));
    }
    BASE.store(base, Ordering::Release);
    let stub_addr = emit_limiter_stub(
        gate as *const () as usize,
        rvadb::resolve_rva(base, RESUME),
        rvadb::resolve_rva(base, PAST_STAMP),
    )?;
    // SAFETY: the caller's; the call is compared first.
    unsafe { larp_loader::call_site(rvadb::resolve_rva(base, CALL_SITE), &CALL, stub_addr) }
        .map_err(|e| e.to_string())
}

/// For `LARP_DS_LOG`: whether the limiter held in the last driving frame,
/// the controls' target speed then in m/s (`None` while there is none), the
/// kill switch, and the frames the re-arm time held it off since the last
/// call.
pub(super) fn state() -> (bool, Option<f32>, bool, u32) {
    let target = f32::from_bits(TARGET.load(Ordering::Relaxed));
    (
        GATE.load(Ordering::Relaxed) == Gate::Held as u8,
        (0.0..60.5).contains(&target).then_some(target).filter(|&t| t > 0.0),
        KILL.load(Ordering::Relaxed),
        REARMING.swap(0, Ordering::Relaxed),
    )
}

fn at<T>(offset: usize) -> T {
    let address = BASE.load(Ordering::Acquire) + offset;
    // SAFETY: `T` is the type of the title function at `offset` (above).
    unsafe { std::mem::transmute_copy(&address) }
}

/// Emits a `.pdata`-registered x64 call-site stub for the driving routine's
/// kill-switch call: marshals state (`rsi`), controls (`rdi`), gas/brake/out
/// slots (`r15`, `r14`, `rbx`), and accelerate/brake floats (`xmm7`, `xmm6`)
/// into [`Frame`] on a 16-byte-aligned stack (`sub rsp, 0x48`), calls `gate_fn`,
/// and exits via:
/// - `Gate::Failed` (`0`): canonical `add rsp, 0x48; ret` back to `CALL_SITE + 5`;
/// - `Gate::Held` (`1`): `add rsp, 0x50; jmp [resume_addr]`;
/// - `Gate::Rearming` (`2`): `mov rcx, rdi; add rsp, 0x50; jmp [past_stamp_addr]`.
fn emit_limiter_stub(
    gate_fn: usize,
    resume_addr: usize,
    past_stamp_addr: usize,
) -> Result<usize, String> {
    use crate::modules::waits::pdata_stub;

    let unwind = pdata_stub::alloc_small_unwind(4, 0x48);
    let (code_addr, _) = pdata_stub::emit_shared(
        24,
        |code_addr, data_addr| {
            // SAFETY: freshly carved 24-byte 8-byte-aligned slot in writable data page.
            unsafe {
                (data_addr as *mut u64).write(gate_fn as u64);
                ((data_addr + 8) as *mut u64).write(resume_addr as u64);
                ((data_addr + 16) as *mut u64).write(past_stamp_addr as u64);
            }
            let mut c = Vec::with_capacity(82);
            c.extend_from_slice(&[0x48, 0x83, 0xEC, 0x48]); // sub rsp, 0x48
            c.extend_from_slice(&[0x4C, 0x89, 0x7C, 0x24, 0x20]); // mov [rsp+0x20], r15
            c.extend_from_slice(&[0x4C, 0x89, 0x74, 0x24, 0x28]); // mov [rsp+0x28], r14
            c.extend_from_slice(&[0x48, 0x89, 0x5C, 0x24, 0x30]); // mov [rsp+0x30], rbx
            c.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x7C, 0x24, 0x38]); // movss [rsp+0x38], xmm7
            c.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x74, 0x24, 0x3C]); // movss [rsp+0x3c], xmm6
            c.extend_from_slice(&[0x48, 0x89, 0xF1]); // mov rcx, rsi
            c.extend_from_slice(&[0x48, 0x89, 0xFA]); // mov rdx, rdi
            c.extend_from_slice(&[0x4C, 0x8D, 0x44, 0x24, 0x20]); // lea r8, [rsp+0x20]
            let disp_gate = i32::try_from(data_addr as i64 - (code_addr + c.len() + 6) as i64)
                .expect("slab disp32");
            c.extend_from_slice(&[0xFF, 0x15]); // call qword ptr [rip + slot_gate]
            c.extend_from_slice(&disp_gate.to_le_bytes());
            c.extend_from_slice(&[0x3C, 0x01]); // cmp al, 1
            c.extend_from_slice(&[0x74, 0x07]); // je held (+7 -> 59)
            c.extend_from_slice(&[0x77, 0x0F]); // ja rearming (+15 -> 69)
            c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x48, 0xC3]); // add rsp, 0x48; ret
            debug_assert_eq!(c.len(), 59);
            // held:
            c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x50]); // add rsp, 0x50
            let disp_resume =
                i32::try_from((data_addr + 8) as i64 - (code_addr + c.len() + 6) as i64)
                    .expect("slab disp32");
            c.extend_from_slice(&[0xFF, 0x25]); // jmp qword ptr [rip + slot_resume]
            c.extend_from_slice(&disp_resume.to_le_bytes());
            debug_assert_eq!(c.len(), 69);
            // rearming:
            c.extend_from_slice(&[0x48, 0x89, 0xF9]); // mov rcx, rdi
            c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x50]); // add rsp, 0x50
            let disp_past =
                i32::try_from((data_addr + 16) as i64 - (code_addr + c.len() + 6) as i64)
                    .expect("slab disp32");
            c.extend_from_slice(&[0xFF, 0x25]); // jmp qword ptr [rip + slot_past_stamp]
            c.extend_from_slice(&disp_past.to_le_bytes());
            debug_assert_eq!(c.len(), 82);
            debug_assert!(larp_loader::whole_instructions(&c));
            c
        },
        &[(0, 82, &unwind)],
    )
    .map_err(str::to_string)?;
    Ok(code_addr)
}

/// The PS5 gate for one driving frame ([`Gate`] as u8).
extern "system" fn gate(state: usize, controls: usize, frame: *const Frame) -> u8 {
    // The call the Xbox code makes here, made as it was.
    let kill = at::<Plain>(KILL_SWITCH)() != 0;
    KILL.store(kill, Ordering::Relaxed);
    // SAFETY: the routine's own state, controls and slots, live for the
    // frame; the calls are the title's, on its thread, with the arguments
    // the PS5 code gives them.
    let gate = if super::limiter_setting() { unsafe { holds(state, &*frame) } } else { Gate::Failed };
    GATE.store(gate as u8, Ordering::Relaxed);
    match gate {
        Gate::Failed => {}
        Gate::Rearming => {
            REARMING.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: as above.
        Gate::Held => unsafe {
            at::<SetFlag>(SET_FLAG)(controls, 0x20, 1);
            at::<Update>(UPDATE_CONTROLS)(controls);
            output(state, controls, &*frame);
            TARGET.store((*((controls + 0xac) as *const f32)).to_bits(), Ordering::Relaxed);
        },
    }
    gate as u8
}

/// The gate's conditions (PS5 `0x370ce19`..`0x370cecd`), in its order: the
/// re-arm time is asked last, and alone it does not stamp.
///
/// # Safety
/// As [`gate`].
unsafe fn holds(state: usize, frame: &Frame) -> Gate {
    // SAFETY: the caller's.
    unsafe {
        let driving = *((state + 8) as *const usize);
        if driving == 0 {
            return Gate::Failed;
        }
        let vehicle = *((driving + 8) as *const usize) & !0xf;
        if vehicle == 0 {
            return Gate::Failed;
        }
        let slot = at::<Lookup>(VEHICLE_SLOT_18)(*((vehicle + 0x9c) as *const u32));
        let passes = *((driving + 0x14d) as *const u8) == 1
            && pedals(frame.accelerate, frame.braking)
            && *((state + 0x28) as *const u8) == 0
            && (slot == 0 || *((slot + 0x12) as *const u8) & 0x10 == 0);
        verdict(passes, *((state + 0x114) as *const u32))
    }
}

/// The gate's answer once its other conditions are known, and the re-arm
/// time (0 when clear).
fn verdict(passes: bool, rearm: u32) -> Gate {
    match (passes, rearm) {
        (false, _) => Gate::Failed,
        (true, 0) => Gate::Held,
        (true, _) => Gate::Rearming,
    }
}

/// As compared there: brake at or below 0 and accelerate below 0.88 (a NaN
/// fails both).
fn pedals(accelerate: f32, braking: f32) -> bool {
    0.0 >= braking && 0.88 > accelerate
}

/// The PS5's output block for a frame with the limiter on (`0x370cee9`,
/// `bl` = 1): only while the controls hold a pedal state (+0x44), the gas
/// takes the controls' (bounded by the accelerate value where the driver
/// checks pass) and the brake is left as it is.
///
/// # Safety
/// As [`gate`].
unsafe fn output(state: usize, controls: usize, frame: &Frame) {
    // SAFETY: the caller's.
    unsafe {
        if *((controls + 0x44) as *const u8) != 1 {
            return;
        }
        let pedal = *((controls + 0x38) as *const f32);
        let flags = *((controls + 0x204) as *const u32);
        let gas = if flags & 0x20004 != 0 {
            pedal
        } else {
            let link = *((*((state + 8) as *const usize) + 8) as *const usize);
            let vehicle = link & !0xf;
            let bounded = at::<Check>(DRIVER_CHECK)(vehicle, 0) == 0
                || at::<CheckId>(VEHICLE_CHECK)(*((vehicle + 0x9c) as *const u32), 0) != 0;
            if bounded { lesser(frame.accelerate, pedal) } else { pedal }
        };
        *frame.gas = gas;
        *frame.out = *frame.brake;
    }
}

/// `vminss a, b`: `a` when below `b`, else `b` (also when either is NaN).
fn lesser(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pedals_as_compared() {
        assert!(pedals(0.7, 0.0));
        assert!(pedals(0.0, -0.1));
        assert!(!pedals(0.88, 0.0));
        assert!(!pedals(0.5, 0.01));
        assert!(!pedals(f32::NAN, 0.0));
        assert!(!pedals(0.5, f32::NAN));
    }

    #[test]
    fn the_rearm_time_alone_does_not_stamp() {
        assert_eq!(verdict(true, 0), Gate::Held);
        assert_eq!(verdict(true, 0x1234), Gate::Rearming);
        assert_eq!(verdict(false, 0), Gate::Failed);
        assert_eq!(verdict(false, 0x1234), Gate::Failed);
    }

    #[test]
    fn past_the_stamp_is_the_controls_update() {
        // `call` at PAST_STAMP, right after the 9 bytes of `mov rcx, rdi` and
        // the stamp that follow the kill-switch call.
        assert_eq!(CALL_SITE + CALL.len() + STAMP.len(), PAST_STAMP);
    }

    #[test]
    fn lesser_is_vminss() {
        assert_eq!(lesser(0.3, 0.6), 0.3);
        assert_eq!(lesser(0.6, 0.3), 0.3);
        assert_eq!(lesser(f32::NAN, 0.3), 0.3);
        assert!(lesser(0.3, f32::NAN).is_nan());
    }

    #[test]
    fn call_reaches_the_kill_switch() {
        let rel = i32::from_le_bytes(CALL[1..].try_into().unwrap());
        assert_eq!((CALL_SITE + 5).wrapping_add_signed(rel as isize), KILL_SWITCH);
    }

    #[test]
    fn pdata_limiter_stub_registers_unwind_and_handles_all_three_gate_paths() {
        use std::sync::atomic::AtomicU8;
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

        static VERDICT: AtomicU8 = AtomicU8::new(0);
        static SEEN_STATE: AtomicUsize = AtomicUsize::new(0);
        static SEEN_CTRL: AtomicUsize = AtomicUsize::new(0);
        static SEEN_ACCEL: AtomicU32 = AtomicU32::new(0);
        static SEEN_BRAKE: AtomicU32 = AtomicU32::new(0);

        extern "system" fn mock_gate(state: usize, controls: usize, frame: *const Frame) -> u8 {
            SEEN_STATE.store(state, Ordering::Relaxed);
            SEEN_CTRL.store(controls, Ordering::Relaxed);
            let f = unsafe { &*frame };
            SEEN_ACCEL.store(f.accelerate.to_bits(), Ordering::Relaxed);
            SEEN_BRAKE.store(f.braking.to_bits(), Ordering::Relaxed);
            VERDICT.load(Ordering::Relaxed)
        }

        // Tiny harness mimicking the driving routine's callee-saved registers & 3 exits.
        // Arg1 (rcx) = stub_addr; sets rsi=0x1111, rdi=0x2222, r15=0x3333, r14=0x4444,
        // rbx=0x5555, xmm7=0.5f, xmm6=0.25f, calls stub, returns:
        //   0x100 on Failed (fallthrough), 0x200 on Held (resume), 0x300+rcx on Rearming (past_stamp).
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);
        let resume_ep = page + 0x200;
        let past_ep = page + 0x240;
        let stub_addr = emit_limiter_stub(mock_gate as *const () as usize, resume_ep, past_ep)
            .expect("emit limiter stub");

        let mut img = 0u64;
        let rt = unsafe { RtlLookupFunctionEntry(stub_addr as u64, &mut img, std::ptr::null_mut()) };
        assert!(!rt.is_null(), "limiter stub must register .pdata RUNTIME_FUNCTION");

        // Common epilogue at page + 0x280: restore xmm6/7 + rbx/rdi/rsi/r14/r15, ret.
        let epilogue_addr = page + 0x280;
        let epilogue: [u8; 22] = [
            0x0F, 0x28, 0x74, 0x24, 0x20, // movaps xmm6, [rsp+0x20]
            0x0F, 0x28, 0x7C, 0x24, 0x30, // movaps xmm7, [rsp+0x30]
            0x48, 0x83, 0xC4, 0x40, // add rsp, 0x40
            0x41, 0x5F, // pop r15
            0x41, 0x5E, // pop r14
            0x5F, // pop rdi
            0x5E, // pop rsi
            0x5B, // pop rbx
            0xC3, // ret
        ];
        // Driver harness at page + 0x000 (5 pushes + ret = 48 => rsp%16==0; sub 0x40 keeps rsp%16==0).
        let mut drv = Vec::new();
        drv.extend_from_slice(&[0x53, 0x56, 0x57, 0x41, 0x56, 0x41, 0x57]); // push rbx,rsi,rdi,r14,r15
        drv.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 0x40 => rsp%16==0
        drv.extend_from_slice(&[0x0F, 0x29, 0x74, 0x24, 0x20]); // movaps [rsp+0x20], xmm6
        drv.extend_from_slice(&[0x0F, 0x29, 0x7C, 0x24, 0x30]); // movaps [rsp+0x30], xmm7
        drv.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx (stub_addr)
        drv.extend_from_slice(&[0xBE, 0x11, 0x11, 0x00, 0x00]); // mov esi, 0x1111
        drv.extend_from_slice(&[0xBF, 0x22, 0x22, 0x00, 0x00]); // mov edi, 0x2222
        drv.extend_from_slice(&[0x41, 0xBF, 0x33, 0x33, 0x00, 0x00]); // mov r15d, 0x3333
        drv.extend_from_slice(&[0x41, 0xBE, 0x44, 0x44, 0x00, 0x00]); // mov r14d, 0x4444
        drv.extend_from_slice(&[0xBB, 0x55, 0x55, 0x00, 0x00]); // mov ebx, 0x5555
        // mov edx, 0.5f.to_bits(); movd xmm7, edx
        drv.push(0xBA);
        drv.extend_from_slice(&0.5f32.to_bits().to_le_bytes());
        drv.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xFA]); // movd xmm7, edx
        // mov edx, 0.25f.to_bits(); movd xmm6, edx
        drv.push(0xBA);
        drv.extend_from_slice(&0.25f32.to_bits().to_le_bytes());
        drv.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xF2]); // movd xmm6, edx
        drv.extend_from_slice(&[0xFF, 0xD0]); // call rax (stub)
        // Failed fallthrough: mov eax, 0x100; jmp epilogue
        drv.extend_from_slice(&[0xB8, 0x00, 0x01, 0x00, 0x00]);
        let rel_fail = i32::try_from(epilogue_addr as i64 - (page + drv.len() + 5) as i64).unwrap();
        drv.push(0xE9);
        drv.extend_from_slice(&rel_fail.to_le_bytes());

        // resume_ep (Held): mov eax, 0x200; jmp epilogue
        let mut resume_code = vec![0xB8, 0x00, 0x02, 0x00, 0x00, 0xE9];
        let rel_res = i32::try_from(epilogue_addr as i64 - (resume_ep + 10) as i64).unwrap();
        resume_code.extend_from_slice(&rel_res.to_le_bytes());

        // past_ep (Rearming): lea rax, [rcx + 0x300]; jmp epilogue
        let mut past_code = vec![0x48, 0x8D, 0x81, 0x00, 0x03, 0x00, 0x00, 0xE9];
        let rel_past = i32::try_from(epilogue_addr as i64 - (past_ep + 12) as i64).unwrap();
        past_code.extend_from_slice(&rel_past.to_le_bytes());

        unsafe {
            std::ptr::copy_nonoverlapping(drv.as_ptr(), page as *mut u8, drv.len());
            std::ptr::copy_nonoverlapping(resume_code.as_ptr(), resume_ep as *mut u8, resume_code.len());
            std::ptr::copy_nonoverlapping(past_code.as_ptr(), past_ep as *mut u8, past_code.len());
            std::ptr::copy_nonoverlapping(epilogue.as_ptr(), epilogue_addr as *mut u8, epilogue.len());
            let run: extern "system" fn(usize) -> u64 = std::mem::transmute(page);

            VERDICT.store(Gate::Failed as u8, Ordering::Relaxed);
            assert_eq!(run(stub_addr), 0x100);
            assert_eq!(SEEN_STATE.load(Ordering::Relaxed), 0x1111);
            assert_eq!(SEEN_CTRL.load(Ordering::Relaxed), 0x2222);
            assert_eq!(f32::from_bits(SEEN_ACCEL.load(Ordering::Relaxed)), 0.5);
            assert_eq!(f32::from_bits(SEEN_BRAKE.load(Ordering::Relaxed)), 0.25);

            VERDICT.store(Gate::Held as u8, Ordering::Relaxed);
            assert_eq!(run(stub_addr), 0x200);

            VERDICT.store(Gate::Rearming as u8, Ordering::Relaxed);
            assert_eq!(run(stub_addr), 0x2222 + 0x300);

            let _ = VirtualFree(page as _, 0, MEM_RELEASE);
        }
    }
}
