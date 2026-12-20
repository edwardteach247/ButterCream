//! The processor's side of a profile capture: every thread of the process
//! read at the capture's start and at its end ([`snapshot`]: a Toolhelp
//! snapshot of the threads; each one's cycles, `QueryThreadCycleTime`, and
//! user and kernel time, `GetThreadTimes`; its name,
//! `GetThreadDescription`; and the module its start address is in), then
//! compared ([`compare`]) and put in groups ([`group`]).
//!
//! A thread's busy share is the cycles it ran over the time-stamp counter's
//! ticks between the two reads: the share of the capture it was on a
//! processor, 100% for a thread that never waited. (Its user and kernel
//! times are counted at the system's clock ticks, too coarse for that.)
//! Without the counter the share is its user and kernel time over the
//! capture's. A thread made during the capture counts all its cycles; one
//! that ended during it is not counted (its count is said).

use std::time::Instant;

use windows_sys::Wdk::System::Threading::{NtQueryInformationThread, ThreadQuerySetWin32StartAddress};
use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, HMODULE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
    GetModuleHandleExW,
};
use windows_sys::Win32::System::SystemInformation::GetSystemTimeAsFileTime;
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetThreadDescription, GetThreadTimes, OpenThread, THREAD_QUERY_INFORMATION,
};
use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

/// Where a thread started: the file name of the module its start address
/// is in; no module (code larp maps itself: the title's images); or not
/// known (the address could not be read).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Start {
    Module(String),
    Unmapped,
    Unknown,
}

impl Start {
    pub(crate) fn name(&self) -> &str {
        match self {
            Start::Module(name) => name,
            Start::Unmapped => "the title's image",
            Start::Unknown => "not known",
        }
    }
}

/// A thread as read at one moment.
#[derive(Debug, Clone)]
struct Thread {
    id: u32,
    /// When it was made (`FILETIME`, 100 ns since 1601): with the id, what
    /// tells one thread from a later one that took its id.
    created: u64,
    name: String,
    start: Start,
    cycles: u64,
    /// User and kernel time, 100 ns units.
    user: u64,
    kernel: u64,
}

/// The process's threads at one moment ([`snapshot`]).
pub(crate) struct Snapshot {
    /// Those that could be read, and the ids of those that could not.
    threads: Vec<Thread>,
    unread: Vec<u32>,
    /// The time-stamp counter in the middle of the reads (0: none), the
    /// system time at their start (`FILETIME`), and when.
    tsc: u64,
    system: u64,
    at: Instant,
}

/// The time-stamp counter, which a thread's cycles are counted in.
fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: reads the counter; no memory is touched.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

fn ticks(t: FILETIME) -> u64 {
    u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)
}

/// Every thread of the process now, with where each started when `starts`.
pub(crate) fn snapshot(starts: bool) -> Snapshot {
    let at = Instant::now();
    let mut now = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    // SAFETY: writes the one structure.
    unsafe { GetSystemTimeAsFileTime(&mut now) };
    let before = tsc();
    let mut snapshot = Snapshot { threads: Vec::new(), unread: Vec::new(), tsc: 0, system: ticks(now), at };
    // SAFETY: plain queries; the snapshot is closed below.
    let (process, list) = unsafe { (GetCurrentProcessId(), CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)) };
    if list == INVALID_HANDLE_VALUE || list.is_null() {
        return snapshot;
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: an open snapshot and a sized entry.
    let mut more = unsafe { Thread32First(list, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(list, &mut entry) } != 0;
    }
    // SAFETY: opened above.
    unsafe { CloseHandle(list) };
    for id in ids {
        match read(id, starts) {
            Some(thread) => snapshot.threads.push(thread),
            None => snapshot.unread.push(id),
        }
    }
    let after = tsc();
    snapshot.tsc = if before == 0 || after < before { 0 } else { before + (after - before) / 2 };
    snapshot
}

/// Thread `id` of this process read now.
fn read(id: u32, starts: bool) -> Option<Thread> {
    // SAFETY: opens a thread of our own process, closed below.
    let handle = unsafe { OpenThread(THREAD_QUERY_INFORMATION, 0, id) };
    if handle.is_null() {
        return None;
    }
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    let mut cycles = 0u64;
    // SAFETY: an open handle and valid out pointers.
    let read = unsafe {
        GetThreadTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) != 0
            && QueryThreadCycleTime(handle, &mut cycles) != 0
    };
    let thread = read.then(|| Thread {
        id,
        created: ticks(created),
        name: name_of(handle),
        start: if starts { start_of(handle) } else { Start::Unknown },
        cycles,
        user: ticks(user),
        kernel: ticks(kernel),
    });
    // SAFETY: opened above.
    unsafe { CloseHandle(handle) };
    thread
}

/// The name the thread was given (`SetThreadDescription`), if any.
fn name_of(thread: HANDLE) -> String {
    let mut text: *mut u16 = std::ptr::null_mut();
    // SAFETY: the system allocates the text, freed with LocalFree; it ends
    // in a NUL, and is read up to it.
    unsafe {
        if GetThreadDescription(thread, &mut text) < 0 || text.is_null() {
            return String::new();
        }
        let n = (0..1024).take_while(|&i| *text.add(i) != 0).count();
        let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
        LocalFree(text.cast());
        name
    }
}

/// The module the thread's start address is in.
fn start_of(thread: HANDLE) -> Start {
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || start == 0 {
        return Start::Unknown;
    }
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module that holds `start`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            start as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return Start::Unmapped;
    }
    let mut path = [0u16; 260];
    // SAFETY: a loaded module and the buffer's length.
    let n = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&path[..n.min(path.len())]);
    Start::Module(path.rsplit(['\\', '/']).next().unwrap_or(&path).to_owned())
}

/// What a thread is taken to be part of, for the report's groups and the
/// verdict ([`group`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Group {
    Title,
    Recording,
    Submission,
    Present,
    LarpWork,
    Pipelines,
    Storage,
    Audio,
    Driver,
    System,
    Other,
}

impl Group {
    pub(crate) const ALL: [Group; 11] = [
        Group::Title,
        Group::Recording,
        Group::Submission,
        Group::Present,
        Group::LarpWork,
        Group::Pipelines,
        Group::Storage,
        Group::Audio,
        Group::Driver,
        Group::System,
        Group::Other,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Group::Title => "the title's threads",
            Group::Recording => "recording (the title's threads that record lists, through larp)",
            Group::Submission => "submission (the title's submitting thread, larp's relay and landing)",
            Group::Present => "present (the title's presenting thread, frame generation's pacer, the window)",
            Group::LarpWork => "larp's other threads",
            Group::Pipelines => "pipeline creation",
            Group::Storage => "storage (DirectStorage's emulation)",
            Group::Audio => "audio",
            Group::Driver => "the graphics driver and its libraries",
            Group::System => "Windows (thread pool, services)",
            Group::Other => "other",
        }
    }

    /// A short name, for the CSV and the tables.
    pub(crate) fn key(self) -> &'static str {
        match self {
            Group::Title => "title",
            Group::Recording => "recording",
            Group::Submission => "submission",
            Group::Present => "present",
            Group::LarpWork => "larp other",
            Group::Pipelines => "pipelines",
            Group::Storage => "storage",
            Group::Audio => "audio",
            Group::Driver => "driver",
            Group::System => "system",
            Group::Other => "other",
        }
    }

    /// Whether a thread of the group does larp's share of a frame: what
    /// the verdict counts as larp's own threads. (Recording, submission and
    /// the present run on the title's threads, but what is slow there
    /// beyond the title's own work is larp's translation of it.)
    pub(crate) fn larps(self) -> bool {
        matches!(self, Group::Recording | Group::Submission | Group::Present | Group::LarpWork)
    }
}

/// The group of a thread named `name` (empty: none) that was seen to do
/// `roles` (`larp_gpu::profile::RECORDS` and the others) and started in
/// `start`. In order, the first that applies:
///
/// 1. What larp saw it do in the capture: submit (then the submission
///    group), present, record lists.
/// 2. Its name: larp's threads are named (`larp-pipelines-N`,
///    `larp-relay`, `larp XMA decoder`, ...), the title's main thread
///    `title-main`.
/// 3. Where it started: in no module, the title's image (larp maps it
///    itself); larp.exe, larp's own; the graphics driver's or D3D's
///    modules; audio's; Windows' own.
pub(crate) fn group(name: &str, roles: u8, start: &Start) -> Group {
    use larp_gpu::profile::{PRESENTS, RECORDS, SUBMITS};
    if roles & SUBMITS != 0 {
        return Group::Submission;
    }
    if roles & PRESENTS != 0 {
        return Group::Present;
    }
    if roles & RECORDS != 0 {
        return Group::Recording;
    }
    let name = name.to_ascii_lowercase();
    let named = |prefixes: &[&str]| prefixes.iter().any(|p| name.starts_with(p));
    if !name.is_empty() {
        if named(&["larp-pipeline", "larp-watchdog-feed"]) {
            return Group::Pipelines;
        }
        if named(&["larp xma", "larp timing probe"]) || name.contains("audio") {
            return Group::Audio;
        }
        if named(&["larp-relay", "larp-land-", "larp-late-wait", "larp-value-wait", "larp-card-clock"]) {
            return Group::Submission;
        }
        if named(&["larp-frame-pacer", "larp-window", "larp-caption"]) {
            return Group::Present;
        }
        if named(&["dstorage"]) {
            return Group::Storage;
        }
        if named(&["title-main", "xasync", "title: "]) {
            return Group::Title;
        }
        if named(&["larp", "gameinput", "capture", "pass recorder"]) {
            return Group::LarpWork;
        }
    }
    let module = match start {
        Start::Module(module) => module.to_ascii_lowercase(),
        Start::Unmapped => return Group::Title,
        Start::Unknown => return Group::Other,
    };
    let from = |prefixes: &[&str]| prefixes.iter().any(|p| module.starts_with(p));
    if from(&["larp", "sdl"]) {
        Group::LarpWork
    } else if from(&[
        "nvwgf2um", "nvgpucomp", "nvldumd", "nvapi", "nvngx", "nvoglv", "amdxc", "amdxx", "atidxx", "amd_fidelityfx",
        "amd_ags", "igd12", "igdusc", "igc64", "igdgmm", "intelcontrollib", "d3d12", "d3d11", "dxgi", "dxcore",
        "d3dscache", "sl.", "dlss", "ffx",
    ]) {
        Group::Driver
    } else if from(&["xaudio", "x3daudio", "audioses", "audioeng", "mmdevapi", "audiokse", "avrt", "wdmaud"]) {
        Group::Audio
    } else if from(&[
        "ntdll", "kernel32", "kernelbase", "combase", "rpcrt4", "ucrtbase", "msvcrt", "sechost", "user32", "win32u",
        "gdi32", "shcore", "ws2_32", "mswsock", "windows.", "wintypes", "cfgmgr32", "msctf", "textinputframework",
        "coremessaging", "dwmapi", "uxtheme", "ole32", "oleaut32", "advapi32", "winmm", "powrprof", "hid", "setupapi",
        "devobj", "dinput", "xinput", "gameinput", "dbghelp", "bcrypt", "crypt32", "ntmarta", "wldp",
    ]) {
        Group::System
    } else {
        Group::Other
    }
}

/// A thread over a capture ([`compare`]).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Busy {
    pub id: u32,
    pub name: String,
    pub start: Start,
    pub roles: u8,
    pub group: Group,
    /// The share of the capture it was on a processor, 0 to 1.
    pub busy: f64,
    pub user_ms: f64,
    pub kernel_ms: f64,
    /// Made during the capture.
    pub new: bool,
}

/// What the two snapshots say of the threads ([`compare`]).
pub(crate) struct Compared {
    /// Busiest first.
    pub threads: Vec<Busy>,
    /// Threads at the start that had ended at the end, and threads that
    /// could not be read at one end or the other.
    pub ended: usize,
    pub unread: usize,
    /// Milliseconds between the two snapshots.
    pub ms: f64,
}

/// Each thread's share of the time between `start` and `end`, with
/// `roles` (thread ids and what larp saw each do, or'ed as they come).
pub(crate) fn compare(start: &Snapshot, end: &Snapshot, roles: &[(u32, u8)]) -> Compared {
    let ms = end.at.duration_since(start.at).as_secs_f64() * 1e3;
    let wall = (ms * 1e4).max(1.0);
    let counted = (end.tsc > start.tsc && start.tsc != 0).then(|| (end.tsc - start.tsc) as f64);
    let mut compared = Compared { threads: Vec::new(), ended: 0, unread: end.unread.len(), ms };
    for t in &end.threads {
        let before = start.threads.iter().find(|s| s.id == t.id && s.created == t.created);
        let (cycles, user, kernel, new) = match before {
            Some(s) => (t.cycles.saturating_sub(s.cycles), t.user.saturating_sub(s.user), t.kernel.saturating_sub(s.kernel), false),
            // Made after the first snapshot: everything it ran is in the window.
            None if t.created >= start.system => (t.cycles, t.user, t.kernel, true),
            // There, but not read then.
            None => {
                compared.unread += 1;
                continue;
            }
        };
        let busy = match counted {
            Some(ticks) => cycles as f64 / ticks,
            None => (user + kernel) as f64 / wall,
        };
        let roles = roles.iter().filter(|r| r.0 == t.id).fold(0, |all, r| all | r.1);
        let name = match (t.name.is_empty(), before) {
            (true, Some(s)) => s.name.clone(),
            _ => t.name.clone(),
        };
        compared.threads.push(Busy {
            id: t.id,
            group: group(&name, roles, &t.start),
            name,
            start: t.start.clone(),
            roles,
            busy: busy.clamp(0.0, 1.0),
            user_ms: user as f64 / 1e4,
            kernel_ms: kernel as f64 / 1e4,
            new,
        });
    }
    compared.ended = start.threads.iter().filter(|s| !end.threads.iter().any(|t| t.id == s.id && t.created == s.created)).count();
    compared.threads.sort_by(|a, b| b.busy.total_cmp(&a.busy).then(a.id.cmp(&b.id)));
    compared
}

/// What larp saw a thread do, in words ("records lists, submits").
pub(crate) fn roles_text(roles: u8) -> String {
    use larp_gpu::profile::{FRAME_EVENTS, PRESENTS, RECORDS, SUBMITS};
    let words: Vec<&str> = [(RECORDS, "records lists"), (SUBMITS, "submits"), (PRESENTS, "presents"), (FRAME_EVENTS, "waits for frame events")]
        .into_iter()
        .filter(|&(bit, _)| roles & bit != 0)
        .map(|(_, word)| word)
        .collect();
    words.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_gpu::profile::{FRAME_EVENTS, PRESENTS, RECORDS, SUBMITS};

    fn module(name: &str) -> Start {
        Start::Module(name.to_owned())
    }

    #[test]
    fn what_a_thread_did_comes_first() {
        let title = Start::Unmapped;
        assert_eq!(group("", RECORDS, &title), Group::Recording);
        assert_eq!(group("", SUBMITS | PRESENTS, &title), Group::Submission);
        assert_eq!(group("", PRESENTS | RECORDS, &title), Group::Present);
        assert_eq!(group("larp-wide-0", RECORDS, &module("larp.exe")), Group::Recording);
        // Waiting for frame events alone says nothing of the group.
        assert_eq!(group("", FRAME_EVENTS, &title), Group::Title);
    }

    #[test]
    fn larps_threads_by_name() {
        let larp = module("larp.exe");
        assert_eq!(group("larp-pipelines-3", 0, &larp), Group::Pipelines);
        assert_eq!(group("larp-pipeline-blobs", 0, &larp), Group::Pipelines);
        assert_eq!(group("larp XMA decoder", 0, &larp), Group::Audio);
        assert_eq!(group("larp-relay", 0, &larp), Group::Submission);
        assert_eq!(group("larp-land-0", 0, &larp), Group::Submission);
        assert_eq!(group("larp-land", 0, &larp), Group::LarpWork);
        assert_eq!(group("larp-card-clock-graphics-held", 0, &larp), Group::Submission);
        assert_eq!(group("larp-frame-pacer", 0, &larp), Group::Present);
        assert_eq!(group("larp-window", 0, &larp), Group::Present);
        assert_eq!(group("dstorage 2", 0, &larp), Group::Storage);
        assert_eq!(group("larp-wide-1", 0, &larp), Group::LarpWork);
        assert_eq!(group("larp-textures-0", 0, &larp), Group::LarpWork);
        assert_eq!(group("title-main", 0, &larp), Group::Title);
        // The profiler build's names for the title's threads.
        assert_eq!(group("title: waits for frame events", 0, &Start::Unmapped), Group::Title);
    }

    #[test]
    fn unnamed_threads_by_where_they_started() {
        assert_eq!(group("", 0, &Start::Unmapped), Group::Title);
        assert_eq!(group("", 0, &module("larp.exe")), Group::LarpWork);
        assert_eq!(group("", 0, &module("nvwgf2umx.dll")), Group::Driver);
        assert_eq!(group("", 0, &module("D3D12Core.dll")), Group::Driver);
        assert_eq!(group("", 0, &module("amdxc64.dll")), Group::Driver);
        assert_eq!(group("", 0, &module("XAudio2_9.dll")), Group::Audio);
        assert_eq!(group("", 0, &module("ntdll.dll")), Group::System);
        assert_eq!(group("", 0, &module("something.dll")), Group::Other);
        assert_eq!(group("", 0, &Start::Unknown), Group::Other);
        // A name the rules do not know falls through to the start.
        assert_eq!(group("worker", 0, &module("nvwgf2umx.dll")), Group::Driver);
    }

    #[test]
    fn larps_groups() {
        let larps: Vec<Group> = Group::ALL.into_iter().filter(|g| g.larps()).collect();
        assert_eq!(larps, [Group::Recording, Group::Submission, Group::Present, Group::LarpWork]);
        assert_eq!(roles_text(RECORDS | SUBMITS), "records lists, submits");
        assert_eq!(roles_text(0), "");
    }

    fn thread(id: u32, created: u64, cycles: u64, user: u64) -> Thread {
        Thread { id, created, name: String::new(), start: Start::Unmapped, cycles, user, kernel: 0 }
    }

    #[test]
    fn busy_shares_from_two_snapshots() {
        let at = Instant::now();
        let start = Snapshot {
            threads: vec![thread(1, 10, 1_000, 0), thread(2, 10, 0, 0), thread(3, 10, 5, 0)],
            unread: vec![4],
            tsc: 1_000_000,
            system: 100,
            at,
        };
        let end = Snapshot {
            // 1 ran half the time; 2 all of it; 3 ended; 5 is new and ran a
            // quarter; 4 (not read at the start) is left out; 6 took a
            // reused id but is new.
            threads: vec![
                thread(1, 10, 501_000, 0),
                thread(2, 10, 1_000_000, 0),
                thread(5, 150, 250_000, 0),
                thread(4, 10, 9, 0),
                thread(6, 200, 0, 0),
            ],
            unread: Vec::new(),
            tsc: 2_000_000,
            system: 300,
            at: at + std::time::Duration::from_millis(10),
        };
        let c = compare(&start, &end, &[(2, RECORDS), (2, SUBMITS)]);
        assert_eq!(c.ended, 1);
        assert_eq!(c.unread, 1);
        let busy: Vec<(u32, f64, bool)> = c.threads.iter().map(|t| (t.id, t.busy, t.new)).collect();
        assert_eq!(busy, [(2, 1.0, false), (1, 0.5, false), (5, 0.25, true), (6, 0.0, true)]);
        assert_eq!(c.threads[0].roles, RECORDS | SUBMITS);
        assert_eq!(c.threads[0].group, Group::Submission);
        // Without the counter: user and kernel time over the window's.
        let (mut start, mut end) = (start, end);
        (start.tsc, end.tsc) = (0, 0);
        end.threads = vec![thread(1, 10, 0, 50_000)];
        let c = compare(&start, &end, &[]);
        assert!((c.threads[0].busy - 0.5).abs() < 1e-9);
    }
}
