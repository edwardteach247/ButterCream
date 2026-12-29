#!/usr/bin/env python3
"""
ButterCream Profile Analyzer.

Turns raw profiler outputs into a concise, agent-ready Markdown report
(`profile_summary.md`) so optimization work is always driven by real CPU/GPU
hotspots, lock waits, and memory pressure instead of guesswork.

Supports:
  --cardtimes-log <path>   Parse ButterCream diag logs (LARP_CARD_TIMES=1 + drawstat + hitch/slow_call)
  --nsys-sqlite <path>     Parse NVIDIA Nsight Systems SQLite export (`nsys export --type sqlite`)
  --xperf-txt <path>       Parse Windows ETW `xperf -a profile -detail` CPU sampling output
  --guest-pe <path>        Read-only PE32+ image (`'rb'`) for `.pdata` guest RAGE symbolication
  --etl <path>             Fast binary `.etl` SampledProfile extractor (Win32 `ProcessTrace`, no `xperf -a dumper`)
  --stdout-log <path>      Optional `stdout.log` to auto-parse `mapped at 0x...` guest image base
  --guest-rva-map <path>   Parse `larp-image-*.dll!0x<rva>` / raw VA / `xperf -a dumper` samples
  --guest-base <hex>       Optional runtime guest image base override (e.g. `0x140000000`)
  --tracy-csv <path>       Parse `tracy-csvexport` zone summary CSV
  --presentmon-csv <path>  Parse Intel PresentMon v2.6+ CSV (`--v2_metrics` or `--v1_metrics`)
  --uprof-csv <path>       Parse AMD uProf (`AMDuProfCLI report`) CSV summary
  --out <path>             Output Markdown path (defaults to stdout)
"""
from __future__ import annotations

import argparse
import bisect
import csv
from dataclasses import dataclass
import os
import re
import sqlite3
import struct
import sys
from collections import defaultdict
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

HOST_LINE_RE = re.compile(
    r"larp_gpu::host:\s+([\d.]+)\s+fps,\s+([\d.]+)\s+ms/frame\s+\(([\d.]+)\s+ms preparing.*?\),\s+(\d+)\s+draws/frame"
)
CARDZONES_RE = re.compile(
    r"larp_gpu::cardzones:.*per frame over (\d+) frames:\s+graphics queue ([\d.]+) ms in (\d+) kinds,\s+compute queue ([\d.]+) ms in (\d+) kinds.*?the heaviest as ms a frame \(stretches a frame, the longest stretch in ms\):\s*(.+)$"
)
CARDZONE_ITEM_RE = re.compile(r"^(.*?)\s+([\d.]+)\s+\(([\d.]+),\s*([\d.]+)\)$")
DRAWSTAT_VIEWS_RE = re.compile(
    r"views for draws per frame, all recording threads:\s+(\d+) binds' tables ([\d.]+) ms;\s+(\d+) entries looked at.*?(\d+) waits for the heap's lock ([\d.]+) ms;\s+(\d+) asks that a view's memory be readable ([\d.]+) ms"
)
SLOW_CALL_RE = re.compile(r"slow_call\s+what=(\S+)\s+ms=([\d.]+)")
PIPE_STALL_RE = re.compile(r"pipeline: stall on draw/dispatch\s+ms=(\d+)\s+kind=\"([^\"]+)\".*made_here=(\S+)")
HITCH_RE = re.compile(r"hitch:\s+frame=\d+\s+dt_ms=([\d.]+).*culprit=(\S+)")
GUEST_MOD_RE = re.compile(r"^(?:larp-image|larp-bolt|game_scarlett_master|game\.exe)", re.IGNORECASE)
STDOUT_MAPPED_AT_RE = re.compile(r"\bmapped\s+at\s+0x([0-9a-fA-F]+)\b", re.IGNORECASE)
HEX_ONLY_RE = re.compile(r"^0x([0-9a-fA-F]+)$")
SUB_HEX_RE = re.compile(r"^sub_([0-9a-fA-F]+)(?:\+0x([0-9a-fA-F]+))?$", re.IGNORECASE)
MOD_OFFSET_RE = re.compile(
    r"(?:larp-image[^+!\s,]*|larp-bolt[^+!\s,]*|game_scarlett_master\.exe|game\.exe)"
    r"\s*[+!]\s*(?:0x)?([0-9a-fA-F]+)\b",
    re.IGNORECASE,
)
UNKNOWN_OFFSET_RE = re.compile(r'^"?unknown"?\s*\+\s*0x([0-9a-fA-F]+)$', re.IGNORECASE)
RUST_MOD_RE = re.compile(r"\bpub\s+mod\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\{")
RUST_CONST_HEX_RE = re.compile(
    r"\bpub\s+const\s+([A-Z0-9_]+)\s*:\s*(?:usize|u64|u32)\s*=\s*0x([0-9a-fA-F_]+)\s*;"
)
SYMBOL_ENTRY_RE = re.compile(
    r"SymbolEntry\s*\{(.*?)\n\s*\}",
    re.DOTALL,
)
SYMBOL_NAME_RE = re.compile(r'\bname:\s*"([^"]+)"')
SYMBOL_RVA_RE = re.compile(r"\brva:\s*0x([0-9a-fA-F_]+)")
NON_RVA_CONST_SUFFIXES = (
    "_BYTES",
    "_CAP",
    "_MASK",
    "_OFF",
    "_OFFSET",
    "_LEN",
    "_PERIOD",
    "_FLAG",
    "_FLAGS",
    "_VERSION",
    "_SIZE",
    "_IMAGE_BASE",
    "_IMAGE_BASE_U64",
    "_VAL",
    "_SIGNAL",
    "_STOCK",
    "_CRISP",
    "_COUNT",
    "_PLACES",
    "_CORNERS",
    "_QUALITY",
    "_WAIT_MS",
    "_MIN_VRAM",
    "_MIN_HOST_RAM",
    "_GIB",
    "_BIT",
    "_BITS",
    "_ID",
)
NON_RVA_CONST_PREFIXES = ("TEST_", "RETAIL_1_0_2_1_IMAGE_BASE", "MIN_", "MAX_")
DEFAULT_RETAIL_BASE = 0x1_4000_0000
MAX_GUEST_RVA_SPAN = 0x2000_0000
MAX_PDATA_BYTES = 64 * 1024 * 1024

# Classic NT Kernel Logger ETW provider GUIDs (little-endian raw 16-byte form).
_ETW_PERFINFO_D1 = 0xCE1DBFB4
_ETW_PERFINFO_GUID = bytes.fromhex("b4bf1dce7e13a64d87b03f59aa102cbc")
_ETW_PROCESS_D1 = 0x3D6FA8D0
_ETW_PROCESS_GUID = bytes.fromhex("d0a86f3d05fed0119dda00c04fd7ba7c")
_ETW_THREAD_D1 = 0x3D6FA8D1
_ETW_THREAD_GUID = bytes.fromhex("d1a86f3d05fed0119dda00c04fd7ba7c")
_ETW_IMAGE_D1 = 0x2CB15D1D
_ETW_IMAGE_GUID = bytes.fromhex("1d5db12cc15fd211abe100a0c911f518")
_ETW_PROCESS_TRACE_MODE_EVENT_RECORD = 0x10000000
_ETW_INVALID_HANDLE = 0xFFFFFFFFFFFFFFFF
_LARP_EXE_PROC_RE = re.compile(rb"\x00larp\.exe\x00", re.IGNORECASE)


@dataclass(frozen=True)
class EtlGuestSampleResult:
    """Result from direct Win32 `ProcessTrace` binary `.etl` SampledProfile extraction."""

    samples: list[tuple[int, float]]
    larp_pids: list[int]
    larp_total_samples: int
    guest_total_samples: int
    guest_base: int | None
    guest_size: int | None
    guest_image_name: str | None
    total_events: int
    elapsed_sec: float


def parse_stdout_guest_base(log_path: Path) -> int | None:
    """Extracts runtime guest image base from `stdout.log` (`mapped at 0x...`)."""
    if not log_path.is_file():
        return None
    try:
        with log_path.open("r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                m = STDOUT_MAPPED_AT_RE.search(line)
                if m:
                    return int(m.group(1), 16)
                if i >= 200:
                    break
    except OSError:
        return None
    return None


def _is_larp_process_payload(raw: bytes) -> bool:
    """Matches NT Kernel `Process` payload ANSI ImageFileName for exact `larp.exe`."""
    return len(raw) >= 36 and bool(_LARP_EXE_PROC_RE.search(raw))


def _parse_image_load_payload(raw: bytes) -> tuple[int, int, int, str] | None:
    """Parses 64-bit NT Kernel `Image` Load/DCStart/DCEnd payload -> (pid, base, size, path)."""
    if len(raw) < 58:
        return None
    img_base, img_size, pid = struct.unpack_from("<QQI", raw, 0)
    if img_base == 0 or img_size == 0:
        return None
    path_bytes = raw[56:]
    even_len = len(path_bytes) & ~1
    path_str = path_bytes[:even_len].decode("utf-16-le", errors="ignore").split("\x00", 1)[0]
    if not path_str:
        return None
    return (pid, img_base, img_size, path_str)


def _select_guest_image_range(
    larp_pids: set[int],
    image_records: list[tuple[int, int, int, str]],
    guest_base: int | None,
    pdata: PdataTable | None,
) -> tuple[int | None, int | None, int | None, str | None]:
    """Selects `(pid, base, size, basename)` for the mapped guest game executable."""
    candidates: list[tuple[int, int, int, str]] = []
    for pid, base, size, path_str in image_records:
        if larp_pids and pid not in larp_pids:
            continue
        leaf = path_str.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
        if GUEST_MOD_RE.match(leaf):
            candidates.append((pid, base, size, leaf))

    if guest_base and guest_base > 0:
        for cand in candidates:
            if cand[1] == guest_base:
                return cand
        fallback_size = pdata.size_of_image if (pdata and pdata.size_of_image) else MAX_GUEST_RVA_SPAN
        return (None, guest_base, fallback_size, None)

    if candidates:
        if pdata and pdata.size_of_image:
            exact = [c for c in candidates if c[2] == pdata.size_of_image]
            if exact:
                return max(exact, key=lambda c: c[2])
        return max(candidates, key=lambda c: c[2])

    return (None, None, None, None)


def extract_etl_guest_samples(
    etl_path: Path,
    pdata: PdataTable | None = None,
    guest_base: int | None = None,
) -> EtlGuestSampleResult:
    """Streams a binary Windows `.etl` directly via `advapi32.dll` `OpenTraceW`+`ProcessTrace`."""
    if not etl_path.is_file():
        raise FileNotFoundError(f"ETW trace not found: {etl_path}")
    if sys.platform != "win32":
        raise RuntimeError("Binary .etl extraction requires Windows (advapi32.dll ProcessTrace).")

    import ctypes
    from ctypes import wintypes
    import time

    if ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("Binary .etl extraction requires 64-bit Python.")

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _SYSTEMTIME(ctypes.Structure):
        _fields_ = [
            ("wYear", wintypes.WORD),
            ("wMonth", wintypes.WORD),
            ("wDayOfWeek", wintypes.WORD),
            ("wDay", wintypes.WORD),
            ("wHour", wintypes.WORD),
            ("wMinute", wintypes.WORD),
            ("wSecond", wintypes.WORD),
            ("wMilliseconds", wintypes.WORD),
        ]

    class _TIME_ZONE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("Bias", wintypes.LONG),
            ("StandardName", wintypes.WCHAR * 32),
            ("StandardDate", _SYSTEMTIME),
            ("StandardBias", wintypes.LONG),
            ("DaylightName", wintypes.WCHAR * 32),
            ("DaylightDate", _SYSTEMTIME),
            ("DaylightBias", wintypes.LONG),
        ]

    class _EVENT_TRACE_HEADER(ctypes.Structure):
        _fields_ = [
            ("Size", wintypes.USHORT),
            ("FieldTypeFlags", wintypes.USHORT),
            ("Type", ctypes.c_ubyte),
            ("Level", ctypes.c_ubyte),
            ("Version", wintypes.USHORT),
            ("ThreadId", wintypes.ULONG),
            ("ProcessId", wintypes.ULONG),
            ("TimeStamp", ctypes.c_int64),
            ("Guid", _GUID),
            ("KernelTime", wintypes.ULONG),
            ("UserTime", wintypes.ULONG),
        ]

    class _EVENT_TRACE(ctypes.Structure):
        _fields_ = [
            ("Header", _EVENT_TRACE_HEADER),
            ("InstanceId", wintypes.ULONG),
            ("ParentInstanceId", wintypes.ULONG),
            ("ParentGuid", _GUID),
            ("MofData", ctypes.c_void_p),
            ("MofLength", wintypes.ULONG),
            ("ClientContext", wintypes.ULONG),
        ]

    class _TRACE_LOGFILE_HEADER(ctypes.Structure):
        _fields_ = [
            ("BufferSize", wintypes.ULONG),
            ("Version", wintypes.ULONG),
            ("ProviderVersion", wintypes.ULONG),
            ("NumberOfProcessors", wintypes.ULONG),
            ("EndTime", ctypes.c_int64),
            ("TimerResolution", wintypes.ULONG),
            ("MaximumFileSize", wintypes.ULONG),
            ("LogFileMode", wintypes.ULONG),
            ("BuffersWritten", wintypes.ULONG),
            ("StartBuffers", wintypes.ULONG),
            ("PointerSize", wintypes.ULONG),
            ("EventsLost", wintypes.ULONG),
            ("CpuSpeedInMHz", wintypes.ULONG),
            ("LoggerName", wintypes.LPWSTR),
            ("LogFileName", wintypes.LPWSTR),
            ("TimeZone", _TIME_ZONE_INFORMATION),
            ("BootTime", ctypes.c_int64),
            ("PerfFreq", ctypes.c_int64),
            ("StartTime", ctypes.c_int64),
            ("ReservedFlags", wintypes.ULONG),
            ("BuffersLost", wintypes.ULONG),
        ]

    _EVENT_RECORD_CALLBACK = ctypes.WINFUNCTYPE(None, ctypes.c_void_p)

    class _EVENT_TRACE_LOGFILEW(ctypes.Structure):
        _fields_ = [
            ("LogFileName", wintypes.LPWSTR),
            ("LoggerName", wintypes.LPWSTR),
            ("CurrentTime", ctypes.c_int64),
            ("BuffersRead", wintypes.ULONG),
            ("ProcessTraceMode", wintypes.ULONG),
            ("CurrentEvent", _EVENT_TRACE),
            ("LogfileHeader", _TRACE_LOGFILE_HEADER),
            ("BufferCallback", ctypes.c_void_p),
            ("BufferSize", wintypes.ULONG),
            ("Filled", wintypes.ULONG),
            ("EventsLost", wintypes.ULONG),
            ("EventRecordCallback", _EVENT_RECORD_CALLBACK),
            ("IsKernelTrace", wintypes.ULONG),
            ("Context", ctypes.c_void_p),
        ]

    u32_fa = ctypes.c_uint32.from_address
    u16_fa = ctypes.c_uint16.from_address
    u8_fa = ctypes.c_uint8.from_address
    u64_fa = ctypes.c_uint64.from_address
    string_at = ctypes.string_at

    perfinfo_d1 = _ETW_PERFINFO_D1
    perfinfo_guid = _ETW_PERFINFO_GUID
    process_d1 = _ETW_PROCESS_D1
    process_guid = _ETW_PROCESS_GUID
    thread_d1 = _ETW_THREAD_D1
    thread_guid = _ETW_THREAD_GUID
    image_d1 = _ETW_IMAGE_D1
    image_guid = _ETW_IMAGE_GUID

    tid_live: dict[int, int] = {}
    tid_end: dict[int, int] = {}
    larp_pids: set[int] = set()
    image_records: list[tuple[int, int, int, str]] = []
    seen_images: set[tuple[int, int, int, str]] = set()
    sp_known: list[tuple[int, int, int]] = []
    sp_unknown: list[tuple[int, int, int, int]] = []
    sp_known_append = sp_known.append
    sp_unknown_append = sp_unknown.append
    total_events = 0

    @_EVENT_RECORD_CALLBACK
    def _on_event(addr: int) -> None:
        nonlocal total_events
        total_events += 1
        d1 = u32_fa(addr + 24).value
        if d1 == perfinfo_d1:
            if u8_fa(addr + 45).value == 46:
                ud_len = u16_fa(addr + 86).value
                if ud_len >= 12 and string_at(addr + 24, 16) == perfinfo_guid:
                    ud = u64_fa(addr + 96).value
                    if ud:
                        ip = u64_fa(ud).value
                        tid = u32_fa(ud + 8).value
                        cnt = (u16_fa(ud + 12).value or 1) if ud_len >= 14 else 1
                        pid = tid_live.get(tid)
                        if pid is not None:
                            sp_known_append((pid, ip, cnt))
                        else:
                            sp_unknown_append((tid, u32_fa(addr + 12).value, ip, cnt))
        elif d1 == thread_d1:
            op = u8_fa(addr + 45).value
            if op in (1, 2, 3, 4) and string_at(addr + 24, 16) == thread_guid:
                ud_len = u16_fa(addr + 86).value
                if ud_len >= 8:
                    ud = u64_fa(addr + 96).value
                    if ud:
                        pid = u32_fa(ud).value
                        tid = u32_fa(ud + 4).value
                        if op in (1, 3):
                            tid_live[tid] = pid
                        else:
                            tid_end[tid] = pid
        elif d1 == process_d1:
            op = u8_fa(addr + 45).value
            if op in (1, 2, 3, 4) and string_at(addr + 24, 16) == process_guid:
                ud_len = u16_fa(addr + 86).value
                if ud_len >= 36:
                    ud = u64_fa(addr + 96).value
                    if ud:
                        raw = string_at(ud, ud_len)
                        if _is_larp_process_payload(raw):
                            larp_pids.add(struct.unpack_from("<I", raw, 8)[0])
        elif d1 == image_d1:
            op = u8_fa(addr + 45).value
            if op in (3, 4, 10) and string_at(addr + 24, 16) == image_guid:
                ud_len = u16_fa(addr + 86).value
                if ud_len >= 58:
                    ud = u64_fa(addr + 96).value
                    if ud:
                        parsed = _parse_image_load_payload(string_at(ud, ud_len))
                        if parsed is not None:
                            pid, base, size, path_str = parsed
                            leaf = path_str.rsplit("\\", 1)[-1].rsplit("/", 1)[-1].lower()
                            if leaf == "larp.exe":
                                larp_pids.add(pid)
                            elif GUEST_MOD_RE.match(leaf):
                                key = (pid, base, size, path_str)
                                if key not in seen_images:
                                    seen_images.add(key)
                                    image_records.append(key)

    advapi = ctypes.WinDLL("advapi32.dll", use_last_error=True)
    advapi.OpenTraceW.argtypes = [ctypes.POINTER(_EVENT_TRACE_LOGFILEW)]
    advapi.OpenTraceW.restype = ctypes.c_uint64
    advapi.ProcessTrace.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        wintypes.ULONG,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi.ProcessTrace.restype = wintypes.ULONG
    advapi.CloseTrace.argtypes = [ctypes.c_uint64]
    advapi.CloseTrace.restype = wintypes.ULONG

    log = _EVENT_TRACE_LOGFILEW()
    log.LogFileName = str(etl_path)
    log.ProcessTraceMode = _ETW_PROCESS_TRACE_MODE_EVENT_RECORD
    log.EventRecordCallback = _on_event

    t0 = time.perf_counter()
    handle = advapi.OpenTraceW(ctypes.byref(log))
    if handle == _ETW_INVALID_HANDLE:
        err = ctypes.get_last_error()
        raise OSError(err, f"OpenTraceW failed for {etl_path} (Win32 error {err})")
    try:
        handle_arr = (ctypes.c_uint64 * 1)(handle)
        rc = advapi.ProcessTrace(handle_arr, 1, None, None)
        if rc != 0:
            raise OSError(rc, f"ProcessTrace failed for {etl_path} (Win32 error {rc})")
    finally:
        advapi.CloseTrace(handle)
    elapsed_sec = time.perf_counter() - t0

    sel_pid, sel_base, sel_size, sel_leaf = _select_guest_image_range(
        larp_pids, image_records, guest_base, pdata
    )
    target_pids = {sel_pid} if sel_pid is not None else larp_pids

    if not target_pids:
        return EtlGuestSampleResult(
            samples=[],
            larp_pids=[],
            larp_total_samples=0,
            guest_total_samples=0,
            guest_base=sel_base,
            guest_size=sel_size,
            guest_image_name=sel_leaf,
            total_events=total_events,
            elapsed_sec=elapsed_sec,
        )

    guest_end = (sel_base + sel_size) if (sel_base is not None and sel_size is not None) else 0
    rva_counts: dict[int, int] = defaultdict(int)
    larp_total_samples = 0
    guest_total_samples = 0

    for pid, ip, cnt in sp_known:
        if pid in target_pids:
            larp_total_samples += cnt
            if sel_base is not None and sel_base <= ip < guest_end:
                guest_total_samples += cnt
                rva_counts[ip - sel_base] += cnt

    for tid, hdr_pid, ip, cnt in sp_unknown:
        pid = tid_end.get(tid)
        if pid is None:
            pid = tid_live.get(tid)
        if pid is None and hdr_pid != 0xFFFFFFFF:
            pid = hdr_pid
        if pid in target_pids:
            larp_total_samples += cnt
            if sel_base is not None and sel_base <= ip < guest_end:
                guest_total_samples += cnt
                rva_counts[ip - sel_base] += cnt

    samples = [(rva, float(cnt)) for rva, cnt in rva_counts.items()]
    return EtlGuestSampleResult(
        samples=samples,
        larp_pids=sorted(target_pids),
        larp_total_samples=larp_total_samples,
        guest_total_samples=guest_total_samples,
        guest_base=sel_base,
        guest_size=sel_size,
        guest_image_name=sel_leaf,
        total_events=total_events,
        elapsed_sec=elapsed_sec,
    )


@dataclass(frozen=True)
class PdataTable:
    """Sorted read-only PE32+ `.pdata` (`IMAGE_RUNTIME_FUNCTION_ENTRY`) lookup table."""

    image_base: int
    size_of_image: int
    entries: list[tuple[int, int]]  # sorted (begin_rva, end_rva)
    starts: list[int]
    source_path: Path | None = None

    def find(self, rva: int) -> tuple[int, int] | None:
        if not self.entries or rva < 0:
            return None
        idx = bisect.bisect_right(self.starts, rva) - 1
        if 0 <= idx < len(self.entries):
            begin, end = self.entries[idx]
            if begin <= rva < end:
                return (begin, end)
        return None


def parse_pe_pdata(pe_path: Path) -> PdataTable:
    """Strictly read-only (`'rb'`) PE32+ `.pdata` parser (headers + exception dir only)."""
    if not pe_path.is_file():
        raise FileNotFoundError(f"Guest PE not found: {pe_path}")
    file_size = pe_path.stat().st_size
    if file_size < 0x100:
        raise ValueError(f"File too small to be a PE32+ image: {pe_path}")

    with pe_path.open("rb") as f:
        dos = f.read(0x40)
        if len(dos) < 0x40 or dos[:2] != b"MZ":
            raise ValueError(f"Not a valid PE file (missing MZ): {pe_path}")
        e_lfanew = struct.unpack_from("<I", dos, 0x3C)[0]
        if e_lfanew < 0x40 or e_lfanew + 24 > file_size:
            raise ValueError(f"Invalid e_lfanew ({e_lfanew:#x}) in PE: {pe_path}")

        f.seek(e_lfanew)
        pe_hdr = f.read(24)
        if len(pe_hdr) < 24 or pe_hdr[:4] != b"PE\x00\x00":
            raise ValueError(f"Missing PE signature: {pe_path}")
        num_sections = struct.unpack_from("<H", pe_hdr, 6)[0]
        opt_size = struct.unpack_from("<H", pe_hdr, 20)[0]
        if opt_size < 112 or e_lfanew + 24 + opt_size > file_size:
            raise ValueError(f"Invalid optional header size ({opt_size:#x}) in PE: {pe_path}")
        if num_sections > 256:
            raise ValueError(f"Implausible section count ({num_sections}) in PE: {pe_path}")

        opt = f.read(opt_size)
        if len(opt) < opt_size:
            raise ValueError(f"Truncated optional header in PE: {pe_path}")
        magic = struct.unpack_from("<H", opt, 0)[0]
        if magic != 0x20B:
            raise ValueError(f"Expected PE32+ (0x20B), got {magic:#x}: {pe_path}")
        image_base = struct.unpack_from("<Q", opt, 24)[0]
        size_of_image = struct.unpack_from("<I", opt, 56)[0]
        num_dirs = struct.unpack_from("<I", opt, 108)[0]
        if num_dirs <= 3 or opt_size < 112 + 4 * 8:
            return PdataTable(image_base, size_of_image, [], [], pe_path)

        # Data directory [3] = IMAGE_DIRECTORY_ENTRY_EXCEPTION (.pdata)
        exc_rva, exc_size = struct.unpack_from("<II", opt, 112 + 3 * 8)
        if exc_rva == 0 or exc_size < 12:
            return PdataTable(image_base, size_of_image, [], [], pe_path)
        if exc_size > MAX_PDATA_BYTES:
            raise ValueError(f"Exception directory exceeds {MAX_PDATA_BYTES} bytes: {exc_size:#x}")

        sec_bytes = f.read(num_sections * 40)
        if len(sec_bytes) < num_sections * 40:
            raise ValueError(f"Truncated section headers in PE: {pe_path}")

        file_off: int | None = None
        max_avail = 0
        for i in range(num_sections):
            off = i * 40
            vsize, vrva, rsize, rptr = struct.unpack_from("<IIII", sec_bytes, off + 8)
            span = max(vsize, rsize)
            if vrva <= exc_rva < vrva + span:
                delta = exc_rva - vrva
                if delta >= rsize:
                    return PdataTable(image_base, size_of_image, [], [], pe_path)
                file_off = rptr + delta
                max_avail = rsize - delta
                break

        if file_off is None or file_off >= file_size:
            return PdataTable(image_base, size_of_image, [], [], pe_path)

        to_read = min(exc_size, max_avail, file_size - file_off)
        usable = (to_read // 12) * 12
        if usable < 12:
            return PdataTable(image_base, size_of_image, [], [], pe_path)

        f.seek(file_off)
        raw_pdata = f.read(usable)

    entries: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    limit = (len(raw_pdata) // 12) * 12
    for begin, end, _unwind in struct.iter_unpack("<III", raw_pdata[:limit]):
        if 0 < begin < end:
            if size_of_image and end > size_of_image:
                continue
            pair = (begin, end)
            if pair not in seen:
                seen.add(pair)
                entries.append(pair)
    entries.sort()
    starts = [b for b, _ in entries]
    return PdataTable(image_base, size_of_image, entries, starts, pe_path)


def _strip_rust_line_comment(line: str) -> str:
    idx = line.find("//")
    return line if idx < 0 else line[:idx]


def _is_rva_const_name(name: str) -> bool:
    if name.startswith(NON_RVA_CONST_PREFIXES):
        return False
    if name.endswith(NON_RVA_CONST_SUFFIXES):
        return False
    return True


def load_titledb_rvas(repo_root: Path) -> dict[int, str]:
    """Loads named retail RVAs from `crates/larp-titledb/src/{rvadb/*.rs,lib.rs}`."""
    titledb_src = repo_root / "crates" / "larp-titledb" / "src"
    if not titledb_src.is_dir():
        return {}

    rva_map: dict[int, str] = {}

    # 1. `SymbolEntry` records in `lib.rs` (clean semantic names like `grc_flush_draw_state`).
    lib_rs = titledb_src / "lib.rs"
    if lib_rs.is_file():
        text = lib_rs.read_text(encoding="utf-8", errors="ignore")
        for block in SYMBOL_ENTRY_RE.finditer(text):
            body = block.group(1)
            nm = SYMBOL_NAME_RE.search(body)
            rv = SYMBOL_RVA_RE.search(body)
            if not nm or not rv:
                continue
            val = int(rv.group(1).replace("_", ""), 16)
            if 0x1000 <= val < MAX_GUEST_RVA_SPAN:
                rva_map.setdefault(val, nm.group(1))

    # 2. Module-scoped constants in `rvadb/**/*.rs`.
    rvadb_dir = titledb_src / "rvadb"
    if rvadb_dir.is_dir():
        for rs in sorted(rvadb_dir.rglob("*.rs")):
            file_stem = rs.stem
            mod_stack: list[tuple[str, int]] = []  # (mod_name, brace_depth_at_open)
            depth = 0
            try:
                content = rs.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for raw_line in content.splitlines():
                line = _strip_rust_line_comment(raw_line)
                if not line.strip():
                    continue
                m_mod = RUST_MOD_RE.search(line)
                if m_mod:
                    mod_name = m_mod.group(1)
                    if mod_name != "tests":
                        mod_stack.append((mod_name, depth + 1))
                elif not any(nm == "tests" for nm, _ in mod_stack):
                    m_const = RUST_CONST_HEX_RE.search(line)
                    if m_const:
                        cname = m_const.group(1)
                        if _is_rva_const_name(cname):
                            val = int(m_const.group(2).replace("_", ""), 16)
                            if 0x1000 <= val < MAX_GUEST_RVA_SPAN:
                                prefix = "::".join([file_stem] + [nm for nm, _ in mod_stack])
                                rva_map.setdefault(val, f"{prefix}::{cname}")
                depth += line.count("{") - line.count("}")
                while mod_stack and depth < mod_stack[-1][1]:
                    mod_stack.pop()
    return rva_map


def auto_detect_guest_pe(search_dirs: list[Path]) -> Path | None:
    """Checks run directories (non-destructive) for a mapped `larp-image-*.dll` or `larp-bolt-*.exe`."""
    patterns = ("larp-image-*.dll", "larp-bolt-*.exe", "buttercream-bolt-*.exe")
    seen: set[Path] = set()
    for d in search_dirs:
        if not d or not d.is_dir():
            continue
        rd = d.resolve()
        if rd in seen:
            continue
        seen.add(rd)
        for pat in patterns:
            matches = sorted(rd.glob(pat))
            if matches:
                return matches[0]
    return None


def resolve_sample_rva(
    addr: int,
    pdata: PdataTable | None = None,
    guest_base: int | None = None,
) -> int | None:
    """Converts a raw VA or RVA integer to a guest image RVA."""
    if addr <= 0:
        return None
    img_span = pdata.size_of_image if (pdata and pdata.size_of_image) else MAX_GUEST_RVA_SPAN
    if guest_base and guest_base > 0 and addr >= guest_base:
        rva = addr - guest_base
        if 0 < rva < img_span:
            return rva
    if pdata and pdata.image_base > 0 and pdata.image_base <= addr < pdata.image_base + img_span:
        return addr - pdata.image_base
    if DEFAULT_RETAIL_BASE <= addr < DEFAULT_RETAIL_BASE + img_span:
        return addr - DEFAULT_RETAIL_BASE
    if 0 < addr < img_span:
        return addr
    return None


def _extract_guest_rva_from_fn(
    fn_text: str,
    pdata: PdataTable | None = None,
    guest_base: int | None = None,
) -> int | None:
    s = fn_text.strip().strip('"').strip()
    if not s or s == "?" or s.lower() == "unknown":
        return None
    m_hex = HEX_ONLY_RE.match(s)
    if m_hex:
        return resolve_sample_rva(int(m_hex.group(1), 16), pdata, guest_base)
    m_sub = SUB_HEX_RE.match(s)
    if m_sub:
        base_val = int(m_sub.group(1), 16)
        delta = int(m_sub.group(2), 16) if m_sub.group(2) else 0
        return resolve_sample_rva(base_val + delta, pdata, guest_base)
    m_unk = UNKNOWN_OFFSET_RE.match(s)
    if m_unk:
        return resolve_sample_rva(int(m_unk.group(1), 16), pdata, guest_base)
    return None


def parse_guest_rva_map(
    path: Path,
    pdata: PdataTable | None = None,
    guest_base: int | None = None,
) -> list[tuple[int, float]]:
    """Parses guest RVA/VA samples from xperf profile, xperf dumper, CSV/TSV, or text maps."""
    if not path.is_file() or path.stat().st_size == 0:
        return []

    samples: list[tuple[int, float]] = []
    header_cols: dict[str, int] | None = None

    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            low = s.lower()
            if low.startswith("process name"):
                continue

            # 1. `xperf -a dumper` SampledProfile rows:
            #    SampledProfile, TimeStamp, Process Name ( PID), ThreadID, InstructionPointer, ...
            if low.startswith("sampledprofile,"):
                parts = [p.strip() for p in s.split(",")]
                if len(parts) >= 5:
                    proc = parts[2].lower()
                    if "larp.exe" not in proc:
                        continue
                    ip_tok = parts[4].strip('"')
                    try:
                        ip_val = int(ip_tok, 16)
                    except ValueError:
                        continue
                    rva = resolve_sample_rva(ip_val, pdata, guest_base)
                    if rva is not None:
                        samples.append((rva, 1.0))
                continue

            # 2. CSV header detection (for `rva,weight` / `ip,samples` / etc.)
            if header_cols is None and "," in s and not re.search(r"0x[0-9a-fA-F]+", s):
                hdr_parts = [p.strip().strip('"').lower() for p in s.split(",")]
                if any(h in ("rva", "va", "ip", "rip", "address", "addr", "offset") for h in hdr_parts):
                    header_cols = {h: i for i, h in enumerate(hdr_parts)}
                    continue

            # 3. Header-driven CSV rows
            if header_cols is not None and "," in s:
                parts = [p.strip().strip('"') for p in s.split(",")]
                proc_i = next((header_cols[k] for k in ("process", "process name", "proc") if k in header_cols), None)
                if proc_i is not None and proc_i < len(parts) and "larp" not in parts[proc_i].lower():
                    continue
                mod_i = next((header_cols[k] for k in ("module", "mod") if k in header_cols), None)
                if mod_i is not None and mod_i < len(parts) and parts[mod_i]:
                    if not GUEST_MOD_RE.match(parts[mod_i]):
                        continue
                addr_i = next(
                    (header_cols[k] for k in ("rva", "va", "ip", "rip", "address", "addr", "offset") if k in header_cols),
                    None,
                )
                w_i = next(
                    (header_cols[k] for k in ("weight", "samples", "hits", "count", "self_samples", "self") if k in header_cols),
                    None,
                )
                if addr_i is not None and addr_i < len(parts):
                    tok = parts[addr_i]
                    try:
                        addr_val = int(tok, 16) if tok.lower().startswith("0x") or re.fullmatch(r"[0-9a-fA-F]+", tok) else 0
                    except ValueError:
                        addr_val = 0
                    weight = 1.0
                    if w_i is not None and w_i < len(parts):
                        try:
                            weight = float(parts[w_i])
                        except ValueError:
                            weight = 0.0
                    rva = resolve_sample_rva(addr_val, pdata, guest_base)
                    if rva is not None and weight > 0:
                        samples.append((rva, weight))
                    continue

            # 4. `xperf -a profile -detail` rows: Process (PID), Weight, Usage %, Module!Sym
            if "," in s:
                parts = [p.strip() for p in s.split(",", 3)]
                if len(parts) == 4 and parts[0].lower().startswith("larp.exe"):
                    try:
                        weight = float(parts[1])
                    except ValueError:
                        weight = 0.0
                    sym_full = parts[3]
                    if weight > 0 and "!" in sym_full:
                        mod_p, fn_p = sym_full.split("!", 1)
                        mod_c = mod_p.strip().strip('"')
                        if GUEST_MOD_RE.match(mod_c):
                            rva = _extract_guest_rva_from_fn(fn_p, pdata, guest_base)
                            if rva is not None:
                                samples.append((rva, weight))
                    continue

            # 5. `larp-image-*.dll!0x<rva>` / `larp-image-*.dll+0x<rva>` with optional weight
            m_mod = MOD_OFFSET_RE.search(s)
            if m_mod:
                rva = resolve_sample_rva(int(m_mod.group(1), 16), pdata, guest_base)
                if rva is None:
                    continue
                weight = 1.0
                # Check trailing numeric field (comma/tab/space separated)
                tail = s[m_mod.end() :].strip(" ,;\t")
                if tail:
                    tok = re.split(r"[\s,;]+", tail)[0]
                    try:
                        cand = float(tok)
                        if cand > 0:
                            weight = cand
                    except ValueError:
                        pass
                else:
                    lead = s[: m_mod.start()].strip(" ,;\t")
                    if lead:
                        tok = re.split(r"[\s,;]+", lead)[-1]
                        try:
                            cand = float(tok)
                            if cand > 0:
                                weight = cand
                        except ValueError:
                            pass
                samples.append((rva, weight))
                continue

            # 6. Simple 2-column `<rva_or_va> <weight>` or `<rva_or_va>,<weight>`
            toks = [t.strip().strip('"') for t in re.split(r"[\s,;]+", s) if t.strip()]
            if toks and HEX_ONLY_RE.match(toks[0]):
                rva = resolve_sample_rva(int(toks[0], 16), pdata, guest_base)
                if rva is not None:
                    weight = 1.0
                    if len(toks) >= 2:
                        try:
                            weight = float(toks[1])
                        except ValueError:
                            weight = 0.0
                    if weight > 0:
                        samples.append((rva, weight))

    return samples


def _annotate_guest_func(
    begin: int,
    end: int | None,
    image_base: int,
    known_rvas: dict[int, str],
    sorted_known_keys: list[int],
) -> str:
    if begin in known_rvas:
        return known_rvas[begin]
    base_name = f"sub_{image_base + begin:X}"
    if end is not None and end > begin and sorted_known_keys:
        lo = bisect.bisect_right(sorted_known_keys, begin)
        hi = bisect.bisect_left(sorted_known_keys, end)
        inner: list[str] = []
        for krva in sorted_known_keys[lo:hi]:
            inner.append(f"{known_rvas[krva]}+0x{krva - begin:x}")
            if len(inner) >= 2:
                break
        if inner:
            return f"{base_name} [{', '.join(inner)}]"
    return base_name


def format_guest_pdata_table(
    samples: list[tuple[int, float]],
    pdata: PdataTable | None,
    known_rvas: dict[int, str],
    total_larp_weight: float = 0.0,
    unresolved_guest_weight: float = 0.0,
    top_n: int = 25,
    weight_label: str = "Weight",
    meta_extra: list[str] | None = None,
) -> list[str]:
    """Buckets guest RVAs onto sorted `.pdata` `[Begin, End)` intervals and renders Top N."""
    lines: list[str] = [f"### Top {top_n} Guest RAGE Functions (`.pdata`)"]
    image_base = pdata.image_base if (pdata and pdata.image_base) else DEFAULT_RETAIL_BASE
    sorted_known_keys = sorted(known_rvas.keys())

    if not samples:
        if meta_extra:
            lines.append("- " + " | ".join(meta_extra))
        if pdata is not None:
            lines.append(
                f"- **`.pdata` loaded:** `{len(pdata.entries):,}` functions from `{pdata.source_path.name if pdata.source_path else 'memory'}` "
                f"(read-only `'rb'`, `ImageBase = {image_base:#x}`) | **TitleDb RVAs:** `{len(known_rvas):,}`"
            )
        if unresolved_guest_weight > 0:
            pct = f" ({100.0 * unresolved_guest_weight / total_larp_weight:.2f}% of `larp.exe`)" if total_larp_weight > 0 else ""
            lines.append(
                f"_No RVA/VA samples available to resolve `{unresolved_guest_weight:,.0f}`{pct} aggregated "
                "`larp-image-*.dll!\"Unknown\"` weight. Re-run with `--etl <trace.etl>` "
                "(fast native `ProcessTrace`) or `--guest-rva-map <path>`._\n"
            )
        else:
            lines.append("_No guest RVA/VA samples provided._\n")
        return lines

    # Key: (begin_rva, end_rva_or_None) -> weight
    func_weights: dict[tuple[int, int | None], float] = defaultdict(float)
    total_guest_rva_weight = 0.0
    in_pdata_weight = 0.0
    unbounded_weight = 0.0

    for rva, weight in samples:
        if weight <= 0:
            continue
        total_guest_rva_weight += weight
        entry = pdata.find(rva) if pdata else None
        if entry is not None:
            func_weights[entry] += weight
            in_pdata_weight += weight
        else:
            func_weights[(rva, None)] += weight
            unbounded_weight += weight

    if total_guest_rva_weight <= 0:
        lines.append("_No positive-weight guest RVA/VA samples matched._\n")
        return lines

    meta: list[str] = []
    if meta_extra:
        meta.extend(meta_extra)
    if pdata is not None:
        src_name = pdata.source_path.name if pdata.source_path else "memory"
        meta.append(
            f"**`.pdata`:** `{len(pdata.entries):,}` functions (`{src_name}`, read-only `'rb'`, `ImageBase={image_base:#x}`)"
        )
    else:
        meta.append("**`.pdata`:** not supplied (exact RVA/TitleDb grouping only)")
    meta.append(f"**TitleDb RVAs:** `{len(known_rvas):,}`")
    meta.append(
        f"**Resolved {weight_label}:** `{in_pdata_weight:,.0f}` in `.pdata` / `{unbounded_weight:,.0f}` outside `.pdata`"
    )
    lines.append("- " + " | ".join(meta) + "\n")

    has_larp_total = total_larp_weight > 0
    if has_larp_total:
        lines.append(f"| Rank | Function / Known Symbol | RVA Range (Size) | {weight_label} | Share of Guest | Share of `larp.exe` |")
        lines.append("| ---: | --- | --- | ---: | ---: | ---: |")
    else:
        lines.append(f"| Rank | Function / Known Symbol | RVA Range (Size) | {weight_label} | Share of Guest |")
        lines.append("| ---: | --- | --- | ---: | ---: |")

    ranked = sorted(func_weights.items(), key=lambda kv: (-kv[1], kv[0][0]))[:top_n]
    denom_guest = total_guest_rva_weight + unresolved_guest_weight
    for rank, ((begin, end), w) in enumerate(ranked, start=1):
        label = _annotate_guest_func(begin, end, image_base, known_rvas, sorted_known_keys)
        if end is not None:
            rva_range = f"`0x{begin:x}..0x{end:x}` (`{end - begin} B`)"
        else:
            rva_range = f"`0x{begin:x}` (`unbounded`)"
        guest_pct = 100.0 * w / denom_guest if denom_guest > 0 else 0.0
        if has_larp_total:
            larp_pct = 100.0 * w / total_larp_weight
            lines.append(f"| {rank} | `{label}` | {rva_range} | {w:,.0f} | **{guest_pct:.2f}%** | {larp_pct:.2f}% |")
        else:
            lines.append(f"| {rank} | `{label}` | {rva_range} | {w:,.0f} | **{guest_pct:.2f}%** |")
    lines.append("")
    return lines


def strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line).rstrip("\r\n")


def analyze_cardtimes_log(path: Path, min_draws: int = 500) -> list[str]:
    lines: list[str] = []
    if not path.is_file():
        return [f"## CardTimes / Diag Log\n\n_Missing file: `{path}`_\n"]

    latest_draws = 0
    gameplay_samples = 0
    fps_sum = 0.0
    frame_ms_sum = 0.0
    prep_ms_sum = 0.0
    draws_sum = 0

    gfx_ms_weighted = 0.0
    cmp_ms_weighted = 0.0
    cz_frames_total = 0
    cz_frames_excluded = 0

    # name -> [weighted_ms_sum, weighted_stretches_sum, max_longest_ms, sample_frames]
    zone_agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])

    # drawstat
    ds_count = 0
    ds_binds_ms = 0.0
    ds_lock_waits = 0.0
    ds_lock_ms = 0.0
    ds_readable_ms = 0.0

    # slow calls & pipeline stalls
    slow_calls: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # count, sum, max
    pipe_stalls: list[tuple[int, str, str]] = []
    hitch_culprits: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = strip_ansi(raw)

            m_host = HOST_LINE_RE.search(line)
            if m_host:
                fps = float(m_host.group(1))
                fms = float(m_host.group(2))
                prep = float(m_host.group(3))
                draws = int(m_host.group(4))
                latest_draws = draws
                if draws >= min_draws:
                    gameplay_samples += 1
                    fps_sum += fps
                    frame_ms_sum += fms
                    prep_ms_sum += prep
                    draws_sum += draws
                continue

            m_cz = CARDZONES_RE.search(line)
            if m_cz:
                n_frames = int(m_cz.group(1))
                gfx_ms = float(m_cz.group(2))
                cmp_ms = float(m_cz.group(4))
                items_str = m_cz.group(6)
                if latest_draws < min_draws or gfx_ms < 5.0:
                    cz_frames_excluded += n_frames
                    continue
                cz_frames_total += n_frames
                gfx_ms_weighted += gfx_ms * n_frames
                cmp_ms_weighted += cmp_ms * n_frames
                for part in items_str.split("; "):
                    mi = CARDZONE_ITEM_RE.match(part.strip())
                    if not mi:
                        continue
                    name = mi.group(1).strip()
                    ms = float(mi.group(2))
                    stretches = float(mi.group(3))
                    longest = float(mi.group(4))
                    agg = zone_agg[name]
                    agg[0] += ms * n_frames
                    agg[1] += stretches * n_frames
                    agg[2] = max(agg[2], longest)
                    agg[3] += n_frames
                continue

            m_ds = DRAWSTAT_VIEWS_RE.search(line)
            if m_ds and latest_draws >= min_draws:
                ds_count += 1
                ds_binds_ms += float(m_ds.group(2))
                ds_lock_waits += float(m_ds.group(4))
                ds_lock_ms += float(m_ds.group(5))
                ds_readable_ms += float(m_ds.group(7))
                continue

            m_sc = SLOW_CALL_RE.search(line)
            if m_sc:
                what = m_sc.group(1)
                ms = float(m_sc.group(2))
                sc = slow_calls[what]
                sc[0] += 1
                sc[1] += ms
                sc[2] = max(sc[2], ms)
                continue

            m_ps = PIPE_STALL_RE.search(line)
            if m_ps:
                pipe_stalls.append((int(m_ps.group(1)), m_ps.group(2), m_ps.group(3)))
                continue

            m_h = HITCH_RE.search(line)
            if m_h:
                dt = float(m_h.group(1))
                culp = m_h.group(2)
                hc = hitch_culprits[culp]
                hc[0] += 1
                hc[1] += dt
                hc[2] = max(hc[2], dt)

    lines.append(f"## Built-in GPU Pass & Lock Attribution (`{path.name}`)\n")
    lines.append(
        "> **Reminder:** `diag` (`--features diagnostics` + `LARP_CARD_TIMES=1`) adds ~35-45% CPU overhead "
        "and disables `opt_skip_empty_lists`. Use these numbers for **GPU pass ranking, queue split, and lock counters**, "
        "not Release CPU ceiling measurements.\n"
    )
    if gameplay_samples > 0:
        avg_fps = fps_sum / gameplay_samples
        avg_fms = frame_ms_sum / gameplay_samples
        avg_prep = prep_ms_sum / gameplay_samples
        avg_draws = draws_sum / gameplay_samples
        lines.append(
            f"- **Gameplay Windows (`draws >= {min_draws}`):** `{gameplay_samples}` samples | "
            f"Avg `{avg_fps:.1f} FPS` (`{avg_fms:.1f} ms/frame`) | Prep `{avg_prep:.2f} ms` | Avg Draws `{avg_draws:.0f}`"
        )
    if cz_frames_total > 0:
        avg_gfx = gfx_ms_weighted / cz_frames_total
        avg_cmp = cmp_ms_weighted / cz_frames_total
        excl_note = f", excluded `{cz_frames_excluded}` menu/fade frames" if cz_frames_excluded > 0 else ""
        lines.append(
            f"- **GPU Queue Timestamps (`{cz_frames_total}` gameplay frames, `gfx >= 5.0 ms`{excl_note}):** "
            f"Graphics `{avg_gfx:.2f} ms/f` | Compute `{avg_cmp:.2f} ms/f`"
        )
    if ds_count > 0:
        lines.append(
            f"- **Descriptor Bind / Lock Stats (`{ds_count}` samples):** "
            f"Binds tables `{ds_binds_ms / ds_count:.2f} ms/f` | "
            f"Readable asks `{ds_readable_ms / ds_count:.2f} ms/f` | "
            f"Heap lock waits `{ds_lock_waits / ds_count:.1f}/f` (`{ds_lock_ms / ds_count:.2f} ms/f`)"
        )
    lines.append("")

    if cz_frames_total > 0 and zone_agg:
        ranked = sorted(
            ((name, agg[0] / cz_frames_total, agg[1] / cz_frames_total, agg[2]) for name, agg in zone_agg.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        # Split idle/overhead ("between lists") vs actual GPU work
        idle_rows = [r for r in ranked if r[0].startswith("between lists")]
        work_rows = [r for r in ranked if not r[0].startswith("between lists")]

        if idle_rows:
            lines.append("### GPU Idle / Submission Gap Breakdown (`between lists`)")
            lines.append("| Category | Avg ms/frame | Stretches/f | Longest (ms) |")
            lines.append("| --- | ---: | ---: | ---: |")
            for name, ms, st, lng in idle_rows[:10]:
                lines.append(f"| `{name}` | **{ms:.3f}** | {st:.1f} | {lng:.3f} |")
            lines.append("")

        if work_rows:
            lines.append("### Top 20 Heaviest GPU Work Passes / Shaders")
            lines.append("| Pass / Shader | Avg ms/frame | Stretches/f | Longest (ms) |")
            lines.append("| --- | ---: | ---: | ---: |")
            for name, ms, st, lng in work_rows[:20]:
                lines.append(f"| `{name}` | **{ms:.3f}** | {st:.1f} | {lng:.3f} |")
            lines.append("")

    if slow_calls:
        lines.append("### Slow Calls (`>= 20 ms`, All Threads)")
        lines.append("| Operation | Count | Total ms | Max ms |")
        lines.append("| --- | ---: | ---: | ---: |")
        for what, (cnt, tot, mx) in sorted(slow_calls.items(), key=lambda kv: kv[1][1], reverse=True):
            lines.append(f"| `{what}` | {int(cnt)} | {tot:.1f} | {mx:.1f} |")
        lines.append("")

    if pipe_stalls:
        lines.append(f"### Pipeline Draw/Dispatch Stalls (`{len(pipe_stalls)}` total)")
        for ms, kind, made_here in sorted(pipe_stalls, reverse=True)[:10]:
            lines.append(f"- `{ms} ms` kind=`{kind}` made_here=`{made_here}`")
        lines.append("")

    if hitch_culprits:
        lines.append("### Hitch Culprits")
        lines.append("| Culprit | Count | Total ms | Worst ms |")
        lines.append("| --- | ---: | ---: | ---: |")
        for c, (cnt, tot, mx) in sorted(hitch_culprits.items(), key=lambda kv: kv[1][1], reverse=True):
            lines.append(f"| `{c}` | {int(cnt)} | {tot:.1f} | {mx:.1f} |")
        lines.append("")

    return lines


def analyze_nsys_sqlite(path: Path) -> list[str]:
    lines: list[str] = [f"## NVIDIA Nsight Systems SQLite Profile (`{path.name}`)\n"]
    if not path.is_file() or path.stat().st_size == 0:
        lines.append(f"_Missing or empty SQLite file: `{path}`_\n")
        return lines

    conn = sqlite3.connect(str(path))
    cur = conn.cursor()
    tables = {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not tables:
        conn.close()
        lines.append(f"_SQLite export contains no tables (`{path}`)._\n")
        return lines
    lines.append(f"- **Tables present:** `{len(tables)}` ({', '.join(sorted(t for t in tables if any(k in t.upper() for k in ('DX12', 'WDDM', 'SAMPL', 'OSRT', 'SCHED', 'GPU', 'PIX', 'NVTX')))) or 'basic'})\n")

    def table_cols(name: str) -> set[str]:
        if name not in tables:
            return set()
        return {row[1] for row in cur.execute(f'PRAGMA table_info("{name}")')}

    # Try to discover larp.exe PID(s) so CPU sampling excludes unrelated OS processes.
    larp_pids: set[int] = set()
    for ptable in ("PROCESS_STREAMS", "TARGET_INFO_PROCS", "PROCS", "ThreadNames"):
        if ptable not in tables:
            continue
        pcols = table_cols(ptable)
        try:
            if {"pid", "name"}.issubset(pcols):
                for pid, name in cur.execute(f'SELECT pid, name FROM "{ptable}"'):
                    if name and "larp.exe" in str(name).lower():
                        larp_pids.add(int(pid))
            elif {"globalTid", "nameId"}.issubset(pcols) and "StringIds" in tables:
                for gtid, name in cur.execute(
                    f'SELECT t.globalTid, s.value FROM "{ptable}" t JOIN StringIds s ON t.nameId = s.id'
                ):
                    if name and ("larp" in str(name).lower() or "title-main" in str(name).lower()):
                        larp_pids.add((int(gtid) >> 24) & 0xFFFFFF)
        except sqlite3.Error:
            pass

    # 1. Hardware GPU Metrics (present when nsys ran with --gpu-metrics-devices=all)
    if {"GPU_METRICS", "TARGET_INFO_GPU_METRICS"}.issubset(tables):
        try:
            gm_rows = cur.execute(
                """
                SELECT m.metricName, AVG(g.value) AS avg_v, MAX(g.value) AS max_v, COUNT(*) AS cnt
                FROM GPU_METRICS g
                JOIN TARGET_INFO_GPU_METRICS m ON g.metricId = m.metricId
                GROUP BY g.metricId
                ORDER BY m.metricId
                """
            ).fetchall()
            if gm_rows:
                lines.append("### Hardware GPU Metrics (`--gpu-metrics-devices=all`)")
                lines.append("| Metric | Avg | Max | Samples |")
                lines.append("| --- | ---: | ---: | ---: |")
                for name, avg_v, max_v, cnt in gm_rows:
                    if "[Avg]" in name or "Cycles Active" in name or "Avg Warps" in name or "Requests" in name:
                        continue
                    if "Clock Frequency [MHz]" in name and avg_v > 1e5:
                        avg_v /= 1e6
                        max_v /= 1e6
                    lines.append(f"| `{name}` | **{avg_v:.2f}** | {max_v:.2f} | {cnt} |")
                lines.append("")
        except sqlite3.Error as e:
            lines.append(f"_Note: GPU metrics query skipped ({e})_\n")

    # 2. CPU sampling hotspots (Running threads only, filtered to larp.exe PID when known)
    if {"COMPOSITE_EVENTS", "SAMPLING_CALLCHAINS", "StringIds"}.issubset(tables):
        cc_cols = table_cols("SAMPLING_CALLCHAINS")
        comp_cols = table_cols("COMPOSITE_EVENTS")
        if "unresolved" in cc_cols:
            try:
                tot_u, unres_u = cur.execute(
                    "SELECT COUNT(*), SUM(CASE WHEN unresolved != 0 THEN 1 ELSE 0 END) FROM SAMPLING_CALLCHAINS"
                ).fetchone()
                unres_u = unres_u or 0
                if tot_u and (unres_u * 100.0 / tot_u) >= 90.0:
                    lines.append(
                        f"> **Warning:** `{unres_u:,} / {tot_u:,}` (`{100.0 * unres_u / tot_u:.1f}%`) "
                        "CPU sampling frames are **unresolved** hex addresses. Re-capture with "
                        "`--resolve-symbols=true` (now default in `buttercream-profile.ps1`) and local PDBs in `_NT_SYMBOL_PATH`.\n"
                    )
            except sqlite3.Error:
                pass
        if "symbol" in cc_cols and "stackDepth" in cc_cols:
            has_mod = "module" in cc_cols
            has_km = "kernelMode" in cc_cols
            has_state = "threadState" in comp_cols and "id" in comp_cols and "id" in cc_cols
            pid_clause = ""
            pid_note = "all processes"
            if larp_pids and "globalTid" in comp_cols:
                pid_list = ",".join(str(p) for p in sorted(larp_pids))
                pid_clause = f" AND ((e.globalTid >> 24) & 16777215) IN ({pid_list})"
                pid_note = f"larp.exe PID(s) {pid_list}"
            try:
                if has_mod and has_km and has_state:
                    # 2a. Active CPU breakdown by module (Running user-mode threads)
                    mod_rows = cur.execute(
                        f"""
                        SELECT COALESCE(m.value, '[Unknown]') AS mod, COUNT(*) AS hits
                        FROM SAMPLING_CALLCHAINS c
                        JOIN COMPOSITE_EVENTS e ON c.id = e.id
                        LEFT JOIN StringIds m ON c.module = m.id
                        WHERE c.stackDepth = 0 AND c.kernelMode = 0 AND e.threadState = 1{pid_clause}
                        GROUP BY c.module
                        ORDER BY hits DESC
                        LIMIT 15
                        """
                    ).fetchall()
                    total_mod = sum(r[1] for r in mod_rows)
                    if mod_rows:
                        lines.append(f"### Running User-Mode CPU Share by Module (`threadState = Running`, {pid_note})")
                        lines.append("| Module | Samples | Share (top 15) |")
                        lines.append("| --- | ---: | ---: |")
                        for mod, hits in mod_rows:
                            pct = (100.0 * hits / total_mod) if total_mod else 0.0
                            lines.append(f"| `{os.path.basename(mod) if mod else '[Unknown]'}` | {hits} | **{pct:.1f}%** |")
                        lines.append("")

                    # 2b. Top 25 leaf hotspots in larp.exe + larp-image + D3D12 + GPU drivers
                    rows = cur.execute(
                        f"""
                        SELECT s.value AS sym, COALESCE(m.value, '?') AS mod, COUNT(*) AS hits
                        FROM SAMPLING_CALLCHAINS c
                        JOIN COMPOSITE_EVENTS e ON c.id = e.id
                        JOIN StringIds s ON c.symbol = s.id
                        LEFT JOIN StringIds m ON c.module = m.id
                        WHERE c.stackDepth = 0 AND c.kernelMode = 0 AND e.threadState = 1{pid_clause}
                          AND (LOWER(m.value) LIKE '%larp.exe'
                               OR LOWER(m.value) LIKE '%larp-image%'
                               OR LOWER(m.value) LIKE '%d3d12%'
                               OR LOWER(m.value) LIKE '%nvwgf%'
                               OR LOWER(m.value) LIKE '%amdxc%'
                               OR LOWER(m.value) LIKE '%dxgi%')
                        GROUP BY c.symbol, c.module
                        ORDER BY hits DESC
                        LIMIT 25
                        """
                    ).fetchall()
                    total_hits = sum(r[2] for r in rows)
                    if rows:
                        lines.append(f"### Top 25 Running CPU Hotspots (`larp.exe` + Guest `larp-image` + D3D12 + GPU Driver, {pid_note})")
                        lines.append("| Symbol | Module | Samples | Share (top 25) |")
                        lines.append("| --- | --- | ---: | ---: |")
                        for sym, mod, hits in rows:
                            pct = (100.0 * hits / total_hits) if total_hits else 0.0
                            mod_short = os.path.basename(mod) if mod else "?"
                            lines.append(f"| `{sym}` | `{mod_short}` | {hits} | {pct:.1f}% |")
                        lines.append("")
                else:
                    rows = cur.execute(
                        """
                        SELECT s.value AS sym, COUNT(*) AS hits
                        FROM SAMPLING_CALLCHAINS c
                        JOIN StringIds s ON c.symbol = s.id
                        WHERE c.stackDepth = 0
                        GROUP BY c.symbol
                        ORDER BY hits DESC
                        LIMIT 25
                        """
                    ).fetchall()
                    total_hits = sum(r[1] for r in rows)
                    if rows:
                        lines.append("### Top 25 Self-Time CPU Sampling Hotspots (Leaf Symbols)")
                        lines.append("| Symbol | Samples | Share (of top 25) |")
                        lines.append("| --- | ---: | ---: |")
                        for sym, hits in rows:
                            pct = (100.0 * hits / total_hits) if total_hits else 0.0
                            lines.append(f"| `{sym}` | {hits} | {pct:.1f}% |")
                        lines.append("")
            except sqlite3.Error as e:
                lines.append(f"_Note: CPU sampling query skipped ({e})_\n")

    # 2. DX12 API summary
    for tbl in ("DX12_API", "CUPTI_ACTIVITY_KIND_RUNTIME"):
        if tbl in tables and "StringIds" in tables:
            cols = table_cols(tbl)
            if {"nameId", "start", "end"}.issubset(cols):
                try:
                    rows = cur.execute(
                        f"""
                        SELECT s.value, COUNT(*) AS cnt,
                               SUM(end - start) / 1e6 AS total_ms,
                               AVG(end - start) / 1e3 AS avg_us,
                               MAX(end - start) / 1e6 AS max_ms
                        FROM "{tbl}" t
                        JOIN StringIds s ON t.nameId = s.id
                        GROUP BY t.nameId
                        ORDER BY total_ms DESC
                        LIMIT 20
                        """
                    ).fetchall()
                    if rows:
                        lines.append(f"### Top 20 `{tbl}` Calls by Total CPU Time")
                        lines.append("| API Call | Calls | Total ms | Avg us | Max ms |")
                        lines.append("| --- | ---: | ---: | ---: | ---: |")
                        for name, cnt, tot, avg, mx in rows:
                            lines.append(f"| `{name}` | {cnt} | **{tot:.1f}** | {avg:.1f} | {mx:.2f} |")
                        lines.append("")
                except sqlite3.Error:
                    pass

    # 3. DX12 GPU workloads / PIX markers
    for tbl in ("DX12_GPU_WORKLOAD", "DX12_WORKLOAD", "PIX_EVENTS"):
        if tbl in tables and "StringIds" in tables:
            cols = table_cols(tbl)
            name_col = next((c for c in ("textId", "nameId", "labelId") if c in cols), None)
            if name_col and {"start", "end"}.issubset(cols):
                try:
                    rows = cur.execute(
                        f"""
                        SELECT s.value, COUNT(*) AS cnt,
                               SUM(end - start) / 1e6 AS total_ms,
                               MAX(end - start) / 1e6 AS max_ms
                        FROM "{tbl}" t
                        JOIN StringIds s ON t.{name_col} = s.id
                        GROUP BY t.{name_col}
                        ORDER BY total_ms DESC
                        LIMIT 20
                        """
                    ).fetchall()
                    if rows:
                        lines.append(f"### Top 20 `{tbl}` Entries")
                        lines.append("| Range / Workload | Count | Total ms | Max ms |")
                        lines.append("| --- | ---: | ---: | ---: |")
                        for name, cnt, tot, mx in rows:
                            lines.append(f"| `{name}` | {cnt} | **{tot:.1f}** | {mx:.2f} |")
                        lines.append("")
                except sqlite3.Error:
                    pass

    # 4. WDDM queue / context / VRAM paging events (when elevated with --trace=wddm)
    wddm_tables = sorted(
        t for t in tables
        if ("WDDM" in t.upper()) or t in ("ETW_EVENTS", "MEMORY_TRANSFER_EVENTS")
    )
    if wddm_tables:
        lines.append("### WDDM / ETW / Memory Transfer Tables")
        for t in wddm_tables:
            try:
                cnt = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                lines.append(f"- `{t}`: `{cnt:,}` events")
            except sqlite3.Error:
                pass
        if "TARGET_INFO_WDDM_CONTEXTS" not in tables:
            lines.append(
                "- _Note: `TARGET_INFO_WDDM_CONTEXTS` is absent (older trace captured without "
                "`--wddm-additional-events=true`), so `nsys stats wddm_queue_sum` skips queue utilization._"
            )
        if {"WDDM_QUEUE_PACKET_START_EVENTS", "WDDM_QUEUE_PACKET_STOP_EVENTS"}.issubset(tables):
            try:
                q_rows = cur.execute(
                    """
                    SELECT s.engineType, COUNT(*) AS cnt,
                           AVG(e.start - s.start) / 1e3 AS avg_us,
                           MAX(e.start - s.start) / 1e6 AS max_ms
                    FROM WDDM_QUEUE_PACKET_START_EVENTS s
                    JOIN WDDM_QUEUE_PACKET_STOP_EVENTS e
                      ON s.context = e.context AND s.submitSequence = e.submitSequence AND s.start <= e.start
                    GROUP BY s.engineType
                    ORDER BY cnt DESC
                    LIMIT 12
                    """
                ).fetchall()
                if q_rows:
                    engine_names = {
                        0: "Other", 1: "3D", 2: "Video Decode", 3: "Video Encode",
                        4: "Video Processing", 5: "Scene Assembly", 6: "Copy", 7: "Overlay", 8: "Crypto",
                    }
                    lines.append("")
                    lines.append("| WDDM Engine | Packets | Avg us | Max ms |")
                    lines.append("| --- | ---: | ---: | ---: |")
                    for eng, cnt, avg_us, max_ms in q_rows:
                        lines.append(f"| `{engine_names.get(eng, str(eng))}` | {cnt:,} | {avg_us:.1f} | {max_ms:.2f} |")
            except sqlite3.Error:
                pass
        if "MEMORY_TRANSFER_EVENTS" in tables:
            try:
                mt_cols = table_cols("MEMORY_TRANSFER_EVENTS")
                if {"memoryTransferType", "size"}.issubset(mt_cols):
                    if "ENUM_ETW_MEMORY_TRANSFER_TYPE" in tables:
                        mt_rows = cur.execute(
                            """
                            SELECT COALESCE(e.label, CAST(m.memoryTransferType AS TEXT)), COUNT(*), COALESCE(SUM(m.size), 0)
                            FROM MEMORY_TRANSFER_EVENTS m
                            LEFT JOIN ENUM_ETW_MEMORY_TRANSFER_TYPE e ON m.memoryTransferType = e.id
                            GROUP BY m.memoryTransferType
                            ORDER BY SUM(m.size) DESC
                            """
                        ).fetchall()
                    else:
                        mt_rows = cur.execute(
                            """
                            SELECT CAST(memoryTransferType AS TEXT), COUNT(*), COALESCE(SUM(size), 0)
                            FROM MEMORY_TRANSFER_EVENTS
                            GROUP BY memoryTransferType
                            ORDER BY SUM(size) DESC
                            """
                        ).fetchall()
                    if mt_rows:
                        lines.append("")
                        lines.append("| Memory Transfer Type | Events | Total MB |")
                        lines.append("| --- | ---: | ---: |")
                        for label, cnt, nbytes in mt_rows:
                            lines.append(f"| `{label}` | {cnt:,} | {nbytes / (1024.0 * 1024.0):.1f} |")
            except sqlite3.Error:
                pass
        lines.append("")

    conn.close()
    return lines


def analyze_xperf_txt(
    path: Path,
    pdata: PdataTable | None = None,
    known_rvas: dict[int, str] | None = None,
    guest_rva_samples: list[tuple[int, float]] | None = None,
    guest_base: int | None = None,
    guest_larp_total_override: float | None = None,
    guest_weight_label: str = "Weight",
    guest_meta_extra: list[str] | None = None,
    top_n: int = 25,
) -> list[str]:
    lines: list[str] = [f"## Windows ETW (`xperf`) CPU Sampling Summary (`{path.name}`)\n"]
    if not path.is_file() or path.stat().st_size == 0:
        lines.append(f"_Missing or empty file: `{path}`_\n")
        return lines

    # `xperf -a profile -detail` emits CSV rows:
    #   Process Name ( PID), Weight, Usage %, Module Name!Function Name
    # Filter strictly to `larp.exe` so `Idle (0)` never pollutes the summary.
    etw_unwind_syms = (
        "RtlpUnwindPrologue",
        "RtlpLookupFunctionEntryForStackWalks",
        "RtlpxVirtualUnwind",
        "RtlpWalkFrameChain",
        "EtwpTraceStackWalk",
    )
    bucket_weights: dict[str, float] = defaultdict(float)
    mod_weights: dict[str, float] = defaultdict(float)
    host_funcs: list[tuple[float, str, str]] = []
    guest_funcs: list[tuple[float, str, str]] = []
    inline_guest_samples: list[tuple[int, float]] = []
    unresolved_guest_weight = 0.0
    total_larp_weight = 0.0
    etw_overhead_weight = 0.0
    parsed_rows = 0

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.lower().startswith("process name"):
                continue
            parts = [p.strip() for p in s.split(",", 3)]
            if len(parts) < 4:
                continue
            proc, weight_s, _pct_s, sym_full = parts
            if not proc.lower().startswith("larp.exe"):
                continue
            try:
                weight = float(weight_s)
            except ValueError:
                continue
            if weight <= 0:
                continue
            parsed_rows += 1
            total_larp_weight += weight
            if "!" in sym_full:
                mod, fn = sym_full.split("!", 1)
            else:
                mod, fn = sym_full, "?"
            mod_clean = mod.strip().strip('"')
            fn_clean = fn.strip().strip('"')
            ml = mod_clean.lower()

            mod_weights[mod_clean] += weight
            if any(u in fn_clean for u in etw_unwind_syms):
                etw_overhead_weight += weight

            if GUEST_MOD_RE.match(ml) or ml in ("unknown", ""):
                bucket_weights["Guest RAGE (`larp-image-*.dll` / Unknown)"] += weight
                guest_funcs.append((weight, mod_clean, fn_clean))
                rva = _extract_guest_rva_from_fn(fn_clean, pdata, guest_base)
                if rva is not None:
                    inline_guest_samples.append((rva, weight))
                else:
                    unresolved_guest_weight += weight
            elif ml == "larp.exe":
                bucket_weights["Host Layer (`larp.exe`)"] += weight
                host_funcs.append((weight, mod_clean, fn_clean))
            elif any(k in ml for k in ("nvwgf", "nvlddmkm", "nvrtum", "nvgpucomp", "amdxc", "amdxx", "atidxx", "igd12")):
                bucket_weights["GPU Driver (`nvwgf2umx`/`amdxc64`/KMD)"] += weight
                host_funcs.append((weight, mod_clean, fn_clean))
            elif any(k in ml for k in ("d3d12", "dxgi")):
                bucket_weights["D3D12 / DXGI Runtime"] += weight
                host_funcs.append((weight, mod_clean, fn_clean))
            elif "vcruntime" in ml:
                bucket_weights["CRT (`vcruntime140.dll` memcpy/memset)"] += weight
                host_funcs.append((weight, mod_clean, fn_clean))
            elif any(k in ml for k in ("ntoskrnl", "ntdll", "dxgkrnl", "dxgmms", "win32k", "hal.dll", "kernelbase", "kernel32", "ucrtbase")):
                bucket_weights["Windows Kernel / OS / WDDM"] += weight
                if not any(u in fn_clean for u in etw_unwind_syms):
                    host_funcs.append((weight, mod_clean, fn_clean))
            else:
                bucket_weights["Other Modules"] += weight
                host_funcs.append((weight, mod_clean, fn_clean))

    if parsed_rows == 0 or total_larp_weight <= 0:
        lines.append("_No `larp.exe` profile rows found in xperf text dump._\n")
        return lines

    etw_pct = 100.0 * etw_overhead_weight / total_larp_weight
    lines.append(
        f"- **Matched `larp.exe` rows:** `{parsed_rows}` | **Total Weight:** `{total_larp_weight:,.0f}` | "
        f"**ETW stackwalk observer overhead:** `{etw_pct:.1f}%` (included in Windows Kernel bucket)\n"
    )
    lines.append("### Whole-Process CPU Share (`larp.exe` PID Only)")
    lines.append("| Subsystem Bucket | Weight | Share |")
    lines.append("| --- | ---: | ---: |")
    for bucket, w in sorted(bucket_weights.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"| {bucket} | {w:,.0f} | **{100.0 * w / total_larp_weight:.2f}%** |")
    lines.append("")

    lines.append("### Top 12 Modules (`larp.exe` PID)")
    lines.append("| Module | Weight | Share |")
    lines.append("| --- | ---: | ---: |")
    for mod, w in sorted(mod_weights.items(), key=lambda kv: kv[1], reverse=True)[:12]:
        lines.append(f"| `{mod}` | {w:,.0f} | **{100.0 * w / total_larp_weight:.2f}%** |")
    lines.append("")

    merged_samples = guest_rva_samples if guest_rva_samples is not None else inline_guest_samples
    if merged_samples or pdata is not None or unresolved_guest_weight > 0:
        larp_denom = (
            guest_larp_total_override
            if guest_larp_total_override is not None
            else total_larp_weight
        )
        lines.extend(
            format_guest_pdata_table(
                merged_samples,
                pdata,
                known_rvas or {},
                total_larp_weight=larp_denom,
                unresolved_guest_weight=(0.0 if guest_rva_samples is not None else unresolved_guest_weight),
                top_n=top_n,
                weight_label=guest_weight_label,
                meta_extra=guest_meta_extra,
            )
        )

    host_funcs.sort(key=lambda x: x[0], reverse=True)
    if host_funcs:
        lines.append("### Top 25 Host / Driver / D3D12 / Kernel Functions (`larp.exe` PID, excl. ETW unwind)")
        lines.append("| Function | Module | Weight | Share of `larp.exe` |")
        lines.append("| --- | --- | ---: | ---: |")
        for w, mod, fn in host_funcs[:25]:
            fn_short = (fn[:95] + "...") if len(fn) > 98 else fn
            lines.append(f"| `{fn_short}` | `{mod}` | {w:,.0f} | **{100.0 * w / total_larp_weight:.2f}%** |")
        lines.append("")

    return lines


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((len(sorted_vals) - 1) * p))
    return sorted_vals[max(0, min(idx, len(sorted_vals) - 1))]


def _low_fps(sorted_vals: list[float], tail_frac: float) -> float:
    if not sorted_vals:
        return 0.0
    n_tail = max(1, int(len(sorted_vals) * tail_frac))
    mean_tail = sum(sorted_vals[-n_tail:]) / n_tail
    return (1000.0 / mean_tail) if mean_tail > 1e-6 else 0.0


def analyze_presentmon_csv(path: Path, min_gpu_busy: float = 5.0) -> list[str]:
    lines: list[str] = [f"## Intel PresentMon WDDM / Display-Pacing Profile (`{path.name}`)\n"]
    if not path.is_file() or path.stat().st_size == 0:
        lines.append(f"_Missing or empty PresentMon CSV: `{path}`_\n")
        return lines

    def _new_bucket() -> dict:
        return {
            "frame_times": [],
            "display_times": [],
            "cpu_busy": [],
            "cpu_wait": [],
            "gpu_busy": [],
            "gpu_wait": [],
            "disp_latency": [],
            "render_complete": [],
            "present_modes": defaultdict(int),
            "allows_tearing_yes": 0,
            "allows_tearing_no": 0,
            "dropped": 0,
            "rows": 0,
        }

    raw_b = _new_bucket()
    gp_b = _new_bucket()
    excluded_non_gameplay = 0
    saw_gpu_busy_col = False

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            lines.append("_Empty PresentMon CSV._\n")
            return lines
        cols = {c.strip(): c for c in reader.fieldnames if c}
        has_dropped_col = "Dropped" in cols
        has_displayed_col = any(c in cols for c in ("DisplayedTime", "MsBetweenDisplayChange", "msBetweenDisplayChange"))
        saw_gpu_busy_col = any(c in cols for c in ("GPUBusy", "GPUTime", "MsGPUActive", "msGPUActive"))

        def pick(row: dict[str, str], *names: str) -> str | None:
            for nm in names:
                key = cols.get(nm)
                if key is not None:
                    v = row.get(key)
                    if v is not None and v.strip() != "" and v.strip().upper() != "NA":
                        return v.strip()
            return None

        def pick_f(row: dict[str, str], *names: str) -> float | None:
            v = pick(row, *names)
            if v is None:
                return None
            try:
                x = float(v)
                return x if x >= 0.0 else None
            except ValueError:
                return None

        def add_row(b: dict, pm: str, at: str | None, ft: float | None, dt: float | None,
                    cb: float | None, cw: float | None, gb: float | None, gw: float | None,
                    dl: float | None, rc: float | None) -> None:
            b["rows"] += 1
            b["present_modes"][pm] += 1
            if at is not None:
                if at in ("1", "true", "True"):
                    b["allows_tearing_yes"] += 1
                else:
                    b["allows_tearing_no"] += 1
            if ft is not None and ft > 0.0:
                b["frame_times"].append(ft)
            if dt is not None and dt > 0.0:
                b["display_times"].append(dt)
            if has_dropped_col:
                if (pick(row, "Dropped") or "0") in ("1", "true", "True"):
                    b["dropped"] += 1
            elif has_displayed_col and dt is None:
                # PresentMon v2.6 omits `Dropped` and encodes DWM-dropped/coalesced
                # presents as `DisplayedTime == "NA"` (or empty).
                b["dropped"] += 1
            if cb is not None:
                b["cpu_busy"].append(cb)
            if cw is not None:
                b["cpu_wait"].append(cw)
            if gb is not None:
                b["gpu_busy"].append(gb)
            if gw is not None:
                b["gpu_wait"].append(gw)
            if dl is not None:
                b["disp_latency"].append(dl)
            if rc is not None:
                b["render_complete"].append(rc)

        for row in reader:
            app = pick(row, "Application")
            if app and "larp" not in app.lower():
                continue
            pm = pick(row, "PresentMode") or "Unknown"
            at = pick(row, "AllowsTearing")
            ft = pick_f(row, "FrameTime", "MsBetweenPresents", "msBetweenPresents")
            dt = pick_f(row, "DisplayedTime", "MsBetweenDisplayChange", "msBetweenDisplayChange")
            cb = pick_f(row, "CPUBusy", "MsCPUBusy")
            cw = pick_f(row, "CPUWait", "MsCPUWait")
            gb = pick_f(row, "GPUBusy", "GPUTime", "MsGPUActive", "msGPUActive")
            gw = pick_f(row, "GPUWait", "MsGPUWait")
            dl = pick_f(row, "DisplayLatency", "MsUntilDisplayed", "msUntilDisplayed")
            rc = pick_f(row, "MsUntilRenderComplete", "msUntilRenderComplete")
            add_row(raw_b, pm, at, ft, dt, cb, cw, gb, gw, dl, rc)
            if min_gpu_busy > 0.0 and saw_gpu_busy_col and gb is not None and gb >= min_gpu_busy:
                add_row(gp_b, pm, at, ft, dt, cb, cw, gb, gw, dl, rc)
            elif min_gpu_busy > 0.0 and saw_gpu_busy_col:
                excluded_non_gameplay += 1

    if not raw_b["frame_times"]:
        lines.append(f"_No `larp.exe` present frames found in `{path.name}` ({raw_b['rows']} rows scanned)._\n")
        return lines

    use_filtered = min_gpu_busy > 0.0 and bool(gp_b["frame_times"])
    sel = gp_b if use_filtered else raw_b
    frame_times = sel["frame_times"]
    display_times = sel["display_times"]
    dropped = sel["dropped"]
    total_rows = sel["rows"]
    allows_tearing_yes = sel["allows_tearing_yes"]
    allows_tearing_no = sel["allows_tearing_no"]
    present_modes = sel["present_modes"]

    if use_filtered:
        raw_ft_s = sorted(raw_b["frame_times"])
        raw_mean = sum(raw_ft_s) / len(raw_ft_s)
        lines.append(
            f"- **Gameplay Filter (`GPUBusy >= {min_gpu_busy:.1f} ms`):** kept **`{len(frame_times)}`** / `{raw_b['rows']}` presents "
            f"(excluded **`{excluded_non_gameplay}`** blank/fade/menu frames; unfiltered raw avg: `{1000.0 / raw_mean:.1f} FPS`, med `{_percentile(raw_ft_s, 0.50):.2f} ms`)"
        )
    elif min_gpu_busy > 0.0 and saw_gpu_busy_col:
        lines.append(
            f"- **Gameplay Filter (`GPUBusy >= {min_gpu_busy:.1f} ms`):** `0` frames met threshold (e.g. `infgpu` / CPU-only trace); showing all `{len(frame_times)}` presents."
        )

    ft_s = sorted(frame_times)
    mean_ft = sum(ft_s) / len(ft_s)
    drop_pct = (100.0 * dropped / total_rows) if total_rows > 0 else 0.0
    tearing_note = (
        f" | **AllowsTearing:** `yes={allows_tearing_yes}` `no={allows_tearing_no}`"
        if (allows_tearing_yes + allows_tearing_no) > 0
        else ""
    )
    lines.append(
        f"- **Captured Presents:** `{len(frame_times)}` (Dropped/Coalesced: **`{dropped}` / `{drop_pct:.1f}%`**){tearing_note} | "
        f"**PresentMode:** {', '.join(f'`{k}` ({v})' for k, v in sorted(present_modes.items(), key=lambda kv: kv[1], reverse=True))}\n"
    )
    lines.append("| Metric | Avg FPS | Avg ms | Med ms | 1% Low FPS | 0.1% Low FPS | p99 ms | Worst ms |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| `FrameTime` (Present-to-Present) | **{1000.0 / mean_ft:.1f}** | {mean_ft:.2f} | "
        f"{_percentile(ft_s, 0.50):.2f} | **{_low_fps(ft_s, 0.01):.1f}** | {_low_fps(ft_s, 0.001):.1f} | "
        f"{_percentile(ft_s, 0.99):.2f} | {ft_s[-1]:.2f} |"
    )
    if display_times:
        dt_s = sorted(display_times)
        mean_dt = sum(dt_s) / len(dt_s)
        lines.append(
            f"| `DisplayedTime` (Actual Display Flip) | **{1000.0 / mean_dt:.1f}** | {mean_dt:.2f} | "
            f"{_percentile(dt_s, 0.50):.2f} | **{_low_fps(dt_s, 0.01):.1f}** | {_low_fps(dt_s, 0.001):.1f} | "
            f"{_percentile(dt_s, 0.99):.2f} | {dt_s[-1]:.2f} |"
        )
    lines.append("")

    sub_rows: list[tuple[str, list[float]]] = [
        ("`CPUBusy` (ms)", sel["cpu_busy"]),
        ("`CPUWait` (ms)", sel["cpu_wait"]),
        ("`GPUBusy` / `GPUActive` (ms)", sel["gpu_busy"]),
        ("`GPUWait` (ms)", sel["gpu_wait"]),
        ("`DisplayLatency` / `UntilDisplayed` (ms)", sel["disp_latency"]),
        ("`UntilRenderComplete` (ms)", sel["render_complete"]),
    ]
    present_subs = [(lbl, vals) for lbl, vals in sub_rows if vals]
    if present_subs:
        lines.append("### PresentMon CPU / GPU / Display Latency Split")
        lines.append("| Stage | Mean ms | Med ms | p99 ms | Max ms |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for lbl, vals in present_subs:
            vs = sorted(vals)
            lines.append(
                f"| {lbl} | **{sum(vs) / len(vs):.2f}** | {_percentile(vs, 0.50):.2f} | "
                f"{_percentile(vs, 0.99):.2f} | {vs[-1]:.2f} |"
            )
        lines.append("")
    return lines


def analyze_frame_times_csv(path: Path, min_draws: int = 500) -> list[str]:
    lines: list[str] = [f"## `larp.exe` Frame Intervals (`{path.name}`)\n"]
    if not path.is_file() or path.stat().st_size == 0:
        lines.append(f"_Missing or empty frame-times CSV: `{path}`_\n")
        return lines

    dts: list[float] = []
    excluded = 0
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                dt_us = float(row.get("dt_us") or 0)
                draws = int(row.get("draws") or 0)
            except ValueError:
                continue
            if dt_us <= 0:
                continue
            if draws >= min_draws:
                dts.append(dt_us / 1000.0)
            else:
                excluded += 1

    if not dts:
        lines.append(f"_No gameplay frames (`draws >= {min_draws}`) found in `{path.name}` (excluded {excluded})._\n")
        return lines

    dts_s = sorted(dts)
    mean_ms = sum(dts_s) / len(dts_s)
    lines.append(f"- **Gameplay Frames (`draws >= {min_draws}`):** `{len(dts)}` (excluded `{excluded}` menu/loading frames)\n")
    lines.append("| Metric | Avg FPS | Avg ms | Med ms | 1% Low FPS | 0.1% Low FPS | p99 ms | Worst ms |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| `dt_us` (Present-to-Present) | **{1000.0 / mean_ms:.1f}** | {mean_ms:.2f} | "
        f"{_percentile(dts_s, 0.50):.2f} | **{_low_fps(dts_s, 0.01):.1f}** | {_low_fps(dts_s, 0.001):.1f} | "
        f"{_percentile(dts_s, 0.99):.2f} | {dts_s[-1]:.2f} |"
    )
    lines.append("")
    return lines


def analyze_uprof_csv(path: Path) -> list[str]:
    lines: list[str] = [f"## AMD uProf Hardware PMC Profile (`{path.name}`)\n"]
    if not path.is_file() or path.stat().st_size == 0:
        lines.append(f"_Missing or empty AMD uProf CSV: `{path}`_\n")
        return lines

    kept: list[str] = []
    section = ""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            upper = s.upper()
            if any(h in upper for h in ("PROFILE SUMMARY", "HOTTEST FUNCTIONS", "HOTTEST MODULES", "FUNCTION,", "MODULE,", "IPC", "CPI", "L1", "L2", "L3", "BRANCH")):
                if any(sh in upper for sh in ("HOTTEST FUNCTIONS", "HOTTEST MODULES", "PROFILE SUMMARY", "FUNCTION,", "MODULE,")):
                    section = s
                kept.append(s)
            elif section and len(kept) < 60:
                kept.append(s)
            if len(kept) >= 60:
                break

    if kept:
        lines.append("```text")
        lines.extend(kept)
        lines.append("```\n")
    else:
        lines.append("_No PMC summary rows parsed from AMD uProf report._\n")
    return lines


def analyze_tracy_csv(path: Path) -> list[str]:
    lines: list[str] = [f"## Tracy Zone Summary (`{path.name}`)\n"]
    if not path.is_file():
        lines.append(f"_Missing file: `{path}`_\n")
        return lines

    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        header_line = f.readline().strip()
        if not header_line:
            lines.append("_Empty Tracy CSV._\n")
            return lines
        headers = [h.strip() for h in header_line.split(",")]
        n_cols = len(headers)
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            parts = raw.split(",")
            if len(parts) < n_cols:
                continue
            # Zone names in Tracy CSV can contain unquoted commas; numeric tail
            # columns (src_file, src_line, total_ns, ...) are always at the end.
            if len(parts) > n_cols:
                extra = len(parts) - n_cols
                parts = [",".join(parts[: extra + 1])] + parts[extra + 1 :]
            rows.append(dict(zip(headers, parts)))

    if not rows:
        lines.append("_Empty Tracy CSV._\n")
        return lines

    # tracy-csvexport columns vary slightly by version; handle common names
    total_col = next((c for c in headers if "total" in c.lower() and "ns" in c.lower()), None)
    name_col = next((c for c in headers if c.lower() in ("name", "zone")), headers[0])
    cnt_col = next((c for c in headers if "count" in c.lower()), None)
    mean_col = next((c for c in headers if "mean" in c.lower()), None)
    max_col = next((c for c in headers if "max" in c.lower()), None)

    def _num(val: str | None) -> float:
        try:
            return float(val) if val else 0.0
        except ValueError:
            return 0.0

    if total_col:
        rows.sort(key=lambda r: _num(r.get(total_col)), reverse=True)

    lines.append("| Zone | Calls | Total ms | Mean us | Max ms |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for r in rows[:30]:
        name = r.get(name_col, "")
        cnt = r.get(cnt_col, "-") if cnt_col else "-"
        tot_ms = _num(r.get(total_col)) / 1e6 if total_col else 0.0
        mean_us = _num(r.get(mean_col)) / 1e3 if mean_col else 0.0
        max_ms = _num(r.get(max_col)) / 1e6 if max_col else 0.0
        lines.append(f"| `{name}` | {cnt} | **{tot_ms:.2f}** | {mean_us:.1f} | {max_ms:.2f} |")
    lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze ButterCream profiler artifacts into Markdown.")
    ap.add_argument("--title", default="ButterCream Profile Report")
    ap.add_argument("--cardtimes-log", type=Path)
    ap.add_argument("--nsys-sqlite", type=Path)
    ap.add_argument("--xperf-txt", type=Path)
    ap.add_argument("--guest-pe", type=Path, help="Read-only PE32+ image for `.pdata` guest symbolication")
    ap.add_argument("--etl", type=Path, help="Binary Windows `.etl` trace for fast native SampledProfile extraction")
    ap.add_argument("--stdout-log", type=Path, help="Optional `stdout.log` to auto-parse `mapped at 0x...` guest base")
    ap.add_argument("--guest-rva-map", type=Path, help="Guest RVA/VA sample file (xperf dumper, CSV, or mod!0xRVA)")
    ap.add_argument("--guest-base", type=lambda s: int(s, 0), help="Optional runtime guest base address (hex)")
    ap.add_argument("--top-n", type=int, default=25, help="Rows to show in Guest RAGE `.pdata` table")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2], help="ButterCream repo root")
    ap.add_argument("--tracy-csv", type=Path)
    ap.add_argument("--presentmon-csv", type=Path)
    ap.add_argument("--frame-times-csv", type=Path)
    ap.add_argument("--uprof-csv", type=Path)
    ap.add_argument("--min-draws", type=int, default=500)
    ap.add_argument("--min-gpu-busy", type=float, default=5.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    pdata: PdataTable | None = None
    guest_pe = args.guest_pe
    if guest_pe is None and (args.etl or args.xperf_txt or args.guest_rva_map):
        search_dirs = [p.parent for p in (args.etl, args.guest_rva_map, args.xperf_txt) if p is not None]
        guest_pe = auto_detect_guest_pe(search_dirs)
    if guest_pe is not None:
        pdata = parse_pe_pdata(guest_pe)

    guest_base = args.guest_base
    if guest_base is None:
        stdout_candidates: list[Path] = []
        if args.stdout_log is not None:
            stdout_candidates.append(args.stdout_log)
        for ref in (args.etl, args.xperf_txt, args.guest_rva_map):
            if ref is not None:
                stdout_candidates.append(ref.parent / "stdout.log")
        for cand in stdout_candidates:
            parsed_base = parse_stdout_guest_base(cand)
            if parsed_base is not None:
                guest_base = parsed_base
                break

    known_rvas: dict[int, str] = {}
    if pdata is not None or args.etl or args.guest_rva_map or args.xperf_txt:
        known_rvas = load_titledb_rvas(args.repo_root)

    guest_rva_samples: list[tuple[int, float]] | None = None
    guest_larp_total_override: float | None = None
    guest_weight_label = "Weight"
    guest_meta_extra: list[str] = []
    if args.etl is not None:
        etl_res = extract_etl_guest_samples(args.etl, pdata=pdata, guest_base=guest_base)
        guest_rva_samples = etl_res.samples
        guest_larp_total_override = float(etl_res.larp_total_samples)
        guest_weight_label = "Samples"
        if etl_res.guest_base is not None:
            guest_base = etl_res.guest_base
        pid_str = ",".join(str(p) for p in etl_res.larp_pids) or "none"
        mod_str = etl_res.guest_image_name or "guest"
        base_str = f"{etl_res.guest_base:#x}" if etl_res.guest_base is not None else "unknown"
        size_str = f"{etl_res.guest_size:#x}" if etl_res.guest_size is not None else "unknown"
        guest_meta_extra.append(
            f"**ETL Extractor:** `{etl_res.guest_total_samples:,}` guest / `{etl_res.larp_total_samples:,}` `larp.exe` samples "
            f"from `{args.etl.name}` (`{etl_res.elapsed_sec:.2f}s`, `{etl_res.total_events:,}` events, PID `{pid_str}`, "
            f"`{mod_str}` @ `{base_str}`, size `{size_str}`)"
        )
    elif args.guest_rva_map:
        guest_rva_samples = parse_guest_rva_map(args.guest_rva_map, pdata=pdata, guest_base=guest_base)

    out_lines: list[str] = [f"# {args.title}\n"]
    if args.presentmon_csv:
        out_lines.extend(analyze_presentmon_csv(args.presentmon_csv, min_gpu_busy=args.min_gpu_busy))
    if args.frame_times_csv:
        out_lines.extend(analyze_frame_times_csv(args.frame_times_csv, min_draws=args.min_draws))
    if args.uprof_csv:
        out_lines.extend(analyze_uprof_csv(args.uprof_csv))
    if args.nsys_sqlite:
        out_lines.extend(analyze_nsys_sqlite(args.nsys_sqlite))
    if args.xperf_txt:
        out_lines.extend(
            analyze_xperf_txt(
                args.xperf_txt,
                pdata=pdata,
                known_rvas=known_rvas,
                guest_rva_samples=guest_rva_samples,
                guest_base=guest_base,
                guest_larp_total_override=guest_larp_total_override,
                guest_weight_label=guest_weight_label,
                guest_meta_extra=guest_meta_extra or None,
                top_n=args.top_n,
            )
        )
    elif guest_rva_samples is not None:
        src_name = args.etl.name if args.etl is not None else args.guest_rva_map.name
        out_lines.append(f"## Guest RAGE Function Breakdown (`{src_name}`)\n")
        out_lines.extend(
            format_guest_pdata_table(
                guest_rva_samples,
                pdata,
                known_rvas,
                total_larp_weight=(guest_larp_total_override or 0.0),
                top_n=args.top_n,
                weight_label=guest_weight_label,
                meta_extra=guest_meta_extra or None,
            )
        )
    if args.tracy_csv:
        out_lines.extend(analyze_tracy_csv(args.tracy_csv))
    if args.cardtimes_log:
        out_lines.extend(analyze_cardtimes_log(args.cardtimes_log, min_draws=args.min_draws))

    text = "\n".join(out_lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"[analyze_profile] Wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
