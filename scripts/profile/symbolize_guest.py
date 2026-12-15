#!/usr/bin/env python3
"""
ButterCreme Guest RAGE 9 Symbolizer (Wave A.3 / OBS #1)

Resolves raw `larp-image+0x...` (or `game.exe+0x...`) RVAs from ETW/PerfView/
AMD uProf/Tracy/crash stack traces into:
  1. Named ButterCreme-known RAGE 9 functions & hooked sites (from repo RVA anchors), and
  2. Exact PE `.pdata` (`IMAGE_RUNTIME_FUNCTION_ENTRY`) function start + byte offset
     (e.g., `sub_1423A1080+0x4c`) when given the guest PE image path.

Usage:
  python scripts/profile/symbolize_guest.py --input trace_stacks.txt [--pe <path/to/larp-image.dll>] [--out symbolized.txt]
"""

from __future__ import annotations

import argparse
import bisect
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Known retail v1.0.2.1 RAGE 9 RVA anchors referenced across ButterCreme-FullNative.
KNOWN_RVAS: Dict[int, str] = {
    0x0037A50: "rage::D3D12_WaitGfxFlushSyncSignal",
    0x0075140: "rage::IsSeriesSQualityTier",
    0x04DA9EC0: "rage::FastScan_4DA9EC0",
    0x0325E740: "rage::RtSetQualityTierBudgets",
    0x0554F680: "rage::Heap2BudgetInit",
    0x071BFD00: "rage::JobPoolConfigTable",
    0x09C3BE30: "rage::SubrenderRingLock",
}

RVA_PATTERN = re.compile(
    r"(?P<mod>(?:larp-image[^+!\s]*|game\.exe|v1.0.2.1-game\.exe))(?P<sep>[+!])0x(?P<rva>[0-9a-fA-F]+)",
    re.IGNORECASE,
)


def parse_pe_pdata(pe_path: Path) -> Tuple[int, List[Tuple[int, int]]]:
    """Parses PE32+ ImageBase and `.pdata` `(begin_rva, end_rva)` sorted table."""
    data = pe_path.read_bytes()
    if len(data) < 0x100 or data[:2] != b"MZ":
        raise ValueError(f"Not a valid PE file: {pe_path}")
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if data[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
        raise ValueError(f"Missing PE signature: {pe_path}")
    num_sections = struct.unpack_from("<H", data, e_lfanew + 6)[0]
    opt_size = struct.unpack_from("<H", data, e_lfanew + 20)[0]
    opt_off = e_lfanew + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic != 0x20B:
        raise ValueError(f"Expected PE32+ (0x20B), got {magic:#x}")
    image_base = struct.unpack_from("<Q", data, opt_off + 24)[0]
    num_dirs = struct.unpack_from("<I", data, opt_off + 108)[0]
    if num_dirs <= 3:
        return image_base, []
    # Data directory [3] = IMAGE_DIRECTORY_ENTRY_EXCEPTION (.pdata)
    exc_rva, exc_size = struct.unpack_from("<II", data, opt_off + 112 + 3 * 8)
    if exc_rva == 0 or exc_size == 0:
        return image_base, []

    sec_off = opt_off + opt_size
    file_off = None
    for i in range(num_sections):
        off = sec_off + i * 40
        vsize, vrva, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        span = max(vsize, rsize)
        if vrva <= exc_rva < vrva + span:
            file_off = rptr + (exc_rva - vrva)
            break
    if file_off is None:
        return image_base, []

    entries: List[Tuple[int, int]] = []
    count = min(exc_size // 12, (len(data) - file_off) // 12)
    for i in range(count):
        begin, end, _unwind = struct.unpack_from("<III", data, file_off + i * 12)
        if begin < end:
            entries.append((begin, end))
    entries.sort()
    return image_base, entries


def scan_repo_rva_anchors(repo_root: Path) -> Dict[int, str]:
    """Auto-discovers additional named RVA constants from ButterCreme Rust sources."""
    anchors = dict(KNOWN_RVAS)
    pat = re.compile(r"const\s+([A-Z0-9_]+(?:_RVA|_ADDR)?)\s*:\s*(?:usize|u64|u32)\s*=\s*0x([0-9a-fA-F_]+)")
    for folder in (repo_root / "crates", repo_root / "apps"):
        if not folder.is_dir():
            continue
        for rs in folder.rglob("*.rs"):
            try:
                text = rs.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in pat.finditer(text):
                name = m.group(1)
                val = int(m.group(2).replace("_", ""), 16)
                if 0x1000 <= val <= 0x0FFF_FFFF:
                    anchors.setdefault(val, f"{rs.stem}::{name}")
                elif 0x1_4000_1000 <= val <= 0x1_5FFF_FFFF:
                    anchors.setdefault(val - 0x1_4000_0000, f"{rs.stem}::{name}")
    return anchors


def resolve_rva(
    rva: int,
    image_base: int,
    pdata_starts: List[int],
    pdata: List[Tuple[int, int]],
    anchors: Dict[int, str],
) -> str:
    if rva in anchors:
        return f"{anchors[rva]} (0x{rva:x})"
    if pdata:
        idx = bisect.bisect_right(pdata_starts, rva) - 1
        if 0 <= idx < len(pdata):
            begin, end = pdata[idx]
            if begin <= rva < end:
                delta = rva - begin
                name = anchors.get(begin, f"sub_{image_base + begin:X}")
                return f"{name}+0x{delta:x} (0x{rva:x})" if delta else f"{name} (0x{rva:x})"
    return f"larp-image+0x{rva:x}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Symbolize guest larp-image+0xRVA frames using .pdata + repo RVA anchors.")
    ap.add_argument("--input", "-i", type=Path, help="Input text/CSV report (reads stdin if omitted).")
    ap.add_argument("--pe", type=Path, help="Optional path to guest PE / larp-image-*.dll for exact .pdata function bounds.")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2], help="ButterCreme repo root.")
    ap.add_argument("--out", "-o", type=Path, help="Output file (writes stdout if omitted).")
    args = ap.parse_args()

    anchors = scan_repo_rva_anchors(args.repo)
    image_base = 0x1_4000_0000
    pdata: List[Tuple[int, int]] = []
    if args.pe and args.pe.is_file():
        image_base, pdata = parse_pe_pdata(args.pe)
    pdata_starts = [b for b, _ in pdata]

    raw = args.input.read_text(encoding="utf-8", errors="replace") if args.input else sys.stdin.read()

    def repl(m: re.Match[str]) -> str:
        rva = int(m.group("rva"), 16)
        return resolve_rva(rva, image_base, pdata_starts, pdata, anchors)

    out_text = RVA_PATTERN.sub(repl, raw)
    if args.out:
        args.out.write_text(out_text, encoding="utf-8")
    else:
        sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
