#!/usr/bin/env python3
"""
ButterCream Shader Hotspot DXIL Auditor (Wave A.3 / OBS #4)

Parses CardTimes output (`stderr.log` or `profile_summary.md`) to rank top GPU
shader hashes, locates matching `.dxil` binaries in `shader-replace/` or the
active shader cache, disassembles them via `dxc.exe -dumpbin`, and emits an
actionable DXIL metrics table (total ops, RayQuery::Proceed loops, barriers,
texture/buffer loads, allocas/LDS pressure) to guide Wave E IR optimizations.

Usage:
  python tools/shader-audit/analyze_hotspots.py --cardtimes <stderr.log> [--top 20] [--out audit.md]
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HASH_RE = re.compile(
    r"(?:compute|draws?:|shader)\s+(?P<h1>[0-9a-f]{8,16})(?:\+(?P<h2>[0-9a-f]{8,16}))?.*?(?P<ms>\d+(?:\.\d+)?)\s*ms",
    re.IGNORECASE,
)


def find_dxc(repo_root: Path) -> Optional[Path]:
    for cand in [
        os.environ.get("DXC"),
        shutil.which("dxc.exe"),
        str(repo_root / "target" / "release" / "dxc.exe"),
    ]:
        if cand and Path(cand).is_file():
            return Path(cand)
    for pat in [
        r"C:\Program Files (x86)\Windows Kits\10\bin\*\x64\dxc.exe",
        os.path.join(os.environ.get("BUTTERCREAM_ROOT", "."), "tools", "*", "bin", "x64", "dxc.exe"),
    ]:
        hits = sorted(glob.glob(pat), reverse=True)
        if hits:
            return Path(hits[0])
    return None


def extract_top_hashes(log_path: Path, top_n: int) -> List[Tuple[str, float]]:
    totals: Dict[str, float] = {}
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = HASH_RE.search(line)
        if not m:
            continue
        ms = float(m.group("ms"))
        for key in ("h1", "h2"):
            h = m.group(key)
            if h:
                totals[h.lower()] = max(totals.get(h.lower(), 0.0), ms)
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:top_n]


def locate_dxil(hash_prefix: str, search_dirs: List[Path]) -> Optional[Path]:
    for root in search_dirs:
        if not root.is_dir():
            continue
        for hit in root.rglob(f"{hash_prefix}*.dxil"):
            if hit.is_file():
                return hit
    return None


def audit_dxil(dxc: Path, dxil_path: Path) -> Dict[str, int]:
    proc = subprocess.run(
        [str(dxc), "-dumpbin", str(dxil_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    ir = proc.stdout
    stats = {
        "bytes": dxil_path.stat().st_size,
        "dxil_lines": 0,
        "barriers": 0,
        "ray_proceed": 0,
        "tex_ops": 0,
        "buf_loads": 0,
        "allocas": 0,
        "lds_globals": 0,
        "wave_ops": 0,
        "fp16_ops": 0,
    }
    for line in ir.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        stats["dxil_lines"] += 1
        if "dx.op.barrier" in s:
            stats["barriers"] += 1
        if "rayQuery_Proceed" in s:
            stats["ray_proceed"] += 1
        if "dx.op.sample" in s or "dx.op.textureLoad" in s or "dx.op.textureGather" in s:
            stats["tex_ops"] += 1
        if "dx.op.rawBufferLoad" in s or "dx.op.bufferLoad" in s or "dx.op.cbufferLoad" in s:
            stats["buf_loads"] += 1
        if " = alloca " in s:
            stats["allocas"] += 1
        if "addrspace(3)" in s and "global" in s:
            stats["lds_globals"] += 1
        if "dx.op.wave" in s or "dx.op.quad" in s:
            stats["wave_ops"] += 1
        if " half " in s or "<2 x half>" in s:
            stats["fp16_ops"] += 1
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit top CardTimes GPU shader hashes via dxc -dumpbin.")
    ap.add_argument("--cardtimes", required=True, type=Path, help="Path to CardTimes stderr.log or profile_summary.md")
    ap.add_argument("--top", type=int, default=20, help="Number of top shaders to audit")
    ap.add_argument("--cache-dir", type=Path, help="Optional shader cache dir")
    ap.add_argument("--out", type=Path, help="Optional markdown output path")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    dxc = find_dxc(repo_root)
    search_dirs = [repo_root / "target" / "shader-replace", repo_root / "target" / "release" / "shader-replace"]
    if args.cache_dir:
        search_dirs.append(args.cache_dir)
    elif os.environ.get("LARP_CACHE_DIR"):
        search_dirs.append(Path(os.environ["LARP_CACHE_DIR"]))

    ranked = extract_top_hashes(args.cardtimes, args.top)
    lines = [
        f"# ButterCream Shader Hotspot Audit (`{args.cardtimes.name}`)",
        "",
        f"- **DXC:** `{dxc}`" if dxc else "- **DXC:** *not found (set DXC env var or install Windows SDK)*",
        "",
        "| Rank | Shader Hash | CardTimes ms/f | DXIL File | Bytes | Ops | Barriers | RayProceed | TexOps | BufLoads | Allocas | LDS | Wave | FP16 |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for idx, (h, ms) in enumerate(ranked, 1):
        dxil = locate_dxil(h, search_dirs)
        if dxil and dxc:
            st = audit_dxil(dxc, dxil)
            lines.append(
                f"| {idx} | `{h}` | **{ms:.3f}** | `{dxil.name}` | {st['bytes']} | {st['dxil_lines']} | "
                f"{st['barriers']} | {st['ray_proceed']} | {st['tex_ops']} | {st['buf_loads']} | "
                f"{st['allocas']} | {st['lds_globals']} | {st['wave_ops']} | {st['fp16_ops']} |"
            )
        else:
            note = dxil.name if dxil else "*translated/cached blob*"
            lines.append(f"| {idx} | `{h}` | **{ms:.3f}** | {note} | - | - | - | - | - | - | - | - | - | - |")

    report = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
