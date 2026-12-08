#!/usr/bin/env python3
"""
ButterCreme Profile Analyzer.

Turns raw profiler outputs into a concise, agent-ready Markdown report
(`profile_summary.md`) so optimization work is always driven by real CPU/GPU
hotspots, lock waits, and memory pressure instead of guesswork.

Supports:
  --cardtimes-log <path>   Parse ButterCreme diag logs (LARP_CARD_TIMES=1 + drawstat + hitch/slow_call)
  --nsys-sqlite <path>     Parse NVIDIA Nsight Systems SQLite export (`nsys export --type sqlite`)
  --xperf-txt <path>       Parse Windows ETW `xperf -a profile` CPU sampling output
  --tracy-csv <path>       Parse `tracy-csvexport` zone summary CSV
  --out <path>             Output Markdown path (defaults to stdout)
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sqlite3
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
            if m_cz and latest_draws >= min_draws:
                n_frames = int(m_cz.group(1))
                gfx_ms = float(m_cz.group(2))
                cmp_ms = float(m_cz.group(4))
                items_str = m_cz.group(6)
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
        lines.append(
            f"- **GPU Queue Timestamps (`{cz_frames_total}` frames):** "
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
    if not path.is_file():
        lines.append(f"_Missing SQLite file: `{path}`_\n")
        return lines

    conn = sqlite3.connect(str(path))
    cur = conn.cursor()
    tables = {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    lines.append(f"- **Tables present:** `{len(tables)}` ({', '.join(sorted(t for t in tables if any(k in t.upper() for k in ('DX12', 'WDDM', 'SAMPL', 'OSRT', 'SCHED', 'GPU', 'PIX', 'NVTX')))) or 'basic'})\n")

    def table_cols(name: str) -> set[str]:
        if name not in tables:
            return set()
        return {row[1] for row in cur.execute(f'PRAGMA table_info("{name}")')}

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

    # 2. CPU sampling hotspots (Running threads only, excluding sleeping ntdll waits)
    if {"COMPOSITE_EVENTS", "SAMPLING_CALLCHAINS", "StringIds"}.issubset(tables):
        cc_cols = table_cols("SAMPLING_CALLCHAINS")
        comp_cols = table_cols("COMPOSITE_EVENTS")
        if "symbol" in cc_cols and "stackDepth" in cc_cols:
            has_mod = "module" in cc_cols
            has_km = "kernelMode" in cc_cols
            has_state = "threadState" in comp_cols and "id" in comp_cols and "id" in cc_cols
            try:
                if has_mod and has_km and has_state:
                    # 2a. Active CPU breakdown by module (Running user-mode threads)
                    mod_rows = cur.execute(
                        """
                        SELECT COALESCE(m.value, '[Unknown]') AS mod, COUNT(*) AS hits
                        FROM SAMPLING_CALLCHAINS c
                        JOIN COMPOSITE_EVENTS e ON c.id = e.id
                        LEFT JOIN StringIds m ON c.module = m.id
                        WHERE c.stackDepth = 0 AND c.kernelMode = 0 AND e.threadState = 1
                        GROUP BY c.module
                        ORDER BY hits DESC
                        LIMIT 12
                        """
                    ).fetchall()
                    total_mod = sum(r[1] for r in mod_rows)
                    if mod_rows:
                        lines.append("### Running User-Mode CPU Share by Module (`threadState = Running`)")
                        lines.append("| Module | Samples | Share (top 12) |")
                        lines.append("| --- | ---: | ---: |")
                        for mod, hits in mod_rows:
                            pct = (100.0 * hits / total_mod) if total_mod else 0.0
                            lines.append(f"| `{os.path.basename(mod) if mod else '[Unknown]'}` | {hits} | **{pct:.1f}%** |")
                        lines.append("")

                    # 2b. Top 25 leaf hotspots in larp.exe + D3D12 + GPU drivers
                    rows = cur.execute(
                        """
                        SELECT s.value AS sym, COALESCE(m.value, '?') AS mod, COUNT(*) AS hits
                        FROM SAMPLING_CALLCHAINS c
                        JOIN COMPOSITE_EVENTS e ON c.id = e.id
                        JOIN StringIds s ON c.symbol = s.id
                        LEFT JOIN StringIds m ON c.module = m.id
                        WHERE c.stackDepth = 0 AND c.kernelMode = 0 AND e.threadState = 1
                          AND (LOWER(m.value) LIKE '%larp.exe'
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
                        lines.append("### Top 25 Running CPU Hotspots (`larp.exe` + D3D12 + GPU Driver)")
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

    # 4. WDDM VRAM paging / budget changes (when elevated with --trace=wddm)
    wddm_mem_tables = sorted(t for t in tables if "WDDM" in t.upper() and ("MEM" in t.upper() or "ALLOC" in t.upper() or "DEMOT" in t.upper() or "BUDGET" in t.upper()))
    if wddm_mem_tables:
        lines.append("### WDDM Memory / Paging Tables Detected")
        for t in wddm_mem_tables:
            try:
                cnt = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                lines.append(f"- `{t}`: `{cnt}` events")
            except sqlite3.Error:
                pass
        lines.append("")

    conn.close()
    return lines


def analyze_xperf_txt(path: Path) -> list[str]:
    lines: list[str] = [f"## Windows ETW (`xperf`) CPU Sampling Summary (`{path.name}`)\n"]
    if not path.is_file():
        lines.append(f"_Missing file: `{path}`_\n")
        return lines

    kept: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            if any(k in s.lower() for k in ("larp.exe", "d3d12", "nvwgf2umx", "amdxc64", "dxgi", "ntoskrnl")):
                kept.append(s)
            if len(kept) >= 40:
                break

    if kept:
        lines.append("```text")
        lines.extend(kept)
        lines.append("```\n")
    else:
        lines.append("_No matching larp/D3D12/driver rows found in xperf text dump._\n")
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
    ap = argparse.ArgumentParser(description="Analyze ButterCreme profiler artifacts into Markdown.")
    ap.add_argument("--title", default="ButterCreme Profile Report")
    ap.add_argument("--cardtimes-log", type=Path)
    ap.add_argument("--nsys-sqlite", type=Path)
    ap.add_argument("--xperf-txt", type=Path)
    ap.add_argument("--tracy-csv", type=Path)
    ap.add_argument("--min-draws", type=int, default=500)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    out_lines: list[str] = [f"# {args.title}\n"]
    if args.nsys_sqlite:
        out_lines.extend(analyze_nsys_sqlite(args.nsys_sqlite))
    if args.xperf_txt:
        out_lines.extend(analyze_xperf_txt(args.xperf_txt))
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
