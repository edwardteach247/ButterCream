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
  --tracy-csv <path>       Parse `tracy-csvexport` zone summary CSV
  --presentmon-csv <path>  Parse Intel PresentMon v2.6+ CSV (`--v2_metrics` or `--v1_metrics`)
  --uprof-csv <path>       Parse AMD uProf (`AMDuProfCLI report`) CSV summary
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
                        "`--resolve-symbols=true` (now default in `buttercreme-profile.ps1`) and local PDBs in `_NT_SYMBOL_PATH`.\n"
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


def analyze_xperf_txt(path: Path) -> list[str]:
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

            if ml.startswith("larp-image") or ml in ("unknown", ""):
                bucket_weights["Guest RAGE (`larp-image-*.dll` / Unknown)"] += weight
                guest_funcs.append((weight, mod_clean, fn_clean))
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
    ap.add_argument("--tracy-csv", type=Path)
    ap.add_argument("--presentmon-csv", type=Path)
    ap.add_argument("--frame-times-csv", type=Path)
    ap.add_argument("--uprof-csv", type=Path)
    ap.add_argument("--min-draws", type=int, default=500)
    ap.add_argument("--min-gpu-busy", type=float, default=5.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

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
