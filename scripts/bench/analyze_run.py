#!/usr/bin/env python3
"""Analyze an ButterCream automated benchmark run.

Reads:
  - <run_dir>/phases.json
  - <run_dir>/frame_times.csv  (elapsed_ms,dt_us,draws)
  - <run_dir>/samples.csv      (wall_s,phase,private_mb,ws_mb,cpu_s)
  - <run_dir>/buttercreme.log

Writes:
  - <run_dir>/summary.json
  - <run_dir>/report.md
  - Appends/updates <out_root>/cycle_ledger.json and <out_root>/cycle_ledger.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import json
import math
import os
import re
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
HOST_FPS_RE = re.compile(
    r"larp_gpu::host:\s+([\d.]+)\s+fps,\s+([\d.]+)\s+ms/frame\s+\(([\d.]+)\s+ms preparing:\s+copies\s+([\d.]+)\s+ms\s+([\d.]+)\s+MB;\s+([\d.]+)\s+ms on the GPU;\s+([\d.]+)\s+ms copying back\s+([\d.]+)\s+MB\),\s+(\d+)\s+draws/frame;\s+dropped per frame:\s+(\d+)\s+without a host pipeline\s+\((\d+)\s+being made\)"
)
HITCH_RE = re.compile(
    r"larp_gpu::hitch:\s+hitch\s+frame=(\d+)\s+t_ms=(\d+)\s+dt_ms=([\d.]+)\s+draws=(\d+)\s+submits=(\d+)\s+"
    r"submit_ms=([\d.]+)\s+present_ms=([\d.]+)\s+\(copy=([\d.]+)\s+call=([\d.]+)\)\s+gap_ms=([\d.]+)\s+"
    r"settle=(\d+)/([\d.]+)ms\(([^)]*)\)\s+pso=(\d+)/(\d+)\s+"
    r"stages=\[([^\]]*)\]\s+waits=\[([^\]]*)\]\s+other=\[([^\]]*)\]"
)
SLOW_CALL_RE = re.compile(
    r"larp_gpu::hitch:\s+slow_call\s+what=([^\s]+)\s+ms=([\d.]+)\s+frame=(\d+)\s+tid=(\d+)(?:\s+arg=([^\s]+))?"
)
MID_HITCH_RE = re.compile(
    r'larp_gpu::hitch:\s+mid_hitch\s+stalled_ms=(\d+)\s+frame=(\d+)\s+presents=(\d+)\s+pso=(\d+)/(\d+)\s+submitting="([^"]*)"\s+active="([^"]*)"'
)


def parse_kv_ms(spec: str) -> list[tuple[str, float]]:
    if not spec or spec == "-":
        return []
    out: list[tuple[str, float]] = []
    for part in spec.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            v = v.strip().removesuffix("ms")
            try:
                out.append((k.strip(), float(v)))
            except ValueError:
                pass
    return out


def primary_culprit(h: dict) -> str:
    """Classify the single dominant driver of a frame hitch."""
    dt = h["dt_ms"]
    candidates: list[tuple[str, float]] = []
    if h["settle_ms"] >= 5.0:
        candidates.append((f"settle:{h['settle_why']}", h["settle_ms"]))
    if h["present_call_ms"] >= 5.0:
        candidates.append(("present_call", h["present_call_ms"]))
    if h["present_copy_ms"] >= 5.0:
        candidates.append(("present_copy", h["present_copy_ms"]))
    for k, v in h["stages"]:
        if k not in ("Blocked", "Sync") or h["settle_ms"] < v * 0.5:
            candidates.append((f"stage:{k}", v))
    for k, v in h["waits"]:
        candidates.append((f"wait:{k}", v))
    for k, v in h["other"]:
        candidates.append((f"other:{k}", v))
    # Only blame gap_ms when no specific wait/other/stage explains most of it.
    best_specific = max((v for _, v in candidates), default=0.0)
    if h["gap_ms"] >= dt * 0.55 and best_specific < h["gap_ms"] * 0.5:
        return "title_or_os_gap"
    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]
    return "title_or_os_gap"


def compute_frame_stats(rows: list[tuple[int, int, int]]) -> dict:
    if not rows:
        return {
            "frames": 0,
            "duration_s": 0.0,
            "avg_fps": 0.0,
            "med_fps": 0.0,
            "p99_fast_fps": 0.0,
            "med_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "true_1pct_low_ms": 0.0,
            "true_1pct_low_fps": 0.0,
            "true_01pct_low_ms": 0.0,
            "true_01pct_low_fps": 0.0,
            "worst_ms": 0.0,
            "avg_minus_1pct_fps": 0.0,
            "hitches_33ms": 0,
            "hitches_100ms": 0,
            "hitches_250ms": 0,
            "hitches_1000ms": 0,
            "stutter_p95_delta_ms": 0.0,
            "avg_draws": 0.0,
            "max_draws": 0,
        }
    us_seq = [r[1] for r in rows]
    draws_seq = [r[2] for r in rows]
    deltas = [abs(us_seq[i] - us_seq[i - 1]) for i in range(1, len(us_seq))]
    deltas.sort()
    us_sorted = sorted(us_seq)
    n = len(us_sorted)
    sum_us = sum(us_sorted)

    def pct(arr: list[int], q: float) -> float:
        if not arr:
            return 0.0
        idx = int(round((len(arr) - 1) * q))
        return arr[idx] / 1000.0

    def mean_slowest(q: float) -> float:
        k = max(1, min(n, int(math.ceil(n * q))))
        return (sum(us_sorted[n - k :]) / k) / 1000.0

    avg_fps = (n * 1_000_000.0 / sum_us) if sum_us > 0 else 0.0
    med_ms = pct(us_sorted, 0.5)
    med_fps = (1000.0 / med_ms) if med_ms > 0 else 0.0
    p01_ms = pct(us_sorted, 0.01)
    p99_fast_fps = (1000.0 / p01_ms) if p01_ms > 0 else 0.0
    low1_ms = mean_slowest(0.01)
    low01_ms = mean_slowest(0.001)
    low1_fps = (1000.0 / low1_ms) if low1_ms > 0 else 0.0
    low01_fps = (1000.0 / low01_ms) if low01_ms > 0 else 0.0

    return {
        "frames": n,
        "duration_s": round(sum_us / 1_000_000.0, 2),
        "avg_fps": round(avg_fps, 2),
        "med_fps": round(med_fps, 2),
        "p99_fast_fps": round(p99_fast_fps, 2),
        "med_ms": round(med_ms, 2),
        "p95_ms": round(pct(us_sorted, 0.95), 2),
        "p99_ms": round(pct(us_sorted, 0.99), 2),
        "true_1pct_low_ms": round(low1_ms, 2),
        "true_1pct_low_fps": round(low1_fps, 2),
        "true_01pct_low_ms": round(low01_ms, 2),
        "true_01pct_low_fps": round(low01_fps, 2),
        "worst_ms": round(us_sorted[-1] / 1000.0, 2),
        "avg_minus_1pct_fps": round(avg_fps - low1_fps, 2),
        "hitches_33ms": sum(1 for u in us_sorted if u >= 33_000),
        "hitches_100ms": sum(1 for u in us_sorted if u >= 100_000),
        "hitches_250ms": sum(1 for u in us_sorted if u >= 250_000),
        "hitches_1000ms": sum(1 for u in us_sorted if u >= 1_000_000),
        "stutter_p95_delta_ms": round(pct(deltas, 0.95), 2) if deltas else 0.0,
        "avg_draws": round(sum(draws_seq) / len(draws_seq), 1),
        "max_draws": max(draws_seq),
    }


def summarize_hitches(hitches: list[dict]) -> dict:
    by_culprit = collections.defaultdict(lambda: {"count": 0, "total_ms": 0.0, "max_ms": 0.0})
    for h in hitches:
        c = h["culprit"]
        e = by_culprit[c]
        e["count"] += 1
        e["total_ms"] += h["dt_ms"]
        e["max_ms"] = max(e["max_ms"], h["dt_ms"])
    ranked = sorted(
        (
            {
                "culprit": k,
                "count": v["count"],
                "total_ms": round(v["total_ms"], 1),
                "max_ms": round(v["max_ms"], 1),
            }
            for k, v in by_culprit.items()
        ),
        key=lambda x: x["total_ms"],
        reverse=True,
    )
    worst = sorted(hitches, key=lambda x: x["dt_ms"], reverse=True)[:15]
    return {"total_hitches": len(hitches), "by_culprit": ranked, "worst_15": worst}


def filter_gameplay_frames(rows: list[tuple[int, int, int]], min_draws: int = 100) -> tuple[list[tuple[int, int, int]], int]:
    """Exclude blank/fade loading frames (`draws < min_draws`) that spin at 900+ FPS
    when occluded or in NullExec and inflate headline tour averages."""
    gameplay = [r for r in rows if r[2] >= min_draws]
    excluded = len(rows) - len(gameplay)
    if gameplay:
        return gameplay, excluded
    return rows, 0


def analyze_tour_v1(
    run_dir: Path,
    out_root: Path,
    phases: dict,
    frames: list[tuple[int, int, int]],
    ram_private: list[float],
    ram_ws: list[float],
    gpu_samples: list[tuple[int, float, float, float]],
    host_samples: list[dict],
    hitches: list[dict],
    slow_ranked: list[dict],
    mid_hitches: list[dict],
    error_lines: list[str],
    baseline_dir: str,
    occluded_count: int = 0,
) -> int:
    def frames_in(lo: int, hi: int) -> list[tuple[int, int, int]]:
        if lo <= 0 or hi <= lo:
            return []
        return [r for r in frames if lo <= r[0] <= hi]

    def gpu_stats_for(lo: int, hi: int) -> dict:
        vals = [g for g in gpu_samples if lo <= g[0] <= hi] if (lo > 0 and hi > lo) else []
        if not vals:
            return {"samples": 0, "avg_util_pct": 0.0, "med_util_pct": 0.0, "avg_clk_mhz": 0.0, "peak_vram_mb": 0.0}
        utils = sorted(v[1] for v in vals)
        return {
            "samples": len(vals),
            "avg_util_pct": round(sum(utils) / len(utils), 1),
            "med_util_pct": round(utils[len(utils) // 2], 1),
            "avg_clk_mhz": round(sum(v[2] for v in vals) / len(vals), 0),
            "peak_vram_mb": round(max(v[3] for v in vals), 0),
        }

    scenes_in = phases.get("scenes", [])
    all_burst_frames: list[tuple[int, int, int]] = []
    all_steady_frames: list[tuple[int, int, int]] = []
    all_pan_frames: list[tuple[int, int, int]] = []
    all_tour_frames: list[tuple[int, int, int]] = []
    raw_burst_frames: list[tuple[int, int, int]] = []
    raw_steady_frames: list[tuple[int, int, int]] = []
    raw_pan_frames: list[tuple[int, int, int]] = []
    raw_tour_frames: list[tuple[int, int, int]] = []
    total_excluded_fade = 0
    in_tour_hitches: list[dict] = []
    scene_reports: list[dict] = []

    for sc in scenes_in:
        bs, be = int(sc.get("streaming_burst_start_ms", 0)), int(sc.get("streaming_burst_end_ms", 0))
        ss, se = int(sc.get("steady_hold_start_ms", 0)), int(sc.get("steady_hold_end_ms", 0))
        ps, pe = int(sc.get("camera_pan_start_ms", 0)), int(sc.get("camera_pan_end_ms", 0))
        bf_raw = frames_in(bs, be)
        sf_raw = frames_in(ss, se)
        pf_raw = frames_in(ps, pe)
        bf, ex_b = filter_gameplay_frames(bf_raw)
        sf, ex_s = filter_gameplay_frames(sf_raw)
        pf, ex_p = filter_gameplay_frames(pf_raw)
        total_excluded_fade += ex_b + ex_s + ex_p
        raw_burst_frames.extend(bf_raw)
        raw_steady_frames.extend(sf_raw)
        raw_pan_frames.extend(pf_raw)
        raw_tour_frames.extend(bf_raw + sf_raw + pf_raw)
        all_burst_frames.extend(bf)
        all_steady_frames.extend(sf)
        all_pan_frames.extend(pf)
        all_tour_frames.extend(bf + sf + pf)

        sc_lo = min((x for x in (bs, ss, ps) if x > 0), default=0)
        sc_hi = max(be, se, pe)
        sc_hitches = [h for h in hitches if sc_lo <= h["t_ms"] <= sc_hi] if sc_lo > 0 else []
        in_tour_hitches.extend(sc_hitches)
        scene_reports.append(
            {
                "scene_index": sc.get("scene_index", 0),
                "scene_id": sc.get("scene_id", "unknown"),
                "streaming_burst": compute_frame_stats(bf),
                "steady_hold": compute_frame_stats(sf),
                "camera_pan": compute_frame_stats(pf),
                "steady_hold_raw": compute_frame_stats(sf_raw),
                "excluded_fade_frames": ex_b + ex_s + ex_p,
                "ped_count": sc.get("ped_count", 0),
                "ped_cap": sc.get("ped_cap", 0),
                "veh_count": sc.get("veh_count", 0),
                "veh_cap": sc.get("veh_cap", 0),
                "obj_count": sc.get("obj_count", 0),
                "obj_cap": sc.get("obj_cap", 0),
                "clock_hm": sc.get("clock_hm", 0),
                "weather_hash": sc.get("weather_hash", 0),
                "pos": sc.get("pos", [0.0, 0.0, 0.0]),
                "hook_mean_us": sc.get("hook_mean_us", 0),
                "hook_max_us": sc.get("hook_max_us", 0),
                "making_pso": sc.get("making_pso", 0),
                "waiting_pso": sc.get("waiting_pso", 0),
                "hitches": summarize_hitches(sc_hitches),
            }
        )

    burst_stats = compute_frame_stats(all_burst_frames)
    steady_stats = compute_frame_stats(all_steady_frames)
    pan_stats = compute_frame_stats(all_pan_frames)
    overall_stats = compute_frame_stats(all_tour_frames)
    raw_burst_stats = compute_frame_stats(raw_burst_frames)
    raw_steady_stats = compute_frame_stats(raw_steady_frames)
    raw_pan_stats = compute_frame_stats(raw_pan_frames)
    raw_overall_stats = compute_frame_stats(raw_tour_frames)
    tour_lo = int(phases.get("tour_start_ms", 0))
    tour_hi = int(phases.get("tour_end_ms", 0))
    gpu_combined = gpu_stats_for(tour_lo, tour_hi)
    prep_list = [s["prep_ms"] for s in host_samples]

    summary = {
        "schema": "tour-v1",
        "min_gameplay_draws": 100,
        "excluded_fade_frames": total_excluded_fade,
        "occluded_count": occluded_count,
        "attribution": phases.get("attribution", "VIper Framework v0.3.12; KLVS and Z-ROX"),
        "run_name": run_dir.name,
        "cycle": phases.get("cycle"),
        "label": phases.get("label"),
        "preset": phases.get("preset"),
        "profile": phases.get("profile"),
        "mode": phases.get("mode"),
        "git_head": phases.get("git_head"),
        "exit_code": phases.get("exit_code"),
        "world_entered_s": phases.get("world_entered_s"),
        "hook_mean_us": phases.get("hook_mean_us", 0),
        "hook_max_us": phases.get("hook_max_us", 0),
        "standing": steady_stats,
        "motion": pan_stats,
        "streaming_burst": burst_stats,
        "combined": overall_stats,
        "standing_raw": raw_steady_stats,
        "motion_raw": raw_pan_stats,
        "streaming_burst_raw": raw_burst_stats,
        "combined_raw": raw_overall_stats,
        "scenes": scene_reports,
        "cpu_prep_avg_ms": round(sum(prep_list) / len(prep_list), 2) if prep_list else 0.0,
        "cpu_prep_max_ms": round(max(prep_list), 2) if prep_list else 0.0,
        "dropped_pso_total": sum(s["dropped_pso"] for s in host_samples),
        "ram_private_peak_mb": round(max(ram_private), 1) if ram_private else 0.0,
        "ram_ws_peak_mb": round(max(ram_ws), 1) if ram_ws else 0.0,
        "gpu_combined": gpu_combined,
        "hitches_combined": summarize_hitches(in_tour_hitches),
        "slow_calls": slow_ranked[:25],
        "mid_hitches": mid_hitches[:25],
        "error_count": len(error_lines),
        "errors_sample": error_lines[:10],
    }

    baseline_summary = None
    if baseline_dir:
        bp = Path(baseline_dir) / "summary.json"
        if bp.exists():
            baseline_summary = json.loads(bp.read_text(encoding="utf-8"))
            summary["baseline_run_name"] = baseline_summary.get("run_name", Path(baseline_dir).name)
            summary["baseline_git_head"] = baseline_summary.get("git_head", "")
            deltas = {}
            for key in ("standing", "motion", "streaming_burst", "combined"):
                cur = summary.get(key, {})
                base = baseline_summary.get(key, {})
                b_avg = float(base.get("avg_fps", 0.0))
                c_avg = float(cur.get("avg_fps", 0.0))
                b_1p = float(base.get("true_1pct_low_fps", 0.0))
                c_1p = float(cur.get("true_1pct_low_fps", 0.0))
                b_01 = float(base.get("true_01pct_low_fps", 0.0))
                c_01 = float(cur.get("true_01pct_low_fps", 0.0))
                deltas[key] = {
                    "avg_fps": round(c_avg - b_avg, 2),
                    "avg_fps_pct": round(((c_avg - b_avg) / b_avg * 100.0) if b_avg > 0 else 0.0, 2),
                    "true_1pct_low_fps": round(c_1p - b_1p, 2),
                    "true_01pct_low_fps": round(c_01 - b_01, 2),
                    "p99_ms": round(float(cur.get("p99_ms", 0.0)) - float(base.get("p99_ms", 0.0)), 2),
                    "worst_ms": round(float(cur.get("worst_ms", 0.0)) - float(base.get("worst_ms", 0.0)), 2),
                    "hitches_33ms": (
                        int(cur.get("hitches_33ms", 0)) - int(base["hitches_33ms"])
                        if "hitches_33ms" in base
                        else None
                    ),
                    "hitches_100ms": int(cur.get("hitches_100ms", 0)) - int(base.get("hitches_100ms", 0)),
                }
            deltas["cpu_prep_avg_ms"] = round(
                float(summary.get("cpu_prep_avg_ms", 0.0)) - float(baseline_summary.get("cpu_prep_avg_ms", 0.0)), 2
            )
            deltas["ram_private_peak_mb"] = round(
                float(summary.get("ram_private_peak_mb", 0.0)) - float(baseline_summary.get("ram_private_peak_mb", 0.0)), 1
            )
            deltas["peak_vram_mb"] = round(
                float(summary.get("gpu_combined", {}).get("peak_vram_mb", 0.0))
                - float(baseline_summary.get("gpu_combined", {}).get("peak_vram_mb", 0.0)),
                1,
            )
            summary["deltas"] = deltas

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# ButterCream Deterministic Tour Report (`tour-v1`): `{run_dir.name}`",
        "",
        f"- **Director:** `viper_bench.dll` (built on **VIper Framework v0.3.12**, GPL-3.0-or-later; retains **KLVS and Z-ROX** attributions) | **Hook Overhead:** mean `{summary['hook_mean_us']} us`, max `{summary['hook_max_us']} us`",
        f"- **Cycle / Label:** `{summary['cycle']}` / `{summary['label']}` (`{summary['git_head']}`)",
        f"- **Tour / Profile / Mode:** `{summary['preset']}` / `{summary['profile']}` / `{summary['mode']}`",
        f"- **World Entered:** `{summary['world_entered_s']}s` | **Exit Code:** `{summary['exit_code']}` | **Errors:** `{summary['error_count']}`",
        f"- **CPU Prep:** avg `{summary['cpu_prep_avg_ms']} ms` (max `{summary['cpu_prep_max_ms']} ms`) | **Peak Private RAM:** `{summary['ram_private_peak_mb']} MB` | **Peak WS:** `{summary['ram_ws_peak_mb']} MB`",
    ]
    if gpu_combined["samples"] > 0:
        lines.append(
            f"- **GPU Util (nvidia-smi):** avg `{gpu_combined['avg_util_pct']}%` (med `{gpu_combined['med_util_pct']}%`) | Avg Clock `{gpu_combined['avg_clk_mhz']:.0f} MHz` | Peak VRAM `{gpu_combined['peak_vram_mb']:.0f} MiB`"
        )
    if summary["hook_mean_us"] > 100:
        lines.append(f"- **WARNING:** Benchmark hook mean overhead `{summary['hook_mean_us']} us` exceeds 100 us target!")
    if occluded_count > 0:
        lines.append(
            f"- **WARNING — `DXGI_STATUS_OCCLUDED` (`0x087A0001`) detected (`{occluded_count}`x):** "
            f"Swapchain window was occluded/asleep during part of this run; raw averages may include unpaced blank fade frames. "
            f"Headline rollups below filter strictly to gameplay frames (`draws >= 100`, excluded `{total_excluded_fade}` fade frames)."
        )
    elif total_excluded_fade > 0:
        lines.append(
            f"- **Fade Filter (`draws >= 100`):** Excluded `{total_excluded_fade}` blank/fade frames from headline Gameplay rollups (Raw totals shown alongside)."
        )

    lines += [
        "",
        "## Aggregate Rollups",
        "",
        "| Rollup | Frames | Avg FPS | Med FPS | True 1% Low | True 0.1% Low | p95 ms | p99 ms | Worst ms | >=33ms | >=100ms | Avg Draws |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, st in [
        ("All Steady Hold (Gameplay `>=100d`)", steady_stats),
        ("All Camera Pan (Gameplay `>=100d`)", pan_stats),
        ("All Streaming Burst (Gameplay `>=100d`)", burst_stats),
        ("Overall Tour (Gameplay `>=100d`)", overall_stats),
        ("Overall Tour (Raw, all frames)", raw_overall_stats),
    ]:
        lines.append(
            f"| {title} | {st['frames']} | **{st['avg_fps']:.1f}** | {st['med_fps']:.1f} | "
            f"**{st['true_1pct_low_fps']:.1f}** | {st['true_01pct_low_fps']:.1f} | "
            f"{st['p95_ms']:.1f} | {st['p99_ms']:.1f} | {st['worst_ms']:.1f} | "
            f"{st['hitches_33ms']} | {st['hitches_100ms']} | {st['avg_draws']:.0f} |"
        )

    lines += [
        "",
        "## Per-Scene Breakdown",
        "",
        "| Scene | Phase | Frames | Avg FPS | True 1% Low | True 0.1% Low | p99 ms | Worst ms | >=33ms | Avg Draws |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc in scene_reports:
        for pname, key in [("Burst", "streaming_burst"), ("Steady", "steady_hold"), ("Pan360", "camera_pan")]:
            st = sc[key]
            if st["frames"] == 0:
                continue
            lines.append(
                f"| `{sc['scene_id']}` | {pname} | {st['frames']} | **{st['avg_fps']:.1f}** | "
                f"**{st['true_1pct_low_fps']:.1f}** | {st['true_01pct_low_fps']:.1f} | "
                f"{st['p99_ms']:.1f} | {st['worst_ms']:.1f} | {st['hitches_33ms']} | {st['avg_draws']:.0f} |"
            )

    lines += [
        "",
        "## Scene Equivalence Check",
        "",
        "| Scene | Clock | Weather | Peds | Vehs | Objs | Hook mean/max (us) | PSO Making | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    base_scenes = {s["scene_id"]: s for s in baseline_summary.get("scenes", [])} if baseline_summary else {}
    for sc in scene_reports:
        hm = sc["clock_hm"]
        clk = f"{(hm >> 8):02d}:{(hm & 0xFF):02d}"
        flags = []
        if sc["making_pso"] > 0:
            flags.append("COLD CACHE")
        if sc["hook_mean_us"] > 100:
            flags.append("HIGH HOOK")
        if sc["scene_id"] in base_scenes:
            bs = base_scenes[sc["scene_id"]]
            for fld, tag in [("ped_count", "peds"), ("veh_count", "vehs")]:
                bv = bs.get(fld, 0)
                cv = sc.get(fld, 0)
                if bv >= 4 and abs(cv - bv) / bv > 0.25:
                    flags.append(f"{tag} {bv}->{cv}")
        status = ", ".join(flags) if flags else "OK"
        lines.append(
            f"| `{sc['scene_id']}` | `{clk}` | `0x{sc['weather_hash']:08X}` | "
            f"{sc['ped_count']}/{sc['ped_cap']} | {sc['veh_count']}/{sc['veh_cap']} | {sc['obj_count']}/{sc['obj_cap']} | "
            f"{sc['hook_mean_us']}/{sc['hook_max_us']} | {sc['making_pso']} | {status} |"
        )

    if baseline_summary:
        b_name = baseline_summary.get("run_name", Path(baseline_dir).name)
        b_git = baseline_summary.get("git_head", "?")
        lines += [
            "",
            f"## Delta vs Baseline (`{b_name}`, commit `{b_git}` -> `{summary['git_head']}`)",
            "",
            "| Rollup | Avg FPS (Base -> After) | Delta Avg | 1% Low (Base -> After) | Delta 1% | 0.1% Low Delta | p99 ms Delta | >=33ms / >=100ms Delta |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key, label in [
            ("standing", "All Steady"),
            ("motion", "All Pan"),
            ("streaming_burst", "All Burst"),
            ("combined", "Overall Tour"),
        ]:
            cur = summary[key]
            base = baseline_summary.get(key, {})
            b_avg, c_avg = float(base.get("avg_fps", 0.0)), float(cur.get("avg_fps", 0.0))
            d_avg = c_avg - b_avg
            pct_avg = (d_avg / b_avg * 100.0) if b_avg > 0 else 0.0
            b_1p, c_1p = float(base.get("true_1pct_low_fps", 0.0)), float(cur.get("true_1pct_low_fps", 0.0))
            d_1p = c_1p - b_1p
            d_01 = float(cur.get("true_01pct_low_fps", 0.0)) - float(base.get("true_01pct_low_fps", 0.0))
            d_p99 = float(cur.get("p99_ms", 0.0)) - float(base.get("p99_ms", 0.0))
            d_h33_str = (
                f"{int(cur.get('hitches_33ms', 0)) - int(base['hitches_33ms']):+d}"
                if "hitches_33ms" in base
                else "n/a"
            )
            d_h100 = int(cur.get("hitches_100ms", 0)) - int(base.get("hitches_100ms", 0))
            lines.append(
                f"| **{label}** | {b_avg:.1f} -> **{c_avg:.1f}** | `{d_avg:+.1f}` (`{pct_avg:+.1f}%`) | "
                f"{b_1p:.1f} -> **{c_1p:.1f}** | `{d_1p:+.1f}` | `{d_01:+.1f}` | `{d_p99:+.1f} ms` | `{d_h33_str}` / `{d_h100:+d}` |"
            )

        b_prep = float(baseline_summary.get("cpu_prep_avg_ms", 0.0))
        c_prep = float(summary.get("cpu_prep_avg_ms", 0.0))
        b_ram = float(baseline_summary.get("ram_private_peak_mb", 0.0))
        c_ram = float(summary.get("ram_private_peak_mb", 0.0))
        b_gpu = baseline_summary.get("gpu_combined", {})
        c_gpu = summary.get("gpu_combined", {})
        b_vram, c_vram = float(b_gpu.get("peak_vram_mb", 0.0)), float(c_gpu.get("peak_vram_mb", 0.0))
        b_util, c_util = float(b_gpu.get("avg_util_pct", 0.0)), float(c_gpu.get("avg_util_pct", 0.0))
        b_tot_h = int(baseline_summary.get("hitches_combined", {}).get("total_hitches", 0))
        c_tot_h = int(summary.get("hitches_combined", {}).get("total_hitches", 0))
        lines += [
            "",
            f"- **Subsystems:** CPU Prep `{b_prep:.2f} -> {c_prep:.2f} ms` (`{c_prep - b_prep:+.2f} ms`) | "
            f"GPU Util `{b_util:.1f}% -> {c_util:.1f}%` (`{c_util - b_util:+.1f}%`) | "
            f"Peak VRAM `{b_vram:.0f} -> {c_vram:.0f} MiB` (`{c_vram - b_vram:+.0f} MiB`) | "
            f"Peak Private RAM `{b_ram:.0f} -> {c_ram:.0f} MB` (`{c_ram - b_ram:+.0f} MB`) | "
            f"Tour Hitches `{b_tot_h} -> {c_tot_h}` (`{c_tot_h - b_tot_h:+d}`)",
        ]

        matched_scenes = [sc for sc in scene_reports if sc["scene_id"] in base_scenes]
        if matched_scenes:
            lines += [
                "",
                "### Per-Scene Delta vs Baseline",
                "",
                "| Scene | Steady Avg (Delta) | Steady 1% Low (Delta) | Pan Avg (Delta) | Pan 1% Low (Delta) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for sc in matched_scenes:
                bs = base_scenes[sc["scene_id"]]
                cs_st, bs_st = sc["steady_hold"], bs.get("steady_hold", {})
                cs_pn, bs_pn = sc["camera_pan"], bs.get("camera_pan", {})
                ds_avg = float(cs_st.get("avg_fps", 0.0)) - float(bs_st.get("avg_fps", 0.0))
                ds_1p = float(cs_st.get("true_1pct_low_fps", 0.0)) - float(bs_st.get("true_1pct_low_fps", 0.0))
                dp_avg = float(cs_pn.get("avg_fps", 0.0)) - float(bs_pn.get("avg_fps", 0.0))
                dp_1p = float(cs_pn.get("true_1pct_low_fps", 0.0)) - float(bs_pn.get("true_1pct_low_fps", 0.0))
                lines.append(
                    f"| `{sc['scene_id']}` | {cs_st.get('avg_fps', 0.0):.1f} (`{ds_avg:+.1f}`) | "
                    f"{cs_st.get('true_1pct_low_fps', 0.0):.1f} (`{ds_1p:+.1f}`) | "
                    f"{cs_pn.get('avg_fps', 0.0):.1f} (`{dp_avg:+.1f}`) | "
                    f"{cs_pn.get('true_1pct_low_fps', 0.0):.1f} (`{dp_1p:+.1f}`) |"
                )

    hc = summary["hitches_combined"]
    if hc["total_hitches"] > 0:
        lines += [
            "",
            f"## Hitch Attribution ({hc['total_hitches']} hitches in tour)",
            "",
            "| Culprit | Count | Total ms | Max ms |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in hc["by_culprit"][:12]:
            lines.append(f"| `{row['culprit']}` | {row['count']} | {row['total_ms']:.1f} | {row['max_ms']:.1f} |")
        if hc["worst_15"]:
            lines += [
                "",
                "### Worst 10 Hitches",
                "",
                "| Frame | dt ms | Draws | Submit ms | Present ms | Gap ms | Settle ms | Culprit |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for w in hc["worst_15"][:10]:
                lines.append(
                    f"| {w['frame']} | **{w['dt_ms']:.1f}** | {w['draws']} | {w['submit_ms']:.1f} | "
                    f"{w['present_ms']:.1f} | {w['gap_ms']:.1f} | {w['settle_ms']:.1f} ({w['settle_why']}) | `{w['culprit']}` |"
                )

    if slow_ranked:
        lines += [
            "",
            "## Top Slow Calls (`slow_call`)",
            "",
            "| Call | Count | Total ms | Max ms |",
            "| --- | ---: | ---: | ---: |",
        ]
        for sc in slow_ranked[:12]:
            lines.append(f"| `{sc['what']}` | {sc['count']} | {sc['total_ms']:.1f} | {sc['max_ms']:.1f} |")

    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Update persistent cycle ledger cleanly
    out_root.mkdir(parents=True, exist_ok=True)
    ledger_json = out_root / "cycle_ledger.json"
    ledger = json.loads(ledger_json.read_text(encoding="utf-8")) if ledger_json.exists() else []
    top_culprit = (
        summary["hitches_combined"]["by_culprit"][0]["culprit"]
        if summary["hitches_combined"]["by_culprit"]
        else "none"
    )
    entry = {
        "run_name": summary["run_name"],
        "cycle": summary["cycle"],
        "label": summary["label"],
        "git_head": summary["git_head"],
        "preset": summary["preset"],
        "mode": summary["mode"],
        "stand_avg_fps": steady_stats["avg_fps"],
        "stand_1pct_fps": steady_stats["true_1pct_low_fps"],
        "stand_01pct_fps": steady_stats["true_01pct_low_fps"],
        "stand_worst_ms": steady_stats["worst_ms"],
        "stand_h33": steady_stats["hitches_33ms"],
        "stand_h100": steady_stats["hitches_100ms"],
        "motion_avg_fps": pan_stats["avg_fps"],
        "motion_1pct_fps": pan_stats["true_1pct_low_fps"],
        "motion_01pct_fps": pan_stats["true_01pct_low_fps"],
        "motion_worst_ms": pan_stats["worst_ms"],
        "motion_h33": pan_stats["hitches_33ms"],
        "motion_h100": pan_stats["hitches_100ms"],
        "comb_avg_fps": overall_stats["avg_fps"],
        "comb_1pct_fps": overall_stats["true_1pct_low_fps"],
        "comb_h33": overall_stats["hitches_33ms"],
        "comb_h100": overall_stats["hitches_100ms"],
        "comb_h250": overall_stats["hitches_250ms"],
        "prep_ms": summary["cpu_prep_avg_ms"],
        "ram_peak_mb": summary["ram_private_peak_mb"],
        "top_culprit": top_culprit,
    }
    ledger = [e for e in ledger if e.get("run_name") != entry["run_name"]]
    ledger.append(entry)
    ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    _write_cycle_ledgers(out_root, ledger)

    print("")
    print(f"=== BUTTERCREAM TOUR SUMMARY (tour-v1): {run_dir.name} ===")
    if occluded_count > 0:
        print(f"  WARNING : DXGI_STATUS_OCCLUDED (0x087A0001) detected {occluded_count}x (excluded {total_excluded_fade} fade frames <100 draws)")
    print(
        f"  Gameplay: Overall {overall_stats['avg_fps']:.1f} FPS (Raw {raw_overall_stats['avg_fps']:.1f}, excl {total_excluded_fade} fade) | "
        f"1% Low {overall_stats['true_1pct_low_fps']:.1f} FPS | 0.1% Low {overall_stats['true_01pct_low_fps']:.1f} FPS | p99 {overall_stats['p99_ms']:.1f} ms"
    )
    print(
        f"  Steady  : Avg {steady_stats['avg_fps']:.1f} FPS | 1% Low {steady_stats['true_1pct_low_fps']:.1f} FPS | "
        f"0.1% Low {steady_stats['true_01pct_low_fps']:.1f} FPS | Worst {steady_stats['worst_ms']:.1f} ms"
    )
    print(
        f"  Pan360  : Avg {pan_stats['avg_fps']:.1f} FPS | 1% Low {pan_stats['true_1pct_low_fps']:.1f} FPS | "
        f"0.1% Low {pan_stats['true_01pct_low_fps']:.1f} FPS | Worst {pan_stats['worst_ms']:.1f} ms"
    )
    print(
        f"  Burst   : Avg {burst_stats['avg_fps']:.1f} FPS | 1% Low {burst_stats['true_1pct_low_fps']:.1f} FPS | "
        f"Hook mean/max: {summary['hook_mean_us']}/{summary['hook_max_us']} us"
    )
    if baseline_summary:
        d_comb = summary["deltas"]["combined"]
        d_st = summary["deltas"]["standing"]
        d_pn = summary["deltas"]["motion"]
        print(
            f"  Delta   : vs {summary['baseline_run_name']} -> "
            f"Overall {d_comb['avg_fps']:+.1f} FPS ({d_comb['avg_fps_pct']:+.1f}%), 1% Low {d_comb['true_1pct_low_fps']:+.1f} | "
            f"Steady {d_st['avg_fps']:+.1f} | Pan {d_pn['avg_fps']:+.1f} | "
            f"Prep {summary['deltas']['cpu_prep_avg_ms']:+.2f} ms | VRAM {summary['deltas']['peak_vram_mb']:+.0f} MiB"
        )
    print(f"  Report  : {run_dir / 'report.md'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--baseline-dir", default="")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_root = Path(args.out_root)
    phases = json.loads((run_dir / "phases.json").read_text(encoding="utf-8-sig"))

    # 1. Read exact per-frame CSV
    frames: list[tuple[int, int, int]] = []
    csv_path = run_dir / "frame_times.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    t = int(row.get("unix_ms") or row.get("elapsed_ms") or 0)
                    frames.append((t, int(row["dt_us"]), int(row["draws"])))
                except (KeyError, ValueError):
                    pass

    stand_s = int(phases.get("stand_start_ms", 0))
    stand_e = int(phases.get("stand_end_ms", 0))
    mot_s = int(phases.get("motion_start_ms", 0))
    mot_e = int(phases.get("motion_end_ms", 0))

    stand_frames = [r for r in frames if stand_s <= r[0] <= stand_e]
    motion_frames = [r for r in frames if mot_s <= r[0] <= mot_e]
    combined_frames = [r for r in frames if stand_s <= r[0] <= mot_e]

    # 2. Read process samples CSV
    ram_private: list[float] = []
    ram_ws: list[float] = []
    samples_path = run_dir / "samples.csv"
    if samples_path.exists():
        with samples_path.open("r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                if row.get("phase") in ("stand", "motion", "tour"):
                    try:
                        ram_private.append(float(row["private_mb"]))
                        ram_ws.append(float(row["ws_mb"]))
                    except (KeyError, ValueError):
                        pass

    # 2b. Read optional 1Hz nvidia-smi GPU utilization samples
    gpu_samples: list[tuple[int, float, float, float]] = []
    gpu_path = run_dir / "gpu_samples.csv"
    if gpu_path.exists():
        with gpu_path.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                parts = [p.strip() for p in raw.strip().split(",")]
                if len(parts) < 4:
                    continue
                try:
                    dt = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f")
                    t_ms = int(dt.timestamp() * 1000)
                    gpu_samples.append((t_ms, float(parts[1]), float(parts[2]), float(parts[3])))
                except ValueError:
                    pass

    def gpu_stats_for(lo: int, hi: int) -> dict:
        vals = [g for g in gpu_samples if lo <= g[0] <= hi]
        if not vals:
            return {"samples": 0, "avg_util_pct": 0.0, "med_util_pct": 0.0, "avg_clk_mhz": 0.0, "peak_vram_mb": 0.0}
        utils = sorted(v[1] for v in vals)
        return {
            "samples": len(vals),
            "avg_util_pct": round(sum(utils) / len(utils), 1),
            "med_util_pct": round(utils[len(utils) // 2], 1),
            "avg_clk_mhz": round(sum(v[2] for v in vals) / len(vals), 0),
            "peak_vram_mb": round(max(v[3] for v in vals), 0),
        }

    gpu_stand = gpu_stats_for(stand_s, stand_e)
    gpu_motion = gpu_stats_for(mot_s, mot_e)
    gpu_combined = gpu_stats_for(stand_s, mot_e)
    gpu_cutscene = gpu_stats_for(stand_s, min(stand_e, stand_s + 135_000)) if (stand_e - stand_s) >= 200_000 else None
    gpu_gameplay = gpu_stats_for(stand_s + 145_000, stand_e) if (stand_e - stand_s) >= 200_000 else None

    # 3. Parse buttercreme.log
    host_samples: list[dict] = []
    hitches: list[dict] = []
    slow_calls = collections.defaultdict(lambda: {"count": 0, "total_ms": 0.0, "max_ms": 0.0})
    mid_hitches: list[dict] = []
    error_lines: list[str] = []
    occluded_count = 0

    log_path = run_dir / "buttercreme.log"
    if log_path.exists():
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = ANSI_RE.sub("", raw).strip()
                if not line:
                    continue
                if "0x087A0001" in line or "0x87a0001" in line.lower() or "DXGI_STATUS_OCCLUDED" in line:
                    occluded_count += 1
                if " ERROR " in line and len(error_lines) < 50:
                    error_lines.append(line[:280])
                m = HOST_FPS_RE.search(line)
                if m:
                    draws = int(m.group(9))
                    if draws >= 200:
                        host_samples.append(
                            {
                                "fps": float(m.group(1)),
                                "ms": float(m.group(2)),
                                "prep_ms": float(m.group(3)),
                                "copy_ms": float(m.group(4)),
                                "copy_mb": float(m.group(5)),
                                "gpu_wait_ms": float(m.group(6)),
                                "copyback_ms": float(m.group(7)),
                                "draws": draws,
                                "dropped_pso": int(m.group(10)),
                                "making_pso": int(m.group(11)),
                            }
                        )
                    continue
                mh = HITCH_RE.search(line)
                if mh:
                    t_ms = int(mh.group(2))
                    phase_tag = (
                        "stand"
                        if stand_s <= t_ms <= stand_e
                        else "motion"
                        if mot_s <= t_ms <= mot_e
                        else "boot_or_warmup"
                    )
                    h = {
                        "phase": phase_tag,
                        "frame": int(mh.group(1)),
                        "t_ms": t_ms,
                        "dt_ms": float(mh.group(3)),
                        "draws": int(mh.group(4)),
                        "submits": int(mh.group(5)),
                        "submit_ms": float(mh.group(6)),
                        "present_ms": float(mh.group(7)),
                        "present_copy_ms": float(mh.group(8)),
                        "present_call_ms": float(mh.group(9)),
                        "gap_ms": float(mh.group(10)),
                        "settle_count": int(mh.group(11)),
                        "settle_ms": float(mh.group(12)),
                        "settle_why": mh.group(13),
                        "pso_making": int(mh.group(14)),
                        "pso_waiting": int(mh.group(15)),
                        "stages": parse_kv_ms(mh.group(16)),
                        "waits": parse_kv_ms(mh.group(17)),
                        "other": parse_kv_ms(mh.group(18)),
                    }
                    h["culprit"] = primary_culprit(h)
                    hitches.append(h)
                    continue
                ms = SLOW_CALL_RE.search(line)
                if ms:
                    what = ms.group(1)
                    dur = float(ms.group(2))
                    e = slow_calls[what]
                    e["count"] += 1
                    e["total_ms"] += dur
                    e["max_ms"] = max(e["max_ms"], dur)
                    continue
                mm = MID_HITCH_RE.search(line)
                if mm:
                    mid_hitches.append(
                        {
                            "stalled_ms": int(mm.group(1)),
                            "frame": int(mm.group(2)),
                            "presents": int(mm.group(3)),
                            "pso_making": int(mm.group(4)),
                            "pso_waiting": int(mm.group(5)),
                            "submitting": mm.group(6),
                            "active": mm.group(7),
                        }
                    )

    slow_ranked = sorted(
        (
            {
                "what": k,
                "count": v["count"],
                "total_ms": round(v["total_ms"], 1),
                "max_ms": round(v["max_ms"], 1),
            }
            for k, v in slow_calls.items()
        ),
        key=lambda x: x["total_ms"],
        reverse=True,
    )

    if phases.get("schema") == "tour-v1" or "scenes" in phases:
        return analyze_tour_v1(
            run_dir,
            out_root,
            phases,
            frames,
            ram_private,
            ram_ws,
            gpu_samples,
            host_samples,
            hitches,
            slow_ranked,
            mid_hitches,
            error_lines,
            args.baseline_dir,
            occluded_count=occluded_count,
        )

    stand_stats = compute_frame_stats(stand_frames)
    motion_stats = compute_frame_stats(motion_frames)
    combined_stats = compute_frame_stats(combined_frames)

    in_phase_hitches = [h for h in hitches if h["phase"] in ("stand", "motion")]
    stand_hitches = [h for h in hitches if h["phase"] == "stand"]
    motion_hitches = [h for h in hitches if h["phase"] == "motion"]

    prep_list = [s["prep_ms"] for s in host_samples]
    summary = {
        "run_name": run_dir.name,
        "cycle": phases.get("cycle"),
        "label": phases.get("label"),
        "preset": phases.get("preset"),
        "profile": phases.get("profile"),
        "mode": phases.get("mode"),
        "git_head": phases.get("git_head"),
        "exit_code": phases.get("exit_code"),
        "world_entered_s": phases.get("world_entered_s"),
        "standing": stand_stats,
        "motion": motion_stats,
        "combined": combined_stats,
        "cpu_prep_avg_ms": round(sum(prep_list) / len(prep_list), 2) if prep_list else 0.0,
        "cpu_prep_max_ms": round(max(prep_list), 2) if prep_list else 0.0,
        "dropped_pso_total": sum(s["dropped_pso"] for s in host_samples),
        "ram_private_peak_mb": round(max(ram_private), 1) if ram_private else 0.0,
        "ram_ws_peak_mb": round(max(ram_ws), 1) if ram_ws else 0.0,
        "gpu_standing": gpu_stand,
        "gpu_motion": gpu_motion,
        "gpu_combined": gpu_combined,
        "gpu_cutscene_0_135s": gpu_cutscene,
        "gpu_gameplay_145s_end": gpu_gameplay,
        "hitches_combined": summarize_hitches(in_phase_hitches),
        "hitches_standing": summarize_hitches(stand_hitches),
        "hitches_motion": summarize_hitches(motion_hitches),
        "slow_calls": slow_ranked[:25],
        "mid_hitches": mid_hitches[:25],
        "error_count": len(error_lines),
        "errors_sample": error_lines[:10],
    }

    # Optional delta vs baseline
    baseline_summary = None
    if args.baseline_dir:
        bp = Path(args.baseline_dir) / "summary.json"
        if bp.exists():
            baseline_summary = json.loads(bp.read_text(encoding="utf-8"))

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build markdown report
    lines = [
        f"# BUTTERCREAM BENCHmark Report: `{run_dir.name}`",
        "",
        f"- **Cycle / Label:** `{summary['cycle']}` / `{summary['label']}` (`{summary['git_head']}`)",
        f"- **Preset / Profile / Mode:** `{summary['preset']}` / `{summary['profile']}` / `{summary['mode']}`",
        f"- **World Entered:** `{summary['world_entered_s']}s` | **Exit Code:** `{summary['exit_code']}` | **Errors:** `{summary['error_count']}`",
        f"- **CPU Prep:** avg `{summary['cpu_prep_avg_ms']} ms` (max `{summary['cpu_prep_max_ms']} ms`) | **Peak Private RAM:** `{summary['ram_private_peak_mb']} MB` | **Peak WS:** `{summary['ram_ws_peak_mb']} MB`",
        *(
            [
                f"- **GPU Util (nvidia-smi 1 Hz):** Stand avg `{gpu_stand['avg_util_pct']}%` (med `{gpu_stand['med_util_pct']}%`)"
                + (
                    f" [Cutscene 0-135s: `{gpu_cutscene['avg_util_pct']}%`, Gameplay 145s+: `{gpu_gameplay['avg_util_pct']}%`]"
                    if gpu_cutscene and gpu_gameplay
                    else ""
                )
                + f" | Motion avg `{gpu_motion['avg_util_pct']}%` (med `{gpu_motion['med_util_pct']}%`) | Combined `{gpu_combined['avg_util_pct']}%` | Avg Clock `{gpu_combined['avg_clk_mhz']:.0f} MHz` | Peak VRAM `{gpu_combined['peak_vram_mb']:.0f} MiB`"
            ]
            if gpu_combined["samples"] > 0
            else []
        ),
        "",
        "## Phase Summary (Exact Per-Frame Intervals)",
        "",
        "| Phase | Frames | Avg FPS | Med FPS | Max(p99) FPS | True 1% Low | True 0.1% Low | Gap (Avg-1%) | p95 ms | p99 ms | Worst ms | >=33ms | >=100ms | >=250ms | Avg Draws |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, st in [
        ("Standing (Counselor)", stand_stats),
        ("Motion (Boat RT+360)", motion_stats),
        ("Combined", combined_stats),
    ]:
        lines.append(
            f"| {title} | {st['frames']} | **{st['avg_fps']:.1f}** | {st['med_fps']:.1f} | {st['p99_fast_fps']:.1f} | "
            f"**{st['true_1pct_low_fps']:.1f}** | {st['true_01pct_low_fps']:.1f} | {st['avg_minus_1pct_fps']:.1f} | "
            f"{st['p95_ms']:.1f} | {st['p99_ms']:.1f} | {st['worst_ms']:.1f} | "
            f"{st['hitches_33ms']} | {st['hitches_100ms']} | {st['hitches_250ms']} | {st['avg_draws']:.0f} |"
        )

    if baseline_summary:
        lines += ["", f"## Delta vs Baseline (`{baseline_summary['run_name']}`)", ""]
        for key, label in [("standing", "Standing"), ("motion", "Motion (Boat)"), ("combined", "Combined")]:
            cur = summary[key]
            base = baseline_summary.get(key, {})
            d_avg = cur["avg_fps"] - base.get("avg_fps", 0.0)
            d_1p = cur["true_1pct_low_fps"] - base.get("true_1pct_low_fps", 0.0)
            d_01 = cur["true_01pct_low_fps"] - base.get("true_01pct_low_fps", 0.0)
            d_h33_str = (
                f"{cur['hitches_33ms'] - base['hitches_33ms']:+d}"
                if "hitches_33ms" in base
                else "n/a"
            )
            d_h100 = cur["hitches_100ms"] - base.get("hitches_100ms", 0)
            d_w = cur["worst_ms"] - base.get("worst_ms", 0.0)
            lines.append(
                f"- **{label}:** Avg `{d_avg:+.1f} FPS` | 1% Low `{d_1p:+.1f} FPS` | 0.1% Low `{d_01:+.1f} FPS` | "
                f"Worst `{d_w:+.1f} ms` | >=33ms `{d_h33_str}` | >=100ms `{d_h100:+d}`"
            )

    lines += ["", "## Hitch Attribution by Culprit (Standing + Motion)", ""]
    if summary["hitches_combined"]["by_culprit"]:
        lines += [
            "| Culprit | Hitches | Total Hitch ms | Worst Hitch ms |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in summary["hitches_combined"]["by_culprit"][:15]:
            lines.append(f"| `{row['culprit']}` | {row['count']} | {row['total_ms']:.1f} | {row['max_ms']:.1f} |")
    else:
        lines.append("_Zero hitches above threshold during timed phases!_")

    lines += ["", "## Top 15 Worst Individual Hitches", ""]
    if summary["hitches_combined"]["worst_15"]:
        lines += [
            "| Phase | t_ms | dt_ms | Culprit | submit_ms | present_ms (call) | gap_ms | settle | Top Stages | Top Waits | Other |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- | --- |",
        ]
        for h in summary["hitches_combined"]["worst_15"]:
            st = ",".join(f"{k}={v:.0f}" for k, v in h["stages"][:3]) or "-"
            wt = ",".join(f"{k}={v:.0f}" for k, v in h["waits"][:3]) or "-"
            ot = ",".join(f"{k}={v:.0f}" for k, v in h["other"][:3]) or "-"
            lines.append(
                f"| {h['phase']} | {h['t_ms']} | **{h['dt_ms']:.1f}** | `{h['culprit']}` | "
                f"{h['submit_ms']:.1f} | {h['present_ms']:.1f} ({h['present_call_ms']:.1f}) | {h['gap_ms']:.1f} | "
                f"{h['settle_count']}/{h['settle_ms']:.1f}ms({h['settle_why']}) | `{st}` | `{wt}` | `{ot}` |"
            )

    if slow_ranked:
        lines += ["", "## Slow Calls (All Threads, Entire Run)", ""]
        lines += ["| Operation | Count | Total ms | Max ms |", "| --- | ---: | ---: | ---: |"]
        for row in slow_ranked[:20]:
            lines.append(f"| `{row['what']}` | {row['count']} | {row['total_ms']:.1f} | {row['max_ms']:.1f} |")

    if mid_hitches:
        lines += ["", "## Mid-Hitch Live Snapshots (>=250ms Stall Observer)", ""]
        for m in mid_hitches[:15]:
            lines.append(
                f"- `stalled={m['stalled_ms']}ms` frame={m['frame']} pso={m['pso_making']}/{m['pso_waiting']} "
                f"submitting=`{m['submitting']}` active=`{m['active']}`"
            )

    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Update persistent cycle ledger
    out_root.mkdir(parents=True, exist_ok=True)
    ledger_json = out_root / "cycle_ledger.json"
    ledger = json.loads(ledger_json.read_text(encoding="utf-8")) if ledger_json.exists() else []
    top_culprit = (
        summary["hitches_combined"]["by_culprit"][0]["culprit"]
        if summary["hitches_combined"]["by_culprit"]
        else "none"
    )
    entry = {
        "run_name": summary["run_name"],
        "cycle": summary["cycle"],
        "label": summary["label"],
        "git_head": summary["git_head"],
        "preset": summary["preset"],
        "mode": summary["mode"],
        "stand_avg_fps": stand_stats["avg_fps"],
        "stand_1pct_fps": stand_stats["true_1pct_low_fps"],
        "stand_01pct_fps": stand_stats["true_01pct_low_fps"],
        "stand_worst_ms": stand_stats["worst_ms"],
        "stand_h33": stand_stats["hitches_33ms"],
        "stand_h100": stand_stats["hitches_100ms"],
        "motion_avg_fps": motion_stats["avg_fps"],
        "motion_1pct_fps": motion_stats["true_1pct_low_fps"],
        "motion_01pct_fps": motion_stats["true_01pct_low_fps"],
        "motion_worst_ms": motion_stats["worst_ms"],
        "motion_h33": motion_stats["hitches_33ms"],
        "motion_h100": motion_stats["hitches_100ms"],
        "comb_avg_fps": combined_stats["avg_fps"],
        "comb_1pct_fps": combined_stats["true_1pct_low_fps"],
        "comb_h33": combined_stats["hitches_33ms"],
        "comb_h100": combined_stats["hitches_100ms"],
        "comb_h250": combined_stats["hitches_250ms"],
        "prep_ms": summary["cpu_prep_avg_ms"],
        "ram_peak_mb": summary["ram_private_peak_mb"],
        "top_culprit": top_culprit,
    }
    ledger = [e for e in ledger if e.get("run_name") != entry["run_name"]]
    ledger.append(entry)
    ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    _write_cycle_ledgers(out_root, ledger)

    # Print crisp terminal summary
    print("")
    print(f"=== BUTTERCREAM BENCH SUMMARY: {run_dir.name} ===")
    print(
        f"  Standing : Avg {stand_stats['avg_fps']:.1f} FPS | 1% Low {stand_stats['true_1pct_low_fps']:.1f} FPS | "
        f"0.1% Low {stand_stats['true_01pct_low_fps']:.1f} FPS | Worst {stand_stats['worst_ms']:.1f} ms | "
        f"Hitches >=33/100/250ms: {stand_stats['hitches_33ms']}/{stand_stats['hitches_100ms']}/{stand_stats['hitches_250ms']}"
    )
    print(
        f"  Boat 360 : Avg {motion_stats['avg_fps']:.1f} FPS | 1% Low {motion_stats['true_1pct_low_fps']:.1f} FPS | "
        f"0.1% Low {motion_stats['true_01pct_low_fps']:.1f} FPS | Worst {motion_stats['worst_ms']:.1f} ms | "
        f"Hitches >=33/100/250ms: {motion_stats['hitches_33ms']}/{motion_stats['hitches_100ms']}/{motion_stats['hitches_250ms']}"
    )
    print(
        f"  Combined : Avg {combined_stats['avg_fps']:.1f} FPS | 1% Low {combined_stats['true_1pct_low_fps']:.1f} FPS | "
        f"Gap {combined_stats['avg_minus_1pct_fps']:.1f} FPS | Prep {summary['cpu_prep_avg_ms']:.1f} ms | Top Culprit: {top_culprit}"
    )
    if gpu_combined["samples"] > 0:
        extra = ""
        if gpu_cutscene and gpu_gameplay:
            extra = f" (Cutscene {gpu_cutscene['avg_util_pct']}% / Gameplay {gpu_gameplay['avg_util_pct']}%)"
        print(
            f"  GPU Util : Stand {gpu_stand['avg_util_pct']}%{extra} | Motion {gpu_motion['avg_util_pct']}% | "
            f"Combined {gpu_combined['avg_util_pct']}% | Clock {gpu_combined['avg_clk_mhz']:.0f} MHz | VRAM {gpu_combined['peak_vram_mb']:.0f} MiB"
        )
    print(f"  Report   : {run_dir / 'report.md'}")
    print(f"  Ledger   : {out_root / 'cycle_ledger.md'}")
    return 0


def _write_cycle_ledgers(out_root: Path, ledger: list[dict], recent_limit: int = 20) -> None:
    """Write full Markdown ledger + compact recent-head cycle_ledger.md from cycle_ledger.json."""
    header = [
        "| Cycle | Label | Commit | Preset | Stand Avg | Stand 1% | Stand Worst | Stand >=33/>=100 | Boat Avg | Boat 1% | Boat Worst | Boat >=33/>=100 | Comb Avg | Comb 1% | Comb >=250ms | Prep ms | Top Culprit |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]

    def _fmt_row(e: dict) -> str:
        s_h = f"{e['stand_h33']}" if "stand_h33" in e else f"{e['stand_h50']}(50+)"
        m_h = f"{e['motion_h33']}" if "motion_h33" in e else f"{e['motion_h50']}(50+)"
        return (
            f"| {e['cycle']} | `{e['label']}` | `{e['git_head']}` | `{e['preset']}` | "
            f"{e['stand_avg_fps']:.1f} | **{e['stand_1pct_fps']:.1f}** | {e['stand_worst_ms']:.0f}ms | {s_h}/{e['stand_h100']} | "
            f"{e['motion_avg_fps']:.1f} | **{e['motion_1pct_fps']:.1f}** | {e['motion_worst_ms']:.0f}ms | {m_h}/{e['motion_h100']} | "
            f"{e['comb_avg_fps']:.1f} | **{e['comb_1pct_fps']:.1f}** | {e['comb_h250']} | {e['prep_ms']:.1f} | `{e['top_culprit']}` |"
        )

    full_md = ["# ButterCream Benchmark Cycle Ledger (Full History)", "", *header, *(_fmt_row(e) for e in ledger)]
    (out_root / "cycle_ledger_full.md").write_text("\n".join(full_md) + "\n", encoding="utf-8")

    recent = ledger[-recent_limit:] if recent_limit > 0 else ledger
    omitted = max(0, len(ledger) - len(recent))
    note = (
        f"> Showing latest **{len(recent)}** of **{len(ledger)}** runs ({omitted} older archived in "
        f"`cycle_ledger_full.md` and `cycle_ledger.json`). Never truncate `cycle_ledger.json`."
    )
    short_md = ["# ButterCream Benchmark Cycle Ledger (Recent)", "", note, "", *header, *(_fmt_row(e) for e in recent)]
    (out_root / "cycle_ledger.md").write_text("\n".join(short_md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
