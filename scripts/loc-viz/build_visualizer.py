"""Builds a self-contained ButterCream-branded interactive HTML visualizer
(`index.html`) and a GitHub-README-safe static SVG preview (`loc-chart.svg`)
from `git_history_data.json`.

Zero third-party dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

CAT_META = {
    "rust":       {"label": "Rust",          "color": "#F4C97A"},
    "shaders":    {"label": "Shaders",       "color": "#F06E9C"},
    "scripts":    {"label": "Scripts",       "color": "#6EE7A8"},
    "python":     {"label": "Python",        "color": "#FFDE9E"},
    "cpp":        {"label": "C / C++",       "color": "#C84B7A"},
    "web":        {"label": "Web / SVG",     "color": "#F5B942"},
    "config":     {"label": "Config / Lock", "color": "#A67C5E"},
    "docs":       {"label": "Docs / Text",   "color": "#CBB9A6"},
    "other_text": {"label": "Other Text",    "color": "#785641"},
    "binary":     {"label": "Binary Assets", "color": "#F26D7D"},
}

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ButterCream Git Growth Visualizer — LOC, Files &amp; Size</title>
<meta name="description" content="Exact per-commit LOC, file count, and repository size history for ButterCream and ButterCream-Launcher." />
<style>
  :root {
    --bg: #120E0C;
    --bg-elev: #1B1512;
    --surface: #261E19;
    --surface-hover: #342922;
    --card-sel: #30241D;
    --btn-pri: #402E23;
    --border: #3E3129;
    --border-strong: #665142;
    --fg: #FFF5E4;
    --fg-muted: #CBB9A6;
    --fg-subtle: #8C7868;
    --accent: #F4C97A;
    --accent-bright: #FFDE9E;
    --accent-2: #F06E9C;
    --accent-2-deep: #C84B7A;
    --accent-fg: #1A110C;
    --ok: #6EE7A8;
    --warn: #F5B942;
    --danger: #F26D7D;
    --radius: 12px;
    --radius-sm: 8px;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    background: var(--bg);
    color: var(--fg);
    font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 13.5px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }

  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }

  .top-stripe {
    height: 3px;
    width: 100%;
    background: linear-gradient(90deg, var(--accent) 0%, var(--accent-2) 100%);
  }

  .wrap {
    max-width: 1520px;
    margin: 0 auto;
    padding: 18px 24px 36px;
  }

  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 14px 18px;
    background: var(--bg-elev);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius);
    margin-bottom: 16px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 14px;
    min-width: 280px;
  }
  .brand svg {
    width: 48px;
    height: 48px;
    flex: 0 0 48px;
    display: block;
  }
  .brand h1 {
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--fg);
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .brand .badge {
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--accent);
    color: var(--accent-fg);
  }
  .brand .sub {
    color: var(--fg-muted);
    font-size: 12px;
    margin-top: 2px;
  }

  .repo-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .repo-btn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 8px 13px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--fg-muted);
    font-weight: 600;
    font-size: 12.5px;
    cursor: pointer;
    transition: background 0.14s, border-color 0.14s, color 0.14s;
  }
  .repo-btn:hover {
    background: var(--surface-hover);
    color: var(--fg);
    border-color: var(--border-strong);
  }
  .repo-btn.active {
    background: var(--accent);
    color: var(--accent-fg);
    border-color: var(--accent-bright);
  }
  .repo-btn .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex: 0 0 8px;
  }
  .repo-btn.active .dot {
    box-shadow: 0 0 0 1.5px rgba(26, 17, 12, 0.55);
  }
  .repo-btn .cnt {
    font-size: 11px;
    opacity: 0.78;
    font-weight: 500;
  }

  .kpis {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  @media (max-width: 1220px) { .kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  @media (max-width: 680px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }

  .kpi {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 13px 14px 12px;
    position: relative;
    overflow: hidden;
  }
  .kpi::before {
    content: "";
    position: absolute;
    left: 0; top: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), transparent 85%);
    opacity: 0.55;
  }
  .kpi.rose::before { background: linear-gradient(90deg, var(--accent-2), transparent 85%); }
  .kpi.mint::before { background: linear-gradient(90deg, var(--ok), transparent 85%); }
  .kpi .lbl {
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--fg-subtle);
    font-weight: 700;
    margin-bottom: 4px;
  }
  .kpi .val {
    font-size: 23px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--fg);
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
  }
  .kpi .val.gold { color: var(--accent); }
  .kpi .val.rose { color: var(--accent-2); }
  .kpi .val.mint { color: var(--ok); }
  .kpi .sub {
    margin-top: 4px;
    font-size: 11.5px;
    color: var(--fg-muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .panel {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 15px 17px 14px;
    margin-bottom: 16px;
  }
  .panel-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 11px;
  }
  .panel-title {
    font-size: 14.5px;
    font-weight: 700;
    color: var(--fg);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .panel-title .bar {
    width: 3px;
    height: 14px;
    border-radius: 2px;
    background: linear-gradient(180deg, var(--accent), var(--accent-2));
    display: inline-block;
  }
  .panel-desc {
    font-size: 11.5px;
    color: var(--fg-subtle);
    font-weight: 500;
  }

  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .seg {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 2px;
    gap: 2px;
  }
  .seg button {
    border: none;
    background: transparent;
    color: var(--fg-muted);
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 6px;
    cursor: pointer;
    transition: background 0.12s, color 0.12s;
    white-space: nowrap;
  }
  .seg button:hover { color: var(--fg); background: var(--surface); }
  .seg button.active {
    background: var(--accent);
    color: var(--accent-fg);
  }
  .pill-toggle {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--fg-muted);
    font-size: 11.5px;
    font-weight: 600;
    padding: 6px 10px;
    border-radius: var(--radius-sm);
    cursor: pointer;
    transition: all 0.12s;
  }
  .pill-toggle:hover { border-color: var(--border-strong); color: var(--fg); }
  .pill-toggle.active {
    background: var(--btn-pri);
    border-color: var(--accent);
    color: var(--accent);
  }
  .pill-toggle.rose.active {
    border-color: var(--accent-2);
    color: var(--accent-2);
  }

  .chart-wrap {
    position: relative;
    width: 100%;
    height: 390px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .chart-wrap canvas {
    display: block;
    width: 100%;
    height: 100%;
    cursor: crosshair;
  }

  .tooltip {
    position: absolute;
    pointer-events: none;
    z-index: 30;
    min-width: 245px;
    max-width: 340px;
    background: rgba(27, 21, 18, 0.96);
    border: 1px solid var(--accent);
    border-radius: 10px;
    padding: 10px 12px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    display: none;
    font-size: 12px;
  }
  .tooltip .tt-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 3px;
  }
  .tooltip .tt-date { font-weight: 700; color: var(--accent); }
  .tooltip .tt-sha {
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 11px;
    color: var(--fg-muted);
    background: var(--surface);
    padding: 1px 5px;
    border-radius: 4px;
  }
  .tooltip .tt-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin: 4px 0 5px;
  }
  .tag-chip {
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 999px;
    background: var(--accent-2);
    color: var(--accent-fg);
  }
  .tooltip .tt-msg {
    color: var(--fg);
    margin-bottom: 7px;
    line-height: 1.3;
    border-bottom: 1px solid var(--border);
    padding-bottom: 6px;
    word-break: break-word;
  }
  .tooltip .tt-grid {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 2px 12px;
    font-variant-numeric: tabular-nums;
  }
  .tooltip .tt-k { color: var(--fg-muted); display: flex; align-items: center; gap: 6px; }
  .tooltip .tt-v { text-align: right; color: var(--fg); font-weight: 600; }
  .tooltip .tt-sw {
    width: 8px; height: 8px; border-radius: 2px; display: inline-block; flex: 0 0 8px;
  }
  .delta-pos { color: var(--ok) !important; }
  .delta-neg { color: var(--danger) !important; }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 10px;
    margin-top: 10px;
    align-items: center;
  }
  .leg-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 8px;
    border-radius: 6px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--fg-muted);
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    user-select: none;
    transition: all 0.12s;
  }
  .leg-item:hover { border-color: var(--border-strong); color: var(--fg); }
  .leg-item.off { opacity: 0.36; text-decoration: line-through; }
  .leg-item.solo { border-color: var(--accent); color: var(--fg); background: var(--card-sel); }
  .leg-sw { width: 10px; height: 10px; border-radius: 3px; flex: 0 0 10px; }
  .leg-hint { font-size: 11px; color: var(--fg-subtle); margin-left: auto; }

  .multiples {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
  }
  @media (max-width: 1020px) { .multiples { grid-template-columns: 1fr; } }
  .mini-card {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 13px 14px 10px;
  }
  .mini-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 8px;
  }
  .mini-title { font-size: 12.5px; font-weight: 700; color: var(--fg-muted); }
  .mini-val { font-size: 17px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .mini-delta { font-size: 11px; font-weight: 600; margin-left: 6px; font-variant-numeric: tabular-nums; }
  .mini-wrap {
    width: 100%;
    height: 155px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }
  .mini-wrap canvas { display: block; width: 100%; height: 100%; }

  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 1080px) { .grid-2 { grid-template-columns: 1fr; } }

  .comp-bar {
    height: 18px;
    border-radius: 6px;
    overflow: hidden;
    display: flex;
    background: var(--bg);
    border: 1px solid var(--border);
    margin-bottom: 12px;
  }
  .comp-seg { height: 100%; transition: width 0.2s ease; }

  .tbl-scroll { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }
  th {
    text-align: left;
    color: var(--fg-subtle);
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 6px 8px;
    border-bottom: 1px solid var(--border-strong);
    font-weight: 700;
  }
  th.r, td.r { text-align: right; }
  td {
    padding: 6px 8px;
    border-bottom: 1px solid rgba(62, 49, 41, 0.55);
    color: var(--fg);
    vertical-align: middle;
  }
  tr:last-child td { border-bottom: none; }
  tr.clickable:hover td { background: var(--surface-hover); cursor: pointer; }
  .mono { font-family: "Cascadia Code", Consolas, monospace; font-size: 11.2px; }
  .muted { color: var(--fg-muted); }
  .subtle { color: var(--fg-subtle); }
  .hbar-wrap { display: flex; align-items: center; gap: 8px; }
  .hbar-bg {
    flex: 1 1 80px;
    height: 7px;
    background: var(--bg);
    border-radius: 4px;
    overflow: hidden;
    min-width: 55px;
  }
  .hbar-fill { height: 100%; border-radius: 4px; }
  .ellipsis {
    max-width: 340px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  footer {
    color: var(--fg-subtle);
    font-size: 11.5px;
    padding: 12px 4px 0;
    border-top: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 10px;
  }
  footer strong { color: var(--fg-muted); }

  .pin-bar {
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: var(--card-sel);
    border: 1px solid var(--accent);
    border-radius: 8px;
    padding: 7px 12px;
    margin-top: 9px;
    font-size: 12px;
  }
  .pin-bar.show { display: flex; }
  .pin-bar button {
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--fg);
    border-radius: 6px;
    padding: 3px 9px;
    cursor: pointer;
    font-size: 11px;
    font-weight: 600;
  }
  .pin-bar button:hover { border-color: var(--accent); color: var(--accent); }
</style>
</head>
<body>
<div class="top-stripe"></div>
<div class="wrap">
  <header>
    <div class="brand">
      __CUPCAKE_SVG__
      <div>
        <h1>ButterCream Git Growth Visualizer <span class="badge">Exact Tree Scan</span></h1>
        <div class="sub" id="headerSub">Exact per-commit LOC, file count &amp; size history</div>
      </div>
    </div>
    <div class="repo-tabs" id="repoTabs"></div>
  </header>

  <section class="kpis" id="kpiGrid"></section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="panel-title"><span class="bar"></span><span id="mainChartTitle">Growth Timeline</span></div>
        <div class="panel-desc" id="mainChartDesc">Hover to inspect exact commit or daily snapshot; click a notable commit row below to pin it.</div>
      </div>
      <div class="controls">
        <div class="seg" id="metricTabs">
          <button data-metric="loc">LOC</button>
          <button data-metric="files">Files</button>
          <button data-metric="bytes">Size</button>
          <button data-metric="churn">Daily Churn</button>
        </div>
        <div class="seg" id="locKindTabs">
          <button data-kind="lines" title="All lines across text files">All Text</button>
          <button data-kind="src" title="Rust + Shaders + Scripts + Python + C/C++ + Web/UI">Source Only</button>
          <button data-kind="nb" title="Non-blank lines across text files">Non-Blank</button>
        </div>
        <div class="seg" id="modeTabs"></div>
        <div class="seg" id="axisTabs">
          <button data-axis="time">Calendar Time</button>
          <button data-axis="index">Commit Order</button>
        </div>
        <div class="seg" id="rangeTabs">
          <button data-range="all">All</button>
          <button data-range="14d">14d</button>
          <button data-range="7d">7d</button>
          <button data-range="48h">48h</button>
        </div>
        <button class="pill-toggle rose" id="btnTags">Tags</button>
        <button class="pill-toggle" id="btnLog">Log Scale</button>
      </div>
    </div>
    <div class="chart-wrap" id="mainChartWrap">
      <canvas id="mainChart"></canvas>
      <div class="tooltip" id="tooltip"></div>
    </div>
    <div class="pin-bar" id="pinBar">
      <span id="pinText"></span>
      <button id="pinClear">Clear Pin</button>
    </div>
    <div class="legend" id="mainLegend"></div>
  </section>

  <section class="multiples">
    <div class="mini-card">
      <div class="mini-top">
        <span class="mini-title">Lines of Code</span>
        <div><span class="mini-val" style="color:var(--accent)" id="miniLocVal">—</span><span class="mini-delta" id="miniLocDelta"></span></div>
      </div>
      <div class="mini-wrap"><canvas id="miniLoc"></canvas></div>
    </div>
    <div class="mini-card">
      <div class="mini-top">
        <span class="mini-title">Tracked File Count</span>
        <div><span class="mini-val" style="color:var(--accent-2)" id="miniFilesVal">—</span><span class="mini-delta" id="miniFilesDelta"></span></div>
      </div>
      <div class="mini-wrap"><canvas id="miniFiles"></canvas></div>
    </div>
    <div class="mini-card">
      <div class="mini-top">
        <span class="mini-title">Tracked Repository Size</span>
        <div><span class="mini-val" style="color:var(--ok)" id="miniBytesVal">—</span><span class="mini-delta" id="miniBytesDelta"></span></div>
      </div>
      <div class="mini-wrap"><canvas id="miniBytes"></canvas></div>
    </div>
  </section>

  <section class="grid-2">
    <div class="panel" style="margin-bottom:0">
      <div class="panel-head">
        <div>
          <div class="panel-title"><span class="bar"></span><span id="compTitle">Composition at HEAD</span></div>
          <div class="panel-desc" id="compDesc">Exact line, file, and byte share across categories</div>
        </div>
      </div>
      <div class="comp-bar" id="compBar"></div>
      <div class="tbl-scroll" id="compTableWrap"></div>
    </div>

    <div class="panel" style="margin-bottom:0">
      <div class="panel-head">
        <div>
          <div class="panel-title"><span class="bar"></span><span id="hotTitle">Hotspots at HEAD</span></div>
          <div class="panel-desc" id="hotDesc">Where the lines, files, and megabytes actually live</div>
        </div>
        <div class="seg" id="hotTabs">
          <button data-hot="dirs">Directories</button>
          <button data-hot="text">Largest Code</button>
          <button data-hot="bin">Largest Binaries</button>
        </div>
      </div>
      <div class="tbl-scroll" id="hotTableWrap"></div>
    </div>
  </section>

  <section class="panel" style="margin-top:16px">
    <div class="panel-head">
      <div>
        <div class="panel-title"><span class="bar"></span><span id="jumpsTitle">Notable Commits &amp; Inflection Points</span></div>
        <div class="panel-desc" id="jumpsDesc">Biggest single-commit jumps along first-parent history (excludes initial commit baseline)</div>
      </div>
      <div class="seg" id="jumpTabs">
        <button data-jump="loc">Top LOC Gains</button>
        <button data-jump="files">Top File Adds</button>
        <button data-jump="bytes">Top Size Jumps</button>
        <button data-jump="drops">Biggest Cleanups</button>
      </div>
    </div>
    <div class="tbl-scroll" id="jumpTableWrap"></div>
  </section>

  <footer>
    <div><strong>Methodology:</strong> Exact per-commit snapshots via <code>git cat-file --batch</code> tree walks along <code>--first-parent</code> of HEAD using committer timestamps (monotonic timeline). Excludes gitignored/untracked files.</div>
    <div id="footerMeta"><a href="https://github.com/edwardteach247/ButterCream">ButterCream</a> &bull; <a href="https://github.com/edwardteach247/ButterCream-Launcher">ButterCream-Launcher</a> &bull; <a href="git_history_data.json">Raw JSON</a> &bull; <a href="loc-chart.svg">SVG Preview</a></div>
  </footer>
</div>

<script>
const DATA = __DATA_JSON__;

const CAT_META = {
  rust:       { label: "Rust",          color: "#F4C97A" },
  shaders:    { label: "Shaders",       color: "#F06E9C" },
  scripts:    { label: "Scripts",       color: "#6EE7A8" },
  python:     { label: "Python",        color: "#FFDE9E" },
  cpp:        { label: "C / C++",       color: "#C84B7A" },
  web:        { label: "Web / SVG",     color: "#F5B942" },
  config:     { label: "Config / Lock", color: "#A67C5E" },
  docs:       { label: "Docs / Text",   color: "#CBB9A6" },
  other_text: { label: "Other Text",    color: "#785641" },
  binary:     { label: "Binary Assets", color: "#F26D7D" },
};

const REPO_MAP = {};
DATA.repos.forEach(r => REPO_MAP[r.id] = r);

const qp = new URLSearchParams(location.search);
const defaultRepo = qp.get("repo") || (DATA.repos.length > 1 ? "all" : DATA.repos[0].id);
const state = {
  repo: defaultRepo,
  metric: qp.get("metric") || "loc",
  locKind: qp.get("kind") || "lines",
  mode: qp.get("mode") || "stacked",
  axis: qp.get("axis") || "time",
  range: qp.get("range") || "all",
  showTags: qp.get("tags") !== "0",
  logScale: qp.get("log") === "1",
  hotTab: qp.get("hot") || "dirs",
  jumpTab: qp.get("jump") || "loc",
  hiddenCats: new Set(),
  soloCat: null,
  hoverIdx: -1,
  pinnedSha: null,
};

if (!["all", ...DATA.repos.map(r => r.id)].includes(state.repo)) state.repo = DATA.repos[0].id;
if (state.repo === "all" && state.mode === "total") state.mode = "overlay";

const fmtInt = n => Math.round(n).toLocaleString("en-US");
function fmtCompact(n) {
  const a = Math.abs(n);
  if (a >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (a >= 1e3) return (n / 1e3).toFixed(a >= 1e5 ? 0 : 1) + "k";
  return Math.round(n).toString();
}
function fmtBytes(b) {
  const a = Math.abs(b);
  if (a >= 1024 * 1024) return (b / (1024 * 1024)).toFixed(2) + " MiB";
  if (a >= 1024) return (b / 1024).toFixed(a >= 100 * 1024 ? 0 : 1) + " KiB";
  return Math.round(b) + " B";
}
function fmtBytesShort(b) {
  if (b >= 1024 * 1024) return (b / (1024 * 1024)).toFixed(1) + "M";
  if (b >= 1024) return (b / 1024).toFixed(0) + "K";
  return Math.round(b) + "B";
}
function fmtDelta(n, fn = fmtInt) {
  const s = fn(Math.abs(n));
  if (n > 0) return "+" + s;
  if (n < 0) return "−" + s;
  return "0";
}
function fmtShortDate(isoOrDay) {
  const m = /^(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):(\d{2}))?/.exec(isoOrDay || "");
  if (!m) return isoOrDay;
  const months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  const mo = months[parseInt(m[2], 10) - 1] || m[2];
  const d = parseInt(m[3], 10);
  return m[4] ? `${mo} ${d} ${m[4]}:${m[5]}` : `${mo} ${d}`;
}
function fmtAxisDate(tsMs, spanMs) {
  const dt = new Date(tsMs);
  const months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  const mo = months[dt.getMonth()];
  const d = dt.getDate();
  if (spanMs <= 3 * 86400 * 1000) {
    const hh = String(dt.getHours()).padStart(2, "0");
    return `${mo} ${d} ${hh}:00`;
  }
  return `${mo} ${d}`;
}
function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function activeCatIndices() {
  if (state.soloCat !== null) return [state.soloCat];
  const idxs = [];
  DATA.categories.forEach((c, i) => {
    if (state.hiddenCats.has(c)) return;
    if (state.metric === "loc" && c === "binary") return;
    if (state.metric === "loc" && state.locKind === "src" && !DATA.source_categories.includes(c)) return;
    idxs.push(i);
  });
  return idxs;
}

function getFilteredCombinedDaily() {
  const arr = DATA.combined_daily;
  if (!arr.length || state.range === "all") return arr;
  const endTs = Date.parse(arr[arr.length - 1].day + "T23:59:59Z");
  const dur = state.range === "48h" ? 2 : state.range === "7d" ? 7 : 14;
  const filtered = arr.filter(d => Date.parse(d.day + "T23:59:59Z") >= endTs - dur * 86400 * 1000);
  return filtered.length >= 2 ? filtered : arr.slice(-2);
}

function getFilteredRepoPoints(repoId) {
  const pts = REPO_MAP[repoId].points;
  if (!pts.length || state.range === "all") return pts;
  const endTs = pts[pts.length - 1].ts;
  const durSec = state.range === "48h" ? 2 * 86400 : state.range === "7d" ? 7 * 86400 : 14 * 86400;
  const filtered = pts.filter(p => p.ts >= endTs - durSec);
  return filtered.length >= 2 ? filtered : pts.slice(-2);
}

function getFilteredRepoDaily(repoId) {
  const arr = REPO_MAP[repoId].daily;
  if (!arr.length || state.range === "all") return arr;
  const endTs = Date.parse(arr[arr.length - 1].day + "T23:59:59Z");
  const dur = state.range === "48h" ? 2 : state.range === "7d" ? 7 : 14;
  const filtered = arr.filter(d => Date.parse(d.day + "T23:59:59Z") >= endTs - dur * 86400 * 1000);
  return filtered.length >= 2 ? filtered : arr.slice(-2);
}

function pointMetricVal(pt, metric, kind) {
  if (metric === "files") return pt.files;
  if (metric === "bytes") return pt.bytes;
  if (kind === "src") return pt.src;
  if (kind === "nb") return pt.nb;
  return pt.lines;
}

function pointCatVal(pt, catIdx, metric) {
  if (metric === "files") return pt.cf[catIdx];
  if (metric === "bytes") return pt.cb[catIdx];
  return pt.cl[catIdx];
}

function formatMetric(v, metric = state.metric, compact = false) {
  if (metric === "bytes") return compact ? fmtBytesShort(v) : fmtBytes(v);
  return compact ? fmtCompact(v) : fmtInt(v);
}

function niceLinearScale(maxVal, targetTicks = 5, isBytes = false) {
  if (maxVal <= 0) return { min: 0, max: 10, ticks: [0, 5, 10] };
  const unit = isBytes ? (maxVal >= 1048576 ? 1048576 : 1024) : 1;
  const scaledMax = maxVal / unit;
  const rawStep = scaledMax / targetTicks;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step;
  if (norm <= 1) step = 1 * mag;
  else if (norm <= 2) step = 2 * mag;
  else if (norm <= 2.5) step = 2.5 * mag;
  else if (norm <= 5) step = 5 * mag;
  else step = 10 * mag;
  const top = Math.ceil(scaledMax / step) * step;
  const ticks = [];
  for (let v = 0; v <= top + step * 0.001; v += step) ticks.push(v * unit);
  return { min: 0, max: top * unit, ticks };
}

function niceLogScale(minPos, maxVal) {
  const lo = Math.max(0, Math.floor(Math.log10(Math.max(1, minPos))));
  const hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max(10, maxVal))));
  const ticks = [];
  for (let e = lo; e <= hi; e++) ticks.push(Math.pow(10, e));
  return { min: Math.pow(10, lo), max: Math.pow(10, hi), ticks, isLog: true };
}

function prepCanvas(canvas) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(200, Math.floor(rect.width));
  const h = Math.max(120, Math.floor(rect.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function renderHeader() {
  const totalFp = DATA.repos.reduce((s, r) => s + r.first_parent_commits, 0);
  const totalHead = DATA.repos.reduce((s, r) => s + r.total_head_commits, 0);
  document.getElementById("headerSub").textContent =
    `Exact snapshot scan across ${DATA.repos.length} public repo${DATA.repos.length === 1 ? "" : "s"} (${fmtInt(totalFp)} first-parent commits, ${fmtInt(totalHead)} total HEAD commits) · Updated ${fmtShortDate(DATA.generated_at)} UTC`;

  const tabs = document.getElementById("repoTabs");
  const totalFiles = DATA.repos.reduce((s, r) => s + r.points.at(-1).files, 0);
  const items = [];
  if (DATA.repos.length > 1) {
    items.push({ id: "all", name: `All ${DATA.repos.length} Repos`, color: "#FFDE9E", cnt: `${fmtInt(totalFiles)} files` });
  }
  DATA.repos.forEach(r => items.push({ id: r.id, name: r.name, color: r.accent, cnt: `${r.branch} · ${fmtInt(r.first_parent_commits)}` }));

  tabs.innerHTML = items.map(it =>
    `<button class="repo-btn ${state.repo === it.id ? "active" : ""}" data-repo="${it.id}">` +
    `<span class="dot" style="background:${it.color}"></span>` +
    `<span>${esc(it.name)}</span><span class="cnt">${esc(it.cnt)}</span></button>`
  ).join("");
  tabs.querySelectorAll(".repo-btn").forEach(btn => {
    btn.onclick = () => {
      state.repo = btn.dataset.repo;
      state.hoverIdx = -1;
      state.pinnedSha = null;
      state.soloCat = null;
      if (state.repo === "all" && state.mode === "total") state.mode = "stacked";
      if (state.repo !== "all" && state.mode === "overlay") state.mode = "stacked";
      renderAll();
    };
  });
}

function renderKPIs() {
  const grid = document.getElementById("kpiGrid");
  let locNow, srcNow, nbNow, locStart, filesNow, txtFiles, binFiles, filesStart, bytesNow, txtBytes, binBytes, bytesStart;
  let fpCommits, allCommits, peakDay, peakCommits;

  if (state.repo === "all") {
    const cd = DATA.combined_daily;
    const first = cd[0], last = cd[cd.length - 1];
    locNow = last.lines; srcNow = last.src;
    nbNow = DATA.repos.reduce((s, r) => s + r.points.at(-1).nb, 0);
    locStart = first.lines;
    filesNow = last.files;
    txtFiles = DATA.repos.reduce((s, r) => s + r.points.at(-1).files_txt, 0);
    binFiles = DATA.repos.reduce((s, r) => s + r.points.at(-1).files_bin, 0);
    filesStart = first.files;
    bytesNow = last.bytes;
    txtBytes = DATA.repos.reduce((s, r) => s + r.points.at(-1).bytes_txt, 0);
    binBytes = DATA.repos.reduce((s, r) => s + r.points.at(-1).bytes_bin, 0);
    bytesStart = first.bytes;
    fpCommits = DATA.repos.reduce((s, r) => s + r.first_parent_commits, 0);
    allCommits = DATA.repos.reduce((s, r) => s + r.total_head_commits, 0);
    const pk = cd.reduce((b, d) => d.commits > b.commits ? d : b, cd[0]);
    peakDay = fmtShortDate(pk.day); peakCommits = pk.commits;
  } else {
    const r = REPO_MAP[state.repo];
    const first = r.points[0], last = r.points.at(-1);
    locNow = last.lines; srcNow = last.src; nbNow = last.nb; locStart = first.lines;
    filesNow = last.files; txtFiles = last.files_txt; binFiles = last.files_bin; filesStart = first.files;
    bytesNow = last.bytes; txtBytes = last.bytes_txt; binBytes = last.bytes_bin; bytesStart = first.bytes;
    fpCommits = r.first_parent_commits; allCommits = r.total_head_commits;
    const pk = r.daily.reduce((b, d) => d.commits > b.commits ? d : b, r.daily[0]);
    peakDay = fmtShortDate(pk.day); peakCommits = pk.commits;
  }

  const mult = locStart > 0 ? (locNow / locStart).toFixed(2) + "×" : "—";
  const fMult = filesStart > 0 ? (filesNow / filesStart).toFixed(2) + "×" : "—";
  const bMult = bytesStart > 0 ? (bytesNow / bytesStart).toFixed(2) + "×" : "—";

  const cards = [
    { cls: "",     lbl: "Tracked LOC (HEAD)", val: fmtInt(locNow), vcls: "gold", sub: `${fmtInt(srcNow)} source · ${fmtInt(nbNow)} non-blank` },
    { cls: "rose", lbl: "Tracked Files",      val: fmtInt(filesNow), vcls: "rose", sub: `${fmtInt(txtFiles)} text · ${fmtInt(binFiles)} binary` },
    { cls: "mint", lbl: "Tracked Size",       val: fmtBytes(bytesNow), vcls: "mint", sub: `${fmtBytes(txtBytes)} text · ${fmtBytes(binBytes)} bin` },
    { cls: "",     lbl: "LOC Growth (Start→Now)", val: mult, vcls: "", sub: `${fmtCompact(locStart)} → ${fmtCompact(locNow)} (${fmtDelta(locNow - locStart, fmtCompact)})` },
    { cls: "rose", lbl: "Files / Size Growth", val: `${fMult} / ${bMult}`, vcls: "", sub: `${fmtInt(filesStart)}→${fmtInt(filesNow)} f · ${fmtBytesShort(bytesStart)}→${fmtBytesShort(bytesNow)}` },
    { cls: "mint", lbl: "Commits & Peak Day", val: fmtInt(fpCommits), vcls: "", sub: `${fmtInt(allCommits)} total · Peak ${peakDay} (${peakCommits})` },
  ];
  grid.innerHTML = cards.map(c =>
    `<div class="kpi ${c.cls}"><div class="lbl">${c.lbl}</div><div class="val ${c.vcls}">${c.val}</div><div class="sub" title="${esc(c.sub)}">${esc(c.sub)}</div></div>`
  ).join("");
}

function renderControls() {
  document.querySelectorAll("#metricTabs button").forEach(b => {
    b.classList.toggle("active", b.dataset.metric === state.metric);
    b.onclick = () => { state.metric = b.dataset.metric; state.hoverIdx = -1; renderAll(); };
  });

  const locKindEl = document.getElementById("locKindTabs");
  locKindEl.style.display = state.metric === "loc" ? "inline-flex" : "none";
  if (state.repo === "all" && state.locKind === "nb") state.locKind = "lines";
  locKindEl.querySelectorAll("button").forEach(b => {
    const dis = state.repo === "all" && b.dataset.kind === "nb";
    b.disabled = dis;
    b.style.opacity = dis ? "0.35" : "";
    b.classList.toggle("active", b.dataset.kind === state.locKind);
    b.onclick = () => {
      if (dis) return;
      state.locKind = b.dataset.kind;
      if (state.repo !== "all" && state.locKind === "nb") state.mode = "total";
      renderMainSection();
    };
  });

  const modeEl = document.getElementById("modeTabs");
  if (state.metric === "churn") {
    modeEl.style.display = "none";
  } else {
    modeEl.style.display = "inline-flex";
    const opts = state.repo === "all"
      ? [["stacked","Stacked Repos"],["overlay","Overlay Lines"]]
      : (state.metric === "loc" && state.locKind === "nb"
          ? [["total","Total Line"]]
          : [["stacked","By Category"],["total","Total Line"]]);
    if (!opts.some(o => o[0] === state.mode)) state.mode = opts[0][0];
    modeEl.innerHTML = opts.map(([k, l]) =>
      `<button data-mode="${k}" class="${state.mode === k ? "active" : ""}">${l}</button>`
    ).join("");
    modeEl.querySelectorAll("button").forEach(b => {
      b.onclick = () => { state.mode = b.dataset.mode; renderMainSection(); };
    });
  }

  const axisEl = document.getElementById("axisTabs");
  axisEl.style.display = (state.repo !== "all" && state.metric !== "churn") ? "inline-flex" : "none";
  axisEl.querySelectorAll("button").forEach(b => {
    b.classList.toggle("active", b.dataset.axis === state.axis);
    b.onclick = () => { state.axis = b.dataset.axis; renderMainSection(); };
  });

  document.querySelectorAll("#rangeTabs button").forEach(b => {
    b.classList.toggle("active", b.dataset.range === state.range);
    b.onclick = () => { state.range = b.dataset.range; state.hoverIdx = -1; renderMainSection(); renderMiniCharts(); };
  });

  const btnTags = document.getElementById("btnTags");
  btnTags.style.display = (state.repo !== "all" && state.metric !== "churn") ? "inline-block" : "none";
  btnTags.classList.toggle("active", state.showTags);
  btnTags.onclick = () => { state.showTags = !state.showTags; renderMainSection(); };

  const btnLog = document.getElementById("btnLog");
  const logAllowed = (state.metric !== "churn") && (state.mode === "overlay" || state.mode === "total");
  btnLog.style.display = logAllowed ? "inline-block" : "none";
  btnLog.classList.toggle("active", state.logScale && logAllowed);
  btnLog.onclick = () => { state.logScale = !state.logScale; renderMainSection(); };
}

let lastPlot = null;

function renderMainSection() {
  renderControls();
  const titleEl = document.getElementById("mainChartTitle");
  const descEl = document.getElementById("mainChartDesc");
  const metricLabel = {
    loc: state.locKind === "src" ? "Source Code Lines" : state.locKind === "nb" ? "Non-Blank Lines" : "Total Text Lines (LOC)",
    files: "Tracked File Count",
    bytes: "Tracked Repository Size",
    churn: "Daily Line Churn (+Added / −Deleted)",
  }[state.metric];

  if (state.repo === "all") {
    titleEl.textContent = `All ${DATA.repos.length} Repos — ${metricLabel}`;
    descEl.textContent = `Combined end-of-day snapshots across ${DATA.repos.map(r => `${r.name} (${r.branch})`).join(" and ")}.`;
  } else {
    const r = REPO_MAP[state.repo];
    titleEl.textContent = `${r.name} (${r.branch}) — ${metricLabel}`;
    descEl.textContent = state.metric === "churn"
      ? "First-parent insertions (mint) and deletions (cherry) grouped by calendar day."
      : `${r.first_parent_commits} first-parent commits (${r.description}). Switch between By Category and Total Line or toggle Tags.`;
  }

  renderMainChart();
  renderLegend();
  updatePinBar();
}

function updatePinBar() {
  const bar = document.getElementById("pinBar");
  if (!state.pinnedSha || state.repo === "all") {
    bar.classList.remove("show");
    return;
  }
  const r = REPO_MAP[state.repo];
  const pt = r.points.find(p => p.sha === state.pinnedSha);
  if (!pt) { bar.classList.remove("show"); return; }
  const prev = pt.i > 0 ? r.points[pt.i - 1] : null;
  const dLoc = prev ? pt.lines - prev.lines : 0;
  const dFiles = prev ? pt.files - prev.files : 0;
  const dBytes = prev ? pt.bytes - prev.bytes : 0;
  document.getElementById("pinText").innerHTML =
    `Pinned <span class="mono" style="color:var(--accent)">${esc(pt.sha)}</span> (${fmtShortDate(pt.iso)}) — ` +
    `${esc(pt.msg)} &nbsp;|&nbsp; <span class="${dLoc >= 0 ? "delta-pos" : "delta-neg"}">${fmtDelta(dLoc)} LOC</span>, ` +
    `${fmtDelta(dFiles)} files, ${fmtDelta(dBytes, fmtBytes)}`;
  bar.classList.add("show");
  document.getElementById("pinClear").onclick = () => { state.pinnedSha = null; updatePinBar(); renderMainChart(); };
}

function renderLegend() {
  const leg = document.getElementById("mainLegend");
  if (state.metric === "churn") {
    leg.innerHTML =
      `<div class="leg-item"><span class="leg-sw" style="background:var(--ok)"></span>Lines Added (+)</div>` +
      `<div class="leg-item"><span class="leg-sw" style="background:var(--danger)"></span>Lines Deleted (−)</div>` +
      `<div class="leg-item"><span class="leg-sw" style="background:var(--accent)"></span>Net Change Line</div>`;
    return;
  }
  if (state.repo === "all") {
    leg.innerHTML = DATA.repos.map(r =>
      `<div class="leg-item"><span class="leg-sw" style="background:${r.accent}"></span>${esc(r.name)} (${r.branch})</div>`
    ).join("") + `<span class="leg-hint">Tip: Switch to Overlay Lines + Log Scale to compare repo slopes clearly.</span>`;
    return;
  }
  if (state.mode === "total") {
    const r = REPO_MAP[state.repo];
    leg.innerHTML =
      `<div class="leg-item"><span class="leg-sw" style="background:${r.accent}"></span>${esc(r.name)} total</div>` +
      (state.metric === "loc" && state.locKind === "lines"
        ? `<div class="leg-item"><span class="leg-sw" style="background:var(--accent-2)"></span>Source Code Only (overlay)</div>`
        : "") +
      `<span class="leg-hint">Hover chart for exact breakdown</span>`;
    return;
  }
  const repoObj = REPO_MAP[state.repo];
  const items = DATA.categories.map((c, idx) => {
    if (state.metric === "loc" && c === "binary") return "";
    if (state.metric === "loc" && state.locKind === "src" && !DATA.source_categories.includes(c)) return "";
    const hasData = repoObj.points.some(p => pointCatVal(p, idx, state.metric) > 0);
    if (!hasData) return "";
    const isOff = state.soloCat !== null ? state.soloCat !== idx : state.hiddenCats.has(c);
    const isSolo = state.soloCat === idx;
    return `<div class="leg-item ${isOff ? "off" : ""} ${isSolo ? "solo" : ""}" data-cat="${c}" data-idx="${idx}">` +
      `<span class="leg-sw" style="background:${CAT_META[c].color}"></span>${CAT_META[c].label}</div>`;
  }).join("");
  leg.innerHTML = items + `<span class="leg-hint">Click to toggle · Shift+click to solo</span>`;
  leg.querySelectorAll(".leg-item").forEach(el => {
    el.onclick = (e) => {
      const c = el.dataset.cat;
      const idx = parseInt(el.dataset.idx, 10);
      if (e.shiftKey) {
        state.soloCat = state.soloCat === idx ? null : idx;
      } else {
        state.soloCat = null;
        if (state.hiddenCats.has(c)) state.hiddenCats.delete(c);
        else state.hiddenCats.add(c);
      }
      renderMainSection();
    };
  });
}

function drawGridAndAxes(ctx, pad, pw, ph, xTicks, yScale, fmtY) {
  ctx.save();
  ctx.font = '11px "Segoe UI", system-ui, sans-serif';
  yScale.ticks.forEach(t => {
    const y = yScale.toY(t);
    if (y < pad.top - 1 || y > pad.top + ph + 1) return;
    ctx.strokeStyle = "rgba(102, 81, 66, 0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, Math.round(y) + 0.5);
    ctx.lineTo(pad.left + pw, Math.round(y) + 0.5);
    ctx.stroke();

    ctx.fillStyle = "#8C7868";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(fmtY(t), pad.left - 8, y);
  });

  xTicks.forEach(tk => {
    ctx.strokeStyle = "rgba(102, 81, 66, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(Math.round(tk.x) + 0.5, pad.top);
    ctx.lineTo(Math.round(tk.x) + 0.5, pad.top + ph);
    ctx.stroke();

    ctx.fillStyle = "#CBB9A6";
    ctx.textAlign = tk.align || "center";
    ctx.textBaseline = "top";
    ctx.fillText(tk.label, tk.x, pad.top + ph + 8);
  });

  ctx.strokeStyle = "#3E3129";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left + 0.5, pad.top);
  ctx.lineTo(pad.left + 0.5, pad.top + ph + 0.5);
  ctx.lineTo(pad.left + pw, pad.top + ph + 0.5);
  ctx.stroke();
  ctx.restore();
}

function renderMainChart() {
  const canvas = document.getElementById("mainChart");
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { top: 28, right: 24, bottom: 34, left: 72 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  if (state.metric === "churn") {
    renderChurnChart(ctx, pad, pw, ph);
    return;
  }
  if (state.repo === "all") {
    renderAllReposChart(ctx, pad, pw, ph);
    return;
  }
  renderSingleRepoChart(ctx, pad, pw, ph);
}

function renderChurnChart(ctx, pad, pw, ph) {
  const rows = state.repo === "all" ? getFilteredCombinedDaily() : getFilteredRepoDaily(state.repo);
  if (!rows.length) { lastPlot = null; return; }
  const maxAbs = Math.max(10, ...rows.map(d => Math.max(d.ins, d.del)));
  const sc = niceLinearScale(maxAbs, 3);
  const midY = pad.top + ph / 2;
  const toY = v => midY - (v / sc.max) * (ph / 2);

  const yTicks = [];
  for (let i = sc.ticks.length - 1; i >= 1; i--) yTicks.push(sc.ticks[i]);
  yTicks.push(0);
  for (let i = 1; i < sc.ticks.length; i++) yTicks.push(-sc.ticks[i]);

  const slot = pw / rows.length;
  const barW = Math.max(4, Math.min(34, slot * 0.68));
  const xs = rows.map((_, i) => pad.left + (i + 0.5) * slot);

  const stepLbl = Math.max(1, Math.ceil(rows.length / 10));
  const xTicks = [];
  rows.forEach((d, i) => {
    const isLast = i === rows.length - 1;
    if (i % stepLbl === 0 || isLast) {
      if (isLast && xTicks.length && xs[i] - xTicks[xTicks.length - 1].x < 56) xTicks.pop();
      xTicks.push({ x: xs[i], label: fmtShortDate(d.day), align: i === 0 ? "left" : isLast ? "right" : "center" });
    }
  });
  drawGridAndAxes(ctx, pad, pw, ph, xTicks, { ticks: yTicks, toY }, v => (v === 0 ? "0" : (v > 0 ? "+" : "−") + fmtCompact(Math.abs(v))));

  ctx.strokeStyle = "#665142";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(pad.left, Math.round(midY) + 0.5);
  ctx.lineTo(pad.left + pw, Math.round(midY) + 0.5);
  ctx.stroke();

  rows.forEach((d, i) => {
    const x = xs[i] - barW / 2;
    const yIns = toY(d.ins);
    ctx.fillStyle = state.hoverIdx === i ? "#9BF2C4" : "rgba(110, 231, 168, 0.82)";
    ctx.fillRect(x, yIns, barW, Math.max(0, midY - yIns));
    const yDel = toY(-d.del);
    ctx.fillStyle = state.hoverIdx === i ? "#FF9AA6" : "rgba(242, 109, 125, 0.80)";
    ctx.fillRect(x, midY, barW, Math.max(0, yDel - midY));
  });

  ctx.strokeStyle = "#F4C97A";
  ctx.lineWidth = 2;
  ctx.beginPath();
  rows.forEach((d, i) => {
    const y = toY(Math.max(-sc.max, Math.min(sc.max, d.ins - d.del)));
    if (i === 0) ctx.moveTo(xs[i], y); else ctx.lineTo(xs[i], y);
  });
  ctx.stroke();
  rows.forEach((d, i) => {
    const y = toY(Math.max(-sc.max, Math.min(sc.max, d.ins - d.del)));
    ctx.fillStyle = "#F4C97A";
    ctx.beginPath();
    ctx.arc(xs[i], y, state.hoverIdx === i ? 4.5 : 2.5, 0, Math.PI * 2);
    ctx.fill();
  });

  if (state.hoverIdx >= 0 && state.hoverIdx < rows.length) {
    ctx.strokeStyle = "rgba(255, 245, 228, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xs[state.hoverIdx], pad.top);
    ctx.lineTo(xs[state.hoverIdx], pad.top + ph);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  lastPlot = { kind: "churn", rows, xs, pad, pw, ph };
}

function renderAllReposChart(ctx, pad, pw, ph) {
  const rows = getFilteredCombinedDaily();
  if (!rows.length) { lastPlot = null; return; }
  const field = state.metric === "files" ? "files" : state.metric === "bytes" ? "bytes" : state.locKind === "src" ? "src" : "lines";
  const reposOrder = [...DATA.repos];
  const xs = rows.map((_, i) => rows.length === 1 ? pad.left + pw / 2 : pad.left + (i / (rows.length - 1)) * pw);

  const useLog = state.logScale && state.mode === "overlay";
  let yScale;
  if (useLog) {
    let minPos = Infinity, maxV = 0;
    rows.forEach(d => reposOrder.forEach(r => {
      const v = d.by_repo[r.id][field];
      if (v > 0) minPos = Math.min(minPos, v);
      maxV = Math.max(maxV, v);
    }));
    const ls = niceLogScale(minPos === Infinity ? 1 : minPos, maxV);
    const lmin = Math.log10(ls.min), lmax = Math.log10(ls.max);
    yScale = { ...ls, toY: v => pad.top + ph - ((Math.log10(Math.max(ls.min, v)) - lmin) / (lmax - lmin)) * ph };
  } else {
    let maxV = 0;
    rows.forEach(d => {
      if (state.mode === "stacked") {
        maxV = Math.max(maxV, reposOrder.reduce((a, r) => a + d.by_repo[r.id][field], 0));
      } else {
        reposOrder.forEach(r => maxV = Math.max(maxV, d.by_repo[r.id][field]));
      }
    });
    const ls = niceLinearScale(maxV * 1.05, 5, state.metric === "bytes");
    yScale = { ...ls, toY: v => pad.top + ph - (v / ls.max) * ph };
  }

  const stepLbl = Math.max(1, Math.ceil(rows.length / 10));
  const xTicks = [];
  rows.forEach((d, i) => {
    const isLast = i === rows.length - 1;
    if (i % stepLbl === 0 || isLast) {
      if (isLast && xTicks.length && xs[i] - xTicks[xTicks.length - 1].x < 56) xTicks.pop();
      xTicks.push({ x: xs[i], label: fmtShortDate(d.day), align: i === 0 ? "left" : isLast ? "right" : "center" });
    }
  });
  drawGridAndAxes(ctx, pad, pw, ph, xTicks, yScale, v => formatMetric(v, state.metric, true));

  if (state.mode === "stacked") {
    const cumPrev = new Array(rows.length).fill(0);
    reposOrder.forEach(r => {
      const cumNext = rows.map((d, i) => cumPrev[i] + d.by_repo[r.id][field]);
      ctx.beginPath();
      rows.forEach((_, i) => {
        const y = yScale.toY(cumNext[i]);
        if (i === 0) ctx.moveTo(xs[i], y); else ctx.lineTo(xs[i], y);
      });
      for (let i = rows.length - 1; i >= 0; i--) ctx.lineTo(xs[i], yScale.toY(cumPrev[i]));
      ctx.closePath();
      ctx.fillStyle = r.accent + "CC";
      ctx.fill();
      ctx.strokeStyle = r.accent;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      rows.forEach((_, i) => {
        const y = yScale.toY(cumNext[i]);
        if (i === 0) ctx.moveTo(xs[i], y); else ctx.lineTo(xs[i], y);
      });
      ctx.stroke();
      for (let i = 0; i < rows.length; i++) cumPrev[i] = cumNext[i];
    });
  } else {
    reposOrder.forEach(r => {
      ctx.strokeStyle = r.accent;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      let started = false;
      rows.forEach((d, i) => {
        const v = d.by_repo[r.id][field];
        if (v <= 0 && !useLog) { if (started) ctx.lineTo(xs[i], yScale.toY(0)); return; }
        if (useLog && v <= 0) return;
        const y = yScale.toY(v);
        if (!started) { ctx.moveTo(xs[i], y); started = true; } else ctx.lineTo(xs[i], y);
      });
      ctx.stroke();
      const lv = rows[rows.length - 1].by_repo[r.id][field];
      if (lv > 0) {
        ctx.fillStyle = r.accent;
        ctx.beginPath();
        ctx.arc(xs[rows.length - 1], yScale.toY(lv), 4, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  if (state.hoverIdx >= 0 && state.hoverIdx < rows.length) {
    const hx = xs[state.hoverIdx];
    ctx.strokeStyle = "rgba(255, 245, 228, 0.42)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(hx, pad.top);
    ctx.lineTo(hx, pad.top + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    let acc = 0;
    reposOrder.forEach(r => {
      const v = rows[state.hoverIdx].by_repo[r.id][field];
      const plotV = state.mode === "stacked" ? (acc += v) : v;
      if (useLog && plotV <= 0) return;
      ctx.fillStyle = r.accent;
      ctx.strokeStyle = "#120E0C";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hx, yScale.toY(plotV), 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
  }

  lastPlot = { kind: "all", rows, xs, field, pad, pw, ph };
}

function renderSingleRepoChart(ctx, pad, pw, ph) {
  const r = REPO_MAP[state.repo];
  const pts = getFilteredRepoPoints(state.repo);
  if (!pts.length) { lastPlot = null; return; }

  const minTs = pts[0].ts * 1000;
  const maxTs = pts.reduce((m, p) => Math.max(m, p.ts * 1000), minTs);
  const spanTs = Math.max(1, maxTs - minTs);
  let lastTsMs = minTs;
  const xs = pts.map((p, i) => {
    if (state.axis === "index" || spanTs <= 1) {
      return pts.length === 1 ? pad.left + pw / 2 : pad.left + (i / (pts.length - 1)) * pw;
    }
    const tMs = Math.max(lastTsMs, p.ts * 1000);
    lastTsMs = tMs;
    return pad.left + ((tMs - minTs) / spanTs) * pw;
  });

  const activeCats = activeCatIndices();
  const useLog = state.logScale && state.mode === "total";

  let yScale;
  if (state.mode === "stacked") {
    let maxV = 0;
    pts.forEach(p => {
      let s = 0;
      activeCats.forEach(ci => s += pointCatVal(p, ci, state.metric));
      if (s > maxV) maxV = s;
    });
    const ls = niceLinearScale(maxV * 1.04, 5, state.metric === "bytes");
    yScale = { ...ls, toY: v => pad.top + ph - (v / ls.max) * ph };
  } else {
    let minPos = Infinity, maxV = 0;
    pts.forEach(p => {
      const v = pointMetricVal(p, state.metric, state.locKind);
      if (v > 0) minPos = Math.min(minPos, v);
      maxV = Math.max(maxV, v);
    });
    if (useLog) {
      const ls = niceLogScale(minPos === Infinity ? 1 : minPos, maxV);
      const lmin = Math.log10(ls.min), lmax = Math.log10(ls.max);
      yScale = { ...ls, toY: v => pad.top + ph - ((Math.log10(Math.max(ls.min, v)) - lmin) / (lmax - lmin)) * ph };
    } else {
      const ls = niceLinearScale(maxV * 1.04, 5, state.metric === "bytes");
      yScale = { ...ls, toY: v => pad.top + ph - (v / ls.max) * ph };
    }
  }

  const xTicks = [];
  if (state.axis === "time") {
    const nTicks = Math.min(8, Math.max(4, Math.floor(pw / 135)));
    const showHours = spanTs <= 7 * 86400 * 1000;
    for (let k = 0; k <= nTicks; k++) {
      const t = minTs + (k / nTicks) * spanTs;
      const x = pad.left + (k / nTicks) * pw;
      const lbl = showHours ? fmtAxisDate(t, 2 * 86400 * 1000) : fmtAxisDate(t, spanTs);
      if (xTicks.length && xTicks[xTicks.length - 1].label === lbl) continue;
      xTicks.push({ x, label: lbl, align: k === 0 ? "left" : k === nTicks ? "right" : "center" });
    }
  } else {
    const nTicks = Math.min(8, pts.length - 1);
    for (let k = 0; k <= nTicks; k++) {
      const i = Math.round((k / Math.max(1, nTicks)) * (pts.length - 1));
      xTicks.push({ x: xs[i], label: `#${pts[i].i + 1} (${fmtShortDate(pts[i].day)})`, align: k === 0 ? "left" : k === nTicks ? "right" : "center" });
    }
  }
  drawGridAndAxes(ctx, pad, pw, ph, xTicks, yScale, v => formatMetric(v, state.metric, true));

  if (state.mode === "stacked") {
    const cumPrev = new Array(pts.length).fill(0);
    activeCats.forEach(ci => {
      const cat = DATA.categories[ci];
      const col = CAT_META[cat].color;
      const cumNext = pts.map((p, i) => cumPrev[i] + pointCatVal(p, ci, state.metric));
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const y = yScale.toY(cumNext[i]);
        if (i === 0) ctx.moveTo(xs[i], y); else ctx.lineTo(xs[i], y);
      }
      for (let i = pts.length - 1; i >= 0; i--) ctx.lineTo(xs[i], yScale.toY(cumPrev[i]));
      ctx.closePath();
      ctx.fillStyle = col + "CC";
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const y = yScale.toY(cumNext[i]);
        if (i === 0) ctx.moveTo(xs[i], y); else ctx.lineTo(xs[i], y);
      }
      ctx.stroke();
      for (let i = 0; i < pts.length; i++) cumPrev[i] = cumNext[i];
    });
  } else {
    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + ph);
    grad.addColorStop(0, r.accent + "44");
    grad.addColorStop(1, r.accent + "05");
    ctx.beginPath();
    pts.forEach((p, i) => {
      const y = yScale.toY(pointMetricVal(p, state.metric, state.locKind));
      if (i === 0) ctx.moveTo(xs[i], y); else ctx.lineTo(xs[i], y);
    });
    ctx.lineTo(xs[pts.length - 1], pad.top + ph);
    ctx.lineTo(xs[0], pad.top + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.strokeStyle = r.accent;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    pts.forEach((p, i) => {
      const y = yScale.toY(pointMetricVal(p, state.metric, state.locKind));
      if (i === 0) ctx.moveTo(xs[i], y); else ctx.lineTo(xs[i], y);
    });
    ctx.stroke();

    if (state.metric === "loc" && state.locKind === "lines") {
      ctx.strokeStyle = "#F06E9C";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      pts.forEach((p, i) => {
        const y = yScale.toY(p.src);
        if (i === 0) ctx.moveTo(xs[i], y); else ctx.lineTo(xs[i], y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  if (state.showTags) {
    ctx.save();
    ctx.font = 'bold 10px "Segoe UI", system-ui, sans-serif';
    const candidates = [];
    pts.forEach((p, i) => {
      if (!p.tags || !p.tags.length) return;
      const label = p.tags.find(t => /^v?\d+\.0\.0$/.test(t))
        || p.tags.find(t => /\.0$/.test(t) && !t.includes("pre"))
        || p.tags.find(t => !t.includes("pre"))
        || p.tags[0];
      const isMajor = /^v?\d+\.0\.0$/.test(label);
      const isMinor = /^v?\d+\.\d+\.0$/.test(label) && !label.includes("pre");
      const prio = isMajor ? 3 : isMinor ? 2 : 1;
      const tw = ctx.measureText(label).width + 8;
      const bx = Math.max(pad.left, Math.min(pad.left + pw - tw, xs[i] - tw / 2));
      candidates.push({ x: xs[i], bx, tw, label, prio });
    });
    const placed = [];
    candidates.sort((a, b) => (b.prio - a.prio) || (b.x - a.x));
    candidates.forEach(c => {
      const collides = placed.some(p => !(c.bx + c.tw + 8 <= p.bx || c.bx >= p.bx + p.tw + 8));
      if (!collides) placed.push(c);
    });
    placed.sort((a, b) => a.x - b.x);
    placed.forEach(c => {
      ctx.strokeStyle = c.prio === 3 ? "rgba(244, 201, 122, 0.42)" : "rgba(240, 110, 156, 0.34)";
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(Math.round(c.x) + 0.5, pad.top);
      ctx.lineTo(Math.round(c.x) + 0.5, pad.top + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = c.prio === 3 ? "rgba(244, 201, 122, 0.94)" : "rgba(240, 110, 156, 0.88)";
      ctx.beginPath();
      ctx.roundRect(c.bx, 6, c.tw, 15, 4);
      ctx.fill();
      ctx.fillStyle = "#1A110C";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(c.label, c.bx + c.tw / 2, 13.8);
    });
    ctx.restore();
  }

  if (state.pinnedSha) {
    const pi = pts.findIndex(p => p.sha === state.pinnedSha);
    if (pi >= 0) {
      const px = xs[pi];
      ctx.strokeStyle = "#F4C97A";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + ph);
      ctx.stroke();
      ctx.fillStyle = "#F4C97A";
      ctx.beginPath();
      ctx.arc(px, pad.top + 5, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  if (state.hoverIdx >= 0 && state.hoverIdx < pts.length) {
    const hx = xs[state.hoverIdx];
    ctx.strokeStyle = "rgba(255, 245, 228, 0.45)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(hx, pad.top);
    ctx.lineTo(hx, pad.top + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    const hv = state.mode === "stacked"
      ? activeCats.reduce((s, ci) => s + pointCatVal(pts[state.hoverIdx], ci, state.metric), 0)
      : pointMetricVal(pts[state.hoverIdx], state.metric, state.locKind);
    ctx.fillStyle = r.accent;
    ctx.strokeStyle = "#120E0C";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(hx, yScale.toY(hv), 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  lastPlot = { kind: "single", repo: r, pts, xs, pad, pw, ph, activeCats };
}

const mainCanvas = document.getElementById("mainChart");
const tooltip = document.getElementById("tooltip");
mainCanvas.addEventListener("mousemove", (e) => {
  if (!lastPlot) return;
  const rect = mainCanvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  if (mx < lastPlot.pad.left - 8 || mx > lastPlot.pad.left + lastPlot.pw + 8) {
    state.hoverIdx = -1;
    tooltip.style.display = "none";
    renderMainChart();
    return;
  }
  const xs = lastPlot.xs;
  let best = 0, bestD = Infinity;
  for (let i = 0; i < xs.length; i++) {
    const d = Math.abs(xs[i] - mx);
    if (d < bestD) { bestD = d; best = i; }
  }
  if (best !== state.hoverIdx) {
    state.hoverIdx = best;
    renderMainChart();
  }
  showTooltip(best, mx, my, rect.width, rect.height);
});
mainCanvas.addEventListener("mouseleave", () => {
  state.hoverIdx = -1;
  tooltip.style.display = "none";
  renderMainChart();
});
mainCanvas.addEventListener("click", () => {
  if (lastPlot && lastPlot.kind === "single" && state.hoverIdx >= 0) {
    const pt = lastPlot.pts[state.hoverIdx];
    state.pinnedSha = state.pinnedSha === pt.sha ? null : pt.sha;
    updatePinBar();
    renderMainChart();
  }
});

function showTooltip(idx, mx, my, cw, ch) {
  let html = "";
  if (lastPlot.kind === "churn") {
    const d = lastPlot.rows[idx];
    const net = d.ins - d.del;
    html =
      `<div class="tt-top"><span class="tt-date">${fmtShortDate(d.day)}</span><span class="tt-sha">${d.commits} commits</span></div>` +
      `<div class="tt-grid">` +
      `<span class="tt-k"><span class="tt-sw" style="background:var(--ok)"></span>Insertions</span><span class="tt-v delta-pos">+${fmtInt(d.ins)}</span>` +
      `<span class="tt-k"><span class="tt-sw" style="background:var(--danger)"></span>Deletions</span><span class="tt-v delta-neg">−${fmtInt(d.del)}</span>` +
      `<span class="tt-k"><span class="tt-sw" style="background:var(--accent)"></span>Net</span><span class="tt-v ${net >= 0 ? "delta-pos" : "delta-neg"}">${fmtDelta(net)}</span>` +
      `<span class="tt-k">End LOC</span><span class="tt-v">${fmtInt(d.end_lines ?? d.lines)}</span>` +
      `<span class="tt-k">End Files</span><span class="tt-v">${fmtInt(d.end_files ?? d.files)}</span>` +
      `<span class="tt-k">End Size</span><span class="tt-v">${fmtBytes(d.end_bytes ?? d.bytes)}</span>` +
      `</div>`;
  } else if (lastPlot.kind === "all") {
    const d = lastPlot.rows[idx];
    const f = lastPlot.field;
    const tot = DATA.repos.reduce((s, r) => s + d.by_repo[r.id][f], 0);
    const fmt = v => state.metric === "bytes" ? fmtBytes(v) : fmtInt(v);
    html =
      `<div class="tt-top"><span class="tt-date">${fmtShortDate(d.day)}</span><span class="tt-sha">${d.commits} commits</span></div>` +
      `<div class="tt-grid">` +
      `<span class="tt-k">Combined</span><span class="tt-v" style="color:var(--accent)">${fmt(tot)}</span>` +
      DATA.repos.map(r =>
        `<span class="tt-k"><span class="tt-sw" style="background:${r.accent}"></span>${esc(r.name)}</span><span class="tt-v">${fmt(d.by_repo[r.id][f])}</span>`
      ).join("") +
      `<span class="tt-k" style="margin-top:4px;border-top:1px solid var(--border);padding-top:4px">Total Files</span><span class="tt-v" style="margin-top:4px;border-top:1px solid var(--border);padding-top:4px">${fmtInt(d.files)}</span>` +
      `<span class="tt-k">Total Size</span><span class="tt-v">${fmtBytes(d.bytes)}</span>` +
      `</div>`;
  } else {
    const r = lastPlot.repo;
    const pt = lastPlot.pts[idx];
    const prev = pt.i > 0 ? r.points[pt.i - 1] : null;
    const dLoc = prev ? pt.lines - prev.lines : 0;
    const dFiles = prev ? pt.files - prev.files : 0;
    const dBytes = prev ? pt.bytes - prev.bytes : 0;
    const tagsHtml = pt.tags && pt.tags.length
      ? `<div class="tt-tags">${pt.tags.map(t => `<span class="tag-chip">${esc(t)}</span>`).join("")}</div>` : "";
    const topCats = lastPlot.activeCats
      .map(ci => ({ cat: DATA.categories[ci], val: pointCatVal(pt, ci, state.metric) }))
      .filter(x => x.val > 0)
      .sort((a, b) => b.val - a.val)
      .slice(0, 5);
    const fmt = v => state.metric === "bytes" ? fmtBytes(v) : fmtInt(v);
    html =
      `<div class="tt-top"><span class="tt-date">${fmtShortDate(pt.iso)}</span><span class="tt-sha">${esc(pt.sha)}</span></div>` +
      tagsHtml +
      `<div class="tt-msg">${esc(pt.msg)}</div>` +
      `<div class="tt-grid">` +
      `<span class="tt-k">LOC (total)</span><span class="tt-v">${fmtInt(pt.lines)} <span class="${dLoc >= 0 ? "delta-pos" : "delta-neg"}">(${fmtDelta(dLoc, fmtCompact)})</span></span>` +
      `<span class="tt-k">Source Only</span><span class="tt-v">${fmtInt(pt.src)}</span>` +
      `<span class="tt-k">Files</span><span class="tt-v">${fmtInt(pt.files)} <span class="${dFiles >= 0 ? "delta-pos" : "delta-neg"}">(${fmtDelta(dFiles)})</span></span>` +
      `<span class="tt-k">Size</span><span class="tt-v">${fmtBytes(pt.bytes)} <span class="${dBytes >= 0 ? "delta-pos" : "delta-neg"}">(${fmtDelta(dBytes, fmtBytesShort)})</span></span>` +
      (topCats.length
        ? `<span class="tt-k subtle" style="margin-top:4px;border-top:1px solid var(--border);padding-top:4px">Top ${state.metric.toUpperCase()}</span><span class="tt-v subtle" style="margin-top:4px;border-top:1px solid var(--border);padding-top:4px">#${pt.i + 1}</span>` +
          topCats.map(tc => `<span class="tt-k"><span class="tt-sw" style="background:${CAT_META[tc.cat].color}"></span>${CAT_META[tc.cat].label}</span><span class="tt-v">${fmt(tc.val)}</span>`).join("")
        : "") +
      `</div>`;
  }
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  const tw = tooltip.offsetWidth || 260;
  const th = tooltip.offsetHeight || 160;
  let tx = mx + 16;
  if (tx + tw > cw - 8) tx = mx - tw - 16;
  let ty = my - 18;
  if (ty + th > ch - 8) ty = ch - th - 8;
  if (ty < 8) ty = 8;
  tooltip.style.left = Math.max(8, tx) + "px";
  tooltip.style.top = ty + "px";
}

function drawMiniChart(canvasId, color, series, fmtY, isBytes = false) {
  const canvas = document.getElementById(canvasId);
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { top: 14, right: 12, bottom: 22, left: 54 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  if (!series.length) return;
  const minX = series[0].x, maxX = series.at(-1).x;
  const spanX = Math.max(1, maxX - minX);
  const maxV = Math.max(...series.map(s => s.y), 1);
  const sc = niceLinearScale(maxV * 1.05, 3, isBytes);
  const toX = x => series.length === 1 ? pad.left + pw / 2 : pad.left + ((x - minX) / spanX) * pw;
  const toY = y => pad.top + ph - (y / sc.max) * ph;

  ctx.font = '10px "Segoe UI", system-ui, sans-serif';
  sc.ticks.forEach(t => {
    const y = toY(t);
    ctx.strokeStyle = "rgba(102, 81, 66, 0.24)";
    ctx.beginPath();
    ctx.moveTo(pad.left, Math.round(y) + 0.5);
    ctx.lineTo(pad.left + pw, Math.round(y) + 0.5);
    ctx.stroke();
    ctx.fillStyle = "#8C7868";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(fmtY(t), pad.left - 6, y);
  });

  const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + ph);
  grad.addColorStop(0, color + "40");
  grad.addColorStop(1, color + "05");
  ctx.beginPath();
  series.forEach((s, i) => {
    const x = toX(s.x), y = toY(s.y);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.lineTo(toX(series.at(-1).x), pad.top + ph);
  ctx.lineTo(toX(series[0].x), pad.top + ph);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  series.forEach((s, i) => {
    const x = toX(s.x), y = toY(s.y);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  [0, series.length - 1].forEach(i => {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(toX(series[i].x), toY(series[i].y), 3, 0, Math.PI * 2);
    ctx.fill();
  });

  ctx.fillStyle = "#CBB9A6";
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText(series[0].lbl, pad.left, pad.top + ph + 5);
  ctx.textAlign = "right";
  ctx.fillText(series.at(-1).lbl, pad.left + pw, pad.top + ph + 5);
}

function renderMiniCharts() {
  let locS, fileS, byteS;
  if (state.repo === "all") {
    const cd = getFilteredCombinedDaily();
    locS = cd.map(d => ({ x: Date.parse(d.day), y: d.lines, lbl: fmtShortDate(d.day) }));
    fileS = cd.map(d => ({ x: Date.parse(d.day), y: d.files, lbl: fmtShortDate(d.day) }));
    byteS = cd.map(d => ({ x: Date.parse(d.day), y: d.bytes, lbl: fmtShortDate(d.day) }));
  } else {
    const pts = getFilteredRepoPoints(state.repo);
    let lx = pts[0]?.ts || 0;
    const mono = pts.map(p => { lx = Math.max(lx, p.ts); return { ...p, mx: lx }; });
    locS = mono.map(p => ({ x: p.mx, y: p.lines, lbl: fmtShortDate(p.day) }));
    fileS = mono.map(p => ({ x: p.mx, y: p.files, lbl: fmtShortDate(p.day) }));
    byteS = mono.map(p => ({ x: p.mx, y: p.bytes, lbl: fmtShortDate(p.day) }));
  }
  const dl = locS.at(-1).y - locS[0].y;
  const df = fileS.at(-1).y - fileS[0].y;
  const db = byteS.at(-1).y - byteS[0].y;
  document.getElementById("miniLocVal").textContent = fmtCompact(locS.at(-1).y);
  document.getElementById("miniLocDelta").innerHTML = `<span class="${dl >= 0 ? "delta-pos" : "delta-neg"}">${fmtDelta(dl, fmtCompact)}</span>`;
  document.getElementById("miniFilesVal").textContent = fmtInt(fileS.at(-1).y);
  document.getElementById("miniFilesDelta").innerHTML = `<span class="${df >= 0 ? "delta-pos" : "delta-neg"}">${fmtDelta(df)}</span>`;
  document.getElementById("miniBytesVal").textContent = fmtBytes(byteS.at(-1).y);
  document.getElementById("miniBytesDelta").innerHTML = `<span class="${db >= 0 ? "delta-pos" : "delta-neg"}">${fmtDelta(db, fmtBytesShort)}</span>`;

  drawMiniChart("miniLoc", "#F4C97A", locS, fmtCompact, false);
  drawMiniChart("miniFiles", "#F06E9C", fileS, fmtCompact, false);
  drawMiniChart("miniBytes", "#6EE7A8", byteS, fmtBytesShort, true);
}

function renderComposition() {
  const titleEl = document.getElementById("compTitle");
  const descEl = document.getElementById("compDesc");
  const barEl = document.getElementById("compBar");
  const tblEl = document.getElementById("compTableWrap");

  if (state.repo === "all") {
    titleEl.textContent = "Repository Breakdown at HEAD";
    descEl.textContent = `Side-by-side size, LOC, files, and commit counts across ${DATA.repos.length} repos`;
    const totLoc = DATA.repos.reduce((s, r) => s + r.points.at(-1).lines, 0);
    barEl.innerHTML = DATA.repos.map(r => {
      const pct = (r.points.at(-1).lines / Math.max(1, totLoc)) * 100;
      return `<div class="comp-seg" style="width:${pct.toFixed(2)}%;background:${r.accent}" title="${esc(r.name)}: ${fmtInt(r.points.at(-1).lines)} LOC (${pct.toFixed(1)}%)"></div>`;
    }).join("");

    tblEl.innerHTML = `<table><thead><tr><th>Repository</th><th class="r">LOC</th><th class="r">Source</th><th class="r">Files</th><th class="r">Size</th><th class="r">Commits</th></tr></thead><tbody>` +
      DATA.repos.map(r => {
        const p = r.points.at(-1);
        const pct = (p.lines / Math.max(1, totLoc)) * 100;
        return `<tr class="clickable" data-jump-repo="${r.id}">` +
          `<td><span class="leg-sw" style="background:${r.accent};display:inline-block;margin-right:7px;vertical-align:middle"></span><strong>${esc(r.name)}</strong> <span class="subtle mono">${r.branch}</span></td>` +
          `<td class="r">${fmtInt(p.lines)} <span class="subtle">(${pct.toFixed(1)}%)</span></td>` +
          `<td class="r muted">${fmtInt(p.src)}</td>` +
          `<td class="r">${fmtInt(p.files)}</td>` +
          `<td class="r">${fmtBytes(p.bytes)}</td>` +
          `<td class="r muted">${fmtInt(r.first_parent_commits)}</td></tr>`;
      }).join("") +
      `<tr style="border-top:1px solid var(--border-strong)"><td><strong>Total</strong></td>` +
      `<td class="r"><strong>${fmtInt(totLoc)}</strong></td>` +
      `<td class="r muted"><strong>${fmtInt(DATA.repos.reduce((s, r) => s + r.points.at(-1).src, 0))}</strong></td>` +
      `<td class="r"><strong>${fmtInt(DATA.repos.reduce((s, r) => s + r.points.at(-1).files, 0))}</strong></td>` +
      `<td class="r"><strong>${fmtBytes(DATA.repos.reduce((s, r) => s + r.points.at(-1).bytes, 0))}</strong></td>` +
      `<td class="r muted"><strong>${fmtInt(DATA.repos.reduce((s, r) => s + r.first_parent_commits, 0))}</strong></td></tr>` +
      `</tbody></table>`;
    tblEl.querySelectorAll("[data-jump-repo]").forEach(tr => {
      tr.onclick = () => { state.repo = tr.dataset.jumpRepo; state.mode = "stacked"; renderAll(); };
    });
    return;
  }

  const r = REPO_MAP[state.repo];
  const last = r.points.at(-1);
  titleEl.textContent = `${r.name} — Language & Asset Mix at HEAD`;
  descEl.textContent = `${fmtInt(last.lines)} total text lines · ${fmtInt(last.files)} files · ${fmtBytes(last.bytes)}`;

  const rows = DATA.categories.map((c, i) => ({
    cat: c, label: CAT_META[c].label, color: CAT_META[c].color,
    lines: last.cl[i], files: last.cf[i], bytes: last.cb[i],
  })).filter(x => x.files > 0).sort((a, b) => (b.lines - a.lines) || (b.bytes - a.bytes));

  barEl.innerHTML = rows.filter(x => x.cat !== "binary" && x.lines > 0).map(x => {
    const pct = (x.lines / Math.max(1, last.lines)) * 100;
    return `<div class="comp-seg" style="width:${pct.toFixed(2)}%;background:${x.color}" title="${x.label}: ${fmtInt(x.lines)} LOC (${pct.toFixed(1)}%)"></div>`;
  }).join("");

  tblEl.innerHTML = `<table><thead><tr><th>Category</th><th style="width:28%">Share</th><th class="r">Lines</th><th class="r">Files</th><th class="r">Size</th></tr></thead><tbody>` +
    rows.map(x => {
      const pct = x.cat === "binary" ? 0 : (x.lines / Math.max(1, last.lines)) * 100;
      const bPct = (x.bytes / Math.max(1, last.bytes)) * 100;
      return `<tr>` +
        `<td><span class="leg-sw" style="background:${x.color};display:inline-block;margin-right:7px;vertical-align:middle"></span>${x.label}</td>` +
        `<td><div class="hbar-wrap"><div class="hbar-bg"><div class="hbar-fill" style="width:${(x.cat === "binary" ? bPct : pct).toFixed(1)}%;background:${x.color}"></div></div><span class="subtle" style="width:38px;text-align:right">${(x.cat === "binary" ? bPct : pct).toFixed(1)}%</span></div></td>` +
        `<td class="r">${x.cat === "binary" ? '<span class="subtle">—</span>' : fmtInt(x.lines)}</td>` +
        `<td class="r muted">${fmtInt(x.files)}</td>` +
        `<td class="r muted">${fmtBytes(x.bytes)}</td></tr>`;
    }).join("") + `</tbody></table>`;
}

function renderHotspots() {
  document.querySelectorAll("#hotTabs button").forEach(b => {
    b.classList.toggle("active", b.dataset.hot === state.hotTab);
    b.onclick = () => { state.hotTab = b.dataset.hot; renderHotspots(); };
  });
  const wrap = document.getElementById("hotTableWrap");
  const titleEl = document.getElementById("hotTitle");
  const descEl = document.getElementById("hotDesc");
  const reposToScan = state.repo === "all" ? DATA.repos : [REPO_MAP[state.repo]];
  titleEl.textContent = state.repo === "all" ? `Hotspots Across All ${DATA.repos.length} Repos (HEAD)` : `${REPO_MAP[state.repo].name} — Hotspots at HEAD`;

  if (state.hotTab === "dirs") {
    descEl.textContent = "Top directories / crates ranked by total text LOC";
    let list = [];
    reposToScan.forEach(r => r.head_dirs.forEach(d => list.push({ ...d, repo: r.name, accent: r.accent })));
    list.sort((a, b) => (b.lines - a.lines) || (b.bytes - a.bytes));
    list = list.slice(0, 10);
    const maxL = Math.max(1, ...list.map(d => d.lines));
    wrap.innerHTML = `<table><thead><tr><th>Directory</th><th style="width:26%">LOC Bar</th><th class="r">LOC</th><th class="r">Files</th><th class="r">Size</th></tr></thead><tbody>` +
      list.map(d =>
        `<tr><td class="mono ellipsis" title="${esc((state.repo === "all" ? d.repo + "/" : "") + d.dir)}">` +
        (state.repo === "all" ? `<span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${d.accent};margin-right:6px"></span>` : "") +
        `${esc(d.dir)}</td>` +
        `<td><div class="hbar-bg"><div class="hbar-fill" style="width:${(d.lines / maxL * 100).toFixed(1)}%;background:${d.accent}"></div></div></td>` +
        `<td class="r">${fmtInt(d.lines)}</td><td class="r muted">${fmtInt(d.files)}</td><td class="r muted">${fmtBytes(d.bytes)}</td></tr>`
      ).join("") + `</tbody></table>`;
  } else if (state.hotTab === "text") {
    descEl.textContent = "Largest single text/source files by line count";
    let list = [];
    reposToScan.forEach(r => r.largest_text_files.forEach(f => list.push({ ...f, repo: r.name, accent: r.accent })));
    list.sort((a, b) => b.lines - a.lines);
    list = list.slice(0, 10);
    wrap.innerHTML = `<table><thead><tr><th>File Path</th><th>Type</th><th class="r">Lines</th><th class="r">Size</th></tr></thead><tbody>` +
      list.map(f =>
        `<tr><td class="mono ellipsis" title="${esc(f.repo + "/" + f.path)}">${state.repo === "all" ? `<span class="subtle">${esc(f.repo)}:</span> ` : ""}${esc(f.path)}</td>` +
        `<td style="color:${CAT_META[f.cat]?.color || "#CBB9A6"}">${CAT_META[f.cat]?.label || f.cat}</td>` +
        `<td class="r">${fmtInt(f.lines)}</td><td class="r muted">${fmtBytes(f.bytes)}</td></tr>`
      ).join("") + `</tbody></table>`;
  } else {
    descEl.textContent = "Largest tracked binary assets by byte size";
    let list = [];
    reposToScan.forEach(r => r.largest_bin_files.forEach(f => list.push({ ...f, repo: r.name, accent: r.accent })));
    list.sort((a, b) => b.bytes - a.bytes);
    list = list.slice(0, 10);
    if (!list.length) {
      wrap.innerHTML = `<div class="subtle" style="padding:18px 8px">No tracked binary files at HEAD.</div>`;
      return;
    }
    wrap.innerHTML = `<table><thead><tr><th>Binary Asset</th><th class="r">Size</th></tr></thead><tbody>` +
      list.map(f =>
        `<tr><td class="mono ellipsis" title="${esc(f.repo + "/" + f.path)}">${state.repo === "all" ? `<span class="subtle">${esc(f.repo)}:</span> ` : ""}${esc(f.path)}</td>` +
        `<td class="r">${fmtBytes(f.bytes)}</td></tr>`
      ).join("") + `</tbody></table>`;
  }
}

function renderJumps() {
  document.querySelectorAll("#jumpTabs button").forEach(b => {
    b.classList.toggle("active", b.dataset.jump === state.jumpTab);
    b.onclick = () => { state.jumpTab = b.dataset.jump; renderJumps(); };
  });
  const reposToScan = state.repo === "all" ? DATA.repos : [REPO_MAP[state.repo]];
  const key = { loc: "top_loc_gains", files: "top_file_gains", bytes: "top_byte_gains", drops: "top_loc_drops" }[state.jumpTab];
  let rows = [];
  reposToScan.forEach(r => (r[key] || []).forEach(j => rows.push({ ...j, repoId: r.id, repo: r.name, accent: r.accent })));
  if (state.jumpTab === "loc") rows.sort((a, b) => b.d_lines - a.d_lines);
  else if (state.jumpTab === "files") rows.sort((a, b) => b.d_files - a.d_files);
  else if (state.jumpTab === "bytes") rows.sort((a, b) => b.d_bytes - a.d_bytes);
  else rows.sort((a, b) => a.d_lines - b.d_lines);
  rows = rows.slice(0, 10);

  const wrap = document.getElementById("jumpTableWrap");
  if (!rows.length) {
    wrap.innerHTML = `<div class="subtle" style="padding:14px 6px">No qualifying commits in this category.</div>`;
    return;
  }
  wrap.innerHTML = `<table><thead><tr>${state.repo === "all" ? "<th>Repo</th>" : ""}<th>Date</th><th>Commit</th><th class="r">Δ LOC</th><th class="r">Δ Files</th><th class="r">Δ Size</th><th>Subject</th></tr></thead><tbody>` +
    rows.map(j =>
      `<tr class="clickable" data-repo="${j.repoId}" data-sha="${esc(j.sha)}">` +
      (state.repo === "all" ? `<td><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${j.accent};margin-right:6px"></span>${esc(j.repo)}</td>` : "") +
      `<td class="muted" style="white-space:nowrap">${fmtShortDate(j.iso)}</td>` +
      `<td class="mono" style="white-space:nowrap;color:var(--accent)">${esc(j.sha)}${j.merge ? ' <span class="subtle">[M]</span>' : ''}</td>` +
      `<td class="r ${j.d_lines >= 0 ? "delta-pos" : "delta-neg"}" style="white-space:nowrap">${fmtDelta(j.d_lines)}</td>` +
      `<td class="r ${j.d_files >= 0 ? "delta-pos" : "delta-neg"}" style="white-space:nowrap">${fmtDelta(j.d_files)}</td>` +
      `<td class="r ${j.d_bytes >= 0 ? "delta-pos" : "delta-neg"}" style="white-space:nowrap">${fmtDelta(j.d_bytes, fmtBytesShort)}</td>` +
      `<td class="ellipsis" style="max-width:520px" title="${esc(j.msg)}">${j.tags?.length ? j.tags.map(t => `<span class="tag-chip" style="margin-right:5px">${esc(t)}</span>`).join("") : ""}${esc(j.msg)}</td></tr>`
    ).join("") + `</tbody></table>`;

  wrap.querySelectorAll("tr.clickable").forEach(tr => {
    tr.onclick = () => {
      state.repo = tr.dataset.repo;
      state.pinnedSha = tr.dataset.sha;
      if (state.mode === "overlay") state.mode = "stacked";
      state.metric = state.jumpTab === "files" ? "files" : state.jumpTab === "bytes" ? "bytes" : "loc";
      renderAll();
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
  });
}

function renderAll() {
  renderHeader();
  renderKPIs();
  renderMainSection();
  renderMiniCharts();
  renderComposition();
  renderHotspots();
  renderJumps();
}

window.addEventListener("resize", () => {
  renderMainChart();
  renderMiniCharts();
});

renderAll();
</script>
</body>
</html>
"""


def _fmt_compact(n: float) -> str:
    a = abs(n)
    if a >= 1e6:
        return f"{n / 1e6:.2f}M"
    if a >= 1e3:
        return f"{n / 1e3:.0f}k" if a >= 1e5 else f"{n / 1e3:.1f}k"
    return f"{int(round(n))}"


def _fmt_mib(b: int) -> str:
    return f"{b / 1048576:.1f} MiB" if b >= 1048576 else f"{b / 1024:.0f} KiB"


def _fmt_short_day(iso_or_day: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_or_day.replace("Z", "+00:00"))
        return dt.strftime("%b ") + str(dt.day)
    except ValueError:
        return iso_or_day[:10]


def _nice_scale(max_val: float, target_ticks: int = 5) -> tuple[float, list[float]]:
    if max_val <= 0:
        return 10.0, [0.0, 5.0, 10.0]
    raw_step = max_val / target_ticks
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = (1 if norm <= 1 else 2 if norm <= 2 else 2.5 if norm <= 2.5 else 5 if norm <= 5 else 10) * mag
    top = math.ceil(max_val / step) * step
    ticks = []
    v = 0.0
    while v <= top + step * 0.001:
        ticks.append(v)
        v += step
    return top, ticks


def _downsample_indices(pts: list[dict[str, Any]], max_pts: int = 280) -> list[int]:
    n = len(pts)
    if n <= max_pts:
        return list(range(n))
    keep = {0, n - 1}
    # Always preserve tagged commits & peak
    peak_i = max(range(n), key=lambda i: pts[i]["lines"])
    keep.add(peak_i)
    for i, p in enumerate(pts):
        if p.get("tags"):
            keep.add(i)
    # Evenly sample across the timeline, picking largest delta inside each bucket
    step = (n - 1) / (max_pts - 1)
    for b in range(max_pts):
        lo = int(round(b * step))
        hi = min(n - 1, int(round((b + 1) * step)))
        if hi <= lo:
            keep.add(lo)
            continue
        # Keep min and max LOC in bucket to preserve sharp drops/jumps
        best_max = max(range(lo, hi + 1), key=lambda i: pts[i]["lines"])
        best_min = min(range(lo, hi + 1), key=lambda i: pts[i]["lines"])
        keep.add(best_max)
        keep.add(best_min)
    return sorted(keep)


def render_svg_preview(data: dict[str, Any]) -> str:
    """Render a Camo-safe self-contained Whipped ButterCream & Berry Espresso SVG card."""
    repos = data["repos"]
    primary = repos[0]
    cats = data["categories"]
    pts = primary["points"]
    peak_pt = max(pts, key=lambda p: p["lines"])
    head_pt = pts[-1]

    W, H = 1120, 390
    # Main chart plot area (left)
    px, py, pw, ph = 66, 94, 712, 232

    min_ts = pts[0]["ts"]
    max_ts = max(p["ts"] for p in pts)
    span_ts = max(1, max_ts - min_ts)

    def x_for(ts: int) -> float:
        return px + ((max(min_ts, ts) - min_ts) / span_ts) * pw

    idx_keep = _downsample_indices(pts, 260)
    # Enforce monotonic timestamps in SVG
    mono_ts: list[int] = []
    last_t = min_ts
    for i in idx_keep:
        t = max(last_t, pts[i]["ts"])
        last_t = t
        mono_ts.append(t)
    xs = [x_for(t) for t in mono_ts]

    active_cats = [
        (ci, c) for ci, c in enumerate(cats)
        if c != "binary" and any(pts[i]["cl"][ci] > 0 for i in idx_keep)
    ]
    max_lines = max(pts[i]["lines"] for i in idx_keep)
    y_top, y_ticks = _nice_scale(max_lines * 1.05, 5)

    def y_for(val: float) -> float:
        return py + ph - (val / y_top) * ph

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="ButterCream LOC, Files and Size History">',
        "<defs>",
        '  <linearGradient id="bcStripe" x1="0%" y1="0%" x2="100%" y2="0%">',
        '    <stop offset="0%" stop-color="#F4C97A" />',
        '    <stop offset="100%" stop-color="#F06E9C" />',
        "  </linearGradient>",
        '  <clipPath id="plotClip">',
        f'    <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" />',
        "  </clipPath>",
        "</defs>",
        # Card background + outer frame + top accent stripe
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#120E0C" stroke="#665142" stroke-width="1.5" />',
        f'<path d="M 14 2 H {W - 14} Q {W - 2} 2 {W - 2} 6 V 6 H 2 V 6 Q 2 2 14 2 Z" fill="url(#bcStripe)" />',
        # Header
        f'<text x="28" y="37" fill="#FFF5E4" font-family="Segoe UI, system-ui, -apple-system, sans-serif" font-size="18" font-weight="700">{html.escape(primary["name"])} — LOC, Files &amp; Size History</text>',
        f'<text x="28" y="55" fill="#CBB9A6" font-family="Segoe UI, system-ui, -apple-system, sans-serif" font-size="11.5">Exact --first-parent tree scan ({data["generated_at"][:16].replace("T", " ")} UTC) · Peak {_fmt_compact(peak_pt["lines"])} LOC on {_fmt_short_day(peak_pt["day"])} · Click chart for interactive view</text>',
        # CTA pill (Espresso ink on ButterCream Gold)
        f'<rect x="{W - 234}" y="20" width="206" height="28" rx="14" fill="#F4C97A" />',
        f'<text x="{W - 131}" y="38.5" text-anchor="middle" fill="#1A110C" font-family="Segoe UI, system-ui, -apple-system, sans-serif" font-size="11.5" font-weight="700">OPEN INTERACTIVE CHART →</text>',
        # Plot backdrop
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#1B1512" stroke="#3E3129" stroke-width="1" />',
    ]

    # Grid & Y axis ticks
    for tv in y_ticks:
        yv = y_for(tv)
        out.append(
            f'<line x1="{px}" y1="{yv:.1f}" x2="{px + pw}" y2="{yv:.1f}" stroke="#665142" stroke-opacity="0.32" stroke-width="1" />'
        )
        out.append(
            f'<text x="{px - 9}" y="{yv + 4:.1f}" text-anchor="end" fill="#8C7868" font-family="Segoe UI, system-ui, sans-serif" font-size="10.5">{_fmt_compact(tv)}</text>'
        )

    # X axis ticks (6 evenly spaced dates)
    for k in range(6):
        frac = k / 5
        tx = px + frac * pw
        ts_val = int(min_ts + frac * span_ts)
        lbl = datetime.fromtimestamp(ts_val).strftime("%b ") + str(datetime.fromtimestamp(ts_val).day)
        anchor = "start" if k == 0 else "end" if k == 5 else "middle"
        out.append(
            f'<line x1="{tx:.1f}" y1="{py}" x2="{tx:.1f}" y2="{py + ph}" stroke="#665142" stroke-opacity="0.16" stroke-width="1" />'
        )
        out.append(
            f'<text x="{tx:.1f}" y="{py + ph + 17}" text-anchor="{anchor}" fill="#CBB9A6" font-family="Segoe UI, system-ui, sans-serif" font-size="10.5">{lbl}</text>'
        )

    # Stacked category polygons
    out.append('<g clip-path="url(#plotClip)">')
    cum_prev = [0.0] * len(idx_keep)
    for ci, cat in active_cats:
        color = CAT_META[cat]["color"]
        cum_next = [cum_prev[j] + pts[idx_keep[j]]["cl"][ci] for j in range(len(idx_keep))]
        if max(cum_next) == max(cum_prev):
            continue
        top_pts = " ".join(f"{xs[j]:.1f},{y_for(cum_next[j]):.1f}" for j in range(len(idx_keep)))
        bot_pts = " ".join(f"{xs[j]:.1f},{y_for(cum_prev[j]):.1f}" for j in range(len(idx_keep) - 1, -1, -1))
        out.append(f'  <polygon points="{top_pts} {bot_pts}" fill="{color}" fill-opacity="0.82" />')
        cum_prev = cum_next
    out.append("</g>")

    # Non-overlapping release tag badges above the chart
    candidates = []
    last_t_tag = min_ts
    for p in pts:
        t = max(last_t_tag, p["ts"])
        last_t_tag = t
        if not p.get("tags"):
            continue
        tags = p["tags"]
        label = (
            next((tg for tg in tags if re.match(r"^v?\d+\.0\.0$", tg)), None)
            or next((tg for tg in tags if re.match(r"^v?\d+\.\d+\.0$", tg) and "pre" not in tg), None)
            or next((tg for tg in tags if "pre" not in tg), None)
            or tags[0]
        )
        is_major = bool(re.match(r"^v?\d+\.0\.0$", label))
        is_minor = bool(re.match(r"^v?\d+\.\d+\.0$", label)) and "pre" not in label
        prio = 3 if is_major else 2 if is_minor else 1
        tw = max(36.0, len(label) * 6.4 + 10.0)
        tx = x_for(t)
        bx = max(float(px), min(float(px + pw) - tw, tx - tw / 2))
        candidates.append((prio, tx, bx, tw, label))
    candidates.sort(key=lambda c: (-c[0], -c[1]))
    placed = []
    for c in candidates:
        if all(c[2] + c[3] + 7 <= q[2] or c[2] >= q[2] + q[3] + 7 for q in placed):
            placed.append(c)
    placed.sort(key=lambda c: c[1])
    for prio, tx, bx, tw, label in placed:
        fill = "#F4C97A" if prio == 3 else "#F06E9C"
        out.append(
            f'<line x1="{tx:.1f}" y1="{py}" x2="{tx:.1f}" y2="{py + ph}" stroke="{fill}" stroke-opacity="0.38" stroke-dasharray="2,3" stroke-width="1" />'
        )
        out.append(
            f'<rect x="{bx:.1f}" y="{py - 22}" width="{tw:.1f}" height="16" rx="4" fill="{fill}" />'
        )
        out.append(
            f'<text x="{bx + tw / 2:.1f}" y="{py - 10.5}" text-anchor="middle" fill="#1A110C" font-family="Segoe UI, system-ui, sans-serif" font-size="9.5" font-weight="700">{html.escape(label)}</text>'
        )

    # Bottom category legend strip (contained cleanly under plot width)
    lx = px
    ly = py + ph + 35
    for ci, cat in active_cats:
        if sum(p["cl"][ci] for p in [head_pt]) == 0 and max(p["cl"][ci] for p in pts) < max_lines * 0.01:
            continue
        meta = CAT_META[cat]
        lbl = meta["label"]
        item_w = 14 + len(lbl) * 6.0 + 11
        if lx + item_w > px + pw + 8:
            break
        out.append(f'<rect x="{lx:.1f}" y="{ly}" width="10" height="10" rx="2" fill="{meta["color"]}" />')
        out.append(
            f'<text x="{lx + 14:.1f}" y="{ly + 9}" fill="#CBB9A6" font-family="Segoe UI, system-ui, sans-serif" font-size="10.2">{html.escape(lbl)}</text>'
        )
        lx += item_w

    # Right-hand KPI summary cards (up to 2 repos + Combined)
    rx = px + pw + 22
    rw = W - rx - 24
    card_specs = []
    for r in repos[:2]:
        rp = r["points"][-1]
        rf = r["points"][0]
        rpeak = max(r["points"], key=lambda p: p["lines"])
        if r["id"] == primary["id"] and rpeak["lines"] > rp["lines"] * 1.05:
            sub = f'{_fmt_compact(rp["lines"] - rpeak["lines"])} vs {_fmt_compact(rpeak["lines"])} peak'
        else:
            mult = (rp["lines"] / rf["lines"]) if rf["lines"] > 0 else 1.0
            sub = f'{mult:.1f}× since {_fmt_short_day(rf["day"])}'
        card_specs.append({
            "title": f'{r["name"]} ({r["branch"]})',
            "accent": r["accent"],
            "loc": f'{rp["lines"]:,}',
            "meta": f'{rp["files"]:,} files · {_fmt_mib(rp["bytes"])}',
            "sub": sub,
            "series": [p["lines"] for p in r["points"]],
        })
    if len(repos) > 1:
        cd = data["combined_daily"]
        last_d = cd[-1]
        tot_fp = sum(r["first_parent_commits"] for r in repos)
        tot_all = sum(r["total_head_commits"] for r in repos)
        card_specs.append({
            "title": "Combined Public Total",
            "accent": "#6EE7A8",
            "loc": f'{last_d["lines"]:,}',
            "meta": f'{last_d["files"]:,} files · {_fmt_mib(last_d["bytes"])}',
            "sub": f'{tot_fp:,} first-parent · {tot_all:,} total commits',
            "series": [d["lines"] for d in cd],
        })

    ch = 78
    gap = 12
    cy = py
    for cs in card_specs:
        out.append(
            f'<rect x="{rx}" y="{cy}" width="{rw}" height="{ch}" rx="9" fill="#1B1512" stroke="#3E3129" stroke-width="1" />'
        )
        out.append(
            f'<rect x="{rx}" y="{cy}" width="3" height="{ch}" rx="1.5" fill="{cs["accent"]}" />'
        )
        out.append(
            f'<text x="{rx + 13}" y="{cy + 19}" fill="#CBB9A6" font-family="Segoe UI, system-ui, sans-serif" font-size="11" font-weight="700">{html.escape(cs["title"])}</text>'
        )
        out.append(
            f'<text x="{rx + 13}" y="{cy + 44}" fill="{cs["accent"]}" font-family="Segoe UI, system-ui, sans-serif" font-size="21" font-weight="700">{html.escape(cs["loc"])}</text>'
        )
        out.append(
            f'<text x="{rx + 13}" y="{cy + 61}" fill="#FFF5E4" font-family="Segoe UI, system-ui, sans-serif" font-size="10.5">{html.escape(cs["meta"])}</text>'
        )
        out.append(
            f'<text x="{rx + 13}" y="{cy + 73}" fill="#8C7868" font-family="Segoe UI, system-ui, sans-serif" font-size="9.5">{html.escape(cs["sub"])}</text>'
        )
        # Compact sparkline on top-right of card
        ser = cs["series"]
        if len(ser) >= 2:
            step_s = max(1, len(ser) // 28)
            sampled = ser[::step_s]
            if sampled[-1] != ser[-1]:
                sampled.append(ser[-1])
            s_max = max(sampled) or 1
            sx, sy, sw, sh = rx + rw - 82, cy + 16, 70, 26
            pts_s = " ".join(
                f"{sx + (k / (len(sampled) - 1)) * sw:.1f},{sy + sh - (v / s_max) * sh:.1f}"
                for k, v in enumerate(sampled)
            )
            out.append(
                f'<polyline points="{pts_s}" fill="none" stroke="{cs["accent"]}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" />'
            )
        cy += ch + gap

    # Footer note inside card (aligned cleanly beneath right KPI column)
    out.append(
        f'<text x="{W - 24}" y="{H - 18}" text-anchor="end" fill="#8C7868" font-family="Segoe UI, system-ui, sans-serif" font-size="9.8">Auto-updated via GitHub Pages</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build interactive HTML + static SVG LOC visualizer.")
    parser.add_argument("--data", type=Path, default=Path("_site/git_history_data.json"))
    parser.add_argument("--cupcake-svg", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("_site"))
    args = parser.parse_args()

    cupcake_path = args.cupcake_svg or (Path(__file__).resolve().parents[2] / "assets" / "buttercream-cupcake.svg")
    data_text = args.data.read_text(encoding="utf-8")
    data_obj = json.loads(data_text)
    svg_mascot = cupcake_path.read_text(encoding="utf-8").strip()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    out_html = args.out_dir / "index.html"
    out_html.write_text(
        HTML_TEMPLATE.replace("__CUPCAKE_SVG__", svg_mascot).replace("__DATA_JSON__", data_text),
        encoding="utf-8",
    )

    out_svg = args.out_dir / "loc-chart.svg"
    out_svg.write_text(render_svg_preview(data_obj), encoding="utf-8")

    nojekyll = args.out_dir / ".nojekyll"
    nojekyll.write_text("", encoding="utf-8")

    print(f"Wrote {out_html} ({out_html.stat().st_size / (1024 * 1024):.2f} MiB)")
    print(f"Wrote {out_svg} ({out_svg.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
