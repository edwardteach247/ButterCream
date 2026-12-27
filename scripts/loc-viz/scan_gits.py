"""Exact git history scanner for ButterCream public repositories.

Walks `--first-parent` of HEAD for each configured repo using a deadlock-free
`git cat-file --batch` reader with tree and subtree memoization. Computes exact
LOC (total text, non-blank, source-only), file counts (text vs binary), tracked
byte sizes, language/asset category breakdowns, committer-timestamp ordering
(zero merge foldovers), release tag annotations, HEAD directory/file hotspots,
and top single-commit jumps.

Zero third-party dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CATEGORIES = [
    "rust",
    "shaders",
    "scripts",
    "python",
    "cpp",
    "web",
    "config",
    "docs",
    "other_text",
    "binary",
]

SOURCE_CATEGORIES = {"rust", "shaders", "scripts", "python", "cpp", "web"}

BIN_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff", ".tif", ".psd",
    ".exe", ".dll", ".lib", ".pdb", ".so", ".dylib", ".a", ".obj", ".o", ".rlib", ".rmeta",
    ".zip", ".7z", ".gz", ".tar", ".xz", ".zst", ".bz2", ".rar",
    ".spv", ".cso", ".dxil", ".dxbc", ".bin", ".dat", ".pak", ".cache", ".db", ".sqlite",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".mp3", ".wav", ".ogg", ".flac", ".mp4", ".webm", ".avi", ".mov",
    ".pdf", ".docx", ".xlsx", ".pptx", ".pyc", ".pyo", ".class", ".jar",
}

EXT_CATEGORY = {
    ".rs": "rust",
    ".hlsl": "shaders", ".hlsli": "shaders", ".wgsl": "shaders", ".slang": "shaders",
    ".glsl": "shaders", ".vert": "shaders", ".frag": "shaders", ".comp": "shaders",
    ".geom": "shaders", ".tesc": "shaders", ".tese": "shaders", ".fx": "shaders",
    ".fxh": "shaders", ".metal": "shaders",
    ".ps1": "scripts", ".psm1": "scripts", ".psd1": "scripts",
    ".cmd": "scripts", ".bat": "scripts", ".sh": "scripts", ".bash": "scripts",
    ".zsh": "scripts", ".fish": "scripts", ".awk": "scripts", ".sed": "scripts",
    ".py": "python", ".pyi": "python", ".pyw": "python",
    ".c": "cpp", ".h": "cpp", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp",
    ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp", ".inl": "cpp", ".mm": "cpp",
    ".js": "web", ".mjs": "web", ".cjs": "web", ".jsx": "web",
    ".ts": "web", ".tsx": "web", ".html": "web", ".htm": "web",
    ".css": "web", ".scss": "web", ".sass": "web", ".svg": "web",
    ".toml": "config", ".json": "config", ".jsonc": "config", ".jsonl": "config",
    ".yaml": "config", ".yml": "config", ".xml": "config", ".ini": "config",
    ".cfg": "config", ".conf": "config", ".lock": "config", ".props": "config",
    ".targets": "config", ".csproj": "config", ".sln": "config", ".manifest": "config",
    ".editorconfig": "config", ".gitattributes": "config", ".gitignore": "config",
    ".ignore": "config", ".rgignore": "config", ".gitmodules": "config",
    ".cmake": "config", ".ron": "config",
    ".md": "docs", ".markdown": "docs", ".txt": "docs", ".rst": "docs",
    ".adoc": "docs", ".csv": "docs", ".tsv": "docs",
}

SPECIAL_FILENAMES = {
    "cargo.lock": "config",
    "cargo.toml": "config",
    "makefile": "scripts",
    "dockerfile": "config",
    "license": "docs",
    "license-mit": "docs",
    "license-apache": "docs",
    "gpl-3.0": "docs",
    "copying": "docs",
    "notice": "docs",
    "authors": "docs",
    "contributors": "docs",
    "codeowners": "config",
}

PAT_FILES = re.compile(r"(\d+)\s+file")
PAT_INS = re.compile(r"(\d+)\s+insertion")
PAT_DEL = re.compile(r"(\d+)\s+deletion")


def classify_path(path: str) -> str:
    lower = path.lower()
    base = lower.rsplit("/", 1)[-1]
    if base in SPECIAL_FILENAMES:
        return SPECIAL_FILENAMES[base]
    dot = base.rfind(".")
    ext = base[dot:] if dot != -1 else ""
    if ext in BIN_EXTS:
        return "binary"
    if ext in EXT_CATEGORY:
        return EXT_CATEGORY[ext]
    return "other_text"


def run_git_bytes(repo: Path, args: list[str]) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=True,
    ).stdout


def count_lines_in_bytes(data: bytes) -> tuple[bool, int, int]:
    """Return (is_binary, total_lines, non_blank_lines)."""
    if not data:
        return False, 0, 0
    if b"\x00" in data[:8192]:
        return True, 0, 0
    total = data.count(b"\n")
    if data[-1:] != b"\n":
        total += 1
    non_blank = sum(1 for line in data.splitlines() if line.strip())
    return False, total, non_blank


class CatFileReader:
    """Deadlock-free single-request/response wrapper around `git cat-file --batch`."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.blob_cache: dict[str, tuple[bool, int, int, int]] = {}
        self.tree_cache: dict[str, list[tuple[str, str, str]]] = {}
        self.proc = subprocess.Popen(
            ["git", "-C", str(repo), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None

    def _get_object(self, sha: str) -> tuple[str, bytes] | None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write((sha + "\n").encode("ascii"))
        self.proc.stdin.flush()
        header = self.proc.stdout.readline().decode("ascii", errors="replace").strip()
        parts = header.split()
        if len(parts) < 3 or parts[1] == "missing":
            return None
        otype = parts[1]
        size = int(parts[2])
        data = self._read_exact(size)
        self.proc.stdout.read(1)  # trailing LF
        return otype, data

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout is not None
        if n == 0:
            return b""
        chunks = []
        rem = n
        while rem > 0:
            buf = self.proc.stdout.read(rem)
            if not buf:
                break
            chunks.append(buf)
            rem -= len(buf)
        return b"".join(chunks)

    def get_tree(self, sha: str) -> list[tuple[str, str, str]]:
        cached = self.tree_cache.get(sha)
        if cached is not None:
            return cached
        obj = self._get_object(sha)
        if obj is None or obj[0] != "tree":
            self.tree_cache[sha] = []
            return []
        raw = obj[1]
        entries: list[tuple[str, str, str]] = []
        pos = 0
        end = len(raw)
        while pos < end:
            sp = raw.index(b" ", pos)
            mode = raw[pos:sp].decode("ascii")
            nul = raw.index(b"\x00", sp + 1)
            name = raw[sp + 1 : nul].decode("utf-8", errors="replace")
            child_sha = raw[nul + 1 : nul + 21].hex()
            pos = nul + 21
            entries.append((mode, name, child_sha))
        self.tree_cache[sha] = entries
        return entries

    def get_blob_size_only(self, sha: str) -> int:
        cached = self.blob_cache.get(sha)
        if cached is not None:
            return cached[3]
        obj = self._get_object(sha)
        if obj is None:
            self.blob_cache[sha] = (True, 0, 0, 0)
            return 0
        size = len(obj[1])
        self.blob_cache[sha] = (True, 0, 0, size)
        return size

    def get_blob_stats(self, sha: str) -> tuple[bool, int, int, int]:
        cached = self.blob_cache.get(sha)
        if cached is not None:
            return cached
        obj = self._get_object(sha)
        if obj is None:
            res = (True, 0, 0, 0)
            self.blob_cache[sha] = res
            return res
        data = obj[1]
        size = len(data)
        if size > 12 * 1024 * 1024:
            if b"\x00" in data[:8192]:
                res = (True, 0, 0, size)
            else:
                tot = data.count(b"\n") + (0 if data[-1:] == b"\n" else 1)
                res = (False, tot, tot, size)
        else:
            is_bin, tot, nb = count_lines_in_bytes(data)
            res = (is_bin, tot, nb, size)
        self.blob_cache[sha] = res
        return res

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)


def walk_tree_cached(
    reader: CatFileReader,
    tree_sha: str,
    prefix: str,
    subtree_agg: dict[str, tuple[list[int], list[int], list[int], list[int]]],
    collect_files: list[tuple[str, str, str, int]] | None = None,
) -> tuple[list[int], list[int], list[int], list[int]]:
    if collect_files is None:
        hit = subtree_agg.get(tree_sha)
        if hit is not None:
            return hit

    n_cats = len(CATEGORIES)
    cl = [0] * n_cats
    cnb = [0] * n_cats
    cf = [0] * n_cats
    cb = [0] * n_cats
    cat_index = {c: i for i, c in enumerate(CATEGORIES)}

    for mode, name, child_sha in reader.get_tree(tree_sha):
        if mode == "160000":
            continue
        path = f"{prefix}/{name}" if prefix else name
        if mode == "40000":
            sub_l, sub_nb, sub_f, sub_b = walk_tree_cached(reader, child_sha, path, subtree_agg, collect_files)
            for i in range(n_cats):
                cl[i] += sub_l[i]
                cnb[i] += sub_nb[i]
                cf[i] += sub_f[i]
                cb[i] += sub_b[i]
        else:
            cat = classify_path(path)
            if cat == "binary":
                sz = reader.get_blob_size_only(child_sha)
                bi = cat_index["binary"]
                cf[bi] += 1
                cb[bi] += sz
                if collect_files is not None:
                    collect_files.append((path, "binary", child_sha, sz))
            else:
                is_bin, tot, nb, sz = reader.get_blob_stats(child_sha)
                eff = "binary" if is_bin else cat
                ci = cat_index[eff]
                cf[ci] += 1
                cb[ci] += sz
                if not is_bin:
                    cl[ci] += tot
                    cnb[ci] += nb
                if collect_files is not None:
                    collect_files.append((path, eff, child_sha, sz))

    res = (cl, cnb, cf, cb)
    if collect_files is None:
        subtree_agg[tree_sha] = res
    return res


def parse_tags(repo: Path) -> dict[str, list[str]]:
    raw = run_git_bytes(
        repo,
        ["for-each-ref", "--format=%(objectname) %(objecttype) %(*objectname) %(refname:short)", "refs/tags"],
    ).decode("utf-8", errors="replace")
    tags: dict[str, list[str]] = defaultdict(list)
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = line.split(" ", 3)
        if len(parts) != 4:
            continue
        obj, otype, peeled, name = parts
        target = peeled if (otype == "tag" and peeled) else obj
        if name not in tags[target]:
            tags[target].append(name)
    for k in tags:
        tags[k].sort()
    return dict(tags)


def parse_shortstat_by_commit(repo: Path) -> dict[str, tuple[int, int, int]]:
    raw = run_git_bytes(
        repo,
        [
            "log",
            "--first-parent",
            "--no-renames",
            "-m",
            "--first-parent",
            "--format=__BC_COMMIT__%H",
            "--shortstat",
        ],
    ).decode("utf-8", errors="replace")
    res: dict[str, tuple[int, int, int]] = {}
    cur = None
    for line in raw.splitlines():
        if line.startswith("__BC_COMMIT__"):
            cur = line[len("__BC_COMMIT__") :].strip()
            res[cur] = (0, 0, 0)
        elif cur and ("file changed" in line or "files changed" in line):
            mf = PAT_FILES.search(line)
            mi = PAT_INS.search(line)
            md = PAT_DEL.search(line)
            res[cur] = (
                int(mf.group(1)) if mf else 0,
                int(mi.group(1)) if mi else 0,
                int(md.group(1)) if md else 0,
            )
    return res


def scan_repo(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    repo: Path = cfg["path"]
    print(f"[{cfg['name']}] Scanning {repo} ...", flush=True)

    branch_cur = run_git_bytes(repo, ["rev-parse", "--abbrev-ref", "HEAD"]).decode().strip()
    if branch_cur == "HEAD" and cfg.get("branch_label"):
        branch_cur = cfg["branch_label"]
    total_all_commits = int(run_git_bytes(repo, ["rev-list", "--count", "HEAD"]).decode().strip())
    total_all_refs_commits = int(run_git_bytes(repo, ["rev-list", "--count", "--all"]).decode().strip())
    total_merges = int(run_git_bytes(repo, ["rev-list", "--merges", "--count", "HEAD"]).decode().strip())
    tags_map = parse_tags(repo)
    churn_map = parse_shortstat_by_commit(repo)

    # Use committer timestamps (%ct/%cI) so merged/cherry-picked branches stay monotonic.
    log_raw = run_git_bytes(
        repo,
        [
            "log",
            "--first-parent",
            "--reverse",
            "--format=%H%x1f%h%x1f%T%x1f%ct%x1f%cI%x1f%an%x1f%P%x1f%s%x1e",
        ],
    ).decode("utf-8", errors="replace")

    commits_meta = []
    for rec in log_raw.split("\x1e"):
        rec = rec.strip("\r\n")
        if not rec:
            continue
        parts = rec.split("\x1f", 7)
        if len(parts) < 8:
            continue
        sha, short, tree_sha, ts, iso, author, parents, subject = parts
        commits_meta.append({
            "sha": sha,
            "short": short,
            "tree": tree_sha,
            "ts": int(ts),
            "iso": iso,
            "author": author,
            "is_merge": len(parents.split()) > 1,
            "subject": subject.strip(),
            "tags": tags_map.get(sha, []),
        })

    print(
        f"[{cfg['name']}] {len(commits_meta)} first-parent commits ({total_all_commits} total on HEAD). Walking cached trees...",
        flush=True,
    )

    reader = CatFileReader(repo)
    subtree_agg: dict[str, tuple[list[int], list[int], list[int], list[int]]] = {}
    points: list[dict[str, Any]] = []
    head_entries: list[tuple[str, str, int, str]] = []
    src_idx = [i for i, c in enumerate(CATEGORIES) if c in SOURCE_CATEGORIES]
    bin_idx = CATEGORIES.index("binary")

    try:
        for idx, cm in enumerate(commits_meta):
            is_head = idx == len(commits_meta) - 1
            collect: list[tuple[str, str, str, int]] | None = [] if is_head else None
            cat_lines, cat_non_blank, cat_files, cat_bytes = walk_tree_cached(
                reader, cm["tree"], "", subtree_agg, collect
            )
            if is_head and collect is not None:
                head_entries = [(p, eff_c, sz, bsha) for (p, eff_c, bsha, sz) in collect]

            total_lines = sum(cat_lines)
            total_non_blank = sum(cat_non_blank)
            source_lines = sum(cat_lines[i] for i in src_idx)
            source_non_blank = sum(cat_non_blank[i] for i in src_idx)
            files_total = sum(cat_files)
            files_text = files_total - cat_files[bin_idx]
            bytes_total = sum(cat_bytes)
            bytes_text = bytes_total - cat_bytes[bin_idx]

            fchg, ins, dl = churn_map.get(cm["sha"], (0, 0, 0))
            points.append({
                "i": idx,
                "sha": cm["short"],
                "full_sha": cm["sha"],
                "ts": cm["ts"],
                "iso": cm["iso"],
                "day": cm["iso"][:10],
                "author": cm["author"],
                "merge": cm["is_merge"],
                "msg": cm["subject"][:140],
                "tags": cm["tags"],
                "lines": total_lines,
                "nb": total_non_blank,
                "src": source_lines,
                "src_nb": source_non_blank,
                "files": files_total,
                "files_txt": files_text,
                "files_bin": cat_files[bin_idx],
                "bytes": bytes_total,
                "bytes_txt": bytes_text,
                "bytes_bin": cat_bytes[bin_idx],
                "churn_f": fchg,
                "ins": ins,
                "del": dl,
                "cl": list(cat_lines),
                "cf": list(cat_files),
                "cb": list(cat_bytes),
            })
            if (idx + 1) % 250 == 0 or is_head:
                print(
                    f"  [{cfg['name']}] {idx + 1}/{len(commits_meta)} "
                    f"lines={total_lines:,} src={source_lines:,} files={files_total:,} "
                    f"size={bytes_total / (1024*1024):.2f} MiB",
                    flush=True,
                )
    finally:
        reader.close()

    unique_blobs_count = len(reader.blob_cache)

    dir_stats: dict[str, dict[str, Any]] = {}
    top_files: list[dict[str, Any]] = []
    for path, eff_c, size, sha in head_entries:
        if eff_c == "binary":
            is_bin, tot, nb = True, 0, 0
        else:
            is_bin, tot, nb, _ = reader.blob_cache[sha]
        parts = path.split("/")
        if len(parts) == 1:
            bucket = "(root files)"
        elif parts[0] in ("crates", "apps", "packages", "src", ".github") and len(parts) >= 3:
            bucket = f"{parts[0]}/{parts[1]}"
        else:
            bucket = parts[0]
        d = dir_stats.setdefault(
            bucket,
            {"dir": bucket, "lines": 0, "nb": 0, "src": 0, "files": 0, "bytes": 0, "bin_files": 0},
        )
        d["files"] += 1
        d["bytes"] += size
        if is_bin:
            d["bin_files"] += 1
        else:
            d["lines"] += tot
            d["nb"] += nb
            if eff_c in SOURCE_CATEGORIES:
                d["src"] += tot
        top_files.append({
            "path": path,
            "cat": eff_c,
            "lines": tot if not is_bin else 0,
            "bytes": size,
        })

    dirs_sorted = sorted(dir_stats.values(), key=lambda x: (x["lines"], x["bytes"]), reverse=True)[:20]
    largest_text_files = sorted([f for f in top_files if f["cat"] != "binary"], key=lambda x: x["lines"], reverse=True)[:15]
    largest_bin_files = sorted([f for f in top_files if f["cat"] == "binary"], key=lambda x: x["bytes"], reverse=True)[:10]

    deltas = []
    for i in range(1, len(points)):
        p0, p1 = points[i - 1], points[i]
        deltas.append({
            "i": i,
            "sha": p1["sha"],
            "iso": p1["iso"],
            "day": p1["day"],
            "merge": p1["merge"],
            "tags": p1["tags"],
            "msg": p1["msg"],
            "d_lines": p1["lines"] - p0["lines"],
            "d_src": p1["src"] - p0["src"],
            "d_files": p1["files"] - p0["files"],
            "d_bytes": p1["bytes"] - p0["bytes"],
        })

    top_loc_gains = sorted(deltas, key=lambda x: x["d_lines"], reverse=True)[:8]
    top_loc_drops = sorted(deltas, key=lambda x: x["d_lines"])[:6]
    top_file_gains = sorted(deltas, key=lambda x: x["d_files"], reverse=True)[:6]
    top_byte_gains = sorted(deltas, key=lambda x: x["d_bytes"], reverse=True)[:6]

    daily_map: dict[str, dict[str, Any]] = {}
    for pt in points:
        d = pt["day"]
        entry = daily_map.setdefault(
            d,
            {
                "day": d,
                "commits": 0,
                "ins": 0,
                "del": 0,
                "end_lines": 0,
                "end_src": 0,
                "end_files": 0,
                "end_bytes": 0,
            },
        )
        entry["commits"] += 1
        entry["ins"] += pt["ins"]
        entry["del"] += pt["del"]
        entry["end_lines"] = pt["lines"]
        entry["end_src"] = pt["src"]
        entry["end_files"] = pt["files"]
        entry["end_bytes"] = pt["bytes"]
    daily = [daily_map[k] for k in sorted(daily_map.keys())]

    elapsed = time.time() - t0
    print(f"[{cfg['name']}] Done in {elapsed:.1f}s (blobs={unique_blobs_count:,}, trees={len(reader.tree_cache):,})", flush=True)

    return {
        "id": cfg["id"],
        "name": cfg["name"],
        "branch": branch_cur,
        "accent": cfg["accent"],
        "url": cfg.get("url", ""),
        "description": cfg["description"],
        "first_parent_commits": len(points),
        "total_head_commits": total_all_commits,
        "total_all_refs_commits": total_all_refs_commits,
        "merge_commits": total_merges,
        "unique_blobs": unique_blobs_count,
        "first_iso": points[0]["iso"] if points else "",
        "last_iso": points[-1]["iso"] if points else "",
        "points": points,
        "daily": daily,
        "head_dirs": dirs_sorted,
        "largest_text_files": largest_text_files,
        "largest_bin_files": largest_bin_files,
        "top_loc_gains": top_loc_gains,
        "top_loc_drops": [d for d in top_loc_drops if d["d_lines"] < 0],
        "top_file_gains": top_file_gains,
        "top_byte_gains": top_byte_gains,
    }


def build_combined_daily(repos_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    all_days = sorted({d["day"] for r in repos_data for d in r["daily"]})
    by_repo_day = {r["id"]: {d["day"]: d for d in r["daily"]} for r in repos_data}
    last_seen = {
        r["id"]: {"end_lines": 0, "end_src": 0, "end_files": 0, "end_bytes": 0}
        for r in repos_data
    }
    combined = []
    for day in all_days:
        row: dict[str, Any] = {
            "day": day,
            "commits": 0,
            "ins": 0,
            "del": 0,
            "lines": 0,
            "src": 0,
            "files": 0,
            "bytes": 0,
            "by_repo": {},
        }
        for r in repos_data:
            rid = r["id"]
            rec = by_repo_day[rid].get(day)
            if rec is not None:
                last_seen[rid] = rec
                row["commits"] += rec["commits"]
                row["ins"] += rec["ins"]
                row["del"] += rec["del"]
            ls = last_seen[rid]
            row["lines"] += ls["end_lines"]
            row["src"] += ls["end_src"]
            row["files"] += ls["end_files"]
            row["bytes"] += ls["end_bytes"]
            row["by_repo"][rid] = {
                "lines": ls["end_lines"],
                "src": ls["end_src"],
                "files": ls["end_files"],
                "bytes": ls["end_bytes"],
                "commits": rec["commits"] if rec else 0,
            }
        combined.append(row)
    return combined


def parse_repo_arg(spec: str) -> dict[str, Any]:
    # Format: id|name|path|branch_label|accent|url|description
    parts = spec.split("|", 6)
    if len(parts) < 3:
        raise argparse.ArgumentTypeError(
            f"Expected 'id|name|path[|branch|accent|url|description]', got: {spec!r}"
        )
    rid, name, path_s = parts[0], parts[1], parts[2]
    branch_label = parts[3] if len(parts) > 3 else ""
    accent = parts[4] if len(parts) > 4 and parts[4] else "#F4C97A"
    url = parts[5] if len(parts) > 5 else ""
    desc = parts[6] if len(parts) > 6 else ""
    return {
        "id": rid,
        "name": name,
        "path": Path(path_s),
        "branch_label": branch_label,
        "accent": accent,
        "url": url,
        "description": desc,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan git repositories for exact LOC, file count, and size history.")
    parser.add_argument(
        "--repo",
        action="append",
        type=parse_repo_arg,
        help="Repository spec: id|name|path[|branch|accent|url|description]",
    )
    parser.add_argument("--out", type=Path, default=Path("_site/git_history_data.json"), help="Output JSON path.")
    args = parser.parse_args()

    if args.repo:
        repos_cfg = args.repo
    else:
        bc_root = Path(__file__).resolve().parents[2]
        repos_cfg = [{
            "id": "buttercream",
            "name": "ButterCream",
            "path": bc_root,
            "branch_label": "highfps",
            "accent": "#F4C97A",
            "url": "https://github.com/edwardteach247/ButterCream",
            "description": "Xbox-to-PC / D3D12 native runtime & shader engine (Rust + HLSL/WGSL)",
        }]
        launcher = bc_root.parent / "ButterCream-Launcher"
        if (launcher / ".git").exists():
            repos_cfg.append({
                "id": "launcher",
                "name": "ButterCream-Launcher",
                "path": launcher,
                "branch_label": "main",
                "accent": "#F06E9C",
                "url": "https://github.com/edwardteach247/ButterCream-Launcher",
                "description": "WinForms dark-espresso launcher, presets, updater & diagnostics",
            })

    repos_data = [scan_repo(cfg) for cfg in repos_cfg]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "categories": CATEGORIES,
        "source_categories": sorted(SOURCE_CATEGORIES),
        "repos": repos_data,
        "combined_daily": build_combined_daily(repos_data),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
