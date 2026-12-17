#!/usr/bin/env python3
# Adapted from LarpCity Neo `tools/shader_names.py` (commit 9f82d93, #430), GPL-3.0-or-later.
"""Name ButterCreme / larp shader keys using your own game archive.

Usage:
  shader_names.py build GAME_DIR_OR_RPF -o names.tsv
  shader_names.py annotate --names names.tsv [FILE ...]
  shader_names.py lookup --names names.tsv [--json] KEY_OR_SUBSTRING ...

Install blake3 to build the table. Annotate and lookup use the standard library
only; annotate reads stdin when no files are given.
"""
from __future__ import annotations

import argparse
import io
import json
import mmap
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Iterable, Iterator

# After the name terminator, skip the tag and match the repeated compressed size.
HEADER = re.compile(rb"[\x20-\x7e]\x00(?=.(.{4}).{4}\1(.{4}))", re.DOTALL)
PRINTABLE = re.compile(rb"[\x20-\x7e]+")
KEY = re.compile(r"\b[0-9a-fA-F]{16}\b")
WRAPPED = re.compile(r"_[0-9a-fA-F]{8}_Wrapped\Z")
TRAILER_SIZE = 12


def record_name(blob: mmap.mmap, end: int) -> str | None:
    # The length prefix counts the NUL at end.
    for start in range(max(0, end - 255), end - 1):
        if blob[start] == end - start and PRINTABLE.fullmatch(blob, start + 1, end):
            return blob[start + 1:end].decode("ascii")
    return None


def records(archive: Path) -> Iterator[tuple[str, bytes]]:
    with archive.open("rb") as file:
        if not os.fstat(file.fileno()).st_size:
            return
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as blob, memoryview(blob) as view:
            for match in HEADER.finditer(blob):
                compressed = int.from_bytes(match[1], "little")
                size = int.from_bytes(match[2], "little")
                body = match.end() + 17  # tag and four u32 fields
                end = body + compressed
                if compressed <= TRAILER_SIZE or size < 4 or end > len(blob):
                    continue
                name = record_name(blob, match.end() - 1)
                if name is None:
                    continue
                stream = zlib.decompressobj(-15)
                try:
                    dxbc = stream.decompress(view[body:end - TRAILER_SIZE], size + 1)
                except zlib.error:
                    continue
                if stream.eof and not stream.unused_data and len(dxbc) == size and dxbc.startswith(b"DXBC"):
                    yield name, dxbc


def build(path: Path, output: Path) -> None:
    try:
        from blake3 import blake3
    except ImportError as error:
        raise ValueError("build requires blake3. Run `pip install blake3`.") from error

    start = time.perf_counter()
    if path.is_dir():
        archive = path / "shaders.rpf"
        if not archive.is_file():
            archive = path / "game" / "shaders.rpf"
    else:
        archive = path
    if output.exists() and archive.samefile(output):
        raise ValueError("output must be separate from the shader archive")

    names: dict[str, str] = {}
    count = 0
    for name, dxbc in records(archive):
        names.setdefault(blake3(dxbc).hexdigest(length=8), name)
        count += 1
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for key, name in sorted(names.items()):
            file.write(f"{key}\t{name}\n")
    print(f"{count} records, {len(names)} unique keys, {time.perf_counter() - start:.2f} seconds")


def load_names(path: Path) -> dict[str, str]:
    names: dict[str, str] = {}
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            stripped = line.rstrip("\r\n")
            if not stripped:
                continue
            key, name = stripped.split("\t", 1)
            names[key.lower()] = name
    return names


def annotate(lines: Iterable[str], names: dict[str, str]) -> None:
    def replace(match: re.Match[str]) -> str:
        key = match[0]
        name = names.get(key.lower())
        return key if name is None else f"{key} ({WRAPPED.sub('', name)})"

    for line in lines:
        sys.stdout.write(KEY.sub(replace, line))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    build_ap = commands.add_parser("build", help="build a table from a local game archive")
    build_ap.add_argument("archive", type=Path, metavar="GAME_DIR_OR_RPF")
    build_ap.add_argument("-o", type=Path, required=True, metavar="OUTPUT")
    annotate_ap = commands.add_parser("annotate", help="add shader names to text")
    annotate_ap.add_argument("--names", type=Path, required=True)
    annotate_ap.add_argument("files", type=Path, nargs="*", metavar="FILE")
    lookup_ap = commands.add_parser("lookup", help="find shaders by key or name")
    lookup_ap.add_argument("--names", type=Path, required=True)
    lookup_ap.add_argument("--json", action="store_true", help="emit matches as a JSON object")
    lookup_ap.add_argument("queries", nargs="+", metavar="KEY_OR_SUBSTRING")
    args = ap.parse_args()

    try:
        if args.command == "build":
            build(args.archive, args.o)
            return
        names = load_names(args.names)
        if args.command == "annotate":
            if not args.files:
                annotate(sys.stdin, names)
            for path in args.files:
                with path.open("rb") as raw:
                    encoding = "utf-16" if raw.peek(2).startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
                    with io.TextIOWrapper(raw, encoding=encoding) as file:
                        annotate(file, names)
        else:
            queries = {query.lower() for query in args.queries}
            matches = {
                key: name
                for key, name in names.items()
                if key in queries or any(query in name.lower() for query in queries)
            }
            if args.json:
                print(json.dumps(matches, indent=2, sort_keys=True))
            else:
                for key, name in matches.items():
                    print(f"{key}\t{name}")
    except (OSError, ValueError) as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()
