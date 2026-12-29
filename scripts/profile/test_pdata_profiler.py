#!/usr/bin/env python3
"""Unit tests for the read-only PE32+ `.pdata` Guest RAGE profiler in `analyze_profile.py`."""
from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import analyze_profile as ap  # noqa: E402


def build_synthetic_pe32plus(
    path: Path,
    image_base: int,
    runtime_functions: list[tuple[int, int, int]],
    size_of_image: int = 0x0500_0000,
    magic: int = 0x20B,
) -> Path:
    """Builds a minimal valid PE32+ file with a `.pdata` exception directory."""
    buf = bytearray(0x800)
    # DOS header
    buf[0:2] = b"MZ"
    e_lfanew = 0x80
    struct.pack_into("<I", buf, 0x3C, e_lfanew)

    # PE signature + COFF header (24 bytes)
    buf[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
    num_sections = 2
    opt_size = 0xF0  # standard PE32+ optional header with 16 data dirs
    struct.pack_into("<HH", buf, e_lfanew + 4, 0x8664, num_sections)
    struct.pack_into("<HH", buf, e_lfanew + 20, opt_size, 0x0022)

    opt_off = e_lfanew + 24
    struct.pack_into("<H", buf, opt_off, magic)
    struct.pack_into("<Q", buf, opt_off + 24, image_base)
    struct.pack_into("<I", buf, opt_off + 56, size_of_image)
    struct.pack_into("<I", buf, opt_off + 108, 16)

    pdata_rva = 0x0400_0000
    pdata_raw_ptr = 0x400
    pdata_blob = bytearray()
    for begin, end, unwind in runtime_functions:
        pdata_blob.extend(struct.pack("<III", begin, end, unwind))
    pdata_size = len(pdata_blob)
    if pdata_raw_ptr + pdata_size > len(buf):
        buf.extend(b"\x00" * (pdata_raw_ptr + pdata_size - len(buf)))
    buf[pdata_raw_ptr : pdata_raw_ptr + pdata_size] = pdata_blob

    # IMAGE_DIRECTORY_ENTRY_EXCEPTION = index 3
    struct.pack_into("<II", buf, opt_off + 112 + 3 * 8, pdata_rva, pdata_size)

    # Section headers (40 bytes each)
    sec_off = opt_off + opt_size
    # Section 0: .text
    buf[sec_off : sec_off + 8] = b".text\x00\x00\x00"
    struct.pack_into("<IIII", buf, sec_off + 8, 0x0350_0000, 0x1000, 0x200, 0x200)
    # Section 1: .pdata
    sec1 = sec_off + 40
    buf[sec1 : sec1 + 8] = b".pdata\x00\x00"
    pdata_raw_size = max(0x200, ((pdata_size + 0x1FF) // 0x200) * 0x200)
    struct.pack_into("<IIII", buf, sec1 + 8, max(pdata_size, 0x1000), pdata_rva, pdata_raw_size, pdata_raw_ptr)

    path.write_bytes(buf)
    return path


class TestPdataProfiler(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.image_base = 0x1_4000_0000
        # Intentionally unsorted + duplicate + invalid zero entry to test sanitization & sorting.
        self.funcs = [
            (0x0326_1FD0, 0x0326_6D09, 0x0400_1000),  # p78 bucket build
            (0x0003_2520, 0x0003_2800, 0x0400_1020),  # grcContext::Flush
            (0x0326_1FD0, 0x0326_6D09, 0x0400_1000),  # duplicate
            (0x0000_0000, 0x0000_0100, 0x0000_0000),  # invalid zero begin
            (0x043C_3B00, 0x043C_3E00, 0x0400_1040),  # contains RecordQueuePut0/1
            (0x0100_2000, 0x0100_2100, 0x0400_1060),  # unknown guest function
            (0x0600_0000, 0x0600_0200, 0x0400_1080),  # past SizeOfImage -> skipped
        ]
        self.pe_path = build_synthetic_pe32plus(
            self.tmp_dir / "larp-image-deadbeef12345678.dll",
            self.image_base,
            self.funcs,
            size_of_image=0x0500_0000,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parse_pe_pdata_read_only_and_bounds(self) -> None:
        before_bytes = self.pe_path.read_bytes()
        before_mtime = self.pe_path.stat().st_mtime_ns
        table = ap.parse_pe_pdata(self.pe_path)
        self.assertEqual(self.pe_path.read_bytes(), before_bytes)
        self.assertEqual(self.pe_path.stat().st_mtime_ns, before_mtime)
        self.assertEqual(table.image_base, self.image_base)
        self.assertEqual(
            table.entries,
            [
                (0x0003_2520, 0x0003_2800),
                (0x0100_2000, 0x0100_2100),
                (0x0326_1FD0, 0x0326_6D09),
                (0x043C_3B00, 0x043C_3E00),
            ],
        )
        # Interval boundary check: [BeginAddress, EndAddress)
        self.assertEqual(table.find(0x0326_1FD0), (0x0326_1FD0, 0x0326_6D09))
        self.assertEqual(table.find(0x0326_6D08), (0x0326_1FD0, 0x0326_6D09))
        self.assertIsNone(table.find(0x0326_6D09))
        self.assertIsNone(table.find(0x0326_1FCF))

    def test_parse_pe_pdata_rejects_pe32_and_corrupt_files(self) -> None:
        pe32 = build_synthetic_pe32plus(self.tmp_dir / "bad_pe32.dll", 0x0040_0000, [], magic=0x10B)
        with self.assertRaises(ValueError):
            ap.parse_pe_pdata(pe32)
        bad = self.tmp_dir / "corrupt.bin"
        bad.write_bytes(b"NOPE" * 100)
        with self.assertRaises(ValueError):
            ap.parse_pe_pdata(bad)

    def test_load_titledb_rvas_finds_verified_symbols(self) -> None:
        rvas = ap.load_titledb_rvas(REPO_ROOT)
        self.assertGreater(len(rvas), 100)
        self.assertIn(0x0326_1FD0, rvas)
        self.assertIn(0x043C_3C77, rvas)
        self.assertIn(0x0003_2520, rvas)
        self.assertIn("record_queue", rvas[0x043C_3C77].lower())
        # Ensure non-RVA suffixes (e.g., byte sizes / caps) are filtered out.
        self.assertNotIn(0x8000, {k for k, v in rvas.items() if v.endswith("_BYTES")})

    def test_xperf_inline_rva_and_raw_va_bucketing(self) -> None:
        table = ap.parse_pe_pdata(self.pe_path)
        known = {
            0x0326_1FD0: "p78_bucket_build",
            0x0003_2520: "grc_flush_draw_state",
            0x043C_3C77: "record_queue_put_0",
        }
        xperf = self.tmp_dir / "etw_cpu_summary.txt"
        xperf.write_text(
            "\n".join(
                [
                    "   Process Name ( PID),     Weight,    Usage %,          Module Name!Function Name",
                    "        Idle (    0),  999999999,      80.00,                    Unknown!Unknown",
                    "    larp.exe ( 1234),      30000,      30.00, larp-image-deadbeef12345678.dll!0x03262100",
                    "    larp.exe ( 1234),      20000,      20.00, larp-image-deadbeef12345678.dll!0x143262200",
                    "    larp.exe ( 1234),      15000,      15.00, larp-image-deadbeef12345678.dll!0x043c3c77",
                    "    larp.exe ( 1234),      10000,      10.00, larp-image-deadbeef12345678.dll!sub_141002020+0x8",
                    "    larp.exe ( 1234),       5000,       5.00, larp-image-deadbeef12345678.dll!0x00032550",
                    "    larp.exe ( 1234),       2500,       2.50, larp-image-deadbeef12345678.dll!0x01999990",
                    "    larp.exe ( 1234),      17500,      17.50, larp.exe!host_tick",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        md = "\n".join(ap.analyze_xperf_txt(xperf, pdata=table, known_rvas=known))
        self.assertIn("### Top 25 Guest RAGE Functions (`.pdata`)", md)
        self.assertIn("`p78_bucket_build`", md)
        # 30000 + 20000 = 50000 combined into p78 interval; 50000 / 82500 = 60.61% guest, 50.00% larp.exe.
        self.assertIn("50,000 | **60.61%** | 50.00%", md)
        # Mid-function known RVA inside [0x043C_3B00, 0x043C_3E00) is annotated.
        self.assertIn("sub_1443C3B00 [record_queue_put_0+0x177]", md)
        self.assertIn("`grc_flush_draw_state`", md)
        self.assertIn("`sub_141002000`", md)
        # Outside-.pdata sample retained as unbounded.
        self.assertIn("`0x1999990` (`unbounded`)", md)
        self.assertNotIn("999,999,999", md)

    def test_guest_rva_map_formats_and_cli(self) -> None:
        rva_map = self.tmp_dir / "guest_rvas.txt"
        runtime_base = 0x7FF6_0000_0000
        rva_map.write_text(
            "\n".join(
                [
                    "SampledProfile, 1000, larp.exe (42), 100, 0x7ff603262010",
                    "SampledProfile, 1001, other.exe (99), 200, 0x7ff601002020",
                    "larp-image-deadbeef12345678.dll+0x00032530, 4",
                    "0x7ff601002040 2",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        samples = ap.parse_guest_rva_map(rva_map, pdata=ap.parse_pe_pdata(self.pe_path), guest_base=runtime_base)
        self.assertEqual(
            samples,
            [(0x0326_2010, 1.0), (0x0003_2530, 4.0), (0x0100_2040, 2.0)],
        )

        # Standalone CSV with headers
        csv_map = self.tmp_dir / "guest.csv"
        csv_map.write_text(
            "process,module,rva,weight\n"
            "larp.exe,larp-image-test.dll,0x03262000,12\n"
            "chrome.exe,larp-image-test.dll,0x03262000,999\n"
            "larp.exe,ntdll.dll,0x00010000,500\n",
            encoding="utf-8",
        )
        csv_samples = ap.parse_guest_rva_map(csv_map, pdata=ap.parse_pe_pdata(self.pe_path))
        self.assertEqual(csv_samples, [(0x0326_2000, 12.0)])

        # End-to-end CLI with --guest-pe + --xperf-txt (aggregated Unknown) + --guest-rva-map
        xperf = self.tmp_dir / "agg_xperf.txt"
        xperf.write_text(
            "Process Name ( PID), Weight, Usage %, Module Name!Function Name\n"
            'larp.exe (42), 10, 50.00, larp-image-deadbeef12345678.dll!"Unknown"\n'
            "larp.exe (42), 10, 50.00, larp.exe!tick\n",
            encoding="utf-8",
        )
        out_md = self.tmp_dir / "profile_summary.md"
        rc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "analyze_profile.py"),
                "--xperf-txt",
                str(xperf),
                "--guest-pe",
                str(self.pe_path),
                "--guest-rva-map",
                str(rva_map),
                "--guest-base",
                hex(runtime_base),
                "--repo-root",
                str(REPO_ROOT),
                "--out",
                str(out_md),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(rc.returncode, 0, rc.stderr)
        report = out_md.read_text(encoding="utf-8")
        self.assertIn("### Top 25 Guest RAGE Functions (`.pdata`)", report)
        self.assertIn("`grc_flush_draw_state`", report)
        self.assertIn("`p78_rt_vis`", report)
        self.assertIn("read-only `'rb'`", report)


    def test_aggregated_unknown_hint_without_rva_map(self) -> None:
        xperf = self.tmp_dir / "agg_only.txt"
        xperf.write_text(
            "Process Name ( PID), Weight, Usage %, Module Name!Function Name\n"
            'larp.exe (42), 4368, 43.68, larp-image-deadbeef12345678.dll!"Unknown"\n'
            "larp.exe (42), 5632, 56.32, larp.exe!tick\n",
            encoding="utf-8",
        )
        table = ap.parse_pe_pdata(self.pe_path)
        md = "\n".join(ap.analyze_xperf_txt(xperf, pdata=table, known_rvas={}))
        self.assertIn("### Top 25 Guest RAGE Functions (`.pdata`)", md)
        self.assertIn("--guest-rva-map", md)
        self.assertIn("43.68%", md)
        # Also emits actionable hint even when --guest-pe is omitted.
        md_no_pe = "\n".join(ap.analyze_xperf_txt(xperf, pdata=None, known_rvas={}))
        self.assertIn("### Top 25 Guest RAGE Functions (`.pdata`)", md_no_pe)
        self.assertIn("--guest-rva-map", md_no_pe)


if __name__ == "__main__":
    unittest.main()
