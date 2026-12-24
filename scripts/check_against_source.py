#!/usr/bin/env python3
"""Compare the shipped atlas with a long-format CSV export of Supplementary Table 8.

usage: python scripts/check_against_source.py export.csv [atlas.json]
Exit status 0 means every cell matches; 1 lists the mismatches.
"""
import sys
from pathlib import Path

from vdp import compare_to_long_csv, load_atlas

default = Path(__file__).resolve().parents[1] / "data" / "jacques2026_supp_table8_counts.json"
csv_path = sys.argv[1]
atlas = load_atlas(sys.argv[2] if len(sys.argv) > 2 else default)
problems = compare_to_long_csv(atlas, csv_path)
print(f"atlas sha256 {atlas.file_sha256}; {len(atlas.tissues)} tissues")
for p in problems:
    print("MISMATCH:", p)
print("OK: all cells match" if not problems else f"{len(problems)} mismatches")
sys.exit(1 if problems else 0)
