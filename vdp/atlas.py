"""Loader and validator for three-bin tissue coupling tables (Chapter 11 atlas data).

The package ships no data.  ``load_atlas`` reads a JSON file in the ``vdp-atlas-v1`` layout (see
``data/jacques2026_supp_table8_counts.json`` in the repository), validates every table, and records
the SHA-256 of the file so that receipts can bind to the exact bytes that were audited.

``compare_to_long_csv`` checks an atlas against an export of the source table in long format
(columns ``tissue,young,old,count`` with bins ``low``, ``intermediate``, ``high``), which is the
mechanical route for confirming a transcription.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Tuple, Union

from .coupling import Coupling

SCHEMA = "vdp-atlas-v1"
BINS = ("low", "intermediate", "high")

Counts = Tuple[Tuple[int, ...], ...]


@dataclass(frozen=True)
class Atlas:
    source: Mapping[str, object]
    definition: Mapping[str, object]
    tissues: Mapping[str, Counts]
    file_sha256: str

    def coupling(self, tissue: str) -> Coupling:
        return Coupling([list(r) for r in self.tissues[tissue]])


def load_atlas(path: Union[str, Path]) -> Atlas:
    raw = Path(path).read_bytes()
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"atlas file is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"atlas schema must be {SCHEMA!r}")
    for key in ("source", "definition", "tissues"):
        if not isinstance(doc.get(key), dict):
            raise ValueError(f"atlas is missing the object {key!r}")
    if "source_file_sha256" not in doc["source"]:
        raise ValueError("atlas source must carry a 'source_file_sha256' field (null while unverified)")
    if not doc["tissues"]:
        raise ValueError("atlas has no tissues")
    tissues: Dict[str, Counts] = {}
    for name, table in doc["tissues"].items():
        if (not isinstance(table, list) or len(table) != 3
                or any(not isinstance(r, list) or len(r) != 3 for r in table)):
            raise ValueError(f"{name}: expected a 3x3 table")
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 0 for r in table for c in r):
            raise ValueError(f"{name}: counts must be non-negative integers")
        try:
            Coupling(table)                      # strictly positive row and column sums (Def. 11A.1)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        tissues[name] = tuple(tuple(r) for r in table)
    return Atlas(doc["source"], doc["definition"], tissues, hashlib.sha256(raw).hexdigest())


def compare_to_long_csv(atlas: Atlas, csv_path: Union[str, Path]) -> List[str]:
    """Return human-readable mismatches between an atlas and a long-format CSV export (empty if identical)."""
    seen: Dict[Tuple[str, int, int], int] = {}
    problems: List[str] = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or {"tissue", "young", "old", "count"} - set(reader.fieldnames):
            raise ValueError("CSV needs columns tissue,young,old,count")
        for line, row in enumerate(reader, start=2):
            try:
                i, j = BINS.index(row["young"].strip().lower()), BINS.index(row["old"].strip().lower())
                count = int(row["count"])
            except (ValueError, AttributeError):
                problems.append(f"line {line}: unreadable row {dict(row)!r}")
                continue
            key = (row["tissue"].strip(), i, j)
            if key in seen:
                problems.append(f"line {line}: duplicate cell {key[0]} {BINS[i]}->{BINS[j]}")
            seen[key] = count
    for tissue, table in atlas.tissues.items():
        for i in range(3):
            for j in range(3):
                got = seen.pop((tissue, i, j), None)
                if got is None:
                    problems.append(f"{tissue} {BINS[i]}->{BINS[j]}: missing from CSV (atlas has {table[i][j]})")
                elif got != table[i][j]:
                    problems.append(f"{tissue} {BINS[i]}->{BINS[j]}: CSV {got} != atlas {table[i][j]}")
    for (tissue, i, j), count in sorted(seen.items()):
        problems.append(f"{tissue} {BINS[i]}->{BINS[j]}: in CSV ({count}) but not in atlas")
    return problems
