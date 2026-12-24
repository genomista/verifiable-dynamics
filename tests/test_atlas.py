"""Loader and consistency tests for the 13-tissue atlas data (data/jacques2026_supp_table8_counts.json).

These tests check internal consistency and agreement with the book's Table 11.3.  They cannot establish that
the transcription matches the source file; see data/README.md and ``compare_to_long_csv``."""
import csv
import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from vdp import Coupling, compare_to_long_csv, load_atlas

DATA = Path(__file__).resolve().parents[1] / "data" / "jacques2026_supp_table8_counts.json"

# Book Table 11.3 (young-bin shares, mobility, rate asymmetry), as printed in the manuscript draft.
BOOK_TABLE_11_3 = {
    "Pancreas": ((0.700, 0.281, 0.019), 0.328, +0.353), "Retina": ((0.432, 0.432, 0.135), 0.189, +0.313),
    "Colon": ((0.487, 0.448, 0.065), 0.205, +0.211), "Heart": ((0.756, 0.189, 0.055), 0.079, +0.198),
    "Skin": ((0.403, 0.360, 0.236), 0.178, +0.167), "Lung": ((0.185, 0.481, 0.334), 0.171, +0.155),
    "Cervix": ((0.667, 0.207, 0.126), 0.344, +0.045), "Brain": ((0.325, 0.274, 0.401), 0.068, -0.031),
    "Liver": ((0.412, 0.461, 0.127), 0.101, -0.118), "Adipose": ((0.648, 0.239, 0.113), 0.079, -0.287),
    "Kidney": ((0.868, 0.118, 0.014), 0.077, -0.606),
}


# Digest of the shipped data file.  Agreement with Table 11.3 at three decimals cannot detect small transcription
# errors (a +-50 change in a 40,000-count cell passes), so any edit to the file must be deliberate: update this
# value together with the change, and re-run scripts/check_against_source.py against the source export.
EXPECTED_SHA256 = "cae79dfbc77344d21a17e4dab674a43154a6f7b84df7e4bd66725aca988e62fa"


@pytest.fixture(scope="module")
def atlas():
    return load_atlas(DATA)


def test_atlas_loads_and_records_provenance_slots(atlas):
    assert len(atlas.tissues) == 13 and len(atlas.file_sha256) == 64
    assert atlas.source["doi"] == "10.1038/s43587-026-01164-5"
    assert "source_file_sha256" in atlas.source                        # may be null until verified, but must exist
    assert "cross-sectional" in atlas.definition["nature"].lower()


def test_data_file_digest_is_pinned(atlas):
    assert atlas.file_sha256 == EXPECTED_SHA256


def test_every_table_satisfies_the_coupling_identities_exactly(atlas):
    for name in atlas.tissues:
        c = atlas.coupling(name)
        assert c.apply_forward(c.p_young) == c.p_old, name
        assert c.apply_reverse(c.p_old) == c.p_young, name
        assert 0 < c.recoverability <= 1 and c.recoverability + c.round_trip_defect == 1, name


def test_adipose_equals_table_11_1(atlas):
    assert atlas.tissues["Adipose"] == ((7689, 434, 0), (67, 2893, 29), (0, 466, 955))
    assert sum(map(sum, atlas.tissues["Adipose"])) == 12533


def test_rows_reproduce_book_table_11_3_to_rounding(atlas):
    for name, (shares, mobility, asym) in BOOK_TABLE_11_3.items():
        c = atlas.coupling(name)
        # shares to 1.1e-3: the book's adipose shares were adjusted to sum to 1.000
        assert all(math.isclose(float(a), b, abs_tol=1.1e-3) for a, b in zip(c.p_young, shares)), name
        assert math.isclose(float(c.mobility), mobility, abs_tol=6e-4), name
        assert math.isclose(float(c.rate_asymmetry), asym, abs_tol=6e-4), name


def test_book_range_statements_hold_for_the_13_tissue_atlas(atlas):
    mob = {n: atlas.coupling(n).mobility for n in atlas.tissues}
    asym = {n: atlas.coupling(n).rate_asymmetry for n in atlas.tissues}
    assert min(mob, key=mob.get) == "Brain" and max(mob, key=mob.get) == "Cervix"
    assert max(asym, key=asym.get) == "Pancreas" and min(asym, key=asym.get) == "Kidney"


def test_rate_asymmetry_and_net_flux_disagree_in_sign_only_in_three_tissues(atlas):
    disagree = {n for n in atlas.tissues
                if atlas.coupling(n).rate_asymmetry * atlas.coupling(n).net_flux < 0}
    assert disagree == {"Breast", "Liver", "Kidney"}
    ad = atlas.coupling("Adipose")
    assert ad.rate_asymmetry < 0 and ad.net_flux < 0                    # adipose is a difference of emphasis only


# ------------------------------------------------------------------------------------------ loader

def _write(tmp_path, mutate):
    doc = json.loads(DATA.read_text())
    mutate(doc)
    p = tmp_path / "a.json"
    p.write_text(json.dumps(doc))
    return p


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(schema="other"), "schema"),
    (lambda d: d["tissues"].update(Bad=[[1, 2], [3, 4]]), "3x3"),
    (lambda d: d["tissues"].update(Bad=[[1, 2, 3], [4, 5, 6], [7, 8, -9]]), "non-negative"),
    (lambda d: d["tissues"].update(Bad=[[1, 2, 3], [4, 5, 6], [7, 8, True]]), "non-negative"),
    (lambda d: d["tissues"].update(Bad=[[1, 2, 3], [4, 5, 6], [0, 0, 0]]), "positive"),
    (lambda d: d["tissues"].update(Bad=[[1.5, 2, 3], [4, 5, 6], [7, 8, 9]]), "non-negative"),
    (lambda d: d.update(tissues={}), "tissues"),
    (lambda d: d["source"].pop("source_file_sha256"), "source_file_sha256"),
])
def test_loader_rejects_malformed_files(tmp_path, mutate, match):
    with pytest.raises(ValueError, match=match):
        load_atlas(_write(tmp_path, mutate))


def test_loader_rejects_non_json(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("not json")
    with pytest.raises(ValueError, match="JSON"):
        load_atlas(p)


def test_file_digest_changes_with_any_edit(tmp_path, atlas):
    edited = load_atlas(_write(tmp_path, lambda d: d["tissues"]["Kidney"][0].__setitem__(0, 297)))
    assert edited.file_sha256 != atlas.file_sha256 and edited.tissues["Kidney"][0][0] == 297


# ------------------------------------------------------------------------------- source comparison

BINS = ("low", "intermediate", "high")


def _csv(tmp_path, atlas, mutate=lambda rows: rows):
    rows = [(t, BINS[i], BINS[j], atlas.tissues[t][i][j]) for t in atlas.tissues for i in range(3) for j in range(3)]
    p = tmp_path / "src.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tissue", "young", "old", "count"])
        w.writerows(mutate(rows))
    return p


def test_csv_comparison_passes_on_identical_data(tmp_path, atlas):
    assert compare_to_long_csv(atlas, _csv(tmp_path, atlas)) == []


def test_csv_comparison_reports_changed_missing_and_extra_cells(tmp_path, atlas):
    def mutate(rows):
        rows = [r for r in rows if not (r[0] == "Heart" and r[1] == "low" and r[2] == "high")]       # missing
        rows = [(t, y, o, c + 1) if (t, y, o) == ("Retina", "low", "low") else (t, y, o, c) for t, y, o, c in rows]
        return rows + [("Spleen", "low", "low", 5)]                                                  # extra
    out = compare_to_long_csv(atlas, _csv(tmp_path, atlas, mutate))
    assert any("Retina low->low: CSV 15 != atlas 14" in m for m in out)
    assert any("Heart low->high: missing" in m for m in out)
    assert any("Spleen" in m and "not in atlas" in m for m in out)
    assert len(out) == 3


def test_csv_comparison_rejects_wrong_columns(tmp_path, atlas):
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="columns"):
        compare_to_long_csv(atlas, p)
