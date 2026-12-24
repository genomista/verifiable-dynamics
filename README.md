# verifiable-dynamics (`vdp-protocol` v0.1.0)

Reference schema and automated test suite for the **Verifiable Dynamics Protocol (VDP)**, accompanying the forthcoming monograph
*Verifying AI-Driven Science* (World Scientific; Chapter 10 §10.8, Appendix 10A, and Chapter 11).

- **Repository name:** `verifiable-dynamics`
- **Distribution package:** `vdp-protocol` (`0.1.0`)
- **Python import name:** `vdp`
- **Runtime dependencies:** none (Python >= 3.10 standard library). `numpy`, `cbor2` and `pytest` are needed only for the tests; `cbor2` cross-checks the built-in encoder.

---

## Scope and non-claims

This release implements an executable accounting schema and a 67-test verification suite for VDP bookkeeping.

- **What it enforces:** hash-chained `GaloisCapsule` ledgers (`sha256`) with per-step and optional composite budgets; domain-chain transitions (`source->target`); compositional loss and uncertainty certificates (Proposition 5A.3); monotone provenance (`T < M < S < E`); outward-rounded rational bounds; a deterministic canonical-CBOR wire format with HMAC-SHA256 DSSE-style envelopes; capsule-level invariant gates (for example proper `SE(3)` rotations: `RᵀR = I`, `det R = +1`); interface gluing tolerances (Proposition 6A.8, Remark 6A.8a); exact `Fraction` three-bin `Coupling` operators with operator-domain guards (Definitions 11A.1-11A.3); and a validating loader for count tables (`vdp.load_atlas`).
- **What it does not do:** compute losses for the caller, validate an uncertainty model, check a scientific claim, or run the comparative benchmark proposed in Chapters 10-11. A capsule enforces the budgets and predicates its caller **declares**, so soundness of each receipt is conditional on those declarations. There are no Lean 4 witnesses, zero-knowledge proofs or public-key signatures; the reference envelope authenticates with a shared-key HMAC (integrity among key holders, no non-repudiation).
- **A receipt's `loss = 0` and `uncertainty = 0`** mean that no structural loss or sampling uncertainty is *asserted*. They are not claims that none exists.

---

## Repository structure

```text
verifiable-dynamics/
├── vdp/
│   ├── __init__.py       # public exports
│   ├── core.py           # Receipt, GaloisCapsule, compose_receipts, ledger_head, gluing check, typed rejections
│   ├── cbor_wire.py      # deterministic CBOR subset (encoder + strict decoder), outward rational rounding, DSSE-style HMAC envelope
│   ├── coupling.py       # exact Fraction forward/reverse coupling kernels and operator-domain guards
│   └── atlas.py          # load_atlas / compare_to_long_csv for 3x3 tissue count tables (no data bundled)
├── data/
│   ├── jacques2026_supp_table8_counts.json   # 13-tissue counts with provenance fields (see "Data and provenance")
│   └── README.md
├── scripts/
│   └── check_against_source.py               # compares the JSON with an export of the source table
├── tests/
│   ├── test_vdp_invariants.py  # Chapters 5, 6, 10, 11 worked-number and gate tests
│   ├── test_hardening.py       # wire determinism, rational rounding, tamper, ledger, budget and input-validation tests
│   └── test_atlas.py           # loader, Table 11.3 agreement, pinned data digest, source-comparison tests
├── notebooks/
│   └── verifiable-dynamics-v0.1.0.ipynb      # executed walkthrough; assertions, not printouts
├── .github/workflows/ci.yml
├── pyproject.toml  CITATION.cff  CHANGELOG.md  LICENSE  README.md
```

---

## Quickstart and tests

```bash
pip install -e ".[dev]"
pytest -v        # 67 tests
```

### Minimal example

```python
import math
from vdp import GaloisCapsule, compose_receipts, ledger_head, sign_receipt, verify_envelope

cap = GaloisCapsule("PCA", max_loss=1.5, max_uncertainty=0.0, max_composite_loss=2.5)
r1 = cap.verify_and_commit("R4->R3", "R4->R3", "proj3", loss=1.0, kappa=1.0, uncertainty=0.0, regime="M")
r2 = cap.verify_and_commit("R3->R2", "R3->R2", "proj2", loss=math.sqrt(2), kappa=1.0, uncertainty=0.0, regime="M")

comp_loss, comp_unc, comp_regime = compose_receipts(cap.ledger)
assert math.isclose(comp_loss, 1.0 + math.sqrt(2))      # certificate; the exact total is sqrt(3)
assert cap.head == ledger_head("PCA", cap.ledger)

secret = b"demo key, not a secret"                      # use a managed key in practice
env = sign_receipt(r2, "key-01", secret)
assert verify_envelope(env, secret)
```

---

## Companion notebook

`notebooks/verifiable-dynamics-v0.1.0.ipynb` runs from a clone, from inside `notebooks/`, or next to `verifiable-dynamics.zip` (for example in Colab). Every quoted number is asserted. It covers:

1. The test suite.
2. Nested-PCA certificates (`1 + √2` bounding the exact `√3`), the hash-chained ledger and a signed receipt (Chapter 5).
3. Domain-chain enforcement and the public API.
4. A proper-rotation gate **inside** a capsule (reflections, scalings and shears are refused by `verify_and_commit` itself), interface gluing and the wire round-trip (Chapter 10).
5. The exact adipose coupling audit, including both operator-domain guards (Chapter 11).
6. A 13-tissue atlas loaded from `data/`, with rate asymmetry and net flux disagreeing in sign in Breast, Liver and Kidney.
7. A single signed atlas ledger whose gate recomputes every summary, so an edited receipt is refused.

---

## Data and provenance

`data/jacques2026_supp_table8_counts.json` holds 3x3 counts (younger-cohort bin by older-cohort bin; bins low `<0.25`, intermediate, high `>0.75`) for 13 human tissues, transcribed from Supplementary Table 8 of:

> Jacques, M. *et al.* (2026). Meta-analysis of DNA methylation aging signatures in 17 human tissues. *Nature Aging* 6: 1501-1515. https://doi.org/10.1038/s43587-026-01164-5 (CC BY 4.0)

The article is CC BY 4.0 and the supplementary information is assumed to carry the same licence (confirm before redistributing); attribution is required. The only change is transcription into JSON.

**Status: transcribed, not yet machine-checked against the supplementary file.** The file's `source_file_sha256` and `retrieved` fields are `null` on purpose. The counts reproduce the young-bin shares, mobility and rate asymmetry printed in the book's Table 11.3 to rounding, which supports a faithful transcription but cannot detect small errors in large cells. To close the gap, export the table to a long CSV (`tissue,young,old,count`), run `python scripts/check_against_source.py export.csv`, then record the retrieval date and the supplementary file's SHA-256. The tests pin the data file's own digest, so any edit must be deliberate.

**Reading the table.** Younger and older are age cohorts (<=30 and >=60 years), so each count pairs one CpG's state in two cohorts. These are not longitudinal transitions of individuals, and the source cautions that apparent hypermethylation can be drift toward intermediate methylation when baseline methylation is mostly low. Two points are unconfirmed and listed in `data/README.md`: whether the counts cover only differentially methylated positions or all profiled CpGs, and why 13 of the 17 tissues are included.

---

## Citation

If you use this software, please cite both the software release (`CITATION.cff`) and the accompanying monograph *Verifying AI-Driven Science* (World Scientific, forthcoming), and cite Jacques *et al.* (2026) if you use the data file.
