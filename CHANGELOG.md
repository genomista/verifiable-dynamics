# Changelog

## 0.1.0 (2026-12-24)

* **Atlas data and loader.** New `vdp.atlas` (`load_atlas`, `compare_to_long_csv`), `data/jacques2026_supp_table8_counts.json` with explicit
  provenance fields (CC BY 4.0 attribution, verification status), `scripts/check_against_source.py`, and `tests/test_atlas.py` (67 tests in total).
  The data are transcribed and not yet machine-checked against the source; a pinned digest guards against accidental edits.
* **Notebook rebuilt.** The SE(3) gate now lives in the capsule's `invariant_fn`; both operator-domain guards are demonstrated; Table 11.2
  values are asserted against the library; the 13-tissue atlas loads from the data file and is committed to **one** capsule
  (domain chaining off, since the steps are parallel) whose gate recomputes every summary. The round-trip defect is kept in the witness and is
  no longer passed as a structural `loss`; no sampling uncertainty is asserted. The notebook runs from a clone, from `notebooks/`, or from the zip.
* **`CITATION.cff`** validated against CFF 1.2.0: authors restored (and added to `preferred-citation`), `status: in-preparation`, the data source added under `references`.
* **README** updated (structure, data provenance, scope, test count).
* **Values.** The cube-root test asserted a total loss of 1/3 (an expected squared loss); the chapter-level quantity is
  the RMS loss 1/√3. The PCA test used a second-step loss of 1.0 (should be √2), asserted 2.0, and never computed the
  exact total √3 or the certificate 1 + √2. Both tests now compute their inputs and assert the book's values.
* **Bounds on the wire** were rounded to the nearest fraction with denominator ≤ 10⁹, so a declared bound could shrink
  (0.3333333334 became 1/3) or vanish (1e-12 became 0/1). Bounds are now exact or rounded up, never zero if positive.
* **Determinism.** The encoder silently fell back to JSON when `cbor2` was absent while still labelling the payload CBOR,
  so content identifiers differed between environments. The encoder is now built in, has no fallback, and a strict
  decoder rejects anything non-canonical. `bafy-sha256-…` identifiers (not valid CIDs) became `sha256:<hex>`.
* **Authentication** is documented as a shared-key HMAC (not a public-key signature); signatures carry an `alg` field.
* **SE(3) gate** checked only `det = +1`, which admits scalings and shears. It now requires `RᵀR = I` and `det = +1`,
  and reflections, scalings, shears and inversions are tested for rejection.
* **Witness hashes** used `sha256(repr(state))[:16]`; NumPy elides large arrays in `repr`, so different arrays collided.
  Witnesses are hashed from canonical bytes, with the full 256-bit digest (receipt digests are also full length).
* **Capsule.** Added optional composite loss/uncertainty budgets; read-only ledger with hash chain; domain-chain
  checking; atomic commit; rejection of NaN/∞/negative/boolean parameters; unknown error models are now an error
  instead of silently meaning worst-case; typed exceptions (still `AssertionError` subclasses).
* **Gluing bound** returned δᵢⱼ + δᵢⱼₖ, which does not appear in the book; it now returns `c_rec · max(δᵢⱼ, δᵢⱼₖ)`
  (Remark 6A.8a) and documents that `c_rec = 1` is valid only for Prop. 6A.8.
* **Tests.** The "clock hacker" test encoded values that Chapter 11 designates unverified; replaced by synthetic
  fixtures that are labelled as such. Added tests for the octant holonomy and Berry phase, the full adipose audit
  (exact arithmetic), the operator-domain violation, provenance monotonicity, tampering, and the composite budget.
* **New module** `vdp.coupling`: exact rational forward/reverse kernels and summaries for a count table.
