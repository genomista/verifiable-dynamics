"""Regression tests for defects found in review of the first draft of the repository."""
import hashlib
import hmac
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from vdp import (BudgetExceeded, ChainError, GaloisCapsule, GluingDefect, MalformedReceipt, Receipt,
                 canonical_receipt_dict, cbor_decode, cbor_encode, check_interface_gluing, compose_receipts,
                 decode_receipt_wire, float_to_rational_pair, ledger_head, sign_receipt, verify_envelope,
                 witness_digest)
from vdp.cbor_wire import PAYLOAD_TYPE, _pae, compute_content_id


def make_receipt(**kw):
    base = dict(step_id="s", domain="A->B", loss=0.1, kappa=0.9, uncertainty=0.05, regime="S",
                invariant_ok=True, witness_hash=witness_digest("w"))
    base.update(kw)
    return Receipt(**base)


# ---------------------------------------------------------------- serialized bounds never understate

@pytest.mark.parametrize("v", [0.0, 0.1, 1 / 3, 0.3333333334, 1e-12, 4e-10, 1e-30, 5e-324, 0.123456789123, 7.0, 1e15])
def test_rational_bound_is_never_below_declared(v):
    n, d = float_to_rational_pair(v)
    assert Fraction(n, d) >= Fraction(v)
    assert (n == 0) == (v == 0)                      # positive bounds never serialize as zero
    assert d <= 1 << 64


def test_rational_bound_is_lossless_when_representable():
    for v in (0.1, 1 / 3, 0.5, 123.456):
        n, d = float_to_rational_pair(v)
        assert Fraction(n, d) == Fraction(v) and n / d == v


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_rational_rejects_invalid(bad):
    with pytest.raises(ValueError):
        float_to_rational_pair(bad)


# --------------------------------------------------------------------- deterministic wire format

def test_wire_bytes_are_deterministic_and_round_trip():
    r = make_receipt(loss=1e-12)
    w1 = cbor_encode(canonical_receipt_dict(r))
    assert w1 == cbor_encode(canonical_receipt_dict(r))
    doc = decode_receipt_wire(w1)
    assert doc["bounds"]["loss"] >= Fraction(1e-12) > 0 and doc["bounds"]["kappa"] == Fraction(0.9)
    assert doc["regime"] == "S" and doc["witness_cid"] == "sha256:" + r.witness_hash


def test_wire_matches_reference_cbor_library():
    cbor2 = pytest.importorskip("cbor2")
    docs = [canonical_receipt_dict(make_receipt(loss=v)) for v in (0.0, 0.1, 1e-12, 2.5)]
    docs += [{"b": [1, 2 ** 64, 2 ** 70, -5, "é", b"x", True, False], "a": {"zz": 1, "y": 0}, "": "e"}]
    for d in docs:
        assert cbor_encode(d) == cbor2.dumps(d, canonical=True)
        assert cbor_decode(cbor_encode(d)) == d


def test_decoder_is_strict():
    good = cbor_encode({"a": 1, "b": 2})
    assert cbor_decode(good) == {"a": 1, "b": 2}
    for bad in (good + b"\x00",                        # trailing bytes
                bytes.fromhex("a2616202616101"),       # keys out of canonical order
                bytes.fromhex("1801"),                 # non-shortest integer
                bytes.fromhex("fb3ff0000000000000"),   # float
                b'{"a":1}',                            # JSON is not the wire format
                good[:-1]):                            # truncated
        with pytest.raises(ValueError):
            cbor_decode(bad)
    with pytest.raises(TypeError):
        cbor_encode({"x": 1.5})


# ------------------------------------------------------------------------------------ envelope

def test_envelope_rejects_tampering_wrong_key_and_foreign_payloads():
    r = make_receipt()
    env = sign_receipt(r, "k", b"secret")
    assert verify_envelope(env, b"secret") and not verify_envelope(env, b"other")
    flipped = env.payload_hex[:-1] + ("0" if env.payload_hex[-1] != "0" else "1")
    assert not verify_envelope(replace(env, payload_hex=flipped), b"secret")
    assert not verify_envelope(replace(env, payload_type="text/plain"), b"secret")
    assert not verify_envelope(replace(env, signatures=[{"keyid": "k", "sig": env.signatures[0]["sig"], "alg": "none"}]), b"secret")
    assert not verify_envelope(replace(env, signatures=[]), b"secret")
    assert not verify_envelope(replace(env, signatures=[{"keyid": "k", "sig": "é" * 64, "alg": "HMAC-SHA256"}]), b"secret")
    # a correctly MACed payload that is not a canonical receipt must still be refused
    junk = b'{"schema":"vdp-receipt-v1.0"}'
    mac = hmac.new(b"secret", _pae(PAYLOAD_TYPE, junk), hashlib.sha256).hexdigest()
    forged = replace(env, payload_hex=junk.hex(), content_id=compute_content_id(junk),
                     signatures=[{"keyid": "k", "sig": mac, "alg": "HMAC-SHA256"}])
    assert not verify_envelope(forged, b"secret")
    with pytest.raises(ValueError):
        sign_receipt(r, "k", b"")


# ------------------------------------------------------------------------------ witness hashes

def test_witness_digest_sees_the_whole_array():
    a = np.zeros(5000)
    b = a.copy()
    b[2500] = 1.0
    assert witness_digest(a) != witness_digest(b)                 # repr() would elide the difference
    assert witness_digest(a) == witness_digest(a.copy())
    assert witness_digest(np.zeros(4)) != witness_digest(np.zeros((2, 2)))
    assert witness_digest(np.zeros(4, dtype=np.float32)) != witness_digest(np.zeros(4))
    assert witness_digest({"b": 1, "a": [1, 2]}) == witness_digest({"a": [1, 2], "b": 1})
    assert len(witness_digest("x")) == 64
    with pytest.raises(TypeError):
        witness_digest(object())
    with pytest.raises(ValueError):
        witness_digest(float("nan"))


# --------------------------------------------------------------------------- capsule semantics

def test_composite_budget_is_enforced_and_commit_is_atomic():
    cap = GaloisCapsule("c", max_loss=0.5, max_uncertainty=0.1, max_composite_loss=1.0)
    cap.verify_and_commit("s0", "d", 0, loss=0.4, kappa=2.0, uncertainty=0.0, regime="M")
    with pytest.raises(BudgetExceeded, match="COMPOSITE LOSS"):          # L = 0.4*2 + 0.4 = 1.2
        cap.verify_and_commit("s1", "d", 1, loss=0.4, kappa=2.0, uncertainty=0.0, regime="M")
    assert len(cap.ledger) == 1
    # without a composite budget the same sequence is accepted (and composes to 12.4)
    free = GaloisCapsule("f", max_loss=0.5, max_uncertainty=0.1)
    for i in range(5):
        free.verify_and_commit(f"s{i}", "d", i, loss=0.4, kappa=2.0, uncertainty=0.0, regime="M")
    assert math.isclose(compose_receipts(free.ledger)[0], 12.4)
    with pytest.raises(BudgetExceeded, match="BUDGET EXCEEDED"):
        free.verify_and_commit("big", "d", 9, loss=0.6, kappa=1.0, uncertainty=0.0, regime="M")


def test_ledger_is_read_only_and_hash_chained():
    cap = GaloisCapsule("c", max_loss=1.0, max_uncertainty=1.0)
    for i in range(3):
        cap.verify_and_commit(f"s{i}", f"A{i}->A{i + 1}", i, 0.1, 1.0, 0.0, "M")
    assert isinstance(cap.ledger, tuple)
    with pytest.raises(AttributeError):
        cap.ledger.append(None)                                          # type: ignore[attr-defined]
    assert cap.head == ledger_head("c", cap.ledger)
    rs = list(cap.ledger)
    assert ledger_head("c", rs[::-1]) != cap.head                         # order matters
    assert ledger_head("c", rs[:2]) != cap.head                           # truncation detected
    assert ledger_head("c", [replace(rs[0], loss=0.0), *rs[1:]]) != cap.head
    assert ledger_head("other", rs) != cap.head


def test_domain_chain_must_connect():
    cap = GaloisCapsule("c", max_loss=1.0, max_uncertainty=1.0)
    cap.verify_and_commit("x", "R4->R3", 0, 0.0, 1.0, 0.0, "M")
    with pytest.raises(ChainError):
        cap.verify_and_commit("y", "Banana->Z", 1, 0.0, 1.0, 0.0, "M")
    assert len(cap.ledger) == 1
    a, b = make_receipt(domain="R4->R3"), make_receipt(domain="Banana->Z")
    with pytest.raises(ChainError):
        compose_receipts([a, b])
    assert compose_receipts([a, b], check_domains=False)[2] == "S"
    assert compose_receipts([make_receipt(domain="opaque1"), make_receipt(domain="opaque2")])[2] == "S"


@pytest.mark.parametrize("kw", [dict(loss=float("nan")), dict(loss=float("inf")), dict(kappa=-1.0),
                                dict(uncertainty=float("nan")), dict(regime="X"), dict(loss=True)])
def test_malformed_parameters_are_rejected(kw):
    params = dict(loss=0.1, kappa=1.0, uncertainty=0.0, regime="M")
    params.update(kw)
    cap = GaloisCapsule("c", max_loss=1.0, max_uncertainty=1.0)
    with pytest.raises(MalformedReceipt):
        cap.verify_and_commit("s", "d", 0, **params)
    assert cap.ledger == ()
    with pytest.raises(MalformedReceipt):
        make_receipt(**{k: v for k, v in kw.items()})
    with pytest.raises(MalformedReceipt):
        make_receipt(witness_hash="abc")


def test_unknown_error_model_is_refused():
    with pytest.raises(ValueError):
        compose_receipts([make_receipt()], error_model="worstcase")


def test_gluing_bound_is_the_largest_defect_not_the_sum():
    assert check_interface_gluing(0.04, 0.05, 0.03, 0.05) == pytest.approx(0.04)
    assert check_interface_gluing(0.04, 0.05, 0.03, 0.05, c_rec=2.5) == pytest.approx(0.10)
    with pytest.raises(GluingDefect):
        check_interface_gluing(0.04, 0.05, 0.06, 0.05)
    for bad in (float("nan"), -0.1):
        with pytest.raises(ValueError):
            check_interface_gluing(bad, 0.05)
