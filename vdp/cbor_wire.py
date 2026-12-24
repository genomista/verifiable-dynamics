"""Deterministic wire format and authenticated envelope for VDP receipts.

* Encoding is a self-contained subset of deterministic CBOR (RFC 8949 section 4.2):
  shortest-form integers, definite lengths, map keys sorted bytewise.  Only the types
  receipts need are supported (text, bytes, bool, integers, lists, maps); floats are
  rejected on purpose.  There is no optional dependency and no fallback format, so
  every environment produces identical bytes.
* Bounds travel as exact rationals ``[numerator, denominator]`` that are always
  **greater than or equal to** the declared float (see :func:`float_to_rational_pair`).
* The envelope uses the DSSE v1 pre-authentication encoding, but is DSSE-*style*: the
  payload is hex-encoded rather than base64 JSON.  The reference scheme is an
  HMAC-SHA256 message authentication code with a shared key.  It provides integrity
  and authenticity among key holders; it is **not** a public-key signature and gives
  no non-repudiation.  Chapters that speak of "signed" receipts should be read
  accordingly, or an asymmetric scheme substituted.
"""
from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Tuple

from .core import Receipt

SCHEMA_VERSION = "vdp-receipt-v1.0"
PAYLOAD_TYPE = "application/vnd.vdp.receipt+cbor"
MAC_ALG = "HMAC-SHA256"
DENOMINATOR_LIMIT = 1 << 64


# ----------------------------------------------------------------------------- rationals

def float_to_rational_pair(val: float, max_denominator: int = DENOMINATOR_LIMIT) -> Tuple[int, int]:
    """Exact-or-outward rational for a non-negative finite float.

    If the float's exact value has denominator <= ``max_denominator`` it is returned
    unchanged (lossless).  Otherwise the value is rounded **up** to a multiple of
    ``1/max_denominator``.  The result is never smaller than ``val``, and positive
    inputs never become zero, so a serialized bound cannot understate the declared one.
    """
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"bound must be a number, got {type(val).__name__}")
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Receipt bounds must be finite and non-negative, got {val}")
    exact = Fraction(val)
    if exact.denominator <= max_denominator:
        return exact.numerator, exact.denominator
    num = -((-exact.numerator * max_denominator) // exact.denominator)  # ceil
    frac = Fraction(num, max_denominator)
    return frac.numerator, frac.denominator


# ----------------------------------------------------------------- deterministic CBOR subset

def _head(major: int, n: int) -> bytes:
    if n < 24:
        return bytes([(major << 5) | n])
    for ai, size in ((24, 1), (25, 2), (26, 4), (27, 8)):
        if n < (1 << (8 * size)):
            return bytes([(major << 5) | ai]) + n.to_bytes(size, "big")
    raise OverflowError("argument exceeds 64 bits")


def _bignum(tag: int, n: int) -> bytes:
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0xC0 | tag]) + _head(2, len(raw)) + raw


def cbor_encode(obj: Any) -> bytes:
    """Deterministic CBOR for the receipt subset.  Raises TypeError for anything else."""
    if obj is True:
        return b"\xf5"
    if obj is False:
        return b"\xf4"
    if isinstance(obj, int):
        if 0 <= obj < (1 << 64):
            return _head(0, obj)
        if -(1 << 64) <= obj < 0:
            return _head(1, -1 - obj)
        return _bignum(2, obj) if obj > 0 else _bignum(3, -1 - obj)
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        return _head(3, len(raw)) + raw
    if isinstance(obj, (bytes, bytearray)):
        return _head(2, len(obj)) + bytes(obj)
    if isinstance(obj, (list, tuple)):
        return _head(4, len(obj)) + b"".join(cbor_encode(x) for x in obj)
    if isinstance(obj, dict):
        items = sorted(((cbor_encode(k), cbor_encode(v)) for k, v in obj.items()), key=lambda kv: kv[0])
        keys = [k for k, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate map keys")
        return _head(5, len(items)) + b"".join(k + v for k, v in items)
    raise TypeError(f"unsupported type for deterministic wire encoding: {type(obj).__name__}")


def _read_arg(data: bytes, pos: int, ai: int) -> Tuple[int, int]:
    if ai < 24:
        return ai, pos
    if ai in (24, 25, 26, 27):
        size = 1 << (ai - 24)
        if pos + size > len(data):
            raise ValueError("truncated input")
        return int.from_bytes(data[pos:pos + size], "big"), pos + size
    raise ValueError("indefinite or reserved length is not allowed")


def _decode(data: bytes, pos: int, depth: int) -> Tuple[Any, int]:
    if depth > 32:
        raise ValueError("nesting too deep")
    if pos >= len(data):
        raise ValueError("truncated input")
    b = data[pos]
    major, ai = b >> 5, b & 31
    pos += 1
    if major == 7:
        if ai == 20:
            return False, pos
        if ai == 21:
            return True, pos
        raise ValueError("unsupported simple value or float")
    if major == 6:
        tag, pos = _read_arg(data, pos, ai)
        if tag not in (2, 3):
            raise ValueError("unsupported tag")
        raw, pos = _decode(data, pos, depth + 1)
        if not isinstance(raw, bytes):
            raise ValueError("bignum payload must be a byte string")
        n = int.from_bytes(raw, "big")
        return (n if tag == 2 else -1 - n), pos
    n, pos = _read_arg(data, pos, ai)
    if major == 0:
        return n, pos
    if major == 1:
        return -1 - n, pos
    if major in (2, 3):
        if pos + n > len(data):
            raise ValueError("truncated input")
        raw = data[pos:pos + n]
        return (raw if major == 2 else raw.decode("utf-8")), pos + n
    if major == 4:
        out: List[Any] = []
        for _ in range(n):
            v, pos = _decode(data, pos, depth + 1)
            out.append(v)
        return out, pos
    d: Dict[str, Any] = {}
    for _ in range(n):
        k, pos = _decode(data, pos, depth + 1)
        if not isinstance(k, str):
            raise ValueError("only text map keys are supported")
        v, pos = _decode(data, pos, depth + 1)
        d[k] = v
    return d, pos


def cbor_decode(data: bytes) -> Any:
    """Strict decoder: rejects trailing bytes and any encoding that is not the canonical one."""
    try:
        value, pos = _decode(bytes(data), 0, 0)
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8: {exc}") from exc
    if pos != len(data):
        raise ValueError("trailing bytes")
    if cbor_encode(value) != bytes(data):
        raise ValueError("non-canonical encoding")
    return value


# ---------------------------------------------------------------------------- receipts

def canonical_receipt_dict(rcpt: Receipt) -> Dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "step_id": rcpt.step_id,
        "domain": rcpt.domain,
        "bounds": {
            "loss": list(float_to_rational_pair(rcpt.loss)),
            "kappa": list(float_to_rational_pair(rcpt.kappa)),
            "uncertainty": list(float_to_rational_pair(rcpt.uncertainty)),
        },
        "regime": rcpt.regime,
        "invariant_ok": bool(rcpt.invariant_ok),
        "witness_cid": f"sha256:{rcpt.witness_hash}",
    }


def encode_deterministic_wire(payload: Dict[str, Any]) -> bytes:
    return cbor_encode(payload)


def decode_receipt_wire(wire: bytes) -> Dict[str, Any]:
    """Decode a receipt payload; bounds are returned as ``fractions.Fraction``."""
    doc = cbor_decode(wire)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_VERSION:
        raise ValueError("not a vdp-receipt-v1.0 payload")
    bounds = doc.get("bounds")
    if not isinstance(bounds, dict):
        raise ValueError("missing bounds")
    out = dict(doc)
    out["bounds"] = {}
    for k, pair in bounds.items():
        if (not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in pair)
                or pair[0] < 0 or pair[1] <= 0):
            raise ValueError(f"malformed rational bound for {k!r}")
        out["bounds"][k] = Fraction(pair[0], pair[1])
    return out


def compute_content_id(wire_bytes: bytes) -> str:
    """Content identifier of the payload bytes: ``sha256:<hex>`` (not an IPFS CID)."""
    return f"sha256:{hashlib.sha256(wire_bytes).hexdigest()}"


def _pae(payload_type: str, wire: bytes) -> bytes:
    t = payload_type.encode("utf-8")
    return b"DSSEv1 %d %s %d " % (len(t), t, len(wire)) + wire


@dataclass(frozen=True)
class DSSEEnvelope:
    payload_type: str
    payload_hex: str
    content_id: str
    signatures: List[Dict[str, str]]


def sign_receipt(rcpt: Receipt, key_id: str, secret_key: bytes) -> DSSEEnvelope:
    """Authenticate a receipt with HMAC-SHA256 under a shared key (see module docstring)."""
    if not isinstance(secret_key, (bytes, bytearray)) or len(secret_key) == 0:
        raise ValueError("secret_key must be non-empty bytes")
    wire = encode_deterministic_wire(canonical_receipt_dict(rcpt))
    mac = hmac.new(bytes(secret_key), _pae(PAYLOAD_TYPE, wire), hashlib.sha256).hexdigest()
    return DSSEEnvelope(PAYLOAD_TYPE, wire.hex(), compute_content_id(wire),
                        [{"keyid": key_id, "sig": mac, "alg": MAC_ALG}])


def verify_envelope(env: DSSEEnvelope, secret_key: bytes) -> bool:
    """True iff the payload is canonical, matches its content id, and carries a valid MAC."""
    if env.payload_type != PAYLOAD_TYPE or not secret_key:
        return False
    try:
        wire = bytes.fromhex(env.payload_hex)
        decode_receipt_wire(wire)
    except ValueError:
        return False
    if compute_content_id(wire) != env.content_id:
        return False
    expected = hmac.new(bytes(secret_key), _pae(env.payload_type, wire), hashlib.sha256).hexdigest()
    return any(isinstance(s, dict) and s.get("alg") == MAC_ALG and isinstance(s.get("sig"), str)
               and s["sig"].isascii() and hmac.compare_digest(s["sig"], expected)
               for s in env.signatures)
