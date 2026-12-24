"""Receipts, Galois capsules, and composition rules of the VDP reference implementation.

Scope (read before relying on this module)
-----------------------------------------
A :class:`GaloisCapsule` enforces *declared* budgets and *declared* predicates and
keeps a hash-chained record of what it accepted.  It does not compute structural
loss, validate an uncertainty model, or check a scientific claim: those remain the
responsibility of the caller, of a proof kernel, or of an experiment (Chapter 10,
Appendix 10A).  Soundness of every receipt is relative to the declarations made
by whoever called :meth:`GaloisCapsule.verify_and_commit`.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Callable, List, Optional, Sequence, Tuple

# Evidence regimes, ordered T < M < S < E (Defs. 5A.3 and 10A.1).  Provenance is
# monotone under composition: the composite regime is the maximum.  Definition
# 10A.1 maps T and M to the Formal class and S and E to the Empirical class;
# unverified execution has no regime of its own and must be declared S or E.
REGIMES = {"T": 0, "M": 1, "S": 2, "E": 3}
FORMAL_REGIMES = frozenset({"T", "M"})
ERROR_MODELS = ("worst_case", "quadrature")


class MalformedReceipt(ValueError):
    """Receipt parameters are not admissible (negative, non-finite, unknown regime...)."""


class VDPRejection(AssertionError):
    """Base class for gate rejections.  Subclasses AssertionError for compatibility."""


class GateRejected(VDPRejection):
    """The capsule's invariant predicate failed."""


class BudgetExceeded(VDPRejection):
    """A declared per-step or composite budget was exceeded."""


class GluingDefect(VDPRejection):
    """An interface discrepancy exceeded its declared tolerance."""


class ChainError(VDPRejection):
    """Consecutive receipts have incompatible declared domains."""


def canonical_bytes(obj: object) -> bytes:
    """Deterministic byte representation of a witness, for content addressing.

    * ``bytes``: used as is.
    * array-likes (``dtype``, ``shape``, ``tobytes``): dtype, shape and raw C-order data.
    * everything else: canonical JSON (sorted keys, no NaN or Infinity).
      Tuples and lists are not distinguished.

    Unsupported objects raise ``TypeError``; there is no ``repr`` fallback, because
    ``repr`` is neither canonical nor complete (NumPy elides large arrays).
    """
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return b"bytes:" + bytes(obj)
    if hasattr(obj, "dtype") and hasattr(obj, "shape") and hasattr(obj, "tobytes"):
        header = json.dumps(
            {"dtype": str(obj.dtype), "shape": [int(s) for s in obj.shape]},
            sort_keys=True, separators=(",", ":"),
        ).encode("ascii")
        return b"ndarray:" + header + b"\n" + obj.tobytes()
    try:
        text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
                          ensure_ascii=False, default=_json_default)
    except ValueError as exc:  # NaN / Infinity
        raise ValueError(f"witness is not canonicalizable: {exc}") from exc
    return b"json:" + text.encode("utf-8")


def _json_default(o: object):
    if isinstance(o, Fraction):
        return {"fraction": [o.numerator, o.denominator]}
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"cannot canonicalize witness of type {type(o).__name__}; "
                    "pass bytes or a JSON-compatible value")


def witness_digest(obj: object) -> str:
    """Full SHA-256 hex digest (64 characters) of :func:`canonical_bytes`."""
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def _is_hex64(s: object) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _check_numbers(loss: object, kappa: object, uncertainty: object, regime: object) -> None:
    for name, v in (("loss", loss), ("kappa", kappa), ("uncertainty", uncertainty)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise MalformedReceipt(f"{name} must be a finite non-negative number, got {v!r}")
    if regime not in REGIMES:
        raise MalformedReceipt(f"regime must be one of {sorted(REGIMES)}, got {regime!r}")


@dataclass(frozen=True)
class Receipt:
    step_id: str
    domain: str          # "source->target" labels are chain-checked; other labels are opaque
    loss: float          # l_k >= 0: declared structural loss (Def. 5A.2)
    kappa: float         # k_k >= 0: declared amplification weight (Def. 5A.2)
    uncertainty: float   # e_k >= 0: declared, typed uncertainty envelope (Def. 5A.3)
    regime: str          # tau_k in {"T","M","S","E"} (Defs. 5A.3, 10A.1)
    invariant_ok: bool   # the capsule's invariant predicate held at commit time
    witness_hash: str    # SHA-256 hex of the canonical witness bytes (Def. 10A.4)

    def __post_init__(self) -> None:
        _check_numbers(self.loss, self.kappa, self.uncertainty, self.regime)
        for name in ("loss", "kappa", "uncertainty"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not isinstance(self.invariant_ok, bool):
            raise MalformedReceipt("invariant_ok must be a bool")
        if not _is_hex64(self.witness_hash):
            raise MalformedReceipt("witness_hash must be a 64-character lowercase hex SHA-256 digest")

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def provenance_class(regime: str) -> str:
    """Two-class rollup of Def. 10A.1: T, M -> 'Formal'; S, E -> 'Empirical'."""
    if regime not in REGIMES:
        raise MalformedReceipt(f"unknown regime {regime!r}")
    return "Formal" if regime in FORMAL_REGIMES else "Empirical"


def _split_domain(domain: str) -> Optional[Tuple[str, str]]:
    if "->" in domain:
        src, _, tgt = domain.partition("->")
        return src.strip(), tgt.strip()
    return None


def compose_receipts(chain: Sequence[Receipt], error_model: str = "worst_case",
                     check_domains: bool = True) -> Tuple[float, float, str]:
    """Certificates of Def. 5A.4 / Prop. 5A.3 for an ordered chain of executed steps.

    Returns ``(L, U, regime)`` with ``L_k = l_k + k_k L_{k-1}``, ``U_k = e_k + k_k U_{k-1}``
    (``worst_case``) or ``U_k^2 = e_k^2 + k_k^2 U_{k-1}^2`` (``quadrature``, valid only for
    an additive zero-mean model with vanishing cross terms), and the maximum regime.
    These are certificates of the recorded history, not the loss of the composite map.

    With ``check_domains``, consecutive receipts whose ``domain`` has the form
    ``"source->target"`` must satisfy ``target == next source``.
    """
    if error_model not in ERROR_MODELS:
        raise ValueError(f"error_model must be one of {ERROR_MODELS}, got {error_model!r}")
    l_tot, u_tot, max_reg = 0.0, 0.0, "T"
    prev: Optional[Receipt] = None
    for r in chain:
        if not isinstance(r, Receipt):
            raise TypeError("chain must contain Receipt objects")
        if check_domains and prev is not None:
            a, b = _split_domain(prev.domain), _split_domain(r.domain)
            if a is not None and b is not None and a[1] != b[0]:
                raise ChainError(f"'{prev.step_id}' ends in '{a[1]}' but '{r.step_id}' starts from '{b[0]}'")
        l_tot = r.loss + r.kappa * l_tot
        u_tot = (math.hypot(r.uncertainty, r.kappa * u_tot) if error_model == "quadrature"
                 else r.uncertainty + r.kappa * u_tot)
        if REGIMES[r.regime] > REGIMES[max_reg]:
            max_reg = r.regime
        prev = r
    return l_tot, u_tot, max_reg


def composite_provenance(chain: Sequence[Receipt]) -> str:
    """'Formal' iff every step is Formal (Prop. 5A.4); one empirical step taints the history."""
    return "Formal" if all(r.regime in FORMAL_REGIMES for r in chain) else "Empirical"


def _genesis(name: str) -> str:
    return hashlib.sha256(b"vdp-ledger-v1:" + name.encode("utf-8")).hexdigest()


def ledger_head(name: str, receipts: Sequence[Receipt]) -> str:
    """Hash-chain head over a receipt sequence; publish it to make a ledger tamper-evident."""
    head = _genesis(name)
    for r in receipts:
        head = hashlib.sha256(bytes.fromhex(head) + bytes.fromhex(r.digest())).hexdigest()
    return head


@dataclass
class GaloisCapsule:
    """A local workflow with a gate, declared budgets, and an append-only ledger.

    ``max_loss`` and ``max_uncertainty`` bound each step.  ``max_composite_loss`` and
    ``max_composite_uncertainty`` (optional) bound the Prop. 5A.3 certificates of the
    whole ledger including the candidate step; set them, because many individually
    admissible steps can compose to an unacceptable bound.
    """
    name: str
    max_loss: float
    max_uncertainty: float
    invariant_fn: Optional[Callable[[object], bool]] = None
    max_composite_loss: Optional[float] = None
    max_composite_uncertainty: Optional[float] = None
    error_model: str = "worst_case"
    enforce_domains: bool = True
    _entries: List[Receipt] = field(default_factory=list, init=False, repr=False)
    _head: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        for n in ("max_loss", "max_uncertainty"):
            v = getattr(self, n)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{n} must be finite and non-negative")
        if self.error_model not in ERROR_MODELS:
            raise ValueError(f"error_model must be one of {ERROR_MODELS}")
        self._head = _genesis(self.name)

    @property
    def ledger(self) -> Tuple[Receipt, ...]:
        """Read-only view of the accepted receipts."""
        return tuple(self._entries)

    @property
    def head(self) -> str:
        """Hash-chain head; equals ``ledger_head(self.name, self.ledger)``."""
        return self._head

    def verify_and_commit(self, step_id: str, domain: str, state: object, loss: float,
                          kappa: float, uncertainty: float, regime: str) -> Receipt:
        """Check a declared step and, only if every check passes, append its receipt."""
        try:
            _check_numbers(loss, kappa, uncertainty, regime)
        except MalformedReceipt as exc:
            raise MalformedReceipt(f"[{self.name}] Malformed receipt parameters at {step_id}: {exc}") from exc
        inv_ok = True if self.invariant_fn is None else bool(self.invariant_fn(state))
        if not inv_ok:
            raise GateRejected(f"[{self.name}] GATE REJECTED '{step_id}': Symmetry/invariant violated.")
        if loss > self.max_loss or uncertainty > self.max_uncertainty:
            raise BudgetExceeded(
                f"[{self.name}] BUDGET EXCEEDED at '{step_id}': "
                f"l={loss} (max {self.max_loss}), e={uncertainty} (max {self.max_uncertainty})")
        rcpt = Receipt(step_id, domain, loss, kappa, uncertainty, regime, inv_ok, witness_digest(state))
        l_c, u_c, _ = compose_receipts([*self._entries, rcpt], self.error_model,
                                       check_domains=self.enforce_domains)
        if self.max_composite_loss is not None and l_c > self.max_composite_loss:
            raise BudgetExceeded(f"[{self.name}] COMPOSITE LOSS EXCEEDED at '{step_id}': "
                                 f"L={l_c} (max {self.max_composite_loss})")
        if self.max_composite_uncertainty is not None and u_c > self.max_composite_uncertainty:
            raise BudgetExceeded(f"[{self.name}] COMPOSITE UNCERTAINTY EXCEEDED at '{step_id}': "
                                 f"U={u_c} (max {self.max_composite_uncertainty})")
        self._entries.append(rcpt)
        self._head = hashlib.sha256(bytes.fromhex(self._head) + bytes.fromhex(rcpt.digest())).hexdigest()
        return rcpt


def check_interface_gluing(delta_ij: float, tol_ij: float, delta_ijk: float = 0.0,
                           tol_ijk: float = 0.0, c_rec: float = 1.0) -> float:
    """delta-compatible interface check (Def. 6A.7) with the conditional bound of Remark 6A.8a.

    Raises :class:`GluingDefect` if a defect exceeds its tolerance.  Otherwise returns
    ``c_rec * max(delta_ij, delta_ijk)``, i.e. ``error <= C_R * D`` with ``D`` the largest
    supplied defect.  ``c_rec = 1`` is the constant of Prop. 6A.8 (partition-of-unity
    averaging) only; any other reconstruction operator needs an independently proved
    stability constant.
    """
    for n, v in (("delta_ij", delta_ij), ("tol_ij", tol_ij), ("delta_ijk", delta_ijk),
                 ("tol_ijk", tol_ijk), ("c_rec", c_rec)):
        if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{n} must be finite and non-negative, got {v!r}")
    if delta_ij > tol_ij or delta_ijk > tol_ijk:
        raise GluingDefect(f"GLUING DEFECT: delta_ij={delta_ij:.4f} (tol {tol_ij:.4f}), "
                           f"delta_ijk={delta_ijk:.4f} (tol {tol_ijk:.4f})")
    return c_rec * max(delta_ij, delta_ijk)
