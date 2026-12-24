"""Chapter-level checks.  Each test recomputes the book's numbers independently and then
passes the *computed* values through a capsule.  Fixtures marked SYNTHETIC are illustrative
inputs, not data from any study."""
import cmath
import math
from fractions import Fraction

import numpy as np
import pytest

from vdp import (Coupling, GaloisCapsule, GateRejected, GluingDefect, OperatorDomainError,
                 check_interface_gluing, compose_receipts, composite_provenance,
                 provenance_class, sign_receipt, verify_envelope)


# ----------------------------------------------------------------------------- helpers

def is_unitary(op, tol=1e-9):
    op = np.asarray(op, dtype=complex)
    return np.allclose(op.conj().T @ op, np.eye(op.shape[0]), atol=tol)


def nonexpansive(op, tol=1e-9):
    return np.linalg.norm(np.asarray(op, dtype=complex), ord=2) <= 1.0 + tol


def proper_rotation(R, tol=1e-9):
    R = np.asarray(R, dtype=float)
    return R.shape == (3, 3) and np.allclose(R.T @ R, np.eye(3), atol=tol) and math.isclose(
        float(np.linalg.det(R)), 1.0, abs_tol=tol)


def rodrigues(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


# ------------------------------------------------------------- Ch. 5 (Table 12.1, rows 1 and 3)

def test_ch05_octant_holonomy_and_berry_phase():
    N_, A, B = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    # parallel transport along a great-circle arc p -> q is the rotation about p x q by the arc angle
    legs = [(N_, A), (A, B), (B, N_)]
    R = np.eye(3)
    for p, q in legs:
        R = rodrigues(np.cross(p, q), math.acos(float(p @ q))) @ R
    v0 = np.array([1.0, 0, 0])                    # tangent at N pointing toward A
    v1 = R @ v0
    area = math.pi / 2                            # Girard: 3 right angles minus pi
    assert is_unitary(R) and math.isclose(np.linalg.norm(v1), 1.0)
    assert np.allclose(v1, [0, 1, 0], atol=1e-12)                       # chapter: returns (0, 1, 0)
    assert math.isclose(math.acos(float(v0 @ v1)), area, rel_tol=1e-12)  # rotation angle = enclosed area

    def spin_half(theta, phi):
        return np.array([math.cos(theta / 2), cmath.exp(1j * phi) * math.sin(theta / 2)])
    kets = [spin_half(0, 0), spin_half(math.pi / 2, 0), spin_half(math.pi / 2, math.pi / 2)]
    bargmann = 1.0 + 0j
    for a, b in zip(kets, kets[1:] + kets[:1]):
        bargmann *= np.vdot(a, b)
    berry = -cmath.phase(bargmann)
    assert math.isclose(abs(berry), area / 2, rel_tol=1e-12)            # |gamma| = Omega / 2

    cap = GaloisCapsule("Octant", max_loss=0.0, max_uncertainty=0.0, invariant_fn=is_unitary,
                        max_composite_loss=0.0)
    rcpt = cap.verify_and_commit("transport_loop", "S2->S2", R, loss=0.0, kappa=1.0,
                                 uncertainty=0.0, regime="M")
    assert rcpt.regime == "M" and provenance_class(rcpt.regime) == "Formal"


def test_ch05_pca_nested_reduction():
    eig = np.array([5.0, 3.0, 2.0, 1.0])
    loss1 = math.sqrt(eig[3])                     # RMS of the variance removed by R4 -> R3
    loss2 = math.sqrt(eig[2])                     # evaluated on the 3-D output of step 1
    exact_total = math.sqrt(eig[2] + eig[3])      # orthogonality: sqrt(1 + 2)
    cap = GaloisCapsule("PCA_Chain", max_loss=1.5, max_uncertainty=0.0, max_composite_loss=2.5,
                        invariant_fn=nonexpansive)
    P3, P2 = np.diag([1.0, 1, 1, 0]), np.diag([1.0, 1, 0, 0])
    r1 = cap.verify_and_commit("PCA_4_to_3", "R4->R3", P3, loss=loss1, kappa=1.0, uncertainty=0.0, regime="M")
    r2 = cap.verify_and_commit("PCA_3_to_2", "R3->R2", P2, loss=loss2, kappa=1.0, uncertainty=0.0, regime="M")
    cert, eps, regime = compose_receipts([r1, r2])
    assert math.isclose(cert, 1 + math.sqrt(2)) and eps == 0.0 and regime == "M"
    assert math.isclose(exact_total, math.sqrt(3)) and exact_total <= cert      # certificate is a valid bound
    # Prop. 5A.3 closed form: sum_k l_k prod_{j>k} kappa_j
    assert math.isclose(cert, loss1 * 1.0 + loss2)


def test_ch05_uncertainty_is_typed_separately_from_loss():
    # SYNTHETIC declared sampling uncertainties: they must not leak into the structural-loss certificate.
    cap = GaloisCapsule("PCA_Sampled", max_loss=1.5, max_uncertainty=0.1)
    r1 = cap.verify_and_commit("a", "R4->R3", "P3", loss=1.0, kappa=1.0, uncertainty=0.015, regime="S")
    r2 = cap.verify_and_commit("b", "R3->R2", "P2", loss=math.sqrt(2), kappa=1.0, uncertainty=0.020, regime="S")
    l_cert, u_cert, regime = compose_receipts([r1, r2])
    assert math.isclose(l_cert, 1 + math.sqrt(2)) and math.isclose(u_cert, 0.035) and regime == "S"
    q = compose_receipts([r1, r2], error_model="quadrature")[1]
    assert math.isclose(q, math.hypot(0.020, 0.015))


# ------------------------------------------------------------------ Ch. 6 (Table 12.1, row 2)

def test_ch06_cuberoot_six_step_chain():
    omega = cmath.exp(2j * math.pi / 3)
    C = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=complex)           # cyclic monodromy on C^3
    k, n = np.arange(3)[:, None], np.arange(3)[None, :]
    F = np.exp(+2j * math.pi * k * n / 3) / math.sqrt(3)
    D = F @ C @ F.conj().T
    assert np.allclose(D, np.diag([1.0, omega, omega ** 2]))
    P01 = np.diag([1.0, 1.0, 0.0])
    expected_sq = float(np.trace(np.eye(3) - P01).real / 3.0)    # E||(I-P)v||^2 for isotropic unit v
    rms = math.sqrt(expected_sq)                                 # the quantity the composition bound uses
    assert math.isclose(expected_sq, 1 / 3) and math.isclose(rms, 1 / math.sqrt(3))
    kappa5 = float(np.linalg.norm(P01, ord=2))
    cap = GaloisCapsule("CubeRoot", max_loss=0.6, max_uncertainty=0.0, invariant_fn=nonexpansive,
                        max_composite_loss=0.6)
    steps = [("Step1", C, 0.0, 1.0), ("Step2", C, 0.0, 1.0), ("Step3", F, 0.0, 1.0),
             ("Step4", D, 0.0, 1.0), ("Step5", P01, rms, kappa5),
             ("Step6", np.eye(3), 0.0, 1.0)]                      # step 6 changes the base only
    chain = []
    for name, op, loss, kap in steps:
        if loss == 0.0:
            assert is_unitary(op)                                   # lossless steps are checked, not assumed
        chain.append(cap.verify_and_commit(name, name, op, loss=loss, kappa=kap, uncertainty=0.0, regime="M"))
    l_tot, eps_tot, regime = compose_receipts(chain)
    assert math.isclose(l_tot, 1 / math.sqrt(3)) and not math.isclose(l_tot, 1 / 3)
    assert eps_tot == 0.0 and regime == "M"
    # the budget is on the RMS loss: declaring the expected squared loss instead would be a unit error
    assert math.isclose(l_tot ** 2, expected_sq)


# --------------------------------------------------------------- Ch. 10 (Table 12.1, row 5)

R_PROPER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _generator_capsule():
    return GaloisCapsule("C_gen", max_loss=0.5, max_uncertainty=0.2, invariant_fn=proper_rotation)


def test_ch10_se3_gate_accepts_proper_rotation():
    r = _generator_capsule().verify_and_commit("SE3_Flow", "SE(3)", R_PROPER.tolist(), loss=0.12,
                                               kappa=0.9, uncertainty=0.05, regime="S")
    assert r.invariant_ok
    env = sign_receipt(r, key_id="key-01", secret_key=b"secret")
    assert verify_envelope(env, secret_key=b"secret")


@pytest.mark.parametrize("name,bad", [
    ("reflection", np.diag([1.0, 1.0, -1.0])),                 # det = -1: chirality inversion
    ("scaling", np.diag([2.0, 0.5, 1.0])),                     # det = +1 but not orthogonal
    ("shear", np.array([[1.0, 5.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
    ("improper_rotation", -np.eye(3)),                         # inversion, det = -1
])
def test_ch10_se3_gate_rejects_non_rotations(name, bad):
    cap = _generator_capsule()
    with pytest.raises(GateRejected, match="GATE REJECTED"):
        cap.verify_and_commit(name, "SE(3)", bad.tolist(), loss=0.1, kappa=1.0, uncertainty=0.0, regime="S")
    assert cap.ledger == ()                                    # nothing was committed


def test_ch10_simulation_vs_assay_interface():
    # SYNTHETIC predicted and measured affinities in the same units (kcal/mol); no study is implied.
    predicted, measured, tol = -9.1, -8.8, 0.5
    assert check_interface_gluing(abs(predicted - measured), tol) == pytest.approx(0.3)
    with pytest.raises(GluingDefect, match="GLUING DEFECT"):
        check_interface_gluing(abs(predicted - (-7.0)), tol)


# --------------------------------------------------------------- Ch. 11 (Table 12.1, row 6)

ADIPOSE = [[7689, 434, 0], [67, 2893, 29], [0, 466, 955]]


def test_ch11_adipose_methylation_audit():
    c = Coupling(ADIPOSE)
    assert c.n == 12533 and c.rows == [8123, 2989, 1421] and c.cols == [7756, 3793, 984]
    assert c.mobility == Fraction(996, 12533) and math.isclose(float(c.mobility), 0.0795, abs_tol=5e-5)
    assert c.net_flux == Fraction(-70, 12533) and math.isclose(float(c.net_flux), -0.0056, abs_tol=5e-5)
    assert math.isclose(float(c.rate_asymmetry), -0.2872, abs_tol=5e-5)
    assert math.isclose(float(c.recoverability), 0.8669, abs_tol=5e-5)
    assert math.isclose(float(c.round_trip_defect), 0.1331, abs_tol=5e-5)
    per_bin = [float(c.round_trip[i][i]) for i in range(3)]
    assert np.allclose(per_bin, [0.9445, 0.7387, 0.6925], atol=5e-5)
    assert c.apply_forward(c.p_young) == c.p_old and c.apply_reverse(c.p_old) == c.p_young   # exact identities
    # both summaries are negative: the table shows a difference of emphasis, not a sign reversal
    assert c.rate_asymmetry < 0 and c.net_flux < 0 and abs(c.net_flux) < Fraction(1, 100) < abs(c.rate_asymmetry)

    # independent floating-point cross-check
    N = np.array(ADIPOSE, float)
    M, B = N / N.sum(1, keepdims=True), (N / N.sum(0, keepdims=True)).T
    assert math.isclose(float((N.sum(1) / N.sum()) @ np.diag(M @ B)), float(c.recoverability), rel_tol=1e-12)


def test_ch11_operator_domain_violation_is_flagged():
    c = Coupling(ADIPOSE)
    with pytest.raises(OperatorDomainError, match="OPERATOR DOMAIN VIOLATION"):
        c.apply_reverse(c.p_young)                 # B evaluated on the younger marginal
    with pytest.raises(OperatorDomainError):
        c.apply_forward(c.p_old)
    wrong = [sum(c.p_young[i] * c.reverse[i][l] for i in range(3)) for l in range(3)]   # what the misuse would give
    assert wrong != c.p_young and wrong != c.p_old


def test_ch11_exact_recovery_criterion():
    # Prop. 11A.1: R = I iff every old-bin column has at most one positive entry
    c = Coupling([[5, 0, 0], [0, 3, 0], [0, 0, 2]])
    assert c.round_trip == [[1, 0, 0], [0, 1, 0], [0, 0, 1]] and c.round_trip_defect == 0
    assert Coupling([[5, 1, 0], [0, 3, 0], [0, 0, 2]]).round_trip_defect > 0


def test_ch11_discordance_gate_synthetic_fixtures():
    # SYNTHETIC values; no intervention study is represented.  l is a placeholder: no reconstruction
    # target is declared for a clock projection, so no structural loss is being asserted (Sec. 11.6.2).
    gate = GaloisCapsule("Discordance_Gate", max_loss=0.0, max_uncertainty=0.1,
                         invariant_fn=lambda o: o["delta_clock"] < 0 and o["delta_embedding"] < 0)
    ok = gate.verify_and_commit("concordant_synthetic", "clock->embedding",
                                {"delta_clock": -2.0, "delta_embedding": -0.5},
                                loss=0.0, kappa=1.0, uncertainty=0.02, regime="S")
    assert ok.invariant_ok and ok.regime == "S" and provenance_class(ok.regime) == "Empirical"
    with pytest.raises(GateRejected, match="GATE REJECTED"):
        gate.verify_and_commit("discordant_synthetic", "embedding->embedding",
                               {"delta_clock": -4.0, "delta_embedding": +3.0},
                               loss=0.0, kappa=1.0, uncertainty=0.04, regime="S")


def test_ch11_cross_species_interface_defect():
    # SYNTHETIC discrepancy 0.2 against a declared tolerance of 0.05
    with pytest.raises(GluingDefect, match="GLUING DEFECT"):
        check_interface_gluing(delta_ij=abs(0.080 - (-0.12)), tol_ij=0.05)


# ---------------------------------------------------------------------- provenance (Prop. 5A.4)

def test_provenance_is_monotone_under_composition():
    cap = GaloisCapsule("Prov", max_loss=1.0, max_uncertainty=1.0)
    m1 = cap.verify_and_commit("m1", "A->B", 1, 0.0, 1.0, 0.0, "M")
    s = cap.verify_and_commit("s", "B->C", 2, 0.0, 1.0, 0.1, "S")
    m2 = cap.verify_and_commit("m2", "C->D", 3, 0.0, 1.0, 0.0, "M")     # exact arithmetic after an empirical step
    assert compose_receipts([m1, s, m2])[2] == "S" and composite_provenance([m1, s, m2]) == "Empirical"
    assert composite_provenance([m1]) == "Formal" and provenance_class("T") == "Formal"
    assert provenance_class("E") == "Empirical"
