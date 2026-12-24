"""Exact (rational) forward and Bayesian-reverse kernels of a three-bin coupling (Chapter 11, App. 11A).

Everything is computed with ``fractions.Fraction`` from integer counts, so identities such
as ``p_old B = p_young`` hold exactly rather than to a tolerance.  This module performs
arithmetic on a contingency table.  It says nothing about how the table was built or whether
it measures biological aging (cohort sampling, binning thresholds, cell-type composition and
site selection are outside its scope).
"""
from __future__ import annotations

from fractions import Fraction
from typing import List, Sequence

from .core import VDPRejection

Dist = List[Fraction]
Matrix = List[List[Fraction]]


class OperatorDomainError(VDPRejection):
    """An operator was applied to a distribution other than the one its identity is declared for."""


class Coupling:
    """Young-by-old count table N (rows: younger bin, columns: older bin; bins ordered low < high)."""

    def __init__(self, counts: Sequence[Sequence[int]]):
        n = len(counts)
        if n == 0 or any(len(row) != n for row in counts):
            raise ValueError("counts must be a non-empty square table")
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 0 for row in counts for c in row):
            raise ValueError("counts must be non-negative integers")
        self.N = [list(r) for r in counts]
        self.k = n
        self.rows = [sum(r) for r in self.N]
        self.cols = [sum(self.N[i][j] for i in range(n)) for j in range(n)]
        self.n = sum(self.rows)
        if self.n == 0 or min(self.rows) == 0 or min(self.cols) == 0:
            raise ValueError("Def. 11A.1 requires strictly positive row and column sums")

    @property
    def p_young(self) -> Dist:
        return [Fraction(r, self.n) for r in self.rows]

    @property
    def p_old(self) -> Dist:
        return [Fraction(c, self.n) for c in self.cols]

    @property
    def forward(self) -> Matrix:
        """M_ij = N_ij / r_i (row-stochastic; p_young M = p_old)."""
        return [[Fraction(self.N[i][j], self.rows[i]) for j in range(self.k)] for i in range(self.k)]

    @property
    def reverse(self) -> Matrix:
        """B_ji = N_ij / c_j (row-stochastic; p_old B = p_young)."""
        return [[Fraction(self.N[i][j], self.cols[j]) for i in range(self.k)] for j in range(self.k)]

    @property
    def round_trip(self) -> Matrix:
        M, B = self.forward, self.reverse
        return [[sum(M[i][j] * B[j][l] for j in range(self.k)) for l in range(self.k)] for i in range(self.k)]

    @property
    def mobility(self) -> Fraction:
        return Fraction(self.n - sum(self.N[i][i] for i in range(self.k)), self.n)

    @property
    def net_flux(self) -> Fraction:
        return sum((Fraction(self.N[i][j] - self.N[j][i], self.n)
                    for i in range(self.k) for j in range(i + 1, self.k)), Fraction(0))

    @property
    def rate_asymmetry(self) -> Fraction:
        M = self.forward
        return sum((M[i][j] - M[j][i] for i in range(self.k) for j in range(i + 1, self.k)), Fraction(0))

    @property
    def recoverability(self) -> Fraction:
        R, py = self.round_trip, self.p_young
        return sum((py[i] * R[i][i] for i in range(self.k)), Fraction(0))

    @property
    def round_trip_defect(self) -> Fraction:
        return 1 - self.recoverability

    def apply_forward(self, p: Sequence[Fraction]) -> Dist:
        """p M, allowed only on the younger marginal, the domain of the identity p_young M = p_old."""
        self._require(p, self.p_young, "forward kernel M", "younger")
        M = self.forward
        return [sum((p[i] * M[i][j] for i in range(self.k)), Fraction(0)) for j in range(self.k)]

    def apply_reverse(self, p: Sequence[Fraction]) -> Dist:
        """p B, allowed only on the older marginal, the domain of the identity p_old B = p_young."""
        self._require(p, self.p_old, "Bayesian reverse kernel B", "older")
        B = self.reverse
        return [sum((p[j] * B[j][i] for j in range(self.k)), Fraction(0)) for i in range(self.k)]

    @staticmethod
    def _require(p: Sequence[Fraction], declared: Dist, name: str, which: str) -> None:
        if len(p) != len(declared) or any(Fraction(a) != b for a, b in zip(p, declared)):
            raise OperatorDomainError(
                f"OPERATOR DOMAIN VIOLATION: {name} is declared on the {which} marginal; "
                "applying it elsewhere has no interpretation as a biological process")
