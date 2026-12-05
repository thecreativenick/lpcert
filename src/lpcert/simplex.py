"""A two-phase primal simplex method over exact rationals, with Bland's rule.

Rows are first scaled so every right-hand side is >= 0. Then each row gets a slack (<=), a
surplus and an artificial (>=), or an artificial (=). Phase 1 drives the artificials to zero
or proves there is no feasible point; phase 2 optimizes the real objective. Bland's rule
(smallest index enters, ties in the ratio test go to the smallest basic index) can't cycle,
so the method always stops, even on degenerate problems.
"""

from __future__ import annotations

from fractions import Fraction

from .model import LP, Result

ZERO = Fraction(0)
ONE = Fraction(1)


class Tableau:
    def __init__(self, lp: LP):
        self.lp = lp
        n, m = lp.n, lp.m
        self.flip = []  # +1 or -1 per row: the factor the row was multiplied by
        cols: list[str] = ["x"] * n  # kind of each column: x, slack, surplus, art
        self.row_col: list[dict[str, int]] = []
        rows = []
        for a, sense, b in lp.rows:
            f = -1 if b < 0 else 1
            if f < 0:
                sense = {"<=": ">=", ">=": "<=", "=": "="}[sense]
            self.flip.append(f)
            rows.append(([v * f for v in a], sense, b * f))
        extra: list[tuple[int, str, Fraction]] = []  # (row, kind, coefficient)
        for i, (_, sense, _) in enumerate(rows):
            ids = {}
            if sense == "<=":
                ids["slack"] = n + len(extra)
                extra.append((i, "slack", ONE))
            else:
                if sense == ">=":
                    ids["surplus"] = n + len(extra)
                    extra.append((i, "surplus", -ONE))
                ids["art"] = n + len(extra)
                extra.append((i, "art", ONE))
            self.row_col.append(ids)
        cols += [kind for _, kind, _ in extra]
        self.kinds = cols
        width = len(cols)
        self.A = []  # rows of the standard form matrix, plus the right-hand side last
        for i, (a, _, b) in enumerate(rows):
            row = a + [ZERO] * (width - n) + [b]
            for j, (r, _, coef) in enumerate(extra):
                if r == i:
                    row[n + j] = coef
            self.A.append(row)
        self.std = [list(r) for r in self.A]  # untouched copy for computing duals
        self.basis = [ids.get("slack", ids.get("art")) for ids in self.row_col]
        self.pivots = 0

    @property
    def width(self) -> int:
        return len(self.kinds)

    def pivot(self, r: int, col: int) -> None:
        A = self.A
        prow = A[r]
        p = prow[col]
        if p != ONE:
            prow = A[r] = [v / p for v in prow]
        for i, row in enumerate(A):
            if i != r:
                f = row[col]
                if f:
                    A[i] = [v - f * w for v, w in zip(row, prow)]
        self.basis[r] = col
        self.pivots += 1

    def reduced_costs(self, cost: list[Fraction], allowed: list[bool]) -> list[Fraction]:
        """c_j - c_B . column_j for each column (only computed where allowed)."""
        out = []
        for j in range(self.width):
            if not allowed[j]:
                out.append(ZERO)
                continue
            z = sum((cost[b] * self.A[i][j] for i, b in enumerate(self.basis)), ZERO)
            out.append(cost[j] - z)
        return out

    def run(self, cost: list[Fraction], allowed: list[bool]):
        """Maximizes cost over the current basis. Returns None, or an unbounded column."""
        while True:
            red = self.reduced_costs(cost, allowed)
            enter = next((j for j in range(self.width) if allowed[j] and red[j] > 0), None)
            if enter is None:
                return None
            best = None
            for i, row in enumerate(self.A):
                a = row[enter]
                if a > 0:
                    ratio = row[-1] / a
                    key = (ratio, self.basis[i])
                    if best is None or key < best[0]:
                        best = (key, i)
            if best is None:
                return enter
            self.pivot(best[1], enter)

    def solution(self) -> list[Fraction]:
        x = [ZERO] * self.width
        for i, b in enumerate(self.basis):
            x[b] = self.A[i][-1]
        return x

    def duals(self, cost: list[Fraction]) -> list[Fraction]:
        """Solves B^T y = c_B for the standard form rows, by Gaussian elimination."""
        m = len(self.basis)
        # rows of B^T: one equation per basic column j: sum_i std[i][j] * y_i = cost[j]
        M = [[self.std[i][j] for i in range(m)] + [cost[j]] for j in self.basis]
        for c in range(m):
            p = next(r for r in range(c, m) if M[r][c] != 0)
            M[c], M[p] = M[p], M[c]
            pv = M[c][c]
            M[c] = [v / pv for v in M[c]]
            for r in range(m):
                if r != c and M[r][c]:
                    f = M[r][c]
                    M[r] = [v - f * w for v, w in zip(M[r], M[c])]
        return [M[i][-1] for i in range(m)]


def solve(lp: LP) -> Result:
    t = Tableau(lp)
    n, width = lp.n, t.width
    arts = [j for j in range(width) if t.kinds[j] == "art"]

    if arts:
        cost1 = [-ONE if t.kinds[j] == "art" else ZERO for j in range(width)]
        t.run(cost1, [True] * width)
        x = t.solution()
        if any(x[j] > 0 for j in arts):
            y_std = t.duals(cost1)
            y = [f * v for f, v in zip(t.flip, y_std)]
            return Result("infeasible", y=y, pivots=t.pivots)
        # pivot artificials (now at zero) out of the basis; drop rows that are redundant
        for i in range(len(t.basis) - 1, -1, -1):
            if t.kinds[t.basis[i]] != "art":
                continue
            col = next((j for j in range(width) if t.kinds[j] != "art" and t.A[i][j] != 0),
                       None)
            if col is not None:
                t.pivot(i, col)
    redundant = [i for i, b in enumerate(t.basis) if t.kinds[b] == "art"]

    cost = list(lp.c) + [ZERO] * (width - n)
    allowed = [t.kinds[j] != "art" for j in range(width)]
    enter = t.run(cost, allowed)
    x_all = t.solution()
    x = x_all[:n]
    if enter is not None:
        ray_all = [ZERO] * width
        ray_all[enter] = ONE
        for i, b in enumerate(t.basis):
            ray_all[b] = -t.A[i][enter]
        return Result("unbounded", x=x, ray=ray_all[:n], pivots=t.pivots)

    # Duals: the basis may still hold artificials in redundant rows. Their cost is zero in
    # phase 2, so B^T y = c_B still has a solution, and it proves optimality.
    y_std = t.duals([cost[j] if allowed[j] else ZERO for j in range(width)])
    y = [f * v for f, v in zip(t.flip, y_std)]
    value = sum((ci * xi for ci, xi in zip(lp.c, x)), ZERO)
    return Result("optimal", x=x, y=y, value=value, pivots=t.pivots,
                  extra={"redundant_rows": redundant})
