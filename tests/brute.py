"""Brute force over vertices: the reference for small problems.

With x >= 0 the feasible region has no lines, so it is empty exactly when it has no vertex,
and when the problem is bounded the best vertex is optimal.
"""

from fractions import Fraction
from itertools import combinations


def solve_square(M, rhs):
    n = len(M)
    A = [list(r) + [v] for r, v in zip(M, rhs)]
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return None
        A[c], A[p] = A[p], A[c]
        A[c] = [v / A[c][c] for v in A[c]]
        for r in range(n):
            if r != c and A[r][c]:
                f = A[r][c]
                A[r] = [v - f * w for v, w in zip(A[r], A[c])]
    return [A[i][-1] for i in range(n)]


def feasible(lp, x):
    if any(v < 0 for v in x):
        return False
    for a, sense, b in lp.rows:
        lhs = sum(ai * xi for ai, xi in zip(a, x))
        if (sense == "<=" and lhs > b) or (sense == ">=" and lhs < b) or (sense == "=" and lhs != b):
            return False
    return True


def vertices(lp):
    n = lp.n
    cons = [(a, b) for a, _, b in lp.rows]
    cons += [([Fraction(int(i == j)) for i in range(n)], Fraction(0)) for j in range(n)]
    for combo in combinations(range(len(cons)), n):
        x = solve_square([cons[i][0] for i in combo], [cons[i][1] for i in combo])
        if x is not None and feasible(lp, x):
            yield x


def best_vertex(lp):
    best = None
    for x in vertices(lp):
        v = sum(c * xi for c, xi in zip(lp.c, x))
        if best is None or v > best:
            best = v
    return best
