"""An independent checker for solver results. It shares no code with the solver.

Each status has a certificate that can be checked with a few exact dot products:

optimal     x is feasible, y is dual feasible (A^T y >= c with the row signs), and
            c.x == b.y, so by weak duality no feasible point does better.
infeasible  y has the row signs, A^T y >= 0 and b.y < 0. For any x >= 0 that met every row,
            0 <= y.(A x) <= y.b < 0 would follow, which is impossible.
unbounded   x is feasible, the ray d is >= 0, A d keeps every row's direction (<= 0 for <=,
            >= 0 for >=, = 0 for =) and c.d > 0, so x + t d stays feasible as c.x grows.
"""

from __future__ import annotations

from fractions import Fraction


class CertificateError(Exception):
    pass


def _dot(u, v) -> Fraction:
    total = Fraction(0)
    for a, b in zip(u, v, strict=True):
        total += a * b
    return total


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise CertificateError(msg)


def _check_feasible(lp, x) -> None:
    _need(x is not None and len(x) == lp.n, "x has the wrong length")
    _need(all(v >= 0 for v in x), "x has a negative entry")
    for i, (a, sense, b) in enumerate(lp.rows):
        lhs = _dot(a, x)
        ok = lhs <= b if sense == "<=" else lhs >= b if sense == ">=" else lhs == b
        _need(ok, f"x breaks row {i}")


def _check_dual_signs(lp, y) -> None:
    _need(y is not None and len(y) == lp.m, "y has the wrong length")
    for i, (_, sense, _) in enumerate(lp.rows):
        if sense == "<=":
            _need(y[i] >= 0, f"y[{i}] must be >= 0")
        elif sense == ">=":
            _need(y[i] <= 0, f"y[{i}] must be <= 0")


def _column_dots(lp, y) -> list[Fraction]:
    return [_dot((row[0][j] for row in lp.rows), y) if lp.m else Fraction(0)
            for j in range(lp.n)]


def check(lp, result) -> None:
    """Raises CertificateError unless the result proves its status."""
    status = result.status
    if status == "optimal":
        _check_feasible(lp, result.x)
        _check_dual_signs(lp, result.y)
        aty = _column_dots(lp, result.y)
        _need(all(v >= c for v, c in zip(aty, lp.c)), "y is not dual feasible")
        primal = _dot(lp.c, result.x)
        dual = _dot([b for _, _, b in lp.rows], result.y)
        _need(primal == dual, f"duality gap: {primal} != {dual}")
        _need(result.value == primal, "the reported value is not c.x")
    elif status == "infeasible":
        _check_dual_signs(lp, result.y)
        _need(all(v >= 0 for v in _column_dots(lp, result.y)), "A^T y has a negative entry")
        _need(_dot([b for _, _, b in lp.rows], result.y) < 0, "b.y is not negative")
    elif status == "unbounded":
        _check_feasible(lp, result.x)
        d = result.ray
        _need(d is not None and len(d) == lp.n, "ray has the wrong length")
        _need(all(v >= 0 for v in d), "ray has a negative entry")
        for i, (a, sense, _) in enumerate(lp.rows):
            ad = _dot(a, d)
            ok = ad <= 0 if sense == "<=" else ad >= 0 if sense == ">=" else ad == 0
            _need(ok, f"the ray leaves row {i}")
        _need(_dot(lp.c, d) > 0, "the objective doesn't grow along the ray")
    else:
        raise CertificateError(f"unknown status {status!r}")
