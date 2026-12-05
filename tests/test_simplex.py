import random
from fractions import Fraction as F

import pytest

from brute import best_vertex, feasible
from lpcert import LP, CertificateError, Result, check, solve


def random_lp(rng):
    n = rng.randint(1, 4)
    m = rng.randint(0, 5)
    c = [rng.randint(-5, 5) for _ in range(n)]
    rows = []
    for _ in range(m):
        a = [rng.choice([0, 0, rng.randint(-6, 6)]) for _ in range(n)]
        sense = rng.choice(["<=", "<=", "<=", "<=", ">=", "="])
        rows.append((a, sense, rng.randint(-3, 12)))
    if rng.random() < 0.5:  # a box row, so more problems are bounded
        rows.append(([1] * n, "<=", rng.randint(1, 20)))
    if rng.random() < 0.3 and rows:  # duplicate a row to make degenerate and redundant cases
        rows.append(rows[rng.randrange(len(rows))])
    return LP(c, rows)


@pytest.mark.parametrize("seed", range(60))
def test_random_against_vertex_enumeration(seed):
    rng = random.Random(seed)
    for _ in range(25):
        lp = random_lp(rng)
        res = solve(lp)
        check(lp, res)  # every answer carries a certificate that holds
        best = best_vertex(lp)
        if res.status == "infeasible":
            assert best is None
        elif res.status == "optimal":
            assert res.value == best
        else:
            assert best is not None  # unbounded problems are feasible


def test_beale_cycles_without_blands_rule():
    # Beale's example cycles under the textbook largest-coefficient rule.
    lp = LP([F(3, 4), -20, F(1, 2), -6],
            [([F(1, 4), -8, -1, 9], "<=", 0),
             ([F(1, 2), -12, F(-1, 2), 3], "<=", 0),
             ([0, 0, 1, 0], "<=", 1)])
    res = solve(lp)
    check(lp, res)
    assert res.status == "optimal" and res.value == F(5, 4) == best_vertex(lp)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_klee_minty(n):
    rows = []
    for i in range(1, n + 1):
        a = [2 ** (i - j + 1) for j in range(1, i)] + [1] + [0] * (n - i)
        rows.append((a, "<=", 5 ** i))
    lp = LP([2 ** (n - j) for j in range(1, n + 1)], rows)
    res = solve(lp)
    check(lp, res)
    assert res.value == 5 ** n
    assert res.x == [0] * (n - 1) + [5 ** n]


def test_small_known_problems():
    # a textbook problem with optimum 36 at (2, 6)
    lp = LP([3, 5], [([1, 0], "<=", 4), ([0, 2], "<=", 12), ([3, 2], "<=", 18)])
    res = solve(lp)
    assert (res.status, res.x, res.value) == ("optimal", [2, 6], 36)
    assert res.y == [0, F(3, 2), 1]
    lp = LP([1, 1], [([1, 1], "<=", 1), ([1, 1], ">=", 2)])
    assert solve(lp).status == "infeasible"
    lp = LP([1, -1], [([1, -1], "<=", 1), ([-1, 1], "<=", 1)])
    assert solve(lp).status == "optimal"
    lp = LP([1, 1], [([1, -1], "<=", 1)])
    res = solve(lp)
    assert res.status == "unbounded" and feasible(lp, res.x)
    assert solve(LP([1], [])).status == "unbounded"
    assert solve(LP([-1], [])).value == 0


def test_exact_rationals():
    lp = LP([1, 1], [([3, 1], "<=", 1), ([1, 3], "<=", 1)])
    res = solve(lp)
    assert res.x == [F(1, 4), F(1, 4)] and res.value == F(1, 2)
    with pytest.raises(TypeError):
        LP([0.1], [])
    assert LP(["0.1"], []).c == [F(1, 10)]


def test_checker_rejects_bad_certificates():
    lp = LP([3, 5], [([1, 0], "<=", 4), ([0, 2], "<=", 12), ([3, 2], "<=", 18)])
    good = solve(lp)
    bad = [
        Result("optimal", x=[2, 6], y=[0, 2, 1], value=36),  # duality gap
        Result("optimal", x=[4, 6], y=good.y, value=42),  # infeasible x
        Result("optimal", x=[0, 0], y=[0, 0, 0], value=0),  # y not dual feasible
        Result("optimal", x=[2, 6], y=[-1, F(3, 2), 1], value=36),  # wrong sign
        Result("infeasible", y=[1, 1, 1]),
        Result("unbounded", x=[0, 0], ray=[1, 0]),
        Result("maybe"),
    ]
    for r in bad:
        with pytest.raises(CertificateError):
            check(lp, r)
    lp2 = LP([1, 1], [([1, 1], "<=", 1), ([1, 1], ">=", 2)])
    with pytest.raises(CertificateError):
        check(lp2, Result("infeasible", y=[-1, 1]))  # wrong signs
    check(lp2, Result("infeasible", y=[1, -1]))
