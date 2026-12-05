"""The problem and result types shared by the solver and the checker."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Sequence

SENSES = ("<=", ">=", "=")


def frac(v) -> Fraction:
    if isinstance(v, float):
        raise TypeError("use int, Fraction or a decimal string, not float")
    return Fraction(v)


@dataclass
class LP:
    """maximize c.x subject to rows a.x (<=, >= or =) b and x >= 0, all in exact rationals."""

    c: list[Fraction]
    rows: list[tuple[list[Fraction], str, Fraction]]

    def __init__(self, c: Sequence, rows: Sequence[tuple[Sequence, str, object]]):
        self.c = [frac(v) for v in c]
        self.rows = []
        for a, sense, b in rows:
            if sense not in SENSES:
                raise ValueError(f"bad sense {sense!r}")
            if len(a) != len(self.c):
                raise ValueError("every row needs one coefficient per variable")
            self.rows.append(([frac(v) for v in a], sense, frac(b)))

    @property
    def n(self) -> int:
        return len(self.c)

    @property
    def m(self) -> int:
        return len(self.rows)


@dataclass
class Result:
    """status is "optimal", "infeasible" or "unbounded".

    optimal: x is an optimal point and y a dual solution with the same objective value.
    infeasible: y is a Farkas certificate (y.A >= 0 with the row signs below, y.b < 0).
    unbounded: x is a feasible point and ray a direction along which c.x grows without end.

    Dual signs follow the rows: y_i >= 0 for <=, y_i <= 0 for >=, any sign for =.
    """

    status: str
    x: list[Fraction] | None = None
    y: list[Fraction] | None = None
    ray: list[Fraction] | None = None
    value: Fraction | None = None
    pivots: int = 0
    extra: dict = field(default_factory=dict)
