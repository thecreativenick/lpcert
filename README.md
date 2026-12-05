# lpcert

A linear and mixed-integer programming solver in pure Python that works in exact rational
arithmetic and proves every answer. Each result comes with a certificate (a dual solution, a
Farkas vector or an unbounded ray), and a separate checker that shares no code with the solver
verifies it with a few exact dot products. Nothing has to be trusted, and there are no
floating point tolerances.

## Status

Early scaffold. Done so far: the LP solver and the checker.

- Problems: maximize c.x subject to rows with `<=`, `>=` or `=` and x >= 0, with `int`,
  `Fraction` or decimal string input (floats are refused so nothing is rounded silently).
- A two-phase primal simplex method over `Fraction`s with Bland's rule, so it can't cycle on
  degenerate problems. Redundant equality rows are found and left out.
- Certificates: optimal results carry a dual solution with the same objective value,
  infeasible results a Farkas vector from phase 1, and unbounded results a feasible point and
  a ray.
- `check(lp, result)`: an independent checker for all three kinds of certificate.
- Tests: 1,500 random problems (duplicate and redundant rows, every row type) checked against
  brute-force vertex enumeration, and every certificate checked. Beale's cycling example and
  Klee-Minty cubes. The checker must reject tampered certificates. A longer run of 15,000
  problems found no wrong answer.

## Planned milestones

1. A revised simplex method with a sparse LU factorization of the basis in exact rationals,
   and free variables and variable bounds handled without extra rows.
2. Readers for the MPS and CPLEX LP file formats, and the netlib LP test set with its known
   optimal values.
3. Branch and bound for integer variables, with a dual simplex warm start after each branch
   and certificates for MILP results (a tree of LP certificates).
4. Floating point first, exact second: solve in floats, then repair and prove the basis in
   rationals, like the SoPlex approach.
5. A localhost page that shows the tableau step by step for small problems.

## Success bar

Every netlib problem that fits in memory solves to the exact optimal value with a certificate
the checker accepts. MILP results on 1,000 random and MIPLIB-style small instances match brute
force or a second method, with proofs. No result is ever returned without a certificate.

## Development

```bash
pip install -e .[dev]
pytest
```
