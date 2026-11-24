import itertools

import numpy as np
import pytest

from fixtures import synthetic_options
from src.allocation.benders import Relaxation, lower_envelope, solve_benders
from src.allocation.cp_model import default_limits
from src.allocation.dp import solve_dp


def test_lower_envelope_is_convex_and_below_points():
    b, y = np.array([0.05, 0.1, 0.25, 0.5, 1.0]), np.array([5.0, 5.2, 2.0, 2.5, 1.0])
    pieces = lower_envelope(b, y)
    env = lambda x: max(a * x + d for a, d in pieces)
    assert all(env(x) <= v + 1e-9 for x, v in zip(b, y))
    assert [a for a, _ in pieces] == sorted(a for a, _ in pieces)                   # pendientes crecientes = convexa
    assert lower_envelope(np.array([0.1]), np.array([3.0])) == [(0.0, 3.0)]


@pytest.mark.parametrize("L,bpl,slack,lam", [(3, 0.2, 1.0, 10), (4, 0.1, 1.5, 1)])
def test_benders_bound_never_exceeds_discrete_optimum_and_duality_holds(L, bpl, slack, lam):
    opt = synthetic_options()
    B, eps = default_limits(opt, L, bpl, slack)
    r, dp = solve_benders(opt, L, B, eps, lam), solve_dp(opt, L, B, eps, lam)
    assert r["bound"] <= dp["objective"] + 1e-6 and r["bound"] <= r["ub"] + 1e-9    # lema A.6: cota inferior del optimo de la grilla
    assert r["dual_gap_max"] < 1e-7                                                 # dualidad fuerte en cada iteracion (A.8)
    assert r["status"] in ("OPTIMAL", "ITERATION_LIMIT") and r["iterations"] >= 1


def test_every_cut_is_valid_for_all_feasible_assignments():
    """A.8 (2): el corte generado en un z cualquiera acota por debajo a Q(z) para toda asignacion entera factible."""
    opt = synthetic_options(2)
    B, eps = default_limits(opt, 2, 0.3, 1.2)
    rel = Relaxation(opt, 2, B, eps, 10.0)
    zs = []
    for k0, k1 in itertools.product([k for k, (l, _) in enumerate(rel.zk) if l == 0], [k for k, (l, _) in enumerate(rel.zk) if l == 1]):
        t0, t1 = rel.zk[k0][1], rel.zk[k1][1]
        if rel.T.s_out[t0] == rel.T.s_in[t1] and rel.T.b_lo[t0] + rel.T.b_lo[t1] <= B:
            z = np.zeros(len(rel.zk))
            z[[k0, k1]] = 1
            zs.append(z)
    assert zs
    q = [rel.solve(z)[0] for z in zs]
    for z0 in zs[::max(1, len(zs) // 6)]:
        _, coef, const, _, _ = rel.solve(z0)
        assert all(coef @ z + const <= qv + 1e-7 for z, qv in zip(zs, q))
