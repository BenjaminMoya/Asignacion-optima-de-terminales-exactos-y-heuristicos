"""OE3: celdas de perfilado (5 estados, exito, censura), modelo de asignacion, DP, enumeracion, lambda exacta,
k mejores y candidatas (V9c 2.3, Anexos B.1 a B.4)."""
import numpy as np
import pandas as pd
import pytest

from src.allocation.candidates import candidates, frontier, gap_range
from src.allocation.cp_model import NULL, kbest, lambda_exact, options, signature, solve_allocation
from src.allocation.dp import solve_dp
from src.allocation.enumerator import enumerate_allocation, float_objective
from src.profiling.exporter import annotate_runs, build_cells, isotonic_decreasing, state_of_gap
from tests.fixtures import synthetic_cells


def _opt(L, seed=0):
    cells, sg = synthetic_cells(seed)
    B = 0.25 * L
    return options(cells, sg, B), B


def test_states_and_cuts():
    assert [state_of_gap(g) for g in (6, 5, 1.0001, 1, 0.3, 0)] == [1, 2, 2, 3, 3, 4]


def test_success_censoring_and_par_follow_annex_b2():
    raw = pd.DataFrame([
        dict(state_in=1, gap_in=8.0, cost=102, ref=100, timeout=True, budget=0.1, cpu_time=0.1),   # s1 -> s2: exito
        dict(state_in=3, gap_in=0.8, cost=100.5, ref=100, timeout=True, budget=0.1, cpu_time=0.1),  # s3, 0,5 < 0,8: exito
        dict(state_in=3, gap_in=0.5, cost=100.5, ref=100, timeout=True, budget=0.1, cpu_time=0.1),  # s3 sin mejora: censurada
        dict(state_in=2, gap_in=3.0, cost=103, ref=100, timeout=False, budget=0.1, cpu_time=0.05),  # sin mejora, sin timeout
    ])
    d = annotate_runs(raw)
    assert d.success.tolist() == [True, True, False, False]
    assert d.censored.tolist() == [False, False, True, False]
    assert d.par.tolist() == pytest.approx([0.1, 0.1, 1.0, 1.0])


def test_cells_tau_kappa_isotonic_and_confusion():
    rows = []
    for b, cost in ((0.1, 106), (0.2, 103), (0.3, 104), (0.4, 101)):
        for seed in range(4):
            rows.append(dict(domain="bpp", klass="u120", partition="train", instance="i", terminal="SwapLS", kind="H", role="improver",
                             budget=b, state_in=1, seed=seed, cost=cost + (seed % 2), cpu_time=b, timeout=False, overrun=False,
                             ref=100.0, gap_in=10.0))
    cells, conf, _ = build_cells(pd.DataFrame(rows))
    assert np.all(np.diff(cells.g_bar) <= 1e-12) and cells.kappa.between(0, 1).all() and conf.to_numpy().sum() == 16
    assert np.allclose(isotonic_decreasing(np.array([3, 1, 2, 0])), [3, 1.5, 1.5, 0])


def test_options_guard_normalization_and_overrun_exclusion():
    cells, sg = synthetic_cells()
    opt = options(cells, sg, 2.0)
    imp = opt[opt.role == "improver"]
    assert np.allclose(imp.c, imp.cpu_s / 2.0) and np.allclose(opt.g, opt.gap_pct / 100)
    assert set(opt[opt.role == "null"].s_in) >= {1, 2, 3, 4}
    bad = cells.assign(overrun_rate=np.where(cells.budget == 0.05, 0.9, 0.0))
    assert (options(bad, sg, 2.0).query("role == 'improver'").budget > 0.05).all()
    with pytest.raises(ValueError):
        options(cells.assign(partition="val"), sg, 2.0)


@pytest.mark.parametrize("L,eps,lam", [(4, 0.01, 10.0), (4, 0.0, 1.0), (8, 0.02, 10.0)])
def test_cpsat_dp_and_enumeration_agree(L, eps, lam):
    opt, B = _opt(L)
    a, b = solve_allocation(opt, L, B, eps, lam), solve_dp(opt, L, B, eps, lam)
    assert a["status"] == "OPTIMAL" and abs(a["objective"] - b["objective"]) < 1e-9
    if L == 4:
        e, rows = enumerate_allocation(opt, L, B, eps, lam)
        assert abs(e - a["objective"]) < 1e-9
        f, _ = enumerate_allocation(opt, L, B, eps, lam, scaled=False)
        assert abs(float_objective(a["rows"], eps, lam) - f) < 1e-9   # la solucion escalada es optima en coma flotante (B.1)


def test_chain_budget_builders_and_canonical_nulls():
    opt, B = _opt(8)
    r = solve_allocation(opt, 8, B, 0.02, 10.0)
    rows = r["rows"]
    assert rows[0]["s_in"] == 0 and all(x["s_in"] > 0 for x in rows[1:])
    assert all(a["s_out"] == b["s_in"] for a, b in zip(rows, rows[1:]))
    assert sum(x["budget"] for x in rows) <= B + 1e-9
    nulls = [x["terminal"] == NULL for x in rows[1:]]
    assert nulls == sorted(nulls)                                  # los vacios quedan al final


def test_kbest_are_distinct_ordered_and_start_with_optimum():
    opt, B = _opt(4)
    ks = kbest(opt, 4, B, 0.01, 10.0, 15)
    objs = [k["objective"] for k in ks]
    assert len({signature(k["rows"]) for k in ks}) == len(ks) == 15
    assert objs == sorted(objs) and abs(objs[0] - solve_dp(opt, 4, B, 0.01, 10.0)["objective"]) < 1e-9


def test_lambda_exact_makes_slack_zero_when_eps_attainable():
    opt, B = _opt(4)
    g_min, g_max = gap_range(opt, 4, B)
    fr, lam = frontier(opt, 4, B, 10, 10.0)
    assert len(fr) == 10 and (fr[fr.attainable].slack.abs() < 1e-9).all()
    assert lambda_exact(opt, 4, B, g_min) is not None and g_min <= g_max


def test_candidates_are_distinct_and_spread():
    opt, B = _opt(8)
    fr, lam = frontier(opt, 8, B, 10, 10.0)
    cands, pool = candidates(opt, 8, B, 1.2 * fr.eps.min(), fr.eps.tolist(), lam, 12, 40, 160)
    assert len(cands) == 12 and len({c["signature"] for c in cands}) == 12 and pool >= 12
    best = solve_allocation(opt, 8, B, 1.2 * fr.eps.min(), lam)
    assert cands[0]["signature"] == signature(best["rows"])         # la seleccion parte de la optima
