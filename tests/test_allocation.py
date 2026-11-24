import numpy as np
import pandas as pd
import pytest

from fixtures import bpp_head, synthetic_options
from src.allocation.anytime import ITER_GRID, aggregate_anytime, run_gap_on_grid
from src.allocation.cp_model import default_limits, options, solve_allocation
from src.allocation.dp import candidates, solve_dp
from src.allocation.enumerator import enumerate_allocation
from src.analysis.benchmark import _pool
from src.profiling.exporter import build_cells, isotonic_decreasing, state_of_gap


@pytest.mark.parametrize("L,bpl,slack,lam", [(2, 0.2, 1.0, 10), (2, 0.1, 1.5, 1), (3, 0.3, 1.2, 100), (3, 0.12, 0.8, 5)])
def test_cpsat_dp_and_enumeration_agree(L, bpl, slack, lam):
    opt = synthetic_options()
    B, eps = default_limits(opt, L, bpl, slack)
    cp, dp, (obj, _) = solve_allocation(opt, L, B, eps, lam, time_limit=60), solve_dp(opt, L, B, eps, lam), enumerate_allocation(opt, L, B, eps, lam)
    assert cp["status"] == "OPTIMAL" and obj is not None
    assert cp["objective"] == pytest.approx(obj, abs=1e-9) and dp["objective"] == pytest.approx(obj, abs=1e-9)
    assert cp["trace"][-1][3] == "final" and cp["bound"] <= cp["objective"] + 1e-9


@pytest.mark.parametrize("L", [8, 16])
def test_cpsat_matches_dp_on_deep_trees(L):
    opt = synthetic_options(1)
    B, eps = default_limits(opt, L, 0.2, 1.1)
    cp, dp = solve_allocation(opt, L, B, eps, 10, time_limit=120), solve_dp(opt, L, B, eps, 10)
    assert cp["status"] == "OPTIMAL" and cp["objective"] == pytest.approx(dp["objective"], abs=1e-9)


def test_solution_respects_chain_typing_and_budget():
    opt = synthetic_options()
    B, eps = default_limits(opt, 8, 0.2, 1.2)
    for r in (solve_allocation(opt, 8, B, eps, 10, time_limit=60), solve_dp(opt, 8, B, eps, 10)):
        rows = r["rows"]
        assert rows[0]["s_in"] == 0 and rows[0]["terminal"] in ("FFD", "BFD")        # constructivo solo en la primera hoja
        assert all(x["terminal"] not in ("FFD", "BFD") for x in rows[1:])
        assert all(rows[l]["s_out"] == rows[l + 1]["s_in"] for l in range(7))         # cadena de estados
        assert sum(x["budget"] for x in rows) <= B + 1e-9


def test_slack_makes_tight_quality_feasible_and_lambda_trades_off():
    opt = synthetic_options()
    B, _ = default_limits(opt, 4, 0.25)
    lo, hi = solve_dp(opt, 4, B, 0.01, 0.1), solve_dp(opt, 4, B, 0.01, 1000)          # eps inalcanzable
    assert lo["status"] == hi["status"] == "OPTIMAL" and lo["slack"] > 0               # la holgura evita la infactibilidad
    assert hi["gap_final"] <= lo["gap_final"] + 1e-9 and hi["cost"] >= lo["cost"] - 1e-9


def test_zero_budget_and_train_guard():
    opt = synthetic_options()
    r = solve_dp(opt, 4, 0.0, 100.0)                       # B = 0: solo constructivo y terminales vacios (no consumen presupuesto)
    assert r["status"] == "OPTIMAL" and all(x["budget"] == 0 for x in r["rows"])
    assert solve_allocation(opt, 4, 0.0, 100.0, time_limit=30)["objective"] == pytest.approx(r["objective"], abs=1e-9)
    cells = pd.DataFrame(dict(terminal="SwapLS", kind="H", role="improver", budget=0.1, state_in=1, tau=2, c_cpu=.1, g_bar=2.0,
                              partition="val"), index=[0])
    with pytest.raises(ValueError):
        options(cells, pd.DataFrame(dict(state=[1], g_state=[5.0])))


def test_candidates_are_distinct_and_ordered_by_gap():
    opt = synthetic_options()
    cs = candidates(opt, 8, 6)
    sigs = {tuple((x["terminal"], x["budget"]) for x in c["rows"]) for c in cs}
    assert 1 <= len(cs) <= 6 and len(sigs) == len(cs)
    assert [c["gap_final"] for c in cs] == sorted(c["gap_final"] for c in cs)


def _raw():
    rows = []
    for b, cpu, cost in ((0.05, .04, 12), (0.5, .4, 10)):
        for seed, (c, t) in enumerate(((cost, cpu), (cost + (0 if b > .1 else 1), cpu * 1.1))):
            rows.append(dict(domain="bpp", klass="u120", partition="train", instance="i0", terminal="LS", kind="H", role="improver",
                             budget=b, state_in=1, seed=seed, cost=c, cpu_time=t, censored=False))
    return pd.DataFrame(rows)


def test_profile_cells_tau_kappa_isotonic_and_confusion():
    cells, conf = build_cells(_raw(), {"i0": 10.0})
    c = cells.sort_values("budget").reset_index(drop=True)
    assert c.c_cpu.tolist() == pytest.approx([0.042, 0.42]) and set(c.tau) <= {1, 2, 3}
    assert c.g_raw.iloc[1] == pytest.approx(0.0) and c.g_bar.is_monotonic_decreasing                       # isotonica no creciente en b
    assert c.kappa.between(0, 1).all() and (c.e_trans >= 0).all() and conf.to_numpy().sum() == 4
    assert state_of_gap(6) == 1 and state_of_gap(5) == 2 and state_of_gap(1) == 3
    y = isotonic_decreasing(np.array([5.0, 6.0, 3.0, 4.0, 1.0]))
    assert np.all(np.diff(y) <= 1e-12) and y[0] == pytest.approx(5.5)


def test_pool_gives_one_solution_per_reachable_state():
    inst = bpp_head("u120", 40)
    p = _pool(inst, 0.05)
    assert p["states"] and all(state_of_gap(x["gap"]) == s for s, x in p["states"].items())
    assert all(inst.is_feasible(x["sol"]) for x in p["states"].values())


def test_convergence_is_indexed_by_iteration():
    tr = pd.DataFrame({"iter": [10, 20, 500, 500], "incumbent": [10.0, 8.0, 8.0, 8.0], "bound": [2.0, 4.0, 8.0, 8.0],
                       "event": ["incumbent", "incumbent", "incumbent", "final"]})
    g = run_gap_on_grid(tr)
    assert g[0] == 100.0 and g[-1] == 0.0 and len(g) == len(ITER_GRID) == 200      # sin incumbente = 100 %, final = optimo
    assert np.all(np.diff(g) <= 1e-9)
    conv = pd.concat([tr.assign(domain="bpp", klass="u", leaves=4, lam=10, seed=s) for s in range(3)])
    a = aggregate_anytime(conv)
    assert {"gap_mean", "gap_q25", "gap_q75", "iter"} <= set(a.columns) and a.n_runs.iloc[0] == 3 and len(a) == 200
