import random

import numpy as np
import pandas as pd
import pytest

from fixtures import bpp_head, synthetic_options
from src.allocation.cp_model import NULL
from src.evaluation.population import balanced_tree, entry, random_assignments, strategies, tree_from_rows
from src.evaluation.racing import RaceEvaluator, ReplayOracle, calibrate, full_ranking, predict_tree, run_cost, validate_surrogate
from src.generator.tree import Node, is_valid, run_tree, run_tree_capped
from src.profiling.exporter import THETA


def _synthetic(k=12, n_inst=10, seeds=2, rng=0):
    """Arboles con calidad latente creciente; CPU proporcional al presupuesto y ruido pequeno."""
    r = np.random.default_rng(rng)
    rows, budgets = [], {}
    for t in range(k):
        budgets[f"t{t}"] = 1.0
        for i in range(n_inst):
            for s in range(seeds):
                rows.append(dict(tree=f"t{t}", instance=f"i{i}", seed=s, cpu=0.1 + 0.15 * t + abs(r.normal(0, .01)), gap=0.2 * t + r.normal(0, .05), cum=[], costs=[]))
    return pd.DataFrame(rows), budgets


def test_par10_cost():
    assert run_cost(0.3, 0.5, 1.0, 1.0, False) == 0.3
    assert run_cost(0.3, 2.0, 1.0, 1.0, False) == 10.0
    assert run_cost(0.3, 0.5, 1.0, 1.0, True) == 10.0          # cortada por capping: penalizacion PAR10


def test_race_recovers_ranking_and_saves_cpu():
    gt, budgets = _synthetic()
    res = RaceEvaluator(ReplayOracle(gt, budgets, 10.0), sorted(budgets), [f"i{i}" for i in range(10)], range(2), t_first=4, alpha=0.05).run()
    assert res.winner == "t0" and res.cpu_design < gt.cpu.sum() and res.n_capped > 0
    assert sorted(res.ranking.rank_race) == list(range(1, 13))
    assert res.ranking.set_index("tree").step_eliminated.loc["t11"] >= 3        # nunca antes de t_first (4 instancias)


def test_capping_alone_keeps_the_full_evaluation_winner():
    """La cota de capping es determinista: solo corta candidatos que ya no pueden superar al mejor vigente."""
    gt, budgets = _synthetic(k=8)
    full = full_ranking(gt.assign(gap=gt.gap.clip(lower=0)), budgets, tau=10.0)
    res = RaceEvaluator(ReplayOracle(gt, budgets, 10.0), sorted(budgets), [f"i{i}" for i in range(10)], range(2), racing=False).run()
    assert res.winner == full.loc[full.cost_full.idxmin(), "tree"] and res.n_capped > 0 and res.cpu_design < gt.cpu.sum()


def test_calibration_reports_modes():
    gt, budgets = _synthetic()
    cal = calibrate(gt, budgets, 10.0, {}, t_firsts=(4,), alphas=(0.05,), reps=2)
    assert set(cal["mode"]) == {"racing+capping", "capping", "racing"}
    assert (cal.winner_rank_full == 1).all()                                       # todas las variantes eligen al mejor arbol
    assert cal.set_index("mode").loc["racing", "spearman"] > .8                    # el capping agresivo pierde el orden de los peores


def test_capped_run_and_tree_roundtrip():
    inst = bpp_head("u120", 40)
    t = balanced_tree(("FFD", 0.05), [("SwapLS", 0.3), ("LNS", 0.3), ("SwapLS", 0.3)])
    assert is_valid(t, "bpp") and Node.from_dict(t.to_dict()).__str__() == str(t)
    assert t.total_budget() == pytest.approx(0.05 + 0.9)
    full = run_tree_capped(t, inst, 0)
    assert not full[4] and len(full[5]) == 4 and len(full[6]) == 4 and run_tree(t, inst, 0)[1] == full[1]
    assert full[6][-1] == full[1] and all(a >= b for a, b in zip(full[6], full[6][1:]))     # el costo tras cada hoja no empeora
    sol, cost, cpu, n, capped, cum, costs = run_tree_capped(t, inst, 0, cap=1e-6)
    assert capped and n < 4 and inst.is_feasible(sol)         # aborta antes de completar el arbol


def test_strategies_share_budget_and_catalog_restrictions():
    opt, B = synthetic_options(), 2.0
    pop = strategies("bpp", opt, 8, B, 1.5, 10.0, 4, random.Random(0))
    groups = {p["group"] for p in pop}
    assert {"optima", "uniforme", "aleatoria", "todo_exacto", "todo_heuristico", "ref_solo_exacto", "ref_solo_heuristica", "ref_hibrido_manual"} <= groups
    for p in pop:
        t = Node.from_dict(p["tree"])
        assert is_valid(t, "bpp") and len(t.leaves()) <= 8
        if p["group"] in ("optima", "uniforme", "aleatoria", "todo_exacto", "todo_heuristico"):
            assert t.total_budget() - 0.05 <= B + 1e-9                       # mismo presupuesto total B (el constructivo cuenta 0)
    names = {l.terminal for p in pop if p["group"] == "todo_exacto" for l in Node.from_dict(p["tree"]).leaves()}
    assert names <= {"FFD", "BFD", "CPSAT", "SubMIP_HiGHS"}
    assert all(p["seeds"] == [i] for i, p in enumerate(p for p in pop if p["group"] == "aleatoria"))


def test_random_assignments_use_theta_levels_and_tree_from_rows_skips_null():
    for p in random_assignments("bpp", synthetic_options(), 8, 1.0, 5, random.Random(1)):
        assert all(l.budget in THETA or l.budget == 0.05 for l in Node.from_dict(p["tree"]).leaves())
    rows = [dict(terminal="FFD", budget=0.0), dict(terminal="SwapLS", budget=0.1), dict(terminal=NULL, budget=0.0)]
    assert [l.terminal for l in tree_from_rows(rows).leaves()] == ["FFD", "SwapLS"]


def test_predictive_validation_zero_error_for_exact_predictions():
    opt = synthetic_options()
    t = balanced_tree(("FFD", 0.0), [("SwapLS", 0.1), ("CPSAT", 0.25)])
    pred = predict_tree(opt, t)
    assert pred is not None and predict_tree(opt, balanced_tree(("FFD", 0.0), [("SwapLS", 0.123)])) is None     # celda inexistente
    pop = [entry("a", "random", t, "bpp"), entry("b", "random", balanced_tree(("BFD", 0.0), [("LNS", 0.05)]), "bpp")]
    pb = predict_tree(opt, Node.from_dict(pop[1]["tree"]))
    gt = pd.DataFrame([dict(tree="a", cpu=pred[0], gap=pred[1]), dict(tree="b", cpu=pb[0] + 1, gap=pb[1] + 1)])
    tbl, s = validate_surrogate(pop, gt, opt)
    assert len(tbl) == 2 and s["cpu_mae"] == pytest.approx(0.5) and s["gap_bias"] == pytest.approx(-0.5) and s["cpu_rmse"] >= s["cpu_mae"]
