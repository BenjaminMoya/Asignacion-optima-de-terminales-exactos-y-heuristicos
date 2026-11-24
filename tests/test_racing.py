"""OE4: racing y capping sobre matriz reproducida, replicas de diseno, estrategias de H1 y prediccion del sustituto."""
import random

import numpy as np
import pandas as pd

from src.allocation.cp_model import options
from src.evaluation.population import balanced_tree, predict_tree, random_assignments, strategies, tree_from_rows
from src.evaluation.racing import RaceEvaluator, ReplayOracle, full_ranking, replicate
from src.evaluation.runner import integral_time_to, par_cost, primal_integral
from src.generator.tree import Node, is_valid, run_tree_capped
from tests.fixtures import bpp_head, synthetic_cells


def _matrix(n_trees=8, n_inst=10, seeds=3, seed=0):
    """Matriz sintetica: el arbol k tiene CPU creciente con k; los mejores alcanzan el objetivo de gap."""
    rng, rows = np.random.default_rng(seed), []
    for k in range(n_trees):
        for i in range(n_inst):
            for s in range(seeds):
                cpu = 0.2 + 0.1 * k + rng.uniform(0, .05)
                gap = 0.5 + 0.3 * k + rng.uniform(0, .1)
                rows.append(dict(tree=f"t{k}", instance=f"i{i}", seed=s, cpu=cpu, gap=gap, cum=[0.01, cpu], gaps=[10.0, gap]))
    return pd.DataFrame(rows)


def test_par_cost_and_primal_integral():
    assert par_cost(0.3, 0.5, 2.0, 1.0, 10) == 0.3 and par_cost(0.3, 1.5, 2.0, 1.0, 10) == 20.0
    # 100 % hasta 0,1 s; 10 % hasta 0,5 s; 2 % hasta B = 1 s  ->  (10 + 4 + 1) / 1 = 15
    assert abs(primal_integral([0.1, 0.5], [10.0, 2.0], 1.0) - 15.0) < 1e-12
    assert abs(primal_integral([0.1, 0.5], [10.0, 2.0], 1.0, upto=0.3) - 12.0) < 1e-12      # cota inferior parcial
    assert abs(integral_time_to([0.1, 0.5], [10.0, 2.0], 1.0, 12.0) - 0.3) < 1e-12


def test_race_keeps_the_full_evaluation_winner_and_saves_cpu():
    gt = _matrix()
    trees = sorted(gt.tree.unique())
    pb = dict.fromkeys(trees, 2.0)
    full = full_ranking(gt, pb)
    out, curves = replicate(gt, trees, pb, {}, 3, 0.05, 0, 3, full)
    assert out["winner"] == out["best_full"] == "t0" and out["regret_pp"] == 0.0
    assert out["saving"] > 0.3 and 0 <= out["topk"] <= 1 and out["topk_chance"] == 3 / 8
    assert set(curves.method) == {"racing", "completa"} and (np.diff(curves[curves.method == "racing"].cpu) >= 0).all()


def test_capping_alone_never_loses_the_winner():
    gt = _matrix(seed=2)
    trees = sorted(gt.tree.unique())
    pb = dict.fromkeys(trees, 2.0)
    res = RaceEvaluator(ReplayOracle(gt, pb), trees, sorted(gt.instance.unique()), range(3), 3, .05, capping=True,
                        racing=False).run()
    assert res.winner == "t0" and res.n_capped > 0


def test_strategies_share_budget_and_detect_coincidence():
    cells, sg = synthetic_cells()
    L, B = 8, 2.0
    opt = options(cells, sg, B)
    theta = sorted(opt[opt.budget > 0].budget.unique())
    pop, coincide = strategies("bpp", opt, theta, L, B, 0.02, 10.0, 5, random.Random(0))
    groups = {p["group"] for p in pop}
    assert {"optima", "uniforme", "aleatoria", "ref_solo_exacto"} <= groups and all(p["penalty_budget"] == B for p in pop)
    assert all(is_valid(Node.from_dict(p["tree"]), "bpp") for p in pop)
    sig = {p["group"]: p["signature"] for p in pop if p["group"] in ("optima", "todo_exacto", "todo_heuristico")}
    for g, ref in coincide.items():
        assert sig[g] == sig[ref]


def test_random_assignments_respect_budget_and_predict_tree_composes_cells():
    cells, sg = synthetic_cells()
    opt = options(cells, sg, 2.0)
    theta = sorted(opt[opt.budget > 0].budget.unique())
    for p in random_assignments("bpp", opt, theta, 8, 2.0, 5, random.Random(1)):
        t = Node.from_dict(p["tree"])
        assert sum(l.budget for l in t.leaves()[1:]) <= 2.0 + 1e-9
    rows = [dict(terminal="FFD", budget=0.0), dict(terminal="SwapLS", budget=0.1)]
    pr = predict_tree(opt, tree_from_rows(rows))
    assert pr is not None and pr[0] > 0


def test_tree_execution_reports_per_leaf_progress():
    inst = bpp_head("u120", 40)
    t = balanced_tree("FFD", [("SwapLS", 0.05), ("LNS", 0.05)])
    sol, cost, cpu, n, capped, cum, costs = run_tree_capped(t, inst, 0)
    assert inst.is_feasible(sol) and n == 3 and len(cum) == len(costs) == 3 and costs == sorted(costs, reverse=True)
