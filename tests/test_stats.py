"""OE5: pruebas estadisticas de V9c 3.3 (permutacion, BCa, union-interseccion, Holm) y contrastes H1 y H2."""
import itertools

import numpy as np
import pandas as pd

from src.statistical.hypotheses import classify, h1_tests, h2_tests
from src.statistical.stats_utils import (bca_interval, bca_upper_p, holm, iut_p, perm_two_sample, power_noninferiority,
                                         rank_biserial_paired, signflip_test)

KW = dict(exact_max_n=20, n_mc=5000)


def test_signflip_exact_equals_brute_force_and_directions():
    d = np.random.default_rng(1).normal(.3, 1, 8)
    bf = np.mean([np.mean(np.array(s) * d) >= d.mean() - 1e-12 for s in itertools.product([-1, 1], repeat=8)])
    assert signflip_test(d, "greater") == bf
    assert signflip_test(-d, "less") == bf and signflip_test(np.zeros(5)) == 1.0


def test_bca_pvalue_is_coherent_with_upper_bound():
    rng = np.random.default_rng(2)
    for k in range(15):
        x = rng.gamma(2, .3, 25) - .1
        p = bca_upper_p(x, .5, n_boot=3000, seed=k)
        assert (p < .05) == (bca_interval(x, alpha=.05, side="upper", n_boot=3000, seed=k) < .5)
    assert bca_upper_p(np.zeros(10), .5) == 0.0 and bca_upper_p(np.ones(10), .5) == 1.0


def test_holm_iut_and_rank_biserial():
    adj = holm([.01, .04, .03, .5])
    assert np.allclose(adj, [.04, .09, .09, .5]) and iut_p(.01, .2) == .2
    assert rank_biserial_paired([1, 2, 3]) == 1.0 and rank_biserial_paired([-1, -2]) == -1.0


def test_power_grows_with_n():
    pool = np.random.default_rng(0).normal(0, .6, 30)
    assert power_noninferiority(pool, 40, .5, n_sim=300) >= power_noninferiority(pool, 8, .5, n_sim=300)


def _blocks(effect=1.0, n=20):
    rng, rows = np.random.default_rng(3), []
    for i in range(n):
        base = rng.uniform(1, 3)
        for g, d in (("optima", 0), ("uniforme", effect), ("aleatoria", effect), ("todo_exacto", 2 * effect), ("todo_heuristico", 0)):
            c = base + d + rng.normal(0, .1)
            rows.append(dict(instance=f"i{i}", group=g, cpu=c, par=c, pint=1.0 + d, gap=.1 + rng.normal(0, .05)))
    return pd.DataFrame(rows)


def test_h1_detects_cheaper_optimum_and_excludes_coincidences():
    res = h1_tests(_blocks(), {"todo_heuristico": "optima"}, .5, .05, [.25, 1.0], KW, 2000)
    t = res["tests"].set_index("alt")
    assert not t.loc["todo_heuristico", "evaluable"] and t.loc["todo_heuristico", "conclusion"] == "no evaluable"
    assert (t.loc[["uniforme", "aleatoria", "todo_exacto"], "conclusion"] == "se rechazan ambas H0").all()
    assert t.p_holm.notna().sum() == 3
    assert (t.loc[["uniforme", "aleatoria", "todo_exacto"], "type"] == "domina").all()


def _blocks_ni(extra_cost=0.1, quality_gain=0.0, n=30):
    """La optima cuesta `extra_cost` s MAS que la alternativa `a` y su gap es `quality_gain` pp mejor; la referencia externa
    `gp_libre` es identica a la optima en calidad y mas barata por 1 s."""
    rng, rows = np.random.default_rng(7), []
    for i in range(n):
        base, g0 = rng.uniform(1, 3), rng.uniform(1, 4)
        for grp, dc, dg in (("optima", 0.0, 0.0), ("uniforme", -extra_cost, quality_gain), ("gp_libre", -1.0, 0.0)):
            c = base + dc + rng.normal(0, .05)
            rows.append(dict(instance=f"i{i}", group=grp, cpu=c, par=c, pint=1.0, gap=g0 + dg + rng.normal(0, .02)))
    return pd.DataFrame(rows)


def test_h1_noninferiority_cost_margin_d41():
    """D41: con margen de costo > 0, una optima apenas mas cara (0,1 s) y no peor es NO inferior aunque no sea mas barata;
    con margen 0 (superioridad) no se sostiene. Una referencia que es 1 s mas barata supera el margen y H1 no se sostiene."""
    comps = ("uniforme", "gp_libre")
    ni = h1_tests(_blocks_ni(), {}, .5, .05, [.25, 1.0], KW, 2000, delta_cost=.25, sens_cost=[.1, .5], comparators=comps)["tests"].set_index("alt")
    assert bool(ni.loc["uniforme", "h1_sostenida"]) and ni.loc["uniforme", "p_holm_ni"] < .05
    assert ni.loc["uniforme", "p_cost"] > .5                                      # la superioridad estricta en costo NO se cumple
    assert not bool(ni.loc["gp_libre", "h1_sostenida"]) and ni.loc["gp_libre", "conclusion_h1"] == "H1 no sostenida"
    assert {"p_cost_ni_m0.1", "p_cost_ni_m0.5", "delta_cost", "p_j_ni"} <= set(ni.columns)
    sup = h1_tests(_blocks_ni(), {}, .5, .05, [.25, 1.0], KW, 2000, delta_cost=0.0, comparators=("uniforme",))["tests"].set_index("alt")
    assert not bool(sup.loc["uniforme", "h1_sostenida"])                           # margen 0 = superioridad: no se rechaza


def test_h1_default_comparators_keep_d31_columns():
    t = h1_tests(_blocks(), {"todo_heuristico": "optima"}, .5, .05, [.25, 1.0], KW, 2000)["tests"]
    assert set(t.alt) == {"uniforme", "aleatoria", "todo_exacto", "todo_heuristico"} and {"p_holm", "type", "p_holm_ni"} <= set(t.columns)


def test_power_shift_matches_expected_effect():
    pool = np.random.default_rng(0).normal(0, 3.0, 30)
    assert power_noninferiority(pool, 20, .5, n_sim=300) < .3                       # varianza alta y diferencia nula: sin potencia
    assert power_noninferiority(pool, 20, .5, n_sim=300, shift=-8.0) > .9           # el efecto esperado (optima mucho mejor) si la tiene


def test_h1_classification_d31():
    t = pd.DataFrame(dict(alt=["a", "b", "c", "d", "e"], evaluable=True, p_holm=[.01, .9, .9, .9, .9],
                          mean_D=[1, -1, 1, -1, 1], mean_E=[-1, 1, 1, -1, -1], p_cost_integral=[0, 0, .001, .4, 0]))
    classify(t, .05)
    assert t.type.tolist() == ["domina", "dominada", "compromiso", "compromiso", "sin evidencia"]
    assert np.allclose(t.p_integral_holm[2:4], [.002, .4])
    assert t.conclusion[2] == "compromiso: integral primal favorece a la optima" and "no favorece" in t.conclusion[3]


def test_perm_two_sample():
    rng = np.random.default_rng(5)
    a, b = rng.normal(0, 1, 7), rng.normal(0, 1, 20)
    assert perm_two_sample(a, b, 2000) > .05 and perm_two_sample(a + 3, b, 2000) < .01


def test_h2_saving_and_regret():
    rng = np.random.default_rng(4)
    d = pd.DataFrame(dict(ratio=rng.uniform(.2, .4, 30), regret_test_pp=rng.normal(0, .05, 30), spearman=rng.uniform(.6, .9, 30),
                          topk=rng.uniform(.6, 1, 30), topk_chance=.15))
    r = h2_tests(d, .5, .05, .70, [.5, .9], KW, 2000)
    assert r["p"] < .05 and r["conclusion"] == "se rechazan ambas H0" and r["saving"] > .5
    r2 = h2_tests(d.assign(ratio=rng.uniform(.8, 1, 30)), .5, .05, .70, [.5, .9], KW, 2000)
    assert r2["p"] > .05
