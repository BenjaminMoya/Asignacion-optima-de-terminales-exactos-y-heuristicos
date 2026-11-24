import numpy as np
import pandas as pd
import pytest

from src.statistical.hypotheses import STRATS, h1_tests, h2_gains, h2_tests, h3_tests
from src.statistical.stats_utils import (friedman_permutation, holm, noninferiority, paired_contrast, power_noninferiority,
                                         rank_biserial_paired)


def test_holm_is_monotone_and_bounded():
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5]) and all(0 <= a <= 1 for a in adj)


def test_rank_biserial_paired_and_contrast_direction():
    x, y = np.arange(1.0, 11.0), np.arange(1.0, 11.0) + 1
    assert rank_biserial_paired(y, x) == 1.0 and rank_biserial_paired(x, y) == -1.0 and rank_biserial_paired(x, x) == 0.0
    c = paired_contrast(better=x, other=y)                       # x < y siempre
    assert c["p"] < 0.01 and c["median_diff"] == 1.0 and c["rank_biserial"] == 1.0 and c["ci_lo"] <= 1.0 <= c["ci_hi"]
    assert paired_contrast(better=y, other=x)["p"] > 0.99


def test_noninferiority_rejects_only_when_upper_bound_is_below_margin():
    rng = np.random.default_rng(0)
    ok, bad = noninferiority(rng.normal(0.0, 0.2, 30)), noninferiority(rng.normal(0.6, 0.2, 30))
    assert ok["reject"] and ok["upper"] < 0.5 and ok["p"] < 0.05
    assert not bad["reject"] and bad["p"] > 0.5 and bad["upper"] > 0.5
    assert noninferiority(np.zeros(10))["reject"]                # varianza nula con media < margen


def test_power_grows_with_sample_size_and_shrinks_with_multiplicity():
    pool = np.random.default_rng(1).normal(0, 0.8, 60)
    p10, p40 = power_noninferiority(pool, 10, n_sim=400), power_noninferiority(pool, 40, n_sim=400)
    assert p40 > p10 and power_noninferiority(pool, 40, m_comparisons=4, n_sim=400) <= p40 + 1e-9


def test_friedman_permutation_detects_differences_and_h1_tests_shape():
    rng = np.random.default_rng(2)
    wide = pd.DataFrame(rng.normal(size=(15, 5)) + np.arange(5))
    stat, p = friedman_permutation(wide, n_perm=500)
    assert p < 0.01 and np.isnan(friedman_permutation(wide.iloc[:, :2])[0])
    rows = [dict(instance=f"i{i}", group=g, par10=float(k) + rng.normal(0, .1), gap=0.1 * k, cpu=1.0)
            for i in range(12) for k, g in enumerate(STRATS)] + [dict(instance="i0", group="ref_x", par10=1.0, gap=1.0, cpu=1.0)]
    res = h1_tests(pd.DataFrame(rows), margin=0.5)
    t = res["tests"]
    assert list(t.alt) == list(STRATS[1:]) and (t.h1_p_holm >= t.h1_p - 1e-12).all() and t.h1_p.max() < 0.01   # optima mas barata que todas
    assert res["friedman"]["p"] < 0.05 and "ref_x" in res["refs"].index


def test_h2_and_h3_from_synthetic_runs():
    rows, meta = [], {}
    for pair in ("LS+CP", "LNS+CP"):
        for order, last in (("HE", 100.0), ("EH", 104.0)):                       # (C,H,E) llega a mejor gap con el mismo CPU
            meta[f"{pair}-{order}"] = (pair, order)
            for i in range(10):
                rows.append(dict(tree=f"{pair}-{order}", instance=f"i{i}", seed=0, best_known=100.0, costs=[110.0, 106.0, last],
                                 cum=[0.01, 0.2, 0.4], cost=last, cpu=0.4, gap=last - 100.0))
    g = h2_gains(pd.DataFrame(rows), meta)
    assert set(g.state_in) <= {1, 2, 3} and set(g.leaf) == {"X", "Y"}
    t2 = h2_tests(g)["tests"]
    assert len(t2) == 2 and (t2.median_diff > 0).all()                          # G(C,H,E) mayor que G(C,E,H)
    design = pd.DataFrame(dict(cpu_full=[10.0] * 8, cpu_race=4.0 + np.arange(8) * 0.1, cpu_race_total=[11.0] * 8,
                               winner_full=["a"] * 8, winner_race=["b"] * 8, spearman=[0.9] * 8))
    r = h3_tests(design, {"a": 1.0, "b": 1.1}, 0.5)
    assert r["h3_selection"]["p"] < 0.05 and r["h3_total"]["p"] > 0.5 and r["h3b"]["reject"] and 0.5 < r["saving_selection"] < 0.7
