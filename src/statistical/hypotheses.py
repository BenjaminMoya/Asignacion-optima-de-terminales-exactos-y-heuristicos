"""Contrastes H1 y H2 de la Propuesta V9c (sec. 3.3, tabla de hipotesis). Funciones puras sobre tablas de corridas.

H1 (asignacion), para cada alternativa j en {uniforme, aleatoria, todo_exacto, todo_heuristico} y cada instancia i:
  D_j(i) = C_j(i) - C_opt(i) (costo PAR) y E_j(i) = G_opt(i) - G_j(i) (gap, pp).
  Costo:   H0 mu_D <= 0 vs H1 mu_D > 0, permutacion por cambio de signo unilateral (sensibilidad: Wilcoxon).
  Calidad: H0 mu_E >= delta vs H1 mu_E < delta, cota superior BCa al 95 % (sensibilidad: t de Student; delta en 0,25 y 1,0).
  Decision: p_j = max(p_costo, p_calidad) (union-interseccion) y Holm sobre los p_j evaluables. Si la optima coincide con
  j, el contraste no es evaluable y se excluye de Holm.
H2 (evaluacion), para cada replica de diseno s: r_s = C_carrera / C_completa y g_s = G_prueba(racing) - G_prueba(completa).
  Ahorro:  H0 mu_r >= 0,70 vs H1 mu_r < 0,70, permutacion de una muestra sobre r_s - 0,70 (sensibilidad: Wilcoxon).
  Calidad: H0 mu_g >= delta vs H1 mu_g < delta, cota superior BCa. p = max de ambos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.runner import par_cost
from src.statistical.stats_utils import (bca_interval, bca_upper_p, bootstrap_ci, friedman_permutation, holm, iut_p,
                                         rank_biserial_paired, signflip_test, t_upper_p, wilcoxon_p)

__all__ = ["STRATS", "ALTS", "strategy_blocks", "h1_tests", "h2_tests"]

STRATS = ("optima", "uniforme", "aleatoria", "todo_exacto", "todo_heuristico")
ALTS = STRATS[1:]


def strategy_blocks(gt: pd.DataFrame, group_of: dict, pb: dict, tau: float, factor: float) -> pd.DataFrame:
    """Una fila por (instancia, estrategia): costo PAR, gap y CPU medios sobre semillas (y sobre los arboles del grupo en
    las estrategias con una asignacion por semilla). La unidad de analisis es la instancia (V9c 3.3)."""
    d = gt.assign(group=gt.tree.map(group_of))
    d["par"] = [par_cost(r.cpu, r.gap, pb[r.tree], tau, factor) for r in d.itertuples()]
    return d.groupby(["instance", "group"])[["par", "gap", "cpu"]].mean().reset_index()


def h1_tests(blocks: pd.DataFrame, coincide: dict, delta: float, alpha: float, sens_deltas, perm_kw: dict, n_boot: int) -> dict:
    wide = lambda m: blocks.pivot(index="instance", columns="group", values=m)
    cost, gap = wide("par"), wide("gap")
    rows = []
    for j in ALTS:
        if j in coincide or j not in cost:
            rows.append(dict(alt=j, evaluable=False, note=f"coincide con la {coincide.get(j, 'optima')}" if j in coincide else "sin datos"))
            continue
        D = (cost[j] - cost["optima"]).to_numpy()
        E = (gap["optima"] - gap[j]).to_numpy()
        p_c, p_q = signflip_test(D, "greater", **perm_kw), bca_upper_p(E, delta, n_boot=n_boot)
        lo, hi = bca_interval(D, n_boot=n_boot)
        rows.append(dict(alt=j, evaluable=True, n=len(D), mean_D=float(D.mean()), median_D=float(np.median(D)), D_ci_lo=lo, D_ci_hi=hi,
                         rank_biserial=rank_biserial_paired(D), p_cost=p_c, p_cost_wilcoxon=wilcoxon_p(D, "greater"),
                         mean_E=float(E.mean()), E_upper95=bca_interval(E, side="upper", n_boot=n_boot), p_quality=p_q,
                         p_quality_t=t_upper_p(E, delta), frac_E_zero=float(np.mean(np.isclose(E, 0))),
                         **{f"p_quality_delta{dd:g}": bca_upper_p(E, dd, n_boot=n_boot) for dd in sens_deltas},
                         p_j=iut_p(p_c, p_q)))
    t = pd.DataFrame(rows)
    ev = t.evaluable.astype(bool)
    t["p_holm"] = np.nan
    if ev.any():
        t.loc[ev, "p_holm"] = holm(t.loc[ev, "p_j"].tolist())
    t["conclusion"] = np.where(~ev, "no evaluable", np.where(t.p_holm < alpha, "se rechazan ambas H0", "no se rechaza"))
    refs = blocks[~blocks.group.isin(STRATS)].groupby("group")[["par", "gap", "cpu"]].mean()
    stat, p = friedman_permutation(cost[[c for c in STRATS if c in cost]].dropna(axis=1))
    return dict(tests=t, refs=refs, friedman=dict(stat=stat, p=p, n_blocks=len(cost)),
                means=blocks.groupby("group")[["par", "gap", "cpu"]].mean())


def h2_tests(design: pd.DataFrame, delta: float, alpha: float, threshold: float, sens_thresholds, perm_kw: dict,
             n_boot: int) -> dict:
    r, g = design.ratio.to_numpy(), design.regret_test_pp.to_numpy()
    p_s, p_q = signflip_test(r - threshold, "less", **perm_kw), bca_upper_p(g, delta, n_boot=n_boot)
    lo, hi = bca_interval(r, n_boot=n_boot)
    rho = design.spearman.dropna().to_numpy()
    out = dict(n=len(r), mean_ratio=float(r.mean()), ratio_ci_lo=lo, ratio_ci_hi=hi, saving=float(1 - r.mean()), p_saving=p_s,
               p_saving_wilcoxon=wilcoxon_p(r - threshold, "less"),
               **{f"p_saving_thr{x:g}": signflip_test(r - x, "less", **perm_kw) for x in sens_thresholds},
               mean_regret_pp=float(g.mean()), regret_upper95=bca_interval(g, side="upper", n_boot=n_boot), p_quality=p_q,
               p_quality_t=t_upper_p(g, delta), frac_regret_zero=float(np.mean(np.isclose(g, 0))), p=iut_p(p_s, p_q),
               topk=float(design.topk.mean()), topk_chance=float(design.topk_chance.iloc[0]),
               spearman=float(rho.mean()) if len(rho) else np.nan,
               spearman_ci=bootstrap_ci(np.mean, rho) if len(rho) > 1 else (np.nan, np.nan))
    out["conclusion"] = "se rechazan ambas H0" if out["p"] < alpha else "no se rechaza"
    return out
