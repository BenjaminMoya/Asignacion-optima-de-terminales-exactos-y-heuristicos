"""Contrastes H1 y H2 de la Propuesta V9c (sec. 3.3, tabla de hipotesis). Funciones puras sobre tablas de corridas.

H1 (asignacion), para cada alternativa j en {uniforme, aleatoria, todo_exacto, todo_heuristico} y cada instancia i:
  D_j(i) = C_j(i) - C_opt(i) (costo = CPU consumido por el arbol, s) y E_j(i) = G_opt(i) - G_j(i) (gap, pp).
  El costo es el CPU real porque el PAR10 con gap objetivo de 1 % se satura en las tripletas de BPP y en PFSP 50x20
  (cambio acordado; CAMBIOS.md). PAR10 e integral primal se informan como sensibilidad.
  Costo:   H0 mu_D <= 0 vs H1 mu_D > 0, permutacion por cambio de signo unilateral (sensibilidad: Wilcoxon).
  Calidad: H0 mu_E >= delta vs H1 mu_E < delta, cota superior BCa al 95 % (sensibilidad: t de Student; delta en 0,25 y 1,0).
  Decision: p_j = max(p_costo, p_calidad) (union-interseccion) y Holm sobre los p_j evaluables. Si la optima coincide con
  j, el contraste no es evaluable y se excluye de Holm. Cada comparacion se clasifica (D31: domina, dominada, compromiso,
  sin evidencia) y los compromisos se resuelven con la integral primal (ver `classify`).

H1 REFORMULADA (D41, corrida 3; PRIMARIA). La familia de comparadores j incluye las alternativas de estrategia (ALTS) y las
  referencias externas (REFS: GP libre, solo exacto, solo heuristica, hibrido manual). Para cada j:
  Costo:   H0 mu_D <= -delta_c  vs  H1 mu_D > -delta_c  (NO inferioridad en costo: la optima no cuesta mas que j en
           delta_c o mas; delta_c = `delta_cost_frac` x B), permutacion por cambio de signo sobre D + delta_c.
  Calidad: la misma no inferioridad de E (H0 mu_E >= delta).
  Decision: p_j_ni = max(p_cost_ni, p_quality) y Holm sobre todos los comparadores evaluables (`p_holm_ni`); H1 se
  sostiene frente a j si p_holm_ni < alpha. La superioridad estricta en costo (p_cost, p_j, p_holm) y la clasificacion D31
  pasan a ser SECUNDARIAS: informan la naturaleza de la diferencia y resuelven los compromisos.
H2 (evaluacion), para cada replica de diseno s: r_s = C_carrera / C_completa y g_s = G_prueba(racing) - G_prueba(completa).
  Ahorro:  H0 mu_r >= 0,70 vs H1 mu_r < 0,70, permutacion de una muestra sobre r_s - 0,70 (sensibilidad: Wilcoxon).
  Calidad: H0 mu_g >= delta vs H1 mu_g < delta, cota superior BCa. p = max de ambos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.runner import par_cost, primal_integral
from src.statistical.stats_utils import (bca_interval, bca_upper_p, bootstrap_ci, friedman_permutation, holm, iut_p,
                                         rank_biserial_paired, signflip_test, t_upper_p, wilcoxon_p)

__all__ = ["STRATS", "ALTS", "REFS", "COMPARATORS", "strategy_blocks", "h1_tests", "classify", "h2_tests"]

STRATS = ("optima", "uniforme", "aleatoria", "todo_exacto", "todo_heuristico")
ALTS = STRATS[1:]
REFS = ("gp_libre", "ref_solo_exacto", "ref_solo_heuristica", "ref_hibrido_manual")     # referencias externas (D24, D41)
COMPARATORS = ALTS + REFS                                                                # familia de H1 (D41)


def strategy_blocks(gt: pd.DataFrame, group_of: dict, pb: dict, tau: float, factor: float) -> pd.DataFrame:
    """Una fila por (instancia, estrategia): CPU, gap, PAR e integral primal medios sobre semillas (y sobre los arboles del
    grupo en las estrategias con una asignacion por semilla). La unidad de analisis es la instancia (V9c 3.3)."""
    d = gt.assign(group=gt.tree.map(group_of))
    d["par"] = [par_cost(r.cpu, r.gap, pb[r.tree], tau, factor) for r in d.itertuples()]
    d["pint"] = [primal_integral(r.cum, r.gaps, pb[r.tree]) for r in d.itertuples()] if "cum" in d else float("nan")
    return d.groupby(["instance", "group"])[["cpu", "gap", "par", "pint"]].mean().reset_index()


def h1_tests(blocks: pd.DataFrame, coincide: dict, delta: float, alpha: float, sens_deltas, perm_kw: dict, n_boot: int,
             delta_cost: float = 0.0, sens_cost=(), comparators=ALTS) -> dict:
    """Contrastes de H1 por comparador. Con los valores por omision (`delta_cost` = 0, `comparators` = ALTS) las columnas
    primarias coinciden con la superioridad de V9c/D31; la corrida 3 pasa `delta_cost` > 0 y COMPARATORS (D41)."""
    wide = lambda m: blocks.pivot(index="instance", columns="group", values=m)
    cost, gap, par, pint = wide("cpu"), wide("gap"), wide("par"), wide("pint")
    rows = []
    for j in comparators:
        if j in coincide or j not in cost:
            rows.append(dict(alt=j, evaluable=False, note=f"coincide con la {coincide.get(j, 'optima')}" if j in coincide else "sin datos"))
            continue
        D = (cost[j] - cost["optima"]).to_numpy()
        E = (gap["optima"] - gap[j]).to_numpy()
        p_c, p_q = signflip_test(D, "greater", **perm_kw), bca_upper_p(E, delta, n_boot=n_boot)
        p_c_ni = signflip_test(D + delta_cost, "greater", **perm_kw)       # H0: mu_D <= -delta_c (la optima cuesta delta_c mas)
        lo, hi = bca_interval(D, n_boot=n_boot)
        rows.append(dict(alt=j, evaluable=True, n=len(D), mean_D=float(D.mean()), median_D=float(np.median(D)), D_ci_lo=lo, D_ci_hi=hi,
                         delta_cost=float(delta_cost), p_cost_ni=p_c_ni, p_cost_ni_wilcoxon=wilcoxon_p(D + delta_cost, "greater"),
                         **{f"p_cost_ni_m{dc:g}": signflip_test(D + dc, "greater", **perm_kw) for dc in sens_cost},
                         p_j_ni=iut_p(p_c_ni, p_q),
                         rank_biserial=rank_biserial_paired(D), p_cost=p_c, p_cost_wilcoxon=wilcoxon_p(D, "greater"),
                         p_cost_par=signflip_test((par[j] - par["optima"]).to_numpy(), "greater", **perm_kw),
                         frac_par_ties=float(np.mean(np.isclose(par[j], par["optima"]))),
                         p_cost_integral=signflip_test((pint[j] - pint["optima"]).to_numpy(), "greater", **perm_kw)
                         if pint[j].notna().all() else np.nan,
                         mean_E=float(E.mean()), E_upper95=bca_interval(E, side="upper", n_boot=n_boot), p_quality=p_q,
                         p_quality_t=t_upper_p(E, delta), frac_E_zero=float(np.mean(np.isclose(E, 0))),
                         **{f"p_quality_delta{dd:g}": bca_upper_p(E, dd, n_boot=n_boot) for dd in sens_deltas},
                         p_j=iut_p(p_c, p_q)))
    t = pd.DataFrame(rows)
    ev = t.evaluable.astype(bool)
    t["p_holm"] = np.nan
    t["p_holm_ni"] = np.nan
    if ev.any():
        t.loc[ev, "p_holm"] = holm(t.loc[ev, "p_j"].tolist())
        t.loc[ev, "p_holm_ni"] = holm(t.loc[ev, "p_j_ni"].tolist())
    classify(t, alpha)
    # D41 (primaria): H1 se sostiene frente a j si la optima no es inferior en costo ni en calidad (Holm sobre la familia)
    t["h1_sostenida"] = [bool(p < alpha) if e else None for p, e in zip(t["p_holm_ni"], ev)]
    t["conclusion_h1"] = ["no evaluable" if not e else "H1 sostenida (no inferior en costo y calidad)" if h
                          else "H1 no sostenida" for e, h in zip(ev, t["h1_sostenida"])]
    refs = blocks[~blocks.group.isin(STRATS)].groupby("group")[["cpu", "gap", "par", "pint"]].mean()
    stat, p = friedman_permutation(cost[[c for c in STRATS if c in cost]].dropna(axis=1))
    return dict(tests=t, refs=refs, friedman=dict(stat=stat, p=p, n_blocks=len(cost)),
                means=blocks.groupby("group")[["cpu", "gap", "par", "pint"]].mean())


def classify(t: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """D31: tipo de cada comparacion y desempate por integral primal en los compromisos (in situ).

    - domina: se rechazan ambas H0 de la IUT (Holm).
    - dominada: la alternativa es mas barata (media D < 0) y la optima no es mejor (media E >= 0).
    - compromiso: efectos opuestos (optima mas barata y peor, o mas cara y mejor). Se resuelve con la prueba de
      permutacion pareada unilateral sobre la integral primal (p_cost_integral), con Holm entre los compromisos.
    - sin evidencia: los efectos favorecen a la optima, pero la IUT no rechaza.
    """
    t["type"], t["p_integral_holm"] = "no evaluable", np.nan
    ev = t.evaluable.astype(bool)
    for i in t.index[ev]:
        D, E = t.at[i, "mean_D"], t.at[i, "mean_E"]
        t.at[i, "type"] = ("domina" if t.at[i, "p_holm"] < alpha else "dominada" if D < 0 and E >= 0
                           else "compromiso" if (D > 0) == (E > 0) else "sin evidencia")
    comp = t.type == "compromiso"
    if comp.any():
        t.loc[comp, "p_integral_holm"] = holm(t.loc[comp, "p_cost_integral"].fillna(1.0).tolist())
    t["conclusion"] = [("no evaluable" if ty == "no evaluable" else "se rechazan ambas H0" if ty == "domina"
                        else "la alternativa domina" if ty == "dominada"
                        else f"compromiso: integral primal {'favorece a la optima' if pi < alpha else 'no favorece a la optima'}"
                        if ty == "compromiso" else "no se rechaza")
                       for ty, pi in zip(t["type"], t["p_integral_holm"])]
    return t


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
