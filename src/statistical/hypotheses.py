"""Contrastes de H1, H2 y H3 (propuesta V8, sec. 3.3). Funciones puras sobre tablas de corridas de arboles.

H1 (asignacion): Friedman global por permutacion + cuatro contrastes pareados direccionales (optima frente a cada alternativa)
  con Holm, y H1b (no inferioridad en gap) con Holm. H2 (orden de composicion): (C,H,E) frente a (C,E,H), Wilcoxon pareado por
  par de terminales con Holm; el analisis por estado entrante es solo descriptivo. H3 (evaluacion): CPU de diseno de racing +
  capping frente a evaluacion completa, y H3b (no inferioridad del arbol elegido sobre prueba).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.racing import run_cost
from src.profiling.exporter import state_of_gap
from src.statistical.stats_utils import bootstrap_ci, friedman_permutation, holm, noninferiority, paired_contrast

__all__ = ["STRATS", "strategy_blocks", "h1_tests", "h2_gains", "h2_tests", "h3_tests"]

STRATS = ("optima", "uniforme", "aleatoria", "todo_exacto", "todo_heuristico")


# --- H1 / H1b ------------------------------------------------------------------
def strategy_blocks(gt: pd.DataFrame, group_of: dict[str, str], budgets: dict[str, float], tau: float) -> pd.DataFrame:
    """Una fila por (instancia, estrategia): costo PAR10 (tiempo hasta el objetivo con penalizacion), gap y CPU medios sobre
    semillas (y sobre los arboles del grupo, en las estrategias con un arbol por semilla)."""
    d = gt.assign(group=gt.tree.map(group_of))
    d["par10"] = [run_cost(r.cpu, r.gap, budgets[r.tree], tau, False) for r in d.itertuples()]
    return d.groupby(["instance", "group"])[["par10", "gap", "cpu"]].mean().reset_index()


def h1_tests(blocks: pd.DataFrame, margin: float = 0.5) -> dict:
    """Friedman global, contrastes pareados H1 (menor costo que cada alternativa) y H1b (no inferioridad del gap), con Holm."""
    wide = lambda m: blocks.pivot(index="instance", columns="group", values=m)
    cost, gap = wide("par10")[list(STRATS)], wide("gap")[list(STRATS)]
    stat, p = friedman_permutation(cost)
    rows = []
    for alt in STRATS[1:]:
        c = paired_contrast(cost["optima"], cost[alt])
        ni = noninferiority((gap["optima"] - gap[alt]).to_numpy(), margin)
        rows.append(dict(alt=alt, **{f"h1_{k}": v for k, v in c.items()}, **{f"h1b_{k}": v for k, v in ni.items()}))
    t = pd.DataFrame(rows)
    t["h1_p_holm"], t["h1b_p_holm"] = holm(t.h1_p.tolist()), holm(t.h1b_p.tolist())
    refs = blocks[~blocks.group.isin(STRATS)].groupby("group")[["par10", "gap", "cpu"]].mean()
    return dict(friedman=dict(stat=stat, p=p, n_blocks=len(cost)), mean_ranks=cost.rank(axis=1).mean(), tests=t, refs=refs)


# --- H2 -------------------------------------------------------------------------
def h2_gains(gt: pd.DataFrame, meta: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Ganancia de calidad por segundo de CPU de las hojas X e Y de plantillas (C, X, Y).

    `meta[tree] = (par, orden)` con orden 'HE' o 'EH'. Devuelve una fila por (corrida, hoja) con el estado entrante de la hoja y
    una columna `G_pair` (ganancia conjunta de X e Y) por corrida.
    """
    rows = []
    for r in gt.itertuples():
        gaps = [(c - r.best_known) / r.best_known * 100 for c in r.costs]       # gap tras cada hoja
        cum = [0.0] + list(r.cum)
        for leaf, name in ((1, "X"), (2, "Y")):
            cpu = max(cum[leaf + 1] - cum[leaf], 1e-6)
            rows.append(dict(tree=r.tree, pair=meta[r.tree][0], order=meta[r.tree][1], instance=r.instance, seed=r.seed, leaf=name,
                             state_in=state_of_gap(gaps[leaf - 1]), gain=(gaps[leaf - 1] - gaps[leaf]) / cpu,
                             G_pair=(gaps[0] - gaps[2]) / max(cum[3] - cum[1], 1e-6)))
    return pd.DataFrame(rows)


def h2_tests(g: pd.DataFrame) -> dict:
    """H2: G(C,H,E) > G(C,E,H) por par de terminales (Wilcoxon pareado por instancia, Holm); tabla descriptiva por estado entrante."""
    pair_g = g[g.leaf == "X"].groupby(["pair", "order", "instance"]).G_pair.mean().unstack("order")
    rows = []
    for pair, d in pair_g.groupby(level="pair"):
        rows.append(dict(pair=pair, **paired_contrast(-d.HE.to_numpy(), -d.EH.to_numpy())))    # menor(-G_HE) <=> G_HE mayor
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.tolist())
    return dict(tests=t, by_state=g.groupby(["order", "leaf", "state_in"]).gain.agg(["mean", "count"]).reset_index())


# --- H3 / H3b ---------------------------------------------------------------------
def h3_tests(design: pd.DataFrame, test_gap: dict[str, float], margin: float = 0.5) -> dict:
    """`design`: una fila por semilla de diseno con cpu_full, cpu_race, cpu_race_total (con costo de calibracion), winner_full,
    winner_race y spearman. `test_gap`: gap medio en prueba de cada arbol elegido."""
    delta = np.array([test_gap[r] - test_gap[f] for r, f in zip(design.winner_race, design.winner_full)])
    rho_lo, rho_hi = bootstrap_ci(lambda x: float(np.mean(x)), design.spearman.to_numpy())
    return dict(h3_total=paired_contrast(design.cpu_race_total, design.cpu_full), h3_selection=paired_contrast(design.cpu_race, design.cpu_full),
                h3b=noninferiority(delta, margin), spearman=dict(mean=float(design.spearman.mean()), lo=rho_lo, hi=rho_hi),
                saving_selection=float(1 - design.cpu_race.mean() / design.cpu_full.mean()))
