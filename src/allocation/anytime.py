"""Curvas de convergencia por ITERACION (no por tiempo) del solver de asignacion (V8, sec. 2.5).

Las trayectorias de N corridas independientes de CP-SAT (incumbente y cota en cada solucion encontrada, indexadas por
el numero de ramificaciones de la busqueda) se llevan a una grilla logaritmica comun de iteraciones; la brecha de
optimalidad media y su banda Q25-Q75 resultan mucho mas suaves que contra el tiempo de CPU, que varia entre corridas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["ITER_GRID", "run_gap_on_grid", "aggregate_anytime", "time_to_optimum"]

ITER_GRID = np.geomspace(1, 1e6, 200)


def run_gap_on_grid(trace: pd.DataFrame, grid: np.ndarray = ITER_GRID) -> np.ndarray:
    """Brecha de optimalidad (%) = (incumbente - cota) / incumbente de UNA corrida en cada iteracion de la grilla.

    Funcion escalon con arrastre hacia adelante; sin incumbente aun -> 100 %; tras terminar se mantiene el valor final.
    """
    tr = trace.sort_values("iter", kind="stable")
    it = tr["iter"].to_numpy()
    inc, bd = tr.incumbent.ffill().to_numpy(dtype=float), tr.bound.ffill().to_numpy(dtype=float)
    idx = np.searchsorted(it, grid, side="right") - 1
    out = np.full(len(grid), 100.0)
    ok = idx >= 0
    i, b = inc[idx[ok]], bd[idx[ok]]
    has = np.isfinite(i) & np.isfinite(b)
    gap = np.full(ok.sum(), 100.0)
    gap[has] = np.clip((i[has] - b[has]) / np.maximum(np.abs(i[has]), 1e-12) * 100, 0, 100)
    out[ok] = gap
    return out


def aggregate_anytime(conv: pd.DataFrame, grid: np.ndarray = ITER_GRID) -> pd.DataFrame:
    """conv: columnas domain, klass, leaves, lam, seed, iter, incumbent, bound. Devuelve media, Q25, mediana y Q75 por iteracion."""
    rows = []
    for key, g in conv.groupby(["domain", "klass", "leaves", "lam"]):
        M = np.vstack([run_gap_on_grid(r, grid) for _, r in g.groupby("seed")])
        rows.append(pd.DataFrame(dict(zip(["domain", "klass", "leaves", "lam"], key)), index=range(len(grid))).assign(
            iter=grid, gap_mean=M.mean(0), gap_q25=np.percentile(M, 25, 0), gap_median=np.median(M, 0),
            gap_q75=np.percentile(M, 75, 0), n_runs=M.shape[0]))
    return pd.concat(rows, ignore_index=True)


def time_to_optimum(runs: pd.DataFrame) -> pd.DataFrame:
    """Tiempo de CPU al optimo probado (status OPTIMAL) y brecha primal frente al mejor objetivo conocido (minimo entre
    corridas) por (dominio, clase, hojas, lambda)."""
    r = runs.copy()
    r["best_obj"] = r.groupby(["domain", "klass", "leaves", "lam"]).objective.transform("min")
    r["primal_gap_pct"] = (r.objective - r.best_obj) / r.best_obj.abs().clip(lower=1e-12) * 100
    r["optimal"] = r.status.eq("OPTIMAL")
    return r.groupby(["domain", "klass", "depth", "leaves", "lam"]).agg(
        n_runs=("seed", "size"), pct_optimal=("optimal", lambda s: 100 * s.mean()),
        t_opt_median=("cpu_s", lambda s: s[r.loc[s.index, "optimal"]].median()),
        t_opt_q25=("cpu_s", lambda s: s[r.loc[s.index, "optimal"]].quantile(.25)),
        t_opt_q75=("cpu_s", lambda s: s[r.loc[s.index, "optimal"]].quantile(.75)),
        primal_gap_mean=("primal_gap_pct", "mean"), primal_gap_max=("primal_gap_pct", "max")).reset_index()
