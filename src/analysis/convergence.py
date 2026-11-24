"""Curvas de convergencia (plan F6): agregacion de replicas sobre una grilla comun y control de suavidad.

Reglas: cada curva es la mediana (con banda Q25-Q75) de >= `min_replicas` replicas sobre una grilla comun de `n` puntos;
cada replica se lleva a la grilla con arrastre del ultimo valor ('step', para magnitudes "mejor hasta ahora") o con
interpolacion lineal ('linear'); no se aplica LOESS ni medias moviles. `curve_quality` exige >= `min_points` valores
distintos y que ningun salto entre puntos consecutivos supere `max_step_frac` del rango total; si falla, la figura lo
declara ("convergencia abrupta") en lugar de suavizar artificialmente.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["grid_for", "to_grid", "aggregate", "curve_quality"]


def grid_for(xs: list[np.ndarray], n: int = 200, log: bool = True) -> np.ndarray:
    allx = np.concatenate([np.asarray(x, float) for x in xs if len(x)])
    lo, hi = allx.min(), allx.max()
    if log:
        lo = max(lo, hi * 1e-6, 1e-9) if lo <= 0 else lo
        return np.geomspace(lo, hi, n)
    return np.linspace(lo, hi, n)


def to_grid(x, y, grid: np.ndarray, mode: str = "step") -> np.ndarray:
    """Valores de una replica en la grilla. Antes del primer punto: NaN; despues del ultimo: se mantiene el ultimo valor."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if mode == "linear":
        out = np.interp(grid, x, y)
        out[grid < x[0]] = np.nan
        return out
    idx = np.searchsorted(x, grid, side="right") - 1
    out = np.where(idx >= 0, y[np.clip(idx, 0, None)], np.nan)
    return out


def aggregate(reps: list[tuple], grid: np.ndarray, mode: str = "step", min_cover: float = 0.5) -> pd.DataFrame:
    """reps: [(x, y), ...] -> DataFrame (x, median, q25, q75, mean, ci_lo, ci_hi, n) en la grilla.

    Solo se conservan los puntos de la grilla donde al menos `min_cover` de las replicas ya tienen datos (al inicio, pocas
    replicas producen picos que no representan al conjunto). ci_lo y ci_hi: IC95 % de la media (t de Student).
    """
    import warnings
    from scipy import stats
    M = np.vstack([to_grid(x, y, grid, mode) for x, y in reps])
    n = np.sum(~np.isnan(M), 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, sd = np.nanmean(M, 0), np.nanstd(M, 0, ddof=1)
        hw = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(np.maximum(n, 1))
        d = pd.DataFrame(dict(x=grid, median=np.nanmedian(M, 0), q25=np.nanpercentile(M, 25, 0), q75=np.nanpercentile(M, 75, 0),
                              mean=mean, ci_lo=mean - hw, ci_hi=mean + hw, n=n))
    return d[d.n >= min_cover * len(reps)].reset_index(drop=True)


def curve_quality(y, min_points: int = 30, max_step_frac: float = 0.25) -> dict:
    """Control de suavidad de la curva mediana."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if len(y) < 2:
        return dict(ok=False, n_distinct=len(np.unique(y)), max_step_frac=float("nan"))
    rng = np.ptp(y)
    step = float(np.max(np.abs(np.diff(y))) / rng) if rng > 0 else 0.0
    nd = len(np.unique(np.round(y, 12)))
    return dict(ok=bool(nd >= min_points and step <= max_step_frac), n_distinct=int(nd), max_step_frac=step)
