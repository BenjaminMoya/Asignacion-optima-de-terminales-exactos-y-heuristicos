"""Utilidades estadisticas pareadas (propuesta V8, sec. 3.3): Holm, Friedman, contrastes pareados, no inferioridad y potencia.

Todas las comparaciones son pareadas por instancia (bloque). Como tamano de efecto se usa la correlacion biserial de rangos
para datos pareados (Kerby, 2014) y la mediana de las diferencias, con intervalos de confianza por bootstrap pareado.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["holm", "friedman_blocks", "friedman_permutation", "bootstrap_ci", "rank_biserial_paired", "paired_contrast", "noninferiority",
           "power_noninferiority"]


def holm(p: list[float]) -> list[float]:
    """Correccion de Holm-Bonferroni (p-valores ajustados, monotonos)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def friedman_blocks(wide: pd.DataFrame) -> tuple[float, float]:
    """Friedman con filas = bloques (instancias) y columnas = tratamientos. Devuelve (estadistico, p asintotico)."""
    if wide.shape[1] < 3 or wide.shape[0] < 2 or np.allclose(wide.std(axis=1), 0):
        return float("nan"), float("nan")
    r = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    return float(r.statistic), float(r.pvalue)


def friedman_permutation(wide: pd.DataFrame, n_perm: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Friedman con p-valor por permutacion (rangos permutados dentro de cada bloque): con <= 5 tratamientos la aproximacion
    chi-cuadrado no es fiable. Devuelve (estadistico, p)."""
    if wide.shape[1] < 3 or wide.shape[0] < 2 or np.allclose(wide.std(axis=1), 0):
        return float("nan"), float("nan")
    r = wide.rank(axis=1).to_numpy()
    b, k = r.shape
    q = lambda rr: 12 / (b * k * (k + 1)) * (rr.sum(0) ** 2).sum() - 3 * b * (k + 1)
    obs, rng = q(r), np.random.default_rng(seed)
    ge = sum(q(rng.permuted(r, axis=1)) >= obs - 1e-12 for _ in range(n_perm))
    return float(obs), (ge + 1) / (n_perm + 1)


def bootstrap_ci(fn: Callable, *arrays: np.ndarray, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Intervalo percentil (1 - alpha) de `fn(*arrays)` remuestreando filas EN PAR (bootstrap pareado)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    m = len(arrays[0])
    vals = [fn(*(a[idx] for a in arrays)) for idx in rng.integers(0, m, (n, m))]
    vals = [v for v in vals if np.isfinite(v)]
    return (float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))) if vals else (float("nan"),) * 2


def rank_biserial_paired(x: np.ndarray, y: np.ndarray) -> float:
    """Correlacion biserial de rangos para pares: (suma de rangos positivos - negativos) / suma total, sobre d = x - y."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_contrast(better: np.ndarray, other: np.ndarray, n_boot: int = 2000) -> dict:
    """Contraste unilateral pareado H1: `better` < `other` (Wilcoxon de rangos con signo). Devuelve p, mediana de other - better,
    biserial de rangos (positiva = `better` menor) e IC bootstrap de la mediana."""
    better, other = np.asarray(better, float), np.asarray(other, float)
    d = other - better
    p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(other, better, alternative="greater", zero_method="zsplit").pvalue)
    lo, hi = bootstrap_ci(lambda a, b: float(np.median(a - b)), other, better, n=n_boot)
    return dict(p=p, median_diff=float(np.median(d)), rank_biserial=rank_biserial_paired(other, better), ci_lo=lo, ci_hi=hi, n=len(d))


def noninferiority(delta: np.ndarray, margin: float = 0.5, alpha: float = 0.05, n_boot: int = 2000) -> dict:
    """Prueba unilateral de no inferioridad sobre las diferencias pareadas `delta` (propuesto - referencia).

    H0: media(delta) >= margin; H1: media(delta) < margin. Primaria: t pareada unilateral (se rechaza si la cota superior del
    IC unilateral al 1 - alpha es menor que `margin`). Sensibilidad: cota superior por bootstrap. Fijadas de antemano.
    """
    delta = np.asarray(delta, float)
    n, m = len(delta), float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    p = (0.0 if m < margin else 1.0) if se == 0 else float(stats.t.cdf((m - margin) / se, n - 1))
    upper = m + stats.t.ppf(1 - alpha, n - 1) * se if n > 1 else m
    rng = np.random.default_rng(0)
    boot_upper = float(np.percentile(delta[rng.integers(0, n, (n_boot, n))].mean(1), 100 * (1 - alpha)))
    return dict(mean=m, upper=float(upper), p=p, boot_upper=boot_upper, reject=bool(upper < margin), n=n)


def power_noninferiority(pool: np.ndarray, n: int, margin: float = 0.5, alpha: float = 0.05, m_comparisons: int = 1,
                         n_sim: int = 2000, seed: int = 0) -> float:
    """Potencia simulada de la prueba de no inferioridad con diferencia verdadera nula.

    Remuestrea `n` pares de `pool` (diferencias observadas en validacion, centradas en 0) y aplica la prueba t unilateral con
    nivel alpha / m_comparisons (Bonferroni, cota conservadora de Holm). Devuelve la fraccion de rechazos.
    """
    c = np.asarray(pool, float) - np.mean(pool)
    rng = np.random.default_rng(seed)
    thr = alpha / m_comparisons
    hits = 0
    for _ in range(n_sim):
        s = c[rng.integers(0, len(c), n)]
        se = s.std(ddof=1) / np.sqrt(n)
        hits += (se == 0 and 0 < margin) or (se > 0 and stats.t.cdf((s.mean() - margin) / se, n - 1) <= thr)
    return hits / n_sim
