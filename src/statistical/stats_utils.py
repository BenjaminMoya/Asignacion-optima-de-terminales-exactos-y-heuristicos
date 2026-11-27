"""Pruebas estadisticas de OE5 (Propuesta V9c, sec. 3.3 y Anexo D).

Primarias (no suponen normalidad; adecuadas para un PAR10 asimetrico por las penalizaciones):
  - signflip_test: prueba de permutacion por cambio de signo sobre la media de las diferencias (exacta si n <= 20, Monte
    Carlo si no). Bajo H0 las diferencias son simetricas en torno a 0, de modo que cada signo es intercambiable.
  - bca_interval / bca_upper_p: bootstrap BCa (Efron, 1987) y el p-valor de no inferioridad obtenido invirtiendo la cota
    superior unilateral: el menor alpha con el que la cota queda bajo el margen.
  - iut_p: prueba de union-interseccion (se concluye solo si se rechazan ambas H0; p = maximo); holm: Holm-Bonferroni.
Sensibilidad: Wilcoxon de rangos con signo y t de Student. Tamano de efecto: correlacion biserial de rangos pareada.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats

__all__ = ["holm", "signflip_test", "bca_interval", "bca_upper_p", "iut_p", "rank_biserial_paired", "wilcoxon_p", "t_upper_p",
           "bootstrap_ci", "power_noninferiority", "friedman_permutation", "perm_two_sample"]


def perm_two_sample(a, b, n_mc: int = 10_000, seed: int = 0) -> float:
    """p-valor bilateral de la prueba de permutacion de dos muestras independientes sobre la diferencia de medias
    (Monte Carlo; (hits + 1) / (n_mc + 1))."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x, na = np.r_[a, b], len(a)
    obs = abs(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_mc):
        p = rng.permutation(x)
        hits += abs(p[:na].mean() - p[na:].mean()) >= obs - 1e-12
    return (hits + 1) / (n_mc + 1)


def holm(p: list[float]) -> list[float]:
    """Correccion de Holm-Bonferroni (p-valores ajustados, monotonos)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def signflip_test(d, alternative: str = "greater", exact_max_n: int = 20, n_mc: int = 100_000, seed: int = 0) -> float:
    """p-valor de la prueba de permutacion por cambio de signo para H1: media(d) > 0 ('greater') o < 0 ('less')."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0 or np.allclose(d, 0):
        return 1.0
    obs = d.mean()
    sgn = 1 if alternative == "greater" else -1
    if n <= exact_max_n:
        hits, total = 0, 0
        for chunk in _sign_chunks(n):
            m = (chunk * d).mean(1)
            hits += int(np.sum(sgn * m >= sgn * obs - 1e-12))
            total += len(m)
        return hits / total
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, n_mc, 20_000):
        k = min(20_000, n_mc - start)
        m = (rng.choice((-1.0, 1.0), (k, n)) * d).mean(1)
        hits += int(np.sum(sgn * m >= sgn * obs - 1e-12))
    return (hits + 1) / (n_mc + 1)


def _sign_chunks(n: int, size: int = 2**16):
    """Todas las 2^n combinaciones de signos, por bloques."""
    total = 2 ** n
    for start in range(0, total, size):
        idx = np.arange(start, min(start + size, total), dtype=np.int64)
        bits = (idx[:, None] >> np.arange(n)) & 1
        yield 1.0 - 2.0 * bits


def _bca_params(x: np.ndarray, stat, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(x)
    theta = stat(x)
    boot = np.array([stat(x[i]) for i in rng.integers(0, n, (n_boot, n))])
    prop = np.clip(np.mean(boot < theta) + 0.5 * np.mean(boot == theta), 1 / (2 * n_boot), 1 - 1 / (2 * n_boot))
    z0 = stats.norm.ppf(prop)
    jack = np.array([stat(np.delete(x, i)) for i in range(n)])
    u = jack.mean() - jack
    den = 6 * (np.sum(u ** 2) ** 1.5)
    a = float(np.sum(u ** 3) / den) if den > 0 else 0.0
    return theta, np.sort(boot), z0, a


def bca_interval(x, stat=np.mean, alpha: float = 0.05, n_boot: int = 10_000, side: str = "two", seed: int = 0):
    """Intervalo BCa: side='upper' -> cota superior unilateral al 1-alpha; 'two' -> (lo, hi) bilateral al 1-alpha."""
    x = np.asarray(x, float)
    if len(x) < 2 or np.allclose(x, x[0]):
        v = float(stat(x)) if len(x) else float("nan")
        return v if side == "upper" else (v, v)
    _, boot, z0, a = _bca_params(x, stat, n_boot, seed)

    def q(level):
        z = stats.norm.ppf(level)
        adj = stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        return float(np.quantile(boot, np.clip(adj, 0, 1)))
    return q(1 - alpha) if side == "upper" else (q(alpha / 2), q(1 - alpha / 2))


def bca_upper_p(x, margin: float, stat=np.mean, n_boot: int = 10_000, seed: int = 0) -> float:
    """p-valor de no inferioridad H0: stat >= margin frente a H1: stat < margin, invirtiendo la cota superior BCa.

    Es el menor alpha tal que la cota superior unilateral BCa al 1 - alpha es menor que `margin`: si G es la
    distribucion bootstrap, q = G(margin) y w = Phi^-1(q) - z0, la cota iguala al margen cuando
    z_{1-alpha} = w / (1 + a w) - z0, de donde alpha = 1 - Phi(z).
    """
    x = np.asarray(x, float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return 0.0 if (len(x) and float(stat(x)) < margin) else 1.0
    _, boot, z0, a = _bca_params(x, stat, n_boot, seed)
    q = np.clip(np.mean(boot < margin), 1 / (2 * n_boot), 1 - 1 / (2 * n_boot))
    w = stats.norm.ppf(q) - z0
    den = 1 + a * w
    if den <= 0:
        return 0.0
    z = w / den - z0
    return float(np.clip(1 - stats.norm.cdf(z), 0.0, 1.0))


def iut_p(*ps: float) -> float:
    """Union-interseccion: se concluye solo si se rechazan todas las H0; el p-valor compuesto es el maximo."""
    return float(max(ps))


def rank_biserial_paired(d) -> float:
    """Correlacion biserial de rangos para pares: (suma de rangos positivos - negativos) / suma total, sobre d."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wilcoxon_p(d, alternative: str = "greater") -> float:
    d = np.asarray(d, float)
    return 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d, alternative=alternative, zero_method="zsplit").pvalue)


def t_upper_p(x, margin: float) -> float:
    """t de Student unilateral para H0: media >= margin (sensibilidad de la no inferioridad)."""
    x = np.asarray(x, float)
    n, m = len(x), float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return (0.0 if m < margin else 1.0) if se == 0 else float(stats.t.cdf((m - margin) / se, n - 1))


def bootstrap_ci(fn, *arrays, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Intervalo percentil (1 - alpha) de `fn(*arrays)` remuestreando filas en par."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    m = len(arrays[0])
    vals = [fn(*(a[idx] for a in arrays)) for idx in rng.integers(0, m, (n, m))]
    vals = [v for v in vals if np.isfinite(v)]
    return (float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))) if vals else (np.nan,) * 2


def power_noninferiority(pool, n: int, margin: float, alpha: float = 0.05, m_comparisons: int = 4, n_sim: int = 2000,
                         n_boot: int = 500, seed: int = 0, shift: float = 0.0) -> float:
    """Potencia simulada de la no inferioridad con diferencia verdadera nula (Anexo D) o igual a `shift`.

    Remuestrea `n` pares de `pool` (diferencias observadas en validacion, centradas en `shift`; 0 por omision: criterio
    declarado en V9c) y aplica la cota superior bootstrap percentil con nivel alpha / m_comparisons (Bonferroni: cota
    conservadora de Holm). Se usa el percentil y no BCa dentro de la simulacion por costo de computo; es una aproximacion
    declarada. Con `shift` igual a la diferencia media observada en validacion se obtiene la potencia en el efecto esperado
    (D40; informativa).
    """
    c = np.asarray(pool, float) - np.mean(pool) + shift
    if not len(c):
        return float("nan")
    rng = np.random.default_rng(seed)
    thr, hits = alpha / m_comparisons, 0
    for _ in range(n_sim):
        s = c[rng.integers(0, len(c), n)]
        means = s[rng.integers(0, n, (n_boot, n))].mean(1)
        hits += np.quantile(means, 1 - thr) < margin
    return hits / n_sim


def friedman_permutation(wide, n_perm: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Friedman con p-valor por permutacion dentro de cada bloque (solo descriptivo en V9c)."""
    if wide.shape[1] < 3 or wide.shape[0] < 2 or np.allclose(wide.std(axis=1), 0):
        return float("nan"), float("nan")
    r = wide.rank(axis=1).to_numpy()
    b, k = r.shape
    q = lambda rr: 12 / (b * k * (k + 1)) * (rr.sum(0) ** 2).sum() - 3 * b * (k + 1)
    obs, rng = q(r), np.random.default_rng(seed)
    ge = sum(q(rng.permuted(r, axis=1)) >= obs - 1e-12 for _ in range(n_perm))
    return float(obs), (ge + 1) / (n_perm + 1)
