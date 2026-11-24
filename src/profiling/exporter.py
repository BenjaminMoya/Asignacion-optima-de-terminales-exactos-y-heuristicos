"""Tablas de perfilado por estado (Propuesta V9c, sec. 2.3 y Anexo B).

Cada celda (terminal k, presupuesto b, estado entrante sigma) se mide con varias semillas sobre las instancias de
ENTRENAMIENTO y entrega:
  c_cpu      tiempo medio del terminal (s), objetivo del modelo (se normaliza por B al construir las opciones);
  c_par10    costo penalizado respecto del objetivo de mejora de estado (Anexo B.2);
  g_raw      gap medio de salida (%); g_bar su regresion isotonica no creciente en b (Anexo B.4);
  tau        estado de salida modal; kappa (consistencia con tau) y e_trans (error absoluto del gap) (Anexo B.3);
  timeout_rate, censored_rate (timeout sin exito: censura estricta), success_rate y semiamplitudes del IC95 %.

Estados (V9c 2.3): s0 sin solucion; s1 gap > 5 %; s2 1 % < gap <= 5 %; s3 0 < gap <= 1 %; s4 gap = 0.
Exito (Anexo B.2): el estado de salida es estrictamente mejor que el de entrada o, desde s3, el gap baja estrictamente.
Desde s4 no hay mejora posible: no se perfila (solo el terminal vacio).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["KEYS", "state_of_gap", "isotonic_decreasing", "build_cells", "precision_curve"]

KEYS = ["domain", "klass", "partition", "terminal", "kind", "role", "budget", "state_in"]


def state_of_gap(gap: float, cuts=(5.0, 1.0), zero_tol: float = 1e-9) -> int:
    """Estado de calidad (1 a 4) de una solucion con gap `gap` (%) respecto de la referencia."""
    if gap > cuts[0]:
        return 1
    if gap > cuts[1]:
        return 2
    return 3 if gap > zero_tol else 4


def isotonic_decreasing(y: np.ndarray) -> np.ndarray:
    """Regresion isotonica no creciente (PAV, pesos iguales)."""
    blocks = []  # [valor, peso]
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2 = blocks.pop()
            v1, w1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    return np.concatenate([[v] * w for v, w in blocks])


def _halfwidth(x: pd.Series) -> float:
    n = len(x)
    return float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")


def annotate_runs(raw: pd.DataFrame, cuts=(5.0, 1.0), zero_tol: float = 1e-9, par_factor: float = 10.0) -> pd.DataFrame:
    """Agrega a cada corrida: gap (%), estado de salida, exito, censura estricta y costo PAR."""
    d = raw.copy()
    d["gap_signed"] = (d.cost - d.ref) / d.ref * 100
    d["gap"] = d.gap_signed.clip(lower=0.0)                    # < 0 solo si se supera la referencia (se reporta aparte)
    d["state_out"] = [state_of_gap(g, cuts, zero_tol) for g in d.gap]
    better_state = d.state_out > d.state_in
    better_gap_s3 = (d.state_in == 3) & (d.gap < d.gap_in - zero_tol)
    d["success"] = np.where(d.state_in == 0, True, better_state | better_gap_s3)
    d["censored"] = d.timeout & ~d.success                     # censura estricta: timeout sin exito (Anexo B.2)
    bud = d.budget.where(d.budget > 0, d.cpu_time)
    d["par"] = d.cpu_time.where(d.success, par_factor * bud)
    return d


def build_cells(raw: pd.DataFrame, cuts=(5.0, 1.0), zero_tol: float = 1e-9, par_factor: float = 10.0
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tabla de celdas a partir de corridas crudas.

    Args:
        raw: una fila por corrida (domain, klass, partition, instance, terminal, kind, role, budget, state_in, seed, cost,
             cpu_time, timeout, ref, gap_in).
    Returns:
        (celdas, confusion, corridas anotadas).
    """
    d = annotate_runs(raw, cuts, zero_tol, par_factor)
    g = d.groupby(KEYS)
    cells = g.agg(c_cpu=("cpu_time", "mean"), c_par10=("par", "mean"), g_raw=("gap", "mean"),
                  success_rate=("success", "mean"), timeout_rate=("timeout", "mean"), censored_rate=("censored", "mean"),
                  overrun_rate=("overrun", "mean"), n=("gap", "size"), n_instances=("instance", "nunique"),
                  hw_cpu=("cpu_time", _halfwidth), hw_gap=("gap", _halfwidth),
                  tau=("state_out", lambda s: int(s.mode().iloc[0]))).reset_index()
    cells = cells.sort_values(KEYS[:-2] + ["state_in", "budget"]).reset_index(drop=True)
    by = ["domain", "klass", "partition", "terminal", "state_in"]
    cells["g_bar"] = cells.groupby(by).g_raw.transform(lambda s: isotonic_decreasing(s.to_numpy()))
    d = d.merge(cells[KEYS + ["tau", "g_bar"]], on=KEYS)
    cells = cells.merge(d.assign(hit=d.state_out == d.tau, err=(d.gap - d.g_bar).abs()).groupby(KEYS).agg(
        kappa=("hit", "mean"), e_trans=("err", "mean")).reset_index(), on=KEYS)
    conf = pd.crosstab([d.domain, d.tau], d.state_out)
    return cells, conf, d


def precision_flags(cells: pd.DataFrame, max_rel: float = 0.10, gap_floor_pp: float = 0.05) -> pd.DataFrame:
    """Criterio de precision (Anexo D): semiamplitud del IC95 % <= max_rel x media, por celda, para CPU y gap.

    Para el gap, cuya media puede ser 0, el criterio relativo no esta definido; se usa ademas un piso absoluto de
    `gap_floor_pp` puntos porcentuales (una decima del margen de no inferioridad delta = 0,5 pp).
    """
    c = cells.copy()
    c["ok_cpu"] = c.hw_cpu <= max_rel * c.c_cpu
    c["ok_gap"] = c.hw_gap <= np.maximum(max_rel * c.g_raw, gap_floor_pp)
    c["ok_precision"] = c.ok_cpu & c.ok_gap
    return c


def precision_curve(runs: pd.DataFrame, max_seeds: int, metric: str = "cpu_time") -> pd.DataFrame:
    """Semiamplitud relativa media del IC95 % de la media por celda al usar las primeras n semillas (n = 2..max_seeds).

    Curva de convergencia de la estimacion (figura C4): promedio sobre todas las celdas, por dominio.
    """
    rows = []
    for dom, dd in runs.groupby("domain"):
        for n in range(2, max_seeds + 1):
            sub = dd[dd.seed < n]
            g = sub.groupby(KEYS)[metric]
            hw = g.apply(_halfwidth)
            mu = g.mean().abs().clip(lower=1e-12)
            rel = (hw / mu).replace([np.inf, -np.inf], np.nan).dropna()
            rows.append(dict(domain=dom, seeds=n, rel_halfwidth_mean=float(rel.mean()), rel_halfwidth_q25=float(rel.quantile(.25)),
                             rel_halfwidth_q75=float(rel.quantile(.75)), cells=int(rel.size)))
    return pd.DataFrame(rows)
