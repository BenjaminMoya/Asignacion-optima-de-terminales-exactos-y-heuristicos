"""Tablas de perfilado por estado (propuesta V8, sec. 2.3).

Cada celda (terminal k, presupuesto b, estado entrante sigma) se mide con 30 semillas sobre las instancias de
ENTRENAMIENTO y entrega: consumo medio de CPU (objetivo del modelo), costo PAR10 respecto del objetivo de mejora de
estado (complementario), gap medio de salida (suavizado con regresion isotonica solo en el gap), estado de salida modal
tau, indice de consistencia kappa y error de transicion E_trans. Los presupuestos medidos SON los 15 niveles de THETA,
asi que no se interpola (PCHIP queda fuera: solo era un analisis de sensibilidad).

Estados: sigma0 = sin solucion; sigma1 = gap > 5 %; sigma2 = 1 % < gap <= 5 %; sigma3 = gap <= 1 %.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["THETA", "UNIT", "GAP_CUTS", "KEYS", "state_of_gap", "isotonic_decreasing", "build_cells", "export_profile_tables"]

# --- Constantes --------------------------------------------------------------
THETA = tuple(float(x) for x in np.round(np.geomspace(0.01, 1.0, 15), 3))   # 15 niveles log entre 0,01 y 1 s (multiplos de 1 ms)
UNIT = 1e-3                                                                  # resolucion de presupuesto (s) del DP
GAP_CUTS = (5.0, 1.0)                                                        # umbrales de gap (%) entre estados
KEYS = ["domain", "klass", "partition", "terminal", "kind", "role", "budget", "state_in"]


# --- API publica -------------------------------------------------------------
def state_of_gap(gap: float) -> int:
    """Estado de calidad (1, 2 o 3) de una solucion con gap relativo `gap` (%)."""
    return 1 if gap > GAP_CUTS[0] else 2 if gap > GAP_CUTS[1] else 3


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


def build_cells(raw: pd.DataFrame, bks: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabla de celdas a partir de corridas crudas.

    Args:
        raw: una fila por corrida (domain, klass, partition, instance, terminal, kind, role, budget, state_in, seed,
            cost, cpu_time, censored).
        bks: mejor valor conocido (referencia del gap) por instancia.

    Returns:
        (celdas, confusion): una fila por (terminal, presupuesto, estado entrante) con c_cpu, c_par10, g_raw, g_bar
        (isotonica), tau, kappa, e_trans, success_rate, censored_rate y n; y la matriz de confusion entre el estado
        modal predicho (tau) y el observado, por dominio.
    """
    d = raw.copy()
    d["gap"] = ((d.cost - d.instance.map(bks)) / d.instance.map(bks) * 100).clip(lower=0)
    d["state_out"] = d.gap.map(state_of_gap)
    d["success"] = (d.state_out > d.state_in) | ((d.state_in == 3) & (d.state_out == 3))
    d["par10"] = d.cpu_time.where(d.success, 10 * d.budget.where(d.budget > 0, d.cpu_time.clip(lower=1e-3)))
    g = d.groupby(KEYS)
    cells = g.agg(c_cpu=("cpu_time", "mean"), c_par10=("par10", "mean"), g_raw=("gap", "mean"),
                  success_rate=("success", "mean"), censored_rate=("censored", "mean"), n=("gap", "size"),
                  tau=("state_out", lambda s: int(s.mode().iloc[0]))).reset_index()
    cells = cells.sort_values(KEYS[:-2] + ["state_in", "budget"]).reset_index(drop=True)
    by = ["domain", "klass", "partition", "terminal", "state_in"]
    cells["g_bar"] = cells.groupby(by).g_raw.transform(lambda s: isotonic_decreasing(s.to_numpy()))
    d = d.merge(cells[KEYS + ["tau", "g_bar"]], on=KEYS)
    cells = cells.merge(d.assign(hit=d.state_out == d.tau, err=(d.gap - d.g_bar).abs()).groupby(KEYS).agg(
        kappa=("hit", "mean"), e_trans=("err", "mean")).reset_index(), on=KEYS)
    return cells, pd.crosstab([d.domain, d.tau], d.state_out)


def export_profile_tables(raw: pd.DataFrame, pool: pd.DataFrame, bks: dict[str, float], out_dir: Path) -> pd.DataFrame:
    """Escribe `<dom>_profiles`, `<dom>_confusion` y `<dom>_state_gap` (CSV y Parquet si hay pyarrow); devuelve las celdas.

    `pool` trae las soluciones entrantes por estado (instance, domain, klass, partition, state, gap_in); su gap medio por
    estado es el gap del terminal vacio (conserva el estado).
    """
    cells, conf = build_cells(raw, bks)
    sg = pool.groupby(["domain", "klass", "partition", "state"]).gap_in.mean().rename("g_state").reset_index()
    out_dir.mkdir(parents=True, exist_ok=True)
    for dom in sorted(cells.domain.unique()):
        for name, t in (("profiles", cells), ("state_gap", sg)):
            t = t[t.domain == dom]
            t.to_csv(out_dir / f"{dom}_{name}.csv", index=False)
            try:
                t.to_parquet(out_dir / f"{dom}_{name}.parquet", index=False)
            except ImportError:  # sin pyarrow: el CSV basta
                pass
        conf.loc[dom].to_csv(out_dir / f"{dom}_confusion.csv")
    return cells
