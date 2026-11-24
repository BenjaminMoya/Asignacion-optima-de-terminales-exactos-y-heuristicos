"""Enumerador exhaustivo con cadena de estados, para validar CP-SAT y el DP en arboles pequenos (D = 2).

Con `scaled=True` usa los mismos coeficientes enteros (x10^5) que el modelo (comparacion exacta de objetivos); con
`scaled=False` usa los coeficientes en coma flotante, para verificar que la cuantizacion no cambia el optimo (Anexo B.1).
"""
from __future__ import annotations

import pandas as pd

from src.allocation.cp_model import LSCALE, ROW_COLS, SCALE, leaf_options

__all__ = ["enumerate_allocation", "float_objective"]


def enumerate_allocation(opt: pd.DataFrame, L: int, B: float, eps: float, lam: float, scaled: bool = True):
    """Minimiza sum c + lam * max(0, g_ultima - eps) con sum b <= B y la cadena de estados. Devuelve (objetivo, filas)."""
    if scaled:
        c, g = ([round(v * SCALE) for v in opt[k]] for k in ("c", "g"))
        e, lam_i, mul, den = round(eps * SCALE), round(lam * LSCALE), LSCALE, SCALE * LSCALE
    else:
        c, g = opt.c.tolist(), opt.g.tolist()
        e, lam_i, mul, den = eps, lam, 1.0, 1.0
    b = [round(v * SCALE) for v in opt.budget]
    s_in, s_out, Bi = opt.s_in.tolist(), opt.s_out.tolist(), round(B * SCALE)
    best = [None, None]

    def walk(l: int, state: int, used: int, cost, chain: list[int]) -> None:
        for i in leaf_options(opt, l):
            if s_in[i] != state or used + b[i] > Bi:
                continue
            tot = cost + mul * c[i]
            if l == L - 1:
                tot += lam_i * max(0, g[i] - e)
                if best[0] is None or tot < best[0] - 1e-15:
                    best[0], best[1] = tot, chain + [i]
            else:
                walk(l + 1, s_out[i], used + b[i], tot, chain + [i])

    walk(0, 0, 0, 0, [])
    if best[0] is None:
        return None, None
    return best[0] / den, [opt.loc[i, ROW_COLS].to_dict() for i in best[1]]


def float_objective(rows: list[dict], eps: float, lam: float) -> float:
    """Objetivo en coma flotante de una asignacion (sum c + lam * max(0, g_ultima - eps))."""
    return sum(r["c"] for r in rows) + lam * max(0.0, rows[-1]["g"] - eps)
