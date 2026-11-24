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
    null = set(opt.index[opt.role == "null"])

    def close(tot, last_g, chain):
        tot = tot + lam_i * max(0, last_g - e)                  # calidad en la ultima hoja activa
        if best[0] is None or tot < best[0] - 1e-15:
            best[0], best[1] = tot, chain

    def walk(l: int, state: int, used: int, cost, chain: list[int], last_g) -> None:
        if l == L:
            close(cost, last_g, chain)
            return
        if l >= 1:                                              # detenerse: el resto de las hojas son vacias
            nul = [i for i in leaf_options(opt, l) if i in null and s_in[i] == state]
            if nul:
                close(cost, last_g, chain + nul[:1] * (L - l))
        for i in leaf_options(opt, l):
            if i in null or s_in[i] != state or used + b[i] > Bi:
                continue
            walk(l + 1, s_out[i], used + b[i], cost + mul * c[i], chain + [i], g[i])

    walk(0, 0, 0, 0, [], 0)
    if best[0] is None:
        return None, None
    return best[0] / den, [opt.loc[i, ROW_COLS].to_dict() for i in best[1]]


def float_objective(rows: list[dict], eps: float, lam: float) -> float:
    """Objetivo en coma flotante de una asignacion (sum c + lam * max(0, g de la ultima hoja activa - eps))."""
    from src.allocation.cp_model import NULL
    act = [r for r in rows if r["terminal"] != NULL]
    return sum(r["c"] for r in rows) + lam * max(0.0, act[-1]["g"] - eps)
