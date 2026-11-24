"""Enumerador exhaustivo con cadena de estados, para validar CP-SAT y el DP en arboles pequenos (L <= 3)."""
from __future__ import annotations

import pandas as pd

from src.allocation.cp_model import LSCALE, SCALE, leaf_options

__all__ = ["enumerate_allocation"]


def enumerate_allocation(opt: pd.DataFrame, L: int, B: float, eps: float, lam: float = 10.0):
    """Minimiza sum c + lam * max(0, g_ultima - eps) con sum b <= B y la cadena de estados. Devuelve (objetivo, filas).

    Usa los mismos coeficientes enteros (x10^5) del modelo, de modo que la comparacion es exacta; (None, None) si es infactible.
    """
    c, g, b = ([round(v * SCALE) for v in opt[k]] for k in ("c", "g", "budget"))
    s_in, s_out, Bi, e, lam_i = opt.s_in.tolist(), opt.s_out.tolist(), round(B * SCALE), round(eps * SCALE), round(lam * LSCALE)
    best = [None, None]

    def walk(l: int, state: int, used: int, cost: int, chain: list[int]) -> None:
        for i in leaf_options(opt, l):
            if s_in[i] != state or used + b[i] > Bi:
                continue
            tot = cost + LSCALE * c[i]
            if l == L - 1:
                tot += lam_i * max(0, g[i] - e)
                if best[0] is None or tot < best[0]:
                    best[0], best[1] = tot, chain + [i]
            else:
                walk(l + 1, s_out[i], used + b[i], tot, chain + [i])

    walk(0, 0, 0, 0, [])
    if best[0] is None:
        return None, None
    return best[0] / (SCALE * LSCALE), [opt.loc[i, ["terminal", "budget", "s_in", "s_out", "c", "g"]].to_dict() for i in best[1]]
