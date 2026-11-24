"""Programacion dinamica exacta del modelo de asignacion (V9c, sec. 2.3): oraculo de verificacion de CP-SAT.

Estado del DP: (estado de calidad, presupuesto usado en unidades de 1 ms) tras cada hoja. Usa los mismos coeficientes
enteros que CP-SAT (x10^5), asi que ambos objetivos se comparan de forma exacta. No impone la forma canonica (vacios al
final) porque no cambia el optimo: solo elige una de las representaciones equivalentes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.allocation.cp_model import LSCALE, ROW_COLS, SCALE, leaf_options

__all__ = ["UNIT", "solve_dp"]

UNIT = 1e-3                                    # resolucion de presupuesto (s): los niveles de Theta son multiplos de 1 ms
_INF = np.iinfo(np.int64).max // 4


def solve_dp(opt: pd.DataFrame, L: int, B: float, eps: float, lam: float) -> dict:
    """Optimo exacto del modelo. Devuelve status, objective, cost, cpu_pred, gap_final, slack y rows."""
    c, g = ((opt[k] * SCALE).round().astype(int).tolist() for k in ("c", "g"))
    bu = (opt.budget / UNIT).round().astype(int).tolist()
    s_in, s_out = opt.s_in.tolist(), opt.s_out.tolist()
    lam_i, e_i, n = round(lam * LSCALE), round(eps * SCALE), int(round(B / UNIT)) + 1
    f = {0: np.full(n, _INF, np.int64)}
    f[0][0] = 0
    back, best = [], (_INF, None)
    for l in range(L):
        last, new, bk = l == L - 1, {}, {}
        for i in leaf_options(opt, l):
            if s_in[i] not in f or bu[i] >= n:
                continue
            src = f[s_in[i]][:n - bu[i]]
            if last:
                tot = src + LSCALE * c[i] + lam_i * max(0, g[i] - e_i)
                u = int(np.argmin(tot))
                if tot[u] < best[0]:
                    best = (int(tot[u]), (i, s_in[i], u))
                continue
            cur = new.setdefault(s_out[i], np.full(n, _INF, np.int64))
            ob, ps = bk.setdefault(s_out[i], (np.full(n, -1), np.full(n, -1)))
            cand = src + LSCALE * c[i]
            hit = cand < cur[bu[i]:]
            cur[bu[i]:][hit], ob[bu[i]:][hit], ps[bu[i]:][hit] = cand[hit], i, s_in[i]
        if not last:
            f = new
            back.append(bk)
    if best[1] is None or best[0] >= _INF // 2:
        return dict(status="INFEASIBLE", objective=None, cost=None, cpu_pred=None, gap_final=None, slack=None, rows=[])
    i, st, u = best[1]
    chain = [i]
    for bk in reversed(back):                           # reconstruccion hacia atras; u = presupuesto usado antes de la hoja
        ob, ps = bk[st]
        o = int(ob[u])
        chain.append(o)
        st, u = int(ps[u]), u - bu[o]
    rows = [opt.loc[i, ROW_COLS].to_dict() for i in chain[::-1]]
    return dict(status="OPTIMAL", objective=best[0] / (SCALE * LSCALE), cost=sum(r["c"] for r in rows),
                cpu_pred=sum(r["cpu_s"] for r in rows), gap_final=rows[-1]["g"], slack=max(0.0, rows[-1]["g"] - eps), rows=rows)
