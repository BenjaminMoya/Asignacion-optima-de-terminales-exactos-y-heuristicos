"""Programacion dinamica exacta del modelo de asignacion (V8, sec. 2.3): oraculo de verificacion de CP-SAT.

Estado del DP: (estado de calidad, presupuesto usado en unidades de 1 ms) tras cada hoja. Usa los mismos coeficientes
enteros que CP-SAT (x10^5), asi que ambos objetivos son comparables exactamente. Tambien genera las N asignaciones
candidatas a lo largo de la frontera costo-calidad (barrido de B, eps y lambda) para el protocolo de racing.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src.allocation.cp_model import LSCALE, SCALE, default_limits, leaf_options
from src.profiling.exporter import UNIT

__all__ = ["solve_dp", "candidates"]

_INF = np.iinfo(np.int64).max // 4


def solve_dp(opt: pd.DataFrame, L: int, B: float, eps: float, lam: float = 10.0) -> dict:
    """Optimo exacto del modelo. Devuelve las mismas claves que `solve_allocation` (sin trazas ni iteraciones)."""
    c, g = ((opt[k] * SCALE).round().astype(int).tolist() for k in ("c", "g"))
    bu = (opt.budget / UNIT).round().astype(int).tolist()
    s_in, s_out = opt.s_in.tolist(), opt.s_out.tolist()
    lam_i, e_i, n = round(lam * LSCALE), round(eps * SCALE), int(round(B / UNIT)) + 1
    f = {0: np.full(n, _INF, np.int64)}
    f[0][0] = 0
    back = []                                           # por hoja intermedia: {estado: (opcion, estado previo)}
    best = (_INF, None)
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
        return dict(status="INFEASIBLE", objective=None, cost=None, gap_final=None, slack=None, rows=[], B=B, eps=eps, lam=lam, L=L)
    i, st, u = best[1]
    chain = [i]
    for bk in reversed(back):                           # reconstruccion hacia atras; u = presupuesto usado antes de la hoja
        ob, ps = bk[st]
        o = int(ob[u])
        chain.append(o)
        st, u = int(ps[u]), u - bu[o]
    chain = chain[::-1]
    rows = [opt.loc[i, ["terminal", "budget", "s_in", "s_out", "c", "g"]].to_dict() for i in chain]
    return dict(status="OPTIMAL", objective=best[0] / (SCALE * LSCALE), cost=sum(r["c"] for r in rows),
                gap_final=rows[-1]["g"], slack=max(0.0, rows[-1]["g"] - eps), rows=rows, B=B, eps=eps, lam=lam, L=L)


def candidates(opt: pd.DataFrame, L: int, n: int, per_leaf=(0.05, 0.1, 0.25), slacks=(1.0, 1.2, 1.5, 2.0),
               lams=(1.0, 10.0, 100.0)) -> list[dict]:
    """Hasta `n` asignaciones distintas, espaciadas a lo largo de la frontera costo-calidad (por gap final predicho).

    Cada una es el optimo del DP para una combinacion (presupuesto por hoja, holgura de eps, lambda).
    """
    seen = {}
    for bpl, sl, lam in itertools.product(per_leaf, slacks, lams):
        B, eps = default_limits(opt, L, bpl, sl)
        r = solve_dp(opt, L, B, eps, lam)
        if r["rows"]:
            seen.setdefault(tuple((x["terminal"], x["budget"]) for x in r["rows"]), dict(r, bpl=bpl, slack_eps=sl))
    ordered = sorted(seen.values(), key=lambda r: (r["gap_final"], r["cost"]))
    idx = sorted({round(i * (len(ordered) - 1) / max(n - 1, 1)) for i in range(min(n, len(ordered)))})
    return [ordered[i] for i in idx]
