"""Enumerador exhaustivo para validar CP-SAT en arboles pequenos."""
from __future__ import annotations

import itertools

import pandas as pd


def enumerate_allocation(opt: pd.DataFrame, L: int, B: float, eps: float):
    """Enumeracion exhaustiva (validacion en arboles pequenos). Devuelve (objetivo, solucion) o (None, None)."""
    build = [i for i in range(len(opt)) if opt.role[i] == "builder"]
    impr = [i for i in range(len(opt)) if opt.role[i] == "improver"]
    best, arg = None, None
    for combo in itertools.product(build, *([impr] * (L - 1))):
        if sum(opt.budget[i] for i in combo) > B + 1e-9 or sum(opt.g_bar[i] for i in combo) > eps + 1e-9:
            continue
        cost = sum(opt.c_bar[i] for i in combo)
        if best is None or cost < best - 1e-12:
            best, arg = cost, combo
    return best, None if arg is None else [(opt.terminal[i], float(opt.budget[i])) for i in arg]
