"""Frontera de Pareto costo-calidad y N asignaciones candidatas (V9c, sec. 2.3 y 5.2, paso 4; plan 1.2 y F4).

Frontera: lambda fijo y alto (penalizacion exacta: `lambda_factor` x el mayor multiplicador dual de la restriccion de
calidad en la grilla) y epsilon en `n_eps` valores equiespaciados entre el gap minimo alcanzable con B y el gap de la
asignacion heuristica mas barata.
Candidatas: conjunto de partida = k mejores asignaciones distintas (exactas, por cortes de exclusion) en el punto
principal mas k' mejores en cada epsilon de la frontera; seleccion de N por distancia maxima-minima (farthest-point)
sobre (CPU predicha, gap predicho, presupuesto total, hojas exactas) estandarizados, partiendo de la optima.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.allocation.cp_model import NULL, kbest, lambda_exact, signature, solve_allocation

__all__ = ["gap_range", "frontier", "candidates", "describe"]

LAM_BIG = 1e4      # solo para hallar el gap minimo alcanzable (la holgura domina el objetivo)


def _restrict(opt: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Catalogo con mejoradores de un solo tipo (constructivos y terminal vacio se conservan)."""
    return opt[(opt.role != "improver") | (opt.kind == kind)].reset_index(drop=True)


def gap_range(opt: pd.DataFrame, L: int, B: float) -> tuple[float, float]:
    """(gap minimo alcanzable con B, gap de la asignacion heuristica mas barata), como fracciones."""
    g_min = solve_allocation(opt, L, B, 0.0, LAM_BIG)["gap_final"]
    g_max = solve_allocation(_restrict(opt, "H"), L, B, 1.0, 0.0)["gap_final"]
    return float(g_min), float(max(g_max, g_min))


def frontier(opt: pd.DataFrame, L: int, B: float, n_eps: int, factor: float, max_raise: int = 8) -> tuple[pd.DataFrame, float]:
    """Frontera con lambda fijo. Devuelve (tabla por epsilon con costo, gap, holgura y si eps es alcanzable, lambda).

    lambda parte de `factor` x el mayor multiplicador dual de la relajacion lineal y se multiplica por 10 mientras alguna
    epsilon alcanzable deje holgura en el modelo ENTERO (el dual de la relajacion no garantiza penalizacion exacta en un
    problema entero); asi la exactitud queda verificada, no supuesta.
    """
    g_min, g_max = gap_range(opt, L, B)
    grid = np.linspace(g_min, g_max, n_eps) if g_max > g_min else np.full(n_eps, g_min)
    mult = [lambda_exact(opt, L, B, e) for e in grid]
    lam = factor * max([m for m in mult if m is not None] + [1.0])
    for _ in range(max_raise):
        rows = []
        for e, mu in zip(grid, mult):
            r = solve_allocation(opt, L, B, float(e), lam)
            rows.append(dict(eps=float(e), multiplier=mu, attainable=bool(e >= g_min - 1e-12), objective=r["objective"],
                             cost=r["cost"], cpu_pred=r["cpu_pred"], gap_final=r["gap_final"], slack=r["slack"], lam=lam,
                             signature=" | ".join(f"{t}@{b:g}" for t, b in signature(r["rows"]))))
        fr = pd.DataFrame(rows)
        if (fr[fr.attainable].slack.abs() < 1e-9).all():
            break
        lam *= 10
    return fr, lam


def describe(r: dict) -> dict:
    rows = [x for x in r["rows"] if x["terminal"] != NULL]
    return dict(cpu_pred=r["cpu_pred"], gap_pred=r["gap_final"], objective=r["objective"], budget=sum(x["budget"] for x in rows),
                n_exact=sum(x["kind"] == "E" for x in rows), n_active=len(rows), signature=signature(r["rows"]), rows=r["rows"])


def candidates(opt: pd.DataFrame, L: int, B: float, eps_main: float, eps_grid, lam: float, n: int, k: int,
               k_max: int) -> tuple[list[dict], int]:
    """N candidatas distintas y espaciadas. Devuelve (candidatas, tamano del conjunto de partida)."""
    while True:
        pool: dict[tuple, dict] = {}
        main = kbest(opt, L, B, eps_main, lam, k)
        for x in main:
            pool.setdefault(signature(x["rows"]), describe(x))
        per = max(2, k // max(len(eps_grid), 1))
        for e in eps_grid:
            for x in kbest(opt, L, B, float(e), lam, per):
                pool.setdefault(signature(x["rows"]), describe(x))
        if len(pool) >= 3 * n or k >= k_max:
            break
        k *= 2
    items = list(pool.values())
    first = pool[signature(main[0]["rows"])]        # la optima del punto principal (objetivos de otros eps no son comparables)
    X = np.array([[x["cpu_pred"], x["gap_pred"], x["budget"], x["n_exact"]] for x in items], float)
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)
    chosen = [items.index(first)]
    dmin = np.linalg.norm(Z - Z[chosen[0]], axis=1)
    while len(chosen) < min(n, len(items)):
        j = int(np.argmax(dmin))
        chosen.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(Z - Z[j], axis=1))
    return [items[j] for j in chosen], len(items)
