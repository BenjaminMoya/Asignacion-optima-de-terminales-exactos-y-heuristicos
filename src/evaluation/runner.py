"""Ejecucion de arboles en procesos fijados a nucleos (OE4 y OE5).

Cada corrida guarda el costo final, el tiempo total, y el tiempo acumulado y el mejor costo tras cada hoja (para las
curvas anytime C3). El gap se calcula con la referencia oficial de la instancia.
"""
from __future__ import annotations

import pandas as pd

from src.core.parallel import run_jobs
from src.generator.tree import Node, run_tree_capped

__all__ = ["tree_job", "evaluate", "par_cost"]


def tree_job(j) -> dict:
    tid, tree, inst, seed, ref = j
    sol, cost, cpu, n, _, cum, costs = run_tree_capped(Node.from_dict(tree), inst, seed)
    assert inst.is_feasible(sol), f"{tid} devolvio una solucion infactible en {inst.name}"
    return dict(tree=tid, instance=inst.name, klass=inst.klass, seed=seed, cost=cost, cpu=cpu, ref=ref,
                gap=max(0.0, (cost - ref) / ref * 100), gap_signed=(cost - ref) / ref * 100, n_leaves=n, cum=cum,
                gaps=[max(0.0, (c - ref) / ref * 100) for c in costs])


def evaluate(ctx, pop: list[dict], insts: list, seeds_of, refs: dict, tag: str) -> pd.DataFrame:
    """Ejecuta cada arbol de `pop` en cada instancia con las semillas `seeds_of(entry)` (reanudable por `tag`)."""
    jobs = [(p["id"], p["tree"], i, s, refs[i.name]) for p in pop for i in insts for s in seeds_of(p)]
    # orden instancia-semilla y, dentro, todas las estrategias seguidas (orden estable): cada bloque del canario mezcla las
    # estrategias, asi un cambio de frecuencia de la CPU no recae sobre una sola de ellas (D37)
    pos = {i.name: k for k, i in enumerate(insts)}
    jobs.sort(key=lambda j: (pos[j[2].name], j[3]))
    out = run_jobs(tree_job, jobs, lambda j: f"{j[0]}|{j[2].name}|{j[3]}", ctx.cfg["run"]["workers"], ctx.clock_cfg(),
                   ctx.cfg.path(tag + ".jsonl"), ctx.cfg["clock"]["canary_tol"], ctx.log)
    return pd.DataFrame(out)


def par_cost(cpu, gap, penalty_budget, tau: float, factor: float):
    """Costo penalizado de una corrida de arbol: su CPU si alcanza el gap objetivo tau; si no, factor x B (sensibilidad)."""
    return cpu if gap <= tau else factor * penalty_budget


GAP_BEFORE_FIRST = 100.0      # convencion de la integral primal: gap de 100 % mientras no hay solucion


def primal_integral(cum, gaps, B: float, upto: float | None = None) -> float:
    """Integral primal normalizada: (1/B) * integral de 0 a B del gap (%) de la mejor solucion en el tiempo.

    Antes de la primera solucion el gap vale 100 %; despues de la ultima hoja se mantiene el gap final hasta B. Es el gap
    medio durante la ejecucion: no negativa, continua y sin saturacion (costo de la carrera, V9c 5.2 paso 7 con el cambio
    acordado). Con `upto` devuelve la integral parcial hasta ese instante (cota inferior de la total, para el capping).
    """
    end = B if upto is None else min(upto, B)
    t_prev, g_prev, acc = 0.0, GAP_BEFORE_FIRST, 0.0
    for t, g in zip(cum, gaps):
        if t >= end:
            break
        acc += g_prev * (t - t_prev)
        t_prev, g_prev = t, g
    acc += g_prev * max(0.0, end - t_prev)
    return acc / B


def integral_time_to(cum, gaps, B: float, level: float) -> float:
    """Primer instante en que la integral parcial alcanza `level` (inf si no lo alcanza antes de B)."""
    t_prev, g_prev, acc = 0.0, GAP_BEFORE_FIRST, 0.0
    target = level * B
    for t, g in list(zip(cum, gaps)) + [(B, None)]:
        t = min(t, B)
        seg = g_prev * (t - t_prev)
        if acc + seg >= target:
            return t_prev + (target - acc) / g_prev if g_prev > 0 else float("inf")
        acc += seg
        t_prev = t
        if g is None:
            break
        g_prev = g
    return float("inf")
