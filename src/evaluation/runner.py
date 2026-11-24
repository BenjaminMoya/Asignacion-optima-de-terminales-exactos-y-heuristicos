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
    out = run_jobs(tree_job, jobs, lambda j: f"{j[0]}|{j[2].name}|{j[3]}", ctx.cfg["run"]["workers"], ctx.clock_cfg(),
                   ctx.cfg.path(tag + ".jsonl"), ctx.cfg["clock"]["canary_tol"], ctx.log)
    return pd.DataFrame(out)


def par_cost(cpu, gap, penalty_budget, tau: float, factor: float):
    """Costo penalizado de una corrida de arbol (V9c 3.3): su CPU si alcanza el gap objetivo tau; si no, factor x B."""
    return cpu if gap <= tau else factor * penalty_budget
