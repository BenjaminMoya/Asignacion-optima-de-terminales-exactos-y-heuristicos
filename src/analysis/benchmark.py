"""Perfilado por estado de los terminales (V9c, sec. 2.3 y 5.2, paso 3) y estudio de validez de arboles (OE2).

Para cada instancia se arma DESDE CERO un pool de soluciones entrantes con los constructivos y los mejoradores
heuristicos, y se elige una solucion representante por estado (s1, s2, s3) cuyo gap respecto de la referencia OFICIAL
quede mas cerca, en escala logaritmica, del objetivo del estado. Los mejoradores parten de esas soluciones; los
constructivos se miden desde s0. La referencia nunca sale de las corridas (regla "todo nuevo", plan 1.4).
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from src.generator.tree import gen_tree, is_valid, meta
from src.profiling.exporter import state_of_gap
from src.terminals import make_terminal, terminal_names

__all__ = ["build_pool", "profile_jobs", "profile_job", "job_key", "validity_study"]

POOL_SEED = 1000


def build_pool(inst, ref: float, pool_iters, targets: dict, cuts=(5.0, 1.0), zero_tol: float = 1e-9) -> dict:
    """Soluciones representantes por estado {estado: {'sol', 'gap'}} para `inst`, con gap respecto de `ref`.

    Los mejoradores del pool se detienen por numero de iteraciones (`pool_iters`) y no por tiempo, de modo que el pool es
    determinista y reproducible entre corridas y maquinas.
    """
    dom = inst.domain
    cands = [(inst.trivial_solution(), inst.cost(inst.trivial_solution()))]
    for name in terminal_names(dom):
        if meta(dom, name)[1] == "builder":
            r = make_terminal(dom, name).execute(inst, None, 1.0, 0)
            cands.append((r.solution, r.cost))
    starts = list(cands)
    for name in terminal_names(dom):
        if meta(dom, name) == ("H", "improver"):
            for sol, _ in starts:
                for k in pool_iters:
                    r = make_terminal(dom, name, max_iters=k).execute(inst, sol, 60.0, POOL_SEED)
                    cands.append((r.solution, r.cost))
    out = {}
    for s, target in targets.items():
        ok = [(sol, (c - ref) / ref * 100) for sol, c in cands if state_of_gap((c - ref) / ref * 100, cuts, zero_tol) == s]
        if ok:
            sol, g = min(ok, key=lambda t: abs(np.log(max(t[1], 1e-6)) - np.log(target)))
            out[int(s)] = {"sol": sol, "gap": float(g)}
    return out


def profile_jobs(insts: list, refs: dict, pools: dict, budgets, seeds, terminals: list[str] | None = None) -> list[tuple]:
    """Trabajos (instancia, terminal, presupuesto, estado, semilla, solucion entrante, ref, gap entrante)."""
    jobs = []
    for inst in insts:
        for name in terminals or terminal_names(inst.domain):
            if meta(inst.domain, name)[1] == "builder":
                jobs += [(inst, name, 0.0, 0, sd, None, refs[inst.name], float("nan")) for sd in seeds]
            else:
                for s, x in pools[inst.name].items():
                    jobs += [(inst, name, b, s, sd, x["sol"], refs[inst.name], x["gap"]) for b in budgets for sd in seeds]
    return jobs


def job_key(j) -> str:
    inst, name, budget, state, seed = j[:5]
    return f"{inst.name}|{name}|{budget}|{state}|{seed}"


def profile_job(j) -> dict:
    """Una corrida de perfilado (se ejecuta en un proceso fijado a un nucleo)."""
    from src.core.official import partition_of
    inst, name, budget, state, seed, start, ref, gap_in = j
    t = make_terminal(inst.domain, name)
    builder = t.role == "builder"
    r = t.execute(inst, None if builder else start, 1.0 if builder else budget, seed)
    assert inst.is_feasible(r.solution), f"{name} devolvio una solucion infactible en {inst.name}"
    return dict(domain=inst.domain, klass=inst.klass, partition=partition_of(inst), instance=inst.name, terminal=name,
                kind=t.kind, role=t.role, budget=budget, state_in=state, seed=seed, cost=r.cost, cpu_time=r.cpu_time,
                timeout=bool(r.is_censored), overrun=bool(not builder and r.cpu_time > 1.05 * budget), ref=ref, gap_in=gap_in)


# --- Validez de arboles (OE2) ---------------------------------------------------
def validity_study(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Genera `n` arboles tipados por dominio y verifica que todos sean validos."""
    rng = random.Random(seed)
    rows = []
    for dom in ("bpp", "pfsp"):
        for _ in range(n):
            t = gen_tree(dom, rng, rng.randint(2, 5))
            lv = t.leaves()
            rows.append(dict(domain=dom, valid=is_valid(t, dom), depth=t.depth(), size=t.size(), n_leaves=len(lv),
                             n_exact=sum(meta(dom, l.terminal)[0] == "E" for l in lv)))
    return pd.DataFrame(rows)
