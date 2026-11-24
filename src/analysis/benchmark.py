"""Perfilado por estado de los terminales (V8, sec. 2.3 y 5.2) y estudio de validez de arboles.

El perfilado mide cada terminal sobre las instancias de ENTRENAMIENTO desde cada estado entrante: para cada instancia se
arma un pool de soluciones (una por estado sigma1..sigma3) y cada mejorador parte de ellas. Los constructivos se miden
una vez, desde sigma0 (solo pueden ocupar la primera hoja).
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.official import bks_overrides, load_official, partition_of
from src.generator.tree import gen_tree, is_valid, meta
from src.profiling.exporter import THETA, state_of_gap
from src.terminals import make_terminal, terminal_names

__all__ = ["BASE", "BUDGET_SETS", "train_instances", "build_pools", "run_terminal_benchmark", "validity_study"]

# --- Constantes --------------------------------------------------------------
BASE = {"bpp": "FFD", "pfsp": "NEH"}                    # constructivo que arma el pool de soluciones entrantes
REF_TERMINAL = {"bpp": None, "pfsp": "IG"}              # corrida larga que fija la referencia de PFSP (sin BKS oficial)
POOL_BUDGETS = (0.01, 0.03, 0.1, 0.3)                   # presupuestos de los heuristicos que degradan/mejoran el pool
STATE_TARGET = {1: 10.0, 2: 2.5, 3: 0.5}                # gap (%) deseado de la solucion representante de cada estado
BUDGET_SETS = {"quick": (THETA[0], THETA[7], THETA[14]), "std": tuple(THETA[i] for i in (0, 3, 7, 10, 14)), "full": THETA}


# --- Instancias y pool de soluciones entrantes --------------------------------
def train_instances(per_class: int | None = None) -> list:
    """Instancias oficiales de la particion de entrenamiento (las `per_class` primeras de cada clase)."""
    return [i for i in load_official(per_class) if partition_of(i) == "train"]


def _pool(inst, ref_budget: float) -> dict:
    """Pool de `inst`: referencia de costo y una solucion representante por estado (si existe) con su gap."""
    dom = inst.domain
    base = make_terminal(dom, BASE[dom]).execute(inst, None, 1.0, 0)
    ref = bks_overrides().get(inst.name, inst.lower_bound if dom == "bpp" else base.cost)
    if REF_TERMINAL[dom] and inst.name not in bks_overrides():
        ref = min(ref, make_terminal(dom, REF_TERMINAL[dom]).execute(inst, base.solution, ref_budget, 99).cost)
    cands = [(inst.trivial_solution(), inst.cost(inst.trivial_solution())), (base.solution, base.cost)]
    for name in terminal_names(dom):
        if meta(dom, name) == ("H", "improver"):
            for start, _ in list(cands[:2]):
                for b in POOL_BUDGETS:
                    r = make_terminal(dom, name).execute(inst, start, b, 1000)
                    cands.append((r.solution, r.cost))
    ref = min(ref, min(c for _, c in cands)) if dom == "pfsp" else ref
    out = {}
    for s, target in STATE_TARGET.items():
        ok = [(sol, (c - ref) / ref * 100) for sol, c in cands if state_of_gap((c - ref) / ref * 100) == s]
        if ok:
            sol, g = min(ok, key=lambda t: abs(np.log(t[1] + 1e-3) - np.log(target)))
            out[s] = {"sol": sol, "gap": g}
    return {"ref": ref, "states": out}


def build_pools(insts: list, path: Path, ref_budget: float) -> dict:
    """Pools por instancia, persistidos en `path` para que una corrida reanudada use las mismas soluciones entrantes."""
    pools = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    for inst in insts:
        if inst.name not in pools:
            pools[inst.name] = _pool(inst, ref_budget)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(pools))
    return {k: {"ref": v["ref"], "states": {int(s): x for s, x in v["states"].items()}} for k, v in pools.items()}


# --- Perfilado ----------------------------------------------------------------
def _job(args):
    inst, name, budget, state, seed, start = args
    t = make_terminal(inst.domain, name)
    r = t.execute(inst, None if t.role == "builder" else start, 1.0 if t.role == "builder" else budget, seed)
    assert inst.is_feasible(r.solution)
    return dict(domain=inst.domain, klass=inst.klass, partition=partition_of(inst), instance=inst.name, terminal=name,
                kind=t.kind, role=t.role, budget=budget if t.role == "improver" else 0.0, state_in=state, seed=seed,
                cost=r.cost, cpu_time=r.cpu_time, censored=r.is_censored)


def _key(j) -> str:
    inst, name, budget, state, seed, _ = j
    return f"{inst.name}|{name}|{budget}|{state}|{seed}"


def run_terminal_benchmark(insts: list, budgets, seeds, pools: dict, workers: int = 3, ckpt: Path | None = None):
    """Perfilado por lotes, reanudable con `ckpt` (jsonl, una linea por corrida).

    Returns:
        (corridas, pool_df, bks): corridas crudas, estados entrantes por instancia y referencia final del gap por instancia.
    """
    jobs = []
    for inst in insts:
        for name in terminal_names(inst.domain):
            if meta(inst.domain, name)[1] == "builder":
                jobs.append((inst, name, 0.0, 0, 0, None))
            else:
                jobs += [(inst, name, b, s, sd, pools[inst.name]["states"][s]["sol"])
                         for s in pools[inst.name]["states"] for b in budgets for sd in seeds]
    done = {}
    if ckpt and Path(ckpt).exists():
        done = {r["key"]: r for r in map(json.loads, Path(ckpt).read_text().splitlines())}
    todo = [j for j in jobs if _key(j) not in done]
    print(f"{len(jobs)} corridas, {len(done)} ya consolidadas, {len(todo)} por ejecutar", flush=True)
    f = open(ckpt, "a") if ckpt else None
    with ProcessPoolExecutor(workers) as ex:
        for j, r in zip(todo, ex.map(_job, todo, chunksize=2)):
            done[_key(j)] = r
            if f:
                f.write(json.dumps({"key": _key(j), **r}) + "\n")
                f.flush()
    if f:
        f.close()
    runs = pd.DataFrame([{k: v for k, v in done[_key(j)].items() if k != "key"} for j in jobs])
    ov, obs = bks_overrides(), runs.groupby("instance").cost.min()
    bks = {i.name: ov.get(i.name, float(i.lower_bound) if i.domain == "bpp" else min(pools[i.name]["ref"], obs[i.name]))
           for i in insts}
    pool_df = pd.DataFrame([dict(domain=i.domain, klass=i.klass, partition=partition_of(i), instance=i.name, state=s,
                                 gap_in=x["gap"]) for i in insts for s, x in pools[i.name]["states"].items()])
    return runs, pool_df, bks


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
