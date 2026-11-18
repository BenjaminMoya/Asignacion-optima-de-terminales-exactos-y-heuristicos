"""Benchmark de terminales (perfilado preliminar) y de arboles aleatorios. Medible y reproducible."""
from __future__ import annotations

import random
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.core.instance import gen_falkenauer_t, gen_falkenauer_u, gen_taillard
from src.generator.tree import gen_tree, is_valid, meta, run_tree
from src.terminals import make_terminal, terminal_names

BASE = {"bpp": "FFD", "pfsp": "NEH"}  # constructivo que entrega la solucion inicial a los mejoradores


def build_instances(per_class: int = 3):
    """3 clases por dominio (OE3 pide >=3 clases). Semillas fijas -> instancias reproducibles."""
    out = []
    for s in range(1, per_class + 1):
        out += [gen_falkenauer_u(120, s), gen_falkenauer_u(250, s), gen_falkenauer_t(120, s)]
        out += [gen_taillard(20, 10, 873654220 + s), gen_taillard(50, 10, 173654220 + s),
                gen_taillard(50, 20, 273654220 + s)]
    return out


def _job(args):
    inst, name, budget, seed = args
    dom = inst.domain
    t = make_terminal(dom, name)
    base = make_terminal(dom, BASE[dom]).execute(inst, None, 1.0, 0)
    if t.role == "builder":
        r, start = base if name == BASE[dom] else t.execute(inst, None, 1.0, seed), base
    else:
        r, start = t.execute(inst, base.solution, budget, seed), base
    assert inst.is_feasible(r.solution)
    return dict(domain=dom, klass=inst.klass, instance=inst.name, terminal=name, kind=t.kind, role=t.role,
                budget=budget if t.role == "improver" else 0.0, seed=seed, cost=r.cost, base_cost=start.cost,
                cpu_time=r.cpu_time, censored=r.is_censored, lb=inst.lower_bound)


GRID_QUICK = (0.05, 0.25, 1.0)
GRID_FULL = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)  # grilla de presupuestos Theta del perfilado


def _key(j):
    inst, name, budget, seed = j
    return f"{inst.name}|{name}|{budget}|{seed}"


def run_terminal_benchmark(insts, budgets=GRID_QUICK, seeds=(0, 1, 2), workers=3, ref_budget=2.0, ckpt=None):
    """Perfilado por lotes. Con `ckpt` (jsonl) reanuda: salta las corridas ya consolidadas (checkpointing atomico por linea)."""
    import json
    from pathlib import Path
    jobs = []
    for inst in insts:
        for name in terminal_names(inst.domain):
            if meta(inst.domain, name)[1] == "builder":
                jobs.append((inst, name, 0.0, 0))
            else:
                jobs += [(inst, name, b, s) for b in budgets for s in seeds]
        if inst.domain == "pfsp":  # corrida larga de referencia (mejor conocido empirico)
            jobs.append((inst, "IG", ref_budget, 99))
    done = {}
    if ckpt and Path(ckpt).exists():
        for line in Path(ckpt).read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    todo = [j for j in jobs if _key(j) not in done]
    print(f"{len(jobs)} corridas, {len(done)} ya consolidadas, {len(todo)} por ejecutar", flush=True)
    f = open(ckpt, "a") if ckpt else None
    with ProcessPoolExecutor(workers) as ex:
        for j, r in zip(todo, ex.map(_job, todo, chunksize=2)):
            done[_key(j)] = r
            if f:
                f.write(json.dumps({"key": _key(j), **r}) + chr(10)); f.flush()
    if f:
        f.close()
    rows = [{k: v for k, v in done[_key(j)].items() if k != "key"} for j in jobs]
    df = pd.DataFrame(rows)
    # mejor conocido: BPP -> cota inferior (ceil de la suma / n/3 en triplets); PFSP -> mejor costo observado
    best = df.groupby("instance").cost.min()
    df["best_known"] = [r.lb if r.domain == "bpp" else min(best[r.instance], r.cost) for r in df.itertuples()]
    df["gap"] = (df.cost - df.best_known) / df.best_known * 100
    df["base_gap"] = (df.base_cost - df.best_known) / df.best_known * 100
    return df[~((df.terminal == "IG") & (df.seed == 99))].reset_index(drop=True)


def _tree_job(args):
    inst, tree, seed = args
    sol, cost, cpu, nl = run_tree(tree, inst, seed)
    assert inst.is_feasible(sol)
    leaves = tree.leaves()
    ex = sum(meta(inst.domain, l.terminal)[0] == "E" for l in leaves)
    return dict(domain=inst.domain, instance=inst.name, klass=inst.klass, cost=cost, cpu_time=cpu,
                n_leaves=len(leaves), n_exact=ex, n_heur=len(leaves) - ex, depth=tree.depth(), tree=str(tree))


def validity_study(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for dom in ("bpp", "pfsp"):
        for _ in range(n):
            t = gen_tree(dom, rng, rng.randint(2, 5))
            lv = t.leaves()
            rows.append(dict(domain=dom, valid=is_valid(t, dom), depth=t.depth(), size=t.size(), n_leaves=len(lv),
                             n_exact=sum(meta(dom, l.terminal)[0] == "E" for l in lv)))
    return pd.DataFrame(rows)


def run_tree_benchmark(insts, n_trees=30, workers=3, seed=0):
    jobs = []
    for inst in insts:
        r2 = random.Random(seed)
        jobs += [(inst, gen_tree(inst.domain, r2, 3), s) for s in range(n_trees)]
    with ProcessPoolExecutor(workers) as ex:
        df = pd.DataFrame(list(ex.map(_tree_job, jobs, chunksize=2)))
    best = df.groupby("instance").cost.min()
    df["gap"] = (df.cost - df.instance.map(best)) / df.instance.map(best) * 100
    return df
