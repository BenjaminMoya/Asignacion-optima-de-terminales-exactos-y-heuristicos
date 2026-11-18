"""Resuelve el modelo de asignacion (CP-SAT) por dominio/clase/n. de hojas y registra la convergencia.

Para dejarlo corriendo hasta probar el optimo:
    python scripts/05_solve_allocation.py --time-limit 0 --leaves 4 8 16 32 64
(--time-limit 0 = sin limite). Requiere results/processed/terminal_benchmark.csv (script 02).
Salidas: results/processed/allocation_{solutions,convergence}.csv, data/profiling_tables/*.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import _common
from src.allocation.cp_model import default_limits, options, solve_allocation
from src.profiling.exporter import export_profile_tables

R = _common.ROOT


def _task(a):
    dom, klass, L, opt, B, eps, tl, seed = a
    return solve_allocation(opt, L, B, eps, time_limit=tl, workers=1, seed=seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leaves", type=int, nargs="+", default=[4, 16, 64, 256])
    ap.add_argument("--time-limit", type=float, default=0.0, help="segundos por modelo; 0 = hasta el optimo")
    ap.add_argument("--budget-per-leaf", type=float, default=1.0)
    ap.add_argument("--eps-slack", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=1.0, help="gap objetivo (%%) para PAR10")
    ap.add_argument("--workers", type=int, default=3, help="modelos en paralelo, 1 hilo cada uno")
    ap.add_argument("--seeds", type=int, default=3, help="semillas de CP-SAT por modelo")
    a = ap.parse_args()
    df = pd.read_csv(R / "results/processed/terminal_benchmark.csv")
    tables = export_profile_tables(df, R / "data/profiling_tables", a.tau)
    tasks = []
    for (dom, klass), t in tables.groupby(["domain", "klass"]):
        opt = options(t)
        for L in a.leaves:
            B, eps = default_limits(opt, L, a.budget_per_leaf, a.eps_slack)
            tasks += [(dom, klass, L, opt, B, eps, a.time_limit, s) for s in range(a.seeds)]
    sols, conv = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for tk, r in zip(tasks, ex.map(_task, tasks)):
            dom, klass, L, seed = tk[0], tk[1], tk[2], tk[-1]
            sols.append(dict(domain=dom, klass=klass, leaves=L, seed=seed, status=r["status"], objective=r["objective"],
                             bound=r["bound"], wall_s=r["wall_s"], B=r["B"], eps=r["eps"],
                             solution=" | ".join(f"{t}@{b:g}" for t, b in r["solution"])))
            conv += [dict(domain=dom, klass=klass, leaves=L, seed=seed, t=t, incumbent=o, bound=bd, event=e)
                     for t, o, bd, e in r["trace"]]
            print(f"{dom}/{klass} L={L} seed={seed}: {r['status']} obj={r['objective']} en {r['wall_s']:.2f}s", flush=True)
    out = R / "results/processed"
    pd.DataFrame(sols).to_csv(out / "allocation_solutions.csv", index=False)
    pd.DataFrame(conv).to_csv(out / "allocation_convergence.csv", index=False)
    print("listo ->", out / "allocation_solutions.csv")
