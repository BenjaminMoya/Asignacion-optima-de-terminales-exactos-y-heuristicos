"""Resuelve el modelo de asignacion V8 (CP-SAT con 30 corridas independientes, DP exacto de verificacion y, opcional, Benders).

Para dejarlo corriendo hasta probar el optimo (sin limite de tiempo):
    python scripts/05_solve_allocation.py --time-limit 0 --depths 2 3 4 --lambdas 0.1 1 10 100 1000 --seeds 30 --benders
Requiere data/profiling_tables/*_profiles.csv (script 02). Solo lee la clase de ENTRENAMIENTO (u120 / 20x10).
Salidas en results/processed/: allocation_{runs,convergence,anytime,time_to_optimum}.csv; con --benders, benders_{runs,
convergence}.csv y p4_comparison.csv (tiempo, iteraciones y brecha de la relajacion frente al DP, pregunta P4).
La convergencia se indexa por ITERACIONES (ramificaciones de CP-SAT; rondas de cortes de Benders), no por tiempo.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import _common
from src.allocation.anytime import aggregate_anytime, time_to_optimum
from src.allocation.benders import solve_benders
from src.allocation.cp_model import default_limits, solve_allocation
from src.allocation.dp import solve_dp

R = _common.ROOT


def _cpsat(a):
    opt, L, B, eps, lam, tl, seed, rg, rnd = a
    return solve_allocation(opt, L, B, eps, lam=lam, time_limit=tl, workers=1, seed=seed, rel_gap=rg, randomize=rnd)


def _benders(a):
    opt, L, B, eps, lam, it = a
    return solve_benders(opt, L, B, eps, lam, max_iter=it)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", type=int, nargs="+", default=[2, 3, 4], help="profundidad D del arbol; hojas = 2^D (D<=4)")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[10.0], help="penalizacion de la holgura; varios -> frontera")
    ap.add_argument("--time-limit", type=float, default=0.0, help="segundos por modelo; 0 = hasta el optimo")
    ap.add_argument("--rel-gap", type=float, default=0.0, help="parada por brecha relativa (p. ej. 1e-4 con --time-limit 60)")
    ap.add_argument("--no-randomize", action="store_true", help="desactiva randomize_search (por defecto activo, 1 hilo)")
    ap.add_argument("--budget-per-leaf", type=float, default=0.25, help="B = hojas x este valor (s)")
    ap.add_argument("--eps-slack", type=float, default=1.2, help="eps = factor x menor gap de un mejorador")
    ap.add_argument("--workers", type=int, default=3, help="modelos en paralelo, 1 hilo cada uno")
    ap.add_argument("--seeds", type=int, default=30, help="corridas independientes de CP-SAT por modelo")
    ap.add_argument("--benders", action="store_true", help="evalua tambien la descomposicion de Benders (P4) en D >= 3")
    ap.add_argument("--benders-iters", type=int, default=300)
    a = ap.parse_args()
    assert max(a.depths) <= 4, "la propuesta acota D <= 4 (|L| <= 16)"
    opts, tasks, dp_rows, bd_tasks = {(d, _common.TRAIN_CLASS[d]): _common.train_options(d) for d in _common.TRAIN_CLASS}, [], {}, []
    for (dom, klass), opt in opts.items():
        for D in a.depths:
            L = 2 ** D
            B, eps = default_limits(opt, L, a.budget_per_leaf, a.eps_slack)
            for lam in a.lambdas:
                dp_rows[dom, klass, L, lam] = solve_dp(opt, L, B, eps, lam)["objective"]
                tasks += [((dom, klass, L, lam, s), (opt, L, B, eps, lam, a.time_limit, s, a.rel_gap, not a.no_randomize)) for s in range(a.seeds)]
                if a.benders and D >= 3:
                    bd_tasks.append(((dom, klass, L, lam), (opt, L, B, eps, lam, a.benders_iters)))
    runs, conv = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for (dom, klass, L, lam, seed), r in zip((t[0] for t in tasks), ex.map(_cpsat, [t[1] for t in tasks])):
            dp = dp_rows[dom, klass, L, lam]
            runs.append(dict(domain=dom, klass=klass, leaves=L, depth=L.bit_length() - 1, lam=lam, seed=seed, status=r["status"],
                             objective=r["objective"], dp_objective=dp, cost=r["cost"], gap_final=r["gap_final"], slack=r["slack"],
                             bound=r["bound"], cpu_s=r["cpu_s"], first_solution_s=r["first_solution_s"], iterations=r["iterations"],
                             B=r["B"], eps=r["eps"], solution=" | ".join(f"{x['terminal']}@{x['budget']:g}" for x in r["rows"])))
            conv += [dict(domain=dom, klass=klass, leaves=L, lam=lam, seed=seed, iter=i, incumbent=o, bound=b, event=e) for i, o, b, e in r["trace"]]
            print(f"{dom}/{klass} L={L} lam={lam:g} seed={seed}: {r['status']} obj={r['objective']} (DP {dp}) en {r['iterations']} it", flush=True)
    out = R / "results/processed"
    out.mkdir(parents=True, exist_ok=True)
    rn = pd.DataFrame(runs)
    bad = rn[(rn.status == "OPTIMAL") & ((rn.objective - rn.dp_objective).abs() > 1e-6)]
    assert bad.empty, f"CP-SAT y el DP discrepan en {len(bad)} corridas (revise results/processed/allocation_runs.csv)"
    rn.to_csv(out / "allocation_runs.csv", index=False)
    cv = pd.DataFrame(conv)
    cv.to_csv(out / "allocation_convergence.csv", index=False)
    aggregate_anytime(cv).to_csv(out / "allocation_anytime.csv", index=False)
    time_to_optimum(rn).to_csv(out / "allocation_time_to_optimum.csv", index=False)
    if bd_tasks:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(_benders, [t[1] for t in bd_tasks]))
        bd = pd.DataFrame([dict(domain=k[0], klass=k[1], leaves=k[2], lam=k[3], status=r["status"], bound=r["bound"], ub=r["ub"],
                                iterations=r["iterations"], n_cuts=r["n_cuts"], cpu_s=r["cpu_s"], dual_gap_max=r["dual_gap_max"])
                           for (k, _), r in zip(bd_tasks, res)])
        bd["dp_objective"] = [dp_rows[k] for k, _ in bd_tasks]
        bd["relaxation_gap_pct"] = (bd.dp_objective - bd.bound) / bd.dp_objective.abs().clip(lower=1e-12) * 100
        bd["cpsat_cpu_median"] = [rn[(rn.domain == k[0]) & (rn.leaves == k[2]) & (rn.lam == k[3])].cpu_s.median() for k, _ in bd_tasks]
        bd.to_csv(out / "p4_comparison.csv", index=False)
        pd.DataFrame([dict(domain=k[0], klass=k[1], leaves=k[2], lam=k[3], **h) for (k, _), r in zip(bd_tasks, res) for h in r["history"]]
                     ).to_csv(out / "benders_convergence.csv", index=False)
        print(bd.round(4).to_string(index=False))
    print("listo ->", out / "allocation_runs.csv")
