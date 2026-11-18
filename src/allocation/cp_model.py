"""Modelo de asignacion terminal-presupuesto (propuesta V2, sec. 2.3) resuelto con CP-SAT.

    min  sum_{l,k,b} c(k,b) x[l,k,b]
    s.a. (1) sum_{k,b} x[l,k,b] = 1                 para toda hoja l
         (2) sum b * x[l,k,b] <= B
         (3) sum g(k,b) * x[l,k,b] <= eps
         (4) x binaria
Tipado: la hoja 0 (primera en ejecutarse) debe ser un constructivo y el resto mejoradores (gramatica ALG/STEP).
Los coeficientes se escalan a enteros (x1000). Registra la convergencia (incumbente y cota) con el tiempo.
"""
from __future__ import annotations

import time

import pandas as pd
from ortools.sat.python import cp_model

SCALE = 1000


def options(table: pd.DataFrame) -> pd.DataFrame:
    """Opciones (terminal, presupuesto) de una tabla de perfilado de una sola (dominio, clase)."""
    t = table[["terminal", "role", "budget", "c_bar", "g_bar"]].reset_index(drop=True)
    return t


def default_limits(opt: pd.DataFrame, L: int, budget_per_leaf: float = 1.0, eps_slack: float = 1.5):
    """B = L * presupuesto por hoja; eps = eps_slack * minima suma de gaps alcanzable (holgura sobre el optimo de calidad)."""
    gb = opt[opt.role == "builder"].g_bar.min()
    gi = opt[opt.role == "improver"].g_bar.min()
    return L * budget_per_leaf, eps_slack * (gb + (L - 1) * min(gi, gb))


def solve_allocation(opt: pd.DataFrame, L: int, B: float, eps: float, time_limit: float = 0.0,
                     workers: int = 1, seed: int = 0, log: bool = False) -> dict:
    """time_limit=0 -> sin limite: corre hasta probar optimalidad."""
    c = (opt.c_bar * SCALE).round().astype(int).tolist()
    g = (opt.g_bar * SCALE).round().astype(int).tolist()
    b = (opt.budget * SCALE).round().astype(int).tolist()
    build = [i for i in range(len(opt)) if opt.role[i] == "builder"]
    impr = [i for i in range(len(opt)) if opt.role[i] == "improver"]
    m = cp_model.CpModel()
    x = {(l, i): m.NewBoolVar(f"x_{l}_{i}") for l in range(L) for i in (build if l == 0 else impr)}
    for l in range(L):
        m.AddExactlyOne(v for (ll, _), v in x.items() if ll == l)                        # (1)
    m.Add(sum(b[i] * v for (_, i), v in x.items()) <= round(B * SCALE))                  # (2)
    m.Add(sum(g[i] * v for (_, i), v in x.items()) <= round(eps * SCALE))                # (3)
    m.Minimize(sum(c[i] * v for (_, i), v in x.items()))
    s = cp_model.CpSolver()
    s.parameters.num_workers = workers
    s.parameters.random_seed = seed
    s.parameters.log_search_progress = log
    if time_limit > 0:
        s.parameters.max_time_in_seconds = time_limit
    trace, t0 = [], time.perf_counter()

    class CB(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self):
            trace.append((time.perf_counter() - t0, self.ObjectiveValue() / SCALE, self.BestObjectiveBound() / SCALE, "incumbent"))

    def on_bound(bound):
        trace.append((time.perf_counter() - t0, None, bound / SCALE, "bound"))

    s.best_bound_callback = on_bound
    st = s.Solve(m, CB())
    wall = time.perf_counter() - t0
    status = s.StatusName(st)
    sol, obj = [], None
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        obj = s.ObjectiveValue() / SCALE
        for l in range(L):
            i = next(i for (ll, i), v in x.items() if ll == l and s.Value(v))
            sol.append((opt.terminal[i], float(opt.budget[i])))
    bound = s.BestObjectiveBound() / SCALE if st != cp_model.INFEASIBLE else None
    trace.append((wall, obj, bound, "final"))
    return dict(status=status, objective=obj, bound=bound, wall_s=wall, solution=sol, trace=trace, B=B, eps=eps, L=L)
