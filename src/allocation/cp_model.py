"""Modelo de asignacion terminal-posicion-presupuesto con estados de calidad (propuesta V8, sec. 2.3), resuelto con CP-SAT.

Un arbol de profundidad D <= 4 se ejecuta como secuencia de |L| = 2^D hojas. La variable z[l, o] vale 1 si la hoja l usa
la opcion o = (terminal k, presupuesto b, estado entrante sigma); el estado de salida de o es tau(k, b, sigma) y es el
estado entrante de la hoja siguiente:

    min  sum c_cpu(o) z[l,o] + lam * s
    s.a. (1) sum_o z[l,o] = 1                                   para toda hoja l
         (2) la hoja 0 usa constructivos (sigma0); las demas, mejoradores o el terminal vacio
         (3) estado entrante de l+1 = estado de salida de l     (cadena de estados)
         (4) sum b(o) z[l,o] <= B                               presupuesto total
         (5) sum_o g(o) z[|L|-1,o] - s <= eps                   calidad de la ultima hoja con holgura s >= 0
Los coeficientes se escalan x10^5 a enteros (error maximo de cuantizacion 0,5e-5 por coeficiente). La trayectoria del
solver (incumbente y cota) se registra por ITERACION (ramificaciones de CP-SAT), no por tiempo.
"""
from __future__ import annotations

import time

import pandas as pd
from ortools.sat.python import cp_model

__all__ = ["SCALE", "LSCALE", "NULL", "options", "default_limits", "leaf_options", "solve_allocation"]

# --- Constantes --------------------------------------------------------------
SCALE = 10**5   # escala de c, g y b (aritmetica entera)
LSCALE = 100    # resolucion de lambda (lam se redondea a 1/100)
NULL = "VACIO"  # terminal vacio: no consume tiempo y conserva el estado


# --- API publica -------------------------------------------------------------
def options(cells: pd.DataFrame, state_gap: pd.DataFrame) -> pd.DataFrame:
    """Opciones (terminal, presupuesto, estado entrante -> saliente) de UNA (dominio, clase) de entrenamiento.

    Args:
        cells: celdas de `build_cells` de una clase. Anti-fuga: todas deben ser de la particion `train`.
        state_gap: `<dom>_state_gap` de esa clase; su gap por estado es el gap del terminal vacio.

    Raises:
        ValueError: si alguna celda no es de entrenamiento.
    """
    if "partition" in cells and not (cells["partition"] == "train").all():
        raise ValueError("el modelo de asignacion solo puede leer tablas de la particion 'train' "
                         f"(recibio {sorted(cells['partition'].unique())})")
    o = cells.rename(columns={"state_in": "s_in", "tau": "s_out", "c_cpu": "c", "g_bar": "g"})
    o = o[["terminal", "kind", "role", "budget", "s_in", "s_out", "c", "g"]]
    gs = dict(zip(state_gap.state, state_gap.g_state))
    null = pd.DataFrame([dict(terminal=NULL, kind="-", role="null", budget=0.0, s_in=s, s_out=s, c=0.0, g=gs[s])
                         for s in sorted(set(o[o.role == "improver"].s_in)) if s in gs])
    return pd.concat([o, null], ignore_index=True).astype({"s_in": int, "s_out": int})


def leaf_options(opt: pd.DataFrame, l: int) -> pd.Index:
    """Indices de las opciones admitidas en la hoja `l`: constructivos en la primera, el resto en las demas."""
    return opt.index[opt.role == "builder"] if l == 0 else opt.index[opt.role != "builder"]


def default_limits(opt: pd.DataFrame, L: int, budget_per_leaf: float = 0.25, eps_slack: float = 1.2) -> tuple[float, float]:
    """B = L * presupuesto por hoja (multiplo de 1 ms); eps = eps_slack * menor gap de un mejorador."""
    return round(L * budget_per_leaf, 3), eps_slack * float(opt[opt.role == "improver"].g.min())


def solve_allocation(opt: pd.DataFrame, L: int, B: float, eps: float, lam: float = 10.0, time_limit: float = 0.0,
                     workers: int = 1, seed: int = 0, log: bool = False, rel_gap: float = 0.0,
                     randomize: bool = False) -> dict:
    """Resuelve el modelo con CP-SAT. `time_limit` = 0 -> sin limite; `randomize` perturba la busqueda (1 hilo).

    Returns:
        dict con status, objective (en unidades originales), cost (CPU predicha), gap_final, slack, bound, cpu_s,
        first_solution_s, iterations, rows (una fila por hoja) y trace [(iteracion, incumbente, cota, evento)].
    """
    c, g, b = ((opt[k] * SCALE).round().astype(int).tolist() for k in ("c", "g", "budget"))
    s_in, s_out = opt.s_in.tolist(), opt.s_out.tolist()
    lam_i, den = round(lam * LSCALE), SCALE * LSCALE
    m = cp_model.CpModel()
    z = [{i: m.NewBoolVar(f"z_{l}_{i}") for i in leaf_options(opt, l)} for l in range(L)]
    s = m.NewIntVar(0, max(g) + 1, "slack")
    for l in range(L):
        m.AddExactlyOne(z[l].values())                                                           # (1)
        if l:
            for st in (1, 2, 3):                                                                 # (3)
                m.Add(sum(v for i, v in z[l].items() if s_in[i] == st) == sum(v for i, v in z[l - 1].items() if s_out[i] == st))
    m.Add(sum(b[i] * v for zl in z for i, v in zl.items()) <= round(B * SCALE))                  # (4)
    m.Add(sum(g[i] * v for i, v in z[-1].items()) - s <= round(eps * SCALE))                     # (5)
    m.Minimize(LSCALE * sum(c[i] * v for zl in z for i, v in zl.items()) + lam_i * s)
    sv = cp_model.CpSolver()
    sv.parameters.num_workers, sv.parameters.random_seed = workers, seed
    sv.parameters.log_search_progress = log
    if rel_gap > 0:
        sv.parameters.relative_gap_limit = rel_gap
    if randomize:
        sv.parameters.randomize_search = True
        sv.parameters.search_random_variable_pool_size = 5
    if time_limit > 0:
        sv.parameters.max_time_in_seconds = time_limit
    trace, t0, first = [], time.process_time(), []

    class _CB(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self):
            first.append(time.process_time() - t0)
            trace.append((self.NumBranches(), self.ObjectiveValue() / den, self.BestObjectiveBound() / den, "incumbent"))

    st = sv.Solve(m, _CB())
    cpu, status = time.process_time() - t0, sv.StatusName(st)
    rows, obj, slack = [], None, None
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        obj, slack = sv.ObjectiveValue() / den, sv.Value(s) / SCALE
        rows = [opt.loc[next(i for i, v in zl.items() if sv.Value(v)), ["terminal", "budget", "s_in", "s_out", "c", "g"]].to_dict()
                for zl in z]
    bound = sv.BestObjectiveBound() / den if st != cp_model.INFEASIBLE else None
    trace.append((sv.NumBranches(), obj, bound, "final"))
    return dict(status=status, objective=obj, cost=sum(r["c"] for r in rows) if rows else None,
                gap_final=rows[-1]["g"] if rows else None, slack=slack, bound=bound, cpu_s=cpu,
                first_solution_s=first[0] if first else None, iterations=sv.NumBranches(), rows=rows, trace=trace,
                B=B, eps=eps, lam=lam, L=L)
