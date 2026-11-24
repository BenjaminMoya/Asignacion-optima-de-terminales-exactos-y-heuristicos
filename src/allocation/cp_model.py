"""Modelo de asignacion terminal-posicion-presupuesto con estados de calidad (Propuesta V9c, sec. 2.3), en CP-SAT.

Un arbol de profundidad D <= 4 se ejecuta como secuencia de |L| = 2^D hojas. z[l, o] = 1 si la hoja l usa la opcion
o = (terminal k, presupuesto b, estado entrante sigma); su estado de salida es tau(k, b, sigma):

    min  sum c(o) z[l,o] + lam * s
    s.a. (1) sum_o z[l,o] = 1                                    para toda hoja l
         (2) la hoja 0 usa constructivos (sigma0); las demas, mejoradores o el terminal vacio
         (3) sum_{o: s_in(o)=st} z[l,o] = sum_{o: s_out(o)=st} z[l-1,o]   para st en sigma1..sigma4 (cadena)
         (4) sum b(o) z[l,o] <= B
         (5) gap de la ULTIMA HOJA ACTIVA - s <= eps,  s >= 0   (el terminal vacio conserva la solucion: el gap final es
             el que dejo el ultimo terminal ejecutado)
    c = CPU media / B (fraccion del presupuesto) y g = gap / 100 (fraccion): lam pondera magnitudes adimensionales.

Forma canonica: el terminal vacio conserva la solucion y no cuesta nada, asi que mover los vacios al final no cambia ni
el objetivo ni el algoritmo ejecutado. Se exige (6) "si la hoja l es vacia, la l+1 tambien": cada arbol ejecutable
corresponde a UNA solucion, y las k mejores asignaciones distintas se obtienen exactamente con cortes de exclusion. Con
vacios al final, la ultima hoja activa es la l con last_l = vacio_{l+1} - vacio_l = 1 (last_{L-1} = 1 - vacio_{L-1}), y
(5) se impone con big-M solo en ella.
Coeficientes escalados x10^5 a enteros (Anexo B.1).
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from scipy.optimize import linprog

__all__ = ["SCALE", "LSCALE", "NULL", "options", "leaf_options", "build", "solve_allocation", "kbest", "lambda_exact",
           "signature"]

SCALE = 10**5   # escala de c, g y b (aritmetica entera)
LSCALE = 100    # resolucion de lambda (1/100)
NULL = "VACIO"  # terminal vacio: no consume tiempo y conserva el estado
ROW_COLS = ["terminal", "kind", "budget", "s_in", "s_out", "c", "g", "cpu_s", "gap_pct"]


# --- Opciones ------------------------------------------------------------------------
def options(cells: pd.DataFrame, state_gap: pd.DataFrame, B: float, max_overrun: float = 0.5) -> pd.DataFrame:
    """Opciones (terminal, presupuesto, estado entrante -> saliente) de UNA clase de entrenamiento, normalizadas por B.

    Se excluyen los pares (k, b) que el terminal no puede respetar: celdas de mejoradores en las que mas de `max_overrun`
    de las corridas exceden el presupuesto en mas de 5 % (la mediana lo excede). Es la regla de V9c 2.3 ("los pares con
    b < b_min se excluyen") con un b_min efectivo por terminal: p. ej., construir el modelo de un solver ya cuesta mas
    que 0,01 s.

    Raises: ValueError si alguna celda no es de la particion de entrenamiento (anti-fuga).
    """
    if "partition" in cells and not (cells["partition"] == "train").all():
        raise ValueError("el modelo de asignacion solo puede leer tablas de la particion 'train' "
                         f"(recibio {sorted(cells['partition'].unique())})")
    if "overrun_rate" in cells:
        cells = cells[(cells.role != "improver") | (cells.overrun_rate <= max_overrun)]
    o = cells.rename(columns={"state_in": "s_in", "tau": "s_out"})
    o = o.assign(cpu_s=o.c_cpu, gap_pct=o.g_bar, c=o.c_cpu / B, g=o.g_bar / 100)
    o = o[["terminal", "kind", "role", "budget", "s_in", "s_out", "c", "g", "cpu_s", "gap_pct"]]
    gs = dict(zip(state_gap.state, state_gap.g_state))
    gs[4] = 0.0                                                   # s4: la solucion coincide con la referencia
    states = sorted((set(o.s_out) | set(o[o.role == "improver"].s_in)) - {0})
    null = pd.DataFrame([dict(terminal=NULL, kind="-", role="null", budget=0.0, s_in=s, s_out=s, c=0.0, g=gs[s] / 100,
                              cpu_s=0.0, gap_pct=gs[s]) for s in states if s in gs])
    return pd.concat([o, null], ignore_index=True).astype({"s_in": int, "s_out": int})


def leaf_options(opt: pd.DataFrame, l: int) -> pd.Index:
    """Opciones admitidas en la hoja `l`: constructivos en la primera, el resto en las demas."""
    return opt.index[opt.role == "builder"] if l == 0 else opt.index[opt.role != "builder"]


def signature(rows: list[dict]) -> tuple:
    """Arbol ejecutable de una asignacion: secuencia de (terminal, presupuesto) sin las hojas vacias."""
    return tuple((r["terminal"], round(float(r["budget"]), 3)) for r in rows if r["terminal"] != NULL)


# --- Modelo ----------------------------------------------------------------------------
class _Model:
    def __init__(self, opt: pd.DataFrame, L: int, B: float, eps: float, lam: float):
        c, g, b = ((opt[k] * SCALE).round().astype(int).tolist() for k in ("c", "g", "budget"))
        s_in, s_out = opt.s_in.tolist(), opt.s_out.tolist()
        self.opt, self.L, self.den = opt, L, SCALE * LSCALE
        m = self.m = cp_model.CpModel()
        z = self.z = [{i: m.NewBoolVar(f"z_{l}_{i}") for i in leaf_options(opt, l)} for l in range(L)]
        self.s = m.NewIntVar(0, max(g) + 1, "slack")
        null = set(opt.index[opt.role == "null"])
        states = sorted((set(s_in) | set(s_out)) - {0})
        for l in range(L):
            m.AddExactlyOne(z[l].values())                                                        # (1) y (2)
            if l:
                for st in states:                                                                 # (3)
                    m.Add(sum(v for i, v in z[l].items() if s_in[i] == st) == sum(v for i, v in z[l - 1].items() if s_out[i] == st))
            if 0 < l < L - 1:                                                                     # (6) forma canonica
                m.Add(sum(v for i, v in z[l + 1].items() if i in null) >= sum(v for i, v in z[l].items() if i in null))
        m.Add(sum(b[i] * v for zl in z for i, v in zl.items()) <= round(B * SCALE))               # (4)
        nul = [sum(v for i, v in z[l].items() if i in null) for l in range(L)] + [1]
        big = max(g) + 1
        for l in range(L):                                                                        # (5) en la ultima hoja activa
            last = nul[l + 1] - nul[l]
            m.Add(sum(g[i] * v for i, v in z[l].items()) - self.s <= round(eps * SCALE) + big * (1 - last))
        m.Minimize(LSCALE * sum(c[i] * v for zl in z for i, v in zl.items()) + round(lam * LSCALE) * self.s)

    def exclude(self, chosen: list[int]) -> None:
        """Corte de exclusion: prohibe exactamente la asignacion `chosen` (indice de opcion por hoja)."""
        self.m.Add(sum(self.z[l][i] for l, i in enumerate(chosen)) <= self.L - 1)


_LOG = re.compile(r"^#(Bound|\d+|Done)\s+([\d.]+)s\s+best:(\S+)\s+next:\[([^,\]]*),?([^\]]*)\]")


def _parse_log(line: str, den: float, tr: list) -> None:
    """Eventos del registro de CP-SAT: ('incumbent'|'bound', segundos, incumbente, cota) en unidades del objetivo."""
    m = _LOG.match(line)
    if not m or m[1] == "Done":
        return
    best = float(m[3]) / den if m[3] not in ("inf", "-inf") else None
    lb = float(m[4]) / den if m[4] else best
    tr.append(("bound" if m[1] == "Bound" else "incumbent", float(m[2]), best, lb))


def _solve(md: _Model, time_limit: float, seed: int, workers: int, presolve: bool, trace: bool) -> dict:
    sv = cp_model.CpSolver()
    sv.parameters.num_workers, sv.parameters.random_seed = workers, seed
    sv.parameters.cp_model_presolve = presolve
    if time_limit > 0:
        sv.parameters.max_time_in_seconds = time_limit
    tr, t0 = [], time.perf_counter()
    if trace:     # el registro de CP-SAT trae cada mejora de la cota (#Bound) y del incumbente (#n) con su tiempo
        sv.parameters.log_search_progress = True
        sv.parameters.log_to_stdout = False
        sv.log_callback = lambda line: _parse_log(line, md.den, tr)
    st = sv.Solve(md.m)
    sec, status = time.perf_counter() - t0, sv.StatusName(st)
    rows, chosen, obj, slack = [], [], None, None
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        obj, slack = sv.ObjectiveValue() / md.den, sv.Value(md.s) / SCALE
        chosen = [next(i for i, v in zl.items() if sv.Value(v)) for zl in md.z]
        rows = [md.opt.loc[i, ROW_COLS].to_dict() for i in chosen]
    act = [r for r in rows if r["terminal"] != NULL]
    bound = sv.BestObjectiveBound() / md.den if st != cp_model.INFEASIBLE else None
    tr.append(("final", sec, obj, bound))
    first = next((t[1] for t in tr if t[0] == "incumbent"), None)
    return dict(status=status, objective=obj, cost=sum(r["c"] for r in rows) if rows else None,
                cpu_pred=sum(r["cpu_s"] for r in rows) if rows else None, gap_final=act[-1]["g"] if rows else None,
                slack=slack, bound=bound, seconds=sec, first_solution_s=first, branches=sv.NumBranches(),
                conflicts=sv.NumConflicts(), rows=rows, chosen=chosen, trace=tr)


def solve_allocation(opt: pd.DataFrame, L: int, B: float, eps: float, lam: float, time_limit: float = 0.0, seed: int = 0,
                     workers: int = 1, presolve: bool = True, trace: bool = False) -> dict:
    """Asignacion optima con CP-SAT. Devuelve status, objective, cost (fraccion de B), cpu_pred (s), gap_final (fraccion),
    slack, bound, seconds, branches, conflicts, rows (una por hoja), chosen y trace."""
    r = _solve(_Model(opt, L, B, eps, lam), time_limit, seed, workers, presolve, trace)
    return dict(r, B=B, eps=eps, lam=lam, L=L)


def kbest(opt: pd.DataFrame, L: int, B: float, eps: float, lam: float, k: int, seed: int = 0) -> list[dict]:
    """Las `k` mejores asignaciones distintas (por objetivo), exactas: se resuelve, se excluye la solucion y se repite."""
    md, out = _Model(opt, L, B, eps, lam), []
    for _ in range(k):
        r = _solve(md, 0.0, seed, 1, True, False)
        if not r["rows"]:
            break
        out.append(dict(r, B=B, eps=eps, lam=lam, L=L))
        md.exclude(r["chosen"])
    return out


# --- lambda por penalizacion exacta ----------------------------------------------------
def lambda_exact(opt: pd.DataFrame, L: int, B: float, eps: float) -> float | None:
    """Mayor multiplicador dual de las restricciones de calidad (5) en la relajacion lineal con (5) dura (sin holgura).

    Por el principio de penalizacion exacta, una penalizacion lam mayor que ese multiplicador hace que la holgura solo se
    use cuando eps es inalcanzable (se verifica despues con el modelo entero). None si la relajacion es infactible.
    """
    idx = [(l, i) for l in range(L) for i in leaf_options(opt, l)]
    col = {v: j for j, v in enumerate(idx)}
    n, null = len(idx), set(opt.index[opt.role == "null"])
    cvec = np.array([opt.c[i] for _, i in idx])
    states = sorted((set(opt.s_in) | set(opt.s_out)) - {0})
    A_eq, b_eq, A_ub, b_ub = [], [], [], []

    def nullrow(l):
        r = np.zeros(n)
        if l < L:
            for i in leaf_options(opt, l):
                if i in null:
                    r[col[l, i]] = 1
        return r
    for l in range(L):
        row = np.zeros(n)
        for i in leaf_options(opt, l):
            row[col[l, i]] = 1
        A_eq.append(row)
        b_eq.append(1)
        if l:
            for st in states:
                row = np.zeros(n)
                for i in leaf_options(opt, l):
                    if opt.s_in[i] == st:
                        row[col[l, i]] += 1
                for i in leaf_options(opt, l - 1):
                    if opt.s_out[i] == st:
                        row[col[l - 1, i]] -= 1
                A_eq.append(row)
                b_eq.append(0)
        if 0 < l < L - 1:
            A_ub.append(nullrow(l) - nullrow(l + 1))
            b_ub.append(0)
    A_ub.append(np.array([opt.budget[i] for _, i in idx]))
    b_ub.append(B)
    big, q0 = float(opt.g.max()) + 1, len(A_ub)
    for l in range(L):                       # sum g z_l + big * last_l <= eps + big, last_l = null_{l+1} - null_l
        row = np.zeros(n)
        for i in leaf_options(opt, l):
            row[col[l, i]] = opt.g[i]
        nxt = nullrow(l + 1) if l < L - 1 else None
        last = (nxt if nxt is not None else 0) - nullrow(l)
        A_ub.append(row + big * last)
        b_ub.append(eps + big - (big if l == L - 1 else 0))
    res = linprog(cvec, A_ub=np.vstack(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=(0, 1), method="highs")
    return float(np.max(np.abs(res.ineqlin.marginals[q0:]))) if res.status == 0 else None
