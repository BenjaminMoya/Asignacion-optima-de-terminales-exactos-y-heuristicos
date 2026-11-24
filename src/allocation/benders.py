"""Brazo exploratorio P4: descomposicion de Benders de la relajacion continua (propuesta V8, Apendice A).

Maestro (CP-SAT): terminal, estado entrante y estado de salida por hoja (z[l, t], t = (k, sigma, sigma')).
Subproblema (LP, HiGHS): presupuestos continuos b, costo c, gap gamma de la ultima hoja y holgura s, con el costo y el gap
reemplazados por la envolvente convexa inferior (lineal por tramos) de sus perfiles. El acoplamiento con z va solo en los
lados derechos (forma de perspectiva), asi que el corte sale directo de los multiplicadores duales y: phi >= y . rhs(z).
El valor al que converge es una COTA INFERIOR del optimo sobre la grilla (lema A.6); no se construye una asignacion.
Auditoria A.8 integrada: la dualidad fuerte se comprueba en cada iteracion (`dual_gap_max`).
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from src.allocation.cp_model import SCALE, leaf_options

__all__ = ["lower_envelope", "triples", "Relaxation", "solve_benders"]


# --- Datos de la relajacion --------------------------------------------------
def lower_envelope(b: np.ndarray, y: np.ndarray) -> list[tuple[float, float]]:
    """Tramos (pendiente a, intercepto d) de la envolvente convexa inferior de los puntos (b, y); C(b) = max_m (a b + d)."""
    pts = sorted(zip(b, y))
    hull: list[tuple[float, float]] = []
    for p in pts:
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) <= 0:
            hull.pop()
        hull.append(p)
    if len(hull) == 1:
        return [(0.0, float(hull[0][1]))]
    out = []
    for (b1, y1), (b2, y2) in zip(hull, hull[1:]):
        a = (y2 - y1) / (b2 - b1)
        out.append((float(a), float(y1 - a * b1)))
    return out


def triples(opt: pd.DataFrame) -> pd.DataFrame:
    """Una fila por terna (terminal k, sigma, sigma'): intervalo [b_lo, b_hi] de presupuestos de la grilla con esa transicion
    (envolvente, no conjunto exacto) y tramos de la envolvente de c y de g. Constructivos y terminal vacio: b = 0."""
    rows = []
    for (term, s_in), grp in opt.groupby(["terminal", "s_in"], sort=False):
        grp = grp.sort_values("budget")
        cp, gp = lower_envelope(grp.budget.to_numpy(), grp.c.to_numpy()), lower_envelope(grp.budget.to_numpy(), grp.g.to_numpy())
        for s_out, sub in grp.groupby("s_out"):
            rows.append(dict(terminal=term, role=grp.role.iloc[0], s_in=int(s_in), s_out=int(s_out), b_lo=float(sub.budget.min()),
                             b_hi=float(sub.budget.max()), c_pieces=cp, g_pieces=gp))
    return pd.DataFrame(rows)


class Relaxation:
    """LP de la relajacion para un (L, B, eps, lambda); `solve(z)` devuelve (valor, coeficientes del corte, constante)."""

    def __init__(self, opt: pd.DataFrame, L: int, B: float, eps: float, lam: float):
        self.T, self.L = triples(opt), L
        self.zk = [(l, int(t)) for l in range(L) for t in leaf_options(self.T, l)]   # indice de z -> (hoja, terna)
        nz = len(self.zk)
        last = [k for k, (l, _) in enumerate(self.zk) if l == L - 1]
        self.gam = {k: 2 * nz + j for j, k in enumerate(last)}
        self.s_col, self.n = 2 * nz + len(last), 2 * nz + len(last) + 1
        ri, ci, vi, self.rhs0, Rr, Rk, Rv = [], [], [], [], [], [], []

        def add(entries, r0=0.0, rz=None):
            r = len(self.rhs0)
            self.rhs0.append(r0)
            ri.extend([r] * len(entries)), ci.extend(c for c, _ in entries), vi.extend(v for _, v in entries)
            if rz:
                Rr.append(r), Rk.append(rz[0]), Rv.append(rz[1])

        for k, (l, t) in enumerate(self.zk):
            row, bc, cc = self.T.loc[t], 2 * k, 2 * k + 1
            for a, d in row.c_pieces:
                add([(cc, -1.0), (bc, a)], rz=(k, -d))            # c - a b >= d z
            add([(bc, -1.0)], rz=(k, -row.b_lo))                   # b >= b_lo z
            add([(bc, 1.0)], rz=(k, row.b_hi))                     # b <= b_hi z
            if k in self.gam:
                for a, d in row.g_pieces:
                    add([(self.gam[k], -1.0), (bc, a)], rz=(k, -d))   # gamma - a' b >= d' z
        add([(2 * k, 1.0) for k in range(nz)], B)                  # presupuesto total
        add([(c, 1.0) for c in self.gam.values()] + [(self.s_col, -1.0)], eps)   # calidad con holgura
        self.A = coo_matrix((vi, (ri, ci)), shape=(len(self.rhs0), self.n)).tocsr()
        self.R = coo_matrix((Rv, (Rr, Rk)), shape=(len(self.rhs0), nz)).tocsr()
        self.rhs0 = np.asarray(self.rhs0)
        self.cost = np.zeros(self.n)
        self.cost[1:2 * nz:2], self.cost[self.s_col] = 1.0, lam

    def solve(self, z: np.ndarray):
        """Resuelve el LP con z fijo. Devuelve (Q(z), coef, const, x, brecha dual) con phi >= coef . z + const valido para todo z."""
        res = linprog(self.cost, A_ub=self.A, b_ub=self.rhs0 + self.R @ z, bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(f"subproblema no resuelto: {res.message}")
        y = res.ineqlin.marginals                               # <= 0 para restricciones <=
        return res.fun, self.R.T @ y, float(y @ self.rhs0), res.x, abs(res.fun - float(y @ (self.rhs0 + self.R @ z)))


# --- Algoritmo -----------------------------------------------------------------
def solve_benders(opt: pd.DataFrame, L: int, B: float, eps: float, lam: float = 10.0, max_iter: int = 300,
                  tol: float = 1e-4, master_limit: float = 30.0) -> dict:
    """Benders con cortes de optimalidad. Devuelve cota inferior, cota superior de la relajacion, iteraciones, CPU e historial.

    Los coeficientes de los cortes se redondean hacia abajo al escalar a enteros (el corte sigue siendo valido), por eso la
    tolerancia relativa de convergencia es 1e-4 y no menor.
    """
    t0, rel = time.process_time(), Relaxation(opt, L, B, eps, lam)
    T, zk = rel.T, rel.zk
    m = cp_model.CpModel()
    zv = [m.NewBoolVar(f"z{k}") for k in range(len(zk))]
    leaf = [[k for k, (ll, _) in enumerate(zk) if ll == l] for l in range(L)]
    for l in range(L):
        m.AddExactlyOne(zv[k] for k in leaf[l])
        if l:
            for st in (1, 2, 3):
                m.Add(sum(zv[k] for k in leaf[l] if T.s_in[zk[k][1]] == st) == sum(zv[k] for k in leaf[l - 1] if T.s_out[zk[k][1]] == st))
    m.Add(sum(round(T.b_lo[t] * SCALE) * zv[k] for k, (_, t) in enumerate(zk)) <= round(B * SCALE))   # (A5)
    phi = m.NewIntVar(0, 10**13, "phi")
    m.Minimize(phi)
    hist, lb, ub, dual_gap, status = [], 0.0, math.inf, 0.0, "ITERATION_LIMIT"
    for it in range(1, max_iter + 1):
        sv = cp_model.CpSolver()
        sv.parameters.num_workers, sv.parameters.max_time_in_seconds = 1, master_limit
        st = sv.Solve(m)
        if st == cp_model.INFEASIBLE:
            status = "INFEASIBLE"
            break
        lb = max(lb, sv.BestObjectiveBound() / SCALE)
        z = np.array([sv.Value(v) for v in zv], float)
        q, coef, const, x, dg = rel.solve(z)
        ub, dual_gap = min(ub, q), max(dual_gap, dg)
        hist.append(dict(iter=it, lb=lb, ub=ub))
        if ub - lb <= tol * max(1.0, abs(ub)):
            status = "OPTIMAL"
            break
        m.Add(phi >= sum(math.floor(coef[k] * SCALE) * zv[k] for k in range(len(zk)) if coef[k]) + math.floor(const * SCALE))
    chosen = [zk[k][1] for k in range(len(zk)) if z[k] > .5] if hist else []
    return dict(status=status, bound=lb, ub=ub if hist else None, iterations=len(hist), n_cuts=len(hist) - (status == "OPTIMAL"),
                cpu_s=time.process_time() - t0, dual_gap_max=dual_gap, history=hist, L=L, B=B, eps=eps, lam=lam,
                rows=[dict(terminal=T.terminal[t], s_in=int(T.s_in[t]), s_out=int(T.s_out[t])) for t in chosen])
