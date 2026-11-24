"""Terminales exactos de PFSP: CP-SAT sobre ventana deslizante y Branch & Bound acotado sobre ventana."""
from __future__ import annotations

import itertools

from ortools.sat.python import cp_model

from src.core.base_terminal import BaseTerminal
from src.core.timing import clock
from src.terminals.pfsp.heuristics import _start


def _prefix_completion(inst, prefix):
    c = [0] * inst.m
    for j in prefix:
        pj = inst.p[j]
        c[0] += pj[0]
        for k in range(1, inst.m):
            c[k] = max(c[k], c[k - 1]) + pj[k]
    return c


class PFSPCPSatWindow(BaseTerminal):
    """CP-SAT: reordena de forma optima una ventana de W trabajos consecutivos (resto de la permutacion fija),
    recorriendo ventanas deslizantes desde el inicio hasta agotar el presupuesto. Warm start = secuencia actual."""
    name, domain, kind, role = "CPSAT_Window", "pfsp", "E", "improver"

    def __init__(self, window: int = 8, max_iters=None):
        super().__init__(max_iters)
        self.w = window

    def _solve_window(self, inst, seq, a, w, remaining, seed):
        prefix, win, suffix = seq[:a], seq[a:a + w], seq[a + w:]
        ready = _prefix_completion(inst, prefix)
        jobs = win + suffix
        m, p = inst.m, inst.p
        horizon = sum(max(ready) + sum(p[j]) for j in jobs[:1]) + sum(sum(p[j]) for j in jobs)
        md = cp_model.CpModel()
        S = {(j, k): md.NewIntVar(ready[k], horizon, "") for j in jobs for k in range(m)}
        for j in jobs:
            for k in range(m - 1):
                md.Add(S[j, k + 1] >= S[j, k] + p[j][k])
        order = {}
        for x, y in itertools.combinations(win, 2):
            order[x, y] = md.NewBoolVar("")
            for k in range(m):
                md.Add(S[y, k] >= S[x, k] + p[x][k]).OnlyEnforceIf(order[x, y])
                md.Add(S[x, k] >= S[y, k] + p[y][k]).OnlyEnforceIf(order[x, y].Not())
        for j in win:                      # la ventana completa precede a los sufijos, en todas las maquinas
            for k in range(m):
                for s in suffix[:1]:
                    md.Add(S[s, k] >= S[j, k] + p[j][k])
        for a_, b_ in zip(suffix, suffix[1:]):
            for k in range(m):
                md.Add(S[b_, k] >= S[a_, k] + p[a_][k])
        last = jobs[-1]
        mk = md.NewIntVar(0, horizon, "")
        md.Add(mk >= S[last, m - 1] + p[last][m - 1])
        for j in win:
            md.Add(mk >= S[j, m - 1] + p[j][m - 1])
        md.Minimize(mk)
        # hint: orden actual
        pos = {j: q for q, j in enumerate(win)}
        for (x, y), v in order.items():
            md.AddHint(v, int(pos[x] < pos[y]))
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = max(0.01, remaining)
        s.parameters.num_workers = 1
        s.parameters.random_seed = seed
        st = s.Solve(md)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, st
        wins = sorted(win, key=lambda j: (s.Value(S[j, 0]), s.Value(S[j, m - 1])))
        return prefix + wins + suffix, st

    def _run(self, inst, cur, limit, seed, t0):
        seq = _start(inst, cur)
        cost = inst.makespan(seq)
        w = min(self.w, inst.n)
        censored, it = False, 0
        for a in range(0, inst.n - w + 1, max(1, w // 2)):
            remaining = self.solver_time(t0, limit)
            if remaining <= 0.002 or (self.max_iters is not None and it >= self.max_iters):
                return seq, True, None
            it += 1
            new, st = self._solve_window(inst, seq, a, w, remaining, seed)
            if st != cp_model.OPTIMAL:
                censored = True
            if new is not None and inst.makespan(new) <= cost:
                seq, cost = new, inst.makespan(new)
        return seq, censored, None


class PFSPBnBWindow(BaseTerminal):
    """Branch & Bound (DFS) sobre una ventana de W trabajos con cota por maquina; ventanas deslizantes."""
    name, domain, kind, role = "BnB_Window", "pfsp", "E", "improver"

    def __init__(self, window: int = 7, max_iters=None):
        super().__init__(max_iters)
        self.w = window

    def _bnb(self, inst, prefix, win, suffix, t0, limit):
        m, p = inst.m, inst.p
        base = _prefix_completion(inst, prefix)
        tail = [min(sum(p[j][k + 1:]) for j in suffix) if suffix else 0 for k in range(m)]
        suf_load = [sum(p[j][k] for j in suffix) for k in range(m)]
        best = [inst.makespan(prefix + win + suffix), win[:]]
        timeout = [False]
        nodes = [0]

        def dfs(c, chosen, left):
            nodes[0] += 1
            if nodes[0] % 32 == 0 and self.expired(t0, limit):
                timeout[0] = True
            if timeout[0]:
                return
            if not left:
                cm = self._suffix_makespan(inst, c, suffix)
                if cm < best[0]:
                    best[0], best[1] = cm, chosen[:]
                return
            lb = 0
            for k in range(m):
                rem = sum(p[j][k] for j in left)
                lb = max(lb, c[k] + rem + suf_load[k] + (min(sum(p[j][k + 1:]) for j in left + suffix) if (left or suffix) else 0))
            if lb >= best[0]:
                return
            for j in left:
                nc = c[:]
                pj = p[j]
                nc[0] += pj[0]
                for k in range(1, m):
                    nc[k] = max(nc[k], nc[k - 1]) + pj[k]
                chosen.append(j)
                dfs(nc, chosen, [x for x in left if x != j])
                chosen.pop()
        dfs(base, [], win[:])
        return prefix + best[1] + suffix, timeout[0]

    @staticmethod
    def _suffix_makespan(inst, c, suffix):
        c = c[:]
        for j in suffix:
            pj = inst.p[j]
            c[0] += pj[0]
            for k in range(1, inst.m):
                c[k] = max(c[k], c[k - 1]) + pj[k]
        return c[-1]

    def _run(self, inst, cur, limit, seed, t0):
        seq = _start(inst, cur)
        w = min(self.w, inst.n)
        censored, it = False, 0
        for a in range(0, inst.n - w + 1, max(1, w // 2)):
            if self.expired(t0, limit) or (self.max_iters is not None and it >= self.max_iters):
                return seq, True, None
            it += 1
            new, to = self._bnb(inst, seq[:a], seq[a:a + w], seq[a + w:], t0, limit)
            censored |= to
            if inst.makespan(new) <= inst.makespan(seq):
                seq = new
        return seq, censored, None
