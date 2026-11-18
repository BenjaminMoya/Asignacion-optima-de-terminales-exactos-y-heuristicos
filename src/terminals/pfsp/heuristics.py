"""Terminales heuristicos de PFSP: NEH, Palmer (constructivos), InsertionLS e Iterated Greedy."""
from __future__ import annotations

import math
import random

from src.core.base_terminal import BaseTerminal


def best_insertion(p, seq, job, m):
    """Aceleracion de Taillard: evalua las len(seq)+1 posiciones de insercion de `job` en O(n*m).
    Devuelve (mejor_posicion, makespan)."""
    n = len(seq)
    e = [[0] * (m + 1) for _ in range(n + 1)]       # cabezas
    for i in range(n):
        pj, ei, en = p[seq[i]], e[i], e[i + 1]
        for k in range(m):
            en[k + 1] = (en[k] if en[k] > ei[k + 1] else ei[k + 1]) + pj[k]
    q = [[0] * (m + 1) for _ in range(n + 1)]       # colas (q[i][k]: desde la maquina k, jobs i..)
    for i in range(n - 1, -1, -1):
        pj, qi, qn = p[seq[i]], q[i], q[i + 1]
        for k in range(m - 1, -1, -1):
            qi[k] = (qn[k] if qn[k] > qi[k + 1] else qi[k + 1]) + pj[k]
    pj = p[job]
    best_pos, best = 0, math.inf
    for pos in range(n + 1):
        f, ep, qp, cm = 0, e[pos], q[pos], 0
        for k in range(m):
            f = (f if f > ep[k + 1] else ep[k + 1]) + pj[k]
            v = f + qp[k]
            if v > cm:
                cm = v
        if cm < best:
            best, best_pos = cm, pos
    return best_pos, best


def neh_construct(inst, order):
    seq = []
    for j in order:
        pos, _ = best_insertion(inst.p, seq, j, inst.m)
        seq.insert(pos, j)
    return seq


class NEH(BaseTerminal):
    name, domain, kind, role = "NEH", "pfsp", "H", "builder"

    def _run(self, inst, cur, limit, seed, t0):
        order = sorted(range(inst.n), key=lambda j: -sum(inst.p[j]))
        return neh_construct(inst, order), False, None


class Palmer(BaseTerminal):
    name, domain, kind, role = "Palmer", "pfsp", "H", "builder"

    def _run(self, inst, cur, limit, seed, t0):
        m = inst.m
        slope = lambda j: sum((2 * k - m + 1) * inst.p[j][k] for k in range(m))  # noqa: E731
        return sorted(range(inst.n), key=lambda j: -slope(j)), False, None


def _start(inst, cur):
    return list(cur) if cur is not None else neh_construct(inst, sorted(range(inst.n), key=lambda j: -sum(inst.p[j])))


def insertion_ls(inst, seq, cost, rng, t0, limit, expired, it_budget=None):
    """Busqueda local por insercion (mejora de primer orden, orden aleatorio). Devuelve (seq, cost, completo)."""
    improved, it = True, 0
    while improved:
        improved = False
        jobs = seq[:]
        rng.shuffle(jobs)
        for j in jobs:
            if expired(t0, limit) or (it_budget is not None and it >= it_budget):
                return seq, cost, False
            it += 1
            rest = seq[:]
            rest.remove(j)
            pos, c = best_insertion(inst.p, rest, j, inst.m)
            if c < cost:
                rest.insert(pos, j)
                seq, cost, improved = rest, c, True
    return seq, cost, True


class InsertionLS(BaseTerminal):
    name, domain, kind, role = "InsertionLS", "pfsp", "H", "improver"

    def _run(self, inst, cur, limit, seed, t0):
        rng = random.Random(seed)
        seq = _start(inst, cur)
        seq, _, done = insertion_ls(inst, seq, inst.makespan(seq), rng, t0, limit, self.expired, self.max_iters)
        return seq, not done, None


class IteratedGreedy(BaseTerminal):
    """Iterated Greedy (Ruiz & Stuetzle): destruye d trabajos, reconstruye con insercion, busqueda local, SA."""
    name, domain, kind, role = "IG", "pfsp", "H", "improver"

    def __init__(self, d: int = 4, temp: float = 0.4, max_iters: int | None = None):
        super().__init__(max_iters)
        self.d, self.temp = d, temp

    def _run(self, inst, cur, limit, seed, t0):
        rng = random.Random(seed)
        seq = _start(inst, cur)
        cost = inst.makespan(seq)
        best, best_c = seq[:], cost
        T = self.temp * sum(map(sum, inst.p)) / (inst.n * inst.m * 10)
        it = 0
        while True:
            if self.expired(t0, limit) or (self.max_iters is not None and it >= self.max_iters):
                return best, True, None
            it += 1
            new = seq[:]
            removed = [new.pop(rng.randrange(len(new))) for _ in range(min(self.d, inst.n - 1))]
            for j in removed:
                pos, _ = best_insertion(inst.p, new, j, inst.m)
                new.insert(pos, j)
            nc = inst.makespan(new)
            new, nc, _ = insertion_ls(inst, new, nc, rng, t0, limit, self.expired, 2)
            if nc < cost or rng.random() < math.exp(-(nc - cost) / max(T, 1e-9)):
                seq, cost = new, nc
                if cost < best_c:
                    best, best_c = seq[:], cost
