"""Terminales heuristicos de BPP: FFD, BFD (constructivos), SwapLS y LNS (ruin & recreate)."""
from __future__ import annotations

import random

from src.core.base_terminal import BaseTerminal


def _load(inst, b):
    return sum(inst.sizes[i] for i in b)


def best_fit_insert(inst, bins, loads, items):
    """Inserta items (ya ordenados) con Best Fit sobre bins/loads (modifica in situ)."""
    cap = inst.capacity
    for i in items:
        s, best, bl = inst.sizes[i], -1, -1
        for k, l in enumerate(loads):
            if l + s <= cap and l > bl:
                best, bl = k, l
        if best < 0:
            bins.append([i])
            loads.append(s)
        else:
            bins[best].append(i)
            loads[best] += s


class FFD(BaseTerminal):
    name, domain, kind, role = "FFD", "bpp", "H", "builder"

    def _run(self, inst, cur, limit, seed, t0):
        bins, loads = [], []
        for i in sorted(range(inst.n), key=lambda i: -inst.sizes[i]):
            s = inst.sizes[i]
            for k, l in enumerate(loads):
                if l + s <= inst.capacity:
                    bins[k].append(i)
                    loads[k] += s
                    break
            else:
                bins.append([i])
                loads.append(s)
        return bins, False, None


class BFD(BaseTerminal):
    name, domain, kind, role = "BFD", "bpp", "H", "builder"

    def _run(self, inst, cur, limit, seed, t0):
        bins, loads = [], []
        best_fit_insert(inst, bins, loads, sorted(range(inst.n), key=lambda i: -inst.sizes[i]))
        return bins, False, None


def _start(inst, cur):
    if cur is None:
        b, l = [], []
        best_fit_insert(inst, b, l, sorted(range(inst.n), key=lambda i: -inst.sizes[i]))
        return b
    return [list(b) for b in cur]


class SwapLS(BaseTerminal):
    """Busqueda local: mueve/intercambia items hacia contenedores mas llenos (maximiza suma de cuadrados
    de cargas), lo que vacia contenedores poco cargados."""
    name, domain, kind, role = "SwapLS", "bpp", "H", "improver"

    def _run(self, inst, cur, limit, seed, t0):
        bins = _start(inst, cur)
        sz, cap = inst.sizes, inst.capacity
        loads = [_load(inst, b) for b in bins]
        it = 0
        while True:
            if self.expired(t0, limit) or (self.max_iters is not None and it >= self.max_iters):
                return [b for b in bins if b], True, None
            it += 1
            move = None
            for a in sorted(range(len(bins)), key=lambda k: loads[k]):
                for bi in sorted(range(len(bins)), key=lambda k: -loads[k]):
                    if bi == a:
                        continue
                    for x in bins[a]:
                        for y in [None] + bins[bi]:
                            sx = sz[x]
                            sy = sz[y] if y is not None else 0
                            if sx > sy and loads[bi] - sy + sx <= cap and loads[bi] + sx - sy > loads[a]:
                                move = (a, bi, x, y)
                                break
                        if move:
                            break
                    if move:
                        break
                if move:
                    break
            if move is None:
                return [b for b in bins if b], False, None
            a, bi, x, y = move
            bins[a].remove(x)
            bins[bi].append(x)
            loads[a] -= sz[x]
            loads[bi] += sz[x]
            if y is not None:
                bins[bi].remove(y)
                bins[a].append(y)
                loads[bi] -= sz[y]
                loads[a] += sz[y]
            keep = [k for k in range(len(bins)) if bins[k]]
            bins, loads = [bins[k] for k in keep], [loads[k] for k in keep]


class LNS(BaseTerminal):
    """Ruin & Recreate: libera k contenedores al azar y los reinserta con BFD; acepta si no empeora."""
    name, domain, kind, role = "LNS", "bpp", "H", "improver"

    def __init__(self, k: int = 3, max_iters: int | None = None):
        super().__init__(max_iters)
        self.k = k

    def _run(self, inst, cur, limit, seed, t0):
        rng = random.Random(seed)
        bins = _start(inst, cur)
        loads = [_load(inst, b) for b in bins]

        def score(ls):
            return (len(ls), -sum(l * l for l in ls))

        cur_s, it = score(loads), 0
        lb = inst.lower_bound
        while len(bins) > lb:
            if self.expired(t0, limit) or (self.max_iters is not None and it >= self.max_iters):
                return bins, True, None
            it += 1
            rel = set(rng.sample(range(len(bins)), min(self.k, len(bins))))
            items = [i for r in rel for i in bins[r]]
            nb = [b[:] for q, b in enumerate(bins) if q not in rel]
            nl = [l for q, l in enumerate(loads) if q not in rel]
            items.sort(key=lambda i: (-inst.sizes[i], rng.random()))
            best_fit_insert(inst, nb, nl, items)
            if score(nl) <= cur_s:
                bins, loads, cur_s = nb, nl, score(nl)
        return bins, False, None
