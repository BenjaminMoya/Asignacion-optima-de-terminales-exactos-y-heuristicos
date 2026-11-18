"""Terminales exactos de BPP: CP-SAT (warm start) y sub-MIP en HiGHS sobre los m contenedores mas vacios."""
from __future__ import annotations

import time

from ortools.sat.python import cp_model

from src.core.base_terminal import BaseTerminal
from src.terminals.bpp.heuristics import _load, _start


def _split(inst, bins, m):
    """Separa los m contenedores mas vacios (a reoptimizar) del resto (fijos)."""
    if m is None or m >= len(bins):
        return [], bins
    order = sorted(range(len(bins)), key=lambda k: _load(inst, bins[k]))
    free = set(order[:m])
    return [b for k, b in enumerate(bins) if k not in free], [bins[k] for k in sorted(free)]


class BPPCPSat(BaseTerminal):
    """CP-SAT con hint de la solucion previa; m=None reoptimiza todo, m=int solo los m contenedores mas vacios."""
    name, domain, kind, role = "CPSAT", "bpp", "E", "improver"

    def __init__(self, m: int | None = None, max_iters=None):
        super().__init__(max_iters)
        self.m = m

    def _run(self, inst, cur, limit, seed, t0):
        bins = _start(inst, cur)
        fixed, free = _split(inst, bins, self.m)
        items = [i for b in free for i in b]
        nb = len(free)
        if nb <= 1:
            return bins, False, None
        md = cp_model.CpModel()
        x = {(i, k): md.NewBoolVar("") for i in items for k in range(nb)}
        y = [md.NewBoolVar("") for _ in range(nb)]
        for i in items:
            md.AddExactlyOne(x[i, k] for k in range(nb))
        for k in range(nb):
            md.Add(sum(inst.sizes[i] * x[i, k] for i in items) <= inst.capacity * y[k])
        for k in range(nb - 1):
            md.Add(y[k] >= y[k + 1])
        md.Minimize(sum(y))
        for k, b in enumerate(free):
            for i in items:
                md.AddHint(x[i, k], int(i in b))
            md.AddHint(y[k], 1)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = max(0.01, limit - (time.process_time() - t0) - 0.05)
        s.parameters.num_workers = 1
        s.parameters.random_seed = seed
        st = s.Solve(md)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return bins, True, None
        out = [[i for i in items if s.Value(x[i, k])] for k in range(nb)]
        out = fixed + [b for b in out if b]
        lb = None if self.m else s.BestObjectiveBound()
        return (out if len(out) <= len(bins) else bins), st != cp_model.OPTIMAL, lb


class BPPSubMIP(BaseTerminal):
    """Sub-MIP en HiGHS: reempaca los m contenedores mas vacios minimizando contenedores usados."""
    name, domain, kind, role = "SubMIP_HiGHS", "bpp", "E", "improver"

    def __init__(self, m: int = 8, max_iters=None):
        super().__init__(max_iters)
        self.m = m

    def _run(self, inst, cur, limit, seed, t0):
        import highspy
        bins = _start(inst, cur)
        fixed, free = _split(inst, bins, self.m)
        items = [i for b in free for i in b]
        nb = len(free)
        if nb <= 1:
            return bins, False, None
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", seed)
        h.setOptionValue("time_limit", float(max(0.01, limit - (time.process_time() - t0) - 0.05)))
        inf = highspy.kHighsInf
        pos = {i: q for q, i in enumerate(items)}

        def xv(i, k):
            return nb + pos[i] * nb + k

        nvar = nb + len(items) * nb
        for v in range(nvar):
            h.addVar(0, 1)
            h.changeColIntegrality(v, highspy.HighsVarType.kInteger)
            h.changeColCost(v, 1.0 if v < nb else 0.0)
        for i in items:
            h.addRow(1, 1, nb, [xv(i, k) for k in range(nb)], [1.0] * nb)
        for k in range(nb):
            h.addRow(-inf, 0, len(items) + 1,
                     [xv(i, k) for i in items] + [k],
                     [float(inst.sizes[i]) for i in items] + [-float(inst.capacity)])
        h.run()
        status = h.getModelStatus()
        sol = h.getSolution().col_value
        if len(sol) != nvar:
            return bins, True, None
        out = [[i for i in items if sol[xv(i, k)] > 0.5] for k in range(nb)]
        if sum(len(b) for b in out) != len(items):
            return bins, True, None
        res = fixed + [b for b in out if b]
        return (res if len(res) <= len(bins) else bins), status != highspy.HighsModelStatus.kOptimal, None
