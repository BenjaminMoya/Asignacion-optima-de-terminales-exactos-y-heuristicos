"""Racing y capping sobre una matriz precomputada (V9c 5.2, paso 7 y "Especificacion del racing y del capping").

- Costo de una corrida de arbol: integral primal normalizada (gap medio durante la ejecucion; ver runner.primal_integral).
  Reemplaza al PAR con gap objetivo, que se saturaba (cambio acordado; CAMBIOS.md).
- Racing: en cada etapa todos los candidatos vivos se evaluan sobre la MISMA instancia (todas sus semillas). Tras
  `t_first` instancias se elimina un candidato si una prueba t pareada unilateral de nivel `alpha` contra el mejor vigente
  rechaza que su media sea menor o igual (criterio de seleccion, sin correccion por multiplicidad [12]).
- Capping (cota determinista [7]): una corrida se corta cuando la cota inferior de la suma de costos del candidato
  (costos observados + integral parcial de la corrida en curso, valida porque el gap es no negativo) supera la suma del
  mejor vigente sobre las mismas instancias. A la corrida cortada se le asigna esa cota inferior (lo unico conocido).
- Replica de diseno s: reordena las instancias (estratificadas por dificultad) y las semillas de ejecucion; el CPU de la
  carrera se calcula con los tiempos almacenados, y la evaluacion completa usa la misma matriz.
Metricas principales: regret (pp de gap del elegido frente al mejor de la evaluacion completa) y coincidencia de top-k
frente al azar; complementarias: rho de Spearman, ahorro de CPU y N_eq.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation.runner import integral_time_to, primal_integral

__all__ = ["ReplayOracle", "RaceEvaluator", "with_integral", "full_ranking", "replicate", "calibrate", "stratified_order"]


class ReplayOracle:
    """Reproduce corridas medidas. `run(..., cap)`: si la integral primal de la corrida supera `cap`, se corta en el instante
    en que la integral parcial lo alcanza; el CPU gastado es ese instante y el costo es la cota inferior `cap`."""

    def __init__(self, gt: pd.DataFrame, penalty_budget: dict[str, float]):
        self.pb = penalty_budget
        self.rec = {(r.tree, r.instance, r.seed): (r.cpu, list(r.cum), list(r.gaps), primal_integral(r.cum, r.gaps, penalty_budget[r.tree]))
                    for r in gt.itertuples()}

    def run(self, tree: str, inst: str, seed: int, cap: float | None):
        cpu, cum, gaps, pint = self.rec[tree, inst, seed]
        if cap is None or pint <= cap:
            return pint, cpu, False
        t_cut = integral_time_to(cum, gaps, self.pb[tree], cap)
        if t_cut >= cpu:                        # el arbol ya habia terminado: costo conocido, sin ahorro de CPU
            return pint, cpu, False
        return cap, t_cut, True


@dataclass
class RaceResult:
    ranking: pd.DataFrame
    cpu: float
    n_evals: int
    n_capped: int
    winner: str
    steps: list = field(default_factory=list)       # (paso, vivos, cpu acumulado, lider)


class RaceEvaluator:
    def __init__(self, oracle, trees, order, seeds, t_first: int, alpha: float, capping: bool = True, racing: bool = True):
        self.o, self.trees, self.order, self.seeds = oracle, list(trees), list(order), list(seeds)
        self.t_first, self.alpha, self.capping, self.racing = t_first, alpha, capping, racing

    def _eval(self, t, inst, allowed, acc) -> float:
        """Media sobre semillas del costo de `t` en `inst`; `allowed` = suma de costos permitida en esta instancia."""
        total = 0.0
        for s in self.seeds:
            cap = None if allowed is None else allowed - total
            if cap is not None and cap <= 0:          # ya supera al mejor: no se ejecuta (aporta su cota inferior 0)
                acc["capped"] += 1
                continue
            c, sp, cp = self.o.run(t, inst, s, cap)
            total += c
            acc["cpu"] += sp
            acc["n"] += 1
            acc["capped"] += int(cp)
        return total / len(self.seeds)

    def run(self) -> RaceResult:
        alive, cost, step = list(self.trees), {t: [] for t in self.trees}, {}
        acc, log = dict(cpu=0.0, n=0, capped=0), []
        for i, inst in enumerate(self.order):
            ranked = sorted(alive, key=lambda t: np.mean(cost[t]) if cost[t] else 0.0)
            best = ranked[0]
            cost[best].append(self._eval(best, inst, None, acc))
            best_sum = sum(cost[best])
            for t in ranked[1:]:
                allowed = (best_sum - sum(cost[t])) * len(self.seeds) if self.capping else None
                cost[t].append(self._eval(t, inst, allowed, acc))
            if self.racing and i + 1 >= self.t_first:
                for t in list(alive):
                    if t == best:
                        continue
                    d = np.array(cost[t]) - np.array(cost[best])
                    if np.ptp(d) > 0 and stats.ttest_rel(cost[t], cost[best], alternative="greater").pvalue < self.alpha:
                        step[t] = i
                        alive.remove(t)
            leader = min(alive, key=lambda t: np.mean(cost[t]))
            log.append((i + 1, len(alive), acc["cpu"], leader))
        mean_all = {t: float(np.mean(cost[t])) for t in self.trees}
        order = sorted(self.trees, key=lambda t: (0 if t in alive else 1, -step.get(t, 0), mean_all[t]))
        rk = pd.DataFrame(dict(tree=order, rank_race=range(1, len(order) + 1)))
        rk["step_eliminated"] = rk.tree.map(lambda t: step.get(t, -1))
        winner = min(alive, key=lambda t: mean_all[t])
        return RaceResult(rk, acc["cpu"], acc["n"], acc["capped"], winner, log)


def with_integral(gt: pd.DataFrame, pb: dict[str, float]) -> pd.DataFrame:
    return gt.assign(pint=[primal_integral(r.cum, r.gaps, pb[r.tree]) for r in gt.itertuples()])


def full_ranking(gt: pd.DataFrame, pb: dict[str, float]) -> pd.DataFrame:
    """Evaluacion completa: integral primal media, gap medio y CPU total por arbol, y su ranking."""
    d = with_integral(gt, pb)
    g = d.groupby("tree").agg(cost_full=("pint", "mean"), gap_full=("gap", "mean"), cpu_full=("cpu", "sum")).reset_index()
    g["rank_full"] = g.cost_full.rank(method="average")
    return g


def stratified_order(insts: list[str], strata: dict[str, float], rng: random.Random) -> list[str]:
    """Orden aleatorio estratificado: 4 estratos de dificultad barajados e intercalados (todo prefijo los mezcla)."""
    s = sorted(insts, key=lambda n: strata.get(n, 0.0))
    size = max(1, -(-len(s) // 4))
    blocks = [s[i:i + size] for i in range(0, len(s), size)]
    for b in blocks:
        rng.shuffle(b)
    return [b[j] for j in range(size) for b in blocks if j < len(b)]


def replicate(gt: pd.DataFrame, trees: list[str], pb: dict, strata: dict, t_first: int,
              alpha: float, s: int, top_k: int, full: pd.DataFrame | None = None, capping: bool = True,
              racing: bool = True) -> tuple[dict, pd.DataFrame]:
    """Una replica de diseno: carrera reproducida y curvas por paso de la carrera y de la evaluacion completa (C1, C2)."""
    gt = gt[gt.tree.isin(trees)]
    full = full_ranking(gt, pb) if full is None else full
    rng = random.Random(s)
    order = stratified_order(sorted(gt.instance.unique()), strata, rng)
    seeds = sorted(gt.seed.unique())
    rng.shuffle(seeds)
    oracle = ReplayOracle(gt, pb)
    res = RaceEvaluator(oracle, trees, order, seeds, t_first, alpha, capping, racing).run()
    f = full.set_index("tree")
    best = f.cost_full.idxmin()
    cpu_full = float(f.cpu_full.sum())
    m = full.merge(res.ranking, on="tree")
    rho = float(stats.spearmanr(m.rank_full, m.rank_race).statistic) if m.rank_full.nunique() > 1 else float("nan")
    top_full = set(full.nsmallest(top_k, "cost_full").tree)
    top_race = set(res.ranking.nsmallest(top_k, "rank_race").tree)
    out = dict(replicate=s, t_first=t_first, alpha=alpha, cpu_race=res.cpu, cpu_full=cpu_full, ratio=res.cpu / cpu_full,
               saving=1 - res.cpu / cpu_full, winner=res.winner, best_full=best,
               regret_pp=float(f.gap_full[res.winner] - f.gap_full[best]), regret_cost=float(f.cost_full[res.winner] - f.cost_full[best]),
               topk=len(top_full & top_race) / top_k, topk_chance=top_k / len(trees), spearman=rho, n_capped=res.n_capped,
               n_evals=res.n_evals, n_survivors=int((res.ranking.step_eliminated < 0).sum()))
    # curvas: carrera (lider por paso) y evaluacion completa incremental en el mismo orden de instancias
    curves = [dict(method="racing", step=st, alive=al, cpu=cpu / cpu_full, regret_pp=float(f.gap_full[ld] - f.gap_full[best]))
              for st, al, cpu, ld in res.steps]
    par = with_integral(gt, pb)
    cum_cpu = 0.0
    for j, inst in enumerate(order, 1):
        cum_cpu += float(par[par.instance == inst].cpu.sum())
        sub = par[par.instance.isin(order[:j])].groupby("tree").pint.mean()
        ld = sub.idxmin()
        curves.append(dict(method="completa", step=j, alive=len(trees), cpu=cum_cpu / cpu_full,
                           regret_pp=float(f.gap_full[ld] - f.gap_full[best])))
    return out, pd.DataFrame(curves).assign(replicate=s)


def calibrate(gt, trees, pb, strata, t_firsts, alphas, reps: int, top_k: int, delta: float, log=print):
    """Barrido de (t_first, alpha) con `reps` replicas. Criterio fijado antes: minimo CPU sujeto a regret medio <= delta."""
    full = full_ranking(gt[gt.tree.isin(trees)], pb)
    rows, reps_all, curves = [], [], []
    for tf in t_firsts:
        for a in alphas:
            rr = [replicate(gt, trees, pb, strata, tf, a, s, top_k, full) for s in range(reps)]
            d = pd.DataFrame([x for x, _ in rr])
            reps_all.append(d)
            curves.append(pd.concat([c for _, c in rr]).assign(t_first=tf, alpha=a))
            rows.append(dict(t_first=tf, alpha=a, saving=d.saving.mean(), ratio=d.ratio.mean(), regret_pp=d.regret_pp.mean(),
                             regret_pp_max=d.regret_pp.max(), topk=d.topk.mean(), topk_chance=d.topk_chance.iloc[0],
                             spearman=d.spearman.mean(), survivors=d.n_survivors.mean()))
            log(f"    t_first={tf} alpha={a}: ahorro {d.saving.mean():.1%}, regret {d.regret_pp.mean():.3f} pp, top-{top_k} "
                f"{d.topk.mean():.2f} (azar {d.topk_chance.iloc[0]:.2f}), rho {d.spearman.mean():.2f}")
    cal = pd.DataFrame(rows)
    ok = cal[cal.regret_pp <= delta]
    best = (ok.sort_values("ratio") if len(ok) else cal.sort_values("regret_pp")).iloc[0]
    return cal, best, pd.concat(reps_all, ignore_index=True), pd.concat(curves, ignore_index=True), full
