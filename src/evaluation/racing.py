"""OE4: evaluacion de arboles con racing y capping (propuesta V8, sec. 5.2) y validacion predictiva del modelo sustituto.

- Costo de una corrida (PAR10 respecto del objetivo, a nivel de arbol): CPU del arbol si su gap <= tau; si no (o si fue
  abortada por capping), 10 x presupuesto total.
- Racing: en cada etapa todos los candidatos vivos se evaluan sobre la MISMA instancia (bloques pareados). Tras `t_first`
  instancias se elimina un candidato si una prueba t pareada unilateral de nivel `alpha` contra el mejor vigente rechaza que su
  media sea menor o igual. Es un criterio de seleccion, sin correccion por multiplicidad.
- Capping (cota determinista, ParamILS): una corrida se corta cuando la cota inferior de la suma de costos del candidato
  (costos ya observados + CPU parcial de la corrida en curso) supera la suma del mejor vigente sobre las mismas instancias;
  es valida porque los costos son no negativos.
Un `oracle` ejecuta (LiveOracle) o reproduce (ReplayOracle, mismos CPU medidos) una corrida; el segundo permite barrer la
calibracion sin repetir ejecuciones.
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.generator.tree import Node, run_tree_capped
from src.statistical.stats_utils import bootstrap_ci

__all__ = ["TAU_EVAL", "run_cost", "full_evaluation", "best_known_map", "with_gaps", "ReplayOracle", "LiveOracle",
           "RaceEvaluator", "full_ranking", "evaluate_race", "calibrate", "predict_tree", "validate_surrogate"]

TAU_EVAL = {"bpp": 1.0, "pfsp": 2.0}   # gap objetivo (%) del costo PAR10 a nivel de arbol; valores de trabajo (ver README)
SPEARMAN_MIN, SAVING_MIN = 0.85, 0.30  # criterio de exito de OE4


def run_cost(cpu: float, gap: float, budget: float, tau: float, capped: bool) -> float:
    """Costo PAR10 de una corrida de arbol: su CPU si alcanza el objetivo; 10 x presupuesto si no o si fue cortada."""
    return cpu if (not capped and gap <= tau) else 10.0 * budget


# --- Referencia completa --------------------------------------------------------
def _gt_job(a):
    inst, tid, tree, seed = a
    sol, cost, cpu, n, _, cum, costs = run_tree_capped(Node.from_dict(tree), inst, seed)
    assert inst.is_feasible(sol)
    return dict(key=f"{tid}|{inst.name}|{seed}", tree=tid, instance=inst.name, seed=seed, cost=cost, cpu=cpu, cum=cum, costs=costs)


def full_evaluation(pop: list[dict], insts: list, seeds, workers: int = 3, ckpt: Path | None = None) -> pd.DataFrame:
    """Evaluacion completa: cada arbol x instancias x semillas (las de la entrada `seeds` del registro, si trae). Reanudable."""
    jobs = [(i, p["id"], p["tree"], s) for p in pop for i in insts for s in p.get("seeds", seeds)]
    done = {}
    if ckpt and Path(ckpt).exists():
        done = {r["key"]: r for r in map(json.loads, Path(ckpt).read_text().splitlines())}
    key = lambda j: f"{j[1]}|{j[0].name}|{j[3]}"
    todo = [j for j in jobs if key(j) not in done]
    print(f"  {len(jobs)} corridas, {len(done)} ya hechas, {len(todo)} por ejecutar", flush=True)
    f = open(ckpt, "a") if ckpt else None
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_gt_job, todo, chunksize=4):
            done[r["key"]] = r
            if f:
                f.write(json.dumps(r) + "\n")
                f.flush()
    if f:
        f.close()
    return pd.DataFrame([done[key(j)] for j in jobs]).drop(columns="key")


def best_known_map(gt: pd.DataFrame, insts: list, official: dict[str, float] | None = None) -> dict[str, float]:
    """BKS: valor oficial si existe; BPP = cota inferior (optimo en triplets); PFSP = minimo observado (o el oficial si es menor)."""
    out = {}
    for i in insts:
        obs, ref = float(gt[gt.instance == i.name].cost.min()), (official or {}).get(i.name)
        out[i.name] = min(obs, ref) if (i.domain == "pfsp" and ref is not None) else (
            ref if ref is not None else (float(i.lower_bound) if i.domain == "bpp" else obs))
    return out


def with_gaps(gt: pd.DataFrame, bk: dict[str, float]) -> pd.DataFrame:
    out = gt.copy()
    out["best_known"] = out.instance.map(bk)
    out["gap"] = (out.cost - out.best_known) / out.best_known * 100
    return out


# --- Oraculos ------------------------------------------------------------------
class ReplayOracle:
    """Reproduce corridas ya medidas: con tope `cap` el CPU gastado es el tope y la corrida cuenta como cortada."""

    def __init__(self, gt: pd.DataFrame, budgets: dict[str, float], tau: float):
        self.rec = {(r.tree, r.instance, r.seed): r for r in gt.itertuples()}
        self.budgets, self.tau = budgets, tau

    def penalty(self, tree: str) -> float:
        return 10.0 * self.budgets[tree]

    def run(self, tree: str, inst: str, seed: int, cap: float | None):
        r = self.rec[tree, inst, seed]
        capped = cap is not None and r.cpu >= cap
        spent = cap if capped else r.cpu
        return run_cost(spent, r.gap, self.budgets[tree], self.tau, capped), spent, capped


class LiveOracle:
    """Ejecuta de verdad el arbol (con capping por CPU acumulado entre hojas)."""

    def __init__(self, trees: dict[str, Node], insts: dict, best_known: dict[str, float], budgets: dict[str, float], tau: float):
        self.trees, self.insts, self.bk, self.budgets, self.tau = trees, insts, best_known, budgets, tau

    def penalty(self, tree: str) -> float:
        return 10.0 * self.budgets[tree]

    def run(self, tree: str, inst: str, seed: int, cap: float | None):
        _, cost, cpu, _, capped, _, _ = run_tree_capped(self.trees[tree], self.insts[inst], seed, cap=cap)
        gap = (cost - self.bk[inst]) / self.bk[inst] * 100
        return run_cost(cpu, gap, self.budgets[tree], self.tau, capped), cpu, capped


# --- Racing con capping ----------------------------------------------------------
@dataclass
class RaceResult:
    ranking: pd.DataFrame           # tree, rank_race, step_eliminated (-1 = sobrevive), mean_cost
    cpu_design: float
    n_evals: int
    n_capped: int
    winner: str
    log: list = field(default_factory=list)


class RaceEvaluator:
    """Racing iterado (prueba t pareada) con capping determinista; ver el docstring del modulo."""

    def __init__(self, oracle, trees: list[str], instances: list[str], seeds, t_first: int = 5, alpha: float = 0.05,
                 rng_seed: int = 0, capping: bool = True, racing: bool = True, strata: dict[str, float] | None = None):
        self.o, self.trees, self.insts, self.seeds = oracle, list(trees), list(instances), list(seeds)
        self.t_first, self.alpha, self.capping, self.racing = t_first, alpha, capping, racing
        self.rng, self.strata = random.Random(rng_seed), strata or {}

    def order(self) -> list[str]:
        """Orden aleatorio estratificado: instancias por dificultad en 4 estratos, barajados e intercalados para que
        cualquier prefijo contenga instancias faciles y dificiles."""
        s = sorted(self.insts, key=lambda n: self.strata.get(n, 0.0))
        size = max(1, -(-len(s) // 4))
        blocks = [s[i:i + size] for i in range(0, len(s), size)]
        for b in blocks:
            self.rng.shuffle(b)
        return [b[j] for j in range(size) for b in blocks if j < len(b)]

    def _eval(self, t: str, inst: str, allowed: float | None, acc: dict) -> float:
        """Media sobre semillas del costo de `t` en `inst`; `allowed` = CPU total permitido entre semillas (capping)."""
        costs, spent_inst = [], 0.0
        for s in self.seeds:
            cap = None if allowed is None else allowed - spent_inst
            if cap is not None and cap <= 0:                        # ya supera al mejor: se corta sin ejecutar
                costs.append(self.o.penalty(t))
                acc["capped"] += 1
                continue
            c, sp, cp = self.o.run(t, inst, s, cap)
            costs.append(c)
            spent_inst += sp
            acc["cpu"] += sp
            acc["n"] += 1
            acc["capped"] += int(cp)
        return float(np.mean(costs))

    def run(self) -> RaceResult:
        alive, cost, step = list(self.trees), {t: [] for t in self.trees}, {}
        acc = dict(cpu=0.0, n=0, capped=0)
        for i, inst in enumerate(self.order()):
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
        mean_all = {t: float(np.mean(cost[t])) for t in self.trees}
        order = sorted(self.trees, key=lambda t: (0 if t in alive else 1, -step.get(t, 0), mean_all[t]))   # vivos, luego descartados tardios
        rk = pd.DataFrame(dict(tree=order, rank_race=range(1, len(order) + 1)))
        rk["step_eliminated"] = rk.tree.map(lambda t: step.get(t, -1))
        rk["mean_cost"] = rk.tree.map(mean_all)
        return RaceResult(rk, acc["cpu"], acc["n"], acc["capped"], order[0])


# --- Metricas y calibracion --------------------------------------------------------
def full_ranking(gt: pd.DataFrame, budgets: dict[str, float], tau: float) -> pd.DataFrame:
    """Costo PAR10, gap y CPU de la evaluacion completa por arbol, y su ranking R_full."""
    d = gt.copy()
    d["par10"] = [run_cost(r.cpu, r.gap, budgets[r.tree], tau, False) for r in d.itertuples()]
    g = d.groupby("tree").agg(cost_full=("par10", "mean"), gap_full=("gap", "mean"), cpu_full=("cpu", "sum")).reset_index()
    g["rank_full"] = g.cost_full.rank(method="average")
    return g


def evaluate_race(res: RaceResult, full: pd.DataFrame) -> dict:
    """Fidelidad (Spearman con IC bootstrap), ahorro de CPU de diseno y arrepentimiento del ganador frente a la referencia."""
    m = full.merge(res.ranking, on="tree")
    rho_fn = lambda a, b: float(stats.spearmanr(a, b).statistic)
    rho = rho_fn(m.rank_full, m.rank_race)
    lo, hi = bootstrap_ci(rho_fn, m.rank_full.to_numpy(), m.rank_race.to_numpy())
    w, best, cpu_full = m[m.tree == res.winner].iloc[0], m.cost_full.min(), float(full.cpu_full.sum())
    return dict(spearman=rho, spearman_lo=lo, spearman_hi=hi, cpu_race=res.cpu_design, cpu_full=cpu_full,
                saving=1 - res.cpu_design / cpu_full, winner=res.winner, winner_rank_full=float(w.rank_full),
                regret_pct=(w.cost_full - best) / best * 100, winner_gap=float(w.gap_full),
                best_gap=float(m.loc[m.cost_full.idxmin(), "gap_full"]), n_survivors=int((m.step_eliminated < 0).sum()),
                n_capped=res.n_capped, n_evals=res.n_evals)


def calibrate(gt, budgets, tau, strata, t_firsts=(4, 6, 8), alphas=(0.05, 0.10), reps: int = 5) -> pd.DataFrame:
    """Barrido de (t_first, alpha) con capping, y variantes solo-capping y solo-racing; promedia `reps` ordenes aleatorios."""
    full, oracle = full_ranking(gt, budgets, tau), ReplayOracle(gt, budgets, tau)
    trees, insts, seeds = sorted(gt.tree.unique()), sorted(gt.instance.unique()), sorted(gt.seed.unique())
    cfgs = [("racing+capping", f, a) for f in t_firsts for a in alphas] + [("capping", 0, 0.0)] + [("racing", f, a) for f in t_firsts for a in alphas]
    rows = []
    for mode, f, a in cfgs:
        rs = [evaluate_race(RaceEvaluator(oracle, trees, insts, seeds, t_first=f, alpha=a, rng_seed=r, capping=mode != "racing",
                                          racing=mode != "capping", strata=strata).run(), full) for r in range(reps)]
        d = pd.DataFrame(rs)
        rows.append(dict(mode=mode, t_first=f, alpha=a, **d.drop(columns="winner").mean().to_dict(), spearman_min=d.spearman.min(),
                         ok=bool(d.spearman.mean() >= SPEARMAN_MIN and d.saving.mean() >= SAVING_MIN)))
    return pd.DataFrame(rows)


# --- Validacion predictiva del modelo sustituto ------------------------------------
def predict_tree(opt: pd.DataFrame, tree: Node) -> tuple[float, float] | None:
    """(CPU, gap final) predichos componiendo las celdas de las tablas a lo largo de la cadena de estados; None si falta una celda."""
    state, cpu, gap = 0, 0.0, None
    for k, l in enumerate(tree.leaves()):
        b = 0.0 if k == 0 else l.budget
        row = opt[(opt.terminal == l.terminal) & np.isclose(opt.budget, b) & (opt.s_in == state)]
        if row.empty:
            return None
        cpu, gap, state = cpu + float(row.c.iloc[0]), float(row.g.iloc[0]), int(row.s_out.iloc[0])
    return cpu, gap


def validate_surrogate(pop: list[dict], gt: pd.DataFrame, opt: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compara CPU y gap predichos (tablas de entrenamiento) con los observados al ejecutar los arboles en validacion.

    Usa la prediccion del propio modelo (`pred_cost`, `pred_gap`) cuando la asignacion viene de el, y la cadena de celdas si no.
    Returns: (tabla por arbol, resumen con MAE, RMSE, sesgo y Spearman de CPU y de gap).
    """
    obs = gt.groupby("tree").agg(cpu_obs=("cpu", "mean"), gap_obs=("gap", "mean"))
    rows = []
    for p in pop:
        pr = (p["pred_cost"], p["pred_gap"]) if p.get("pred_cost") is not None else predict_tree(opt, Node.from_dict(p["tree"]))
        if pr is not None and p["id"] in obs.index:
            rows.append(dict(tree=p["id"], group=p["group"], cpu_pred=pr[0], gap_pred=pr[1], **obs.loc[p["id"]].to_dict()))
    t = pd.DataFrame(rows)
    out = {"n_trees": len(t)}
    for m in ("cpu", "gap"):
        e = t[f"{m}_pred"] - t[f"{m}_obs"]
        out |= {f"{m}_mae": float(e.abs().mean()), f"{m}_rmse": float(np.sqrt((e ** 2).mean())), f"{m}_bias": float(e.mean()),
                f"{m}_spearman": float(stats.spearmanr(t[f"{m}_pred"], t[f"{m}_obs"]).statistic) if len(t) > 2 else float("nan")}
    return t, out
