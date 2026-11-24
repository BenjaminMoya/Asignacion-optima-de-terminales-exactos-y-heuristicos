"""Etapa oe4: matriz de evaluacion en VALIDACION, calibracion de racing y capping y validacion predictiva del sustituto
(V9c 5.2, pasos 5 y 7; OE4; plan F5).

1. Poblacion: las N candidatas del modelo y `n_random` asignaciones aleatorias (solo para validar el sustituto).
2. Matriz: cada arbol x instancia de validacion x `exec_seeds` semillas (reanudable).
3. Calibracion: (t_first, alpha) con `design_seeds` replicas; criterio fijado antes: minimo CPU con regret medio <= delta.
   La configuracion elegida se congela en oe4/racing_config.json y la usa OE5 (H2).
4. Validacion predictiva: CPU y gap predichos (tablas de entrenamiento) frente a observados en validacion.
"""
from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd
from scipy import stats

from src.core.official import instances
from src.evaluation.population import entry, predict_tree, random_assignments, tree_from_rows
from src.evaluation.racing import calibrate
from src.evaluation.runner import evaluate
from src.generator.tree import Node
from src.pipeline.common import refs, setup_terminals, theta
from src.pipeline.core import Ctx

N_RANDOM = 10


def load_alloc(ctx: Ctx, dom: str) -> dict:
    return json.loads((ctx.cfg.out / "allocate" / f"allocation_{dom}.json").read_text(encoding="utf8"))


def candidate_pop(dom: str, alloc: dict) -> list[dict]:
    return [entry(f"{dom}-cand{i:02d}", "candidata", tree_from_rows(c["rows"]), dom, alloc["B"], pred_cpu=c["cpu_pred"],
                  pred_gap=100 * c["gap_pred"]) for i, c in enumerate(alloc["candidates"])]


def surrogate(pop: list[dict], gt: pd.DataFrame, opt: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    obs = gt.groupby("tree").agg(cpu_obs=("cpu", "mean"), gap_obs=("gap", "mean"))
    rows = []
    for p in pop:
        pr = (p["pred_cpu"], p["pred_gap"]) if p.get("pred_cpu") is not None else predict_tree(opt, Node.from_dict(p["tree"]))
        if pr is not None and p["id"] in obs.index:
            rows.append(dict(tree=p["id"], group=p["group"], cpu_pred=pr[0], gap_pred=pr[1], **obs.loc[p["id"]].to_dict()))
    t = pd.DataFrame(rows)
    out = {"n_trees": len(t)}
    for m in ("cpu", "gap"):
        e = t[f"{m}_pred"] - t[f"{m}_obs"]
        rho = stats.spearmanr(t[f"{m}_pred"], t[f"{m}_obs"]).statistic if len(t) > 2 and t[f"{m}_pred"].nunique() > 1 else np.nan
        out |= {f"{m}_mae": float(e.abs().mean()), f"{m}_rmse": float(np.sqrt((e ** 2).mean())), f"{m}_bias": float(e.mean()),
                f"{m}_spearman": float(rho)}
    return t, out


def run(ctx: Ctx) -> None:
    setup_terminals(ctx)
    o, cfg5 = ctx.cfg["oe4"], ctx.cfg["oe5"]
    r, th, factor = refs(ctx), theta(ctx), ctx.cfg["par_factor"]
    chosen, sur_rows = {}, []
    for dom in ("bpp", "pfsp"):
        alloc = load_alloc(ctx, dom)
        opt = pd.read_csv(ctx.cfg.out / "allocate" / f"options_{dom}.csv")
        pop = candidate_pop(dom, alloc) + random_assignments(dom, opt, th, alloc["L"], alloc["B"], N_RANDOM, random.Random(0),
                                                            "aleatoria_val")
        (ctx.cfg.path("oe4", f"population_{dom}.json")).write_text(json.dumps(pop, indent=1), encoding="utf8")
        val = instances(dom, "val", o["instances_per_class"])
        ctx.log(f"{dom}: {len(pop)} arboles x {len(val)} instancias de validacion x {o['exec_seeds']} semillas")
        gt = evaluate(ctx, pop, val, lambda p: range(o["exec_seeds"]), r, f"oe4/matrix_{dom}")
        gt.drop(columns=["cum", "gaps"]).to_parquet(ctx.cfg.path("oe4", f"matrix_{dom}.parquet"), index=False)
        ids = [p["id"] for p in pop if p["group"] == "candidata"]
        pb = {p["id"]: p["penalty_budget"] for p in pop}
        tau = ctx.cfg["tau_eval"][dom]
        strata = gt[gt.tree.isin(ids)].groupby("instance").gap.mean().to_dict()     # dificultad observada de la instancia
        ctx.log(f"{dom}: calibracion de racing + capping ({o['design_seeds']} replicas por configuracion)")
        cal, best, reps, curves, full = calibrate(gt, ids, pb, tau, factor, strata, o["t_first"], o["alpha"], o["design_seeds"],
                                                  o["top_k"], cfg5["delta_pp"], ctx.log)
        cal.assign(domain=dom).to_csv(ctx.cfg.path("oe4", f"calibration_{dom}.csv"), index=False)
        reps.assign(domain=dom).to_csv(ctx.cfg.path("oe4", f"replicates_{dom}.csv"), index=False)
        sel = (curves.t_first == best.t_first) & (curves.alpha == best.alpha)
        curves[sel].assign(domain=dom).to_csv(ctx.cfg.path("oe4", f"curves_{dom}.csv"), index=False)
        full.assign(domain=dom).to_csv(ctx.cfg.path("oe4", f"full_ranking_{dom}.csv"), index=False)
        chosen[dom] = dict(t_first=int(best.t_first), alpha=float(best.alpha))
        rs = reps[(reps.t_first == best.t_first) & (reps.alpha == best.alpha)]
        ctx.gate("oe4", f"regret_{dom}", bool(best.regret_pp <= cfg5["delta_pp"]), f"regret medio {best.regret_pp:.3f} pp "
                 f"(max {rs.regret_pp.max():.3f}; criterio <= {cfg5['delta_pp']} pp) con t_first={int(best.t_first)}, alpha={best.alpha}")
        ctx.gate("oe4", f"topk_{dom}", bool(best.topk > best.topk_chance), f"coincidencia top-{o['top_k']} {best.topk:.2f} "
                 f"frente a {best.topk_chance:.2f} por azar")
        ctx.gate("oe4", f"ahorro_{dom}", bool(best.saving >= 1 - cfg5["savings_threshold"]), f"ahorro de CPU de seleccion "
                 f"{best.saving:.1%} (meta >= {1 - cfg5['savings_threshold']:.0%})")
        ctx.gate("oe4", f"spearman_{dom}", None, f"rho de Spearman medio {best.spearman:.2f} (complementario; referencia 0,85)")
        t, s = surrogate(pop, gt, opt)
        t.assign(domain=dom).to_csv(ctx.cfg.path("oe4", f"surrogate_trees_{dom}.csv"), index=False)
        sur_rows.append(dict(domain=dom, **s))
        ctx.gate("oe4", f"sustituto_{dom}", None, f"CPU: MAE {s['cpu_mae']:.3f} s, sesgo {s['cpu_bias']:+.3f} s, rho "
                 f"{s['cpu_spearman']:.2f}; gap: MAE {s['gap_mae']:.2f} pp, sesgo {s['gap_bias']:+.2f} pp, rho {s['gap_spearman']:.2f}")
    pd.DataFrame(sur_rows).to_csv(ctx.cfg.path("oe4", "surrogate_summary.csv"), index=False)
    ctx.cfg.path("oe4", "racing_config.json").write_text(json.dumps(chosen, indent=1), encoding="utf8")
    ctx.log(f"configuracion de racing congelada: {chosen}")
