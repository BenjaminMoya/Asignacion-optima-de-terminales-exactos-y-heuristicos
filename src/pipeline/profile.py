"""Etapa profile: tablas de perfilado por estado sobre ENTRENAMIENTO (V9c 5.2, paso 3; plan F3).

Salidas en results/<perfil>/profile/: runs.parquet (corridas anotadas), cells.csv (celdas con precision), confusion.csv,
state_gap.csv (gap medio de las soluciones entrantes por estado: gap del terminal vacio), precision_curve.csv (C4).
"""
from __future__ import annotations

import pandas as pd

from src.analysis.benchmark import job_key, profile_job, profile_jobs
from src.core.official import instances
from src.core.parallel import run_jobs
from src.pipeline.common import cuts, pools_for, refs, setup_terminals, theta
from src.pipeline.core import Ctx
from src.profiling.exporter import build_cells, precision_curve, precision_flags


def run(ctx: Ctx) -> None:
    p, c = ctx.cfg["profiling"], ctx.cfg["censoring"]
    tuned = setup_terminals(ctx)
    ctx.log(f"parametros de los exactos (piloto): {tuned}")
    r, (cu, zt), th = refs(ctx), cuts(ctx), theta(ctx)
    raws, sg = [], []
    for dom in ("bpp", "pfsp"):
        insts = instances(dom, "train", p["instances_per_class"])
        pools = pools_for(ctx, insts, "profile")
        for i in insts:
            for s, x in pools[i.name].items():
                sg.append(dict(domain=dom, klass=i.klass, instance=i.name, state=s, gap_in=x["gap"]))
        reach = {s: sum(s in pools[i.name] for i in insts) for s in (1, 2, 3)}
        ctx.log(f"{dom}: {len(insts)} instancias de entrenamiento; instancias con solucion entrante por estado {reach}")
        jobs = profile_jobs(insts, r, pools, th, range(p["seeds"]))
        ctx.log(f"{dom}: {len(jobs)} corridas de perfilado")
        raws.append(pd.DataFrame(run_jobs(profile_job, jobs, job_key, ctx.cfg["run"]["workers"], ctx.clock_cfg(),
                                          ctx.cfg.path("profile", f"runs_{dom}.jsonl"), ctx.cfg["clock"]["canary_tol"], ctx.log)))
    raw = pd.concat(raws, ignore_index=True)
    cells, conf, runs = build_cells(raw, cu, zt, ctx.cfg["par_factor"])
    cells = precision_flags(cells, p["precision_halfwidth_max"], ctx.cfg["oe5"]["delta_pp"] / 10)
    runs.to_parquet(ctx.cfg.path("profile", "runs.parquet"), index=False)
    cells.to_csv(ctx.cfg.path("profile", "cells.csv"), index=False)
    conf.to_csv(ctx.cfg.path("profile", "confusion.csv"))
    sgd = pd.DataFrame(sg)
    sgd.to_csv(ctx.cfg.path("profile", "pool_states.csv"), index=False)
    sgd.groupby(["domain", "klass", "state"]).gap_in.mean().rename("g_state").reset_index().to_csv(
        ctx.cfg.path("profile", "state_gap.csv"), index=False)
    precision_curve(runs, p["seeds"]).to_csv(ctx.cfg.path("profile", "precision_curve.csv"), index=False)
    lo, hi = c["target"]
    for dom, g in cells.groupby("domain"):
        imp = g[g.role == "improver"]
        ex = imp[(imp.kind == "E") & (imp.overrun_rate <= 0.5)]      # celdas utilizables por el modelo
        ctx.gate("profile", f"precision_{dom}", None, f"{g.ok_precision.mean():.0%} de las celdas con semiamplitud IC95 % <= "
                 f"{p['precision_halfwidth_max']:.0%} (CPU {g.ok_cpu.mean():.0%}, gap {g.ok_gap.mean():.0%})")
        m = float((ex.censored_rate * ex.n).sum() / max(ex.n.sum(), 1))
        eff = imp[imp.overrun_rate <= 0.5].groupby("terminal").budget.min().round(3).to_dict()
        ctx.gate("profile", f"presupuesto_minimo_{dom}", None, f"presupuesto minimo que cada terminal respeta: {eff}")
        ctx.gate("profile", f"censura_exactos_{dom}", bool(lo <= m <= hi), f"censura media de los exactos en entrenamiento {m:.0%}")
        ctx.gate("profile", f"consistencia_tau_{dom}", None, f"kappa medio {imp.kappa.mean():.2f}; E_trans medio {imp.e_trans.mean():.2f} pp; "
                 f"sobrepaso del presupuesto {imp.overrun_rate.mean():.1%}")
        neg = runs[(runs.domain == dom) & (runs.gap_signed < -1e-9)]
        if len(neg):
            ctx.gate("profile", f"supera_referencia_{dom}", None, f"{len(neg)} corridas con costo menor que la referencia "
                     f"({neg.instance.nunique()} instancias): la referencia no era optima; gap recortado en 0")
