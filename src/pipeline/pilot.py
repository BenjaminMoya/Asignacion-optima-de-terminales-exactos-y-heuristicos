"""Etapa pilot: piloto de censura de los terminales exactos sobre VALIDACION (V9c 5.2, paso 3; plan F2.3).

Para cada exacto se barre el tamano del subproblema (m contenedores en BPP, ventana de trabajos en PFSP) y se mide la
censura estricta (timeout sin exito, Anexo B.2) por celda (presupuesto, estado entrante). Se elige el valor con mas
celdas dentro de la banda objetivo [30 %, 70 %] y, a igualdad, con censura media mas cercana a 50 %. El rango de
presupuestos no se toca de forma automatica: si ningun valor entra en la banda, la compuerta queda no cumplida.
"""
from __future__ import annotations

import pandas as pd
import yaml

from src.analysis.benchmark import job_key, profile_job, profile_jobs
from src.core.official import instances
from src.core.parallel import run_jobs
from src.pipeline.common import cuts, pools_for, refs, setup_terminals, theta
from src.pipeline.core import Ctx
from src.profiling.exporter import annotate_runs


def run(ctx: Ctx) -> None:
    c, p = ctx.cfg["censoring"], ctx.cfg["censoring"]["pilot"]
    lo, hi = c["target"]
    th = theta(ctx)
    budgets = [th[i] for i in p["budgets_idx"] if i < len(th)]
    r, (cu, zt) = refs(ctx), cuts(ctx)
    tuned, rows = {}, []
    for dom, grid in p["grid"].items():
        insts = instances(dom, "val", p["instances_per_class"])
        pools = pools_for(ctx, insts, "pilot")
        for term, spec in grid.items():
            (param, values), = spec.items()
            for v in values:
                setup_terminals(ctx, {dom: {term: {param: v}}})
                jobs = profile_jobs(insts, r, pools, budgets, range(p["seeds"]), [term])
                ctx.log(f"{dom}/{term} {param}={v}: {len(jobs)} corridas")
                out = run_jobs(profile_job, jobs, lambda j, v=v: f"{param}={v}|{job_key(j)}", ctx.cfg["run"]["workers"],
                               ctx.clock_cfg(), ctx.cfg.path("pilot", f"runs_{dom}_{term}.jsonl"), ctx.cfg["clock"]["canary_tol"], ctx.log)
                d = annotate_runs(pd.DataFrame(out), cu, zt, ctx.cfg["par_factor"])
                cell = d.groupby(["budget", "state_in"]).agg(censored=("censored", "mean"), timeout=("timeout", "mean"),
                                                            success=("success", "mean"), overrun=("overrun", "mean")).reset_index()
                rows.append(cell.assign(domain=dom, terminal=term, param=param, value=v))
    pc = pd.concat(rows, ignore_index=True)
    pc["usable"] = pc.overrun <= 0.5          # celdas que el modelo puede usar (el terminal respeta el presupuesto)
    pc["in_band"] = pc.censored.between(lo, hi)
    pc.loc[~pc.usable, "in_band"] = False
    pc.to_csv(ctx.cfg.path("pilot", "pilot_censoring.csv"), index=False)
    u = pc[pc.usable]
    summ = u.groupby(["domain", "terminal", "param", "value"]).agg(frac_in_band=("in_band", "mean"), censored_mean=("censored", "mean"),
                                                                   usable_cells=("usable", "size")).reset_index()
    summ = summ.merge(pc.groupby(["domain", "terminal", "param", "value"]).overrun.mean().rename("overrun_mean").reset_index())
    summ["dist"] = (summ.censored_mean - 0.5).abs()
    summ.to_csv(ctx.cfg.path("pilot", "pilot_summary.csv"), index=False)
    for (dom, term), g in summ.groupby(["domain", "terminal"]):
        best = g.sort_values(["frac_in_band", "dist"], ascending=[False, True]).iloc[0]
        tuned.setdefault(dom, {})[term] = {str(best.param): int(best.value)}
        ctx.log(f"  {dom}/{term}: {best.param}={int(best.value)} (celdas en banda {best.frac_in_band:.0%}, censura media "
                f"{best.censored_mean:.0%} en {int(best.usable_cells)} celdas utilizables; corridas que exceden el presupuesto "
                f"{best.overrun_mean:.1%})")
    ctx.cfg.path("pilot", "terminals_tuned.yaml").write_text(yaml.safe_dump(tuned), encoding="utf8")
    for dom in tuned:
        sel = pd.concat([u[(u.domain == dom) & (u.terminal == t) & (u.value == list(v.values())[0])] for t, v in tuned[dom].items()])
        m = sel.censored.mean()
        ctx.gate("pilot", f"censura_{dom}", bool(lo <= m <= hi), f"censura media de los exactos {m:.0%} (banda {lo:.0%}-{hi:.0%}); "
                 f"{sel.in_band.mean():.0%} de las celdas en banda; parametros {tuned[dom]}")
