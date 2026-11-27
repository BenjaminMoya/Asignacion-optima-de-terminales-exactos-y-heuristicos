"""Etapa report: figuras, compuertas de suavidad de las curvas, REPORT.md y summary.json (plan F6 y F7).

Se puede regenerar en cualquier momento con `python run.py --report-only`: solo lee results/<perfil>/.
"""
from __future__ import annotations

import json

import pandas as pd

from src.analysis import plots
from src.pipeline.core import Ctx


def _read(ctx, *parts, **kw):
    p = ctx.cfg.out.joinpath(*parts)
    if not p.exists():
        return None
    return pd.read_csv(p, **kw) if p.suffix == ".csv" else pd.read_parquet(p) if p.suffix == ".parquet" else json.loads(p.read_text(encoding="utf8"))


def _md(df: pd.DataFrame, nd: int = 3) -> str:
    return df.round(nd).to_markdown(index=False) if df is not None and len(df) else "(sin datos)"


def _by_class(b: pd.DataFrame | None) -> pd.DataFrame | None:
    if b is None or "klass" not in b:
        return None
    m = b.groupby(["klass", "group"])[["cpu", "gap"]].mean()
    return (m.cpu.round(3).astype(str) + " / " + m.gap.round(2).astype(str)).unstack("group").reset_index()


def run(ctx: Ctx) -> None:
    out, cv = ctx.cfg.out / "figures", ctx.cfg["curves"]
    o5 = ctx.cfg["oe5"]
    figs, qual, md = {}, {}, []
    env = ctx.env()
    doms = ("bpp", "pfsp")
    # --- figuras
    cells = _read(ctx, "profile", "cells.csv")
    if cells is not None:
        figs["F01"] = plots.fig_profiles(cells, out)
        figs["F02"] = plots.fig_censoring(cells, ctx.cfg["censoring"]["target"], out)
        figs["F03"] = plots.fig_confusion(pd.read_csv(ctx.cfg.out / "profile" / "confusion.csv", index_col=[0, 1]), out)
        pc = _read(ctx, "profile", "precision_curve.csv")
        figs["C4"], q = plots.c4_precision(pc, ctx.cfg["profiling"]["precision_halfwidth_max"], cv, out)
        qual |= q
    fronts = {d: _read(ctx, "allocate", f"frontier_{d}.csv") for d in doms}
    if all(f is not None for f in fronts.values()):
        figs["F04"] = plots.fig_pareto(fronts, out)
        figs["C5"], q = plots.c5_solver({d: _read(ctx, "allocate", f"solver_trace_{d}.csv") for d in doms},
                                        {d: _read(ctx, "allocate", f"solver_runs_{d}.csv") for d in doms}, cv, out)
        qual |= q
    cals = {d: _read(ctx, "oe4", f"calibration_{d}.csv") for d in doms}
    if all(c is not None for c in cals.values()):
        figs["F05"] = plots.fig_calibration(cals, out)
        figs["F06"] = plots.fig_surrogate(pd.concat([_read(ctx, "oe4", f"surrogate_trees_{d}.csv") for d in doms]), out)
    h1t = {d: _read(ctx, "oe5", f"h1_tests_{d}.csv") for d in doms}
    if all(t is not None for t in h1t.values()):
        figs["F07"] = plots.fig_h1({d: _read(ctx, "oe5", f"h1_blocks_{d}.csv") for d in doms}, h1t, o5["delta_pp"], out)
        designs = {d: _read(ctx, "oe5", f"h2_design_{d}.csv") for d in doms}
        figs["F08"] = plots.fig_h2(designs, o5["savings_threshold"], o5["delta_pp"], out)
        curves = {d: _read(ctx, "oe5", f"h2_curves_{d}.csv") for d in doms}
        figs["C1"], q = plots.c1_design(curves, cv, out)
        qual |= q
        figs["C2"], q = plots.c2_racing(curves, cv, out)
        qual |= q
        gp = {d: _read(ctx, "oe5", f"gp_log_{d}.csv") for d in doms}
        refl = {}
        for d in doms:
            gr = _read(ctx, "oe5", f"gp_refs_{d}.json") or {}
            refl[d] = [(k, v, c) for (k, v), c in zip(gr.items(), (plots.C["black"], plots.C["green"]))]
        figs["C1b"], q = plots.c1b_gp(gp, refl, cv, out)
        qual |= q
        anyt = {d: pd.read_json(ctx.cfg.out / "oe5" / f"anytime_{d}.json") for d in doms}
        figs["C3"], q = plots.c3_anytime(anyt, cv, out)
        qual |= q
    for k, v in qual.items():
        if k.startswith(("C1_", "C1b", "C2", "C3", "C4")):
            # C4 es informativa (D29): su eje son semillas discretas y su forma la fija t_(n-1)/raiz(n), no un proceso de busqueda
            ctx.gate("report", f"suavidad_{k}", None if k.startswith("C4") else v["ok"],
                     f"{v['n_distinct']} valores distintos; salto maximo {v['max_step_frac']:.1%} del rango")
    # D30: fraccion de corridas marcadas por el canario en cada etapa
    for f in sorted(ctx.cfg.out.rglob("*.flags.json")):
        x = json.loads(f.read_text(encoding="utf8"))
        frac = x["flagged"] / max(x["n"], 1)
        ctx.gate("report", f"canario_{f.parent.name}_{f.name.split('.')[0]}", bool(frac <= ctx.cfg["canary_flag_max"]),
                 f"{x['flagged']}/{x['n']} corridas marcadas tras repetir ({frac:.1%}; maximo {ctx.cfg['canary_flag_max']:.0%})")
    # --- informe
    g = ctx.gates()
    md += [f"# Informe de experimentacion (perfil `{ctx.cfg.profile}`, configuracion `{ctx.cfg.hash[:10]}`)", ""]
    if ctx.cfg.profile == "quick":
        md += ["> **Perfil de humo: estos resultados NO son experimentales.** Solo validan que el flujo corre de punta a punta.", ""]
    md += ["> **Prueba con instancias nuevas (D34, D35, D40).** Ninguna instancia de ESTE conjunto de prueba influyo en las "
           "decisiones de diseno. Si, en cambio, el diseno de H1 (no inferioridad con margen de costo, familia de comparadores) "
           "y el tamano de la prueba se decidieron tras observar la corrida 2 sobre otro conjunto de prueba, ya descartado "
           "(D38-D43); eso se declara como ajuste posterior. El protocolo se congelo por escrito antes de generar estas "
           "instancias, pero no se registro en un servicio externo con sello de fecha: los p-valores se informan como "
           "evaluacion sobre datos no vistos, no como contraste confirmatorio preregistrado.", "",
           f"Reloj: modo `{env['clock_mode']}` (desviacion maxima de calibracion {env['calibration_worst_dev']:.2%}); "
           f"b_min = {1e3 * env['b_min']:.1f} ms; {len(env['theta'])} niveles de presupuesto; commit `{env['versions'].get('git_commit', '?')[:10]}`.", "",
           "## Compuertas de aceptacion", "",
           pd.DataFrame([dict(etapa=x["stage"], compuerta=x["name"], estado={True: "cumplida", False: "NO cumplida", None: "informativa"}[x["ok"]],
                              detalle=x["detail"]) for x in g.values()]).to_markdown(index=False), ""]
    bks = [_read(ctx, "bks", f"bks_{d}.csv") for d in doms]
    if all(b is not None for b in bks):
        md += ["## Referencias del gap", "", pd.concat([b.assign(domain=d) for b, d in zip(bks, doms)]).groupby("domain").agg(
            instancias=("name", "size"), probadas=("proved", "sum")).reset_index().to_markdown(index=False), ""]
    if cells is not None:
        imp = cells[cells.role == "improver"]
        md += ["## Perfilado (entrenamiento)", "", _md(imp.groupby(["domain", "state_in"]).agg(
            celdas=("n", "size"), kappa=("kappa", "mean"), e_trans_pp=("e_trans", "mean"), exito=("success_rate", "mean"),
            censura=("censored_rate", "mean"), precision_ok=("ok_precision", "mean")).reset_index()), "",
            f"![F01](figures/{figs['F01']})", f"![F02](figures/{figs['F02']})", f"![F03](figures/{figs['F03']})",
            f"![C4](figures/{figs['C4']})", ""]
    for d in doms:
        a = _read(ctx, "allocate", f"allocation_{d}.json")
        if a:
            opt = " | ".join(f"{t}@{b:g}" for t, b in a["optimal"]["signature"])
            md += [f"## Asignacion: {d.upper()}", "", f"Arbol de {a['L']} hojas, B = {a['B']} s, lambda = {a['lam']:.4g}, "
                   f"epsilon principal = {100 * a['eps_main']:.3f} %. Asignacion optima: `{opt}` (CPU predicha "
                   f"{a['optimal']['cpu_pred']:.3f} s, gap predicho {100 * a['optimal']['gap_pred']:.3f} %).", "",
                   _md(_read(ctx, "allocate", f"frontier_{d}.csv")[["eps", "cpu_pred", "gap_final", "slack", "signature"]]), ""]
    if "F04" in figs:
        md += [f"![F04](figures/{figs['F04']})", f"![C5](figures/{figs['C5']})", ""]
    if "F05" in figs:
        md += ["## OE4: racing + capping (validacion)", "", _md(pd.concat([c.assign(domain=d) for d, c in cals.items()])), "",
               "Validacion predictiva del sustituto:", "", _md(_read(ctx, "oe4", "surrogate_summary.csv")), "",
               f"![F05](figures/{figs['F05']})", f"![F06](figures/{figs['F06']})", ""]
    if "F07" in figs:
        md += ["## OE5: H1 (asignacion, prueba)", ""]
        for d in doms:
            t = h1t[d]
            # primarias (D41): no inferioridad en costo y calidad; secundarias: superioridad y clasificacion D31
            cols = [c for c in ["alt", "evaluable", "n", "mean_D", "D_ci_lo", "D_ci_hi", "delta_cost", "p_cost_ni", "p_cost_ni_wilcoxon",
                                "mean_E", "E_upper95", "p_quality", "p_quality_t", "frac_E_zero", "p_j_ni", "p_holm_ni", "conclusion_h1",
                                "type", "rank_biserial", "p_cost", "p_cost_wilcoxon", "p_cost_par", "frac_par_ties", "p_cost_integral",
                                "p_j", "p_holm", "p_integral_holm", "conclusion", "note"] if c in t]
            md += [f"### {d.upper()}", "", _md(t[cols], 4), "", "Potencia (validacion):", "", _md(_read(ctx, "oe5", f"power_{d}.csv")), "",
                   "Medias por estrategia (CPU en s, gap en %, PAR en s, integral primal en %):", "", _md(_read(ctx, "oe5", f"h1_means_{d}.csv")), "",
                   "Por clase de tamano (descriptivo, D33; CPU en s / gap en %):", "", _md(_by_class(_read(ctx, "oe5", f"h1_blocks_{d}.csv"))), ""]
        md += [f"![F07](figures/{figs['F07']})", f"![C3](figures/{figs['C3']})", "", "## OE5: H2 (evaluacion)", "",
               _md(pd.concat([_read(ctx, "oe5", f"h2_tests_{d}.csv") for d in doms]), 4), "",
               f"![F08](figures/{figs['F08']})", f"![C1](figures/{figs['C1']})", f"![C1b](figures/{figs['C1b']})",
               f"![C2](figures/{figs['C2']})", "", "## Descriptivo de la posicion (sin inferencia)", ""]
        md += [_md(pd.concat([_read(ctx, "oe5", f"position_{d}.csv") for d in doms]))]
    (ctx.cfg.out / "REPORT.md").write_text("\n".join(md), encoding="utf8")
    summary = dict(profile=ctx.cfg.profile, config_hash=ctx.cfg.hash, env=dict(clock=env["clock_mode"], b_min=env["b_min"]),
                   gates=g, curves=qual, oe5=_read(ctx, "oe5", "summary.json"), figures=figs)
    (ctx.cfg.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf8")
    ctx.log(f"informe en {ctx.cfg.out / 'REPORT.md'}")
