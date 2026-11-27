"""Etapa oe5: contrastes H1 y H2 sobre la particion de PRUEBA, de forma EXPLORATORIA (V9c 3.3 y 5.2, pasos 8 y 9).

H1: estrategias (optima, uniforme, aleatoria, todo_exacto, todo_heuristico) y referencias externas en prueba. La potencia
    se estima con las diferencias observadas al evaluar las mismas estrategias en validacion (Anexo D).
H2: las N candidatas se evaluan sobre ENTRENAMIENTO (matriz de diseno); cada replica s compara racing + capping (con la
    configuracion congelada en OE4) contra la evaluacion completa, y los arboles elegidos se miden en prueba.
GP tipado libre: linea base de la practica actual (referencia externa de H1 y curva de convergencia del diseno C1).
Descriptivo de la posicion: ganancia de gap por hoja y estado entrante de los arboles evaluados (sin inferencia).
"""
from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd

from src.core.official import instances, load_bks
from src.core.parallel import run_jobs
from src.evaluation.population import entry, gp_search, strategies
from src.evaluation.racing import full_ranking, replicate
from src.evaluation.runner import evaluate
from src.pipeline.common import refs, setup_terminals, theta
from src.pipeline.core import Ctx
from src.pipeline.oe4 import candidate_pop, load_alloc
from src.profiling.exporter import state_of_gap
from src.statistical.hypotheses import COMPARATORS, h1_tests, h2_tests, strategy_blocks
from src.statistical.stats_utils import power_noninferiority


def _gp_job(j):
    dom, insts, rf, B, pop, gens, seed = j
    tree, log = gp_search(dom, insts, rf, B, pop, gens, seed)
    return dict(seed=seed, tree=tree.to_dict(), log=log)


def _seeds(n):
    return lambda p: p.get("seeds", range(n))


def position_profile(gt: pd.DataFrame, cuts, zt) -> pd.DataFrame:
    """Ganancia de gap por hoja y estado entrante (descriptivo de la posicion, V9c 3.2)."""
    rows = []
    for r in gt.itertuples():
        gaps, cum = list(r.gaps), [0.0] + list(r.cum)
        for k in range(1, len(gaps)):
            rows.append(dict(tree=r.tree, leaf=k + 1, state_in=state_of_gap(gaps[k - 1], cuts, zt), gain_pp=gaps[k - 1] - gaps[k],
                             cpu=cum[k + 1] - cum[k]))
    d = pd.DataFrame(rows)
    return d.groupby(["leaf", "state_in"]).agg(gain_pp=("gain_pp", "mean"), cpu=("cpu", "mean"), n=("gain_pp", "size")).reset_index()


def run(ctx: Ctx) -> None:
    setup_terminals(ctx)
    o5, o4 = ctx.cfg["oe5"], ctx.cfg["oe4"]
    r, th, factor = refs(ctx), theta(ctx), ctx.cfg["par_factor"]
    perm_kw = dict(exact_max_n=o5["perm_exact_max_n"], n_mc=o5["perm_mc"])
    racing_cfg = json.loads((ctx.cfg.out / "oe4" / "racing_config.json").read_text())
    summary = {}
    for dom in ("bpp", "pfsp"):
        alloc = load_alloc(ctx, dom)
        opt = pd.read_csv(ctx.cfg.out / "allocate" / f"options_{dom}.csv")
        L, B, tau = alloc["L"], alloc["B"], ctx.cfg["tau_eval"][dom]
        train, val = instances(dom, "train", o4["instances_per_class"]), instances(dom, "val", o4["instances_per_class"])
        test = instances(dom, o5["partition"], o5["instances_per_class"])
        # --- GP tipado libre (linea base): una busqueda por semilla, en paralelo
        g = o5["gp"]
        sub = train[:g["fitness_instances"]]
        ctx.log(f"{dom}: GP libre, {g['seeds']} semillas (poblacion {g['pop']}, {g['gens']} generaciones, {len(sub)} instancias)")
        gp = run_jobs(_gp_job, [(dom, sub, r, B, g["pop"], g["gens"], s) for s in range(g["seeds"])],
                      lambda j: f"gp|{j[-1]}", ctx.cfg["run"]["workers"], ctx.clock_cfg(), ctx.cfg.path("oe5", f"gp_{dom}.jsonl"),
                      ctx.cfg["clock"]["canary_tol"], ctx.log)
        pd.DataFrame([dict(seed=x["seed"], **e) for x in gp for e in x["log"]]).to_csv(ctx.cfg.path("oe5", f"gp_log_{dom}.csv"), index=False)
        from src.generator.tree import Node
        gp_tree = Node.from_dict(gp[0]["tree"])
        # --- H1
        pop, coincide = strategies(dom, opt, th, L, B, alloc["eps_main"], alloc["lam"], o5["seeds"], random.Random(0))
        pop.append(entry(f"{dom}-gp_libre", "gp_libre", gp_tree, dom, B))
        ctx.cfg.path("oe5", f"h1_population_{dom}.json").write_text(json.dumps(pop, indent=1), encoding="utf8")
        gof, pb = {p["id"]: p["group"] for p in pop}, {p["id"]: p["penalty_budget"] for p in pop}
        ctx.log(f"{dom}: H1 en validacion (potencia) y en prueba; coincidencias con la optima: {coincide or 'ninguna'}")
        gv = evaluate(ctx, pop, val, _seeds(o4["exec_seeds"]), r, f"oe5/h1_val_{dom}")
        bv = strategy_blocks(gv, gof, pb, tau, factor)
        gt = evaluate(ctx, pop, test, _seeds(o5["seeds"]), r, f"oe5/h1_test_{dom}")
        gt.drop(columns=["cum", "gaps"]).to_parquet(ctx.cfg.path("oe5", f"h1_runs_{dom}.parquet"), index=False)
        blocks = strategy_blocks(gt, gof, pb, tau, factor)
        klass = {i.name: i.klass for i in test}
        blocks.assign(klass=blocks.instance.map(klass)).to_csv(ctx.cfg.path("oe5", f"h1_blocks_{dom}.csv"), index=False)
        # D41: margen de costo = fraccion de B (convencion, fijada antes de generar la prueba) y familia COMPARATORS
        dc, dcs = o5["delta_cost_frac"] * B, [x * B for x in o5["delta_cost_sensitivity"]]
        h1_kw = dict(delta_cost=dc, sens_cost=dcs, comparators=COMPARATORS)
        h1 = h1_tests(blocks, coincide, o5["delta_pp"], o5["alpha"], o5["delta_sensitivity"], perm_kw, o5["bca_boot"], **h1_kw)
        h1["tests"].assign(domain=dom).to_csv(ctx.cfg.path("oe5", f"h1_tests_{dom}.csv"), index=False)
        h1["means"].to_csv(ctx.cfg.path("oe5", f"h1_means_{dom}.csv"))
        if dom == "pfsp":            # D35: sensibilidad con la cota inferior de Taillard como referencia del gap
            lb = load_bks(ctx.cfg.out / "bks").set_index("name").lower.astype(float)
            g_lb = gt.assign(gap=100 * (gt.cost - gt.instance.map(lb)) / gt.instance.map(lb))
            h1lb = h1_tests(strategy_blocks(g_lb, gof, pb, tau, factor), coincide, o5["delta_pp"], o5["alpha"], o5["delta_sensitivity"],
                            perm_kw, o5["bca_boot"], **h1_kw)["tests"]
            h1lb.assign(domain=dom, reference="cota inferior").to_csv(ctx.cfg.path("oe5", f"h1_tests_lb_{dom}.csv"), index=False)
            ctx.gate("oe5", "h1_pfsp_sensibilidad_cota_inferior", None, "; ".join(
                f"{x.alt}: {x.conclusion_h1}" for x in h1lb.itertuples() if x.evaluable))
        # anytime por estrategia (C3) y descriptivo de la posicion
        anyt = gt[["tree", "instance", "seed", "cum", "gaps"]].assign(group=gt.tree.map(gof))
        anyt.to_json(ctx.cfg.path("oe5", f"anytime_{dom}.json"), orient="records")
        from src.pipeline.common import cuts as _cuts
        cu, zt = _cuts(ctx)
        position_profile(gt, cu, zt).assign(domain=dom).to_csv(ctx.cfg.path("oe5", f"position_{dom}.csv"), index=False)
        # potencia (Anexo D, D40): diferencias de calidad observadas en validacion, n de prueba, Holm sobre la familia.
        # `power`: diferencia verdadera nula (criterio declarado, conservador); `power_obs`: en el efecto medio observado en
        # validacion (informativa)
        wv = bv.pivot(index="instance", columns="group", values="gap")
        comps = [j for j in COMPARATORS if j in wv and "optima" in wv and j not in coincide]
        pw = [dict(domain=dom, alt=j, n_test=len(test), m_family=len(comps), mean_E_val=float((wv["optima"] - wv[j]).mean()),
                   sd_E=float((wv["optima"] - wv[j]).std(ddof=1)),
                   power=power_noninferiority((wv["optima"] - wv[j]).to_numpy(), len(test), o5["delta_pp"], o5["alpha"], len(comps),
                                              o5["power_sims"]),
                   power_obs=power_noninferiority((wv["optima"] - wv[j]).to_numpy(), len(test), o5["delta_pp"], o5["alpha"], len(comps),
                                                  o5["power_sims"], shift=float((wv["optima"] - wv[j]).mean())))
              for j in comps]
        pd.DataFrame(pw).to_csv(ctx.cfg.path("oe5", f"power_{dom}.csv"), index=False)
        # --- H2: diseno sobre entrenamiento, calidad de los elegidos en prueba
        cands = candidate_pop(dom, alloc)
        ids, pbc = [p["id"] for p in cands], {p["id"]: p["penalty_budget"] for p in cands}
        ctx.log(f"{dom}: H2, matriz de diseno ({len(cands)} candidatas x {len(train)} instancias de entrenamiento x "
                f"{o4['exec_seeds']} semillas)")
        gd = evaluate(ctx, cands, train, lambda p: range(o4["exec_seeds"]), r, f"oe5/design_{dom}")
        full = full_ranking(gd, pbc)
        # referencias de la curva C1b: integral primal media en las MISMAS instancias de aptitud de GP
        from src.evaluation.racing import with_integral
        gi = with_integral(gd[gd.instance.isin([i.name for i in sub])], pbc).groupby("tree").pint.mean()
        ctx.cfg.path("oe5", f"gp_refs_{dom}.json").write_text(json.dumps({
            "optima del modelo": float(gi[ids[0]]), "mejor candidata (evaluacion completa)": float(gi.min())}), encoding="utf8")
        strata = gd.groupby("instance").gap.mean().to_dict()
        calib = float(pd.read_parquet(ctx.cfg.out / "oe4" / f"matrix_{dom}.parquet").query("tree in @ids").cpu.sum())
        rc = racing_cfg[dom]
        # H2 usa `design_seeds` replicas; las curvas C1 y C2 usan `curves.design_replicas` (D28): las primeras coinciden
        reps, curves = [], []
        for s in range(max(o4["design_seeds"], ctx.cfg["curves"]["design_replicas"])):
            x, c = replicate(gd, ids, pbc, strata, rc["t_first"], rc["alpha"], s, o4["top_k"], full)
            if s < o4["design_seeds"]:
                reps.append(x)
            curves.append(c)
        design = pd.DataFrame(reps)
        design["calib_share"] = calib / len(design)
        design["ratio"] = (design.cpu_race + design.calib_share) / design.cpu_full
        chosen = sorted(set(design.winner) | set(design.best_full))
        ev = evaluate(ctx, [p for p in cands if p["id"] in chosen], test, lambda p: range(o4["exec_seeds"]), r,
                      f"oe5/h2_test_{dom}")
        tg = ev.groupby("tree").gap.mean()
        design["regret_test_pp"] = [tg[w] - tg[b] for w, b in zip(design.winner, design.best_full)]
        design.assign(domain=dom).to_csv(ctx.cfg.path("oe5", f"h2_design_{dom}.csv"), index=False)
        pd.concat(curves).assign(domain=dom).to_csv(ctx.cfg.path("oe5", f"h2_curves_{dom}.csv"), index=False)
        h2 = h2_tests(design, o5["delta_pp"], o5["alpha"], o5["savings_threshold"], o5["savings_sensitivity"], perm_kw, o5["bca_boot"])
        pd.DataFrame([h2]).assign(domain=dom).to_csv(ctx.cfg.path("oe5", f"h2_tests_{dom}.csv"), index=False)
        # N_eq: inversion inicial (perfilado + optimizacion) / ahorro por diseno
        prof = pd.read_parquet(ctx.cfg.out / "profile" / "runs.parquet")
        c_prof = float(prof[prof.domain == dom].cpu_time.sum())
        saving = float((design.cpu_full - design.cpu_race).mean())
        n_eq = (c_prof / saving) if saving > 0 else float("nan")
        summary[dom] = dict(h1=h1["tests"].to_dict("records"), h2=h2, coincide=coincide, c_profile=c_prof, saving_per_design=saving,
                            n_eq=n_eq, friedman=h1["friedman"])
        for t in h1["tests"].itertuples():
            pi = f"; integral primal Holm {t.p_integral_holm:.4f}" if t.type == "compromiso" else ""
            # D41: la compuerta es la prueba PRIMARIA (no inferioridad en costo y calidad); la clasificacion D31 es secundaria
            ctx.gate("oe5", f"h1_{dom}_{t.alt}", None if not t.evaluable else bool(t.h1_sostenida),
                     t.note if not t.evaluable else f"{t.conclusion_h1}: p_costo_ni {t.p_cost_ni:.4f} (margen {t.delta_cost:.3f} s), "
                     f"p_calidad {t.p_quality:.4f}, p_j_ni {t.p_j_ni:.4f}, Holm_ni {t.p_holm_ni:.4f}; secundaria (D31): {t.type}, "
                     f"Holm superioridad {t.p_holm:.4f}{pi}; media D {t.mean_D:.3f} s, media E {t.mean_E:.3f} pp")
        ctx.gate("oe5", f"h2_{dom}", bool(h2["p"] < o5["alpha"]), f"razon media {h2['mean_ratio']:.3f} (ahorro {h2['saving']:.1%}), "
                 f"p_ahorro {h2['p_saving']:.4f}; regret medio {h2['mean_regret_pp']:.3f} pp, p_calidad {h2['p_quality']:.4f}; "
                 f"p {h2['p']:.4f} ({h2['conclusion']})")
        for x in pw:
            ctx.gate("oe5", f"potencia_{dom}_{x['alt']}", bool(x["power"] >= 0.80), f"potencia simulada {x['power']:.2f} con n = "
                     f"{x['n_test']} (Holm de {x['m_family']}; diferencia verdadera nula; criterio 0,80); en el efecto observado en "
                     f"validacion ({x['mean_E_val']:+.2f} pp): {x['power_obs']:.2f} (informativa)")
        ctx.gate("oe5", f"n_eq_{dom}", None, f"perfilado {c_prof:.0f} s de CPU; ahorro por diseno {saving:.1f} s; N_eq = {n_eq:.1f}")
    ctx.cfg.path("oe5", "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf8")
