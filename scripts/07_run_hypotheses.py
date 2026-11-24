"""OE5 (V8): contrastes H1 y H1b (asignacion), H2 (orden de composicion), H3 y H3b (evaluacion) y potencia de la no inferioridad.

    python scripts/07_run_hypotheses.py --quick --partition val     # humo
    python scripts/07_run_hypotheses.py --full --partition val      # POTENCIA y plan de analisis sobre validacion (antes de congelar)
    python scripts/07_run_hypotheses.py --full --partition test     # CONFIRMATORIO (solo despues de fijar el protocolo)

Las estrategias, plantillas y candidatas salen de las tablas de ENTRENAMIENTO; se evaluan sobre la particion pedida con
`--seeds` semillas (30 en --full). H3 (solo con --partition test) elige entre las candidatas del modelo con evaluacion completa
frente a racing + capping, por semilla de diseno, sobre instancias de entrenamiento, y mide el gap de los arboles elegidos en prueba.
La configuracion de racing sale de oe4_summary.csv (script 04). Reanudable: results/raw_runs/oe5_*.jsonl.
Salidas: results/processed/{h1_*,h2_*,h3_*,power_h1b}_<particion>.csv y hypotheses_<particion>.md.
"""
import argparse
import itertools
import json
import random

import numpy as np
import pandas as pd

import _common
from src.allocation.cp_model import default_limits
from src.core.official import bks_overrides, load_official, partition_of
from src.evaluation.population import REFERENCE, balanced_tree, entry, gp_search, model_candidates, strategies
from src.evaluation.racing import (TAU_EVAL, RaceEvaluator, ReplayOracle, best_known_map, evaluate_race, full_evaluation,
                                   full_ranking, with_gaps)
from src.generator.tree import Node, leaf
from src.statistical.hypotheses import STRATS, h1_tests, h2_gains, h2_tests, h3_tests, strategy_blocks
from src.statistical.stats_utils import power_noninferiority

R = _common.ROOT
H2_BUDGET = 0.25     # presupuesto igual en las hojas X e Y de las plantillas (C, X, Y)
MODES = {"quick": dict(seeds=3, n_inst=4, n_cand=6, n_design=5, e_seeds=3, test_seeds=2, gp=(4, 1), D=2),
         "std": dict(seeds=5, n_inst=10, n_cand=12, n_design=10, e_seeds=4, test_seeds=4, gp=(6, 2), D=3),
         "full": dict(seeds=30, n_inst=None, n_cand=20, n_design=30, e_seeds=5, test_seeds=10, gp=(10, 4), D=3)}


def instances(dom, part, limit):
    xs = [i for i in load_official() if i.domain == dom and partition_of(i) == part]
    return xs[:limit] if limit else xs


def h2_trees(dom, opt):
    """Plantillas (C, H, E) y (C, E, H) para cada par (heuristico, exacto) del catalogo, con el mismo presupuesto por hoja."""
    imp = opt[opt.role == "improver"]
    hs, es = sorted(set(imp[imp.kind == "H"].terminal)), sorted(set(imp[imp.kind == "E"].terminal))
    c, pop, meta = REFERENCE[dom]["builder"], [], {}
    for h, e in itertools.product(hs, es):
        for order, (x, y) in (("HE", (h, e)), ("EH", (e, h))):
            t = Node("SEQ", [Node("SEQ", [leaf(c, 0.05), leaf(x, H2_BUDGET)]), leaf(y, H2_BUDGET)])
            pid = f"{dom}-h2-{h}-{e}-{order}"
            pop.append(entry(pid, "h2", t, dom))
            meta[pid] = (f"{h}+{e}", order)
    return pop, meta


def train_refs(dom, insts, mode):
    """Referencia del gap en instancias de entrenamiento: pools del perfilado (script 02) o cota inferior si no existe."""
    p = R / f"results/raw_runs/pool_v8_{mode}.json"
    pools = json.loads(p.read_text()) if p.exists() else {}
    return {i.name: float(pools.get(i.name, {}).get("ref", i.lower_bound)) for i in insts}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--partition", choices=["val", "test"], default="val")
    ap.add_argument("--domains", nargs="+", default=["bpp", "pfsp"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--depth", type=int, help="profundidad D de las asignaciones (por defecto segun el modo)")
    ap.add_argument("--budget-per-leaf", type=float, default=0.25)
    ap.add_argument("--eps-slack", type=float, default=1.2)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--delta", type=float, default=0.5, help="margen de no inferioridad (puntos porcentuales de gap)")
    ap.add_argument("--no-gp", action="store_true", help="omite la linea base GP libre")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    mode = "full" if a.full else "quick" if a.quick else "std"
    cfg, out = MODES[mode], R / "results/processed"
    out.mkdir(parents=True, exist_ok=True)
    raw = R / "results/raw_runs"
    raw.mkdir(parents=True, exist_ok=True)
    md, power_rows = [f"# Contrastes de hipotesis (modo `{mode}`, particion `{a.partition}`)", ""], []
    summ = pd.read_csv(out / "oe4_summary.csv") if (out / "oe4_summary.csv").exists() else pd.DataFrame()

    for dom in a.domains:
        print(f"== {dom.upper()}", flush=True)
        opt, L = _common.train_options(dom), 2 ** (a.depth or cfg["D"])
        B, eps = default_limits(opt, L, a.budget_per_leaf, a.eps_slack)
        part, tau, rng = instances(dom, a.partition, cfg["n_inst"]), TAU_EVAL[dom], random.Random(0)
        ev = lambda tag, pop, seeds, insts: full_evaluation(pop, insts, seeds, a.workers,
                                                            raw / f"oe5_{mode}_{a.partition}_{tag}_{dom}.jsonl" if not a.fresh else None)
        # ---- H1 / H1b
        pop1 = strategies(dom, opt, L, B, eps, a.lam, cfg["seeds"], rng)
        if not a.no_gp:
            tr = instances(dom, "train", cfg["n_inst"])
            g = gp_search(dom, tr, train_refs(dom, tr, mode), B, tau, *cfg["gp"])
            pop1.append(entry(f"{dom}-gp_libre", "gp_libre", g, dom))
        gt1 = ev("h1", pop1, range(cfg["seeds"]), part)
        # ---- H2
        pop2, meta2 = h2_trees(dom, opt)
        gt2 = ev("h2", pop2, range(cfg["seeds"]), part)
        # ---- H3 (solo prueba): disena sobre entrenamiento, mide el arbol elegido en prueba
        design, gt3, pop3 = None, None, []
        if a.partition == "test":
            tr = instances(dom, "train", cfg["n_inst"])
            cands = model_candidates(dom, opt, L, cfg["n_cand"])
            gtr = full_evaluation(cands, tr, range(cfg["e_seeds"]), a.workers, raw / f"oe5_{mode}_design_{dom}.jsonl")
            gtr = with_gaps(gtr, best_known_map(gtr, tr, bks_overrides()))
            budgets = {p["id"]: p["budget"] for p in cands}
            ids, names, strata = [p["id"] for p in cands], [i.name for i in tr], {i.name: float(i.lower_bound) for i in tr}
            row = summ[summ.domain == dom].iloc[0] if len(summ[summ.domain == dom]) else None
            t_first, alpha = (int(row.t_first), float(row.alpha)) if row is not None else (4, 0.05)
            calib_cpu = float(row.cpu_full_s) if row is not None else 0.0
            drows = []
            for s in range(cfg["n_design"]):
                sd = random.Random(s).sample(range(cfg["e_seeds"]), min(3, cfg["e_seeds"]))
                sub = gtr[gtr.seed.isin(sd)]
                full = full_ranking(sub, budgets, tau)
                res = RaceEvaluator(ReplayOracle(gtr, budgets, tau), ids, names, sd, t_first=t_first, alpha=alpha, rng_seed=s, strata=strata).run()
                m = evaluate_race(res, full)
                drows.append(dict(design_seed=s, cpu_full=float(sub.cpu.sum()), cpu_race=res.cpu_design, cpu_race_total=res.cpu_design + calib_cpu,
                                  winner_full=full.loc[full.cost_full.idxmin(), "tree"], winner_race=res.winner, spearman=m["spearman"]))
            design = pd.DataFrame(drows)
            pop3 = [p for p in cands if p["id"] in set(design.winner_full) | set(design.winner_race)]
            gt3 = ev("h3test", pop3, range(cfg["test_seeds"]), part)
        # referencia del gap comun a todas las evaluaciones de la particion
        bk = best_known_map(pd.concat([g for g in (gt1, gt2, gt3) if g is not None]), part, bks_overrides())
        gt1, gt2 = with_gaps(gt1, bk), with_gaps(gt2, bk)
        gof, bud = {p["id"]: p["group"] for p in pop1}, {p["id"]: p["budget"] for p in pop1}
        blocks = strategy_blocks(gt1, gof, bud, tau)
        h1 = h1_tests(blocks, a.delta)
        klass = {i.name: i.klass for i in part}
        blocks.assign(klass=blocks.instance.map(klass), domain=dom).to_csv(out / f"h1_blocks_{dom}_{a.partition}.csv", index=False)
        h1["tests"].assign(domain=dom).to_csv(out / f"h1_tests_{dom}_{a.partition}.csv", index=False)
        h1["refs"].to_csv(out / f"h1_refs_{dom}_{a.partition}.csv")
        strat = blocks.assign(klass=blocks.instance.map(klass)).groupby(["klass", "group"])[["par10", "gap", "cpu"]].mean().round(3)
        strat.to_csv(out / f"h1_by_class_{dom}_{a.partition}.csv")
        md += [f"## {dom.upper()} - H1 / H1b", f"Friedman (permutacion): estadistico {h1['friedman']['stat']:.3f}, p = {h1['friedman']['p']:.4f}, "
               f"{h1['friedman']['n_blocks']} bloques", "", "Rangos medios:", h1["mean_ranks"].rename("rango_medio").round(2).to_markdown(), "",
               h1["tests"].round(4).to_markdown(index=False), "", "Referencias externas (descriptivo):", h1["refs"].round(3).to_markdown(), ""]
        if a.partition == "val":   # potencia de H1b con las diferencias observadas en validacion, por dominio (n de prueba, Holm de 4)
            n_test = len(instances(dom, "test", None))
            wg = blocks.pivot(index="instance", columns="group", values="gap")
            for alt in STRATS[1:]:
                pool = (wg["optima"] - wg[alt]).to_numpy()
                power_rows.append(dict(domain=dom, alt=alt, n_test=n_test, sd_delta=float(pool.std(ddof=1)),
                                       power=power_noninferiority(pool, n_test, a.delta, m_comparisons=4)))
        h2 = h2_tests(h2_gains(gt2, meta2))
        h2["tests"].assign(domain=dom).to_csv(out / f"h2_tests_{dom}_{a.partition}.csv", index=False)
        h2["by_state"].assign(domain=dom).to_csv(out / f"h2_by_state_{dom}_{a.partition}.csv", index=False)
        md += [f"## {dom.upper()} - H2 (G(C,H,E) > G(C,E,H))", h2["tests"].round(4).to_markdown(index=False), ""]
        if design is not None:
            gt3 = with_gaps(gt3, bk)
            tg = gt3.groupby("tree").gap.mean().to_dict()
            h3 = h3_tests(design, tg, a.delta)
            design.to_csv(out / f"h3_design_{dom}_{a.partition}.csv", index=False)
            pd.DataFrame([dict(test=k, **v) if isinstance(v, dict) else dict(test=k, value=v) for k, v in h3.items()]).assign(domain=dom).to_csv(
                out / f"h3_tests_{dom}_{a.partition}.csv", index=False)
            md += [f"## {dom.upper()} - H3 / H3b", pd.DataFrame([dict(test=k, **v) for k, v in h3.items() if isinstance(v, dict)]).round(4).to_markdown(index=False),
                   f"Ahorro de CPU de seleccion: {h3['saving_selection']:.1%}", ""]
    if power_rows:
        pw = pd.DataFrame(power_rows)
        pw.to_csv(out / "power_h1b_val.csv", index=False)
        md += ["## Potencia de H1b (no inferioridad, delta = %.2f pp, Holm de 4; criterio minimo 0,80)" % a.delta, pw.round(3).to_markdown(index=False)]
    (out / f"hypotheses_{a.partition}.md").write_text("\n".join(md), encoding="utf8")
    print("\n".join(md))
