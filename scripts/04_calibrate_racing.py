"""OE4 (V8): candidatas del modelo, evaluacion completa en VALIDACION, calibracion de racing + capping y validacion predictiva.

    python scripts/04_calibrate_racing.py --quick     # humo (minutos)
    python scripts/04_calibrate_racing.py             # estandar
    python scripts/04_calibrate_racing.py --full      # TODAS las instancias de validacion (BPP U250: 20; PFSP tai50_10: 10), 10 semillas

Por dominio:
 1. N asignaciones candidatas del modelo (frontera costo-calidad) + asignaciones aleatorias (solo para validar el sustituto).
 2. Evaluacion completa de referencia sobre la particion de validacion (reanudable) -> ranking R_full.
 3. Barrido (t_first, alpha) de racing + capping, y variantes solo-capping y solo-racing (capping reproducido sobre las corridas
    ya medidas, 5 ordenes aleatorios). Criterio: Spearman >= 0,85 y ahorro de CPU de diseno >= 30 %.
 4. Confirmacion en vivo con la mejor configuracion y CPU de diseno medido.
 5. Validacion predictiva del modelo sustituto: MAE, RMSE, sesgo y Spearman de CPU y gap predichos frente a observados.
Requiere los scripts 02 (perfilado) previamente. Salidas: results/processed/oe4_*.csv, oe4_report.md y figuras 9 y 10.
"""
import argparse
import random
import time

import pandas as pd

import _common
from src.allocation.cp_model import default_limits
from src.analysis import plots
from src.core.official import bks_overrides, load_official, partition_of
from src.evaluation.population import load_population, model_candidates, random_assignments, save_population
from src.evaluation.racing import (TAU_EVAL, LiveOracle, RaceEvaluator, ReplayOracle, best_known_map, calibrate, evaluate_race,
                                   full_evaluation, full_ranking, validate_surrogate, with_gaps)
from src.generator.tree import Node

R = _common.ROOT
MODES = {"quick": dict(n_cand=6, n_rand=3, n_inst=4, seeds=2, reps=3, t_firsts=(2, 3), D=2),
         "std": dict(n_cand=12, n_rand=6, n_inst=10, seeds=3, reps=5, t_firsts=(4, 6, 8), D=3),
         "full": dict(n_cand=20, n_rand=10, n_inst=None, seeds=10, reps=5, t_firsts=(4, 6, 8), D=3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=3, help="procesos para la evaluacion completa (1 hilo c/u)")
    ap.add_argument("--domains", nargs="+", default=["bpp", "pfsp"])
    ap.add_argument("--depth", type=int, help="profundidad D de las candidatas (por defecto segun el modo)")
    ap.add_argument("--budget-per-leaf", type=float, default=0.25)
    ap.add_argument("--eps-slack", type=float, default=1.2)
    ap.add_argument("--fresh", action="store_true", help="rehace candidatas y evaluacion completa")
    ap.add_argument("--no-live", action="store_true", help="omite la confirmacion en vivo")
    a = ap.parse_args()
    mode = "full" if a.full else "quick" if a.quick else "std"
    cfg = MODES[mode]
    proc, figs = R / "results/processed", R / "results/figures"
    cal_all, summ, rk_all, sur_all, sum_all = [], [], [], [], []
    for dom in a.domains:
        t0 = time.time()
        print(f"== {dom.upper()} ({mode})", flush=True)
        opt, L = _common.train_options(dom), 2 ** (a.depth or cfg["D"])
        B, eps = default_limits(opt, L, a.budget_per_leaf, a.eps_slack)
        tpath = R / f"data/evaluation/trees_{mode}_{dom}.json"
        if tpath.exists() and not a.fresh:
            pop = load_population(tpath)
        else:
            pop = model_candidates(dom, opt, L, cfg["n_cand"]) + random_assignments(dom, opt, L, B, cfg["n_rand"], random.Random(0))
            save_population(pop, tpath)
        val = [i for i in load_official() if i.domain == dom and partition_of(i) == "val"]
        assert val and all(partition_of(i) == "val" for i in val)      # OE4 se calibra solo en validacion
        val = val[:cfg["n_inst"]] if cfg["n_inst"] else val
        ck = R / f"results/raw_runs/oe4_v8_groundtruth_{mode}_{dom}.jsonl"
        ck.parent.mkdir(parents=True, exist_ok=True)
        if a.fresh:
            ck.unlink(missing_ok=True)
        gt = full_evaluation(pop, val, range(cfg["seeds"]), a.workers, ck)
        gt = with_gaps(gt, best_known_map(gt, val, bks_overrides()))
        budgets, tau = {p["id"]: p["budget"] for p in pop}, TAU_EVAL[dom]
        race_ids = [p["id"] for p in pop if p["group"] == "model"]          # el racing selecciona entre las candidatas del modelo
        gm = gt[gt.tree.isin(race_ids)]
        full = full_ranking(gm, budgets, tau)
        print(f"  evaluacion completa: {gt.cpu.sum():.0f} s de CPU; gap medio {gt.gap.mean():.2f} %", flush=True)
        strata = {i.name: float(i.lower_bound) for i in val}
        cal = calibrate(gm, budgets, tau, strata, t_firsts=cfg["t_firsts"], reps=cfg["reps"]).assign(domain=dom)
        ok = cal[cal["mode"] == "racing+capping"]
        best = (ok[ok.ok].sort_values("saving", ascending=False) if ok.ok.any() else ok.sort_values("spearman", ascending=False)).iloc[0]
        print(f"  mejor config: t_first={best.t_first} alpha={best.alpha}: rho={best.spearman:.3f}, ahorro={best.saving:.1%} "
              f"(criterio {'CUMPLIDO' if best.ok else 'NO cumplido'})", flush=True)
        live = None
        if not a.no_live:
            trees = {t: Node.from_dict(next(p["tree"] for p in pop if p["id"] == t)) for t in race_ids}
            orc = LiveOracle(trees, {i.name: i for i in val}, dict(gm.drop_duplicates("instance")[["instance", "best_known"]].values), budgets, tau)
            res = RaceEvaluator(orc, race_ids, [i.name for i in val], range(cfg["seeds"]), t_first=int(best.t_first), alpha=best.alpha,
                                strata=strata).run()
            live = evaluate_race(res, full)
            print(f"  racing en vivo: rho={live['spearman']:.3f}, CPU diseno {live['cpu_race']:.0f} s vs {live['cpu_full']:.0f} s "
                  f"({live['saving']:.1%} menos), ganador en rango {live['winner_rank_full']:.0f} de la referencia", flush=True)
        else:
            res = RaceEvaluator(ReplayOracle(gm, budgets, tau), race_ids, [i.name for i in val], sorted(gm.seed.unique()),
                                t_first=int(best.t_first), alpha=best.alpha, strata=strata).run()
        sur, sur_sum = validate_surrogate(pop, gt, opt)
        print(f"  sustituto: CPU MAE={sur_sum['cpu_mae']:.3f} s sesgo={sur_sum['cpu_bias']:+.3f} rho={sur_sum['cpu_spearman']:.2f}; "
              f"gap MAE={sur_sum['gap_mae']:.2f} pp sesgo={sur_sum['gap_bias']:+.2f} rho={sur_sum['gap_spearman']:.2f}", flush=True)
        rk_all.append(res.ranking.merge(full[["tree", "rank_full", "cost_full", "gap_full"]], on="tree").assign(domain=dom))
        cal_all.append(cal)
        sur_all.append(sur.assign(domain=dom))
        sum_all.append(dict(domain=dom, **sur_sum))
        summ.append(dict(domain=dom, mode=mode, n_candidates=len(race_ids), n_instances=len(val), n_seeds=cfg["seeds"], tau=tau,
                         cpu_full_s=float(gm.cpu.sum()), t_first=int(best.t_first), alpha=best.alpha, spearman_replay=best.spearman,
                         spearman_lo=best.spearman_lo, spearman_hi=best.spearman_hi, saving_replay=best.saving,
                         criterio_cumplido=bool(best.ok),
                         **({f"live_{k}": v for k, v in live.items() if k in ("spearman", "cpu_race", "saving", "regret_pct", "winner_rank_full",
                                                                              "n_survivors", "n_capped")} if live else {}), wall_s=time.time() - t0))
    proc.mkdir(parents=True, exist_ok=True)
    sm, cal, rk = pd.DataFrame(summ), pd.concat(cal_all), pd.concat(rk_all)
    cal.to_csv(proc / "oe4_calibration.csv", index=False)
    rk.to_csv(proc / "oe4_ranking.csv", index=False)
    pd.concat(sur_all).to_csv(proc / "oe4_surrogate_trees.csv", index=False)
    pd.DataFrame(sum_all).to_csv(proc / "oe4_surrogate.csv", index=False)
    sm.to_csv(proc / "oe4_summary.csv", index=False)
    plots.fig_racing_correlation(rk, sm, figs)
    plots.fig_racing_calibration(cal, figs)
    md = ["# OE4: racing, capping y validacion predictiva", f"Modo `{mode}`. Criterio: Spearman >= 0,85 y ahorro de CPU >= 30 %.", "",
          sm.round(3).T.to_markdown(), "", "## Validacion predictiva del modelo sustituto", pd.DataFrame(sum_all).round(3).T.to_markdown(), "",
          "## Calibracion (promedio de ordenes aleatorios)", cal.drop(columns=["ok"]).round(3).to_markdown(index=False)]
    (proc / "oe4_report.md").write_text("\n".join(md), encoding="utf8")
    print(sm.round(3).T.to_string())
