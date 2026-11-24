"""Etapa allocate: modelo de asignacion sobre las tablas de ENTRENAMIENTO (V9c 5.2, paso 4; plan F4).

Por dominio:
1. Opciones normalizadas (c en fraccion de B, g en fraccion) para D = `model.depth`.
2. Frontera de Pareto con lambda fijo (penalizacion exacta) y >= 10 valores de epsilon; se verifica s = 0 cuando eps es
   alcanzable.
3. Verificacion: CP-SAT = DP en todas las profundidades y epsilons de prueba; CP-SAT = DP = enumeracion en D = 2 con
   catalogo y grilla reducidos; la cuantizacion x10^5 no cambia el optimo (enumeracion en coma flotante).
4. Convergencia del optimizador (Anexo B.5, figura C5): `solver_seeds` corridas sin presolve, con traza de incumbente y cota.
5. Asignacion optima del punto principal y N candidatas distintas y espaciadas.
Salidas en results/<perfil>/allocate/.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.allocation.candidates import candidates, describe, frontier, gap_range
from src.allocation.cp_model import options, signature, solve_allocation
from src.allocation.dp import solve_dp
from src.allocation.enumerator import enumerate_allocation, float_objective
from src.pipeline.core import Ctx


def train_options(ctx: Ctx, dom: str, L: int) -> tuple[pd.DataFrame, float]:
    """Opciones del dominio para un arbol de L hojas (solo celdas de entrenamiento) y su presupuesto B."""
    cells = pd.read_csv(ctx.cfg.out / "profile" / "cells.csv")
    sg = pd.read_csv(ctx.cfg.out / "profile" / "state_gap.csv")
    cells = cells[(cells.domain == dom) & (cells.partition == "train")]
    B = round(L * ctx.cfg["model"]["budget_per_leaf"], 3)
    return options(cells, sg[sg.domain == dom], B), B


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def run(ctx: Ctx) -> None:
    m = ctx.cfg["model"]
    for dom in ("bpp", "pfsp"):
        L = 2 ** m["depth"]
        opt, B = train_options(ctx, dom, L)
        opt.to_csv(ctx.cfg.path("allocate", f"options_{dom}.csv"), index=False)
        # --- 2. frontera
        fr, lam = frontier(opt, L, B, m["eps_grid"], m["lambda_factor"])
        fr.to_csv(ctx.cfg.path("allocate", f"frontier_{dom}.csv"), index=False)
        att = fr[fr.attainable]
        ctx.gate("allocate", f"lambda_exacta_{dom}", bool((att.slack.abs() < 1e-9).all()),
                 f"lambda = {lam:.4g}; holgura nula en {int((att.slack.abs() < 1e-9).sum())}/{len(att)} epsilons alcanzables")
        npts = fr.drop_duplicates(["cost", "gap_final"]).shape[0]
        ctx.gate("allocate", f"pareto_{dom}", bool(len(fr) >= m["eps_grid"]),
                 f"{len(fr)} valores de epsilon entre {fr.eps.min():.4f} y {fr.eps.max():.4f}; {npts} puntos distintos")
        g_min = float(fr.eps.min())
        eps_main = m["eps_slack"] * g_min
        main = solve_allocation(opt, L, B, eps_main, lam)
        # --- 3. verificacion
        ver = []
        for D in m["depths_verify"]:
            Ld = 2 ** D
            od, Bd = train_options(ctx, dom, Ld)
            gm, gx = gap_range(od, Ld, Bd)
            for e in sorted({m["eps_slack"] * gm, gm, (gm + gx) / 2, gx}):
                a, b = solve_allocation(od, Ld, Bd, e, lam), solve_dp(od, Ld, Bd, e, lam)
                ver.append(dict(domain=dom, depth=D, eps=e, cpsat=a["objective"], dp=b["objective"], status=a["status"],
                                seconds=a["seconds"], agree=a["objective"] is not None and abs(a["objective"] - b["objective"]) < 1e-9))
        lv = sorted(opt.budget[opt.budget > 0].unique())
        keep = set(lv[:: max(1, len(lv) // 5)][:5])
        od, Bd = train_options(ctx, dom, 4)
        red = od[(od.budget == 0) | od.budget.isin(keep)].reset_index(drop=True)
        gm, _ = gap_range(red, 4, Bd)
        e = m["eps_slack"] * gm
        en_obj, en_rows = enumerate_allocation(red, 4, Bd, e, lam)
        fl_obj, fl_rows = enumerate_allocation(red, 4, Bd, e, lam, scaled=False)
        a, b = solve_allocation(red, 4, Bd, e, lam), solve_dp(red, 4, Bd, e, lam)
        ok_enum = en_obj is not None and abs(a["objective"] - en_obj) < 1e-9 and abs(b["objective"] - en_obj) < 1e-9
        ok_quant = fl_obj is not None and abs(float_objective(a["rows"], e, lam) - fl_obj) <= 1e-9 * max(1.0, abs(fl_obj))
        pd.DataFrame(ver).to_csv(ctx.cfg.path("allocate", f"verification_{dom}.csv"), index=False)
        vd = pd.DataFrame(ver)
        ctx.gate("allocate", f"cpsat_dp_{dom}", bool(vd.agree.all()), f"{int(vd.agree.sum())}/{len(vd)} configuraciones con objetivo "
                 f"identico (D = {m['depths_verify']}); tiempo maximo de CP-SAT {vd.seconds.max():.3f} s")
        ctx.gate("allocate", f"enumeracion_{dom}", bool(ok_enum), "CP-SAT = DP = enumeracion completa en D = 2 (catalogo reducido)")
        ctx.gate("allocate", f"cuantizacion_{dom}", bool(ok_quant), "la solucion de CP-SAT (escala 10^5) es optima tambien para el "
                 "problema en coma flotante (enumeracion completa, D = 2)")
        # --- 4. convergencia del optimizador
        conv, summ = [], []
        for D in m["depths_verify"]:
            Ld = 2 ** D
            od, Bd = train_options(ctx, dom, Ld)
            e = m["eps_slack"] * gap_range(od, Ld, Bd)[0]
            for s in range(m["solver_seeds"]):
                r = solve_allocation(od, Ld, Bd, e, lam, time_limit=m["solver_time_limit"], seed=s, presolve=False, trace=True)
                summ.append(dict(domain=dom, depth=D, leaves=Ld, seed=s, status=r["status"], seconds=r["seconds"],
                                 first_solution_s=r["first_solution_s"], objective=r["objective"], branches=r["branches"],
                                 conflicts=r["conflicts"]))
                conv += [dict(domain=dom, depth=D, seed=s, event=ev, t=t, incumbent=inc, bound=bd) for ev, t, inc, bd in r["trace"]]
        pd.DataFrame(conv).to_csv(ctx.cfg.path("allocate", f"solver_trace_{dom}.csv"), index=False)
        sm = pd.DataFrame(summ)
        sm.to_csv(ctx.cfg.path("allocate", f"solver_runs_{dom}.csv"), index=False)
        for D, g in sm.groupby("depth"):
            lim = 10 if D <= 3 else 60
            ok = bool((g.status == "OPTIMAL").all() and g.seconds.max() < lim)
            ctx.gate("allocate", f"tiempo_D{D}_{dom}", ok, f"{(g.status == 'OPTIMAL').mean():.0%} optimos probados; mediana "
                     f"{g.seconds.median() * 1e3:.1f} ms, maximo {g.seconds.max():.3f} s (meta OE3: < {lim} s)")
        # --- 5. candidatas
        cands, pool = candidates(opt, L, B, eps_main, fr.eps.tolist(), lam, m["n_candidates"], m["kbest"], m["kbest_max"])
        n_dist = len({c["signature"] for c in cands})
        ctx.gate("allocate", f"candidatas_{dom}", n_dist == m["n_candidates"], f"{n_dist} candidatas distintas de un conjunto de "
                 f"partida de {pool}; gap predicho {min(c['gap_pred'] for c in cands):.4f}-{max(c['gap_pred'] for c in cands):.4f}; "
                 f"CPU predicha {min(c['cpu_pred'] for c in cands):.3f}-{max(c['cpu_pred'] for c in cands):.3f} s")
        out = dict(domain=dom, depth=m["depth"], L=L, B=B, lam=lam, g_min=g_min, g_max=float(fr.eps.max()), eps_main=eps_main,
                   optimal=describe(main), candidates=cands)
        ctx.cfg.path("allocate", f"allocation_{dom}.json").write_text(json.dumps(_jsonable(out), indent=1), encoding="utf8")
        ctx.log(f"{dom}: asignacion optima {' | '.join(f'{t}@{b:g}' for t, b in signature(main['rows']))} "
                f"(CPU predicha {main['cpu_pred']:.3f} s, gap predicho {100 * main['gap_final']:.3f} %)")
