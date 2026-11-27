"""Figuras de la experimentacion (Propuesta V9c; plan F6). Paleta Okabe-Ito; cada figura en PNG y PDF.

Curvas de convergencia (mediana y banda Q25-Q75 de >= 30 replicas sobre una grilla comun; ver convergence.py):
  C1 diseno: regret del arbol lider frente al CPU de diseno acumulado (racing + capping frente a evaluacion completa)
  C1b linea base GP: mejor costo hallado por GP libre frente a su CPU de diseno, con la referencia del modelo
  C2 racing paso a paso: candidatas vivas y CPU acumulado relativo frente a instancias evaluadas
  C3 anytime por estrategia de H1: gap frente al CPU acumulado dentro del arbol
  C4 estimacion: semiamplitud relativa del IC95 % de las celdas frente al numero de semillas
  C5 optimizador de asignacion: brecha primal-dual frente al tiempo (anexo)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.convergence import aggregate, curve_quality, grid_for

C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7", sky="#56B4E9",
         yellow="#F0E442", black="#000000", grey="#999999")
KIND = {"H": C["blue"], "E": C["red"]}
STRAT = {"optima": C["black"], "uniforme": C["blue"], "aleatoria": C["orange"], "todo_exacto": C["red"],
         "todo_heuristico": C["green"], "gp_libre": C["purple"], "ref_solo_exacto": C["grey"], "ref_solo_heuristica": C["sky"],
         "ref_hibrido_manual": C["yellow"]}
DOMS = ("bpp", "pfsp")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "figure.dpi": 110, "legend.frameon": False})


def _save(fig, out: Path, name: str) -> str:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return f"{name}.png"


def _band(ax, agg, color, label, stat: str = "median"):
    """stat='median': mediana y Q25-Q75; stat='mean': media e IC95 % de la media entre replicas."""
    lo, hi = ("q25", "q75") if stat == "median" else ("ci_lo", "ci_hi")
    ax.plot(agg.x, agg[stat], color=color, lw=1.8, label=label)
    ax.fill_between(agg.x, agg[lo], agg[hi], color=color, alpha=.18, lw=0)


def _flag(ax, q: dict):
    if not q["ok"]:
        ax.text(1, 1.01, "convergencia abrupta", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=C["red"])


# --- Perfilado ---------------------------------------------------------------------------
def fig_profiles(cells: pd.DataFrame, out: Path) -> str:
    imp = cells[cells.role == "improver"]
    states = sorted(imp.state_in.unique())
    fig, axes = plt.subplots(len(DOMS), len(states), figsize=(4.2 * len(states), 3.4 * len(DOMS)), squeeze=False, sharex=True)
    for r, dom in enumerate(DOMS):
        for c, s in enumerate(states):
            ax = axes[r][c]
            for (t, k), g in imp[(imp.domain == dom) & (imp.state_in == s)].groupby(["terminal", "kind"]):
                g = g.sort_values("budget")
                ax.plot(g.budget, g.g_bar, ls="-" if k == "H" else "--", marker="o", ms=2.5, color=KIND[k] if k == "H" else KIND[k],
                        label=f"{t} ({k})", alpha=.9)
                ax.errorbar(g.budget, g.g_raw, yerr=g.hw_gap, fmt="none", ecolor=KIND[k], alpha=.3, lw=.8)
            ax.set_xscale("log")
            ax.set_title(f"{dom.upper()}, estado entrante s{s}")
            if r == len(DOMS) - 1:
                ax.set_xlabel("presupuesto b (s, escala log)")
            if c == 0:
                ax.set_ylabel("gap de salida (%)")
            ax.legend(fontsize=6)
    fig.suptitle("Perfiles de los mejoradores: gap medio (isotonica) e IC95 % por presupuesto y estado entrante", y=1.01)
    return _save(fig, out, "F01_perfiles")


def fig_censoring(cells: pd.DataFrame, band, out: Path) -> str:
    ex = cells[(cells.role == "improver") & (cells.kind == "E")]
    fig, axes = plt.subplots(1, len(DOMS), figsize=(6.2 * len(DOMS), 3.6), squeeze=False)
    for ax, dom in zip(axes[0], DOMS):
        d = ex[ex.domain == dom]
        if d.empty:
            continue
        piv = d.pivot_table(index=["terminal", "state_in"], columns="budget", values="censored_rate")
        use = d.pivot_table(index=["terminal", "state_in"], columns="budget", values="overrun_rate") <= 0.5
        im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(piv.to_numpy()):
            if np.isfinite(v):
                inb = band[0] <= v <= band[1]
                ax.text(j, i, "x" if not use.to_numpy()[i, j] else ("o" if inb else ""), ha="center", va="center", fontsize=6,
                        color="white")
        ax.set_yticks(range(len(piv)), [f"{t} s{s}" for t, s in piv.index], fontsize=7)
        ax.set_xticks(range(len(piv.columns)), [f"{b:g}" for b in piv.columns], rotation=90, fontsize=6)
        ax.set_xlabel("presupuesto b (s)")
        ax.set_title(f"{dom.upper()}: censura (timeout sin exito); o = en banda {band[0]:.0%}-{band[1]:.0%}; x = celda excluida")
        fig.colorbar(im, ax=ax, fraction=.03)
    return _save(fig, out, "F02_censura_exactos")


def fig_confusion(conf: pd.DataFrame, out: Path) -> str:
    doms = [d for d in DOMS if d in conf.index.get_level_values(0)]
    fig, axes = plt.subplots(1, len(doms), figsize=(4 * len(doms), 3.4), squeeze=False)
    for ax, dom in zip(axes[0], doms):
        m = conf.loc[dom]
        m = m.div(m.sum(1), axis=0)
        ax.imshow(m.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(m.to_numpy()):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(m.shape[1]), [f"s{c}" for c in m.columns])
        ax.set_yticks(range(m.shape[0]), [f"s{c}" for c in m.index])
        ax.set_xlabel("estado observado")
        ax.set_ylabel("estado modal predicho (tau)")
        ax.set_title(dom.upper())
        ax.grid(False)
    fig.suptitle("Transicion modal: proporcion de corridas por estado observado (Anexo B.3)", y=1.03)
    return _save(fig, out, "F03_confusion_tau")


# --- Asignacion ------------------------------------------------------------------------
def fig_pareto(fronts: dict, out: Path) -> str:
    fig, axes = plt.subplots(1, len(fronts), figsize=(5 * len(fronts), 3.8), squeeze=False)
    for ax, (dom, fr) in zip(axes[0], fronts.items()):
        f = fr.sort_values("eps")
        ax.plot(100 * f.gap_final, f.cpu_pred, "-o", color=C["blue"], ms=4)
        for e, x, y in zip(f.eps, f.gap_final, f.cpu_pred):
            ax.annotate(f"{100 * e:.2f}", (100 * x, y), fontsize=6, xytext=(3, 3), textcoords="offset points", color=C["grey"])
        ax.set_xlabel("gap final predicho (%)")
        ax.set_ylabel("CPU predicha del arbol (s)")
        ax.set_title(f"{dom.upper()}: {len(f)} valores de epsilon (etiqueta = epsilon, %)")
    fig.suptitle("Frontera costo-calidad con lambda fijo (penalizacion exacta) y epsilon variable", y=1.03)
    return _save(fig, out, "F04_frontera_pareto")


def fig_calibration(cals: dict, out: Path) -> str:
    fig, axes = plt.subplots(1, len(cals), figsize=(4.6 * len(cals), 3.4), squeeze=False)
    for ax, (dom, cal) in zip(axes[0], cals.items()):
        piv = cal.pivot(index="t_first", columns="alpha", values="saving")
        reg = cal.pivot(index="t_first", columns="alpha", values="regret_pp")
        ax.imshow(piv.to_numpy(), cmap="Greens", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(piv.to_numpy()):
            ax.text(j, i, f"ahorro {v:.0%}\nregret {reg.to_numpy()[i, j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_xticks(range(piv.shape[1]), [f"{a:g}" for a in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [str(t) for t in piv.index])
        ax.set_xlabel("alpha de la carrera")
        ax.set_ylabel("T_primera")
        ax.set_title(dom.upper())
        ax.grid(False)
    fig.suptitle("Calibracion de racing + capping en validacion (media de las replicas)", y=1.03)
    return _save(fig, out, "F05_calibracion_racing")


def fig_surrogate(sur: pd.DataFrame, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, m, lab in ((axes[0], "cpu", "CPU del arbol (s)"), (axes[1], "gap", "gap final (%)")):
        for dom, mk in zip(DOMS, "os"):
            d = sur[sur.domain == dom]
            for grp, col in (("candidata", C["blue"]), ("aleatoria_val", C["orange"])):
                x = d[d.group == grp]
                ax.scatter(x[f"{m}_pred"], x[f"{m}_obs"], marker=mk, s=18, color=col, alpha=.8, label=f"{dom.upper()} {grp}")
        lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, "k--", lw=.8)
        ax.set_xlabel(f"{lab} predicho")
        ax.set_ylabel(f"{lab} observado en validacion")
    axes[0].legend(fontsize=6)
    fig.suptitle("Validacion predictiva del modelo sustituto (linea = prediccion perfecta)", y=1.02)
    return _save(fig, out, "F06_sustituto")


# --- OE5 -----------------------------------------------------------------------------------
H1_COMPS = ["uniforme", "aleatoria", "todo_exacto", "todo_heuristico", "gp_libre", "ref_solo_exacto", "ref_solo_heuristica",
            "ref_hibrido_manual"]
H1_LABELS = ["uniforme", "aleatoria", "todo\nexacto", "todo\nheur.", "GP\nlibre", "solo\nexacto", "solo\nheur.", "hibrido\nmanual"]


def fig_h1(blocks: dict, tests: dict, delta: float, out: Path) -> str:
    """H1 (D41). Etiqueta superior: resultado de la prueba PRIMARIA (no inferioridad en costo y calidad, Holm) y, debajo, el
    tipo secundario (D31). Lineas rojas: margenes de no inferioridad (-delta_c en costo; delta en calidad)."""
    nc = len(H1_COMPS)
    fig, axes = plt.subplots(2, len(blocks), figsize=(9 * len(blocks), 7.5), squeeze=False)
    for c, (dom, b) in enumerate(blocks.items()):
        w = b.pivot(index="instance", columns="group", values="cpu")
        t = tests[dom].set_index("alt")
        dcost = float(t["delta_cost"].dropna().iloc[0]) if "delta_cost" in t and t["delta_cost"].notna().any() else 0.0
        ax = axes[0][c]
        for k, j in enumerate(H1_COMPS):
            if j not in w or "optima" not in w:
                continue
            D = (w[j] - w["optima"]).to_numpy()
            ax.scatter(np.full(len(D), k) + np.random.default_rng(k).uniform(-.15, .15, len(D)), D, s=8, color=STRAT[j], alpha=.6)
            if j in t.index and t.loc[j, "evaluable"]:
                ax.errorbar(k + .3, t.loc[j, "mean_D"], yerr=[[t.loc[j, "mean_D"] - t.loc[j, "D_ci_lo"]], [t.loc[j, "D_ci_hi"] - t.loc[j, "mean_D"]]],
                            fmt="D", color="k", ms=4, capsize=3)
                ok = "sostenida" if t.loc[j, "h1_sostenida"] in (True, "True") else "no sost."
                ax.text(k, 0.98, f"H1 {ok}\nHolm {t.loc[j, 'p_holm_ni']:.2g}\n({t.loc[j, 'type']})", fontsize=5.5,
                        ha="center", va="top", transform=ax.get_xaxis_transform())
            else:
                ax.text(k, 0, "coincide", fontsize=7, ha="center", color=C["grey"])
        ax.axhline(0, color="k", lw=.8)
        if dcost:
            ax.axhline(-dcost, color=C["red"], ls="--", lw=1, label=f"margen de costo -delta_c = {-dcost:.2f} s")
            ax.legend(fontsize=7, loc="lower left")
        ax.set_xticks(range(nc), H1_LABELS, fontsize=7)
        ax.set_ylabel("D_j = C_j - C_optima (CPU consumido, s)")
        ax.set_title(f"{dom.upper()}: costo")
        ax = axes[1][c]
        for k, j in enumerate(H1_COMPS):
            if j in t.index and t.loc[j, "evaluable"]:
                ax.errorbar(k, t.loc[j, "mean_E"], yerr=[[0], [t.loc[j, "E_upper95"] - t.loc[j, "mean_E"]]], fmt="o", color=STRAT[j],
                            capsize=4, lolims=False)
                ax.plot([k - .15, k + .15], [t.loc[j, "E_upper95"]] * 2, color=STRAT[j])
        ax.axhline(delta, color=C["red"], ls="--", lw=1, label=f"margen delta = {delta} pp")
        ax.axhline(0, color="k", lw=.6)
        ax.set_xticks(range(nc), H1_LABELS, fontsize=7)
        ax.set_ylabel("E_j = G_optima - G_j (pp)")
        ax.set_title(f"{dom.upper()}: calidad")
        ax.legend(fontsize=7)
    fig.suptitle("H1 en prueba (D41). Arriba: diferencias de CPU por instancia (rombo = media e IC BCa); no inferior en costo si el IC queda sobre\n"
                 "-delta_c. Abajo: media de E y cota superior BCa al 95 % (no inferior si queda bajo delta). Etiqueta: H1 (primaria), "
                 "p de Holm y tipo D31 (secundaria)", y=1.03)
    return _save(fig, out, "F07_H1")


def fig_h2(designs: dict, threshold: float, delta: float, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, (dom, d) in enumerate(designs.items()):
        col = (C["blue"], C["orange"])[k]
        axes[0].hist(d.ratio, bins=15, alpha=.6, color=col, label=dom.upper())
        axes[1].hist(d.regret_test_pp, bins=15, alpha=.6, color=col, label=dom.upper())
    axes[0].axvline(threshold, color=C["red"], ls="--", label=f"umbral {threshold}")
    axes[0].set_xlabel("r_s = CPU racing (con calibracion) / CPU evaluacion completa")
    axes[1].axvline(delta, color=C["red"], ls="--", label=f"delta = {delta} pp")
    axes[1].set_xlabel("g_s = gap en prueba (racing) - gap en prueba (completa), pp")
    for a in axes:
        a.set_ylabel("replicas de diseno")
        a.legend(fontsize=7)
    fig.suptitle("H2 (exploratorio): ahorro y regret por replica de diseno", y=1.02)
    return _save(fig, out, "F08_H2")


# --- Curvas de convergencia -------------------------------------------------------------------
def c1_design(curves: dict, cfg: dict, out: Path) -> tuple[str, dict]:
    fig, axes = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 3.8), squeeze=False)
    qual = {}
    for ax, (dom, cv) in zip(axes[0], curves.items()):
        grid = np.linspace(0, 1, cfg["grid_points"])
        for meth, col in (("racing", C["green"]), ("completa", C["grey"])):
            reps = [(g.cpu.to_numpy(), g.regret_pp.to_numpy()) for _, g in cv[cv.method == meth].groupby("replicate")]
            reps = [(np.r_[0.0, x], np.r_[y[0], y]) for x, y in reps]       # al inicio: lider de la primera instancia
            ag = aggregate(reps, grid, "step")
            q = curve_quality(ag["mean"], cfg["min_points"], cfg["max_step_frac"])
            qual[f"C1_{dom}_{meth}"] = q
            _band(ax, ag, col, f"{'racing + capping' if meth == 'racing' else 'evaluacion completa'} (n={len(reps)})", "mean")
            if meth == "racing":
                _flag(ax, q)
        ax.set_xlabel("CPU de diseno acumulado / CPU de la evaluacion completa")
        ax.set_ylabel("regret del arbol lider (pp de gap)")
        ax.set_title(dom.upper())
        ax.legend(fontsize=7)
    fig.suptitle("C1. Convergencia del diseno: regret del arbol lider frente al CPU de diseno (media e IC95 % entre replicas)", y=1.03)
    return _save(fig, out, "C1_convergencia_diseno"), qual


def c1b_gp(gp: dict, refs: dict, cfg: dict, out: Path) -> tuple[str, dict]:
    fig, axes = plt.subplots(1, len(gp), figsize=(5.2 * len(gp), 3.8), squeeze=False)
    qual = {}
    for ax, (dom, g) in zip(axes[0], gp.items()):
        reps = [(x.cpu.to_numpy(), x.best.to_numpy()) for _, x in g.groupby("seed")]
        grid = grid_for([r[0] for r in reps], cfg["grid_points"], log=True)
        ag = aggregate(reps, grid, "step")
        q = curve_quality(ag["mean"], cfg["min_points"], cfg["max_step_frac"])
        qual[f"C1b_{dom}"] = q
        _band(ax, ag, C["purple"], f"GP libre (media e IC95 %, n={len(reps)} semillas)", "mean")
        _flag(ax, q)
        for lab, v, col in refs.get(dom, []):
            ax.axhline(v, color=col, ls="--", lw=1, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("CPU de diseno acumulado de GP (s, log)")
        ax.set_ylabel("mejor integral primal media hallada (gap medio, %)")
        ax.set_title(dom.upper())
        ax.legend(fontsize=7)
    fig.suptitle("C1b. Linea base GP tipado libre: mejor costo frente al CPU de diseno", y=1.03)
    return _save(fig, out, "C1b_convergencia_gp"), qual


def c2_racing(curves: dict, cfg: dict, out: Path) -> tuple[str, dict]:
    fig, axes = plt.subplots(2, len(curves), figsize=(5 * len(curves), 6), squeeze=False)
    qual = {}
    for c, (dom, cv) in enumerate(curves.items()):
        r = cv[cv.method == "racing"]
        grid = np.linspace(1, r.step.max(), cfg["grid_points"])
        for row, (col_name, lab, color) in enumerate((("alive", "candidatas vivas", C["blue"]),
                                                      ("cpu", "CPU acumulado / evaluacion completa", C["green"]))):
            reps = [(g.step.to_numpy(), g[col_name].to_numpy()) for _, g in r.groupby("replicate")]
            ag = aggregate(reps, grid, "linear")
            q = curve_quality(ag["median"], cfg["min_points"], cfg["max_step_frac"])
            qual[f"C2_{dom}_{col_name}"] = q
            ax = axes[row][c]
            _band(ax, ag, color, f"mediana (n={len(reps)})")
            _flag(ax, q)
            if col_name == "cpu":
                full = cv[cv.method == "completa"]
                ag2 = aggregate([(g.step.to_numpy(), g.cpu.to_numpy()) for _, g in full.groupby("replicate")], grid, "linear")
                ax.plot(ag2.x, ag2["median"], color=C["grey"], ls="--", label="evaluacion completa")
            ax.set_ylabel(lab)
            ax.set_xlabel("instancias evaluadas")
            ax.set_title(dom.upper())
            ax.legend(fontsize=7)
    fig.suptitle("C2. Racing + capping paso a paso (mediana y Q25-Q75 de las replicas de diseno)", y=1.01)
    return _save(fig, out, "C2_racing_paso_a_paso"), qual


def c3_anytime(anyt: dict, cfg: dict, out: Path) -> tuple[str, dict]:
    fig, axes = plt.subplots(1, len(anyt), figsize=(5.4 * len(anyt), 4), squeeze=False)
    qual = {}
    for ax, (dom, a) in zip(axes[0], anyt.items()):
        allx = [np.asarray(x, float) for x in a.cum]
        grid = grid_for(allx, cfg["grid_points"], log=True)
        for grp in ("optima", "uniforme", "aleatoria", "todo_exacto", "todo_heuristico"):
            g = a[a.group == grp]
            if g.empty:
                continue
            reps = [(np.asarray(c, float), np.asarray(v, float)) for c, v in zip(g.cum, g.gaps)]
            ag = aggregate(reps, grid, "linear")
            q = curve_quality(ag["mean"], cfg["min_points"], cfg["max_step_frac"])
            qual[f"C3_{dom}_{grp}"] = q
            ax.plot(ag.x, ag["mean"], color=STRAT[grp], lw=1.6, label=f"{grp} (n={len(reps)})")
            ax.fill_between(ag.x, ag.q25, ag.q75, color=STRAT[grp], alpha=.1, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("CPU acumulado dentro del arbol (s, log)")
        ax.set_ylabel("gap de la mejor solucion (%)")
        ax.set_title(dom.upper())
        ax.legend(fontsize=6)
    fig.suptitle("C3. Desempeno anytime de las estrategias de H1 en prueba (media y Q25-Q75)", y=1.03)
    return _save(fig, out, "C3_anytime_estrategias"), qual


def c4_precision(pc: pd.DataFrame, target: float, cfg: dict, out: Path) -> tuple[str, dict]:
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    qual = {}
    for dom, col in zip(DOMS, (C["blue"], C["orange"])):
        d = pc[pc.domain == dom].sort_values("seeds")
        if d.empty:
            continue
        ax.plot(d.seeds, d.rel_halfwidth_mean, color=col, lw=1.8, label=f"{dom.upper()} (media de {int(d.cells.max())} celdas)")
        ax.fill_between(d.seeds, d.rel_halfwidth_q25, d.rel_halfwidth_q75, color=col, alpha=.15, lw=0)
        n0 = d.seeds.iloc[-1]
        ax.plot(d.seeds, d.rel_halfwidth_mean.iloc[-1] * np.sqrt(n0 / d.seeds), color=col, ls=":", lw=1)
        qual[f"C4_{dom}"] = curve_quality(d.rel_halfwidth_mean, min(cfg["min_points"], len(d)), cfg["max_step_frac"])
    ax.axhline(target, color=C["red"], ls="--", lw=1, label=f"criterio {target:.0%}")
    ax.set_xlabel("semillas por celda")
    ax.set_ylabel("semiamplitud IC95 % / media (CPU)")
    ax.legend(fontsize=7)
    ax.set_title("C4. Convergencia de la estimacion de las celdas (punteada: 1/raiz(n))")
    return _save(fig, out, "C4_convergencia_estimacion"), qual


def c5_solver(trace: dict, runs: dict, cfg: dict, out: Path) -> tuple[str, dict]:
    fig, axes = plt.subplots(1, len(trace), figsize=(5.2 * len(trace), 3.8), squeeze=False)
    qual = {}
    for ax, (dom, tr) in zip(axes[0], trace.items()):
        for D, col in zip(sorted(tr.depth.unique()), (C["sky"], C["blue"], C["black"])):
            reps = []
            for _, g in tr[tr.depth == D].groupby("seed"):
                g = g.sort_values("t")
                inc, bd = g.incumbent.ffill(), g.bound.ffill()
                gap = np.where(inc.notna() & bd.notna(), (inc - bd).abs() / inc.abs().clip(lower=1e-12) * 100, 100.0)
                reps.append((g.t.clip(lower=1e-4).to_numpy(), np.clip(gap, 0, 100)))
            grid = np.geomspace(1e-4, max(r[0].max() for r in reps) * 1.5, cfg["grid_points"])
            ag = aggregate(reps, grid, "step")
            qual[f"C5_{dom}_D{D}"] = curve_quality(ag["median"], cfg["min_points"], cfg["max_step_frac"])
            _band(ax, ag, col, f"D = {D} (n={len(reps)})")
        rs = runs[dom]
        ax.set_xscale("log")
        ax.set_xlabel("tiempo del solver (s, log)")
        ax.set_ylabel("brecha primal-dual (%)")
        ax.set_title(f"{dom.upper()}: tiempo al optimo mediano {1e3 * rs.seconds.median():.1f} ms")
        ax.legend(fontsize=7)
    fig.suptitle("C5. Optimizador de asignacion (CP-SAT sin presolve): converge en milisegundos (Anexo B.5)", y=1.03)
    return _save(fig, out, "C5_optimizador"), qual
