"""Figuras de la experimentacion (V8): perfiles por estado, convergencia por ITERACION, frontera costo-calidad, racing y Benders.

Las curvas de convergencia (fig7 y fig11) usan como eje x las iteraciones de la busqueda (ramificaciones de CP-SAT, rondas de
cortes de Benders) y no el tiempo, que es mucho mas ruidoso entre corridas.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = ["fig_profiles_by_state", "fig_allocation_convergence", "fig_benders_convergence", "fig_pareto",
           "fig_time_to_optimum", "fig_racing_correlation", "fig_racing_calibration"]

# --- Constantes --------------------------------------------------------------
KIND_COLOR = {"H": "#0072B2", "E": "#D55E00"}   # paleta Okabe-Ito; continua = heuristico, discontinua = exacto
DOMS = ("bpp", "pfsp")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "figure.dpi": 110})


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def _doms(df: pd.DataFrame) -> list[str]:
    return [d for d in DOMS if d in set(df.domain)]


# --- Perfiles ------------------------------------------------------------------
def fig_profiles_by_state(cells: pd.DataFrame, out: Path) -> None:
    """fig6: gap medio (puntos = medido, linea = isotonica) frente al presupuesto, por terminal y estado entrante."""
    imp, doms = cells[cells.role == "improver"], _doms(cells)
    fig, axes = plt.subplots(len(doms), 3, figsize=(13, 3.8 * len(doms)), squeeze=False, sharex=True)
    for r, dom in enumerate(doms):
        for c, s in enumerate((1, 2, 3)):
            ax = axes[r][c]
            for n_, ((t, k), g) in enumerate(imp[(imp.domain == dom) & (imp.state_in == s)].groupby(["terminal", "kind"])):
                g = g.sort_values("budget")
                ax.plot(g.budget, g.g_bar, marker="osv^"[n_ % 4], ms=3, ls="-" if k == "H" else "--", color=KIND_COLOR[k], label=f"{t} ({k})")
                ax.scatter(g.budget, g.g_raw, s=8, color=KIND_COLOR[k], alpha=.35)
            ax.set_xscale("log")
            ax.set_title(f"{dom.upper()}, estado entrante sigma{s}", fontsize=10)
            ax.set_xlabel("presupuesto (s, log)") if r == len(doms) - 1 else None
            ax.set_ylabel("gap de salida (%)") if c == 0 else None
            ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Perfiles de los mejoradores por estado entrante (medido e isotonica)", y=1.01, fontweight="bold")
    _save(fig, out, "fig6_perfiles_por_estado")


# --- Convergencia por iteracion ----------------------------------------------------
def fig_allocation_convergence(anytime: pd.DataFrame, out: Path, lam: float | None = None) -> None:
    """fig7: brecha de optimalidad de CP-SAT (media y banda Q25-Q75 de las corridas) frente a las ITERACIONES de la busqueda."""
    lam = anytime.lam.iloc[0] if lam is None else lam
    a, doms = anytime[anytime.lam == lam], _doms(anytime)
    leaves = [int(v) for v in sorted(a.leaves.unique())]
    fig, axes = plt.subplots(len(doms), len(leaves), figsize=(4.2 * len(leaves), 3.6 * len(doms)), squeeze=False, sharey=True)
    for r, dom in enumerate(doms):
        for c, L in enumerate(leaves):
            ax = axes[r][c]
            for n_, (klass, g) in enumerate(a[(a.domain == dom) & (a.leaves == L)].groupby("klass")):
                ax.plot(g["iter"], g.gap_mean, color=f"C{n_}", lw=1.5, label=f"{klass} (n={int(g.n_runs.iloc[0])})")
                ax.fill_between(g["iter"], g.gap_q25, g.gap_q75, color=f"C{n_}", alpha=.18, lw=0)
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=0.01)
            ax.set_ylim(0, 100)
            ax.set_title(f"{dom.upper()}, D={L.bit_length() - 1} ({L} hojas)", fontsize=10)
            ax.set_xlabel("iteraciones de busqueda (ramificaciones, log)") if r == len(doms) - 1 else None
            ax.set_ylabel("brecha de optimalidad (%)") if c == 0 else None
            ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle(f"Convergencia de CP-SAT por iteracion: media y banda Q25-Q75 (lambda = {lam:g}; 0 % = optimo probado)", y=1.01, fontweight="bold")
    _save(fig, out, "fig7_convergencia_asignacion")


def fig_benders_convergence(hist: pd.DataFrame, out: Path) -> None:
    """fig11: cota inferior (maestro) y cota superior (subproblema) de Benders por ronda de cortes, por dominio y numero de hojas."""
    keys = hist.groupby(["domain", "leaves", "lam"]).ngroup().max() + 1
    fig, axes = plt.subplots(1, keys, figsize=(4.2 * keys, 3.6), squeeze=False)
    for ax, ((dom, L, lam), g) in zip(axes[0], hist.groupby(["domain", "leaves", "lam"])):
        ax.plot(g["iter"], g.lb, color="#0072B2", label="cota inferior (maestro)")
        ax.plot(g["iter"], g.ub, color="#D55E00", ls="--", label="cota superior (subproblema)")
        ax.set_title(f"{dom.upper()}, {L} hojas, lambda={lam:g}", fontsize=9)
        ax.set_xlabel("iteracion de Benders")
        ax.set_ylabel("objetivo de la relajacion")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Convergencia de Benders por iteracion", y=1.03, fontweight="bold")
    _save(fig, out, "fig11_convergencia_benders")


# --- Asignacion ----------------------------------------------------------------------
def fig_pareto(runs: pd.DataFrame, out: Path, name: str = "fig8_frontera_pareto") -> None:
    """Frontera costo-calidad al barrer lambda: CPU predicha total frente al gap final predicho de la asignacion optima."""
    r = runs[runs.status.isin(["OPTIMAL", "FEASIBLE"])]
    if r.lam.nunique() < 2:
        return
    top, doms = r.leaves.max(), _doms(r)
    fig, axes = plt.subplots(1, len(doms), figsize=(5.6 * len(doms), 4.2), squeeze=False)
    for ax, dom in zip(axes[0], doms):
        for n_, (klass, g) in enumerate(r[(r.domain == dom) & (r.leaves == top)].groupby("klass")):
            m = g.groupby("lam").agg(cost=("cost", "mean"), gap=("gap_final", "mean")).sort_index()
            ax.plot(m.gap, m.cost, marker="o", ms=4, color=f"C{n_}", label=klass)
            for lam_, row in m.iterrows():
                ax.annotate(f"{lam_:g}", (row.gap, row.cost), fontsize=6, xytext=(3, 3), textcoords="offset points", color=f"C{n_}")
        ax.set_xlabel("gap final predicho (%)")
        ax.set_ylabel("CPU predicha total (s)")
        ax.set_title(f"{dom.upper()}, {top} hojas")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Frontera costo-calidad al variar lambda (etiquetas = lambda)", y=1.02, fontweight="bold")
    _save(fig, out, name)


def fig_time_to_optimum(tto: pd.DataFrame, out: Path) -> None:
    """fig7b: tiempo de CPU al optimo probado (mediana, IQR) por profundidad D y lambda."""
    doms = _doms(tto)
    fig, axes = plt.subplots(1, len(doms), figsize=(5.6 * len(doms), 3.8), squeeze=False)
    for ax, dom in zip(axes[0], doms):
        for n_, (D, g) in enumerate(tto[tto.domain == dom].groupby("depth")):
            m = g.groupby("lam").agg(med=("t_opt_median", "median"), lo=("t_opt_q25", "median"), hi=("t_opt_q75", "median")).sort_index()
            ax.errorbar(m.index, m.med, yerr=[(m.med - m.lo).clip(lower=0), (m.hi - m.med).clip(lower=0)], marker="o", ms=4,
                        color=f"C{n_}", capsize=2, label=f"D={D}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("lambda")
        ax.set_ylabel("CPU al optimo probado (s)")
        ax.set_title(dom.upper())
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Tiempo al optimo probado de CP-SAT (mediana e IQR entre corridas)", y=1.02, fontweight="bold")
    _save(fig, out, "fig7b_tiempo_al_optimo")


# --- Racing ----------------------------------------------------------------------------
def fig_racing_correlation(rk: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    """fig9: rango de referencia R_full (evaluacion completa) frente a R_race (racing + capping), por dominio."""
    doms = list(rk.domain.unique())
    fig, axes = plt.subplots(1, len(doms), figsize=(4.8 * len(doms), 4.4), squeeze=False)
    for ax, dom in zip(axes[0], doms):
        d = rk[rk.domain == dom]
        ax.scatter(d.rank_full, d.rank_race, s=28, color="tab:green", alpha=.85)
        ax.plot([1, len(d)], [1, len(d)], "k--", lw=.8)
        s = summary[summary.domain == dom].iloc[0]
        ax.set_title(f"{dom.upper()}: rho de Spearman = {s.get('live_spearman', s.spearman_replay):.2f}  (criterio >= 0,85)", fontsize=10)
        ax.set_xlabel("rango con evaluacion completa R_full")
        ax.set_ylabel("rango con racing + capping R_race")
    fig.suptitle("OE4: fidelidad del ranking de las candidatas", y=1.01, fontweight="bold")
    _save(fig, out, "fig9_correlacion_racing")


def fig_racing_calibration(cal: pd.DataFrame, out: Path) -> None:
    """fig10: Spearman frente al ahorro de CPU de diseno para cada configuracion calibrada."""
    doms = list(cal.domain.unique())
    fig, axes = plt.subplots(1, len(doms), figsize=(5.2 * len(doms), 4.2), squeeze=False)
    mk = {"racing+capping": "o", "capping": "s", "racing": "^"}
    for ax, dom in zip(axes[0], doms):
        for m, x in cal[cal.domain == dom].groupby("mode"):
            ax.scatter(100 * x.saving, x.spearman, marker=mk[m], s=36, alpha=.85, label=m)
        ax.axhline(.85, color="r", lw=.8, ls=":")
        ax.axvline(30, color="r", lw=.8, ls=":")
        ax.set_xlabel("reduccion del CPU de diseno (%)")
        ax.set_ylabel("rho de Spearman")
        ax.set_title(dom.upper())
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("OE4: calibracion (exito arriba a la derecha de las lineas rojas)", y=1.01, fontweight="bold")
    _save(fig, out, "fig10_calibracion_racing")
