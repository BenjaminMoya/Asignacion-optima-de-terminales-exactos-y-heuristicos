"""Graficos de contraste de dominios (BPP vs PFSP) y de metodologias (heuristico vs exacto)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paleta Okabe-Ito (apta daltonismo). Color = terminal; linea continua = heuristico, discontinua = exacto.
KIND_COLOR = {"H": "#0072B2", "E": "#D55E00"}
DOM_NAME = {"bpp": "BPP (Falkenauer)", "pfsp": "PFSP (Taillard-style)"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "figure.dpi": 110})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig_domain_contrast(df: pd.DataFrame, out: Path):
    """Gap medio vs presupuesto, un panel por dominio (escalas propias), mismo eje de terminales."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, dom in zip(axes, ("bpp", "pfsp")):
        d = df[(df.domain == dom) & (df.role == "improver")]
        base = df[(df.domain == dom)].base_gap.mean()
        for n_, ((t, k), g) in enumerate(d.groupby(["terminal", "kind"])):
            m = g.groupby("budget").gap.mean()
            ax.plot(m.index, m.values, marker="o", ls="-" if k == "H" else "--", color=KIND_COLOR[k], alpha=.9)
            ax.annotate(t, (m.index[-1], m.values[-1]), xytext=(4, (n_ % 2) * 9 - 4), textcoords="offset points", fontsize=8,
                        color=KIND_COLOR[k], va="center")
        ax.axhline(base, color="grey", ls=":", lw=1)
        ax.text(d.budget.min(), base, " solucion inicial (FFD / NEH)", va="bottom", fontsize=8, color="grey")
        ax.set_xscale("log")
        ax.set_title(DOM_NAME[dom])
        ax.set_xlabel("presupuesto por terminal (s, escala log)")
        ax.set_ylabel("gap medio (%)")
        ax.set_xlim(right=d.budget.max() * 2.2)
    axes[0].plot([], [], color=KIND_COLOR["H"], label="heuristico")
    axes[0].plot([], [], "--", color=KIND_COLOR["E"], label="exacto")
    axes[0].legend(frameon=False, loc="center left")
    fig.suptitle("Contraste de dominios: gap vs presupuesto", y=1.02, fontweight="bold")
    _save(fig, out, "fig1_contraste_dominios")


def fig_method_contrast(df: pd.DataFrame, out: Path):
    """Heuristico vs exacto: mejora sobre la solucion inicial (puntos porcentuales de gap) y censura."""
    d = df[df.role == "improver"].copy()
    d["mejora_pp"] = d.base_gap - d.gap
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    budgets = sorted(d.budget.unique())
    w = .35
    for ax, dom in zip(axes[:2], ("bpp", "pfsp")):
        for j, k in enumerate("HE"):
            data = [d[(d.domain == dom) & (d.kind == k) & (d.budget == b)].mejora_pp.values for b in budgets]
            pos = np.arange(len(budgets)) + (j - .5) * w
            bp = ax.boxplot(data, positions=pos, widths=w * .9, patch_artist=True, showfliers=False)
            for box in bp["boxes"]:
                box.set(facecolor=KIND_COLOR[k], alpha=.55, edgecolor=KIND_COLOR[k])
            for el in ("medians",):
                for l in bp[el]:
                    l.set(color="black")
            ax.plot([], [], "s", color=KIND_COLOR[k], alpha=.6, label="heuristico" if k == "H" else "exacto")
        ax.set_xticks(range(len(budgets)), [f"{b:g}" for b in budgets])
        ax.set_xlabel("presupuesto (s)")
        ax.set_ylabel("mejora vs solucion inicial (pp de gap)")
        ax.set_title(DOM_NAME[dom])
    axes[0].legend(frameon=False)
    c = d.groupby(["domain", "kind", "budget"]).censored.mean().mul(100).reset_index()
    for dom, ls in (("bpp", "-"), ("pfsp", ":")):
        for k in "HE":
            s = c[(c.domain == dom) & (c.kind == k)]
            axes[2].plot(s.budget, s.censored, ls=ls, marker="o", color=KIND_COLOR[k],
                         label=f"{dom.upper()} {'heur.' if k == 'H' else 'exacto'}")
    axes[2].set_xscale("log")
    axes[2].set_ylim(-3, 103)
    axes[2].set_xlabel("presupuesto (s, escala log)")
    axes[2].set_ylabel("corridas censuradas (%)")
    axes[2].set_title("Censura por tiempo limite")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Contraste de metodologias: terminales heuristicos vs exactos", y=1.02, fontweight="bold")
    _save(fig, out, "fig2_contraste_metodologias")


def fig_pareto(df: pd.DataFrame, out: Path):
    """Eficiencia: CPU medio (x) vs gap medio (y) por terminal y presupuesto; marcador = dominio."""
    d = df[df.role == "improver"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, dom in zip(axes, ("bpp", "pfsp")):
        g = d[d.domain == dom].groupby(["terminal", "kind", "budget"]).agg(cpu=("cpu_time", "mean"), gap=("gap", "mean")).reset_index()
        for (t, k), s in g.groupby(["terminal", "kind"]):
            ax.plot(s.cpu, s.gap, marker="o" if k == "H" else "s", ls="-" if k == "H" else "--", color=KIND_COLOR[k], alpha=.85)
            ax.annotate(t, (s.cpu.iloc[-1], s.gap.iloc[-1]), xytext=(4, 3), textcoords="offset points", fontsize=8, color=KIND_COLOR[k])
        ax.set_xscale("log")
        ax.set_xlabel("CPU medio por ejecucion (s, log)")
        ax.set_ylabel("gap medio (%)")
        ax.set_title(DOM_NAME[dom])
    fig.suptitle("Frontera costo-calidad por terminal (cada punto = un presupuesto)", y=1.02, fontweight="bold")
    _save(fig, out, "fig3_frontera_costo_calidad")


def fig_class_heatmap(df: pd.DataFrame, out: Path, budget: float = 0.25):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, dom in zip(axes, ("bpp", "pfsp")):
        d = df[(df.domain == dom) & ((df.budget == budget) | (df.role == "builder"))]
        p = d.pivot_table(index="terminal", columns="klass", values="gap", aggfunc="mean")
        p = p.loc[p.mean(axis=1).sort_values().index]
        im = ax.imshow(p.values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(p.shape[1]), p.columns)
        ax.set_yticks(range(p.shape[0]), [f"{t} ({'E' if d[d.terminal == t].kind.iloc[0] == 'E' else 'H'})" for t in p.index])
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = p.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > np.nanmax(p.values) * .6 else "black", fontsize=9)
        ax.grid(False)
        ax.set_title(f"{DOM_NAME[dom]} - gap medio (%), presupuesto {budget:g}s")
        fig.colorbar(im, ax=ax, shrink=.8)
    _save(fig, out, "fig4_gap_por_clase")


def fig_trees(validity: pd.DataFrame, trees: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    v = validity.groupby("domain").valid.agg(["sum", "count"])
    axes[0].bar([DOM_NAME[d] for d in v.index], v["sum"] / v["count"] * 100, color="#009E73")
    for i, (s, c) in enumerate(zip(v["sum"], v["count"])):
        axes[0].text(i, 50, f"{s}/{c}", ha="center", color="white", fontweight="bold")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("arboles validos (%)")
    axes[0].set_title("Validez tipada en 1000 muestras")
    for dom, c in (("bpp", "#0072B2"), ("pfsp", "#D55E00")):
        s = validity[validity.domain == dom].groupby("depth").size()
        axes[1].plot(s.index, s.values, marker="o", color=c, label=dom.upper())
    axes[1].set_xlabel("profundidad del arbol")
    axes[1].set_ylabel("n.º de arboles")
    axes[1].set_title("Distribucion de profundidad")
    axes[1].legend(frameon=False)
    trees = trees.assign(grupo=np.where(trees.n_exact > 0, "con exactos", "solo heuristicos"))
    for j, g in enumerate(["solo heuristicos", "con exactos"]):
        for i, dom in enumerate(("bpp", "pfsp")):
            x = trees[(trees.domain == dom) & (trees.grupo == g)].gap.values
            if len(x):
                bp = axes[2].boxplot([x], positions=[i + (j - .5) * .35], widths=.3, patch_artist=True, showfliers=False)
                col = KIND_COLOR["E" if j else "H"]
                bp["boxes"][0].set(facecolor=col, alpha=.55, edgecolor=col)
                bp["medians"][0].set(color="black")
    axes[2].set_xticks([0, 1], ["BPP", "PFSP"])
    axes[2].plot([], "s", color=KIND_COLOR["H"], alpha=.6, label="solo heuristicos")
    axes[2].plot([], "s", color=KIND_COLOR["E"], alpha=.6, label="con exactos")
    axes[2].legend(frameon=False)
    axes[2].set_ylabel("gap vs mejor arbol de la muestra (%)")
    axes[2].set_title("Arboles aleatorios ejecutados")
    _save(fig, out, "fig5_arboles")


def fig_convergence_budget(df: pd.DataFrame, out: Path):
    """Convergencia de calidad vs presupuesto de CPU: media e IC 95 % (t de Student) entre corridas, eje x log."""
    from scipy import stats
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, dom in zip(axes, ("bpp", "pfsp")):
        d = df[(df.domain == dom) & (df.role == "improver")]
        for n_, ((t, k), g) in enumerate(d.groupby(["terminal", "kind"])):
            by = g.groupby("budget").gap
            m, sd, n = by.mean(), by.std(ddof=1).fillna(0), by.count()
            ci = stats.t.ppf(.975, (n - 1).clip(lower=1)) * sd / np.sqrt(n)
            ax.plot(m.index, m.values, marker="osv^"[n_ % 4], ms=4, ls="-" if k == "H" else "--", color=KIND_COLOR[k], label=f"{t} ({k})")
            ax.fill_between(m.index, (m - ci).clip(lower=0), m + ci, color=KIND_COLOR[k], alpha=.12)
        ax.set_xscale("log")
        ax.set_xlabel("presupuesto de CPU (s, log)")
        ax.set_ylabel("gap (%) - media e IC 95 %")
        ax.set_title(DOM_NAME[dom])
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Curvas de convergencia por terminal (gap vs presupuesto)", y=1.02, fontweight="bold")
    _save(fig, out, "fig6_convergencia_terminales")


def _series(g: pd.DataFrame):
    """Serie incumbente/cota con arrastre hacia adelante, extendida hasta el fin de la corrida."""
    g = g.sort_values("t")
    t_end = g.t.max()
    inc, bd = g.incumbent.ffill(), g.bound.ffill().clip(lower=0)
    return g.t.clip(lower=1e-3).values, inc.values, bd.values, t_end


def fig_allocation_convergence(conv: pd.DataFrame, sols: pd.DataFrame, out: Path):
    """Convergencia de CP-SAT (semilla 0): (a) incumbente y cota relativos al mejor valor hallado (-> 1 al probar optimo);
    (b) brecha de optimalidad (%) vs tiempo para los modelos grandes. Eje x logaritmico."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    c0 = conv[conv.seed == 0]
    Lmax = c0.leaves.max()
    cmap = plt.get_cmap("tab10")
    for n_, ((dom, klass), g) in enumerate(c0[c0.leaves == Lmax].groupby(["domain", "klass"])):
        t, inc, bd, t_end = _series(g)
        if not np.isfinite(inc).any():
            continue
        best = np.nanmin(inc)
        col = cmap(n_)
        axes[0].step(np.append(t, t_end), np.append(inc, inc[-1]) / best, where="post", color=col, label=f"{dom.upper()} {klass}")
        axes[0].step(np.append(t, t_end), np.append(bd, bd[-1]) / best, where="post", color=col, ls="--")
    axes[0].set_xscale("log")
    axes[0].set_ylim(0.0, 1.1)
    axes[0].axhline(1, color="grey", lw=.8)
    axes[0].set_xlabel("tiempo de pared (s, log)")
    axes[0].set_ylabel("valor / mejor incumbente")
    axes[0].set_title(f"Incumbente (continuo) y cota (discontinuo), L = {Lmax}")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    big = sorted(c0.leaves.unique())[-2:]
    for (dom, klass, L), g in c0[c0.leaves.isin(big)].groupby(["domain", "klass", "leaves"]):
        t, inc, bd, t_end = _series(g)
        gap = np.where(np.isfinite(inc), (inc - bd) / np.maximum(np.abs(inc), 1e-9) * 100, 100.0)
        axes[1].step(np.append(t, t_end), np.append(gap, gap[-1]).clip(0, 100), where="post", lw=1.4,
                     color=KIND_COLOR["H" if dom == "bpp" else "E"], ls="-" if L == big[-1] else ":", alpha=.85)
    axes[1].plot([], color=KIND_COLOR["H"], label="BPP")
    axes[1].plot([], color=KIND_COLOR["E"], label="PFSP")
    axes[1].plot([], "k-", label=f"L = {big[-1]}")
    axes[1].plot([], "k:", label=f"L = {big[0]}")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("tiempo de pared (s, log)")
    axes[1].set_ylabel("brecha de optimalidad (%)")
    axes[1].set_title("Brecha incumbente-cota (0 % = optimo probado)")
    fig.suptitle(f"Convergencia de CP-SAT (modelo de asignacion). Estados finales: {sols.groupby('status').size().to_dict()}",
                 y=1.02, fontweight="bold")
    _save(fig, out, "fig7_convergencia_asignacion")
