"""Genera los graficos de contraste de dominios y metodologias + tablas resumen (Markdown)."""
import pandas as pd

import _common
from src.analysis import plots

R = _common.ROOT
proc, figs = R / "results/processed", R / "results/figures"
df = pd.read_csv(proc / "terminal_benchmark.csv")
plots.fig_domain_contrast(df, figs)
plots.fig_method_contrast(df, figs)
plots.fig_pareto(df, figs)
plots.fig_class_heatmap(df, figs)
plots.fig_convergence_budget(df, figs)
if (proc / "tree_validity.csv").exists() and (proc / "tree_benchmark.csv").exists():
    plots.fig_trees(pd.read_csv(proc / "tree_validity.csv"), pd.read_csv(proc / "tree_benchmark.csv"), figs)

t = df.groupby(["domain", "terminal", "kind", "budget"]).agg(
    gap_medio=("gap", "mean"), gap_inicial=("base_gap", "mean"), cpu_medio_s=("cpu_time", "mean"),
    censura_pct=("censored", lambda s: 100 * s.mean()), n=("gap", "size")).round(3).reset_index()
t.to_csv(proc / "summary_terminals.csv", index=False)
(proc / "summary_terminals.md").write_text(t.to_markdown(index=False), encoding="utf8")
if (proc / "allocation_convergence.csv").exists():
    plots.fig_allocation_convergence(pd.read_csv(proc / "allocation_convergence.csv"),
                                     pd.read_csv(proc / "allocation_solutions.csv"), figs)
print("figuras en", figs)
