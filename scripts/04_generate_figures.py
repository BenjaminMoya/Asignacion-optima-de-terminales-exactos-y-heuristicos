"""Genera las figuras de la experimentacion a partir de results/processed y data/profiling_tables."""
import pandas as pd

import _common
from src.analysis import plots

R = _common.ROOT
proc, figs, prof = R / "results/processed", R / "results/figures", R / "data/profiling_tables"
cells = pd.concat([pd.read_csv(prof / f"{d}_profiles.csv") for d in ("bpp", "pfsp") if (prof / f"{d}_profiles.csv").exists()])
plots.fig_profiles_by_state(cells, figs)
if (proc / "allocation_anytime.csv").exists():
    runs = pd.read_csv(proc / "allocation_runs.csv")
    plots.fig_allocation_convergence(pd.read_csv(proc / "allocation_anytime.csv"), figs)
    plots.fig_pareto(runs, figs)
    plots.fig_time_to_optimum(pd.read_csv(proc / "allocation_time_to_optimum.csv"), figs)
if (proc / "benders_convergence.csv").exists():
    plots.fig_benders_convergence(pd.read_csv(proc / "benders_convergence.csv"), figs)
print("figuras en", figs)
