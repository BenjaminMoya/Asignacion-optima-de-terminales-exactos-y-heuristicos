"""Estadisticas de OE3 (V8): calidad del perfilado por estado (kappa, E_trans) y comportamiento del solver de asignacion.

Entradas: data/profiling_tables/*_profiles.csv (02) y results/processed/allocation_runs.csv (05).
Salidas en results/processed/:
  stats_profiles.csv          por (dominio, estado entrante, terminal): kappa, E_trans, exito y censura medios de sus celdas
  stats_allocation.csv        por (dominio, clase, D, lambda): % optimos, mediana/IQR de CPU e iteraciones, % optimo probado < 60 s
  stats_allocation_depth.csv  Kruskal-Wallis del tiempo de CPU entre profundidades (Holm)
  stats_report.md             resumen legible
"""
import numpy as np
import pandas as pd
from scipy import stats

import _common
from src.statistical.stats_utils import holm

R = _common.ROOT
proc = R / "results/processed"
cells = pd.concat([pd.read_csv(f) for f in sorted((R / "data/profiling_tables").glob("*_profiles.csv"))])
sp = (cells.groupby(["domain", "state_in", "terminal"]).agg(cells=("n", "size"), kappa=("kappa", "mean"), e_trans=("e_trans", "mean"),
                                                            success=("success_rate", "mean"), censored=("censored_rate", "mean")).reset_index())
sp.to_csv(proc / "stats_profiles.csv", index=False)

runs = pd.read_csv(proc / "allocation_runs.csv")
runs["optimal"] = runs.status.eq("OPTIMAL")
runs["solved60"] = 100 * (runs.optimal & (runs.cpu_s < 60))   # criterio OE3: optimo PROBADO en < 60 s
al = runs.groupby(["domain", "klass", "depth", "leaves", "lam"]).agg(
    n_runs=("seed", "size"), pct_optimal=("optimal", lambda s: 100 * s.mean()), cpu_median=("cpu_s", "median"),
    cpu_q25=("cpu_s", lambda s: s.quantile(.25)), cpu_q75=("cpu_s", lambda s: s.quantile(.75)), cpu_max=("cpu_s", "max"),
    iterations_median=("iterations", "median"), solved_under_60s=("solved60", "mean"),
    first_solution_median=("first_solution_s", "median"), objective=("objective", "mean"), slack=("slack", "mean")).reset_index()
al.to_csv(proc / "stats_allocation.csv", index=False)
kw = []
for (dom, klass, lam), g in runs.groupby(["domain", "klass", "lam"]):
    groups = [x.cpu_s.values for _, x in g.groupby("depth")]
    if len(groups) >= 2 and not all(np.allclose(x, groups[0][0]) for x in groups):
        h = stats.kruskal(*groups)
        kw.append(dict(domain=dom, klass=klass, lam=lam, H=h.statistic, p=h.pvalue))
kw = pd.DataFrame(kw)
if len(kw):
    kw["p_holm"] = holm(kw.p.tolist())
kw.to_csv(proc / "stats_allocation_depth.csv", index=False)
md = ["# Estadisticas de OE3", "", "## Perfilado por estado (kappa, E_trans)", sp.round(3).to_markdown(index=False), "",
      "## Solver de asignacion (CP-SAT; objetivo comparado con el DP)", al.round(3).to_markdown(index=False), "",
      "## Kruskal-Wallis del tiempo de CPU entre profundidades", kw.round(4).to_markdown(index=False) if len(kw) else "(sin variacion)"]
(proc / "stats_report.md").write_text("\n".join(md), encoding="utf8")
print(sp.round(3).to_string(index=False))
print(f"\n{al.solved_under_60s.eq(100).sum()}/{len(al)} configuraciones con optimo probado en < 60 s en el 100 % de las corridas")
