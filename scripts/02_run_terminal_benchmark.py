"""Perfilado por estado de los terminales (V8) sobre instancias de ENTRENAMIENTO.

Modos:  --quick (humo: 1 instancia/clase, 1 semilla, 3 niveles) | por defecto (3 instancias, 3 semillas, 5 niveles) |
        --full (todas las instancias de entrenamiento, 30 semillas, 15 niveles de THETA; horas).
Reanudable: corridas y pools de soluciones entrantes se guardan en results/raw_runs/ (profiling_v8_<modo>.jsonl, pool_v8_<modo>.json).
Salidas: results/processed/terminal_benchmark.csv y data/profiling_tables/<dom>_{profiles,confusion,state_gap}.csv
"""
import argparse
import time

import _common
from src.analysis.benchmark import BUDGET_SETS, build_pools, run_terminal_benchmark, train_instances
from src.profiling.exporter import export_profile_tables

R = _common.ROOT

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=3, help="procesos (1 por nucleo fisico)")
    ap.add_argument("--fresh", action="store_true", help="ignora el checkpoint y los pools y empieza de cero")
    a = ap.parse_args()
    mode = "full" if a.full else "quick" if a.quick else "std"
    per_class, seeds, ref = {"full": (None, range(30), 10.0), "quick": (1, (0,), 2.0), "std": (3, (0, 1, 2), 2.0)}[mode]
    ck, pool_path = R / f"results/raw_runs/profiling_v8_{mode}.jsonl", R / f"results/raw_runs/pool_v8_{mode}.json"
    ck.parent.mkdir(parents=True, exist_ok=True)
    if a.fresh:
        ck.unlink(missing_ok=True)
        pool_path.unlink(missing_ok=True)
    t0 = time.time()
    insts = train_instances(per_class)
    pools = build_pools(insts, pool_path, ref)
    runs, pool_df, bks = run_terminal_benchmark(insts, BUDGET_SETS[mode], tuple(seeds), pools, a.workers, ck)
    out = R / "results/processed"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "terminal_benchmark.csv", index=False)
    cells = export_profile_tables(runs, pool_df, bks, R / "data/profiling_tables")
    print(f"{len(runs)} corridas ({mode}), {len(cells)} celdas en {time.time() - t0:.0f}s -> {out / 'terminal_benchmark.csv'}")
    print(cells.groupby(["domain", "state_in"]).agg(celdas=("n", "size"), kappa=("kappa", "mean"), e_trans=("e_trans", "mean")).round(3))
