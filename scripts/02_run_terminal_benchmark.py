"""Perfilado de terminales (gap y CPU por dominio, clase, presupuesto y semilla) -> results/processed/terminal_benchmark.csv

Modos:  --quick (humo, ~1 min) | por defecto (~1 min, 3 inst/clase, 3 semillas) | --full (V2: 21 instancias/dominio,
30 semillas, grilla de 8 presupuestos; horas). Reanudable: las corridas ya hechas se leen de results/raw_runs/profiling_<modo>.jsonl.
"""
import argparse
import time

import _common
from src.analysis.benchmark import GRID_FULL, GRID_QUICK, build_instances, run_terminal_benchmark

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=3, help="procesos (1 por nucleo fisico; V2: 3)")
    ap.add_argument("--fresh", action="store_true", help="ignora el checkpoint y empieza de cero")
    a = ap.parse_args()
    mode = "full" if a.full else "quick" if a.quick else "std"
    per_class, seeds, grid = {"full": (7, range(30), GRID_FULL), "quick": (1, (0,), GRID_QUICK),
                              "std": (3, (0, 1, 2), GRID_QUICK)}[mode]
    ck = _common.ROOT / f"results/raw_runs/profiling_{mode}.jsonl"
    ck.parent.mkdir(parents=True, exist_ok=True)
    if a.fresh and ck.exists():
        ck.unlink()
    t0 = time.time()
    df = run_terminal_benchmark(build_instances(per_class), budgets=grid, seeds=tuple(seeds), workers=a.workers, ckpt=ck)
    out = _common.ROOT / "results/processed/terminal_benchmark.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} corridas ({mode}) en {time.time()-t0:.0f}s -> {out}")
