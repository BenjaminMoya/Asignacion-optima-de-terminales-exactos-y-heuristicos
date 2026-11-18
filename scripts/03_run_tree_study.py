"""Validez de 1000 arboles tipados por dominio + ejecucion de arboles aleatorios sobre instancias."""
import argparse

import _common
from src.analysis.benchmark import build_instances, run_tree_benchmark, validity_study

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    out = _common.ROOT / "results/processed"
    out.mkdir(parents=True, exist_ok=True)
    v = validity_study(1000)
    v.to_csv(out / "tree_validity.csv", index=False)
    print(v.groupby("domain").valid.agg(["sum", "count"]))
    insts = [i for i in build_instances(1) if i.klass in ("u120", "t120", "20x10", "50x10")]
    df = run_tree_benchmark(insts, a.trees, a.workers)
    df.to_csv(out / "tree_benchmark.csv", index=False)
    print(len(df), "ejecuciones de arboles")
