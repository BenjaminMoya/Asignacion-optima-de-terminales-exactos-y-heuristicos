"""OE2: validez de 1000 arboles tipados por dominio (results/processed/tree_validity.csv)."""
import _common
from src.analysis.benchmark import validity_study

if __name__ == "__main__":
    out = _common.ROOT / "results/processed"
    out.mkdir(parents=True, exist_ok=True)
    v = validity_study(1000)
    v.to_csv(out / "tree_validity.csv", index=False)
    print(v.groupby("domain").valid.agg(["sum", "count"]))
