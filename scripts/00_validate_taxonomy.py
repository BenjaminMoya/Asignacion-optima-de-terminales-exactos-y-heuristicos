"""OE1: valida la matriz de literatura (>=40 trabajos, 4 ejes) y grafica la distribucion por eje."""
import sys

import pandas as pd
import yaml

import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.config import ROOT as R  # noqa: E402
tax = yaml.safe_load((R / "config/taxonomy.yaml").read_text(encoding="utf8"))
df = pd.read_csv(R / "data/literature/matriz_literatura.csv")
axes = list(tax["ejes"])
print(f"Trabajos clasificados: {len(df)} / {tax['meta_minima']}")
bad = [(i, a) for i, r in df.iterrows() for a in axes if r[a] not in tax["ejes"][a]]
print(f"Filas con valores fuera de taxonomia: {len(bad)}")
if len(df):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
    for a, x in zip(axes, ax):
        df[a].value_counts().reindex(tax["ejes"][a]).fillna(0).plot.barh(ax=x, color="#0072B2", title=a)
    plt.tight_layout(); (R / "results/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig(R / "results/figures/fig0_taxonomia_literatura.png", dpi=150)  # OE1, fuera del pipeline experimental
sys.exit(0 if len(df) >= tax["meta_minima"] and not bad else 1)
