"""Tablas de perfilado (c_bar con PAR10, g_bar) por dominio, clase, terminal y presupuesto (propuesta V2, sec. 2.3)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TAU = 1.0  # gap objetivo (%): una corrida "alcanza" el objetivo si gap <= TAU; si no, cuesta 10 x presupuesto (PAR10)


def build_profile_tables(df: pd.DataFrame, tau: float = TAU) -> pd.DataFrame:
    """c_bar = media de CPU con PAR10 (CPU si gap<=tau, 10*presupuesto si no); g_bar = gap medio (%).
    Los constructivos (presupuesto 0) usan su CPU real y se penalizan con 10*max(CPU, 1 ms) si no alcanzan tau."""
    d = df.copy()
    ok = d.gap <= tau
    cap = d.budget.where(d.budget > 0, d.cpu_time.clip(lower=1e-3))
    d["par10"] = d.cpu_time.where(ok, 10 * cap)
    g = d.groupby(["domain", "klass", "terminal", "kind", "role", "budget"])
    return g.agg(c_bar=("par10", "mean"), g_bar=("gap", "mean"), cpu_mean=("cpu_time", "mean"),
                 censored_rate=("censored", "mean"), success_rate=("gap", lambda s: (s <= tau).mean()),
                 n=("gap", "size")).reset_index()


def export_profile_tables(df: pd.DataFrame, out_dir: Path, tau: float = TAU) -> pd.DataFrame:
    t = build_profile_tables(df, tau)
    out_dir.mkdir(parents=True, exist_ok=True)
    for dom, g in t.groupby("domain"):
        g.to_csv(out_dir / f"{dom}_profiles.csv", index=False)
        try:
            g.to_parquet(out_dir / f"{dom}_profiles.parquet", index=False)
        except ImportError:  # sin pyarrow: el CSV basta
            pass
    return t
