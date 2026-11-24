"""Datos para pruebas: recortes de instancias OFICIALES y tablas sinteticas (nunca datos generados por corridas)."""
import numpy as np
import pandas as pd

from src.core.instance import BPPInstance, PFSPInstance
from src.core.official import load_bpp, load_pfsp

_B, _P = load_bpp(), load_pfsp()


def bpp_official(klass: str, idx: int = 0) -> BPPInstance:
    return [i for i in _B if i.klass == klass][idx]


def bpp_head(klass: str, n: int, idx: int = 0) -> BPPInstance:
    """Primeros n items de una instancia oficial (misma capacidad)."""
    o = bpp_official(klass, idx)
    return BPPInstance(f"{o.name}_head{n}", o.capacity, o.sizes[:n], klass=klass)


def pfsp_head(klass: str, n: int, m: int | None = None, idx: int = 0) -> PFSPInstance:
    """Primeros n trabajos (y m maquinas) de una instancia oficial de Taillard."""
    o = [i for i in _P if i.klass == klass][idx]
    mm = m or o.m
    return PFSPInstance(f"{o.name}_{n}x{mm}", tuple(tuple(r[:mm]) for r in o.p[:n]), klass=klass)


def synthetic_cells(seed: int = 0, budgets=(0.05, 0.1, 0.25, 0.5)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Celdas de perfilado sinteticas con cadena de estados s1..s4 (terminales reales de BPP) y su gap por estado."""
    r, rows = np.random.default_rng(seed), []
    base = dict(domain="bpp", klass="u120", partition="train", overrun_rate=0.0)
    for t in ("FFD", "BFD"):
        rows.append(dict(base, terminal=t, kind="H", role="builder", budget=0.0, state_in=0, tau=int(r.integers(1, 3)),
                         c_cpu=0.01, g_bar=float(r.uniform(4, 9))))
    for t, k in (("SwapLS", "H"), ("LNS", "H"), ("CPSAT", "E"), ("SubMIP_HiGHS", "E")):
        for s in (1, 2, 3):
            for b in budgets:
                so = min(4, s + int(r.integers(0, 2) + (b >= 0.25)))
                g = 0.0 if so == 4 else float(max(0.05, 6 - 1.5 * so - b + r.normal(0, .2)))
                rows.append(dict(base, terminal=t, kind=k, role="improver", budget=b, state_in=s, tau=so,
                                 c_cpu=b * float(r.uniform(.5, 1)), g_bar=g))
    sg = pd.DataFrame(dict(domain="bpp", klass="u120", state=[1, 2, 3], g_state=[10.0, 3.0, 0.5]))
    return pd.DataFrame(rows), sg
