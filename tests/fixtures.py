"""Instancias pequenas para pruebas, derivadas SOLO de las instancias oficiales (recortes de official_instances/)."""
import numpy as np
import pandas as pd

from src.allocation.cp_model import NULL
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


def synthetic_options(seed: int = 0) -> pd.DataFrame:
    """Tabla de opciones sintetica con cadena de estados (terminales reales de BPP) para probar el modelo sin datos generados."""
    r, rows = np.random.default_rng(seed), []
    for t in ("FFD", "BFD"):
        rows.append(dict(terminal=t, kind="H", role="builder", budget=0.0, s_in=0, s_out=int(r.integers(1, 3)), c=0.01, g=float(r.uniform(4, 9))))
    for t, k in (("SwapLS", "H"), ("LNS", "H"), ("CPSAT", "E"), ("SubMIP_HiGHS", "E")):
        for s in (1, 2, 3):
            for b in (0.05, 0.1, 0.25, 0.5):
                so = min(3, s + int(r.integers(0, 2) + (b >= 0.25)))
                rows.append(dict(terminal=t, kind=k, role="improver", budget=b, s_in=s, s_out=so,
                                 c=b * float(r.uniform(.5, 1)), g=float(max(0.05, 6 - 1.5 * so - b + r.normal(0, .2)))))
    for s, g in ((1, 10.0), (2, 3.0), (3, 0.5)):
        rows.append(dict(terminal=NULL, kind="-", role="null", budget=0.0, s_in=s, s_out=s, c=0.0, g=g))
    return pd.DataFrame(rows)
