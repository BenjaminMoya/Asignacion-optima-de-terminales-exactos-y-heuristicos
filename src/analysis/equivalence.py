"""Equivalencia distribucional de las instancias de prueba nuevas con las oficiales de su clase (D35).

Preespecificada antes de generar: descriptores que no dependen de los metodos de la tesis y un algoritmo de referencia
ajeno a los arboles. Por clase y descriptor, permutacion de dos muestras (nuevas frente a TODAS las oficiales de la clase)
con Holm por dominio. Regla: si alguna clase difiere se informa como limitacion; NO se regenera.
- BPP: desviacion estandar y asimetria de los tamanos, fraccion de items mayores que C/3 (la media es C/3 por
  construccion en ambas) y gap de FFD respecto de n/3 (%).
- PFSP: media y desviacion de los tiempos, cota inferior de Taillard / (suma de tiempos / m) y gap de NEH respecto de la
  cota inferior (%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.statistical.stats_utils import holm, perm_two_sample

__all__ = ["descriptors", "equivalence"]


def descriptors(inst) -> dict:
    from src.terminals import make_terminal
    if inst.domain == "bpp":
        s = np.asarray(inst.sizes, float)
        ffd = make_terminal("bpp", "FFD").execute(inst, None, 10.0, 0).cost
        return dict(sd=float(s.std()), skew=float(stats.skew(s)), frac_large=float(np.mean(s > inst.capacity / 3)),
                    gap_ffd=100 * (ffd - inst.known_opt) / inst.known_opt)
    p = np.asarray(inst.p, float)
    lb = inst.lower_bound
    neh = make_terminal("pfsp", "NEH").execute(inst, None, 60.0, 0).cost
    return dict(mean=float(p.mean()), sd=float(p.std()), lb_ratio=lb / (p.sum() / inst.m), gap_neh_lb=100 * (neh - lb) / lb)


def equivalence(new: list, official: list, n_mc: int, alpha: float) -> pd.DataFrame:
    """Una fila por (clase, descriptor): medias, p de permutacion, p de Holm (por dominio) y si difiere."""
    dn = pd.DataFrame([dict(klass=i.klass, **descriptors(i)) for i in new])
    do = pd.DataFrame([dict(klass=i.klass, **descriptors(i)) for i in official])
    rows = []
    for klass in sorted(dn.klass.unique()):
        a, b = dn[dn.klass == klass], do[do.klass == klass]
        for d in [c for c in dn.columns if c != "klass"]:
            rows.append(dict(klass=klass, descriptor=d, n_new=len(a), n_official=len(b), mean_new=a[d].mean(),
                             mean_official=b[d].mean(), p=perm_two_sample(a[d], b[d], n_mc)))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.tolist())
    t["differs"] = t.p_holm < alpha
    return t
