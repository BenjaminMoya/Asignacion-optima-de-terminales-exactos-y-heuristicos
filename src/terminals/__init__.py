"""Registro de terminales por dominio.

Los parametros de los exactos (tamano del subproblema) y la reserva de tiempo de los solvers salen del piloto de censura
(etapa `pilot`) y se fijan con `configure`, que tambien los deja en una variable de entorno para que los hereden los
procesos hijos del pool. Sin configurar, valen los valores por omision de cada clase.
"""
from __future__ import annotations

import json
import os

from src.terminals.bpp.exact import BPPCPSat, BPPSubMIP
from src.terminals.bpp.heuristics import BFD, FFD, LNS, SwapLS
from src.terminals.pfsp.exact import PFSPBnBWindow, PFSPCPSatWindow
from src.terminals.pfsp.heuristics import NEH, IteratedGreedy, InsertionLS, Palmer

_FACTORIES = {
    "bpp": {"FFD": FFD, "BFD": BFD, "SwapLS": SwapLS, "LNS": LNS, "CPSAT": BPPCPSat, "SubMIP_HiGHS": BPPSubMIP},
    "pfsp": {"NEH": NEH, "Palmer": Palmer, "InsertionLS": InsertionLS, "IG": IteratedGreedy,
             "CPSAT_Window": PFSPCPSatWindow, "BnB_Window": PFSPBnBWindow},
}
DEFAULTS = {("bpp", "CPSAT"): {"m": 8}}
_ENV = "TESIS_TERMINAL_PARAMS"


def configure(params: dict | None = None, reserve_frac: float = 0.2, reserve_max: float = 0.05) -> None:
    """params: {'bpp': {'CPSAT': {'m': 6}}, 'pfsp': {...}}. Se propaga a los procesos hijos por entorno."""
    os.environ[_ENV] = json.dumps(dict(params=params or {}, reserve=[reserve_frac, reserve_max]))


def _state() -> dict:
    return json.loads(os.environ.get(_ENV, '{"params": {}, "reserve": [0.2, 0.05]}'))


def reserve() -> tuple[float, float]:
    return tuple(_state()["reserve"])


def params_of(domain: str, name: str) -> dict:
    return {**DEFAULTS.get((domain, name), {}), **_state()["params"].get(domain, {}).get(name, {})}


def terminal_names(domain: str) -> list[str]:
    return list(_FACTORIES[domain])


def make_terminal(domain: str, name: str, **kw):
    return _FACTORIES[domain][name](**{**params_of(domain, name), **kw})


def all_terminals(domain: str, **kw) -> dict:
    return {n: make_terminal(domain, n, **kw) for n in _FACTORIES[domain]}
