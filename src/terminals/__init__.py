"""Registro de terminales por dominio."""
from __future__ import annotations

from src.terminals.bpp.exact import BPPCPSat, BPPSubMIP
from src.terminals.bpp.heuristics import BFD, FFD, LNS, SwapLS
from src.terminals.pfsp.exact import PFSPBnBWindow, PFSPCPSatWindow
from src.terminals.pfsp.heuristics import NEH, IteratedGreedy, InsertionLS, Palmer

_FACTORIES = {
    "bpp": {"FFD": FFD, "BFD": BFD, "SwapLS": SwapLS, "LNS": LNS,
            "CPSAT": lambda **kw: BPPCPSat(m=8, **kw), "SubMIP_HiGHS": BPPSubMIP},
    "pfsp": {"NEH": NEH, "Palmer": Palmer, "InsertionLS": InsertionLS, "IG": IteratedGreedy,
             "CPSAT_Window": PFSPCPSatWindow, "BnB_Window": PFSPBnBWindow},
}


def terminal_names(domain: str) -> list[str]:
    return list(_FACTORIES[domain])


def make_terminal(domain: str, name: str, **kw):
    return _FACTORIES[domain][name](**kw)


def all_terminals(domain: str, **kw) -> dict:
    return {n: make_terminal(domain, n, **kw) for n in _FACTORIES[domain]}
