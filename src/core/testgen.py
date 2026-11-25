"""Instancias de PRUEBA nuevas, nunca observadas (DECISIONES_DISENO_V9c.md, D34 y D35).

Salvaguardas (D35):
- Semillas: 31 bits de SHA-256("<regla>|<dominio>|<clase>|<k>") con la regla publica `partition.test_rule`; la regla y
  este codigo quedan en un commit fechado antes de generar. Se genera una sola vez y se usan TODAS las instancias.
- PFSP: generador oficial de Taillard (1993) sin modificar (tiempos U[1, 99]), mismas dimensiones que las clases. Como
  Taillard publico las instancias mas dificiles de muchas generadas (las resolvio brevemente con busqueda tabu y conservo
  las de mayor distancia a la cota inferior), se replica esa seleccion: por clase se generan `factor` x k candidatas, cada
  una se resuelve brevemente (una IG desde NEH, `seconds`) y se conservan las k de mayor gap frente a la cota inferior
  (etapa data; `select_pfsp`). La seleccion queda en `SELECTION_FILE`.
- BPP: procedimiento de tripletas de Falkenauer (1996, sec. 7.3, p. 18): capacidad 1000; un item grande; el segundo
  U[250, S/2) con S el espacio que deja el grande; el tercero completa el contenedor (optimo n/3 por construccion).
  El paper indica el grande en U[380, 490], pero los archivos oficiales no siguen ese rango (tienen items sobre 490 y
  menos de n/3 items >= 380); el rango del grande se estima con los extremos de los archivos oficiales: desde el menor
  valor del tercio de items mas grandes de cualquier instancia oficial hasta el mayor item observado (solo tamanos de
  item, ningun resultado de metodos). Los items se barajan.
"""
from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

from src.config import load
from src.core.instance import BPPInstance, gen_taillard

__all__ = ["seed_for", "large_item_range", "falkenauer_triplets", "pfsp_candidates", "select_pfsp", "new_instances"]

CAPACITY = 1000
SELECTION_FILE: Path | None = None          # lo fija Ctx.open: results/<perfil>/data/pfsp_test_selection.json


def seed_for(domain: str, klass: str, k: int, rule: str | None = None) -> int:
    """Semilla publica y determinista en [1, 2^31 - 1] (valida para el generador de Taillard)."""
    rule = rule or load()["partition"]["test_rule"]
    h = hashlib.sha256(f"{rule}|{domain}|{klass}|{k}".encode()).digest()
    return (int.from_bytes(h[:4], "big") >> 1) or 1


@lru_cache(maxsize=1)
def large_item_range() -> tuple[int, int]:
    """(minimo, maximo) del item grande, estimados con los extremos de las tripletas oficiales (ver docstring)."""
    from src.core.official import load_bpp
    insts = load_bpp()
    lo = min(sorted(i.sizes)[-(i.n // 3)] for i in insts)
    hi = max(max(i.sizes) for i in insts)
    return lo, hi


def falkenauer_triplets(n: int, seed: int, name: str, klass: str, large: tuple[int, int] | None = None) -> BPPInstance:
    lo, hi = large or large_item_range()
    rng = random.Random(seed)
    sizes = []
    for _ in range(n // 3):
        a = rng.randint(lo, hi)
        s = CAPACITY - a
        b = rng.randint(250, (s - 1) // 2)          # U[250, S/2): entero menor que S/2
        sizes += [a, b, s - b]
    rng.shuffle(sizes)
    return BPPInstance(name, CAPACITY, tuple(sizes), klass=klass, known_opt=n // 3)


@lru_cache(maxsize=1)
def pfsp_candidates() -> tuple:
    """Candidatas de PFSP: `test_screen.factor` x `test_per_class` por clase (nombres new_<clase>_<k>)."""
    from src.core.official import PFSP_CLASSES
    p = load()["partition"]
    out = []
    for klass in PFSP_CLASSES:
        n, m = map(int, klass.split("x"))
        for k in range(p["test_screen"]["factor"] * p["test_per_class"]["pfsp"]):
            out.append(gen_taillard(n, m, seed_for("pfsp", klass, k), name=f"new_{klass}_{k:02d}"))
    return tuple(out)


def select_pfsp(screen: dict[str, int]) -> list[str]:
    """Las `test_per_class` candidatas de cada clase con mayor gap (%) entre la solucion breve `screen[nombre]` y la cota
    inferior de Taillard (empates: nombre). Criterio fijado antes de generar (D35)."""
    per = load()["partition"]["test_per_class"]["pfsp"]
    rows = sorted(((c.klass, -(screen[c.name] - c.lower_bound) / c.lower_bound, c.name) for c in pfsp_candidates()))
    out, seen = [], {}
    for klass, _, name in rows:
        seen[klass] = seen.get(klass, 0) + 1
        if seen[klass] <= per:
            out.append(name)
    return out


def new_instances(domain: str) -> tuple:
    """Instancias de prueba nuevas del dominio. BPP: `test_per_class` por clase. PFSP: las seleccionadas en la etapa data."""
    if domain == "bpp":
        return _new_bpp()
    if SELECTION_FILE is None or not Path(SELECTION_FILE).exists():
        raise RuntimeError("falta la seleccion de la prueba de PFSP: ejecute la etapa data")
    keep = set(json.loads(Path(SELECTION_FILE).read_text(encoding="utf8"))["selected"])
    return tuple(c for c in pfsp_candidates() if c.name in keep)


@lru_cache(maxsize=1)
def _new_bpp() -> tuple:
    from src.core.official import BPP_CLASSES
    per = load()["partition"]["test_per_class"]["bpp"]
    return tuple(falkenauer_triplets(int(klass[1:]), seed_for("bpp", klass, k), f"new_{klass}_{k:02d}", klass)
                 for klass in BPP_CLASSES for k in range(per))
