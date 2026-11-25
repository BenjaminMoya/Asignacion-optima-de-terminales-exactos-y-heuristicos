"""Instancias del experimento (V9c, sec. 5.3 y Anexo A; DECISIONES_DISENO_V9c.md, D26, D34 y D35).

- Entrenamiento y validacion: instancias OFICIALES, repartidas al azar (semilla fija) DENTRO de cada clase, de modo que
  ambas particiones provienen de la misma distribucion de tamanos (D26). Las oficiales que sobran no se usan.
  - BPP: tripletas de Falkenauer (BPPLIB, Falkenauer_T; optimo conocido n/3): t60, t120 y t249.
  - PFSP: Taillard (1993) 20x10, 20x20, 50x10, 50x20, 100x10 y 100x20. `flowshop2.txt` publica las semillas de tiempos;
    la matriz se regenera con el generador oficial (verificado contra la matriz de control del propio archivo).
- Prueba: instancias NUEVAS, nunca observadas, generadas una sola vez con semillas derivadas de una regla publica
  (src/core/testgen.py; D34 y D35).
- Referencias del gap: solo las de la etapa `bks` de la corrida vigente (`results/<perfil>/bks/`), ver `src/core/bks.py`.
"""
from __future__ import annotations

import hashlib
import random
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.config import OFFICIAL, load
from src.core.instance import BPPInstance, PFSPInstance, gen_taillard, parse_bpp

__all__ = ["OFFICIAL", "BPP_CLASSES", "PFSP_CLASSES", "sha256", "taillard_seeds", "load_bpp", "load_pfsp",
           "load_official", "partition_of", "partitions", "instances", "interleave", "manifest", "load_bks"]

FALK = OFFICIAL / "BPPLIB/1_Falkenauer/Falkenauer"
BPP_CLASSES = {k: (FALK / "Falkenauer_T", f"Falkenauer_{k}_") for k in ("t60", "t120", "t249")}   # clase -> (carpeta, prefijo)
PFSP_FILE = OFFICIAL / "PFSP/flowshop2.txt"
PFSP_CLASSES = {"20x10": range(11, 21), "20x20": range(21, 31), "50x10": range(41, 51), "50x20": range(51, 61),
                "100x10": range(71, 81), "100x20": range(81, 91)}
EXTRA_FILES = ("PFSP/best_lb_up.txt", "PFSP/20261004 Better solutions PFSP v12.pdf")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def taillard_seeds(path: Path = PFSP_FILE) -> dict[str, tuple[int, int, int]]:
    """{'ta011': (n, m, semilla)} leido de flowshop2.txt (secciones 'N jobs M machines')."""
    out, nm = {}, None
    for line in Path(path).read_text(errors="ignore").splitlines():
        h = re.match(r"\s*(\d+)\s+jobs\s+(\d+)\s+machines", line, re.I)
        if h:
            nm = (int(h[1]), int(h[2]))
            continue
        e = re.match(r"\s*(\d+)\s+(ta\d{3})\s*$", line)
        if e and nm:
            out[e[2]] = (nm[0], nm[1], int(e[1]))
    return out


@lru_cache(maxsize=1)
def load_bpp() -> tuple[BPPInstance, ...]:
    """Todas las tripletas oficiales de las clases usadas (20 por clase)."""
    out = []
    for klass, (folder, prefix) in BPP_CLASSES.items():
        for f in sorted(folder.glob(prefix + "*.txt")):
            out.append(parse_bpp(f, klass=klass, known_opt=int(klass[1:]) // 3))
    return tuple(out)


@lru_cache(maxsize=1)
def load_pfsp() -> tuple[PFSPInstance, ...]:
    """Todas las instancias oficiales de Taillard de las clases usadas (10 por clase)."""
    seeds, out = taillard_seeds(), []
    for klass, ids in PFSP_CLASSES.items():
        for i in ids:
            name = f"ta{i:03d}"
            n, m, seed = seeds[name]
            out.append(PFSPInstance(name, gen_taillard(n, m, seed, name=name).p, klass=klass))
    return tuple(out)


def load_official() -> list:
    return list(load_bpp()) + list(load_pfsp())


@lru_cache(maxsize=1)
def partitions() -> dict[str, dict[str, list[str]]]:
    """{dominio: {'train': [...], 'val': [...], 'unused': [...]}} de las instancias oficiales (D26).

    Dentro de cada clase, los nombres ordenados se barajan con random.Random("<semilla>|<dominio>|<clase>") (siembra
    determinista por SHA-512 en CPython) y se toman los primeros `train`, luego `val`; el resto no se usa.
    """
    p = load()["partition"]
    out = {}
    for dom, insts in (("bpp", load_bpp()), ("pfsp", load_pfsp())):
        k = p["per_class"][dom]
        parts = {"train": [], "val": [], "unused": []}
        for klass in sorted({i.klass for i in insts}):
            names = sorted(i.name for i in insts if i.klass == klass)
            random.Random(f"{p['seed']}|{dom}|{klass}").shuffle(names)
            parts["train"] += names[:k["train"]]
            parts["val"] += names[k["train"]:k["train"] + k["val"]]
            parts["unused"] += names[k["train"] + k["val"]:]
        out[dom] = parts
    return out


def partition_of(inst) -> str:
    """Particion de una instancia: 'test' para las nuevas (testgen), si no la de `partitions()`."""
    if inst.name.startswith("new_"):
        return "test"
    return next(k for k, v in partitions()[inst.domain].items() if inst.name in v)


def interleave(insts: list) -> list:
    """Orden ronda por clase (c1[0], c2[0], ..., c1[1], ...): cualquier prefijo queda estratificado por clase."""
    by: dict[str, list] = {}
    for i in insts:
        by.setdefault(i.klass, []).append(i)
    cols = [sorted(v, key=lambda i: i.name) for _, v in sorted(by.items())]
    return [c[k] for k in range(max(map(len, cols), default=0)) for c in cols if k < len(c)]


def instances(domain: str, partition: str, per_class: int | None = None) -> list:
    """Instancias de un dominio y una particion, en orden ronda por clase (las `per_class` primeras de cada clase)."""
    if partition == "test":
        from src.core.testgen import new_instances
        pool = new_instances(domain)
    else:
        names = set(partitions()[domain][partition])
        pool = [i for i in load_official() if i.domain == domain and i.name in names]
    if per_class is not None:
        seen: dict[str, int] = {}
        keep = []
        for i in sorted(pool, key=lambda i: i.name):
            seen[i.klass] = seen.get(i.klass, 0) + 1
            if seen[i.klass] <= per_class:
                keep.append(i)
        pool = keep
    return interleave(pool)


def manifest() -> dict[str, str]:
    """SHA-256 de cada archivo oficial usado: instancias de BPP, generador de Taillard, tabla de cotas y PDF de verificacion."""
    files = [PFSP_FILE] + [OFFICIAL / f for f in EXTRA_FILES if (OFFICIAL / f).exists()]
    for folder, prefix in BPP_CLASSES.values():
        files += sorted(folder.glob(prefix + "*.txt"))
    return {str(f.relative_to(OFFICIAL)).replace("\\", "/"): sha256(f) for f in files}


def load_bks(bks_dir: Path) -> pd.DataFrame:
    """Referencias del gap de la corrida vigente: una fila por instancia (domain, name, value, lower, proved, source)."""
    frames = [pd.read_csv(bks_dir / f"bks_{d}.csv").assign(domain=d) for d in ("bpp", "pfsp")]
    return pd.concat(frames, ignore_index=True)
