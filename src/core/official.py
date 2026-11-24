"""Instancias OFICIALES (V9c, sec. 5.3 y Anexo A). No se genera ni se reutiliza ningun otro dato.

- BPP: BPPLIB / Falkenauer, solo tripletas (Falkenauer_T, optimo conocido n/3): t120 (entrenamiento), t60 (validacion)
  y t249 (prueba). Misma estructura y dificultad entre particiones (cambio de V9c 5.3: la clase U de V8 era tan facil que
  la asignacion aprendida no transferia a las tripletas).
- PFSP: Taillard (1993). `flowshop2.txt` publica las semillas de tiempos; la matriz se regenera con el generador oficial
  (verificado contra la matriz de control del propio archivo). ta041-050 = 50x10 (entrenamiento), ta021-030 = 20x20
  (validacion), ta051-060 = 50x20 y ta071-080 = 100x10 (prueba).
- Referencias del gap: solo las de la etapa `bks` de la corrida vigente (`results/<perfil>/bks/`), ver `src/core/bks.py`.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from src.config import OFFICIAL
from src.core.instance import BPPInstance, PFSPInstance, gen_taillard, parse_bpp

__all__ = ["OFFICIAL", "BPP_CLASSES", "PFSP_CLASSES", "PARTITION", "sha256", "taillard_seeds", "load_bpp", "load_pfsp",
           "load_official", "partition_of", "instances", "manifest", "load_bks"]

FALK = OFFICIAL / "BPPLIB/1_Falkenauer/Falkenauer"
BPP_CLASSES = {  # clase -> (carpeta, prefijo, particion)
    "t120": (FALK / "Falkenauer_T", "Falkenauer_t120_", "train"),
    "t60": (FALK / "Falkenauer_T", "Falkenauer_t60_", "val"),
    "t249": (FALK / "Falkenauer_T", "Falkenauer_t249_", "test"),
}
PFSP_FILE = OFFICIAL / "PFSP/flowshop2.txt"
PFSP_CLASSES = {"50x10": (range(41, 51), "train"), "20x20": (range(21, 31), "val"),
                "50x20": (range(51, 61), "test"), "100x10": (range(71, 81), "test")}
PARTITION = {"bpp": {k: v[2] for k, v in BPP_CLASSES.items()},
             "pfsp": {k: v[1] for k, v in PFSP_CLASSES.items()}}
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


def load_bpp() -> list[BPPInstance]:
    out = []
    for klass, (folder, prefix, _) in BPP_CLASSES.items():
        for f in sorted(folder.glob(prefix + "*.txt")):
            n = int(klass[1:])
            out.append(parse_bpp(f, klass=klass, known_opt=n // 3 if klass[0] == "t" else None))
    return out


def load_pfsp() -> list[PFSPInstance]:
    seeds, out = taillard_seeds(), []
    for klass, (ids, _) in PFSP_CLASSES.items():
        for i in ids:
            name = f"ta{i:03d}"
            n, m, seed = seeds[name]
            inst = gen_taillard(n, m, seed, name=name)
            out.append(PFSPInstance(inst.name, inst.p, klass=klass))
    return out


def load_official(per_class: int | None = None):
    """Todas las instancias oficiales de ambos dominios (o las `per_class` primeras de cada clase)."""
    insts = load_bpp() + load_pfsp()
    if per_class is None:
        return insts
    seen, out = {}, []
    for i in insts:
        seen[i.klass] = seen.get(i.klass, 0) + 1
        if seen[i.klass] <= per_class:
            out.append(i)
    return out


def partition_of(inst) -> str:
    return PARTITION[inst.domain][inst.klass]


def instances(domain: str, partition: str, per_class: int | None = None) -> list:
    """Instancias oficiales de un dominio y una particion (las `per_class` primeras de cada clase si se indica)."""
    return [i for i in load_official(per_class) if i.domain == domain and partition_of(i) == partition]


def manifest() -> dict[str, str]:
    """SHA-256 de cada archivo oficial usado: instancias de BPP, generador de Taillard, tabla de cotas y PDF de verificacion."""
    files = [PFSP_FILE] + [OFFICIAL / f for f in EXTRA_FILES if (OFFICIAL / f).exists()]
    for folder, prefix, _ in BPP_CLASSES.values():
        files += sorted(folder.glob(prefix + "*.txt"))
    return {str(f.relative_to(OFFICIAL)).replace("\\", "/"): sha256(f) for f in files}


def load_bks(bks_dir: Path) -> pd.DataFrame:
    """Referencias del gap de la corrida vigente: una fila por instancia (domain, name, value, lower, proved, source)."""
    frames = [pd.read_csv(bks_dir / f"bks_{d}.csv").assign(domain=d) for d in ("bpp", "pfsp")]
    return pd.concat(frames, ignore_index=True)
