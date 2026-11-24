"""Carga de instancias OFICIALES desde official_instances/ (propuesta V3, sec. 5.3). No se genera ninguna otra instancia.

- BPP: BPPLIB / Falkenauer (.txt). U: n=120 (entrenamiento), n=250 (validacion); T (triplets): n=120 y 249 (prueba).
- PFSP: Taillard (1993). official_instances/PFSP/flowshop2.txt publica las semillas oficiales de tiempos; la matriz se
  regenera con el generador oficial (verificado contra la matriz de control del propio archivo).
  ta011-020 = 20x10 (entrenamiento), ta041-050 = 50x10 (validacion), ta021-030 = 20x20 y ta051-060 = 50x20 (prueba).
- Cada archivo usado se registra con SHA-256 (data/MANIFEST_SHA256.json).
- Mejor conocido (BKS): BPP = cota inferior ceil(sum/C) (en triplets = n/3 = optimo); PFSP = mejor costo observado, porque
  los archivos descargados no traen cotas. Si existe official_instances/PFSP/bks_pfsp.csv (nombre,valor) o
  official_instances/BPPLIB/BKS.csv, esos valores prevalecen.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from src.core.instance import BPPInstance, PFSPInstance, gen_taillard, parse_bpp

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "official_instances"

FALK = OFFICIAL / "BPPLIB/1_Falkenauer/Falkenauer"
BPP_CLASSES = {  # clase -> (carpeta, prefijo, particion)
    "u120": (FALK / "Falkenauer U", "Falkenauer_u120_", "train"),
    "u250": (FALK / "Falkenauer U", "Falkenauer_u250_", "val"),
    "t120": (FALK / "Falkenauer_T", "Falkenauer_t120_", "test"),
    "t249": (FALK / "Falkenauer_T", "Falkenauer_t249_", "test"),
}
PFSP_FILE = OFFICIAL / "PFSP/flowshop2.txt"
PFSP_CLASSES = {"20x10": (range(11, 21), "train"), "50x10": (range(41, 51), "val"),
                "20x20": (range(21, 31), "test"), "50x20": (range(51, 61), "test")}
PARTITION = {"bpp": {k: v[2] for k, v in BPP_CLASSES.items()},
             "pfsp": {k: v[1] for k, v in PFSP_CLASSES.items()}}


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


def bks_overrides() -> dict[str, float]:
    """Valores BKS oficiales opcionales (si el usuario agrega los archivos); formato 'nombre,valor' por linea."""
    out = {}
    for f in (OFFICIAL / "PFSP/bks_pfsp.csv", OFFICIAL / "BPPLIB/BKS.csv", ROOT / "data/official_instances/bks_pfsp.csv"):
        if f.exists():
            for line in f.read_text().splitlines():
                p = line.replace(";", ",").split(",")
                if len(p) >= 2:
                    try:
                        out[p[0].strip().replace(".txt", "")] = float(p[1])
                    except ValueError:
                        pass
    return out


BKS_FILES = (OFFICIAL / "PFSP/bks_pfsp.csv", OFFICIAL / "BPPLIB/BKS.csv",
             ROOT / "data/official_instances/bks_pfsp.csv", ROOT / "data/official_instances/bks_bpp.csv")


def write_bks_tables() -> None:
    """Genera data/official_instances/bks_bpp.csv (cota inferior ceil(sum/C), max con n/3 en triplets: valida, y optima en
    Falkenauer_T) y, si existen cotas de Taillard (upper/lower) en official_instances/PFSP/bks_pfsp.csv, las copia con la
    columna `source`. flowshop2.txt solo trae semillas: las cotas certificadas de Taillard se agregan a mano o con
    scripts/01_prepare_benchmarks.py --bks-pfsp <archivo>; ver README."""
    d = ROOT / "data/official_instances"
    d.mkdir(parents=True, exist_ok=True)
    rows = ["name,bound,type,source"] + [f"{i.name},{i.lower_bound},lower,L1" + (";optimal" if i.known_opt else "")
                                          for i in load_bpp()]
    (d / "bks_bpp.csv").write_text(chr(10).join(rows) + chr(10))


def manifest() -> dict[str, str]:
    """SHA-256 de cada archivo oficial efectivamente usado y de las tablas BKS que existan."""
    files = [PFSP_FILE]
    for folder, prefix, _ in BPP_CLASSES.values():
        files += sorted(folder.glob(prefix + "*.txt"))
    out = {str(f.relative_to(OFFICIAL)).replace("\\", "/"): sha256(f) for f in files}
    for f in BKS_FILES:
        if f.exists():
            base = OFFICIAL if OFFICIAL in f.parents else ROOT
            out[str(f.relative_to(base)).replace("\\", "/") if base == OFFICIAL else "data/" + str(f.relative_to(ROOT / "data")).replace("\\", "/")] = sha256(f)
    return out
