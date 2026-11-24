"""Configuracion unica del experimento (config/experiment.yaml) y rutas de salida.

`load(profile)` devuelve la configuracion efectiva (perfil 'full' o 'quick', este ultimo fusionado con la seccion
`quick`), su hash SHA-256 y las rutas. Todo lo generado vive en `results/<perfil>/`; ningun modulo lee datos fuera de
`official_instances/`, `config/`, `data/literature/` y esa carpeta (V9c, regla "todo nuevo"; plan 1.4).
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "official_instances"
CONFIG_FILE = ROOT / "config" / "experiment.yaml"
ALLOWED_INPUTS = (OFFICIAL, ROOT / "config", ROOT / "data" / "literature")

__all__ = ["ROOT", "OFFICIAL", "Config", "load", "deep_merge"]


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


@dataclass(frozen=True)
class Config:
    profile: str
    data: dict
    hash: str

    def __getitem__(self, k):
        return self.data[k]

    @property
    def out(self) -> Path:
        return ROOT / "results" / self.profile

    def path(self, *parts: str) -> Path:
        p = self.out.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def load(profile: str = "full", file: Path = CONFIG_FILE) -> Config:
    raw = yaml.safe_load(Path(file).read_text(encoding="utf8"))
    quick = raw.pop("quick", {})
    data = deep_merge(raw, quick) if profile == "quick" else raw
    data["profile"] = profile
    h = hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()
    return Config(profile, data, h)
