"""Contexto de ejecucion del pipeline: configuracion, registro, compuertas de aceptacion y sellos por etapa.

Reglas (plan, sec. 2):
- Todas las salidas viven en `results/<perfil>/`; `run.json` guarda el hash de la configuracion. Si existe con otro hash,
  la ejecucion se detiene (no se mezclan corridas); `--fresh` borra la carpeta del perfil y parte de cero.
- Cada etapa deja `stages/<etapa>.done` con el hash; una etapa sellada no se repite salvo `--only/--from` explicitos.
- Las compuertas se registran en `gates.json` (cumplida / no cumplida / detalle) y nunca detienen el flujo por si mismas:
  el informe las muestra. Los errores de integridad (p. ej. referencias invalidas) si lo detienen.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime

from src.config import Config

__all__ = ["Ctx", "StaleOutputs"]


class StaleOutputs(RuntimeError):
    pass


@dataclass
class Ctx:
    cfg: Config
    t0: float = field(default_factory=time.time)

    # --- ciclo de vida -------------------------------------------------------------
    def open(self, fresh: bool = False) -> "Ctx":
        out = self.cfg.out
        if fresh and out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        rj = out / "run.json"
        if rj.exists():
            prev = json.loads(rj.read_text(encoding="utf8"))
            if prev["config_hash"] != self.cfg.hash:
                raise StaleOutputs(f"{out} contiene salidas de otra configuracion ({prev['config_hash'][:10]} != "
                                   f"{self.cfg.hash[:10]}). Use --fresh para empezar de cero.")
        else:
            rj.write_text(json.dumps(dict(config_hash=self.cfg.hash, run_id=self.cfg.hash[:10], profile=self.cfg.profile,
                                          created=datetime.now().isoformat(timespec="seconds"), config=self.cfg.data),
                                     indent=1, default=str), encoding="utf8")
        from src.core import testgen
        testgen.SELECTION_FILE = out / "data" / "pfsp_test_selection.json"     # seleccion de la prueba PFSP (etapa data)
        return self

    # --- registro --------------------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(self.cfg.path("run.log"), "a", encoding="utf8") as f:
            f.write(line + "\n")

    def gate(self, stage: str, name: str, ok: bool | None, detail: str) -> None:
        """Registra una compuerta (ok=None: no aplica / informativa)."""
        p = self.cfg.path("gates.json")
        g = json.loads(p.read_text(encoding="utf8")) if p.exists() else {}
        g[f"{stage}:{name}"] = dict(stage=stage, name=name, ok=ok, detail=detail)
        p.write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding="utf8")
        mark = "OK" if ok else ("--" if ok is None else "NO CUMPLIDA")
        self.log(f"  compuerta {stage}:{name} [{mark}] {detail}")

    def gates(self) -> dict:
        p = self.cfg.out / "gates.json"
        return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}

    # --- sellos ------------------------------------------------------------------------
    def done(self, stage: str) -> bool:
        p = self.cfg.out / "stages" / f"{stage}.done"
        return p.exists() and json.loads(p.read_text(encoding="utf8"))["config_hash"] == self.cfg.hash

    def seal(self, stage: str, seconds: float) -> None:
        self.cfg.path("stages", f"{stage}.done").write_text(json.dumps(dict(config_hash=self.cfg.hash, seconds=seconds,
                                                                             at=datetime.now().isoformat(timespec="seconds"))),
                                                            encoding="utf8")

    def unseal(self, stage: str) -> None:
        (self.cfg.out / "stages" / f"{stage}.done").unlink(missing_ok=True)

    # --- datos de la etapa env -------------------------------------------------------------
    def env(self) -> dict:
        return json.loads((self.cfg.out / "env.json").read_text(encoding="utf8"))

    def clock_cfg(self) -> dict:
        e = self.env()
        return dict(mode=e["clock_mode"], canary_iters=e["canary_iters"], canary_block=self.cfg["clock"]["canary_block"])
