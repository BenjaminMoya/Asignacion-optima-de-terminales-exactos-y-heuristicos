"""Experimentacion completa de la tesis (Propuesta V9c) con un solo comando.

    python run.py                    # perfil completo (horas; reanudable: Ctrl+C y volver a lanzar)
    python run.py --quick            # humo: valida el flujo en minutos (resultados NO experimentales)
    python run.py --from oe4         # desde una etapa (las anteriores deben estar selladas)
    python run.py --only report      # una sola etapa
    python run.py --report-only      # regenera figuras e informe desde los datos existentes
    python run.py --fresh            # borra results/<perfil>/ y empieza de cero

Etapas: env -> data -> bks -> pilot -> profile -> allocate -> oe4 -> oe5 -> report.
Salidas: results/<perfil>/ (REPORT.md, summary.json, figures/, tablas y registros).
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

from src.config import load
from src.pipeline.core import Ctx, StaleOutputs

STAGES = ["env", "data", "bks", "pilot", "profile", "allocate", "oe4", "oe5", "report"]


def _fn(name: str):
    if name in ("env", "data", "bks"):
        from src.pipeline import setup
        return getattr(setup, f"stage_{name}")
    from importlib import import_module
    return import_module(f"src.pipeline.{name}").run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--from", dest="start", choices=STAGES)
    ap.add_argument("--only", choices=STAGES)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    cfg = load("quick" if a.quick else "full")
    try:
        ctx = Ctx(cfg).open(fresh=a.fresh)
    except StaleOutputs as e:
        print(e, file=sys.stderr)
        return 2
    if a.report_only:
        a.only = "report"
    todo = [a.only] if a.only else STAGES[STAGES.index(a.start):] if a.start else STAGES
    ctx.log(f"perfil {cfg.profile}, configuracion {cfg.hash[:10]}, etapas: {' -> '.join(todo)}")
    for st in todo:
        forced = bool(a.only or (a.start and st == a.start))
        if ctx.done(st) and not forced and st != "report":
            ctx.log(f"== {st}: sellada, se omite")
            continue
        missing = [p for p in STAGES[:STAGES.index(st)] if p != "report" and not ctx.done(p)]
        if missing and st != "report":
            ctx.log(f"== {st}: faltan etapas previas {missing}")
            return 1
        ctx.log(f"== {st}")
        t = time.time()
        try:
            _fn(st)(ctx)
        except KeyboardInterrupt:
            ctx.log(f"interrumpido en {st}; vuelva a lanzar el mismo comando para reanudar")
            return 130
        except Exception:
            ctx.log(f"ERROR en {st}:\n{traceback.format_exc()}")
            return 1
        ctx.seal(st, time.time() - t)
        ctx.log(f"== {st} terminada en {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
