"""Ejecucion paralela reproducible (V9c, 5.1 y Anexo A.3).

Hasta 3 procesos, cada uno fijado a un nucleo fisico distinto (se deja libre el nucleo 0 para el sistema), con un hilo
por solver y prioridad alta. Cada proceso ejecuta un canario de trabajo fijo al comenzar cada bloque de `block`
corridas; cada fila devuelta lleva la desviacion relativa del canario de su bloque y del siguiente, de modo que el
llamador puede repetir las corridas medidas con la maquina fuera de regimen (V9c, Anexo A.3; plan 1.1).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from src.core import timing

__all__ = ["pinned_pool", "run_jobs"]

_W: dict = {}


def _init(q, clock_mode: str, canary_iters: int, block: int) -> None:
    timing.set_mode(clock_mode)
    core = q.get()
    cpu = timing.pin_to_core(core)
    # referencia POR NUCLEO: los nucleos difieren ~4 % entre si, asi que cada proceso se compara consigo mismo
    ref = sorted(timing.canary(canary_iters) for _ in range(5))[2] if canary_iters else 1.0
    _W.update(core=core, cpu=cpu, n=0, block=-1, canary_iters=canary_iters, canary_ref=ref, every=block, dev=0.0, devs={})


def _call(payload):
    fn, arg = payload
    if _W["n"] % _W["every"] == 0:                       # canario al inicio de cada bloque
        _W["block"] += 1
        if _W["canary_iters"]:
            d = timing.canary(_W["canary_iters"])
            _W["dev"] = d / _W["canary_ref"] - 1.0
        _W["devs"][_W["block"]] = _W["dev"]
    _W["n"] += 1
    out = fn(arg)
    return out, dict(pid=os.getpid(), core=_W["core"], block=_W["block"], canary_dev=_W["dev"])


def pinned_pool(workers: int, clock_mode: str, canary_iters: int = 0, block: int = 50,
                first_core: int = 1) -> ProcessPoolExecutor:
    """Pool de `workers` procesos, cada uno en un nucleo fisico distinto a partir de `first_core`."""
    n_cores = len(timing.physical_cores())
    cores = list(range(first_core, n_cores)) or list(range(n_cores))
    if workers > len(cores):
        raise ValueError(f"se piden {workers} procesos pero hay {len(cores)} nucleos fisicos disponibles")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    for c in cores[:workers]:
        q.put(c)
    return ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init,
                               initargs=(q, clock_mode, canary_iters, block))


def run_jobs(fn: Callable, jobs: list, key: Callable, workers: int, clock_cfg: dict, ckpt: Path | None = None,
             tol: float = 0.03, log: Callable = print) -> list[dict]:
    """Ejecuta `fn(job)` para cada job, reanudable por clave, y repite una vez los bloques con canario fuera de `tol`.

    `fn` debe devolver un dict serializable. Cada fila guardada agrega `pid`, `core`, `block` y `canary_dev`.
    Returns: filas en el orden de `jobs`.
    """
    done: dict[str, dict] = {}
    if ckpt and Path(ckpt).exists():
        for line in Path(ckpt).read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r
    rerun: set[str] | None = None
    for attempt in (0, 1):
        todo = [j for j in jobs if key(j) not in done]
        if not todo:
            break
        log(f"  {len(jobs)} corridas, {len(done)} hechas, {len(todo)} por ejecutar (intento {attempt + 1})")
        f = open(ckpt, "a", encoding="utf8") if ckpt else None
        with pinned_pool(workers, clock_cfg["mode"], clock_cfg.get("canary_iters", 0), clock_cfg.get("canary_block", 50)) as ex:
            for j, (out, meta) in zip(todo, ex.map(_call, [(fn, j) for j in todo], chunksize=1)):
                row = {"key": key(j), **out, **meta}
                done[row["key"]] = row
                if f:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
        if f:
            f.close()
        bad = _off_canary(done.values(), tol)
        if rerun is not None:                         # el segundo juicio solo aplica a las corridas repetidas
            bad = [k for k in bad if k in rerun]
        if not bad or attempt == 1:
            for k in bad:
                done[k]["canary_flag"] = True
            if bad:
                log(f"  ADVERTENCIA: {len(bad)} corridas con canario fuera de +-{tol:.0%} tras repetir; quedan marcadas")
            if ckpt:                                  # D30: el informe agrega la fraccion marcada de cada etapa
                Path(ckpt).with_suffix(".flags.json").write_text(json.dumps(dict(n=len(jobs), flagged=len(bad))), encoding="utf8")
            break
        log(f"  {len(bad)} corridas en bloques con canario fuera de +-{tol:.0%}: se repiten una vez")
        rerun = set(bad)
        for k in bad:
            done.pop(k)
        if ckpt:
            Path(ckpt).write_text("".join(json.dumps(r) + "\n" for r in done.values()), encoding="utf8")
    return [done[key(j)] for j in jobs]


def _off_canary(rows: Iterable[dict], tol: float) -> list[str]:
    """Claves de corridas cuyo bloque, o el bloque siguiente del mismo proceso, se aparto en mas de `tol` del regimen
    del proceso.

    El regimen es la mediana de los canarios del proceso durante el lote (no la medicion al arrancar, que ocurre mientras
    los demas procesos se inician y la frecuencia turbo cambia: alli se observaron desvios de hasta +17 % que no son
    anomalias). Asi el canario detecta perturbaciones transitorias, que son las que invalidan una medicion.
    Un proceso con menos de 3 bloques no tiene regimen estimable (con 1 bloque su desvio relativo es 0 por construccion
    y rebajaria el umbral del lote): no aporta al umbral ni se juzga.
    """
    rows = [r for r in rows if "pid" in r]
    n_blocks: dict = {}
    for r in rows:
        n_blocks.setdefault(r["pid"], set()).add(r["block"])
    rows = [r for r in rows if len(n_blocks[r["pid"]]) >= 3]
    dev = {(r["pid"], r["block"]): r["canary_dev"] for r in rows}
    med = {}
    for (pid, _), v in dev.items():
        med.setdefault(pid, []).append(v)             # solo canarios del lote: la medicion al arrancar es otro regimen
    med = {p: float(np.median(v)) for p, v in med.items()}
    rel = {k: (1 + v) / (1 + med[k[0]]) - 1 for k, v in dev.items()}
    if not rel:
        return []
    # umbral: el mayor entre `tol` y 4 desviaciones robustas (1,4826 MAD) del lote; solo se marcan atipicos genuinos
    vals = np.array(list(rel.values()))
    thr = max(tol, 4 * 1.4826 * float(np.median(np.abs(vals - np.median(vals)))))
    out = []
    for r in rows:
        k = (r["pid"], r["block"])
        if abs(rel[k]) > thr or abs(rel.get((r["pid"], r["block"] + 1), 0.0)) > thr:
            out.append(r["key"])
    return out
