"""Fase 0 (D39): diagnostico del reloj y del canario ANTES de lanzar la corrida completa.

Reproduce la calibracion de la etapa `env` (procesos fijados a nucleos fisicos distintos, calibrando a la vez) varias veces,
mide el ruido del canario de pared (D38) y decide con una regla fijada de antemano si el modo `fine` es sostenible.

    python scripts/01_diagnose_clock.py                    # 10 repeticiones, 3 procesos (igual que `run.py`)
    python scripts/01_diagnose_clock.py --workers 2        # prueba con 2 procesos
    python scripts/01_diagnose_clock.py --quick            # 2 repeticiones cortas (solo para verificar que el script corre)

D37 (autor): NO se modifica el procesador (plan de energia, Turbo Boost, frecuencia). Lo que si se puede controlar es el
entorno de software: cerrar aplicaciones, pausar la proteccion en tiempo real del antivirus, equipo conectado a corriente y
sin otras cargas. Registre en la tabla de condiciones lo que hizo en cada serie.

Regla de decision (fijada antes de medir): modo `fine` si en al menos 9 de cada 10 repeticiones la desviacion de la mediana por
nucleo es <= 3 % (criterio de `stage_env`) y el canario de pared tiene p95 de desvio relativo <= 3 %. Si no, la corrida usa
`coarse` (b_min = 156,2 ms) con el canario de pared (D38) y el informe lo declara.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from src.config import ROOT  # noqa: E402
from src.core import timing  # noqa: E402
from src.core.parallel import _call, pinned_pool  # noqa: E402


def _task(arg):
    """Calibracion (igual que `stage_env`) y luego ruido del canario de pared bajo la misma carga concurrente."""
    barrier, seconds, reps, n_canary, canary_seconds = arg
    barrier.wait()
    cal = timing.calibrate(seconds, reps)
    iters = int(cal["iters_per_s"] * canary_seconds)
    barrier.wait()
    ds = np.array([timing.canary(iters) for _ in range(n_canary)])
    rel = ds / np.median(ds) - 1.0
    return dict(cal=cal, canary_iters=iters, canary_rel_p50_abs=float(np.median(np.abs(rel))),
                canary_rel_p95_abs=float(np.quantile(np.abs(rel), 0.95)), canary_rel_max_abs=float(np.abs(rel).max()),
                canary_distinct=int(len(set(np.round(ds, 7)))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--canaries", type=int, default=300)
    ap.add_argument("--canary-seconds", type=float, default=0.07)
    ap.add_argument("--pause", type=float, default=5.0, help="segundos de pausa entre repeticiones")
    ap.add_argument("--label", default="", help="condiciones de la serie (p. ej. 'antivirus pausado, solo terminal')")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.repeats, a.seconds, a.reps, a.canaries, a.pause = 2, 0.5, 2, 40, 1.0
    res_pt, res_pc = timing.measure_resolution(time.process_time), timing.measure_resolution(time.perf_counter, 20000)
    try:
        plan = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    except OSError:
        plan = "?"
    print(f"nucleos fisicos: {timing.physical_cores()}\nresolucion process_time {res_pt * 1e3:.3f} ms, perf_counter {res_pc * 1e6:.2f} us"
          f"\nplan de energia (solo registro, no se modifica): {plan}\nprocesos: {a.workers}; repeticiones: {a.repeats}\n")
    runs = []
    for r in range(a.repeats):
        barrier = mp.get_context("spawn").Manager().Barrier(a.workers)
        with pinned_pool(a.workers, "fine") as ex:
            futs = [ex.submit(_call, (_task, (barrier, a.seconds, a.reps, a.canaries, a.canary_seconds))) for _ in range(a.workers)]
            outs = [f.result() for f in futs]
        per_core = [dict(core=m["core"], median_dev=abs(o["cal"]["ratio_median"] - 1), worst_dev=max(abs(x - 1) for x in o["cal"]["ratios"]),
                         **{k: o[k] for k in ("canary_rel_p50_abs", "canary_rel_p95_abs", "canary_rel_max_abs", "canary_distinct")})
                    for o, m in outs]
        med = max(c["median_dev"] for c in per_core)
        runs.append(dict(repeat=r + 1, max_median_dev=med, per_core=per_core, ok=med <= 0.03))
        print(f"[{r + 1:2d}/{a.repeats}] desviacion maxima de la mediana por nucleo {med:6.2%} {'OK ' if med <= 0.03 else 'FALLA'} | "
              + " ".join(f"n{c['core']}: med {c['median_dev']:.2%} pico {c['worst_dev']:.2%} canario p95 {c['canary_rel_p95_abs']:.2%}"
                         for c in per_core), flush=True)
        if r + 1 < a.repeats:
            time.sleep(a.pause)
    frac_ok = float(np.mean([x["ok"] for x in runs]))
    p95 = float(np.max([c["canary_rel_p95_abs"] for x in runs for c in x["per_core"]]))
    fine = frac_ok >= 0.9 and p95 <= 0.03
    out = dict(when=datetime.now().isoformat(timespec="seconds"), label=a.label, workers=a.workers, args=vars(a), power_plan=plan,
               resolution_process_time=res_pt, resolution_perf_counter=res_pc, runs=runs, frac_calibration_ok=frac_ok,
               worst_canary_p95=p95, recommendation="fine" if fine else "coarse")
    d = ROOT / "results" / "diagnostics"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"clock_{datetime.now():%Y%m%d_%H%M%S}_w{a.workers}.json"
    f.write_text(json.dumps(out, indent=1), encoding="utf8")
    print(f"\ncalibracion <= 3 % en {frac_ok:.0%} de las repeticiones; peor p95 del canario de pared {p95:.2%}")
    print(f"recomendacion segun la regla fijada: modo `{out['recommendation']}`  (registro: {f})")
    if a.quick:
        print("(--quick: solo verifica que el script corre; no usar para decidir)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
