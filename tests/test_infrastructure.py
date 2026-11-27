"""Infraestructura: reloj fino, pool fijado a nucleos con canario, curvas de convergencia, configuracion y la regla
"todo nuevo" (ninguna ruta de lectura fuera de la lista blanca)."""
import re
import time
from pathlib import Path

import numpy as np

from src.analysis.convergence import aggregate, curve_quality, to_grid
from src.config import ROOT, deep_merge, load
from src.core import timing
from src.core.parallel import _off_canary, run_jobs


def _square(x):
    return dict(y=x * x)


def test_fine_clock_resolution_and_calibration():
    assert timing.measure_resolution(time.perf_counter, 5000) < 1e-3
    import psutil
    proc = psutil.Process()
    aff, nice = proc.cpu_affinity(), proc.nice()
    try:                                                           # mismas condiciones que produccion: proceso fijado
        timing.pin_to_core(1 if len(timing.physical_cores()) > 1 else 0)
        cal = timing.calibrate(1.5, 3)                             # bloques largos: cuantizacion de process_time <= 1 %
    finally:
        proc.cpu_affinity(aff)
        proc.nice(nice)
    assert abs(cal["ratio_median"] - 1) < 0.03
    assert timing.b_min_for(0.015625) == 0.15625 and timing.b_min_for(2e-7) == 0.01


def test_canary_uses_wall_clock_in_any_mode_d38():
    """D38: en modo `coarse` el canario NO se cuantiza con el tick de process_time (15,6 ms): sus duraciones son continuas."""
    import os
    prev, prev_env = timing.mode(), os.environ.get("TESIS_CLOCK")
    try:
        timing.set_mode("coarse")
        iters = int(timing.calibrate(0.3, 1)["iters_per_s"] * 0.07)
        ds = [timing.canary(iters, reps=1) for _ in range(25)]
    finally:
        timing.set_mode(prev)
        if prev_env is None:
            os.environ.pop("TESIS_CLOCK", None)
    assert len(set(ds)) > 15                                                     # con process_time habria 2 a 4 valores


def test_physical_cores_partition_logical_processors():
    cores = timing.physical_cores()
    flat = [c for core in cores for c in core]
    assert len(flat) == len(set(flat)) and len(cores) >= 1


def test_run_jobs_resumes_and_flags(tmp_path):
    ck = tmp_path / "ck.jsonl"
    cfg = dict(mode="fine", canary_iters=20000, canary_block=5)
    out = run_jobs(_square, list(range(12)), str, 2, cfg, ck, 0.5, log=lambda *_: None)
    assert [r["y"] for r in out] == [x * x for x in range(12)] and all("canary_dev" in r for r in out)
    again = run_jobs(_square, list(range(12)), str, 2, cfg, ck, 0.5, log=lambda *_: None)
    assert [r["pid"] for r in again] == [r["pid"] for r in out]   # reanudado desde el checkpoint, sin recalcular


def test_off_canary_uses_the_process_regime():
    devs = [0.10, 0.11, 0.10, 0.09, 0.10, 0.11, 0.30, 0.10, 0.10, 0.11]
    rows = [dict(key=f"k{b}", pid=1, block=b, canary_dev=v) for b, v in enumerate(devs)]
    assert _off_canary(rows, 0.03) == ["k5", "k6"]                 # el bloque atipico y el anterior; un nivel +10 % estable no lo es
    # un proceso de repeticion con un solo bloque (desvio relativo 0 por construccion) no rebaja el umbral del lote
    noisy = [dict(key=f"a{b}", pid=1, block=b, canary_dev=v) for b, v in enumerate([0, .1, -.1, .08, -.08, .12, -.12])]
    single = [dict(key=f"s{i}", pid=p, block=0, canary_dev=.2) for i, p in enumerate((2, 3, 4, 5, 6, 7, 8, 9))]
    assert _off_canary(noisy + single, 0.03) == _off_canary(noisy, 0.03)


def test_curves_grid_and_quality():
    g = np.linspace(0, 1, 50)
    assert np.isnan(to_grid([0.5, 1], [2, 1], g)[0]) and to_grid([0.5, 1], [2, 1], g)[-1] == 1
    reps = [(np.linspace(0, 1, 20), np.linspace(1, 0, 20) + 0.01 * k) for k in range(30)]
    ag = aggregate(reps, np.linspace(0, 1, 200), "linear")
    assert curve_quality(ag["median"])["ok"]
    assert not curve_quality(np.r_[np.ones(100), np.zeros(100)])["ok"]       # un escalon es abrupto


def test_config_profiles_and_hash():
    full, quick = load("full"), load("quick")
    assert full.hash != quick.hash and quick["profiling"]["seeds"] < full["profiling"]["seeds"]
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
    assert full["model"]["n_candidates"] == 20


def test_no_legacy_inputs():
    """Regla "todo nuevo" (plan 1.4): el codigo solo lee de official_instances/, config/, data/literature/ y results/."""
    allowed = {"official_instances", "config", "results", "data/literature"}
    bad = []
    for f in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")) + [ROOT / "run.py"]:
        txt = f.read_text(encoding="utf8")
        # rutas ancladas a la raiz del repositorio: ROOT / "x" [/ "y"] o ROOT / "x/y"
        for m in re.finditer(r"""ROOT\s*/\s*["']([\w.]+)(?:/([\w.]+))?["'](?:\s*/\s*["']([\w.]+)["'])?""", txt):
            first, second = m.group(1), m.group(2) or m.group(3)
            path = first if first != "data" else f"data/{second}"
            if path not in allowed:
                bad.append(f"{f.relative_to(ROOT)}: {path}")
        bad += [f"{f.relative_to(ROOT)}: {s}" for s in re.findall(r"""["'](data/[\w/.]+)""", txt) if not s.startswith("data/literature")]
    assert not bad, bad
    assert not (ROOT / "data" / "profiling_tables").exists() and not (ROOT / "results_v8").exists()
