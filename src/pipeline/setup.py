"""Etapas de preparacion: env (reloj y entorno), data (instancias, manifiesto, particiones, OE2) y bks (referencias)."""
from __future__ import annotations

import json
import multiprocessing as mp
import platform
import subprocess
import time

import numpy as np
import pandas as pd

from src.config import OFFICIAL, ROOT
from src.core import timing
from src.core.bks import bpp_bks_table, pfsp_bks_table
from src.core.instance import gen_taillard
from src.core.official import load_official, manifest, partition_of
from src.core.parallel import _call, pinned_pool
from src.pipeline.core import Ctx

__all__ = ["stage_env", "stage_data", "stage_bks", "theta"]


def theta(b_min: float, b_max: float, levels: int) -> list[float]:
    """Grilla de presupuestos: `levels` niveles logaritmicos entre b_min y b_max, en multiplos de 1 ms."""
    return [float(x) for x in np.unique(np.round(np.geomspace(b_min, b_max, levels), 3))]


def _calib_task(arg):
    barrier, seconds, reps = arg
    barrier.wait()                       # los 3 procesos calibran a la vez: la medicion es bajo carga
    return timing.calibrate(seconds, reps)


def _versions() -> dict:
    import highspy
    import ortools
    import scipy
    v = dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
             scipy=scipy.__version__, ortools=ortools.__version__, highspy=getattr(highspy, "__version__", "?"))
    try:
        v["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        v["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain", "src", "config"], cwd=ROOT, capture_output=True,
                                             text=True).stdout.strip())
    except OSError:
        pass
    return v


# --- env ------------------------------------------------------------------------------------
def stage_env(ctx: Ctx) -> None:
    c = ctx.cfg["clock"]
    res_pt, res_pc = timing.measure_resolution(time.process_time), timing.measure_resolution(time.perf_counter, 20000)
    cores = timing.physical_cores()
    ctx.log(f"nucleos fisicos (SO): {cores}; resolucion process_time {res_pt * 1e3:.3f} ms, perf_counter {res_pc * 1e6:.2f} us")
    w = ctx.cfg["run"]["workers"]
    barrier = mp.get_context("spawn").Manager().Barrier(w)
    with pinned_pool(w, "fine") as ex:
        outs = [f.result() for f in [ex.submit(_call, (_calib_task, (barrier, c["calibration_seconds"], c["calibration_reps"])))
                                     for _ in range(w)]]
    cal = [dict(core=m["core"], **o) for o, m in outs]
    worst = max(abs(r - 1) for x in cal for r in x["ratios"])
    # criterio: la mediana de cada nucleo (robusta a una interrupcion aislada del sistema; el canario vigila las demas)
    med = max(abs(x["ratio_median"] - 1) for x in cal)
    ok = c["mode"] == "fine" and med <= c["calibration_tol"]
    mode = "fine" if ok else "coarse"
    res = res_pc if mode == "fine" else res_pt
    b = ctx.cfg["budgets"]
    b_min = timing.b_min_for(res, b["floor"], b["resolution_factor"])
    th = theta(b_min, b["b_max"], b["levels"])
    rate = float(np.median([x["iters_per_s"] for x in cal]))
    env = dict(clock_mode=mode, resolution_process_time=res_pt, resolution_perf_counter=res_pc, physical_cores=cores,
               calibration=cal, calibration_worst_dev=worst, calibration_median_dev=med, canary_iters=int(rate * c["canary_seconds"]), b_min=b_min,
               theta=th, versions=_versions(), config_hash=ctx.cfg.hash, run_id=ctx.cfg.hash[:10])
    ctx.cfg.path("env.json").write_text(json.dumps(env, indent=1), encoding="utf8")
    ctx.gate("env", "calibracion_reloj", ok, f"desviacion de la mediana por nucleo {med:.2%} (tol {c['calibration_tol']:.0%}; "
             f"peor bloque individual {worst:.2%}); "
             f"modo {mode}; b_min = {b_min * 1e3:.1f} ms; {len(th)} niveles de presupuesto")
    if not ok:
        ctx.log("ADVERTENCIA: se usa el plan B (process_time y b_min elevado); el informe lo declara")


# --- data -----------------------------------------------------------------------------------
def stage_data(ctx: Ctx) -> None:
    from src.analysis.benchmark import validity_study
    m = manifest()
    ctx.cfg.path("data", "MANIFEST_SHA256.json").write_text(json.dumps(m, indent=1), encoding="utf8")
    insts = load_official()
    parts = {}
    for dom in ("bpp", "pfsp"):
        p = {"train": [], "val": [], "test": []}
        for i in insts:
            if i.domain == dom:
                p[partition_of(i)].append(i.name)
        parts[dom] = p
        tr, va, te = map(set, p.values())
        ctx.gate("data", f"particiones_{dom}", not (tr & va or tr & te or va & te),
                 f"train {len(tr)}, val {len(va)}, test {len(te)} (disjuntas por clase)")
    ctx.cfg.path("data", "partitions.json").write_text(json.dumps(parts, indent=1), encoding="utf8")
    ctl = gen_taillard(20, 5, 873654221)          # matriz de control publicada en flowshop2.txt
    ctx.gate("data", "control_taillard", [ctl.p[j][0] for j in range(5)] == [54, 83, 15, 71, 77],
             "generador oficial reproduce la matriz de control de flowshop2.txt (semilla 873654221)")
    pdf = ctx.cfg["bks"]["pfsp_crosscheck_pdf"].split("/", 1)[1]
    ctx.gate("data", "fuentes_pfsp", "PFSP/best_lb_up.txt" in m,
             f"tabla de Taillard registrada (sha256 {m.get('PFSP/best_lb_up.txt', '-')[:12]}...)")
    ctx.gate("data", "pdf_verificacion", pdf in m, "PDF de Brunner (v12) registrado" if pdf in m else
             "falta el PDF de Brunner: la verificacion cruzada de PFSP no se puede realizar")
    v = validity_study(1000)
    v.to_csv(ctx.cfg.path("data", "oe2_tree_validity.csv"), index=False)
    ctx.gate("data", "oe2_arboles_validos", bool(v.valid.all()), f"{int(v.valid.sum())}/{len(v)} arboles tipados validos")
    ctx.log(f"{len(m)} archivos oficiales con SHA-256")


# --- bks -------------------------------------------------------------------------------------
def stage_bks(ctx: Ctx) -> None:
    b = ctx.cfg["bks"]
    insts = load_official()
    bpp = [i for i in insts if i.domain == "bpp"]
    ctx.log(f"BPP: CP-SAT sobre Falkenauer U (tope {b['bpp_cap_s']} s por instancia, presupuesto global {b['bpp_global_budget_h']} h); "
            "tripletas con optimo n/3")
    order = sorted(bpp, key=lambda i: ({"train": 0, "val": 1, "test": 2}[partition_of(i)], i.name))
    tb = bpp_bks_table(order, b["bpp_cap_s"], b["bpp_global_budget_h"] * 3600, b["bpp_workers"], ctx.cfg.path("bks", "bpp_ckpt.jsonl"),
                       ctx.log)
    tb.to_csv(ctx.cfg.path("bks", "bks_bpp.csv"), index=False)
    for part in ("train", "val", "test"):
        sub = tb[tb.name.isin({i.name for i in bpp if partition_of(i) == part})]
        ctx.gate("bks", f"bpp_{part}_probadas", None, f"{int(sub.proved.sum())}/{len(sub)} con optimo probado")
    pf = [i.name for i in insts if i.domain == "pfsp"]
    tp = pfsp_bks_table(pf, ROOT / b["pfsp_file"], ROOT / b["pfsp_crosscheck_pdf"], b["pfsp_expected_open"])
    tp.to_csv(ctx.cfg.path("bks", "bks_pfsp.csv"), index=False)
    ctx.gate("bks", "pfsp_tabla_taillard", True, f"{len(tp)} instancias; {int(tp.proved.sum())} cerradas; abiertas: "
             f"{', '.join(tp[~tp.proved].name)}")
    ctx.gate("bks", "pfsp_verificacion_pdf", tp.pdf_check.iloc[0].startswith("sin"), tp.pdf_check.iloc[0])
