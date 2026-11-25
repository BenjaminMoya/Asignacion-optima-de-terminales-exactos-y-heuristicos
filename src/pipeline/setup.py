"""Etapas de preparacion: env (reloj y entorno), data (instancias, manifiesto, particiones, OE2) y bks (referencias)."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
import time

import numpy as np
import pandas as pd

from src.config import OFFICIAL, ROOT
from src.core import timing
from src.core.bks import bpp_bks_table, ig_reference_job, pfsp_bks_table, pfsp_new_table
from src.core.instance import gen_taillard
from src.core.official import manifest
from src.core.parallel import _call, pinned_pool, run_jobs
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
def _write_instance(inst, path) -> None:
    """Formato BPPLIB (n, C, pesos) o Taillard/OR-Library (n m, luego m filas de n tiempos)."""
    if inst.domain == "bpp":
        txt = "\n".join(map(str, [inst.n, inst.capacity, *inst.sizes]))
    else:
        txt = f"{inst.n} {inst.m}\n" + "\n".join(" ".join(str(inst.p[j][k]) for j in range(inst.n)) for k in range(inst.m))
    path.write_text(txt + "\n", encoding="utf8")


def stage_data(ctx: Ctx) -> None:
    from src.analysis.benchmark import validity_study
    from src.analysis.equivalence import equivalence
    from src.core.official import instances, load_bpp, load_pfsp
    from src.core.testgen import large_item_range, seed_for
    m = manifest()
    ctx.cfg.path("data", "MANIFEST_SHA256.json").write_text(json.dumps(m, indent=1), encoding="utf8")
    p = ctx.cfg["partition"]
    # --- seleccion de la prueba PFSP al estilo de Taillard (D35): resolucion breve de las candidatas y las mas dificiles
    from src.core import testgen
    sc, cands = p["test_screen"], testgen.pfsp_candidates()
    ctx.log(f"PFSP: {len(cands)} candidatas de prueba; resolucion breve (1 IG de {sc['seconds']} s desde NEH)")
    runs = run_jobs(ig_reference_job, [(c, sc["seconds"], 0) for c in cands], lambda j: j[0].name, ctx.cfg["run"]["workers"],
                    ctx.clock_cfg(), ctx.cfg.path("data", "pfsp_screen.jsonl"), ctx.cfg["clock"]["canary_tol"], ctx.log)
    screen = {r["name"]: r["value"] for r in runs}
    sel = testgen.select_pfsp(screen)
    pd.DataFrame([dict(name=c.name, klass=c.klass, screen=screen[c.name], lower=c.lower_bound,
                       gap_lb=100 * (screen[c.name] - c.lower_bound) / c.lower_bound, selected=c.name in sel) for c in cands]
                 ).to_csv(ctx.cfg.path("data", "pfsp_screen.csv"), index=False)
    testgen.SELECTION_FILE.write_text(json.dumps(dict(criterion="mayor gap de la solucion breve frente a la cota inferior",
                                                      seconds=sc["seconds"], selected=sel), indent=1), encoding="utf8")
    parts, new = {}, {}
    for dom in ("bpp", "pfsp"):
        sets = {k: instances(dom, k) for k in ("train", "val", "test")}
        parts[dom] = {k: [i.name for i in v] for k, v in sets.items()}
        new[dom] = sets["test"]
        tr, va, te = (set(parts[dom][k]) for k in ("train", "val", "test"))
        classes = [sorted({i.klass for i in v}) for v in sets.values()]
        ctx.gate("data", f"particiones_{dom}", not (tr & va or tr & te or va & te) and classes[0] == classes[1] == classes[2],
                 f"train {len(tr)}, val {len(va)}, test {len(te)} (nuevas); disjuntas por instancia y estratificadas por clase "
                 f"({', '.join(classes[0])})")
    ctx.cfg.path("data", "partitions.json").write_text(json.dumps(parts, indent=1), encoding="utf8")
    # --- prueba nueva (D34, D35): archivos, semillas y SHA-256
    reg = dict(rule=p["test_rule"], bpp_large_item_range=list(large_item_range()), instances={})
    for dom in ("bpp", "pfsp"):
        for i in new[dom]:
            f = ctx.cfg.path("data", "test_instances", f"{i.name}.txt")
            _write_instance(i, f)
            reg["instances"][i.name] = dict(domain=dom, klass=i.klass, seed=seed_for(dom, i.klass, int(i.name.rsplit("_", 1)[1]), p["test_rule"]),
                                            sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    ctx.cfg.path("data", "TEST_INSTANCES.json").write_text(json.dumps(reg, indent=1), encoding="utf8")
    ctx.log(f"prueba nueva: {len(reg['instances'])} instancias (regla '{p['test_rule']}'; item grande BPP en "
            f"[{reg['bpp_large_item_range'][0]}, {reg['bpp_large_item_range'][1]}])")
    eq = p["equivalence"]
    for dom, off in (("bpp", load_bpp()), ("pfsp", load_pfsp())):
        t = equivalence(list(new[dom]), list(off), eq["n_mc"], eq["alpha"])
        t.assign(domain=dom).to_csv(ctx.cfg.path("data", f"equivalence_{dom}.csv"), index=False)
        bad = t[t.differs]
        ctx.gate("data", f"equivalencia_{dom}", bad.empty, f"{len(t)} contrastes (clase x descriptor), menor p de Holm "
                 f"{t.p_holm.min():.3f}" + ("" if bad.empty else "; difieren: " + ", ".join(f"{r.klass}/{r.descriptor}" for r in bad.itertuples())
                                              + " (se informa como limitacion; no se regenera)"))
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
    from src.core.official import instances
    b = ctx.cfg["bks"]
    used = {d: {k: instances(d, k) for k in ("train", "val", "test")} for d in ("bpp", "pfsp")}
    bpp = [i for k in ("train", "val", "test") for i in used["bpp"][k]]
    ctx.log("BPP: tripletas (oficiales y nuevas) con optimo conocido n/3")
    tb = bpp_bks_table(bpp, b["bpp_cap_s"], b["bpp_global_budget_h"] * 3600, b["bpp_workers"], ctx.cfg.path("bks", "bpp_ckpt.jsonl"),
                       ctx.log)
    tb.to_csv(ctx.cfg.path("bks", "bks_bpp.csv"), index=False)
    for part in ("train", "val", "test"):
        sub = tb[tb.name.isin({i.name for i in used["bpp"][part]})]
        ctx.gate("bks", f"bpp_{part}_probadas", None, f"{int(sub.proved.sum())}/{len(sub)} con optimo probado")
    pf = [i.name for k in ("train", "val") for i in used["pfsp"][k]]
    tp = pfsp_bks_table(pf, ROOT / b["pfsp_file"], ROOT / b["pfsp_crosscheck_pdf"], b["pfsp_expected_open"])
    ctx.gate("bks", "pfsp_tabla_taillard", True, f"{len(tp)} instancias oficiales; {int(tp.proved.sum())} cerradas; abiertas: "
             f"{', '.join(tp[~tp.proved].name) or 'ninguna'}")
    ctx.gate("bks", "pfsp_verificacion_pdf", not tp.pdf_check.iloc[0].startswith("no realizada"), tp.pdf_check.iloc[0])
    # instancias nuevas (D34): mejor de `runs` corridas largas de IG desde NEH; cota inferior de Taillard
    g, new = b["pfsp_new_ig"], used["pfsp"]["test"]
    ctx.log(f"PFSP: referencias de {len(new)} instancias nuevas ({g['runs']} IG de {g['seconds']} s cada una)")
    runs = run_jobs(ig_reference_job, [(i, g["seconds"], s) for i in new for s in range(g["runs"])], lambda j: f"{j[0].name}|{j[2]}",
                    ctx.cfg["run"]["workers"], ctx.clock_cfg(), ctx.cfg.path("bks", "pfsp_new_ckpt.jsonl"), ctx.cfg["clock"]["canary_tol"], ctx.log)
    tn = pfsp_new_table(list(new), runs, g["seconds"])
    gap_lb = 100 * (tn.value - tn.lower) / tn.lower
    ctx.gate("bks", "pfsp_nuevas_referencia", None, f"{len(tn)} instancias; {int(tn.proved.sum())} con IG = cota inferior; "
             f"distancia media de la referencia a la cota inferior {gap_lb.mean():.2f} % (max {gap_lb.max():.2f} %)")
    pd.concat([tp, tn], ignore_index=True).to_csv(ctx.cfg.path("bks", "bks_pfsp.csv"), index=False)
