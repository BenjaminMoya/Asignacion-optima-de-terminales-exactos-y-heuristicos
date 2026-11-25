"""Referencias del gap (BKS) solo desde fuentes oficiales o calculadas sobre archivos oficiales (V9c 5.2 y 5.3; plan 1.3).

BPP
  - Tripletas (Falkenauer_T): optimo conocido n/3 (construccion de la clase), sin calculo.
  - Uniformes (Falkenauer_U): CP-SAT sobre el archivo oficial, con la cota L2 de Martello y Toth como cota inferior;
    se detiene al probar optimalidad o al agotar el tope por instancia o el presupuesto global. Lo no cerrado se marca
    (proved = False) y su gap se mide contra la mejor solucion, que es una cota superior.
PFSP
  - Tabla publicada por Taillard (`best_lb_up.txt`): valor unico = cota inferior = superior (optimo conocido);
    rango `lb- ub` = instancia abierta. Se valida que esten las 40 instancias, que lower <= upper, que las abiertas sean las
    esperadas y que el informe de Brunner (PDF, v12) no reporte mejoras para ninguna de ellas.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import pandas as pd
from ortools.sat.python import cp_model

__all__ = ["l2_bound", "solve_bpp_reference", "parse_taillard_bounds", "pdf_improved_taillard", "pfsp_bks_table",
           "bpp_bks_table"]


# --- BPP ------------------------------------------------------------------------------
def l2_bound(sizes, capacity: int) -> int:
    """Cota inferior L2 de Martello y Toth (1990) para el empaquetado unidimensional."""
    w = sorted(sizes, reverse=True)
    C, half = capacity, capacity / 2
    best = math.ceil(sum(w) / C)
    for a in {0} | {x for x in w if x <= half}:
        j1 = sum(1 for x in w if x > C - a)
        j2 = [x for x in w if C - a >= x > half]
        j3 = sum(x for x in w if half >= x >= a)
        best = max(best, j1 + len(j2) + max(0, math.ceil((j3 - (len(j2) * C - sum(j2))) / C)))
    return best


def _ffd(inst) -> list[list[int]]:
    bins, loads = [], []
    for i in sorted(range(inst.n), key=lambda i: -inst.sizes[i]):
        for k, l in enumerate(loads):
            if l + inst.sizes[i] <= inst.capacity:
                bins[k].append(i)
                loads[k] += inst.sizes[i]
                break
        else:
            bins.append([i])
            loads.append(inst.sizes[i])
    return bins


def solve_bpp_reference(inst, time_s: float, workers: int = 3, seed: int = 0) -> dict:
    """Mejor solucion y cota para una instancia de BPP (CP-SAT con ruptura de simetria y pista de FFD)."""
    from src.terminals import make_terminal
    t0 = time.perf_counter()
    lb = max(l2_bound(inst.sizes, inst.capacity), inst.known_opt or 0)
    ffd = _ffd(inst)
    # fase heuristica (busqueda local sobre FFD): suele alcanzar la cota L2 en instancias donde CP-SAT no encuentra la
    # solucion; su mejor solucion es la cota superior inicial y la pista de CP-SAT
    if len(ffd) > lb and time_s > 0:
        s = make_terminal("bpp", "SwapLS").execute(inst, ffd, min(5.0, time_s / 4), seed)
        r = make_terminal("bpp", "LNS").execute(inst, s.solution, min(10.0, time_s / 4), seed)
        ffd = min([ffd, s.solution, r.solution], key=len)
    rank = {i: r for r, i in enumerate(sorted(range(inst.n), key=lambda i: -inst.sizes[i]))}
    ffd = sorted(ffd, key=lambda b: min(rank[i] for i in b))   # el contenedor k contiene un item de rango >= k: pista valida
    ub = len(ffd)
    if ub == lb or time_s <= 0:
        return dict(name=inst.name, value=ub, lower=lb, proved=ub == lb, source="heuristica=L2" if ub == lb else "heuristica",
                    seconds=time.perf_counter() - t0)
    order = sorted(range(inst.n), key=lambda i: -inst.sizes[i])
    pos = {i: r for r, i in enumerate(order)}
    nb = ub
    m = cp_model.CpModel()
    y = [m.NewBoolVar(f"y{k}") for k in range(nb)]
    x = {(i, k): m.NewBoolVar("") for i in range(inst.n) for k in range(min(pos[i] + 1, nb))}   # item de rango r -> bin <= r
    for i in range(inst.n):
        m.AddExactlyOne(x[i, k] for k in range(min(pos[i] + 1, nb)))
    for k in range(nb):
        m.Add(sum(inst.sizes[i] * x[i, k] for i in range(inst.n) if (i, k) in x) <= inst.capacity * y[k])
        if k:
            m.Add(y[k - 1] >= y[k])
    m.Add(sum(y) >= lb)
    m.Minimize(sum(y))
    for k, b in enumerate(ffd):                    # FFD numera los contenedores en orden de creacion: respeta la simetria
        m.AddHint(y[k], 1)
        for i in b:
            if (i, k) in x:
                m.AddHint(x[i, k], 1)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_s
    s.parameters.num_workers = workers
    s.parameters.random_seed = seed
    st = s.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        ub = min(ub, round(s.ObjectiveValue()))
    lb = max(lb, math.ceil(s.BestObjectiveBound() - 1e-9))
    return dict(name=inst.name, value=ub, lower=lb, proved=ub == lb, source="CP-SAT", seconds=time.perf_counter() - t0)


def bpp_bks_table(insts: list, cap_s: float, global_budget_s: float, workers: int, ckpt: Path, log=print) -> pd.DataFrame:
    """Referencias de BPP: tripletas con optimo conocido; uniformes con CP-SAT (reanudable por instancia)."""
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            done[r["name"]] = r
    spent = sum(r.get("seconds", 0.0) for r in done.values() if r["source"] == "CP-SAT")
    with open(ckpt, "a", encoding="utf8") as f:
        for inst in insts:
            if inst.name in done:
                continue
            if inst.known_opt:
                r = dict(name=inst.name, value=inst.known_opt, lower=inst.known_opt, proved=True, source="optimo conocido n/3",
                         seconds=0.0)
            else:
                left = max(0.0, global_budget_s - spent)
                r = solve_bpp_reference(inst, min(cap_s, left), workers)
                spent += r["seconds"] if r["source"] == "CP-SAT" else 0.0
                log(f"  {inst.name}: valor {r['value']} cota {r['lower']} ({'probado' if r['proved'] else 'abierto'}, "
                    f"{r['seconds']:.1f} s)")
            done[inst.name] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
    return pd.DataFrame([done[i.name] for i in insts])


# --- PFSP -----------------------------------------------------------------------------
def parse_taillard_bounds(path: Path) -> dict[str, tuple[int, int]]:
    """{'ta051': (lower, upper)} de la tabla de Taillard. Valor unico = optimo conocido (lower = upper)."""
    out: dict[str, tuple[int, int]] = {}
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        m = re.match(r"\s*ta(\d{3})-(\d{3})\s+(.*)$", line)
        if not m:
            continue
        first, last, cells = int(m[1]), int(m[2]), m[3].split("|")
        if len(cells) != last - first + 1:
            raise ValueError(f"linea mal formada en {path.name}: {line!r}")
        for k, c in enumerate(cells):
            name = f"ta{first + k:03d}"
            r = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", c)
            v = (int(r[1]), int(r[2])) if r else (int(c.strip()),) * 2
            if name in out and out[name] != v:
                raise ValueError(f"{name} aparece con dos valores distintos en {path.name}")
            out.setdefault(name, v)
    return out


def pdf_improved_taillard(pdf: Path) -> tuple[dict[str, int], set[str]]:
    """({instancia de Taillard: makespan mejorado reportado}, instancias mencionadas) en el informe de Brunner."""
    from pypdf import PdfReader
    text = "\n".join(p.extract_text() or "" for p in PdfReader(str(pdf)).pages)
    improved = {f"ta{int(n):03d}": int(c) for n, c in re.findall(r"\bTa(\d{3})\s*\(\s*cost\s*:?\s*(\d+)", text)}
    mentioned = {f"ta{int(n):03d}" for n in re.findall(r"\b[Tt]a(\d{3})\b", text)}
    return improved, mentioned


def pfsp_bks_table(names: list[str], table: Path, pdf: Path, expected_open: list[str]) -> pd.DataFrame:
    """Referencias de PFSP validadas. Lanza ValueError si alguna verificacion falla (no hay alternativa: plan 1.3).

    `expected_open` lista las abiertas de todas las clases; se compara con las abiertas entre `names`. Con el PDF, cada
    mejora reportada para una instancia del proyecto debe estar ya incorporada en la tabla (cota superior <= mejora).
    """
    if not table.exists():
        raise ValueError(f"falta {table} (fuente [5] del informe de Brunner); no hay referencia alternativa para PFSP")
    b = parse_taillard_bounds(table)
    missing = [n for n in names if n not in b]
    if missing:
        raise ValueError(f"la tabla de Taillard no trae {missing}")
    bad = [n for n in names if b[n][0] > b[n][1]]
    if bad:
        raise ValueError(f"lower > upper en {bad}")
    opened = sorted(n for n in names if b[n][0] < b[n][1])
    if opened != sorted(set(expected_open) & set(names)):
        raise ValueError(f"instancias abiertas {opened} distintas de las esperadas {sorted(expected_open)}: revisar a mano")
    if pdf.exists():
        improved, mentioned = pdf_improved_taillard(pdf)
        stale = sorted(n for n in names if n in improved and b[n][1] > improved[n])
        if stale:
            raise ValueError(f"el informe de Brunner reporta mejoras no incorporadas en la tabla para {stale}: actualizarla")
        inc = sorted(n for n in names if n in improved)
        check = (f"mejoras del informe ya incorporadas en la tabla ({', '.join(inc)})" if inc
                 else "sin mejoras para las instancias del proyecto")
    else:                      # los valores vienen de la tabla; la falta del PDF se reporta como compuerta no cumplida
        mentioned, check = set(), "no realizada: falta el PDF"
    return pd.DataFrame([dict(name=n, value=b[n][1], lower=b[n][0], proved=b[n][0] == b[n][1],
                              source="Taillard best_lb_up.txt", pdf_mentions=n in mentioned, pdf_check=check)
                         for n in names])


def ig_reference_job(job) -> dict:
    """Una corrida larga de IG desde NEH (referencia de una instancia de PFSP nueva, D34)."""
    from src.terminals import make_terminal
    inst, seconds, seed = job
    neh = make_terminal("pfsp", "NEH").execute(inst, None, seconds, seed)
    r = make_terminal("pfsp", "IG").execute(inst, neh.solution, seconds, seed)
    return dict(name=inst.name, seed=seed, value=int(min(neh.cost, r.cost)))


def pfsp_new_table(insts: list, runs: list[dict], seconds: float) -> pd.DataFrame:
    """Referencias de las instancias nuevas: mejor makespan de las corridas de IG (cota superior) y cota inferior de
    Taillard (por maquina); proved si coinciden."""
    best = pd.DataFrame(runs).groupby("name").value.min()
    n_runs = pd.DataFrame(runs).groupby("name").size()
    return pd.DataFrame([dict(name=i.name, value=int(best[i.name]), lower=int(i.lower_bound), proved=int(best[i.name]) == i.lower_bound,
                              source=f"mejor de {n_runs[i.name]} IG de {seconds:g} s (instancia nueva)", pdf_mentions=False,
                              pdf_check="no aplica") for i in insts])
