"""Arboles de prueba (propuesta V8, sec. 2.3, 3.3 y 5.2): candidatas del modelo, estrategias de H1 y referencias externas.

El modelo de asignacion decide terminal Y presupuesto de cada hoja, y esa asignacion ES el algoritmo (arbol canonico
SEQ(constructivo, SEQ...(mejoradores)); las hojas con terminal vacio se omiten). El modelo propone las N mejores
asignaciones; el protocolo de racing elige entre ellas. GP tipado libre (sin el modelo) es la linea base externa.
Solo se leen tablas de entrenamiento (el DP y CP-SAT lo exigen via `options`).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from src.allocation.cp_model import NULL
from src.allocation.dp import candidates, solve_dp
from src.evaluation.racing import run_cost
from src.generator.tree import Node, crossover, gen_tree, is_valid, leaf, mutate, run_tree
from src.profiling.exporter import THETA

__all__ = ["balanced_tree", "tree_from_rows", "entry", "model_candidates", "strategies", "random_assignments", "gp_search",
           "save_population", "load_population"]

# --- Constantes --------------------------------------------------------------
REFERENCE = {"bpp": dict(builder="FFD", heur="SwapLS", exact="CPSAT"),                # referencias externas de la propuesta
             "pfsp": dict(builder="NEH", heur="IG", ls="InsertionLS", exact="CPSAT_Window")}
BUILDER_BUDGET = 0.05    # el perfil de un constructivo tiene presupuesto 0; este valor solo valida el arbol


# --- Arboles -----------------------------------------------------------------
def balanced_tree(builder: tuple[str, float], improvers: list[tuple[str, float]]) -> Node:
    """Arbol canonico balanceado: hoja 0 constructiva (rama ALG de la izquierda) y el resto, mejoradores (STEP)."""
    def step(ls):
        return leaf(*ls[0]) if len(ls) == 1 else Node("SEQ", [step(ls[:len(ls) // 2]), step(ls[len(ls) // 2:])])
    b = leaf(builder[0], builder[1] if builder[1] > 0 else BUILDER_BUDGET)
    return b if not improvers else Node("SEQ", [b, step(improvers)])


def tree_from_rows(rows: list[dict]) -> Node:
    """Arbol ejecutable de una asignacion (filas del modelo: terminal y presupuesto por hoja); omite el terminal vacio."""
    return balanced_tree((rows[0]["terminal"], 0.0), [(r["terminal"], r["budget"]) for r in rows[1:] if r["terminal"] != NULL])


def entry(pid: str, group: str, tree: Node, domain: str, **extra) -> dict:
    """Registro de poblacion: id, grupo (estrategia), arbol serializado y presupuesto total."""
    assert is_valid(tree, domain), str(tree)
    return dict(id=pid, group=group, leaves=len(tree.leaves()), budget=tree.total_budget(), desc=str(tree), tree=tree.to_dict(), **extra)


def _restrict(opt: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Catalogo con mejoradores de un solo tipo (los constructivos y el terminal vacio se conservan)."""
    return opt[(opt.role != "improver") | (opt.kind == kind)].reset_index(drop=True)


# --- Candidatas del modelo y estrategias -----------------------------------------
def model_candidates(domain: str, opt: pd.DataFrame, L: int, n: int) -> list[dict]:
    """Las N mejores asignaciones del modelo a lo largo de la frontera costo-calidad, como arboles ejecutables."""
    return [entry(f"{domain}-cand{i:02d}", "model", tree_from_rows(c["rows"]), domain, pred_cost=c["cost"], pred_gap=c["gap_final"])
            for i, c in enumerate(candidates(opt, L, n))]


def random_assignments(domain: str, opt: pd.DataFrame, L: int, B: float, n: int, rng: random.Random, group: str = "random") -> list[dict]:
    """`n` asignaciones aleatorias factibles (terminales y presupuestos de THETA al azar, sum b <= B)."""
    builders = sorted(set(opt[opt.role == "builder"].terminal))
    imps = sorted(set(opt[opt.role == "improver"].terminal))
    out = []
    for i in range(n):
        for _ in range(500):
            bud = [rng.choice(THETA) for _ in range(L - 1)]
            if sum(bud) <= B:
                break
        else:
            bud = [THETA[0]] * (L - 1)
        t = balanced_tree((rng.choice(builders), 0.0), [(rng.choice(imps), b) for b in bud])
        out.append(entry(f"{domain}-{group}{i:02d}", group, t, domain, seeds=[i]))
    return out


def strategies(domain: str, opt: pd.DataFrame, L: int, B: float, eps: float, lam: float, n_seeds: int, rng: random.Random) -> list[dict]:
    """Las cinco estrategias de H1 (misma B y mismo numero de hojas) mas las referencias externas.

    optima: DP del modelo; uniforme: b = B/|L| (nivel de THETA mas cercano sin exceder B) y terminales equiprobables, una asignacion por semilla;
    aleatoria: una asignacion factible por semilla; todo_exacto / todo_heuristico: el mismo optimizador con el catalogo
    restringido a un tipo. Referencias: solo exacto, solo heuristica, hibrido manual fijo.
    """
    pop = []
    for g, o in (("optima", opt), ("todo_exacto", _restrict(opt, "E")), ("todo_heuristico", _restrict(opt, "H"))):
        r = solve_dp(o, L, B, eps, lam)
        if r["rows"]:
            pop.append(entry(f"{domain}-{g}", g, tree_from_rows(r["rows"]), domain, pred_cost=r["cost"], pred_gap=r["gap_final"]))
    builders, imps = sorted(set(opt[opt.role == "builder"].terminal)), sorted(set(opt[opt.role == "improver"].terminal))
    b_u = max([t for t in THETA if t <= B / L] or [THETA[0]])
    pop += [entry(f"{domain}-uniforme{i:02d}", "uniforme", balanced_tree((rng.choice(builders), 0.0), [(rng.choice(imps), b_u) for _ in range(L - 1)]),
                  domain, seeds=[i]) for i in range(n_seeds)]
    pop += random_assignments(domain, opt, L, B, n_seeds, rng, "aleatoria")
    ref = REFERENCE[domain]
    pop.append(entry(f"{domain}-ref_solo_exacto", "ref_solo_exacto", balanced_tree((ref["builder"], 0.0), [(ref["exact"], B)]), domain))
    pop.append(entry(f"{domain}-ref_solo_heuristica", "ref_solo_heuristica", balanced_tree((ref["builder"], 0.0), [(ref["heur"], B)]), domain))
    ls = ref.get("ls", ref["heur"])
    pop.append(entry(f"{domain}-ref_hibrido_manual", "ref_hibrido_manual", balanced_tree((ref["builder"], 0.0), [(ls, B / 2), (ref["exact"], B / 2)]), domain))
    return pop


# --- Linea base: GP tipado libre ------------------------------------------------
def _fit_budget(tree: Node, B: float) -> Node:
    """Escala los presupuestos de las hojas para que el arbol no use mas que B (mismas condiciones que el resto)."""
    tot = tree.total_budget()
    if tot <= B:
        return tree
    t = tree.copy()
    for l in t.leaves():
        l.budget = max(0.001, round(l.budget * B / tot, 3))
    return t


def gp_search(domain: str, insts: list, bks: dict[str, float], B: float, tau: float, pop: int = 10, gens: int = 4,
              seed: int = 0) -> Node:
    """GP tipado libre (sin el modelo): descubre estructura, terminales y presupuesto minimizando el costo PAR10 medio
    sobre instancias de ENTRENAMIENTO. Seleccion por torneo de 2, cruce 0,7, mutacion 0,3, elitismo 1."""
    rng = random.Random(seed)

    def fitness(t: Node) -> float:
        cs = []
        for inst in insts:
            _, cost, cpu, _ = run_tree(t, inst, seed)
            cs.append(run_cost(cpu, (cost - bks[inst.name]) / bks[inst.name] * 100, t.total_budget(), tau, False))
        return sum(cs) / len(cs)

    popu = [_fit_budget(gen_tree(domain, rng, 3), B) for _ in range(pop)]
    fit = [fitness(t) for t in popu]
    for _ in range(gens):
        nxt = [popu[min(range(pop), key=fit.__getitem__)]]
        while len(nxt) < pop:
            a, b = (min(rng.sample(range(pop), 2), key=fit.__getitem__) for _ in range(2))
            child = crossover(popu[a], popu[b], domain, rng) if rng.random() < 0.7 else mutate(popu[a], domain, rng)
            nxt.append(_fit_budget(child, B))
        popu, fit = nxt, [fitness(t) for t in nxt]
    return popu[min(range(pop), key=fit.__getitem__)]


# --- Persistencia --------------------------------------------------------------
def save_population(pop: list[dict], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(pop, indent=1))


def load_population(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text())
