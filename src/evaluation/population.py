"""Arboles de prueba (V9c, sec. 2.3, 3.3 y 5.2): candidatas del modelo, estrategias de H1, asignaciones aleatorias,
referencias externas y linea base GP tipado libre.

La asignacion del modelo ES el algoritmo: arbol canonico SEQ(constructivo, SEQ...(mejoradores)), sin las hojas vacias.
Todas las estrategias de H1 comparten el presupuesto B, el numero de hojas y el ejecutor de arboles.
"""
from __future__ import annotations

import random

import pandas as pd

from src.allocation.cp_model import NULL, signature, solve_allocation
from src.evaluation.runner import primal_integral
from src.generator.tree import Node, crossover, gen_tree, is_valid, leaf, mutate, run_tree_capped

__all__ = ["REFERENCE", "balanced_tree", "tree_from_rows", "entry", "tree_signature", "random_assignments", "strategies",
           "predict_tree", "gp_search"]

REFERENCE = {"bpp": dict(builder="FFD", heur="SwapLS", ls="LNS", exact="CPSAT"),
             "pfsp": dict(builder="NEH", heur="IG", ls="InsertionLS", exact="CPSAT_Window")}
BUILDER_BUDGET = 0.05    # el constructivo corre hasta terminar; este valor solo cumple la validez tipada del arbol


def balanced_tree(builder: str, improvers: list[tuple[str, float]]) -> Node:
    """Arbol canonico balanceado: hoja 0 constructiva (rama ALG) y el resto, mejoradores (STEP)."""
    def step(ls):
        return leaf(*ls[0]) if len(ls) == 1 else Node("SEQ", [step(ls[:len(ls) // 2]), step(ls[len(ls) // 2:])])
    b = leaf(builder, BUILDER_BUDGET)
    return b if not improvers else Node("SEQ", [b, step(improvers)])


def tree_from_rows(rows: list[dict]) -> Node:
    """Arbol ejecutable de una asignacion (filas del modelo); omite el terminal vacio."""
    return balanced_tree(rows[0]["terminal"], [(r["terminal"], float(r["budget"])) for r in rows[1:] if r["terminal"] != NULL])


def tree_signature(tree: Node) -> tuple:
    """Secuencia de (terminal, presupuesto) de las hojas ejecutadas (el constructivo sin presupuesto)."""
    lv = tree.leaves()
    return ((lv[0].terminal, 0.0),) + tuple((l.terminal, round(l.budget, 3)) for l in lv[1:])


def entry(pid: str, group: str, tree: Node, domain: str, B: float, **extra) -> dict:
    """Registro: id, grupo, arbol serializado, firma y presupuesto de penalizacion (B, comun a todas las estrategias)."""
    assert is_valid(tree, domain), str(tree)
    return dict(id=pid, group=group, leaves=len(tree.leaves()), penalty_budget=B, desc=str(tree), tree=tree.to_dict(),
                signature=[list(x) for x in tree_signature(tree)], **extra)


def _restrict(opt: pd.DataFrame, kind: str) -> pd.DataFrame:
    return opt[(opt.role != "improver") | (opt.kind == kind)].reset_index(drop=True)


def random_assignments(domain: str, opt: pd.DataFrame, theta: list[float], L: int, B: float, n: int, rng: random.Random,
                       group: str = "aleatoria") -> list[dict]:
    """`n` asignaciones aleatorias factibles: constructivo y mejoradores al azar, presupuestos de Theta con suma <= B."""
    builders = sorted(set(opt[opt.role == "builder"].terminal))
    imps = sorted(set(opt[opt.role == "improver"].terminal))
    out = []
    for i in range(n):
        for _ in range(1000):
            bud = [rng.choice(theta) for _ in range(L - 1)]
            if sum(bud) <= B:
                break
        else:
            bud = [theta[0]] * (L - 1)
        t = balanced_tree(rng.choice(builders), [(rng.choice(imps), b) for b in bud])
        out.append(entry(f"{domain}-{group}{i:02d}", group, t, domain, B, seeds=[i]))
    return out


def strategies(domain: str, opt: pd.DataFrame, theta: list[float], L: int, B: float, eps: float, lam: float, n_seeds: int,
               rng: random.Random) -> tuple[list[dict], dict]:
    """Las cinco estrategias de H1 y las referencias externas (mismo B y numero de hojas).

    optima: modelo con el catalogo completo; todo_exacto / todo_heuristico: el mismo modelo con mejoradores de un solo
    tipo; uniforme: b = B/|L| (nivel de Theta mas cercano sin exceder) y terminales equiprobables, una asignacion por
    semilla; aleatoria: una asignacion factible por semilla. Devuelve (poblacion, coincidencias {grupo: grupo_optima}).
    """
    pop, sigs = [], {}
    for g, o in (("optima", opt), ("todo_exacto", _restrict(opt, "E")), ("todo_heuristico", _restrict(opt, "H"))):
        r = solve_allocation(o, L, B, eps, lam)
        if r["rows"]:
            pop.append(entry(f"{domain}-{g}", g, tree_from_rows(r["rows"]), domain, B, pred_cpu=r["cpu_pred"],
                             pred_gap=100 * r["gap_final"]))
            sigs[g] = signature(r["rows"])
    coincide = {g: "optima" for g in ("todo_exacto", "todo_heuristico") if g in sigs and sigs[g] == sigs.get("optima")}
    builders, imps = sorted(set(opt[opt.role == "builder"].terminal)), sorted(set(opt[opt.role == "improver"].terminal))
    b_u = max([t for t in theta if t <= B / (L - 1)] or [theta[0]])
    pop += [entry(f"{domain}-uniforme{i:02d}", "uniforme", balanced_tree(rng.choice(builders), [(rng.choice(imps), b_u)
                                                                                              for _ in range(L - 1)]),
                  domain, B, seeds=[i]) for i in range(n_seeds)]
    pop += random_assignments(domain, opt, theta, L, B, n_seeds, rng, "aleatoria")
    ref = REFERENCE[domain]
    pop.append(entry(f"{domain}-ref_solo_exacto", "ref_solo_exacto", balanced_tree(ref["builder"], [(ref["exact"], B)]), domain, B))
    pop.append(entry(f"{domain}-ref_solo_heuristica", "ref_solo_heuristica", balanced_tree(ref["builder"], [(ref["heur"], B)]), domain, B))
    pop.append(entry(f"{domain}-ref_hibrido_manual", "ref_hibrido_manual",
                     balanced_tree(ref["builder"], [(ref["ls"], B / 2), (ref["exact"], B / 2)]), domain, B))
    return pop, coincide


def predict_tree(opt: pd.DataFrame, tree: Node) -> tuple[float, float] | None:
    """(CPU en s, gap en %) predichos componiendo las celdas a lo largo de la cadena de estados; None si falta una celda."""
    lv = tree.leaves()
    row = opt[(opt.terminal == lv[0].terminal) & (opt.s_in == 0)]
    if row.empty:
        return None
    cpu, gap, state = float(row.cpu_s.iloc[0]), float(row.gap_pct.iloc[0]), int(row.s_out.iloc[0])
    for l in lv[1:]:
        if state == 4:                                  # sin mejora posible: el terminal no cambia el estado
            row = opt[(opt.terminal == l.terminal) & (abs(opt.budget - l.budget) < 1e-9)]
            cpu += float(row.cpu_s.mean()) if len(row) else 0.0
            continue
        row = opt[(opt.terminal == l.terminal) & (abs(opt.budget - l.budget) < 1e-9) & (opt.s_in == state)]
        if row.empty:
            return None
        cpu, gap, state = cpu + float(row.cpu_s.iloc[0]), float(row.gap_pct.iloc[0]), int(row.s_out.iloc[0])
    return cpu, gap


def _fit_budget(tree: Node, B: float) -> Node:
    tot = tree.total_budget()
    if tot <= B:
        return tree
    t = tree.copy()
    for l in t.leaves():
        l.budget = max(0.001, round(l.budget * B / tot, 3))
    return t


def gp_search(domain: str, insts: list, refs: dict, B: float, pop: int, gens: int, seed: int) -> tuple[Node, list[dict]]:
    """GP tipado libre (sin el modelo, linea base de la practica actual): minimiza la integral primal media (el mismo
    criterio con que la carrera elige entre las candidatas) sobre instancias de ENTRENAMIENTO. Torneo de 2, cruce 0,7, mutacion 0,3, elitismo 1. Devuelve (mejor arbol, registro por evaluacion con el
    CPU acumulado de diseno y el mejor costo hasta el momento, para la curva C1)."""
    rng, log, state = random.Random(seed), [], dict(cpu=0.0, best=float("inf"), best_tree=None)

    def fitness(t: Node) -> float:
        cs = []
        for inst in insts:
            _, _, cpu, _, _, cum, costs = run_tree_capped(t, inst, seed)
            state["cpu"] += cpu
            ref = refs[inst.name]
            cs.append(primal_integral(cum, [max(0.0, (c - ref) / ref * 100) for c in costs], B))
        f = sum(cs) / len(cs)
        if f < state["best"]:
            state["best"], state["best_tree"] = f, t
        log.append(dict(evaluation=len(log) + 1, cpu=state["cpu"], fitness=f, best=state["best"]))
        return f

    popu = [_fit_budget(gen_tree(domain, rng, 3), B) for _ in range(pop)]
    fit = [fitness(t) for t in popu]
    for _ in range(gens):
        nxt = [popu[min(range(pop), key=fit.__getitem__)]]
        while len(nxt) < pop:
            a, b = (min(rng.sample(range(pop), 2), key=fit.__getitem__) for _ in range(2))
            child = crossover(popu[a], popu[b], domain, rng) if rng.random() < 0.7 else mutate(popu[a], domain, rng)
            nxt.append(_fit_budget(child, B))
        popu, fit = nxt, [fitness(t) for t in nxt]
    return state["best_tree"], log
