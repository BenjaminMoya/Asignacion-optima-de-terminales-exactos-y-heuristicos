"""Arboles de algoritmos fuertemente tipados.

Gramatica tipada (todos los nodos operan sobre una solucion del mismo dominio):
    ALG  := BUILDER | SEQ(ALG, STEP)
    STEP := IMPROVER | SEQ(STEP, STEP) | IF_IMPROVED(STEP, STEP) | REPEAT_UNTIL(STEP, k)
Un arbol es valido si es un ALG: la primera hoja ejecutada es un constructivo y el resto son mejoradores
del mismo dominio. Semantica:
  SEQ(a,b)            ejecuta a y luego b.
  IF_IMPROVED(a,b)    ejecuta a; si no mejoro la solucion, ejecuta b (respaldo / diversificacion / exacto).
  REPEAT_UNTIL(a,k)   repite a hasta k veces o hasta que una repeticion no mejore.
Cada hoja lleva su presupuesto de tiempo (s), que es lo que asigna el modelo de OE3.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from src.terminals import make_terminal, terminal_names

_META: dict[tuple[str, str], tuple[str, str]] = {}


def meta(domain: str, name: str) -> tuple[str, str]:
    """(kind, role) del terminal."""
    if (domain, name) not in _META:
        t = make_terminal(domain, name)
        _META[domain, name] = (t.kind, t.role)
    return _META[domain, name]


@dataclass
class Node:
    op: str                                  # LEAF | SEQ | IF_IMPROVED | REPEAT_UNTIL
    children: list["Node"] = field(default_factory=list)
    terminal: str | None = None
    budget: float = 0.0
    reps: int = 1

    def copy(self) -> "Node":
        return Node(self.op, [c.copy() for c in self.children], self.terminal, self.budget, self.reps)

    def depth(self) -> int:
        return 1 + max((c.depth() for c in self.children), default=0)

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def leaves(self) -> list["Node"]:
        return [self] if self.op == "LEAF" else [l for c in self.children for l in c.leaves()]

    def to_dict(self) -> dict:
        return {"op": self.op, "children": [c.to_dict() for c in self.children], "terminal": self.terminal,
                "budget": self.budget, "reps": self.reps}

    @staticmethod
    def from_dict(d: dict) -> "Node":
        return Node(d["op"], [Node.from_dict(c) for c in d["children"]], d["terminal"], d["budget"], d["reps"])

    def total_budget(self) -> float:
        """Suma de presupuestos de las hojas, con REPEAT_UNTIL contado reps veces (cota superior del CPU del arbol)."""
        if self.op == "LEAF":
            return self.budget
        t = sum(c.total_budget() for c in self.children)
        return t * self.reps if self.op == "REPEAT_UNTIL" else t

    def __str__(self) -> str:
        if self.op == "LEAF":
            return f"{self.terminal}@{self.budget:g}s"
        if self.op == "REPEAT_UNTIL":
            return f"REPEAT_UNTIL({self.children[0]}, {self.reps})"
        return f"{self.op}({', '.join(map(str, self.children))})"


def leaf(name: str, budget: float = 0.1) -> Node:
    return Node("LEAF", terminal=name, budget=budget)


# ----------------------------------------------------------------------------- validacion independiente
def node_type(n: Node, domain: str) -> str | None:
    """Tipo ('ALG' | 'STEP') del nodo, o None si esta mal tipado."""
    if n.op == "LEAF":
        if n.terminal not in terminal_names(domain) or n.budget <= 0:
            return None
        return "ALG" if meta(domain, n.terminal)[1] == "builder" else "STEP"
    ts = [node_type(c, domain) for c in n.children]
    if None in ts:
        return None
    if n.op == "SEQ":
        if len(ts) != 2:
            return None
        if ts[0] == "ALG" and ts[1] == "STEP":
            return "ALG"
        return "STEP" if ts == ["STEP", "STEP"] else None
    if n.op == "IF_IMPROVED":
        return "STEP" if ts == ["STEP", "STEP"] else None
    if n.op == "REPEAT_UNTIL":
        return "STEP" if ts == ["STEP"] and n.reps >= 1 else None
    return None


def is_valid(tree: Node, domain: str) -> bool:
    return node_type(tree, domain) == "ALG"


# ----------------------------------------------------------------------------- ejecucion
class _Capped(Exception):
    pass


def run_tree(tree: Node, inst, seed: int = 0, terminals: dict | None = None):
    """Ejecuta el arbol. Devuelve (solucion, costo, cpu_total, n_hojas_ejecutadas)."""
    return run_tree_capped(tree, inst, seed, terminals)[:4]


def run_tree_capped(tree: Node, inst, seed: int = 0, terminals: dict | None = None, cap: float | None = None):
    """Como run_tree, pero con capping (OE4): si el CPU acumulado entre hojas llega a `cap`, se aborta el arbol
    (el limite de cada hoja se recorta al CPU restante). Devuelve (sol, costo, cpu, n_hojas, capped, cpu_acum_por_hoja,
    mejor_costo_tras_cada_hoja)."""
    dom = inst.domain
    terms = terminals or {n: make_terminal(dom, n) for n in terminal_names(dom)}
    state = {"sol": None, "cost": None, "cpu": 0.0, "n": 0, "cum": [], "costs": []}

    def exec_node(n: Node) -> bool:
        """Ejecuta y devuelve True si la solucion mejoro."""
        if n.op == "LEAF":
            lim = n.budget if cap is None else min(n.budget, max(cap - state["cpu"], 1e-4))
            r = terms[n.terminal].execute(inst, state["sol"], lim, seed + state["n"])
            state["n"] += 1
            state["cpu"] += r.cpu_time
            state["cum"].append(state["cpu"])
            prev = state["cost"]
            if prev is None or r.cost <= prev:
                state["sol"], state["cost"] = r.solution, r.cost
            state["costs"].append(state["cost"])
            if cap is not None and state["cpu"] >= cap:
                raise _Capped
            return prev is None or r.cost < prev
        if n.op == "SEQ":
            a = exec_node(n.children[0])
            b = exec_node(n.children[1])
            return a or b
        if n.op == "IF_IMPROVED":
            return exec_node(n.children[0]) or exec_node(n.children[1])
        any_imp = False
        for _ in range(n.reps):
            if not exec_node(n.children[0]):
                break
            any_imp = True
        return any_imp

    capped = False
    try:
        exec_node(tree)
    except _Capped:
        capped = True
    return state["sol"], state["cost"], state["cpu"], state["n"], capped, state["cum"], state["costs"]


# ----------------------------------------------------------------------------- generacion tipada
BUDGETS = (0.05, 0.1, 0.25, 0.5)


def _names(domain: str, role: str, kind: str | None = None) -> list[str]:
    return [n for n in terminal_names(domain)
            if meta(domain, n)[1] == role and (kind is None or meta(domain, n)[0] == kind)]


def gen_step(domain: str, rng: random.Random, depth: int) -> Node:
    if depth <= 1 or rng.random() < 0.4:
        return leaf(rng.choice(_names(domain, "improver")), rng.choice(BUDGETS))
    op = rng.choice(["SEQ", "IF_IMPROVED", "REPEAT_UNTIL"])
    if op == "REPEAT_UNTIL":
        return Node(op, [gen_step(domain, rng, depth - 1)], reps=rng.randint(1, 3))
    return Node(op, [gen_step(domain, rng, depth - 1), gen_step(domain, rng, depth - 1)])


def gen_tree(domain: str, rng: random.Random, max_depth: int = 4) -> Node:
    t = leaf(rng.choice(_names(domain, "builder")), 0.05)
    for _ in range(rng.randint(1, 3)):
        t = Node("SEQ", [t, gen_step(domain, rng, max_depth - 1)])
    return t


def _subtrees(tree: Node, path=()):
    yield path, tree
    for i, c in enumerate(tree.children):
        yield from _subtrees(c, path + (i,))


def _replace(tree: Node, path, new: Node) -> Node:
    if not path:
        return new
    t = tree.copy()
    cur = t
    for i in path[:-1]:
        cur = cur.children[i]
    cur.children[path[-1]] = new
    return t


def mutate(tree: Node, domain: str, rng: random.Random, max_depth: int = 3) -> Node:
    """Mutacion de subarbol que preserva el tipo (ALG por ALG, STEP por STEP)."""
    path, sub = rng.choice(list(_subtrees(tree)))
    typ = node_type(sub, domain)
    new = gen_tree(domain, rng, max_depth) if typ == "ALG" else gen_step(domain, rng, max_depth)
    return _replace(tree, path, new)


def crossover(a: Node, b: Node, domain: str, rng: random.Random) -> Node:
    """Cruce de subarboles de igual tipo."""
    pa, sa = rng.choice(list(_subtrees(a)))
    ta = node_type(sa, domain)
    cands = [s for _, s in _subtrees(b) if node_type(s, domain) == ta]
    return _replace(a, pa, rng.choice(cands).copy()) if cands else a.copy()
