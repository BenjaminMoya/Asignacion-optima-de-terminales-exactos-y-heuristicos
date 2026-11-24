import random

import pytest

from fixtures import bpp_head, pfsp_head
from src.generator.tree import Node, crossover, gen_tree, is_valid, leaf, mutate, run_tree

N_SAMPLES = 1000


@pytest.mark.parametrize("dom", ["bpp", "pfsp"])
def test_1000_generated_trees_valid(dom):
    rng = random.Random(0)
    assert all(is_valid(gen_tree(dom, rng, rng.randint(2, 5)), dom) for _ in range(N_SAMPLES))


@pytest.mark.parametrize("dom", ["bpp", "pfsp"])
def test_1000_mutations_and_crossovers_valid(dom):
    rng = random.Random(1)
    pool = [gen_tree(dom, rng) for _ in range(20)]
    for _ in range(N_SAMPLES // 2):
        assert is_valid(mutate(rng.choice(pool), dom, rng), dom)
        assert is_valid(crossover(rng.choice(pool), rng.choice(pool), dom, rng), dom)


def test_validator_rejects_ill_typed():
    assert not is_valid(leaf("SwapLS"), "bpp")                                   # sin constructivo
    assert not is_valid(leaf("NEH"), "bpp")                                      # terminal de otro dominio
    assert not is_valid(Node("SEQ", [leaf("SwapLS"), leaf("FFD")]), "bpp")       # orden invertido
    assert not is_valid(Node("SEQ", [leaf("FFD"), leaf("BFD")]), "bpp")          # constructivo como paso
    assert not is_valid(Node("SEQ", [leaf("FFD"), leaf("NEH")]), "bpp")
    assert not is_valid(Node("SEQ", [leaf("FFD"), leaf("LNS", 0)]), "bpp")       # presupuesto invalido
    assert is_valid(Node("SEQ", [leaf("FFD"), Node("REPEAT_UNTIL", [leaf("LNS")], reps=2)]), "bpp")


@pytest.mark.parametrize("dom,inst", [("bpp", bpp_head("u120", 40)), ("pfsp", pfsp_head("20x10", 10, 5))])
def test_executed_trees_give_feasible_solutions(dom, inst):
    rng = random.Random(4)
    for _ in range(15):
        t = gen_tree(dom, rng, 3)
        sol, cost, cpu, nleaves = run_tree(t, inst, seed=1)
        assert inst.is_feasible(sol) and cost == inst.cost(sol) and nleaves >= 1
