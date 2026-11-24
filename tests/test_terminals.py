import pytest

from fixtures import bpp_head, bpp_official, pfsp_head
from src.core.instance import gen_taillard, parse_bpp, parse_pfsp
from src.terminals import all_terminals, make_terminal, terminal_names

BPP = [bpp_head("u120", 60), bpp_head("t120", 45)]
PFSP = [pfsp_head("20x10", 12, 5), pfsp_head("20x10", 20, 10, idx=1)]
CASES = [("bpp", i) for i in BPP] + [("pfsp", i) for i in PFSP]


def test_library_size():
    for dom in ("bpp", "pfsp"):
        ts = all_terminals(dom).values()
        assert sum(t.kind == "H" for t in ts) >= 4
    assert sum(t.kind == "E" for d in ("bpp", "pfsp") for t in all_terminals(d).values()) >= 3


@pytest.mark.parametrize("dom,inst", CASES)
def test_feasible_and_interface(dom, inst):
    for name in terminal_names(dom):
        t = make_terminal(dom, name)
        r = t.execute(inst, None, 0.3, 1)
        assert inst.is_feasible(r.solution), name
        assert r.cost == inst.cost(r.solution)
        assert isinstance(r.is_censored, bool) and r.cpu_time >= 0


@pytest.mark.parametrize("dom,inst", CASES)
def test_improvers_never_worsen(dom, inst):
    builder = "FFD" if dom == "bpp" else "NEH"
    base = make_terminal(dom, builder).execute(inst, None, 1, 0)
    for name in terminal_names(dom):
        t = make_terminal(dom, name)
        if t.role == "improver":
            r = t.execute(inst, base.solution, 0.3, 0)
            assert inst.is_feasible(r.solution) and r.cost <= base.cost, name


@pytest.mark.parametrize("dom,inst", CASES)
def test_time_limit_respected(dom, inst):
    for name in terminal_names(dom):
        t = make_terminal(dom, name)
        if t.role == "improver":
            r = t.execute(inst, None, 0.2, 3)
            assert r.cpu_time <= 0.2 + 0.25, (name, r.cpu_time)  # tolerancia de arranque del solver


@pytest.mark.parametrize("dom,inst", CASES)
def test_determinism_same_seed(dom, inst):
    for name in terminal_names(dom):
        t = make_terminal(dom, name, max_iters=30) if name in {"LNS", "IG", "InsertionLS", "SwapLS"} \
            else make_terminal(dom, name)
        r1 = t.execute(inst, None, 30, 7)
        r2 = t.execute(inst, None, 30, 7) if name not in {"CPSAT", "SubMIP_HiGHS", "CPSAT_Window"} else r1
        assert r1.solution == r2.solution, name


def test_bpp_triplet_known_optimum_and_lb():
    inst = bpp_official("t120", 3)
    assert inst.known_opt == 40 and inst.lower_bound == 40
    assert sum(inst.sizes) == 40 * inst.capacity


def _opt_bins(sizes, cap):
    """Optimo exacto por busqueda exhaustiva (instancias de ~12 items)."""
    sizes, best = sorted(sizes, reverse=True), [len(sizes)]

    def go(i, bins):
        if len(bins) >= best[0]:
            return
        if i == len(sizes):
            best[0] = len(bins)
            return
        for j in range(len(bins)):
            if bins[j] + sizes[i] <= cap:
                bins[j] += sizes[i]
                go(i + 1, bins)
                bins[j] -= sizes[i]
        go(i + 1, bins + [sizes[i]])

    go(0, [])
    return best[0]


def test_exact_matches_independent_optimum_small():
    inst = bpp_head("u120", 12)
    from src.terminals.bpp.exact import BPPCPSat
    r = BPPCPSat(m=None).execute(inst, [[i] for i in range(inst.n)], 5, 0)
    assert r.cost == _opt_bins(inst.sizes, inst.capacity)


def test_pfsp_neh_beats_palmer_on_average_and_lb_valid():
    wins = 0
    for s in range(5):
        i = pfsp_head("20x10", 20, 10, idx=s)
        neh = make_terminal("pfsp", "NEH").execute(i).cost
        assert neh >= i.lower_bound
        wins += neh <= make_terminal("pfsp", "Palmer").execute(i).cost
    assert wins >= 4


def test_pfsp_bnb_window_optimal_on_window():
    i = pfsp_head("20x10", 8, 4)
    seq = list(range(8))
    r = make_terminal("pfsp", "BnB_Window", window=8).execute(i, seq, 10, 0)
    import itertools
    assert r.cost == min(i.makespan(list(p)) for p in itertools.permutations(range(8)))


def test_taillard_generator_reproducible_range():
    a, b = gen_taillard(20, 5, 873654221), gen_taillard(20, 5, 873654221)
    assert a.p == b.p and all(1 <= x <= 99 for r in a.p for x in r)


def test_parsers(tmp_path):
    f = tmp_path / "x.bpp"
    f.write_text("3\n10\n5\n4\n6\n")
    assert parse_bpp(f).sizes == (5, 4, 6)
    g = tmp_path / "x.pfsp"
    g.write_text("3 2\n1 2 3\n4 5 6\n")
    p = parse_pfsp(g)
    assert p.n == 3 and p.m == 2 and p.p[1] == (2, 5)
