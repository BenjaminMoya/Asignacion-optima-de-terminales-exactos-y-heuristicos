"""Datos oficiales y referencias (V9c 5.3 y Anexo A): conteos, particiones, matriz de control de Taillard, manifiesto,
tabla de cotas de Taillard, verificacion cruzada con el PDF y cota L2 de BPP."""
import pytest

from src.config import OFFICIAL, load
from src.core.bks import l2_bound, parse_taillard_bounds, pdf_improved_taillard, pfsp_bks_table
from src.core.instance import gen_taillard
from src.core.official import load_bpp, load_pfsp, manifest, partition_of, sha256, taillard_seeds

PDF = OFFICIAL / "PFSP/20261004 Better solutions PFSP v12.pdf"


def test_taillard_first_instance_matches_official_control_matrix():
    # matriz de control publicada en official_instances/PFSP/flowshop2.txt (time_seed = 873654221, 20 x 5)
    i = gen_taillard(20, 5, 873654221)
    assert [i.p[j][0] for j in range(20)] == [54, 83, 15, 71, 77, 36, 53, 38, 27, 87, 76, 91, 14, 29, 12, 77, 32, 87, 68, 94]
    assert [i.p[j][1] for j in range(20)] == [79, 3, 11, 99, 56, 70, 99, 60, 5, 56, 3, 61, 73, 75, 47, 14, 21, 86, 5, 77]
    assert taillard_seeds()["ta001"] == (20, 5, 873654221)


def test_instance_counts_and_sizes():
    b, p = load_bpp(), load_pfsp()
    cnt = {k: sum(i.klass == k for i in b) for k in ("t120", "t60", "t249")}
    assert cnt == {"t120": 20, "t60": 20, "t249": 20}
    assert {(i.n, i.capacity) for i in b if i.klass == "t120"} == {(120, 1000)}
    assert {(i.klass, i.n, i.m) for i in p} == {("50x10", 50, 10), ("20x20", 20, 20), ("50x20", 50, 20), ("100x10", 100, 10)}
    assert all(i.known_opt == i.n // 3 == i.lower_bound for i in b if i.klass[0] == "t")


def test_partitions_disjoint_and_nonempty():
    insts = load_bpp() + load_pfsp()
    for dom in ("bpp", "pfsp"):
        parts = {"train": set(), "val": set(), "test": set()}
        for i in insts:
            if i.domain == dom:
                parts[partition_of(i)].add(i.name)
        assert all(parts.values())
        assert not (parts["train"] & parts["val"] or parts["train"] & parts["test"] or parts["val"] & parts["test"])


def test_manifest_covers_instances_and_pfsp_sources():
    m = manifest()
    assert len([k for k in m if k.startswith("BPPLIB")]) == 60 and "PFSP/flowshop2.txt" in m
    assert "PFSP/best_lb_up.txt" in m
    for rel, h in list(m.items())[:5]:
        assert sha256(OFFICIAL / rel) == h and len(h) == 64


def test_taillard_bounds_table_has_project_instances_and_expected_open_ones():
    b = parse_taillard_bounds(OFFICIAL / "PFSP/best_lb_up.txt")
    names = [i.name for i in load_pfsp()]
    assert all(n in b and b[n][0] <= b[n][1] for n in names)
    assert sorted(n for n in names if b[n][0] < b[n][1]) == sorted(load("full")["bks"]["pfsp_expected_open"])
    assert b["ta011"] == (1582, 1582) and b["ta051"] == (3771, 3846)


@pytest.mark.skipif(not PDF.exists(), reason="falta el PDF de verificacion")
def test_pdf_crosscheck_reports_no_improvement_for_project_instances():
    improved, _ = pdf_improved_taillard(PDF)
    assert improved and not improved & {i.name for i in load_pfsp()}
    t = pfsp_bks_table([i.name for i in load_pfsp()], OFFICIAL / "PFSP/best_lb_up.txt", PDF, load("full")["bks"]["pfsp_expected_open"])
    assert len(t) == 40 and int(t.proved.sum()) == 35 and t.pdf_check.iloc[0].startswith("sin")


def test_pfsp_table_fails_if_open_set_differs():
    with pytest.raises(ValueError):
        pfsp_bks_table([i.name for i in load_pfsp()], OFFICIAL / "PFSP/best_lb_up.txt", PDF, ["ta051"])


def test_l2_bound_is_valid_and_at_least_l1():
    from src.core.instance import parse_bpp
    from src.config import OFFICIAL as O
    for f in sorted((O / "BPPLIB/1_Falkenauer/Falkenauer/Falkenauer U").glob("*u120*"))[:10]:
        i = parse_bpp(f)
        l1 = -(-sum(i.sizes) // i.capacity)
        assert l1 <= l2_bound(i.sizes, i.capacity) <= i.n
    assert l2_bound([60, 60, 60], 100) == 3          # tres items mayores que C/2: tres contenedores
