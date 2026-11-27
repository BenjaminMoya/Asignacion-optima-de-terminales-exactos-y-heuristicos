"""Datos oficiales y referencias (V9c 5.3 y Anexo A): conteos, particiones, matriz de control de Taillard, manifiesto,
tabla de cotas de Taillard, verificacion cruzada con el PDF y cota L2 de BPP."""
import pytest

from src.config import OFFICIAL, load
from src.core.bks import l2_bound, parse_taillard_bounds, pdf_improved_taillard, pfsp_bks_table
from src.core.instance import gen_taillard
from src.core.official import (PFSP_CLASSES, instances, load_bpp, load_pfsp, manifest, partition_of, partitions, sha256,
                                taillard_seeds)
from src.core.testgen import falkenauer_triplets, large_item_range, seed_for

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
    assert {(i.klass, i.n, i.m) for i in p} == {(k, *map(int, k.split("x"))) for k in PFSP_CLASSES}
    assert len(p) == 60
    assert all(i.known_opt == i.n // 3 == i.lower_bound for i in b if i.klass[0] == "t")


def test_partitions_stratified_disjoint_and_test_is_new(tmp_path, monkeypatch):
    import json
    from src.core import testgen
    cfg = load("full")["partition"]
    cands = testgen.pfsp_candidates()
    assert len(cands) == 6 * cfg["test_screen"]["factor"] * cfg["test_per_class"]["pfsp"]
    screen = {c.name: c.lower_bound * (100 + int(c.name[-2:])) // 100 + 1 for c in cands}   # ficticia: gap ~ k %
    sel = testgen.select_pfsp(screen)
    per, n_cand = cfg["test_per_class"]["pfsp"], cfg["test_screen"]["factor"] * cfg["test_per_class"]["pfsp"]
    assert len(sel) == 6 * per and all(int(x[-2:]) >= n_cand - per for x in sel)   # las `per` de mayor gap de cada clase
    monkeypatch.setattr(testgen, "SELECTION_FILE", tmp_path / "sel.json")
    (tmp_path / "sel.json").write_text(json.dumps(dict(selected=sel)))
    for dom in ("bpp", "pfsp"):
        sets = {k: instances(dom, k) for k in ("train", "val", "test")}
        names = {k: {i.name for i in v} for k, v in sets.items()}
        assert not (names["train"] & names["val"] or names["train"] & names["test"] or names["val"] & names["test"])
        classes = {k: sorted({i.klass for i in v}) for k, v in sets.items()}
        assert classes["train"] == classes["val"] == classes["test"]
        for k in ("train", "val"):
            assert all(sum(i.klass == c for i in sets[k]) == cfg["per_class"][dom][k] for c in classes[k])
            assert all(partition_of(i) == k for i in sets[k])
        assert all(i.name.startswith("new_") and partition_of(i) == "test" for i in sets["test"])
        assert all(sum(i.klass == c for i in sets["test"]) == cfg["test_per_class"][dom] for c in classes["test"])
        # ninguna instancia de prueba coincide con una oficial (mismo contenido)
        off = {i.sizes if dom == "bpp" else i.p for i in (load_bpp() if dom == "bpp" else load_pfsp())}
        assert not any((i.sizes if dom == "bpp" else i.p) in off for i in sets["test"])
    assert partitions() == partitions() and instances("bpp", "train")[0].klass != instances("bpp", "train")[1].klass   # ronda por clase


def test_test_seeds_follow_public_rule_and_differ_from_official():
    import hashlib
    rule = load("full")["partition"]["test_rule"]
    assert rule == "tesis-v9c-prueba-c3"                                   # D40: regla de la corrida 3
    h = hashlib.sha256(f"{rule}|pfsp|50x10|0".encode()).digest()
    assert seed_for("pfsp", "50x10", 0) == int.from_bytes(h[:4], "big") >> 1
    # la prueba de la corrida 3 es un conjunto NUEVO: ninguna semilla coincide con la regla descartada de la corrida 2
    old = {seed_for(d, k, j, "tesis-v9c-prueba") for d in ("bpp", "pfsp") for k in ("t60", "t120", "t249", "50x10", "100x20") for j in range(40)}
    new = {seed_for(d, k, j) for d in ("bpp", "pfsp") for k in ("t60", "t120", "t249", "50x10", "100x20") for j in range(40)}
    assert not old & new
    assert not {seed_for("pfsp", k, j) for k in PFSP_CLASSES for j in range(4)} & {s for _, _, s in taillard_seeds().values()}
    assert _cand_names() == _cand_names()   # determinista


def _cand_names():
    from src.core.testgen import pfsp_candidates
    pfsp_candidates.cache_clear()
    return [(c.name, c.p[0]) for c in pfsp_candidates()]


def test_falkenauer_triplets_known_optimum_and_range():
    lo, hi = large_item_range()
    assert (lo, hi) == (353, 499)                                    # extremos de los archivos oficiales (D35)
    i = falkenauer_triplets(249, 7, "x", "t249")
    assert i.n == 249 and i.capacity == 1000 and sum(i.sizes) == 1000 * 83 and i.known_opt == 83
    assert min(i.sizes) >= 250 and max(i.sizes) <= hi
    j = falkenauer_triplets(120, 7, "x", "t120", large=(380, 490))     # parametros del paper: el grande nunca supera 490
    assert max(j.sizes) <= 490 and sum(x >= 380 for x in j.sizes) == 40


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
    assert b["ta081"] == (6135, 6171)
    assert b["ta011"] == (1582, 1582) and b["ta051"] == (3771, 3846)


@pytest.mark.skipif(not PDF.exists(), reason="falta el PDF de verificacion")
def test_pdf_crosscheck_improvements_already_in_table():
    improved, _ = pdf_improved_taillard(PDF)
    assert improved["ta081"] == 6171 and improved["ta088"] == 6357
    t = pfsp_bks_table([i.name for i in load_pfsp()], OFFICIAL / "PFSP/best_lb_up.txt", PDF, load("full")["bks"]["pfsp_expected_open"])
    assert len(t) == 60 and int(t.proved.sum()) == 49 and t.pdf_check.iloc[0].startswith("mejoras del informe ya incorporadas")
    sub = pfsp_bks_table(["ta011", "ta041"], OFFICIAL / "PFSP/best_lb_up.txt", PDF, load("full")["bks"]["pfsp_expected_open"])
    assert sub.pdf_check.iloc[0].startswith("sin")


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
