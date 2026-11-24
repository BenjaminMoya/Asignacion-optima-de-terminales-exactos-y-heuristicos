"""Datos oficiales (V3, sec. 5.3): conteos, particiones disjuntas, matriz de control de Taillard y hashes SHA-256."""
import json

from src.core.instance import gen_taillard
from src.core.official import OFFICIAL, load_bpp, load_pfsp, manifest, partition_of, sha256, taillard_seeds


def test_taillard_first_instance_matches_official_control_matrix():
    # matriz de control publicada en official_instances/PFSP/flowshop2.txt (time_seed = 873654221, 20 x 5)
    i = gen_taillard(20, 5, 873654221)
    assert [i.p[j][0] for j in range(20)] == [54, 83, 15, 71, 77, 36, 53, 38, 27, 87, 76, 91, 14, 29, 12, 77, 32, 87, 68, 94]
    assert [i.p[j][1] for j in range(20)] == [79, 3, 11, 99, 56, 70, 99, 60, 5, 56, 3, 61, 73, 75, 47, 14, 21, 86, 5, 77]
    assert taillard_seeds()["ta001"] == (20, 5, 873654221)


def test_instance_counts_and_sizes():
    b, p = load_bpp(), load_pfsp()
    cnt = {k: sum(i.klass == k for i in b) for k in ("u120", "u250", "t120", "t249")}
    assert cnt == {"u120": 20, "u250": 20, "t120": 20, "t249": 20}
    assert {(i.n, i.capacity) for i in b if i.klass == "u120"} == {(120, 150)}
    assert {(i.n, i.capacity) for i in b if i.klass == "t249"} == {(249, 1000)}
    assert {(i.klass, i.n, i.m) for i in p} == {("20x10", 20, 10), ("50x10", 50, 10), ("20x20", 20, 20), ("50x20", 50, 20)}
    assert {k: sum(i.klass == k for i in p) for k in ("20x10", "50x10", "20x20", "50x20")} == dict.fromkeys(("20x10", "50x10", "20x20", "50x20"), 10)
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


def test_manifest_hashes_match_files_and_saved_manifest():
    m = manifest()
    assert len(m) >= 81   # 80 archivos de BPP (uno por instancia) + flowshop2.txt (generador de Taillard) and all(len(h) == 64 for h in m.values())
    for rel, h in list(m.items())[:5]:
        assert sha256(OFFICIAL / rel) == h
    saved = json.loads((OFFICIAL.parent / "data/MANIFEST_SHA256.json").read_text())
    assert saved == m, "los archivos oficiales cambiaron: vuelva a correr scripts/01_prepare_benchmarks.py"
