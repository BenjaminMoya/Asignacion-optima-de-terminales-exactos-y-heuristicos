"""Valida las instancias OFICIALES de official_instances/, registra sus SHA-256 y fija las particiones (V3, sec. 5.3).

Particiones disjuntas por clase: BPP  train=Falkenauer U120 (20), val=U250 (20), test=T120+T249 (40);
                                 PFSP train=ta011-020 (20x10), val=ta041-050 (50x10), test=ta051-060 (50x20).
Salidas: data/MANIFEST_SHA256.json, data/partitions/{bpp,pfsp}_splits.json
"""
import argparse
import json
import shutil

import _common
from src.core.official import PARTITION, load_official, manifest, write_bks_tables

ap = argparse.ArgumentParser()
ap.add_argument("--bks-pfsp", help="CSV 'nombre,upper[,lower]' con las cotas de Taillard (ta011...); se copia a "
                                   "official_instances/PFSP/bks_pfsp.csv y se registra en el manifiesto")
args = ap.parse_args()
if args.bks_pfsp:
    shutil.copy(args.bks_pfsp, _common.ROOT / "official_instances/PFSP/bks_pfsp.csv")
write_bks_tables()   # data/official_instances/bks_bpp.csv

ROOT = _common.ROOT
insts = load_official()
(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data/MANIFEST_SHA256.json").write_text(json.dumps(manifest(), indent=1))
(ROOT / "data/partitions").mkdir(parents=True, exist_ok=True)
for dom in ("bpp", "pfsp"):
    split = {"train": [], "val": [], "test": []}
    for i in insts:
        if i.domain == dom:
            split[PARTITION[dom][i.klass]].append(i.name)
    tr, va, te = map(set, split.values())
    assert not (tr & va or tr & te or va & te), "particiones no disjuntas"
    (ROOT / "data/partitions" / f"{dom}_splits.json").write_text(json.dumps(split, indent=1))
    print(dom, {k: len(v) for k, v in split.items()}, "clases:", PARTITION[dom])
print(len(manifest()), "archivos oficiales con SHA-256 ->", ROOT / "data/MANIFEST_SHA256.json")
