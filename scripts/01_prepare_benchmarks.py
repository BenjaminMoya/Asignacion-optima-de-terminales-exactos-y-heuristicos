"""Genera (offline) y serializa las instancias BPP (estilo Falkenauer) y PFSP (estilo Taillard) + particiones 40/30/30."""
import json
import random

import _common
from src.analysis.benchmark import build_instances

ROOT = _common.ROOT
insts = build_instances(per_class=3)
for dom, sub in (("bpp", "bpp"), ("pfsp", "pfsp")):
    sel = [i for i in insts if i.domain == dom]
    for i in sel:
        f = ROOT / "data/raw" / sub / f"{i.name}.json"
        f.write_text(json.dumps({"name": i.name, "class": i.klass,
                                 **({"capacity": i.capacity, "sizes": i.sizes} if dom == "bpp" else {"p": i.p})}))
    # particion estratificada por clase: 40% perfilado, 30% validacion, 30% prueba (n=3 por clase -> 1/1/1)
    rng, split = random.Random(0), {"train": [], "val": [], "test": []}
    for k in sorted({i.klass for i in sel}):
        names = [i.name for i in sel if i.klass == k]
        rng.shuffle(names)
        a, b = max(1, round(.4 * len(names))), max(1, round(.3 * len(names)))
        split["train"] += names[:a]; split["val"] += names[a:a + b]; split["test"] += names[a + b:]
    (ROOT / "data/partitions" / f"{dom}_splits.json").write_text(json.dumps(split, indent=1))
    print(dom, {k: len(v) for k, v in split.items()}, "clases:", sorted({i.klass for i in sel}))
