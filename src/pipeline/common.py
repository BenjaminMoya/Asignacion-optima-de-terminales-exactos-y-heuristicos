"""Utilidades compartidas por las etapas: referencias del gap, grilla de presupuestos, terminales ajustados y pools."""
from __future__ import annotations

import json

import yaml

from src.analysis.benchmark import build_pool
from src.core.official import load_bks
from src.pipeline.core import Ctx
from src.terminals import configure

__all__ = ["refs", "theta", "setup_terminals", "pools_for", "cuts"]


def refs(ctx: Ctx) -> dict[str, float]:
    """Referencia oficial del gap por instancia (etapa bks de la corrida vigente)."""
    b = load_bks(ctx.cfg.out / "bks")
    return dict(zip(b.name, b.value.astype(float)))


def theta(ctx: Ctx) -> list[float]:
    return ctx.env()["theta"]


def cuts(ctx: Ctx) -> tuple[tuple[float, float], float]:
    s = ctx.cfg["states"]
    return tuple(s["cuts_pct"]), float(s["zero_tol"])


def setup_terminals(ctx: Ctx, params: dict | None = None) -> dict:
    """Fija los parametros de los exactos (los del piloto si existen) y la reserva de tiempo de los solvers."""
    c = ctx.cfg["censoring"]
    if params is None:
        p = ctx.cfg.out / "pilot" / "terminals_tuned.yaml"
        params = yaml.safe_load(p.read_text(encoding="utf8")) if p.exists() else {}
    configure(params, c["exact_reserve_frac"], c["exact_reserve_max"])
    return params


def pools_for(ctx: Ctx, insts: list, tag: str) -> dict:
    """Pools de soluciones entrantes por instancia (deterministas; se guardan para reanudar con las mismas soluciones)."""
    path = ctx.cfg.path(tag, "pools.json")
    pools = {k: {int(s): v for s, v in x.items()} for k, x in json.loads(path.read_text()).items()} if path.exists() else {}
    r, (cu, zt), p = refs(ctx), cuts(ctx), ctx.cfg["profiling"]
    targets = {int(k): float(v) for k, v in p["state_targets_gap_pct"].items()}
    for inst in insts:
        if inst.name not in pools:
            pools[inst.name] = build_pool(inst, r[inst.name], p["pool_iters"], targets, cu, zt)
    path.write_text(json.dumps(pools), encoding="utf8")
    return pools
