import pandas as pd
import pytest

from src.allocation.cp_model import default_limits, solve_allocation
from src.allocation.enumerator import enumerate_allocation
from src.profiling.exporter import build_profile_tables


def _opt():
    rows = [("FFD", "builder", 0.0, 0.01, 7.0), ("NEHb", "builder", 0.0, 0.5, 4.0)]
    for t, base in (("LS", 3.0), ("LNS", 4.0), ("CP", 6.0)):
        for b, f in ((0.05, 1.0), (0.25, 0.7), (1.0, 0.4)):
            rows.append((t, "improver", b, b * (1 + base / 10) + base / 5, base * f))
    return pd.DataFrame(rows, columns=["terminal", "role", "budget", "c_bar", "g_bar"])


@pytest.mark.parametrize("L,slack,bpl", [(2, 1.5, 1.0), (3, 1.2, 0.5), (4, 1.5, 0.3), (4, 3.0, 2.0)])
def test_cpsat_matches_enumeration(L, slack, bpl):
    opt = _opt()
    B, eps = default_limits(opt, L, bpl, slack)
    r = solve_allocation(opt, L, B, eps, time_limit=60)
    obj, _ = enumerate_allocation(opt, L, B, eps)
    assert r["status"] == "OPTIMAL"
    assert obj is not None and r["objective"] == pytest.approx(obj, abs=2e-3)
    assert r["solution"][0][0] in ("FFD", "NEHb")                     # tipado: hoja 0 = constructivo
    assert sum(b for _, b in r["solution"]) <= B + 1e-6               # restriccion (2)
    assert r["trace"][-1][3] == "final" and r["bound"] <= r["objective"] + 1e-6


def test_infeasible_reported():
    opt = _opt()
    assert solve_allocation(opt, 3, B=0.01, eps=0.01)["status"] == "INFEASIBLE"


def test_profile_par10():
    df = pd.DataFrame(dict(domain="bpp", klass="u", terminal="LS", kind="H", role="improver", budget=0.5,
                           gap=[0.5, 2.0], cpu_time=[0.1, 0.5], censored=[False, True]))
    t = build_profile_tables(df, tau=1.0)
    assert t.c_bar.iloc[0] == pytest.approx((0.1 + 10 * 0.5) / 2)     # exito: CPU; fracaso: 10 x presupuesto
    assert t.g_bar.iloc[0] == pytest.approx(1.25) and t.success_rate.iloc[0] == 0.5
