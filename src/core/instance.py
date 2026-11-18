"""Instancias de BPP (estilo Falkenauer) y PFSP (estilo Taillard): generadores, parsers y costos."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path


# ----------------------------------------------------------------------------- BPP
@dataclass(frozen=True)
class BPPInstance:
    name: str
    capacity: int
    sizes: tuple[int, ...]
    klass: str = ""
    known_opt: int | None = None  # óptimo conocido (clase triplets: n/3)

    domain = "bpp"

    @property
    def n(self) -> int:
        return len(self.sizes)

    @property
    def lower_bound(self) -> int:
        lb = math.ceil(sum(self.sizes) / self.capacity)
        return max(lb, self.known_opt or 0)

    def cost(self, solution: list[list[int]]) -> int:
        return len(solution)

    def is_feasible(self, solution: list[list[int]]) -> bool:
        seen = sorted(i for b in solution for i in b)
        if seen != list(range(self.n)):
            return False
        return all(sum(self.sizes[i] for i in b) <= self.capacity for b in solution)

    def trivial_solution(self) -> list[list[int]]:
        return [[i] for i in range(self.n)]


def gen_falkenauer_u(n: int, seed: int) -> BPPInstance:
    """Clase 'u' de Falkenauer: tamaños uniformes en [20, 100], capacidad 150."""
    rng = random.Random(seed)
    sizes = tuple(rng.randint(20, 100) for _ in range(n))
    return BPPInstance(f"u{n}_{seed:02d}", 150, sizes, klass=f"u{n}")


def gen_falkenauer_t(n: int, seed: int) -> BPPInstance:
    """Clase 'triplets' de Falkenauer: n/3 contenedores llenos exactos (capacidad 1000, tamaños 250-500)."""
    assert n % 3 == 0
    rng = random.Random(seed)
    cap, sizes = 1000, []
    for _ in range(n // 3):
        a = rng.randint(380, 490)
        b = rng.randint(250, 500 - 1)
        c = cap - a - b
        while not (250 <= c <= 500) or c < 1:
            a = rng.randint(380, 490)
            b = rng.randint(250, 499)
            c = cap - a - b
        sizes += [a, b, c]
    rng.shuffle(sizes)
    return BPPInstance(f"t{n}_{seed:02d}", cap, tuple(sizes), klass=f"t{n}", known_opt=n // 3)


def parse_bpp(path: str | Path) -> BPPInstance:
    """Formato BPPLIB/Falkenauer: n, capacidad, y luego n tamaños (uno por línea)."""
    tok = Path(path).read_text().split()
    n, cap = int(tok[0]), int(tok[1])
    return BPPInstance(Path(path).stem, cap, tuple(int(x) for x in tok[2:2 + n]))


# ----------------------------------------------------------------------------- PFSP
@dataclass(frozen=True)
class PFSPInstance:
    name: str
    p: tuple[tuple[int, ...], ...]  # p[job][machine]
    klass: str = ""

    domain = "pfsp"

    @property
    def n(self) -> int:
        return len(self.p)

    @property
    def m(self) -> int:
        return len(self.p[0])

    @property
    def lower_bound(self) -> int:
        """Cota inferior clásica por máquina: cabeza mínima + carga + cola mínima."""
        n, m, p = self.n, self.m, self.p
        best = 0
        for k in range(m):
            head = min(sum(p[j][:k]) for j in range(n))
            tail = min(sum(p[j][k + 1:]) for j in range(n))
            best = max(best, head + sum(p[j][k] for j in range(n)) + tail)
        return best

    def makespan(self, perm: list[int]) -> int:
        c = [0] * self.m
        p = self.p
        for j in perm:
            pj = p[j]
            c[0] += pj[0]
            for k in range(1, self.m):
                c[k] = (c[k] if c[k] > c[k - 1] else c[k - 1]) + pj[k]
        return c[-1]

    def cost(self, solution: list[int]) -> int:
        return self.makespan(solution)

    def is_feasible(self, solution: list[int]) -> bool:
        return sorted(solution) == list(range(self.n))

    def trivial_solution(self) -> list[int]:
        return list(range(self.n))


def _taillard_unif(seed: int, low: int, high: int) -> tuple[int, int]:
    a, b, c, m = 16807, 127773, 2836, 2**31 - 1
    k = seed // b
    seed = a * (seed % b) - k * c
    if seed < 0:
        seed += m
    return seed, low + int(seed / m * (high - low + 1))


def gen_taillard(n: int, m: int, seed: int) -> PFSPInstance:
    """Generador congruencial de Taillard (1993): tiempos U[1,99], generados máquina a máquina.

    Las semillas oficiales de Taillard no están embebidas; se usa el mismo generador con semillas propias,
    por lo que son instancias 'estilo Taillard' (mismo tamaño y distribución), no las instancias oficiales.
    """
    s, p = seed, [[0] * m for _ in range(n)]
    for k in range(m):
        for j in range(n):
            s, p[j][k] = _taillard_unif(s, 1, 99)
    return PFSPInstance(f"ta{n}x{m}_{seed}", tuple(tuple(r) for r in p), klass=f"{n}x{m}")


def parse_pfsp(path: str | Path) -> PFSPInstance:
    """Formato Taillard (OR-Library): línea 'n m', luego m filas (máquinas) de n tiempos."""
    tok = [int(x) for x in Path(path).read_text().split()]
    n, m = tok[0], tok[1]
    vals = tok[2:2 + n * m]
    p = [[vals[k * n + j] for k in range(m)] for j in range(n)]
    return PFSPInstance(Path(path).stem, tuple(tuple(r) for r in p), klass=f"{n}x{m}")
