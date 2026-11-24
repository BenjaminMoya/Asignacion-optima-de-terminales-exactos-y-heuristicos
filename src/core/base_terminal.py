"""Interfaz unificada de terminales (heurísticos H y exactos E)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.core.timing import clock


@dataclass
class TerminalResult:
    solution: Any
    cost: float
    cpu_time: float          # tiempo del terminal medido con timing.clock() (reloj fino calibrado, V9c 5.1)
    is_censored: bool        # True si el limite de tiempo corto la ejecucion antes de converger/certificar (timeout)
    lower_bound: float | None = None


class BaseTerminal(ABC):
    """Contrato: execute(instance, current_solution, time_limit_sec, seed) -> TerminalResult.

    role='builder'  : ignora current_solution y construye desde cero.
    role='improver' : recibe una solución (si es None, construye una trivial/semilla) y la mejora (warm start).
    kind: 'H' heurístico, 'E' exacto.  max_iters permite ejecuciones deterministas independientes del reloj.
    """

    name: str = ""
    domain: str = ""
    kind: str = "H"
    role: str = "improver"

    def __init__(self, max_iters: int | None = None):
        self.max_iters = max_iters

    def execute(self, instance, current_solution=None, time_limit_sec: float = 1.0, seed: int = 0) -> TerminalResult:
        t0 = clock()
        sol, censored, lb = self._run(instance, current_solution, time_limit_sec, seed, t0)
        cpu = clock() - t0
        return TerminalResult(sol, instance.cost(sol), cpu, censored, lb)

    @abstractmethod
    def _run(self, instance, current_solution, time_limit_sec, seed, t0) -> tuple[Any, bool, float | None]:
        """Devuelve (solución, censurado, cota_inferior|None)."""

    @staticmethod
    def expired(t0: float, limit: float) -> bool:
        return clock() - t0 >= limit

    @staticmethod
    def solver_time(t0: float, limit: float) -> float:
        """Tiempo que se entrega a un solver interno: lo que queda del limite menos una reserva para construir el
        modelo y leer la solucion. La reserva es proporcional al limite (`reserve_frac`, con tope `reserve_max`), de modo
        que los presupuestos pequenos no se agotan en un margen fijo (en V8 el margen fijo de 0,05 s dejaba a los exactos
        con 0,01 s en todos los presupuestos menores que 0,06 s)."""
        from src.terminals import reserve
        frac, cap = reserve()
        return max(0.002, limit - (clock() - t0) - min(cap, frac * limit))

    def __repr__(self) -> str:
        return f"{self.name}[{self.kind}/{self.role}]"
