"""Interfaz unificada de terminales (heurísticos H y exactos E)."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class TerminalResult:
    solution: Any
    cost: float
    cpu_time: float          # tiempo de CPU del proceso (time.process_time)
    is_censored: bool        # True si el límite de tiempo cortó la ejecución antes de converger/certificar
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
        t0 = time.process_time()
        sol, censored, lb = self._run(instance, current_solution, time_limit_sec, seed, t0)
        cpu = time.process_time() - t0
        return TerminalResult(sol, instance.cost(sol), cpu, censored, lb)

    @abstractmethod
    def _run(self, instance, current_solution, time_limit_sec, seed, t0) -> tuple[Any, bool, float | None]:
        """Devuelve (solución, censurado, cota_inferior|None)."""

    @staticmethod
    def expired(t0: float, limit: float) -> bool:
        return time.process_time() - t0 >= limit

    def __repr__(self) -> str:
        return f"{self.name}[{self.kind}/{self.role}]"
