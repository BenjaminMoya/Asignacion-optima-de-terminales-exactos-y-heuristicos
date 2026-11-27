"""Medicion del tiempo de los terminales (Propuesta V9c, sec. 5.1 y Anexo A.3).

En Windows, `time.process_time` avanza en saltos de 15,625 ms: es demasiado grueso para presupuestos de 0,01 s y produce
curvas en escalones. Por eso el costo se mide con `time.perf_counter` (resolucion de microsegundos) en procesos de un hilo
fijados a un nucleo fisico propio y con prioridad alta, donde el tiempo de pared coincide con el CPU del proceso. La
equivalencia no se supone: se calibra contra `process_time` (`calibrate`) y se vigila en cada bloque de corridas con una
prueba de trabajo fijo (`canary`). Si la calibracion falla, el modo `coarse` vuelve a `process_time` y sube `b_min`.
El canario mide siempre con `perf_counter` (D38), tambien en modo `coarse`.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time

__all__ = ["set_mode", "mode", "clock", "measure_resolution", "physical_cores", "pin_to_core", "work", "calibrate",
           "canary", "b_min_for"]

_MODE = os.environ.get("TESIS_CLOCK", "fine")


def set_mode(m: str) -> None:
    """'fine' (perf_counter, requiere proceso fijado) o 'coarse' (process_time)."""
    global _MODE
    if m not in ("fine", "coarse"):
        raise ValueError(m)
    _MODE = m
    os.environ["TESIS_CLOCK"] = m       # lo heredan los procesos hijos


def mode() -> str:
    return _MODE


def clock() -> float:
    """Segundos de un reloj monotono: perf_counter en modo fino, process_time en modo grueso."""
    return time.perf_counter() if _MODE == "fine" else time.process_time()


def measure_resolution(fn=time.process_time, samples: int = 200_000) -> float:
    """Salto minimo positivo observado entre lecturas consecutivas de `fn` (s)."""
    best, prev = float("inf"), fn()
    for _ in range(samples):
        cur = fn()
        if cur != prev:
            best = min(best, cur - prev)
            prev = cur
    return best


def b_min_for(resolution: float, floor: float = 0.01, factor: int = 10) -> float:
    """Presupuesto minimo admisible: el mayor entre `floor` y `factor` veces la resolucion del reloj (V9c, 5.1)."""
    return max(floor, factor * resolution)


# --- Topologia y afinidad ------------------------------------------------------------
class _SLPI(ctypes.Structure):
    """SYSTEM_LOGICAL_PROCESSOR_INFORMATION (la union final se modela con 2 ULONGLONG para respetar la alineacion)."""
    _fields_ = [("ProcessorMask", ctypes.c_size_t), ("Relationship", ctypes.c_int), ("_u", ctypes.c_ulonglong * 2)]


def physical_cores() -> list[list[int]]:
    """Procesadores logicos agrupados por nucleo fisico, leidos del sistema operativo.

    En Windows usa GetLogicalProcessorInformation (relacion RelationProcessorCore = 0). En otros sistemas, o si la
    llamada falla, supone hilos hermanos contiguos (enumeracion habitual con SMT) y lo indica con psutil.
    """
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            n = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformation(None, ctypes.byref(n))
            buf = (_SLPI * (n.value // ctypes.sizeof(_SLPI)))()
            if k32.GetLogicalProcessorInformation(buf, ctypes.byref(n)):
                cores = []
                for e in buf:
                    if e.Relationship == 0:
                        cores.append([b for b in range(64) if e.ProcessorMask >> b & 1])
                if cores:
                    return sorted(cores)
        except (OSError, AttributeError):
            pass
    import psutil
    logical, phys = psutil.cpu_count(True), psutil.cpu_count(False) or 1
    per = max(1, logical // phys)
    return [list(range(i * per, (i + 1) * per)) for i in range(phys)]


def pin_to_core(core_index: int) -> int:
    """Fija el proceso actual al primer procesador logico del nucleo fisico `core_index` y sube su prioridad.

    Returns: el procesador logico usado.
    """
    import psutil
    cpu = physical_cores()[core_index][0]
    p = psutil.Process()
    p.cpu_affinity([cpu])
    try:
        p.nice(psutil.HIGH_PRIORITY_CLASS if sys.platform == "win32" else -5)
    except (psutil.AccessDenied, AttributeError, PermissionError):
        pass
    return cpu


# --- Calibracion y vigilancia --------------------------------------------------------
def work(n: int) -> int:
    """Trabajo fijo de CPU (aritmetica entera pura de Python, sin memoria ni E/S)."""
    acc = 0
    for i in range(n):
        acc = (acc * 1103515245 + i) & 0x7FFFFFFF
    return acc


def calibrate(seconds: float = 2.0, reps: int = 5) -> dict:
    """Razon r = delta(perf_counter) / delta(process_time) en `reps` bloques de trabajo de ~`seconds` s.

    Con el proceso fijado a un nucleo y sin competencia, r ~ 1; la cuantizacion de process_time aporta a lo sumo
    15,6 ms / `seconds` de error. Devuelve las razones, su mediana y el numero de iteraciones por segundo (para el canario).
    """
    n = 200_000
    while True:                                   # ajusta n para que un bloque dure ~ seconds
        t = time.perf_counter()
        work(n)
        if time.perf_counter() - t > 0.2:
            break
        n *= 2
    n = int(n * seconds / max(time.perf_counter() - t, 1e-6))
    ratios, rates = [], []
    for _ in range(reps):
        c0, w0 = time.process_time(), time.perf_counter()
        work(n)
        c1, w1 = time.process_time(), time.perf_counter()
        ratios.append((w1 - w0) / max(c1 - c0, 1e-9))
        rates.append(n / (w1 - w0))
    ratios.sort()
    rates.sort()
    return dict(ratios=ratios, ratio_median=ratios[len(ratios) // 2], iters_per_s=rates[len(rates) // 2], n=n)


def canary(iters: int, reps: int = 3) -> float:
    """Duracion mediana (s, de PARED) de `reps` trabajos fijos de `iters` iteraciones.

    La mediana de varias ejecuciones cortas descarta los picos aislados de interrupciones del sistema (medidos en
    1 de cada ~30 ejecuciones, de hasta +6 %), que no indican un cambio de regimen de la maquina.

    D38: el canario se mide SIEMPRE con `perf_counter`, tambien en modo `coarse`. Con `process_time` (tick de 15,625 ms) un
    canario de 0,07 s dura 3 o 4 ticks, de modo que su desvio relativo salta entre valores discretos (+-25 %, +-33 %) que
    reflejan la cuantizacion del reloj y no el regimen de la maquina (corrida 2: 2 a 6 valores distintos en todas las
    etapas). Un reloj de pared en un proceso fijado a un nucleo si detecta la preempcion, que es lo que el canario vigila.
    """
    ds = []
    for _ in range(reps):
        t = time.perf_counter()
        work(iters)
        ds.append(time.perf_counter() - t)
    return sorted(ds)[len(ds) // 2]
