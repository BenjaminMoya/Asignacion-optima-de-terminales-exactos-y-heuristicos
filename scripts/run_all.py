"""Pipeline OE1+OE2 (+ perfilado y modelo de asignacion): pruebas -> instancias -> perfilado -> arboles -> asignacion -> figuras.

    python scripts/run_all.py            # estandar (~2 min)
    python scripts/run_all.py --quick    # humo (~1 min)
    python scripts/run_all.py --full     # V2 completo: 21 inst./dominio, 30 semillas, grilla de 8 presupuestos y
                                         # CP-SAT sin limite hasta el optimo (~5-6 h estimadas; reanudable con Ctrl+C y volver a lanzar)
"""
import subprocess
import sys

import _common

mode = "full" if "--full" in sys.argv else "quick" if "--quick" in sys.argv else "std"
py, S = sys.executable, str(_common.ROOT / "scripts")
alloc = {"full": ["--time-limit", "0", "--leaves", "4", "16", "64", "256", "1024"],
         "std": ["--time-limit", "30", "--leaves", "4", "16", "64"],
         "quick": ["--time-limit", "10", "--leaves", "4", "16", "--seeds", "1"]}[mode]
steps = [[py, "-m", "pytest", "-q", "--cov=src.core", "--cov=src.terminals", "--cov=src.generator",
          "--cov=src.allocation", "--cov=src.profiling", "--cov-report=term-missing:skip-covered"],
         [py, f"{S}/01_prepare_benchmarks.py"],
         [py, f"{S}/02_run_terminal_benchmark.py", *([f"--{mode}"] if mode != "std" else [])],
         [py, f"{S}/03_run_tree_study.py"],
         [py, f"{S}/05_solve_allocation.py", *alloc],
         [py, f"{S}/04_generate_figures.py"]]
for s in steps:
    print(">>", " ".join(s[1:3]), flush=True)
    if subprocess.run(s, cwd=_common.ROOT).returncode:
        sys.exit("fallo en: " + " ".join(s))
