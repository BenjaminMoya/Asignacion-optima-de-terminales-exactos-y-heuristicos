import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAIN_CLASS = {"bpp": "u120", "pfsp": "20x10"}   # clase de ENTRENAMIENTO de cada dominio (V8, sec. 5.3)


def train_options(dom: str):
    """Opciones del modelo de asignacion de un dominio, leidas de las tablas de perfilado (solo la clase de entrenamiento)."""
    import pandas as pd
    from src.allocation.cp_model import options
    cells = pd.read_csv(ROOT / f"data/profiling_tables/{dom}_profiles.csv")
    sg = pd.read_csv(ROOT / f"data/profiling_tables/{dom}_state_gap.csv")
    k = TRAIN_CLASS[dom]
    return options(cells[cells.klass == k], sg[sg.klass == k])      # options() exige particion 'train'
