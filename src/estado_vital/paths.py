"""Rutas del proyecto, resueltas desde la raiz (carpeta con pyproject.toml)."""
from pathlib import Path


def _find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    return start


ROOT = _find_root(Path(__file__).resolve().parent)

DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TAB = ROOT / "outputs" / "tables"
OUT_EXP = ROOT / "outputs" / "experimentos"

for _d in (DATA_PROC, OUT_FIG, OUT_TAB, OUT_EXP):
    _d.mkdir(parents=True, exist_ok=True)

# Registro original (opcional): solo lo usan las tablas descriptivas del cuaderno 18.
EXCEL_CRUDO = DATA_RAW / "1_canc.xlsx"
HOJA = "hoja1"
