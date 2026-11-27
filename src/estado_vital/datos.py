"""Lectura y escritura de datasets y tablas."""
import pandas as pd

from .paths import DATA_PROC, EXCEL_CRUDO, HOJA, OUT_TAB


def leer_datos_crudos() -> pd.DataFrame:
    """Registro original (opcional, no se distribuye: contiene datos personales)."""
    return pd.read_excel(EXCEL_CRUDO, sheet_name=HOJA)


def guardar_tabla(df: pd.DataFrame, nombre: str, indice: bool = False) -> None:
    df.to_csv(OUT_TAB / f"{nombre}.csv", index=indice, encoding="utf-8-sig")
    df.to_excel(OUT_TAB / f"{nombre}.xlsx", index=indice)
    print("tabla ->", f"outputs/tables/{nombre}.csv (+ .xlsx)")


def leer_procesado(nombre: str) -> pd.DataFrame:
    return pd.read_csv(DATA_PROC / f"{nombre}.csv", index_col=0)


def leer_tabla(nombre: str):
    """Lee una tabla de outputs/tables/ (None si no existe todavia)."""
    ruta = OUT_TAB / f"{nombre}.csv"
    return pd.read_csv(ruta) if ruta.exists() else None
