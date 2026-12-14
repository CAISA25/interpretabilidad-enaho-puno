# %% 00 - Perfil de los módulos ENAHO 2024
"""Perfil rápido de los cuatro módulos de ENAHO 2024 usados en el proyecto.

Para cada archivo reporta filas, columnas, tipos de dato y porcentaje de
perdidos, y cuántos hogares/personas son de Puno (ubigeo que empieza en 21).
Salida: resultados/perfil_modulos.csv
"""
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
RES = RAIZ / "resultados"
RES.mkdir(exist_ok=True)

MODULOS = {
    "34 Sumaria": "Sumaria-2024.csv",
    "01 Vivienda y hogar": "Enaho01-2024-100.csv",
    "02 Miembros del hogar": "Enaho01-2024-200.csv",
    "03 Educación": "Enaho01A-2024-300.csv",
}

filas = []
for modulo, archivo in MODULOS.items():
    ruta = RAW / archivo
    if not ruta.exists():
        print(f"FALTA {ruta.name}: descárgalo del INEI (ver README)")
        continue
    df = pd.read_csv(ruta, encoding="latin1", low_memory=False)
    df.columns = df.columns.str.lower()
    tipos = df.dtypes.astype(str).value_counts().to_dict()
    puno = df["ubigeo"].astype(str).str.zfill(6).str[:2].eq("21").sum()
    filas.append({
        "modulo": modulo,
        "archivo": archivo,
        "filas": len(df),
        "columnas": df.shape[1],
        "filas_puno": int(puno),
        "col_texto": tipos.get("object", 0) + tipos.get("str", 0),
        "col_enteras": tipos.get("int64", 0),
        "col_decimales": tipos.get("float64", 0),
        "pct_celdas_perdidas": round(100 * df.isna().mean().mean(), 1),
        "mb": round(ruta.stat().st_size / 1e6, 1),
    })
    print(f"{modulo:24s} {len(df):>8,} filas  {df.shape[1]:>5} columnas  Puno: {puno:,}")

perfil = pd.DataFrame(filas)
perfil.to_csv(RES / "perfil_modulos.csv", index=False)
print()
print(perfil.to_string(index=False))
