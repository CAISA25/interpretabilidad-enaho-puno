# %% 01 - Construcción de la base de hogares de Puno
"""Une los módulos 34, 01, 02 y 03 de ENAHO 2024 a nivel de hogar (Puno).

Unidad de análisis: hogar.  Claves de unión: conglome, vivienda, hogar
(+ codperso para pasar del jefe de hogar a su fila en los módulos 02 y 03).

Respuesta: log_gasto_pc = log(gashog2d / (mieperho * 12)), gasto mensual per cápita.
NO se usan como predictores el gasto, el ingreso ni la pobreza (fuga de
información: la pobreza se define con el gasto y el ingreso lo determina).

Salida: data/procesados/hogares_puno.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
OUT = RAIZ / "data" / "procesados"
OUT.mkdir(parents=True, exist_ok=True)

CLAVES = ["conglome", "vivienda", "hogar"]


def leer(archivo, columnas):
    """Lee solo las columnas necesarias, en minúsculas y con claves enteras."""
    cols = set(columnas) | set(CLAVES) | {"ubigeo"}
    df = pd.read_csv(RAW / archivo, encoding="latin1", low_memory=False,
                     usecols=lambda c: c.lower() in cols)
    df.columns = df.columns.str.lower()
    for c in CLAVES + (["codperso"] if "codperso" in df else []):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["ubigeo"] = df["ubigeo"].astype(str).str.zfill(6)
    return df[df["ubigeo"].str[:2] == "21"].copy()  # 21 = Puno


def num(s):
    """Convierte a número; los textos vacíos (' ') pasan a NaN."""
    return pd.to_numeric(s, errors="coerce")


# %% Sección 1: Sumaria (módulo 34) - respuesta y tamaño del hogar
sum_ = leer("Sumaria-2024.csv", ["estrato", "mieperho", "percepho", "gashog2d"])
base = sum_[CLAVES + ["ubigeo"]].copy()
base["gasto_pc_mes"] = sum_["gashog2d"] / (sum_["mieperho"] * 12)
base["log_gasto_pc"] = np.log(base["gasto_pc_mes"])
base["tam_hogar"] = sum_["mieperho"].astype(float)
base["perceptores"] = sum_["percepho"].astype(float)
base["prop_perceptores"] = sum_["percepho"] / sum_["mieperho"]
base["rural"] = (sum_["estrato"] > 5).astype(float)  # estratos 6-8 = área rural
print("Hogares de Puno en Sumaria:", len(base))

# %% Sección 2: jefe de hogar (módulo 02)
m200 = leer("Enaho01-2024-200.csv", ["codperso", "p203", "p207", "p208a"])
jefe = m200[num(m200["p203"]) == 1].copy()
jefe["sexo_jefe"] = (num(jefe["p207"]) == 2).astype(float)  # 1 = mujer
jefe["edad_jefe"] = num(jefe["p208a"])
jefe = jefe[CLAVES + ["codperso", "sexo_jefe", "edad_jefe"]]
base = base.merge(jefe, on=CLAVES, how="left", validate="1:1")

# %% Sección 3: educación y lengua del jefe (módulo 03)
m300 = leer("Enaho01A-2024-300.csv", ["codperso", "p300a", "p301a"])
m300["educ_jefe"] = num(m300["p301a"]).where(lambda s: s.between(1, 11))  # 12 y 99 -> NaN
lengua = num(m300["p300a"])
m300["lengua_nativa"] = np.where(lengua.isin([1, 2, 3, 10, 11, 12, 13, 14, 15]), 1.0,
                                 np.where(lengua.isna() | (lengua == 99), np.nan, 0.0))
base = base.merge(m300[CLAVES + ["codperso", "educ_jefe", "lengua_nativa"]],
                  on=CLAVES + ["codperso"], how="left", validate="1:1")

# %% Sección 4: vivienda y servicios (módulo 01)
m100 = leer("Enaho01-2024-100.csv",
            ["result", "p102", "p103", "p104", "p110", "p111a", "p1121", "p113a",
             "p1142", "p1144"])
v = m100[CLAVES].copy()
v["piso_tierra"] = (num(m100["p103"]) == 6).astype(float)
v["pared_ladrillo"] = (num(m100["p102"]) == 1).astype(float)
v["agua_red"] = num(m100["p110"]).isin([1, 2]).astype(float)
v["desague_red"] = num(m100["p111a"]).isin([1, 2]).astype(float)
v["electricidad"] = (num(m100["p1121"]) == 1).astype(float)
v["cocina_lena"] = num(m100["p113a"]).isin([5, 6, 7]).astype(float)  # carbón, leña, otro (bosta)
v["internet"] = (num(m100["p1144"]) == 1).astype(float)
v["habitaciones"] = num(m100["p104"]).where(lambda s: s.between(1, 30))
for c in ["p102", "p103", "p110"]:  # vivienda sin dato -> NaN, no 0
    v.loc[num(m100[c]).isna(), [x for x in v.columns if x not in CLAVES]] = np.nan
base = base.merge(v, on=CLAVES, how="left", validate="1:1")
base["hacinamiento"] = base["tam_hogar"] / base["habitaciones"]

# %% Sección 5: variable de control sin efecto y limpieza final
rng = np.random.default_rng(1)
base["ruido"] = rng.uniform(size=len(base))

PREDICTORES = ["tam_hogar", "perceptores", "prop_perceptores", "rural",
               "sexo_jefe", "edad_jefe", "educ_jefe", "lengua_nativa",
               "piso_tierra", "pared_ladrillo", "agua_red", "desague_red",
               "electricidad", "cocina_lena", "internet", "hacinamiento", "ruido"]

print("\nPerdidos por variable antes de limpiar:")
print(base[PREDICTORES].isna().sum()[lambda s: s > 0].to_string())
final = base.dropna(subset=PREDICTORES + ["log_gasto_pc"])
final = final[CLAVES + ["gasto_pc_mes", "log_gasto_pc"] + PREDICTORES]
final.to_csv(OUT / "hogares_puno.csv", index=False)

print(f"\nBase final: {len(final):,} hogares, {len(PREDICTORES)} predictores")
print(f"Gasto mensual per cápita mediano: S/ {final['gasto_pc_mes'].median():,.0f}")
print(final[PREDICTORES].describe().T[["mean", "min", "max"]].round(2).to_string())
