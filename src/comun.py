"""Funciones comunes: carga de la base, partición y modelos.

Todos los scripts usan la misma partición (75 % / 25 %, random_state = 1)
para que los resultados sean comparables y reproducibles.
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / "data" / "procesados" / "hogares_puno.csv"
RES = RAIZ / "resultados"
FIGS = RAIZ / "figs"
RES.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)

SEMILLA = 1
Y = "log_gasto_pc"
PREDICTORES = ["tam_hogar", "perceptores", "prop_perceptores", "rural",
               "sexo_jefe", "edad_jefe", "educ_jefe", "lengua_nativa",
               "piso_tierra", "pared_ladrillo", "agua_red", "desague_red",
               "electricidad", "cocina_lena", "internet", "hacinamiento", "ruido"]


def cargar():
    """Devuelve X_ent, X_pru, y_ent, y_pru."""
    df = pd.read_csv(BASE)
    X, y = df[PREDICTORES], df[Y]
    return train_test_split(X, y, test_size=0.25, random_state=SEMILLA)


def modelos():
    """Los cuatro modelos que se comparan (efecto Rashomon)."""
    return {
        "lineal": LinearRegression(),
        "arbol": DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=SEMILLA),
        "bosque": RandomForestRegressor(n_estimators=500, min_samples_leaf=5,
                                        random_state=SEMILLA, n_jobs=-1),
        "boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                                              subsample=0.8, random_state=SEMILLA),
    }


def bosque_entrenado():
    """Bosque aleatorio entrenado: el modelo que se interpreta."""
    X_ent, X_pru, y_ent, y_pru = cargar()
    rf = modelos()["bosque"].fit(X_ent, y_ent)
    return rf, X_ent, X_pru, y_ent, y_pru
