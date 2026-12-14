# %% 02 - Modelos base: ¿qué tan bien predicen el gasto per cápita?
"""Compara regresión lineal, árbol, bosque aleatorio y gradient boosting.

Métricas en el conjunto de prueba (25 %) y validación cruzada de 5 pliegues
en el de entrenamiento. Salida: resultados/desempeno.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from comun import RES, SEMILLA, cargar, modelos

X_ent, X_pru, y_ent, y_pru = cargar()
print(f"Entrenamiento: {len(X_ent)} hogares | prueba: {len(X_pru)} hogares")

cv = KFold(5, shuffle=True, random_state=SEMILLA)
filas = []
for nombre, m in modelos().items():
    m.fit(X_ent, y_ent)
    pred = m.predict(X_pru)
    filas.append({
        "modelo": nombre,
        "r2_prueba": r2_score(y_pru, pred),
        "rmse_prueba": np.sqrt(mean_squared_error(y_pru, pred)),
        "r2_cv5": cross_val_score(m, X_ent, y_ent, cv=cv, scoring="r2").mean(),
    })

desempeno = pd.DataFrame(filas).round(3)
desempeno.to_csv(RES / "desempeno.csv", index=False)
print(desempeno.to_string(index=False))
