# %% 03 - Importancia de variables: permutación frente a impureza (MDI)
"""¿Qué variables usa el bosque para predecir el gasto per cápita?

- Permutación (en prueba, 30 repeticiones): cuánto empeora el RMSE al barajar
  una variable.  Es la medida recomendada.
- Impureza (MDI): viene "gratis" con el bosque, pero favorece variables
  continuas con muchos valores, aunque no sirvan (sesgo de Strobl).  La
  variable 'ruido' es aleatoria: sirve de control.
Salidas: resultados/importancia.csv, figs/importancia.png
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from comun import FIGS, RES, SEMILLA, bosque_entrenado

rf, X_ent, X_pru, y_ent, y_pru = bosque_entrenado()

perm = permutation_importance(rf, X_pru, y_pru, n_repeats=30, random_state=SEMILLA,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
imp = pd.DataFrame({
    "variable": X_pru.columns,
    "permutacion": perm.importances_mean,
    "permutacion_de": perm.importances_std,
    "impureza_mdi": rf.feature_importances_,
}).sort_values("permutacion", ascending=False)
imp["rango_perm"] = range(1, len(imp) + 1)
imp["rango_mdi"] = imp["impureza_mdi"].rank(ascending=False).astype(int)
imp.round(4).to_csv(RES / "importancia.csv", index=False)
print(imp.round(3).to_string(index=False))

fila_ruido = imp.set_index("variable").loc["ruido"]
print(f"\nRuido: puesto {fila_ruido.rango_perm} por permutación, "
      f"puesto {fila_ruido.rango_mdi} por impureza")

fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
orden = imp.sort_values("permutacion")
colores = ["#d62728" if v == "ruido" else "#1f77b4" for v in orden["variable"]]
ax[0].barh(orden["variable"], orden["permutacion"], xerr=orden["permutacion_de"], color=colores)
ax[0].set_title("Permutación (aumento del RMSE, prueba)")
ax[1].barh(orden["variable"], orden["impureza_mdi"], color=colores)
ax[1].set_title("Impureza MDI (entrenamiento)")
fig.suptitle("Importancia de variables - bosque aleatorio, hogares de Puno (ENAHO 2024)")
fig.tight_layout()
fig.savefig(FIGS / "importancia.png", dpi=150)
print("Figura: figs/importancia.png")
