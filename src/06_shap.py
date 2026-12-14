# %% 06 - SHAP: explicación global y de hogares concretos
"""SHAP reparte cada predicción entre las variables:
   predicción = valor base + suma de contribuciones.
- Resumen global (beeswarm) en el conjunto de prueba.
- Dos hogares: el de menor y el de mayor gasto predicho, con sus 3
  contribuciones principales.
Salidas: figs/shap_resumen.png, figs/shap_hogar_bajo.png, figs/shap_hogar_alto.png,
         resultados/shap_hogares.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from comun import FIGS, RES, bosque_entrenado

rf, X_ent, X_pru, y_ent, y_pru = bosque_entrenado()
explicador = shap.TreeExplainer(rf)
sv = explicador(X_pru)
base = float(np.ravel(sv.base_values)[0])
print(f"Valor base (predicción promedio): {base:.3f} log = S/ {np.exp(base):,.0f} al mes")

# Comprobación: base + suma de contribuciones = predicción del bosque
error = np.abs(sv.values.sum(axis=1) + sv.base_values - rf.predict(X_pru)).max()
print(f"Máxima diferencia entre base+SHAP y la predicción: {error:.2e}")

plt.figure()
shap.plots.beeswarm(sv, max_display=12, show=False)
plt.title("SHAP - hogares de Puno (prueba)")
plt.tight_layout()
plt.savefig(FIGS / "shap_resumen.png", dpi=150)
plt.close("all")

pred = rf.predict(X_pru)
filas = []
for etiqueta, i in [("bajo", int(np.argmin(pred))), ("alto", int(np.argmax(pred)))]:
    plt.figure()
    shap.plots.waterfall(sv[i], max_display=8, show=False)
    plt.title(f"Hogar de gasto predicho más {etiqueta}")
    plt.tight_layout()
    plt.savefig(FIGS / f"shap_hogar_{etiqueta}.png", dpi=150)
    plt.close("all")
    contrib = pd.Series(sv.values[i], index=X_pru.columns)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:3]
    print(f"\nHogar {etiqueta}: predicción {pred[i]:.3f} log = S/ {np.exp(pred[i]):,.0f} al mes")
    for var, val in top.items():
        print(f"   {var:18s} valor = {X_pru.iloc[i][var]:6.2f}   contribución = {val:+.3f}")
    filas.append({"hogar": etiqueta, "prediccion_log": pred[i], **contrib.round(4).to_dict()})

pd.DataFrame(filas).to_csv(RES / "shap_hogares.csv", index=False)
print("\nFiguras: figs/shap_resumen.png, figs/shap_hogar_bajo.png, figs/shap_hogar_alto.png")
