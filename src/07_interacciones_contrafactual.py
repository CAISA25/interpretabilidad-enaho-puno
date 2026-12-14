# %% 07 - Lectura lineal, interacciones (H), dependencia SHAP y contrafactual
"""Completa el recorrido de la guía con los datos de ENAHO Puno.

1) Lectura lineal: coeficientes de la regresión (¿qué diría un modelo lineal?).
2) Estadístico H de Friedman: ¿qué pares de variables interactúan en el bosque?
3) Dependencia SHAP: efecto de educ_jefe coloreado por rural.
4) Contrafactual: ¿qué cambio mínimo llevaría al hogar de menor gasto predicho
   a la mediana de Puno?
Salidas: resultados/coef_lineal.csv, resultados/interacciones_h.csv,
         resultados/contrafactual.csv, figs/shap_dependencia.png
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LinearRegression

from comun import FIGS, RES, SEMILLA, bosque_entrenado

rf, X_ent, X_pru, y_ent, y_pru = bosque_entrenado()

# --- 1) Lectura lineal (coeficientes en unidades de log: x100 = % aprox.)
lin = LinearRegression().fit(X_ent, y_ent)
coef = pd.Series(lin.coef_, index=X_ent.columns).sort_values(key=abs, ascending=False)
coef.round(4).to_csv(RES / "coef_lineal.csv", header=["coeficiente"])
print("Coeficientes lineales (cambio en log gasto por unidad):")
print(coef.round(3).to_string())


# --- 2) Estadístico H de Friedman para pares de las variables principales
def h_par(modelo, X, a, b):
    """H² de Friedman con PDP centrados, evaluado en los puntos de X."""
    n = len(X)
    def pd_en_puntos(cols):
        # Todas las combinaciones (punto j fijo en cols, resto de filas) en un solo predict
        grande = pd.concat([X] * n, ignore_index=True)
        for c in cols:
            grande[c] = np.repeat(X[c].to_numpy(), n)
        v = modelo.predict(grande).reshape(n, n).mean(axis=1)
        return v - v.mean()
    fa, fb, fab = pd_en_puntos([a]), pd_en_puntos([b]), pd_en_puntos([a, b])
    return np.sqrt(((fab - fa - fb) ** 2).sum() / (fab ** 2).sum())


muestra = X_ent.sample(100, random_state=SEMILLA)
principales = ["educ_jefe", "hacinamiento", "prop_perceptores", "pared_ladrillo", "rural"]
filas = [{"par": f"{a} x {b}", "H": h_par(rf, muestra, a, b)}
         for a, b in combinations(principales, 2)]
h = pd.DataFrame(filas).sort_values("H", ascending=False).round(3)
h.to_csv(RES / "interacciones_h.csv", index=False)
print("\nEstadístico H (0 = sin interacción, 1 = todo es interacción):")
print(h.to_string(index=False))

# --- 3) Dependencia SHAP de educ_jefe coloreada por rural
sv = shap.TreeExplainer(rf)(X_pru)
plt.figure()
shap.plots.scatter(sv[:, "educ_jefe"], color=sv[:, "rural"], show=False)
plt.title("Dependencia SHAP: educación del jefe (color = rural)")
plt.tight_layout()
plt.savefig(FIGS / "shap_dependencia.png", dpi=150)
plt.close("all")

# --- 4) Contrafactual para el hogar de menor gasto predicho
pred = rf.predict(X_pru)
i = int(np.argmin(pred))
hogar = X_pru.iloc[[i]].copy()
meta = np.log(452)  # gasto mensual per cápita mediano de Puno (S/ 452)
cambios = {  # cambios plausibles y accionables, uno o dos a la vez
    "educ_jefe -> 6 (secundaria completa)": {"educ_jefe": max(6, hogar["educ_jefe"].item())},
    "educ_jefe -> 8 (superior no univ. completa)": {"educ_jefe": 8},
    "hacinamiento -> 1 (una persona por habitación)": {"hacinamiento": 1.0},
    "pared_ladrillo -> 1": {"pared_ladrillo": 1.0},
    "un perceptor más": {"perceptores": hogar["perceptores"].item() + 1,
                         "prop_perceptores": min(1.0, (hogar["perceptores"].item() + 1)
                                                 / hogar["tam_hogar"].item())},
}
cambios["educ 8 + hacinamiento 1"] = {**cambios["educ_jefe -> 8 (superior no univ. completa)"],
                                      **cambios["hacinamiento -> 1 (una persona por habitación)"]}
filas = []
for nombre, c in cambios.items():
    h2 = hogar.copy()
    for k, v in c.items():
        h2[k] = v
    p = rf.predict(h2)[0]
    filas.append({"cambio": nombre, "pred_log": p, "gasto_pc_soles": np.exp(p),
                  "alcanza_mediana": p >= meta})
cf = pd.DataFrame(filas).round(3)
cf.to_csv(RES / "contrafactual.csv", index=False)
print(f"\nHogar de menor gasto predicho: S/ {np.exp(pred[i]):,.0f} al mes")
print(hogar.T.round(2).to_string())
print("\nContrafactuales (meta: mediana de Puno, S/ 452):")
print(cf.to_string(index=False))
