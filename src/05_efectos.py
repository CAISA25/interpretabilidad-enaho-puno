# %% 05 - Efectos de las variables: PDP, ICE y ALE
"""¿CÓMO cambia la predicción cuando cambia una variable?

- PDP: efecto promedio (curva gruesa).  ICE: una curva por hogar; si las
  curvas no son paralelas hay interacciones.
- ALE: como el PDP pero usando solo combinaciones realistas de datos.  Es
  más confiable cuando las variables están correlacionadas (aquí
  tam_hogar con hacinamiento y con perceptores).
Las predicciones están en log: una diferencia de 0,10 equivale a ~10 % de gasto.
Salidas: figs/pdp_ice.png, figs/ale_vs_pdp.png, resultados/efectos_educ.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay, partial_dependence

from comun import FIGS, RES, SEMILLA, bosque_entrenado

rf, X_ent, X_pru, y_ent, y_pru = bosque_entrenado()

# --- PDP + ICE
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
PartialDependenceDisplay.from_estimator(
    rf, X_ent, ["educ_jefe", "hacinamiento", "prop_perceptores"], kind="both",
    subsample=150, random_state=SEMILLA, ax=ax,
    ice_lines_kw={"alpha": 0.15, "color": "#1f77b4"},
    pd_line_kw={"color": "#d62728", "linewidth": 3})
fig.suptitle("PDP (rojo) e ICE (azul) - bosque aleatorio, log del gasto per cápita")
fig.tight_layout()
fig.savefig(FIGS / "pdp_ice.png", dpi=150)

pd_educ = partial_dependence(rf, X_ent, ["educ_jefe"], kind="average")
efecto = pd.DataFrame({"educ_jefe": pd_educ["grid_values"][0],
                       "pred_log": pd_educ["average"][0]})
efecto["gasto_pc_soles"] = np.exp(efecto["pred_log"])
efecto.round(3).to_csv(RES / "efectos_educ.csv", index=False)
print("PDP educación del jefe (1 = sin nivel ... 11 = posgrado):")
print(efecto.round(2).to_string(index=False))


# --- ALE de primer orden (implementación directa)
def ale(modelo, X, var, k=10):
    bordes = np.unique(np.quantile(X[var], np.linspace(0, 1, k + 1)))
    idx = np.clip(np.searchsorted(bordes, X[var], side="left") - 1, 0, len(bordes) - 2)
    efectos = np.zeros(len(bordes) - 1)
    conteo = np.zeros(len(bordes) - 1)
    for j in range(len(bordes) - 1):
        filas = X[idx == j]
        if filas.empty:
            continue
        sup, inf = filas.copy(), filas.copy()
        sup[var], inf[var] = bordes[j + 1], bordes[j]
        efectos[j] = (modelo.predict(sup) - modelo.predict(inf)).mean()
        conteo[j] = len(filas)
    acumulado = np.concatenate([[0], np.cumsum(efectos)])
    centro = np.sum((acumulado[:-1] + acumulado[1:]) / 2 * conteo) / conteo.sum()
    return bordes, acumulado - centro


print("\nCorrelaciones: tam_hogar~hacinamiento r = "
      f"{X_ent['tam_hogar'].corr(X_ent['hacinamiento']):.2f}, "
      f"tam_hogar~perceptores r = {X_ent['tam_hogar'].corr(X_ent['perceptores']):.2f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, var in zip(ax, ["tam_hogar", "hacinamiento"]):
    pdp = partial_dependence(rf, X_ent, [var], kind="average")
    malla, curva = pdp["grid_values"][0], pdp["average"][0]
    bordes, curva_ale = ale(rf, X_ent, var)
    a.plot(malla, curva - curva.mean(), "o-", label="PDP (centrado)")
    a.plot(bordes, curva_ale, "s-", label="ALE")
    a.set_xlabel(var)
    a.set_ylabel("efecto sobre log gasto per cápita")
    a.legend()
    print(f"{var}: rango PDP = {np.ptp(curva):.3f}, rango ALE = {np.ptp(curva_ale):.3f}")
fig.suptitle("ALE frente a PDP con variables correlacionadas")
fig.tight_layout()
fig.savefig(FIGS / "ale_vs_pdp.png", dpi=150)
print("Figuras: figs/pdp_ice.png, figs/ale_vs_pdp.png")
