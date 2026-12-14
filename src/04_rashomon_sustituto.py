# %% 04 - Efecto Rashomon y modelo sustituto global
"""1) Rashomon: modelos con desempeño parecido pueden dar importancias distintas.
      Se compara la importancia por permutación en lineal, bosque y boosting.
2) Sustituto global: un árbol de profundidad 3 que imita las predicciones del
   bosque.  Fidelidad = R² entre el sustituto y el bosque (no los datos reales).
Salidas: resultados/rashomon.csv, resultados/sustituto_reglas.txt, figs/sustituto.png
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree

from comun import FIGS, RES, SEMILLA, cargar, modelos

X_ent, X_pru, y_ent, y_pru = cargar()

# --- Rashomon
tabla = {}
for nombre in ["lineal", "bosque", "boosting"]:
    m = modelos()[nombre].fit(X_ent, y_ent)
    p = permutation_importance(m, X_pru, y_pru, n_repeats=30, random_state=SEMILLA,
                               scoring="neg_root_mean_squared_error", n_jobs=-1)
    tabla[f"{nombre} (R2={r2_score(y_pru, m.predict(X_pru)):.3f})"] = p.importances_mean
    if nombre == "bosque":
        rf = m
rashomon = pd.DataFrame(tabla, index=X_pru.columns).round(3)
rashomon = rashomon.sort_values(rashomon.columns[1], ascending=False)
rashomon.to_csv(RES / "rashomon.csv")
print("Importancia por permutación según el modelo:")
print(rashomon.to_string())

# --- Sustituto global
sust = DecisionTreeRegressor(max_depth=3, random_state=SEMILLA)
sust.fit(X_ent, rf.predict(X_ent))
fidelidad = r2_score(rf.predict(X_pru), sust.predict(X_pru))
reglas = export_text(sust, feature_names=list(X_ent.columns), decimals=2)
(RES / "sustituto_reglas.txt").write_text(
    f"Fidelidad (R2 sustituto vs bosque, prueba): {fidelidad:.3f}\n\n{reglas}", encoding="utf-8")
print(f"\nSustituto de profundidad 3 - fidelidad: {fidelidad:.3f}")
print(reglas)

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(sust, feature_names=list(X_ent.columns), filled=True, rounded=True,
          precision=2, fontsize=9, ax=ax)
ax.set_title(f"Árbol sustituto del bosque (profundidad 3, fidelidad = {fidelidad:.2f})")
fig.tight_layout()
fig.savefig(FIGS / "sustituto.png", dpi=150)
