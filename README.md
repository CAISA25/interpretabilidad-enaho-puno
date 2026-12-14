# Interpretabilidad de modelos con ENAHO 2024: gasto per cápita de los hogares de Puno

Curso Ciencia de Datos 2026-II · FINESI, Universidad Nacional del Altiplano (Puno)
Docente: Fred Torres Cruz · Tema 6: Interpretabilidad de modelos
Autor: Nelson (CAISA25) · Video: <enlace de YouTube>

## Pregunta

¿Qué características del hogar explican el gasto per cápita en Puno y cómo actúan?

- Respuesta del modelo: `log_gasto_pc = log(gashog2d / (mieperho × 12))`, gasto mensual per cápita en logaritmo.
- No se usan como predictores el gasto, el ingreso ni la pobreza: la pobreza se define con el gasto (fuga de información).

## Datos

Encuesta Nacional de Hogares (ENAHO) 2024, Metodología actualizada, anual (INEI). Los microdatos no se incluyen en el repositorio porque el módulo 03 pesa 113 MB (GitHub admite 100 MB por archivo).

Para descargarlos:

1. Entrar a https://proyectos.inei.gob.pe/microdatos/
2. Consulta por encuestas: ENAHO Metodología ACTUALIZADA → Condiciones de vida y pobreza → año 2024 → periodo anual.
3. Descargar en formato CSV los módulos 01, 02, 03 y 34.
4. Descomprimir y copiar estos archivos a `data/raw/`:

| Módulo | Archivo | Contenido usado |
|---|---|---|
| 34 Sumaria | `Sumaria-2024.csv` | gasto, miembros, perceptores, estrato |
| 01 Vivienda y hogar | `Enaho01-2024-100.csv` | paredes, piso, agua, desagüe, electricidad, combustible, internet, habitaciones |
| 02 Miembros del hogar | `Enaho01-2024-200.csv` | jefe de hogar: sexo y edad |
| 03 Educación | `Enaho01A-2024-300.csv` | jefe de hogar: nivel educativo y lengua materna |

Uniones: `conglome`, `vivienda`, `hogar` (+ `codperso` para el jefe, `p203 == 1`). Puno: ubigeo que empieza en `21`.

La base procesada (`data/procesados/hogares_puno.csv`, 1.123 hogares, 17 predictores) sí está en el repositorio, así que los scripts 02 a 06 se pueden correr sin descargar ENAHO.

## Estructura

```
src/00_perfil_datos.py          perfil de los 4 módulos (filas, columnas, tipos, hogares de Puno)
src/01_construir_base.py        une los módulos y crea las variables -> data/procesados/
src/comun.py                    carga, partición 75/25 (random_state = 1) y modelos
src/02_modelos.py               lineal, árbol, bosque aleatorio, gradient boosting
src/03_importancia.py           importancia por permutación frente a impureza (MDI)
src/04_rashomon_sustituto.py    efecto Rashomon y árbol sustituto global
src/05_efectos.py               PDP, ICE y ALE
src/06_shap.py                  SHAP global y de hogares concretos
src/07_interacciones_contrafactual.py  lectura lineal, estadístico H, dependencia SHAP y contrafactual
figs/                           figuras
resultados/                     tablas
```

## Cómo reproducir

Requiere Python 3.10 o superior.

```
git clone https://github.com/CAISA25/interpretabilidad-enaho-puno.git
cd interpretabilidad-enaho-puno
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/00_perfil_datos.py           # necesita data/raw
python src/01_construir_base.py         # necesita data/raw
python src/02_modelos.py
python src/03_importancia.py
python src/04_rashomon_sustituto.py
python src/05_efectos.py
python src/06_shap.py
python src/07_interacciones_contrafactual.py
```

## Resultados principales

| Modelo | R² prueba | R² validación cruzada (5) |
|---|---|---|
| Regresión lineal | 0,361 | 0,363 |
| Árbol (profundidad 4) | 0,290 | 0,254 |
| Bosque aleatorio | 0,348 | 0,350 |
| Gradient boosting | 0,355 | 0,327 |

- **Importancia por permutación (bosque):** la educación del jefe (0,038) y el hacinamiento (0,037) dominan; siguen la proporción de perceptores y las paredes de ladrillo.
- **Sesgo de la impureza (MDI):** la variable `ruido`, aleatoria, queda en el puesto 5 por impureza y en el 14 por permutación. La edad del jefe sube al puesto 4 por impureza y es la última por permutación.
- **Rashomon:** los tres modelos coinciden en que la educación es la primera variable, pero el lineal le da el doble de peso (0,076 frente a 0,038) y ordena distinto el resto.
- **Sustituto global:** un árbol de profundidad 3 imita al bosque con fidelidad 0,815. Su primera división es `educ_jefe ≤ 6,5`, es decir, tener o no estudios superiores.
- **PDP:** pasar de secundaria completa (6) a superior no universitaria completa (8) sube el gasto predicho de S/ 445 a S/ 652 al mes. El hacinamiento reduce el gasto hasta unas 1,5 personas por habitación y luego se estabiliza.
- **ALE frente a PDP:** `tam_hogar` está correlacionado con `perceptores` (r = 0,69) y con `hacinamiento` (r = 0,55). Su efecto con ALE (rango 0,25) es mayor que con PDP (0,19).
- **SHAP:** el valor base es 6,130 (S/ 459 al mes) y la suma de las contribuciones coincide con la predicción. En el hogar de mayor gasto pesan la educación (+0,45), el bajo hacinamiento (+0,41) y las paredes de ladrillo (+0,27).

- **Lectura lineal engañosa:** el modelo lineal da a `educ_jefe` un coeficiente pequeño (0,077 por nivel) y pone primero a `prop_perceptores` e `internet`, aunque educación es la variable más importante por permutación.
- **Interacciones (H de Friedman):** la más fuerte es educación × hacinamiento (H = 0,36), seguida de hacinamiento × paredes de ladrillo (0,29).
- **Contrafactual:** el hogar de menor gasto predicho (S/ 239) no llega a la mediana de Puno (S/ 452) con un solo cambio; sí llega (S/ 463) si el jefe tuviera superior no universitaria completa y hubiera una persona por habitación.

## Limitaciones

- No se usan factores de expansión (`factor07`): los resultados describen la muestra de 1.123 hogares, no la población de Puno.
- El R² es moderado (≈ 0,35): el modelo captura una parte del gasto, así que las interpretaciones son preliminares.
- Interpretar un modelo no es encontrar causas: muestra asociaciones que el modelo usa para predecir.
