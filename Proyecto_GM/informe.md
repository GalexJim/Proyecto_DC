# Predicción del desempeño cognitivo a partir de sueño, estrés, salud y hábitos diarios

**Proyecto académico: análisis de datos y aprendizaje automático**
Dataset: `Dataset/sleep_health_dataset.csv` · Variable objetivo: `cognitive_performance_score` (0–100)
Código: [`analisis_sueno_cognicion.py`](analisis_sueno_cognicion.py) · Resultados: [`resultados/`](resultados/)

---

## Resumen

Se analizaron 100 000 registros con 30 predictores para predecir el puntaje de desempeño cognitivo.
Se compararon dos modelos con el **mismo conjunto de prueba** (20 000 personas no usadas para entrenar): uno **lineal (Ridge)** y uno **basado en árboles (Gradient Boosting)**.

| Modelo (todos los predictores) | MAE | RMSE | R² |
|---|---|---|---|
| Línea base (predice siempre la media) | 18,05 | 22,14 | 0,00 |
| Ridge (lineal) | 5,36 | 6,84 | 0,905 |
| **Gradient Boosting (árboles)** | **4,59** | **5,77** | **0,932** |

El Gradient Boosting rindió mejor. Su ventaja en MAE es de 0,77 puntos (IC 95 % bootstrap: 0,72–0,81).
Las variables más asociadas con el puntaje fueron la **calidad del sueño** (`sleep_quality_score`), la **duración del sueño**, el **estrés**, el **porcentaje de sueño REM**, el **ejercicio del día** y la **condición de salud mental**.
Gran parte del poder predictivo depende de `sleep_quality_score`, que se comporta como un índice resumen de otras variables (sección 1.4).
Sin las variables resumen, el mejor modelo sigue logrando MAE = 5,48 (R² = 0,90).

> **Este análisis identifica asociaciones y capacidad predictiva dentro de este dataset; no demuestra que dormir más, cambiar un hábito o modificar otra variable cause un cambio en el desempeño cognitivo.**

---

## 0. Fuentes de referencia y cómo se usaron

Se revisó la carpeta `Sources`. Contiene tres elementos, y los tres estaban disponibles y se pudieron leer:

| Ref. | Fuente | Pertinencia y uso en este trabajo |
|---|---|---|
| [1] | Bloomberg et al. (2024), estudio microlongitudinal sobre actividad física, sedentarismo y sueño medidos con acelerómetro y el desempeño cognitivo del día siguiente en adultos mayores | **Interpretación.** Aporta evidencia previa sobre la asociación entre la duración del sueño, el REM, el sueño de ondas lentas y la actividad física con el desempeño cognitivo. También sirve para distinguir asociación de causalidad y para hablar de la generalización. |
| [2] | Song et al. (2024), modelo de aprendizaje automático para predecir el riesgo de deterioro de memoria (NHANES) | **Metodología.** Respalda la división 80/20, el ajuste de hiperparámetros con validación cruzada de 5 pliegues y la comparación de un modelo lineal con modelos de árboles. Tiene diferencias importantes con este trabajo (ver abajo). |
| [3] | Bi, H. y ENIGMA-Sleep Working Group, código de análisis *ENIGMA-Sleep cognitive performance prediction* (carpeta `Codigo_Base`) | **Metodología.** Es el referente más cercano, porque predice un puntaje cognitivo **continuo** (regresión) con variables de sueño. Se adoptó de él: la estandarización z dentro del *pipeline*, la semilla 42, la línea base *dummy*, la rejilla de `alpha` de Ridge (10⁻⁵ a 10⁵), las métricas MAE/RMSE/R² y los gráficos de valor real frente a predicho. |

**Advertencias sobre las fuentes:**
- De [3] solo está disponible el **código** y su README. El manuscrito asociado figura como "en revisión" y no está en la carpeta, así que **no se citan resultados de ese estudio**; solo decisiones de método visibles en el código.
- [2] resuelve un problema de **clasificación** (deterioro de memoria sí/no, métrica AUC), no de regresión. Además presenta sus modelos con un enfoque clínico de "factores de riesgo". En este trabajo ese enfoque **no se adopta** a propósito (ver Conclusiones).
- [1] usa modelos mixtos con un conjunto de ajuste elegido mediante grafos causales (DAG) y una muestra pequeña y homogénea (76 adultos británicos de 50 a 83 años). Sus estimaciones no son comparables numéricamente con las de este dataset.
- El dataset **no incluye documentación** (diccionario de variables, origen, forma de medición) en la carpeta del proyecto. Varias decisiones se basan, por tanto, en comprobaciones empíricas que se describen abajo.

---

## 1. Inspección y preparación de los datos

### 1.1 Estructura

- **Dimensiones:** 100 000 filas × 32 columnas.
- **Valores faltantes:** 0 en todas las columnas.
- **Duplicados:** 0 filas duplicadas, tanto con `person_id` como sin él. `person_id` es único (una fila por persona).
- **Tipos** (detalle en [`tablas/01_inspeccion_variables.csv`](resultados/tablas/01_inspeccion_variables.csv)):

| Tipo | Variables |
|---|---|
| Identificador (excluido) | `person_id` |
| Objetivo | `cognitive_performance_score` (float, 0–100, 1 001 valores distintos con un decimal) |
| Numéricas continuas o discretas (18) | `age`, `bmi`, `sleep_duration_hrs`, `sleep_quality_score`, `rem_percentage`, `deep_sleep_percentage`, `sleep_latency_mins`, `wake_episodes_per_night`, `caffeine_mg_before_bed`, `alcohol_units_before_bed`, `screen_time_before_bed_mins`, `steps_that_day`, `nap_duration_mins`, `stress_score`, `work_hours_that_day`, `heart_rate_resting_bpm`, `room_temperature_celsius`, `weekend_sleep_diff_hrs` |
| Binarias 0/1 (4) | `exercise_day`, `sleep_aid_used`, `shift_work`, `felt_rested` |
| Categóricas (8) | `gender` (3), `occupation` (12), `country` (15), `chronotype` (3), `mental_health_condition` (4), `season` (4), `day_type` (2), `sleep_disorder_risk` (4, ordinal) |

### 1.2 Valores atípicos

Se contaron los valores fuera de 1,5 × RIC y los valores acumulados en el mínimo o el máximo de cada variable:

- Las variables con más "atípicos" según el RIC tienen muchos ceros: cafeína (65 % de ceros), alcohol (69 %) y siestas (58 %). En ellas, cualquier valor distinto de cero queda marcado como atípico, aunque sea perfectamente plausible (por ejemplo, 2 unidades de alcohol).
- Todos los rangos son fisiológica y conductualmente plausibles: IMC de 16 a 45, frecuencia cardiaca en reposo de 45 a 99 lpm, sueño de 3 a 10,5 h, pasos de 500 a 20 000.
- Hay acumulación en los límites de algunas variables, compatible con un **recorte (*clipping*)** en el origen de los datos: por ejemplo, 2 444 personas con 18 años exactos, 1 047 con 30 % de sueño profundo y 1 221 con diferencia de sueño de fin de semana de 3 h.
- **Objetivo:** 624 personas tienen exactamente 0 y 2 400 exactamente 100 (3 % en total). El puntaje está **censurado** en sus límites.

**Decisión:** no se eliminó ni se transformó ningún valor. No hay evidencia de errores de captura, los modelos de árboles son robustos a valores extremos y Ridge trabaja con variables estandarizadas. Las predicciones finales se recortan al rango válido [0, 100]. Es una restricción conocida de la escala, no algo aprendido del conjunto de prueba. Su efecto se informa por separado (sección 3.1).

### 1.3 Observación sobre el origen de los datos

Varios patrones son poco habituales en datos reales: ningún valor faltante, estaciones casi perfectamente equilibradas (alrededor de 25 % cada una), y efecto nulo de país, género y estación sobre el puntaje (η² ≤ 0,0002).
Además, la relación es casi lineal y el R² de un modelo lineal es muy alto para un resultado cognitivo.
Estos patrones son **compatibles con un dataset simulado o generado sintéticamente**. Como no hay documentación, no se puede confirmar. Esta observación condiciona la generalización de los resultados (sección 4).

### 1.4 Revisión de fuga de información (*leakage*)

Se buscaron variables que revelaran el objetivo directamente o que no fueran predictores legítimos
(resultados en [`tablas/02_revision_fuga.csv`](resultados/tablas/02_revision_fuga.csv)):

| Variable | Comprobación | Resultado | Decisión |
|---|---|---|---|
| `person_id` | Identificador | Sin significado predictivo | **Excluida** |
| `sleep_disorder_risk` | ¿Se predice mejor si se añade el objetivo? (árbol de profundidad 6, CV de 3 pliegues) | Exactitud de 0,753 sin el objetivo y 0,754 con él: **no se deriva del objetivo**. Sí se deriva sobre todo de `sleep_quality_score`, `bmi` y `sleep_duration_hrs` | Incluida en el escenario A; excluida en el B |
| `felt_rested` | Igual que la anterior | 0,738 sin el objetivo y 0,738 con él: **no se deriva del objetivo**. Depende sobre todo de `sleep_quality_score` y `sleep_duration_hrs` | Incluida en A; excluida en B |
| `sleep_quality_score` | ¿Es un resumen de otras variables? | Se predice con **R² = 0,84** a partir del resto de predictores. Su correlación con el objetivo es r = 0,86 | Incluida en A; excluida en B |

**Conclusión:** no se encontró fuga directa (ninguna variable es una función del objetivo ni se calcula con él).
Sin embargo, `sleep_quality_score`, `sleep_disorder_risk` y `felt_rested` son **variables resumen o derivadas**: condensan información de otras variables de sueño y, por su origen probable (autoinforme o una puntuación calculada), podrían no estar disponibles, o medirse de forma distinta, en un contexto de uso real.
Por eso se definieron dos escenarios:

- **Escenario A (principal):** todos los predictores excepto `person_id` (30 variables).
- **Escenario B (sensibilidad):** sin las tres variables resumen (27 variables). Muestra cuánto depende la predicción de ellas.

Otra limitación relacionada: variables como `exercise_day`, `steps_that_day` y `work_hours_that_day` se refieren a "ese día". El dataset no indica si el test cognitivo se hizo antes o después de esas actividades. En [1], el diseño separa explícitamente la actividad del día anterior del desempeño del día siguiente justamente para ordenar las variables en el tiempo; aquí ese orden no se puede establecer.

### 1.5 Tratamiento de variables categóricas y preprocesamiento

Todo el preprocesamiento está dentro de un `Pipeline` de scikit-learn. Por eso **se ajusta solo con los datos de entrenamiento** (también dentro de cada pliegue de la validación cruzada) y después se aplica sin cambios al conjunto de prueba:

- **Ridge:** las numéricas y binarias se estandarizan (z-score, como en [3]). Las categóricas pasan por *one-hot encoding* con `drop="first"` (la categoría de referencia es la primera en orden alfabético) y `handle_unknown="ignore"`.
- **Gradient Boosting:** las numéricas se usan sin escalar (los árboles no lo necesitan). Las categóricas se codifican como enteros (`OrdinalEncoder`) y se declaran categóricas, para que el algoritmo las divida de forma nativa sin imponer un orden artificial.

### 1.6 División entrenamiento/prueba

- **80 % entrenamiento (80 000) y 20 % prueba (20 000)**, con `random_state = 42`. Es la misma proporción que en [2] y la misma semilla que en [3].
- La división está **estratificada por quintiles del objetivo**, para que ambos conjuntos tengan la misma distribución del puntaje (media 59,22 frente a 59,26; DE 22,28 frente a 22,14).
- Toda la **exploración (sección 2) y el ajuste de hiperparámetros se hicieron solo con el conjunto de entrenamiento**. El conjunto de prueba se usó una única vez, para la evaluación final.

---

## 2. Exploración de relaciones (conjunto de entrenamiento)

### 2.1 Distribución del objetivo

![Distribución del objetivo](resultados/figuras/01_distribucion_objetivo.png)

- Media de 59,2, mediana de 60,5 y DE de 22,3. Asimetría ligeramente negativa (−0,29).
- El 50 % central está entre 44,1 y 75,7.
- Hay acumulación en los extremos: 0,6 % en 0 y 2,4 % en 100 (censura de la escala).

### 2.2 Variables numéricas

![Correlaciones con el objetivo](resultados/figuras/02_correlaciones_objetivo.png)

| Asociación | Variable | r de Pearson | ρ de Spearman |
|---|---|---|---|
| Positiva fuerte | `sleep_quality_score` | 0,86 | 0,86 |
| | `sleep_duration_hrs` | 0,62 | 0,66 |
| Positiva moderada | `felt_rested` | 0,45 | 0,46 |
| | `rem_percentage` | 0,45 | 0,43 |
| | `deep_sleep_percentage` | 0,28 | 0,27 |
| | `exercise_day` | 0,26 | 0,25 |
| Negativa | `stress_score` | −0,59 | −0,59 |
| | `work_hours_that_day` | −0,35 | −0,34 |
| | `wake_episodes_per_night` | −0,30 | −0,28 |
| | `shift_work` | −0,26 | −0,24 |
| | `alcohol_units_before_bed` | −0,24 | −0,22 |
| | `sleep_latency_mins` | −0,22 | −0,21 |
| Casi nula (\|r\| < 0,1) | edad, cafeína, pantallas, IMC, siestas, temperatura, diferencia de fin de semana, frecuencia cardiaca, uso de somníferos | | |

![Relaciones numéricas](resultados/figuras/03_relaciones_numericas.png)

Patrones observados:
- **Duración del sueño:** la relación **no es lineal**. El puntaje medio sube hasta alrededor de 7,5 h y luego **baja** con duraciones mayores. [1] solo comparó menos de 6 h con 6 h o más, y no evaluó una categoría de sueño largo porque las duraciones superiores a 8,7 h eran solo el 5 % de sus observaciones. Por eso esta forma de U invertida no se puede contrastar con esa fuente. En [2], el grupo con deterioro de memoria tenía de media **más** horas de sueño (8,3 frente a 7,6), algo compatible con que dormir mucho no se asocie a mejor desempeño. Aun así, [2] mide otro resultado y en otra población.
- **Estrés y horas de trabajo:** descenso casi lineal del puntaje.
- **REM y sueño profundo:** asociación positiva. Es coherente con la dirección descrita en [1], donde más REM se asoció a mejor atención y más sueño de ondas lentas a mejor memoria episódica. Los dominios y las unidades no son comparables.
- **Ejercicio:** quienes hicieron ejercicio ese día puntúan unos 11 puntos más de media. [1] también encontró asociación entre actividad física moderada-vigorosa y memoria del día siguiente.

**Multicolinealidad** ([figura](resultados/figuras/05_matriz_correlaciones.png)): hay correlaciones moderadas entre predictores. Las mayores son calidad–duración del sueño (0,65), calidad del sueño–estrés (−0,64), ejercicio–pasos (0,52), duración del sueño–estrés (−0,50) y estrés–horas de trabajo (0,49). Esto complica la interpretación de coeficientes e importancias individuales (sección 3.4).

### 2.3 Variables categóricas

![Relaciones categóricas](resultados/figuras/04_relaciones_categoricas.png)

η² es la proporción de la varianza del puntaje que explican las diferencias entre grupos (detalle en [`tablas/04_objetivo_por_categoria.csv`](resultados/tablas/04_objetivo_por_categoria.csv)).

| Variable | η² | Patrón (media del puntaje) |
|---|---|---|
| `sleep_disorder_risk` | 0,50 | Healthy 72 → Mild 49 → Moderate 33 → Severe 19 |
| `mental_health_condition` | 0,17 | Healthy 65; Anxiety 50; Depression 44; Both 36 |
| `occupation` | 0,16 | De Retired (79) y Homemaker/Freelancer (~70) a Lawyer (47) y Nurse (49) |
| `day_type` | 0,10 | Weekend 70 frente a Weekday 55 |
| `exercise_day`, `shift_work` | 0,07 | Con ejercicio +11; con turnos rotativos −20 |
| `chronotype`, `sleep_aid_used` | < 0,002 | Diferencias mínimas |
| `country`, `season`, `gender` | ≈ 0 | Sin diferencias |

La asociación de salud mental (depresión y ansiedad) con el resultado cognitivo es coherente con [2], donde la depresión y la ansiedad estaban entre los predictores principales del deterioro de memoria autoinformado.

### 2.4 Asociación no es causalidad

Todas las relaciones de esta sección son **asociaciones transversales**. Por ejemplo, la ocupación "Retired" tiene el puntaje bruto más alto. Sin embargo, en el modelo lineal, que ajusta por el resto de variables, su coeficiente es **negativo** (−3,95 respecto de "Doctor"). Probablemente su ventaja bruta se explica por menos horas de trabajo y menos estrés, no por la ocupación en sí.
Del mismo modo, `sleep_latency_mins` tiene r = −0,22 con el objetivo, pero un coeficiente ligeramente positivo una vez ajustado por las variables con las que está correlacionada.
Estos cambios de signo ilustran por qué una asociación no se puede leer como un efecto. [1] eligió sus variables de ajuste con DAG precisamente para estimar efectos, y aun así lo plantea con prudencia; aquí no se hizo nada equivalente.

---

## 3. Entrenamiento y comparación de modelos

### 3.1 Modelos

| | Modelo lineal | Modelo de árboles |
|---|---|---|
| Algoritmo | **Ridge** (regresión lineal con penalización L2) | **HistGradientBoostingRegressor** (boosting de árboles, de la misma familia que XGBoost) |
| Justificación | Línea base interpretable. La penalización estabiliza los coeficientes ante la multicolinealidad. Está entre los modelos base de [3] | Captura no linealidades (por ejemplo, la U invertida de la duración del sueño) e interacciones. [2] y [3] usan modelos de *boosting* y de árboles como modelos principales |
| Hiperparámetros | `alpha` elegido por CV interna en {10⁻⁵, …, 10⁵} (la rejilla de [3]) → **α = 10** | Búsqueda aleatoria (15 combinaciones) con **CV de 5 pliegues en entrenamiento**, optimizando el MAE → `learning_rate` = 0,029, `max_iter` = 530, `max_leaf_nodes` = 25, `min_samples_leaf` = 107, `l2_regularization` = 0,16 |

También se entrenó una **línea base** que predice siempre la media del entrenamiento (`DummyRegressor`, como en [3]), para tener un punto de comparación.

### 3.2 Resultados en el conjunto de prueba (n = 20 000)

![Métricas en prueba](resultados/figuras/06_metricas_prueba.png)

| Escenario | Modelo | MAE | RMSE | R² | MAE en CV de 5 pliegues (entrenamiento) |
|---|---|---|---|---|---|
| A: todos | Línea base | 18,05 | 22,14 | 0,000 | 18,16 ± 0,11 |
| A: todos | Ridge | 5,36 | 6,84 | 0,905 | 5,41 ± 0,03 |
| A: todos | **Gradient Boosting** | **4,59** | **5,77** | **0,932** | 4,58 ± 0,03 |
| B: sin resumen | Línea base | 18,05 | 22,14 | 0,000 | 18,16 ± 0,11 |
| B: sin resumen | Ridge | 6,93 | 8,84 | 0,841 | 7,04 ± 0,05 |
| B: sin resumen | **Gradient Boosting** | **5,48** | **6,91** | **0,903** | 5,51 ± 0,04 |

(Tablas completas: [`05_metricas_prueba.csv`](resultados/tablas/05_metricas_prueba.csv) y [`06_metricas_validacion_cruzada.csv`](resultados/tablas/06_metricas_validacion_cruzada.csv).)

**Cómo leer las métricas en unidades del puntaje (escala 0–100):**
- **MAE (error absoluto medio):** cuántos puntos se equivoca el modelo, en promedio. Con Gradient Boosting, la predicción se aleja **4,6 puntos** del valor real en promedio. Con Ridge, 5,4 puntos. La línea base se equivoca en 18 puntos.
- **RMSE (raíz del error cuadrático medio):** también está en puntos, pero eleva los errores al cuadrado antes de promediar, así que **penaliza más los errores grandes**. Gradient Boosting: 5,8 puntos; Ridge: 6,8.
- **Cociente RMSE/MAE:** es de alrededor de 1,26 en ambos modelos, cerca de lo esperable con errores de distribución aproximadamente normal. No hay una cola importante de errores muy grandes.
- **Estabilidad:** el MAE en validación cruzada casi coincide con el de prueba y varía muy poco entre pliegues (DE ≤ 0,05). No hay signos de sobreajuste.
- **Diferencia entre modelos:** en el escenario A, Ridge tiene un MAE 0,77 puntos mayor que Gradient Boosting (IC 95 % por bootstrap pareado con 1 000 réplicas: 0,72–0,81). En el escenario B, la diferencia es de 1,45 puntos (1,38–1,51). Ninguno de los dos intervalos incluye el 0.
- **Recorte a [0, 100]:** sin recortar, Ridge predice fuera del rango en el 1,7 % de los casos (MAE 5,44) y Gradient Boosting en el 0,8 % (MAE 4,61). El recorte mejora ligeramente las métricas y no cambia la comparación.
- **Escenario B:** sin las tres variables resumen, el error sube alrededor de 0,9 puntos con Gradient Boosting y 1,6 con Ridge. El modelo de árboles pierde menos porque recupera parte de esa información a partir de las variables originales de sueño, estrés y salud mental, con sus no linealidades.

### 3.3 ¿Dónde se producen los errores mayores?

![Real vs. predicho](resultados/figuras/07_real_vs_predicho.png)
![Residuos](resultados/figuras/08_residuos.png)
![Error por subgrupo](resultados/figuras/09_error_por_subgrupo.png)
![Distribución del error absoluto](resultados/figuras/10_distribucion_error_absoluto.png)

**Distribución del error absoluto en prueba (escenario A):**

| | Mediana | Percentil 90 | Percentil 95 | Percentil 99 | % con error > 10 puntos | % con error > 20 puntos |
|---|---|---|---|---|---|---|
| Ridge | 4,5 | 11,2 | 13,5 | 18,6 | 14,0 % | 0,65 % |
| Gradient Boosting | 3,9 | 9,5 | 11,3 | 14,8 | 8,4 % | 0,06 % |

**Patrones de error** (detalle en [`07_error_por_subgrupo.csv`](resultados/tablas/07_error_por_subgrupo.csv)):
1. **Extremos de la escala: regresión a la media.** Ambos modelos **sobrestiman** los puntajes bajos y **subestiman** los altos:
   - Puntaje real entre 0 y 20: sesgo de −4,5 (Ridge) y −3,2 (Gradient Boosting).
   - Puntaje real entre 80 y 100: sesgo de +3,4 y +2,2.
   - En estas zonas está el **mayor MAE** de Ridge: 6,2 en (0, 20] y 5,8 en (80, 100).

   Gradient Boosting reduce este problema, pero no lo elimina. Los casos exactamente en 0 o 100 tienen MAE bajo porque el recorte de las predicciones los favorece.
2. **Ridge falla más en los grupos donde la relación no es lineal o hay interacciones:** jubilados (MAE 6,9 frente a 4,4 de Gradient Boosting), depresión (6,3 frente a 4,7) y fin de semana (5,8 frente a 4,4). En cambio, Gradient Boosting tiene un error bastante **homogéneo entre subgrupos** (MAE de 4,3 a 4,9).
3. **Residuos frente a predicción:** Ridge tiene curvatura en los extremos de la predicción (sesgo de alrededor de −2 cerca de 100), señal de no linealidad no capturada. Los residuos de Gradient Boosting están centrados en todo el rango.
4. **Los 15 mayores errores** ([`08_mayores_errores.csv`](resultados/tablas/08_mayores_errores.csv)) son de unos 20–25 puntos y casi idénticos en ambos modelos. Son personas con perfiles comunes cuyo puntaje real se aleja mucho de lo esperado para su perfil. Esto apunta a **variabilidad no explicada por las variables disponibles**, no a un fallo concreto de un modelo.

Hay una muestra de 20 predicciones para revisión manual en [`09_muestra_predicciones.csv`](resultados/tablas/09_muestra_predicciones.csv), y todas las predicciones de prueba en [`10_predicciones_prueba_completas.csv`](resultados/tablas/10_predicciones_prueba_completas.csv).

### 3.4 Importancia de las variables

Se usó **importancia por permutación en el conjunto de prueba**: cuánto aumenta el MAE si se desordena al azar una variable. Es un método aplicable a ambos modelos que mide la importancia **para la predicción** de cada modelo, no efectos causales.

![Importancia por permutación (A)](resultados/figuras/11_importancia_permutacion.png)

| Rango | Escenario A: Ridge | Escenario A: Gradient Boosting | Escenario B: Gradient Boosting |
|---|---|---|---|
| 1 | sleep_quality_score (+8,6) | sleep_quality_score (+8,4) | sleep_duration_hrs (+8,4) |
| 2 | exercise_day (+1,7) | sleep_duration_hrs (+3,2) | mental_health_condition (+3,5) |
| 3 | rem_percentage (+1,4) | exercise_day (+1,9) | rem_percentage (+2,5) |
| 4 | sleep_duration_hrs (+1,3) | rem_percentage (+1,8) | stress_score (+2,3) |
| 5 | deep_sleep_percentage (+0,8) | mental_health_condition (+0,9) | exercise_day (+1,6) |
| 6 | sleep_disorder_risk (+0,7) | deep_sleep_percentage (+0,9) | wake_episodes_per_night (+1,1) |
| 7 | alcohol_units_before_bed (+0,6) | alcohol_units_before_bed (+0,7) | deep_sleep_percentage (+0,8) |
| 8 | mental_health_condition (+0,6) | stress_score (+0,6) | alcohol_units_before_bed (+0,7) |

![Importancia por permutación (B)](resultados/figuras/12_importancia_permutacion_escenarioB.png)

**Advertencias de interpretación:**
- Con predictores correlacionados, la importancia **se reparte o se desplaza**. Por ejemplo, en el escenario A el estrés parece poco importante (+0,6) porque su información ya está en `sleep_quality_score` (r = −0,64 entre ambas). Al quitar las variables resumen (escenario B), el estrés sube a +2,3 y la salud mental a +3,5.
- Coeficientes estandarizados de Ridge (escenario A, en puntos por +1 DE o respecto de la categoría de referencia; ver [`12_coeficientes_ridge.csv`](resultados/tablas/12_coeficientes_ridge.csv)):
  - `sleep_quality_score`: +11,4
  - `exercise_day`: +4,0
  - `rem_percentage`: +3,7
  - `sleep_duration_hrs`: +3,5
  - `deep_sleep_percentage`: +2,7
  - `alcohol_units_before_bed`: −2,4
  - `stress_score`: −1,8
  - `sleep_disorder_risk = Severe`: −8,4 frente a Healthy
  - `mental_health_condition = Both`: −6,0 frente a Anxiety

  Son asociaciones **condicionadas al resto de variables del modelo**, no efectos de intervención.
- Las variables sin capacidad predictiva incluyen país, estación, género, cronotipo, temperatura de la habitación, siestas y frecuencia cardiaca. Es coherente con la exploración.

---

## 4. Conclusiones

### 4.1 Hallazgos principales

1. **Variables más asociadas con el desempeño cognitivo** en este dataset:
   - **Sueño:** calidad del sueño (la más fuerte), duración (con relación no lineal y máximo alrededor de 7–8 h), porcentaje de REM y de sueño profundo, despertares nocturnos.
   - **Estrés y carga laboral:** estrés percibido, horas de trabajo, trabajo por turnos.
   - **Salud mental:** depresión, ansiedad o ambas, asociadas a puntajes más bajos.
   - **Hábitos del día:** ejercicio (positivo), alcohol antes de dormir (negativo).

   La dirección de varias de estas asociaciones coincide con la literatura revisada: sueño, REM, sueño profundo y actividad física en [1]; depresión, ansiedad y duración del sueño como predictores en [2]. Las magnitudes no son comparables porque los diseños, las poblaciones y las medidas son distintos.
2. **Mejor modelo:** **Gradient Boosting**. En el escenario principal logra MAE = 4,59 puntos, RMSE = 5,77 y R² = 0,93, frente a 5,36 / 6,84 / 0,90 de Ridge. Es mejor en ambos escenarios, comete muchos menos errores grandes (error > 20 puntos en el 0,06 % de los casos frente al 0,65 %) y su error es más homogéneo entre subgrupos. Ridge sigue siendo una referencia competitiva y más fácil de interpretar.
3. **Dependencia de variables resumen:** buena parte de la capacidad predictiva proviene de `sleep_quality_score`. Aun así, sin ella ni las otras variables derivadas el modelo mantiene un R² de 0,90.

> **Este análisis identifica asociaciones y capacidad predictiva dentro de este dataset; no demuestra que dormir más, cambiar un hábito o modificar otra variable cause un cambio en el desempeño cognitivo.**

### 4.2 Limitaciones

- **Diseño transversal y sin orden temporal:** no se sabe si el sueño, el ejercicio o el estrés se midieron antes del test cognitivo. Tampoco hay medidas repetidas por persona, a diferencia del diseño microlongitudinal de [1]. No es posible hacer inferencia causal.
- **Confusión:** las asociaciones brutas cambian, e incluso invierten el signo, al ajustar por otras variables (ocupación "Retired", latencia del sueño). Puede haber variables no medidas que expliquen parte de las relaciones, como también reconoce [2].
- **Origen y validez del dataset desconocidos:** no hay diccionario de variables ni descripción del muestreo, y los patrones observados son compatibles con datos simulados (sección 1.3). Tampoco se sabe qué mide exactamente `cognitive_performance_score` ni cómo se calculan `sleep_quality_score` y `sleep_disorder_risk`. Un R² de 0,93 es inusualmente alto para un resultado cognitivo real y no debería esperarse fuera de este dataset.
- **Variables resumen o autoinformadas:** su peso en la predicción podría no reproducirse si se miden de otra forma.
- **Censura del objetivo en 0 y 100:** ninguno de los dos modelos la trata explícitamente, y los errores sistemáticos se concentran en los extremos.
- **Sin validación externa:** a diferencia de [2] (NHANES 2017–2018) y [3] (seis cohortes externas), aquí solo hay validación interna. **Los resultados no deben generalizarse a otras poblaciones** sin evidencia adicional.
- **Uso:** el modelo **no es una herramienta clínica**. No se evaluó para diagnóstico, cribado ni decisiones individuales, y no debe usarse para ello.

### 4.3 Próximos pasos recomendados

1. **Obtener la documentación del dataset** (origen, instrumentos, definición del puntaje y de las variables derivadas) antes de cualquier interpretación sustantiva.
2. **Validación externa** en un conjunto independiente, siguiendo la lógica de [2] y [3].
3. **Validación cruzada repetida o anidada** (por ejemplo, 5 pliegues × 10 repeticiones, como en [3]) para cuantificar mejor la incertidumbre. Aquí la variabilidad entre pliegues fue muy baja, así que el beneficio esperado es pequeño.
4. **Controles negativos** con variables barajadas (los conjuntos `_Shuffle` de [3]), para confirmar que la señal no es un artefacto.
5. **Modelos que respeten la censura** (por ejemplo, regresión Tobit, o predicción del puntaje con un enlace logístico sobre [0, 100]) y añadir términos no lineales al modelo lineal (*splines* para la duración del sueño), para una comparación más justa.
6. **Explicaciones locales con SHAP**, como en [2] y [3], para estudiar interacciones (por ejemplo, sueño × estrés).
7. Si el objetivo fuera **causal**, plantear un DAG y un conjunto de ajuste explícito, como en [1], y preferir datos longitudinales.

---

## 5. Reproducibilidad

- **Entorno:** Python 3.12. Versiones exactas en [`requirements.txt`](requirements.txt).
- **Semilla:** 42 en la división, la validación cruzada, la búsqueda de hiperparámetros, la permutación y el bootstrap.
- **Ejecución** (desde la carpeta `Proyecto`, en PowerShell):

```powershell
python -m venv Proyecto_GM\.venv
Proyecto_GM\.venv\Scripts\python.exe -m pip install -r Proyecto_GM\requirements.txt
Proyecto_GM\.venv\Scripts\python.exe Proyecto_GM\analisis_sueno_cognicion.py
```

- **Salidas:** 12 figuras en `resultados/figuras/`, 12 tablas CSV en `resultados/tablas/` y todos los números de este informe en `resultados/resultados.json`. El script se ejecutó dos veces con resultados idénticos.
- **Estructura del código** ([`analisis_sueno_cognicion.py`](analisis_sueno_cognicion.py)), en secciones numeradas:
  1. Inspección
  2. Revisión de fuga
  3. División
  4. Exploración (solo con entrenamiento)
  5. Modelos y evaluación
  6. Análisis de errores
  7. Importancia de variables

---

## Bibliografía

[1] Bloomberg, M., Brocklebank, L., Doherty, A., Hamer, M. y Steptoe, A. (2024). Associations of accelerometer-measured physical activity, sedentary behaviour, and sleep with next-day cognitive performance in older adults: a micro-longitudinal study. *International Journal of Behavioral Nutrition and Physical Activity*, 21, 133. https://doi.org/10.1186/s12966-024-01683-7 (archivo: `Sources/12966_2024_Article_1683.pdf`)

[2] Song, Y., Sun, Y., Weng, Q. y Yi, L. (2024). Using machine learning model for predicting risk of memory decline: A cross sectional study. *Heliyon*, 10, e39575. https://doi.org/10.1016/j.heliyon.2024.e39575 (archivo: `Sources/main.pdf`)

[3] Bi, H. y ENIGMA-Sleep Working Group. *ENIGMA-Sleep cognitive performance prediction: analysis code* [software, licencia MIT]. https://github.com/harveybi/ENIGMA-Sleep-Cognitive-Performance (copia local: `Sources/Codigo_Base`). Manuscrito asociado: "Prediction of cognitive performance by demographics, sleep, and brain morphometry: machine learning findings from ENIGMA-Sleep Working Group" (en revisión; no incluido en las fuentes).
