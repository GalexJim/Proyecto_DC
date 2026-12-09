"""
Análisis predictivo de `cognitive_performance_score` a partir de variables de sueño,
estrés, salud y hábitos diarios (sleep_health_dataset.csv).

Uso (desde la carpeta Proyecto):
    Proyecto_GM\\.venv\\Scripts\\python.exe Proyecto_GM\\analisis_sueno_cognicion.py

Genera:
    Proyecto_GM/resultados/tablas/*.csv
    Proyecto_GM/resultados/figuras/*.png
    Proyecto_GM/resultados/resultados.json

Todas las decisiones aleatorias usan SEMILLA = 42 (misma semilla que el código base
ENIGMA-Sleep incluido en Sources/Codigo_Base).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (KFold, RandomizedSearchCV, cross_val_score,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------------------
SEMILLA = 42
RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ.parent / "Dataset" / "sleep_health_dataset.csv"
OUT = RAIZ / "resultados"
FIG = OUT / "figuras"
TAB = OUT / "tablas"
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

OBJETIVO = "cognitive_performance_score"
ID = "person_id"
LIM_INF, LIM_SUP = 0.0, 100.0  # rango válido del puntaje

# Variables "resumen" o derivadas (ver sección 2): se excluyen en el escenario de sensibilidad
VARS_RESUMEN = ["sleep_quality_score", "sleep_disorder_risk", "felt_rested"]

# Paleta (paleta de referencia validada de la guía de visualización usada)
AZUL, NARANJA, GRIS = "#257de0", "#f47230", "#9c9c9c"
TINTA, TINTA2, REJILLA = "#191919", "#666666", "#e7e7e7"
COLOR_MODELO = {"Ridge (lineal)": AZUL, "Gradient Boosting (árboles)": NARANJA}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TINTA2, "axes.titlecolor": TINTA,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True,
    "grid.color": REJILLA, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "font.size": 10,
})

resultados: dict = {"semilla": SEMILLA}


def guardar(fig, nombre):
    fig.savefig(FIG / f"{nombre}.png")
    plt.close(fig)


def metricas(y, p):
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": r2_score(y, p),
    }


# --------------------------------------------------------------------------------------
# 1. Carga e inspección
# --------------------------------------------------------------------------------------
df = pd.read_csv(DATOS)
print("Dimensiones:", df.shape)

numericas = [c for c in df.select_dtypes("number").columns if c not in (ID, OBJETIVO)]
categoricas = [c for c in df.columns if c not in numericas + [ID, OBJETIVO]]
binarias = [c for c in numericas if set(df[c].unique()) <= {0, 1}]
continuas = [c for c in numericas if c not in binarias]

insp = pd.DataFrame({
    "tipo_pandas": df.dtypes.astype(str),
    "rol": ["identificador" if c == ID else "objetivo" if c == OBJETIVO
            else "categórica" if c in categoricas else "binaria (0/1)" if c in binarias
            else "numérica" for c in df.columns],
    "faltantes": df.isna().sum(),
    "valores_unicos": df.nunique(),
})
desc = df.describe().T
insp = insp.join(desc[["mean", "std", "min", "max"]].round(2))

# Atípicos: regla 1,5·RIC (solo descriptiva) y acumulación en los límites del rango
q1, q3 = df[continuas + [OBJETIVO]].quantile(.25), df[continuas + [OBJETIVO]].quantile(.75)
ric = q3 - q1
atip = ((df[continuas + [OBJETIVO]] < q1 - 1.5 * ric) | (df[continuas + [OBJETIVO]] > q3 + 1.5 * ric)).sum()
insp["atipicos_RIC"] = atip
insp["n_en_minimo"] = [(df[c] == df[c].min()).sum() if c in continuas + [OBJETIVO] else np.nan for c in df.columns]
insp["n_en_maximo"] = [(df[c] == df[c].max()).sum() if c in continuas + [OBJETIVO] else np.nan for c in df.columns]
insp.index.name = "variable"
insp.to_csv(TAB / "01_inspeccion_variables.csv", encoding="utf-8-sig")

resultados["inspeccion"] = {
    "filas": int(df.shape[0]), "columnas": int(df.shape[1]),
    "faltantes_totales": int(df.isna().sum().sum()),
    "duplicados_filas": int(df.duplicated().sum()),
    "duplicados_sin_id": int(df.drop(columns=ID).duplicated().sum()),
    "id_unico": bool(df[ID].is_unique),
    "numericas": numericas, "categoricas": categoricas, "binarias": binarias,
    "objetivo_en_0": int((df[OBJETIVO] == 0).sum()),
    "objetivo_en_100": int((df[OBJETIVO] == 100).sum()),
}
frec = {c: df[c].value_counts().to_dict() for c in categoricas}
resultados["frecuencias_categoricas"] = frec

# --------------------------------------------------------------------------------------
# 2. Revisión de fuga de información / variables derivadas
# --------------------------------------------------------------------------------------
# (a) ¿Alguna variable categórica/binaria es una función del objetivo?
#     Se compara cuánto se predice cada candidata con y sin el objetivo como predictor.
cv3 = KFold(3, shuffle=True, random_state=SEMILLA)
fuga = []
X_num = df[numericas]
for cand in ["sleep_disorder_risk", "felt_rested"]:
    feats = [c for c in numericas if c != cand]
    arbol = DecisionTreeClassifier(max_depth=6, random_state=SEMILLA)
    sin = cross_val_score(arbol, df[feats], df[cand].astype(str), cv=cv3).mean()
    con = cross_val_score(arbol, df[feats + [OBJETIVO]], df[cand].astype(str), cv=cv3).mean()
    imp = pd.Series(arbol.fit(df[feats], df[cand].astype(str)).feature_importances_, feats).nlargest(3)
    fuga.append({"variable": cand, "exactitud_sin_objetivo": sin, "exactitud_con_objetivo": con,
                 "principales_determinantes": ", ".join(f"{k} ({v:.2f})" for k, v in imp.items())})
# (b) ¿Es sleep_quality_score un resumen de otras variables?
Xq = pd.get_dummies(df.drop(columns=[ID, OBJETIVO, "sleep_quality_score"]), drop_first=True).astype(float)
r2_q = cross_val_score(HistGradientBoostingRegressor(random_state=SEMILLA), Xq, df["sleep_quality_score"],
                       cv=cv3, scoring="r2").mean()
fuga.append({"variable": "sleep_quality_score", "exactitud_sin_objetivo": np.nan,
             "exactitud_con_objetivo": np.nan,
             "principales_determinantes": f"R² al predecirla con el resto de predictores = {r2_q:.3f}"})
fuga = pd.DataFrame(fuga)
fuga.to_csv(TAB / "02_revision_fuga.csv", index=False, encoding="utf-8-sig")
resultados["fuga"] = fuga.to_dict(orient="records")
print(fuga)

# --------------------------------------------------------------------------------------
# 3. División entrenamiento / prueba (80/20, estratificada por quintiles del objetivo)
# --------------------------------------------------------------------------------------
X = df.drop(columns=[ID, OBJETIVO])
y = df[OBJETIVO]
estratos = pd.qcut(y, 5, labels=False, duplicates="drop")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEMILLA, stratify=estratos)
resultados["division"] = {"n_train": len(X_tr), "n_test": len(X_te),
                          "media_train": y_tr.mean(), "media_test": y_te.mean(),
                          "sd_train": y_tr.std(), "sd_test": y_te.std()}
print("Entrenamiento:", X_tr.shape, "Prueba:", X_te.shape)

# --------------------------------------------------------------------------------------
# 4. Exploración (SOLO conjunto de entrenamiento)
# --------------------------------------------------------------------------------------
tr = X_tr.assign(**{OBJETIVO: y_tr})

# 4.1 Distribución del objetivo
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(y_tr, bins=50, color=AZUL, edgecolor="white", linewidth=0.5)
ax.axvline(y_tr.mean(), color=TINTA, lw=1.2, ls="--")
ax.axvline(y_tr.median(), color=TINTA2, lw=1.2, ls=":")
ax.text(y_tr.mean() - 1, ax.get_ylim()[1] * .92, f"media {y_tr.mean():.1f}", ha="right", color=TINTA)
ax.text(y_tr.median() + 1, ax.get_ylim()[1] * .92, f"mediana {y_tr.median():.1f}", ha="left", color=TINTA2)
ax.set(title="Distribución de cognitive_performance_score (entrenamiento)",
       xlabel="Puntaje de desempeño cognitivo (0–100)", ylabel="Número de personas")
guardar(fig, "01_distribucion_objetivo")
resultados["objetivo_train"] = {
    "media": y_tr.mean(), "mediana": y_tr.median(), "sd": y_tr.std(), "asimetria": y_tr.skew(),
    "p05": y_tr.quantile(.05), "p25": y_tr.quantile(.25), "p75": y_tr.quantile(.75), "p95": y_tr.quantile(.95),
    "pct_en_0": (y_tr == 0).mean() * 100, "pct_en_100": (y_tr == 100).mean() * 100}

# 4.2 Correlaciones de las numéricas con el objetivo
corr = pd.DataFrame({
    "pearson": tr[numericas].corrwith(tr[OBJETIVO]),
    "spearman": tr[numericas].corrwith(tr[OBJETIVO], method="spearman"),
}).sort_values("pearson")
corr.to_csv(TAB / "03_correlaciones_objetivo.csv", encoding="utf-8-sig")
resultados["correlaciones"] = corr.round(3).to_dict(orient="index")

fig, ax = plt.subplots(figsize=(7, 7.5))
colores = [AZUL if v > 0 else NARANJA for v in corr["pearson"]]
ax.barh(corr.index, corr["pearson"], color=colores, height=0.7)
for i, v in enumerate(corr["pearson"]):
    if abs(v) >= 0.2:
        ax.text(v + (0.01 if v > 0 else -0.01), i, f"{v:.2f}", va="center",
                ha="left" if v > 0 else "right", fontsize=8, color=TINTA)
ax.axvline(0, color="#c2c2c2", lw=1)
ax.set(title="Correlación de Pearson con el puntaje cognitivo",
       xlabel="r (azul = positiva, naranja = negativa)", xlim=(-1, 1))
ax.grid(axis="y", visible=False)
guardar(fig, "02_correlaciones_objetivo")

# 4.3 Relaciones bivariadas con las numéricas más asociadas (hexbin + media por tramo)
top_num = corr["pearson"].abs().drop(binarias, errors="ignore").nlargest(6).index.tolist()
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
for ax, c in zip(axes.ravel(), top_num):
    ax.hexbin(tr[c], tr[OBJETIVO], gridsize=35, cmap="Blues", mincnt=1, linewidths=0)
    tramos = pd.qcut(tr[c], 15, duplicates="drop")
    m = tr.groupby(tramos, observed=True).agg(x=(c, "mean"), y=(OBJETIVO, "mean"))
    ax.plot(m.x, m.y, color=NARANJA, lw=2, marker="o", ms=4)
    ax.set(title=c, xlabel=c, ylabel="Puntaje cognitivo")
    ax.grid(False)
fig.suptitle("Variables numéricas más asociadas (densidad en azul; media por tramo en naranja)",
             fontweight="bold", color=TINTA)
fig.tight_layout()
guardar(fig, "03_relaciones_numericas")

# 4.4 Variables categóricas y binarias
cat_plot = categoricas + ["exercise_day", "shift_work", "sleep_aid_used"]
resumen_cat = []
for c in cat_plot:
    g = tr.groupby(c)[OBJETIVO].agg(["count", "mean", "median", "std"])
    g["eta2_aprox"] = np.nan
    # Proporción de varianza explicada por la variable (eta cuadrado, entre grupos / total)
    ss_b = (g["count"] * (g["mean"] - tr[OBJETIVO].mean()) ** 2).sum()
    ss_t = ((tr[OBJETIVO] - tr[OBJETIVO].mean()) ** 2).sum()
    for k, row in g.iterrows():
        resumen_cat.append({"variable": c, "nivel": k, "n": int(row["count"]), "media": row["mean"],
                            "mediana": row["median"], "sd": row["std"], "eta2_variable": ss_b / ss_t})
resumen_cat = pd.DataFrame(resumen_cat)
resumen_cat.to_csv(TAB / "04_objetivo_por_categoria.csv", index=False, encoding="utf-8-sig")
eta = resumen_cat.groupby("variable")["eta2_variable"].first().sort_values(ascending=False)
resultados["eta2_categoricas"] = eta.round(4).to_dict()

orden_riesgo = ["Healthy", "Mild", "Moderate", "Severe"]
paneles = [("sleep_disorder_risk", orden_riesgo), ("mental_health_condition", None),
           ("occupation", None), ("day_type", None), ("exercise_day", None), ("country", None)]
fig, axes = plt.subplots(3, 2, figsize=(13, 13))
for ax, (c, orden) in zip(axes.ravel(), paneles):
    if orden is None:
        orden = tr.groupby(c)[OBJETIVO].median().sort_values().index.tolist()
    sns.boxplot(data=tr, y=c, x=OBJETIVO, order=orden, ax=ax, color="#b6d5f8",
                fliersize=0, linewidth=0.8, width=0.6, orient="h",
                medianprops={"color": AZUL, "linewidth": 2})
    ax.set(title=f"{c}  (η² = {eta[c]:.3f})", xlabel="Puntaje cognitivo", ylabel="")
fig.suptitle("Puntaje cognitivo según variables categóricas (entrenamiento)", fontweight="bold", color=TINTA)
fig.tight_layout()
guardar(fig, "04_relaciones_categoricas")

# 4.5 Multicolinealidad entre predictores numéricos
fig, ax = plt.subplots(figsize=(11, 9))
cm = tr[numericas + [OBJETIVO]].corr()
sns.heatmap(cm, cmap=sns.diverging_palette(25, 250, s=85, l=55, as_cmap=True), center=0, vmin=-1, vmax=1,
            ax=ax, linewidths=0.4, linecolor="white", cbar_kws={"label": "r de Pearson"})
ax.set_title("Correlaciones entre variables numéricas (entrenamiento)")
guardar(fig, "05_matriz_correlaciones")
pares = (cm.where(np.triu(np.ones(cm.shape, dtype=bool), 1)).stack().rename("r").reset_index()
         .assign(abs_r=lambda d: d.r.abs()).query(f"level_0 != '{OBJETIVO}' and level_1 != '{OBJETIVO}'")
         .nlargest(8, "abs_r"))
resultados["pares_predictores_mas_correlacionados"] = pares[["level_0", "level_1", "r"]].round(3).values.tolist()

# --------------------------------------------------------------------------------------
# 5. Modelos
# --------------------------------------------------------------------------------------
def preproc_lineal(num, cat):
    # Estandarización (z-score) de numéricas + one-hot de categóricas; se ajusta SOLO con train
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat),
    ])


def preproc_arbol(num, cat):
    # Los árboles no requieren escalar; las categóricas se codifican como enteros y se declaran
    # categóricas para que el gradient boosting las trate de forma nativa
    return ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
    ], verbose_feature_names_out=False)


def construir_modelos(num, cat):
    ridge = Pipeline([("prep", preproc_lineal(num, cat)),
                      ("modelo", RidgeCV(alphas=np.logspace(-5, 5, 11)))])  # rejilla del código base
    hgb = Pipeline([("prep", preproc_arbol(num, cat)),
                    ("modelo", HistGradientBoostingRegressor(
                        categorical_features=list(range(len(num), len(num) + len(cat))),
                        random_state=SEMILLA, early_stopping=False))])
    dummy = Pipeline([("prep", preproc_lineal(num, cat)), ("modelo", DummyRegressor(strategy="mean"))])
    return dummy, ridge, hgb


cv5 = KFold(5, shuffle=True, random_state=SEMILLA)
escenarios = {
    "A_completo": [c for c in X.columns],
    "B_sin_resumen": [c for c in X.columns if c not in VARS_RESUMEN],
}
filas_metricas, filas_cv = [], []
predicciones = {}
modelos_finales = {}

for esc, cols in escenarios.items():
    num = [c for c in cols if c in numericas]
    cat = [c for c in cols if c in categoricas]
    dummy, ridge, hgb = construir_modelos(num, cat)

    # Ajuste de hiperparámetros del gradient boosting: búsqueda aleatoria con CV 5 pliegues en train
    espacio = {
        "modelo__learning_rate": loguniform(0.02, 0.2),
        "modelo__max_iter": randint(200, 800),
        "modelo__max_leaf_nodes": randint(15, 63),
        "modelo__min_samples_leaf": randint(20, 200),
        "modelo__l2_regularization": uniform(0, 1),
    }
    busqueda = RandomizedSearchCV(hgb, espacio, n_iter=15, cv=cv5, scoring="neg_mean_absolute_error",
                                  random_state=SEMILLA, n_jobs=-1, refit=True)
    busqueda.fit(X_tr[cols], y_tr)
    hgb = busqueda.best_estimator_
    resultados.setdefault("hiperparametros_hgb", {})[esc] = {
        k.replace("modelo__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v))
        for k, v in busqueda.best_params_.items()}

    ridge.fit(X_tr[cols], y_tr)
    dummy.fit(X_tr[cols], y_tr)
    resultados.setdefault("alpha_ridge", {})[esc] = float(ridge.named_steps["modelo"].alpha_)

    nombres = {"Línea base (media)": dummy, "Ridge (lineal)": ridge, "Gradient Boosting (árboles)": hgb}
    for nombre, mod in nombres.items():
        # Validación cruzada 5 pliegues en entrenamiento (estabilidad del rendimiento)
        cvr = cross_validate(mod, X_tr[cols], y_tr, cv=cv5, n_jobs=-1,
                             scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"])
        filas_cv.append({"escenario": esc, "modelo": nombre,
                         "MAE_cv_media": -cvr["test_neg_mean_absolute_error"].mean(),
                         "MAE_cv_sd": cvr["test_neg_mean_absolute_error"].std(),
                         "RMSE_cv_media": -cvr["test_neg_root_mean_squared_error"].mean(),
                         "RMSE_cv_sd": cvr["test_neg_root_mean_squared_error"].std(),
                         "R2_cv_media": cvr["test_r2"].mean()})
        # Evaluación en prueba. Las predicciones se recortan a [0, 100], el rango conocido del puntaje
        p_bruta = mod.predict(X_te[cols])
        p = np.clip(p_bruta, LIM_INF, LIM_SUP)
        m = metricas(y_te, p)
        m_b = metricas(y_te, p_bruta)
        filas_metricas.append({"escenario": esc, "modelo": nombre, **m,
                               "MAE_sin_recorte": m_b["MAE"], "RMSE_sin_recorte": m_b["RMSE"],
                               "pct_pred_fuera_0_100": float(((p_bruta < 0) | (p_bruta > 100)).mean() * 100)})
        predicciones[(esc, nombre)] = p
        modelos_finales[(esc, nombre)] = mod
    print(esc, "listo")

tabla_metricas = pd.DataFrame(filas_metricas)
tabla_cv = pd.DataFrame(filas_cv)
tabla_metricas.round(3).to_csv(TAB / "05_metricas_prueba.csv", index=False, encoding="utf-8-sig")
tabla_cv.round(3).to_csv(TAB / "06_metricas_validacion_cruzada.csv", index=False, encoding="utf-8-sig")
resultados["metricas_prueba"] = tabla_metricas.round(4).to_dict(orient="records")
resultados["metricas_cv"] = tabla_cv.round(4).to_dict(orient="records")
print(tabla_metricas.round(3))
print(tabla_cv.round(3))

# Intervalo bootstrap (pareado) para la diferencia de MAE entre los dos modelos en prueba
rng = np.random.default_rng(SEMILLA)
yv = y_te.to_numpy()
for esc in escenarios:
    e_r = np.abs(yv - predicciones[(esc, "Ridge (lineal)")])
    e_g = np.abs(yv - predicciones[(esc, "Gradient Boosting (árboles)")])
    difs = [(e_r[i] - e_g[i]).mean() for i in (rng.integers(0, len(yv), len(yv)) for _ in range(1000))]
    resultados.setdefault("bootstrap_dif_MAE_ridge_menos_hgb", {})[esc] = {
        "estimacion": float((e_r - e_g).mean()), "ic95_inf": float(np.percentile(difs, 2.5)),
        "ic95_sup": float(np.percentile(difs, 97.5))}

# --------------------------------------------------------------------------------------
# 6. Análisis de errores (escenario principal A)
# --------------------------------------------------------------------------------------
ESC = "A_completo"
MODS = ["Ridge (lineal)", "Gradient Boosting (árboles)"]
err = X_te.copy()
err["real"] = y_te.values
for mname in MODS:
    err[f"pred_{mname}"] = predicciones[(ESC, mname)]
    err[f"abs_{mname}"] = (err["real"] - err[f"pred_{mname}"]).abs()

# 6.1 Gráfico de métricas
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, esc in zip(axes, escenarios):
    t = tabla_metricas[tabla_metricas.escenario == esc].set_index("modelo")
    xs = np.arange(2)
    for j, (mname, col) in enumerate([("Línea base (media)", GRIS), (MODS[0], AZUL), (MODS[1], NARANJA)]):
        vals = t.loc[mname, ["MAE", "RMSE"]].values
        bars = ax.bar(xs + (j - 1) * 0.26, vals, width=0.24, color=col, label=mname)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", fontsize=8, color=TINTA)
    ax.set_xticks(xs, ["MAE", "RMSE"])
    ax.set_title("Escenario A: todos los predictores" if esc == "A_completo"
                 else "Escenario B: sin variables resumen")
    ax.set_ylabel("Error (puntos del puntaje 0–100)")
    ax.grid(axis="x", visible=False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Error en el conjunto de prueba (menor es mejor)", fontweight="bold", color=TINTA)
fig.tight_layout()
guardar(fig, "06_metricas_prueba")

# 6.2 Real vs predicho
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
for ax, mname in zip(axes, MODS):
    ax.hexbin(err["real"], err[f"pred_{mname}"], gridsize=50, cmap="Blues", mincnt=1, bins="log", linewidths=0)
    ax.plot([0, 100], [0, 100], color=TINTA, lw=1, ls="--")
    mm = metricas(err["real"], err[f"pred_{mname}"])
    ax.text(2, 95, f"MAE {mm['MAE']:.2f}  ·  RMSE {mm['RMSE']:.2f}  ·  R² {mm['R2']:.3f}",
            fontsize=9, color=TINTA, va="top")
    ax.set(title=mname, xlabel="Puntaje real", ylabel="Puntaje predicho", xlim=(-2, 102), ylim=(-2, 102))
fig.suptitle("Real vs. predicho en prueba (escenario A; línea = predicción perfecta)",
             fontweight="bold", color=TINTA)
fig.tight_layout()
guardar(fig, "07_real_vs_predicho")

# 6.3 Residuos vs predicho
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, mname in zip(axes, MODS):
    res = err["real"] - err[f"pred_{mname}"]
    ax.hexbin(err[f"pred_{mname}"], res, gridsize=50, cmap="Blues", mincnt=1, bins="log", linewidths=0)
    ax.axhline(0, color=TINTA, lw=1, ls="--")
    tramos = pd.qcut(err[f"pred_{mname}"], 20, duplicates="drop")
    m = pd.DataFrame({"x": err[f"pred_{mname}"], "r": res}).groupby(tramos, observed=True).mean()
    ax.plot(m.x, m.r, color=NARANJA, lw=2, marker="o", ms=4)
    ax.set(title=mname, xlabel="Puntaje predicho", ylabel="Residuo (real − predicho)")
fig.suptitle("Residuos en prueba (naranja = residuo medio por tramo de predicción)",
             fontweight="bold", color=TINTA)
fig.tight_layout()
guardar(fig, "08_residuos")

# 6.4 Error por tramo del puntaje real y por subgrupos
cortes = [-0.1, 0.0, 20, 40, 60, 80, 99.9, 100]
etiquetas = ["=0", "(0,20]", "(20,40]", "(40,60]", "(60,80]", "(80,100)", "=100"]
err["tramo_real"] = pd.cut(err["real"], cortes, labels=etiquetas)
filas = []
for var in ["tramo_real", "sleep_disorder_risk", "mental_health_condition", "day_type", "occupation"]:
    for nivel, g in err.groupby(var, observed=True):
        fila = {"variable": var, "nivel": nivel, "n": len(g)}
        for mname in MODS:
            fila[f"MAE_{mname}"] = g[f"abs_{mname}"].mean()
            fila[f"sesgo_{mname}"] = (g["real"] - g[f"pred_{mname}"]).mean()
        filas.append(fila)
err_sub = pd.DataFrame(filas)
err_sub.round(3).to_csv(TAB / "07_error_por_subgrupo.csv", index=False, encoding="utf-8-sig")
resultados["error_por_subgrupo"] = err_sub.round(3).to_dict(orient="records")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [7, 4]})
for ax, var in zip(axes, ["tramo_real", "sleep_disorder_risk"]):
    t = err_sub[err_sub.variable == var]
    xs = np.arange(len(t))
    for j, mname in enumerate(MODS):
        ax.bar(xs + (j - 0.5) * 0.38, t[f"MAE_{mname}"], width=0.36, color=COLOR_MODELO[mname], label=mname)
    ax.set_xticks(xs, [f"{a}\nn={n}" for a, n in zip(t.nivel, t.n)], fontsize=8)
    ax.set(ylabel="MAE (puntos)", title="MAE por tramo del puntaje real" if var == "tramo_real"
           else "MAE por riesgo de trastorno del sueño")
    ax.grid(axis="x", visible=False)
axes[0].legend(loc="upper center")
fig.tight_layout()
guardar(fig, "09_error_por_subgrupo")

# 6.5 Distribución del error absoluto
fig, ax = plt.subplots(figsize=(8, 4))
bins = np.linspace(0, 40, 81)
for mname in MODS:
    ax.hist(err[f"abs_{mname}"], bins=bins, histtype="step", lw=2, color=COLOR_MODELO[mname], label=mname)
ax.set(title="Distribución del error absoluto en prueba (escenario A)",
       xlabel="|real − predicho| (puntos)", ylabel="Número de personas")
ax.legend()
guardar(fig, "10_distribucion_error_absoluto")
cuantiles_err = {mname: err[f"abs_{mname}"].quantile([.5, .9, .95, .99]).round(2).tolist() for mname in MODS}
resultados["cuantiles_error_abs_p50_p90_p95_p99"] = cuantiles_err
resultados["pct_error_mayor_10"] = {m: float((err[f"abs_{m}"] > 10).mean() * 100) for m in MODS}
resultados["pct_error_mayor_20"] = {m: float((err[f"abs_{m}"] > 20).mean() * 100) for m in MODS}

# 6.6 Mayores errores individuales del mejor modelo y muestra de predicciones
mejor = tabla_metricas[(tabla_metricas.escenario == ESC) & tabla_metricas.modelo.isin(MODS)] \
    .sort_values("MAE").iloc[0]["modelo"]
resultados["mejor_modelo_A"] = mejor
cols_vista = ["real", f"pred_{MODS[0]}", f"pred_{MODS[1]}", "sleep_quality_score", "sleep_duration_hrs",
              "stress_score", "sleep_disorder_risk", "mental_health_condition", "occupation", "day_type",
              "exercise_day"]
err.nlargest(15, f"abs_{mejor}")[cols_vista].round(2).to_csv(TAB / "08_mayores_errores.csv", encoding="utf-8-sig")
err[cols_vista].sample(20, random_state=SEMILLA).round(2).to_csv(TAB / "09_muestra_predicciones.csv", encoding="utf-8-sig")
err[["real", f"pred_{MODS[0]}", f"pred_{MODS[1]}"]].round(3).to_csv(TAB / "10_predicciones_prueba_completas.csv", encoding="utf-8-sig")

# --------------------------------------------------------------------------------------
# 7. Importancia de variables (permutación en prueba) y coeficientes del modelo lineal
# --------------------------------------------------------------------------------------
imp_filas = []
for esc in escenarios:
    cols = escenarios[esc]
    for mname in MODS:
        pi = permutation_importance(modelos_finales[(esc, mname)], X_te[cols], y_te, n_repeats=5,
                                    random_state=SEMILLA, scoring="neg_mean_absolute_error", n_jobs=-1)
        for c, mu, sd in zip(cols, pi.importances_mean, pi.importances_std):
            imp_filas.append({"escenario": esc, "modelo": mname, "variable": c,
                              "aumento_MAE": mu, "sd": sd})
imp = pd.DataFrame(imp_filas)
imp.round(4).to_csv(TAB / "11_importancia_permutacion.csv", index=False, encoding="utf-8-sig")
for esc in escenarios:
    for mname in MODS:
        top = imp[(imp.escenario == esc) & (imp.modelo == mname)].nlargest(10, "aumento_MAE")
        resultados.setdefault("importancia_top10", {}).setdefault(esc, {})[mname] = \
            top[["variable", "aumento_MAE"]].round(3).values.tolist()

fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=False)
for ax, mname in zip(axes, MODS):
    t = imp[(imp.escenario == ESC) & (imp.modelo == mname)].nlargest(12, "aumento_MAE").iloc[::-1]
    ax.barh(t.variable, t.aumento_MAE, xerr=t.sd, color=COLOR_MODELO[mname], height=0.65,
            error_kw={"ecolor": TINTA2, "lw": 1})
    ax.set(title=mname, xlabel="Aumento del MAE al permutar la variable (puntos)")
    ax.grid(axis="y", visible=False)
fig.suptitle("Importancia por permutación en prueba (escenario A; 12 principales)",
             fontweight="bold", color=TINTA)
fig.tight_layout()
guardar(fig, "11_importancia_permutacion")

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, mname in zip(axes, MODS):
    t = imp[(imp.escenario == "B_sin_resumen") & (imp.modelo == mname)].nlargest(12, "aumento_MAE").iloc[::-1]
    ax.barh(t.variable, t.aumento_MAE, xerr=t.sd, color=COLOR_MODELO[mname], height=0.65,
            error_kw={"ecolor": TINTA2, "lw": 1})
    ax.set(title=mname, xlabel="Aumento del MAE al permutar la variable (puntos)")
    ax.grid(axis="y", visible=False)
fig.suptitle("Importancia por permutación en prueba (escenario B, sin variables resumen)",
             fontweight="bold", color=TINTA)
fig.tight_layout()
guardar(fig, "12_importancia_permutacion_escenarioB")

# Coeficientes estandarizados del Ridge (escenario A): cambio en puntos por +1 DE (numéricas)
# o respecto a la categoría de referencia (categóricas)
ridge_A = modelos_finales[(ESC, "Ridge (lineal)")]
nombres_coef = ridge_A.named_steps["prep"].get_feature_names_out()
coef = pd.Series(ridge_A.named_steps["modelo"].coef_, nombres_coef).sort_values()
coef.rename("coeficiente").round(3).to_csv(TAB / "12_coeficientes_ridge.csv", encoding="utf-8-sig")
resultados["coef_ridge_extremos"] = pd.concat([coef.head(8), coef.tail(8)]).round(3).to_dict()
cats_ref = {c: sorted(df[c].unique())[0] for c in categoricas}
resultados["categorias_referencia"] = cats_ref

with open(OUT / "resultados.json", "w", encoding="utf-8") as fh:
    json.dump(resultados, fh, ensure_ascii=False, indent=2, default=float)
print("Mejor modelo (escenario A):", mejor)
print("Terminado. Resultados en", OUT)
