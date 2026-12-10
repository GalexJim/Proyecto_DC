"""
Entrenamiento y exportación del emulador clínico (Escenario B adaptado a consulta médica real).

Entrena y guarda dos variantes basadas en el Escenario B (sin variables resumen como
`sleep_quality_score`, `sleep_disorder_risk` ni `felt_rested`):
  1. `consulta_estandar` (20 variables): únicamente datos que un médico recoge de forma
     habitual en consulta (anamnesis, signos vitales, historia clínica y hábitos reportados).
  2. `consulta_wearable` (22 variables, opcional): añade `rem_percentage` y
     `deep_sleep_percentage` cuando el paciente aporta datos de polisomnografía o wearable.

Uso (desde la carpeta Proyecto):
    Proyecto_GM\\.venv\\Scripts\\python.exe Proyecto_GM\\emulador\\entrenar_emulador.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SEMILLA = 42
RAIZ_EMULADOR = Path(__file__).resolve().parent
RAIZ_PROYECTO = RAIZ_EMULADOR.parent.parent
DATOS = RAIZ_PROYECTO / "Dataset" / "sleep_health_dataset.csv"
DIR_MODELOS = RAIZ_EMULADOR / "modelos"
DIR_MODELOS.mkdir(parents=True, exist_ok=True)

OBJETIVO = "cognitive_performance_score"
LIM_INF, LIM_SUP = 0.0, 100.0

# Variables de una consulta médica estándar (Escenario B sin métricas PSG/wearable ni contexto ambiental)
VARS_CONSULTA_ESTANDAR = [
    # Demografía y signos vitales
    "age",
    "gender",
    "bmi",
    "heart_rate_resting_bpm",
    "occupation",
    # Historia clínica y salud mental
    "mental_health_condition",
    "stress_score",
    "sleep_aid_used",
    # Anamnesis de sueño
    "sleep_duration_hrs",
    "wake_episodes_per_night",
    "sleep_latency_mins",
    "nap_duration_mins",
    "weekend_sleep_diff_hrs",
    "chronotype",
    # Estilo de vida y carga laboral
    "exercise_day",
    "alcohol_units_before_bed",
    "caffeine_mg_before_bed",
    "screen_time_before_bed_mins",
    "shift_work",
    "work_hours_that_day",
]

VARS_WEARABLE_EXTRA = ["rem_percentage", "deep_sleep_percentage"]
VARS_CONSULTA_WEARABLE = VARS_CONSULTA_ESTANDAR + VARS_WEARABLE_EXTRA

# Variables excluidas deliberadamente respecto al dataset original
VARS_EXCLUIDAS = {
    "resumen_escenario_B": ["sleep_quality_score", "sleep_disorder_risk", "felt_rested"],
    "no_disponibles_en_consulta_estandar": ["rem_percentage", "deep_sleep_percentage", "steps_that_day"],
    "contexto_no_clinico": ["room_temperature_celsius", "country", "season", "day_type"],
}

# Hiperparámetros óptimos obtenidos en el proyecto base (Proyecto_GM)
HGB_PARAMS = {
    "learning_rate": 0.02864339657822303,
    "max_iter": 530,
    "max_leaf_nodes": 25,
    "min_samples_leaf": 107,
    "l2_regularization": 0.15601864044243652,
    "random_state": SEMILLA,
    "early_stopping": False,
}


def construir_pipeline(df: pd.DataFrame, cols: list[str]) -> Pipeline:
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in cols if c not in num]
    prep = ColumnTransformer(
        [
            ("num", "passthrough", num),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat,
            ),
        ],
        verbose_feature_names_out=False,
    )
    modelo = HistGradientBoostingRegressor(
        categorical_features=list(range(len(num), len(num) + len(cat))),
        **HGB_PARAMS,
    )
    return Pipeline([("prep", prep), ("modelo", modelo)])


def evaluar_y_guardar(
    nombre: str,
    cols: list[str],
    df: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y_tr: pd.Series,
    y_te: pd.Series,
) -> dict:
    pipe = construir_pipeline(df, cols)
    cv5 = KFold(5, shuffle=True, random_state=SEMILLA)

    cvr = cross_validate(
        pipe,
        X_tr[cols],
        y_tr,
        cv=cv5,
        n_jobs=-1,
        scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
    )

    pipe.fit(X_tr[cols], y_tr)
    pred = np.clip(pipe.predict(X_te[cols]), LIM_INF, LIM_SUP)
    err_abs = np.abs(y_te.to_numpy() - pred)

    mae = float(mean_absolute_error(y_te, pred))
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    r2 = float(r2_score(y_te, pred))
    mae_base = float(np.abs(y_te.to_numpy() - y_tr.mean()).mean())

    # Cuantiles de error absoluto en prueba para intervalos de incertidumbre empíricos
    margen_p80 = float(np.percentile(err_abs, 80))
    margen_p90 = float(np.percentile(err_abs, 90))

    ruta_modelo = DIR_MODELOS / f"modelo_{nombre}.joblib"
    joblib.dump(pipe, ruta_modelo, compress=3)

    return {
        "nombre": nombre,
        "archivo": ruta_modelo.name,
        "n_variables": len(cols),
        "variables": cols,
        "metricas_prueba": {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "R2_pct": round(r2 * 100, 2),
            "precision_escala_pct": round(100.0 - mae, 2),
            "reduccion_MAE_vs_base_pct": round((1.0 - mae / mae_base) * 100, 2),
            "acierto_5pts_pct": round(float((err_abs <= 5).mean() * 100), 2),
            "acierto_10pts_pct": round(float((err_abs <= 10).mean() * 100), 2),
            "acierto_20pts_pct": round(float((err_abs <= 20).mean() * 100), 2),
            "margen_incertidumbre_p80": round(margen_p80, 2),
            "margen_incertidumbre_p90": round(margen_p90, 2),
        },
        "metricas_cv5": {
            "MAE_media": round(float(-cvr["test_neg_mean_absolute_error"].mean()), 4),
            "MAE_sd": round(float(cvr["test_neg_mean_absolute_error"].std()), 4),
            "RMSE_media": round(float(-cvr["test_neg_root_mean_squared_error"].mean()), 4),
            "R2_media": round(float(cvr["test_r2"].mean()), 4),
        },
    }


def construir_esquema_variables(df_tr: pd.DataFrame, cols: list[str]) -> dict:
    esquema = {}
    for c in cols:
        if pd.api.types.is_numeric_dtype(df_tr[c]):
            unicos = set(df_tr[c].unique())
            es_binaria = unicos <= {0, 1}
            esquema[c] = {
                "tipo": "binaria" if es_binaria else "numerica",
                "min": float(df_tr[c].min()),
                "max": float(df_tr[c].max()),
                "mediana": float(df_tr[c].median()),
                "media": round(float(df_tr[c].mean()), 3),
                "p10": round(float(df_tr[c].quantile(0.10)), 2),
                "p90": round(float(df_tr[c].quantile(0.90)), 2),
            }
        else:
            moda = str(df_tr[c].mode().iloc[0])
            esquema[c] = {
                "tipo": "categorica",
                "categorias": sorted(df_tr[c].astype(str).unique().tolist()),
                "moda": moda,
            }
    return esquema


def main() -> None:
    print("Cargando dataset:", DATOS)
    df = pd.read_csv(DATOS)
    X = df.drop(columns=["person_id", OBJETIVO])
    y = df[OBJETIVO]

    estratos = pd.qcut(y, 5, labels=False, duplicates="drop")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEMILLA, stratify=estratos
    )

    info_modelos = {}
    for nombre, cols in [
        ("consulta_estandar", VARS_CONSULTA_ESTANDAR),
        ("consulta_wearable", VARS_CONSULTA_WEARABLE),
    ]:
        print(f"\nEntrenando modelo '{nombre}' ({len(cols)} variables)...")
        info = evaluar_y_guardar(nombre, cols, df, X_tr, X_te, y_tr, y_te)
        info_modelos[nombre] = info
        m = info["metricas_prueba"]
        print(
            f"  Prueba -> MAE: {m['MAE']:.3f} | RMSE: {m['RMSE']:.3f} | "
            f"R2: {m['R2_pct']:.2f}% | <=10pts: {m['acierto_10pts_pct']:.2f}% | "
            f"Margen p80: ±{m['margen_incertidumbre_p80']:.2f}"
        )

    # Perfil de referencia saludable (mediana/moda de pacientes con puntaje >= percentil 75)
    umbral_saludable = float(y_tr.quantile(0.75))
    df_ref = X_tr.loc[y_tr >= umbral_saludable, VARS_CONSULTA_WEARABLE]
    perfil_referencia = {}
    for c in VARS_CONSULTA_WEARABLE:
        if pd.api.types.is_numeric_dtype(df_ref[c]):
            perfil_referencia[c] = round(float(df_ref[c].median()), 2)
        else:
            perfil_referencia[c] = str(df_ref[c].mode().iloc[0])

    # Umbrales de estratificación de riesgo experimental basados en percentiles de entrenamiento
    # Menor puntaje cognitivo estimado => mayor riesgo relativo en el dataset
    p15 = round(float(y_tr.quantile(0.15)), 1)
    p35 = round(float(y_tr.quantile(0.35)), 1)
    p65 = round(float(y_tr.quantile(0.65)), 1)

    metadata = {
        "version": "1.0-experimental",
        "escenario_base": "B_sin_resumen (adaptado a consulta médica real)",
        "semilla": SEMILLA,
        "n_entrenamiento": int(len(X_tr)),
        "n_prueba": int(len(X_te)),
        "advertencia_clinica": (
            "PROTOTIPO EXPERIMENTAL: Modelo entrenado con datos observacionales/sintéticos "
            "sin validación clínica externa. Estima asociaciones estadísticas dentro del dataset, "
            "no demuestra causalidad ni sustituye evaluación neuropsicológica o médica."
        ),
        "variables_excluidas": VARS_EXCLUIDAS,
        "modelos": info_modelos,
        "esquema_variables": construir_esquema_variables(X_tr, VARS_CONSULTA_WEARABLE),
        "perfil_referencia_saludable": perfil_referencia,
        "umbrales_riesgo_experimental": {
            "criterio": "Basado en percentiles del puntaje cognitivo en entrenamiento (0–100)",
            "alto_max": p15,       # < p15 (15 % inferior)
            "moderado_max": p35,   # [p15, p35)
            "leve_max": p65,       # [p35, p65)
            "bajo_min": p65,       # >= p65
            "distribucion_train": {
                "media": round(float(y_tr.mean()), 2),
                "mediana": round(float(y_tr.median()), 2),
                "p15": p15,
                "p35": p35,
                "p65": p65,
                "p75": round(umbral_saludable, 1),
            },
        },
    }

    ruta_meta = DIR_MODELOS / "metadata_emulador.json"
    with open(ruta_meta, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)

    print("\nExportación completa en:", DIR_MODELOS)


if __name__ == "__main__":
    main()
