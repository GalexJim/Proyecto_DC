"""
Exporta a CSV los resultados de pruebas del emulador clínico:
  1. 01_casos_clinicos_simulados.csv       (4 perfiles clínicos de ejemplo)
  2. 02_pacientes_prueba_clasificados.csv  (20 000 pacientes de prueba con riesgo real vs. estimado)
  3. 03_resumen_clasificacion_riesgo.csv   (matriz de clasificación por nivel: Alto, Moderado, Leve, Bajo)

Uso (desde la carpeta Proyecto):
    Proyecto_GM\\.venv\\Scripts\\python.exe Proyecto_GM\\emulador\\exportar_pruebas.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from emulador_clinico import EmuladorClinico, casos_clinicos_ejemplo

RAIZ_EMULADOR = Path(__file__).resolve().parent
RAIZ_PROYECTO = RAIZ_EMULADOR.parent.parent
DATOS = RAIZ_PROYECTO / "Dataset" / "sleep_health_dataset.csv"
OUT_DIR = RAIZ_EMULADOR / "resultados_pruebas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clasificar_array(vals: np.ndarray, umbrales: dict) -> np.ndarray:
    return np.where(
        vals < umbrales["alto_max"],
        "Alto",
        np.where(
            vals < umbrales["moderado_max"],
            "Moderado",
            np.where(vals < umbrales["leve_max"], "Leve", "Bajo"),
        ),
    )


def main() -> None:
    em = EmuladorClinico()

    # 1. Los 4 casos clínicos simulados
    filas_casos = []
    for caso in casos_clinicos_ejemplo():
        r = em.evaluar_paciente(caso["datos"])
        top3 = "; ".join(
            f"{f['etiqueta']}: {f['valor_paciente']} ({f['impacto_estimado_pts']:+.1f} pts)"
            for f in r.factores_principales[:3]
        )
        filas_casos.append(
            {
                "caso": caso["nombre_caso"],
                "modo_modelo": r.modo_modelo,
                "puntaje_estimado": r.puntaje_estimado,
                "ic80_inf": r.intervalo_80[0],
                "ic80_sup": r.intervalo_80[1],
                "nivel_riesgo": r.nivel_riesgo,
                "semaforo": r.color_semaforo,
                "campos_autocompletados": len(r.campos_autocompletados),
                "top_3_factores": top3,
            }
        )
    pd.DataFrame(filas_casos).to_csv(
        OUT_DIR / "01_casos_clinicos_simulados.csv", index=False, encoding="utf-8-sig"
    )

    # 2. Los 20 000 pacientes del conjunto de prueba (modo consulta_estandar)
    df = pd.read_csv(DATOS)
    y = df["cognitive_performance_score"]
    estratos = pd.qcut(y, 5, labels=False, duplicates="drop")
    _, idx_te = train_test_split(df.index, test_size=0.2, random_state=42, stratify=estratos)
    df_te = df.loc[idx_te].copy()

    cols = em.metadata["modelos"]["consulta_estandar"]["variables"]
    preds = np.clip(em.modelos["consulta_estandar"].predict(df_te[cols]), 0.0, 100.0)
    u = em.umbrales

    df_out = df_te[
        [
            "person_id",
            "age",
            "gender",
            "sleep_duration_hrs",
            "stress_score",
            "mental_health_condition",
            "exercise_day",
            "wake_episodes_per_night",
            "alcohol_units_before_bed",
            "shift_work",
            "cognitive_performance_score",
        ]
    ].copy()
    df_out = df_out.rename(columns={"cognitive_performance_score": "puntaje_real"})
    df_out["puntaje_estimado"] = np.round(preds, 2)
    df_out["error_absoluto"] = np.round(
        np.abs(df_out["puntaje_real"] - df_out["puntaje_estimado"]), 2
    )
    df_out["riesgo_real"] = clasificar_array(df_out["puntaje_real"].to_numpy(), u)
    df_out["riesgo_estimado"] = clasificar_array(df_out["puntaje_estimado"].to_numpy(), u)
    df_out["coincide_nivel"] = df_out["riesgo_real"] == df_out["riesgo_estimado"]
    df_out.to_csv(
        OUT_DIR / "02_pacientes_prueba_clasificados.csv", index=False, encoding="utf-8-sig"
    )

    # 3. Resumen por nivel de riesgo
    orden = ["Alto", "Moderado", "Leve", "Bajo"]
    resumen = pd.crosstab(
        pd.Categorical(df_out["riesgo_real"], categories=orden, ordered=True),
        pd.Categorical(df_out["riesgo_estimado"], categories=orden, ordered=True),
        rownames=["riesgo_real"],
        colnames=["riesgo_estimado"],
        margins=True,
    )
    resumen.to_csv(OUT_DIR / "03_resumen_clasificacion_riesgo.csv", encoding="utf-8-sig")

    exacta = df_out["coincide_nivel"].mean() * 100
    # Coincidencia exacta o nivel adyacente (sin saltos extremos)
    mapa = {"Alto": 0, "Moderado": 1, "Leve": 2, "Bajo": 3}
    dif_nivel = np.abs(
        df_out["riesgo_real"].map(mapa).to_numpy()
        - df_out["riesgo_estimado"].map(mapa).to_numpy()
    )
    adyacente = (dif_nivel <= 1).mean() * 100

    print(f"Archivos exportados en: {OUT_DIR}")
    print(f"Exactitud exacta en 4 niveles : {exacta:.2f}%")
    print(f"Dentro de ±1 nivel (sin salto): {adyacente:.2f}%")
    print("\nMatriz riesgo_real vs riesgo_estimado (n = 20 000):")
    print(resumen)


if __name__ == "__main__":
    main()
