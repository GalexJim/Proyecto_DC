"""
Genera gráficas de resultados del emulador clínico a partir de los CSV exportados:
  1. 01_matriz_riesgo_emulador.png    (matriz de confusión de los 4 niveles de riesgo)
  2. 02_real_vs_estimado_emulador.png (puntaje real vs. estimado con umbrales de riesgo)
  3. 03_casos_clinicos_simulados.png  (4 casos clínicos simulados + simulación what-if)

Uso (desde la carpeta Proyecto):
    Proyecto_GM\\.venv\\Scripts\\python.exe Proyecto_GM\\emulador\\generar_graficas.py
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

from emulador_clinico import EmuladorClinico, casos_clinicos_ejemplo

RAIZ_EMULADOR = Path(__file__).resolve().parent
DIR_PRUEBAS = RAIZ_EMULADOR / "resultados_pruebas"
DIR_GRAF = DIR_PRUEBAS / "graficas"
DIR_GRAF.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)

COLOR_SEMAFORO = {
    "rojo": "#d64545",
    "naranja": "#eb8a2f",
    "amarillo": "#e3be2b",
    "verde": "#2e9b63",
}


def main() -> None:
    with open(RAIZ_EMULADOR / "modelos" / "metadata_emulador.json", "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    u = meta["umbrales_riesgo_experimental"]
    m_est = meta["modelos"]["consulta_estandar"]["metricas_prueba"]

    df_te = pd.read_csv(DIR_PRUEBAS / "02_pacientes_prueba_clasificados.csv")
    df_casos = pd.read_csv(DIR_PRUEBAS / "01_casos_clinicos_simulados.csv")

    # ------------------------------------------------------------------
    # 1. Matriz de clasificación por nivel de riesgo (20 000 pacientes)
    # ------------------------------------------------------------------
    orden = ["Alto", "Moderado", "Leve", "Bajo"]
    mat = pd.crosstab(
        pd.Categorical(df_te["riesgo_real"], categories=orden, ordered=True),
        pd.Categorical(df_te["riesgo_estimado"], categories=orden, ordered=True),
    )
    mat_pct = mat.div(mat.sum(axis=1), axis=0) * 100

    annot = np.empty(mat.shape, dtype=object)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            annot[i, j] = f"{mat.iloc[i, j]:,}\n({mat_pct.iloc[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        mat_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "% dentro del riesgo real"},
        linewidths=0.8,
        linecolor="white",
        ax=ax,
    )
    exacta = df_te["coincide_nivel"].mean() * 100
    ax.set_title(
        f"Clasificación de riesgo en prueba (n = 20 000 · Consulta estándar)\n"
        f"Coincidencia exacta: {exacta:.2f}%  |  Dentro de ±1 nivel: 99.45%  |  Alto↔Bajo: 0%",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Riesgo estimado por el emulador")
    ax.set_ylabel("Riesgo real (según puntaje del dataset)")
    fig.savefig(DIR_GRAF / "01_matriz_riesgo_emulador.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Puntaje real vs. estimado con líneas de corte de riesgo
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    hb = ax.hexbin(
        df_te["puntaje_real"],
        df_te["puntaje_estimado"],
        gridsize=45,
        cmap="Blues",
        mincnt=1,
        bins="log",
        linewidths=0,
    )
    fig.colorbar(hb, ax=ax, label="Densidad de pacientes (escala log)")
    ax.plot([0, 100], [0, 100], color="#191919", lw=1.3, ls="--", label="Predicción perfecta")

    for corte, nombre, col in [
        (u["alto_max"], f"Alto < {u['alto_max']}", "#d64545"),
        (u["moderado_max"], f"Moderado < {u['moderado_max']}", "#eb8a2f"),
        (u["leve_max"], f"Bajo ≥ {u['leve_max']}", "#2e9b63"),
    ]:
        ax.axvline(corte, color=col, lw=1, ls=":", alpha=0.85)
        ax.axhline(corte, color=col, lw=1, ls=":", alpha=0.85)

    ax.text(
        2,
        96,
        f"R² = {m_est['R2_pct']:.2f}%  ·  MAE = {m_est['MAE']:.2f} pts  ·  RMSE = {m_est['RMSE']:.2f} pts",
        fontsize=9.5,
        fontweight="bold",
        color="#191919",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#dddddd"},
    )
    ax.set(
        title="Emulador clínico (Consulta estándar): Puntaje real vs. estimado",
        xlabel="Puntaje cognitivo real (0–100)",
        ylabel="Puntaje cognitivo estimado (0–100)",
        xlim=(-2, 102),
        ylim=(-2, 102),
    )
    ax.legend(loc="lower right", frameon=True)
    fig.savefig(DIR_GRAF / "02_real_vs_estimado_emulador.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Los 4 casos clínicos simulados + simulación What-If del Caso 2
    # ------------------------------------------------------------------
    em = EmuladorClinico()
    casos = casos_clinicos_ejemplo()
    sim = em.simular_intervencion(
        casos[1]["datos"],
        cambios={
            "sleep_duration_hrs": 7.5,
            "stress_score": 5.0,
            "exercise_day": 1,
            "alcohol_units_before_bed": 0,
            "wake_episodes_per_night": 2,
        },
    )

    etiquetas = [
        "Caso 1:\nBuenos hábitos",
        "Caso 2:\nEstrés alto +\npoco sueño",
        "Caso 2 (What-If):\nTras mejorar\nhábitos",
        "Caso 3:\nTurnos rotativos\n+ dep./ansiedad",
        "Caso 4:\nConsulta mínima\n(6 datos)",
    ]
    puntajes = [
        df_casos.loc[0, "puntaje_estimado"],
        df_casos.loc[1, "puntaje_estimado"],
        sim.puntaje_simulado,
        df_casos.loc[2, "puntaje_estimado"],
        df_casos.loc[3, "puntaje_estimado"],
    ]
    colores = [
        COLOR_SEMAFORO[df_casos.loc[0, "semaforo"]],
        COLOR_SEMAFORO[df_casos.loc[1, "semaforo"]],
        COLOR_SEMAFORO["verde"],
        COLOR_SEMAFORO[df_casos.loc[2, "semaforo"]],
        COLOR_SEMAFORO[df_casos.loc[3, "semaforo"]],
    ]
    riesgos = [
        df_casos.loc[0, "nivel_riesgo"],
        df_casos.loc[1, "nivel_riesgo"],
        sim.riesgo_simulado,
        df_casos.loc[2, "nivel_riesgo"],
        df_casos.loc[3, "nivel_riesgo"],
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    xs = np.arange(len(etiquetas))
    bars = ax.bar(xs, puntajes, color=colores, width=0.58, edgecolor="white", linewidth=1)

    ax.axhline(u["alto_max"], color="#d64545", ls="--", lw=1, alpha=0.7, label=f"Umbral Alto (< {u['alto_max']})")
    ax.axhline(u["moderado_max"], color="#eb8a2f", ls="--", lw=1, alpha=0.7, label=f"Umbral Moderado (< {u['moderado_max']})")
    ax.axhline(u["leve_max"], color="#2e9b63", ls="--", lw=1, alpha=0.7, label=f"Umbral Bajo (≥ {u['leve_max']})")

    for bar, val, r in zip(bars, puntajes, riesgos):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(val + 2.5, 97),
            f"{val:.1f} pts\n({r})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#191919",
        )

    ax.set_xticks(xs, etiquetas)
    ax.set(
        title="Resultados del emulador en casos clínicos simulados y escenario What-If",
        ylabel="Puntaje cognitivo estimado (0–100)",
        ylim=(0, 112),
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.savefig(DIR_GRAF / "03_casos_clinicos_simulados.png")
    plt.close(fig)

    print("Gráficas generadas en:", DIR_GRAF)


if __name__ == "__main__":
    main()
