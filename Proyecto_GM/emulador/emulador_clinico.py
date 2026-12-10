"""
Motor del Emulador Clínico de Riesgo Cognitivo (Escenario B — Consulta Médica Real).

Módulo desacoplado de cualquier interfaz gráfica (listo para usarse desde CLI, API o un
futuro dashboard). Soporta:
  - Modo `consulta_estandar` (20 variables de consulta médica habitual, por defecto).
  - Modo `consulta_wearable` (22 variables, automático si se aportan % REM y % sueño profundo).
  - Validación clínica de entradas y autocompletado transparente de campos no informados.
  - Estimación del puntaje cognitivo (0–100) con intervalo empírico de incertidumbre (80 %).
  - Estratificación de riesgo experimental por percentiles del entrenamiento.
  - Explicabilidad local por paciente (contribución estimada de cada factor modificable/clínico).
  - Simulación exploratoria "qué pasaría si..." (what-if) sobre hábitos modificables.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

DIR_EMULADOR = Path(__file__).resolve().parent
DIR_MODELOS = DIR_EMULADOR / "modelos"
RUTA_META = DIR_MODELOS / "metadata_emulador.json"

# Etiquetas legibles en español para consulta médica
ETIQUETAS_CLINICAS = {
    "age": "Edad (años)",
    "gender": "Sexo / género",
    "bmi": "IMC (kg/m²)",
    "heart_rate_resting_bpm": "Frecuencia cardiaca en reposo (lpm)",
    "occupation": "Ocupación",
    "mental_health_condition": "Antecedente de salud mental",
    "stress_score": "Nivel de estrés percibido (1–10)",
    "sleep_aid_used": "Uso de medicación/ayuda para dormir",
    "sleep_duration_hrs": "Duración habitual del sueño (horas)",
    "wake_episodes_per_night": "Despertares nocturnos por noche",
    "sleep_latency_mins": "Latencia para conciliar el sueño (min)",
    "nap_duration_mins": "Duración de siestas (min/día)",
    "weekend_sleep_diff_hrs": "Diferencia de sueño en fin de semana (h)",
    "chronotype": "Cronotipo",
    "exercise_day": "Actividad física / ejercicio regular",
    "alcohol_units_before_bed": "Unidades de alcohol antes de dormir",
    "caffeine_mg_before_bed": "Cafeína antes de dormir (mg)",
    "screen_time_before_bed_mins": "Tiempo de pantalla antes de dormir (min)",
    "shift_work": "Trabajo por turnos rotativos / nocturnos",
    "work_hours_that_day": "Jornada laboral diaria (horas)",
    "rem_percentage": "Sueño REM (% — wearable/PSG)",
    "deep_sleep_percentage": "Sueño profundo (% — wearable/PSG)",
}

# Variables modificables en intervención de higiene del sueño / estilo de vida
VARIABLES_MODIFICABLES = [
    "sleep_duration_hrs",
    "stress_score",
    "wake_episodes_per_night",
    "sleep_latency_mins",
    "exercise_day",
    "alcohol_units_before_bed",
    "caffeine_mg_before_bed",
    "screen_time_before_bed_mins",
    "shift_work",
    "work_hours_that_day",
    "mental_health_condition",
    "rem_percentage",
    "deep_sleep_percentage",
]

# Factores principales que siempre se evalúan en la explicación local por paciente
FACTORES_EXPLICABLES = [
    "sleep_duration_hrs",
    "mental_health_condition",
    "stress_score",
    "exercise_day",
    "wake_episodes_per_night",
    "alcohol_units_before_bed",
    "shift_work",
    "sleep_latency_mins",
    "caffeine_mg_before_bed",
    "work_hours_that_day",
    "rem_percentage",
    "deep_sleep_percentage",
]


@dataclass
class ResultadoEvaluacion:
    modo_modelo: str
    puntaje_estimado: float
    intervalo_80: tuple[float, float]
    nivel_riesgo: str
    color_semaforo: str
    descripcion_riesgo: str
    factores_principales: list[dict[str, Any]]
    campos_autocompletados: list[str]
    advertencias_entrada: list[str]
    ficha_completa: dict[str, Any]
    advertencia_clinica: str


@dataclass
class ResultadoSimulacion:
    modo_modelo: str
    puntaje_actual: float
    puntaje_simulado: float
    delta_puntaje: float
    riesgo_actual: str
    riesgo_simulado: str
    cambios_aplicados: dict[str, dict[str, Any]]
    nota_metodologica: str


class EmuladorClinico:
    """Motor de inferencia, estratificación de riesgo y simulación para consulta médica."""

    def __init__(self, dir_modelos: Path | str = DIR_MODELOS) -> None:
        self.dir_modelos = Path(dir_modelos)
        ruta_meta = self.dir_modelos / "metadata_emulador.json"
        if not ruta_meta.exists():
            raise FileNotFoundError(
                f"No se encontró {ruta_meta}. Ejecuta primero entrenar_emulador.py."
            )
        with open(ruta_meta, "r", encoding="utf-8") as fh:
            self.metadata: dict[str, Any] = json.load(fh)

        self.modelos: dict[str, Any] = {}
        for nombre, info in self.metadata["modelos"].items():
            self.modelos[nombre] = joblib.load(self.dir_modelos / info["archivo"])

        self.esquema = self.metadata["esquema_variables"]
        self.referencia = self.metadata["perfil_referencia_saludable"]
        self.umbrales = self.metadata["umbrales_riesgo_experimental"]

    def _seleccionar_modo(self, datos_paciente: dict[str, Any], modo: str = "auto") -> str:
        if modo in ("consulta_estandar", "consulta_wearable"):
            return modo
        tiene_wearable = (
            datos_paciente.get("rem_percentage") is not None
            and datos_paciente.get("deep_sleep_percentage") is not None
        )
        return "consulta_wearable" if tiene_wearable else "consulta_estandar"

    def _normalizar_ficha(
        self, datos_paciente: dict[str, Any], cols: list[str]
    ) -> tuple[dict[str, Any], list[str], list[str]]:
        ficha: dict[str, Any] = {}
        autocompletados: list[str] = []
        advertencias: list[str] = []

        for col in cols:
            spec = self.esquema[col]
            val = datos_paciente.get(col, None)

            if val is None or (isinstance(val, str) and val.strip() == ""):
                ficha[col] = spec["mediana"] if spec["tipo"] != "categorica" else spec["moda"]
                autocompletados.append(col)
                continue

            if spec["tipo"] == "binaria":
                v_num = int(bool(val)) if isinstance(val, bool) else int(round(float(val)))
                if v_num not in (0, 1):
                    advertencias.append(f"{col}: valor {val} ajustado a rango binario [0, 1].")
                    v_num = int(np.clip(v_num, 0, 1))
                ficha[col] = v_num
            elif spec["tipo"] == "numerica":
                v_num = float(val)
                if v_num < spec["min"] or v_num > spec["max"]:
                    advertencias.append(
                        f"{col}: {v_num} fuera del rango observado "
                        f"[{spec['min']}, {spec['max']}]; se recortó al límite para inferencia."
                    )
                    v_num = float(np.clip(v_num, spec["min"], spec["max"]))
                ficha[col] = v_num
            else:
                v_str = str(val).strip()
                if v_str not in spec["categorias"]:
                    advertencias.append(
                        f"{col}: categoría '{v_str}' no vista en entrenamiento "
                        f"(válidas: {', '.join(spec['categorias'])}); se usó '{spec['moda']}'."
                    )
                    v_str = spec["moda"]
                ficha[col] = v_str

        return ficha, autocompletados, advertencias

    def _predecir_puntaje(self, ficha: dict[str, Any], modo: str) -> float:
        cols = self.metadata["modelos"][modo]["variables"]
        df_fila = pd.DataFrame([{c: ficha[c] for c in cols}])
        pred = float(self.modelos[modo].predict(df_fila)[0])
        return round(float(np.clip(pred, 0.0, 100.0)), 2)

    def _clasificar_riesgo(self, puntaje: float) -> tuple[str, str, str]:
        u = self.umbrales
        if puntaje < u["alto_max"]:
            return (
                "Alto",
                "rojo",
                f"Perfil en el 15 % inferior del dataset (< {u['alto_max']} pts). "
                "Sugiere revisar prioritariamente factores de sueño, estrés y salud mental.",
            )
        if puntaje < u["moderado_max"]:
            return (
                "Moderado",
                "naranja",
                f"Perfil en el tramo medio-bajo ({u['alto_max']}–{u['moderado_max']} pts). "
                "Existen factores modificables asociados a menor puntaje cognitivo.",
            )
        if puntaje < u["leve_max"]:
            return (
                "Leve",
                "amarillo",
                f"Perfil intermedio ({u['moderado_max']}–{u['leve_max']} pts). "
                "Margen de mejora en hábitos de sueño o manejo de estrés.",
            )
        return (
            "Bajo",
            "verde",
            f"Perfil en el 35 % superior del dataset (≥ {u['bajo_min']} pts). "
            "Hábitos compatibles con buen desempeño cognitivo estimado.",
        )

    def _explicar_paciente(
        self, ficha: dict[str, Any], puntaje_base: float, modo: str
    ) -> list[dict[str, Any]]:
        """
        Calcula la contribución local de cada factor sustituyéndolo individualmente por su
        valor de referencia saludable (mediana/moda del cuartil superior de entrenamiento).
        Un impacto negativo indica cuántos puntos pierde el perfil del paciente por ese factor
        respecto al perfil de referencia saludable.
        """
        cols = self.metadata["modelos"][modo]["variables"]
        candidatos = [c for c in FACTORES_EXPLICABLES if c in cols]
        if not candidatos:
            return []

        filas = []
        for col in candidatos:
            ficha_alt = dict(ficha)
            ficha_alt[col] = self.referencia[col]
            filas.append({c: ficha_alt[c] for c in cols})

        df_batch = pd.DataFrame(filas)
        preds_alt = np.clip(self.modelos[modo].predict(df_batch), 0.0, 100.0)

        factores = []
        for col, pred_ref in zip(candidatos, preds_alt):
            # Si al poner el valor saludable el puntaje sube, el factor actual estaba restando puntos
            impacto = round(float(puntaje_base - pred_ref), 2)
            if abs(impacto) < 0.25:
                continue
            factores.append(
                {
                    "variable": col,
                    "etiqueta": ETIQUETAS_CLINICAS.get(col, col),
                    "valor_paciente": ficha[col],
                    "valor_referencia_saludable": self.referencia[col],
                    "impacto_estimado_pts": impacto,
                    "direccion": "favorable" if impacto > 0 else "desfavorable",
                }
            )

        factores.sort(key=lambda x: abs(x["impacto_estimado_pts"]), reverse=True)
        return factores

    def evaluar_paciente(
        self, datos_paciente: dict[str, Any], modo: str = "auto"
    ) -> ResultadoEvaluacion:
        """Evalúa un paciente a partir de sus datos de consulta médica."""
        modo_sel = self._seleccionar_modo(datos_paciente, modo)
        cols = self.metadata["modelos"][modo_sel]["variables"]
        ficha, autocompletados, advertencias = self._normalizar_ficha(datos_paciente, cols)

        puntaje = self._predecir_puntaje(ficha, modo_sel)
        margen = self.metadata["modelos"][modo_sel]["metricas_prueba"]["margen_incertidumbre_p80"]
        ic_inf = round(max(0.0, puntaje - margen), 1)
        ic_sup = round(min(100.0, puntaje + margen), 1)

        nivel, color, desc = self._clasificar_riesgo(puntaje)
        factores = self._explicar_paciente(ficha, puntaje, modo_sel)

        return ResultadoEvaluacion(
            modo_modelo=modo_sel,
            puntaje_estimado=puntaje,
            intervalo_80=(ic_inf, ic_sup),
            nivel_riesgo=nivel,
            color_semaforo=color,
            descripcion_riesgo=desc,
            factores_principales=factores,
            campos_autocompletados=autocompletados,
            advertencias_entrada=advertencias,
            ficha_completa=ficha,
            advertencia_clinica=self.metadata["advertencia_clinica"],
        )

    def simular_intervencion(
        self,
        datos_paciente: dict[str, Any],
        cambios: dict[str, Any],
        modo: str = "auto",
    ) -> ResultadoSimulacion:
        """Simulación exploratoria 'what-if' modificando uno o más hábitos del paciente."""
        modo_sel = self._seleccionar_modo(datos_paciente, modo)
        actual = self.evaluar_paciente(datos_paciente, modo=modo_sel)

        ficha_mod = dict(actual.ficha_completa)
        cambios_registrados: dict[str, dict[str, Any]] = {}
        for var, nuevo_val in cambios.items():
            if var not in ficha_mod:
                continue
            cambios_registrados[var] = {
                "etiqueta": ETIQUETAS_CLINICAS.get(var, var),
                "antes": ficha_mod[var],
                "despues": nuevo_val,
            }
            ficha_mod[var] = nuevo_val

        simulado = self.evaluar_paciente(ficha_mod, modo=modo_sel)
        delta = round(simulado.puntaje_estimado - actual.puntaje_estimado, 2)

        return ResultadoSimulacion(
            modo_modelo=modo_sel,
            puntaje_actual=actual.puntaje_estimado,
            puntaje_simulado=simulado.puntaje_estimado,
            delta_puntaje=delta,
            riesgo_actual=actual.nivel_riesgo,
            riesgo_simulado=simulado.nivel_riesgo,
            cambios_aplicados=cambios_registrados,
            nota_metodologica=(
                "Simulación exploratoria basada en asociaciones estadísticas del dataset; "
                "muestra cómo cambia el perfil predicho, no un efecto causal clínico garantizado."
            ),
        )


def casos_clinicos_ejemplo() -> list[dict[str, Any]]:
    """Devuelve 4 perfiles clínicos simulados típicos de una consulta médica general."""
    return [
        {
            "nombre_caso": "Caso 1: Adulto con buenos hábitos de sueño",
            "datos": {
                "age": 36,
                "gender": "Female",
                "bmi": 22.8,
                "heart_rate_resting_bpm": 62,
                "occupation": "Teacher",
                "mental_health_condition": "Healthy",
                "stress_score": 3.0,
                "sleep_aid_used": 0,
                "sleep_duration_hrs": 7.6,
                "wake_episodes_per_night": 1,
                "sleep_latency_mins": 12,
                "nap_duration_mins": 0,
                "weekend_sleep_diff_hrs": 0.5,
                "chronotype": "Morning",
                "exercise_day": 1,
                "alcohol_units_before_bed": 0,
                "caffeine_mg_before_bed": 0,
                "screen_time_before_bed_mins": 20,
                "shift_work": 0,
                "work_hours_that_day": 7.5,
            },
        },
        {
            "nombre_caso": "Caso 2: Profesional con estrés alto y privación de sueño",
            "datos": {
                "age": 41,
                "gender": "Male",
                "bmi": 27.9,
                "heart_rate_resting_bpm": 74,
                "occupation": "Lawyer",
                "mental_health_condition": "Anxiety",
                "stress_score": 8.5,
                "sleep_aid_used": 1,
                "sleep_duration_hrs": 5.1,
                "wake_episodes_per_night": 5,
                "sleep_latency_mins": 38,
                "nap_duration_mins": 20,
                "weekend_sleep_diff_hrs": 2.5,
                "chronotype": "Evening",
                "exercise_day": 0,
                "alcohol_units_before_bed": 2,
                "caffeine_mg_before_bed": 150,
                "screen_time_before_bed_mins": 120,
                "shift_work": 0,
                "work_hours_that_day": 11.5,
            },
        },
        {
            "nombre_caso": "Caso 3: Personal de salud en turnos rotativos + depresión/ansiedad",
            "datos": {
                "age": 33,
                "gender": "Female",
                "bmi": 26.5,
                "heart_rate_resting_bpm": 78,
                "occupation": "Nurse",
                "mental_health_condition": "Both",
                "stress_score": 9.0,
                "sleep_aid_used": 1,
                "sleep_duration_hrs": 4.6,
                "wake_episodes_per_night": 6,
                "sleep_latency_mins": 45,
                "nap_duration_mins": 40,
                "weekend_sleep_diff_hrs": 2.8,
                "chronotype": "Evening",
                "exercise_day": 0,
                "alcohol_units_before_bed": 3,
                "caffeine_mg_before_bed": 200,
                "screen_time_before_bed_mins": 90,
                "shift_work": 1,
                "work_hours_that_day": 12.0,
            },
        },
        {
            "nombre_caso": "Caso 4: Consulta mínima (solo 6 datos clave reportados por el paciente)",
            "datos": {
                "age": 52,
                "sleep_duration_hrs": 6.0,
                "stress_score": 6.5,
                "mental_health_condition": "Depression",
                "wake_episodes_per_night": 4,
                "exercise_day": 0,
            },
        },
    ]
