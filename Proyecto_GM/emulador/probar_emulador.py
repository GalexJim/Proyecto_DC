"""
Script de prueba por consola para verificar el EmuladorClinico (sin dashboard).

Uso (desde la carpeta Proyecto):
    Proyecto_GM\\.venv\\Scripts\\python.exe Proyecto_GM\\emulador\\probar_emulador.py
"""
from __future__ import annotations

from emulador_clinico import EmuladorClinico, casos_clinicos_ejemplo


def main() -> None:
    emulador = EmuladorClinico()

    print("=" * 78)
    print("EMULADOR CLÍNICO DE RIESGO COGNITIVO (ESCENARIO B — CONSULTA MÉDICA REAL)")
    print("=" * 78)
    print("Aviso:", emulador.metadata["advertencia_clinica"])
    print()

    for nombre, info in emulador.metadata["modelos"].items():
        m = info["metricas_prueba"]
        cv = info["metricas_cv5"]
        print(
            f"Modelo [{nombre}] ({info['n_variables']} vars): "
            f"R²={m['R2_pct']}% | MAE={m['MAE']} (CV={cv['MAE_media']}±{cv['MAE_sd']}) | "
            f"Margen p80=±{m['margen_incertidumbre_p80']} pts"
        )
    print("-" * 78)

    casos = casos_clinicos_ejemplo()
    for caso in casos:
        res = emulador.evaluar_paciente(caso["datos"])
        print(f"\n>>> {caso['nombre_caso']}")
        print(f"    Modo usado     : {res.modo_modelo}")
        print(
            f"    Puntaje est.   : {res.puntaje_estimado:.1f} / 100 "
            f"(IC 80 %: {res.intervalo_80[0]:.1f}–{res.intervalo_80[1]:.1f})"
        )
        print(f"    Riesgo         : {res.nivel_riesgo.upper()} [{res.color_semaforo}]")
        print(f"    Interpretación : {res.descripcion_riesgo}")
        if res.campos_autocompletados:
            print(
                f"    Autocompletados: {len(res.campos_autocompletados)} campos "
                f"(usando valores poblacionales de referencia)"
            )
        if res.factores_principales:
            print("    Factores que más influyen en este perfil (vs. referencia saludable):")
            for f in res.factores_principales[:5]:
                signo = "+" if f["impacto_estimado_pts"] > 0 else ""
                print(
                    f"      - {f['etiqueta']}: {f['valor_paciente']} "
                    f"(ref: {f['valor_referencia_saludable']}) -> {signo}{f['impacto_estimado_pts']} pts"
                )

    # Ejemplo de simulación exploratoria "what-if" sobre el Caso 2
    print("\n" + "=" * 78)
    print("SIMULACIÓN EXPLORATORIA (WHAT-IF) SOBRE EL CASO 2")
    print("=" * 78)
    sim = emulador.simular_intervencion(
        casos[1]["datos"],
        cambios={
            "sleep_duration_hrs": 7.5,
            "stress_score": 5.0,
            "exercise_day": 1,
            "alcohol_units_before_bed": 0,
            "wake_episodes_per_night": 2,
        },
    )
    print(f"Puntaje actual   : {sim.puntaje_actual:.1f} (Riesgo {sim.riesgo_actual})")
    print(f"Puntaje simulado : {sim.puntaje_simulado:.1f} (Riesgo {sim.riesgo_simulado})")
    signo = "+" if sim.delta_puntaje >= 0 else ""
    print(f"Cambio estimado  : {signo}{sim.delta_puntaje:.1f} pts")
    print("Cambios probados :")
    for _, c in sim.cambios_aplicados.items():
        print(f"  - {c['etiqueta']}: {c['antes']} -> {c['despues']}")
    print("Nota:", sim.nota_metodologica)


if __name__ == "__main__":
    main()
