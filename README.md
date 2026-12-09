# Predicción del desempeño cognitivo a partir de sueño, estrés, salud y hábitos

Proyecto académico de análisis de datos y aprendizaje automático. Predice
`cognitive_performance_score` (0–100) y compara un modelo lineal (Ridge) con uno de
árboles (Gradient Boosting).

| Modelo (20 000 registros de prueba) | MAE | RMSE | R² |
|---|---|---|---|
| Línea base (media) | 18,05 | 22,14 | 0,00 |
| Ridge | 5,36 | 6,84 | 0,905 |
| Gradient Boosting | 4,59 | 5,77 | 0,932 |

> Este análisis identifica asociaciones y capacidad predictiva dentro de este dataset;
> no demuestra que dormir más, cambiar un hábito o modificar otra variable cause un
> cambio en el desempeño cognitivo.

No es una herramienta clínica.

## Contenido

- [Informe completo](Proyecto_GM/informe.md)
- [Código](Proyecto_GM/analisis_sueno_cognicion.py)
- [Figuras y tablas](Proyecto_GM/resultados/)
- `Dataset/sleep_health_dataset.csv`

La carpeta `Sources/` que menciona el informe (artículos y código de referencia) no se
incluye en este repositorio; los datos de cada fuente están en la bibliografía del informe.

## Cómo ejecutarlo (Windows, PowerShell, Python 3.12)

```powershell
python -m venv Proyecto_GM\.venv
Proyecto_GM\.venv\Scripts\python.exe -m pip install -r Proyecto_GM\requirements.txt
Proyecto_GM\.venv\Scripts\python.exe Proyecto_GM\analisis_sueno_cognicion.py
```

La ejecución puede tardar más de 10 minutos.
