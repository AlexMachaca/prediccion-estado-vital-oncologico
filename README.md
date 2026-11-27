# Predicción del estado vital en un registro oncológico

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/entorno-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green.svg)](LICENSE)

Experimentos de aprendizaje automático para predecir si un paciente oncológico figura como **Fallecido** o **Vivo** a partir de un registro hospitalario de cáncer (1247 pacientes, 76 variables predictoras). El diseño es un **ablation testing**: se cambia un componente a la vez y se mide cuánto aporta.

| Componente | Qué se compara |
|---|---|
| Algoritmo | 11 clasificadores: LR, DT, RF, ET, SVM (RBF), KNN, Naive Bayes (Bernoulli), AdaBoost, Gradient Boosting, XGBoost y LightGBM |
| Hiperparámetros | Valores por defecto frente a `GridSearchCV` (303 combinaciones) |
| Balanceo de clases | Sin balanceo, SMOTE, ADASYN, Tomek Links, SMOTE-Tomek, SMOTE-ENN, SMOTE-NC y `class_weight` |
| Variables | Quitar o usar solo cada grupo: demográficas, tumor, atención, tiempo y banderas |
| Etiqueta | Tres versiones del estado vital para medir la sensibilidad a errores de registro |

![Flujo de los experimentos](assets/flujo.png)

## Protocolo de evaluación

- **Partición:** 20 % reservado y estratificado, que solo se usa para medir; validación cruzada estratificada de **10 pliegues** sobre el 80 % restante.
- **Repeticiones:** todo se repite con **5 semillas** (42 a 46) y se informa media ± desviación.
- **Ajuste de hiperparámetros:** `GridSearchCV` de 5 pliegues dentro del 80 %, por semilla, con F1 macro como criterio.
- **Sin fuga de información:** el escalado y el remuestreo viven dentro de un `imblearn.Pipeline` y solo se ajustan con el entrenamiento de cada pliegue; la validación y el reservado nunca se balancean.
- **Regla de decisión:** los modelos y técnicas se eligen con la validación cruzada; el reservado se informa pero no interviene.
- **Métricas:** F1 macro (decisión), ROC-AUC, recall y precisión por clase, MCC, accuracy y matriz de confusión, siempre comparadas con un clasificador trivial.

![Protocolo de evaluación](assets/protocolo.png)

## Resultados principales

Mejor configuración de cada algoritmo, elegida por validación cruzada y medida en el 20 % reservado (etiqueta B, media ± desviación entre 5 semillas):

| Algoritmo | Balanceo | F1 macro | ROC-AUC | Recall Vivo | Recall Fallecido |
|---|---|---|---|---:|---:|
| **Random Forest** | class_weight | **0.692 ± 0.046** | **0.742 ± 0.054** | 0.592 | 0.799 |
| Extra Trees | SMOTE-Tomek | 0.679 ± 0.055 | 0.735 ± 0.055 | 0.520 | 0.829 |
| XGBoost | SMOTE-NC | 0.672 ± 0.018 | 0.731 ± 0.043 | 0.552 | 0.795 |
| Naive Bayes | sin balanceo | 0.659 ± 0.034 | 0.707 ± 0.056 | 0.608 | 0.734 |
| LightGBM | ADASYN | 0.653 ± 0.048 | 0.725 ± 0.047 | 0.467 | 0.829 |
| *Clasificador trivial* | | *0.412* | *0.500* | *0.000* | *1.000* |

- Los conjuntos de árboles encabezan (prueba de Friedman, p = 0.001 en validación cruzada), pero RF y ET no se distinguen dentro del ruido.
- De la línea base al mejor modelo se gana +0.020 de F1 macro: +0.002 por el ajuste de hiperparámetros y +0.018 por el balanceo.
- Las variables pesan más que el algoritmo: quitar el grupo *tumor* o *atención* cuesta 0.025 a 0.030 de F1 macro; las *banderas* no aportan.
- Las conclusiones se mantienen con las tres versiones de la etiqueta.

![Resultado final](assets/resultado_final.png)

## Estructura

```
.
├── src/estado_vital/       Paquete con el núcleo de los experimentos
│   ├── modelado.py         Dataset y etiquetas, pipelines, 11 algoritmos, balanceo,
│   │                       métricas, GridSearchCV, ablación e importancia (permutación, SHAP)
│   ├── datos.py            Lectura y escritura de datasets y tablas
│   ├── viz.py              Estilo y guardado de figuras
│   └── paths.py            Rutas del proyecto
├── notebooks/              Cuadernos 12 a 22 (un experimento por cuaderno)
├── scripts/
│   └── ejecutar_todo.sh    Ejecuta los cuadernos en orden
├── data/                   Datos (no incluidos; ver data/README.md)
├── assets/                 Figuras del README
├── pyproject.toml
└── uv.lock                 Versiones exactas de las dependencias
```

## Instalación

Requiere Python 3.12 o superior y [uv](https://docs.astral.sh/uv/).

```bash
git clone <url-del-repositorio>
cd prediccion-estado-vital-oncologico
uv sync
```

## Datos

El registro clínico **no se incluye** porque contiene datos personales de pacientes. La carpeta [`data/`](data/README.md) describe el formato y las columnas esperadas, para ejecutar el código con datos autorizados o con un dataset propio con la misma estructura.

## Ejecución

Con los datos en `data/processed/`:

```bash
scripts/ejecutar_todo.sh          # todos los cuadernos, en orden
scripts/ejecutar_todo.sh 17       # desde el cuaderno 17
uv run jupyter lab                # o de forma interactiva
```

| Cuaderno | Etapa | Contenido | Tiempo aprox.* |
|---|---|---|---|
| `12_diseno_experimental` | 0 | Validación del dataset, particiones, rejillas y compatibilidad algoritmo × balanceo | segundos |
| `13_linea_base` | 1 | 11 algoritmos con parámetros por defecto | ~15 s |
| `14_gridsearch` | 2 | `GridSearchCV` por semilla y reevaluación | ~4 min |
| `15_balanceo` | 3 | 8 escenarios de balanceo × 11 algoritmos | ~3 min |
| `16_ablacion` | 4 | Ablación por grupos de variables (etiqueta A) | ~3 min |
| `17_resultados` | 5 | Consolidación con la etiqueta A | segundos |
| `18_sensibilidad_etiqueta` | 6 | Etapas 1 a 3 con las etiquetas B y C | ~15 min |
| `19_importancia_variables` | 7 | Importancia por permutación y SHAP | ~2 min |
| `20_ablacion_etiqueta_corregida` | 4b | Ablación con las etiquetas B y C | ~4 min |
| `21_resultados_etiqueta_corregida` | 5b | **Consolidación con la etiqueta B (resultados principales)** | segundos |
| `22_guia_experimentos` | | Resumen visual de todo el proceso | segundos |

\* Con 16 núcleos; los cálculos se paralelizan con `joblib`. Los cuadernos 18 a 20 tienen `RECALCULAR = False`: si ya existen resultados guardados en `outputs/experimentos/`, los cargan en lugar de recalcular.

Cada cuaderno escribe sus resultados en `outputs/` (resultados en crudo por pliegue en `experimentos/`, tablas en `tables/` y figuras en `figures/`).

## Reproducibilidad

- Semillas fijas para las particiones, los pliegues y los modelos; `uv.lock` fija las versiones exactas de todas las dependencias.
- Pueden aparecer diferencias en el último decimal entre plataformas o versiones de librerías.

## Referencia

Las técnicas de balanceo evaluadas siguen las de Tuhin et al. (2025), *Healthcare Analytics*, 8, 100430. A diferencia de ese estudio, aquí el balanceo se aplica solo dentro del entrenamiento de cada pliegue.

## Licencia

Código bajo licencia [MIT](LICENSE). La licencia no cubre los datos, que no forman parte del repositorio.
