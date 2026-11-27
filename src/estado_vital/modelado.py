"""Experimentos de clasificacion (etapas 0-7): dataset, preprocesado, algoritmos,
balanceo, metricas, evaluacion e importancia de variables. Los cuadernos 12-22 importan todo desde aqui."""
import json
import re
import time

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE, SMOTENC
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import TomekLinks
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .datos import leer_datos_crudos, leer_procesado
from .paths import DATA_PROC, OUT_EXP

TARGET = "estado_vital_fallecido"  # 1 = Fallecido (clase positiva), 0 = Vivo
DATASET = "11_dataset_modelado"
SEMILLAS = (42, 43, 44, 45, 46)
TEST_SIZE = 0.20
CV_SPLITS = 10
GS_SPLITS = 5

CONTINUAS = ["Edad", "Tiempo de Enfermedad"]
ORDINALES = ["estadio_ord", "grado_instruccion_ord", "grado_diferenciacion_ord"]

ALGORITMOS = ("LR", "DT", "RF", "ET", "SVM", "KNN", "NB",
              "AdaBoost", "GradientBoosting", "XGBoost", "LightGBM")
# Referencias solo de la etapa 1: NB gaussiano (descartado frente a BernoulliNB) y el clasificador
# que siempre predice la clase mayoritaria
ALGORITMOS_EXTRA = ("NB_Gaussiano", "Dummy")
BALANCEOS = ("sin_balanceo", "SMOTE", "ADASYN", "TomekLinks",
             "SMOTETomek", "SMOTEENN", "SMOTENC", "class_weight")


class NoAplica(Exception):
    """La combinacion algoritmo x balanceo no es posible (p. ej. KNN con pesos de muestra)."""


# --------------------------------------------------------------------------- datos
def indices_etiqueta_dudosa():
    """Pacientes 'Vivo' segun FALLECIDOS que tienen fecha de defuncion valida y 'Fallecido' en
    'Descripcion del estado' (128): la etiqueta esta contradicha por otros dos campos.
    Si existe data/processed/indices_etiqueta_dudosa.csv se lee de ahi (permite replicar sin el Excel
    crudo, que tiene datos personales); si no, se calcula desde el Excel y se guarda."""
    ruta = DATA_PROC / "indices_etiqueta_dudosa.csv"
    if ruta.exists():
        return pd.Index(pd.read_csv(ruta)["indice"].astype(int))
    df = leer_datos_crudos()
    estado = leer_procesado("02_estado_vital")["estado_vital"]
    f = pd.to_datetime(df["Fecha de Defuncion"], errors="coerce", dayfirst=True)
    f = f.where(f != pd.Timestamp("1900-01-01"))
    seg = df["Descripcion del estado"].astype("string").str.strip()
    idx = df.index[(estado == "Vivo") & f.notna() & (seg == "Fallecido")]
    pd.DataFrame({"indice": idx}).to_csv(ruta, index=False)
    return idx


def cargar_dataset(etiqueta="original"):
    """Devuelve X, y y la lista de columnas constantes descartadas.
    etiqueta: 'original' (FALLECIDOS), 'corregida' (los casos dudosos pasan a Fallecido) o
    'excluida' (los casos dudosos se quitan). Las columnas descartadas son siempre las mismas."""
    df = leer_procesado(DATASET)
    y = df[TARGET].astype(int)
    X = df.drop(columns=TARGET)
    constantes = [c for c in X.columns if X[c].nunique() <= 1]
    X = X.drop(columns=constantes)
    if etiqueta != "original":
        dudosos = indices_etiqueta_dudosa().intersection(X.index)
        if etiqueta == "corregida":
            y = y.copy()
            y.loc[dudosos] = 1
        elif etiqueta == "excluida":
            conservar = ~X.index.isin(dudosos)
            X, y = X[conservar], y[conservar]
        else:
            raise ValueError("etiqueta debe ser 'original', 'corregida' o 'excluida'")
    return X, y, constantes


def dividir(X, y, semilla):
    """Hold-out estratificado 80/20: X_tr, X_te, y_tr, y_te."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=semilla)


# ----------------------------------------------------------------------- preproceso
def grupos_columnas(columnas):
    cont = [c for c in CONTINUAS if c in columnas]
    ordi = [c for c in ORDINALES if c in columnas]
    resto = [c for c in columnas if c not in cont + ordi]
    return {"continuas": cont, "ordinales": ordi, "binarias_dummies": resto}


# Grupos de variables de la ablacion (etapa 4). Un patron terminado en "_" es un prefijo
# (familia one-hot); cualquier otro es un nombre exacto. Particionan las 76 predictoras.
GRUPOS_VARIABLES = {
    "demograficas": ["sexo_femenino", "Edad", "grado_instruccion_ord", "provincia_cat_"],
    "tumor": ["topografia_grupo_", "morfologia_grupo_", "grado_diferenciacion_ord", "estadio_ord",
              "base_diagnostica_cat_", "primer_diagnostico_cat_"],
    "atencion": ["servicio_cat_", "descripcion_caso_cat_", "tipo_referencia_cat_",
                 "tratamiento_inicial", "tratamiento_referidos_cat_"],
    "tiempo": ["Tiempo de Enfermedad"],
    "banderas": ["Tiempo de Enfermedad_imputado", "estadio_registrado",
                 "grado_diferenciacion_registrado"],
}
# Variables promovidas de 'revisar' a 'predictor' cuyo significado no esta confirmado por la fuente
PROVISIONALES = ["descripcion_caso_cat_", "tipo_referencia_cat_", "tratamiento_inicial",
                 "tratamiento_referidos_cat_"]


def columnas_de_patrones(columnas, patrones):
    def coincide(c, p):
        return c.startswith(p) if p.endswith("_") else c == p
    return [c for c in columnas if any(coincide(c, p) for p in patrones)]


def columnas_de_grupo(columnas, grupo):
    return columnas_de_patrones(columnas, GRUPOS_VARIABLES[grupo])


def _partir_columnas(columnas):
    g = grupos_columnas(columnas)
    tiempo = [c for c in g["continuas"] if c == "Tiempo de Enfermedad"]
    escalar = [c for c in g["continuas"] if c != "Tiempo de Enfermedad"] + g["ordinales"]
    return tiempo, escalar, g["binarias_dummies"]


def construir_preprocesador(columnas):
    """log1p + escala de Tiempo de Enfermedad; escala de Edad y ordinales; resto sin tocar."""
    tiempo, escalar, resto = _partir_columnas(columnas)
    pasos = []
    if tiempo:
        pasos.append(("tiempo", SkPipeline([("log", FunctionTransformer(np.log1p)),
                                            ("esc", StandardScaler())]), tiempo))
    pasos.append(("escalar", StandardScaler(), escalar))
    pasos.append(("binarias", "passthrough", resto))
    return ColumnTransformer(pasos)


def indices_categoricas(columnas):
    """Posiciones de las columnas binarias/dummy tras el preprocesador (para SMOTENC)."""
    tiempo, escalar, resto = _partir_columnas(columnas)
    n_num = len(tiempo) + len(escalar)
    return list(range(n_num, n_num + len(resto)))


# ------------------------------------------------------------------ algoritmos/balanceo
def construir_modelo(algoritmo, semilla):
    """Modelo con hiperparametros por defecto (n_jobs=1: el paralelismo va afuera)."""
    modelos = {
        "LR": lambda: LogisticRegression(solver="liblinear", max_iter=2000, random_state=semilla),
        "DT": lambda: DecisionTreeClassifier(random_state=semilla),
        "RF": lambda: RandomForestClassifier(random_state=semilla, n_jobs=1),
        "ET": lambda: ExtraTreesClassifier(random_state=semilla, n_jobs=1),
        "SVM": lambda: SVC(kernel="rbf", random_state=semilla),
        "KNN": lambda: KNeighborsClassifier(),
        "NB": lambda: BernoulliNB(),  # binariza en 0: los continuos escalados quedan "sobre/bajo la media"
        "NB_Gaussiano": lambda: GaussianNB(),
        "Dummy": lambda: DummyClassifier(strategy="prior"),
        "AdaBoost": lambda: AdaBoostClassifier(random_state=semilla),
        "GradientBoosting": lambda: GradientBoostingClassifier(random_state=semilla),
        "XGBoost": lambda: XGBClassifier(random_state=semilla, n_jobs=1,
                                         eval_metric="logloss", verbosity=0),
        "LightGBM": lambda: LGBMClassifier(random_state=semilla, n_jobs=1, verbose=-1),
    }
    return modelos[algoritmo]()


def _diseno_onehot(columnas):
    """(n_num, grupos, binarias): posiciones, tras el preprocesador, de las columnas numericas
    (n_num), de cada grupo one-hot (lista de listas) y de las demas binarias."""
    tiempo, escalar, resto = _partir_columnas(columnas)
    n_num = len(tiempo) + len(escalar)
    por_prefijo, binarias = {}, []
    for j, c in enumerate(resto):
        m = re.match(r"^(.+?_(?:cat|grupo))_", c)
        if m:
            por_prefijo.setdefault(m.group(1), []).append(n_num + j)
        else:
            binarias.append(n_num + j)
    return n_num, list(por_prefijo.values()), binarias


class SMOTENCGrupos(BaseOverSampler):
    """SMOTENC que trata cada grupo one-hot como UNA variable categorica (codigo 0 = categoria de
    referencia, 1..k = columnas del grupo) y reexpande a one-hot. Asi las filas sinteticas conservan
    grupos coherentes; con las dummies como categoricas independientes, la moda por columna deja
    casi todos los grupos de varias categorias en la categoria de referencia."""

    def __init__(self, n_num, grupos, binarias, sampling_strategy="auto",
                 random_state=None, k_neighbors=5):
        super().__init__(sampling_strategy=sampling_strategy)
        self.n_num = n_num
        self.grupos = grupos
        self.binarias = binarias
        self.random_state = random_state
        self.k_neighbors = k_neighbors

    def _fit_resample(self, X, y):
        n_g, n_b = len(self.grupos), len(self.binarias)
        compacta = np.empty((len(X), self.n_num + n_g + n_b))
        compacta[:, :self.n_num] = X[:, :self.n_num]
        for g, idx in enumerate(self.grupos):
            bloque = X[:, idx]
            compacta[:, self.n_num + g] = np.where(bloque.sum(axis=1) > 0.5, bloque.argmax(axis=1) + 1, 0)
        compacta[:, self.n_num + n_g:] = X[:, self.binarias]

        objetivo = {c: int((y == c).sum()) + n for c, n in self.sampling_strategy_.items()}
        objetivo.update({c: int((y == c).sum()) for c in np.unique(y) if c not in objetivo})
        smote = SMOTENC(categorical_features=list(range(self.n_num, self.n_num + n_g + n_b)),
                        sampling_strategy=objetivo, random_state=self.random_state,
                        k_neighbors=self.k_neighbors)
        comp_r, y_r = smote.fit_resample(compacta, y)

        salida = np.zeros((len(comp_r), X.shape[1]))
        salida[:, :self.n_num] = comp_r[:, :self.n_num]
        for g, idx in enumerate(self.grupos):
            codigos = np.rint(comp_r[:, self.n_num + g]).astype(int)
            for j, col in enumerate(idx):
                salida[:, col] = codigos == j + 1
        salida[:, self.binarias] = comp_r[:, self.n_num + n_g:]
        return salida, y_r


def construir_sampler(balanceo, semilla, columnas):
    if balanceo in ("sin_balanceo", "class_weight"):
        return None
    samplers = {
        "SMOTE": lambda: SMOTE(random_state=semilla),
        "ADASYN": lambda: ADASYN(random_state=semilla),
        "TomekLinks": lambda: TomekLinks(),
        "SMOTETomek": lambda: SMOTETomek(random_state=semilla),
        "SMOTEENN": lambda: SMOTEENN(random_state=semilla),
        "SMOTENC": lambda: SMOTENCGrupos(*_diseno_onehot(columnas), random_state=semilla),
    }
    return samplers[balanceo]()


def construir_pipeline(algoritmo, balanceo, semilla, columnas, params=None):
    """preprocesador -> [remuestreo] -> clasificador. El remuestreo solo actua al ajustar
    (datos de entrenamiento); al predecir se omite, por eso no hay fuga hacia validacion/test."""
    if balanceo == "class_weight" and algoritmo == "KNN":
        raise NoAplica("KNN no admite pesos de muestra")
    pasos = [("pre", construir_preprocesador(columnas))]
    sampler = construir_sampler(balanceo, semilla, columnas)
    if sampler is not None:
        pasos.append(("sampler", sampler))
    pasos.append(("clf", construir_modelo(algoritmo, semilla)))
    pipe = Pipeline(pasos)
    if params:
        pipe.set_params(**params)
    return pipe


def ajustar(pipe, X, y, balanceo):
    """class_weight se implementa con pesos de muestra 'balanced' (sirve para todos los modelos)."""
    if balanceo == "class_weight":
        pipe.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipe.fit(X, y)
    return pipe


# ------------------------------------------------------------------------ hiperparametros
GRILLAS = {
    "LR": {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__l1_ratio": [0.0, 1.0]},  # 0.0 = L2, 1.0 = L1
    "DT": {"clf__max_depth": [3, 5, 8, 12, None], "clf__min_samples_leaf": [1, 5, 10, 20],
           "clf__criterion": ["gini", "entropy"]},
    "RF": {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 8, 16],
           "clf__min_samples_leaf": [1, 3, 5], "clf__max_features": ["sqrt", 0.3]},
    "ET": {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 8, 16],
           "clf__min_samples_leaf": [1, 3, 5], "clf__max_features": ["sqrt", 0.3]},
    "SVM": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.001, 0.01, 0.1]},
    "KNN": {"clf__n_neighbors": [3, 5, 7, 11, 15, 21], "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2]},
    "NB": {"clf__alpha": [0.01, 0.1, 0.5, 1.0, 2.0]},
    "AdaBoost": {"clf__n_estimators": [50, 100, 200, 400], "clf__learning_rate": [0.01, 0.1, 0.5, 1.0]},
    "GradientBoosting": {"clf__n_estimators": [100, 200, 400], "clf__learning_rate": [0.03, 0.1],
                         "clf__max_depth": [2, 3, 5], "clf__subsample": [0.8, 1.0]},
    "XGBoost": {"clf__n_estimators": [200, 400], "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.03, 0.1], "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.6, 1.0]},
    "LightGBM": {"clf__num_leaves": [15, 31, 63], "clf__learning_rate": [0.03, 0.1],
                 "clf__n_estimators": [200, 400], "clf__min_child_samples": [10, 20, 40]},
}


def n_combinaciones(algoritmo):
    return len(ParameterGrid(GRILLAS[algoritmo]))


def validar_grillas(columnas, semilla=SEMILLAS[0]):
    """Comprueba que cada nombre de hiperparametro exista en su estimador."""
    filas = []
    for alg in [a for a in ALGORITMOS + ALGORITMOS_EXTRA if a in GRILLAS]:
        pipe = construir_pipeline(alg, "sin_balanceo", semilla, columnas)
        try:
            pipe.set_params(**{k: v[0] for k, v in GRILLAS[alg].items()})
            ok, error = True, ""
        except Exception as e:
            ok, error = False, str(e)[:80]
        filas.append({"algoritmo": alg, "n_combinaciones": n_combinaciones(alg),
                      "nombres_validos": ok, "error": error})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------- metricas
def puntaje(pipe, X):
    """Puntaje continuo de la clase positiva (para ROC-AUC)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def calcular_metricas(y_true, y_pred, score=None):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": p.mean(), "recall_macro": r.mean(), "f1_macro": f.mean(),
        "precision_vivo": p[0], "recall_vivo": r[0], "f1_vivo": f[0],
        "precision_fallecido": p[1], "recall_fallecido": r[1], "f1_fallecido": f[1],
        "roc_auc": roc_auc_score(y_true, score) if score is not None else np.nan,
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


# -------------------------------------------------------------------------- evaluacion
def evaluar(pipe, X_tr, y_tr, X_ev, y_ev, balanceo):
    """Ajusta en (X_tr, y_tr) y mide en (X_ev, y_ev). Devuelve metricas + tiempo de ajuste."""
    t0 = time.perf_counter()
    ajustar(pipe, X_tr, y_tr, balanceo)
    t_fit = time.perf_counter() - t0
    m = calcular_metricas(y_ev, pipe.predict(X_ev), puntaje(pipe, X_ev))
    m["t_fit_s"] = t_fit
    return m


def evaluar_cv(algoritmo, balanceo, semilla, X, y, params=None, n_splits=CV_SPLITS):
    """CV estratificada: el remuestreo se hace solo con el entrenamiento de cada fold."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    filas = []
    for k, (i_tr, i_va) in enumerate(cv.split(X, y), 1):
        pipe = construir_pipeline(algoritmo, balanceo, semilla, list(X.columns), params)
        m = evaluar(pipe, X.iloc[i_tr], y.iloc[i_tr], X.iloc[i_va], y.iloc[i_va], balanceo)
        filas.append({"evaluacion": "cv", "fold": k, **m})
    return pd.DataFrame(filas)


def evaluar_holdout(algoritmo, balanceo, semilla, X_tr, y_tr, X_te, y_te, params=None):
    pipe = construir_pipeline(algoritmo, balanceo, semilla, list(X_tr.columns), params)
    m = evaluar(pipe, X_tr, y_tr, X_te, y_te, balanceo)
    return pd.DataFrame([{"evaluacion": "holdout", "fold": 0, **m}])


def roc_holdout(algoritmo, balanceo, semilla, X, y, params=None):
    """Reajusta la configuracion con el 80% de la semilla y devuelve (y_real, puntaje) del hold-out
    para trazar la curva ROC (los resultados guardados solo contienen metricas)."""
    X_tr, X_te, y_tr, y_te = dividir(X, y, semilla)
    pipe = construir_pipeline(algoritmo, balanceo, semilla, list(X.columns), params)
    ajustar(pipe, X_tr, y_tr, balanceo)
    return y_te.to_numpy(), puntaje(pipe, X_te)


def ejecutar_configuracion(algoritmo, balanceo, semilla, X_tr, y_tr, X_te=None, y_te=None,
                           params=None, cv=True, holdout=True, n_splits=CV_SPLITS):
    """Una configuracion completa en formato largo: CV sobre el train y/o hold-out."""
    partes = []
    if cv:
        partes.append(evaluar_cv(algoritmo, balanceo, semilla, X_tr, y_tr, params, n_splits))
    if holdout:
        partes.append(evaluar_holdout(algoritmo, balanceo, semilla, X_tr, y_tr, X_te, y_te, params))
    res = pd.concat(partes, ignore_index=True)
    res.insert(0, "algoritmo", algoritmo)
    res.insert(1, "balanceo", balanceo)
    res.insert(2, "semilla", semilla)
    res.insert(3, "params", json.dumps(params, sort_keys=True, default=str) if params else "")
    return res


def ejecutar_semilla(algoritmo, balanceo, semilla, X, y, params=None, cv=True, holdout=True):
    """Hace el split de la semilla y ejecuta la configuracion."""
    X_tr, X_te, y_tr, y_te = dividir(X, y, semilla)
    return ejecutar_configuracion(algoritmo, balanceo, semilla, X_tr, y_tr, X_te, y_te,
                                  params, cv, holdout)


def _correr(algoritmo, balanceo, semilla, X, y, params, cv, holdout, capturar,
            columnas=None, variante=None):
    try:
        Xs = X if columnas is None else X[list(columnas)]
        res = ejecutar_semilla(algoritmo, balanceo, semilla, Xs, y, params, cv, holdout)
        if variante is not None:
            res.insert(0, "variante", variante)
            res.insert(1, "n_features", Xs.shape[1])
        return res
    except NoAplica:
        return None
    except Exception as e:
        if not capturar:
            raise
        return {"algoritmo": algoritmo, "balanceo": balanceo, "semilla": semilla,
                "variante": variante, "error": f"{type(e).__name__}: {str(e)[:120]}"}


def ejecutar_lote(configuraciones, X, y, n_jobs=-1, cv=True, holdout=True, fallos=None):
    """Ejecuta en paralelo una lista de (algoritmo, balanceo, semilla[, params[, columnas[, variante]]]).
    `columnas` restringe X a ese subconjunto (ablacion); `variante` etiqueta las filas de salida.
    Las combinaciones que no aplican se omiten. Devuelve el formato largo.
    Si se pasa una lista en `fallos`, los errores no detienen el lote: se anotan ahi."""
    from joblib import Parallel, delayed

    tareas = [tuple(c) + (None,) * (6 - len(c)) for c in configuraciones]
    partes = Parallel(n_jobs=n_jobs)(
        delayed(_correr)(a, b, s, X, y, p, cv, holdout, fallos is not None, cols, var)
        for a, b, s, p, cols, var in tareas)
    if fallos is not None:
        fallos.extend(p for p in partes if isinstance(p, dict))
    return pd.concat([p for p in partes if isinstance(p, pd.DataFrame)], ignore_index=True)


# ------------------------------------------------------------------ ajuste (etapa 2)
def ajustar_hiperparametros(algoritmo, semilla, X, y):
    """GridSearchCV sin balanceo (scoring F1 macro, 5-fold) sobre el 80% de la semilla.
    Devuelve (mejor: dict, completos: DataFrame con todas las combinaciones)."""
    X_tr, _, y_tr, _ = dividir(X, y, semilla)
    pipe = construir_pipeline(algoritmo, "sin_balanceo", semilla, list(X.columns))
    gs = GridSearchCV(pipe, GRILLAS[algoritmo], scoring="f1_macro", refit=False, n_jobs=1,
                      cv=StratifiedKFold(GS_SPLITS, shuffle=True, random_state=semilla))
    t0 = time.perf_counter()
    gs.fit(X_tr, y_tr)
    t_total = time.perf_counter() - t0
    r = pd.DataFrame(gs.cv_results_)
    completos = pd.DataFrame({
        "algoritmo": algoritmo, "semilla": semilla,
        "params": [json.dumps(p, sort_keys=True, default=str) for p in r["params"]],
        "f1_macro_gs": r["mean_test_score"], "f1_macro_gs_std": r["std_test_score"],
        "ranking": r["rank_test_score"], "t_fit_medio_s": r["mean_fit_time"],
    })
    mejor = completos.loc[r["rank_test_score"].idxmin()]
    return ({"algoritmo": algoritmo, "semilla": semilla, "params": mejor["params"],
             "f1_macro_gs": mejor["f1_macro_gs"], "n_combinaciones": len(r),
             "t_total_s": t_total}, completos)


def ajustar_hiperparametros_lote(algoritmos, semillas, X, y, n_jobs=-1):
    """GridSearchCV en paralelo para cada (algoritmo, semilla). Devuelve (mejores, completos)."""
    from joblib import Parallel, delayed

    out = Parallel(n_jobs=n_jobs)(
        delayed(ajustar_hiperparametros)(a, s, X, y) for a in algoritmos for s in semillas)
    mejores = pd.DataFrame([o[0] for o in out])
    completos = pd.concat([o[1] for o in out], ignore_index=True)
    return mejores, completos


def cargar_mejores_parametros(nombre="14_mejores_parametros_por_semilla"):
    """{(algoritmo, semilla): params} listo para construir_pipeline(..., params=...)."""
    df = leer_resultados(nombre)
    return {(r.algoritmo, int(r.semilla)): json.loads(r.params) for r in df.itertuples()}


METRICAS_RESUMEN = ["accuracy", "precision_macro", "recall_macro", "f1_macro",
                    "recall_fallecido", "recall_vivo", "roc_auc", "mcc"]


def resumen_metricas(df, metricas=METRICAS_RESUMEN):
    """Por algoritmo, 'media ± desviacion' (texto) y medias (numerico), ordenado por F1 macro."""
    g = df.groupby("algoritmo")[metricas].agg(["mean", "std"])
    medias = g.xs("mean", axis=1, level=1)
    orden = medias["f1_macro"].sort_values(ascending=False).index
    txt = pd.DataFrame({c: medias[c].map("{:.3f}".format) + " ± " + g[c]["std"].map("{:.3f}".format)
                        for c in metricas})
    return txt.loc[orden], medias.loc[orden]


# ------------------------------------------------------------------------- importancia
def unidades_variables(columnas):
    """{unidad: [columnas]}: cada familia one-hot o variable suelta de GRUPOS_VARIABLES.
    Se permutan o suman por unidad para no repartir una variable categorica entre sus dummies."""
    return {p: columnas_de_patrones(columnas, [p]) for ps in GRUPOS_VARIABLES.values() for p in ps}


def grupo_de_unidad():
    return {p: g for g, ps in GRUPOS_VARIABLES.items() for p in ps}


def importancia_permutacion(pipe, X_ev, y_ev, unidades, n_repeats=20, semilla=0):
    """Caida de ROC-AUC y de F1 macro al barajar cada unidad (sus columnas juntas, para conservar
    su estructura one-hot) en datos que el modelo no vio. Una fila por (unidad, repeticion)."""
    rng = np.random.default_rng(semilla)
    auc0 = roc_auc_score(y_ev, puntaje(pipe, X_ev))
    f10 = calcular_metricas(y_ev, pipe.predict(X_ev))["f1_macro"]
    filas = []
    for unidad, cols in unidades.items():
        valores = X_ev[cols].to_numpy()
        for r in range(n_repeats):
            Xp = X_ev.copy()
            Xp[cols] = valores[rng.permutation(len(X_ev))]
            filas.append({"unidad": unidad, "repeticion": r,
                          "caida_auc": auc0 - roc_auc_score(y_ev, puntaje(pipe, Xp)),
                          "caida_f1": f10 - calcular_metricas(y_ev, pipe.predict(Xp))["f1_macro"]})
    return pd.DataFrame(filas)


def valores_shap(pipe, X_ev):
    """SHAP de la clase Fallecido (escala de probabilidad) de un modelo de arboles ya ajustado,
    sin remuestreo en el pipeline. DataFrame con las columnas originales de X_ev."""
    import shap

    pre = pipe.named_steps["pre"]
    Z = pre.transform(X_ev)
    sv = np.asarray(shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Z))
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return pd.DataFrame(sv, index=X_ev.index, columns=sum(_partir_columnas(list(X_ev.columns)), []))


# ------------------------------------------------------------------------- resultados
def guardar_resultados(df, nombre):
    df.to_csv(OUT_EXP / f"{nombre}.csv", index=False, encoding="utf-8-sig")
    print("resultados ->", f"outputs/experimentos/{nombre}.csv")


def leer_resultados(nombre):
    return pd.read_csv(OUT_EXP / f"{nombre}.csv")
