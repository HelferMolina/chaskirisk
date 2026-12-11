"""ChaskiRisk: modelo final EXP-0069 (copiado de Home_Credit_Modelo_Final.ipynb) y su explicación.

Lo usan entrenar.py (una vez, en la laptop) y app.py (la API en vivo)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from lightgbm import LGBMClassifier

SEED = 42
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def variables_fila(X):
    # cálculos fila a fila, sin parámetros aprendidos
    X = X.copy()
    X["DAYS_EMPLOYED_ANOM"] = (X["DAYS_EMPLOYED"] == 365243).astype(int)
    X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].where(X["DAYS_EMPLOYED"] != 365243)
    X["EXT_MEAN"] = X[EXT].mean(axis=1)
    X["EXT_COUNT"] = X[EXT].notna().sum(axis=1)
    X["NAME_CONTRACT_TYPE"] = X["NAME_CONTRACT_TYPE"].map({"Cash loans": 0, "Revolving loans": 1})
    X["FLAG_OWN_CAR"] = X["FLAG_OWN_CAR"].map({"N": 0, "Y": 1})
    X["NAME_FAMILY_STATUS"] = X["NAME_FAMILY_STATUS"].where(X["NAME_FAMILY_STATUS"] != "Unknown")
    X["CREDIT_GOODS_RATIO"] = X["AMT_CREDIT"] / X["AMT_GOODS_PRICE"]
    X["CREDIT_TERM"] = X["AMT_ANNUITY"] / X["AMT_CREDIT"]
    return X


class CarAgeDecades(BaseEstimator, TransformerMixin):
    """OWN_CAR_AGE -> indicadoras por década 0..5. A propietarios sin edad válida (<60) se les imputa
    la mediana por NAME_INCOME_TYPE x cuartil de ingreso aprendida en fit. Sin auto = todas en 0."""
    def _age(self, X):
        a = X["OWN_CAR_AGE"].astype(float)
        return a.where(a < 60)

    def fit(self, X, y=None):
        car = X["FLAG_OWN_CAR"].eq(1)
        inc = X.loc[car, "AMT_INCOME_TOTAL"]
        _, bins = pd.qcut(inc, q=4, retbins=True, duplicates="drop")
        bins[0], bins[-1] = -np.inf, np.inf
        self.bins_ = bins
        d = pd.DataFrame({"inc": X.loc[car, "NAME_INCOME_TYPE"], "q": pd.cut(inc, bins, labels=False),
                          "age": self._age(X)[car]})
        self.cell_ = d.groupby(["inc", "q"])["age"].median()
        self.quart_ = d.groupby("q")["age"].median()
        self.glob_ = d["age"].median()
        return self

    def transform(self, X):
        X = X.copy()
        age = self._age(X)
        todo = X["FLAG_OWN_CAR"].eq(1) & age.isna()
        if todo.any():
            q = pd.cut(X.loc[todo, "AMT_INCOME_TOTAL"], self.bins_, labels=False)
            idx = pd.MultiIndex.from_arrays([X.loc[todo, "NAME_INCOME_TYPE"], q])
            v = pd.Series(self.cell_.reindex(idx).to_numpy(), index=q.index)
            age.loc[todo] = v.fillna(q.map(self.quart_)).fillna(self.glob_)
        for d in range(6):
            X[f"OWN_CAR_AGE_{d}"] = (age // 10 == d).astype(int)
        return X.drop(columns=["OWN_CAR_AGE", "FLAG_OWN_CAR"])


class WinsorizerP99(BaseEstimator, TransformerMixin):
    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, y=None):
        self.upper_ = {c: X[c].quantile(0.99) for c in self.cols}
        return self

    def transform(self, X):
        return X.assign(**{c: X[c].clip(upper=b) for c, b in self.upper_.items()})


# Bloques en el mismo orden que el modelo registrado (el orden de columnas afecta a LightGBM)
BLOQUES = [
    ("num", ["AMT_CREDIT", "AMT_INCOME_TOTAL", "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_EMPLOYED_ANOM"]),
    ("ohe", ["NAME_INCOME_TYPE"]),
    ("num", ["DAYS_ID_PUBLISH", "REGION_POPULATION_RELATIVE", "REGION_RATING_CLIENT_W_CITY"]),
    ("ohe", ["NAME_EDUCATION_TYPE"]),
    ("num", ["NAME_CONTRACT_TYPE"]),
    ("ohe", ["NAME_FAMILY_STATUS"]),
    ("num", [f"OWN_CAR_AGE_{d}" for d in range(6)] + EXT + ["EXT_MEAN", "EXT_COUNT"]),
    ("num", ["CREDIT_GOODS_RATIO", "CREDIT_TERM"]),
    ("num", ["OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE"]),
    ("num", ["FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL"]),
    ("ohe", ["OCCUPATION_TYPE"]),
]

# Columnas crudas que necesita el modelo (lo que pide el formulario de cliente nuevo)
ENTRADAS = ["NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "OWN_CAR_AGE", "AMT_INCOME_TOTAL", "AMT_CREDIT",
            "AMT_ANNUITY", "AMT_GOODS_PRICE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
            "OCCUPATION_TYPE", "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH", "REGION_POPULATION_RELATIVE",
            "REGION_RATING_CLIENT_W_CITY", "FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL",
            "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE"] + EXT


def columnas():
    tr = [(f"b{i}", OneHotEncoder(handle_unknown="ignore", sparse_output=False) if t == "ohe" else "passthrough", c)
          for i, (t, c) in enumerate(BLOQUES)]
    return ColumnTransformer(tr, remainder="drop", verbose_feature_names_out=False).set_output(transform="pandas")


def quitar_dummies_nan(X):
    return X.drop(columns=[c for c in X.columns if c.endswith("_nan")])


LGBM_PARAMS = dict(class_weight="balanced", n_estimators=2000, learning_rate=0.01021994931281719,
                   num_leaves=28, min_child_samples=315, reg_lambda=7.228186262418595,
                   reg_alpha=0.023264367107095424, colsample_bytree=0.35696028181869355,
                   subsample=0.8970783595901999, subsample_freq=1, random_state=SEED, verbose=-1)


def modelo_final():
    return Pipeline([("fila", FunctionTransformer(variables_fila)), ("auto", CarAgeDecades()),
                     ("cols", columnas()), ("sin_nan", FunctionTransformer(quitar_dummies_nan)),
                     ("winsor", WinsorizerP99(["AMT_INCOME_TOTAL", "AMT_CREDIT"])),
                     ("lgbm", LGBMClassifier(**LGBM_PARAMS))])


def logit(s):
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


# ---------------------------------------------------------------- explicación para el analista

ORIGINALES = ["NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "OCCUPATION_TYPE", "OWN_CAR_AGE"]

NOMBRES = {
    "EXT_MEAN": "Puntaje promedio de centrales de riesgo", "EXT_SOURCE_1": "Central de riesgo 1",
    "EXT_SOURCE_2": "Central de riesgo 2", "EXT_SOURCE_3": "Central de riesgo 3",
    "EXT_COUNT": "Centrales de riesgo con información", "CREDIT_TERM": "Cuota anual / monto del crédito",
    "CREDIT_GOODS_RATIO": "Crédito / precio del bien", "AMT_CREDIT": "Monto del crédito",
    "AMT_INCOME_TOTAL": "Ingreso anual", "DAYS_BIRTH": "Edad", "DAYS_EMPLOYED": "Antigüedad laboral",
    "DAYS_EMPLOYED_ANOM": "Sin empleo registrado (pensionista u otro)", "NAME_INCOME_TYPE": "Tipo de ingreso",
    "NAME_EDUCATION_TYPE": "Nivel educativo", "NAME_FAMILY_STATUS": "Estado civil",
    "OCCUPATION_TYPE": "Ocupación", "OWN_CAR_AGE": "Antigüedad del auto propio",
    "DAYS_ID_PUBLISH": "Días desde que renovó su documento de identidad",
    "REGION_POPULATION_RELATIVE": "Densidad poblacional de su región",
    "REGION_RATING_CLIENT_W_CITY": "Calificación de su región y ciudad",
    "NAME_CONTRACT_TYPE": "Tipo de crédito (efectivo o revolvente)",
    "OBS_30_CNT_SOCIAL_CIRCLE": "Conocidos con historial crediticio",
    "DEF_30_CNT_SOCIAL_CIRCLE": "Conocidos con atraso de 30 días",
    "DEF_60_CNT_SOCIAL_CIRCLE": "Conocidos con atraso de 60 días",
    "FLAG_WORK_PHONE": "Dio teléfono del trabajo", "FLAG_PHONE": "Dio teléfono fijo", "FLAG_EMAIL": "Dio correo electrónico",
}

# Consejo cuando la variable SUBE el riesgo. Solo variables sobre las que el cliente o la caja pueden actuar.
CONSEJOS = {
    "EXT_MEAN": "Mejorar su historial en las centrales de riesgo: pagar a tiempo y regularizar deudas vencidas antes de volver a solicitar.",
    "EXT_SOURCE_1": "Mejorar su historial en las centrales de riesgo: pagar a tiempo y regularizar deudas vencidas antes de volver a solicitar.",
    "EXT_SOURCE_2": "Mejorar su historial en las centrales de riesgo: pagar a tiempo y regularizar deudas vencidas antes de volver a solicitar.",
    "EXT_SOURCE_3": "Mejorar su historial en las centrales de riesgo: pagar a tiempo y regularizar deudas vencidas antes de volver a solicitar.",
    "EXT_COUNT": "Construir historial crediticio formal (por ejemplo, un producto pequeño pagado a tiempo).",
    "CREDIT_TERM": "Revisar el plazo del crédito: la relación entre la cuota y el monto pesa en el riesgo; simular otros plazos y elegir una cuota sostenible.",
    "CREDIT_GOODS_RATIO": "Aportar una cuota inicial para financiar menos del valor del bien.",
    "AMT_CREDIT": "Solicitar un monto menor o fraccionar el financiamiento.",
    "AMT_INCOME_TOTAL": "Sustentar ingresos adicionales (boletas, recibos) o sumar un codeudor.",
    "DAYS_EMPLOYED": "Acumular más antigüedad laboral o presentar constancia de trabajo estable.",
    "DAYS_EMPLOYED_ANOM": "Sustentar su fuente de ingreso estable (pensión, alquileres, negocio).",
    "NAME_CONTRACT_TYPE": "Evaluar un crédito en cuotas fijas en lugar de una línea revolvente.",
    "DAYS_ID_PUBLISH": "Mantener actualizados su documento de identidad y sus datos personales.",
    "FLAG_PHONE": "Registrar un teléfono fijo o de referencia verificable.",
    "FLAG_WORK_PHONE": "Registrar un teléfono de trabajo verificable.",
    "FLAG_EMAIL": "Registrar un correo electrónico de contacto.",
}


def _variable(col):
    return next((o for o in ORIGINALES if col.startswith(o + "_")), col)


def semaforo(p):
    if p < 0.08:
        return "VERDE", "Aprobar"
    if p < 0.20:
        return "AMARILLO", "Revisar con analista"
    return "ROJO", "Rechazar"


def evaluar(bundle, X):
    """X: DataFrame con las columnas ENTRADAS. Devuelve una lista de dicts, uno por fila."""
    pipe, (a, b) = bundle["modelo"], bundle["platt"]
    Xt = pipe[:-1].transform(X[ENTRADAS])
    s = pipe[-1].predict_proba(Xt)[:, 1]
    p = 1 / (1 + np.exp(-(a * logit(s) + b)))  # probabilidad calibrada (Platt)
    contrib = pipe[-1].booster_.predict(Xt, pred_contrib=True)[:, :-1]  # SHAP exactos de LightGBM
    sv = pd.DataFrame(contrib, columns=Xt.columns).T.groupby(_variable).sum().T

    salida = []
    for i in range(len(X)):
        fila = sv.iloc[i].sort_values(key=abs, ascending=False).head(5)
        color, decision = semaforo(p[i])
        top = [{"variable": v, "nombre": NOMBRES.get(v, v), "shap": round(float(x), 4),
                "efecto": "sube el riesgo" if x > 0 else "baja el riesgo"} for v, x in fila.items()]
        suben = sv.iloc[i][sv.iloc[i] > 0].sort_values(ascending=False)
        consejos = list(dict.fromkeys(CONSEJOS[v] for v in suben.index if v in CONSEJOS))[:3]
        salida.append({"probabilidad": round(float(p[i]), 4), "semaforo": color, "decision": decision,
                       "top_variables": top, "consejos": consejos})
    return salida
