"""Paso 1 y 2 de ChaskiRisk (se corre una vez en la laptop).

1. Reentrena EXP-0069 con la misma partición del proyecto y recalcula la calibración Platt
   con los puntajes fuera de fold (5 folds, semilla 42).
2. Guarda el modelo en api/chaskirisk_modelo.joblib.
3. Evalúa 5.000 clientes de TEST (el modelo nunca los vio) y guarda muestra_clientes.json para Supabase.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI / "api"))
from modelo import ENTRADAS, SEED, evaluar, logit, modelo_final  # noqa: E402

df = pd.read_csv(AQUI.parent / "data.csv", sep=";", na_values="XNA")
X, y = df.drop(columns="TARGET"), df["TARGET"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

# Puntajes fuera de fold para la calibración (y control: deben reproducir el AUC registrado)
oof = np.zeros(len(y_train))
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_train, y_train)):
    m = modelo_final().fit(X_train.iloc[tr], y_train.iloc[tr])
    oof[va] = m.predict_proba(X_train.iloc[va])[:, 1]
    print(f"fold {k + 1}: ROC-AUC = {roc_auc_score(y_train.iloc[va], oof[va]):.4f}", flush=True)
platt = LogisticRegression(C=1e10).fit(logit(oof).reshape(-1, 1), y_train)
a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
print(f"Platt: pendiente = {a:.3f}  intercepto = {b:.3f}")

final = modelo_final().fit(X_train, y_train)
auc_test = roc_auc_score(y_test, final.predict_proba(X_test)[:, 1])
print(f"ROC-AUC test = {auc_test:.4f} (registrado: 0.7701)")

bundle = {"modelo": final, "platt": (a, b), "version": "EXP-0069", "auc_test": round(auc_test, 4)}
joblib.dump(bundle, AQUI / "api" / "chaskirisk_modelo.joblib", compress=3)

# Muestra para el panel: 5.000 clientes de test, estratificada para conservar la prevalencia
muestra, _ = train_test_split(X_test.assign(TARGET=y_test), train_size=5000, stratify=y_test, random_state=SEED)
res = evaluar(bundle, muestra)
filas = []
for (_, r), e in zip(muestra.iterrows(), res):
    filas.append({
        "sk_id_curr": int(r["SK_ID_CURR"]),
        "edad": int(-r["DAYS_BIRTH"] // 365),
        "ingreso_anual": float(r["AMT_INCOME_TOTAL"]),
        "monto_credito": float(r["AMT_CREDIT"]),
        "cuota_anual": None if pd.isna(r["AMT_ANNUITY"]) else float(r["AMT_ANNUITY"]),
        "tipo_ingreso": r["NAME_INCOME_TYPE"],
        "ocupacion": None if pd.isna(r["OCCUPATION_TYPE"]) else r["OCCUPATION_TYPE"],
        "incumplio_real": int(r["TARGET"]),
        **e,
        "datos": {c: (None if pd.isna(r[c]) else (r[c].item() if hasattr(r[c], "item") else r[c])) for c in ENTRADAS},
    })
(AQUI / "muestra_clientes.json").write_text(json.dumps(filas, ensure_ascii=False), encoding="utf-8")
print(f"Muestra: {len(filas)} clientes; semáforo:", pd.Series([f['semaforo'] for f in filas]).value_counts().to_dict())
print(f"AUC en la muestra = {roc_auc_score(muestra['TARGET'], [f['probabilidad'] for f in filas]):.4f}")
