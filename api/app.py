"""ChaskiRisk API: evalúa un solicitante nuevo en vivo con el modelo EXP-0069.

POST /evaluar  -> probabilidad calibrada, semáforo, decisión, top-5 SHAP y consejos.
Cada evaluación se guarda en Supabase (tabla evaluaciones) con la clave secreta del servidor.
"""
import os
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from modelo import evaluar

BUNDLE = joblib.load(Path(__file__).parent / "chaskirisk_modelo.joblib")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_SECRET_KEY")  # variable de entorno en Render, nunca en el repo

app = FastAPI(title="ChaskiRisk API", version=BUNDLE["version"])
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Solicitante(BaseModel):
    """Datos que llena el analista. Los montos van en la moneda del dataset original."""
    edad: int = Field(ge=18, le=80)
    anios_empleo: Optional[float] = Field(None, ge=0, le=50, description="Vacío si es pensionista o sin empleo")
    ingreso_anual: float = Field(gt=0)
    monto_credito: float = Field(gt=0)
    cuota_anual: float = Field(gt=0)
    precio_bien: Optional[float] = Field(None, gt=0)
    tipo_credito: Literal["Cash loans", "Revolving loans"] = "Cash loans"
    tipo_ingreso: str = "Working"
    educacion: str = "Secondary / secondary special"
    estado_civil: str = "Married"
    ocupacion: Optional[str] = None
    tiene_auto: bool = False
    antiguedad_auto: Optional[float] = Field(None, ge=0, le=60)
    central_1: Optional[float] = Field(None, ge=0, le=1)
    central_2: Optional[float] = Field(None, ge=0, le=1)
    central_3: Optional[float] = Field(None, ge=0, le=1)
    calificacion_region: int = Field(2, ge=1, le=3)
    densidad_region: float = 0.0188  # mediana del dataset
    anios_documento: float = Field(8.0, ge=0, le=70)
    telefono_trabajo: bool = False
    telefono_fijo: bool = False
    correo: bool = False
    conocidos_con_historial: int = 0
    conocidos_atraso_30: int = 0
    conocidos_atraso_60: int = 0


def a_columnas(s: Solicitante) -> pd.DataFrame:
    fila = {
        "NAME_CONTRACT_TYPE": s.tipo_credito, "FLAG_OWN_CAR": "Y" if s.tiene_auto else "N",
        "OWN_CAR_AGE": s.antiguedad_auto if s.tiene_auto else None,
        "AMT_INCOME_TOTAL": s.ingreso_anual, "AMT_CREDIT": s.monto_credito, "AMT_ANNUITY": s.cuota_anual,
        "AMT_GOODS_PRICE": s.precio_bien or s.monto_credito,
        "NAME_INCOME_TYPE": s.tipo_ingreso, "NAME_EDUCATION_TYPE": s.educacion,
        "NAME_FAMILY_STATUS": s.estado_civil, "OCCUPATION_TYPE": s.ocupacion,
        "DAYS_BIRTH": -s.edad * 365, "DAYS_EMPLOYED": 365243 if s.anios_empleo is None else -s.anios_empleo * 365,
        "DAYS_ID_PUBLISH": -s.anios_documento * 365, "REGION_POPULATION_RELATIVE": s.densidad_region,
        "REGION_RATING_CLIENT_W_CITY": s.calificacion_region,
        "FLAG_WORK_PHONE": int(s.telefono_trabajo), "FLAG_PHONE": int(s.telefono_fijo), "FLAG_EMAIL": int(s.correo),
        "OBS_30_CNT_SOCIAL_CIRCLE": s.conocidos_con_historial, "DEF_30_CNT_SOCIAL_CIRCLE": s.conocidos_atraso_30,
        "DEF_60_CNT_SOCIAL_CIRCLE": s.conocidos_atraso_60,
        "EXT_SOURCE_1": s.central_1, "EXT_SOURCE_2": s.central_2, "EXT_SOURCE_3": s.central_3,
    }
    X = pd.DataFrame([fila])
    num = [c for c in X.columns if c not in ("NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "NAME_INCOME_TYPE",
                                             "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "OCCUPATION_TYPE")]
    X[num] = X[num].astype(float)
    return X


@app.get("/")
def salud():
    return {"servicio": "ChaskiRisk", "modelo": BUNDLE["version"], "auc_test": BUNDLE["auc_test"]}


@app.post("/evaluar")
def evaluar_solicitante(s: Solicitante):
    r = evaluar(BUNDLE, a_columnas(s))[0]
    guardado = False
    if SUPABASE_URL and SUPABASE_KEY:
        try:
            headers = {"apikey": SUPABASE_KEY, "Content-Type": "application/json", "Prefer": "return=minimal"}
            if not SUPABASE_KEY.startswith("sb_"):  # clave service_role antigua (JWT)
                headers["Authorization"] = f"Bearer {SUPABASE_KEY}"
            resp = requests.post(f"{SUPABASE_URL}/rest/v1/evaluaciones", timeout=5, headers=headers,
                                 json={"datos": s.model_dump(), **r})
            guardado = resp.ok
        except requests.RequestException:
            pass
    return {**r, "guardado": guardado}
