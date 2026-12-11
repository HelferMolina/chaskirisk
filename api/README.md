---
title: ChaskiRisk API
emoji: 🏃
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# ChaskiRisk API

Evalúa en vivo el riesgo de incumplimiento de un solicitante con el modelo LightGBM EXP-0069
(ROC-AUC 0.7701 en test). Devuelve la probabilidad calibrada, el semáforo, la decisión,
las 5 variables que más pesaron (SHAP) y consejos para mejorar.

- `GET /` estado del servicio
- `POST /evaluar` evalúa un solicitante (ver `/docs`)

Secretos del Space: `SUPABASE_URL` y `SUPABASE_SECRET_KEY` (para guardar cada evaluación).
