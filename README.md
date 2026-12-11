# ChaskiRisk

Panel de riesgo crediticio explicable para el área de riesgos de cajas municipales (demo académica).
Como el *chaski* inca, lleva la señal a tiempo: probabilidad de incumplimiento, los motivos (SHAP)
y consejos concretos para que el cliente mejore.

**Demo:** https://chaskirisk.pages.dev · **API:** https://chaskirisk-api.onrender.com (`/docs`)

## Arquitectura (todo en planes gratuitos)

| Pieza | Dónde | Qué hace |
|---|---|---|
| `entrenar.py` | laptop, una vez | Reentrena el modelo final EXP-0069 (LightGBM, ROC-AUC 0.7701 en test), lo guarda y evalúa 5.000 clientes de prueba |
| Supabase | nube | Tablas `clientes` (muestra evaluada) y `evaluaciones` (historial en vivo), con RLS de solo lectura para la web |
| `api/` | Render, plan gratis (Docker) | FastAPI que evalúa a un solicitante nuevo en vivo y guarda la evaluación |
| `web/` | Cloudflare Pages | Página estática: cartera, cliente nuevo e historial |

## Semáforo

- Verde: probabilidad < 8 % → aprobar
- Amarillo: 8 % a 20 % → revisar con analista
- Rojo: ≥ 20 % → rechazar

La probabilidad está calibrada con Platt sobre puntajes fuera de fold. El analista toma la decisión final.

## Reproducir

```bash
pip install -r api/requirements.txt
python entrenar.py          # necesita data.csv en la carpeta superior (no se sube al repo)
python subir_muestra.py <SUPABASE_URL> <CLAVE_CON_PERMISO_DE_ESCRITURA>
```

Los datos originales (`data.csv`, 142 MB) no están en el repositorio.
