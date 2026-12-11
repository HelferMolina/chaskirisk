"""Sube muestra_clientes.json a la tabla clientes de Supabase en lotes de 500 (se corre una vez)."""
import json
import sys
import urllib.request
from pathlib import Path

URL, KEY = sys.argv[1], sys.argv[2]
filas = json.loads((Path(__file__).parent / "muestra_clientes.json").read_text(encoding="utf-8"))
for i in range(0, len(filas), 500):
    req = urllib.request.Request(f"{URL}/rest/v1/clientes", method="POST",
                                 data=json.dumps(filas[i:i + 500]).encode(),
                                 headers={"apikey": KEY, "Content-Type": "application/json",
                                          "Prefer": "return=minimal"})
    urllib.request.urlopen(req).read()
    print(f"{min(i + 500, len(filas))} / {len(filas)}")
