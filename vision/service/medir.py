"""Latence de bout en bout du service (E9) : requête HTTP → réponse, avec le vrai détecteur, sur cette machine.

Mesure /detectar et /buscar (image 1280×800 + profondeur png 16 bits, comme la Gemini 335L) sur des images des vidéos de l'allée, ainsi
que /vista. Sépare le temps du détecteur (celui que renvoie la réponse) du total (décodage, qualité, révision, localisation, sérialisation).
Ce n'est pas H6 : sur le Jetson tout change; ce sera publié avec le matériel.

Utilisation (depuis le dossier de la vision) : P22_PESOS=cache/modelos/kaggle_t4_80ep.pt python -m servicio.medir [--n 30]
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from servicio import app as APP

AQUI = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    cl = TestClient(APP.app)
    cuadros = sorted((AQUI / "cache" / "videos").glob("s*/[0-9][0-9][0-9][0-9].jpg"))[:: 37][: a.n]
    K = [[640.0, 0, 640], [0, 640.0, 400], [0, 0, 1]]
    cam = json.dumps({"K": K, "t": [0, 0, 1.5], "R": np.eye(3).tolist()})
    cl.get("/salud")
    img0 = cuadros[0].read_bytes()
    cl.post("/detectar", files={"imagen": ("a.jpg", img0, "image/jpeg")})              # préchauffage
    det_tot, det_red, bus_tot, bus_red = [], [], [], []
    for p in cuadros:
        im, z = p.read_bytes(), p.with_name(p.stem + "_z.png").read_bytes()
        t0 = time.perf_counter()
        r = cl.post("/detectar", files={"imagen": ("a.jpg", im, "image/jpeg")}).json()
        det_tot.append((time.perf_counter() - t0) * 1000)
        det_red.append(r["ms"])
        t0 = time.perf_counter()
        r = cl.post("/buscar?pieza=engranaje_m1_z20", files={"imagen": ("a.jpg", im, "image/jpeg"), "profundidad": ("z.png", z, "image/png")},
                    data={"camara": cam}).json()
        bus_tot.append((time.perf_counter() - t0) * 1000)
        bus_red.append(r["ms"])
    man = json.loads((AQUI / "cache" / "almacenes" / "almacen_1.json").read_text())
    vt = []
    for _ in range(10):
        t0 = time.perf_counter()
        cl.post("/vista", json={"almacen": man, "resultado": {"sku": "tuerca_m8", "respuesta": "no está"}})
        vt.append((time.perf_counter() - t0) * 1000)

    def med(v):
        return dict(mediana_ms=round(float(np.median(v)), 1), p90_ms=round(float(np.percentile(v, 90)), 1))

    out = dict(ejercicio="E9", fecha=time.strftime("%Y-%m-%d %H:%M"), modelo=os.environ.get("P22_PESOS", "falso"),
               hardware=dict(cpu=platform.processor() or platform.machine(), hilos=os.cpu_count(), gpu=None), cuadros=len(cuadros),
               imagen="1280×800 jpg + profundidad png 16 bits",
               detectar=dict(total=med(det_tot), detector=med(det_red)), buscar=dict(total=med(bus_tot), detector=med(bus_red)),
               vista=med(vt), nota="CPU, sin TensorRT: no es H6 (Jetson). El resto del camino (total − detector) es lo que se suma al detector en cualquier máquina.")
    (AQUI / "resultados" / "e09_servicio.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
