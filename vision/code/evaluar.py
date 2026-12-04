"""H1 et H2 : mAP du détecteur et matrice de confusion par pièce.

  H1 (synthétique) : --datos cache/dataset/data.yaml --particion val     seuil mAP50-95 ≥ 0,80
  H2 (photos réelles, jamais utilisées pour l'entraînement) : --datos <réel>/data.yaml --particion test
                                                seuil mAP50 ≥ 0,70 sans ajustement · ≥ 0,85 avec ajustement sur photos réelles

Utilisation : python evaluar.py --pesos cache/modelos/<nom>.pt --hito H1 [--datos …] [--particion val] [--imgsz 1280]
     → resultados/<jalon>_<nom>.json (+ la matrice de confusion normalisée)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
UMBRAL = {"H1": ("map50_95", 0.80), "H2": ("map50", 0.70), "H2_afinado": ("map50", 0.85)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--hito", default="H1", choices=list(UMBRAL))
    ap.add_argument("--datos", default=str(AQUI / "cache" / "dataset" / "data.yaml"))
    ap.add_argument("--particion", default="val")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--dispositivo", default="cpu")
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.pesos)
    t0 = time.time()
    r = m.val(data=a.datos, split=a.particion, imgsz=a.imgsz, device=a.dispositivo, batch=4, plots=False, verbose=False,
              project=str(AQUI / "cache" / "val"), name=Path(a.pesos).stem, exist_ok=True)
    nombres = r.names
    por_clase = {}
    for i, c in enumerate(r.box.ap_class_index):
        por_clase[nombres[int(c)]] = dict(p=round(float(r.box.p[i]), 4), r=round(float(r.box.r[i]), 4),
                                          map50=round(float(r.box.ap50[i]), 4), map50_95=round(float(r.box.ap[i]), 4))
    cm = r.confusion_matrix.matrix                     # (nc+1) × (nc+1) : lignes = prédit, colonnes = vérité (fond à la fin)
    col = cm.sum(0, keepdims=True)
    cmn = np.divide(cm, col, out=np.zeros_like(cm), where=col > 0)
    met = dict(map50=round(float(r.box.map50), 4), map50_95=round(float(r.box.map), 4), p=round(float(r.box.mp), 4),
               r=round(float(r.box.mr), 4))
    clave, umbral = UMBRAL[a.hito]
    out = dict(hito=a.hito, fecha=time.strftime("%Y-%m-%d %H:%M"), pesos=a.pesos, datos=str(Path(a.datos).resolve().relative_to(AQUI)) if Path(a.datos).resolve().is_relative_to(AQUI) else Path(a.datos).name, particion=a.particion, imgsz=a.imgsz,
               metricas=met, umbral={clave: umbral}, cumple=bool(met[clave] >= umbral), por_clase=por_clase,
               confusion_normalizada=dict(orden=[nombres[i] for i in range(len(nombres))] + ["fondo"], filas_predicho=cmn.round(3).tolist()),
               velocidad_ms=r.speed, segundos=round(time.time() - t0, 1))
    f = AQUI / "resultados" / f"{a.hito.lower()}_{Path(a.pesos).stem}.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "confusion_normalizada"}, indent=1))
    print("->", f)


if __name__ == "__main__":
    main()
