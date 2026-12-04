"""H6 sans Jetson : latence du détecteur sur processeur (PyTorch et ONNX Runtime), imgsz 1280, images de validation.

Ce n'est pas H6 (le seuil est ≤ 50 ms sur le Jetson Orin Nano avec TensorRT FP16) : c'est le chiffre disponible tant qu'il n'y a pas de
Jetson, mesuré ici avec la machine au repos (sans entraînement ni mission en parallèle). Temps = prétraitement + inférence + NMS
d'Ultralytics, par image.

Utilisation : python latencia.py --pesos cache/modelos/<nom>.pt [--n 50] [--hilos 4] [--onnx]
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent


def medir(modelo, imgs, imgsz, n_calentar=5):
    for f in imgs[:n_calentar]:
        modelo.predict(str(f), imgsz=imgsz, verbose=False, device="cpu")
    ts = []
    for f in imgs:
        t0 = time.perf_counter()
        modelo.predict(str(f), imgsz=imgsz, verbose=False, device="cpu")
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return dict(n=len(ts), mediana_ms=round(float(np.median(ts)), 1), p90_ms=round(float(np.percentile(ts, 90)), 1),
                media_ms=round(float(ts.mean()), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--hilos", type=int, default=os.cpu_count())
    ap.add_argument("--onnx", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.hilos)
    from ultralytics import YOLO
    imgs = sorted((AQUI / "cache" / "dataset" / "images" / "val").glob("*.jpg"))[:a.n]
    out = dict(hito="H6 (sustituto en CPU: NO es H6)", fecha=time.strftime("%Y-%m-%d %H:%M"), pesos=Path(a.pesos).name,
               imgsz=a.imgsz, hilos=a.hilos, cpu=platform.processor() or platform.machine(), umbral_H6="≤ 50 ms en Jetson TensorRT FP16",
               H6="PENDIENTE (no hay Jetson)")
    out["pytorch"] = medir(YOLO(a.pesos), imgs, a.imgsz)
    if a.onnx:
        ruta = YOLO(a.pesos).export(format="onnx", imgsz=a.imgsz, dynamic=False, simplify=True)
        out["onnx"] = medir(YOLO(ruta, task="detect"), imgs, a.imgsz)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    (AQUI / "resultados" / f"h6_latencia_cpu_{Path(a.pesos).stem}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
