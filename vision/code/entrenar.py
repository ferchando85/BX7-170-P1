"""Entraîne le détecteur (Ultralytics YOLO11) sur le jeu de données de `generar_dataset.py`.

En local sur processeur pour vérifier la chaîne; sur Kaggle (T4) pour le véritable entraînement (`kaggle/`). Part des poids COCO publics
d'Ultralytics (`yolo11n.pt`, AGPL-3.0) et les ajuste sur nos 10 classes.

Pourquoi imgsz 1280 : la Gemini 335L donne du 1280×800 et les petites pièces (vis M5, rondelle) occupent 10–25 px à 0,5–1 m avec son
champ de 94°; à 640, elles tomberaient à 5–12 px. Le prix est un calcul ~4× plus lourd par image qu'à 640.

Utilisation : python entrenar.py --datos cache/dataset/data.yaml --epocas 60 [--modelo yolo11n.pt] [--imgsz 1280] [--lote 8] [--dispositivo cpu|0]
     → cache/entrenos/<nom>/ (poids et courbes d'Ultralytics) et resultados/entrenamiento_<nom>.json
"""
import argparse
import json
import platform
import shutil
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default=str(AQUI / "cache" / "dataset" / "data.yaml"))
    ap.add_argument("--modelo", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--dispositivo", default="cpu")
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--fraccion", type=float, default=1.0, help="fraction du jeu d'entraînement à utiliser (essais courts)")
    ap.add_argument("--trabajadores", type=int, default=4)
    ap.add_argument("--paciencia", type=int, default=20)
    a = ap.parse_args()
    from ultralytics import YOLO
    import torch
    nombre = a.nombre or f"{Path(a.modelo).stem}_{a.imgsz}_{time.strftime('%Y%m%d_%H%M')}"
    proyecto = AQUI / "cache" / "entrenos"
    t0 = time.time()
    modelo = YOLO(a.modelo)
    r = modelo.train(data=a.datos, imgsz=a.imgsz, epochs=a.epocas, batch=a.lote, device=a.dispositivo, project=str(proyecto),
                     name=nombre, exist_ok=True, fraction=a.fraccion, workers=a.trabajadores, patience=a.paciencia, seed=0,
                     deterministic=True, plots=True,
                     # augmentations : la couleur et la lumière varient déjà au rendu; ici, géométrie et mosaïque
                     hsv_h=0.01, hsv_s=0.4, hsv_v=0.3, degrees=0.0, translate=0.1, scale=0.3, fliplr=0.5, mosaic=1.0, close_mosaic=10)
    dur = time.time() - t0
    carpeta = proyecto / nombre
    best = carpeta / "weights" / "best.pt"
    met = {k: float(v) for k, v in (r.results_dict if r is not None else {}).items()}
    out = dict(nombre=nombre, fecha=time.strftime("%Y-%m-%d %H:%M"), modelo_base=a.modelo, imgsz=a.imgsz, epocas=a.epocas, lote=a.lote,
               fraccion=a.fraccion, dispositivo=a.dispositivo, maquina=platform.processor() or platform.machine(),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() and a.dispositivo != "cpu" else None,
               segundos=round(dur, 1), metricas_val=met, pesos=str(best.relative_to(AQUI)) if best.exists() else None,
               datos=a.datos)
    res = AQUI / "resultados"
    res.mkdir(exist_ok=True)
    (res / f"entrenamiento_{nombre}.json").write_text(json.dumps(out, indent=1))
    if best.exists():
        dst = AQUI / "cache" / "modelos" / f"{nombre}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, dst)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
