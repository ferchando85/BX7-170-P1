"""Détecteur de pièces : une interface pour le vrai modèle (Ultralytics .pt, .onnx ou .engine de TensorRT) et un faux détecteur pour les
tests du service (sans poids ni GPU).

detectar(rgb) → liste de Deteccion(clase, sku, conf, caja=(x0, y0, x1, y1)) en pixels de l'image d'entrée.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
SKUS = [p["sku"] for p in json.loads((AQUI / "catalogo.json").read_text())["piezas"]]


@dataclass
class Deteccion:
    clase: int
    sku: str
    conf: float
    caja: tuple

    def dict(self):
        d = asdict(self)
        d["caja"] = [round(float(v), 1) for v in self.caja]
        d["conf"] = round(float(self.conf), 4)
        return d


class DetectorYOLO:
    def __init__(self, pesos, imgsz=1280, conf=0.25, dispositivo="cpu"):
        from ultralytics import YOLO
        self.modelo = YOLO(str(pesos), task="detect")
        self.imgsz, self.conf, self.dispositivo = imgsz, conf, dispositivo
        self.version = Path(pesos).name

    def detectar(self, rgb):
        r = self.modelo.predict(np.ascontiguousarray(rgb[..., ::-1]), imgsz=self.imgsz, conf=self.conf, device=self.dispositivo,
                                verbose=False)[0]                     # Ultralytics attend du BGR dans les tableaux numpy
        b = r.boxes
        return [Deteccion(int(c), SKUS[int(c)], float(p), tuple(float(v) for v in xy))
                for c, p, xy in zip(b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy())]


class DetectorFalso:
    """Renvoie ce qu'on lui dit (tests) ou, par défaut, une boîte pour chaque tache rouge pure de l'image (classe 0)."""

    version = "falso-1"

    def __init__(self, fijas=None):
        self.fijas = fijas

    def detectar(self, rgb):
        if self.fijas is not None:
            return [Deteccion(c, SKUS[c], p, tuple(xy)) for c, p, xy in self.fijas]
        m = (rgb[..., 0] > 200) & (rgb[..., 1] < 50) & (rgb[..., 2] < 50)
        if not m.any():
            return []
        ys, xs = np.nonzero(m)
        return [Deteccion(0, SKUS[0], 0.9, (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)))]
