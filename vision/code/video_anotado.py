"""Vidéo annotée du suivi : chaque piste avec « no n · image : classe conf · moyenne : classe conf ».

« image » est ce que dit le détecteur dans CETTE image; « moyenne », la classe ayant le meilleur score moyen sur toutes les images de la piste
jusqu'à ce moment : c'est elle qui décide. On voit qu'une pièce qui sort sous un autre nom dans une image isolée garde le sien dans la
moyenne. Suiveur : celui du monde 3D de `pistas_video.py` (le meilleur mesuré), avec la bande de bord sans nouvelles pistes ombrée.
Seulement les pistes de ≥ N_MIN images.

Utilisation : python video_anotado.py --video s7000_der --pesos cache/modelos/kaggle_t4_80ep.pt --salida <hors du dépôt>/seguimiento.mp4 [--borde 0.15]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import detector as DET
import pistas_video as PV

# Noms des pièces affichés à l'écran, en français
PIECE_FR = {"rodamiento_608": "roulement 608", "rodamiento_6204": "roulement 6204", "tornillo_m5x16": "vis M5×16",
            "tornillo_m8x30": "vis M8×30", "tuerca_m8": "écrou M8", "arandela_m8": "rondelle M8", "polea_gt2_20t": "poulie GT2",
            "acoplamiento_5_8": "accouplement", "correa_gt2_200": "courroie GT2", "engranaje_m1_z20": "engrenage 20 dents"}
POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _police(t):
    try:
        return ImageFont.truetype(POLICE, t)
    except OSError:
        return ImageFont.load_default()


def _etiquette(d, x, y, lignes, coul, f):
    """Étiquette à fond plein au-dessus de la boîte (lisible sur n'importe quel fond)."""
    h = f.size + 4
    y = max(0, y - h * len(lignes) - 2)
    for i, t in enumerate(lignes):
        l, tp, r, b = d.textbbox((0, 0), t, font=f)
        d.rectangle([x, y + i * h, x + r - l + 8, y + (i + 1) * h], fill=(20, 20, 20) if i == 0 else coul)
        d.text((x + 4 - l, y + i * h + 2 - tp), t, font=f, fill=(255, 255, 255) if i == 0 else (0, 0, 0))


COLORES = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
           (210, 245, 60), (250, 190, 212)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="s7000_der")
    ap.add_argument("--pesos", default="cache/modelos/kaggle_t4_80ep.pt")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--borde", type=float, default=0.15)
    ap.add_argument("--escala", type=float, default=0.75)
    a = ap.parse_args()
    PV.BORDE = a.borde
    car = PV.VIDEOS / a.video
    verdad = json.loads((car / "verdad.json").read_text())
    det = DET.DetectorYOLO(a.pesos, conf=PV.CONF_DET)
    dets = PV.detecciones(car, det)
    s = PV.Seguidor3D(len(DET.SKUS), verdad["K"])
    W, H = int(PV.ANCHO * a.escala), int(PV.ALTO * a.escala)
    vw = cv2.VideoWriter(a.salida, cv2.VideoWriter_fourcc(*"mp4v"), verdad["fps"], (W, H))
    cambios = 0
    for k, ds in enumerate(dets):
        c = verdad["cuadros"][k]
        z = cv2.imread(str(car / f"{k:04d}_z.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        s.actualizar(k, (z, np.array(c["cam_t"]), np.array(c["cam_R"])), ds)
        img = cv2.imread(str(car / f"{k:04d}.jpg"))
        if a.borde > 0:
            sombra = img.copy()
            bx, by = int(a.borde * PV.ANCHO), int(a.borde * PV.ALTO)
            sombra[:, :bx] = sombra[:, -bx:] = 0
            sombra[:by] = sombra[-by:] = 0
            img = cv2.addWeighted(img, 0.75, sombra, 0.25, 0)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        f = _police(15)
        for p in s.todas:
            if k not in p.detectada or len(p.detectada) < PV.N_MIN:
                continue
            media = p.suma / len(p.detectada)
            ca = int(np.argmax(media))
            col = COLORES[p.id % len(COLORES)]
            x0, y0, x1, y1 = [int(v) for v in p.cajas[k]]
            d.rectangle([x0, y0, x1, y1], outline=col, width=4)
            v = lambda c: f"{c:.2f}".replace(".", ",")
            inst = f"image : {PIECE_FR.get(DET.SKUS[p.ultima_clase], DET.SKUS[p.ultima_clase])} {v(p.ultima_conf)}"
            avg = f"moyenne : {PIECE_FR.get(DET.SKUS[ca], DET.SKUS[ca])} {v(media[ca])}"
            if p.ultima_clase != ca:
                cambios += 1
            _etiquette(d, x0, y0, (f"no {p.id}", inst, avg), col, f)
        fb = _police(18)
        t = f"image {k}  ·  {verdad['fps']:.1f} images/s  ·  bande grise : aucune nouvelle piste".replace(".", ",", 1)
        d.rectangle([0, PV.ALTO - 34, PV.ANCHO, PV.ALTO], fill=(20, 20, 20))
        d.text((10, PV.ALTO - 30), t, font=fb, fill=(255, 255, 255))
        img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        vw.write(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA))
    vw.release()
    print(json.dumps(dict(video=a.video, cuadros=len(dets), pistas=sum(len(p.detectada) >= PV.N_MIN for p in s.todas),
                          images_ou_image_differe_de_moyenne=cambios, salida=a.salida)))


if __name__ == "__main__":
    main()
