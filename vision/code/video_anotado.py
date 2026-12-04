"""Vidéo annotée du suivi : chaque piste avec « ID n · Inst : classe [conf] · Avg : classe [conf] ».

« Inst » est ce que dit le détecteur dans CETTE image; « Avg », la classe ayant le meilleur score moyen sur toutes les images de la piste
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

import detector as DET
import pistas_video as PV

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
        for p in s.todas:
            if k not in p.detectada or len(p.detectada) < PV.N_MIN:
                continue
            media = p.suma / len(p.detectada)
            ca = int(np.argmax(media))
            col = COLORES[p.id % len(COLORES)][::-1]
            x0, y0, x1, y1 = [int(v) for v in p.cajas[k]]
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
            inst = f"Inst: {DET.SKUS[p.ultima_clase]} [{p.ultima_conf:.2f}]"
            avg = f"Avg: {DET.SKUS[ca]} [{media[ca]:.2f}]"
            if p.ultima_clase != ca:
                cambios += 1
            for i, t in enumerate((f"ID {p.id}", inst, avg)):
                y = max(14, y0 - 6 - 16 * (2 - i))
                cv2.putText(img, t, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, t, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col if i else (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"cuadro {k}  ·  {verdad['fps']:.1f} cuadros/s  ·  franja gris: sin pistas nuevas", (10, PV.ALTO - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA))
    vw.release()
    print(json.dumps(dict(video=a.video, cuadros=len(dets), pistas=sum(len(p.detectada) >= PV.N_MIN for p in s.todas),
                          cuadros_en_que_inst_distinto_de_avg=cambios, salida=a.salida)))


if __name__ == "__main__":
    main()
