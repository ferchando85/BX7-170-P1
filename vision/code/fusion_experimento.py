"""Quelle règle combine le mieux plusieurs vues d'une pièce? Mesuré avec de vraies paires de vues de l'allée et un reflet ajouté à l'une d'elles.

Paires : pour chaque pièce des vidéos de l'allée (vérité de l'arbitre), deux images où elle est visible, séparées de ≥ SEPARACION images
(≈ 1 s de marche : un autre angle, comme la deuxième caméra d'un côté). Chaque vue donne la détection appariée à la pièce (IoU ≥ 0,5,
conf ≥ 0,25) ou rien. Deux conditions :
  · « propre » : les deux vues telles quelles;
  · « reflet » : on brûle un cercle autour de la pièce dans la vue B (luminosité ×3, saturée : le reflet spéculaire du métal) et on
    repasse le détecteur.
Règles comparées (fusion_vistas.clase_por_vistas) : « accord » (l'actuelle), « vote » pondéré par la confiance et « sûre » (une vue
≥ 0,75 décide). Mesure : parmi les paires où au moins une vue voit la pièce, combien sont bien décidées, mal décidées ou bloquées.

Utilisation : python fusion_experimento.py [--pares-por-pieza 2] → resultados/fusion_vistas_reglas.json
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

import detector as DET
import fusion_vistas as FV
import pistas_video as PV

AQUI = Path(__file__).resolve().parent
SEPARACION, CONF, IOU = 17, 0.25, 0.5
REGLAS = ("acuerdo", "votacion", "segura")


def vista(dets, caja):
    mejor = None
    for d in dets:
        if d["conf"] >= CONF and PV.iou(d["caja"], caja) >= IOU and (mejor is None or d["conf"] > mejor["conf"]):
            mejor = d
    return dict(clase=None, conf=0.0) if mejor is None else dict(clase=mejor["clase"], conf=mejor["conf"])


def brillo(img, caja, rng):
    x0, y0, x1, y1 = caja
    cx, cy = (x0 + x1) / 2 + rng.uniform(-0.3, 0.3) * (x1 - x0), (y0 + y1) / 2 + rng.uniform(-0.3, 0.3) * (y1 - y0)
    r = 0.9 * max(x1 - x0, y1 - y0)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    m = np.clip(1.4 - np.hypot(xx - cx, yy - cy) / r, 0, 1)[..., None]
    return np.clip(img.astype(np.float32) * (1 + 2 * m) + 120 * m, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", default=str(AQUI / "cache" / "modelos" / "kaggle_t4_80ep.pt"))
    ap.add_argument("--pares-por-pieza", type=int, default=2)
    a = ap.parse_args()
    rng = random.Random(0)
    nrng = np.random.default_rng(0)
    det = DET.DetectorYOLO(a.pesos, conf=0.1)
    res = {c: {r: dict(bien=0, mal=0, bloqueado=0) for r in REGLAS} for c in ("limpio", "brillo")}
    n_pares = 0
    vista_b_pierde = 0
    for car in sorted(PV.VIDEOS.glob("s*_*")):
        verdad = json.loads((car / "verdad.json").read_text())
        dets = json.loads((car / f"det_{Path(a.pesos).name}.json").read_text())
        apar = {}
        for c in verdad["cuadros"]:
            for o in c["objetos"]:
                apar.setdefault(o["pieza"], []).append((c["cuadro"], o))
        for pz, l in apar.items():
            pares = [(x, y) for i, x in enumerate(l) for y in l[i + 1:] if y[0] - x[0] >= SEPARACION]
            for (ka, oa), (kb, ob) in rng.sample(pares, min(a.pares_por_pieza, len(pares))):
                va, vb = vista(dets[ka], oa["caja"]), vista(dets[kb], ob["caja"])
                img = cv2.cvtColor(cv2.imread(str(car / f"{kb:04d}.jpg")), cv2.COLOR_BGR2RGB)
                vb2 = vista([dict(clase=d.clase, conf=d.conf, caja=list(d.caja)) for d in det.detectar(brillo(img, ob["caja"], nrng))], ob["caja"])
                if va["clase"] is None and vb["clase"] is None:
                    continue
                n_pares += 1
                vista_b_pierde += vb["clase"] is not None and vb2["clase"] is None
                for cond, vv in (("limpio", [va, vb]), ("brillo", [va, vb2])):
                    for r in REGLAS:
                        cl, est = FV.clase_por_vistas(vv, r)
                        k = "bloqueado" if est == "bloqueado" else ("bien" if cl == oa["clase"] else "mal")
                        res[cond][r][k] += 1
    out = dict(pesos=Path(a.pesos).name, pares=n_pares, separacion_cuadros=SEPARACION, umbral_seguro=FV.UMBRAL_SEGURO,
               vista_b_deja_de_ver_con_brillo=vista_b_pierde, resultados=res)
    (AQUI / "resultados" / "fusion_vistas_reglas.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
