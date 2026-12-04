"""La TAILLE mesurée avec la profondeur sépare-t-elle les pièces qui se ressemblent? (exercice E13)

Pour chaque pièce vue dans les vidéos de l'allée (boîte de vérité de l'arbitre, pour ne mesurer que la taille et pas le détecteur) :
distance = 20e centile de la profondeur valide dans la boîte (la face avant, pas le fond du bac), et taille = plus grand côté de la boîte
en pixels × distance / focale. On compare avec la plus grande cote du catalogue et, pour chaque paire que le détecteur confond
(pares_criticos.py) plus celles de taille évidente (M5/M8, 608/6204, écrou/rondelle), on mesure la justesse d'un seuil de taille choisi
sans la vidéo testée (une vidéo laissée de côté, une à la fois). Une pièce peut être vue de chant, de face ou masquée : la boîte donne le
plus grand côté PROJETÉ, d'où l'utilisation de la médiane de chaque piste d'images, et non d'une seule image.

Utilisation : python tamano_profundidad.py → resultados/e13_tamano.json
"""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
VIDEOS = AQUI / "cache" / "videos"
SKUS = ["rodamiento_608", "rodamiento_6204", "tornillo_m5x16", "tornillo_m8x30", "tuerca_m8", "arandela_m8", "polea_gt2_20t",
        "acoplamiento_5_8", "correa_gt2_200", "engranaje_m1_z20"]
COTA_MAYOR_MM = {0: 22, 1: 47, 2: 21, 3: 38, 4: 15, 5: 17, 6: 16, 7: 25, 8: 64, 9: 22}   # 4 : entre sommets de l'hexagone (13/cos30)
PARES = [(7, 9), (0, 6), (6, 7), (5, 0), (2, 3), (0, 1), (4, 5)]
MIN_CUADROS = 3


def medir_videos():
    por_pieza = defaultdict(list)          # (vidéo, pièce) → [mm]
    clase = {}
    for car in sorted(VIDEOS.glob("s*_*")):
        v = json.loads((car / "verdad.json").read_text())
        f = v["K"][0][0]
        for c in v["cuadros"]:
            if not c["objetos"]:
                continue
            z = cv2.imread(str(car / f"{c['cuadro']:04d}_z.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
            for o in c["objetos"]:
                x0, y0, x1, y1 = o["caja"]
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                zz = z[y0:y1, x0:x1]
                zz = zz[(zz > 0.1) & (zz < 5)]
                if zz.size < 4:
                    continue
                d = float(np.percentile(zz, 20))
                por_pieza[(car.name, o["pieza"])].append(max(x1 - x0, y1 - y0) * d / f * 1000)
                clase[(car.name, o["pieza"])] = o["clase"]
    filas = [dict(video=k[0], pieza=k[1], clase=clase[k], n=len(v), mm=float(np.median(v))) for k, v in por_pieza.items() if len(v) >= MIN_CUADROS]
    return filas


def umbral(a, b):
    """Meilleur seuil entre deux listes de tailles (a : classe attendue la plus petite). → (seuil, justesse)."""
    xs = sorted(set(a) | set(b))
    best = (None, 0.0)
    for t in xs:
        ok = (sum(x <= t for x in a) + sum(x > t for x in b)) / (len(a) + len(b))
        if ok > best[1]:
            best = (t, ok)
    return best


def main():
    filas = medir_videos()
    videos = sorted({f["video"] for f in filas})
    por_clase = {}
    for c in range(10):
        v = [f["mm"] for f in filas if f["clase"] == c]
        if v:
            por_clase[SKUS[c]] = dict(piezas=len(v), cota_mayor_mm=COTA_MAYOR_MM[c], mediana_mm=round(float(np.median(v)), 1),
                                      p10_mm=round(float(np.percentile(v, 10)), 1), p90_mm=round(float(np.percentile(v, 90)), 1))
    pares = []
    for i, j in PARES:
        if COTA_MAYOR_MM[i] > COTA_MAYOR_MM[j]:
            i, j = j, i
        n = [sum(f["clase"] == c for f in filas) for c in (i, j)]
        if min(n) < 3:
            pares.append(dict(par=f"{SKUS[i]} / {SKUS[j]}", piezas=n, nota="menos de 3 piezas de una de las dos: sin medir"))
            continue
        bien = tot = 0
        for vid in videos:
            ent = [[f["mm"] for f in filas if f["clase"] == c and f["video"] != vid] for c in (i, j)]
            pru = [[f["mm"] for f in filas if f["clase"] == c and f["video"] == vid] for c in (i, j)]
            if not (pru[0] or pru[1]) or not (ent[0] and ent[1]):
                continue
            t, _ = umbral(*ent)
            bien += sum(x <= t for x in pru[0]) + sum(x > t for x in pru[1])
            tot += len(pru[0]) + len(pru[1])
        t, _ = umbral(*[[f["mm"] for f in filas if f["clase"] == c] for c in (i, j)])
        pares.append(dict(par=f"{SKUS[i]} / {SKUS[j]}", cotas_mm=[COTA_MAYOR_MM[i], COTA_MAYOR_MM[j]], piezas=n, umbral_mm=round(t, 1),
                          acierto_video_fuera=round(bien / tot, 3), probadas=tot))
    out = dict(ejercicio="E13", metodo="lado mayor de la caja de verdad × percentil 20 de la profundidad / focal; mediana por pista",
               piezas=len(filas), videos=len(videos), por_clase=por_clase, pares=pares)
    (AQUI / "resultados" / "e13_tamano.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
