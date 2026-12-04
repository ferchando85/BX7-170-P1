"""Paires critiques et pires cas du détecteur dans les entrepôts JAMAIS vus (val).

Pour chaque image : prédictions (conf ≥ CONF) comparées à la vérité, appariées par IoU ≥ 0,5 sans regarder la classe. On obtient trois choses :
  · la matrice de confusion vérité → prédiction (y compris « fond » : pièce non vue, et fausses alertes sur le fond);
  · les PAIRES CRITIQUES : paires de classes que le détecteur intervertit, triées selon la fraction des pièces de l'une qu'il nomme comme
    l'autre. Ce sont les candidates à une deuxième étape (un classificateur sur le recadrage) ou à plus de données pour cette paire;
  · les PIRES CAS : les images avec le plus d'erreurs (à revoir à l'œil et, en données réelles, à envoyer en révision d'étiquettes).
Résultat : resultados/pares_criticos_<poids>.json.

Utilisation : python pares_criticos.py --pesos cache/modelos/kaggle_t4_80ep.pt [--n 750] [--imgsz 1280]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
CONF, IOU = 0.25, 0.5


def iou_m(a, b):
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (aa[:, None] + bb[None, :] - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--n", type=int, default=750)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    from ultralytics import YOLO
    from ultralytics.utils import YAML
    cfg = YAML.load(AQUI / "cache" / "dataset" / "data.yaml")
    nombres = [cfg["names"][k] for k in sorted(cfg["names"])] if isinstance(cfg["names"], dict) else list(cfg["names"])
    K = len(nombres)
    val = Path(cfg["path"]) / cfg["val"] if not Path(cfg["val"]).is_absolute() else Path(cfg["val"])
    imgs = sorted(p for p in val.glob("*") if p.suffix.lower() in (".jpg", ".png"))[:a.n]
    m = YOLO(a.pesos)
    M = np.zeros((K + 1, K + 1), int)                    # ligne = vérité (K = fond), colonne = prédiction (K = non vue)
    peores = []
    for p in imgs:
        lbl = Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")
        r = m.predict(str(p), imgsz=a.imgsz, conf=CONF, verbose=False)[0]
        h, w = r.orig_shape
        g = np.array([[float(v) for v in l.split()] for l in lbl.read_text().splitlines() if l.strip()]) if lbl.exists() else np.zeros((0, 5))
        gc = g[:, 0].astype(int) if len(g) else np.zeros(0, int)
        gb = np.c_[(g[:, 1] - g[:, 3] / 2) * w, (g[:, 2] - g[:, 4] / 2) * h, (g[:, 1] + g[:, 3] / 2) * w, (g[:, 2] + g[:, 4] / 2) * h] if len(g) else np.zeros((0, 4))
        pb, pc = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        usadas, err = set(), Counter()
        if len(gb) and len(pb):
            I = iou_m(gb, pb)
            for gi, pi in sorted(((gi, pi) for gi in range(len(gb)) for pi in range(len(pb)) if I[gi, pi] >= IOU), key=lambda t: -I[t]):
                if gi in usadas or ("p", pi) in usadas:
                    continue
                usadas |= {gi, ("p", pi)}
                M[gc[gi], pc[pi]] += 1
                if gc[gi] != pc[pi]:
                    err["confundida"] += 1
        for gi in range(len(gb)):
            if gi not in usadas:
                M[gc[gi], K] += 1; err["no_vista"] += 1
        for pi in range(len(pb)):
            if ("p", pi) not in usadas:
                M[K, pc[pi]] += 1; err["falsa"] += 1
        if err:
            peores.append(dict(imagen=p.name, errores=sum(err.values()), **err, piezas=int(len(gb))))
    tot = M[:K].sum(1)
    pares = []
    for i in range(K):
        for j in range(i + 1, K):
            a_b, b_a = M[i, j] / max(tot[i], 1), M[j, i] / max(tot[j], 1)
            if M[i, j] + M[j, i]:
                pares.append(dict(par=f"{nombres[i]} / {nombres[j]}", intercambios=int(M[i, j] + M[j, i]),
                                  frac_a_como_b=round(float(a_b), 4), frac_b_como_a=round(float(b_a), 4), peor=round(float(max(a_b, b_a)), 4)))
    pares.sort(key=lambda d: -d["peor"])
    por_clase = {nombres[i]: dict(piezas=int(tot[i]), bien=round(float(M[i, i] / max(tot[i], 1)), 4),
                                  no_vista=round(float(M[i, K] / max(tot[i], 1)), 4), confundida=round(float((tot[i] - M[i, i] - M[i, K]) / max(tot[i], 1)), 4),
                                  falsas_sobre_fondo=int(M[K, i])) for i in range(K)}
    out = dict(pesos=a.pesos, imagenes=len(imgs), conf=CONF, iou=IOU, por_clase=por_clase, pares_criticos=pares[:10],
               peores_imagenes=sorted(peores, key=lambda d: -d["errores"])[:15], matriz=dict(filas_verdad=nombres + ["fondo"],
               columnas_prediccion=nombres + ["no_vista"], valores=M.tolist()))
    f = AQUI / "resultados" / f"pares_criticos_{Path(a.pesos).stem}.json"
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(dict(por_clase=por_clase, pares=pares[:6]), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
