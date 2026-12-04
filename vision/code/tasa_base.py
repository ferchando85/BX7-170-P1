"""Taux de base et séparation des données : ce que le mAP de validation ne dit pas.

1. SÉPARATION PAR SCÈNE. Le jeu de données est découpé par entrepôt (un entrepôt entier en train ou en val, jamais réparti) : les images
   d'un même entrepôt se ressemblent beaucoup (mêmes bacs, mêmes pièces au même endroit, autre posture). On vérifie ici qu'aucun
   entrepôt n'est dans les deux partitions et on MESURE à quel point un découpage par image ment : le même modèle évalué sur des images
   d'entrepôts vus à l'entraînement (ce qui arriverait avec un découpage aléatoire par image) par rapport à des entrepôts jamais vus.

2. TAUX DE BASE. La question du robot est « la pièce X est-elle dans ce que je vois? ». Par image de validation et par classe X :
     sensibilité s = P(une détection de X qui correspond à un vrai X | X est dans l'image)
     fausse alerte f = P(une détection de X | X N'EST PAS dans l'image)
   (détections avec conf ≥ 0,5, celle de la règle de confirmation). Avec une prévalence π de la pièce dans les vues :
     précision(π) = π s / (π s + (1 − π) f)
   Dans le jeu de données, chaque pièce apparaît dans un tiers des images; dans un vrai entrepôt avec des centaines de références, la pièce
   cherchée est dans très peu de vues, et le même réseau avec le même f donne beaucoup plus de fausses alertes que de bonnes réponses.
   C'est pourquoi le robot ne décide pas sur une seule image : il exige 3 images à ≤ 8 cm en 3D (`seguimiento.py`), et le taux de fausses
   confirmations de la mission est mesuré à part (H5).

Utilisation : python tasa_base.py --pesos cache/modelos/x.pt [--n-fuga 750]  → resultados/tasa_base_<poids>.json et .png
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
DS = AQUI / "cache" / "dataset"
CONF = 0.5
PREVALENCIAS = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]


def almacen(f):
    return Path(f).name.split("_")[0]


def separacion():
    tr = {almacen(f) for f in (DS / "images" / "train").glob("*.jpg")}
    va = {almacen(f) for f in (DS / "images" / "val").glob("*.jpg")}
    return dict(almacenes_train=len(tr), almacenes_val=len(va), en_ambas=sorted(tr & va))


def fuga(modelo, n, imgsz):
    """mAP sur n images de train (entrepôts vus) par rapport à la partition val (entrepôts jamais vus)."""
    from ultralytics.utils import YAML
    imgs = sorted((DS / "images" / "train").glob("*.jpg"))
    random.Random(0).shuffle(imgs)
    lista = DS / "fuga_train.txt"
    lista.write_text("\n".join(str(p.resolve()) for p in imgs[:n]) + "\n")
    cfg = YAML.load(DS / "data.yaml")
    f = DS / "data_fuga.yaml"
    YAML.save(f, dict(cfg, val=str(lista.resolve())))
    out = {}
    for nombre, datos in (("almacenes_vistos", f), ("almacenes_no_vistos", DS / "data.yaml")):
        r = modelo.val(data=str(datos), split="val", imgsz=imgsz, batch=4, device="cpu", plots=False, verbose=False)
        out[nombre] = dict(map50=round(float(r.box.map50), 4), map50_95=round(float(r.box.map), 4), r=round(float(r.box.mr), 4))
    return out


def leer_verdad(f, W, H):
    out = []
    t = f.read_text().strip() if f.exists() else ""
    for linea in t.splitlines():
        c, x, y, w, h = map(float, linea.split())
        out.append((int(c), [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
    return out


def tasa_base(modelo, imgsz, nombres):
    import pistas_video as PV
    nc = len(nombres)
    pos, tp, neg, fa = np.zeros(nc), np.zeros(nc), np.zeros(nc), np.zeros(nc)
    imgs = sorted((DS / "images" / "val").glob("*.jpg"))
    for k in range(0, len(imgs), 8):
        lote = imgs[k:k + 8]
        for f, r in zip(lote, modelo.predict([str(x) for x in lote], imgsz=imgsz, conf=CONF, device="cpu", verbose=False)):
            H, W = r.orig_shape
            gt = leer_verdad(DS / "labels" / "val" / (f.stem + ".txt"), W, H)
            dets = [(int(c), b) for c, b in zip(r.boxes.cls.numpy(), r.boxes.xyxy.numpy())]
            for x in range(nc):
                G = [b for c, b in gt if c == x]
                D = [b for c, b in dets if c == x]
                if G:
                    pos[x] += 1
                    tp[x] += bool(PV.emparejar(D, G, 0.5)) if D else 0
                else:
                    neg[x] += 1
                    fa[x] += bool(D)
    s, f = tp / np.maximum(pos, 1), fa / np.maximum(neg, 1)
    clases = {}
    for x in range(nc):
        prec = {str(p): round(float(p * s[x] / max(p * s[x] + (1 - p) * f[x], 1e-12)), 4) for p in PREVALENCIAS}
        clases[nombres[x]] = dict(imagenes_con=int(pos[x]), imagenes_sin=int(neg[x]), sensibilidad=round(float(s[x]), 4),
                                  falsa_alarma=round(float(f[x]), 4), prevalencia_en_val=round(float(pos[x] / (pos[x] + neg[x])), 3),
                                  precision_segun_prevalencia=prec)
    return clases


def grafica(clases, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    for nombre, c in clases.items():
        ax.plot(PREVALENCIAS, [c["precision_segun_prevalencia"][str(p)] for p in PREVALENCIAS], marker="o", ms=3, lw=1.2, label=nombre)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Prévalence : part des vues où la pièce cherchée est présente")
    ax.set_ylabel("Précision d'une alerte « elle est ici » sur une seule image")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, ncol=2, frameon=False)
    ax.set_title("Une seule image : plus la pièce est rare, plus les fausses alertes dominent", fontsize=9)
    fig.tight_layout()
    fig.savefig(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--n-fuga", type=int, default=750)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.pesos)
    out = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), pesos=Path(a.pesos).name, conf=CONF, separacion=separacion())
    assert not out["separacion"]["en_ambas"], "hay almacenes en train y en val"
    out["fuga_por_cuadro"] = fuga(m, a.n_fuga, a.imgsz)
    out["por_clase"] = tasa_base(m, a.imgsz, [m.names[i] for i in range(len(m.names))])
    dest = AQUI / "resultados" / f"tasa_base_{Path(a.pesos).stem}.json"
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    grafica(out["por_clase"], dest.with_suffix(".png"))
    print(json.dumps({k: v for k, v in out.items() if k != "por_clase"}, indent=1, ensure_ascii=False))
    for n, c in out["por_clase"].items():
        print(f"{n:20s} s={c['sensibilidad']:.3f} f={c['falsa_alarma']:.4f} prec@1%={c['precision_segun_prevalencia']['0.01']:.3f}")
    print("->", dest)


if __name__ == "__main__":
    main()
