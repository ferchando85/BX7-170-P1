"""Évalue le détecteur des photos réelles sur les séances jamais vues et dessine chaque prédiction.

Pour chaque photo de vérification : les boîtes du détecteur (confiance ≥ 0,4) sont appariées aux boîtes tracées à la main
(recouvrement IoU ≥ 0,5, la plus sûre d'abord). Résultat de chaque boîte : ✔ juste (bonne pièce), ✘ mal nommée (avec la bonne
réponse), ✘ fausse alerte (aucune pièce là); les pièces non trouvées sont encadrées en blanc. Écrit une image par photo et
resultats/par_photo.json; les mesures globales (mAP) viennent de la validation Ultralytics sur la même partie « test ».

Utilisation : python evaluer.py --poids <last.pt> --donnees <dossier du jeu> --figures <dossier de sortie>
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

AQUI = Path(__file__).resolve().parent
POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = {"caja_reductora": "boîtier de réducteur", "engranaje_fibra": "engrenage en fibre", "engranaje_metalico": "engrenage métallique",
      "engranaje_salida": "engrenage de sortie", "motorreductor": "motoréducteur", "motor_ventilador": "moteur de ventilateur",
      "reten": "joint d'étanchéité"}
COUL = {"caja_reductora": (46, 204, 64), "engranaje_fibra": (255, 220, 0), "engranaje_metalico": (240, 18, 190),
        "engranaje_salida": (0, 116, 217), "motorreductor": (255, 133, 27), "motor_ventilador": (57, 204, 204), "reten": (255, 65, 54)}
ROUGE, BLANC = (220, 20, 20), (255, 255, 255)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0.0


def boite(im, xyxy, texte, coul, ep, taille):
    """Boîte épaisse avec une étiquette à fond plein, lisible sur n'importe quelle photo."""
    d = ImageDraw.Draw(im)
    W = im.width
    x0, y0, x1, y1 = [int(v) for v in xyxy]
    d.rectangle([x0, y0, x1, y1], outline=coul, width=ep)
    f = ImageFont.truetype(POLICE, taille)
    l, t, r, b = d.textbbox((0, 0), texte, font=f)
    pad = max(3, taille // 5)
    ty = y0 - (b - t) - 2 * pad
    if ty < 0:
        ty = y0 + ep
    tx = min(max(0, x0), W - (r - l) - 2 * pad)
    d.rectangle([tx, ty, tx + (r - l) + 2 * pad, ty + (b - t) + 2 * pad], fill=coul)
    d.text((tx + pad - l, ty + pad - t), texte, font=f, fill=(0, 0, 0) if sum(coul) > 380 else BLANC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poids", required=True)
    ap.add_argument("--donnees", required=True)
    ap.add_argument("--figures", required=True)
    ap.add_argument("--seuil", type=float, default=0.4)
    a = ap.parse_args()
    m = YOLO(a.poids)
    noms = m.names
    sortie = Path(a.figures)
    sortie.mkdir(parents=True, exist_ok=True)
    bilan = []
    for p in sorted((Path(a.donnees) / "test" / "images").glob("*.jpg")):
        im = Image.open(p).convert("RGB")
        W, H = im.size
        verite = []
        for ligne in (p.parent.parent / "labels" / (p.stem + ".txt")).read_text().splitlines():
            c, x, y, w, h = map(float, ligne.split())
            verite.append((noms[int(c)], [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
        r = m.predict(str(p), imgsz=640, conf=a.seuil, device="cpu", verbose=False)[0]
        preds = sorted([(noms[int(c)], b.tolist(), float(s)) for c, b, s in zip(r.boxes.cls, r.boxes.xyxy, r.boxes.conf)],
                       key=lambda t: -t[2])
        prises, dessins = set(), []
        justes = mal = fausses = 0
        for c, b, s in preds:
            libres = [k for k in range(len(verite)) if k not in prises]
            j = max(libres, key=lambda k: iou(b, verite[k][1]), default=None)
            if j is not None and iou(b, verite[j][1]) >= 0.5:
                prises.add(j)
                if verite[j][0] == c:
                    justes += 1
                    dessins.append((b, f"✔ {FR[c]} {s:.2f}".replace(".", ","), COUL[c]))
                else:
                    mal += 1
                    dessins.append((b, f"✘ {FR[c]} (c'est : {FR[verite[j][0]]})", ROUGE))
            else:
                fausses += 1
                dessins.append((b, f"✘ fausse alerte : {FR[c]}", ROUGE))
        manquees = [v for k, v in enumerate(verite) if k not in prises]
        f = 900 / W
        im = im.resize((900, round(H * f)))
        for c, b in manquees:
            boite(im, [v * f for v in b], f"manquée : {FR[c]}", BLANC, 5, 18)
        for b, t, coul in dessins:
            boite(im, [v * f for v in b], t, coul, 7, 24)
        im.save(sortie / p.name, quality=88)
        bilan.append(dict(photo=p.name, pieces=len(verite), justes=justes, mal_classees=mal, manquees=len(manquees), fausses_alertes=fausses))
    (AQUI / "resultats" / "par_photo.json").write_text(json.dumps(bilan, indent=1, ensure_ascii=False))
    print({k: sum(b[k] for b in bilan) for k in ("pieces", "justes", "mal_classees", "manquees", "fausses_alertes")})


if __name__ == "__main__":
    main()
