"""Évalue les 3 plis : chaque image est jugée par le modèle qui n'a jamais vu son lot, puis dessinée.

Décision par image = la boîte la plus sûre (confiance ≥ seuil) : « soudure conforme », « soudure défectueuse », « joint non soudé », ou
rien. Mesures : part de décisions justes sur les cordons, comparée à la réponse fixe « toujours la classe la plus fréquente »;
soudures défectueuses acceptées à tort (l'erreur la plus grave); boîte bien placée si son recouvrement (IoU) avec la boîte tracée à la
main est ≥ 0,3. Chaque figure porte le bandeau « IMAGE GÉNÉRÉE » et la vérité.

Utilisation : python evaluer.py --plis <dossier des plis> --modeles <dossier des entraînements> --figures <dossier de sortie>
"""
import argparse
import collections
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

AQUI = Path(__file__).resolve().parent
POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NOM = {0: "soudure conforme", 1: "soudure défectueuse", 2: "joint non soudé"}
COUL = {0: (30, 170, 60), 1: (215, 25, 32), 2: (240, 140, 0)}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def bandeau(im, texte, fond, taille=22):
    f = ImageFont.truetype(POLICE, taille)
    h = taille * 2
    out = Image.new("RGB", (im.width, im.height + h), fond)
    out.paste(im, (0, h))
    ImageDraw.Draw(out).text((taille // 2, taille // 2), texte, font=f, fill=(255, 255, 255))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plis", required=True)
    ap.add_argument("--modeles", required=True)
    ap.add_argument("--figures", required=True)
    ap.add_argument("--seuil", type=float, default=0.25)
    a = ap.parse_args()
    d = json.loads((AQUI / "boites.json").read_text())
    modeles = {p: YOLO(f"{a.modeles}/pli{p}/weights/last.pt") for p in range(3)}
    sortie = Path(a.figures)
    sortie.mkdir(parents=True, exist_ok=True)
    lignes = []
    for it in d["images"]:
        nom = it["image"].replace("/", "_").replace(".png", ".jpg")
        chemin = Path(a.plis) / f"pli{it['pli']}" / "test" / "images" / nom
        r = modeles[it["pli"]].predict(str(chemin), imgsz=512, conf=a.seuil, device="cpu", verbose=False)[0]
        im = Image.open(chemin).convert("RGB")
        W, H = im.size
        dets = sorted([(int(c), b.tolist(), float(s)) for c, b, s in zip(r.boxes.cls, r.boxes.xyxy, r.boxes.conf)], key=lambda t: -t[2])
        haut = dets[0] if dets else None
        pred = haut[0] if haut else None
        bien_placee = None
        if it["classe"] is not None and haut:
            x0, y0, x1, y1 = it["boite"]
            bien_placee = iou(haut[1], [x0 * W, y0 * H, x1 * W, y1 * H]) >= 0.3
        lignes.append(dict(image=it["image"], pli=it["pli"], etat=it["etat"], classe_vraie=it["classe"], classe_predite=pred,
                           confiance=round(haut[2], 3) if haut else None, boite_bien_placee=bien_placee))
        f = 900 / W
        im = im.resize((900, round(H * f)))
        if haut:
            c, b, s = haut
            dr = ImageDraw.Draw(im)
            x0, y0, x1, y1 = [v * f for v in b]
            dr.rectangle([x0, y0, x1, y1], outline=COUL[c], width=8)
            fo = ImageFont.truetype(POLICE, 28)
            t = f"{NOM[c]} · {s:.2f}".replace(".", ",")
            l, tp, rr, bb = dr.textbbox((0, 0), t, font=fo)
            ty = y0 - (bb - tp) - 12 if y0 - (bb - tp) - 12 > 0 else y0 + 8
            tx = min(max(0, x0), 900 - (rr - l) - 12)
            dr.rectangle([tx, ty, tx + rr - l + 12, ty + bb - tp + 12], fill=COUL[c])
            dr.text((tx + 6 - l, ty + 6 - tp), t, font=fo, fill=(255, 255, 255))
        juste = pred == it["classe"]
        im = bandeau(im, f"IMAGE GÉNÉRÉE (pas une photo réelle) · vérité : {it['etat']}", (70, 70, 70))
        im = bandeau(im, f"Décision : {NOM.get(pred, 'rien détecté')}  {'✔ juste' if juste else '✘ erreur'}",
                     (20, 110, 40) if juste else (150, 20, 20), 24)
        im.save(sortie / nom, quality=88)
    cordons = [l for l in lignes if l["classe_vraie"] in (0, 1)]
    n = collections.Counter(l["classe_vraie"] for l in cordons)
    mesures = dict(
        seuil_confiance=a.seuil, images=len(lignes),
        cordons=dict(n=len(cordons), justes=round(sum(l["classe_vraie"] == l["classe_predite"] for l in cordons) / len(cordons), 3),
                     reference_toujours_la_plus_frequente=round(max(n.values()) / len(cordons), 3),
                     detectes=sum(l["classe_predite"] is not None for l in cordons),
                     boite_bien_placee=sum(bool(l["boite_bien_placee"]) for l in cordons)),
        defectueuses=dict(n=n[1], reconnues=sum(l["classe_vraie"] == 1 and l["classe_predite"] == 1 for l in cordons),
                          acceptees_a_tort=sum(l["classe_vraie"] == 1 and l["classe_predite"] == 0 for l in cordons)),
        conformes=dict(n=n[0], reconnues=sum(l["classe_vraie"] == 0 and l["classe_predite"] == 0 for l in cordons)),
        joints_non_soudes=dict(n=sum(l["classe_vraie"] == 2 for l in lignes),
                               reconnus=sum(l["classe_vraie"] == 2 and l["classe_predite"] == 2 for l in lignes)),
        rien_a_inspecter=dict(n=sum(l["etat"] == "rien à inspecter" for l in lignes),
                              silence=sum(l["etat"] == "rien à inspecter" and l["classe_predite"] is None for l in lignes)))
    (AQUI / "resultats" / "detecteur_plis.json").write_text(json.dumps(dict(mesures=mesures, images=lignes), indent=1, ensure_ascii=False))
    print(json.dumps(mesures, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
