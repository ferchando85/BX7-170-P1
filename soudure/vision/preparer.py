"""Prépare les 3 plis de validation croisée du détecteur de soudures, séparés par LOT de génération.

Les images d'un même lot sortent du même texte de départ et se ressemblent (même pièce, même lumière) : un lot entier est donc soit
dans l'entraînement, soit dans la vérification, jamais des deux côtés. Chaque pli met de côté environ un tiers des lots; le modèle de
ce pli ne voit jamais ces lots. Exception déclarée : « joint non soudé » et « rien à inspecter » viennent chacun d'un seul lot; ils sont
répartis par paires d'images entre les plis, ce qui rend leurs chiffres optimistes.

Images réduites à 960 px de côté. Étiquettes YOLO : une boîte par image autour du cordon ou du joint; « rien à inspecter » = fichier
vide (exemple négatif).

Utilisation : python preparer.py --images <dossier des lots> --sortie <dossier des plis>
"""
import argparse
import json
from pathlib import Path

from PIL import Image

AQUI = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--sortie", required=True)
    a = ap.parse_args()
    d = json.loads((AQUI / "boites.json").read_text())
    for pli in range(3):
        racine = Path(a.sortie) / f"pli{pli}"
        for partie in ("train", "test"):
            (racine / partie / "images").mkdir(parents=True, exist_ok=True)
            (racine / partie / "labels").mkdir(parents=True, exist_ok=True)
        for it in d["images"]:
            partie = "test" if it["pli"] == pli else "train"
            nom = it["image"].replace("/", "_").replace(".png", "")
            im = Image.open(Path(a.images) / it["image"]).convert("RGB")
            im.thumbnail((960, 960))
            im.save(racine / partie / "images" / f"{nom}.jpg", quality=92)
            etiquette = ""
            if it["classe"] is not None:
                x0, y0, x1, y1 = it["boite"]
                etiquette = f"{it['classe']} {(x0 + x1) / 2:.4f} {(y0 + y1) / 2:.4f} {x1 - x0:.4f} {y1 - y0:.4f}"
            (racine / partie / "labels" / f"{nom}.txt").write_text(etiquette)
        (racine / "data.yaml").write_text(f"path: {racine.resolve()}\ntrain: train/images\nval: test/images\n"
                                          f"names: {dict(enumerate(d['classes']))}\n")


if __name__ == "__main__":
    main()
