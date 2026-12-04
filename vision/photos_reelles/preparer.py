"""Prépare le jeu de données YOLO des photos réelles, séparé par SÉANCE de prise de vue (jamais par image).

Chaque pièce a été photographiée lors de deux séances différentes : les séances 1, 3 et 5 servent à l'entraînement, les séances 2, 4 et 6
à la vérification. Deux photos d'une même séance se ressemblent trop (même éclairage, même fond, même pièce) : les mélanger gonflerait
les résultats. La séance 7 (capteur, 2 boîtes) est exclue, car elle ne peut pas être vérifiée sur une autre séance. Les photos
« douteuses » sont exclues; les « vides » restent comme exemples négatifs (étiquette vide).

Les photos doivent avoir été nettoyées de leurs métadonnées (date, appareil, position) avant d'arriver ici.

Utilisation : python preparer.py --photos <dossier des photos nettoyées> --sortie <dossier du jeu de données>
"""
import argparse
import json
from pathlib import Path

from PIL import Image

AQUI = Path(__file__).resolve().parent
CLASSES = ["caja_reductora", "engranaje_fibra", "engranaje_metalico", "engranaje_salida", "motorreductor", "motor_ventilador", "reten"]
ENTRAINEMENT = {1, 3, 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--sortie", required=True)
    a = ap.parse_args()
    etiquettes = json.loads((AQUI / "etiquettes.json").read_text())["photos"]
    sortie = Path(a.sortie)
    for nom, v in etiquettes.items():
        seance = int(nom[1:3])
        if v == "douteuse" or seance == 7:
            continue
        partie = "train" if seance in ENTRAINEMENT else "test"
        (sortie / partie / "images").mkdir(parents=True, exist_ok=True)
        (sortie / partie / "labels").mkdir(parents=True, exist_ok=True)
        im = Image.open(Path(a.photos) / nom)
        im.thumbnail((1280, 1280))
        im.save(sortie / partie / "images" / nom, quality=92)
        lignes = []
        if isinstance(v, list):
            for e in v:
                x0, y0, x1, y1 = e["boite"]
                lignes.append(f"{CLASSES.index(e['classe'])} {(x0 + x1) / 2:.5f} {(y0 + y1) / 2:.5f} {x1 - x0:.5f} {y1 - y0:.5f}")
        (sortie / partie / "labels" / (nom[:-4] + ".txt")).write_text("\n".join(lignes))
    (sortie / "data.yaml").write_text(f"path: {sortie.resolve()}\ntrain: train/images\nval: test/images\ntest: test/images\n"
                                      f"names: {dict(enumerate(CLASSES))}\n")


if __name__ == "__main__":
    main()
