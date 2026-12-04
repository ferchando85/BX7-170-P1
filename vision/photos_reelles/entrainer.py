"""Affine YOLO11n (préentraîné) sur les photos réelles des séances d'entraînement.

100 époques à 640 px, lot de 8, sur processeur (environ 30 s par époque sur 4 cœurs). Aucune vérification pendant l'entraînement : le
modèle final (last.pt) est évalué une seule fois, à la fin, sur les séances jamais vues (evaluer.py), pour ne pas choisir le modèle
d'après les images qui servent à le noter.

Utilisation : python entrainer.py --donnees <dossier>/data.yaml --sortie <dossier des entraînements>
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", required=True)
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--epoques", type=int, default=100)
    a = ap.parse_args()
    YOLO("yolo11n.pt").train(data=a.donnees, epochs=a.epoques, imgsz=640, batch=8, device="cpu", val=False,
                             project=a.sortie, name="photos_reelles", seed=0)


if __name__ == "__main__":
    main()
