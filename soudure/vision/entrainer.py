"""Entraîne un YOLO11n (préentraîné) par pli : 40 époques à 512 px, sur processeur, sans vérification pendant l'entraînement.

Utilisation : python entrainer.py --plis <dossier des plis> --sortie <dossier des entraînements>
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plis", required=True)
    ap.add_argument("--sortie", required=True)
    a = ap.parse_args()
    for pli in range(3):
        YOLO("yolo11n.pt").train(data=f"{a.plis}/pli{pli}/data.yaml", epochs=40, imgsz=512, batch=8, device="cpu", val=False,
                                 project=a.sortie, name=f"pli{pli}", exist_ok=True, seed=0, deterministic=True, plots=False)


if __name__ == "__main__":
    main()
