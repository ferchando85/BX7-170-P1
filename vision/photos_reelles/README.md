# Photos réelles : premier détecteur entraîné sur de vraies pièces

Photos d'atelier de pièces mécaniques réelles (boîtiers de réducteur, engrenages, motoréducteurs, moteurs de ventilateur, joints
d'étanchéité), étiquetées à la main, puis un YOLO11n affiné et vérifié sur des **séances de prise de vue jamais vues**. Explication
complète : [docs/ENTRAINEMENT_PIECES.md](../../docs/ENTRAINEMENT_PIECES.md), section 11.

| fichier | rôle |
|---|---|
| `etiquettes.json` | les boîtes tracées à la main (52 photos, 118 boîtes, 8 classes) |
| `preparer.py` | jeu de données YOLO séparé par séance (1, 3, 5 entraînement; 2, 4, 6 vérification) |
| `entrainer.py` | affinage de YOLO11n, 100 époques à 640 px sur processeur |
| `evaluer.py` | prédictions dessinées et décompte par photo |
| `resultats/metriques.json` | mAP50 0,76, mAP50-95 0,40, précision 0,92, rappel 0,61 sur les séances jamais vues |
| `resultats/par_photo.json` | justes, mal nommées, manquées et fausses alertes, photo par photo |

Les photos elles-mêmes ne sont pas dans le dépôt; les figures sont dans `media/vision/`.
