# Ce que ce projet démontre

Ce tableau relie chaque compétence d'un projet de vision artificielle industrielle à ce qui a été fait, mesuré et publié dans ce dépôt. Le but n'est pas de dire « je sais faire », mais de pointer vers le fichier qui le montre.

| compétence | ce qui a été fait | où le voir |
|---|---|---|
| **Définir le problème avant le modèle** | contraintes chiffrées avant d'entraîner : taille des pièces en pixels, rareté de la pièce cherchée, coût d'une erreur (une soudure défectueuse acceptée est pire qu'une bonne rejetée) | [ENTRAINEMENT_PIECES.md](ENTRAINEMENT_PIECES.md) §1, [ENTRAINEMENT_SOUDURES.md](ENTRAINEMENT_SOUDURES.md) §1 |
| **Construire un jeu de données** | 5 000 images simulées avec étiquettes exactes; 52 photos réelles étiquetées à la main; 77 images de soudure étiquetées avec boîtes; métadonnées retirées, doublons repérés | `vision/code/generar_dataset.py`, `vision/photos_reelles/etiquettes.json`, `soudure/vision/boites.json` |
| **Évaluer honnêtement** | séparation par entrepôt, par séance de prise de vue et par lot de génération, jamais par image; comparaison à la réponse « toujours la classe la plus fréquente »; l'écart mesuré quand on triche (0,56 au lieu de 0,47) | [ENTRAINEMENT_PIECES.md](ENTRAINEMENT_PIECES.md) §4 et §11 |
| **Classes déséquilibrées** | échantillonnage pondéré par classe, mesures par classe, taux de base et confirmation sur plusieurs images, coût d'erreur asymétrique pour les soudures | `generar_dataset.py` (`PESO_CLASE`), `tasa_base.py`, `pares_criticos.py` |
| **Entraîner des détecteurs** | YOLO11n sur T4 (80 époques, 4,4 h), sur processeur pour les photos réelles et les soudures; essai d'une autre architecture (YOLO26n) refusé sur mesure | `vision/code/kaggle_yolo.py`, `vision/photos_reelles/`, `soudure/vision/` |
| **Optimiser pour la production** | export ONNX puis TensorRT FP32 / FP16 / INT8, étalonnage INT8 sans fuite, lots de 4 caméras; choix de FP16 justifié par la mesure | `vision/code/tensorrt_bench.py`, [VISION.md](VISION.md) |
| **Vidéo et plusieurs caméras** | suivi d'une image à l'autre (IoU, Median Flow, ByteTrack, BoT-SORT et un suivi 3D maison), décision par moyenne de la piste, vote pondéré entre vues | `vision/code/pistas_video.py`, `fusion_vistas.py` |
| **Déployer** | API FastAPI, conteneurs Docker pour serveur x86 et pour Jetson (TensorRT), tests automatisés avec un faux détecteur | `vision/service/`, `vision/code/pruebas/` |
| **Surveiller en service** | métriques au format Prometheus (latence, confiance par classe, images vides, version du modèle), alerte de dérive par rapport à une référence | `vision/service/app.py` (`/metricas`, `/deriva`), `calidad.py` |
| **Améliorer en continu** | file de révision (cas douteux, conflits, 2 % au hasard), registre des modèles, mode fantôme, barrière de promotion qui refuse tout recul | `vision/code/ciclo_mejora.py`, `vision/resultats/registro_modelos.json` |
| **Reproduire sur un autre site** | même conteneur; moteur TensorRT reconstruit et remesuré sur chaque carte graphique; référence de dérive propre à chaque site; même protocole de vérification sur les nouvelles données | [VISION.md](VISION.md), `vision/service/Dockerfile.l4t` |
| **Maîtriser les coûts** | entraînement sur carte graphique gratuite lancée par programme, entraînements légers sur processeur, choix du format le moins coûteux à précision égale | `vision/code/kaggle_yolo.py`, `tensorrt_bench.py` |
| **Versionner et tracer** | Git, un fichier JSON par mesure avec sa date et sa source, modèles inscrits avec leurs mesures | `vision/resultats/`, `soudure/resultats/` |
| **Dire ce qui ne marche pas** | chaque document a sa section « ce qui n'atteint pas encore l'objectif » | [VISION.md](VISION.md), [SOUDURE.md](SOUDURE.md) |

Outils : Python, PyTorch, Ultralytics YOLO, ONNX Runtime, TensorRT, OpenCV, NumPy, FastAPI, Docker, Prometheus, pytest, Git, MuJoCo, Kaggle.
