# Vision artificielle : « trouve la pièce X »

On demande au robot une pièce de rechange par son nom (« roulement 6204 », « vis M8 × 30 ») : il doit parcourir l'allée d'un entrepôt, la reconnaître parmi d'autres semblables, calculer où elle se trouve dans l'espace et s'arrêter devant. Tout tourne sur BAX (prototype BX7-170-P1, ou « P1 ») en marche avec sa politique, avec la caméra de la tête (Gemini 335L simulée : couleur, profondeur avec le bruit de sa fiche technique et effets du capteur).

<p align="center">
  <img src="../media/vision/suivi_pieces.gif" width="460" alt="Suivi : identité, classe de l'image et classe moyennée">
</p>

*Chaque pièce suivie porte un numéro, la classe vue dans **cette image** et la classe **moyenne** sur toute sa piste; c'est la moyenne qui décide. Vidéo complète (415 images) : [`media/vision/suivi_annote.mp4`](../media/vision/suivi_annote.mp4).*

Explication détaillée de l'entraînement, étape par étape, avec les photos réelles : [ENTRAINEMENT_PIECES.md](ENTRAINEMENT_PIECES.md).

## La chaîne

```
caméra RGB-D de la tête ──► YOLO11n (TensorRT FP16) ──► boîtes + classe + confiance
                                         │
                          profondeur ────┴──► position 3D (caméra → monde avec la pose de la tête)
                                         │
                             suivi d'une image à l'autre (en 3D) ──► classe par moyenne de la piste
                                         │
                           vote pondéré entre vues / caméras ──► confirmation (3 images, ≤ 8 cm)
                                         │
                   « trouvée » / « absente » / « impossible de voir » ──► vue de l'opérateur
```

## Données et entraînement

- **200 entrepôts simulés** avec 10 vraies pièces de rechange (référence, prix et cotes du distributeur; maillages faits maison) et 9 pièces semblables à ignorer. Les pièces tombent dans leurs bacs avec la physique.
- **5 000 images** générées depuis la tête du robot en marche, avec randomisation de l'éclairage, des couleurs, du bruit, du flou et de la compression.
- **Séparation par scène, pas par image :** 170 entrepôts pour l'entraînement et 30 jamais vus pour la validation. Valider sur des entrepôts déjà vus donnerait 0,56 de mAP50-95 au lieu de 0,47 : 0,09 qui n'existent pas.
- **YOLO11n à 1280 px**, 80 époques sur une T4 de Kaggle (4,4 h). À 1280 et non à 640 parce qu'une vis M5 occupe de 10 à 25 pixels.

### Classes déséquilibrées

- **Échantillonnage pondéré à la génération** (`generar_dataset.py`, `PESO_CLASE`) : les scènes avec des pièces difficiles ou rares sortent plus souvent (rondelle ×4, écrou ×2,5, courroie ×2, vis M5 ×1,5, roulement 608 ×1,3).
- **Taux de base** (`tasa_base.py`) : la sensibilité par classe va de 0,16 à 0,86 et le taux de fausses alertes de 0,003 à 0,06. Si la pièce cherchée apparaît dans 1 vue sur 100, une seule image donnerait une précision de 0,03 à 0,56 selon la classe : la plupart des alertes seraient fausses. C'est pourquoi le robot **confirme avec 3 images au même endroit en 3D**, et la fausse confirmation sur la mission complète tombe à 1 sur 10.
- **Paires critiques** (`pares_criticos.py`) : matrice de confusion par appariement; l'erreur dominante est de ne pas voir la petite pièce, pas de la confondre.
- **Taille mesurée avec la profondeur** (`tamano_profundidad.py`) comme second critère : sépare la vis M5 de la M8 dans **95,6 %** des cas et poulie / accouplement dans 93,9 %.

<p align="center"><img src="../media/vision/taux_de_base.png" width="560" alt="Précision selon la prévalence"></p>

## Exportation vers TensorRT : FP32, FP16 et INT8 mesurés

`tensorrt_bench.py`, GPU T4, lot de 1, 1280 px, **750 images d'entrepôts jamais vus**. INT8 est calibré avec 500 images d'entraînement (calibrer avec celles de validation serait mesurer avec une fuite). Millisecondes du réseau et, entre parenthèses, avec pré- et post-traitement.

| format | mAP50 | mAP50-95 | ms par image |
|---|---|---|---|
| PyTorch FP32 | 0,707 | 0,465 | 12,9 (16,8) |
| TensorRT FP32 | 0,710 | 0,466 | 10,4 (15,7) |
| **TensorRT FP16** | **0,706** | **0,455** | **4,9 (10,2)** |
| TensorRT INT8 | 0,695 | 0,443 | 4,6 (10,0) |

- **FP16 est le format du robot :** ×2,7 plus rapide que PyTorch pour une perte d'environ 0,01 de mAP50-95. Sur la T4, INT8 n'est pas plus rapide que FP16 et perd encore environ 0,015.
- **Quatre vues en une passe** (lot de 4, FP16) : 4,50 ms par image contre 6,07 une à une, même mAP : −26 %. C'est ce qui rend possibles plusieurs caméras.
- YOLO26n a été essayé avec le même protocole (0,461 contre 0,465) et **la barrière de promotion l'a refusé** (`ciclo_mejora.py`) : un nouveau modèle n'entre en service que s'il ne recule sur aucune mesure.
- Un moteur TensorRT est lié à la GPU qui l'a construit : sur le Jetson Orin du robot, il sera reconstruit et remesuré (à faire).

## Suivi d'une image à l'autre (IoU et quatre autres méthodes)

10 vidéos du P1 marchant dans l'allée (3 596 images, 163 pièces). Tous les suiveurs utilisent les mêmes détections (`pistas_video.py`).

| suiveur | pièces couvertes | ID en double par pièce | bonne classe, par **moyenne** de la piste | bonne classe, par dernière image | ms/image |
|---|---|---|---|---|---|
| IoU | 134/163 | 11,0 | 97,1 % | 96,1 % | 3,9 |
| IoU + Median Flow | 142/163 | 11,1 | 95,2 % | 92,0 % | 16,4 |
| ByteTrack | 59/163 | 2,2 | 100 % | 98,4 % | 4,0 |
| BoT-SORT | 124/163 | 2,7 | 98,0 % | 95,6 % | 13,1 |
| **association en 3D (maison)** | **146/163** | **0,8** | **96,5 %** | 83,5 % | 16,1 |

- **L'IoU seule ne suffit pas quand la caméra marche :** entre deux images consécutives, l'IoU d'une même pièce a une médiane de 0, car le déplacement de la caméra dépasse la taille de la boîte (les pièces font de 6 à 22 px).
- **Le suiveur maison associe en 3D** grâce à la profondeur et à la pose de la tête : les pièces ne bougent pas, même si la caméra bouge.
- **Décider par la moyenne de la piste** plutôt que par la dernière image fait passer la bonne classe de 83,5 % à **96,5 %**.

## Plusieurs caméras : vote entre les vues

249 paires de vues d'une même pièce sous des angles différents (`fusion_vistas.py`, `fusion_experimento.py`), avec et sans un reflet qui aveugle l'une des vues :

| règle | propre : bonne / mauvaise / sans décision | avec reflet |
|---|---|---|
| exiger que toutes concordent | 121 / 1 / 127 | 6 / 0 / 243 |
| **vote pondéré par la confiance** | **242 / 7 / 0** | **152 / 16 / 81** |
| une vue sûre (≥ 0,75) décide | 171 / 1 / 77 | 59 / 0 / 190 |

## Mission, opérateur et service

- **Position 3D :** erreur médiane de **0,38 cm à 1 m**.
- **Trois réponses honnêtes :** « trouvée », « absente » et « impossible de voir » (si une zone est sombre ou floue, le robot ne dit pas « absente »).
- **Vue de l'opérateur** (`vista_operador.py`) : dessine les étagères et met en évidence le bac où se trouve la pièce, ou les zones qu'il n'a pas pu voir. Indique le bon bac dans **21 recherches sur 24**.
- **Service** (`vision/service/`) : FastAPI avec `/detectar`, `/buscar`, `/vista`, `/salud`, `/metricas` et `/deriva` (surveillance de la dérive des données), avec Dockerfile pour x86 et pour Jetson (L4T, TensorRT). Tests avec `pytest` et un faux détecteur.
- **Cycle d'amélioration** (`ciclo_mejora.py`) : file de révision (cas douteux, conflits et 2 % au hasard), registre des modèles, barrière de promotion et mode fantôme.

<p align="center">
  <img src="../media/vision/vue_operateur_trouvee.png" width="300" alt="Trouvée">
  <img src="../media/vision/vue_operateur_impossible_de_voir.png" width="300" alt="Impossible de voir">
</p>

## Ce qui n'atteint pas encore l'objectif

| objectif | cible | résultat |
|---|---|---|
| mAP50-95 en validation | 0,80 | **0,47** : les petites pièces occupent de 6 à 22 px |
| mission complète : arriver à 0,5 m de la pièce | 27/30 | **13/30**, 0 collision, 0 chute; dans 8 échecs, il trouve la pièce mais s'arrête à 0,63–0,73 m (limite de la marche) |
| pièce absente : dire « absente » | 9/10 | 9/10; sur 30 cas, 24/30 avec confirmation de près |
| latence sur le Jetson | 50 ms | à mesurer : l'ordinateur manque |

## Fichiers

| chemin | contenu |
|---|---|
| `vision/modele/yolo11n_1280_*.onnx`, `.pt` | le détecteur en service |
| `vision/code/tensorrt_bench.py` | banc FP32 / FP16 / INT8 calibré |
| `vision/code/pistas_video.py`, `seguimiento.py` | suiveurs et règle de confirmation |
| `vision/code/fusion_vistas.py` | vote entre les vues |
| `vision/code/localizar_3d.py`, `tamano_profundidad.py` | position et taille avec la profondeur |
| `vision/code/generar_dataset.py`, `almacen.py`, `piezas.py`, `camara_rgb.py` | données synthétiques |
| `vision/code/kaggle_yolo.py`, `kaggle/` | entraînement sur la T4 par API |
| `vision/service/` | service FastAPI et Dockerfiles |
| `vision/photos_reelles/` | premier détecteur sur photos réelles d'atelier (séances jamais vues : mAP50 0,76) |
| `vision/resultats/` | un JSON par mesure |
