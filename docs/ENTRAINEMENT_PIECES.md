# Comment nous avons entraîné le robot à reconnaître les pièces de l'entrepôt

Ce document raconte, étape par étape, comment BAX (prototype BX7-170-P1) a appris à reconnaître des pièces de rechange sur les tablettes d'un entrepôt : d'où viennent les images, comment elles sont étiquetées, comment le modèle est entraîné et vérifié, comment il est accéléré pour tourner sur le robot, puis surveillé et amélioré une fois en service. Chaque chiffre vient d'un fichier de résultats du dépôt.

<p align="center"><img src="../media/vision/entrepot_detections.jpg" width="820" alt="Détections du robot dans un entrepôt jamais vu, avec boîtes numérotées"></p>

*Ce que voit le robot dans un entrepôt qu'il n'a jamais vu pendant l'entraînement. À gauche, un agrandissement de la zone encadrée en jaune dans la vignette; chaque pièce détectée a une boîte numérotée, et la liste dit ce que le modèle a répondu, avec sa confiance, et si c'est juste. Les cadres blancs sont des pièces présentes que le modèle n'a pas trouvées.*

## Vocabulaire

| terme | en clair |
|---|---|
| **détecteur** | programme qui, pour une image, dessine une boîte autour de chaque objet connu et dit de quelle classe il s'agit |
| **classe** | une sorte d'objet que le détecteur sait nommer (« roulement 6204 », « vis M8 × 30 ») |
| **confiance** | nombre entre 0 et 1 que le détecteur donne à chaque boîte : à quel point il est sûr |
| **YOLO11n** | famille de détecteurs très rapides (« You Only Look Once »); « n » est la version la plus petite, faite pour les ordinateurs embarqués |
| **époque** | un passage complet du modèle sur toutes les images d'entraînement |
| **IoU** | recouvrement entre deux boîtes (0 = aucun, 1 = identiques); une détection compte comme juste si son IoU avec la vraie boîte est d'au moins 0,5 |
| **précision** | parmi les boîtes que le détecteur affirme, la part qui est juste |
| **rappel** | parmi les pièces réellement présentes, la part que le détecteur trouve |
| **mAP50** | note globale du détecteur (0 à 1) qui combine précision et rappel pour toutes les classes, avec une boîte jugée juste à partir d'une IoU de 0,5 |
| **mAP50-95** | même note, mais en exigeant des boîtes de plus en plus ajustées (IoU de 0,5 à 0,95); plus sévère |
| **TensorRT** | outil qui recompile le modèle pour la carte graphique qui l'exécute; FP32, FP16 et INT8 sont des niveaux de précision des calculs (32 bits, 16 bits, entiers de 8 bits) |

## 1. Définir le problème avant d'entraîner

On demande au robot une pièce par son nom. Il doit marcher dans l'allée, regarder les bacs, reconnaître la pièce parmi d'autres semblables, calculer sa position et s'arrêter devant. Trois contraintes découlent de ce cas d'usage et guident tout le reste :

- **Les pièces sont petites.** Avec la caméra de la tête (94° de champ), une vis M5 × 16 occupe 10 à 25 pixels à 0,5–1 m. D'où une image d'entrée de 1280 pixels et non de 640.
- **Les pièces se ressemblent.** Une vis M5 et une vis M8, un roulement 608 et un 6000 : le modèle doit apprendre à les distinguer, et aussi à **ignorer** les pièces hors catalogue.
- **La pièce cherchée est rare.** Dans la plupart des images, elle n'y est pas. Une alerte sur une seule image n'est donc pas une preuve (voir l'étape 6).

## 2. Les données : des entrepôts générés en simulation

Il n'existe pas de banque de photos de nos pièces dans des bacs, et photographier des milliers de scènes à la main n'est pas réaliste au départ. Nous avons donc **généré les images** avec le moteur physique MuJoCo, en reproduisant fidèlement ce que voit le robot.

1. **Catalogue réel** (`vision/code/catalogo.json`) : 10 pièces de rechange réelles, avec leur référence, leur prix et leurs cotes (roulements 608 et 6204, vis M5 × 16 et M8 × 30, écrou et rondelle M8, poulie GT2 de 20 dents, accouplement 5–8 mm, courroie GT2, engrenage de 20 dents).
2. **Maillages faits maison** (`piezas.py`) à partir des cotes de la norme ou du distributeur, plus **9 pièces semblables à ignorer** (roulements 6000 et 6202, vis M8 × 16 et M5 × 30, écrous et rondelles d'autres tailles, engrenage de 36 dents). Le modèle apprend ainsi à ne pas les étiqueter.
3. **Entrepôts aléatoires** (`almacen.py`) : une graine donne un entrepôt différent : largeur d'allée, 2 à 4 modules d'étagères par côté, 4 tablettes, bacs ouverts, environ 30 % de bacs mélangés. Les pièces **tombent dans leurs bacs avec la physique** et restent où elles tombent, comme en vrai.
4. **Le vrai point de vue** (`generar_dataset.py`, `marcha_p1.py`) : la caméra est sur la tête du P1 dans des postures réelles de sa marche, avec la caméra RGB-D simulée (couleur, profondeur avec le bruit de sa fiche technique, flou, compression).
5. **Variété** : éclairage, couleurs des bacs et des étagères, bruit et flou changent à chaque image, pour que le modèle n'apprenne pas un décor.

**Résultat : 5 000 images de 1280 × 800 tirées de 200 entrepôts, avec 35 553 boîtes.** 265 images ne contiennent aucune pièce du catalogue (seulement des pièces à ignorer) : elles apprennent au modèle à se taire.

## 3. L'étiquetage : exact et automatique

Chaque boîte vient du simulateur, qui sait quel pixel appartient à quelle pièce. La boîte entoure **les pixels visibles** de la pièce, pas sa silhouette complète cachée derrière le bord du bac. Une pièce n'est étiquetée que si elle montre au moins 20 pixels et au moins 25 % de sa silhouette : on ne demande pas au modèle de trouver ce qu'un humain ne verrait pas. Le contrôle automatique des étiquettes (`datos_comprobacion_sintetica.json`) vérifie qu'aucune pièce visible n'est oubliée.

## 4. Séparer l'entraînement de la vérification, honnêtement

C'est l'étape où l'on se trompe le plus souvent. Deux images d'un même entrepôt se ressemblent beaucoup : si l'une sert à entraîner et l'autre à vérifier, la note est gonflée.

- **Séparation par entrepôt, jamais par image :** 170 entrepôts pour l'entraînement, **30 entrepôts jamais vus** pour la vérification.
- **Mesuré :** vérifier sur des entrepôts déjà vus aurait donné un mAP50-95 de 0,56 au lieu de 0,47, soit 0,09 de mieux qui n'existe pas.

## 5. Classes déséquilibrées

Toutes les pièces ne sont pas aussi faciles ni aussi fréquentes. La rondelle M8 est la classe la plus rare (1 095 boîtes) et la plus difficile, car plate et petite.

- **Échantillonnage pondéré à la génération** (`PESO_CLASE` dans `generar_dataset.py`) : les scènes avec des pièces rares ou difficiles sortent plus souvent : rondelle ×4, écrou ×2,5, courroie ×2, vis M5 ×1,5, roulement 608 ×1,3.
- **Mesure par classe, pas seulement globale :** chaque rapport donne le rappel et le taux de fausses alertes de chaque pièce (`pares_criticos.py`, matrice de confusion). Leçon mesurée : l'erreur dominante est de **ne pas voir** une petite pièce, pas de la confondre avec une autre.
- **Un second critère indépendant de l'image :** la taille mesurée avec la profondeur (`tamano_profundidad.py`) sépare la vis M5 de la M8 dans 95,6 % des cas.

## 6. Pourquoi une seule image ne suffit pas : le taux de base

Si la pièce cherchée n'apparaît que dans 1 vue sur 100, même un bon détecteur produit plus de fausses alertes que de vraies. Le graphique montre la précision d'une alerte sur une seule image selon la rareté de la pièce, pour chacune des 10 classes (`tasa_base.py`) :

<p align="center"><img src="../media/vision/taux_de_base.png" width="620" alt="Précision d'une alerte sur une image selon la prévalence"></p>

Conséquence pratique : le robot **ne croit une détection qu'après 3 images qui la voient au même endroit en 3D** (à 8 cm près), et la classe retenue est la **moyenne sur toute la piste**, pas la dernière image. Sur la mission complète, les fausses confirmations tombent à 1 sur 10.

## 7. Entraîner sur une carte graphique gratuite

- **Modèle :** YOLO11n préentraîné, affiné sur nos images à 1280 pixels.
- **Matériel :** carte graphique T4 de Kaggle (gratuite), lancée par programme (`kaggle_yolo.py`, `kaggle/kernel_yolo.py`) : empaqueter les données, lancer, attendre, récupérer les poids et les résultats. Aucune étape manuelle dans le navigateur.
- **Durée :** 80 époques en 4,4 h.
- **Résultat sur les 30 entrepôts jamais vus :** mAP50 **0,71**, mAP50-95 **0,47**. Les grosses pièces sont bien reconnues; les petites (roulement 608, vis M5, écrou, rondelle) restent les plus faibles.
- **Version précédente pour comparer :** 15 époques sur processeur, mAP50-95 0,33. Un essai avec YOLO26n a donné 0,46 : il a été refusé (étape 10).

Sur les 60 images de 5 entrepôts jamais vus qui servent aux figures de ce document, au seuil de confiance 0,5 : **167 pièces bien trouvées et bien nommées sur 314, 6 mal nommées, 42 boîtes en trop**.

## 8. Accélérer pour le robot : TensorRT

Le robot doit voir en temps réel. Le modèle entraîné est exporté en ONNX, puis compilé avec TensorRT et mesuré sur **750 images d'entrepôts jamais vus** (`tensorrt_bench.py`). Pour INT8, l'étalonnage utilise 500 images d'**entraînement** : étalonner avec les images de vérification puis mesurer sur elles serait tricher.

| format | mAP50 | mAP50-95 | ms par image (avec pré et post-traitement) |
|---|---|---|---|
| PyTorch FP32 | 0,707 | 0,465 | 12,9 (16,8) |
| TensorRT FP32 | 0,710 | 0,466 | 10,4 (15,7) |
| **TensorRT FP16** | **0,706** | **0,455** | **4,9 (10,2)** |
| TensorRT INT8 | 0,695 | 0,443 | 4,6 (10,0) |

**Choix : FP16.** Il est 2,7 fois plus rapide que PyTorch pour une perte d'environ 0,01. INT8 ne gagne presque rien de plus sur cette carte et perd encore 0,015. **Quatre caméras en un seul lot** coûtent 4,50 ms par image au lieu de 6,07 : c'est ce qui rend plusieurs caméras possibles.

## 9. Du détecteur à la décision : suivi, plusieurs vues, trois réponses

Une boîte n'est pas une décision. La chaîne complète :

1. **Position 3D :** la profondeur dans la boîte donne la position de la pièce dans l'entrepôt; erreur médiane de **0,38 cm à 1 m**.
2. **Suivi d'une image à l'autre :** chaque pièce reçoit un numéro qui la suit pendant que le robot marche. Cinq méthodes comparées sur 10 vidéos (3 596 images, 163 pièces), dont le suivi par recouvrement de boîtes (IoU), IoU avec Median Flow, ByteTrack et BoT-SORT. Quand la caméra marche, le recouvrement d'une même pièce entre deux images a une médiane de 0 : il ne suffit pas. **Notre suivi associe les pièces en 3D** (elles ne bougent pas, même si la caméra bouge) : 146 pièces suivies sur 163, 0,8 numéro en double par pièce.
3. **Décision par la moyenne de la piste :** la bonne classe passe de 83,5 % (dernière image) à **96,5 %**.
4. **Vote entre plusieurs vues :** pondéré par la confiance, il donne la bonne réponse dans **242 cas sur 249**.
5. **Trois réponses honnêtes :** « trouvée », « absente » ou « impossible de voir ». Si une zone est trop sombre ou floue, le robot ne dit pas « absente » : il demande de regarder de nouveau.

<p align="center">
  <img src="../media/vision/suivi_pieces.gif" width="560" alt="Suivi : numéro de piste, classe de l'image et classe moyenne">
</p>

## 10. En service : écran de l'opérateur, surveillance et amélioration continue

- **Écran de l'opérateur** (`vista_operador.py`) : l'étagère dessinée de face, avec le bac de la pièce en vert, ou les étagères à revoir en orange. Le bon bac est indiqué dans **21 recherches sur 24**.

<p align="center">
  <img src="../media/vision/vue_operateur_trouvee.png" width="280" alt="Trouvée">
  <img src="../media/vision/vue_operateur_impossible_de_voir.png" width="280" alt="Impossible de voir">
  <img src="../media/vision/vue_operateur_absente.png" width="280" alt="Absente">
</p>

- **Service** (`vision/service/`) : une API web (FastAPI) avec `/detectar`, `/buscar`, `/vista`, `/salud`, `/metricas` et `/deriva`, emballée dans un conteneur Docker pour un serveur ordinaire et un autre pour l'ordinateur du robot (Jetson, avec TensorRT). La même image se déploie à l'identique sur un autre robot ou un autre site.
- **Surveillance :** `/metricas` publie la latence, la confiance moyenne par classe, les images sans détection et la version du modèle; `/deriva` compare les images reçues à celles de référence et signale quand les conditions changent (éclairage, caméra, nouvelles pièces).
- **Cycle d'amélioration** (`ciclo_mejora.py`) : les cas douteux, les conflits entre vues et 2 % de cas tirés au hasard vont dans une file de révision; une personne corrige; le modèle est réentraîné; **un nouveau modèle n'entre en service que s'il ne recule sur aucune mesure** (barrière de promotion), après une période en mode fantôme où il tourne à côté de l'ancien sans décider. Chaque modèle est inscrit avec ses mesures dans un registre (`registro_modelos.json`). C'est cette barrière qui a refusé YOLO26n.

## 11. Le passage aux photos réelles

La simulation sert à construire et à tester toute la chaîne, mais la vraie mesure se fait sur de vraies photos. Nous avons commencé avec des photos prises à l'atelier, de pièces mécaniques réelles : boîtiers de réducteur, engrenages, motoréducteurs, moteurs de ventilateur, joints d'étanchéité.

<p align="center"><img src="../media/vision/photos_reelles_etiquettes.jpg" width="820" alt="Photos réelles étiquetées à la main"></p>

1. **Nettoyage :** les métadonnées des photos (date, appareil, position) sont retirées avant tout traitement.
2. **Étiquetage à la main :** 52 photos, **118 boîtes en 8 classes**, avec deux marques à part : « douteuse » (on ne sait pas ce que c'est : exclue) et « vide » (aucune pièce : exemple négatif). Les doublons sont repérés par empreinte d'image.
3. **Séances, pas images :** les photos ont été prises en 7 séances. Chaque pièce apparaît dans deux séances différentes; on entraîne sur l'une et on vérifie sur l'autre (séances 1, 3, 5 pour l'entraînement, 25 photos; séances 2, 4, 6 pour la vérification, 23 photos et 58 pièces). La classe « capteur » (2 boîtes, une seule séance) est exclue : on ne peut pas la vérifier honnêtement.
4. **Entraînement :** YOLO11n préentraîné, affiné 100 époques à 640 pixels, sur un simple processeur (`vision/photos_reelles/`).

**Résultats sur les séances jamais vues** (`vision/photos_reelles/resultats/metriques.json`) : mAP50 **0,76**, mAP50-95 0,40, précision 0,92, rappel 0,61. Au seuil de confiance 0,4 : **29 pièces justes sur 58, 1 mal nommée, 4 fausses alertes**, 28 manquées.

<p align="center"><img src="../media/vision/photos_reelles_predictions.jpg" width="820" alt="Prédictions sur des photos réelles jamais vues"></p>

*Prédictions du détecteur sur des photos de séances qu'il n'a jamais vues. ✔ : pièce trouvée et bien nommée; ✘ : erreur (avec la bonne réponse entre parenthèses); cadre blanc : pièce présente mais non trouvée.*

**Lecture honnête :** quand le modèle affirme quelque chose, il a presque toujours raison (précision 0,92), mais avec seulement 25 photos d'entraînement il manque encore une pièce sur deux. Le motoréducteur, photographié sale et sous des angles très variés, est la classe la plus difficile. La suite est connue : plus de photos par classe, en lots de 10, chacun ajouté à l'entraînement **seulement** après vérification sur des séances jamais vues, avec la même barrière de promotion qu'en simulation.

## Fichiers

| chemin | contenu |
|---|---|
| `vision/code/catalogo.json`, `piezas.py`, `almacen.py`, `generar_dataset.py`, `camara_rgb.py`, `marcha_p1.py` | catalogue, pièces, entrepôts et génération des images |
| `vision/code/entrenar.py`, `kaggle_yolo.py`, `kaggle/` | entraînement sur processeur et sur la T4 de Kaggle |
| `vision/code/evaluar.py`, `pares_criticos.py`, `tasa_base.py`, `tamano_profundidad.py` | mesures par classe, taux de base et taille |
| `vision/code/tensorrt_bench.py`, `latencia.py` | FP32 / FP16 / INT8 et latence |
| `vision/code/pistas_video.py`, `seguimiento.py`, `fusion_vistas.py`, `localizar_3d.py` | suivi, vote entre les vues et position 3D |
| `vision/code/ciclo_mejora.py`, `vision/service/` | cycle d'amélioration, API, surveillance et Docker |
| `vision/photos_reelles/` | préparation, entraînement et évaluation sur les photos réelles, avec les étiquettes et les résultats |
| `vision/resultats/` | un fichier JSON par mesure |
