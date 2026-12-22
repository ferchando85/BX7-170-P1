# BAX · humanoïde industriel de BX7 Robotics

**Créateur : Fernando ([@ferchando85](https://github.com/ferchando85)) · BX7 Robotics**

**BAX est un robot humanoïde de 1,74 m et d'environ 57 kg, capable de porter 30 kg, conçu pour le travail industriel : se déplacer dans une usine, trouver des pièces dans un entrepôt et inspecter des soudures.**

**BAX** est le nom commercial du robot; **BX7-170-P1** (ou « P1 ») est la désignation technique de son prototype, celle qu'on retrouve dans les documents techniques, le code et les noms de fichiers.

Ce dépôt présente la plus récente version du robot. On y trouve la conception mécanique, les politiques de marche entraînées par apprentissage par renforcement, la vision artificielle (détecteur YOLO accéléré avec TensorRT, suivi d'une image à l'autre et fusion de plusieurs caméras) et l'inspection de soudures par ultrasons. Chaque chiffre de cette page est mesuré, et sa source se trouve dans le dépôt.

> **Ce qui est réel et ce qui est simulé.** La conception 3D, le choix des moteurs avec leurs prix, les calculs de résistance et les fichiers de fabrication sont du vrai travail d'ingénierie. Tout ce que le robot **fait** (marcher, chercher, inspecter) est mesuré **en simulation physique (MuJoCo)**, avec la limite réelle de couple et de vitesse de chaque moteur. Aucune pièce n'est encore fabriquée.

<p align="center">
  <img src="media/robot/p1_montado_perspectiva.png" width="300" alt="BAX assemblé">
  <img src="media/locomotion/sprint_2ms.gif" width="420" alt="BAX qui marche à 2 m/s">
</p>

## Le projet en chiffres

| domaine | résultat mesuré |
|---|---|
| **Robot** | 1744,6 mm, ~57,3 kg, 30 kg de charge utile, 30 articulations motorisées + 2 pinces. 32 moteurs de seulement 4 modèles commerciaux (18 616 $ US). Conception 3D complète, 0 interférence et 428 vis comptées. |
| **Structure** | Jambe et hanche en aluminium 6061-T6, calculées par éléments finis : les 5 pièces les plus sollicitées résistent au couple de pointe du moteur avec une marge de ×1,6 à ×3,3. Fichiers STEP prêts pour une soumission d'usinage. |
| **Marche** | Jusqu'à **2 m/s**; **1,76 m/s en continu**, sans limite de temps. Sprint gouverné par la température des moteurs de la cheville : **0 chute**, 78 °C au maximum. Terrain accidenté avec obstacles de 13,6 cm, dalles instables, poussées, et **prendre ou déposer 30 kg en marchant : 12 essais réussis sur 12**. |
| **Vision** | YOLO11n, 10 classes de pièces de rechange. **TensorRT FP16 : 4,9 ms par image** (×2,7 par rapport à PyTorch) pour une perte de seulement 0,01 de mAP50-95. Localisation 3D avec la profondeur : **0,38 cm** d'erreur médiane à 1 m. Suivi maison en 3D : **146 pièces sur 163**. Deux vues avec vote pondéré : **97 % de bonnes réponses** (242/249). Premier détecteur sur **photos réelles** de pièces d'atelier : mAP50 **0,76** sur des séances de prise de vue jamais vues. |
| **Soudure** | Voit le cordon avec **0,2 à 1,0 mm** d'erreur, marche jusqu'à lui et parcourt le tronçon complet de 15 cm avec un capteur à ultrasons tenu dans la main (**16 passes sur 16**), le sabot à ≤ 1,7 mm de sa ligne. **8 missions sur 8 rendent un verdict, et aucune soudure défectueuse n'est acceptée**; 0 chute. |

## Contenu

| dossier | contenu | document |
|---|---|---|
| [`robot/`](robot/) | modèle MuJoCo de BAX (généré à partir de la CAO), STEP des pièces en aluminium, STL des 20 pièces, calcul de résistance | [docs/ROBOT.md](docs/ROBOT.md) |
| [`locomotion/`](locomotion/) | 4 politiques ONNX avec leur validation, configuration d'entraînement (mjlab + PPO), gouverneur thermique du sprint | [docs/LOCOMOTION.md](docs/LOCOMOTION.md) |
| [`vision/`](vision/) | détecteur YOLO11n (ONNX et PyTorch), banc TensorRT FP32/FP16/INT8, suivi, fusion des vues, service FastAPI, tests | [docs/VISION.md](docs/VISION.md) |
| [`soudure/`](soudure/) | mission d'inspection, bras et planification du passage, simulateur d'ultrasons, capteur et montage proposés | [docs/SOUDURE.md](docs/SOUDURE.md) |
| [`media/`](media/) | rendus, vidéos et figures | |
| [`docs/ENTRAINEMENT_PIECES.md`](docs/ENTRAINEMENT_PIECES.md) | **comment le robot a appris à reconnaître les pièces de l'entrepôt**, étape par étape : données, étiquetage, entraînement, TensorRT, suivi, service, surveillance, photos réelles | |
| [`docs/ENTRAINEMENT_SOUDURES.md`](docs/ENTRAINEMENT_SOUDURES.md) | **comment il a appris à juger une soudure** : images, étiquetage, détecteur conforme / défectueuse, validation par lot, ultrasons, verdict | |
| [`docs/COMPETENCES.md`](docs/COMPETENCES.md) | ce que le projet démontre, compétence par compétence, avec le fichier qui le prouve | |
| [`docs/METHODE.md`](docs/METHODE.md) | notre façon de travailler : mesurer avant de décider, registre des erreurs, essais honnêtes | |

Le code est une sélection du dépôt de développement de BX7, qui est privé. Il est présenté pour être lu, et certains chemins et importations pointent vers la structure d'origine. Les commentaires et la documentation du code sont en français; les noms de fichiers, de fonctions et de variables, ainsi que les messages affichés par les programmes, gardent leur forme d'origine. Les modèles (politiques ONNX, détecteur YOLO) et les résultats en JSON sont complets.

## Comment c'est fait

```
CAO paramétrique (CadQuery) ──► STEP / STL ──► éléments finis (jambe et hanche en 6061-T6)
        │
        └──► modèle MuJoCo généré à partir de la CAO (masses, inerties, collisions, limites de chaque moteur)
                    │
                    ├──► apprentissage par renforcement (mjlab + PPO, 2 048 robots en parallèle, GPU T4)
                    │           └──► politique ONNX ──► validation avec l'enveloppe couple-vitesse et le losange de la cheville
                    │
                    ├──► vision : entrepôts simulés ──► 5 000 images ──► YOLO11n ──► TensorRT FP16
                    │           └──► profondeur ──► position 3D ──► suivi ──► vote entre les vues ──► mission
                    │
                    └──► soudure : voir le cordon ──► s'approcher ──► planifier le passage ──► ultrasons ──► verdict
```

Outils : Python, MuJoCo, mjlab / PPO, PyTorch, ONNX Runtime, Ultralytics YOLO, TensorRT, OpenCV, FastAPI, Docker (x86 et Jetson L4T), CadQuery, Blender, Kaggle (GPU T4 gratuite).

## Galerie

<p align="center">
  <img src="media/locomotion/terreno_30kg.gif" width="380" alt="Terrain accidenté avec 30 kg">
  <img src="media/locomotion/coger_soltar_30kg.gif" width="380" alt="Prendre et déposer 30 kg en marchant">
</p>
<p align="center">
  <img src="media/vision/suivi_pieces.gif" width="420" alt="Suivi des pièces avec identité et classe moyennée">
  <img src="media/vision/vue_operateur_trouvee.png" width="340" alt="Vue de l'opérateur">
</p>
<p align="center">
  <img src="media/vision/entrepot_detections.jpg" width="420" alt="Pièces reconnues dans un entrepôt jamais vu">
  <img src="media/soudure/detections_soudures.jpg" width="340" alt="Soudures jugées conformes ou défectueuses (images générées)">
</p>
<p align="center">
  <img src="media/robot/courbes_sprint_thermique.png" width="420" alt="Sprint gouverné par la température">
  <img src="media/soudure/taller.png" width="340" alt="Scène d'inspection de soudure">
</p>

## Ce qui reste à faire (dit aussi franchement que ce qui fonctionne)

- **Matériel :** rien n'est encore fabriqué ni acheté. Prochaine étape : 1 moteur de cheville et 1 moteur de genou sur banc d'essai (~2 450 $ US) pour confirmer couple, température et vitesse avant de commander les 32.
- **Vision des petites pièces :** mAP50-95 de 0,47 pour un objectif de 0,80; écrous et rondelles occupent de 6 à 22 pixels. La mission complète « trouve la pièce X » réussit 13 fois sur 30 : dans 8 des échecs, le robot trouve la pièce mais s'arrête à 0,63–0,73 m parce que la marche ne sait pas encore se déplacer lentement de côté.
- **Latence sur l'ordinateur du robot (Jetson Orin) :** à mesurer; les chiffres TensorRT viennent d'une T4.
- **Soudure :** les ultrasons sont simulés (modèle provisoire) et la vision encadre déjà le cordon (88 % des boîtes bien placées), mais ne sépare pas encore conforme et défectueuse avec le peu d'images disponibles, toutes générées. Il manque des photos réelles et des éprouvettes avec défauts connus.
- **Marche :** se déplacer lentement de côté et tourner sur place. Le régler améliore à la fois la recherche de pièces et l'inspection.

## Crédits et licence

La disposition mécanique de BAX s'inspire d'un humanoïde à conception ouverte versé dans le domaine public (CC0), mis à l'échelle à 1,74 m et refait avec nos propres moteurs, structure, simulation et commande. Détails dans [CREDITS.md](CREDITS.md).

**© 2026 Fernando / BX7 Robotics. Tous droits réservés.** Aucune copie, modification, redistribution ni utilisation n'est permise sans autorisation écrite. Voir [LICENSE](LICENSE).

