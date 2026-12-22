# Comment nous avons entraîné le robot à juger une soudure

Ce document raconte tout le processus de reconnaissance des soudures par le robot BAX (prototype BX7-170-P1) : définir ce qu'il faut reconnaître, obtenir des images, les étiqueter, entraîner un détecteur qui encadre le cordon et dit s'il est **conforme** ou **défectueux**, le vérifier sans tricher, puis combiner la caméra avec le capteur à ultrasons tenu dans la main pour rendre un verdict. Les chiffres viennent des fichiers de `soudure/`.

> **À lire avant les chiffres.** Il n'existe pas encore de photos réelles de nos soudures. Les images de cette étape sont des **images générées** (créées par un générateur d'images à partir de descriptions écrites), toujours marquées « IMAGE GÉNÉRÉE » et gardées à part. Elles servent à construire et tester toute la chaîne; aucune mesure finale ne sera publiée sans photos réelles.

<p align="center"><img src="../media/soudure/detections_soudures.jpg" width="820" alt="Décisions du détecteur de soudures sur des lots jamais vus"></p>

*Décisions du détecteur sur des lots d'images qu'il n'a jamais vus pendant son entraînement. En vert : soudure jugée conforme; en rouge : soudure jugée défectueuse; en orange : joint non soudé. Le bandeau du haut dit si la décision est juste; le bandeau gris rappelle que l'image est générée et donne la vérité.*

## Vocabulaire

| terme | en clair |
|---|---|
| **cordon** | le bourrelet de métal fondu qui joint deux pièces |
| **joint** | l'endroit où deux pièces se touchent; « joint non soudé » : les pièces sont en place, mais sans cordon |
| **assemblage bout à bout / en T** | deux tôles l'une au bout de l'autre / une tôle debout sur une autre, en forme de T |
| **porosité, fissure, caniveau, perforation, projections, cordon discontinu, débordement** | défauts visibles : trous de gaz, cassure, sillon au bord du cordon, trou à travers, gouttelettes autour, cordon interrompu, métal qui déborde sans s'être fondu à la tôle |
| **contrôle non destructif** | vérifier une pièce sans l'abîmer; ici avec des ultrasons, qui voient l'intérieur du métal |
| **validation croisée par lot** | on coupe les données en groupes de lots; chaque groupe est vérifié par un modèle entraîné sans lui |
| **référence « toujours la même réponse »** | la note qu'on aurait en répondant toujours la classe la plus fréquente; un modèle utile doit la dépasser |

## 1. Ce que le robot doit faire, et ce qui coûte le plus cher

Le robot repère la pièce soudée de loin, marche jusqu'à elle, regarde le cordon de près, puis appuie un capteur à ultrasons à côté du cordon. Deux règles fixées avant d'entraîner quoi que ce soit :

- **Accepter une soudure défectueuse est l'erreur grave.** Rejeter à tort une bonne soudure coûte une vérification de plus; laisser passer une mauvaise peut coûter une pièce en service. Le robot rend donc trois verdicts : conforme, non conforme, ou **non concluant** quand il n'a pas pu bien voir ou bien mesurer. Il n'accepte jamais ce qu'il n'a pas examiné.
- **La caméra et les ultrasons ont chacun leur rôle.** La caméra trouve le cordon, le classe et repère les défauts de surface; les ultrasons voient les défauts internes. Les assemblages en T ne sont contrôlés qu'à la caméra, car leur géométrie trompe les ultrasons : le robot doit les reconnaître pour ne pas y poser le capteur.

## 2. Les images : générées à partir de descriptions fixes

1. **Dix descriptions écrites, une par état** : conforme, porosité, fissure, caniveau, perforation, projections, cordon discontinu, débordement, joint non soudé, rien à inspecter. Chaque description décrit la pièce, le type d'assemblage et l'état attendu du cordon.
2. **Génération par lots** : chaque description produit un lot de 6 à 10 images, de près et de loin, en bout à bout, en T, en coin et tube sur plaque.
3. **Le lot reçu n'est pas l'étiquette** : le générateur ne dessine pas toujours ce qu'on lui demande (une seule vraie fissure sur 6 dans un lot « fissure »). Chaque image est donc **regardée et classée d'après ce qui se voit**, pas d'après le texte demandé.
4. **Écartées** : le premier lot (texte écrit dans l'image, qui donnerait la réponse au modèle), les images douteuses et celles où le cordon est trop loin pour juger.

**Résultat : 97 images générées reçues, 77 retenues pour le détecteur** : 12 conformes, 53 défectueuses (de 7 types), 6 joints non soudés et 6 images sans rien à inspecter.

## 3. L'étiquetage : une boîte par image, à la main

Chaque image retenue reçoit **une boîte tracée à la main autour du cordon ou du joint** et une des trois classes : *soudure conforme*, *soudure défectueuse* (avec le type de défaut noté à part) ou *joint non soudé*. Les images « rien à inspecter » n'ont pas de boîte : elles apprennent au modèle à se taire. Les 71 boîtes sont dans [`soudure/vision/boites.json`](../soudure/vision/boites.json).

<p align="center"><img src="../media/soudure/soudures_etiquettes.jpg" width="820" alt="Images générées étiquetées à la main"></p>

## 4. Vérifier sans tricher : validation croisée par lot

Les images d'un même lot sont presque des copies (même pièce, même lumière). Si une image d'un lot sert à entraîner et sa voisine à vérifier, le modèle reconnaît la scène, pas la soudure. Donc :

- les lots sont répartis en **3 plis**; chaque pli est vérifié par un modèle **entraîné sans aucun de ses lots**;
- chaque image est jugée exactement une fois, par un modèle qui ne l'a jamais vue ni vu son lot;
- exception déclarée : « joint non soudé » et « rien à inspecter » viennent chacun d'un seul lot; ils sont répartis par paires d'images, ce qui rend leurs chiffres **optimistes**.

## 5. Entraînement

- **Modèle :** YOLO11n préentraîné, une boîte et une classe par cordon.
- **Réglages :** 40 époques à 512 pixels, sur un simple processeur, un modèle par pli (`soudure/vision/entrainer.py`).
- **Décision par image :** la boîte la plus sûre au-dessus du seuil de confiance 0,25.

## 6. Résultats sur les lots jamais vus

Source : [`soudure/vision/resultats/detecteur_plis.json`](../soudure/vision/resultats/detecteur_plis.json).

| mesure | résultat |
|---|---|
| cordons trouvés | **59 sur 65** |
| boîte bien placée sur le cordon (recouvrement ≥ 0,3) | **57 sur 65** (88 %) |
| soudures défectueuses reconnues | **44 sur 53** |
| soudures défectueuses acceptées à tort | **4 sur 53** |
| soudures conformes reconnues | **2 sur 12** |
| décision juste sur les cordons | **70,8 %**, contre **81,5 %** en répondant toujours « défectueuse » |
| images sans rien à inspecter laissées sans boîte | 5 sur 6 (optimiste) |
| joints non soudés reconnus | 1 sur 6 (optimiste) |

**Lecture honnête :**

- **Trouver et encadrer le cordon fonctionne déjà** : 88 % des boîtes tombent sur le cordon, de près comme de loin. C'est ce dont le robot a besoin pour marcher jusqu'à la soudure et placer le capteur.
- **Juger conforme ou défectueuse ne fonctionne pas encore** : avec 12 exemples conformes contre 53 défectueux, le modèle a appris à dire presque toujours « défectueuse ». Il fait moins bien que la réponse fixe. C'est exactement le genre de résultat qu'une validation trop optimiste (par image au lieu de par lot) aurait caché.
- Un essai précédent, avec un classificateur sur l'image entière, dépassait de peu la réponse fixe : 85,5 % contre 80 %. Même conclusion : **il faut plus de soudures conformes et des photos réelles**.
- Les erreurs vont dans le sens prudent (bonnes soudures rejetées), mais 4 défectueuses acceptées à tort, c'est 4 de trop : c'est pourquoi la décision finale ne repose pas sur la caméra seule (étape 7).

## 7. De l'image au verdict : caméra, ultrasons et règle de décision

La vision ne décide pas seule. La mission complète, mesurée en simulation (détails dans [SOUDURE.md](SOUDURE.md)) :

1. **Voir de loin** puis **de près** : la droite du cordon est ajustée avec la profondeur, à **0,2 à 1,0 mm** d'erreur latérale.
2. **Planifier tout le passage du bras avant d'appuyer**, puis passer le capteur des deux côtés du cordon, sabot à ≤ 1,7 mm de sa ligne, 10–11 N.
3. **Ultrasons** : simulateur d'une sonde de 16 éléments à 5 MHz; sur 200 soudures simulées, la règle provisoire rejette 89 mauvaises sur 119 et accepte 79 bonnes sur 81; sans couplant, **200 sur 200 « non concluant »**.
4. **Verdict** : sur 8 missions complètes, **8 verdicts, 6 justes, aucune soudure défectueuse acceptée**, 0 chute.

## 8. Ce qui vient ensuite

1. **Photos réelles par lots de 10**, prises à l'atelier, étiquetées de la même façon, chaque lot vérifié avant d'entrer dans l'entraînement, et la même validation par lot.
2. **Rééquilibrer les classes** : plus de soudures conformes et de caniveaux; pondérer l'erreur « défectueuse acceptée » plus fortement que l'inverse; seuil de décision choisi pour viser zéro défectueuse acceptée.
3. **Deux étapes** : le détecteur actuel encadre le cordon (il le fait bien), puis un classificateur dédié juge l'agrandissement du cordon, avec une caméra de près dans la main (la caméra de la tête voit environ 1 mm par pixel à 0,6 m, trop peu pour une fissure fine).
4. **Bloc d'étalonnage et éprouvettes à défauts connus**, fabriqués à l'atelier, pour régler les ultrasons sur de vrais échos.

## Fichiers

| chemin | contenu |
|---|---|
| `soudure/vision/boites.json` | les 77 images retenues, leur état, leur boîte et leur pli |
| `soudure/vision/preparer.py`, `entrainer.py`, `evaluer.py` | plis par lot, entraînement et évaluation avec figures |
| `soudure/vision/resultats/detecteur_plis.json` | mesures globales et décision image par image |
| `soudure/code/` | mission, bras, simulateur d'ultrasons, éprouvettes |
| `soudure/resultats/` | missions, campagne d'ultrasons, portée du bras |
