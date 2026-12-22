# Le robot : BAX (BX7-170-P1)

**BAX** est le nom commercial; **BX7-170-P1**, ou « P1 », est la désignation technique du prototype, utilisée dans la suite de ce document.

<p align="center"><img src="../media/robot/p1_assemble_six_vues.png" width="760" alt="Le P1 assemblé, six vues"></p>

## Données générales

| donnée | valeur |
|---|---|
| Hauteur | 1744,6 mm |
| Masse | ~57,3 kg avec jambe et hanche en aluminium (87,3 kg avec la charge) |
| Charge utile | 30 kg |
| Articulations motorisées | 30, plus une pince dans chaque main |
| Moteurs | 32, de seulement 4 modèles commerciaux |
| Conception 3D | robot complet, 0 interférence entre les pièces, 428 vis comptées |
| Caméra de la tête | Orbbec Gemini 335L (couleur + profondeur, obturateur global, 94 × 68°) |

La disposition mécanique s'inspire d'un humanoïde à conception ouverte du domaine public (voir [CREDITS.md](../CREDITS.md)), mis à l'échelle à 1,74 m en respectant ses proportions (sauf le torse, allongé de 55 mm pour que les bras reposent sans toucher le corps), puis refait avec nos quatre moteurs, notre structure et notre modèle de simulation.

## Moteurs (liste arrêtée)

Peu de modèles de moteur pour tout le robot : achats, pièces de rechange et commande plus simples.

| moteur | qté | emplacement | couple de pointe / continu |
|---|---|---|---|
| ENCOS EC-A13715 | 6 | hanche (tangage et roulis) et genou | 320 / 110 N·m |
| SteadyWin GIM8108-48 | 14 | chevilles (en losange), taille, épaules, coudes, rotation de la hanche | 132 / 45 N·m |
| RobStride 10P | 10 | poignets, cou, rotation de l'épaule | 42 / 14 N·m |
| Feetech ST-3215 | 2 | pinces | servo |

- **Coût des moteurs : 18 616 $ US**; tout ce qui a été coté (moteurs, calcul, capteurs, batterie, divers) : ~24 100 $ US, sans transport ni taxes.
- **Tout passe en couple** avec les politiques de marche qui iront dans le robot. Critère : ce que demande chaque articulation = 1,5 × le 99,5e centile (pointe) et 1,25 × la valeur efficace sur 30 s (continu), mesuré en simulation avec 30 kg. Le plus juste : roulis de la hanche (×1,17 en continu) et cheville (×1,24 en pointe).
- **La cheville est en losange :** deux moteurs GIM dans le mollet actionnent le pied par des bielles; le tangage est la somme et le roulis la différence. La simulation modélise cette transmission et sa limite combinée.

## Structure de la jambe et de la hanche en aluminium 6061-T6

Les 5 pièces qui reçoivent le couple des gros moteurs (bassin, deux maillons de hanche, fémur, tibia) ont été calculées par éléments finis avec le couple de pointe du catalogue (`fem_p1.py` → `fem_p1_6061.json`). En plastique technique renforcé de fibre de carbone, elles ne tenaient pas; on est passé au 6061-T6 et trois pièces ont été renforcées.

| pièce | cas déterminant | contrainte (éléments finis) | calcul à la main | facteur sur l'admissible (138 MPa) | flèche |
|---|---|---|---|---|---|
| bassin | appui à 2,5 g | 70 MPa | — | **2,0** | 2,5 mm |
| roulis → lacet (plaque de 18 mm) | roulis de hanche 320 N·m | 35 MPa | 54 MPa | **2,6** | 0,93 mm |
| fémur (col de 62 mm) | genou 320 N·m | 68 MPa | 62 MPa | **2,0** | 0,88 mm |
| tibia | genou 320 N·m | 18–42 MPa | 24–29 MPa | **3,3** | 1,0 mm |
| tangage → roulis (renforcée) | roulis de hanche 320 N·m | 87 MPa | — | **1,6** | 0,8 mm |

- L'admissible est déjà la moitié de la limite élastique (276 MPa). Chaque cas a été vérifié par un calcul à la main.
- Tibia : le pic de 314 MPa affiché sur sa figure vient d'un seul point, l'arête vive d'un épaulement de 4 mm du contour; le corps de la pièce reste à 18–42 MPa. Elle tient à condition d'arrondir cette arête sur le plan d'usinage.
- Une erreur de maillage donnait pour bonne la pièce tangage → roulis; en refaisant le maillage, on a vu qu'elle ne tenait pas (582 MPa). Elle a été renforcée puis recalculée. C'est consigné comme leçon.
- Les STEP des 5 pièces (`robot/step/`) sont des solides valides, prêts pour une soumission d'usinage CNC.

<p align="center">
  <img src="../media/robot/fem_p1_6061_femur.png" width="380" alt="Éléments finis du fémur">
  <img src="../media/robot/fem_p1_6061_cabeceo_a_balanceo.png" width="380" alt="Éléments finis de la pièce tangage → roulis">
</p>

## De la CAO à la simulation

`locomotion/code/generar_mjcf.py` génère le modèle MuJoCo (`robot/mujoco/p1.xml`) directement à partir de la CAO : masse et inertie de chaque corps calculées sur la géométrie réelle (pièces, moteurs avec leur masse de fiche technique, acier des goupilles, électronique et batterie comme masses placées), collisions simplifiées, limites articulaires réduites là où la CAO entre en collision et, pour chaque moteur, son **enveloppe couple-vitesse** (`limites_p1.json`) : plus il tourne vite, moins il peut donner de couple. Si le robot marche en simulation, c'est que ses vrais moteurs pourraient le faire bouger.

## Fichiers

| chemin | contenu |
|---|---|
| `robot/mujoco/p1.xml` + `meshes/` | modèle MuJoCo du P1 (30 DDL, 52,37 kg : la masse d'avant le passage à l'aluminium, avec laquelle les politiques ont été entraînées et validées) |
| `robot/mujoco/limites_p1.json`, `p1_actuadores.json` | enveloppe couple-vitesse et actionneurs par articulation |
| `robot/step/*.step`, `step.json` | pièces en aluminium pour la soumission d'usinage (volume et masse) |
| `robot/stl/` | les 20 pièces finales du robot |
| `robot/fem_p1.py`, `fem_p1_6061.json` | calcul par éléments finis et son résultat |
| `robot/stl_a_step.py` | conversion d'un maillage en solide STEP avec faces planes fusionnées |

## À faire

Dessin d'atelier avec tolérances, remesurer les couples avec la masse finale (57,3 kg), élargir la tête pour la caméra (124 mm), supports de l'électronique et de la batterie, capteurs de force dans les pieds, et le premier achat pour le banc : 1 moteur de cheville et 1 de genou.
