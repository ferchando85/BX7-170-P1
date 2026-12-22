# Marche : politiques par apprentissage par renforcement

Comment BAX (prototype BX7-170-P1, « P1 » dans ce document) a appris à marcher.

<p align="center">
  <img src="../media/locomotion/sprint_2ms.gif" width="380" alt="Politique A à 2 m/s">
  <img src="../media/locomotion/coger_soltar_30kg.gif" width="380" alt="Prendre et déposer 30 kg sur terrain accidenté">
</p>

## L'entraînement

- **Simulateur et algorithme :** [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo sur GPU) avec le PPO de `rsl_rl`. **2 048 robots** en parallèle sur une **GPU T4 gratuite de Kaggle**; le lancement, l'attente et la récupération des résultats sont automatisés par API.
- **Ce qui est appris :** une **politique**, c'est-à-dire un réseau de neurones qui, à 50 Hz, reçoit l'état du robot (vitesses de la base, gravité projetée, position et vitesse des articulations, dernière action et consigne de vitesse) et renvoie la position cible de chaque articulation, suivie par des régulateurs PD.
- **Récompenses** (`locomotion/entrainement/bx7_mjlab/`) : suivre la vitesse linéaire et angulaire demandée, tronc droit, posture, temps en l'air et hauteur de pas de chaque pied, pied sans glissement, appui en douceur, balancement du bras opposé à la jambe sans charge et bras fermes avec charge; pénalités pour les rotations brusques du tronc, le moment cinétique et les limites articulaires.
- **Randomisation du domaine :** masses des segments, centre de masse de la base, friction du pied, biais des encodeurs, gains PD, armature des moteurs, poussées et terrain (escaliers de 3 à 14 cm, boîtes, sol rugueux ±3 cm), pour que la politique ne dépende pas d'un modèle parfait.
- **Validation à part**, dans un second MuJoCo plus exigeant (`locomotion/code/validar_p1.py`) : le modèle maillé généré à partir de la CAO, l'**enveloppe couple-vitesse de chaque moteur** et la vraie transmission en losange de la cheville. Une politique ne compte que si elle passe ici.

## Les politiques

| politique | entrées / sorties | usage | résultat validé |
|---|---|---|---|
| **A, vitesse** (`A_vitesse_bras`) | 92 / 20 | sans charge, bras en mouvement, terrain plat | stable à **2,03 m/s**; 25 m en 30 s; dalles ±2 cm et 4 poussées |
| **A, terrain** (`A_terrain_bras`) | 92 / 20 | sans charge, terrain accidenté | à 0,5 m/s, réussit les 7 cas : parcours mixte avec boîtes jusqu'à 13,6 cm, plat, dalles et 4 poussées |
| **B, vitesse avec 30 kg** (`B_vitesse_charge30kg`) | 84 / 12 | bras immobiles avec charge | réussit tout à 0,5 m/s avec 30 kg |
| **B, terrain avec 30 kg** (`B_terrain_charge30kg`) | 84 / 12 | charge et terrain | à 0,5 m/s, réussit les 9 cas : parcours mixte avec et sans 30 kg, plat, dalles, 4 poussées |

**Sélecteur selon la charge** (`c_terreno.py`) : le robot passe seul de la politique A à la B selon la masse qu'il a dans les mains. Prendre 30 kg en marchant, les déposer, puis les prendre et les déposer : **12 essais réussis sur 12** en terrain accidenté, sans trébucher.

Chaque dossier de `locomotion/politiques/` contient la politique en ONNX, sa configuration d'entraînement (`*_env.yaml`, `*_agent.yaml`), le journal d'entraînement sur la T4 et ses validations en JSON.

## Sprint gouverné par la température

Les moteurs de la cheville sont ceux qui chauffent le plus. `termico_p1.py` modélise chacun avec deux nœuds thermiques (bobinage et corps), alimentés par le couple de chaque moteur issu de la transmission en losange. `sprint_termico.py` estime leur température à chaque instant et, toutes les 0,5 s, choisit la vitesse la plus élevée qui ne les mènerait pas au-dessus de 78 °C.

| scénario (5 min) | résultat |
|---|---|
| moteurs froids | **sprint de 65 s à 2 m/s**, puis croisière à 1,76 m/s |
| moteurs chauds | pas de sprint : refroidit en marchant lentement, puis passe en croisière |
| après 60 s d'arrêt | deuxième sprint de 41 s |
| tous | **0 chute**, 78 °C au maximum |

- **Vitesse soutenable indéfiniment : 1,76 m/s** (6,3 km/h).
- **Plafond identifié :** au-delà de ~2,1 m/s, la limite n'est plus thermique, c'est le couple et la vitesse du moteur inférieur de la cheville.
- **Autonomie estimée :** ~56 min à 1,76 m/s (5,9 km) avec une batterie de 1 053 Wh.
- Le fabricant ne publie pas la résistance thermique du moteur : le modèle utilise des hypothèses prudentes, écrites une à une, qui seront confirmées sur banc.

<p align="center"><img src="../media/robot/courbes_sprint_thermique.png" width="640" alt="Courbes du sprint thermique"></p>

## Fichiers

| chemin | contenu |
|---|---|
| `locomotion/politiques/*/politica.onnx` | les 4 politiques, prêtes pour ONNX Runtime |
| `locomotion/entrainement/bx7_mjlab/` | tâches, récompenses, randomisation et configuration PPO |
| `locomotion/entrainement/train.py`, `play.py`, `validar_politica.py` | entraîner, rejouer et valider |
| `locomotion/code/validar_p1.py` | validation avec l'enveloppe couple-vitesse et le losange de la cheville |
| `locomotion/code/c_terreno.py` | sélecteur de politique selon la charge |
| `locomotion/code/termico_p1.py`, `sprint_termico.py` | modèle thermique et gouverneur du sprint |
| `locomotion/resultats/` | validation du sélecteur, sprint thermique, vitesses par articulation |

## À faire

Se déplacer lentement de côté et tourner sur place : aujourd'hui la politique fait des pas de côté à partir de 0,35 m/s, mais pas en dessous. Et mesurer sur banc l'échauffement réel du moteur de la cheville.
