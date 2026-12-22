# Inspection de soudures par ultrasons tenus dans la main

Le robot BAX (prototype BX7-170-P1, ou « P1 ») repère une soudure avec ses caméras, marche jusqu'à elle, l'examine de près et appuie sur la tôle un **capteur à ultrasons** qu'il tient dans la main droite. Les ultrasons envoient un son à haute fréquence dans le métal et écoutent les échos : un défaut interne (fissure, pore, zone non fondue) renvoie un écho. C'est un **contrôle non destructif** : on vérifie la soudure de l'intérieur sans la couper. Pas de convoyeur : c'est le robot qui va à la pièce.

**Tout est en simulation et en cours de développement.** Ce qui dépend de la vraie sonde ou de vraies photos est indiqué comme à faire.

<p align="center"><img src="../media/soudure/taller.png" width="560" alt="Le P1 avec l'outil d'inspection près de l'éprouvette"></p>

Comment le robot a appris à reconnaître et juger une soudure, étape par étape : [ENTRAINEMENT_SOUDURES.md](ENTRAINEMENT_SOUDURES.md).

## La mission, étape par étape

1. **Voir de loin :** la caméra de la tête repère la pièce soudée (de loin, le cordon fait ~25 pixels).
2. **S'approcher et regarder de près :** ajuste la droite du cordon avec la profondeur : **0,2 à 1,0 mm** d'erreur latérale.
3. **S'arrêter près de la table :** à ≤ 3 cm de l'endroit visé, en corrigeant par de courtes séries de pas de côté.
4. **Préparer le bras :** monte la main près du corps, puis avance au-dessus de la tôle par pas de 2 cm (le chemin direct heurtait le bord de la table).
5. **Planifier tout le passage avant d'appuyer :** postures du bras aux 5 mm sur les 15 cm, sabot à 3 mm et 3° de sa cible, bras à ≥ 2 cm du corps, enchaînées sans saut. Si le bassin bouge pendant le passage, le reste est replanifié toutes les 0,25 s.
6. **Passer le capteur :** deux passes, une de chaque côté du cordon, sabot appuyé par un ressort (10–11 N).
7. **Verdict :** conforme / non conforme (où et pourquoi) / **non concluant** (ce qui a manqué). Le robot n'accepte jamais une soudure qu'il n'a pas pu examiner.

## Mesures (8 missions complètes)

| quoi | résultat |
|---|---|
| Parcourir le tronçon de 15 cm | **16 passes sur 16** le parcourent en entier |
| Précision du sabot | ≤ **1,7 mm** de sa ligne (95e centile), 10–11 N, 0,7° d'inclinaison |
| Verdict | **8 missions sur 8 rendent un verdict; 6 sont justes** (2 « non conforme », 4 « conforme ») |
| Erreurs | 2 bonnes soudures rejetées; **aucune soudure défectueuse acceptée** |
| Chutes et contacts avec la table | **0 et 0** |

Les deux rejets en trop ont une cause mesurée : avec la sonde décalée d'environ 1,5 mm, la règle provisoire rejette déjà de bonnes soudures (voir plus bas).

## Simulateur d'ultrasons

- Sonde de 16 éléments à 5 MHz avec balayage de 40 à 70°, ondes transversales dans l'acier; modèle de rayons à faisceau gaussien, bruit de grain et bruit électronique.
- Réflecteurs : pores, inclusions de laitier, manque de fusion, manque de pénétration, fissures, et les échos propres à la géométrie du cordon.
- Règle d'acceptation maison et provisoire (BX7-UT-1), et « non concluant » si plus de 5 % du passage est sans couplage ou s'il y a un trou de plus de 10 mm.

| essai (200 soudures bout à bout) | résultat |
|---|---|
| sonde bien placée | rejette **89 mauvaises sur 119** (75 %) et accepte **79 bonnes sur 81** (98 %) |
| sonde décalée de 2 mm | seulement 18 bonnes sur 81 acceptées : **limite mesurée**, la sonde doit rester à ±1 mm |
| couplage irrégulier | 71/119 mauvaises rejetées, 80/81 bonnes acceptées, 7 non concluants |
| sans couplant sur la moitié du passage | **200 sur 200 « non concluant »** |

## Choix de conception

- **Assemblages en T vérifiés à la caméra seulement :** les ultrasons confondraient leur géométrie avec un défaut. Le robot doit donc les reconnaître et ne pas y utiliser le capteur.
- **Outil d'inspection et pince interchangeables** sur la même bride du poignet droit.
- **Couplant à l'eau :** réservoir dans le dos et pompe qui mouille la pièce avant le passage du capteur.
- **Bloc d'étalonnage et éprouvettes avec défauts connus** fabriqués en atelier.
- Sonde, sabot, électronique et montage proposés : [`soudure/CAPTEUR_ET_MONTAGE.md`](../soudure/CAPTEUR_ET_MONTAGE.md).

## À faire

1. Une règle d'ultrasons qui se réfère aux échos de la soudure elle-même, pour tolérer plus de 1 mm d'erreur de position.
2. Cordons longs : plusieurs arrêts avec des pas de côté entre les tronçons de 15 cm.
3. Vision des défauts par image : le détecteur encadre déjà le cordon (88 % des boîtes bien placées sur des lots jamais vus), mais ne sépare pas encore conforme et défectueuse mieux qu'une réponse fixe; il faut des photos réelles et plus de soudures conformes. Détails : [ENTRAINEMENT_SOUDURES.md](ENTRAINEMENT_SOUDURES.md).
4. Banc d'essai avec la vraie sonde et le bloc d'étalonnage.

## Fichiers

| chemin | contenu |
|---|---|
| `soudure/code/mision.py` | mission complète : voir, marcher, appuyer, passer, verdict |
| `soudure/code/brazo.py`, `mapa_pasada.py` | cinématique inverse, planification et portée du bras |
| `soudure/code/ultrasonido.py`, `medir_ut.py` | simulateur d'ultrasons et campagne de 200 soudures |
| `soudure/code/soldadura.py` | éprouvettes bout à bout et en T avec défauts internes et de surface |
| `soudure/code/taller.py` | scène du robot avec l'outil et la table |
| `soudure/vision/` | détecteur de cordons (conforme / défectueuse / joint non soudé), validation croisée par lot |
| `soudure/resultats/` | missions (`mision.jsonl`), campagne d'ultrasons, portée |
