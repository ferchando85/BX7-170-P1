# Notre façon de travailler chez BX7

Les règles qui rendent crédibles les chiffres de ce dépôt.

- **Aucun changement de conception sans mesure.** Chaque décision s'appuie sur un essai en simulation ou sur un calcul reproductible. Ce qui n'est pas mesuré est indiqué « à faire »; rien n'est inventé.
- **La simulation respecte les vrais moteurs.** Chaque moteur ne donne que le couple et la vitesse de sa fiche technique (enveloppe couple-vitesse), et la cheville en losange a sa limite combinée. Si le robot marche en simulation, ses vrais moteurs pourraient le faire bouger.
- **Valider dans un autre simulateur que celui de l'entraînement.** Les politiques sont entraînées dans mjlab et validées dans un MuJoCo distinct, avec le modèle maillé de la CAO.
- **Des essais honnêtes en vision.** Validation sur des entrepôts jamais vus; calibration INT8 avec des images d'entraînement; le « taux de base » est mesuré pour savoir combien d'alertes seraient fausses avec des pièces rares.
- **Barrière de promotion.** Un nouveau modèle ne remplace celui en service que s'il ne recule sur aucune mesure. YOLO26n a été essayé et refusé.
- **Des réponses qui admettent le doute.** « Impossible de voir » et « non concluant » sont des réponses valides : le robot n'invente ni un « absente » ni un « conforme ».
- **Chaque calcul vérifié à la main.** Par exemple, le fémur donne 68 MPa par éléments finis et 62 MPa à la main.
- **Registre des erreurs.** Chaque erreur est notée avec sa cause et la règle qui l'évite (plus de 150 règles). Exemple : un calcul de résistance donnait pour bonne une pièce de la hanche à cause d'une erreur de maillage; en le refaisant, on a vu qu'elle ne tenait pas, elle a été renforcée et recalculée.
- **Chaque pièce achetable avec référence, prix, lien et date** de lecture du prix.
- **Coût de calcul minimal.** Entraînement sur des GPU T4 gratuites (Kaggle), automatisé par API, sans serveurs payants.

## Parcours

1. **Premiers pas (octobre 2026) :** simulation d'un bras et d'un humanoïde de 1,20 m. Plusieurs formes de commande essayées puis écartées sur mesure (apprentissage à partir de zéro, commande en position et en couple) jusqu'à une commande corps complet; se relever après une chute et sol irrégulier.
2. **BX7-170 Mk1 :** trois variantes de 1,70 m (aluminium, mixte et imprimée), de 63 à 81 kg, avec seulement 4 modèles de moteur.
3. **BX7-170 Mk2 :** 15 sections en 3D. Arrêté après avoir mesuré que la hanche ne donnait pas le couple nécessaire dans le corps dessiné.
4. **BAX, prototype BX7-170-P1 (novembre 2026) :** le robot qui sera construit. Marche par renforcement, sprint thermique, vision des pièces avec TensorRT et inspection des soudures.
