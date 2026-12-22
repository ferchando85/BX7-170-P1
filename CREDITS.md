# Crédits et licences

## Créateur

**Fernando ([@ferchando85](https://github.com/ferchando85))**, BX7 Robotics : conception, direction et décisions du projet BAX (prototype BX7-170-P1).

## Base de la disposition mécanique

La topologie du P1 (chaîne de 30 articulations, forme des pièces de la jambe et de la hanche, cheville en losange) s'inspire de **Primo**, un humanoïde à conception ouverte versé dans le **domaine public (CC0 1.0)** par Alessio Pagliai et ses collaborateurs : https://github.com/AlessioPagliai/primo. La licence CC0 permet de copier, de modifier et d'utiliser sans demander la permission; on en cite tout de même la provenance.

À partir de cette base, BX7 a réalisé : la mise à l'échelle à 1,74 m selon ses proportions, le remplacement par nos 4 moteurs et leurs logements, le bassin élargi, le torse allongé, la structure en aluminium avec ses renforts et le calcul par éléments finis, le modèle de simulation généré à partir de la CAO, les politiques de marche, la vision et l'inspection des soudures. Aucune politique, aucun code d'entraînement ni aucun fichier de moteur de Primo n'est utilisé.

## Logiciels de tiers

| logiciel | usage | licence |
|---|---|---|
| MuJoCo | simulation physique | Apache 2.0 |
| mjlab | entraînement sur GPU | Apache 2.0 |
| rsl_rl | PPO | BSD-3-Clause |
| Ultralytics YOLO | détecteur | AGPL-3.0 |
| TensorRT, ONNX Runtime | inférence | licences de leurs auteurs |
| CadQuery, Blender | CAO et rendus | Apache 2.0 / GPL |

Ces logiciels restent soumis à leurs propres licences; la licence propriétaire de ce dépôt ([LICENSE](LICENSE)) ne s'applique qu'au travail de BX7. Les poids du détecteur YOLO ont été entraînés avec Ultralytics, dont la licence AGPL-3.0 peut s'étendre aux modèles qui en sont issus.

Les maillages des pièces de rechange de l'entrepôt simulé sont faits maison, à partir des cotes publiées par le distributeur ou la norme; aucune CAO de fabricant n'est utilisée.
