# Capteur à ultrasons et outil de la main du P1 (proposition BX7, 1er décembre 2026)

Ce qui va sur le poignet droit du P1 pour inspecter les soudures. C'est modélisé dans la simulation (`code/taller.py`, 0,26 kg) avec des masses **estimées**; rien n'est encore acheté. Prix ou référence non confirmés = **À FAIRE**. La décision finale sur la sonde se prendra en comparant plusieurs configurations chiffrées.

## Ce qu'il faut et pourquoi

| pièce | rôle | choix | pourquoi |
|---|---|---|---|
| sonde à ultrasons **multiéléments** (16 éléments, 5 MHz, pas de 0,6 mm) | voir l'intérieur du cordon | sonde linéaire 16 éléments de type « 5L16 » | avec un seul élément, le faisceau sort à un angle fixe et il faut balayer en zigzag; avec 16, l'électronique balaie l'angle (40–70°) et **une passe droite le long du cordon de chaque côté suffit** : c'est ce qu'un bras de robot fait bien |
| **sabot** incliné à 55° avec **irrigation** | faire entrer le faisceau en biais dans l'acier et amener l'eau qui sert de couplant | sabot 55° pour ondes transversales avec conduits d'irrigation | l'eau qui passe par le sabot évite un bras de gel; un sabot irrigué d'occasion : **394,99 $ US** (annonce lue le 1er décembre 2026, ordre de grandeur) |
| **électronique** à ultrasons embarquée | générer les impulsions, recevoir les échos et les envoyer à l'ordinateur du robot | carte OEM sans boîtier | 20 × 95 × 75 mm, 70–90 g, 5–15 V, USB 3.0, configurations 16:64 à 32:128, 3 entrées de position. **Prix : À FAIRE (sur demande)** |
| **ressort avec guide** | appuyer avec une force connue et la mesurer sans capteur de force | guide linéaire + ressort de 1500 N/m, précharge de 4,5 N, course de 15 mm + capteur de position | F = k × compression. À 6 mm, 13,5 N. À FAIRE : choisir le ressort et le capteur de position |
| **rotule** avec ressort de centrage | que le sabot s'appuie à plat même si le bras arrive un peu de travers | rotule passive jusqu'à 12° | sans elle, 3° d'inclinaison font déjà perdre la moitié de l'écho (modèle de couplage provisoire) |
| **caméra rapprochée** | regarder la surface du cordon à ~10 cm (pores, fissures, caniveaux) | petite caméra 70°, 1280 × 800, à côté du sabot | à 0,6 m, la caméra de la tête voit ~1 mm par pixel; à 10 cm, celle de la main voit ~0,11 mm par pixel |
| pompe et réservoir d'eau | couplant | pompe péristaltique 12 V et réservoir de ~0,3 L dans le dos | À FAIRE : modèle et prix |
| **bloc d'étalonnage** | fixer le niveau de référence et vérifier la sonde avant chaque journée | bloc d'acier avec trous latéraux de 3 mm, fabriqué en atelier | indispensable pour toute inspection réelle |

Option de rechange, moins chère : une sonde monoélément (4 MHz, 60°) avec une électronique à un canal. Elle oblige à balayer en zigzag avec le bras et multiplie le temps par passe.

## Montage (ce qui est dans la simulation)

```
bride du poignet droit (x = 70 mm)
  └─ support (adaptateur imprimé + boîtier), 0,12 kg ── caméra rapprochée (0,03 kg), orientée le long de l'avant-bras
       └─ guide à ressort le long de l'avant-bras (15 mm), 0,03 kg
            └─ rotule (≤ 12°)
                 └─ sabot avec la sonde (20 × 32 × 25 mm, 0,08 kg); la face d'appui suit l'avant-bras,
                    le faisceau sort sur le côté
```

- **Le faisceau sort sur le côté, pas vers l'avant.** Décision mesurée : faisceau vers l'avant, la deuxième passe (sonde de l'autre côté du cordon) n'avait aucune posture de bras possible; sur le côté, tourner le poignet de 180° inverse le faisceau (1 posture sur 4 vers l'avant, 7 sur 8 sur le côté).
- **La poussée suit l'avant-bras** : la force d'appui ne charge pas le poignet latéralement.
- **Outil et pince sur la même bride**, interchangeables.

## À faire pour le vrai robot

1. Obtenir les prix de la sonde 16 éléments, du sabot irrigué et de l'électronique, et comparer plusieurs configurations.
2. Dessiner en CAO le support, le guide et la rotule sur la bride du poignet du P1.
3. Banc d'essai : avec la vraie sonde et le bloc d'étalonnage, mesurer la courbe de couplage (force et inclinaison), aujourd'hui estimée, et le bruit de grain sur de vraies soudures.
4. Éprouvettes avec défauts connus pour mesurer ce qui est réellement détecté.
