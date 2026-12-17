# Distillation de connaissances entre architectures différentes — CIFAR-10, CPU, ONNX int8

Ce projet compresse un **ResNet-20** (272 474 paramètres, le professeur) en un **petit CNN à convolutions
séparables** (38 602 paramètres, l'étudiant). L'étudiant a 7 fois moins de paramètres et fait 27 fois moins de
multiplications-additions (MAC). Il n'a pas de connexions résiduelles : l'architecture est différente, pas
seulement réduite.

On compare quatre méthodes de distillation à un étudiant entraîné seul, sur 3 graines. Puis on déploie tous les
modèles en ONNX float32 et int8 : précision, taille et latence sur CPU.

Tout a été entraîné sur un portable sans GPU (i5-10310U, 4 cœurs). Le budget est donc court : 40 époques.

## Résultats (CIFAR-10, jeu de test complet de 10 000 images, moyenne ± écart-type sur 3 graines)

Le professeur ResNet-20 atteint **91,31 %**.

| Méthode | Précision test (%) | Gain par rapport à l'étudiant seul (points) | Écart professeur-étudiant comblé | Accord avec le professeur (%) |
|---|---|---|---|---|
| Étudiant seul | 83,45 ± 0,12 | — | — | 84,4 |
| **KD (Hinton, T = 4)** | **84,67 ± 0,18** | **+1,22** | **+15 %** | **86,5** |
| DKD (α = 1, β = 8) | 83,88 ± 0,37 | +0,43 | +5 % | 86,1 |
| FitNets (couche intermédiaire) | 82,63 ± 0,07 | −0,82 | −10 % | 84,3 |
| Attention transfer (β = 1000) | 78,36 ± 0,17 | −5,09 | −65 % | 80,2 |

![comparaison](figures/comparaison.png)

**Ce qu'on peut en conclure :**

- **La distillation classique (KD) est la seule qui aide nettement.** Elle apporte +1,2 point, environ
  7 écarts-types entre graines, avec les 3 graines du même côté.
- **DKD aide un peu**, mais son gain (+0,4) est du même ordre que sa variabilité entre graines.
- **Imposer les représentations internes du professeur nuit à l'étudiant.** FitNets fait perdre 0,8 point et
  attention transfer 5 points. C'est cohérent avec ce qu'on sait de la distillation entre architectures :
  un réseau sans connexions résiduelles, avec moins de canaux, n'organise pas ses cartes de caractéristiques
  comme un ResNet.
- **Limite importante :** les poids des pertes (β) viennent des articles d'origine et n'ont pas été réglés
  ici. Un β plus faible réduirait sans doute la perte d'attention transfer. Le résultat dit donc « avec les
  réglages par défaut », pas « méthode inutile ».

## Déploiement (ONNX Runtime, CPU, 1 thread, lot de 1 image, médiane de 300 inférences)

| Modèle | Précision fp32 | Précision int8 | Taille fp32 | Taille int8 | MAC | Latence fp32 | Latence int8 |
|---|---|---|---|---|---|---|---|
| Professeur ResNet-20 | 91,31 % | 91,29 % | 1 072 Ko | 325 Ko | 40,8 M | 1,26 ms | 0,79 ms |
| Étudiant KD (3 graines) | 84,67 % | 84,58 % | 159 Ko | 79 Ko | 1,49 M | 0,13 ms | 0,13 ms |
| Étudiant seul (3 graines) | 83,45 % | 83,40 % | 159 Ko | 79 Ko | 1,49 M | 0,13 ms | 0,13 ms |

- L'export ONNX est vérifié : l'écart maximal avec PyTorch sur les logits est inférieur à 1,1e-5.
- La quantification int8 est statique (QDQ, poids par canal), calibrée sur 512 images d'entraînement, jamais
  sur le test.
- **L'étudiant distillé en int8** fait 79 Ko, soit 13,6 fois moins que le professeur en float32. Il est environ
  10 fois plus rapide et perd 6,7 points de précision.
- Pour un modèle aussi petit, l'int8 divise la taille par 2 mais n'accélère pas l'inférence sur ce CPU : le
  coût fixe d'ONNX Runtime domine. Il accélère en revanche le professeur (×1,6).

### Problème trouvé : la quantification « tout int8 » détruit l'étudiant

Quantifier **toutes** les couches faisait chuter l'étudiant distillé de 84,7 % à 64–74 %, selon la graine.
Les étudiants distillés y sont plus sensibles que l'étudiant seul (79–82 %).

- Changer la méthode de calibration (MinMax, centile, entropie) ou le nombre d'images n'y change rien.
- Une analyse couche par couche, en excluant une couche à la fois, montre que **toute la perte vient de la
  première convolution** : celle qui reçoit l'image normalisée à 3 canaux.
- La garder en float32 ramène la perte à moins de 0,6 point. Elle ne représente que 7 % des MAC du modèle et 432 poids.

Les deux variantes sont mesurées dans `results/deploiement.json`, champs `acc_int8` et `acc_int8_tout`.

## Protocole

| | |
|---|---|
| Données | CIFAR-10, fichiers binaires officiels (MD5 vérifié) ; recadrage aléatoire avec marge de 4 pixels et retournement horizontal |
| Vues augmentées | 12 vues augmentées fixes par image d'entraînement, tirées une fois pour toutes (graine 1234). Les sorties du professeur sont calculées une seule fois sur ces vues. **Tous** les étudiants, y compris l'étudiant seul, voient les mêmes vues, donc la comparaison est équitable |
| Optimisation | SGD Nesterov (momentum 0,9), weight decay 5e-4, cosinus, lot de 128, 40 époques ; lr 0,1 pour le professeur, 0,05 pour l'étudiant |
| KD | 0,1 × CE + 0,9 × T² · KL(T = 4) |
| FitNets | régresseur conv 1×1 + BN + ReLU vers le 2ᵉ étage du professeur (8×8), β = 100 |
| Attention transfer | cartes d'attention des 3 étages, celles du professeur ramenées à la résolution de l'étudiant, β = 1000 |
| DKD | TCKD + NCKD, α = 1, β = 8, T = 4, montée progressive sur 20 époques |
| Évaluation | précision à **la dernière époque** (aucune sélection sur le test) ; accord = part des images de test où l'étudiant prédit la même classe que le professeur |

## Limites

- **Budget court** : 40 époques au lieu des 200–240 habituelles. Le professeur (91,3 %) est donc sous son
  niveau publié (≈ 92,5 %), et les écarts entre méthodes pourraient changer avec un entraînement plus long.
- **Vues fixes** : 12 vues augmentées fixes au lieu d'une augmentation tirée à chaque époque. C'est ce qui rend
  le calcul faisable sur CPU, mais cela limite la diversité des données vues par l'étudiant.
- **Réglages non optimisés** : hyperparamètres des articles, sans recherche ; seulement 3 graines.
- **Latence** mesurée sur un seul CPU x86 : ce n'est pas une mesure sur microcontrôleur.

## Reproduire

```bash
pip install -r requirements.txt
# placer cifar-10-binary.tar.gz dans data/raw/ puis l'extraire
python -m pytest -q tests                          # 9 tests
python train.py --role prof                        # professeur
python train.py --role etud --methode base --seed 0
python cache_prof.py --vues --K 12 && python cache_prof.py --prof
python train.py --role etud --methode kd --seed 0  # kd | fitnet | at | dkd
python deploy.py && python analyse.py
```

`scripts_phase1.sh`, `scripts_phase2.sh` et `enchainer.sh` lancent toute la campagne : 16 entraînements, environ
8 h sur 4 cœurs.

## Organisation

- `kdx/data.py` : lecture des binaires CIFAR-10 avec numpy, sans pickle.
- `kdx/models.py` : ResNet-20 et TinySepCNN.
- `kdx/losses.py` : KD, FitNets, AT, DKD.
- `kdx/vues.py` : vues fixes et cache du professeur.
- `train.py`, `cache_prof.py`, `deploy.py` (ONNX et int8), `analyse.py` (tableaux et figures).
- `tests/` : formes des tenseurs, pertes, décomposition DKD, cache identique au calcul direct, équivalence ONNX.
