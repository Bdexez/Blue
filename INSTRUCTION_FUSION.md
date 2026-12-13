# Fusion multimodale conditionnée par la consigne (`SourceGatedFusion`) et décodage GPU

Ce rapport documente l'évaluation de la compréhension de consigne multimodale dans **BLUE**, le diagnostic de la référence et des options existantes, la conception et la validation de `SourceGatedFusion` (option `BlueConfig.source_gated_fusion`, désactivée par défaut), les essais de robustesse et de non-régression sur les tâches historiques, ainsi qu'une optimisation mesurée du décodage GPU par noyau Triton et graphes CUDA.

## 1. Environnement et état initial

- **Commit de départ (`main`)** : `df84988deea982f901f4286396b81523860f0357`
- **Branche de travail locale** : `gemini-blue-fusion`
- **Logiciels** : Python 3.14.10, PyTorch `2.15.0+cu132`, Triton `3.9.0`, NumPy `2.5.5`, Pillow `13.0.0`
- **Matériel** : CPU 12 threads logiques (6 cœurs), 30 GiB RAM (19 GiB disponibles), NVIDIA GeForce RTX 3060 Ti (8 192 MiB VRAM). Tous les travaux CPU ont été plafonnés à 1–4 threads (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, `nice -n 15`), un seul essai lourd à la fois.
- **Checkpoints locaux initiaux** : aucun checkpoint préentraîné n'était présent dans `runs/`. Les configurations `tiny` (739 506 paramètres) et `small` (55 607 282 paramètres) désactivent par défaut `head_cross_pool`, `cross_modal_fusion_layers`, `hierarchical_resampler`, les branches récurrentes et les 5 modalités étendues.
- **Sorties de référence avant modification** : `runs/gemini-blue-baseline/avant.pt` (`tools/golden_outputs.py record --device cpu --threads 1`), `blue verify --preset tiny --device cpu` et `ruff check` tous verts.

## 2. Protocole de mesure de compréhension de consigne

L'outil déterministe [`tools/instruction_routing.py`](tools/instruction_routing.py) (testé dans [`tests/test_instruction_routing.py`](tests/test_instruction_routing.py)) laisse `synthetic_batch` inchangé et construit des paires équilibrées sur les $6 \times 5 = 30$ couples ordonnés $(A, B)$ avec $A \neq B$ :

- L'image encode la classe $A$ (onde 2D à phases spatiales, contraste, biais par canal et bruit tirés indépendamment par paire).
- La série temporelle encode la classe $B \neq A$ (fréquence et pente distinctes sous Nyquist, avec phase $[0, 2\pi]$, amplitude, décalage et bruit tirés indépendamment par paire).
- Chaque paire produit deux exemples partageant **exactement les mêmes tenseurs `images` et `series`** : une consigne demandant la classe de l'image (cible $A$) et une consigne demandant la classe de la série (cible $B$). Aucun texte ne contient de chiffre de classe ; les plages de longueurs en octets des consignes d'entraînement se recouvrent (`[21, 49]` pour image, `[23, 47]` pour série).
- Les partitions `train` (240 paires = 480 exemples), `val` (60 paires), `test` canonique (90 paires avec `« Quelle classe décrit l'image ? »` / `« Quelle classe décrit la série ? »`) et `test_unseen` (90 paires avec 8 formulations strictement inédites) sont disjointes avant expansion.
- **Score principal** : `pair_both_correct`, proportion de paires où les deux réponses sont simultanément justes. Un oracle répondant toujours la classe de l'image obtient `50.0 %` d'exactitude globale mais **`0.0 %`** sur `pair_both_correct`.
- **Contrôle de la perte** : pour la comparaison principale, `alignment_weight=0.0`, `text_weight=0.0`, `mtp_weight=0.0`, `forecast_weight=0.0`, `labels=None`, `forecast_targets=None`. L'audit de perte vérifie `|output.loss - (classification + 0.01*balance + 0.001*router_z)| <= 5e-8`.

## 3. Diagnostic et conception de `SourceGatedFusion`

1. **Mémorisation d'un mini-lot** : la référence `tiny` mémorise 8 paires (16 exemples) à **`100.0 %`** (`pair_both_correct = 1.0`, perte de classification `0.0020`), validant masques, tokenisation, cibles et gradients.
2. **Où le signal disparaît** :
   - `LatentResampler` compresse aveuglément 64 patches d'image et 32 pas temporels en 8 latents avant de lire la consigne, puis `memory_pooled = latents.mean(1)` injecte une moyenne non conditionnée dans `self.fusion`. Les gradients initiaux des encodeurs sont 30× à 75× plus faibles que ceux du décodeur (`vision = 0.060`, `temporal = 0.027`, `modality = 0.00094` vs `blocks = 1.99`).
   - Un sondage mono-source a montré que la moyenne simple `tokens.mean(1)` détruit l'information spatiale de `VisionEncoder` sur des motifs à phase aléatoire (`16.7 %` d'exactitude solo sur image, contre `90.0 %` sur série), alors que la concaténation **`[mean, max]` masquée** atteint **`98.3 %`** sur image et **`96.7 %`** sur série tout en préservant l'invariance exacte au padding, aux permutations de graphe et à SE(3).
   - Un premier essai par portes sigmoïdes indépendantes fonctionnait sur `tiny` mais a révélé sur `small` ($d_{\text{model}} = 256$) un piège de saturation morte (`w = [0.001, 0.001]`).
3. **Architecture retenue (`SourceGatedFusion`, `BlueConfig.source_gated_fusion=False` par défaut)** :
   - Chaque source non textuelle présente parmi les 7 modalités (`image`, `series`, `audio`, `graph`, `pointcloud`, `tabular`, `video`) est résumée par `[masked_mean, masked_max]` (`2D`), projetée par `RMSNorm(2D) -> Linear(2D, D) + source_val_embed -> SiLU -> RMSNorm(D)`.
   - La représentation textuelle/décodeur (`class_pooled`) interroge les clés par source (`QK-Norm` sur requête et clés, identité apprise + projection du contenu), avec écrêtage doux `8.0 * tanh(scores / 8.0)` et **softmax sur les seules sources présentes** (`weights = 0` lorsqu'aucune source non textuelle n'est présente).
   - La projection résiduelle `out_proj` est initialisée à zéro : à l'initialisation, la contribution est **exactement `0.0`** (neutralité bit à bit vérifiée contre la référence et lors du chargement d'anciens checkpoints via `--model-overrides`).
   - Simplification validée par ablation : retirer la branche `fc_out` (inutile pour la consigne et source de dérive en prévision série seule) réduit le surcoût à **+21 824 paramètres (+2.95 %)** sur `tiny` et **+333 056 (+0.60 %)** sur `small`. Aucun mot-clé codé en dur, aucun indice de classe, aucune règle spécifique au générateur.

## 4. Résultats mesurés

### 4.1 Comparaison finale appariée sur `tiny` (3 graines : 42, 43, 44)

Mêmes partitions (`train=240`, `val=60`, `test=90`, `test_unseen=90`), mêmes lots, mêmes initialisations des poids communs, 800 étapes, `batch_size=16`, `lr=1e-3`, sélection sur validation, évaluation finale sur le jeu de test tenu à l'écart (CPU, 2 threads).

| Variante | Params | Test `pair_both_correct` (42 / 43 / 44) | Moyenne ± σ | Écart apparié vs base | Acc. / Macro-F1 | Formulations inédites | `mask_distractor` | Débit (ex/s) | Latence (ms/ex) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 739 506 | 17.8 % / 27.8 % / 11.1 % | **18.9 % ± 8.4 %** | — | 49.4 % / 48.7 % | 3.3 % ± 1.9 % | 16.7 % | 223.4 | 1.966 |
| `head_cross_pool` | 756 114 | 16.7 % / 21.1 % / 75.6 % | **37.8 % ± 32.8 %** | +18.9 ± 39.6 pts | 64.4 % / 62.7 % | 27.4 % ± 35.3 % | 13.3 % | 217.2 | 0.736 |
| `cross_modal_fusion_2` | 821 746 | 90.0 % / 27.8 % / 23.3 % | **47.0 % ± 37.3 %** | +28.1 ± 38.7 pts | 67.0 % / 66.9 % | 32.2 % ± 32.8 % | 38.9 % | 165.8 | 1.071 |
| **`source_gated_fusion`** | **761 330** | **64.4 % / 96.7 % / 94.4 %** | **85.2 % ± 18.0 %** | **+66.3 ± 18.5 pts** | **92.6 % / 90.6 %** | **31.5 % ± 13.2 %** | **78.9 %** | **194.2** | **0.732** |

Témoins moyens sur le jeu de test final pour `source_gated_fusion` :
- `full` : exactitude image **`94.1 %`**, exactitude série **`91.1 %`**
- `text_only` : `16.7 %` d'exactitude (hasard exact $1/6$)
- `image_and_series_no_text` : `0.0 %` de paires
- `swapped_prompts` : **`0.0 %`** de paires (suit l'inversion de consigne)
- `mask_requested_source` : **`0.0 %`** de paires (aucune fuite depuis la source distractrice)
- `mask_distractor_source` : **`78.9 %`** de paires (contre `16.7 %` pour `baseline` et `38.9 %` pour `cross_modal_fusion_2`)

### 4.2 Confirmation sur le preset `small` (55.6 M paramètres, CUDA)

Graine 42, 400 étapes, `batch_size=16`, `lr=3e-4`, RTX 3060 Ti (pic VRAM `1 286 MiB`, soit `+3.5 MiB` vs référence) :

| Variante (`small`) | Params | Test `pair_both_correct` | Test Acc. / Macro-F1 | Image / Série | Formulations inédites | `swapped` | `mask_requested` | `mask_distractor` | Débit (ex/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 55 607 282 | **0.0 %** | 27.2 % / 21.1 % | 21.1 % / 33.3 % | 1.1 % | 0.0 % | 2.2 % | 16.7 % | 140.1 |
| **`source_gated_fusion`** | **55 940 338** | **58.9 %** | **77.2 % / 71.8 %** | **82.2 % / 72.2 %** | **42.2 %** | **0.0 %** | **0.0 %** | **47.8 %** | **147.9** |

### 4.3 Robustesse sur les paires de test (moyenne 3 graines, `tiny`)

| Scénario (`pair_both_correct`) | `baseline` | `cross_modal_fusion_2` | **`source_gated_fusion`** |
| :--- | ---: | ---: | ---: |
| Propre (`full`) | 18.9 % | 47.0 % | **85.2 %** |
| Source parasite bruitée ($\sigma = 1.5$) | 17.8 % | 45.9 % | **82.2 %** |
| Source parasite bruitée ($\sigma = 3.0$) | 13.3 % | 44.4 % | **81.5 %** |
| 25 % de valeurs `NaN` dans la série | 18.5 % | 43.7 % | **72.6 %** |
| Historique court (16 pas / 12 pas) | 5.9 % / 6.7 % | 23.7 % / 12.6 % | **32.6 % / 21.9 %** |
| Source indispensable manquante | 4.1 % | 3.7 % | **0.0 %** |
| Source distractrice manquante | 16.7 % | 38.9 % | **78.9 %** |

### 4.4 Pertes auxiliaires sur paires discordantes (diagnostic graine 42, validation)

Sur `tiny` (600 étapes, validation), combiner simultanément perte de texte LM et alignement contrastif `0.05` sur des sources volontairement discordantes dégrade nettement le routage (`31.7 %` sur paires, `mask_distractor = 16.7 %`), confirmant la nécessité de contrôler les objectifs auxiliaires.

### 4.5 Tâches historiques à budget égal (`tiny`, 280 étapes, 3 graines, 256 exemples de test)

Entraînement via `blue train --steps 280 --batch-size 16 --lr 0.001 --modality-dropout 0.3` et évaluation par `tools/benchmark.py` sur les 7 combinaisons de modalités :

| Combinaison | MAE `baseline` | MAE `source_gated_fusion` | Acc. `baseline` | Acc. `source_gated_fusion` | Texte `baseline` | Texte `source_gated_fusion` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `text+image+series` | 0.2523 | **0.2309** (−8.5 %) | 100.0 % | 100.0 % | 0.1517 | 0.1532 |
| `text+series` | 0.2589 | **0.2247** (−13.2 %) | 100.0 % | 100.0 % | 0.1738 | **0.1719** |
| `image+series` | 0.2399 | **0.2337** (−2.6 %) | 100.0 % | 100.0 % | — | — |
| `text+image` | 0.6029 | **0.5713** (−5.2 %) | 100.0 % | 100.0 % | 0.1522 | 0.1544 |
| `image` | 0.5664 | **0.5362** (−5.3 %) | 100.0 % | 100.0 % | — | — |
| `text` | 0.6418 | 0.6532 (+1.8 %) | 100.0 % | 100.0 % | 0.1872 | **0.1832** |
| `series` seule | **0.2383** | 0.3008 (+26.2 %) | 54.3 % | **57.7 %** (+3.4 pts) | — | — |

## 5. Optimisation d'efficacité : décodage GPU des options d'attention modernes

Le profilage du décodage GPU (`small`, RTX 3060 Ti, 64 tokens, médiane sur 5 passes) a confirmé que l'activation d'une option comme `attn_logit_softcap`, `qk_norm_temperature`, `dynamic_attn_scale`, `gated_value_attention`, `talking_heads` ou `head_confidence_gate` faisait sortir le modèle du chemin rapide (caches KV fixes + graphes CUDA de pas entier), multipliant la latence par **3.2× à 3.5×**.

- **Modification** : ajout du paramètre `softcap` dans le noyau Triton `blue/attention_triton.py` (`2 * tl.sigmoid(2 * z) - 1`, éliminé à la compilation quand `softcap == 0`) avec chemin PyTorch de référence conservé dans `GroupedQueryAttention._decode_attend_static`, et prise en charge des 6 options dans `_plain_decode`, `_decode_project` et `_finish_flat`.
- **Vérification numérique** : écart max Triton vs PyTorch `5.07e-6` en FP32 (`3.81e-6` en BF16) ; correspondance exacte des tokens générés (`graphed == eager`) sur lots paddés à gauche et faisceau de 3 (tests ajoutés dans `tests/test_cuda_smoke.py`).

| Variante `small` (CUDA, 64 tokens) | Avant | Après | Gain |
| :--- | ---: | ---: | ---: |
| `plain` (témoin sans option) | 1.345 ms/tok | 1.346 ms/tok | ×1.00 |
| `attn_logit_softcap=50.0` | 4.685 ms/tok | **1.470 ms/tok** | **×3.19** |
| `attn_logit_softcap=50.0` (`beam=3`) | 5.162 ms/tok | **1.776 ms/tok** | **×2.91** |
| `qk_norm_temperature + dynamic_attn_scale` | 4.547 ms/tok | **1.754 ms/tok** | **×2.59** |
| `gated_value_attention + talking_heads + head_confidence_gate` | 4.472 ms/tok | **1.640 ms/tok** | **×2.73** |
| Les 6 options réunies (`beam=3`) | 5.492 ms/tok | **2.137 ms/tok** | **×2.57** |

## 6. Limites connues et périmètre non testé

- **Jeux de données réels** : aucun jeu multimodal réel local n'était disponible dans le dépôt (et aucun téléchargement externe n'a été effectué). Tous les résultats quantitatifs portent sur des signaux synthétiques contrôlés.
- **Historiques courts** : sans augmentation de longueur de série pendant l'entraînement de la tâche de consigne, tronquer la série de 32 à 12 pas réduit fortement la précision série (`91.1 % -> 21.9 %` sur paires), tandis que la branche image reste insensible.
- **Prévision sur série seule (tâche historique)** : bien que `SourceGatedFusion` améliore la MAE sur 5 combinaisons sur 7 et l'exactitude en série seule (+3.4 pts), la MAE de prévision en série seule augmente (`0.2383 -> 0.3008`), probablement via le partage de `self.fusion` entre classification et prévision ; l'option reste désactivée par défaut.
- **Formulations inédites** : avec un tokenizer octet appris de zéro sans préentraînement linguistique, la généralisation hors formulations d'entraînement progresse fortement (`3.3 % -> 31.5 %` sur `tiny`, `1.1 % -> 42.2 %` sur `small`), mais reste inférieure aux formulations vues.

## 7. Reproduire les essais et la démonstration

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 1. Comparaison appariée 3 graines sur tiny (test final + formulations inédites)
.venv/bin/python tools/run_instruction_study.py \
  --preset tiny --device cpu --threads 2 --seeds 42 43 44 --steps 800 \
  --batch-size 16 --lr 1e-3 --warmup 20 --eval-every 80 --evaluate-test \
  --variants-json '{"baseline": {}, "head_cross_pool": {"head_cross_pool": true}, "cross_modal_fusion_2": {"cross_modal_fusion_layers": 2}, "source_gated_fusion": {"source_gated_fusion": true}}' \
  --output-dir runs/repro-tiny

# 2. Confirmation sur small (GPU)
TRITON_CACHE_DIR=/tmp/triton_cache .venv/bin/python tools/run_instruction_study.py \
  --preset small --device cuda --threads 2 --seeds 42 --steps 400 \
  --batch-size 16 --lr 3e-4 --warmup 20 --eval-every 80 --evaluate-test \
  --variants-json '{"baseline": {}, "source_gated_fusion": {"source_gated_fusion": true}}' \
  --output-dir runs/repro-small

# 3. Démonstration concrète (même image et même série, deux consignes écrites)
.venv/bin/python tools/demo_instruction_routing.py \
  --checkpoint runs/gemini-blue-final-tiny-sf/source_gated_fusion-seed43.pt \
  --num-pairs 5 --threads 1
```
