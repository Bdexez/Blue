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
   - **Routage par `logsumexp` par token en flux (v3, commit `fee5c4e`)** : au lieu d'interroger les sources uniquement depuis le dernier token `hidden[:, -1]` (v1, sensible à la position du mot-clé dans la phrase), chaque position valide `t` du décodeur score directement chaque source `m` (`[B, T, 7]`) via `QK-Norm` et écrêtage doux `8.0 * tanh(scores / 8.0)`, puis les scores sont agrégés par `logsumexp` en flux exact sous cache incrémental (`source_lse_max`, `source_lse_sum` dans `ModelCache`, strictement invariant au découpage en blocs et au padding) avant un **softmax sur les seules sources présentes** (`weights = 0` lorsqu'aucune source non textuelle n'est fournie).
   - **Tête de classification découplée** : le résidu `out_proj(routed)` (initialisé à zéro, contribution strictement nulle à l'initialisation) est injecté **après `self.fusion`** uniquement lorsque `input_ids is not None`, ce qui laisse intact le tronc partagé avec la tête de prévision et élimine le surcoût paramétrique (`+0` paramètre par rapport à v1 : exactement **+21 824 paramètres (+2.95 %)** sur `tiny` et **+333 056 (+0.60 %)** sur `small`).
   - Neutralité bit à bit vérifiée contre la référence (`golden_outputs.py compare` = `0.00e+00`) et lors du chargement d'anciens checkpoints via `--model-overrides`. Aucun mot-clé codé en dur, aucun indice de classe, aucune règle spécifique au générateur.

## 4. Résultats mesurés

### 4.1 Comparaison finale appariée sur `tiny` (3 graines : 42, 43, 44)

Mêmes partitions (`train=240`, `val=60`, `test=90`, `test_unseen=90`), mêmes lots, mêmes initialisations des poids communs, 800 étapes, `batch_size=16`, `lr=1e-3`, sélection sur validation, évaluation finale sur le jeu de test tenu à l'écart (CPU, 2 threads).

| Variante | Params | Test `pair_both_correct` (42 / 43 / 44) | Moyenne ± σ | Écart apparié vs base | Acc. / Macro-F1 | Formulations inédites | `mask_distractor` | Débit (ex/s) | Latence (ms/ex) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 739 506 | 17.8 % / 27.8 % / 11.1 % | **18.9 % ± 8.4 %** | — | 49.4 % / 48.7 % | 3.3 % ± 1.9 % | 16.7 % | 223.4 | 1.966 |
| `head_cross_pool` | 756 114 | 16.7 % / 21.1 % / 75.6 % | **37.8 % ± 32.8 %** | +18.9 ± 39.6 pts | 64.4 % / 62.7 % | 27.4 % ± 35.3 % | 13.3 % | 217.2 | 0.736 |
| `cross_modal_fusion_2` | 821 746 | 90.0 % / 27.8 % / 23.3 % | **47.0 % ± 37.3 %** | +28.1 ± 38.7 pts | 67.0 % / 66.9 % | 32.2 % ± 32.8 % | 38.9 % | 165.8 | 1.071 |
| `source_gated_fusion` (v1, `9819251`) | 761 330 | 64.4 % / 96.7 % / 94.4 % | 85.2 % ± 18.0 % | +66.3 ± 18.5 pts | 92.6 % / 90.6 % | 31.5 % ± 13.2 % | 78.9 % | 194.2 | 0.732 |
| **`source_gated_fusion` (v3, `fee5c4e`)** | **761 330** | **94.4 % / 87.8 % / 98.9 %** | **93.7 % ± 5.6 %** | **+74.8 ± 14.0 pts** | **96.9 % / 96.8 %** | **64.8 % ± 35.4 %** | **93.3 %** | **216.1** | **1.597** |

Témoins moyens sur le jeu de test final pour `source_gated_fusion` (v3, `fee5c4e`) :
- `full` : exactitude image **`100.0 %`**, exactitude série **`93.7 %`** (variance inter-graines en validation réduite de `±15.5 %` à `±1.0 %`)
- `unseen_formulations` : **`64.8 % ± 35.4 %`** (`94.4 % / 25.6 % / 74.4 %`, plus que doublé par rapport à v1)
- `text_only` : `16.7 %` d'exactitude (hasard exact $1/6$)
- `image_and_series_no_text` : `0.0 %` de paires
- `swapped_prompts` : **`0.0 %`** de paires (suit l'inversion de consigne)
- `mask_requested_source` : **`0.0 %`** de paires (aucune fuite depuis la source distractrice)
- `mask_distractor_source` : **`93.3 %`** de paires (contre `16.7 %` pour `baseline`, `38.9 %` pour `cross_modal_fusion_2` et `78.9 %` pour v1)

### 4.2 Confirmation sur le preset `small` (55.6 M paramètres, CUDA)

Graine 42, 400 étapes, `batch_size=16`, `lr=3e-4`, RTX 3060 Ti (pic VRAM `1 286 MiB`, soit `+3 MiB` vs référence) :

| Variante (`small`) | Params | Test `pair_both_correct` | Test Acc. / Macro-F1 | Image / Série | Formulations inédites | `swapped` | `mask_requested` | `mask_distractor` | Débit (ex/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 55 607 282 | **0.0 %** | 27.2 % / 21.1 % | 21.1 % / 33.3 % | 1.1 % | 0.0 % | 2.2 % | 16.7 % | 140.1 |
| `source_gated_fusion` (v1) | 55 940 338 | 58.9 % | 77.2 % / 71.8 % | 82.2 % / 72.2 % | **42.2 %** | 0.0 % | 0.0 % | 47.8 % | 147.9 |
| **`source_gated_fusion` (v3)** | **55 940 338** | **63.3 %** | **81.1 % / 75.5 %** | **82.2 % / 80.0 %** | 34.4 % | **0.0 %** | **0.0 %** | **63.3 %** | **193.3** |

### 4.3 Robustesse sur les paires de test (moyenne 3 graines, `tiny`)

| Scénario (`pair_both_correct`) | `baseline` | `cross_modal_fusion_2` | `source_gated_fusion` (v1) | **`source_gated_fusion` (v3)** |
| :--- | ---: | ---: | ---: | ---: |
| Propre (`full`) | 18.9 % | 47.0 % | 85.2 % | **93.7 %** |
| Source parasite bruitée ($\sigma = 1.5$) | 17.8 % | 45.9 % | 82.2 % | **93.7 %** |
| Source parasite bruitée ($\sigma = 3.0$) | 13.3 % | 44.4 % | 81.5 % | **92.2 %** |
| 25 % de valeurs `NaN` dans la série | 18.5 % | 43.7 % | 72.6 % | **85.9 %** |
| Historique court (16 pas / 12 pas) | 5.9 % / 6.7 % | 23.7 % / 12.6 % | **32.6 %** / 21.9 % | 29.6 % / **23.0 %** |
| Source indispensable manquante | 4.1 % | 3.7 % | **0.0 %** | **0.0 %** |
| Source distractrice manquante | 16.7 % | 38.9 % | 78.9 % | **93.3 %** |

### 4.4 Extension à 3 modalités discordantes simultanées (`image` + `series` + `audio`, commit `b98ad6a`)

L'outil [`tools/instruction_routing_3mod.py`](tools/instruction_routing_3mod.py) génère des triplets équilibrés $(A, B, C)$ tous distincts ($A \neq B$, $B \neq C$, $A \neq C$) sur `tiny` avec `audio_enabled=True` (`train=240`, `val=60`, `test=120` couvrant les 120 triplets ordonnés distincts). Trois consignes écrites sont posées sur les **mêmes tenseurs** `(images, series, audio)` ; le score strict `triple_all_three_correct` exige les 3 réponses exactes simultanément (tout raccourci mono-modalité vaut `0.0 %`, hasard `0.46 %`). Budget égal : 1 000 étapes, `batch_size=18`, `lr=1e-3`, 3 graines appariées (42, 43, 44), sans aucune modification de `SourceGatedFusion` :

| Variante (`tiny + audio`) | Params | Test `triple_all_three_correct` (42 / 43 / 44) | Moyenne ± σ | Macro-F1 | `rotated_prompts` | `mask_requested` | `mask_distractors` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 851 442 | 0.8 % / 2.5 % / 0.8 % | **1.4 % ± 1.0 %** | 35.6 % ± 12.9 % | 0.0 % | 0.3 % | 0.8 % |
| **`source_gated_fusion` (v3)** | **873 266** | **85.0 % / 0.8 % / 72.5 %** | **52.8 % ± 45.4 %** | **78.5 % ± 24.8 %** | **0.0 %** | **0.0 %** | **52.5 %** |

Sur les 2 graines ayant franchi la phase de démarrage image en 1 000 étapes (42 et 44), `source_gated_fusion` atteint **`85.0 %`** (`img=96.7 %`, `ser=87.5 %`, `aud=100.0 %`) et **`72.5 %`** (`img=96.7 %`, `ser=75.8 %`, `aud=100.0 %`), tandis que `baseline` s'effondre systématiquement sur l'audio seul (`aud=90–94 %`, `img≈18 %`, `ser≈17 %`). Sur la graine 43, la modalité `image` n'avait pas encore décroché à 1 000 pas (`aud=90.8 %`, `ser=45.0 %`, `img=15.0 %`).

### 4.5 Pertes auxiliaires sur paires discordantes (diagnostic graine 42, validation)

Sur `tiny` (600 étapes, validation), combiner simultanément perte de texte LM et alignement contrastif `0.05` sur des sources volontairement discordantes dégrade nettement le routage (`31.7 %` sur paires, `mask_distractor = 16.7 %`), confirmant la nécessité de contrôler les objectifs auxiliaires.

### 4.6 Tâches historiques à budget égal (`tiny`, 280 étapes, 3 graines, 256 exemples de test)

Entraînement via `blue train --steps 280 --batch-size 16 --lr 0.001 --modality-dropout 0.3` et évaluation par `tools/benchmark.py` sur les 7 combinaisons de modalités :

| Combinaison | MAE `baseline` | MAE v1 | MAE v3 | Acc. `baseline` | Acc. v3 | Texte `baseline` | Texte v3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `text+image+series` | 0.2535 | **0.2309** | 0.2592 | 100.0 % | 100.0 % | 0.1513 | **0.1489** |
| `text+series` | 0.2573 | **0.2247** | 0.2714 | 100.0 % | 100.0 % | 0.1749 | 0.1752 |
| `image+series` | 0.2466 | **0.2337** | 0.2552 | 100.0 % | 100.0 % | — | — |
| `text+image` | 0.5869 | **0.5713** | 0.6016 | 100.0 % | 100.0 % | 0.1516 | **0.1490** |
| `image` | 0.5516 | **0.5362** | 0.5948 | 100.0 % | 100.0 % | — | — |
| `text` | 0.6222 | 0.6532 | **0.5917** | 100.0 % | 100.0 % | 0.1870 | **0.1869** |
| `series` seule | **0.2463** | 0.3008 | 0.2864 | 54.2 % | **55.2 %** | — | — |

*(Note diagnostique : activer `SourceGatedFusion` sans texte (`input_ids is None`) augmentait la précision `series`-seule à `69.3 %` mais dégradait sa MAE de prévision à `0.4568` par compétition de gradient dans `SeriesEncoder` ; la restriction au cas `input_ids is not None` ramène la MAE `series`-seule à `0.2864`, mieux que v1, tout en préservant l'amélioration sur le texte.)*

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

- **Extension `attention_sinks`, `value_residual` et `qk_residual` (commit `d615030`)** : ajout de la prise en charge des puits d'attention (`sink_k`/`sink_v`, traités dans le split 0 du flash-decoding Triton avec élimination à la compilation quand `NUM_SINKS == 0`, et dans le chemin PyTorch `_decode_attend_static`) et passage interne de `(v0, q0)` dans `DecoderBlock._decode_block_static` et `Blue._decode_step_compute` (y compris avec `latent_reasoning_steps > 1` et padding à gauche). L'équivalence exacte des chemins `_decode_block_static` et `_decode_step_compute` face à `forward` est vérifiée sur CPU (`rtol=1e-4, atol=1e-4`, `golden_outputs = 0.00e+00`), et les tests CUDA (`test_triton_decode_attention_matches_pytorch_with_sinks_and_softcap`, `test_graphed_decoding_matches_eager_with_extended_attention_options`) sont intégrés dans `tests/test_cuda_smoke.py`. *Note ressource* : la mesure de latence GPU avant/après et l'exécution sur GPU de ces deux tests CUDA sur `d615030` n'ont pas été lancées car la RTX 3060 Ti était occupée à > 95 % VRAM (`7 809 / 8 192 MiB`) par la session utilisateur.

## 6. Limites connues et périmètre non testé

- **Jeux de données réels** : aucun jeu multimodal réel local n'était disponible dans le dépôt (et aucun téléchargement externe n'a été effectué). Tous les résultats quantitatifs portent sur des signaux synthétiques contrôlés.
- **Historiques courts** : sans augmentation de longueur de série pendant l'entraînement de la tâche de consigne, tronquer la série de 32 à 12 pas réduit fortement la précision série (`93.7 % -> 23.0 %` sur paires), tandis que la branche image reste insensible.
- **Formulations inédites et variance 3 modalités** : le routage par `logsumexp` par token fait plus que doubler la généralisation hors formulations d'entraînement sur `tiny` (`31.5 % -> 64.8 %`, jusqu'à `94.4 %` sur graine 42), mais une variance inter-graines subsiste sans préentraînement linguistique (`25.6 %` sur graine 43) ainsi qu'en 3 modalités à budget court (1 graine sur 3 bloquée en phase initiale sur l'image à 1 000 pas).
- **Mesure GPU de `d615030`** : l'extension `attention_sinks` + `value_residual` + `qk_residual` sous caches KV fixes / Triton / graphes CUDA est vérifiée sur CPU (`StaticDecodeSinksAndResFormerCpuTests`) et neutre sur `golden_outputs` (`0.00e+00`), mais reste à exécuter et chronométrer sur GPU une fois la VRAM libre.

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
TRITON_CACHE_DIR=runs/.triton_cache .venv/bin/python tools/run_instruction_study.py \
  --preset small --device cuda --threads 2 --seeds 42 --steps 400 \
  --batch-size 16 --lr 3e-4 --warmup 20 --eval-every 80 --evaluate-test \
  --variants-json '{"baseline": {}, "source_gated_fusion": {"source_gated_fusion": true}}' \
  --output-dir runs/repro-small

# 3. Routage 3 modalités discordantes (image + série + audio)
.venv/bin/python tools/instruction_routing_3mod.py \
  --preset tiny --device cpu --threads 2 --seeds 42 43 44 --steps 1000 \
  --batch-size 18 --lr 1e-3 --output-dir runs/repro-3mod

# 4. Démonstration concrète (même image et même série, deux consignes écrites)
.venv/bin/python tools/demo_instruction_routing.py \
  --checkpoint runs/gemini-blue-p2-tiny-lse/source_gated_fusion-seed44.pt \
  --num-pairs 5 --threads 1
```
