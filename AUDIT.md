# Audit du code : corrections et performances

Cet audit a relu les modules du modèle, de l'entraînement, du décodage, de l'optimiseur et de la recherche de vecteurs. Chaque hypothèse de défaut a été confirmée par une reproduction avant correction. Chaque optimisation a été comparée à des sorties de référence de la version d'origine : logits, pertes, gradients de tous les paramètres et générations gloutonnes, stochastiques, spéculatives, Jacobi et en faisceau, sur 14 combinaisons de fonctionnalités. Les écarts restent nuls, ou inférieurs à 2e-5 en relatif lorsque l'ordre des opérations flottantes change.

## Défauts corrigés

| Défaut | Conséquence | Correction |
| --- | --- | --- |
| L'entropie du routeur et les requêtes de la première couche étaient stockées sur les modules (`last_router_entropy`, `last_q_first`) | Le graphe autograd restait vivant après la passe, et `copy.deepcopy(model)` échouait après un pas d'entraînement | Valeurs renvoyées explicitement par `DecoderBlockOutput` ; aucun tenseur du graphe n'est conservé |
| Beam search en lot | Pour B > 1, `beam_width` était ignoré en silence au profit de l'échantillonnage | Recherche par ligne, résultats complétés par `eos_id` |
| Beam plus large que le vocabulaire, ou `eos_id=None` | `IndexError` | Premier pas borné à `vocab_size`, suivi de fin de faisceau corrigé |
| Beam search avec `forecast_adapter_context > 0` et une série | `AttributeError` : champs inexistants dans le réordonnancement du cache | Parcours générique des champs du cache |
| Série 1D de longueur `series_features` dans un JSONL | Diffusée en pas identiques, sans erreur | Formes vérifiées à la lecture, avec fichier et ligne |
| `audit-splits` et signatures de calibration | Ignoraient audio, graphe, nuage 3D, tabulaire et vidéo : faux doublons, jeux tabulaires refusés, calibration acceptée pour une autre combinaison de modalités | Liste unique des modalités d'entrée |
| `generate` en ligne de commande | Échantillonnage non reproductible | Option `--seed` |
| `BlueConfig` modifiée après création (`config.x = ...`) | Jamais revalidée : `n_heads=5`, `top_k=99`, quantiles sans médiane ou booléen remplacé par 1 étaient acceptés puis échouaient plus loin | `Blue` revalide la configuration à la construction |
| `blue export --output` identique au `--checkpoint` | Accepté sans transformation : le checkpoint d'entraînement était remplacé par un export d'inférence (optimiseur, états aléatoires et poids d'origine perdus avec `--use-ema`) | Refusé dans tous les cas |
| Erreurs d'utilisation en ligne de commande | Trace Python complète pour une option ou un fichier invalide | Message `blue : erreur : …` et code 2 (`BLUE_TRACEBACK=1` garde la trace) |
| Checkpoints | Renommage atomique sans `fsync` : après une coupure de courant, `latest.pt` pouvait être vide ou tronqué | Fichier puis répertoire synchronisés avant publication |
| Génération en lot avec padding à gauche et `attention_sinks` ou `dynamic_attn_scale` | Une ligne paddée produisait d'autres logits et tokens que la même ligne seule (positions absolues décalées par le padding) | Positions comptées depuis le premier token valide de chaque ligne, blocs NSA réalignés de même |
| `observed_loss` de validation (`--monitor observed_loss`) | Ignorait les termes ajoutés ensuite (entropie et orthogonalité du routeur, distillation MTP, z-loss, lissage des prévisions) : sélection du meilleur checkpoint sur un autre objectif | Tous les termes pondérés inclus |
| Guidage (`context_guidance_scale`) ou Mirostat combinés à beam, Jacobi ou spéculatif | Option ignorée en silence | `ValueError` explicite |
| `attention_mask=None` passé à `generate` | `TypeError` | Les entrées `None` sont ignorées |
| Échelles INT4 en FP16 | Échelle nulle (0/0) pour des groupes de poids très petits ou nuls | Bornées aux valeurs FP16 représentables |
| `--loss-normalization observed` | `mtp_decay` ignoré, pondération par incertitude absente (les `task_log_vars` ne recevaient aucun gradient) et perte de flow matching supprimée | Même pondération que la passe avant ; identité vérifiée sur un micro-lot |
| Muon appliqué à tout tenseur 2D entraînable | Gains de LayerNorm, biais, embeddings de modalité, fréquences PLR et biais résiduels orthogonalisés | Muon limité aux poids linéaires (et facteurs LoRA), le reste suit AdamW |
| Reprise au milieu d'une époque | Tous les lots déjà vus étaient relus, parsés et assemblés | Les indices sont sautés dans l'échantillonneur de lots, sans lecture |
| `search_embeddings` | Les vecteurs candidats étaient relus et parsés à chaque lot de requêtes | Lots gardés en mémoire dans une limite de 512 Mio |
| Exemple JSONL hors des limites du modèle (série, audio, graphe, nuage ou vidéo trop longs ; NaN ou infini ; modalité désactivée ; catégorie tabulaire hors bornes) | Lu sans erreur puis refusé par le modèle au premier lot qui le contenait : l'entraînement s'arrêtait en cours de route sans indiquer la ligne fautive | Mêmes bornes vérifiées à la lecture, erreur `fichier:ligne` |
| Catégorie tabulaire non entière (`1.7`) | Tronquée en silence à `1` | Refusée ; les flottants entiers (`2.0`) restent admis |
| `blue verify --device cuda` avec hyper-connexions | Échec du contrôle du gradient checkpointing (écart relatif jusqu'à 13) : des gradients mathématiquement nuls (1e-12, flux encore identiques) ne contenaient que du bruit d'arrondi GPU, divisé par leur propre norme ; deux exécutions identiques différaient autant | Plancher à 1e-6 fois la norme globale ; sur GPU, bruit mesuré par une seconde exécution identique, écart exigé sous max(1e-4, 4 × bruit) ; CPU toujours exact |
| `predict` | Une passe avant par exemple | Option `--batch-size` (1 par défaut, sorties inchangées) |

## Performances

Mesures de `tools/benchmark_hotpaths.py`, médianes après échauffement : preset `small`, lot de 8, 96 tokens, 64 tokens générés, 6 threads CPU, RTX 3060 Ti, PyTorch 2.15. Chaque valeur est la meilleure de deux exécutions alternées des deux versions dans la même session. Les données brutes sont dans [audit-hotpaths-before.json](artifacts/audit-hotpaths-before.json) et [audit-hotpaths-after.json](artifacts/audit-hotpaths-after.json).

| Mesure (GPU) | Avant | Après | Gain |
| --- | ---: | ---: | ---: |
| Pas d'entraînement complet par la CLI (`train --preset small`, 60 pas) | 72.6 ms | 59.3 ms | ×1.23 |
| Pas d'entraînement, `small` | 63.0 ms | 54.4 ms | ×1.16 |
| Pas d'entraînement, `small` + SSM/TTT/mémoire | 1051.5 ms | 537.5 ms | ×1.96 |
| Pas d'entraînement, `small` + spectral/ondelettes | 74.1 ms | 54.8 ms | ×1.35 |
| Mémoire de pointe à l'entraînement, `small` (mesurée avant le MoE groupé, qui n'y ajoute qu'environ 12 Mio) | 785 Mio | 738 Mio | −6 % |
| Décodage, `small` | 10.77 ms/token | 7.70 ms/token | ×1.40 |
| Décodage, `small`, sans pertes de routage pendant la génération (mesure ultérieure, invite de 32 tokens) | 7.71 ms/token | 6.87 ms/token | ×1.12 |
| Décodage, `small`, experts du MoE en deux noyaux Triton | 6.89 ms/token | 6.28 ms/token | ×1.10 |
| Pas d'optimiseur AdamW, `small` : version fusionnée | 10.9 ms | 4.1 ms | ×2.66 |
| Décodage, `small`, RoPE en un produit complexe | 6.30 ms/token | 5.89 ms/token | ×1.07 |
| Pas d'entraînement par la CLI, RoPE en un produit complexe | 46.3 ms | 44.8 ms | ×1.03 |
| Pas d'entraînement par la CLI (`train --preset small`), AdamW fusionné | 53.0 ms | 46.4 ms | ×1.14 |
| Pas d'optimiseur Muon, `small` : matrices regroupées par forme, puis Newton-Schulz en BF16 | 105.6 ms | 38 ms | ×2.8 |
| Pas d'entraînement par la CLI avec `--optimizer muon` | 141.2 ms | 74.0 ms | ×1.91 |
| Décodage, `small` + SSM/TTT/mémoire | 18.61 ms/token | 14.44 ms/token | ×1.29 |
| Décodage, preset `hyper` (bf16, invite de 16 tokens), Sinkhorn en un noyau Triton | 302.8 ms/token | 203.2 ms/token | ×1.49 |
| Décodage, preset `hyper`, normalisation RMS stable en un noyau | 207.2 ms/token | 177.9 ms/token | ×1.16 |
| Pas d'entraînement, `small` + normalisation stable | 62.8 ms | 60.3 ms | ×1.04 |
| Décodage, preset `hyper`, experts KAN du MoE en noyaux Triton | 177.5 ms/token | 165.6 ms/token | ×1.07 |
| Mémoire épisodique, 1 024 pas, D=768, M=32 : 8 warps par programme | 179.6 ms | 157.5 ms | ×1.14 |
| Mémoire épisodique (banc, M=8, D=256) : état en registres | 5.3 ms | 1.55 ms | ×3.4 |
| Pas d'entraînement, `small` + 4 flux résiduels, 8 × 256 tokens, Sinkhorn différencié en Triton | 150.0 ms, 1 964 Mio | 123.4 ms, 1 817 Mio | ×1.22 |
| TTT-Linear, avant + arrière | 99.6 ms | 47.4 ms | ×2.10 |
| TTT-Linear, avant + arrière, noyaux Triton (mesure ultérieure : 49 ms avant) | 49.4 ms | 1.2 ms | ×41 |
| TTT-Linear, avant + arrière, 1 024 pas (lot de 4, 12 têtes) | 605 ms | 6.1 ms | ×99 |
| Pas d'entraînement, `small` + SSM/TTT/mémoire, noyaux Triton (mesure ultérieure : 548 ms avant) | 547.9 ms | 151.4 ms | ×3.6 |
| Mémoire épisodique, avant + arrière, noyaux Triton (mesure ultérieure) | 73.9 ms | 5.4 ms | ×13.7 |
| Mémoire épisodique, 1 024 pas, D=768, M=32 (lot de 2) | 866 ms, 1 471 Mio | 179 ms, 701 Mio | ×4.8 |
| Pas d'entraînement, `small` + SSM/TTT/mémoire, avec la mémoire en Triton | 151.6 ms | 83.8 ms | ×1.81 |
| Gated DeltaNet, avant + arrière, noyaux Triton (T=96 / 1 024 / 4 096) | 2.4 / 10.8 / 28.4 ms | 1.1 / 7.6 / 20.7 ms | ×2.2 / ×1.4 / ×1.37 |
| Pas d'entraînement, `small` + SSM/TTT/mémoire, avec Gated DeltaNet en Triton | 83.2 ms, 1 026 Mio | 71.0 ms, 947 Mio | ×1.17 |
| Mémoire épisodique, avant + arrière | 103.6 ms | 69.5 ms | ×1.49 |

| Mesure (CPU) | Avant | Après | Gain |
| --- | ---: | ---: | ---: |
| Pas d'entraînement, `small` + SSM/TTT/mémoire | 977.7 ms | 717.9 ms | ×1.36 |
| TTT-Linear, avant + arrière | 52.9 ms | 31.3 ms | ×1.69 |
| Mémoire épisodique, avant + arrière | 77.4 ms | 59.8 ms | ×1.29 |
| Décodage, `small` | 9.38 ms/token | 8.79 ms/token | ×1.07 |
| Décodage, `small`, sans pertes de routage pendant la génération (mesure ultérieure) | 9.05 ms/token | 8.67 ms/token | ×1.04 |
| Recherche exacte, 3 000 vecteurs contre eux-mêmes | 23.1 s | 0.69 s | ×33 |
| `predict`, 512 lignes texte + série (`--batch-size 32`) | 8.1 s | 1.5 s | ×5.4 |
| Pas d'optimiseur AdamW, `small` : version fusionnée | 103 ms | 29 ms | ×3.55 |
| Pas d'entraînement par la CLI (`train --preset small`), AdamW fusionné | 158.5 ms | 150.3 ms | ×1.05 |
| Pas d'entraînement `small` par défaut (`--threads` non précisé, Ryzen 6 cœurs) | 436 ms (4 threads imposés) | 303 ms (choix de PyTorch : 6) | ×1.44 |
| Pas d'entraînement GPU `small` sur JSONL réel (images en ligne), `--workers` non précisé | 79.3 ms (0 processus) | 59.8 ms (2 processus par défaut sur GPU) | ×1.33 |
| Même entraînement sur 3 époques : processus de lecture persistants | 71.9 ms en moyenne (pics de 836 ms à chaque époque) | 61.9 ms (pics de 117 ms) | ×1.16 |
| 60 pas GPU avec 6 validations sur un JSONL séparé : chargeur de validation persistant | 12.4 s | 9.5 s | ×1.31 |
| `train --preset small --device cuda --steps 100` (défauts : validation et sauvegarde tous les 25 pas), durée totale | 13.3 s | 11.2 s | ×1.19 |

Origine des gains :

- **Boucles récurrentes.** Indexer `x[:, t]` à chaque pas rendait la rétropropagation quadratique : chaque `SelectBackward` matérialisait un tenseur complet. Les pas sont maintenant extraits une seule fois avec `unbind`. TTT intègre son biais à l'état empilé (un `bmm` et un `baddbmm` par pas), calcule son gradient interne avec une `layer_norm` fusionnée et normalise ses sorties en une seule fois après la boucle.
- **Mémoire épisodique en noyaux Triton (CUDA).** Un programme par exemple parcourt toute la séquence ; la mémoire [M, D] et sa projection de lecture restent dans un espace de travail en mémoire globale, servi par le cache, traité tête par tête : toutes les tailles conviennent, y compris celles de `hyper` et `titan`. La mise à jour de la mémoire est linéaire (mem' = lerp(base, v, blend)) : la projection de lecture P = mem · Wᵀ suit donc la même interpolation avec v · Wᵀ, calculé pour tous les pas en un seul produit, et le produit [M, D] × [D, 2D] que la boucle refait à chaque pas disparaît. La passe arrière refait chaque pas depuis les états conservés (lecture, surprise, portes, relaxation vers `init_slots`, normalisation RMS). La boucle reste le chemin CPU et la référence : sorties de référence CPU identiques au bit près ; sur CUDA, sorties, mémoire finale et gradients concordent avec la boucle (relaxation, masques, mémoire fournie, tailles quelconques) et `blue verify --device cuda` passe.
- **Projection de Sinkhorn en un noyau (inférence CUDA).** Les 20 itérations en domaine logarithmique faisaient environ 80 petits noyaux par appel, trois appels par couche des hyper-connexions. Sans gradient sur CUDA, un noyau Triton garde un bloc de matrices [N, N] en registres pendant toutes les itérations (1.2 ms → 16 µs par appel) ; l'entraînement et le CPU gardent les itérations PyTorch, donc les gradients ne changent pas. Écart avec la boucle : 2e-7 ; tokens générés par le preset `hyper` identiques.
- **Normalisation RMS stable en un noyau (CUDA).** La version sans débordement (`stable_rms_norm`, presets `hyper` et `titan`) divisait chaque ligne par son maximum avant les carrés : une dizaine de noyaux par appel, plusieurs centaines par bloc. Les petits tenseurs (décodage, jusqu'à 16 384 éléments) passent par un seul `rms_norm` FP64 : toute valeur finie FP32/BF16/FP16 est inférieure à 3.4e38, son carré tient en FP64. Au-delà, le FP64 des GPU grand public devient lent (8.4 ms contre 0.84 ms pour 16 384 × 768 en bf16) : un noyau Triton fait la même mise à l'échelle en registres, un noyau par passe. Le CPU garde la version PyTorch. Les deux chemins suivent la formule exacte en FP64 de 1e-30 à 1e30.
- **Sinkhorn différencié en Triton.** À l'entraînement, autograd conservait une quarantaine de tenseurs par appel. La passe arrière ne garde plus que les logits et la sortie ; pour chaque demi-itération parcourue à rebours, elle refait en registres les itérations précédentes (quelques centaines d'opérations par matrice 4×4) puis applique dx = dy − exp(y) · somme(dy). Sorties et gradients identiques à l'arrondi près aux itérations PyTorch.
- **Experts du MoE au décodage en Triton.** Pour au plus 64 créneaux en inférence sur CUDA, une table des adresses des poids de chaque expert permet à chaque créneau de lire les poids de son expert : un noyau calcule silu(porte) · montée (avec le terme de Tchebychev des experts KAN, coefficients lus par une seconde table), un second la descente pondérée. Plus de synchronisation `tolist()` par couche ni de boucle par expert ; experts nuls ignorés ; entraînement inchangé. Concorde avec la boucle (FP32 à 1e-6, BF16 à l'arrondi) ; tokens générés identiques sur `small` et `hyper`.
- **Dérivées secondes refusées.** Les passes arrière Triton (TTT, mémoire, Sinkhorn, normalisation stable) ne sont pas différentiables : marquées `once_differentiable`, elles lèvent une erreur avec `create_graph=True` au lieu de renvoyer des dérivées secondes fausses.
- **Optimiseurs.** AdamW utilise sa version fusionnée (un noyau pour tous les paramètres) dès que tous les paramètres sont sur CPU ou CUDA ; `GradScaler` la prend en charge, la reprise reste exacte et un ancien checkpoint reprend avec ses propres réglages. Muon traitait chacune des 263 matrices du preset `small` séparément, alors qu'elles n'ont que 11 formes : sur CUDA, chaque forme est empilée et orthogonalisée par produits par lots, momentum et AdamW passent en opérations `foreach` (format d'état inchangé). Sur CPU, ces versions groupées étaient plus lentes (648 contre 583 ms) : la boucle par paramètre y reste, et sert de référence au test CUDA. Enfin, comme dans le Muon d'origine, les itérations de Newton-Schulz passent en BF16 sur les GPU Ampere et suivants, après une normalisation FP32 : A/B sur 3 graines × 150 pas, pertes de validation 0.7437/0.7292/0.6911 (FP32) contre 0.7441/0.7284/0.6915 (BF16), même moyenne.
- **Gated DeltaNet en noyaux Triton (CUDA).** Chaque couple (exemple, tête) parcourt la séquence avec l'état [K, V] en registres. La passe avant garde l'état tous les 64 pas ; la passe arrière refait chaque tranche depuis son point de reprise dans un espace de travail, puis la parcourt à rebours avec les dérivées de la règle delta écrites à la main : la mémoire reste proportionnelle au nombre de tranches (4 096 pas : 342 → 197 Mio). Le masque est toujours transmis (aucune synchronisation). Sorties, état final et gradients concordent à 1e-5 avec les deux algorithmes PyTorch (blocs WY et pas à pas), qui restent le chemin CPU.
- **RoPE en un produit complexe.** La rotation de chaque paire (pair, impair) coûtait six opérations élémentaires, un empilement et une copie, deux fois par couche d'attention : 16 des 30 opérations d'une attention par token décodé. En FP32, chaque paire est vue comme un nombre complexe et multipliée par une table cos + i·sin mise en cache (un seul noyau) ; les entrées non alignées par paires, BF16 et FP16 gardent la formule par paires. Mêmes valeurs (test), tokens identiques ; sorties de référence CPU identiques sauf quelques gradients MLA et d'attention différentielle (au plus 1e-5 en relatif).
- **Génération sans pertes de routage.** Avec un cache, le modèle refuse toute cible ; chaque couche MoE calculait pourtant, pour chaque token généré, l'entropie du routeur, la perte d'équilibrage et la z-loss : environ 13 des 58 opérations lancées par couche et par token, dans une boucle limitée par les lancements de noyaux (1 090 par token sur le preset `small`, pour 2.3 ms de calcul GPU). Ces termes sont omis quand le cache est actif ; l'usage des experts reste mesuré. Tokens générés identiques sur CPU et GPU, sorties de référence sans cache identiques au bit près.
- **TTT en noyaux Triton (CUDA).** Même ainsi, la boucle lançait une soixantaine de petits noyaux par token : 6 000 lancements pour 11 ms de calcul GPU sur un pas de 60 ms. Chaque couple (exemple, tête) parcourt maintenant toute la séquence dans un seul programme Triton qui garde l'état [K+1, K] en registres (`blue/ttt_triton.py`). La passe arrière refait chaque pas depuis les états conservés par la passe avant (autograd les gardait déjà pour la boucle) et applique la dérivée exacte du gradient interne de la normalisation. La boucle PyTorch reste le chemin CPU, celui des GPU antérieurs à Volta et la référence des tests : sorties, état final et tous les gradients concordent à l'arrondi FP32 près (avec relaxation, positions masquées, état en cache et K quelconque). Sur CPU, la boucle réorganisée donne les mêmes sorties et générations ; seuls quelques gradients changent, d'au plus 7e-8 en relatif, parce qu'autograd les accumule dans un autre ordre. Sur CUDA, les écarts restent inférieurs au bruit des additions atomiques d'une exécution à l'autre. `blue verify --device cuda` passe avec TTT activé.
- **MoE par multiplications groupées natives.** Sur CUDA, dès 64 jetons, les experts SwiGLU standards sont calculés en deux `torch._grouped_mm` sur les créneaux triés par expert, avec des bornes de groupes restées sur le GPU : plus de boucle par expert ni de synchronisation `tolist()` par couche. Pas d'entraînement GPU `small` de bout en bout : 62.8 → 53.1 ms (médianes, trois paires alternées) ; gradients des experts égaux à la boucle à 8.5e-7 près. Le décodage (un jeton) garde la boucle, plus rapide qu'un empilement des poids à chaque token. Les experts nuls y forment des groupes à poids nuls : `_grouped_mm` ne calcule pas les lignes hors groupes, dont le gradient d'entrée reste non initialisé (une première version, non publiée, corrompait ainsi les gradients en amont ; le test CUDA compare désormais tous les gradients à la boucle). Avec deux experts nuls : 51.1 → 47.1 ms. Les experts sans jeton ne reçoivent pas de gradient (None), comme dans la boucle, pour que l'optimiseur continue de les ignorer. Les experts KAN gardent la boucle (leurs coefficients recevraient sinon un gradient nul). Une première version gardait les poids empilés de tous les experts jusqu'à la passe arrière (mémoire de pointe +13 % sur `small`, +530 Mio avec 16 experts de 1536) ; une fonction autograd dédiée ne sauvegarde plus que les références aux poids et refait l'empilement, temporairement, en arrière : mémoire égale à la boucle (810 → 822 Mio, 1615 → 1615 Mio) pour l'essentiel du gain (51 → 46 ms ; 69 → 64 ms).
- **Synchronisations GPU.** Un seul indicateur « toutes les positions sont valides » est calculé par passe et conservé dans `ModelCache`, au lieu de `key_valid.all()` et `nonzero()` dans chaque couche. Le MoE répartit les tokens avec un tri stable et un `scatter_add`, lus en une seule synchronisation, au lieu d'un `torch.where` synchronisant par expert. Les blocs d'encodeur reçoivent la même indication, les composantes de la perte journalisée sont copiées vers l'hôte en un seul transfert et les vérifications de cibles en une seule lecture.
- **Tables RoPE.** Cosinus et sinus sont mis en cache par module. Ils sont reconstruits si `inv_freq` est réassigné (chargement de checkpoint) ou si le device ou le dtype change, et ne sont jamais sérialisés.
- **Mélangeurs temporels.** Les boucles Python par exemple (spectral, ondelettes, historique de prévision) traitent ensemble les lignes de même longueur valide (`blue/ragged.py`), ce qui garde chaque calcul inchangé.
- **Convolutions d'images et de vidéos.** Format `channels_last` pour l'encodeur de vision (avant + arrière : 52 → 39 ms sur CPU, 5.7 → 3.9 ms sur GPU ; pas d'entraînement `small` sur CPU : environ 322 → 307 ms) et `channels_last_3d` pour la vidéo sur CPU (50.9 → 40.1 ms). Sorties modifiées d'au plus 1.2e-6 en relatif.
- **RMSNorm.** Le noyau fusionné `F.rms_norm` applique aussi le gain : la passe avant est identique au bit près, sans le retour au dtype réduit suivi d'une nouvelle promotion en FP32 sous autocast (moins d'activations sauvegardées).

Sur le preset `small`, `--amp bf16` reste plus lent que FP32 sur GPU (76.9 contre 68.9 ms par pas avec la CLI) : à cette taille, le temps est dominé par les lancements de noyaux et les conversions vers FP32 des routeurs, normalisations et récurrences. Avec un modèle plus large (`d_model=768`, `hidden_dim=2048`, 454 M paramètres, 256 tokens), bf16 est 1.9 fois plus rapide (161 contre 298 ms par pas).

Le preset `hyper` (1.85 milliard de paramètres, bf16, RTX 3060 Ti) fonctionne en inférence (3.8 Gio de pointe) mais décode à environ 320 ms par token : 16 couches × 2 itérations latentes, et la projection de Sinkhorn des hyper-connexions (20 itérations sur des matrices 4×4, trois fois par couche) occupait à elle seule 30 % du temps, en lancements de petits noyaux. Plutôt qu'une compilation (`torch.compile`), qui n'apportait rien de bout en bout à l'entraînement (voir ci-dessous) et imposerait de compiler à l'exécution, un noyau Triton calcule désormais cette projection en inférence : environ 203 ms par token (mesure ultérieure, invite de 16 tokens : 303 ms avant).

L'option globale `--matmul-precision high` active TF32 pour les produits matriciels FP32 (désactivé par défaut, résultats inchangés). Sur un pas d'entraînement isolé (lot de 8, 256 tokens), elle accélère le preset `small` de ×1.09 (77.2 contre 71.1 ms) et un modèle de 454 M paramètres de ×1.27 (294.8 contre 232.8 ms) ; la boucle CLI du preset `small` sur les textes courts synthétiques, limitée par les lancements de noyaux, n'en bénéficie pas (62.2 contre 62.1 ms).

Les experts routés du MoE représentent environ 39 % d'un pas d'entraînement GPU du preset `small` (50.9 ms, contre 31.2 ms si l'on ne garde que l'expert partagé). Un calcul groupé de tous les experts (deux `bmm` sur des groupes complétés jusqu'à l'expert le plus chargé) s'est révélé plus lent (55.5 ms sur GPU, 536 ms contre 320 ms sur CPU) : l'empilement des poids et le remplissage coûtent davantage que les lancements économisés. Calculer au contraire chaque expert sur tous les jetons, sans aiguillage ni synchronisation, est aussi plus lent (63.5 contre 50.6 ms sur GPU, 558 contre 318 ms sur CPU). L'aiguillage actuel reste le meilleur compromis mesuré ; aucun de ces deux essais n'a été conservé.

Inférence quantifiée sur CPU (preset `small`, 6 threads, décodage glouton) : FP32 9.07 ms par token pour 212 Mio, INT8 7.71 ms pour 63 Mio, INT4 13.09 ms pour 41 Mio. L'INT8 est à la fois plus compact et plus rapide (moins de mémoire lue) ; l'INT4 gagne encore en taille mais paie le dépaquetage de ses demi-octets à chaque appel (une variante vectorisée du dépaquetage, exacte, s'est montrée plus lente et n'a pas été conservée).

Une sauvegarde de checkpoint `small` (542 Mo avec l'optimiseur) coûte environ 450 ms, dont la moitié pour `fsync`. Une écriture en arrière-plan (instantané CPU puis sérialisation dans un thread) a été essayée : la boucle d'entraînement, limitée par Python, ralentissait davantage (100 pas : 12.3 contre 11.2 s) à cause de la copie de l'instantané et de la concurrence pour le GIL. Elle n'a pas été conservée ; la sauvegarde double au même pas est en revanche évitée (lien physique entre `best.pt` et `latest.pt`).

Un essai de `torch.compile` sur les blocs du décodeur (preset `small`) accélérait un pas isolé de 51.5 à 41.5 ms, mais n'apportait rien dans la boucle d'entraînement réelle (61.7 contre 59.5 ms) : les formes changent d'un lot à l'autre (abandon de modalités, validation) et les recompilations annulent le gain. L'option n'a donc pas été conservée.

## Vérifications

- `tests/test_audit_regressions.py` et `tests/test_ragged.py` couvrent chaque défaut ci-dessus : copie après entraînement, absence de graphe résiduel (y compris après recalcul des checkpoints), beam en lot, refus des options incompatibles, échelles INT4, identité de l'objectif observé, gradients des poids d'incertitude, répartition Muon, tables RoPE, indicateur dense, cache de recherche et détection d'un fichier modifié.
- 517 tests passent sous Python 3.14 (CUDA) et 515 sous Python 3.11 (CPU, les 2 tests CUDA étant ignorés), ainsi que le lint `ruff`. Un test d'échantillonnage dépendant de l'état aléatoire global échouait sous 3.11 ; il est corrigé et `blue verify` restaure désormais cet état. Des tests multi-processus et de benchmark échouaient lors d'exécutions parallèles deux fois plus lentes que d'habitude : la cause était la pression mémoire (swap) créée par 8 Go de fichiers d'essai de l'audit dans `/tmp`, monté en RAM. Ces fichiers supprimés, cinq exécutions complètes consécutives passent. Le test de faisceau `test_wave18_features`, dont le modèle dépendait des tests exécutés avant lui, reçoit désormais une graine fixe. La CI exécute désormais les tests en parallèle (`pytest -n auto`) : environ 2 minutes sur 4 cœurs contre plus de 25 minutes en série ; cette durée n'a pas encore été observée sur GitHub Actions.
- Balayage des modes de génération (glouton, échantillonnage, faisceau, spéculatif glouton et stochastique, Jacobi, guidage) sur 23 fonctionnalités, avec et sans contexte : aucun échec. Paramètres d'échantillonnage extrêmes (400 combinaisons) et séries extrêmes (entièrement manquantes, constantes, ±1e30, 1e-30) : sorties et gradients finis.
- Les quatre outils de `tools/` sans test (`make_dataset`, `profile_runtime`, `compare_modality_training`, `compare_top1_routing`) et `benchmark_hotpaths` s'exécutent désormais dans la suite ; l'empreinte du cache mesurée par `profile_runtime` reste celle publiée dans `IMPROVEMENTS.md` (56 832 octets, positions 31 / 160 / 31).
- Couverture des tests (`pytest --cov=blue`) : 93 % des lignes du paquet ; l'alignement distribué, exécuté dans des sous-processus DDP, n'est pas compté par cette mesure.
- Aller-retour sauvegarde/chargement de checkpoint sur 12 combinaisons de fonctionnalités : sorties et générations identiques au bit près. Invariance à la composition du lot et au padding à droite sur l'ensemble des fonctionnalités : écart ≤ 3e-7. Gradient checkpointing : pertes et gradients identiques au bit près sur 10 configurations.
- Génération incrémentale avec cache contre calcul complet, sur 45 combinaisons aléatoires de fonctionnalités : écart maximal de 6e-7.
- Entraînement GPU réel (`train --preset small --device cuda`, 60 pas) en FP32, bf16 et FP16 : perte 8.15 → 0.937 / 0.934 / 0.942, perte de validation 0.949 / 0.947 / 0.955. En FP16, `GradScaler` saute deux pas au démarrage (débordements détectés puis échelle réduite), puis l'apprentissage se poursuit : le chemin FP16 sur GPU, non exécuté lors des rapports précédents, est ainsi vérifié.
- Commandes d'ajustement et d'inférence sur GPU : `calibrate`, `evaluate`, `refine-forecast`, `refine-series-classifier`, `calibrate-series-probability`, `calibrate-series-set`, `predict`, `embed` et `verify` s'exécutent avec `--device cuda` ; tête temporelle et ensembles conformes identiques à ceux calculés sur CPU (36/36 exemples). `verify --device cuda` échouait jusqu'ici sur le contrôle du gradient checkpointing (tolérance absolue trop stricte pour les additions atomiques GPU) ; il passe désormais.
- A/B Muon (3 seeds, 150 pas, données synthétiques) : perte de validation inchangée à la précision du bruit (0.8291 contre 0.8295, 0.8382 contre 0.8374, 0.7700 contre 0.7707). La correction repose sur la définition de Muon, pas sur un gain mesuré sur ces données faciles.

## Maintenance

- Option globale `--deterministic` : deux entraînements GPU identiques divergeaient (392 tenseurs, jusqu'à 6e-6, à cause des additions atomiques) ; avec l'option, deux exécutions et une reprise sur GPU sont identiques au bit près (preset `small` : environ 63 ms par pas au lieu de 60).
- `train --resume auto` reprend depuis `OUTPUT/latest.pt` s'il existe et démarre sinon un nouvel entraînement : une tâche interrompue se relance avec la même commande (reprise identique au bit près, testée).
- `metrics.jsonl` indique la durée de chaque pas (`step_seconds`) ; l'EMA des poids se met à jour en une opération multi-tenseurs (2.3 → 1.6 ms sur GPU pour `small`, résultat identique).

- `Blue._encode_inputs` est l'unique chemin d'encodage des modalités non textuelles, partagé par `forward` et `encode_modalities` (sorties identiques au bit près).
- `Blue._parallel_decode` porte la boucle commune des décodeurs spéculatifs (glouton et stochastique) et de Jacobi ; chacun ne fournit plus que sa proposition et sa règle d'acceptation (−83 lignes, sorties et flux aléatoire identiques).
- `Blue._reorder_cache` parcourt génériquement les champs du cache.
- `modalities.INPUT_MODALITIES` est la liste unique des entrées utilisée par la sélection des modalités, les signatures de calibration, l'audit des jeux et les journaux d'entraînement.
- La restauration des options d'entraînement à la reprise passe par un seul assistant, avec les mêmes contrôles et messages.

## Compatibilité

Les poids des checkpoints restent compatibles. Seul l'état de l'optimiseur d'un entraînement Muon antérieur ne correspond plus à la nouvelle répartition des groupes : la reprise s'arrête alors avec un message explicite, et `--init-from` repart des mêmes poids avec un optimiseur neuf. `SparseMoE.forward` renvoie un cinquième élément (entropie du routeur) et `DecoderBlock.forward` un `NamedTuple` ; `last_null_fraction` reste lisible comme avant.

## Pistes restantes

Mesures faites sur le preset `small` (RTX 3060 Ti, Ryzen 6 cœurs) ; chaque piste est classée par gain attendu et risque.

- **Décodage GPU par CUDA graphs.** Le décodage (`small` : 6.3 ms par token, `hyper` : 166 ms) reste limité par le lancement de petits noyaux ; seule une capture en CUDA graph le réduirait nettement. Les experts du MoE ne synchronisent plus au décodage ; restent un cache KV de taille fixe, des positions et un indicateur de validité sous forme de tenseurs, et les tests `bool(valid.all())` : refonte importante du cache, non entreprise.
- **Décodage `hyper`, suite** : environ 20 400 opérations par token ; par bloc, l'attention (372), les hyper-connexions (316 : conversions des poids des projecteurs en FP32 à chaque appel, routage) et le MoE (258, dont le routeur hyperbolique qui recalcule la carte exponentielle de ses poids à chaque appel). Chaque poste isolé pèse 1 à 2 %.
- **Entraînement en `--amp bf16` sur le preset `small`** : le GPU calcule moins longtemps qu'en FP32 (28 contre 38 ms), mais l'autocast ajoute environ 1 150 conversions et le pas devient limité par le processeur (50.5 contre 46.3 ms) ; le gain n'apparaît qu'avec des modèles plus larges.
- **MoE** : à l'entraînement, le chemin `torch._grouped_mm` (ci-dessus) ne couvre ni KAN, ni DoRA/quantification, ni le CPU (au décodage, le noyau Triton couvre KAN). `torch._grouped_mm` fonctionne désormais sur CPU, mais y est plus lent que la boucle par expert (pas d'entraînement `small` : 169 contre 178 ms, trois paires alternées) : non retenu.
- **Mémoire épisodique** : les petites mémoires (jusqu'à 4 096 valeurs d'état) tiennent désormais en registres, toutes têtes ensemble (1.55 ms sur le banc) ; les grandes (`hyper` : 157 ms pour 1 024 pas) restent traitées tête par tête en mémoire globale, avec un seul programme par exemple : seuls B multiprocesseurs travaillent. Répartir les têtes entre programmes exigerait deux réductions globales par pas (normes RMS, surprise). Sur CPU, tenir la projection à jour par interpolation ne supprime qu'environ 14 ms sur 66 (produit matriciel) en ajoutant des opérations élémentaires : non retenu.
- **Gated DeltaNet** : le noyau Triton est séquentiel par couple (exemple, tête) ; sur de très longues séquences, un noyau par blocs du type flash-linear-attention exploiterait davantage le GPU (4 096 pas : 20.7 ms).
- **Déquantification INT4 à chaque appel** : seule une multiplication matricielle sur poids 4 bits (noyau dédié) rendrait l'INT4 plus rapide que le FP32 sur CPU.
- TTT sur CPU avec une passe arrière écrite à la main (boucle PyTorch sans graphe autograd) : 34.7 ms contre 31.3 ms pour la boucle autograd, le coût étant celui des opérations elles-mêmes ; non retenu.
- Gains mesurés inférieurs à 3 %, non retenus : têtes de classification et de prévision pendant le décodage (2 %), génération des lots synthétiques (au plus 3 %), mémoire épinglée pour les transferts (0 %), division de l'usage des experts par un nombre d'itérations égal à 1 (moins de 1 %), indication `dense` transmise à TTT et à la mémoire pour éviter leur `bool(valid.all())` (1.7 % au décodage `small` + SSM/TTT/mémoire).

## Reproduire

```bash
.venv/bin/python tools/golden_outputs.py record --output runs/golden-before.pt   # avant une modification
.venv/bin/python tools/golden_outputs.py record --output runs/golden-after.pt    # après
.venv/bin/python tools/golden_outputs.py compare runs/golden-before.pt runs/golden-after.pt --tolerance 1e-5
.venv/bin/python tools/benchmark_hotpaths.py --device cpu --device cuda --output runs/hotpaths.json
.venv/bin/python -m pytest -n 8 --dist worksteal tests   # ou : python -m unittest discover -s tests
ruff check blue tools tests
```
