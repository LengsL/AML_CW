# CIFAR-10 distillation

Experiment SHA-256: `9211348294a82c400a2fd2db1e06f83ddb49fc1f39006081558a9001b6e88174`

## Hypothesis and falsification criteria

**Pre-registered hypothesis.** Does adding a residual skip connection to a small CNN change how much it benefits from knowledge distillation? The skip connection is expected to improve gradient flow and low-level feature reuse across the two-convolution block, producing a non-zero Skip gain minus Plain gain. Each paired gain is KD minus Hard accuracy in percentage points for the same seed, and the interaction may differ between supervised ResNet-18 and zero-shot CLIP.

Plain CNN and Skip CNN share identical trainable layers, with 40,618 parameters and 10,324,480 conv/linear MACs per image. Skip CNN adds only 8,192 elementwise residual additions per image, less than 0.08% of conv/linear MACs.

**Reconsideration criteria.** Similar Skip CNN improvements under hard-label and distilled training would yield a near-zero Skip gain minus Plain gain. A near-zero interaction or inconsistent signs across seeds would favor a general optimization explanation and prompt revision or rejection of the distillation-interaction hypothesis. If permuting CLIP secondary-class logits fails to reduce the CLIP Skip minus Plain gain difference, the diagnostic provides no basis for attributing the observed interaction to secondary-class correspondence.

## Experimental protocol and matched capacity

| Item | Protocol |
| --- | --- |
| CIFAR-10 training split | 45,000-image pool, 10,000-image student subset of the pool, and 5,000 disjoint common validation images. |
| Matched students | 40,618 parameters and 10.32M MACs each. Skip CNN adds 8,192 residual additions. |
| Fixed examples | No augmentation keeps inputs aligned with the cached teacher targets and makes comparisons use the same examples. |
| Teacher exposure | The frozen ResNet backbone feeds a head fitted on the 45k pool, which includes the student subset. CLIP uses zero-shot prompts without CIFAR-10 fitting. |
| Student optimization | AdamW, 20 epochs, batch size 128, learning rate 0.001, weight decay 0.0001. |
| Seeds | Tuning 13, main 0, 1, 2. |
| Official test | 10,000 images evaluated after all 56 runs are verified. |

## Task 1 · Teacher performance

| Teacher | Validation 5k top-1 | Student 10k top-1 | Entropy T=1 (nats) | Entropy T=2 (nats) | Entropy T=4 (nats) | Entropy T=8 (nats) |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | 87.06% (4,353/5,000) | 88.48% (8,848/10,000) | 0.3955 | 0.9470 | 1.7141 | 2.1451 |
| CLIP ViT-B/32 | 89.66% (4,483/5,000) | 89.78% (8,978/10,000) | 0.4767 | 1.3061 | 2.0332 | 2.2453 |

## Teacher pre-softmax score scale

| Teacher (student split) | Mean | Overall SD | Mean row SD | Top1-Top2 margin | [Min, Max] |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | -1.717 | 4.096 | 3.927 | 3.920 | [-14.196, 17.858] |
| CLIP ViT-B/32 | 21.133 | 2.693 | 2.323 | 3.417 | [11.618, 32.284] |

We preserve raw pre-softmax logits from the ResNet-18 linear probe and from CLIP (`exp(logit_scale) * cosine_similarity`). To accommodate their different score scales, each teacher gets the same eight-configuration validation tuning budget (`T in {1, 2, 4, 8}`, `alpha in {0.25, 0.5}`) with temperature softmax and `T^2` gradient-magnitude scaling, and its selected `(T*, alpha*)` is held fixed across Plain and Skip CNNs.

## ResNet-18 linear probe weight-decay search

| Weight decay | Training loss | Validation correct | Validation top-1 | Selected |
| --- | --- | --- | --- | --- |
| 0 | 0.34192 | 4,352/5,000 | 87.04% |  |
| 0.0001 | 0.34193 | 4,352/5,000 | 87.04% |  |
| 0.001 | 0.34198 | 4,352/5,000 | 87.04% |  |
| 0.01 | 0.34252 | 4,353/5,000 | 87.06% | Yes |

CLIP used 18 templates per class. Each class vector is the normalized mean of its normalized prompt embeddings.

## Task 2 · Tuning grid (32 runs)

| Teacher | CNN | T | α | Val correct | Val accuracy (%) | Mean across CNNs (%) | Shared choice |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | Plain CNN | 1 | 0.25 | 3295 | 65.90 | 66.43 |  |
| ResNet-18 | Plain CNN | 1 | 0.5 | 3330 | 66.60 | 67.12 |  |
| ResNet-18 | Plain CNN | 2 | 0.25 | 3384 | 67.68 | 67.79 | Yes |
| ResNet-18 | Plain CNN | 2 | 0.5 | 3306 | 66.12 | 67.40 |  |
| ResNet-18 | Plain CNN | 4 | 0.25 | 3340 | 66.80 | 67.63 |  |
| ResNet-18 | Plain CNN | 4 | 0.5 | 3334 | 66.68 | 65.55 |  |
| ResNet-18 | Plain CNN | 8 | 0.25 | 3410 | 68.20 | 67.34 |  |
| ResNet-18 | Plain CNN | 8 | 0.5 | 3335 | 66.70 | 64.93 |  |
| ResNet-18 | Skip CNN | 1 | 0.25 | 3348 | 66.96 | 66.43 |  |
| ResNet-18 | Skip CNN | 1 | 0.5 | 3382 | 67.64 | 67.12 |  |
| ResNet-18 | Skip CNN | 2 | 0.25 | 3395 | 67.90 | 67.79 | Yes |
| ResNet-18 | Skip CNN | 2 | 0.5 | 3434 | 68.68 | 67.40 |  |
| ResNet-18 | Skip CNN | 4 | 0.25 | 3423 | 68.46 | 67.63 |  |
| ResNet-18 | Skip CNN | 4 | 0.5 | 3221 | 64.42 | 65.55 |  |
| ResNet-18 | Skip CNN | 8 | 0.25 | 3324 | 66.48 | 67.34 |  |
| ResNet-18 | Skip CNN | 8 | 0.5 | 3158 | 63.16 | 64.93 |  |
| CLIP ViT-B/32 | Plain CNN | 1 | 0.25 | 3238 | 64.76 | 65.55 |  |
| CLIP ViT-B/32 | Plain CNN | 1 | 0.5 | 3288 | 65.76 | 65.64 |  |
| CLIP ViT-B/32 | Plain CNN | 2 | 0.25 | 3380 | 67.60 | 67.85 |  |
| CLIP ViT-B/32 | Plain CNN | 2 | 0.5 | 3294 | 65.88 | 66.83 |  |
| CLIP ViT-B/32 | Plain CNN | 4 | 0.25 | 3421 | 68.42 | 67.87 | Yes |
| CLIP ViT-B/32 | Plain CNN | 4 | 0.5 | 3261 | 65.22 | 65.25 |  |
| CLIP ViT-B/32 | Plain CNN | 8 | 0.25 | 3347 | 66.94 | 67.36 |  |
| CLIP ViT-B/32 | Plain CNN | 8 | 0.5 | 3143 | 62.86 | 62.17 |  |
| CLIP ViT-B/32 | Skip CNN | 1 | 0.25 | 3317 | 66.34 | 65.55 |  |
| CLIP ViT-B/32 | Skip CNN | 1 | 0.5 | 3276 | 65.52 | 65.64 |  |
| CLIP ViT-B/32 | Skip CNN | 2 | 0.25 | 3405 | 68.10 | 67.85 |  |
| CLIP ViT-B/32 | Skip CNN | 2 | 0.5 | 3389 | 67.78 | 66.83 |  |
| CLIP ViT-B/32 | Skip CNN | 4 | 0.25 | 3366 | 67.32 | 67.87 | Yes |
| CLIP ViT-B/32 | Skip CNN | 4 | 0.5 | 3264 | 65.28 | 65.25 |  |
| CLIP ViT-B/32 | Skip CNN | 8 | 0.25 | 3389 | 67.78 | 67.36 |  |
| CLIP ViT-B/32 | Skip CNN | 8 | 0.5 | 3074 | 61.48 | 62.17 |  |

## Shared choice versus each architecture's optimum

| Teacher | CNN | Shared choice | Architecture optimum | Shared (%) | Optimum (%) | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | Plain CNN | T=2, α=0.25 | T=8, α=0.25 | 67.68 | 68.20 | 0.52 |
| ResNet-18 | Skip CNN | T=2, α=0.25 | T=2, α=0.5 | 67.90 | 68.68 | 0.78 |
| CLIP ViT-B/32 | Plain CNN | T=4, α=0.25 | T=4, α=0.25 | 68.42 | 68.42 | 0.00 |
| CLIP ViT-B/32 | Skip CNN | T=4, α=0.25 | T=2, α=0.25 | 67.32 | 68.10 | 0.78 |

Shared settings maximize mean validation accuracy across the two CNNs for each teacher. Ties favor smaller alpha, then lower temperature.

## Task 2 · Common validation

| CNN | Supervision | Accuracy (%, mean ± SD) | Paired KD gain (pp, mean ± SD) |
| --- | --- | --- | --- |
| Plain CNN | Hard only | 66.39 ± 4.32 | — |
| Plain CNN | ResNet-18 | 68.41 ± 0.39 | 2.03 ± 4.13 |
| Plain CNN | CLIP ViT-B/32 | 67.29 ± 0.39 | 0.90 ± 4.49 |
| Skip CNN | Hard only | 63.55 ± 1.57 | — |
| Skip CNN | ResNet-18 | 64.49 ± 2.99 | 0.94 ± 4.55 |
| Skip CNN | CLIP ViT-B/32 | 65.15 ± 1.78 | 1.60 ± 3.02 |

## Common validation · Skip minus Plain interaction

| Teacher | Gain difference (pp, mean ± SD) |
| --- | --- |
| ResNet-18 | -1.09 ± 8.57 |
| CLIP ViT-B/32 | 0.70 ± 7.08 |

## Task 2 · Official test

| CNN | Supervision | Accuracy (%, mean ± SD) | Paired KD gain (pp, mean ± SD) |
| --- | --- | --- | --- |
| Plain CNN | Hard only | 66.26 ± 4.53 | — |
| Plain CNN | ResNet-18 | 68.66 ± 0.73 | 2.40 ± 3.91 |
| Plain CNN | CLIP ViT-B/32 | 67.43 ± 0.62 | 1.17 ± 4.59 |
| Skip CNN | Hard only | 63.29 ± 1.21 | — |
| Skip CNN | ResNet-18 | 65.01 ± 3.51 | 1.72 ± 4.70 |
| Skip CNN | CLIP ViT-B/32 | 65.45 ± 1.55 | 2.16 ± 2.44 |

## Official test · Skip minus Plain interaction

| Teacher | Gain difference (pp, mean ± SD) |
| --- | --- |
| ResNet-18 | -0.68 ± 8.61 |
| CLIP ViT-B/32 | 0.99 ± 6.80 |

## CLIP secondary-class permutation · Validation only

| Seed | Aligned interaction (pp) | Permuted interaction (pp) | Aligned minus permuted (pp) |
| --- | --- | --- | --- |
| 0 | -7.14 | -4.14 | -3.00 |
| 1 | 6.64 | 6.42 | 0.22 |
| 2 | 2.60 | 11.30 | -8.70 |
| Mean ± sample SD |  |  | -3.83 ± 4.52 |

Sensitivity to secondary-class correspondence does not identify an internal feature-retention mechanism.

**What this diagnostic can tell us.** The permutation holds true-class logits, tied top-1 maxima, and per-row logit multisets fixed. This preserves per-row softmax entropy at each `T in {1, 2, 4, 8}` (verified to floating-point tolerance). A drop in CLIP distillation gain or in the Skip minus Plain interaction isolates sensitivity to semantically aligned secondary-class probabilities while controlling for generic smoothing and entropy regularization.

**What this diagnostic cannot tell us.** It does not directly measure internal layer representations or identify a specific feature-retention mechanism. The diagnostic is evaluated only on common validation, preserving official test isolation, and cannot by itself generalize to ResNet-18 or deeper architectures.

## Figures

| Figure | Measured takeaway |
| --- | --- |
| [test_accuracy.png](../figures/test_accuracy.png) | Highest mean test accuracy: Plain CNN / ResNet-18, 68.66%. |
| [test_paired_gains.png](../figures/test_paired_gains.png) | Mean paired gains: Plain CNN / ResNet-18 +2.40 pp, Plain CNN / CLIP ViT-B/32 +1.17 pp, Skip CNN / ResNet-18 +1.72 pp, Skip CNN / CLIP ViT-B/32 +2.16 pp. |
| [test_architecture_effect.png](../figures/test_architecture_effect.png) | Mean Skip minus Plain interactions: ResNet-18 -0.68 pp, CLIP ViT-B/32 +0.99 pp. |
| [validation_clip_diagnostic.png](../figures/validation_clip_diagnostic.png) | Mean aligned minus permuted interaction: -3.83 pp. |
| [tuning_heatmap.png](../figures/tuning_heatmap.png) | Largest validation gap between shared and architecture-specific choices: 0.78 pp. |
| [learning_curves.png](../figures/learning_curves.png) | Mean validation accuracy change, epoch 1 to 20: Plain CNN / Hard only +26.81 pp, Plain CNN / ResNet-18 +28.19 pp, Plain CNN / CLIP ViT-B/32 +28.91 pp, Skip CNN / Hard only +27.80 pp, Skip CNN / ResNet-18 +26.70 pp, Skip CNN / CLIP ViT-B/32 +30.00 pp. |
| [teacher_diagnostics.png](../figures/teacher_diagnostics.png) | Mean student entropy change from T=1 to T=8: ResNet-18 +1.750 nats, CLIP ViT-B/32 +1.769 nats. |
