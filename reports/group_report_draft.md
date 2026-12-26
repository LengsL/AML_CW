# Residual Connections and Knowledge Distillation in a Compact CIFAR-10 CNN: A Matched-Capacity and Stability Investigation

**Module:** COMP4132 Advanced Machine Learning  
**Team ID:** `[INSERT ASSIGNED GROUP ID]`  
**Group Members:** `[Member 1 (ID)]`, `[Member 2 (ID)]`, `[Member 3 (ID)]`  
**Provenance:** Frozen commit `786d44e` (`AML_CW`); V1 SHA-256 `9211348294a82c40`; Study 2 SHA-256 `cb58709953b6b2ce`.

---

## 1. Introduction

Knowledge distillation (KD) transfers supervision from a larger teacher to a compact student by combining hard labels with softened teacher probabilities (Hinton et al., 2015). While KD is widely applied for model compression, how specific architectural changes in a small student interact with distinct teachers remains less clear. This study investigates: **does adding a residual skip connection to a compact CIFAR-10 CNN change how much it benefits from knowledge distillation?** We test two frozen teachers—an ImageNet-pretrained ResNet-18 fitted with a ten-class CIFAR-10 linear probe, and zero-shot OpenAI CLIP ViT-B/32—using hard-label training as each architecture's paired baseline.

Residual shortcuts were introduced to ease gradient flow and mitigate optimisation degradation in deep CNNs (He et al., 2016); testing one identity shortcut at shallow four-convolution depth—where degradation is absent—isolates whether structural feature reuse changes KD receptivity without confounding capacity with depth. We therefore compare a four-convolution **Plain CNN** against a matched **Skip CNN** adding one identity shortcut across a two-convolution intermediate block. Both networks share identical trainable layers (`40,618` parameters; `10,324,480` conv/linear MACs/image), differing solely by `8,192` elementwise residual additions/image (`<0.08%` of conv/linear MACs).

**Pre-registered Hypothesis and Reconsideration Criteria.** Before running main experiments, we hypothesised that a residual shortcut would alter gradient flow and low-level feature reuse across the two-convolution block, yielding a non-zero difference in paired KD gain ($\Delta_{\text{inter}} = (\text{Acc}_{\text{Skip,KD}} - \text{Acc}_{\text{Skip,Hard}}) - (\text{Acc}_{\text{Plain,KD}} - \text{Acc}_{\text{Plain,Hard}})$, in pp), potentially differing across teachers. Before observing test results, we set two falsification criteria: (i) if Skip CNN changed hard-label and distilled accuracy similarly—yielding a near-zero interaction or inconsistent signs across seeds—the interaction hypothesis would be revised or rejected; and (ii) if permuting CLIP's secondary-class logits left any interaction intact, it could not be attributed to secondary-class correspondence.

Our study proceeds in two linked stages. **Baseline Study V1** (three seeds, constant learning rate) suffered severe endpoint variance (interaction SD `±8.61 pp` for ResNet-18, `±6.80 pp` for CLIP). Causal diagnostics on frozen V1 weights identified BatchNorm (BN) running-statistic drift from a ragged training tail batch as the dominant instability driver. We therefore froze **Confirmatory Study 2** (five paired seeds, cosine decay, `drop_last=True`, plus one zero-initialised residual BN ablation) and ran a single confirmatory test evaluation. Under stabilized training, residual connections show little evidence of modifying KD gains: both `Skip − Plain` 95% confidence intervals lie within `±0.75 pp` (`-0.14 [-0.71, +0.44] pp` for ResNet-18; `+0.01 [-0.41, +0.44] pp` for CLIP), only ResNet-18 yields a nominally significant gain on Plain CNN (`+0.46 pp`, unadjusted), and CLIP's apparent V1 gain vanishes once training is stabilized.

---

## 2. Methodology

### 2.1 Data Splits and Label Budget

Experiments use CIFAR-10 (Krizhevsky, 2009: `50,000` training and `10,000` test `32×32` RGB images, 10 classes). To prevent accidental leakage, training loaders override `test_list = []` and leave `cifar-10-python.tar.gz` (SHA-256 `6d958be0...`) unopened until final evaluation. Deterministic splits (`SPLIT_SEED=0`, `STUDENT_SEED=2026`) partition the `50,000` training images into:

- **Teacher pool (`45,000`, SHA-256 `2ab0ac53...`):** used exclusively to fit the ResNet-18 linear head.
- **Student training set (`10,000`, SHA-256 `593a3c2f...`):** fixed subset of the teacher pool shared identically across all Task 2 conditions.
- **Common validation set (`5,000`, SHA-256 `9ed00925...`):** disjoint from the pool, used for teacher comparison, ResNet-18 weight-decay selection, KD tuning, and all diagnostics.
- **Official test set (`10,000`):** reserved strictly for final reporting.

Thus, ResNet-18 fits its head on `45,000` labels (including the student subset), whereas CLIP uses `0` CIFAR-10 labels for fitting and scores only the `15,000` student and validation images. Every student trains on the exact same `10,000`-label budget; this design neither compares total image usage nor isolates pretraining modality.

### 2.2 Task 1: Teachers, Alignment Checks, and Score Scales

**ResNet-18 Linear Probe.** We load official torchvision `IMAGENET1K_V1` weights (SHA-256 `f37072fd...`), remove `fc`, freeze the backbone in `eval()` mode (`requires_grad=False`, `@torch.no_grad()`), and apply the official preset (`256` bilinear resize, `224` centre crop, ImageNet normalisation) to extract `512`-D features for the `45,000` pool and `5,000` validation images. A `512→10` linear head is trained from fixed initial weights (`HEAD_SEED=0`) for 300 full-batch AdamW updates (`lr=0.01`) over weight decays `{0, 1e-4, 1e-3, 1e-2}`. Validation accuracy selects `weight_decay = 0.01` (`4,353/5,000`, `87.06%`), after which the head is frozen.

**Zero-Shot CLIP ViT-B/32.** We load pinned OpenAI CLIP `ViT-B/32` (commit `a1d07173`, checkpoint SHA-256 `40d36571...`) in `float32` `eval()` mode with both encoders frozen. Using OpenAI's 18 published CIFAR-10 templates per class (`180` prompts in `CIFAR10.classes` order), we normalise each prompt vector, average per class, and renormalise to `[10, 512]` unit class vectors. Images use native CLIP preprocessing (`224` bicubic resize, centre crop, RGB, CLIP normalisation), producing raw logits via cosine similarity times $\exp(\text{logit\_scale}) = 100.0$.

**Alignment and Score-Scale Handling.** Cached float32 logits (`[10000, 10]`, `[5000, 10]`) pass disjointness, finiteness, class-order, and shuffled raw-pixel re-inference checks (`atol=2e-3`, 100% top-1 agreement), plus an independent CLIP reference loop (`atol=2e-5` class vectors) and smoke corruption-injection tests (rejecting row shifts, column shifts, and `NaN`s). Because ResNet-18 and CLIP logits occupy very different scales (Table 1), we preserve raw pre-softmax logits and give both teachers an equal eight-configuration validation budget (`TUNING_SEED=13`) across $T \in \{1, 2, 4, 8\}$ and $\alpha \in \{0.25, 0.5\}$ under Hinton KD loss:

$$\mathcal{L} = (1 - \alpha)\,\mathrm{CE}(z_s, y) + \alpha\,T^2\,\mathrm{KL}\!\left(\mathrm{softmax}(z_t / T)\;\|\;\mathrm{softmax}(z_s / T)\right),$$

with detached $z_t$ (verified analytically to `1e-12`). Each teacher's single $(T^*, \alpha^*)$ maximising mean validation accuracy across Plain and Skip is held fixed for both architectures: **ResNet-18 selects $T=2, \alpha=0.25$** (`67.79%`) and **CLIP selects $T=4, \alpha=0.25$** (`67.87%`), within `0.78 pp` of every architecture-specific optimum.

### 2.3 Task 2: Matched Architectures, V1 Protocol, and Study 2 Stabilization

**Matched StudentCNN (`40,618` params; `10,324,480` MACs).** Both models take `[0, 1]` `3×32×32` tensors through identical trainable layers: `stem` (`Conv 3→32, BN, ReLU, MaxPool2` → `32×16×16`), `block` (`Conv 32→32, BN, ReLU, Conv 32→32, BN`), and `head` (`Conv 32→64, BN, ReLU, MaxPool2, AvgPool2d(4, stride=4), Flatten, Linear 256→10`). Plain CNN applies `ReLU(block)`; **Skip CNN** applies `ReLU(block + features)` (`+8,192` additions/image). Replacing `AdaptiveAvgPool2d((2, 2))` with equivalent `AvgPool2d(4, stride=4)` (forward/gradient diff `≤1e-14`) ensures deterministic IEEE-FP32 CUDA execution.

**Baseline V1.** Six configurations (`{Plain, Skip} × {Hard, ResNet, CLIP}`) train for `20` epochs with AdamW (`lr=1e-3`, `wd=1e-4`, `bs=128`, `1,580` updates, unaugmented inputs preserving exact cached-logit alignment) over three paired seeds (`0, 1, 2`). Within each seed, all conditions share bit-identical initial weights and per-epoch minibatch order (`ORDER_SEED_OFFSET + seed`, SHA-256 verified). V1 also ran a validation-only **CLIP secondary-class permutation diagnostic** (`DIAGNOSTIC_SEED=31415`) fixing true-class logits, tied maxima, and logit multisets (preserving softmax entropy within `1e-12`).

**Causal Diagnostics and Study 2.** After V1 revealed extreme interaction variance (`±8.61 pp`), we ran two validation-only diagnostics on the 18 frozen V1 checkpoints: (i) **frozen-weight BN recalibration** (resetting BN buffers and recomputing exact `momentum=None` statistics over the `10,000` training images with zero weight changes), and (ii) **branch signal measurements** (RMS ratio $\mathrm{RMS}(\text{block})/\mathrm{RMS}(\text{features})$, post-ReLU zero fraction, and final `block.4.weight` $|\gamma|$). Transparently motivated by V1 instability, we froze **Study 2** prior to any new test access: unchanged V1 teacher $(T^*, \alpha^*)$, `CosineAnnealingLR(T_max=20, eta_min=1e-5)`, `drop_last=True` (`78×128 = 9,984` images/epoch, `1,560` updates), **five paired seeds (`0..4`)**, and one targeted ablation—**Zero-Init Skip** (`block.4.weight = 0`, `0` extra params; Goyal et al., 2017)—totalling `45` runs (`30` main + `15` ablation). Primary endpoints use Epoch 20, evaluated once on the official `10,000`-image test set. Results are framed as effect-size estimation with **95% Student-$t$ confidence intervals** (`df=2` in V1; `df=4` in Study 2).

---

## 3. Results and Discussion

### 3.1 Task 1: Teachers and Score Scales

Table 1 and Figure 1 show both teachers on training-side splits. Zero-shot CLIP exceeds ResNet-18 on common validation (`89.66%` vs `87.06%`). ResNet-18 scores `+1.42 pp` higher on the student split (`88.48%`) due to fitting on the `45k` pool, whereas zero-shot CLIP differs by only `+0.12 pp` (`89.78%`). Logit scales diverge sharply: because softmax is shift-invariant, the constant offset between ResNet-18 (`mean -1.717`) and CLIP (`+21.133`) cancels out, whereas ResNet-18's wider per-image spread (`row SD 3.927`, `margin 3.920`) vs CLIP (`row SD 2.323`, `margin 3.417`) leaves CLIP with higher target entropy at every temperature. Equal-budget tuning adapts each scale cleanly, though unequal temperatures ($T=2$ vs $T=4$) restrict direct cross-teacher attribution.

| Teacher | Val (5k) | Student (10k) | Mean | Overall SD | Row SD | Top1–2 Margin | Entropy $T=1\to8$ | $(T^*, \alpha^*)$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ResNet-18 (`WD=0.01`) | 87.06% | 88.48% | -1.717 | 4.096 | 3.927 | 3.920 | 0.396 → 2.145 | $T=2, \alpha=0.25$ |
| CLIP ViT-B/32 (18 prompts) | 89.66% | 89.78% | 21.133 | 2.693 | 2.323 | 3.417 | 0.477 → 2.245 | $T=4, \alpha=0.25$ |

*Table 1: Task 1 teacher accuracy, student-split pre-softmax logit statistics, entropy (nats), and chosen KD settings.*

![Teacher diagnostics on training-side splits](../figures/teacher_diagnostics.png)
*Figure 1: Teacher accuracy (left), student pre-softmax logit scale (centre), and softmax entropy vs temperature (right).*

### 3.2 Baseline V1: Synchronized Crashes and BN-Drift Diagnosis

In V1 (Table 2), **Plain Hard** actually showed *larger* seed variance than **Skip Hard** (`66.26 ± 4.53%` vs `63.29 ± 1.21%`) because Plain Seed 0 crashed to `61.05%` (vs `69.34%`, `68.38%`). Plain's apparent `+2.40 pp` ResNet gain was therefore largely Seed 0 crash recovery (`+6.92 pp`, vs `+0.09 / +0.19 pp` on Seeds 1–2), leaving wide, uninformative V1 interactions (`-0.68 [-22.07, +20.71] pp` ResNet; `+0.99 [-15.92, +17.89] pp` CLIP).

![V1 student learning curves](../figures/learning_curves.png)
*Figure 2: V1 training loss (top) and validation accuracy (bottom) over 20 epochs (mean ± SD, 3 seeds), showing severe late-epoch validation swings despite smooth training loss.*

Per-seed V1 curves (Figure 2) exposed **synchronised cross-model crashes** within each seed during Epochs 10–20 (pairwise jump correlation $r = 0.586$ on Seed 2, where all six models plunged `10–17 pp` at Epoch 18; $r = 0.526$ on Seed 0 at Epoch 16). Because `10,000 % 128 = 16` (`drop_last=False`), every V1 epoch ended with a noisy `16`-image batch updating weights at `lr=1e-3` and perturbing every `BatchNorm2d` running buffer (`momentum=0.1`) right before evaluation.

| Architecture | Supervision | V1 Val Before BN (%) | V1 Val After BN (%) | Gain (pp) |
| --- | --- | ---: | ---: | ---: |
| Plain | Hard | 66.39 ± 4.32 [55.65, 77.12] | 69.38 ± 1.37 [65.98, 72.78] | +2.99 |
| Plain | ResNet | 68.41 ± 0.39 [67.45, 69.38] | 70.35 ± 0.91 [68.08, 72.61] | +1.94 |
| Plain | CLIP | 67.29 ± 0.39 [66.33, 68.25] | 70.55 ± 0.34 [69.70, 71.39] | +3.26 |
| Skip | Hard | 63.55 ± 1.57 [59.64, 67.45] | 68.41 ± 0.61 [66.91, 69.92] | +4.86 |
| Skip | ResNet | 64.49 ± 2.99 [57.05, 71.92] | 68.95 ± 0.89 [66.75, 71.16] | +4.46 |
| Skip | CLIP | 65.15 ± 1.78 [60.72, 69.58] | 68.77 ± 0.18 [68.33, 69.22] | +3.62 |

*Table 3: Frozen V1 checkpoint validation accuracy (5k) before and after clean full-train BN recalibration (zero weight updates).*

Frozen-weight BN recalibration (Table 3, Figure 3 left) confirmed this mechanism directly: with **zero weight updates**, Plain Hard Seed 0 jumped **`+7.18 pp`** (`61.42% → 68.60%`), Skip Hard jumped **`+4.86 pp`** (`63.55% → 68.41%`), and validation interaction SD collapsed from `8.57 → 1.51 pp` (ResNet, mean `-0.43 pp`) and `7.08 → 0.77 pp` (CLIP, mean `-0.81 pp`). Skip recovered more strongly (`+3.62` to `+4.86 pp`) than Plain (`+1.94` to `+3.26 pp`), shrinking its deficit from `~3 pp` to `~1 pp`, likely because perturbed `stem` BN statistics propagate unattenuated through the shortcut. Because interaction SD fell to `~1.5 pp` rather than `~0.4 pp`, **BN running-statistic drift was the dominant—though not sole—driver of V1 instability**, with constant-LR step noise plausibly explaining the remainder.

![V1 BN recalibration and Study 2 branch signals](../figures/study2_v1_causal_diagnostics.png)
*Figure 3: Left — Frozen V1 validation accuracy before vs after BN recalibration (means, seeds, 95% t-CIs). Right — Study 2 branch RMS ratio vs post-ReLU zero fraction across Plain, Skip, and Zero-Init Skip.*

### 3.3 Confirmatory Study 2: Precise Null Interaction and Disappearance of CLIP Gain

Under `CosineAnnealingLR + drop_last=True` (Table 2, Figures 4–5), curves converge smoothly after Epoch 10 and every baseline rises substantially (`Plain Hard: 70.09 ± 0.21%`; `Skip Hard: 69.27 ± 0.13%`).

| Architecture | Supervision | V1 Official Test (%, n=3) | Study 2 Official Test (%, n=5) | V1 Gain (pp) | Study 2 Gain (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Plain | Hard | 66.26 ± 4.53 [54.99, 77.52] | 70.09 ± 0.21 [69.83, 70.35] | — | — |
| Plain | ResNet | 68.66 ± 0.73 [66.83, 70.48] | 70.55 ± 0.38 [70.08, 71.03] | +2.40 [-7.32, 12.12] | **+0.46 [+0.20, +0.73]** |
| Plain | CLIP | 67.43 ± 0.62 [65.89, 68.97] | 69.96 ± 0.42 [69.44, 70.48] | +1.17 [-10.23, 12.57] | -0.13 [-0.64, +0.38] |
| Skip | Hard | 63.29 ± 1.21 [60.28, 66.30] | 69.27 ± 0.13 [69.11, 69.43] | — | — |
| Skip | ResNet | 65.01 ± 3.51 [56.29, 73.73] | 69.60 ± 0.29 [69.24, 69.95] | +1.72 [-9.96, 13.40] | +0.33 [-0.10, +0.75] |
| Skip | CLIP | 65.45 ± 1.55 [61.60, 69.30] | 69.15 ± 0.37 [68.70, 69.61] | +2.16 [-3.89, 8.21] | -0.12 [-0.53, +0.29] |
| Zero-Init | Hard | — | 67.11 ± 0.16 [66.92, 67.31] | — | — |
| Zero-Init | ResNet | — | 67.29 ± 0.32 [66.88, 67.69] | — | +0.17 [-0.13, +0.48] |
| Zero-Init | CLIP | — | 66.89 ± 0.54 [66.22, 67.55] | — | -0.23 [-0.81, +0.36] |

| Architecture Interaction (Residual − Plain Gain) | V1 Test (pp, n=3) | Study 2 Test (pp, n=5) |
| --- | ---: | ---: |
| Skip − Plain (ResNet-18) | -0.68 ± 8.61 [-22.07, +20.71] | **-0.14 ± 0.46 [-0.71, +0.44]** |
| Skip − Plain (CLIP ViT-B/32) | +0.99 ± 6.80 [-15.92, +17.89] | **+0.01 ± 0.34 [-0.41, +0.44]** |
| Zero-Init − Plain (ResNet-18, exploratory) | — | -0.29 ± 0.22 [-0.56, -0.02] |
| Zero-Init − Plain (CLIP ViT-B/32, exploratory) | — | -0.10 ± 0.38 [-0.57, +0.37] |

*Table 2: Official 10,000-image test accuracy, paired KD gains, and interactions (Mean ± sample SD [95% t-CI]) across V1 and Study 2.*

![V1 vs Study 2 official test variance comparison](../figures/study2_variance_comparison.png)
*Figure 4: Official test accuracy (left) and paired interactions (right) for V1 (blue, 3 seeds) vs Study 2 (orange, 5 seeds) with individual seeds and 95% t-CIs.*

1. **Precise Null Architecture Interaction.** Descriptively, interaction SD drops from `8.61 → 0.46 pp` (ResNet-18) and `6.80 → 0.34 pp` (CLIP), with much tighter 95% CIs (aided also by `t(df=4)=2.78` vs `t(df=2)=4.30`). Both primary pre-specified `Skip − Plain` CIs straddle zero and bound plausible effects to within `±0.75 pp` (`[-0.71, +0.44]` and `[-0.41, +0.44] pp`), providing **little evidence that the skip connection modifies KD gain** for either teacher (without claiming formal statistical equivalence).
2. **Teacher Accuracy Does Not Guarantee Student Gain.** Across unadjusted single-arm contrasts, only supervised ResNet-18 yields a nominally significant positive gain on Plain CNN (`+0.46 [+0.20, +0.73] pp`; Skip `+0.33 [-0.10, +0.75] pp`). Despite higher validation accuracy (`89.66%` vs `87.06%`), CLIP produces no positive gain under Study 2 (`-0.13` and `-0.12 pp`, CIs spanning zero), revealing that CLIP's apparent V1 gain reflected stabilisation under noisy training rather than improvement over a converged baseline.
3. **V1 CLIP Permutation Diagnostic.** Measured under unstable V1 training (`-3.83 ± 4.52 pp`, spanning zero), this diagnostic is inconclusive and superseded by Study 2's null CLIP gain; we archive it in `reports/report_tables.md` and make no claim regarding secondary-class dark knowledge in Skip CNN.

![Study 2 learning curves and teacher agreement](../figures/study2_learning_curves_and_fidelity.png)
*Figure 5: Study 2 five-seed validation learning curves (left) and validation teacher agreement vs official test accuracy (right; agreement is confounded with student accuracy).*

### 3.4 Zero-Init Ablation and Internal Branch Diagnostics

Stabilized Skip still trails Plain by `0.82 pp` (`69.27%` vs `70.09%`). Zero-initialising `block.4.weight` did not recover this deficit; instead, Hard accuracy fell further to `67.11 ± 0.16%`. **The signal-mismatch hypothesis is therefore not supported.**

| Study 2 Architecture (`n=15`) | Block/Feat RMS Ratio | ReLU Zeros (%) | Final `block.4.weight` $\lvert\gamma\rvert$ | Mean $\gamma$ | Val Agreement (R / C, %) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain CNN | 1.030–1.036 | 51.8–52.6 | 0.995 ± 0.002 | +0.995 | 70.56 / 66.90 |
| Skip CNN | 1.202–1.208 | 34.0–34.6 | 1.075 ± 0.004 | +1.075 | 69.30 / 65.65 |
| Zero-Init Skip | 0.350–0.353 | 15.5–16.4 | 0.287 ± 0.006 | -0.017 | 67.45 / 64.34 |

*Table 4: Study 2 internal branch statistics, final residual BN scale across all 15 runs per architecture, and validation teacher agreement (confounded with student accuracy).*

Adding non-negative `stem` features lowers post-ReLU sparsity from `52.4%` (Plain) to `34.4%` (Skip). In Zero-Init Skip, `1,560` cosine-annealed AdamW updates appear too few for `block.4.weight` to grow back from zero: final $|\gamma|$ reaches only `0.287 ± 0.006` (`mean = -0.017`, vs `1.075` in Skip), yielding an RMS ratio of `0.35` and `15.5%` ReLU zeros (Figure 3 right). These measurements are *consistent with* an over-suppressed residual branch under a short training budget, without causally proving bypass. The exploratory `Zero-Init − Plain` ResNet interaction (`-0.29 [-0.56, -0.02] pp`) is negligible and fails multiplicity across four tests. Lower teacher agreement in Skip (`69.30%`) and Zero-Init (`67.45%`) vs Plain (`70.56%`, Figure 5 right) is noted cautiously because agreement correlates mechanically with student accuracy (Stanton et al., 2021).

**Hypothesis Verdict.** Applying our pre-registered criteria, we **reject** the hypothesis that a residual skip connection meaningfully alters KD gains in this four-convolution CIFAR-10 CNN: under stabilized training, it slightly lowers baseline accuracy (`-0.82 pp`) and changes KD gain by less than `±0.75 pp` for both teachers.

---

## 4. Conclusion and Limitations

With matched capacity (`40,618` parameters, `10.32M` MACs) and a stabilized five-seed protocol, adding a residual skip connection to a compact four-layer CIFAR-10 CNN shows little evidence of modifying knowledge distillation gains (`Skip − Plain` 95% CIs: `[-0.71, +0.44] pp` for ResNet-18; `[-0.41, +0.44] pp` for CLIP). Only ResNet-18 achieves a nominally significant positive gain on Plain CNN (`+0.46 [+0.20, +0.73] pp`, unadjusted), whereas CLIP's apparent V1 benefit disappears once optimisation is stabilized. Methodologically, V1 demonstrates how unannealed training ending on a ragged `16`-image batch corrupts BN buffers, inflating variance and fabricating illusory KD gains.

Key limitations define where these findings may not apply:
1. **Single shallow depth:** Residual connections mitigate deep-network degradation (He et al., 2016); at four convolutions, Plain CNN experiences no degradation, so results do not generalise to deeper students (`18+` layers).
2. **Unaugmented inputs:** Fixed images ensured exact offline teacher-logit alignment but cap CIFAR-10 accuracy and may narrow KD's regularisation benefit.
3. **Short budget (`20` epochs / `1,560` updates):** Sufficient for Plain/Skip convergence under cosine decay, but insufficient for zero-initialised BN $\gamma$ (`0.287`) to recover.
4. **Un-retuned Study 2 hyperparameters:** Holding V1 $(T^*, \alpha^*)$ fixed prevented tuning leakage, though re-tuning under cosine decay might modestly raise KD gains.
5. **Unequal teacher temperatures:** ResNet-18 ($T=2$) and CLIP ($T=4$) cannot be directly compared for modality effects.
6. **No label-smoothing control:** ResNet-18's `+0.46 pp` gain on Plain cannot be separated from generic soft-target smoothing without a label-smoothing arm.
7. **Coupled Study 2 fixes:** Study 2 applied `CosineAnnealingLR` and `drop_last=True` jointly; although frozen V1 recalibration identifies BN drift as dominant, Study 2 does not isolate each fix individually.
8. **Prior V1 test exposure:** Because V1 test variance motivated Study 2, Study 2 is a transparently disclosed confirmatory follow-up rather than an independent blind test.

---

## 5. References and Group Contributions

- Goyal, P., et al. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. *arXiv:1706.02677*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770–778.
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *arXiv:1503.02531*.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. *Univ. Toronto Tech. Report*.
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. *ICML*, 8748–8763; OpenAI CLIP repo & CIFAR-10 prompts (`a1d07173`).
- Stanton, S., et al. (2021). Does knowledge distillation really work? *NeurIPS*, 34, 6906–6919.
- Torchvision `ResNet18_Weights.IMAGENET1K_V1` (`torchvision 0.29.1`); UNNC COMP4132 Labs 5–8.

**Group Implementation Statement.** Public datasets, checkpoints, and prompt templates were reused unmodified; linear-probe and CLIP batching patterns were adapted from COMP4132 Labs 5–7. Our group designed and implemented the deterministic pipeline (`notebooks/COMP4132.ipynb`), matched `Plain/Skip/Zero-Init` models with `AvgPool2d` CUDA-determinism verification, teacher alignment/corruption checks, CLIP permutation diagnostic, Study 2 BN-recalibration and branch-signal pipeline (`scripts/study2_stabilization.py`), CPU replay protocol (`README.md`), and `31` reproducibility unit tests (`tests/`).

**AI-Use Declaration.** Generative AI tools were used transparently as engineering, advisory-review, and English-editing assistants during code refactoring, unit-test authoring, statistical claim checking, and report proofreading. All experimental training runs, frozen-weight diagnostics, CPU replays, and metric verifications were executed locally on group hardware (`RTX 4070` / `CPU`) and verified directly by the group members against frozen JSON outputs.
