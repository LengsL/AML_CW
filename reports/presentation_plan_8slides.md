# COMP4132 Presentation Plan: 8-Slide Detective Arc (Target: 7:30 + 2:00 Q&A)

> **DELIVERABLE STATUS NOTE:** This file is the **storyboard, timing plan, and speaking script**. The **actual 8-slide `.pptx` deck** must be assembled on the official Moodle template before Dec 27 (keep **one simplified single-panel chart or clean table per main slide** for projector legibility, placing full multi-panel plots in backup slides if permitted).

**Format Rules (COMP4132 PDF pp. 3–5, 20 marks):**
- Use the official **Moodle slide template**; **≤ 8 slides** total (confirm with convenor whether Q&A backup slides are kept in a separate file or after Slide 8).
- **≤ 8 minutes** presentation (rehearse to **7:30** for a 30-second safety margin) + **~2 minutes live Q&A**.
- **All 3 group members speak equally** (~2:30 each). Designate **1 member** ready to share screen and open `notebooks/COMP4132.ipynb` / `scripts/study2_stabilization.py` on demand.

---

## Speaker Split & Timing Overview

| Member | Slides | Target Time | Role During Live Q&A |
| --- | --- | ---: | --- |
| **Member 1** | Slides 1–3 | 2:30 | Teachers, splits, score scales, architecture capacity control |
| **Member 2** | Slides 4–5 | 2:25 | V1 instability, BN causal diagnostic, Study 2 stabilization |
| **Member 3** | Slides 6–8 | 2:35 | Confirmatory test results, Zero-Init signals, limitations & **live code screen-share** |
| **Total** | **8 slides** | **7:30** | **2:00 Q&A (all members contribute)** |

---

## Slide-by-Slide Blueprint & Timed Speaking Script

### Slide 1 — Research Question & Headline Finding `[0:00 – 0:35 | Member 1]`
- **On-Slide Content:**
  - Title: *Does a Residual Skip Connection Change Knowledge Distillation Gain in a Compact CIFAR-10 CNN?*
  - Team ID `[GROUP_ID]` & all three member names.
  - **Headline Box:** Under a stabilized 5-seed protocol, adding a matched-capacity skip connection changes KD gain by **less than ±0.75 pp** for both ResNet-18 and CLIP — and diagnosing why our initial run had massive variance revealed an important training-stability pitfall.
- **Spoken Script (~75 words):**
  > "Hello everyone, we are Group `[ID]`: `[Names]`. Our project asks whether adding a residual skip connection to a compact CIFAR-10 CNN changes how much it benefits from knowledge distillation using two frozen teachers: a ResNet-18 linear probe and zero-shot CLIP ViT-B/32. Rather than chasing peak accuracy, our story is a diagnostic investigation: our first study produced huge variance, we traced the dominant cause to BatchNorm drift, and once stabilized we found a precise null architecture–distillation interaction."

### Slide 2 — Task 1: Two Frozen Teachers & Score-Scale Handling `[0:35 – 1:30 | Member 1]`
- **Visual:** `figures/teacher_diagnostics.png`
- **On-Slide Bullets:**
  - **Splits (zero test leakage):** 45k teacher pool / 10k student subset / 5k disjoint validation / 10k reserved test.
  - **ResNet-18 (`IMAGENET1K_V1`):** frozen backbone + linear head (`WD=0.01`), **87.06%** val (`88.48%` student, `+1.42 pp` pool exposure).
  - **CLIP ViT-B/32 (18 prompts, zero-shot):** **89.66%** val (`89.78%` student, `0` CIFAR labels fitted).
  - **Score-scale fairness:** ResNet logits (`mean -1.72`, `row SD 3.93`) vs CLIP (`mean +21.13`, `row SD 2.32`). Handled via raw logits + equal 8-config validation grid (`T ∈ {1,2,4,8}`, `α ∈ {0.25,0.5}`) + `T²` scaling → **ResNet `T=2, α=0.25`**, **CLIP `T=4, α=0.25`**.
- **Spoken Script (~125 words):**
  > "For Task 1, we kept the 10,000 official test images locked away and evaluated both frozen teachers on the same 5,000 validation images. ResNet-18's linear probe reached 87.06% validation accuracy, while zero-shot CLIP with OpenAI's 18 CIFAR-10 templates reached 89.66%. We verified image and class alignment by shuffled raw-pixel re-inference and corruption-rejection tests. Notice the centre panel: the two teachers operate on completely different pre-softmax score scales—ResNet is zero-centred with row SD 3.93, while CLIP sits around +21 with higher entropy at every temperature. To handle this fairly without arbitrary rescaling, we gave both teachers the exact same 8-configuration validation tuning budget under Hinton KD loss, selecting T=2 for ResNet and T=4 for CLIP, both with alpha=0.25."

### Slide 3 — Fair Architecture Control & Pre-Registered Hypothesis `[1:30 – 2:30 | Member 1]`
- **Visual:** Compact side-by-side schematic table (Plain CNN vs Skip CNN):
  - `Stem (Conv3→32, BN, ReLU, MaxPool)` → `Block (Conv32→32 BN ReLU, Conv32→32 BN)` → `[Plain: ReLU(block) | Skip: ReLU(block + features)]` → `Head (Conv32→64, BN, ReLU, MaxPool, AvgPool4, Linear 256→10)`.
  - **Matched Cost:** Identical **40,618 parameters** and **10.32M conv/linear MACs/image**; Skip adds only **8,192 elementwise additions (`<0.08%`)**. `AvgPool2d(4,4)` replaces `AdaptiveAvgPool2d` for deterministic CUDA.
  - **Pre-Registered Hypothesis:** Skip alters gradient flow/feature reuse → non-zero `Skip gain − Plain gain`.
  - **Falsification Rule:** Similar hard-label and KD shifts (`interaction ≈ 0` or inconsistent signs) → reject distillation-specific interaction.
- **Spoken Script (~130 words):**
  > "For Task 2, we built a strictly controlled four-convolution student. Plain CNN and Skip CNN share the exact same trainable layers—40,618 parameters and 10.32 million conv/linear MACs per image. Skip adds only a single identity shortcut across the middle two-convolution block, costing just 8,192 elementwise additions, under 0.08% overhead. Within every seed, all architectures and supervisions start from bit-identical weights and see the exact same unaugmented minibatches, guaranteeing alignment with cached teacher logits. Before running the main experiment, we pre-registered our hypothesis that the shortcut would alter paired KD gains, and our falsification criterion: if Skip shifted hard-label and distilled accuracy by similar amounts—giving a near-zero interaction—we would reject a distillation-specific effect. I'll now hand over to Member 2 for what went unexpectedly wrong in our first run."

### Slide 4 — The V1 Mystery: Extreme Variance & Synchronized Crashes `[2:30 – 3:30 | Member 2]`
- **Visual:** `figures/learning_curves.png` (V1 20-epoch validation curves)
- **On-Slide Bullets:**
  - **V1 Official Test (3 seeds, constant `lr=1e-3`, `bs=128`):**
    - `Plain Hard`: `66.26 ± 4.53%` (Seed 0 crashed to `61.05%` vs `69.34% / 68.38%`) — *larger variance than Skip Hard (`63.29 ± 1.21%`)!*
    - `Skip − Plain` test interaction: ResNet **`-0.68 ± 8.61 pp`** `[-22.1, +20.7]`; CLIP **`+0.99 ± 6.80 pp`** `[-15.9, +17.9]`.
  - **The Clue in the Curves:** Smooth training loss, yet **all 6 models sharing a seed crashed together** (Seed 2 mean jump correlation `r = 0.586`, all 6 plunged `10–17 pp` at Epoch 18).
  - **Root-Cause Hypothesis:** `10,000 % 128 = 16` → every epoch ended on a noisy **16-image tail batch**, perturbing `BatchNorm2d` running stats (`momentum=0.1`) at `lr=1e-3` right before evaluation.
- **Spoken Script (~135 words):**
  > "In our baseline study V1, three seeds gave us an apparent puzzle: interaction standard deviations were 8.6 percentage points for ResNet and 6.8 for CLIP, with confidence intervals spanning forty points. Even more surprisingly, Plain Hard had larger variance than Skip Hard because Plain Seed 0 crashed to 61%, making Plain's apparent ResNet gain mostly crash recovery. When we plotted per-epoch validation curves, we found the clue: despite smooth training loss, all six distinct models sharing the same seed crashed at the exact same epochs—correlation 0.586 on Seed 2, where every model dropped 10 to 17 points at Epoch 18. Why? Because 10,000 modulo 128 equals 16: every epoch finished on a noisy 16-image batch that updated weights at a constant 1e-3 learning rate and corrupted BatchNorm running statistics right before evaluation."

### Slide 5 — Causal Proof: Frozen-Weight BN Recalibration & Study 2 Fix `[3:30 – 4:55 | Member 2]`
- **Visual:** `figures/study2_v1_causal_diagnostics.png` (Left panel: V1 Before vs After BN Recalibration)
- **On-Slide Bullets:**
  - **Direct Causal Test (Zero Weight Changes!):** Kept all 18 V1 checkpoints strictly frozen; only recomputed clean full-train BN stats (`momentum=None`, `@torch.no_grad()`):
    - `Plain Hard` Seed 0 jumped **`+7.18 pp`** (`61.42% → 68.60%`).
    - `Skip Hard` jumped **`+4.86 pp`** (`63.55% → 68.41%`) — Skip suffered more from BN drift than Plain.
    - Validation interaction SD collapsed: ResNet **`8.57 → 1.51 pp`**, CLIP **`7.08 → 0.77 pp`**.
  - **Conclusion:** BN running-stat drift was the **dominant** (not sole) instability driver.
  - **Frozen Confirmatory Study 2 (45 runs, 5 paired seeds `0..4`):** Unchanged V1 teacher `T/α` + `CosineAnnealingLR(eta_min=1e-5)` + `drop_last=True` (`1,560` updates) + 1 targeted `Zero-Init Skip` ablation; evaluated **once** on official test (disclosing V1 motivation).
- **Spoken Script (~150 words):**
  > "To test causation directly without retraining, we froze all 18 V1 checkpoints—changing zero weight bits—and simply recomputed clean BatchNorm population statistics over the 10,000 training images. The effect was immediate: Plain Hard Seed 0 jumped 7.18 percentage points, Skip Hard jumped 4.86 points, and validation interaction standard deviations fell from 8.57 to 1.51 points for ResNet and from 7.08 to 0.77 for CLIP. This proves BN running-statistic drift was the dominant cause of V1's instability, while constant-LR step noise explains the remaining ~1.5 points. Motivated transparently by this diagnosis, we froze Study 2 before any new test access: keeping the exact V1 teacher hyperparameters untouched, adding cosine learning-rate decay and drop_last=True across five paired seeds, plus one zero-initialised residual ablation, and running a single confirmatory pass on the official test set. Member 3 will now present the confirmatory findings."

### Slide 6 — Confirmatory Results: Precise Null Interaction & Answering the Key Question `[4:55 – 6:00 | Member 3]`
- **Visual:** `figures/study2_variance_comparison.png` (V1 vs Study 2 Official Test Accuracy & Interactions)
- **On-Slide Bullets:**
  - **Stabilized Official Test (5 seeds, 95% t-CI, `df=4`):**
    - `Plain`: Hard `70.09 ± 0.21%` | ResNet `70.55%` (**`+0.46 [+0.20, +0.73] pp`**) | CLIP `69.96%` (`-0.13 [-0.64, +0.38] pp`).
    - `Skip`: Hard `69.27 ± 0.13%` | ResNet `69.60%` (`+0.33 [-0.10, +0.75] pp`) | CLIP `69.15%` (`-0.12 [-0.53, +0.29] pp`).
  - **Headline Interaction (`Skip − Plain`):**
    - ResNet-18: **`-0.14 ± 0.46 [-0.71, +0.44] pp`** · CLIP: **`+0.01 ± 0.34 [-0.41, +0.44] pp`** (both exclude effects > `±0.75 pp`).
  - **Answering the Core Comparison Question:** If an architecture change shifts hard-label and distilled accuracy by the *same* amount, paired KD gain does not change (`interaction ≈ 0`) — it is a **general baseline/optimisation shift**, not a distillation-specific advantage.
  - **Key Surprise:** Stronger teacher (CLIP 89.7% > ResNet 87.1%) yielded **0 gain** once training stabilized — V1's CLIP gains were unstable-training artefacts!
- **Spoken Script (~150 words):**
  > "Here is the headline comparison on the 10,000-image official test set. Under Study 2, every baseline jumped 4 to 6 points—Plain Hard reached 70.09% and Skip Hard 69.27%—and the wide blue V1 error bars collapsed into tight orange 95% confidence intervals. Looking at the right panel, both Skip-minus-Plain interactions sit right on zero: minus 0.14 points for ResNet and plus 0.01 for CLIP, excluding any effect beyond plus-or-minus 0.75 points. This directly answers the core question: when an architectural change shifts hard-label and distilled performance by almost the same amount, it is purely a general baseline effect—here slightly negative—not a change in distillation benefit. Equally striking, only supervised ResNet-18 retained a reliable positive gain on Plain CNN at +0.46 points, while CLIP's apparent V1 gain disappeared completely once optimisation stabilized."

### Slide 7 — Zero-Init Ablation & Internal Branch Diagnostics `[6:00 – 6:50 | Member 3]`
- **Visual:** `figures/study2_v1_causal_diagnostics.png` (Right panel: RMS Ratio vs ReLU Zeros) + mini inset from `figures/study2_learning_curves_and_fidelity.png` (Left panel: smooth Study 2 curves)
- **On-Slide Bullets:**
  - **Why does stabilized Skip still trail Plain by `0.82 pp`?** We tested `Zero-Init Skip` (`block.4.weight = 0`, 0 extra params) to probe potential initialisation/signal mismatch.
  - **Result:** Accuracy dropped further to **`67.11 ± 0.16%`** (ResNet `+0.17 pp`, CLIP `-0.23 pp`) → **signal-mismatch hypothesis NOT supported**.
  - **Direct Internal Measurements (`n=15` runs/arch):**
    - `Plain`: `RMS ratio 1.04`, `ReLU zeros 52.4%`, final `|γ| = 0.995`
    - `Skip`: `RMS ratio 1.20`, `ReLU zeros 34.4%`, final `|γ| = 1.075`
    - `Zero-Init`: `RMS ratio 0.35`, `ReLU zeros 15.5%`, final **`|γ| = 0.287`** (`mean -0.017`)
  - **Disciplined Interpretation:** Consistent with `1,560` cosine-annealed updates being too few for zero-initialised `γ` to recover, over-suppressing the residual branch.
- **Spoken Script (~120 words):**
  > "Because stabilized Skip still trailed Plain by 0.82 points, we ran one targeted zero-parameter ablation: zero-initialising the final residual BatchNorm scale gamma. Instead of closing the gap, Zero-Init dropped test accuracy further to 67.11%, refuting a simple signal-mismatch fix. Direct internal measurements explain why: in Plain CNN, post-ReLU sparsity is 52%, dropping to 34% in Skip when non-negative stem features are added. Under Zero-Init, after all 1,560 cosine-annealed AdamW updates, absolute gamma only grew from zero to 0.287 compared to 1.075 in Skip, keeping the branch RMS ratio at 0.35 and ReLU sparsity at 15.5%. This is consistent with over-suppression of the residual branch under a short 20-epoch budget."

### Slide 8 — Verdict, Limitations & Reproducibility `[6:50 – 7:30 | Member 3]`
- **On-Slide Bullets:**
  - **Verdict:** **Reject** the hypothesis that adding a residual skip connection modifies KD gains in a 4-conv CIFAR-10 CNN (precise null within `±0.75 pp`).
  - **Scope & Limitations:** Shallow 4-conv depth (no deep degradation); unaugmented inputs (required for fixed cached logits); 20-epoch budget; unequal teacher temperatures (`T=2` vs `T=4`); no label-smoothing control; Study 2 coupled `CosineLR + drop_last` and was motivated by V1 test variance (disclosed transparently).
  - **Reproducibility:** Clean `COMP4132.ipynb` (saved with outputs) + `study2_stabilization.py`, **31/31 unit tests**, SHA-256 provenance, and verified 4-thread CPU single-comparison replay (`Plain Seed 0: Hard 62.22% vs CLIP 68.14%`).
  - *Ready for live Q&A and code walkthrough!*
- **Spoken Script (~95 words):**
  > "To conclude, applying our pre-registered criteria, we reject the hypothesis that a residual skip connection meaningfully alters distillation gains at this four-convolution depth. Our findings are bounded by key limitations: shallow depth, unaugmented inputs, a 20-epoch budget, unequal teacher temperatures, and the fact that Study 2 was motivated by V1 test variance and jointly introduced cosine decay with drop_last. Everything is reproducible via our submitted notebook, Study 2 script, 31 automated tests, and verified CPU replay instructions. Thank you—we welcome your questions and have the code ready to share."

---

## High-Frequency 2-Minute Live Q&A Cheat Sheet

1. **Q: Why didn't you use data augmentation (RandomCrop / HorizontalFlip)?**
   - *A:* Task 1 caches offline pre-softmax teacher logits per image ID. Applying random crops/flips during student training without re-running teachers on every augmented view breaks image-to-soft-target alignment. Fixing unaugmented inputs guarantees exact correspondence across all 6 conditions, though we explicitly note in Limitations that it caps absolute accuracy.
2. **Q: Why did V1 use a constant learning rate (`1e-3`) in the first place?**
   - *A:* Constant AdamW `lr=1e-3` is a standard minimal baseline matching the module labs (keeping optimizer complexity minimal). When we diagnosed the resulting synchronized validation crashes (`r=0.586`) via frozen-weight BN recalibration, we discovered how severely a ragged 16-image tail batch + constant LR distorts BN running statistics—which became our key methodological finding.
3. **Q: Isn't evaluating Study 2 on the official test set test-set peeking?**
   - *A:* We disclose this bias transparently: V1 test variance motivated Study 2, so Study 2 is *not* an independent blind test. To minimise leakage, we froze all Study 2 decisions strictly on validation, did **not** re-tune teacher `(T, α)`, evaluated the official test set **exactly once**, and report V1 and Study 2 side-by-side.
4. **Q: Why did CLIP (89.7% val) give zero KD gain in Study 2 while ResNet-18 (87.1% val) gave +0.46 pp?**
   - *A:* First, teacher accuracy does not guarantee student transferability: ResNet-18 is a convolutional vision backbone trained on CIFAR-10's 45k pool (architecturally closer to the CNN student and slightly adapted to CIFAR-10), whereas zero-shot CLIP ViT-B/32 has higher-entropy, smoother distributions and used a different temperature (`T=4` vs `T=2`). Because temperatures and exposure differ, we avoid claiming pretraining-modality causality.
5. **Q: Why did Zero-Init Skip fail when it works well in ResNet-50?**
   - *A:* ResNet-50 trains for ~90–300 epochs (hundreds of thousands of updates) where zero-initialised `γ` prevents early gradient explosion in deep stacks and has ample time to grow. Here, depth is only 4 convolutions and the budget is 1,560 cosine-annealed updates—final `|γ|` only reached `0.287` (vs `1.075` in Skip), leaving the 2-conv block heavily under-weighted.
6. **Q: What happened to your V1 CLIP secondary-class permutation diagnostic?**
   - *A:* In V1 it gave `-3.83 ± 4.52 pp` (spanning zero, inconclusive under unstable training). Because Study 2 showed no reliable CLIP gain at all, we honestly report V1 permutation as superseded exploratory evidence rather than overclaiming dark-knowledge effects.
7. **Q: What would it mean if Skip improved Hard and KD accuracy by the same amount?**
   - *A:* Paired KD gain (`KD − Hard`) would stay unchanged (`Skip − Plain interaction ≈ 0`), meaning the architectural change provided a **general optimisation/representational shift** rather than increasing the student's ability to benefit from distillation.
8. **Q: Why is your README CPU replay tolerance (`±1.0 pp`) wider than your headline confidence interval (`±0.44 pp`)?**
   - *A:* They measure two different things: `±1.0 pp` is a **single-seed, cross-hardware (CPU vs GPU)** replay tolerance on an unstabilized V1 pair verifying deterministic initialization, minibatch order, and cached-logit alignment; our **official results** come from **within-GPU paired differences across 5 stabilized seeds**, where cross-hardware drift does not enter.
9. **Q: Why didn't you report teacher accuracy on the official 10,000-image test set?**
   - *A:* Strict anti-leakage hygiene: the official test set was reserved exclusively for final student reporting, while Task 1 teacher selection and comparison were performed on the disjoint 5,000-image common validation set (and the 10k student split).
10. **Q: Is ~70% teacher–student agreement "low fidelity"?**
    - *A:* Not by itself—student accuracy on CIFAR-10 is itself ~70%, and teacher accuracy is ~88–90%, so top-1 agreement is naturally bounded near student accuracy and mechanically confounded with it (Stanton et al., 2021). That is why we caveat agreement rather than claiming it measures pure distillation fidelity.
11. **Q: Did you adjust for multiple comparisons?**
    - *A:* The two `Skip − Plain` interaction contrasts were pre-specified as our primary tests (both null within `±0.75 pp`). Individual-arm gains (such as Plain ResNet `+0.46 pp`) and the exploratory `Zero-Init − Plain` contrast (`-0.29 pp`) are reported transparently as unadjusted / nominally significant estimates with 95% CIs rather than confirmatory claims.
