# COMP4132 Presentation Script & Q&A Guide (1:1 Aligned with Locked V3 Deck)

- **Deck File:** `reports/ppt/COMP4132_Presentation_V3.pptx` (8 slides, minimalist zero-box layout, UNNC corner logo, locked color semantics: **Plain = grey**, **Skip = UNNC blue**, **Zero-Init = teal**)
- **Format Rules (COMP4132 PDF pp. 3–5, 20 marks):**
  - **≤ 8 slides**, **≤ 8 minutes** total presentation (rehearse to **7:30** = **7:00 slides + 0:30 live code walkthrough**, keeping a 30-second safety margin) + **~2 minutes live Q&A**.
  - **All 3 group members speak equally** (~2:20–2:35 each).
  - **Live Code Slot (Locked):** Speaker 3 runs a **30-second live screen-share** right after Slide 8 (opening `notebooks/COMP4132.ipynb` Cell 20 `StudentCNN` + `scripts/study2_stabilization.py` frozen BN recalibration), and keeps the IDE open during Q&A.
  - **Q&A Ownership Aligned to Individual Report Angles:**
    - **Angle A owner** (e.g., Senhao Chen) fields Q&A on **Slides 3 & 7** (matched capacity, `AvgPool2d` determinism, Zero-Init).
    - **Angle B owner** (e.g., Zhanghan Huang) fields Q&A on **Slides 4 & 5** (V1 crashes, frozen BN recalibration, Study 2 protocol & CIs).
    - **Angle C owner** (e.g., Zihang Yang) fields Q&A on **Slides 2 & 6** (teachers, score-scale shift-invariance, CLIP vanishing gain, CPU replay).

---

## Speaker Split, Timing & Handoff Hooks

| Speaker | Slides | Target Time | Explicit Handoff Hook to Next Speaker | Primary Q&A Angle |
| --- | --- | ---: | --- | --- |
| **Speaker 1** | Slides 1–3 | 2:20 | *"…so what happened when we ran Baseline V1?"* | Angle A (S3/S7) |
| **Speaker 2** | Slides 4–5 | 2:15 | *"…so is this tight null hiding an underlying teacher or baseline mechanism?"* | Angle B (S4/S5) |
| **Speaker 3** | Slides 6–8 + **0:30 Live Code** | 2:55 | Closes Slide 8 → 30-second live code preview → invites Q&A | Angle C (S2/S6 + CPU replay) |
| **Total** | **8 slides + live code** | **7:30** | **30s safety margin before 8:00 hard cap + 2:00 Q&A** | All 3 contribute |

---

## Slide-by-Slide Timed English Speaking Script (~980 Words)

### Slide 1 — Research Question & Headline `[0:00 – 0:30 | Speaker 1]`
- **On-Slide Visual:** Research question + left-ruled `|Δ KD gain| < 0.75 pp` + 1-line BN-drift subtitle + member names.
- **Script (~65 words):**
  > "Good afternoon everyone, we are Group `[ID]`: Senhao Chen, Zihang Yang, and Zhanghan Huang. Our project asks whether adding a residual skip connection to a compact CIFAR-10 CNN changes how much it benefits from knowledge distillation using two frozen teachers: a ResNet-18 linear probe and zero-shot CLIP ViT-B/32. Our headline result: once we diagnosed and resolved BatchNorm drift, residual shortcuts showed no detectable distillation interaction larger than plus or minus 0.75 percentage points."

### Slide 2 — Two Frozen Teachers Differ Sharply in Score Scale and Entropy `[0:30 – 1:25 | Speaker 1]`
- **On-Slide Visual:** 1-line zero-leakage splits (`45k/10k/5k/10k`) + centered Hinton KD loss + Booktabs 2-row teacher table + shift-invariance & alignment notes.
- **Script (~120 words):**
  > "For Task 1, we locked away the 10,000 official test images until final evaluation and evaluated both frozen teachers on the same 5,000 disjoint validation images. ResNet-18's linear probe fitted on the 45,000-image pool reached 87.06% validation accuracy—and 88.48% on the 10,000-image student split—while zero-shot CLIP ViT-B/32 with 18 prompts per class reached 89.66% with zero CIFAR-10 labels. We verified image and class alignment via shuffled raw-pixel re-inference and corruption-rejection checks. Because softmax is shift-invariant, the raw logit mean offset cancels out; what actually differs is per-image spread—row SD 3.93 for ResNet versus 2.32 for CLIP—and higher CLIP entropy. An equal eight-configuration validation grid under Hinton KD loss selected T=2 for ResNet and T=4 for CLIP, both with alpha=0.25."

### Slide 3 — Matched-Capacity Control & Pre-Registered Hypothesis `[1:25 – 2:20 | Speaker 1]`
- **On-Slide Visual:** Enlarged Plain (grey) vs. Skip (UNNC blue identity shortcut) diagram + 3 unboxed points (depth-4 motivation, falsification rule, paired controls) + 1-line V1 baseline protocol.
- **Script (~125 words):**
  > "Why add a residual shortcut at shallow four-convolution depth? Residual shortcuts were designed to prevent deep-network degradation; testing one identity shortcut at depth four—where degradation is absent—isolates whether structural feature reuse changes distillation receptivity without confounding capacity. Plain CNN and Skip CNN share the exact same 40,618 parameters and 10.32 million conv-linear MACs, differing only by 8,192 elementwise additions, under 0.08% overhead. Within every seed, all conditions share bit-identical initial weights, minibatch order, and unaugmented inputs to preserve exact cached-logit alignment, with AvgPool2d ensuring deterministic CUDA execution. We pre-registered a falsification rule: if Skip shifts hard-label and distilled accuracy equally, we reject a distillation-specific effect. Baseline V1 trained 3 seeds with AdamW at constant lr 1e-3 for 20 epochs—**so what happened when we ran V1?** Over to Speaker 2."

### Slide 4 — V1 Crashes Were Driven Mainly by BatchNorm Drift `[2:20 – 3:30 | Speaker 2]`
- **On-Slide Visual:** V1 variance hook (`Plain Hard 66.3 ± 4.5%`, `interaction SD up to 8.6 pp`) + Left 2-line Seed 2 Ep18 crash (`r=0.586`) + Right 6-arm frozen BN recalibration dumbbell (`+2.99` to `+4.86 pp`).
- **Script (~145 words):**
  > "Baseline V1 immediately surprised us: Plain Hard had larger variance than Skip Hard—66.3 plus or minus 4.5%, with Seed 0 crashing to 61.1%—leaving interaction standard deviations up to 8.6 percentage points. The left plot shows the detective clue: on Seed 2, distinct models sharing the same minibatch order plunged 10 to 17 points together at Epoch 18, with mean pairwise correlation 0.586. Why? Because 10,000 modulo 128 equals 16: every epoch ended on a noisy 16-image tail batch at constant learning rate 1e-3, likely corrupting BatchNorm running statistics right before evaluation. To test causation directly, we froze all 18 V1 checkpoints—changing zero weights—and recomputed clean BatchNorm statistics. On the right, every arm jumped cleanly: Plain Hard Seed 0 rose 7.18 points, and validation interaction SD collapsed from 8.57 to 1.51 points for ResNet and 7.08 to 0.77 for CLIP—confirming BN drift was the dominant, though not sole, driver."

### Slide 5 — Both Stabilized Interaction CIs Lie Within ±0.75 pp `[3:30 – 4:35 | Speaker 2]`
- **On-Slide Visual:** 1-line Study 2 protocol (V1-motivated, coupled `Cosine LR + drop_last`) + 70%-canvas V1 (hollow) → Study 2 (solid UNNC blue) interaction collapse forest plot + 1-line Hard baseline & SD summary.
- **Script (~135 words):**
  > "Transparently motivated by V1's instability, we froze Confirmatory Study 2 before any new test access: keeping V1's teacher temperatures untouched, jointly adding cosine learning-rate decay and drop_last=True—which we note are coupled and not separately attributed—expanding to five paired seeds across 45 runs, and evaluating the official 10,000-image test set once. The visual contrast is dramatic. The wide hollow grey V1 intervals collapse into tight solid UNNC-blue bars right on zero inside the shaded plus-or-minus 0.75-point band: minus 0.14 points, CI minus 0.71 to plus 0.44 for ResNet-18, and plus 0.01 points, CI minus 0.41 to plus 0.44 for CLIP. Hard baselines climbed to 70.09% for Plain and 69.27% for Skip, while interaction SD dropped descriptively from 8.61 to 0.46 and 6.80 to 0.34 points. **So is this tight null hiding an underlying teacher or baseline mechanism?** Over to Speaker 3."

### Slide 6 — Skip Shifts the Hard Baseline, Not the KD Benefit `[4:35 – 5:40 | Speaker 3]`
- **On-Slide Visual:** 4-dot Study 2 paired KD gain plot (Plain grey vs. Skip blue) + compact Booktabs 2×3 6-config official test table + 3 unboxed takeaways answering the equal-shift question.
- **Script (~140 words):**
  > "Breaking down all six official test configurations answers the key conceptual question: what does it mean when an architectural change shifts hard-label and distilled accuracy by almost the same amount? Look at the Booktabs table below the plot: Skip lowers Hard accuracy by 0.82 points—from 70.09% to 69.27%—and lowers both distilled arms by nearly the same margin, leaving paired KD-minus-Hard gains virtually flat. That means Skip causes a general baseline shift, not a change in distillation receptivity. Second, higher teacher accuracy did not guarantee student gain: despite 89.66% validation accuracy, CLIP shows no detectable Study 2 gain—minus 0.13 and minus 0.12 points—revealing that V1's CLIP gains and V1's permutation diagnostic were noisy-training artefacts. Only Plain plus ResNet-18 shows a small unadjusted nominal gain of plus 0.46 points, while teacher agreement simply tracks student accuracy."

### Slide 7 — Zero-Init Weakens the Residual Branch, Contradicting Signal Mismatch `[5:40 – 6:25 | Speaker 3]`
- **On-Slide Visual:** 3-cluster direct-labeled branch-signal scatter (`Plain` grey, `Skip` blue, `Zero-Init` teal) + 3 unboxed takeaways (`Signal-mismatch not supported`, `|γ|=0.287`, exploratory `-0.29 pp` nominal).
- **Script (~105 words):**
  > "Because stabilized Skip still trailed Plain by 0.82 points, we ran one zero-parameter ablation—zero-initialising the final residual BatchNorm scale gamma—to test whether adding non-negative stem features caused a simple signal mismatch. Instead of closing the gap, Zero-Init lowered Hard accuracy further to 67.11%, so the signal-mismatch hypothesis is not supported. The scatter plot shows three tight internal-signal clusters across all 45 runs: after 1,560 cosine-annealed updates, Zero-Init's absolute gamma reached only 0.287 versus 1.075 in Skip, keeping branch RMS ratio at 0.35 and ReLU zeros at 15.5%—consistent with short-budget branch suppression, while its exploratory minus 0.29-point ResNet interaction fails four-test multiplicity."

### Slide 8 — Verdict, Limitations & Reproducibility `[6:25 – 7:00 | Speaker 3]`
- **On-Slide Visual:** Verdict + 3 bundled limitations (left) + zoomed `[-1, +1] pp` Study 2 CI summary (right) + 1-line reproducibility footer.
- **Script (~85 words):**
  > "To conclude, we find no distillation-specific skip effect larger than plus or minus 0.75 percentage points at four-convolution depth, without claiming formal statistical equivalence. Three key boundaries frame our scope—with all eight limitations detailed in Section 4 of our report: single shallow depth with no deep degradation; fixed unaugmented inputs and a 1,560-update budget too short for Zero-Init gamma; and unequal teacher temperatures without a label-smoothing arm alongside V1-motivated Study 2. Everything is fully reproducible via our submitted notebook, Study 2 script, 31 unit tests, and verified CPU replay."

### Live Code Walkthrough Slot `[7:00 – 7:30 | Speaker 3]`
- **Action (30 seconds sharp — practiced to ≤ 5s window switch):**
  1. Alt-Tab to `notebooks/COMP4132.ipynb` (Cell 20 `StudentCNN`): point out the single `if self.use_skip:` line and `AvgPool2d(4, stride=4)` parity (`40,618` params, `10.32M` MACs).
  2. Switch tab to `scripts/study2_stabilization.py`: show `recalibrate_bn` (`@torch.no_grad()`, `momentum=None`, zero weight updates) and `CosineAnnealingLR + drop_last=True`.
  3. Close: *"Our code and 31/31 unit tests are open and ready—thank you, we welcome your questions."*

---

## High-Frequency 2-Minute Live Q&A Cheat Sheet (Mapped to Angles A / B / C)

1. **[Angle C] Q: Why didn't you use data augmentation (RandomCrop / HorizontalFlip)?**
   - *A:* Task 1 caches offline pre-softmax teacher logits per image ID. Augmenting student views without re-running teachers on every augmented crop breaks image-to-soft-target alignment. Fixing unaugmented inputs guarantees exact correspondence across all 6 conditions, and we list the resulting accuracy cap in Report §4.
2. **[Angle B] Q: Why did V1 use a constant learning rate (`1e-3`) in the first place?**
   - *A:* Constant AdamW `lr=1e-3` is a clean minimal baseline matching the module labs. When it produced synchronized late-epoch crashes (`r=0.586`), frozen-weight BN recalibration isolated BN running-stat drift as the dominant instability driver—turning a training pitfall into a verified methodological finding.
3. **[Angle B] Q: Isn't evaluating Study 2 on the official test set test-set peeking?**
   - *A:* We disclose this bias transparently: V1 test variance motivated Study 2, so Study 2 is *not* a blind independent test. We mitigated leakage by freezing all Study 2 decisions strictly on validation, keeping teacher `(T*, α*)` untouched, evaluating official test **exactly once**, and reporting V1 and Study 2 side-by-side.
4. **[Angle B] Q: Study 2 changed both `CosineAnnealingLR` and `drop_last=True`—how do you separate them?**
   - *A:* Study 2 alone does not isolate them (explicitly disclosed on Slide 5 and Report §4 Limitation 7). Our causal attribution comes from **frozen-weight BN recalibration on V1** (zero weight updates), which cut validation interaction SD from `8.57 → 1.51 pp` (ResNet) and `7.08 → 0.77 pp` (CLIP), proving BN drift was the dominant driver while cosine decay plausibly accounts for the remaining `~1.5 → 0.46 pp`.
5. **[Angle C] Q: Why did higher-accuracy CLIP (89.66% val) give zero KD gain in Study 2 while ResNet-18 (87.06%) gave +0.46 pp?**
   - *A:* Teacher accuracy alone does not guarantee transferability. ResNet-18 is a convolutional vision backbone fitted on CIFAR-10's 45k pool (architecturally closer to the CNN student), whereas zero-shot CLIP ViT-B/32 has higher target entropy and used a higher temperature (`T=4` vs `T=2`). Because temperatures and label exposure differ, we do not claim pretraining-modality causality.
6. **[Angle C] Q: What happened to your V1 CLIP secondary-class permutation diagnostic?**
   - *A:* In V1 it gave `-3.83 ± 4.52 pp` (spanning zero, inconclusive under unstable training). Once Study 2 showed no detectable CLIP gain (`-0.13 / -0.12 pp`), we honestly downgraded the V1 permutation result as superseded rather than overclaiming dark-knowledge effects.
7. **[Angle A] Q: Why did Zero-Init Skip hurt here when it helps ResNet-50?**
   - *A:* Deep ResNet-50 trains for 90–300 epochs (hundreds of thousands of updates) where zero-init `γ` prevents early gradient explosion and has ample time to grow. Here, depth is only 4 convolutions and the budget is 1,560 cosine-annealed updates—final `|γ|` reached only `0.287` (vs `1.075` in Skip), leaving the residual block under-weighted.
8. **[Angle A] Q: What would it mean if Skip improved Hard and KD accuracy by the same amount?**
   - *A:* Paired KD gain (`KD − Hard`) stays unchanged (`Skip − Plain interaction ≈ 0`), meaning the architectural change produced a **general baseline or optimisation shift** rather than increasing distillation receptivity.
9. **[Angle C] Q: Why is your README CPU replay tolerance (`±1.0 pp`) wider than your Study 2 CI (`±0.44 pp`)?**
   - *A:* They measure different quantities: `±1.0 pp` is a **single-seed, cross-hardware (CPU vs GPU)** engineering tolerance on one unstabilized V1 pair verifying deterministic init, minibatch order, and logit alignment; our official Study 2 CIs come from **within-GPU paired differences across 5 stabilized seeds**, where cross-hardware drift cancels.
10. **[Angle C] Q: Why didn't you report teacher accuracy on the official 10,000-image test set?**
    - *A:* Strict anti-leakage hygiene: the official test set was reserved exclusively for final student reporting, while Task 1 teacher selection and evaluation used the disjoint 5,000-image validation set.
11. **[Angle C] Q: Is ~70% teacher–student agreement "low fidelity"?**
    - *A:* Not by itself—student accuracy is itself ~70%, so top-1 agreement with an ~88–90% teacher is mechanically bounded by and confounded with student accuracy (Stanton et al., 2021). That is why we caveat agreement rather than calling it pure distillation fidelity.
12. **[Angle B] Q: Did you adjust for multiple comparisons?**
    - *A:* The two `Skip − Plain` interactions were pre-specified as primary contrasts (both null within `±0.75 pp`). Single-arm gains (Plain ResNet `+0.46 pp`) and exploratory `Zero-Init − Plain` (`-0.29 pp`) are explicitly reported as unadjusted / nominal estimates rather than confirmatory claims.
