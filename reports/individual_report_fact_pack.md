# Individual Report Objective Fact Pack (Academic Integrity Compliant)

> **IMPORTANT ACADEMIC INTEGRITY NOTICE:** Per COMP4132 coursework rules, **every group member must write their own 2-page Individual Report (`StudentNumber.pdf`) independently in their own words**. This document provides **only verified project facts, file paths, and non-overlapping decision-angle options** so the three members cite exact numbers accurately and avoid writing about the exact same decision. **Do NOT copy prose from this file or have AI write your personal reflection.**

---

## 1. Official COMP4132 Individual Report Checklist (10 Marks, Max 2 Pages)

- **Filename:** `StudentNumber.pdf` (each member submits separately on Moodle).
- **Required Elements:**
  1. Full name, university email address, and student ID.
  2. **Participation table:** every group member's full name, a mark out of 10, and a 1–2 sentence justification.
  3. **Section A (≤ 1 page):** Your personal technical contribution + **one decision** you helped make about the experiment or architecture, referring to a **specific piece of work or result**.
  4. **Section B (≤ 1 page):** Which **specific evidence** influenced that decision, **one limitation** of that evidence, and what you learned from the technical work and from working with your group.
  5. **AI-Use Declaration (REQUIRED — check UNNC COMP4132 policy):** Include a brief, honest declaration of any AI assistance you personally used (e.g., code debugging, language proofreading) and confirm your reflection is written independently in your own words.
  6. **Cross-Deliverable Alignment:** Confirm that member names and owned tasks match the Group Report Contribution Statement and the 8-Slide speaker split.
- **Marking Criteria (10 marks):**
  - *Active role:* Concrete technical work visible in the repo/report + clear explanation of your role in a real decision.
  - *Understanding:* Links decision to a specific observation/result + names a genuine limitation or what observation would change the interpretation.

---

## 2. Three Non-Overlapping Decision Angles (Pick One Per Member)

### Angle A — Matched Architecture Control, Determinism & Zero-Init Ablation
- **Relevant Files & Evidence:**
  - `notebooks/COMP4132.ipynb` (Cell 20 `StudentCNN`, `measure_model`, `AvgPool2d` vs `AdaptiveAvgPool2d` check)
  - `scripts/study2_stabilization.py` (`skip_zero_init`, branch signal hooks)
  - `figures/study2_v1_causal_diagnostics.png` (Right panel) & `reports/study2_report_tables.md`
- **Verified Facts You Can Cite:**
  - Exact parameter/MAC parity: `40,618` parameters, `10,324,480` conv/linear MACs/image for Plain, Skip, and Zero-Init Skip; Skip adds only `8,192` elementwise additions (`<0.08%`).
  - Replacing `AdaptiveAvgPool2d((2,2))` with `AvgPool2d(4, stride=4)` matched forward outputs and gradients within `1e-14` while enabling `torch.use_deterministic_algorithms(True)` on CUDA.
  - Stabilized Skip still trailed Plain (`69.27%` vs `70.09%`, `-0.82 pp`). Testing `Zero-Init Skip` (`block.4.weight = 0`) lowered Hard accuracy further to `67.11 ± 0.16%`, with `RMS ratio = 0.35`, `ReLU zeros = 15.5%`, and final `|γ| = 0.287 ± 0.006` (vs `1.075` in Skip).
- **Genuine Limitations to Reflect On:**
  - Only tested one shallow depth (4 convs, 1 block) and one short training budget (`1,560` updates); `|γ| = 0.287` is *consistent with* suppressed branch growth rather than direct causal proof of architectural bypass, and a longer budget or deeper network could behave differently.

### Angle B — Diagnosing V1 Variance & Designing Confirmatory Study 2
- **Relevant Files & Evidence:**
  - `figures/learning_curves.png`, `figures/study2_v1_causal_diagnostics.png` (Left panel), `figures/study2_variance_comparison.png`
  - `reports/study2_v1_diagnostics.json`, `reports/study2_summary.json`
- **Verified Facts You Can Cite:**
  - V1 official test had huge variance (`Plain Hard 66.26 ± 4.53%`, Seed 0 crashed to `61.05%`; interaction SD `±8.61 pp` ResNet, `±6.80 pp` CLIP) and synchronised cross-model validation crashes within each seed (`r = 0.586` on Seed 2 at Epoch 18).
  - Frozen-weight BN recalibration (zero weight updates) lifted Plain Hard Seed 0 by `+7.18 pp` (`61.42% → 68.60%`), Skip Hard by `+4.86 pp`, and cut validation interaction SD from `8.57 → 1.51 pp` (ResNet) and `7.08 → 0.77 pp` (CLIP).
  - Frozen Study 2 (`CosineAnnealingLR(eta_min=1e-5) + drop_last=True`, 5 seeds, unchanged teacher `T/α`, single confirmatory test pass) tightened test interactions to `-0.14 [-0.71, +0.44] pp` (ResNet) and `+0.01 [-0.41, +0.44] pp` (CLIP).
- **Genuine Limitations to Reflect On:**
  - Study 2 introduced `CosineAnnealingLR` and `drop_last=True` jointly (so Study 2 alone cannot separate their marginal effects beyond the frozen V1 BN test), and because V1 test variance motivated Study 2, Study 2 is not an independent blind test.

### Angle C — Teacher Preparation, Score-Scale Fairness, CLIP Diagnostic & CPU Reproducibility
- **Relevant Files & Evidence:**
  - `notebooks/COMP4132.ipynb` (Cells 05–16 teacher alignment/verification; Cell 24 CLIP permutation; Cell 30 CPU replay)
  - `figures/teacher_diagnostics.png`, `figures/tuning_heatmap.png`, `README.md`, `tests/` (`31/31` unit tests)
- **Verified Facts You Can Cite:**
  - ResNet-18 linear probe (`WD=0.01`, 45k pool): `87.06%` val (`88.48%` student, `+1.42 pp` exposure gap), `mean -1.717`, `row SD 3.927`. Zero-shot CLIP ViT-B/32 (18 templates): `89.66%` val (`89.78%` student), `mean +21.133`, `row SD 2.323`, higher entropy across `T ∈ {1,2,4,8}`.
  - Equal 8-config validation tuning selected shared `ResNet T=2, α=0.25` and `CLIP T=4, α=0.25` (max shared-vs-per-arch val gap `0.78 pp`).
  - V1 CLIP secondary-class permutation diagnostic (`-3.83 ± 4.52 pp`, preserving entropy within `1e-12`) proved inconclusive under unstable V1 training and was superseded when Study 2 showed null CLIP gain (`-0.13 / -0.12 pp`).
  - Independent 4-thread CPU replay (`Plain Seed 0`: Hard `62.22%` vs CLIP `68.14%`, `+5.92 pp`) verified exact initialization and minibatch-order SHA-256 parity.
- **Genuine Limitations to Reflect On:**
  - Unequal selected temperatures (`T=2` vs `T=4`) and different CIFAR-10 label exposure (`45k` vs `0`) prevent clean cross-teacher attribution; V1 `(T*, α*)` were not re-tuned under Study 2; teacher–student agreement is confounded with student accuracy.
