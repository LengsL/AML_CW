# COMP4132 Coursework: CIFAR-10 Knowledge Distillation

## Overview and repository contents

This experiment compares hard-label training with knowledge distillation (KD) from a frozen ResNet-18 linear probe and zero-shot CLIP ViT-B/32. Plain CNN and Skip CNN differ by a residual connection. The primary comparison is how that connection changes the paired KD gain.

| Path | Contents |
| --- | --- |
| `notebooks/COMP4132.ipynb` | End-to-end teacher preparation, student experiments, diagnostic, evaluation and export |
| `requirement.txt` | Pinned Python dependencies and wheel setup notes |
| `reports/` | Machine-readable experiment summary and rendered report tables |
| `figures/` | Figures from the completed run |
| `report/` | Group report (`group_report.md` / `.docx` / `.pdf`) and the script that builds the Word version |
| `presentation/` | Presentation deck (`slides.pptx` / `slides.pdf`, 8 content slides + 3 backups) and speaker notes (`slides.md`) |
| `individual/` | Individual report template and guidance (each member submits their own PDF separately) |
| `tools/` | `fill_submission_details.py` (fills group ID and names into the report and slides) and `package_submission.py` (builds the submission ZIP) |
| `tests/` | Static standard-library checks for the notebook and README |

The dataset and public checkpoints are excluded from both version control and the submission ZIP. The notebook retrieves them from the sources below.

## Environment and dependencies

Run these commands in PowerShell from the `AML_CW` repository root. Create the Conda environment once, or activate your existing Python 3.11 `py3` environment.

```powershell
conda create -n py3 python=3.11 pip -y
conda activate py3
```

The reported full run used an RTX 4070, CUDA 12.6 and Python 3.11.18. Install the matching GPU wheels:

```powershell
python -m pip install --force-reinstall --no-deps torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

For CPU-only reproduction, choose the matching CPU wheels instead:

```powershell
python -m pip install --force-reinstall --no-deps torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

Install the pinned build tools before resolving CLIP from source with build isolation disabled, then register the kernel:

```powershell
python -m pip install setuptools==80.10.2 wheel==0.47.0
python -m pip install --no-build-isolation -r requirement.txt
python -m ipykernel install --user --name py3-aml --display-name "Python (py3-aml)"
```

Select **Python (py3-aml)** in Jupyter. The benign CLIP `pkg_resources` deprecation warning may still appear. If managing setuptools separately, keep `setuptools<81` for compatibility. The requirements already pin `setuptools==80.10.2`.

## Data, checkpoints and provenance

| Artifact | Source | SHA-256 |
| --- | --- | --- |
| CIFAR-10 (`cifar-10-python.tar.gz`) | <https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz> | `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` |
| torchvision ResNet-18 (`IMAGENET1K_V1`) | <https://download.pytorch.org/models/resnet18-f37072fd.pth> | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| OpenAI CLIP ViT-B/32 | <https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt> | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |

CLIP is installed at revision `a1d071733d7111c9c014f024669f959182114e33` and uses the [18 published CIFAR-10 templates](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/data/prompts.md#cifar10) per class. The frozen ResNet backbone supplies features for a linear head fitted on the pool. CLIP uses zero-shot scores without fitting on CIFAR-10.

## Published splits, split identifiers and seeds

The pool and validation splits partition the official CIFAR-10 training split. The student split is drawn from the pool. The official test split is reserved for final evaluation.

| Split | Images | Split SHA-256 |
| --- | ---: | --- |
| `pool` | 45,000 | `2ab0ac53b12f2c07436bda6242d256afa62aef3489ee415d5d3716a815457832` |
| `student` | 10,000 | `593a3c2f6f06a5accbbff095fc86488588d47cc2c830e7e4b3552c097fd1b311` |
| `val` | 5,000 | `9ed009254d42ec2d6f171a9861cc0276ee32b39821e1cda3ecb7c7453097a0f2` |
| Official test | 10,000 |  |

Official training images and targets (`image_and_target_sha256`) are identified by `67e12c2a5906880a4fe5595fe6d768185ad7ca587f35d3a7ece3c3b8b85035d2`.

```text
SPLIT_SEED=0
STUDENT_SEED=2026
HEAD_SEED=0
CHECK_SEED=42
TUNING_SEED=13
MAIN_SEEDS=(0, 1, 2)
ORDER_SEED_OFFSET=10000
DIAGNOSTIC_SEED=31415
```

## Running the pipeline and recreating caches

Activate `py3`, choose one block from the repository root, and start a fresh Jupyter server so the kernel inherits its settings. Select **Python (py3-aml)** and restart the kernel and run all cells.

**Offline smoke check** with synthetic data, untrained teachers and short student runs.

```powershell
$env:AML_MODE = "smoke"
$env:AML_FINAL_TEST = $env:AML_EXPORT_FIGURES = $env:AML_CPU_REPLAY = $env:AML_USE_CACHE = "0"
python -m jupyter notebook notebooks/COMP4132.ipynb
```

**Checkpoint smoke check** with a CIFAR-10 training subset and the public pretrained weights.

```powershell
$env:AML_MODE = "checkpoint-smoke"
$env:AML_FINAL_TEST = $env:AML_EXPORT_FIGURES = $env:AML_CPU_REPLAY = $env:AML_USE_CACHE = "0"
python -m jupyter notebook notebooks/COMP4132.ipynb
```

**Full validation-only run** with teacher preparation, 32 tuning runs, 18 main runs and 6 diagnostic runs.

```powershell
$env:AML_MODE = "full"
$env:AML_FINAL_TEST = $env:AML_EXPORT_FIGURES = $env:AML_CPU_REPLAY = $env:AML_USE_CACHE = "0"
python -m jupyter notebook notebooks/COMP4132.ipynb
```

**Full run with final test and export**. After verifying all 56 training runs, the notebook evaluates the official test and writes the PNGs to `figures/` and the summary JSON and Markdown tables to `reports/`. Run this in a separate copy to preserve the submitted outputs.

```powershell
$env:AML_MODE = "full"
$env:AML_FINAL_TEST = $env:AML_EXPORT_FIGURES = "1"
$env:AML_CPU_REPLAY = $env:AML_USE_CACHE = "0"
python -m jupyter notebook notebooks/COMP4132.ipynb
```

- **`AML_USE_CACHE=0` (default).** In a clean kernel, teacher and student stages compute from top to bottom in memory. The dataset and public weights still use the download cache.
- **`AML_USE_CACHE=1`.** Set this before launching Jupyter to persist and reuse SHA-256-verified teacher and student stages. Stage files are stored outside the repository in `~/.cache/comp4132/run_cache/<mode>/`. Set `AML_CACHE_DIR` to an absolute external directory to change the root for stage files, data and weights.
- **Recreate caches.** Set `AML_USE_CACHE=0` and restart the kernel to recompute all stages in memory. To regenerate on-disk stages, set `AML_USE_CACHE=1` and point `AML_CACHE_DIR` to a fresh external directory, or clear only the external `run_cache` directory before relaunching. A fresh root also downloads the public artifacts again.

Run the deterministic static checks without training or loading data:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m unittest discover -s tests -v
```

## Results summary

**Experiment SHA-256** (`experiment_sha256`) `9211348294a82c400a2fd2db1e06f83ddb49fc1f39006081558a9001b6e88174`

### Task 1: Teacher performance and logit scale

| Teacher | Common validation top-1 (5,000) | Student top-1 (10,000) |
| --- | ---: | ---: |
| ResNet-18 | 87.06% (4,353/5,000) | 88.48% (8,848/10,000) |
| CLIP ViT-B/32 | 89.66% (4,483/5,000) | 89.78% (8,978/10,000) |

The ResNet-18 linear probe selected weight decay `0.01` on common validation. CLIP's exponential logit multiplier was `100.0`. The following statistics describe raw pre-softmax scores.

| Teacher | Split | Mean | Overall SD | Mean row SD | Mean top-1 to top-2 margin | [Min, Max] |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ResNet-18 | Validation | -1.718 | 4.072 | 3.906 | 3.907 | [-14.808, 17.006] |
| ResNet-18 | Student | -1.717 | 4.096 | 3.927 | 3.920 | [-14.196, 17.858] |
| CLIP ViT-B/32 | Validation | 21.118 | 2.693 | 2.314 | 3.437 | [12.243, 32.098] |
| CLIP ViT-B/32 | Student | 21.133 | 2.693 | 2.323 | 3.417 | [11.618, 32.284] |

### Task 2: Shared hyperparameter choices

The 32 tuning runs used Seed 13, both CNNs, both teachers, `T in {1, 2, 4, 8}` and `alpha in {0.25, 0.5}`. Each teacher's selected settings maximize mean common validation accuracy across the two CNNs and are shared by both.

| Teacher | T | alpha |
| --- | ---: | ---: |
| ResNet-18 | 2 | 0.25 |
| CLIP ViT-B/32 | 4 | 0.25 |

Students used AdamW for 20 epochs with batch size 128, learning rate 0.001, weight decay 0.0001 and fixed, unaugmented inputs.

### Main results by seed

Accuracy is shown in percent. Paired KD gain is KD minus Hard for the same CNN and seed. Skip minus Plain interaction is the difference between those gains for the same teacher and seed. Gains and interactions are in percentage points (pp). Values follow the report's two-decimal display precision, and SD is the sample standard deviation across seeds.

#### Common validation (5,000 images)

| CNN | Supervision | Seed 0 (%) | Seed 1 (%) | Seed 2 (%) | Mean ± SD (%) | Gain seed 0 (pp) | Gain seed 1 (pp) | Gain seed 2 (pp) | Gain mean ± SD (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain CNN | Hard only | 61.42 | 69.28 | 68.46 | 66.39 ± 4.32 | — | — | — | — |
| Plain CNN | ResNet-18 | 68.22 | 68.86 | 68.16 | 68.41 ± 0.39 | 6.80 | -0.42 | -0.30 | 2.03 ± 4.13 |
| Plain CNN | CLIP ViT-B/32 | 67.50 | 67.52 | 66.84 | 67.29 ± 0.39 | 6.08 | -1.76 | -1.62 | 0.90 ± 4.49 |
| Skip CNN | Hard only | 65.32 | 62.32 | 63.00 | 63.55 ± 1.57 | — | — | — | — |
| Skip CNN | ResNet-18 | 61.30 | 67.24 | 64.92 | 64.49 ± 2.99 | -4.02 | 4.92 | 1.92 | 0.94 ± 4.55 |
| Skip CNN | CLIP ViT-B/32 | 64.26 | 67.20 | 63.98 | 65.15 ± 1.78 | -1.06 | 4.88 | 0.98 | 1.60 ± 3.02 |

| Skip minus Plain interaction | Seed 0 (pp) | Seed 1 (pp) | Seed 2 (pp) | Mean ± SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | -10.82 | 5.34 | 2.22 | -1.09 ± 8.57 |
| CLIP ViT-B/32 | -7.14 | 6.64 | 2.60 | 0.70 ± 7.08 |

#### Official test (10,000 images)

| CNN | Supervision | Seed 0 (%) | Seed 1 (%) | Seed 2 (%) | Mean ± SD (%) | Gain seed 0 (pp) | Gain seed 1 (pp) | Gain seed 2 (pp) | Gain mean ± SD (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain CNN | Hard only | 61.05 | 69.34 | 68.38 | 66.26 ± 4.53 | — | — | — | — |
| Plain CNN | ResNet-18 | 67.97 | 69.43 | 68.57 | 68.66 ± 0.73 | 6.92 | 0.09 | 0.19 | 2.40 ± 3.91 |
| Plain CNN | CLIP ViT-B/32 | 67.52 | 68.00 | 66.77 | 67.43 ± 0.62 | 6.47 | -1.34 | -1.61 | 1.17 ± 4.59 |
| Skip CNN | Hard only | 64.69 | 62.67 | 62.52 | 63.29 ± 1.21 | — | — | — | — |
| Skip CNN | ResNet-18 | 61.00 | 67.51 | 66.53 | 65.01 ± 3.51 | -3.69 | 4.84 | 4.01 | 1.72 ± 4.70 |
| Skip CNN | CLIP ViT-B/32 | 64.38 | 67.23 | 64.75 | 65.45 ± 1.55 | -0.31 | 4.56 | 2.23 | 2.16 ± 2.44 |

| Skip minus Plain interaction | Seed 0 (pp) | Seed 1 (pp) | Seed 2 (pp) | Mean ± SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | -10.61 | 4.75 | 3.82 | -0.68 ± 8.61 |
| CLIP ViT-B/32 | -6.78 | 5.90 | 3.84 | 0.99 ± 6.80 |

### CLIP secondary-class permutation diagnostic (validation only)

| Seed | Aligned interaction (pp) | Permuted interaction (pp) | Aligned minus permuted (pp) |
| --- | ---: | ---: | ---: |
| 0 | -7.14 | -4.14 | -3.00 |
| 1 | 6.64 | 6.42 | 0.22 |
| 2 | 2.60 | 11.30 | -8.70 |
| Mean ± sample SD |  |  | -3.83 ± 4.52 |

## Reproducing one main comparison on CPU

A teammate who did not set up the GPU run can independently replay **Plain CNN, Seed 0**, comparing Hard only with Hard + CLIP KD (`T=4`, `alpha=0.25`) on common validation.

1. Install the CPU wheels and register `py3-aml` as above. Activate `py3`, then launch a fresh Jupyter server with the **full validation-only** settings. Add the following immediately before the launch command:

   ```powershell
   $env:AML_NUM_THREADS = "4"
   ```

2. Select **Python (py3-aml)** and run the notebook from the first cell through the training helper cell directly before **Run the student experiments**. Confirm the startup reports CPU. This prepares and verifies the teacher targets, student tensors and training helpers. A first run includes teacher preparation and downloads.
3. Skip the remaining notebook cells. In a temporary cell in the same kernel, run the pair below. Leave the submitted notebook unsaved (or use a separate copy).

   ```python
   pair = [
       ("plain", "hard", 0, None, 0.0),
       ("plain", "clip", 0, 4, 0.25),
   ]
   replay, _ = train_specs(pair, EPOCHS)
   hard, clip = replay
   for run in replay:
       assert run["updates"] == 1580
       assert run["consumed_image_order_sha256"] == run["initialization"]["image_id_order_sha256"]
       print(run["config"]["supervision"], f'{run["validation"]["accuracy"]:.2%}',
             run["initialization"]["initial_state_sha256"], run["consumed_image_order_sha256"])
   assert hard["initialization"]["initial_state_sha256"] == clip["initialization"]["initial_state_sha256"]
   assert hard["consumed_image_order_sha256"] == clip["consumed_image_order_sha256"]
   print(f'Paired gain: {100 * (clip["validation"]["accuracy"] - hard["validation"]["accuracy"]):+.2f} pp')
   ```

4. Compare with the recorded CPU replay on the completed run's prepared teacher targets. Hard achieved **62.22%**, CLIP achieved **68.14%**, and the paired gain was **+5.92 pp**. Each run took **1,580 updates**. The initialization and consumed minibatch-order SHA-256 matched exactly against the corresponding main runs. The pair took approximately **7 min on 4 CPU threads**, excluding teacher preparation. Record the observed values and hashes, since rebuilding teacher targets on CPU and differing software or hardware can affect accuracy.

The built-in `AML_CPU_REPLAY=1` option requires `AML_MODE=full` and `AML_FINAL_TEST=1`. It runs after official test evaluation and checks both hashes against the corresponding main runs. Use the validation-only procedure above for independent verification without opening the official test split.

**Independent CPU verification (2026-12-26)**

A teammate independently followed the procedure above on a CPU-only environment: AMD Ryzen 7 5800H (8 cores / 16 threads), `AML_NUM_THREADS=4`, Windows 11, 16 GB RAM, Python 3.11.18, torch 2.14.1+cpu and torchvision 0.29.1+cpu. Teacher targets were rebuilt on CPU (`Teacher preparation: 5,483.80 seconds`) and Task 1 matched the published results: ResNet-18 87.06% (4,353/5,000, selected weight decay 0.01) and CLIP 89.66% (4,483/5,000). On the common validation split, Hard reached **63.10%** and CLIP reached **68.28%**, a paired gain of **+5.18 pp**, with 1,580 updates per run. The initialization SHA-256 (`bcbef82b...beb93d`) and consumed minibatch-order SHA-256 (`cb947f2d...f01d8`) matched across the pair and against the recorded main runs. The pair took approximately 10 minutes on 4 CPU threads, excluding teacher preparation. The difference from the recorded CPU replay (+5.92 pp) and the GPU main run (+6.08 pp) is consistent with the device and thread-count effects noted in step 4.

**Teammate verification sign-off**

- [x] Zihang Yang (20905819), 2026-12-26
- [x] AMD Ryzen 7 5800H (8 cores / 16 threads), `AML_NUM_THREADS=4`, Windows 11, 16 GB RAM; Python 3.11.18, torch 2.14.1+cpu, torchvision 0.29.1+cpu (CPU-only)
- [x] Hard 63.10%, CLIP 68.28%; paired gain +5.18 pp (5,000-image common validation; teacher targets rebuilt on CPU)
- [x] Both runs: 1,580 updates; initialization SHA-256 `bcbef82b08841d4a44a7a3860618a9cf63bb9315149744f49a2de39666beb93d` and consumed minibatch-order SHA-256 `cb947f2d4b9ecb4f9d2a62d9cf520d6013166c11fcddf14c959cf973c41f01d8` are identical across the pair and match the recorded main runs

## Submission packaging checklist (`<GroupID>.zip`)

First fill in the group ID and member details. Copy `tools/submission_details.example.json` to `submission_details.json` in the repository root, edit the values, then run:

```powershell
python tools/fill_submission_details.py --pdf
```

This updates the report header, rebuilds `report/group_report.docx` and `presentation/slides.pptx` with the real Group ID and names (including the contribution labels `[A]`/`[B]`/`[C]` and speaker notes), and exports `report/group_report.pdf` and `presentation/slides.pdf` through Word and PowerPoint. Without `--pdf` the two PDFs must be exported manually. `submission_details.json` is not included in the ZIP.

From the repository root, build the archive (after replacing the placeholder group ID in the report and slides):

```powershell
python tools/package_submission.py <GroupID>
```

Include these paths at the archive root:

- [ ] `notebooks/COMP4132.ipynb`
- [ ] `README.md`
- [ ] `requirement.txt`
- [ ] `reports/`
- [ ] `report/`
  - [ ] `report/group_report.pdf` is the submitted report format (the issue sheet asks for PDF); rebuild it after any edit to the Word file
  - [ ] Group ID and the three member names/IDs are filled in (no bracketed placeholders)
- [ ] `presentation/` (`.pptx` is the submitted format; `.pdf` is the export for checking)
- [ ] `figures/`
- [ ] `tools/` (fill-details and packaging scripts)
- [ ] `tests/` (test source)

Check that the archive excludes:

- [ ] CIFAR-10 tarball and extracted batches
- [ ] Public checkpoints and generated model weights (`.pt` and `.pth`)
- [ ] `.cache/`, stage caches, `__pycache__/` and Jupyter checkpoints
- [ ] `.git/`
- [ ] `submission_details.json` (local contact details used to fill the report and slides)
- [ ] `12.11.md` (internal meeting memo)
- [ ] `defect.md` (internal issue list)
- [ ] `individual/` (each member submits their own `StudentNumber.pdf` separately on Moodle)
