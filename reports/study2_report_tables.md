# Study 2

*V1 test results motivated the frozen Study 2 stabilization protocol; teacher hyperparameters were not re-tuned and Study 2 was evaluated on the official test set in a single confirmatory pass.*

Final epoch 20. Mean ± sample SD [95% t-CI]. V1 uses three seeds and Study 2 uses five.

## Test accuracy (%)

| Architecture | Supervision | V1 | Study 2 |
| --- | --- | --- | --- |
| Plain | Hard | 66.26 ± 4.53 [54.99, 77.52] | 70.09 ± 0.21 [69.83, 70.35] |
| Plain | ResNet | 68.66 ± 0.73 [66.83, 70.48] | 70.55 ± 0.38 [70.08, 71.03] |
| Plain | CLIP | 67.43 ± 0.62 [65.89, 68.97] | 69.96 ± 0.42 [69.44, 70.48] |
| Skip | Hard | 63.29 ± 1.21 [60.28, 66.30] | 69.27 ± 0.13 [69.11, 69.43] |
| Skip | ResNet | 65.01 ± 3.51 [56.29, 73.73] | 69.60 ± 0.29 [69.24, 69.95] |
| Skip | CLIP | 65.45 ± 1.55 [61.60, 69.30] | 69.15 ± 0.37 [68.70, 69.61] |
| Zero-init | Hard | — | 67.11 ± 0.16 [66.92, 67.31] |
| Zero-init | ResNet | — | 67.29 ± 0.32 [66.88, 67.69] |
| Zero-init | CLIP | — | 66.89 ± 0.54 [66.22, 67.55] |

## KD gains (pp)

| Architecture | Supervision | V1 | Study 2 |
| --- | --- | --- | --- |
| Plain | ResNet | 2.40 ± 3.91 [-7.32, 12.12] | 0.46 ± 0.21 [0.20, 0.73] |
| Plain | CLIP | 1.17 ± 4.59 [-10.23, 12.57] | -0.13 ± 0.41 [-0.64, 0.38] |
| Skip | ResNet | 1.72 ± 4.70 [-9.96, 13.40] | 0.33 ± 0.34 [-0.10, 0.75] |
| Skip | CLIP | 2.16 ± 2.44 [-3.89, 8.21] | -0.12 ± 0.33 [-0.53, 0.29] |
| Zero-init | ResNet | — | 0.17 ± 0.25 [-0.13, 0.48] |
| Zero-init | CLIP | — | -0.23 ± 0.47 [-0.81, 0.36] |

## Architecture gain minus Plain gain (pp)

| Architecture | Supervision | V1 | Study 2 |
| --- | --- | --- | --- |
| Skip | ResNet | -0.68 ± 8.61 [-22.07, 20.71] | -0.14 ± 0.46 [-0.71, 0.44] |
| Skip | CLIP | 0.99 ± 6.80 [-15.92, 17.89] | 0.01 ± 0.34 [-0.41, 0.44] |
| Zero-init | ResNet | — | -0.29 ± 0.22 [-0.56, -0.02] |
| Zero-init | CLIP | — | -0.10 ± 0.38 [-0.57, 0.37] |

## Frozen V1 validation accuracy (%)

| Architecture | Supervision | Before BN | After BN |
| --- | --- | --- | --- |
| Plain | Hard | 66.39 ± 4.32 [55.65, 77.12] | 69.38 ± 1.37 [65.98, 72.78] |
| Plain | ResNet | 68.41 ± 0.39 [67.45, 69.38] | 70.35 ± 0.91 [68.08, 72.61] |
| Plain | CLIP | 67.29 ± 0.39 [66.33, 68.25] | 70.55 ± 0.34 [69.70, 71.39] |
| Skip | Hard | 63.55 ± 1.57 [59.64, 67.45] | 68.41 ± 0.61 [66.91, 69.92] |
| Skip | ResNet | 64.49 ± 2.99 [57.05, 71.92] | 68.95 ± 0.89 [66.75, 71.16] |
| Skip | CLIP | 65.15 ± 1.78 [60.72, 69.58] | 68.77 ± 0.18 [68.33, 69.22] |

## Validation branch signals and teacher fidelity

| Study | Architecture | Supervision | RMS ratio | ReLU zeros (%) | ResNet agreement (%) | CLIP agreement (%) | KL at T=1 (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V1 before | Plain | Hard | 1.071 | 57.57 | 65.91 | 63.09 | ResNet 0.762, CLIP 0.954 |
| V1 before | Plain | ResNet | 1.070 | 57.12 | 68.28 | 65.20 | ResNet 0.685 |
| V1 before | Plain | CLIP | 1.092 | 55.74 | 66.79 | 64.99 | CLIP 0.738 |
| V1 before | Skip | Hard | 1.346 | 39.48 | 63.22 | 60.84 | ResNet 0.847, CLIP 1.019 |
| V1 before | Skip | ResNet | 1.353 | 40.17 | 64.50 | 61.46 | ResNet 0.814 |
| V1 before | Skip | CLIP | 1.395 | 40.10 | 65.02 | 62.76 | CLIP 0.818 |
| V1 after | Plain | Hard | 1.075 | 56.68 | 68.87 | 66.14 | ResNet 0.666, CLIP 0.866 |
| V1 after | Plain | ResNet | 1.064 | 56.48 | 70.28 | 66.87 | ResNet 0.631 |
| V1 after | Plain | CLIP | 1.057 | 55.55 | 69.86 | 67.39 | CLIP 0.695 |
| V1 after | Skip | Hard | 1.365 | 40.30 | 68.13 | 64.81 | ResNet 0.668, CLIP 0.859 |
| V1 after | Skip | ResNet | 1.349 | 39.65 | 68.52 | 65.47 | ResNet 0.647 |
| V1 after | Skip | CLIP | 1.361 | 39.23 | 68.50 | 65.54 | CLIP 0.720 |
| Study 2 | Plain | Hard | 1.036 | 52.36 | 69.70 | 66.50 | ResNet 0.594, CLIP 0.769 |
| Study 2 | Plain | ResNet | 1.036 | 52.55 | 70.56 | 67.21 | ResNet 0.582 |
| Study 2 | Plain | CLIP | 1.030 | 51.79 | 69.65 | 66.90 | CLIP 0.679 |
| Study 2 | Skip | Hard | 1.202 | 34.35 | 68.80 | 65.44 | ResNet 0.608, CLIP 0.774 |
| Study 2 | Skip | ResNet | 1.206 | 34.58 | 69.30 | 65.80 | ResNet 0.601 |
| Study 2 | Skip | CLIP | 1.208 | 34.01 | 68.51 | 65.65 | CLIP 0.693 |
| Study 2 | Zero-init | Hard | 0.353 | 15.47 | 66.94 | 63.81 | ResNet 0.647, CLIP 0.800 |
| Study 2 | Zero-init | ResNet | 0.351 | 15.70 | 67.45 | 64.09 | ResNet 0.642 |
| Study 2 | Zero-init | CLIP | 0.350 | 16.42 | 66.99 | 64.34 | CLIP 0.728 |

**V1 Causal Diagnostics**

Frozen V1 weights with original and recalibrated BN buffers. Diamonds show means with 95% t-CIs. The right panel shows Study 2 architecture and supervision means.

**Variance Comparison**

Official test seed values and means with 95% t-CIs. Interactions subtract the paired Plain KD gain from each residual architecture's gain.

**Learning Curves And Fidelity**

Validation means and sample SD across five seeds. Each fidelity point pairs mean validation agreement with mean final test accuracy.
