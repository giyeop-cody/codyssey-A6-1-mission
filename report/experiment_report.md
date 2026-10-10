# A6-1 Experiment & Verification Master Report

## 1. Executive Summary (Gates G1–G4)

| Gate | Criterion | Measured Result | Verdict |
| --- | --- | --- | --- |
| **G1** | Numerical Gradient Check (`eps=1e-5`, `float64`) `rel.err <= 1e-7` across all layers + `eps` sweep + `float64` vs `float32` | Max layer `rel.err = 2.169e-08`, E1 `eps=1e-5` `7.278e-11`, `float64` `1.07e-10` vs `float32` `3.74e-05` | **PASS** |
| **G2** | Zero Initialization 50-epoch symmetry failure proof | `L@0 = 0.6931 -> L@50 = 0.6931 -> L@100 = 0.6931`, `acc = 50.0%`, `‖dW1‖ = 0.0`, `0/20` seeds (`0%`) | **PASS** |
| **G3** | 100-epoch XOR `Loss < 0.1` achievement rate across 20 seeds | `he+relu h4 lr0.5`: `35%`, `he+relu h4 lr1.0`: `75%`, `he+relu h8 lr1.0`: **`100%`** (`mean_L100 = 0.0236`, `acc = 100%`) | **PASS** |
| **G4** | `load_digits` 1-epoch Test Accuracy `>= 80%` with explicit configuration | `zero`: `10.28%`, `he (lr=0.1)`: `79.17%` (FAIL), `he (lr=0.5)`: **`92.50%`** (**PASS**), `5ep+wd=1e-3`: **`97.22%`** | **PASS** |

## 2. Figures Generated

1. `figures/fig1_gradcheck_eps_dtype.png`: Step-size (`eps`) U-curve (`1e-8 .. 1e-3`), `float64` vs `float32` precision floor, and 14-module `gradcheck` bar chart.
2. `figures/fig2_xor_init_comparison.png`: 100-epoch XOR loss curves for Zero, Random, Xavier, and He initializations; 20-seed convergence rates; and 20-layer linear gradient norm explosion.
3. `figures/fig3_optimizer_and_activations.png`: SGD vs Adam loss trajectories on XOR and Bonus 5-2 alternative activation functions (`ReLU`, `LeakyReLU`, `ELU`, `Tanh`, `Sigmoid`).
4. `figures/fig4_digits_training_and_regularization.png`: `load_digits` 1-epoch test accuracy across initializers/learning rates and Bonus 5-1 Inverted `Dropout` + `L2 Weight Decay` generalization gap.

## 3. Detailed Sub-Reports

- Gradient Check Verification Report: [`reports/gradcheck_report.md`](gradcheck_report.md)
- XOR Initialization & Symmetry Report: [`reports/xor_report.md`](xor_report.md)
- Digits 1-Epoch & Bonus Ablation Report: [`reports/digits_report.md`](digits_report.md)
- Hand Derivations (P0 Math Reference): [`docs/hand_derivations.md`](../docs/hand_derivations.md)
