# A6-1 Experiment Report - Initialization (Zero vs Random vs He) and Training Verification

Mission deliverable 3: *loss-decrease comparison graph and analysis for Zero vs Random vs He initialization*. The verification report (deliverable 2) is [`verification_report.md`](verification_report.md).

## 1. Setup (what is held fixed)

| Item | XOR | load_digits (G4) | original MNIST (optional) |
| --- | --- | --- | --- |
| Network | `2 -> 8 (ReLU) -> 1 (Sigmoid)` | `64 -> 64 (ReLU) -> 10 (Softmax)` | `784 -> 128 (ReLU) -> 10 (Softmax + CrossEntropy)` |
| Loss | BCE | exact log-sum-exp cross-entropy | exact log-sum-exp cross-entropy |
| Optimizer | SGD `lr=1.0`, full batch | SGD `lr=0.1` and `lr=0.5`, batch `32` | SGD `lr=0.1`, batch `64` |
| Seeds | `0..19` (20 runs per init) | `0` | `0` |
| Only difference | weight init: `zero` W=0 · `random` N(0, 1) · `he` N(0, sqrt(2/n_in)) | same | same |

Biases start at 0 in every run. Seeds and all hyper-parameters live in `config.py`.

## 2. Graph

![Zero vs Random vs He](../figures/fig5_init_comparison_zero_random_he.png)

`figures/fig5_init_comparison_zero_random_he.png` - (A) XOR 20-seed mean loss, (B) load_digits per-step loss in the first epoch, (C) original MNIST first steps.

## 3. Numbers behind the graph

### 3-1. XOR (20 seeds, 100 epochs)

| Init | Mean loss @1 | @10 | @50 | @100 | First epoch with mean loss < 0.1 | Seeds with loss < 0.1 @100 | Mean accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `zero` | `0.6931` | `0.6931` | `0.6931` | `0.6931` | `never` | `0/20` | `50.0%` |
| `random` | `1.0399` | `0.4565` | `0.1008` | `0.0556` | `51` | `19/20` | `96.2%` |
| `he` | `0.8113` | `0.4949` | `0.0773` | `0.0236` | `45` | `20/20` | `100.0%` |

Same runs in the mission's section-8 result-example format (`Epoch k Loss` = 20-seed mean loss of the k-th epoch, `losses[k-1]`):

| Initialization | Epoch 5 Loss | Epoch 50 Loss | Epoch 100 Loss | Converged? |
| --- | --- | --- | --- | --- |
| Zero Init | `0.6931` | `0.6931` | `0.6931` | No (Stuck, 0/20 seeds < 0.1) |
| Random Init | `0.6035` | `0.1008` | `0.0556` | Yes (mean < 0.1 at epoch 51, 19/20 seeds) |
| He Init | `0.6105` | `0.0773` | `0.0236` | Yes (mean < 0.1 at epoch 45, 20/20 seeds) |

### 3-2. load_digits, 1 epoch (45 steps)

| Init | Loss step 1 | Loss step 45 | Test acc `lr=0.1` | Test acc `lr=0.5` |
| --- | --- | --- | --- | --- |
| `zero` | `2.3026` | `2.3045` | `10.28%` | `10.28%` |
| `random` | `29.3696` | `1.7339` | `78.33%` | `85.28%` |
| `he` | `2.4119` | `1.1119` | `79.17%` | `92.50%` |

### 3-3. Original MNIST, 1 epoch (optional track)

| Init | Loss step 1 | Loss step 100 | Loss last step | Test acc |
| --- | --- | --- | --- | --- |
| `zero` | `2.3026` | `2.2992` | `2.3279` | `11.35%` |
| `random` | `109.9386` | `6.3447` | `0.2056` | `88.00%` |
| `he` | `2.3896` | `0.4111` | `0.0861` | `93.76%` |

## 4. Analysis

1. **Zero fails completely - and the reason is symmetry.** XOR loss stays at `ln 2 = 0.6931` at epoch 50 and 100, accuracy `50.0%`, `0/20` seeds converge, `‖dW1‖ = 0.0e+00`. On digits the 1-epoch accuracy is `10.28%` (= predicting one class). With all weights equal, every hidden unit computes the same value and gets the same gradient; on XOR the gradient is even exactly zero (W2 = 0 makes δ1 = 0, ReLU'(0) = 0, balanced labels make ∇b2 = 0). To separate 'symmetry' from 'zero gradient', `xor_report.md` §1-b uses a **constant** init (all weights = 0.5): gradients stay non-zero (tanh: min `‖dW1‖ = 2.83e-03`) and loss falls to `0.4852` after 1000 epochs, but the hidden columns never differ (`0.0e+00`), so 8 units act as one and accuracy is capped at `75%`.
2. **Random N(0,1) learns, but starts badly and is fragile.** On the small XOR net it converges in `19/20` seeds (He: `20/20`) and its mean curve crosses 0.1 at epoch `51` vs He `45` - the gap is modest, and for a structural reason: the XOR first layer has n_in = 2, so He's std sqrt(2/2) = 1 is *identical* to Random N(0, 1) (same seed -> same W1); only the output layer differs (He std sqrt(2/8) = 0.5 vs 1). The cost appears as fan-in grows: the first-step digits loss is `29.37` vs He `2.41`, on MNIST (fan-in 784) `109.9` vs `2.39`, because with std 1 the pre-activation variance grows ~ n_in and the softmax saturates (confidently wrong). 1-epoch digits accuracy at `lr=0.1`: random `78.33%` vs He `79.17%`; MNIST: `88.00%` vs `93.76%`.
3. **He keeps the signal scale and is the most reliable.** Var(W) = 2/n_in compensates for ReLU zeroing half of the inputs, so activations keep roughly constant variance layer to layer. He gives the lowest XOR curve (`0.0236` at epoch 100, `20/20`), the lowest initial loss on digits/MNIST, and passes G4 (`92.50%` at `lr=0.5`; `79.17%` at `lr=0.1` - 45 steps are not enough at the small rate, so the 1-epoch criterion depends on lr as well as init).
4. **Depth makes the difference explode** (`xor_report.md` §5, linear layers, width 16, 20 seeds): ‖dL/dW1‖ with std 1.0 grows `6.17e+01 -> 2.34e+12` from 2 to 20 layers, while the mission's Xavier keeps `1.54e+01 -> 8.51e+00`. This is the vanishing/exploding-gradient mechanism the mission asks to explain.

## 5. Training verification summary (gates)

| Gate | Criterion (mission text) | Measured | Verdict |
| --- | --- | --- | --- |
| G1 | Gradient check, all layers rel. err `< 1e-7` (`eps=1e-5`) | max `2.169e-08` over 15 modules; eps sweep `1e-05`: `7.278e-11`; float64 `1.54e-10` vs float32 `3.74e-05` | **PASS** |
| G2 | Zero init: no loss decrease after 50 epochs | `0.6931 -> 0.6931 -> 0.6931`, `0/20` | **PASS** |
| G3 | He init XOR: loss `< 0.1` or acc `>= 95%` within 100 epochs | `2-8-1` `lr=1.0`: `20/20` seeds, mean `0.0236` (smaller `2-4-1` `lr=0.5`: `7/20`) | **PASS** |
| G4 | MNIST (small) 1 epoch `>= 80%` | load_digits He `lr=0.5`: `92.50%`; original MNIST He: `93.76%` | **PASS** |

## 6. Other figures and sub-reports

- `figures/fig1_gradcheck_eps_dtype.png` - eps U-curve, float64 vs float32, per-module gradcheck
- `figures/fig2_xor_init_comparison.png` - XOR 4-init curves (same ReLU net), 20-seed rates, depth audit
- `figures/fig3_optimizer_and_activations.png` - SGD vs Adam, bonus activations
- `figures/fig4_digits_training_and_regularization.png` - digits init x lr, bonus Dropout/L2
- [`verification_report.md`](verification_report.md) · [`gradcheck_report.md`](gradcheck_report.md) · [`xor_report.md`](xor_report.md) · [`digits_report.md`](digits_report.md) · [`mnist_report.md`](mnist_report.md)
- Hand derivations: [`docs/hand_derivations.md`](../docs/hand_derivations.md)
