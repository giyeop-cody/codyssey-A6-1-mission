# Digits (`load_digits`) 1-Epoch Verification & Bonus Experiments Report (G4)

## 1. Dataset & Experimental Setup

- **Dataset**: `sklearn.datasets.load_digits` (`8x8` grayscale handwritten digits, normalized to `[0, 1]`)
- **Split**: Stratified `80/20` (`random_state=42`): `1437` train / `360` test samples
- **Architecture**: `64 -> 64 -> 10` (`Linear -> Activation -> Linear -> Softmax + CrossEntropyLoss`)
- **Mini-Batch Size**: `32` (`45` iterations per epoch)
- **Gate G4 Pass Criterion**: 1-Epoch Test Accuracy `>= 80.0%` (`he, lr=0.5` achieves **`92.50%`**)

## 2. Gate G4: 1-Epoch Test Accuracy by Initialization & Learning Rate (E7)

Init definitions: `zero` W=0 · `random` N(0, 1) · `he` N(0, sqrt(2/n_in)) · `xavier` N(0, sqrt(2/(n_in+n_out))) (mission spec) · `lecun_fan_in` N(0, sqrt(1/n_in)) (reference only). Loss = exact log-sum-exp cross-entropy of the mini-batch.

| Initialization | `lr=0.1` Loss (`iter 1 -> 45`) | `lr=0.1` Test Acc | `lr=0.1` Status | `lr=0.5` Loss (`iter 1 -> 45`) | `lr=0.5` Test Acc | `lr=0.5` Status |
| --- | --- | --- | --- | --- | --- | --- |
| `zero` | `2.3026 -> 2.3045` | `10.28%` | FAIL (<80%) | `2.3026 -> 2.3092` | `10.28%` | FAIL (<80%) |
| `random` | `29.3696 -> 1.7339` | `78.33%` | FAIL (<80%) | `29.3696 -> 0.2662` | `85.28%` | **PASS** |
| `he` | `2.4119 -> 1.1119` | `79.17%` | FAIL (<80%) | `2.4119 -> 0.3484` | `92.50%` | **PASS** |
| `xavier` | `2.3274 -> 1.2848` | `77.50%` | FAIL (<80%) | `2.3274 -> 0.3877` | `91.94%` | **PASS** |
| `lecun_fan_in` | `2.3042 -> 1.4550` | `73.06%` | FAIL (<80%) | `2.3042 -> 0.4000` | `91.39%` | **PASS** |

- **Why `he (lr=0.1)` stops at `79.17%` while `he (lr=0.5)` reaches `92.50%`**: 1 epoch on `1,437` samples with `batch_size=32` is only `45` gradient steps. At `lr=0.1`, cumulative parameter travel is insufficient to cross `80%` within 45 steps (`79.17%`), whereas `lr=0.5` reaches **`92.50%`** in 1 epoch and **`97.22%`** in 5 epochs with `weight_decay=1e-3` (`loss 2.412 -> 0.119`).

## 3. Bonus 5-1: Inverted Dropout & L2 Weight Decay Regularization Ablation (10 Epochs)

| Configuration | Train Loss | Test Loss | Train Acc | Test Acc | Gen Gap (`Train - Test`) | Weight L2 Norm `‖W‖_2` |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline (wd=0, drop=0.0)` | `0.0418` | `0.0848` | `99.23%` | `97.50%` | `+1.73%p` | `17.53` |
| `l2_weight_decay (wd=1e-3, drop=0.0)` | `0.0608` | `0.0965` | `99.03%` | `97.50%` | `+1.53%p` | `15.19` |
| `inverted_dropout (wd=0, drop=0.2)` | `0.0510` | `0.0785` | `98.96%` | `97.78%` | `+1.18%p` | `18.01` |
| `dropout+weight_decay (wd=1e-3, drop=0.2)` | `0.0662` | `0.0892` | `98.75%` | `98.06%` | `+0.69%p` | `15.65` |

## 4. Bonus 5-2: Alternative Activations (`ReLU`, `LeakyReLU`, `ELU`, `Tanh`, `Sigmoid`) & Dead Neuron Audit

| Activation (Init) | 1-Epoch Test Acc (`lr=0.5`) | 5-Epoch Test Acc (`lr=0.5, wd=1e-3`) | 5-Epoch Test Loss | Dead Hidden Units (`% <= 0`) |
| --- | --- | --- | --- | --- |
| `relu (he)` | `92.50%` | `97.22%` | `0.1189` | `6.2%` |
| `leaky_relu (he)` | `92.50%` | `96.94%` | `0.1191` | `0.0%` |
| `elu (he)` | `92.50%` | `96.39%` | `0.1261` | `0.0%` |
| `tanh (xavier)` | `92.22%` | `96.67%` | `0.1318` | `0.0%` |
| `sigmoid (xavier)` | `62.22%` | `92.78%` | `0.3517` | `0.0%` |
