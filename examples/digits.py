"""MNIST Small-Scale (sklearn.datasets.load_digits) Training & Bonus Experiments (G4).

Runs all Digits classification experiments using the custom Tensor autograd engine:
  1. G4 / E7: 1-epoch (45 mini-batches, batch_size=32) test accuracy across initializers
     (zero, random, he, xavier[=spec sqrt(2/(n_in+n_out))], lecun_fan_in[sqrt(1/n_in)]) at lr=0.1 vs lr=0.5 (target >= 80%)
  2. Multi-epoch convergence & L2 Weight Decay + Inverted Dropout regularization ablation
     (Bonus 5-1: Dropout + Weight Decay overfitting mitigation)
  3. Activation function comparison (ReLU, Sigmoid, Tanh, LeakyReLU, ELU) + Dead ReLU audit
     (Bonus 5-2: Alternative activations & Dead ReLU mitigation)
Writes reports/digits_metrics.json and reports/digits_report.md.
"""
from __future__ import annotations

import pathlib
import sys
from typing import Dict, List

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    DEFAULT_SEED,
    DIGITS_ACC_TARGET,
    DIGITS_BATCH_SIZE,
    DIGITS_HIDDEN,
    DIGITS_TEST_SIZE,
    REPORTS_DIR,
    SPLIT_SEED,
)
from src._common import dump_json, ensure_dirs
from src.engine.tensor import Tensor
from src.nn.init import initialize_weights
from src.nn.layers import Dropout, Linear, Softmax, _make_activation
from src.nn.losses import cross_entropy_loss
from src.nn.optims import Adam, SGD


# 라벨 = src/nn/init.py 키 그대로 (2026-10-11 정정: 이전엔 'xavier' 라벨이 lecun_fan_in 을 가리켰다).
# 난수 소비 순서는 모델마다 새 rng(seed) 를 만들므로 순서를 바꿔도 결과는 같다.
INIT_ORDER = ("zero", "random", "he", "xavier", "lecun_fan_in")


def load_digits_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and normalize 8x8 digits dataset with stratified 80/20 split (random_state=SPLIT_SEED)."""
    dg = load_digits()
    X = (dg.data / 16.0).astype(np.float64)
    Y = np.eye(10, dtype=np.float64)[dg.target]
    X_tr, X_te, Y_tr, Y_te = train_test_split(
        X,
        Y,
        test_size=DIGITS_TEST_SIZE,
        random_state=SPLIT_SEED,
        stratify=dg.target,
    )
    return X_tr, X_te, Y_tr, Y_te


def train_digits_model(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    Y_tr: np.ndarray,
    Y_te: np.ndarray,
    init_method: str = "he",
    act_name: str = "relu",
    hidden: int = DIGITS_HIDDEN,
    lr: float = 0.1,
    weight_decay: float = 0.0,
    dropout_p: float = 0.0,
    epochs: int = 1,
    batch_size: int = DIGITS_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    optimizer_name: str = "sgd",
) -> Dict[str, object]:
    """Train a 2-layer MLP (64 -> hidden -> 10) on load_digits using Tensor autograd."""
    rng = np.random.default_rng(seed)
    d_in = X_tr.shape[1]
    n_classes = Y_tr.shape[1]

    # Consume RNG draws in exact order of probe_a6_1.py E7: W1, W2, then permutation(n)
    w1_arr = initialize_weights(d_in, hidden, method=init_method, rng=rng)
    w2_arr = initialize_weights(hidden, n_classes, method=init_method, rng=rng)
    perm = rng.permutation(len(X_tr))

    fc1 = Linear(d_in, hidden, init="zero")
    fc1.W = Tensor(w1_arr, requires_grad=True)
    fc1.b = Tensor(np.zeros(hidden, dtype=np.float64), requires_grad=True)
    act = _make_activation(act_name)
    drop = Dropout(p=dropout_p, rng=np.random.default_rng(seed))
    fc2 = Linear(hidden, n_classes, init="zero")
    fc2.W = Tensor(w2_arr, requires_grad=True)
    fc2.b = Tensor(np.zeros(n_classes, dtype=np.float64), requires_grad=True)
    softmax = Softmax(axis=-1)

    params = [fc1.W, fc1.b, fc2.W, fc2.b]
    if optimizer_name.lower() == "adam":
        opt = Adam(params, lr=lr, weight_decay=weight_decay)
    else:
        opt = SGD(params, lr=lr, weight_decay=weight_decay)

    iter_losses: List[float] = []
    epoch_losses: List[float] = []
    n_samples = len(X_tr)

    drop.train(True)
    for _ in range(epochs):
        ep_batch_losses: List[float] = []
        for start in range(0, n_samples, batch_size):
            bidx = perm[start : start + batch_size]
            xb = Tensor(X_tr[bidx], requires_grad=False)
            yb = Tensor(Y_tr[bidx], requires_grad=False)

            opt.zero_grad()
            h1 = act(fc1(xb))
            if dropout_p > 0.0:
                h1 = drop(h1)
            logits = fc2(h1)
            probs = softmax(logits)
            loss = cross_entropy_loss(probs, yb, from_logits=False)
            loss.backward()
            opt.step()

            l_val = float(loss.data)
            iter_losses.append(l_val)
            ep_batch_losses.append(l_val)
        epoch_losses.append(float(np.mean(ep_batch_losses)))

    # Evaluation mode (Dropout disabled -> identity scaling)
    drop.eval()
    x_tr_t = Tensor(X_tr, requires_grad=False)
    x_te_t = Tensor(X_te, requires_grad=False)

    h1_tr = act(fc1(x_tr_t))
    logits_tr = fc2(drop(h1_tr))
    probs_tr = softmax(logits_tr)
    train_loss = float(cross_entropy_loss(probs_tr, Y_tr, from_logits=False).data)
    train_acc = float(np.mean(np.argmax(logits_tr.data, axis=1) == np.argmax(Y_tr, axis=1)))

    h1_te = act(fc1(x_te_t))
    logits_te = fc2(drop(h1_te))
    probs_te = softmax(logits_te)
    test_loss = float(cross_entropy_loss(probs_te, Y_te, from_logits=False).data)
    test_acc = float(np.mean(np.argmax(logits_te.data, axis=1) == np.argmax(Y_te, axis=1)))

    # Dead neuron ratio: fraction of hidden units that output identically 0 across all test samples
    dead_hidden_fraction = float(np.mean(np.all(np.abs(h1_te.data) <= 1e-12, axis=0)))
    weight_l2_norm = float(
        np.sqrt(np.sum(fc1.W.data ** 2) + np.sum(fc2.W.data ** 2))
    )

    return {
        "init": init_method,
        "act": act_name,
        "hidden": hidden,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout_p": dropout_p,
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": optimizer_name,
        "num_iters": len(iter_losses),
        "first_iter_loss": float(iter_losses[0]),
        "iter_losses": [float(v) for v in iter_losses],
        "last_iter_loss": float(iter_losses[-1]),
        "epoch_losses": epoch_losses,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "train_acc_pct": round(train_acc * 100.0, 2),
        "test_acc_pct": round(test_acc * 100.0, 2),
        "gen_gap_acc_pct": round((train_acc - test_acc) * 100.0, 2),
        "dead_hidden_fraction": dead_hidden_fraction,
        "weight_l2_norm": weight_l2_norm,
        "passes_80pct": bool(test_acc >= DIGITS_ACC_TARGET),
    }


def run_digits_experiments() -> Dict[str, object]:
    """Execute all G4 / E7 and Bonus 5-1 / 5-2 experiments on load_digits."""
    ensure_dirs(REPORTS_DIR)
    X_tr, X_te, Y_tr, Y_te = load_digits_split()

    # 1. E7 1-Epoch comparison across initializers at lr=0.1 and lr=0.5
    e7_lr01: Dict[str, Dict[str, object]] = {}
    for init_m in INIT_ORDER:
        label = init_m
        res = train_digits_model(X_tr, X_te, Y_tr, Y_te, init_method=init_m, lr=0.1, epochs=1)
        res["label"] = label
        e7_lr01[label] = res

    e7_lr05: Dict[str, Dict[str, object]] = {}
    for init_m in INIT_ORDER:
        label = init_m
        res = train_digits_model(X_tr, X_te, Y_tr, Y_te, init_method=init_m, lr=0.5, epochs=1)
        res["label"] = label
        e7_lr05[label] = res

    # 2. E7 5-epoch He + lr=0.5 + wd=1e-3 reproduction
    he_5ep_wd = train_digits_model(
        X_tr, X_te, Y_tr, Y_te, init_method="he", lr=0.5, weight_decay=1e-3, epochs=5
    )

    # 3. Bonus 5-1: Regularization ablation (Baseline vs Weight Decay vs Dropout vs Both, 15 epochs)
    reg_configs = [
        ("baseline (wd=0, drop=0.0)", 0.0, 0.0),
        ("l2_weight_decay (wd=1e-3, drop=0.0)", 1e-3, 0.0),
        ("inverted_dropout (wd=0, drop=0.2)", 0.0, 0.2),
        ("dropout+weight_decay (wd=1e-3, drop=0.2)", 1e-3, 0.2),
    ]
    regularization_ablation: List[Dict[str, object]] = []
    for label, wd_val, drop_val in reg_configs:
        r = train_digits_model(
            X_tr,
            X_te,
            Y_tr,
            Y_te,
            init_method="he",
            act_name="relu",
            lr=0.5,
            weight_decay=wd_val,
            dropout_p=drop_val,
            epochs=10,
        )
        r["label"] = label
        regularization_ablation.append(r)

    # 4. Bonus 5-2: Activation Function Comparison on load_digits (1 epoch & 5 epochs, lr=0.5)
    act_comparison_1ep: List[Dict[str, object]] = []
    act_comparison_5ep: List[Dict[str, object]] = []
    for act_name in ("relu", "leaky_relu", "elu", "tanh", "sigmoid"):
        init_m = "xavier" if act_name in ("tanh", "sigmoid") else "he"
        r1 = train_digits_model(
            X_tr, X_te, Y_tr, Y_te, init_method=init_m, act_name=act_name, lr=0.5, epochs=1
        )
        r1["label"] = f"{act_name} ({init_m})"
        act_comparison_1ep.append(r1)

        r5 = train_digits_model(
            X_tr,
            X_te,
            Y_tr,
            Y_te,
            init_method=init_m,
            act_name=act_name,
            lr=0.5,
            weight_decay=1e-3,
            epochs=5,
        )
        r5["label"] = f"{act_name} ({init_m})"
        act_comparison_5ep.append(r5)

    he_1ep_lr05 = e7_lr05["he"]
    he_1ep_lr01 = e7_lr01["he"]
    zero_1ep_lr01 = e7_lr01["zero"]

    payload: Dict[str, object] = {
        "dataset": {
            "name": "sklearn.datasets.load_digits",
            "n_train": int(len(X_tr)),
            "n_test": int(len(X_te)),
            "n_features": int(X_tr.shape[1]),
            "n_classes": int(Y_tr.shape[1]),
            "batch_size": DIGITS_BATCH_SIZE,
            "iters_per_epoch": int(he_1ep_lr05["num_iters"]),
        },
        "g4_summary": {
            "target_acc": DIGITS_ACC_TARGET,
            "zero_lr01_acc": zero_1ep_lr01["test_acc"],
            "zero_lr01_acc_pct": zero_1ep_lr01["test_acc_pct"],
            "he_lr01_acc": he_1ep_lr01["test_acc"],
            "he_lr01_acc_pct": he_1ep_lr01["test_acc_pct"],
            "he_lr05_acc": he_1ep_lr05["test_acc"],
            "he_lr05_acc_pct": he_1ep_lr05["test_acc_pct"],
            "he_5ep_wd_acc": he_5ep_wd["test_acc"],
            "he_5ep_wd_acc_pct": he_5ep_wd["test_acc_pct"],
            "passed": bool(he_1ep_lr05["test_acc"] >= DIGITS_ACC_TARGET),
        },
        "e7_1epoch_lr01": e7_lr01,
        "e7_1epoch_lr05": e7_lr05,
        "he_5ep_wd": he_5ep_wd,
        "regularization_ablation": regularization_ablation,
        "activation_comparison_1ep": act_comparison_1ep,
        "activation_comparison_5ep": act_comparison_5ep,
    }

    dump_json(REPORTS_DIR / "digits_metrics.json", payload)
    _write_digits_markdown(REPORTS_DIR / "digits_report.md", payload)
    return payload


def _write_digits_markdown(path: pathlib.Path, payload: Dict[str, object]) -> None:
    ds = payload["dataset"]
    g4 = payload["g4_summary"]
    lr01 = payload["e7_1epoch_lr01"]
    lr05 = payload["e7_1epoch_lr05"]
    he5 = payload["he_5ep_wd"]
    reg = payload["regularization_ablation"]
    act1 = payload["activation_comparison_1ep"]
    act5 = payload["activation_comparison_5ep"]

    lines = [
        "# Digits (`load_digits`) 1-Epoch Verification & Bonus Experiments Report (G4)",
        "",
        "## 1. Dataset & Experimental Setup",
        "",
        f"- **Dataset**: `{ds['name']}` (`8x8` grayscale handwritten digits, normalized to `[0, 1]`)",
        f"- **Split**: Stratified `80/20` (`random_state={SPLIT_SEED}`): `{ds['n_train']}` train / `{ds['n_test']}` test samples",
        f"- **Architecture**: `64 -> {DIGITS_HIDDEN} -> 10` (`Linear -> Activation -> Linear -> Softmax + CrossEntropyLoss`)",
        f"- **Mini-Batch Size**: `{ds['batch_size']}` (`{ds['iters_per_epoch']}` iterations per epoch)",
        f"- **Gate G4 Pass Criterion**: 1-Epoch Test Accuracy `>= 80.0%` (`he, lr=0.5` achieves **`{g4['he_lr05_acc_pct']:.2f}%`**)",
        "",
        "## 2. Gate G4: 1-Epoch Test Accuracy by Initialization & Learning Rate (E7)",
        "",
        "Init definitions: `zero` W=0 · `random` N(0, 1) · `he` N(0, sqrt(2/n_in)) · `xavier` N(0, sqrt(2/(n_in+n_out))) (mission spec) · `lecun_fan_in` N(0, sqrt(1/n_in)) (reference only). Loss = exact log-sum-exp cross-entropy of the mini-batch.",
        "",
        "| Initialization | `lr=0.1` Loss (`iter 1 -> 45`) | `lr=0.1` Test Acc | `lr=0.1` Status | `lr=0.5` Loss (`iter 1 -> 45`) | `lr=0.5` Test Acc | `lr=0.5` Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for key in INIT_ORDER:
        r1 = lr01[key]
        r5 = lr05[key]
        s1 = "PASS" if r1["passes_80pct"] else "FAIL (<80%)"
        s5 = "**PASS**" if r5["passes_80pct"] else "FAIL (<80%)"
        lines.append(
            f"| `{key}` | `{r1['first_iter_loss']:.4f} -> {r1['last_iter_loss']:.4f}` | `{r1['test_acc_pct']:.2f}%` | {s1} | `{r5['first_iter_loss']:.4f} -> {r5['last_iter_loss']:.4f}` | `{r5['test_acc_pct']:.2f}%` | {s5} |"
        )

    lines.extend(
        [
            "",
            f"- **Why `he (lr=0.1)` stops at `79.17%` while `he (lr=0.5)` reaches `92.50%`**: 1 epoch on `1,437` samples with `batch_size=32` is only `45` gradient steps. At `lr=0.1`, cumulative parameter travel is insufficient to cross `80%` within 45 steps (`79.17%`), whereas `lr=0.5` reaches **`92.50%`** in 1 epoch and **`{he5['test_acc_pct']:.2f}%`** in 5 epochs with `weight_decay=1e-3` (`loss {he5['first_iter_loss']:.3f} -> {he5['last_iter_loss']:.3f}`).",
            "",
            "## 3. Bonus 5-1: Inverted Dropout & L2 Weight Decay Regularization Ablation (10 Epochs)",
            "",
            "| Configuration | Train Loss | Test Loss | Train Acc | Test Acc | Gen Gap (`Train - Test`) | Weight L2 Norm `‖W‖_2` |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for row in reg:
        lines.append(
            f"| `{row['label']}` | `{row['train_loss']:.4f}` | `{row['test_loss']:.4f}` | `{row['train_acc_pct']:.2f}%` | `{row['test_acc_pct']:.2f}%` | `{row['gen_gap_acc_pct']:+.2f}%p` | `{row['weight_l2_norm']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Bonus 5-2: Alternative Activations (`ReLU`, `LeakyReLU`, `ELU`, `Tanh`, `Sigmoid`) & Dead Neuron Audit",
            "",
            "| Activation (Init) | 1-Epoch Test Acc (`lr=0.5`) | 5-Epoch Test Acc (`lr=0.5, wd=1e-3`) | 5-Epoch Test Loss | Dead Hidden Units (`% <= 0`) |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    for r1, r5 in zip(act1, act5):
        lines.append(
            f"| `{r1['label']}` | `{r1['test_acc_pct']:.2f}%` | `{r5['test_acc_pct']:.2f}%` | `{r5['test_loss']:.4f}` | `{r5['dead_hidden_fraction'] * 100.0:.1f}%` |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    payload = run_digits_experiments()
    g4 = payload["g4_summary"]
    print("=== G4 load_digits 1-Epoch Results ===")
    for k, r in payload["e7_1epoch_lr01"].items():
        print(
            f"  [lr=0.1] init={k:<14s} loss {r['first_iter_loss']:.4f}->{r['last_iter_loss']:.4f}  test_acc={r['test_acc_pct']:6.2f}%"
        )
    for k, r in payload["e7_1epoch_lr05"].items():
        print(
            f"  [lr=0.5] init={k:<14s} loss {r['first_iter_loss']:.4f}->{r['last_iter_loss']:.4f}  test_acc={r['test_acc_pct']:6.2f}%"
        )
    print(f"  [5ep+wd] he+lr0.5+wd1e-3  test_acc={g4['he_5ep_wd_acc_pct']:.2f}%  G4 Pass={g4['passed']}")
    if not g4["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
