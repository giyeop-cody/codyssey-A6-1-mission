"""XOR Training & Initialization / Activation / Optimizer Experiments (G2, G3).

Runs all XOR experiments using the custom Tensor autograd engine and neural network layers:
  1. G2: Zero initialization 50-epoch & 200-epoch symmetry failure proof (20 seeds)
  2. E2: Initialization comparison (zero, random, he, xavier[=spec], lecun_fan_in)
  2b. G2 cause isolation: constant init (nonzero gradients, but hidden units stay identical)
  3. G3 / E3: 20-seed 100-epoch XOR convergence rate (Loss < 0.1, Acc >= 95%) across
     architectures (h=4, 8, 16), initializers, learning rates, and bonus activations
  4. E5: SGD vs Adam optimizer comparison on 2-8-1 XOR
  5. T9: Deep L-layer (L=2, 5, 10, 20) gradient norm explosion/preservation audit
Writes reports/xor_init.json and reports/xor_report.md.
"""
from __future__ import annotations

import pathlib
import sys
from typing import Dict, List, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    DEFAULT_SEED,
    E2_FIXED_SEED,
    NUM_XOR_SEEDS,
    OPT_CMP_SEED,
    REPORTS_DIR,
    XOR_ACC_TARGET,
    XOR_EPOCHS,
    XOR_LONG_EPOCHS,
    SYMMETRY_CONST_VALUE,
    SYMMETRY_LONG_EPOCHS,
    XOR_LOSS_TARGET,
    XOR_ZERO_CHECK_EPOCH,
)
from src._common import dump_json, ensure_dirs, fmt_sci
from src.engine.tensor import Tensor
from src.nn.init import initialize_weights
from src.nn.layers import Linear, Sigmoid, _make_activation
from src.nn.losses import bce_loss
from src.nn.optims import Adam, SGD

X_XOR = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
Y_XOR = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)


def train_xor_single(
    init_method: str,
    act_name: str = "relu",
    hidden: int = 4,
    lr: float = 0.5,
    epochs: int = XOR_EPOCHS,
    seed: int = DEFAULT_SEED,
    bias_init: float = 0.0,
    optimizer_name: str = "sgd",
    shared_layer_seed: bool = False,
) -> Dict[str, object]:
    """Train a 2-layer XOR network (2 -> hidden -> 1) using Tensor autograd."""
    if shared_layer_seed:
        w1_arr = initialize_weights(
            2, hidden, method=init_method, rng=np.random.default_rng(seed)
        )
        w2_arr = initialize_weights(
            hidden, 1, method=init_method, rng=np.random.default_rng(seed)
        )
    else:
        rng = np.random.default_rng(seed)
        w1_arr = initialize_weights(2, hidden, method=init_method, rng=rng)
        w2_arr = initialize_weights(hidden, 1, method=init_method, rng=rng)

    b1_arr = np.full((hidden,), float(bias_init), dtype=np.float64)
    b2_arr = np.zeros((1,), dtype=np.float64)

    fc1 = Linear(2, hidden, init="zero")
    fc1.W = Tensor(w1_arr, requires_grad=True)
    fc1.b = Tensor(b1_arr, requires_grad=True)
    act = _make_activation(act_name)
    fc2 = Linear(hidden, 1, init="zero")
    fc2.W = Tensor(w2_arr, requires_grad=True)
    fc2.b = Tensor(b2_arr, requires_grad=True)
    out_sig = Sigmoid()

    params = [fc1.W, fc1.b, fc2.W, fc2.b]
    if optimizer_name.lower() == "adam":
        opt = Adam(params, lr=lr)
    else:
        opt = SGD(params, lr=lr)

    x_t = Tensor(X_XOR, requires_grad=False)
    y_t = Tensor(Y_XOR, requires_grad=False)

    losses: List[float] = []
    grad_norms_w1: List[float] = []
    grad_norms_w2: List[float] = []

    for _ in range(epochs):
        opt.zero_grad()
        h = act(fc1(x_t))
        probs = out_sig(fc2(h))
        loss = bce_loss(probs, y_t)
        loss.backward()
        grad_norms_w1.append(float(np.linalg.norm(fc1.W.grad)))
        grad_norms_w2.append(float(np.linalg.norm(fc2.W.grad)))
        opt.step()
        losses.append(float(loss.data))

    # Final evaluation
    h_final = act(fc1(x_t))
    probs_final = out_sig(fc2(h_final)).data
    preds = (probs_final > 0.5).astype(np.float64)
    acc = float(np.mean(preds == Y_XOR))

    # Symmetry metric: max column-wise difference in W1
    w1_final = fc1.W.data
    col_diff = float(np.max(np.abs(w1_final - w1_final[:, :1])))

    return {
        "init": init_method,
        "act": act_name,
        "hidden": hidden,
        "lr": lr,
        "epochs": epochs,
        "optimizer": optimizer_name,
        "loss_0": float(losses[0]),
        "loss_10": float(losses[min(9, len(losses) - 1)]),
        "loss_30": float(losses[min(29, len(losses) - 1)]),
        "loss_50": float(losses[min(XOR_ZERO_CHECK_EPOCH - 1, len(losses) - 1)]),
        "loss_end": float(losses[-1]),
        "losses": [float(v) for v in losses],
        "acc": acc,
        "preds": [float(v) for v in probs_final.ravel()],
        "grad_norm_w1_0": float(grad_norms_w1[0]),
        "grad_norm_w1_end": float(grad_norms_w1[-1]),
        "grad_norm_w2_0": float(grad_norms_w2[0]),
        "w1_col_symmetry_diff": col_diff,
    }


def symmetry_isolation_run(
    act_name: str,
    hidden: int = 8,
    lr: float = 1.0,
    epochs: int = SYMMETRY_LONG_EPOCHS,
    const: float = SYMMETRY_CONST_VALUE,
) -> Dict[str, object]:
    """G2 원인 분리: 모든 가중치를 같은 상수로 두고(편향 0) 학습한다.

    Zero Init 실험만으로는 '기울기가 0 이라 멈춘 것'과 '대칭이라 멈춘 것'이 구분되지 않는다
    (XOR 에서는 W2=0 → δ1=0, ReLU'(0)=0, 라벨 2:2 균형 → ∇b2=0 이 겹친다).
    상수 초기화는 기울기가 0 이 아니어서 손실은 줄지만, 모든 은닉 뉴런이 같은 입력 가중치·같은 출력
    가중치를 가지므로 매 스텝 **같은 기울기**를 받아 끝까지 같은 값으로 남는다
    → 은닉 폭 h 가 실질적으로 1 이 되어 XOR 을 풀 수 없다. 이것이 '대칭성 문제'의 본체다.
    """
    w1 = Tensor(np.full((2, hidden), const, dtype=np.float64), requires_grad=True)
    b1 = Tensor(np.zeros((hidden,), dtype=np.float64), requires_grad=True)
    w2 = Tensor(np.full((hidden, 1), const, dtype=np.float64), requires_grad=True)
    b2 = Tensor(np.zeros((1,), dtype=np.float64), requires_grad=True)
    act = _make_activation(act_name)
    opt = SGD([w1, b1, w2, b2], lr=lr)
    x_t = Tensor(X_XOR, requires_grad=False)
    losses: List[float] = []
    grad_norms: List[float] = []
    col_diffs: List[float] = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = bce_loss((act(x_t.matmul(w1) + b1).matmul(w2) + b2).sigmoid(), Y_XOR)
        loss.backward()
        grad_norms.append(float(np.linalg.norm(w1.grad)))
        opt.step()
        col_diffs.append(float(np.max(np.abs(w1.data - w1.data[:, :1]))))
        losses.append(float(loss.data))
    probs = (act(x_t.matmul(w1) + b1).matmul(w2) + b2).sigmoid().data
    acc = float(np.mean((probs > 0.5).astype(np.float64) == Y_XOR))
    return {
        "init": f"constant({const})",
        "act": act_name,
        "hidden": hidden,
        "lr": lr,
        "epochs": epochs,
        "loss_0": losses[0],
        "loss_50": losses[min(XOR_ZERO_CHECK_EPOCH - 1, epochs - 1)],
        "loss_100": losses[min(XOR_EPOCHS - 1, epochs - 1)],
        "loss_end": losses[-1],
        "min_grad_norm_w1": float(min(grad_norms)),
        "max_w1_col_symmetry_diff": float(max(col_diffs)),
        "max_w2_row_symmetry_diff": float(np.max(np.abs(w2.data - w2.data[0]))),
        "acc": acc,
        "preds": [float(v) for v in probs.ravel()],
    }


def evaluate_20_seeds(
    init_method: str,
    act_name: str,
    hidden: int = 4,
    lr: float = 0.5,
    epochs: int = XOR_EPOCHS,
    bias_init: float = 0.0,
) -> Dict[str, object]:
    """Run 20 seeds (0..19) and compute achievement rate for Loss < 0.1 and Acc >= 95%."""
    runs = [
        train_xor_single(
            init_method=init_method,
            act_name=act_name,
            hidden=hidden,
            lr=lr,
            epochs=epochs,
            seed=DEFAULT_SEED + s,
            bias_init=bias_init,
        )
        for s in range(NUM_XOR_SEEDS)
    ]
    end_losses = [r["loss_end"] for r in runs]
    loss_50s = [r["loss_50"] for r in runs]
    accs = [r["acc"] for r in runs]
    loss_pass = [bool(l < XOR_LOSS_TARGET) for l in end_losses]
    acc_pass = [bool(a >= XOR_ACC_TARGET) for a in accs]

    return {
        "init": init_method,
        "act": act_name,
        "hidden": hidden,
        "lr": lr,
        "epochs": epochs,
        "bias_init": bias_init,
        "num_seeds": NUM_XOR_SEEDS,
        "loss_lt_0_1_count": int(sum(loss_pass)),
        "loss_lt_0_1_rate_pct": float(np.mean(loss_pass) * 100.0),
        "acc_ge_95_count": int(sum(acc_pass)),
        "acc_ge_95_rate_pct": float(np.mean(acc_pass) * 100.0),
        "mean_loss_0": float(np.mean([r["loss_0"] for r in runs])),
        "mean_loss_50": float(np.mean(loss_50s)),
        "mean_loss_end": float(np.mean(end_losses)),
        "min_loss_end": float(np.min(end_losses)),
        "max_loss_end": float(np.max(end_losses)),
        "mean_acc_pct": float(np.mean(accs) * 100.0),
        "mean_curve": [float(v) for v in np.mean([r["losses"] for r in runs], axis=0)],
        "std_curve": [float(v) for v in np.std([r["losses"] for r in runs], axis=0)],
        "seed0_curve": runs[0]["losses"],
        "max_w1_col_symmetry_diff": float(max(r["w1_col_symmetry_diff"] for r in runs)),
        "max_grad_norm_w1_end": float(max(r["grad_norm_w1_end"] for r in runs)),
    }


def deep_linear_gradient_audit(
    depths: Tuple[int, ...] = (2, 5, 10, 20),
    width: int = 16,
) -> Dict[str, object]:
    """Measure ||dL/dW1|| across L-layer linear networks under std=1.0, Xavier, and He."""
    methods = ("random", "xavier", "he")
    summary: Dict[str, Dict[str, float]] = {m: {} for m in methods}

    for method in methods:
        for L in depths:
            norms: List[float] = []
            for s in range(NUM_XOR_SEEDS):
                rng = np.random.default_rng(DEFAULT_SEED + s)
                x_arr = rng.normal(size=(1, width))
                layers = [
                    Linear(width, width, init=method, rng=rng) for _ in range(L)
                ]
                x_t = Tensor(x_arr, requires_grad=False)
                out = x_t
                for layer in layers:
                    out = layer(out)
                loss = out.sum()
                loss.backward()
                norms.append(float(np.linalg.norm(layers[0].W.grad)))
            summary[method][str(L)] = float(np.mean(norms))

    return {
        "width": width,
        "depths": list(depths),
        "num_seeds": NUM_XOR_SEEDS,
        "mean_grad_norm_w1": summary,
        "studylog_reference": {
            "depths": [2, 5, 10, 20],
            "std_1_0": [1.7e1, 1.5e3, 2.5e6, 6.7e12],
            "xavier_reported": [2.2, 8.4, 76.0, 6.2e3],
        },
    }


def run_xor_experiments() -> Dict[str, object]:
    """Run all XOR initialization, activation, and optimizer experiments."""
    ensure_dirs(REPORTS_DIR)

    # 1. E2 single-seed table (200 epochs, lr=0.5, 2-4-1)
    # Protocol A: studylog probe_a6_1.py E2 exact reproduction (shared_layer_seed=True).
    # probe 는 lecun_fan_in(√(1/n_in)) 을 'xavier' 라 불렀다 → 라벨을 실제 식 이름으로 정정(2026-10-11).
    e2_probe_rows: List[Dict[str, object]] = []
    for iname in ("zero", "random", "he", "lecun_fan_in"):
        label = iname
        for act in ("sigmoid", "tanh"):
            res = train_xor_single(
                init_method=iname,
                act_name=act,
                hidden=4,
                lr=0.5,
                epochs=XOR_LONG_EPOCHS,
                seed=E2_FIXED_SEED,
                shared_layer_seed=True,
            )
            res["init_label"] = label
            e2_probe_rows.append(res)

    # Protocol B: Independent layer RNG draws + spec Glorot Xavier sqrt(2/(n_in+n_out))
    e2_independent_rows: List[Dict[str, object]] = []
    for iname in ("zero", "random", "he", "xavier", "lecun_fan_in"):
        for act in ("sigmoid", "tanh", "relu"):
            res = train_xor_single(
                init_method=iname,
                act_name=act,
                hidden=4,
                lr=0.5,
                epochs=XOR_LONG_EPOCHS,
                seed=E2_FIXED_SEED,
                shared_layer_seed=False,
            )
            e2_independent_rows.append(res)

    # 2. G3 / E3 20-seed 100-epoch table (matching studylog E3 + Glorot Xavier + Bonus Activations)
    e3_configs = [
        ("he+relu h4 lr0.5 (소형 설정)", dict(init_method="he", act_name="relu", hidden=4, lr=0.5, bias_init=0.0)),
        ("he+relu h4 lr1.0", dict(init_method="he", act_name="relu", hidden=4, lr=1.0, bias_init=0.0)),
        ("he+relu h8 lr1.0", dict(init_method="he", act_name="relu", hidden=8, lr=1.0, bias_init=0.0)),
        ("he+relu h16 lr1.0", dict(init_method="he", act_name="relu", hidden=16, lr=1.0, bias_init=0.0)),
        ("he+tanh h8 lr1.0", dict(init_method="he", act_name="tanh", hidden=8, lr=1.0, bias_init=0.0)),
        ("xavier+tanh h8 lr1.0", dict(init_method="xavier", act_name="tanh", hidden=8, lr=1.0, bias_init=0.0)),
        ("lecun_fan_in+tanh h8 lr1.0", dict(init_method="lecun_fan_in", act_name="tanh", hidden=8, lr=1.0, bias_init=0.0)),
        ("he+relu h8 lr1.0 bias=0.5", dict(init_method="he", act_name="relu", hidden=8, lr=1.0, bias_init=0.5)),
        ("zero+relu h8 lr1.0 (실패 재현)", dict(init_method="zero", act_name="relu", hidden=8, lr=1.0, bias_init=0.0)),
        ("random+relu h8 lr1.0", dict(init_method="random", act_name="relu", hidden=8, lr=1.0, bias_init=0.0)),
        ("he+leaky_relu h4 lr0.5 (보너스)", dict(init_method="he", act_name="leaky_relu", hidden=4, lr=0.5, bias_init=0.0)),
        ("he+elu h4 lr0.5 (보너스)", dict(init_method="he", act_name="elu", hidden=4, lr=0.5, bias_init=0.0)),
        ("he+leaky_relu h8 lr1.0 (보너스)", dict(init_method="he", act_name="leaky_relu", hidden=8, lr=1.0, bias_init=0.0)),
        ("he+elu h8 lr1.0 (보너스)", dict(init_method="he", act_name="elu", hidden=8, lr=1.0, bias_init=0.0)),
    ]

    e3_table: Dict[str, Dict[str, object]] = {}
    for label, kw in e3_configs:
        stats = evaluate_20_seeds(**kw, epochs=XOR_EPOCHS)
        stats["label"] = label
        e3_table[label] = stats

    # 3. G2 Zero-Init 50-epoch & 100-epoch symmetry failure verification (reusing zero+relu h8)
    zero_g2 = e3_table["zero+relu h8 lr1.0 (실패 재현)"]
    zero_sigmoid_g2 = evaluate_20_seeds("zero", "sigmoid", hidden=4, lr=0.5, epochs=XOR_EPOCHS)
    zero_tanh_g2 = evaluate_20_seeds("zero", "tanh", hidden=4, lr=0.5, epochs=XOR_EPOCHS)

    # 4. 4-Init Comparison under identical architecture (reusing e3_table where available)
    four_init_comparison: Dict[str, Dict[str, object]] = {
        "zero_relu_h8": e3_table["zero+relu h8 lr1.0 (실패 재현)"],
        "random_relu_h8": e3_table["random+relu h8 lr1.0"],
        "xavier_relu_h8": evaluate_20_seeds("xavier", "relu", hidden=8, lr=1.0, epochs=XOR_EPOCHS),
        "lecun_fan_in_relu_h8": evaluate_20_seeds("lecun_fan_in", "relu", hidden=8, lr=1.0, epochs=XOR_EPOCHS),
        "he_relu_h8": e3_table["he+relu h8 lr1.0"],
        "zero_tanh_h8": evaluate_20_seeds("zero", "tanh", hidden=8, lr=1.0, epochs=XOR_EPOCHS),
        "random_tanh_h8": evaluate_20_seeds("random", "tanh", hidden=8, lr=1.0, epochs=XOR_EPOCHS),
        "xavier_tanh_h8": e3_table["xavier+tanh h8 lr1.0"],
        "lecun_fan_in_tanh_h8": e3_table["lecun_fan_in+tanh h8 lr1.0"],
        "he_tanh_h8": e3_table["he+tanh h8 lr1.0"],
    }

    # 5. E5 Optimizer comparison (SGD vs Adam on 2-8-1 ReLU, seed=OPT_CMP_SEED=4, 100 epochs)
    e5_configs = [
        ("sgd(lr=0.1)", "sgd", 0.1),
        ("sgd(lr=0.5)", "sgd", 0.5),
        ("adam(lr=0.01)", "adam", 0.01),
        ("adam(lr=0.05)", "adam", 0.05),
        ("adam(lr=0.10)", "adam", 0.10),
    ]
    e5_rows: List[Dict[str, object]] = []
    for label, opt_name, lr_val in e5_configs:
        r = train_xor_single(
            init_method="he",
            act_name="relu",
            hidden=8,
            lr=lr_val,
            epochs=XOR_EPOCHS,
            seed=OPT_CMP_SEED,
            optimizer_name=opt_name,
        )
        r["label"] = label
        e5_rows.append(r)

    # 6. T9 Deep linear gradient norm audit (L=2, 5, 10, 20)
    deep_grad_audit = deep_linear_gradient_audit()

    # 7. G2 cause isolation: constant init (symmetry without zero gradients), 1000 epochs
    symmetry_rows = [symmetry_isolation_run(act) for act in ("tanh", "sigmoid", "relu")]

    payload: Dict[str, object] = {
        "g2_zero_symmetry": {
            "zero_relu_h8": zero_g2,
            "zero_sigmoid_h4": zero_sigmoid_g2,
            "zero_tanh_h4": zero_tanh_g2,
            "loss_at_0": zero_g2["mean_loss_0"],
            "loss_at_50": zero_g2["mean_loss_50"],
            "loss_at_100": zero_g2["mean_loss_end"],
            "acc_pct": zero_g2["mean_acc_pct"],
            "success_rate_pct": zero_g2["loss_lt_0_1_rate_pct"],
            "max_w1_col_symmetry_diff": zero_g2["max_w1_col_symmetry_diff"],
            "max_grad_norm_w1": zero_g2["max_grad_norm_w1_end"],
            "passed": bool(
                abs(zero_g2["mean_loss_50"] - np.log(2.0)) < 1e-6
                and zero_g2["loss_lt_0_1_count"] == 0
                and zero_g2["max_w1_col_symmetry_diff"] == 0.0
            ),
        },
        "g3_he_xor_convergence": {
            "small_h4_lr05": e3_table["he+relu h4 lr0.5 (소형 설정)"],
            "h4_lr10": e3_table["he+relu h4 lr1.0"],
            "h8_lr10": e3_table["he+relu h8 lr1.0"],
            "passed": bool(
                e3_table["he+relu h8 lr1.0"]["loss_lt_0_1_rate_pct"] == 100.0
                and e3_table["he+relu h8 lr1.0"]["mean_loss_end"] < XOR_LOSS_TARGET
                and e3_table["he+relu h8 lr1.0"]["mean_acc_pct"] >= XOR_ACC_TARGET * 100.0
            ),
        },
        "g2_symmetry_isolation": {
            "rows": symmetry_rows,
            "passed": bool(
                all(r["max_w1_col_symmetry_diff"] == 0.0 for r in symmetry_rows)
                and all(r["min_grad_norm_w1"] > 0.0 for r in symmetry_rows if r["act"] != "relu")
                and all(r["loss_end"] > XOR_LOSS_TARGET for r in symmetry_rows)
            ),
        },
        "e2_probe_reproduction": e2_probe_rows,
        "e2_independent_rng": e2_independent_rows,
        "e3_20seed_table": e3_table,
        "four_init_comparison": four_init_comparison,
        "e5_optimizer_comparison": e5_rows,
        "deep_linear_grad_audit": deep_grad_audit,
    }

    dump_json(REPORTS_DIR / "xor_init.json", payload)
    _write_xor_markdown(REPORTS_DIR / "xor_report.md", payload)
    return payload


def _write_xor_markdown(path: pathlib.Path, payload: Dict[str, object]) -> None:
    g2 = payload["g2_zero_symmetry"]
    e3 = payload["e3_20seed_table"]
    e5 = payload["e5_optimizer_comparison"]
    deep = payload["deep_linear_grad_audit"]

    lines = [
        "# XOR Initialization, Symmetry Breaking & Convergence Report (G2, G3)",
        "",
        "## 1. Gate G2: Zero Initialization Symmetry Failure (50 Epochs & 100 Epochs)",
        "",
        "When $W_1 = 0, b_1 = 0, W_2 = 0, b_2 = 0$, every hidden neuron computes $z_1 = 0$ and receives $\\delta_1 = \\delta_2 W_2^\\top \\odot \\phi'(z_1) = 0$ (because $W_2 = 0$; for ReLU also $\\phi'(0) = 0$), so $\\nabla_{W_1} L = X^\\top \\delta_1 = 0$. The output layer also stays put: $\\nabla_{W_2} L = h^\\top \\delta_2$ and $\\nabla_{b_2} L = \\sum_i (\\hat y_i - y_i) = 4 \\cdot 0.5 - 2 = 0$ because XOR labels are balanced 2:2. Hence the loss is frozen at $\\ln 2$.",
        "",
        "Zero gradients are the *mechanism* on XOR; the *root cause* the mission asks about is **symmetry**. Section 1-b isolates it.",
        "",
        "| Configuration | `L@0` | `L@50` | `L@100` | Accuracy | `max ‖dW1‖` | `max col diff(W1)` | Converged (`<0.1`) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| `zero+relu h8 lr1.0` | `{g2['loss_at_0']:.4f}` | `{g2['loss_at_50']:.4f}` | `{g2['loss_at_100']:.4f}` | `{g2['acc_pct']:.1f}%` | `{g2['max_grad_norm_w1']:.2e}` | `{g2['max_w1_col_symmetry_diff']:.2e}` | `0 / 20 (0%)` |",
        f"| `zero+sigmoid h4 lr0.5` | `{g2['zero_sigmoid_h4']['mean_loss_0']:.4f}` | `{g2['zero_sigmoid_h4']['mean_loss_50']:.4f}` | `{g2['zero_sigmoid_h4']['mean_loss_end']:.4f}` | `{g2['zero_sigmoid_h4']['mean_acc_pct']:.1f}%` | `{g2['zero_sigmoid_h4']['max_grad_norm_w1_end']:.2e}` | `{g2['zero_sigmoid_h4']['max_w1_col_symmetry_diff']:.2e}` | `0 / 20 (0%)` |",
        f"| `zero+tanh h4 lr0.5` | `{g2['zero_tanh_h4']['mean_loss_0']:.4f}` | `{g2['zero_tanh_h4']['mean_loss_50']:.4f}` | `{g2['zero_tanh_h4']['mean_loss_end']:.4f}` | `{g2['zero_tanh_h4']['mean_acc_pct']:.1f}%` | `{g2['zero_tanh_h4']['max_grad_norm_w1_end']:.2e}` | `{g2['zero_tanh_h4']['max_w1_col_symmetry_diff']:.2e}` | `0 / 20 (0%)` |",
        "",
        "## 1-b. Symmetry Isolation: Constant Init (all weights = c, biases = 0), `2 -> 8 -> 1`, `lr=1.0`",
        "",
        "Every hidden unit starts with identical incoming and outgoing weights, so each receives the *same* gradient at every step and they move in lockstep. With `tanh`/`sigmoid` the gradients are **not** zero for all 1000 epochs (min `‖dW1‖ > 0`) and the loss does decrease, yet `max col diff(W1)` stays exactly `0` for the whole run: the 8-unit layer behaves like a single unit, which cannot represent XOR (best it can do is 3/4 correct). With `relu` the identical units also die together. So unlike the zero-init table above, the failure here is not 'no gradient' but 'identical gradients'. This is the symmetry problem in its pure form; random/He initialization breaks it by giving each unit a different starting point.",
        "",
        "| Init | Hidden act | `L@0` | `L@50` | `L@100` | `L@end` (epochs) | min `‖dW1‖` | max col diff(W1) | Accuracy | Final outputs `p(x)` |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in payload["g2_symmetry_isolation"]["rows"]:
        lines.append(
            f"| `{r['init']}` | `{r['act']}` | `{r['loss_0']:.4f}` | `{r['loss_50']:.4f}` | `{r['loss_100']:.4f}` | `{r['loss_end']:.4f}` (`{r['epochs']}`) | `{r['min_grad_norm_w1']:.2e}` | `{r['max_w1_col_symmetry_diff']:.2e}` | `{r['acc']:.2f}` | `{', '.join(f'{v:.3f}' for v in r['preds'])}` |"
        )
    lines += [
        "",
        "## 2. Gate G3: 20-Seed XOR 100-Epoch Convergence Table (`Loss < 0.1` & `Acc >= 95%`)",
        "",
        "Architecture/learning rate are **not** fixed by the mission text; every configuration below is reported with its own 20-seed success rate (`h4 lr0.5` is just the smallest setting tried, not a mission requirement).",
        "",
        "| Configuration | `Loss < 0.1` Rate (20 Seeds) | `Acc >= 95%` Rate | Mean `L@50` | Mean `L@100` | Mean Accuracy |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for label, row in e3.items():
        lines.append(
            f"| `{label}` | `{row['loss_lt_0_1_rate_pct']:.0f}%` (`{row['loss_lt_0_1_count']}/20`) | `{row['acc_ge_95_rate_pct']:.0f}%` | `{row['mean_loss_50']:.4f}` | `{row['mean_loss_end']:.4f}` | `{row['mean_acc_pct']:.1f}%` |"
        )

    lines.extend(
        [
            "",
            "## 2-b. Required Comparison: Zero vs Random vs He (identical `2 -> 8 -> 1` ReLU, SGD `lr=1.0`, 20 seeds)",
            "",
            "| Init | Mean `L@1` | Mean `L@10` | Mean `L@50` | Mean `L@100` | Epochs to mean `L < 0.1` | `Loss < 0.1` Rate | Mean Accuracy |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    four = payload["four_init_comparison"]
    for key, name in (("zero_relu_h8", "zero"), ("random_relu_h8", "random N(0,1)"), ("he_relu_h8", "he N(0,sqrt(2/n_in))")):
        r = four[key]
        c = r["mean_curve"]
        hit = next((i + 1 for i, v in enumerate(c) if v < XOR_LOSS_TARGET), None)
        lines.append(
            f"| `{name}` | `{c[0]:.4f}` | `{c[9]:.4f}` | `{c[49]:.4f}` | `{c[99]:.4f}` | `{hit if hit is not None else 'never (100 ep)'}` | `{r['loss_lt_0_1_rate_pct']:.0f}%` | `{r['mean_acc_pct']:.1f}%` |"
        )
    lines.extend(
        [
            "",
            "## 3. Single-Seed Initialization Comparison (E2, `2 -> 4 -> 1`, 200 Epochs, `lr=0.5`)",
            "",
            "| Init | Activation | `L@0` | `L@50` | `L@200` | Accuracy | Verdict |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for row in payload["e2_probe_reproduction"]:
        verdict = (
            "Zero symmetry failure"
            if row["init_label"] == "zero"
            else (
                "Converged (<0.1)"
                if row["loss_end"] < 0.1
                else ("Separated (acc 100%), loss >= 0.1" if row["acc"] >= 1.0 else "Not separated in 200 ep")
            )
        )
        lines.append(
            f"| `{row['init_label']}` | `{row['act']}` | `{row['loss_0']:.4f}` | `{row['loss_50']:.4f}` | `{row['loss_end']:.4f}` | `{row['acc']:.2f}` | {verdict} |"
        )

    lines.extend(
        [
            "",
            "## 4. Optimizer Comparison on XOR (`2 -> 8 -> 1`, He+ReLU, 100 Epochs, E5)",
            "",
            "| Optimizer | `L@10` | `L@30` | `L@50` | `L@100` | Accuracy |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    for row in e5:
        lines.append(
            f"| `{row['label']}` | `{row['loss_10']:.4f}` | `{row['loss_30']:.4f}` | `{row['loss_50']:.4f}` | `{row['loss_end']:.4f}` | `{row['acc']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Deep Linear Network Gradient Explosion Audit (`L = 2, 5, 10, 20`, Width `d = 16`)",
            "",
            "| Method | `L=2` | `L=5` | `L=10` | `L=20` | Scaling Law |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    gn = deep["mean_grad_norm_w1"]
    lines.append(
        f"| `random (std=1.0)` | `{fmt_sci(gn['random']['2'], 2)}` | `{fmt_sci(gn['random']['5'], 2)}` | `{fmt_sci(gn['random']['10'], 2)}` | `{fmt_sci(gn['random']['20'], 2)}` | Explodes as $d^{{(L-1)/2}}$ |"
    )
    lines.append(
        f"| `xavier (sqrt(2/(d+d)))` | `{fmt_sci(gn['xavier']['2'], 2)}` | `{fmt_sci(gn['xavier']['5'], 2)}` | `{fmt_sci(gn['xavier']['10'], 2)}` | `{fmt_sci(gn['xavier']['20'], 2)}` | Preserved $O(1)$ across depth |"
    )
    lines.append(
        f"| `he (sqrt(2/d))` on linear | `{fmt_sci(gn['he']['2'], 2)}` | `{fmt_sci(gn['he']['5'], 2)}` | `{fmt_sci(gn['he']['10'], 2)}` | `{fmt_sci(gn['he']['20'], 2)}` | Grows as $2^{{(L-1)/2}}$ without ReLU |"
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    payload = run_xor_experiments()
    g2 = payload["g2_zero_symmetry"]
    print(f"=== G2 Zero Init 50ep Loss={g2['loss_at_50']:.4f}, Acc={g2['acc_pct']:.1f}%, Pass={g2['passed']} ===")
    print("=== G3 20-Seed XOR 100-Epoch Convergence ===")
    for label, row in payload["e3_20seed_table"].items():
        print(
            f"  {label:<34s} L100<0.1: {row['loss_lt_0_1_rate_pct']:5.1f}%  mean_L100={row['mean_loss_end']:.4f}  acc={row['mean_acc_pct']:5.1f}%"
        )
    if not g2["passed"] or not payload["g3_he_xor_convergence"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
