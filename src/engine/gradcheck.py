"""Numerical gradient checking (centered finite differences) & diagnostic suites.

Implements:
  - Centered finite difference: (f(x + eps*e_i) - f(x - eps*e_i)) / (2 * eps)
  - Scale-invariant relative error: |a - n| / max(|a|, |n|, floor)
  - Layer-by-layer and end-to-end MLP gradient check suite (G1: rel_err <= 1e-7)
  - Epsilon sweep experiment (E1: 1e-3 .. 1e-8 truncation vs rounding U-curve)
  - Precision comparison (E4: float64 vs float32 catastrophic cancellation)
  - Intentional bug mutation detection suite (E0: 6 backward mutations caught — B1 by shape check, B2..B6 by gradcheck)
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple
import numpy as np

from config import (
    DEFAULT_EPS,
    DROPOUT_GRADCHECK_SEED,
    EPS_SWEEP,
    EPS_SWEEP_DTYPE,
    GRADCHECK_FLOOR,
    GRADCHECK_SEED,
    GRADCHECK_TOL,
    PROBE_RNG_SEED,
)
from src.engine.tensor import Tensor
from src.nn.layers import (
    Dropout,
    ELU,
    LeakyReLU,
    Linear,
    ReLU,
    Sigmoid,
    Softmax,
    Tanh,
)
from src.nn.losses import bce_loss, cross_entropy_loss, mse_loss


def numerical_gradient(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float = DEFAULT_EPS,
    preserve_dtype: bool = False,
) -> np.ndarray:
    """Compute centered finite-difference gradient (f(x+eps) - f(x-eps)) / (2*eps)."""
    target_dtype = x.dtype if preserve_dtype else np.float64
    x_work = x.astype(target_dtype, copy=True)
    grad = np.zeros_like(x_work, dtype=np.float64)
    step = target_dtype.type(eps) if preserve_dtype else float(eps)
    denom = 2.0 * float(step)

    it = np.nditer(x_work, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = x_work[idx].copy()
        x_work[idx] = orig + step
        fx_plus = float(f(x_work))
        x_work[idx] = orig - step
        fx_minus = float(f(x_work))
        x_work[idx] = orig
        grad[idx] = (fx_plus - fx_minus) / denom
        it.iternext()
    return grad


def relative_error(
    analytic: np.ndarray,
    numerical: np.ndarray,
    floor: float = GRADCHECK_FLOOR,
) -> float:
    """Compute max_i |a_i - n_i| / max(|a_i|, |n_i|, floor)."""
    a = np.asarray(analytic, dtype=np.float64)
    n = np.asarray(numerical, dtype=np.float64)
    if a.shape != n.shape:
        raise ValueError(f"Gradient shape mismatch: analytic {a.shape} vs numerical {n.shape}")
    denom = np.maximum(np.maximum(np.abs(a), np.abs(n)), floor)
    return float(np.max(np.abs(a - n) / denom))


def gradcheck_tensor(
    build_loss: Callable[[Sequence[Tensor]], Tensor],
    arrays: Sequence[np.ndarray],
    names: Sequence[str] | None = None,
    eps: float = DEFAULT_EPS,
    tol: float = GRADCHECK_TOL,
) -> Dict[str, object]:
    """Compare analytic Tensor.backward() gradients against centered finite differences."""
    tensors = [Tensor(a.astype(np.float64, copy=True), requires_grad=True) for a in arrays]
    loss = build_loss(tensors)
    loss.backward()

    if names is None:
        names = [f"input_{i}" for i in range(len(arrays))]

    details: Dict[str, Dict[str, object]] = {}
    max_err = 0.0
    for idx, (t, name) in enumerate(zip(tensors, names)):
        assert t.grad is not None, f"Analytic gradient for {name} is None"
        analytic = t.grad.copy()

        def scalar_fn(x_arr: np.ndarray, target_idx: int = idx) -> float:
            probe_tensors = []
            for j, orig_arr in enumerate(arrays):
                arr = x_arr if j == target_idx else orig_arr.astype(np.float64, copy=False)
                probe_tensors.append(Tensor(arr, requires_grad=False))
            out = build_loss(probe_tensors)
            return float(np.sum(out.data))

        num = numerical_gradient(scalar_fn, arrays[idx], eps=eps)
        err = relative_error(analytic, num)
        max_err = max(max_err, err)
        # Element with the largest relative error: its analytic / numerical values are what the
        # verification log prints ("Analytic: ..., Numerical: ..., Diff: ...", mission section 8).
        a64 = np.asarray(analytic, dtype=np.float64)
        n64 = np.asarray(num, dtype=np.float64)
        elem_err = np.abs(a64 - n64) / np.maximum(np.maximum(np.abs(a64), np.abs(n64)), GRADCHECK_FLOOR)
        worst = np.unravel_index(int(np.argmax(elem_err)), elem_err.shape) if elem_err.size else ()
        details[name] = {
            "shape": list(analytic.shape),
            "rel_error": err,
            "worst_index": [int(i) for i in worst],
            "worst_analytic": float(a64[worst]) if elem_err.size else 0.0,
            "worst_numerical": float(n64[worst]) if elem_err.size else 0.0,
            "max_abs_diff": float(np.max(np.abs(analytic - num))),
            "grad_norm": float(np.linalg.norm(analytic)),
            "passed": bool(err <= tol),
        }

    return {
        "max_rel_error": max_err,
        "tol": tol,
        "eps": eps,
        "passed": bool(max_err <= tol),
        "inputs": details,
    }


gradcheck_function = gradcheck_tensor


def layer_gradcheck_suite(
    eps: float = DEFAULT_EPS,
    tol: float = GRADCHECK_TOL,
) -> Dict[str, Dict[str, object]]:
    """Run analytic vs numerical gradient checks across all ops, layers, and losses."""
    rng = np.random.default_rng(GRADCHECK_SEED)
    results: Dict[str, Dict[str, object]] = {}

    # 1. Broadcast add + mul + sub: ((N, D) * (N, D) + (D,) - (N, 1))
    x_add = rng.normal(size=(4, 5))
    w_mul = rng.normal(size=(4, 5))
    b_add = rng.normal(size=(5,))
    c_sub = rng.normal(size=(4, 1))
    results["BroadcastAddMulSub"] = gradcheck_tensor(
        lambda ts: ((ts[0] * ts[1] + ts[2] - ts[3]) ** 2).mean(),
        [x_add, w_mul, b_add, c_sub],
        names=["x", "w", "b_1d", "c_col"],
        eps=eps,
        tol=tol,
    )

    # 2. MatMul
    a_mm = rng.normal(size=(4, 5))
    b_mm = rng.normal(size=(5, 3))
    w_proj = rng.normal(size=(4, 3))
    results["MatMul"] = gradcheck_tensor(
        lambda ts: ((ts[0].matmul(ts[1])) * Tensor(w_proj, requires_grad=False)).sum(),
        [a_mm, b_mm],
        names=["A", "B"],
        eps=eps,
        tol=tol,
    )

    # 3. Linear layer (x, W, b)
    x_lin = rng.normal(size=(4, 5))
    w_lin = rng.normal(size=(5, 3))
    b_lin = rng.normal(size=(3,))
    upstream_lin = rng.normal(size=(4, 3))

    def _lin_loss(ts: Sequence[Tensor]) -> Tensor:
        layer = Linear(5, 3, init="zero")
        layer.W = ts[1]
        layer.b = ts[2]
        return (layer(ts[0]) * Tensor(upstream_lin, requires_grad=False)).sum()

    results["Linear"] = gradcheck_tensor(
        _lin_loss,
        [x_lin, w_lin, b_lin],
        names=["x", "W", "b"],
        eps=eps,
        tol=tol,
    )

    # 4. ReLU (inputs bounded away from 0 to avoid kink within +-eps)
    x_relu = rng.normal(size=(4, 5))
    x_relu = np.where(np.abs(x_relu) < 0.05, 0.25, x_relu)
    up_act = rng.normal(size=(4, 5))
    results["ReLU"] = gradcheck_tensor(
        lambda ts: (ReLU()(ts[0]) * Tensor(up_act, requires_grad=False)).sum(),
        [x_relu],
        names=["x"],
        eps=eps,
        tol=tol,
    )

    # 5. Sigmoid
    x_sig = rng.normal(size=(4, 5))
    results["Sigmoid"] = gradcheck_tensor(
        lambda ts: (Sigmoid()(ts[0]) * Tensor(up_act, requires_grad=False)).sum(),
        [x_sig],
        names=["x"],
        eps=eps,
        tol=tol,
    )

    # 6. Tanh
    x_tanh = rng.normal(size=(4, 5))
    results["Tanh"] = gradcheck_tensor(
        lambda ts: (Tanh()(ts[0]) * Tensor(up_act, requires_grad=False)).sum(),
        [x_tanh],
        names=["x"],
        eps=eps,
        tol=tol,
    )

    # 7. LeakyReLU
    x_lrelu = x_relu.copy()
    results["LeakyReLU"] = gradcheck_tensor(
        lambda ts: (LeakyReLU(alpha=0.05)(ts[0]) * Tensor(up_act, requires_grad=False)).sum(),
        [x_lrelu],
        names=["x"],
        eps=eps,
        tol=tol,
    )

    # 8. ELU
    x_elu = x_relu.copy()
    results["ELU"] = gradcheck_tensor(
        lambda ts: (ELU(alpha=1.0)(ts[0]) * Tensor(up_act, requires_grad=False)).sum(),
        [x_elu],
        names=["x"],
        eps=eps,
        tol=tol,
    )

    # 9. Softmax (2D batch row-wise full Jacobian)
    x_sm = rng.normal(size=(4, 5))
    up_sm = rng.normal(size=(4, 5))
    results["Softmax"] = gradcheck_tensor(
        lambda ts: (Softmax(axis=-1)(ts[0]) * Tensor(up_sm, requires_grad=False)).sum(),
        [x_sm],
        names=["logits"],
        eps=eps,
        tol=tol,
    )

    # 10. Dropout (inverted dropout with deterministic RNG seed per forward call)
    x_drop = rng.normal(size=(4, 5))

    def _dropout_loss(ts: Sequence[Tensor]) -> Tensor:
        d_layer = Dropout(p=0.3, rng=np.random.default_rng(DROPOUT_GRADCHECK_SEED))
        d_layer.train()
        return (d_layer(ts[0]) * Tensor(up_act, requires_grad=False)).sum()

    results["Dropout"] = gradcheck_tensor(
        _dropout_loss,
        [x_drop],
        names=["x"],
        eps=eps,
        tol=tol,
    )

    # 11. MSELoss
    pred_mse = rng.normal(size=(4, 3))
    targ_mse = rng.normal(size=(4, 3))
    results["MSELoss"] = gradcheck_tensor(
        lambda ts: mse_loss(ts[0], targ_mse),
        [pred_mse],
        names=["pred"],
        eps=eps,
        tol=tol,
    )

    # 12. BCELoss (probabilities strictly inside (0.1, 0.9))
    pred_bce = rng.uniform(0.15, 0.85, size=(4, 2))
    targ_bce = rng.integers(0, 2, size=(4, 2)).astype(np.float64)
    results["BCELoss"] = gradcheck_tensor(
        lambda ts: bce_loss(ts[0], targ_bce),
        [pred_bce],
        names=["probs"],
        eps=eps,
        tol=tol,
    )

    # 13. CrossEntropyLoss (fused log-sum-exp + NLL)
    logits_ce = rng.normal(size=(5, 4))
    targets_ce = np.array([0, 2, 1, 3, 2], dtype=np.int64)
    results["CrossEntropyLoss"] = gradcheck_tensor(
        lambda ts: cross_entropy_loss(ts[0], targets_ce),
        [logits_ce],
        names=["logits"],
        eps=eps,
        tol=tol,
    )

    # 14. End-to-End 2-Layer MLP (Linear -> Tanh -> Linear -> CrossEntropyLoss)
    x_mlp = rng.normal(size=(4, 5))
    w1_mlp = rng.normal(size=(5, 6)) * np.sqrt(2.0 / 11.0)
    b1_mlp = rng.normal(size=(6,)) * 0.1
    w2_mlp = rng.normal(size=(6, 3)) * np.sqrt(2.0 / 9.0)
    b2_mlp = rng.normal(size=(3,)) * 0.1
    y_mlp = np.array([1, 0, 2, 1], dtype=np.int64)

    def _mlp_loss(ts: Sequence[Tensor]) -> Tensor:
        x_in, w1, b1, w2, b2 = ts
        h = (x_in.matmul(w1) + b1).tanh()
        logits = h.matmul(w2) + b2
        return cross_entropy_loss(logits, y_mlp)

    results["MLP_EndToEnd"] = gradcheck_tensor(
        _mlp_loss,
        [x_mlp, w1_mlp, b1_mlp, w2_mlp, b2_mlp],
        names=["X", "W1", "b1", "W2", "b2"],
        eps=eps,
        tol=tol,
    )

    # 15. Division (요구 4-1 의 '/' — 2026-10-11 감사에서 누락 발견 후 추가)
    #     분자 a (N, D) / 분모 b (D,) 브로드캐스트 + 스칼라 / 텐서(__rtruediv__) 를 함께 검사한다.
    #     분모 쪽 기울기 -g * a / b^2 와 브로드캐스트 역합산이 모두 수치미분과 맞아야 한다.
    #     분모는 0 근처에서 기울기가 폭주하므로 |b| ∈ [0.5, 1.5] 로 떨어뜨린다.
    #     (이 항목은 기존 1~14번의 난수 소비 순서를 바꾸지 않도록 맨 뒤에 둔다)
    a_div = rng.normal(size=(4, 5))
    b_div = rng.uniform(0.5, 1.5, size=(5,)) * rng.choice([-1.0, 1.0], size=(5,))
    d_div = rng.uniform(0.5, 1.5, size=(4, 1))
    up_div = rng.normal(size=(4, 5))
    results["Division"] = gradcheck_tensor(
        lambda ts: ((ts[0] / ts[1]) * Tensor(up_div, requires_grad=False)).sum()
        + (2.0 / ts[2]).sum(),
        [a_div, b_div, d_div],
        names=["numerator", "denominator_1d", "rdiv_col"],
        eps=eps,
        tol=tol,
    )

    return results


def global_relative_error(
    analytic: np.ndarray,
    numerical: np.ndarray,
    floor: float = GRADCHECK_FLOOR,
) -> float:
    """Compute max_i |a_i - n_i| / max(max|a|, max|n|, floor) matching probe_a6_1.py."""
    a = np.asarray(analytic, dtype=np.float64)
    n = np.asarray(numerical, dtype=np.float64)
    denom = max(float(np.abs(a).max()), float(np.abs(n).max()), floor)
    return float(np.abs(a - n).max() / denom)


def eps_sweep_experiment(
    eps_values: Tuple[float, ...] = EPS_SWEEP,
) -> Dict[str, object]:
    """Reproduce E1 epsilon sweep on L = sum(sigmoid(x @ W)^2) using Tensor autograd."""
    rng = np.random.default_rng(PROBE_RNG_SEED)
    W_arr = rng.normal(size=(3, 4)) * 0.5
    x_arr = rng.normal(size=(2, 3))

    t_w = Tensor(W_arr, requires_grad=True)
    t_x = Tensor(x_arr, requires_grad=True)
    z = t_x.matmul(t_w).sigmoid()
    loss = (z * z).sum()
    loss.backward()
    ana_w = t_w.grad.copy()
    ana_x = t_x.grad.copy()

    def _f_w(w_probe: np.ndarray) -> float:
        s = 1.0 / (1.0 + np.exp(-(x_arr @ w_probe)))
        return float((s * s).sum())

    def _f_x(x_probe: np.ndarray) -> float:
        s = 1.0 / (1.0 + np.exp(-(x_probe @ W_arr)))
        return float((s * s).sum())

    sweep_rows: List[Dict[str, object]] = []
    for eps in eps_values:
        num_w = numerical_gradient(_f_w, W_arr, eps=eps)
        num_x = numerical_gradient(_f_x, x_arr, eps=eps)
        rel_w = global_relative_error(ana_w, num_w)
        rel_x = global_relative_error(ana_x, num_x)
        elem_w = relative_error(ana_w, num_w)
        sweep_rows.append(
            {
                "eps": float(eps),
                "eps_label": f"{eps:.0e}",
                "rel_error": float(rel_w),
                "max_rel_error": float(rel_w),
                "elementwise_rel_error": float(elem_w),
                "x_rel_error": float(rel_x),
                "passes_1e7": bool(rel_w < GRADCHECK_TOL),
            }
        )

    best_row = min(sweep_rows, key=lambda r: r["rel_error"])
    return {
        "rows": sweep_rows,
        "best_eps": best_row["eps"],
        "best_rel_error": best_row["rel_error"],
    }


def dtype_precision_comparison(
    eps_values: Tuple[float, ...] = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6),
) -> Dict[str, object]:
    """Compare float64 vs float32 centered finite differences across step sizes (E4).

    Reports both:
      1. Sequential RNG protocol matching studylog probe_a6_1.py E4
         (float64 best 1.07e-10 @ 1e-5 vs float32 best 3.74e-05 @ 1e-2).
      2. Identical-input protocol (casting the exact same float64 arrays to float32).
    """
    rng = np.random.default_rng(PROBE_RNG_SEED)
    # Consume E1 draws: W (3, 4) and x (2, 3)
    _ = rng.normal(size=(3, 4))
    _ = rng.normal(size=(2, 3))

    def _eval_pair(W_raw: np.ndarray, x_raw: np.ndarray, dtype: np.dtype) -> Dict[str, float]:
        Wd = W_raw.astype(dtype)
        xd = x_raw.astype(dtype)
        t_x = Tensor(xd.astype(np.float64), requires_grad=False)
        t_w = Tensor(Wd.astype(np.float64), requires_grad=True)
        z = t_x.matmul(t_w).sigmoid()
        loss = (z * z).sum()
        loss.backward()
        # Analytic gradient in target dtype matching probe_a6_1.py E4
        sig = 1.0 / (1.0 + np.exp(-(xd @ Wd)))
        dLdW = xd.T @ (2.0 * (sig ** 2) * (1.0 - sig))

        errs: Dict[str, float] = {}
        for eps in eps_values:
            num = np.zeros_like(Wd, dtype=np.float64)
            for i in range(Wd.shape[0]):
                for j in range(Wd.shape[1]):
                    Wp = Wd.copy()
                    Wm = Wd.copy()
                    Wp[i, j] = Wd[i, j] + dtype.type(eps)
                    Wm[i, j] = Wd[i, j] - dtype.type(eps)
                    zp = 1.0 / (1.0 + np.exp(-(xd @ Wp)))
                    zm = 1.0 / (1.0 + np.exp(-(xd @ Wm)))
                    num[i, j] = (float((zp * zp).sum()) - float((zm * zm).sum())) / (2.0 * eps)
            errs[f"{eps:.0e}"] = global_relative_error(dLdW, num)
        return errs

    W_f64_raw = rng.normal(size=(3, 4)) * 0.5
    x_f64_raw = rng.normal(size=(2, 3))
    seq_f64 = _eval_pair(W_f64_raw, x_f64_raw, np.dtype(np.float64))

    W_f32_raw = rng.normal(size=(3, 4)) * 0.5
    x_f32_raw = rng.normal(size=(2, 3))
    seq_f32 = _eval_pair(W_f32_raw, x_f32_raw, np.dtype(np.float32))

    same_f32 = _eval_pair(W_f64_raw, x_f64_raw, np.dtype(np.float32))

    return {
        "eps_values": [float(e) for e in eps_values],
        "float64": seq_f64,
        "float32": seq_f32,
        "float32_same_input": same_f32,
        "float64_best_eps": min(seq_f64, key=seq_f64.get),
        "float64_best_rel_error": min(seq_f64.values()),
        "float32_best_eps": min(seq_f32, key=seq_f32.get),
        "float32_best_rel_error": min(seq_f32.values()),
        "float32_same_best_rel_error": min(same_f32.values()),
    }


def mutation_detection_suite(eps: float = DEFAULT_EPS) -> List[Dict[str, object]]:
    """Verify that the checking pipeline catches all 6 canonical backward implementation bugs (E0).

    B1 is caught by the shape contract (before any numerical comparison); B2..B6 by gradcheck.
    """
    rng = np.random.default_rng(PROBE_RNG_SEED)
    X = rng.normal(size=(4, 5))
    W = rng.normal(size=(5, 3))
    b = np.zeros(3, dtype=np.float64)
    Y = rng.normal(size=(4, 3))

    def f_mse(x_arr: np.ndarray, w_arr: np.ndarray, b_arr: np.ndarray) -> float:
        out = np.maximum(0.0, x_arr @ w_arr + b_arr)
        return float(np.mean((out - Y) ** 2))

    out = np.maximum(0.0, X @ W + b)
    dout = 2.0 * (out - Y) / Y.size
    dz = dout * ((X @ W + b) > 0)

    num_dW = numerical_gradient(lambda w_: f_mse(X, w_, b), W, eps=eps)
    num_db = numerical_gradient(lambda b_: f_mse(X, W, b_), b, eps=eps)

    records: List[Dict[str, object]] = []

    # Bug 1: Broadcast reduction without unbroadcast / keepdims mismatch
    db_keepdims = dz.sum(axis=0, keepdims=True)
    shape_mismatch = db_keepdims.shape != b.shape
    records.append(
        {
            "bug_id": "B1_bias_keepdims_shape_mismatch",
            "description": "db = dz.sum(axis=0, keepdims=True) leaves shape (1, 3) instead of (3,) (caught by shape check before any numerical comparison)",
            "caught": bool(shape_mismatch),
            "failure_mode": f"ShapeError: {db_keepdims.shape} != {b.shape} (crashes in-place += in Tensor.backward)",
            "rel_error": None,
        }
    )

    # Bug 2: dW sign flipped (-(X.T @ dz)).
    # 정정(2026-10-11): 이전 설명은 "Using W instead of X.T" 였지만, 그 식 (W @ dz.T).T 는 shape 가
    # (4, 5) 라 W (5, 3) 와 맞지 않아 매번 부호 반전 분기로 떨어졌다. 실제로 검사되던 것은 부호 반전이다.
    wrong_dW = -(X.T @ dz)
    err_b2 = relative_error(wrong_dW, num_dW)
    records.append(
        {
            "bug_id": "B2_dW_sign_flipped",
            "description": "dW backward has flipped sign: -(X.T @ dz) instead of X.T @ dz",
            "caught": bool(err_b2 > GRADCHECK_TOL),
            "failure_mode": "NumericalGradcheckFailure",
            "rel_error": err_b2,
        }
    )

    # Bug 3: ReLU sign inversion (< 0 instead of > 0)
    wrong_relu_dW = X.T @ (dout * ((X @ W + b) < 0))
    err_b3 = relative_error(wrong_relu_dW, num_dW)
    records.append(
        {
            "bug_id": "B3_relu_mask_inverted",
            "description": "ReLU backward uses (z < 0) instead of (z > 0)",
            "caught": bool(err_b3 > GRADCHECK_TOL),
            "failure_mode": "NumericalGradcheckFailure",
            "rel_error": err_b3,
        }
    )

    # Bug 4: Missing 1/N normalization in MSE backward
    wrong_scale_dW = X.T @ (2.0 * (out - Y) * ((X @ W + b) > 0))
    err_b4 = relative_error(wrong_scale_dW, num_dW)
    records.append(
        {
            "bug_id": "B4_mse_missing_1_over_N",
            "description": "MSE backward omits division by N=Y.size (off by 12x)",
            "caught": bool(err_b4 > GRADCHECK_TOL),
            "failure_mode": "NumericalGradcheckFailure",
            "rel_error": err_b4,
        }
    )

    # Bug 5: Softmax backward using diagonal s*(1-s)*g instead of s*(g - sum(g*s))
    z_sm = X[:, :3]
    w_sm = np.array([0.3, -0.7, 0.5], dtype=np.float64)

    def f_sm(z_arr: np.ndarray) -> float:
        e = np.exp(z_arr - z_arr.max(axis=-1, keepdims=True))
        s = e / e.sum(axis=-1, keepdims=True)
        return float(np.sum(s * w_sm))

    e = np.exp(z_sm - z_sm.max(axis=-1, keepdims=True))
    s = e / e.sum(axis=-1, keepdims=True)
    num_dz_sm = numerical_gradient(f_sm, z_sm, eps=eps)
    wrong_sm = s * (1.0 - s) * w_sm
    correct_sm = s * (w_sm - (w_sm * s).sum(axis=-1, keepdims=True))
    err_b5_wrong = relative_error(wrong_sm, num_dz_sm)
    err_b5_correct = relative_error(correct_sm, num_dz_sm)
    records.append(
        {
            "bug_id": "B5_softmax_diagonal_only",
            "description": "Softmax backward uses s*(1-s)*g, dropping off-diagonal -s_i*s_j*g_j terms",
            "caught": bool(err_b5_wrong > GRADCHECK_TOL and err_b5_correct <= GRADCHECK_TOL),
            "failure_mode": "NumericalGradcheckFailure",
            "rel_error": err_b5_wrong,
            "correct_rel_error": err_b5_correct,
        }
    )

    # Bug 6: '=' instead of '+=' in a backward closure (multi-use node overwrite).
    # 실제 Tensor 그래프에서 같은 텐서를 두 번 쓰는 L = sum(x * x) 를 만들고, 곱셈 역전파가
    # self.grad = ... 로 덮어쓰도록 한 변이 클로저를 붙인다. 올바른 값 2x 대신 x 가 남는다.
    x_ow = X[:, :3].copy()
    t_ow = Tensor(x_ow, requires_grad=True)
    out_ow = Tensor(x_ow * x_ow, (t_ow, t_ow), op="*")

    def _overwrite_backward() -> None:
        t_ow.grad = out_ow.grad * t_ow.data  # path 1 (self)
        t_ow.grad = out_ow.grad * t_ow.data  # path 2 (other) overwrites instead of accumulating

    out_ow._backward = _overwrite_backward
    loss_ow = out_ow.sum()
    loss_ow.backward()
    num_ow = numerical_gradient(lambda a: float(np.sum(a * a)), x_ow, eps=eps)
    err_b6 = relative_error(t_ow.grad, num_ow)
    t_ok = Tensor(x_ow, requires_grad=True)
    (t_ok * t_ok).sum().backward()
    err_b6_correct = relative_error(t_ok.grad, num_ow)
    records.append(
        {
            "bug_id": "B6_grad_overwrite_not_accumulate",
            "description": "Backward closure uses grad = ... instead of grad += ... for a node used twice (x * x gives x, not 2x)",
            "caught": bool(err_b6 > GRADCHECK_TOL and err_b6_correct <= GRADCHECK_TOL),
            "failure_mode": "NumericalGradcheckFailure",
            "rel_error": err_b6,
            "correct_rel_error": err_b6_correct,
        }
    )

    # Reference check: confirm correct dW and db pass <= 1e-7
    correct_dW = X.T @ dz
    correct_db = dz.sum(axis=0)
    records.append(
        {
            "bug_id": "REF_correct_linear_relu_mse",
            "description": "Reference correct dW = X.T @ dz and db = dz.sum(axis=0)",
            "caught": False,
            "failure_mode": "Pass",
            "rel_error": max(relative_error(correct_dW, num_dW), relative_error(correct_db, num_db)),
        }
    )
    return records
