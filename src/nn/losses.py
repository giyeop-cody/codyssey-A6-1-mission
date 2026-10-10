"""손실 함수 모듈 — 계산 그래프 합성 방식 및 수치 안정화 손실."""
from __future__ import annotations

import numpy as np

from src.engine.tensor import Tensor


def mse_loss(pred: Tensor, target: Tensor | np.ndarray) -> Tensor:
    """평균제곱오차: mean((pred - target)^2)."""
    t = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False, dtype=pred.dtype)
    diff = pred - t
    return (diff * diff).mean()


def bce_loss(probs: Tensor, target: Tensor | np.ndarray, eps: float = 1e-12) -> Tensor:
    """이진 교차 엔트로피(Binary Cross-Entropy):

    probe_a6_1.py 와 동일한 수치 안정화 규약:
      L = -mean(y * log(p + eps) + (1 - y) * log(1 - p + eps))
    자동 미분 그래프의 기본 연산(+, -, *, log, mean)만으로 합성되어 역전파된다.
    """
    y = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False, dtype=probs.dtype)
    term1 = y * (probs + eps).log()
    term2 = (1.0 - y) * (1.0 - probs + eps).log()
    return -(term1 + term2).mean()


def _log_softmax(z: np.ndarray) -> np.ndarray:
    """log-sum-exp 안정화 log-softmax: (z - max z) - log Σ exp(z - max z). 어떤 로짓 크기에서도 -inf/NaN 없음."""
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    return z_shift - np.log(np.sum(np.exp(z_shift), axis=-1, keepdims=True))


def cross_entropy_loss(
    probs_or_logits: Tensor,
    target: Tensor | np.ndarray,
    eps: float = 1e-12,
    from_logits: bool | None = None,
) -> Tensor:
    """다중 클래스 교차 엔트로피(Categorical Cross-Entropy).

    수치 안정화 규약 (docs/hand_derivations.md §1-7):
      - 입력이 `Softmax` 결과(`probs_or_logits.op == "softmax"`)이고 부모 로짓 노드가 있으면,
        부모 로짓 z 로부터 log-sum-exp 로 log p = (z - max z) - log Σ exp(z - max z) 를 **정확히** 계산해
        순전파 손실 `-mean(sum_c y_c * log p_c)` 를 만들고,
        역전파는 수치 소실(`p / (p + eps) -> 0`)이 없는 해석적 결합 기울기 `∂L/∂z = (p - y) / N` 을 사용한다.
      - 입력이 일반 로짓 텐서(`from_logits=True` 또는 확률 분포가 아닌 텐서)이면 같은 log-sum-exp 경로를 쓴다.
      - 순전파와 역전파가 **같은 함수**를 미분하므로 gradcheck 가 성립한다.

    정정(2026-10-11): 이전 구현은 순전파를 `log(p + 1e-12)` 로 계산해 p < 1e-12 인 샘플의 손실을
    약 27.6 에서 잘라 보고했다(random 초기화 첫 배치: 보고 21.13 vs 실제 29.37). 기울기는 이전에도
    (p - y)/N 로 정확했으므로 정확도·학습 궤적은 바뀌지 않고, **보고되는 손실 값만** 바로잡혔다.
    `eps` 인자는 하위 호환을 위해 남겨 두며, 확률 텐서를 직접 받는 마지막 경로에서만 쓰인다.
    """
    num_classes = probs_or_logits.shape[-1]
    t_arr = target.data if isinstance(target, Tensor) else np.asarray(target)
    if t_arr.ndim == 1:
        oh = np.zeros((t_arr.shape[0], num_classes), dtype=probs_or_logits.dtype)
        oh[np.arange(t_arr.shape[0]), t_arr.astype(np.int64)] = 1.0
        y_arr = oh
    else:
        y_arr = t_arr.astype(probs_or_logits.dtype, copy=False)

    batch_size = float(probs_or_logits.shape[0])

    # Case 1: Input is the output Tensor of Softmax(logits)
    if probs_or_logits.op == "softmax" and len(probs_or_logits._prev) == 1:
        logits_node = next(iter(probs_or_logits._prev))
        p_arr = probs_or_logits.data
        log_p = _log_softmax(logits_node.data)
        loss_val = -np.sum(y_arr * log_p) / batch_size
        out = Tensor(
            np.asarray(loss_val, dtype=probs_or_logits.dtype),
            (logits_node,),
            op="softmax_cross_entropy",
            requires_grad=logits_node.requires_grad,
            dtype=probs_or_logits.dtype,
        )

        def _backward_fused() -> None:
            if logits_node.requires_grad:
                logits_node.grad += out.grad * ((p_arr - y_arr) / batch_size)

        out._backward = _backward_fused
        return out

    # Determine whether input is raw logits or standalone probability tensor
    if from_logits is None:
        is_prob = (
            np.all(probs_or_logits.data >= 0.0)
            and np.all(probs_or_logits.data <= 1.0)
            and np.allclose(probs_or_logits.data.sum(axis=-1), 1.0, atol=1e-5)
        )
        use_logits = not is_prob
    else:
        use_logits = bool(from_logits)

    if use_logits:
        z = probs_or_logits.data
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        exp_z = np.exp(z_shift)
        p_arr = exp_z / np.sum(exp_z, axis=-1, keepdims=True)
        log_p = _log_softmax(z)
        loss_val = -np.sum(y_arr * log_p) / batch_size
        out = Tensor(
            np.asarray(loss_val, dtype=probs_or_logits.dtype),
            (probs_or_logits,),
            op="cross_entropy_logits",
            requires_grad=probs_or_logits.requires_grad,
            dtype=probs_or_logits.dtype,
        )

        def _backward_logits() -> None:
            if probs_or_logits.requires_grad:
                probs_or_logits.grad += out.grad * ((p_arr - y_arr) / batch_size)

        out._backward = _backward_logits
        return out

    y_t = Tensor(y_arr, requires_grad=False, dtype=probs_or_logits.dtype)
    return -(y_t * (probs_or_logits + eps).log()).sum() / batch_size


class MSELoss:
    """평균제곱오차 클래스 래퍼."""

    def __call__(self, pred: Tensor, target: Tensor | np.ndarray) -> Tensor:
        return mse_loss(pred, target)


class BCELoss:
    """이진 교차 엔트로피 클래스 래퍼."""

    def __init__(self, eps: float = 1e-12) -> None:
        self.eps = eps

    def __call__(self, probs: Tensor, target: Tensor | np.ndarray) -> Tensor:
        return bce_loss(probs, target, eps=self.eps)


class CrossEntropyLoss:
    """다중 클래스 교차 엔트로피 클래스 래퍼."""

    def __init__(self, eps: float = 1e-12, from_logits: bool | None = None) -> None:
        self.eps = eps
        self.from_logits = from_logits

    def __call__(self, probs_or_logits: Tensor, target: Tensor | np.ndarray) -> Tensor:
        return cross_entropy_loss(
            probs_or_logits,
            target,
            eps=self.eps,
            from_logits=self.from_logits,
        )
