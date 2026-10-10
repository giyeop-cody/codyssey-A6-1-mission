"""최적화 알고리즘 모듈 (미션 요구 §4-4 및 보너스 §5-1).

구현 목록:
  - SGD  : 기본 확률적 경사하강법 + Momentum(선택) + L2 Regularization(Weight Decay, 보너스 §5-1)
  - Adam : 1·2차 모멘트 지수이동평균 + 초기 편향 보정(Bias Correction) + L2 Weight Decay
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

import numpy as np

from src.engine.tensor import Tensor


class Optimizer(ABC):
    """옵티마이저 추상 기본 클래스."""

    def __init__(self, params: Iterable[Tensor], lr: float = 0.01, weight_decay: float = 0.0) -> None:
        self.params: list[Tensor] = list(params)
        self.lr: float = float(lr)
        self.weight_decay: float = float(weight_decay)

    @abstractmethod
    def step(self) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class SGD(Optimizer):
    """Stochastic Gradient Descent (+ Momentum, + L2 Weight Decay).

    참고:
      보너스 §5-1의 L2 Regularization(Weight Decay)은 가중치 행렬(ndim >= 2)에 적용하는 것이
      표준이나, `apply_wd_to_bias=True` 옵션으로 전체 파라미터 적용도 지원한다.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.1,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        apply_wd_to_bias: bool = False,
    ) -> None:
        super().__init__(params=params, lr=lr, weight_decay=weight_decay)
        self.momentum: float = float(momentum)
        self.apply_wd_to_bias: bool = apply_wd_to_bias
        self.velocities: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for p in self.params:
            if not p.requires_grad:
                continue
            g = p.grad.copy()
            if self.weight_decay != 0.0 and (self.apply_wd_to_bias or p.ndim >= 2):
                g = g + self.weight_decay * p.data
            if self.momentum != 0.0:
                pid = id(p)
                v = self.velocities.get(pid, np.zeros_like(p.data))
                v = self.momentum * v + g
                self.velocities[pid] = v
                p.data = p.data - self.lr * v
            else:
                p.data = p.data - self.lr * g


class Adam(Optimizer):
    """Adam (Adaptive Moment Estimation) 옵티마이저.

    수식:
      m_t = β_1 m_{t-1} + (1 - β_1) g_t
      v_t = β_2 v_{t-1} + (1 - β_2) g_t^2
      m̂_t = m_t / (1 - β_1^t),   v̂_t = v_t / (1 - β_2^t)
      θ_t = θ_{t-1} - lr * m̂_t / (sqrt(v̂_t) + eps)
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        apply_wd_to_bias: bool = False,
    ) -> None:
        super().__init__(params=params, lr=lr, weight_decay=weight_decay)
        self.beta1: float = float(betas[0])
        self.beta2: float = float(betas[1])
        self.eps: float = float(eps)
        self.apply_wd_to_bias: bool = apply_wd_to_bias
        self.m: dict[int, np.ndarray] = {}
        self.v: dict[int, np.ndarray] = {}
        self.t: int = 0

    def step(self) -> None:
        self.t += 1
        b1_corr = 1.0 - (self.beta1 ** self.t)
        b2_corr = 1.0 - (self.beta2 ** self.t)
        for p in self.params:
            if not p.requires_grad:
                continue
            pid = id(p)
            g = p.grad.copy()
            if self.weight_decay != 0.0 and (self.apply_wd_to_bias or p.ndim >= 2):
                g = g + self.weight_decay * p.data
            m_prev = self.m.get(pid, np.zeros_like(p.data))
            v_prev = self.v.get(pid, np.zeros_like(p.data))
            m_cur = self.beta1 * m_prev + (1.0 - self.beta1) * g
            v_cur = self.beta2 * v_prev + (1.0 - self.beta2) * (g ** 2)
            self.m[pid] = m_cur
            self.v[pid] = v_cur
            m_hat = m_cur / b1_corr
            v_hat = v_cur / b2_corr
            p.data = p.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
