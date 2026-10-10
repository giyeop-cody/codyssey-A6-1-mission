"""NumPy 기반 동적 계산 그래프 Tensor 및 AutoGrad 엔진 (미션 요구 §4-1).

필수 속성 (a6-1-description.md L60):
  - data      : 순전파 수치 데이터 (np.ndarray, 기본 float64)
  - grad      : 역전파 누적 기울기 (np.ndarray, data 와 동일 shape·dtype)
  - _backward : 생성 연산의 연쇄 법칙(Chain Rule) 전파 클로저

구현 연산:
  - 사칙연산: +, -, *, / (단항 -, 스칼라/텐서 혼합, 다차원 브로드캐스팅 역합산 포함)
  - 행렬 곱 : matmul / @
  - 축소·변형: sum, mean, reshape, transpose / T
  - 비선형·활성화: relu, sigmoid, softmax(단독 야코비안 역전파), tanh, leaky_relu, elu, exp, log, pow
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np


def unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """브로드캐스팅으로 확장된 상류 기울기 `grad` 를 원래 텐서 모양 `target_shape` 로 합산(축소)한다.

    다변수 연쇄 법칙:
      순전파에서 원소 하나가 여러 위치로 복제(브로드캐스트)되었다면,
      역전파에서 그 원소가 받는 기울기는 복제된 모든 경로의 기울기 합(sum)이다.

    처리 순서:
      1. 스칼라(`target_shape == ()`)이면 전체 합을 반환.
      2. 앞에 덧붙은 차원(`grad.ndim > len(target_shape)`)을 `axis=0` 으로 반복 합산.
      3. 크기가 1이었는데 늘어난 축(`target_shape[i] == 1` 이고 `grad.shape[i] > 1`)을 `keepdims=True` 로 합산.
    """
    g = np.asarray(grad)
    if target_shape == ():
        return np.asarray(g.sum(), dtype=g.dtype)
    while g.ndim > len(target_shape):
        g = g.sum(axis=0)
    for axis, dim in enumerate(target_shape):
        if dim == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g.reshape(target_shape)


def _NOOP_BACKWARD() -> None:
    return None


def topological_sort(root: "Tensor") -> list["Tensor"]:
    """루트 노드(`loss`)에서 시작해 DFS 후위 순회로 위상정렬 리스트를 반환한다."""
    topo: list[Tensor] = []
    seen: set[Tensor] = set()

    def _visit(node: Tensor) -> None:
        if node in seen:
            return
        seen.add(node)
        for child in node._prev:
            _visit(child)
        topo.append(node)

    _visit(root)
    return topo


class Tensor:
    """동적 계산 그래프 노드 및 자동 미분 텐서."""

    __hash__ = object.__hash__

    def __init__(
        self,
        data: np.ndarray | list | float | int,
        _children: Iterable["Tensor"] = (),
        op: str = "",
        requires_grad: bool = True,
        dtype: np.dtype | type = np.float64,
    ) -> None:
        if isinstance(data, np.ndarray) and data.dtype == dtype:
            self.data = data
        else:
            self.data = np.asarray(data, dtype=dtype)
        self.grad: np.ndarray = np.zeros(self.data.shape, dtype=self.data.dtype)
        self._backward: Callable[[], None] = _NOOP_BACKWARD
        self._prev: tuple[Tensor, ...] = tuple(_children)
        self.op: str = op
        self.requires_grad: bool = requires_grad

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    def zero_grad(self) -> None:
        self.grad.fill(0.0)

    def _coerce(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        if isinstance(other, Tensor):
            return other
        return Tensor(other, requires_grad=False, dtype=self.data.dtype)

    # ── 기본 사칙연산 (+, -, *, /) ────────────────────────────────────────────
    def __add__(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        o = self._coerce(other)
        out = Tensor(
            self.data + o.data,
            (self, o),
            op="+",
            requires_grad=self.requires_grad or o.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += unbroadcast(out.grad, self.data.shape)
            if o.requires_grad:
                o.grad += unbroadcast(out.grad, o.data.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        return self.__add__(other)

    def __neg__(self) -> "Tensor":
        out = Tensor(-self.data, (self,), op="neg", requires_grad=self.requires_grad, dtype=self.data.dtype)

        def _backward() -> None:
            if self.requires_grad:
                self.grad += -out.grad

        out._backward = _backward
        return out

    def __sub__(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        o = self._coerce(other)
        out = Tensor(
            self.data - o.data,
            (self, o),
            op="-",
            requires_grad=self.requires_grad or o.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += unbroadcast(out.grad, self.data.shape)
            if o.requires_grad:
                o.grad += unbroadcast(-out.grad, o.data.shape)

        out._backward = _backward
        return out

    def __rsub__(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        return self._coerce(other).__sub__(self)

    def __mul__(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        o = self._coerce(other)
        out = Tensor(
            self.data * o.data,
            (self, o),
            op="*",
            requires_grad=self.requires_grad or o.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += unbroadcast(out.grad * o.data, self.data.shape)
            if o.requires_grad:
                o.grad += unbroadcast(out.grad * self.data, o.data.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        o = self._coerce(other)
        out = Tensor(
            self.data / o.data,
            (self, o),
            op="/",
            requires_grad=self.requires_grad or o.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += unbroadcast(out.grad / o.data, self.data.shape)
            if o.requires_grad:
                o.grad += unbroadcast(-out.grad * self.data / (o.data ** 2), o.data.shape)

        out._backward = _backward
        return out

    def __rtruediv__(self, other: "Tensor | np.ndarray | float | int") -> "Tensor":
        return self._coerce(other).__truediv__(self)

    def __pow__(self, power: float | int) -> "Tensor":
        assert isinstance(power, (int, float)), "지수(power)는 스칼라 실수/정수만 지원한다"
        out = Tensor(
            self.data ** power,
            (self,),
            op=f"**{power}",
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad * (power * (self.data ** (power - 1)))

        out._backward = _backward
        return out

    # ── 행렬 곱 (MatMul) ─────────────────────────────────────────────────────
    def matmul(self, other: "Tensor | np.ndarray") -> "Tensor":
        o = self._coerce(other)
        out = Tensor(
            self.data @ o.data,
            (self, o),
            op="@",
            requires_grad=self.requires_grad or o.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad @ np.swapaxes(o.data, -1, -2)
            if o.requires_grad:
                o.grad += np.swapaxes(self.data, -1, -2) @ out.grad

        out._backward = _backward
        return out

    def __matmul__(self, other: "Tensor | np.ndarray") -> "Tensor":
        return self.matmul(other)

    # ── 축소·변형 연산 (sum, mean, reshape, transpose) ────────────────────────
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            (self,),
            op="sum",
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if not self.requires_grad:
                return
            g = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else tuple(sorted(ax % self.data.ndim for ax in axis))
                for ax in axes:
                    g = np.expand_dims(g, axis=ax)
            self.grad += np.broadcast_to(g, self.data.shape)

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            count = self.data.size
        elif isinstance(axis, int):
            count = self.data.shape[axis]
        else:
            count = int(np.prod([self.data.shape[ax] for ax in axis]))
        return self.sum(axis=axis, keepdims=keepdims) / float(count)

    def reshape(self, *shape: int | tuple[int, ...]) -> "Tensor":
        target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        out = Tensor(
            self.data.reshape(target),
            (self,),
            op="reshape",
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    def transpose(self, axes: tuple[int, ...] | None = None) -> "Tensor":
        out = Tensor(
            np.transpose(self.data, axes=axes),
            (self,),
            op="transpose",
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if not self.requires_grad:
                return
            if axes is None:
                self.grad += np.transpose(out.grad)
            else:
                inv_axes = tuple(np.argsort(axes))
                self.grad += np.transpose(out.grad, axes=inv_axes)

        out._backward = _backward
        return out

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    # ── 지수·로그·활성화 함수 (ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU) ──
    def exp(self) -> "Tensor":
        ex = np.exp(self.data)
        out = Tensor(ex, (self,), op="exp", requires_grad=self.requires_grad, dtype=self.data.dtype)

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad * ex

        out._backward = _backward
        return out

    def log(self) -> "Tensor":
        out = Tensor(np.log(self.data), (self,), op="log", requires_grad=self.requires_grad, dtype=self.data.dtype)

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def relu(self) -> "Tensor":
        out = Tensor(
            np.maximum(self.data, 0.0),
            (self,),
            op="relu",
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad * (self.data > 0).astype(self.data.dtype)

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        s = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(s, (self,), op="sigmoid", requires_grad=self.requires_grad, dtype=self.data.dtype)

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad * s * (1.0 - s)

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> "Tensor":
        """수치 안정화(max 차감) Softmax 및 일반 야코비안(Jacobian-vector product) 역전파.

        수식:
          p_i = exp(z_i - max(z)) / Σ_k exp(z_k - max(z))
          ∂L/∂z_i = Σ_j (∂L/∂p_j) p_j (δ_ij - p_i) = p_i (∂L/∂p_i - Σ_j (∂L/∂p_j) p_j)
        """
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=axis, keepdims=True)
        out = Tensor(probs, (self,), op="softmax", requires_grad=self.requires_grad, dtype=self.data.dtype)

        def _backward() -> None:
            if self.requires_grad:
                dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
                self.grad += probs * (out.grad - dot)

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(t, (self,), op="tanh", requires_grad=self.requires_grad, dtype=self.data.dtype)

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad * (1.0 - t ** 2)

        out._backward = _backward
        return out

    def leaky_relu(self, alpha: float = 0.01) -> "Tensor":
        val = np.where(self.data > 0, self.data, alpha * self.data)
        out = Tensor(val, (self,), op="leaky_relu", requires_grad=self.requires_grad, dtype=self.data.dtype)

        def _backward() -> None:
            if self.requires_grad:
                slope = np.where(self.data > 0, 1.0, alpha).astype(self.data.dtype)
                self.grad += out.grad * slope

        out._backward = _backward
        return out

    def elu(self, alpha: float = 1.0) -> "Tensor":
        pos = self.data > 0
        exp_neg = np.exp(np.minimum(self.data, 0.0))
        val = np.where(pos, self.data, alpha * (exp_neg - 1.0))
        out = Tensor(val, (self,), op="elu", requires_grad=self.requires_grad, dtype=self.data.dtype)

        def _backward() -> None:
            if self.requires_grad:
                grad_local = np.where(pos, 1.0, alpha * exp_neg).astype(self.data.dtype)
                self.grad += out.grad * grad_local

        out._backward = _backward
        return out

    # ── 역전파 스케줄러 (Topological Sort + Chain Rule) ───────────────────────
    def backward(self, grad: np.ndarray | None = None) -> None:
        """위상정렬 역순으로 모든 조상 노드의 `_backward()` 클로저를 호출해 기울기를 전파한다."""
        topo = topological_sort(self)
        if grad is None:
            self.grad = np.ones_like(self.data, dtype=self.data.dtype)
        else:
            self.grad = np.asarray(grad, dtype=self.data.dtype)
        for node in reversed(topo):
            node._backward()

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape}, dtype={self.data.dtype}, op={self.op!r})"
