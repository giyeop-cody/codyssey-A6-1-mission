"""신경망 레이어 모듈 (미션 요구 §4-3 및 보너스 §5-1, §5-2).

구현 목록:
  - 필수 레이어: Linear, ReLU, Sigmoid, Softmax
  - 보너스 레이어: Dropout (Inverted Dropout), Tanh, LeakyReLU, ELU
  - 컨테이너: Layer (ABC), Sequential, MLP
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

import numpy as np

from config import DEFAULT_SEED
from src.engine.tensor import Tensor
from src.nn.init import initialize_weights


class Layer(ABC):
    """모든 레이어의 추상 기본 클래스."""

    def __init__(self) -> None:
        self.training: bool = True

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def parameters(self) -> list[Tensor]:
        return []

    def params(self) -> list[Tensor]:
        return self.parameters()

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> "Layer":
        self.training = bool(mode)
        return self

    def eval(self) -> "Layer":
        return self.train(False)


class Linear(Layer):
    """선형 계층: Y = X @ W + b (브로드캐스팅으로 b 가 배치 차원에 더해진다)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: str = "he",
        bias_init: float = 0.0,
        rng: np.random.Generator | None = None,
        dtype: np.dtype | type = np.float64,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.init = init
        w_data = initialize_weights(self.in_features, self.out_features, method=init, rng=rng, dtype=dtype)
        b_data = np.full((self.out_features,), float(bias_init), dtype=dtype)
        self.W = Tensor(w_data, requires_grad=True, dtype=dtype)
        self.b = Tensor(b_data, requires_grad=True, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return x.matmul(self.W) + self.b

    def parameters(self) -> list[Tensor]:
        return [self.W, self.b]

    def __repr__(self) -> str:
        return f"Linear(in={self.in_features}, out={self.out_features}, init={self.init!r})"


class ReLU(Layer):
    """ReLU 활성화 레이어: max(0, x)."""

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self) -> str:
        return "ReLU()"


class Sigmoid(Layer):
    """Sigmoid 활성화 레이어: 1 / (1 + exp(-x))."""

    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

    def __repr__(self) -> str:
        return "Sigmoid()"


class Softmax(Layer):
    """Softmax 활성화 레이어 (수치 안정화 + 단독 야코비안 역전파 지원)."""

    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(axis=self.axis)

    def __repr__(self) -> str:
        return f"Softmax(axis={self.axis})"


class Tanh(Layer):
    """보너스 §5-2: Tanh 활성화 레이어."""

    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()

    def __repr__(self) -> str:
        return "Tanh()"


class LeakyReLU(Layer):
    """보너스 §5-2: LeakyReLU 활성화 레이어 (죽은 ReLU 완화)."""

    def __init__(self, alpha: float = 0.01) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def forward(self, x: Tensor) -> Tensor:
        return x.leaky_relu(alpha=self.alpha)

    def __repr__(self) -> str:
        return f"LeakyReLU(alpha={self.alpha})"


class ELU(Layer):
    """보너스 §5-2: ELU 활성화 레이어."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def forward(self, x: Tensor) -> Tensor:
        return x.elu(alpha=self.alpha)

    def __repr__(self) -> str:
        return f"ELU(alpha={self.alpha})"


class Dropout(Layer):
    """보너스 §5-1: Inverted Dropout 레이어.

    - 학습 모드(`self.training=True`):
      각 뉴런을 확률 `(1 - p)` 로 유지하고 `1 / (1 - p)` 배 스케일링한다:
        out = x * mask / (1 - p)
      역전파에서도 동일한 `mask / (1 - p)` 가 곱해진다.
    - 평가 모드(`self.training=False`):
      항등 연산 `out = x` (학습 시 이미 기댓값 보정을 했으므로 테스트 시 추가 스케일링 불필요).
    """

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None) -> None:
        super().__init__()
        if not (0.0 <= p < 1.0):
            raise ValueError(f"Dropout 확률 p 는 [0, 1) 범위여야 한다: {p}")
        self.p = float(p)
        self.rng = rng if rng is not None else np.random.default_rng(DEFAULT_SEED)
        self.last_mask: np.ndarray | None = None

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            self.last_mask = np.ones_like(x.data, dtype=x.data.dtype)
            return x
        keep_prob = 1.0 - self.p
        mask = (self.rng.random(x.data.shape) < keep_prob).astype(x.data.dtype) / keep_prob
        self.last_mask = mask
        out = Tensor(
            x.data * mask,
            (x,),
            op="dropout",
            requires_grad=x.requires_grad,
            dtype=x.data.dtype,
        )

        def _backward() -> None:
            if x.requires_grad:
                x.grad += out.grad * mask

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return f"Dropout(p={self.p}, training={self.training})"


class Sequential(Layer):
    """여러 Layer 를 순차 연결하는 컨테이너."""

    def __init__(self, layers: Iterable[Layer]) -> None:
        super().__init__()
        self.layers: list[Layer] = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        out = x
        for layer in self.layers:
            out = layer(out)
        return out

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def train(self, mode: bool = True) -> "Sequential":
        super().train(mode)
        for layer in self.layers:
            layer.train(mode)
        return self

    def parameter_shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        info: list[tuple[str, tuple[int, ...]]] = []
        for idx, layer in enumerate(self.layers):
            if isinstance(layer, Linear):
                info.append((f"layer_{idx}.W", layer.W.shape))
                info.append((f"layer_{idx}.b", layer.b.shape))
        return info


def _make_activation(name: str) -> Layer:
    key = name.lower().strip()
    if key == "relu":
        return ReLU()
    if key == "sigmoid":
        return Sigmoid()
    if key == "softmax":
        return Softmax(axis=-1)
    if key == "tanh":
        return Tanh()
    if key == "leaky_relu":
        return LeakyReLU(alpha=0.01)
    if key == "elu":
        return ELU(alpha=1.0)
    raise ValueError(f"알 수 없는 활성화 함수: {name!r}")


class MLP(Sequential):
    """다층 퍼셉트론(MLP) 빌더."""

    def __init__(
        self,
        dims: Iterable[int],
        hidden_activation: str = "relu",
        output_activation: str | None = None,
        init: str = "he",
        bias_init: float = 0.0,
        dropout_p: float = 0.0,
        rng: np.random.Generator | None = None,
        dtype: np.dtype | type = np.float64,
    ) -> None:
        dim_list = list(dims)
        if len(dim_list) < 2:
            raise ValueError("MLP 차원 리스트는 최소 입력·출력 2개 이상이어야 한다")
        gen = rng if rng is not None else np.random.default_rng(DEFAULT_SEED)
        layers: list[Layer] = []
        for i in range(len(dim_list) - 1):
            is_last = i == len(dim_list) - 2
            layers.append(
                Linear(
                    dim_list[i],
                    dim_list[i + 1],
                    init=init,
                    bias_init=bias_init if not is_last else 0.0,
                    rng=gen,
                    dtype=dtype,
                )
            )
            if not is_last:
                layers.append(_make_activation(hidden_activation))
                if dropout_p > 0.0:
                    layers.append(Dropout(p=dropout_p, rng=gen))
            elif output_activation is not None:
                layers.append(_make_activation(output_activation))
        super().__init__(layers)
