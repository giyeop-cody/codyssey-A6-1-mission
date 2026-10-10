"""1초 라이브 시연: Zero vs Random vs He 초기화 (평가 Q4 '실제로 시연').

    python3 examples/demo_zero_init.py

같은 2-8-1 ReLU 망, 같은 SGD lr=1.0, 같은 시드 — 초기화만 다르다.
Zero 는 ‖dW1‖ = 0 이라 100 에폭 내내 loss = ln 2 = 0.6931 에 멈춘다.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_SEED
from src import SGD, Linear, ReLU, Sequential, Sigmoid, Tensor, bce_loss


def main() -> None:
    x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = Tensor([[0.0], [1.0], [1.0], [0.0]])
    for init in ("zero", "random", "he"):
        rng = np.random.default_rng(DEFAULT_SEED)
        model = Sequential([Linear(2, 8, init=init, rng=rng), ReLU(), Linear(8, 1, init=init, rng=rng), Sigmoid()])
        opt = SGD(model.parameters(), lr=1.0)
        for epoch in range(1, 101):
            opt.zero_grad()
            loss = bce_loss(model(x), y)
            loss.backward()
            if epoch in (1, 50, 100):
                w1 = model.layers[0].W
                col_diff = float(np.max(np.abs(w1.data - w1.data[:, :1])))
                print(f"{init:6s} epoch {epoch:3d}  loss={float(loss.data):.4f}  ‖dW1‖={np.linalg.norm(w1.grad):.2e}  "
                      f"max col diff(W1)={col_diff:.2e}")
            opt.step()


if __name__ == "__main__":
    main()
