"""가중치 초기화 전략 모듈 (미션 요구 §4-3).

미션 원문 (a6-1-description.md L69–L74):
  - Zero Initialization   : 모든 가중치를 0으로 초기화
  - Random Initialization : 표준정규분포 N(0, 1)에서 샘플링
  - He Initialization     : N(0, √(2/n_in))에서 샘플링 (ReLU용)
  - Xavier Initialization : N(0, √(2/(n_in+n_out)))에서 샘플링 (Sigmoid/Tanh용)

비교·검증용 변형 (스터디로그 probe_a6_1.py 재현용):
  - lecun_fan_in          : N(0, √(1/n_in)) (LeCun normal — probe 에서 'xavier' 라벨로 잘못 부르던 식)
                            별칭 'lecun', 'xavier_fan_in'(하위 호환)

라벨 규칙(2026-10-11 정정): 리포트·그림·README 에서 'xavier' 는 **항상 원문 정의**
√(2/(n_in+n_out)) 만 가리킨다. 이전에는 리포트에서 'xavier' 가 √(1/n_in) 을,
'xavier_glorot' 가 원문 정의를 가리켜 이 모듈의 키와 정반대였다.
"""
from __future__ import annotations

import numpy as np

from config import DEFAULT_SEED

INIT_SPECS: dict[str, str] = {
    "zero": "W = 0 (대칭성 문제 확인용)",
    "random": "W ~ N(0, 1^2) (표준정규분포)",
    "he": "W ~ N(0, (sqrt(2 / n_in))^2) (ReLU용, 미션 원문 L72)",
    "xavier": "W ~ N(0, (sqrt(2 / (n_in + n_out)))^2) (Sigmoid/Tanh용, 미션 원문 L73)",
    "lecun_fan_in": "W ~ N(0, (sqrt(1 / n_in))^2) (LeCun normal, 스터디로그 probe 비교용 — 원문 Xavier 아님)",
}


def init_std(method: str, n_in: int, n_out: int) -> float:
    """초기화 방법별 표준편차(σ)를 반환한다."""
    key = method.lower().strip()
    if key == "zero":
        return 0.0
    if key == "random":
        return 1.0
    if key == "he":
        return float(np.sqrt(2.0 / n_in))
    if key in ("xavier", "glorot"):
        return float(np.sqrt(2.0 / (n_in + n_out)))
    if key in ("lecun_fan_in", "lecun", "xavier_fan_in"):
        return float(np.sqrt(1.0 / n_in))
    raise ValueError(f"지원하지 않는 초기화 방식: {method!r} (허용: {sorted(INIT_SPECS)})")


def initialize_weights(
    n_in: int,
    n_out: int,
    method: str = "he",
    rng: np.random.Generator | None = None,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """지정된 초기화 전략으로 (n_in, n_out) 가중치 행렬을 생성한다."""
    if n_in <= 0 or n_out <= 0:
        raise ValueError(f"n_in, n_out 은 양의 정수여야 한다: ({n_in}, {n_out})")
    std = init_std(method, n_in, n_out)
    if std == 0.0:
        return np.zeros((n_in, n_out), dtype=dtype)
    gen = rng if rng is not None else np.random.default_rng(DEFAULT_SEED)
    return gen.normal(0.0, std, size=(n_in, n_out)).astype(dtype)
