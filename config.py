"""A6-1 미션 전역 설정 — 시드·실험 하이퍼파라미터 단일 출처.

재현성 규칙(tests/test_repo_shape.py::test_시드_상수):
  src/ 및 scripts/ 내부에는 시드 리터럴을 흩어 쓰지 않고 이 모듈의 상수를 가져다 쓴다.
"""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
REPORT_COMPAT_DIR = ROOT / "report"
FIGURES_DIR = ROOT / "figures"

# 시드 상수 (단일 출처)
DEFAULT_SEED = 0
PROBE_RNG_SEED = 0
GRADCHECK_SEED = 0
E2_FIXED_SEED = 1
OPT_CMP_SEED = 4
BCAST_SEED = 7
DROPOUT_GRADCHECK_SEED = 12345
SPLIT_SEED = 42
NUM_XOR_SEEDS = 20

# Gradient Checking 기본 상수 (미션 명세 §4-2: ε = 1e-5, 상대오차 ≤ 1e-7)
GRADCHECK_EPS = 1e-5
DEFAULT_EPS = GRADCHECK_EPS
GRADCHECK_TOL = 1e-7
GRADCHECK_FLOOR = 1e-12
EPS_SWEEP = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
EPS_SWEEP_DTYPE = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
GRADCHECK_EPS_SWEEP = EPS_SWEEP_DTYPE

# XOR 실험 기본 상수 (미션 명세 §4-4: 100 Epoch 내 Loss < 0.1 또는 정확도 95% 이상, Zero Init 50 Epoch)
XOR_EPOCHS = 100
XOR_ZERO_CHECK_EPOCH = 50
XOR_LONG_EPOCHS = 200
XOR_LOSS_TARGET = 0.1
XOR_ACC_TARGET = 0.95

# Digits (MNIST 소형판) 실험 상수 (미션 명세 §4-4: 1 Epoch 정확도 80% 이상)
DIGITS_TEST_SIZE = 0.2
DIGITS_BATCH_SIZE = 32
DIGITS_HIDDEN = 64
DIGITS_ACC_TARGET = 0.80
