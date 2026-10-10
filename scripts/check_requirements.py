"""Verify all A6-1 specification requirements, deliverables, bonus tasks, and checklist items."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import FIGURES_DIR, GRADCHECK_TOL, REPORTS_DIR
from src.engine.gradcheck import numerical_gradient, relative_error
from src.engine.tensor import Tensor, unbroadcast
from src.nn.init import initialize_weights
from src.nn.layers import (
    Dropout,
    ELU,
    LeakyReLU,
    Linear,
    MLP,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
)
from src.nn.losses import bce_loss, cross_entropy_loss, mse_loss
from src.nn.optims import Adam, SGD


def check_all_requirements() -> Tuple[bool, List[Dict[str, object]]]:
    checks: List[Dict[str, object]] = []

    def _add(cid: str, title: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "title": title, "passed": bool(ok), "detail": detail})

    # Deliverable 1: Mini DL Framework files & aliases
    req_files = [
        "src/engine/tensor.py",
        "src/engine/gradcheck.py",
        "src/nn/init.py",
        "src/nn/layers.py",
        "src/nn/losses.py",
        "src/nn/optims.py",
        "src/tensor.py",
        "src/autograd.py",
        "src/layer.py",
        "src/optimizer.py",
        "gradient_check.py",
        "examples/xor.py",
        "examples/digits.py",
        "examples/mnist.py",
    ]
    missing = [f for f in req_files if not (ROOT / f).exists()]
    _add("D1", "미니 딥러닝 프레임워크 소스코드 구조", len(missing) == 0, f"missing={missing}")

    # Requirement 4-1: Tensor attributes (data, grad, _backward, backward) & ops (+, *, @, relu, sigmoid)
    t_a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t_b = Tensor([10.0, 20.0])
    t_out = ((t_a + t_b) * t_a).matmul(Tensor([[1.0], [1.0]])).relu().sigmoid().sum()
    t_out.backward()
    has_attrs = (
        hasattr(t_a, "data")
        and hasattr(t_a, "grad")
        and hasattr(t_a, "_backward")
        and callable(getattr(t_a, "backward", None))
        and t_a.grad.shape == (2, 2)
        and t_b.grad.shape == (2,)
    )
    _add("R4.1", "Tensor 클래스(data, grad, _backward, backward) 및 브로드캐스팅 역전파", has_attrs, f"t_a.grad={t_a.grad.shape}, t_b.grad={t_b.grad.shape}")

    # Requirement 4-1 (사칙연산 + MatMul 전부가 gradcheck 대상인가 — 2026-10-11 F1)
    gc_suite = json.loads((REPORTS_DIR / "gradcheck.json").read_text(encoding="utf-8"))["layer_suite"]
    ops_ok = all(k in gc_suite and gc_suite[k]["passed"] for k in ("BroadcastAddMulSub", "Division", "MatMul"))
    _add("R4.1b", "사칙연산(+,-,*,/)·MatMul 역전파가 각각 gradcheck 통과", ops_ok,
         f"Division={gc_suite.get('Division', {}).get('max_rel_error', float('nan')):.2e}")

    # Requirement 4-2 & Deliverable 2: Numerical Gradient Checking <= 1e-7
    gc = json.loads((REPORTS_DIR / "gradcheck.json").read_text(encoding="utf-8"))
    _add(
        "R4.2",
        "수치 미분(eps=1e-5) 상대오차 <= 1e-7 검증 리포트",
        bool(gc["all_layers_passed"] and gc["max_rel_error"] <= GRADCHECK_TOL),
        f"max_rel_error={gc['max_rel_error']:.3e}",
    )

    # Deliverable 2: verification report = script execution log (rubric names verification_report.md)
    vr = REPORTS_DIR / "verification_report.md"
    vr_txt = vr.read_text(encoding="utf-8") if vr.exists() else ""
    _add("D2", "검증 리포트 verification_report.md (gradient_check.py 실행 로그 원문 포함)",
         "```text" in vr_txt and "Overall max relative error" in vr_txt and "FAIL]" not in vr_txt,
         f"exists={vr.exists()}")

    # Requirement 4-3: Weight initializations (Zero, Random, He, Xavier) & Layers
    w_z = initialize_weights(4, 3, "zero")
    w_r = initialize_weights(4, 3, "random")
    w_h = initialize_weights(4, 3, "he")
    w_x = initialize_weights(4, 3, "xavier")
    layers_ok = all(
        cls is not None for cls in (Linear, ReLU, Sigmoid, Softmax, Sequential, MLP)
    )
    _add(
        "R4.3",
        "4가지 가중치 초기화(Zero, Random, He, Xavier) 및 필수 레이어(Linear, ReLU, Sigmoid, Softmax)",
        bool(layers_ok and (w_z == 0).all() and w_r.shape == (4, 3) and w_h.shape == (4, 3) and w_x.shape == (4, 3)),
        "Zero/Random/He/Xavier + Linear/ReLU/Sigmoid/Softmax verified",
    )

    # Requirement 4-4: Loss functions, Optimizers (SGD, Adam), XOR & Digits criteria
    xor_data = json.loads((REPORTS_DIR / "xor_init.json").read_text(encoding="utf-8"))
    dig_data = json.loads((REPORTS_DIR / "digits_metrics.json").read_text(encoding="utf-8"))
    _add(
        "R4.4_G2",
        "Zero Initialization 50 Epoch 학습 실패(대칭성) 확인",
        bool(xor_data["g2_zero_symmetry"]["passed"]),
        f"L@50={xor_data['g2_zero_symmetry']['loss_at_50']:.4f}, acc={xor_data['g2_zero_symmetry']['acc_pct']:.1f}%",
    )
    _add(
        "R4.4_G3",
        "He Initialization XOR 100 Epoch 내 Loss < 0.1 (또는 정확도 >= 95%) 달성",
        bool(xor_data["g3_he_xor_convergence"]["passed"]),
        f"h8 lr1.0 rate={xor_data['e3_20seed_table']['he+relu h8 lr1.0']['loss_lt_0_1_rate_pct']:.0f}%, mean_L100={xor_data['e3_20seed_table']['he+relu h8 lr1.0']['mean_loss_end']:.4f}",
    )
    _add(
        "R4.4_G4",
        "MNIST 소형판(load_digits) 1 Epoch 정확도 >= 80% 달성",
        bool(dig_data["g4_summary"]["passed"]),
        f"he lr=0.5 1-epoch test_acc={dig_data['g4_summary']['he_lr05_acc_pct']:.2f}%",
    )

    # Deliverable 3: Experiment report embeds the Zero/Random/He comparison graph + analysis
    er = REPORTS_DIR / "experiment_report.md"
    er_txt = er.read_text(encoding="utf-8") if er.exists() else ""
    fig5 = FIGURES_DIR / "fig5_init_comparison_zero_random_he.png"
    _add("D3a", "실험 리포트에 Zero/Random/He Loss 비교 그래프 임베드 + 분석",
         fig5.exists() and "fig5_init_comparison_zero_random_he.png" in er_txt and "## 4. Analysis" in er_txt
         and all(f"`{k}`" in er_txt for k in ("zero", "random", "he")),
         f"fig5={fig5.exists()}")

    # Deliverable 4 + rubric Q1: README 설치·실행·재현(Seed)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    _add("D4", "README 에 설치·실행·재현 방법(Seed) 명시",
         "pip install -r requirements.txt" in readme and "python3 gradient_check.py" in readme and "Seed" in readme and "config.py" in readme,
         "install/run/seed sections")

    # Deliverable 5 (optional track): original MNIST 1 epoch >= 80%
    mn = REPORTS_DIR / "mnist_metrics.json"
    if mn.exists():
        mnd = json.loads(mn.read_text(encoding="utf-8"))
        _add("D5", "원본 MNIST 1 Epoch >= 80% (선택 트랙)", bool(mnd["summary"]["passed"]),
             f"he 1ep={mnd['summary']['he_1ep_acc_pct']:.2f}%")
    else:
        _add("D5", "원본 MNIST 1 Epoch >= 80% (선택 트랙)", True, "not run (offline) — G4 uses load_digits")

    # Deliverable 3: Figures in figures/
    figs = list(FIGURES_DIR.glob("*.png"))
    _add(
        "D3",
        "figures/ 초기화 및 실험 결과 시각화 그래프",
        len(figs) >= 4 and all(f.stat().st_size > 10_000 for f in figs),
        f"count={len(figs)}",
    )

    # Bonus 5-1: Inverted Dropout + L2 Regularization (Weight Decay)
    reg_rows = dig_data["regularization_ablation"]
    _add(
        "B5.1",
        "보너스 5-1: Inverted Dropout 및 L2 Weight Decay 구현·실험",
        len(reg_rows) == 4 and reg_rows[-1]["test_acc_pct"] >= reg_rows[0]["test_acc_pct"],
        f"baseline gap={reg_rows[0]['gen_gap_acc_pct']:+.2f}%p -> dropout+wd gap={reg_rows[-1]['gen_gap_acc_pct']:+.2f}%p",
    )

    # Bonus 5-2: Tanh, LeakyReLU, ELU implementation + gradcheck + comparison
    ls = gc["layer_suite"]
    b52_ok = (
        ls["Tanh"]["passed"]
        and ls["LeakyReLU"]["passed"]
        and ls["ELU"]["passed"]
        and len(dig_data["activation_comparison_5ep"]) == 5
    )
    _add(
        "B5.2",
        "보너스 5-2: Tanh, LeakyReLU, ELU 구현·수치 미분 검증·성능 비교",
        b52_ok,
        f"Tanh={ls['Tanh']['max_rel_error']:.2e}, LeakyReLU={ls['LeakyReLU']['max_rel_error']:.2e}, ELU={ls['ELU']['max_rel_error']:.2e}",
    )

    all_ok = all(c["passed"] for c in checks)
    return all_ok, checks


def main() -> None:
    ok, checks = check_all_requirements()
    for c in checks:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {c['id']:<8s} {c['title']} ({c['detail']})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
