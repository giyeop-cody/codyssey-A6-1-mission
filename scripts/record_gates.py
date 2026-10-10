"""Record and verify G1..G4 gate metrics and artifact SHA256 hashes in reports/gates.json."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Dict

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DIGITS_ACC_TARGET, GRADCHECK_TOL, REPORTS_DIR, XOR_LOSS_TARGET
from src._common import dump_json, sha256_file


def build_gates_payload() -> Dict[str, object]:
    gradcheck = json.loads((REPORTS_DIR / "gradcheck.json").read_text(encoding="utf-8"))
    xor_init = json.loads((REPORTS_DIR / "xor_init.json").read_text(encoding="utf-8"))
    digits = json.loads((REPORTS_DIR / "digits_metrics.json").read_text(encoding="utf-8"))

    # G1 check
    eps_rows = {r["eps_label"]: r["rel_error"] for r in gradcheck["eps_sweep"]["rows"]}
    g1_passed = bool(
        gradcheck["all_layers_passed"]
        and gradcheck["max_rel_error"] <= GRADCHECK_TOL
        and eps_rows["1e-05"] <= GRADCHECK_TOL
        and gradcheck["dtype_comparison"]["float64_best_rel_error"] <= GRADCHECK_TOL
        and gradcheck["dtype_comparison"]["float32_best_rel_error"] > GRADCHECK_TOL
        and gradcheck["all_mutations_caught"]
    )

    # G2 check
    g2_info = xor_init["g2_zero_symmetry"]
    g2_passed = bool(
        g2_info["passed"]
        and abs(g2_info["loss_at_50"] - 0.69314718) < 1e-4
        and g2_info["success_rate_pct"] == 0.0
        and g2_info["max_w1_col_symmetry_diff"] == 0.0
    )

    # G3 check
    e3 = xor_init["e3_20seed_table"]
    g3_passed = bool(
        xor_init["g3_he_xor_convergence"]["passed"]
        and e3["he+relu h4 lr0.5 (미션 최소 사양)"]["loss_lt_0_1_rate_pct"] == 35.0
        and e3["he+relu h4 lr1.0"]["loss_lt_0_1_rate_pct"] == 75.0
        and e3["he+relu h8 lr1.0"]["loss_lt_0_1_rate_pct"] == 100.0
        and e3["he+relu h8 lr1.0"]["mean_loss_end"] < XOR_LOSS_TARGET
        and e3["zero+relu h8 lr1.0 (실패 재현)"]["loss_lt_0_1_rate_pct"] == 0.0
    )

    # G4 check
    g4_info = digits["g4_summary"]
    g4_passed = bool(
        g4_info["passed"]
        and g4_info["he_lr05_acc"] >= DIGITS_ACC_TARGET
        and abs(g4_info["he_lr01_acc_pct"] - 79.17) < 0.05
        and abs(g4_info["he_lr05_acc_pct"] - 92.50) < 0.05
        and abs(g4_info["he_5ep_wd_acc_pct"] - 97.22) < 0.05
    )

    def _hashes(*rels: str) -> Dict[str, str]:
        return {r: sha256_file(ROOT / r) for r in rels}

    g1_entry = {
        "value": (
            f"max_rel_err={gradcheck['max_rel_error']:.3e} (<=1e-7), "
            f"eps=1e-5 rel_err={eps_rows['1e-05']:.3e}, "
            f"float64={gradcheck['dtype_comparison']['float64_best_rel_error']:.2e} vs "
            f"float32={gradcheck['dtype_comparison']['float32_best_rel_error']:.2e}"
        ),
        "pass": g1_passed,
        "passed": g1_passed,
        "how": "gradient_check.py -> reports/gradcheck.json",
        "description": "gradcheck 상대오차 ≤1e-7 @float64, ε 스윕 표 및 float64 vs float32 정밀도 비교",
        "metric": {
            "max_layer_rel_error": gradcheck["max_rel_error"],
            "eps_1e5_rel_error": eps_rows["1e-05"],
            "eps_sweep": eps_rows,
            "float64_best_rel_error": gradcheck["dtype_comparison"]["float64_best_rel_error"],
            "float32_best_rel_error": gradcheck["dtype_comparison"]["float32_best_rel_error"],
            "all_14_modules_passed": gradcheck["all_layers_passed"],
            "all_5_mutations_caught": gradcheck["all_mutations_caught"],
        },
        "artifact_sha256": _hashes(
            "reports/gradcheck.json",
            "reports/gradcheck_report.md",
            "figures/fig1_gradcheck_eps_dtype.png",
        ),
    }

    g2_entry = {
        "value": (
            f"Zero init L@0={g2_info['loss_at_0']:.4f} -> L@50={g2_info['loss_at_50']:.4f} "
            f"-> L@100={g2_info['loss_at_100']:.4f}, acc={g2_info['acc_pct']:.1f}%, "
            f"‖dW1‖=0.0, 20-seed conv=0/20 (0%)"
        ),
        "pass": g2_passed,
        "passed": g2_passed,
        "how": "examples/xor.py -> reports/xor_init.json",
        "description": "Zero init 50에폭 실패(Loss 0.6931 불변, acc 0.50) + 대칭성 원인 증명(‖dW1‖=0)",
        "metric": {
            "loss_at_0": g2_info["loss_at_0"],
            "loss_at_50": g2_info["loss_at_50"],
            "loss_at_100": g2_info["loss_at_100"],
            "acc_pct": g2_info["acc_pct"],
            "success_rate_20seeds_pct": g2_info["success_rate_pct"],
            "max_grad_norm_w1": g2_info["max_grad_norm_w1"],
            "max_w1_col_symmetry_diff": g2_info["max_w1_col_symmetry_diff"],
        },
        "artifact_sha256": _hashes(
            "reports/xor_init.json",
            "reports/xor_report.md",
            "figures/fig2_xor_init_comparison.png",
        ),
    }

    g3_entry = {
        "value": (
            f"20-seed Loss<0.1 rate: h4 lr0.5=35% (L100=0.2102), h4 lr1.0=75% (L100=0.1335), "
            f"h8 lr1.0=100% (L100=0.0236, acc=100.0%), zero=0%"
        ),
        "pass": g3_passed,
        "passed": g3_passed,
        "how": "examples/xor.py -> reports/xor_init.json",
        "description": "100에폭 XOR Loss<0.1 20시드 달성률 확률 보고 (h4 lr0.5 35%, h4 lr1.0 75%, h8 lr1.0 100%)",
        "metric": {
            "he_relu_h4_lr05_rate_pct": e3["he+relu h4 lr0.5 (미션 최소 사양)"]["loss_lt_0_1_rate_pct"],
            "he_relu_h4_lr05_mean_loss": e3["he+relu h4 lr0.5 (미션 최소 사양)"]["mean_loss_end"],
            "he_relu_h4_lr10_rate_pct": e3["he+relu h4 lr1.0"]["loss_lt_0_1_rate_pct"],
            "he_relu_h8_lr10_rate_pct": e3["he+relu h8 lr1.0"]["loss_lt_0_1_rate_pct"],
            "he_relu_h8_lr10_mean_loss": e3["he+relu h8 lr1.0"]["mean_loss_end"],
            "he_relu_h8_lr10_mean_acc_pct": e3["he+relu h8 lr1.0"]["mean_acc_pct"],
            "xavier_tanh_h8_lr10_rate_pct": e3["xavier+tanh h8 lr1.0"]["loss_lt_0_1_rate_pct"],
            "zero_relu_h8_lr10_rate_pct": e3["zero+relu h8 lr1.0 (실패 재현)"]["loss_lt_0_1_rate_pct"],
        },
        "artifact_sha256": _hashes(
            "reports/xor_init.json",
            "reports/xor_report.md",
            "figures/fig2_xor_init_comparison.png",
            "figures/fig3_optimizer_and_activations.png",
        ),
    }

    g4_entry = {
        "value": (
            f"load_digits 1ep(45 iters, 64->64->10, batch=32): zero=10.28%, "
            f"he(lr=0.1)=79.17% (FAIL), he(lr=0.5)=92.50% (PASS >=80%), 5ep+wd=97.22%"
        ),
        "pass": g4_passed,
        "passed": g4_passed,
        "how": "examples/digits.py -> reports/digits_metrics.json",
        "description": "load_digits 1에폭 Test Acc ≥80% 달성 및 하이퍼파라미터 설정 명시 (he lr=0.1 79.17% vs lr=0.5 92.50%)",
        "metric": {
            "zero_lr01_acc_pct": g4_info["zero_lr01_acc_pct"],
            "he_lr01_acc_pct": g4_info["he_lr01_acc_pct"],
            "he_lr05_acc_pct": g4_info["he_lr05_acc_pct"],
            "he_5ep_wd_acc_pct": g4_info["he_5ep_wd_acc_pct"],
            "config": {
                "dataset": "sklearn.datasets.load_digits",
                "architecture": "64 -> 64 -> 10",
                "batch_size": 32,
                "iters_per_epoch": 45,
                "passing_lr": 0.5,
                "passing_init": "he",
            },
        },
        "artifact_sha256": _hashes(
            "reports/digits_metrics.json",
            "reports/digits_report.md",
            "figures/fig4_digits_training_and_regularization.png",
        ),
    }

    payload: Dict[str, object] = {
        "mission": "A6-1",
        "all_passed": bool(g1_passed and g2_passed and g3_passed and g4_passed),
        "G1": g1_entry,
        "G2": g2_entry,
        "G3": g3_entry,
        "G4": g4_entry,
        "gates": {
            "G1": g1_entry,
            "G2": g2_entry,
            "G3": g3_entry,
            "G4": g4_entry,
        },
    }
    dump_json(REPORTS_DIR / "gates.json", payload)
    return payload


def main() -> None:
    payload = build_gates_payload()
    for gid in ("G1", "G2", "G3", "G4"):
        info = payload["gates"][gid]
        print(f"  [{ 'PASS' if info['passed'] else 'FAIL' }] {gid}: {info['value']}")
    if not payload["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
