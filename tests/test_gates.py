"""A6-1 통과 게이트 테스트 — 자동 생성(hub/tools/gen_mission_repos.py) + 정량 실측 검증.

각 함수의 docstring 이 곧 검수표다. 조건에 적힌 숫자는 학습기록 레포의 실측값이며,
판정은 **이 레포의 산출물**(reports/*.json, figures/*, *.md)에 대해 내린다.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from conftest import gate_record, needs  # noqa: E402


def metric(name):
    f = ROOT / "reports" / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


@needs("reports/gradcheck.json", "figures/fig1_gradcheck_eps_dtype.png")
def test_01_G1_gradcheck_상대오차_1e_7_floa():
    """[G1] gradcheck 상대오차 ≤1e-7 @float64, ε 스윕 표 | 근거(학습기록 실측): 1e-5 상대오차 7.278e-11, float64 1.07e-10 vs float32 3.74e-05"""
    rec = gate_record("G1")
    gc = metric("gradcheck.json")
    assert gc is not None
    assert gc["all_layers_passed"] is True
    assert gc["max_rel_error"] <= 1e-7
    sweep = {r["eps_label"]: r["rel_error"] for r in gc["eps_sweep"]["rows"]}
    assert sweep["1e-05"] <= 1e-7
    assert gc["dtype_comparison"]["float64_best_rel_error"] <= 1e-7
    assert gc["dtype_comparison"]["float32_best_rel_error"] > 1e-7
    assert rec["metric"]["all_modules_passed"] is True
    assert rec["metric"]["num_modules"] == 15


@needs("reports/xor_init.json", "figures/fig2_xor_init_comparison.png")
def test_02_G2_Zero_init_50에폭_실패_원인_대칭():
    """[G2] Zero init 50에폭 실패 + 원인(대칭) | 근거(학습기록 실측): L@0=0.6931 -> L@50=0.6931, acc=50.0%, 0/20 시드"""
    rec = gate_record("G2")
    xor_data = metric("xor_init.json")
    assert xor_data is not None
    g2 = xor_data["g2_zero_symmetry"]
    assert g2["passed"] is True
    assert abs(g2["loss_at_50"] - 0.69314718) < 1e-4
    assert g2["acc_pct"] == 50.0
    # 원인 분리(2026-10-11): 상수 초기화는 기울기가 0이 아닌데도 은닉 열이 끝까지 같다 → 원인은 '0'이 아니라 '대칭'
    sym = xor_data["g2_symmetry_isolation"]
    assert sym["passed"] is True
    tanh_row = [r for r in sym["rows"] if r["act"] == "tanh"][0]
    assert tanh_row["min_grad_norm_w1"] > 0.0
    assert tanh_row["max_w1_col_symmetry_diff"] == 0.0
    assert tanh_row["acc"] <= 0.75
    assert g2["success_rate_pct"] == 0.0
    assert g2["max_w1_col_symmetry_diff"] == 0.0
    assert rec["metric"]["max_grad_norm_w1"] == 0.0


@needs("reports/xor_init.json", "figures/fig2_xor_init_comparison.png")
def test_03_G3_100에폭_loss_0_1_달성률_을_확률로():
    """[G3] 100에폭 loss<0.1 **달성률**을 확률로 보고 | 근거(학습기록 실측): h4 lr0.5 35%, h4 lr1.0 75%, h8 lr1.0 100%"""
    rec = gate_record("G3")
    xor_data = metric("xor_init.json")
    assert xor_data is not None
    e3 = xor_data["e3_20seed_table"]
    assert e3["he+relu h4 lr0.5 (소형 설정)"]["loss_lt_0_1_rate_pct"] == 35.0
    assert e3["he+relu h4 lr1.0"]["loss_lt_0_1_rate_pct"] == 75.0
    assert e3["he+relu h8 lr1.0"]["loss_lt_0_1_rate_pct"] == 100.0
    assert e3["he+relu h8 lr1.0"]["mean_loss_end"] < 0.1
    assert e3["he+relu h8 lr1.0"]["mean_acc_pct"] >= 95.0
    assert rec["metric"]["he_relu_h8_lr10_rate_pct"] == 100.0


@needs("reports/digits_metrics.json", "figures/fig4_digits_training_and_regularization.png")
def test_04_G4_요구_80_와_설정_명시():
    """[G4] 요구 ≥80% 와 설정 명시 | 근거(학습기록 실측): zero 10.28%, he lr=0.1 79.17% FAIL vs he lr=0.5 92.50% PASS"""
    rec = gate_record("G4")
    dig = metric("digits_metrics.json")
    assert dig is not None
    g4 = dig["g4_summary"]
    assert g4["passed"] is True
    assert abs(g4["zero_lr01_acc_pct"] - 10.28) < 0.05
    assert abs(g4["he_lr01_acc_pct"] - 79.17) < 0.05
    assert g4["he_lr05_acc_pct"] >= 80.0
    assert abs(g4["he_lr05_acc_pct"] - 92.50) < 0.05
    assert abs(g4["he_5ep_wd_acc_pct"] - 97.22) < 0.05
    assert rec["metric"]["config"]["passing_lr"] == 0.5
