"""2026-10-11 검증 감사에서 추가: 원문 산출물 2·3·4 와 평가 루브릭 Q1 이 요구하는 파일/내용이 실제로 있는지."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_verification_report_is_gradcheck_execution_log():
    """산출물 2 '검증 리포트 = gradient_check 스크립트 실행 로그' + 루브릭 'verification_report.md 존재'."""
    text = (REPORTS / "verification_report.md").read_text(encoding="utf-8")
    assert "python3 gradient_check.py" in text
    assert "```text" in text and "Overall max relative error" in text
    gc = json.loads((REPORTS / "gradcheck.json").read_text(encoding="utf-8"))
    for name in gc["layer_suite"]:
        assert name in text, f"{name} missing from verification log"
    assert "Division" in gc["layer_suite"]


def test_experiment_report_has_zero_random_he_graph_and_analysis():
    """산출물 3 'Zero vs Random vs He Loss 감소 비교 그래프 및 분석'."""
    text = (REPORTS / "experiment_report.md").read_text(encoding="utf-8")
    assert "../figures/fig5_init_comparison_zero_random_he.png" in text
    assert (ROOT / "figures" / "fig5_init_comparison_zero_random_he.png").stat().st_size > 20_000
    assert "## 4. Analysis" in text
    for init in ("`zero`", "`random`", "`he`"):
        assert init in text


def test_readme_install_run_and_seed_reproduction():
    """산출물 4 + 루브릭 Q1 'README 설치·실행·재현 방법(Seed 설정 포함)'."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pip install -r requirements.txt" in text
    assert "python3 scripts/run_all.py" in text
    assert "Seed" in text and "DEFAULT_SEED" in text


def test_original_mnist_optional_track_if_run():
    """선택 항목: 원본 MNIST 1 epoch ≥ 80% (오프라인이면 파일이 없을 수 있음)."""
    p = REPORTS / "mnist_metrics.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["summary"]["he_1ep_acc_pct"] >= 80.0
    assert d["dataset"]["n_train"] == 60000 and d["dataset"]["n_test"] == 10000


def test_mission_section8_formats_and_readme_sections():
    """2026-12-08 원문 갱신 §8: 검증 로그 형식, 초기화 표 형식, README 필수 섹션."""
    vr = (REPORTS / "verification_report.md").read_text(encoding="utf-8")
    assert "Gradient Check - Analytic:" in vr and "Numerical:" in vr and "Diff:" in vr
    assert "All gradient checks passed! Maximum difference:" in vr
    er = (REPORTS / "experiment_report.md").read_text(encoding="utf-8")
    assert "| Initialization | Epoch 5 Loss | Epoch 50 Loss |" in er and "Converged?" in er
    assert "No (Stuck" in er
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for heading in ("프로젝트 개요", "설치 방법", "실행 방법", "모듈 구조", "사용 예시", "실험 결과 요약"):
        assert heading in readme, heading
