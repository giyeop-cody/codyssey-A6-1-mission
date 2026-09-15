"""A6-1 통과 게이트 테스트 — 자동 생성(hub/tools/gen_mission_repos.py).

각 함수의 docstring 이 곧 검수표다. 조건에 적힌 숫자는 학습기록 레포의 실측값이며,
판정은 **이 레포의 산출물**(reports/*.json, figures/*, *.md)에 대해 내린다.
"""
import json
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from conftest import needs  # noqa: E402

def metric(name):
    f = ROOT / 'reports' / name
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

@needs()
def test_01_G1_gradcheck_상대오차_1e_7_floa():
    """[G1] gradcheck 상대오차 ≤1e-7 @float64, ε 스윕 표 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G1")

@needs()
def test_02_G2_Zero_init_50에폭_실패_원인_대칭():
    """[G2] Zero init 50에폭 실패 + 원인(대칭) | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G2")

@needs()
def test_03_G3_100에폭_loss_0_1_달성률_을_확률로():
    """[G3] 100에폭 loss<0.1 **달성률**을 확률로 보고 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G3")

@needs()
def test_04_G4_요구_80_와_설정_명시():
    """[G4] 요구 ≥80% 와 설정 명시 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G4")

