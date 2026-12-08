# A6-1 미션 학습 맵 — NumPy Autograd 엔진

> 자동 생성(`hub/tools/gen_mission_repos.py`) · 원본: [studylog `docs/04-plan.md`](https://github.com/giyeop-cody/codyssey-A6-1-studylog/blob/main/docs/04-plan.md) ·
> 과정 전체 맵·태스크 보드는 [hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `docs/02·03`. **이 파일은 발췌본이며 손으로 갱신하지 않는다.**

## 1. 단계 (시간·산출물·Done)

| 단계 | 시간 | 산출물 | Done |
|---|---|---|---|
| P0 미션지·수학 정리 노트 | 5h | docs/02 (속성·수식 표) | matmul/softmax 기울기를 손으로 유도 |
| P1 Tensor 코어 | 10h | `tensor.py`(data/grad/_backward/backward) | `x*x`→2x, `+` 브로드캐스트 합 |
| P2 연산 확장 | 10h | −,÷,sum,reshape,tanh,relu,sigmoid,softmax | 각 연산 gradcheck ≤1e-7 (ε 스윕 표 포함) |
| P3 Layer·초기화 | 8h | Linear/ReLU/Sigmoid/Softmax + 4종 초기화 | 파라미터 shape 로그 |
| P4 옵티마이저 | 6h | SGD(+모멘텀), Adam | A2-1의 2차함수 결과 재현 |
| P5 XOR + 초기화 비교 | 12h | `xor.py` + loss곡선 그림 + 달성률 표(20시드) | Zero 실패·He 성공·실패 원인(bias) |
| P6 MNIST/대체 | 12h | `digits.py`(load_digits) 또는 MNIST | 1ep 기준 측정·설정 명시 |
| P7 검증·실험 리포트 | 10h | `report/verification.md`, `experiments.md` | 요구 4블록에 번호로 대응 |
| P8 README·리팩·자가채점 | 5h | 실행법·ALL PASS | 클린 venv 재실행 |
| 보너스 | 6h | Dropout/LeakyReLU/ELU/L2 | 죽은 ReLU 해결을 실측으로 연결 |

## 2. 통과 게이트 — 이 숫자가 나오면 끝

| 미션 | 게이트 | 통과 조건(측정) | 근거 실측값 |
|---|---|---|---|
| A6-1 | G1 엔진 검증 | gradcheck 상대오차 ≤1e-7 @float64, ε 스윕 표 | best **1.54e-10** PASS (Windows 실행 1.07e-10) / float32 **3.74e-05** FAIL |
| | G2 실패 재현 | Zero init 50에폭 실패 + 원인(대칭) | loss 0.6931 고정, acc **0.50**, 0/20 시드 |
| | G3 XOR | 100에폭 loss<0.1 **달성률**을 확률로 보고 | h4·lr0.5 **35%** → lr1.0 75% → h8 **100%** |
| | G4 1에폭 분류 | 요구 ≥80% 와 설정 명시 | he·lr0.1 **79.17% FAIL** → he·lr0.5 **92.50%** |

## 3. 태스크 보드 (이 미션분)

| ID | 태스크 | 산출물 | 완료 기준 | h | 선행 | 상태 |
|---|---|---|---|---|---|---|
| A6-1-T1 | 손유도 노트 | `docs/hand_derivations.md` 수식 표 | **실측**: matmul·softmax·sigmoid·브로드캐스팅·초기화 분산 보존·중앙차분 U-곡선 손유도 완료(기댓값 실수 0.54 교정 수록) | 4 | G1 | ☑ |
| A6-1-T2 | Tensor 코어 | `src/engine/tensor.py` | **실측**: data/grad/`_backward`/`backward`/`unbroadcast`. 30줄 스모크: dΣ(AB)/dA = [11,15,11,15] 및 다중경로 누적·브로드캐스트 역합산 단위테스트 PASS | 8 | T1 | ☑ |
| A6-1-T3 | gradcheck 도구 | `src/engine/gradcheck.py` | **실측**: rel.err ≤1e-7 @float64(E4 **1.54e-10**·15모듈 최대 **2.169e-08**), ε 스윕 표(1e-3 **4.693e-07 FAIL**, 1e-4 4.692e-09, 1e-5 **7.278e-11**, 1e-7 2.488e-09, 1e-8 3.225e-08 **PASS**), float32 불가(**3.74e-05**) | 6 | T2 | ☑ |
| A6-1-T4 | 연산 확장 | +,−,×,÷,matmul,sum,reshape,tanh,relu,sigmoid,softmax | **실측**: 15개 연산·레이어 전수 gradcheck PASS (2026-10-11 `÷` Division 추가 — 그 전엔 `÷` 단독 검산이 없었음) + 의도적 역전파 버그 6종(`=` vs `+=` 덮어쓰기 포함, `test_intentional_bugs.py`) **6/6 탐지 PASS** | 10 | T3 | ☑ |
| A6-1-T5 | 레이어·초기화 | `src/nn/layers.py`, `src/nn/init.py` | **실측**: Zero/Random/He/Xavier(원문 정의 √(2/(n_in+n_out))) + 참고용 `lecun_fan_in` √(1/n_in) 구현·분산 검증 (2026-10-11 정정: 이전엔 `xavier` 키가 √(1/n_in) 이었음) 및 파라미터 shape 확인 | 6 | T4 | ☑ |
| A6-1-T6 | 옵티마이저 | SGD(+모멘텀,+WD), Adam(+편향보정,+WD) | **실측**: XOR(2-8-1) SGD lr0.1 0.5913 / SGD lr0.5 0.1155 / Adam lr0.01 0.4233 / Adam lr0.05 0.0198 / Adam lr0.10 **0.0054** (`reports/xor_init.json`) | 5 | T5 | ☑ |
| A6-1-T7 | XOR + 초기화 비교 | `examples/xor.py` + 표 | **실측**: Zero: loss 0.6931·acc 0.50·‖dW1‖=0·**0/20 시드**. He h4·lr0.5 **35%** → lr1.0 **75%** → h8 **100%**(평균 L100=0.0236, acc 100%) 달성률(시드 20) | 10 | T6 | ☑ |
| A6-1-T8 | 1에폭 분류 | `examples/digits.py` | **실측**: load_digits(대체 사유 명시), 1ep ≥80%: zero **10.28% FAIL**, he·lr0.1 **79.17% FAIL** → he·lr0.5 **92.50% PASS**, +wd 5ep **97.22%** | 10 | T7 | ☑ |
| A6-1-T9 | 기울기 폭주 표 | 실험 로그 (`E9`, `xor_report.md`) | **실측**: ‖grad‖ 2→20층: std1.0 1.7e1→6.7e12(실측 d=16 평균 6.17e1→2.34e12) vs Xavier O(1) 보존(1.54e1→8.51e0) vs 선형 He 2.18e1→6.16e3 | 3 | T5 | ☑ |
| A6-1-T10 | 검증·실험 리포트 | `reports/verification_report.md`(gradient_check 실행 로그), `reports/experiment_report.md`(Zero/Random/He 그래프 fig5 + 분석) | **실측**: 2026-10-11 감사로 verification_report.md 신설·experiment_report.md 를 데이터 기반으로 재작성, 원본 MNIST 선택 트랙 `examples/mnist.py` He **93.76%** (`report/` 미러 포함) | 8 | T8 | ☑ |
| A6-1-T11 | README·리팩·채점 | `README.md`, `scripts/check_mission.py` | **실측**: `scripts/run_all.py` 1커맨드 재현 · `check_mission.py` 8/8 PASS · `cross_check_readme.py` PASS · `MISSION_STRICT=1 pytest` 전부 PASS (README 사용 예시 실행 테스트 포함) | 4 | T10 | ☑ |
| A6-1-T12 | 보너스(Dropout/LeakyReLU/L2) | `examples/digits.py`, `figures/fig3..fig4.png` | **실측**: Tanh/LeakyReLU/ELU/Dropout gradcheck ≤6.91e-9 PASS · Dead ReLU 6.2%→0.0% · Dropout(0.2)+WD(1e-3) 과적합 격차 +1.73%p→**+0.69%p**(Test **98.06%**) | 6 | T11 | ☑ |

## 4. 위험 · Plan B (studylog 04-plan 의 원본 표를 그대로 옮긴 것)

| 위험 | 대응 |
|---|---|
| MNIST 다운로드 불가 | `load_digits` 대체(미션 부록 권장). 이미 실측: he+lr0.5 → 92.50%. 리포트에 대체 사유·결과 명시 |
| torch/numba 없음 | 순수 NumPy. float64 강제 |
| 1e-7 미달 | 순서: ①float32 아님 확인 ②ε ③`+=` 누적 확인 ④브로드캐스트 합 누락(sum/reshape) ⑤손계산 자체 오류(두 번 겪음) |
| XOR 100ep 미달 | 층 8로 확장·lr 상향·bias 초기화 → 35%→100% 실측 순서 그대로 활용 |
| 시간 초과 | 보너스·P6(원본 MNIST) 삭제. P2·P5는 절대 유지 |

## 5. 진행 규칙 (세 개만)

1. 검증 파일(테스트·표)을 **먼저** 만든다. `tests/` 가 이 레포의 1번 산출물이다.
2. 리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일(`reports/*`)에서 복사한다. 예상치는 '예상'으로 적는다.
3. 명세 최소치에 못 미치면 숨기지 않고 갭 표를 README에 둔다.

