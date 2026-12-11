<!-- codyssey-links:start -->
> **Codyssey A6-1** · [과제 정의서](https://github.com/giyeop-cody/codyssey-taskmap/tree/main/A6-1) · [학습과정 기록](https://github.com/giyeop-cody/codyssey-A6-1-studylog) · [코스 허브](https://github.com/giyeop-cody/codyssey-A-studylog-hub)
<!-- codyssey-links:end -->

<div align="center">

# A6-1 · NumPy AutoGrad 엔진

**프레임워크 없이 자동 미분 엔진을 직접 만들고, 검증과 실험으로 학습 실패 원인을 진단하는 제출물**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-26%20passed-3fb950)](#-검증)
[![Gates](https://img.shields.io/badge/gates-4%2F4%20pass-3fb950)](#1-통과-게이트-요약-g1g4-및-핵심-실측-수치)
[![Docs](https://img.shields.io/badge/docs-8개-58a6ff)](docs/)
[![제출 상태](https://img.shields.io/badge/제출%20상태-요구%204%20충족-3fb950)](docs/01-과제-정의.md#2-요구-사항-대응표)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

[**발표 자료**](https://giyeop-cody.github.io/codyssey-A6-1-mission/) · [**문서**](docs/) · [**결과**](docs/04-결과.md) · [**재현**](docs/07-재현-가이드.md)

</div>

---

## 0. 프로젝트 개요

외부 딥러닝 프레임워크(PyTorch, TensorFlow) 없이 **오직 NumPy(`float64`)만으로** 동적 계산 그래프 기반 자동 미분 엔진(`Tensor`), 신경망 레이어(`Linear`, `ReLU`, `Sigmoid`, `Softmax`, `Tanh`, `LeakyReLU`, `ELU`, `Dropout`), 손실 함수(`MSELoss`, `BCELoss`, `CrossEntropyLoss`), 최적화기(`SGD`, `Adam`), 수치 미분 검증기(`gradient_check.py`)를 밑바닥부터 구현하고, **XOR 비선형 분리**와 **MNIST 소형판(`load_digits`, G4 판정) + 원본 MNIST(선택 트랙)** 다중 분류로 검증한 미션 레포지토리다.

- **목적**: 딥러닝 프레임워크 내부(계산 그래프·연쇄 법칙·초기화)를 직접 만들고, *구현 → 검증(gradient check) → 실험(초기화 비교)* 순서로 "학습이 왜 실패하는가"를 진단할 수 있게 한다.
- **구조 한눈에 보기**: `core`(`src/engine` — Tensor·AutoGrad·gradcheck) 위에 `nn`(`src/nn` — 초기화·레이어·손실)이 올라가고, `optim`(`src/nn/optims.py` — SGD·Adam)은 `Tensor` 의 `data`/`grad` 만 읽고 쓴다. 자세한 의존 관계는 [§3-1](#3-1-모듈-구조--core--nn--optim-의존-관계).

### 과제 소개

**A6-1 · AI의 속 엔진(두뇌)을 내 손으로 직접 만들어보기** — AI/SW 심화(Advanced) · 딥러닝 엔진·진단 · 80h

딥러닝 모델의 학습 실패는 대부분 보이지 않는 수학적 오류나 초기 설정의 미세한 차이에서 생깁니다.
이 미션은 NumPy만으로 자동 미분 엔진을 구현하는 데서 시작해, 기울기 검증과 가중치 초기화 실험을 통해 견고한 학습 엔진을 구축합니다.

| 난점 | 수치 | 의미 |
|---|---|---|
| **대칭성** | Zero Init Loss `0.6931` 고정, 정확도 `50.0%` | 모든 뉴런이 같은 값을 학습해 학습 자체가 안 됨 |
| **정밀도** | `float32` 최선 `3.74e-05` | 어떤 `eps` 에서도 `1e-7` 기준을 맞출 수 없음 |
| **설정 의존** | He+XOR `h4 lr0.5` 수렴 `35%` vs `h8 lr1.0` `100%` | "He이면 된다"는 문장은 설정 없이는 성립하지 않음 |
| **학습률 의존** | digits 1 Epoch He `lr=0.1` `79.17%` vs `lr=0.5` `92.50%` | 1 Epoch 기준은 초기화만이 아니라 학습률에도 달림 |

그래서 이 제출물은 모델 성능보다 **검증 기준을 세우는 것**에서 시작합니다.

### 미션 요구 4개와 대응

| # | 요구 | 대응 |
|---|---|---|
| 4-1 | Tensor(`data`, `grad`, `_backward`) + `backward()` 연쇄 법칙 | 동적 계산 그래프 + 위상 정렬 역전파 |
| 4-1 | 사칙연산(`+ - * /`)·MatMul 순전파/역전파 | 전 연산 gradcheck 통과 |
| 4-2 | 수치 미분 `grad ≈ [f(x+ε)-f(x-ε)]/(2ε)`, `ε=1e-5` | 중앙차분 + 상대오차 `<= 1e-7` |
| 4-3 | Linear, ReLU, Sigmoid, Softmax 모듈화 | 레이어 7종 + 컨테이너 |
| 4-3 | Zero / Random / He / Xavier 초기화 | 4종 + 참고용 `lecun_fan_in` |
| 4-4 | SGD 및 Adam 옵티마이저 | Momentum·Weight Decay·편향 보정 포함 |
| 4-4 | XOR 문제 해결 및 MNIST 분류 | XOR 20시드 + digits/원본 MNIST |
| 4-4 | 초기화별 Loss 감소 그래프 시각화 | 5장 PNG |

> 요구 4개 전 조항 대응표와 데이터 명세는 [과제 정의](docs/01-과제-정의.md) 에 있습니다.

<br>

## 왜 이 레포를 봐야 하는가

대부분의 딥러닝 제출물은 **잘 나온 숫자**를 보여줍니다. 이 레포는 다르게 시작합니다.

> **"Zero Initialization은 기울기가 0이라서 실패하는 것이 아니다. 모든 뉴런이 같아서 실패한다."**

| 초기화 | Loss @50 | 정확도 | 수렴 |
|---|---|---|---|
| `zero` | `0.6931` | `50.0%` | `0/20` |
| 상수 `0.5` (대조군) | `0.6604` | `75%` | 기울기는 0이 아닌데도 은닉 열 차이 `0.0` 유지 |

여기서 출발해 **왜 실패하는지**(대칭성), **어떻게 증명하는지**(gradient check), **무엇이 고치는지**(He 분산)를 순서대로 풉니다.
결론은 숫자로만 씁니다.

<br>

## 파이프라인

```
config.py (시드·하이퍼파라미터 단일 출처)
      │
      ▼
[P0] 손유도 노트 ─────────── 순전파·역전파 수식·shape 고정
      │
      ▼
[P1] Tensor 코어 ─────────── data/grad/_backward + backward (위상 정렬)
      │
      ▼
[P2] 연산 확장 ───────────── + - * / · matmul · sum · 활성화 6종
      │                     각 연산 gradcheck <= 1e-7
      ▼
[P3] Layer·초기화 ────────── Linear/ReLU/Sigmoid/Softmax + Zero/Random/He/Xavier
      │
      ▼
[P4] 옵티마이저 ───────────── SGD (+Momentum, +Weight Decay) · Adam (+편향 보정)
      │
      ├──────────────┬──────────────┬──────────────┐
      ▼              ▼              ▼              ▼
[P5] XOR 실험    [P6] 분류      [P7] 검증·실험   [P8] 재현 계층
초기화·대칭성    digits/MNIST   리포트·그래프    run_all · record_gates
20시드 수렴      1 Epoch        게이트 판정      check_mission · 대조
      │              │              │              │
      └──────────────┴──────────────┴──────────────┘
                      ▼
            reports/*.json · figures/*.png · reports/*.md
```

<details>
<summary><b>모듈 구성 보기</b></summary>

| 경로 | 역할 |
|---|---|
| `src/engine/` | Tensor·AutoGrad·gradcheck (core) |
| `src/nn/` | 초기화·레이어·손실·옵티마이저 (nn/optim) |
| `scripts/` | 6개 스크립트 — 실행·게이트·점검·대조 |
| `tests/` | 7개 파일 · 26개 테스트 |
| `reports/` | JSON 실측치 + 리포트 **(모든 숫자의 출처)** |
| `figures/` | 5장 PNG |
| `index.html` | 발표 자료 20장 |
| `docs/` | 상세 문서 8편 |

</details>

<br>

## 1. 통과 게이트 요약 (G1–G4) 및 핵심 실측 수치

모든 수치는 `python3 scripts/run_all.py` 실행 시 생성되는 `reports/*.json`, `reports/*.md`, `figures/*.png` 및 `reports/gates.json`의 SHA256 해시와 교차 검증된다(`MISSION_STRICT=1 pytest`, `scripts/cross_check_readme.py`).

| 게이트 | 검증 항목 (판정 기준) | 실측 결과 (`reports/*.json`) | 상태 |
| --- | --- | --- | --- |
| **G1** | 수치 미분(`eps=1e-5`, `float64`) vs 역전파 상대오차 `<= 1e-7` (모든 연산·레이어) | 15개 모듈(`+ - * /`, `matmul`, 레이어 7종, Dropout, 손실 3종, MLP) 최대 상대오차 **`2.169e-08`**, E1 `eps=1e-05` **`7.278e-11`**, `float64` 최선 **`1.54e-10`** vs `float32` 최선 **`3.74e-05`**, 의도적 역전파 버그 **6/6** 탐지 | **PASS** |
| **G2** | Zero Initialization 50 Epoch 학습 실패 재현 + 원인(대칭성) 분리 | `L@0 = 0.6931` -> `L@50 = 0.6931` -> `L@100 = 0.6931` (`acc = 50.0%`), `‖dW1‖ = 0.00e+00`, 20시드 수렴 **`0/20`**; 상수 초기화(0.5) 대조군: 기울기는 0이 아닌데(tanh `2.83e-03`) 은닉 열 차이 `0.0` 유지 → 정확도 75% 상한 | **PASS** |
| **G3** | He Initialization XOR 100 Epoch 내 `Loss < 0.1` (또는 정확도 `>= 95%`) | `2-8-1 ReLU, lr=1.0`: 20시드 **`100%`** (`mean_L100=0.0236`, `acc=100.0%`). 원문이 폭·lr 을 정하지 않으므로 다른 설정도 공개: `h4 lr0.5` **`35%`** (`0.2102`), `h4 lr1.0` **`75%`** (`0.1335`) | **PASS** |
| **G4** | MNIST(소형) 1 Epoch 테스트 정확도 `>= 80%` + 설정 명시 | `load_digits` `64->64->10`, `batch=32`(45 iters): `zero` **`10.28%`**, `he (lr=0.1)` **`79.17%`** (미달) vs `he (lr=0.5)` **`92.50%`** (**PASS**), 5 Epochs+wd **`97.22%`**. 원본 MNIST(60k/10k) `784->128->10`, lr=0.1: He **`93.76%`** | **PASS** |

> **해석 주의 (2026-10-11 검증 감사)**: ① G3 의 `h4 lr0.5` 는 (이전 문서의) "최소 사양"이 아니라 *작은 설정 예시*다 — 원문은 은닉 폭·학습률을 지정하지 않는다. ② G4 의 판정 데이터는 원문 부록이 권장한 `load_digits`(8×8, 1,797장)이며, "MNIST" 를 원본(28×28, 70,000장)으로 읽는 채점자를 위해 `examples/mnist.py` 로 같은 기준을 원본에서도 확인했다. ③ 이전 버전의 `xavier` 라벨은 실제로 `sqrt(1/n_in)` 을 쓰고 있었다 — 지금 `xavier` 는 원문 정의식 `sqrt(2/(n_in+n_out))` 이고, fan-in 변형은 `lecun_fan_in` 으로 분리했다.

---

## 2. 산출물 ↔ 파일 대응

| 원문 산출물 | 파일 |
| --- | --- |
| 1. 프레임워크 소스 (tensor, autograd, layer, optimizer) | `src/engine/tensor.py`, `src/engine/gradcheck.py`, `src/nn/{init,layers,losses,optims}.py` (+ 원문 이름 별칭 `src/{tensor,autograd,layer,optimizer}.py`) |
| 2. 검증 리포트 (gradient_check 실행 로그) | [`reports/verification_report.md`](reports/verification_report.md) ← `python3 gradient_check.py` 의 stdout 원문 |
| 3. 실험 리포트 (Zero vs Random vs He 비교 그래프 + 분석) | [`reports/experiment_report.md`](reports/experiment_report.md) + `figures/fig5_init_comparison_zero_random_he.png` |
| 4. README | 이 문서 (구조 · 설치/실행 · 재현(Seed) · 모듈별 사용 예시) |
| 5. XOR / MNIST 학습 스크립트 | `examples/xor.py`, `examples/digits.py` (load_digits), `examples/mnist.py` (원본 MNIST) |

## 3. 디렉터리 구조

```text
codyssey-A6-1-mission/
├── config.py                        # 시드·하이퍼파라미터 단일 출처 (시드 리터럴 하드코딩 금지)
├── gradient_check.py                # [산출물 2] 전체 모듈 수치 미분 검증 CLI → reports/verification_report.md
├── docs/
│   ├── 01-과제-정의.md              # 미션 개요 · 요구사항 대응표 · 데이터 명세 · 평가 관점
│   ├── 02-파이프라인.md             # 전체 흐름 · 실행 순서 · 모듈 책임 · 재현 계층
│   ├── 03-엔진-설계.md              # Tensor·gradcheck·레이어·초기화·옵티마이저 설계 결정
│   ├── 04-결과.md                   # 전체 비교표 · 그림 해설 · 보너스 실험
│   ├── 05-검증.md                   # 게이트 4종 · 테스트 · 재현성 · 정정 기록
│   ├── 06-한계와-제약.md            # 조건부 충족 · 환경 제약 · 해석상 한계
│   ├── 07-재현-가이드.md            # 클린 클론부터 검증까지 · Seed 설정 · 문제 해결
│   ├── 08-학습-기록.md              # 공부 순서 · 구현 순서 · 학습 내용
│   ├── hand_derivations.md          # 행렬 미분·브로드캐스팅 축소·초기화 분산 보존·수치미분 U-곡선 손유도
│   └── learning-map.md              # 학습기록 레포(codyssey-A6-1-studylog) 동기화 학습 맵
├── src/
│   ├── engine/
│   │   ├── tensor.py                # [4-1] Tensor (data, grad, _backward, backward, unbroadcast)
│   │   └── gradcheck.py             # [4-2] 중앙차분 수치 미분, eps 스윕(E1), dtype 비교(E4), 버그 변이(E0)
│   ├── nn/
│   │   ├── init.py                  # [4-3] zero, random N(0,1), he N(0,sqrt(2/n_in)), xavier N(0,sqrt(2/(n_in+n_out))), lecun_fan_in
│   │   ├── layers.py                # [4-3, 5-1, 5-2] Linear, ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU, Dropout, MLP
│   │   ├── losses.py                # [4-4] MSE, BCE, CrossEntropy (log-softmax 로 정확 계산)
│   │   └── optims.py                # [4-4, 5-1] SGD (+Momentum, +Weight Decay), Adam (+Bias Correction, +Weight Decay)
│   └── tensor.py · autograd.py · layer.py · optimizer.py   # 원문 §2-1 이름 별칭 모듈
├── examples/
│   ├── xor.py                       # [G2, G3] XOR 초기화·대칭성·옵티마이저·심층 기울기 실험
│   ├── digits.py                    # [G4, 보너스] load_digits 1에폭 + Dropout/Weight Decay/활성화 실험
│   ├── mnist.py                     # [선택] 원본 MNIST 1에폭 (data/mnist/ 에 다운로드, 오프라인이면 건너뜀)
│   └── demo_zero_init.py            # 1초 라이브 시연: Zero vs Random vs He
├── figures/                         # fig1 gradcheck · fig2 XOR init · fig3 optimizer · fig4 digits · fig5 Zero/Random/He
├── reports/                         # *.json 실측치, verification_report.md, experiment_report.md, 세부 리포트, gates.json
├── report/                          # reports/*.md 사본 (원문 §2-1 의 report/ 경로 호환)
├── scripts/
│   ├── run_all.py                   # 전체 파이프라인 (검산 → XOR → digits → MNIST → 그래프 → 리포트 → 게이트)
│   ├── record_gates.py              # G1..G4 판정 및 산출물 SHA256 기록
│   ├── check_requirements.py        # 원문 필수·보너스·산출물 항목 검사
│   ├── cross_check_readme.py        # README 수치 ↔ JSON 실측치 대조
│   └── check_mission.py             # 8단계 종합 자체 검증
└── tests/                           # 게이트·엔진·버그 변이·산출물·레포 규칙 테스트 (pytest)
```

### 3-1. 모듈 구조 — core / nn / optim 의존 관계

원문 §8 의 `core/nn/optim` 은 이 레포에서 아래 파일에 대응한다. 화살표는 *import 하는 쪽 → import 되는 쪽* 이다(순환 의존 없음).

| 계층 | 파일 | 역할 | 의존하는 것 |
| --- | --- | --- | --- |
| **core** | `src/engine/tensor.py` | `Tensor`(`data`, `grad`, `_backward`), 사칙연산·`matmul`·활성화 연산, `backward()`(위상 정렬 + 연쇄 법칙), `unbroadcast` | NumPy 만 |
| **core** (검증) | `src/engine/gradcheck.py` | 중앙차분 수치 미분, 상대오차, 전체 검증 스위트 | `tensor`, (스위트가 검사 대상으로) `nn.layers`·`nn.losses` |
| **nn** | `src/nn/init.py` | Zero / Random / He / Xavier (+ LeCun) 초기화 | NumPy 만 |
| **nn** | `src/nn/layers.py` | `Linear`, `ReLU`, `Sigmoid`, `Softmax`, `Tanh`, `LeakyReLU`, `ELU`, `Dropout`, `Sequential`, `MLP` | `core.tensor`, `nn.init` |
| **nn** | `src/nn/losses.py` | `MSELoss`, `BCELoss`, `CrossEntropyLoss` | `core.tensor` |
| **optim** | `src/nn/optims.py` | `SGD`(+Momentum, +Weight Decay), `Adam`(+Bias Correction, +Weight Decay) | `core.tensor` (파라미터의 `data`/`grad` 만 사용) |

```text
          examples/*.py · gradient_check.py · scripts/run_all.py
                 │                │                 │
                 ▼                ▼                 ▼
   optim (nn/optims.py)    nn (layers · losses)   core.gradcheck
                 │           │          │              │
                 │           ▼          │              │
                 │       nn/init.py     │              │
                 ▼                      ▼              ▼
              core (engine/tensor.py: Tensor · backward · unbroadcast) ── NumPy
```

- 학습 한 스텝의 흐름: `optimizer.zero_grad()` → `model(x)` (nn 이 core 연산으로 그래프 생성) → `loss.backward()` (core 가 연쇄 법칙으로 각 파라미터 `grad` 채움) → `optimizer.step()` (optim 이 `data -= f(grad)`).
- `src/{tensor,autograd,layer,optimizer}.py` 는 원문 §2-1 의 모듈 이름으로 같은 객체를 다시 내보내는 별칭이다.

---

## 4. 설치 및 실행 방법

### 설치 방법

```bash
# Python 3.10+ (원문 §6). 검증 환경: Linux Python 3.12 / NumPy 1.26, Windows·Python 3.13 / NumPy 2.x
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 실행 방법 (순서대로)

```bash
# 1. 전체 실험·그래프·리포트·게이트 일괄 생성 (약 30초, 원본 MNIST 다운로드 포함)
python3 scripts/run_all.py

# 2. 개별 실행 (원하는 것만)
python3 gradient_check.py        # G1: 15개 모듈 수치 미분 검증 → reports/verification_report.md
python3 examples/xor.py          # G2, G3: Zero 실패 재현·대칭성 대조군·20시드 수렴
python3 examples/digits.py       # G4, 보너스: load_digits 1에폭 + 정규화·활성화 실험
python3 examples/mnist.py        # 선택: 원본 MNIST 1에폭 (인터넷 필요, 없으면 건너뜀)
python3 examples/demo_zero_init.py   # 1초 시연: Zero/Random/He 의 loss·‖dW1‖·은닉 열 차이

# 3. 검증
MISSION_STRICT=1 python3 -m pytest -q
python3 scripts/check_mission.py
python3 scripts/check_requirements.py
python3 scripts/cross_check_readme.py
```

### 4-1. 재현 방법 (Seed 설정)

- **모든 난수는 `config.py` 의 상수에서만 나온다.** 코드에서 `np.random.seed()` 전역 상태는 쓰지 않고, 매 실험마다 `np.random.default_rng(<config 상수>)` 로 독립 생성기를 만든다(`tests/test_repo_shape.py` 가 `seed=<숫자>` 리터럴을 금지).

| 상수 (`config.py`) | 값 | 쓰이는 곳 |
| --- | --- | --- |
| `DEFAULT_SEED` | `0` | 가중치 초기화 기본값, digits/MNIST 학습·셔플, XOR 20시드의 시작점(`DEFAULT_SEED + s`, `s = 0..19`) |
| `NUM_XOR_SEEDS` | `20` | XOR 수렴률 시드 개수 |
| `GRADCHECK_SEED` · `PROBE_RNG_SEED` · `DROPOUT_GRADCHECK_SEED` | `0` · `0` · `12345` | gradcheck 입력·eps 스윕·Dropout 마스크 |
| `SPLIT_SEED` | `42` | load_digits train/test 분할 (`stratify`, test 20%) |
| `E2_FIXED_SEED` · `OPT_CMP_SEED` · `BCAST_SEED` | `1` · `4` · `7` | XOR 단일 시드 재현, 옵티마이저 비교, 브로드캐스트 검사 |

- **같은 환경이면 바이트 단위로 재현된다**: `python3 scripts/run_all.py` 를 두 번 돌리면 `reports/*.json`·`figures/*.png` 의 SHA256 이 같다(`reports/gates.json` 에 기록, `check_mission.py` 가 대조). 단 `verification_report.md` 는 실행 환경(Python/NumPy 버전)을 기록하므로 다른 머신에서는 그 줄이 달라진다.
- **시드를 바꿔 보려면** `config.py` 의 `DEFAULT_SEED` 를 바꾸고 `run_all.py` 를 다시 돌린다. 이때 `tests/test_gates.py` 의 회귀 고정값(예: `79.17%`)은 실패하는 것이 정상이다 — 게이트 기준 자체(`<= 1e-7`, `>= 80%` 등)는 `check_requirements.py` 가 따로 검사한다.
- **실험 순서도 결과의 일부다**: 같은 생성기에서 뽑는 순서가 바뀌면 숫자가 달라진다(예: gradcheck 모듈은 목록 끝에만 추가한다).

---

## 5. 사용 예시 (Tensor 생성 → 연산 → backward, 모듈 API)

아래 코드 블록은 `tests/test_readme_examples.py` 가 그대로 실행해 검증한다.

### 5-1. `Tensor` — 동적 계산 그래프와 역전파 (`src/engine/tensor.py`)

```python
import numpy as np
from src import Tensor

a = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
b = Tensor(np.array([10.0, 20.0]), requires_grad=True)     # (2,) → (2, 2) 로 브로드캐스트
c = ((a * b + a) / (b - 5.0)) @ Tensor(np.ones((2, 1)))
loss = c.sum()
loss.backward()            # 위상 정렬 역순으로 각 노드의 _backward() 호출
print(a.grad.shape, b.grad.shape)   # (2, 2) (2,)  ← 브로드캐스트된 축은 합으로 축소(unbroadcast)
```

### 5-2. 수치 미분 검증 (`src/engine/gradcheck.py`)

```python
import numpy as np
from src import gradcheck_tensor

rng = np.random.default_rng(0)
res = gradcheck_tensor(
    lambda t: ((t[0] @ t[1]).relu() ** 2).sum(),
    [rng.normal(size=(3, 4)), rng.normal(size=(4, 2))],
    names=["X", "W"], eps=1e-5, tol=1e-7,
)
print(res["passed"], f"{res['max_rel_error']:.2e}")
```

### 5-3. 레이어와 가중치 초기화 (`src/nn/layers.py`, `src/nn/init.py`)

```python
import numpy as np
from src import Tensor, Linear, ReLU, Softmax, Sequential, Dropout, initialize_weights

W = initialize_weights(784, 128, method="he", rng=np.random.default_rng(0))
print(round(float(W.std()), 3), round(float(np.sqrt(2 / 784)), 3))   # 0.051 0.051  (표본 std ≈ 이론 σ)

rng = np.random.default_rng(0)
model = Sequential([Linear(64, 32, init="he", rng=rng), ReLU(), Dropout(p=0.2, rng=rng),
                    Linear(32, 10, init="xavier", rng=rng), Softmax()])
model.eval()               # Dropout 끄기 (train() 으로 다시 켬)
probs = model(Tensor(np.zeros((5, 64))))      # 레이어 입력은 Tensor
print(probs.data.shape, np.allclose(probs.data.sum(axis=1), 1.0))
```

### 5-4. 손실과 옵티마이저로 XOR 학습 (`src/nn/losses.py`, `src/nn/optims.py`)

```python
import numpy as np
from src import Tensor, Linear, ReLU, Sigmoid, Sequential, SGD, Adam, bce_loss

x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = Tensor([[0.0], [1.0], [1.0], [0.0]])
rng = np.random.default_rng(0)
model = Sequential([Linear(2, 8, init="he", rng=rng), ReLU(), Linear(8, 1, init="he", rng=rng), Sigmoid()])
optimizer = SGD(model.parameters(), lr=1.0)        # 또는 Adam(model.parameters(), lr=0.05)

for epoch in range(100):
    optimizer.zero_grad()  # grad 는 += 로 누적되므로 매 스텝 0 으로 초기화
    loss = bce_loss(model(x), y)
    loss.backward()
    optimizer.step()
print(f"{float(loss.data):.4f}")
```

---

## 6. 실험 결과 요약 및 핵심 분석

**요약** — ① Gradient Check: 15개 모듈 모두 상대오차 `<= 1e-7` 로 **통과**(최대 `2.169e-08`). ② 초기화: **Zero** 는 대칭성 때문에 50·100 에폭 후에도 Loss `0.6931` 에서 멈춰 **수렴 실패**, **Random** N(0,1) 은 XOR 에서는 수렴하지만 fan-in 이 큰 MNIST 에서 초기 Loss 가 폭주(첫 스텝 `109.9386`)해 느리고, **He** 는 ReLU 에 맞춘 분산으로 XOR 20시드 모두 100 에폭 안에 Loss `< 0.1`, MNIST 1 에폭 정확도 `>= 80%` 를 달성했다.


### 6-1. 수치 미분(Gradient Checking) 검증 (G1) — [`reports/verification_report.md`](reports/verification_report.md)

중앙 차분 $\frac{f(x + \varepsilon e_i) - f(x - \varepsilon e_i)}{2\varepsilon}$ (`eps = 1e-5`, `float64`) 와 역전파의 상대오차는 15개 모듈 전체에서 최대 **`2.169e-08`** (`<= 1e-7`).

![Gradient Check & Precision Analysis](figures/fig1_gradcheck_eps_dtype.png)

- **모듈별 (`eps=1e-5`)**: `BroadcastAddMulSub` `8.059e-09` / `Division` `2.797e-09` / `MatMul` `1.390e-09` / `Linear` `2.169e-08` / `ReLU` `2.024e-11` / `Sigmoid` `4.829e-10` / `Tanh` `6.905e-09` / `LeakyReLU` `1.329e-09` / `ELU` `4.943e-10` / `Softmax` `5.703e-09` / `Dropout` `1.894e-10` / `MSELoss` `8.796e-10` / `BCELoss` `2.493e-10` / `CrossEntropyLoss` `2.988e-09` / `MLP_EndToEnd` `8.304e-09`
- **`eps` 스윕 U-곡선 (E1, 절단오차 $O(\varepsilon^2)$ vs 반올림오차 $O(\varepsilon_m/\varepsilon)$)**: `1e-03` `4.693e-07` (FAIL) -> `1e-04` `4.692e-09` -> **`1e-05` `7.278e-11` (최적)** -> `1e-06` `3.926e-10` -> `1e-07` `2.488e-09` -> `1e-08` `3.225e-08`
- **`float64` vs `float32` (E4)**: `float64` 최선 **`1.54e-10`** (`eps=1e-05`; BLAS 구현에 따라 `1e-10` 자릿수에서 달라진다 — 이전 Windows 실행 `1.07e-10`), `float32` 최선 **`3.74e-05`** (`eps=1e-02`) — `float32` 로는 어떤 `eps` 에서도 `1e-7` 불가.
- **의도적 버그 6종 탐지 (E0)**: bias 축소 shape 오류, dW 부호, ReLU 마스크 반전, MSE `1/N` 누락, Softmax 대각만, **`grad = ...` (누적 `+=` 대신 덮어쓰기)** → 모두 상대오차 `> 1e-7` 로 잡힘(정상 구현 `4.17e-10`).
- *정정 기록*: CrossEntropy 를 clip 없는 log-softmax 로 바꾼 뒤 CE 상대오차가 `5.224e-10` → `2.988e-09` 로 커졌다. 손실값이 커지면서(clip 이 사라짐) 중앙차분의 반올림 오차가 커진 것이며 기준(`1e-7`) 대비 30배 이상 여유가 있다.

### 6-2. 가중치 초기화: Zero vs Random vs He (G2, G3) — [`reports/experiment_report.md`](reports/experiment_report.md)

![Zero vs Random vs He](figures/fig5_init_comparison_zero_random_he.png)

| 초기화 (XOR `2-8-1` ReLU, lr=1.0, 20시드 평균) | Loss @1 | @5 | @10 | @50 | @100 | Converged? (100에폭 Loss<0.1) |
| --- | --- | --- | --- | --- | --- | --- |
| `zero` | `0.6931` | `0.6931` | `0.6931` | `0.6931` | `0.6931` | **No (Stuck)** `0/20` |
| `random` N(0,1) | `1.0399` | `0.6035` | `0.4565` | `0.1008` | `0.0556` | Yes, 평균이 51 에폭에 0.1 아래 · `19/20` |
| `he` N(0, sqrt(2/n_in)) | `0.8113` | `0.6105` | `0.4949` | `0.0773` | `0.0236` | Yes, 평균이 45 에폭에 0.1 아래 · `20/20` |

1. **Zero 는 완전히 실패한다 (G2)**: $W=0$ 이면 $\hat y = \sigma(0) = 0.5$, $L = \ln 2 = 0.6931$. 역전파에서 $\delta_1 = \delta_2 W_2^\top \odot \phi'(z_1) = 0$ ($W_2 = 0$) 이므로 $\nabla_{W_1} L = 0$, 출력 편향도 양성 2·음성 2 의 기울기가 상쇄되어 0 → 50·100 에폭 후에도 `0.6931`, 정확도 `50.0%`, 20시드 `0/20`.
2. **진짜 원인은 대칭성이다 (대조군)**: "기울기가 0 이라서" 와 "모든 뉴런이 같아서" 를 분리하려고 모든 가중치를 **0.5 로 같게** 초기화했다. 기울기는 0 이 아니고(tanh 최소 `‖dW1‖ = 2.83e-03`) 손실도 줄지만(1000 에폭 후 `0.4852`), 은닉 8개의 열 차이는 끝까지 `0.0` → 8개가 1개처럼 움직여 정확도 `75%` 에서 막힌다. Random/He 는 서로 다른 값으로 시작해 이 대칭을 처음부터 깬다.
3. **Random vs He**: 얕은 XOR 에서는 차이가 작다(평균 곡선이 0.1 아래로 내려가는 에폭 Random `51` vs He `45`). 구조적 이유가 있다 — XOR 첫 층은 $n_{in}=2$ 라 He 의 $\sqrt{2/2}=1$ 이 Random $N(0,1)$ 과 **완전히 같다**(같은 시드면 $W_1$ 도 같다). 다른 것은 출력층뿐($\sqrt{2/8}=0.5$ vs 1). 차이는 fan-in 이 커질수록 드러난다 — 첫 스텝 손실이 load_digits(fan-in 64) Random **`29.3696`** vs He `2.4119`, 원본 MNIST(fan-in 784) Random **`109.9386`** vs He `2.3896`. 분산 1 의 가중치는 사전활성 분산을 $n_{in}$ 배 키워 Softmax 를 포화시킨다(확신에 찬 오답).
4. **He 가 ReLU 에 맞는 이유**: ReLU 는 입력의 절반을 0 으로 만들어 $E[\phi(z)^2] = \tfrac12 Var(z)$. $Var(W) = 2/n_{in}$ 이면 $Var(z^{(l+1)}) = n_{in} \cdot Var(W) \cdot \tfrac12 Var(z^{(l)}) = Var(z^{(l)})$ 로 층마다 분산이 보존된다.
5. **G3 설정별 결과**: `he+relu h8 lr1.0` **`100%`** (`0.0236`), `h16` `100%` (`0.0187`), `he+tanh h8` `100%` (`0.0286`), `lecun_fan_in+tanh h8` `100%` (`0.0366`), `xavier+tanh h8` `95%` (`0.0495`, 정확도 `100.0%`), `random+relu h8` `95%` (`0.0556`), 작은 설정 `h4 lr0.5` `35%` (`0.2102` — 은닉 4개 중 일부가 Dead ReLU 가 되는 시드가 많다), `h4 lr1.0` `75%`.

![XOR Initialization & Convergence](figures/fig2_xor_init_comparison.png)

6. **깊이에 따른 기울기 폭주 vs 보존 (선형층, 폭 16, 20시드)**: `random (std=1.0)` 의 $\|\nabla_{W_1} L\|_F$ 는 `6.17e+01` ($L=2$) -> `3.67e+03` -> `3.69e+06` -> **`2.34e+12`** ($L=20$), 원문 정의식 `xavier` ($\sqrt{2/(n_{in}+n_{out})} = \sqrt{1/d}$) 는 `1.54e+01` -> `1.43e+01` -> `1.41e+01` -> **`8.51e+00`** 으로 보존. 활성화 없는 선형층에 `he` ($\sqrt{2/d}$) 를 쓰면 층마다 분산이 2배가 되어 $L=20$ 에서 `6.16e+03` (He 의 2배 보정은 ReLU 가 있을 때만 맞다).

### 6-3. 옵티마이저(SGD vs Adam) 및 활성화 함수 비교 (보너스 5-2)

![Optimizer & Activation Comparison](figures/fig3_optimizer_and_activations.png)

- **XOR (`2 -> 8 -> 1`, He+ReLU, 100 Epochs)**: `sgd(lr=0.1)` `L@100 = 0.5913` (`acc 0.75`) / `sgd(lr=0.5)` `0.1155` / `adam(lr=0.01)` `0.4233` / `adam(lr=0.05)` `0.0198` / `adam(lr=0.10)` `0.0054`.
- Adam 은 $\hat m_t / (\sqrt{\hat v_t} + \epsilon)$ 로 파라미터별 스텝 크기가 대략 `lr` 로 정규화되므로, `lr=0.01` 에서는 100 스텝 이동량이 작아 느리고 `lr=0.05~0.10` 에서 가장 빠르다. ($m$ = Momentum 의 1차 모멘트, $v$ = RMSProp 의 2차 모멘트, `src/nn/optims.py` `Adam.step`)

### 6-4. MNIST 1 Epoch 검증 (G4) 및 정규화 실험 (보너스 5-1·5-2)

![Digits 1-Epoch & Regularization](figures/fig4_digits_training_and_regularization.png)

- **load_digits 1 Epoch (`batch_size=32`, 45 iterations) — G4 판정**:
  - `zero`: `lr=0.1` **`10.28%`** / `lr=0.5` **`10.28%`** (한 클래스만 예측)
  - `random`: `lr=0.1` **`78.33%`** (`loss 29.3696 -> 1.7339`) / `lr=0.5` **`85.28%`**
  - `xavier` ($\sqrt{2/(n_{in}+n_{out})}$, 원문 정의): `lr=0.1` **`77.50%`** (`loss 2.3274 -> 1.2848`) / `lr=0.5` **`91.94%`**
  - `lecun_fan_in` ($\sqrt{1/n_{in}}$): `lr=0.1` **`73.06%`** / `lr=0.5` **`91.39%`**
  - `he` ($\sqrt{2/n_{in}}$): `lr=0.1` 은 45 스텝 이동량 부족으로 **`79.17%`** (기준 미달), `lr=0.5` 에서 **`92.50%`** (`loss 2.4119 -> 0.3484`) 로 통과. 5 Epochs + `weight_decay=1e-3` **`97.22%`**.
  - → 1 Epoch 기준은 초기화만이 아니라 학습률에도 달려 있다(`lr=0.5` 로 명시).
- **원본 MNIST 1 Epoch (선택 트랙, [`reports/mnist_report.md`](reports/mnist_report.md))**: 60,000/10,000장, IDX 파싱 → NumPy `/255`, `784 -> 128 (ReLU) -> 10`, SGD `lr=0.1`, batch `64` (938 steps): `zero` **`11.35%`**, `random` **`88.00%`**, `he` **`93.76%`** (≥ 80% PASS).
- **보너스 5-1 (Inverted Dropout + L2 Weight Decay, 10 Epochs)**:
  - `baseline`: Train `99.23%`, Test `97.50%`, 격차 **`+1.73%p`**, 가중치 노름 `17.53`
  - `l2_weight_decay (1e-3)`: Train `99.03%`, Test `97.50%`, 격차 **`+1.53%p`**, 노름 `15.19`
  - `inverted_dropout (0.2)`: Train `98.96%`, Test `97.78%`, 격차 **`+1.18%p`**
  - `dropout+weight_decay`: Train `98.75%`, Test **`98.06%`**, 격차 **`+0.69%p`**, 노름 `15.65`
- **보너스 5-2 (ReLU / LeakyReLU / ELU / Tanh / Sigmoid)**: `ReLU` 는 은닉 뉴런 **`6.2%`** 가 테스트셋 전체에서 0(Dead ReLU), `LeakyReLU`·`ELU` 는 **`0.0%`**. 1 Epoch 정확도 ReLU/LeakyReLU/ELU 모두 `92.50%`, Tanh(xavier) `92.22%`, Sigmoid(xavier) `62.22%`; 5 Epochs ReLU `97.22%` / LeakyReLU `96.94%` / ELU `96.39%`.

---

## 7. 알려진 한계

- `Tensor.backward()` 는 **중간 노드의 grad 를 0 으로 되돌리지 않는다**. 같은 그래프에서 `backward()` 를 두 번 부르면 중간 노드에 남은 grad 위에 다시 더해져, 잎 노드 grad 가 단순 2배가 아니라 더 커진다(실측: `a=2, b=3a, L=b²` 에서 1회 `36`, 2회째 `144`; PyTorch 식 누적이면 `72`). 학습 루프에서는 매 스텝 순전파로 그래프를 새로 만들고 `optimizer.zero_grad()` 로 파라미터 grad 를 비우므로 영향이 없다(5-4 예시, `tests/test_engine_and_layers.py` 의 누적 테스트).
- XOR 표의 `@100` 은 100번째 업데이트 *직전* 손실이다(`losses[99]`).
- `report/` 는 `reports/*.md` 의 사본이다(원문 §2-1 경로 호환).


## 8. 개발 환경 · 제약 사항 준수 (원문 §6·§7)

| 원문 | 이 레포 |
| --- | --- |
| Python 3.10 이상 | 3.10+ 문법만 사용, 의존성은 `requirements.txt`. Python 3.12·3.13 에서 실행 확인 |
| 실제 구현은 NumPy 만 (PyTorch·TensorFlow 금지) | `src/` 의 import 는 NumPy·표준 라이브러리·`config.py` 뿐이다. `torch`/`tensorflow` import 0건 |
| 데이터 로더 직접 구현 (`torch.utils.data` 금지) | `examples/digits.py`·`examples/mnist.py` 가 `rng.permutation` 으로 셔플하고 `for start in range(0, N, batch_size)` 로 미니배치를 직접 자른다 |
| 외부 데이터셋은 UBYTE/CSV 를 직접 파싱 (다운로드는 `urllib`/`gzip` 허용) | `examples/mnist.py` 가 `urllib.request` 로 받고 `gzip` 으로 풀어 IDX 헤더를 `struct.unpack` → `np.frombuffer` 로 직접 파싱 |
| (부록) `load_digits()` 사용 시 NumPy 배열로 변환해 사용 | `sklearn.datasets.load_digits` 는 *데이터 출처*로만 쓰고 즉시 NumPy `float64` 배열로 바꾼다. sklearn 은 `train_test_split`(층화 분할)에만 쓰며, 모델·미분·학습·배치 로직에는 쓰지 않는다 |

## 9. 검증·개선 기록

- [과제 정의](docs/01-과제-정의.md) · [파이프라인](docs/02-파이프라인.md) · [엔진 설계](docs/03-엔진-설계.md) · [결과](docs/04-결과.md) · [검증](docs/05-검증.md) · [한계와 제약](docs/06-한계와-제약.md) · [재현 가이드](docs/07-재현-가이드.md) · [학습 기록](docs/08-학습-기록.md)
- [평가 항목 대조 후 개선](docs/evaluation-improvements.md) · [독립 재검증 기록](docs/independent-reverification.md)
- 2026-12-08: 원문 갱신(§6 개발 환경, §7 제약 사항, §8 결과 예시) 반영 — README 필수 섹션(개요·설치·실행·모듈 구조·사용 예시·실험 결과 요약), 검증 로그의 `Analytic / Numerical / Diff` 형식, 실험 리포트의 `Epoch 5 / 50 Loss · Converged?` 표를 추가했다.

---

## 핵심 결과

<table>
<tr>
<td width="25%" align="center">

**Gradient Check**
### 2.169e-08
<sub>15개 모듈 · 기준 1e-7</sub>

</td>
<td width="25%" align="center">

**Zero 실패**
### 0.6931
<sub>Loss 고정 · 0/20 수렴</sub>

</td>
<td width="25%" align="center">

**He XOR**
### 100%
<sub>20시드 · mean 0.0236</sub>

</td>
<td width="25%" align="center">

**MNIST 1 Epoch**
### 92.50%
<sub>digits He lr=0.5</sub>

</td>
</tr>
</table>

**그리고 정직한 반전 하나** — He `lr=0.1` 에서는 기준을 못 넘깁니다.

| 비교 | 1 Epoch 정확도 | 판정 |
|---|---|---|
| He `lr=0.1` vs **기준 80%** | `79.17%` < 80% | **미달** |
| He `lr=0.5` vs **기준 80%** | `92.50%` >= 80% | **통과** |

<br>

## 시각 자료

각 그림이 **무엇을 그린 것인지, 어떻게 읽는지** 함께 적었습니다.

### ① Gradient Check — `figures/fig1_gradcheck_eps_dtype.png`

<img src="figures/fig1_gradcheck_eps_dtype.png" width="900">

**무엇을 그린 것인가** — eps 를 바꿔가며 수치 미분 오차가 어떻게 변하는지(U-곡선), `float64` 와 `float32` 의 정밀도 한계, 15개 모듈 전수 검증을 그린 3패널 그림입니다.

| 축 / 요소 | 의미 |
|---|---|
| **X축 (A)** | 수치 미분 step size `eps` (로그 스케일) |
| **Y축 (A)** | 상대오차 — 왼쪽은 절단오차, 오른쪽은 반올림오차가 지배 |
| **Y축 (B)** | `float32` 는 어떤 `eps` 에서도 `1e-7` 선 아래로 못 내려감 |
| **X축 (C)** | 15개 모듈의 최대 상대오차 — 전부 `1e-7` 선 왼쪽 |

**어떻게 읽는가**
- **U-곡선의 바닥(`eps=1e-05`, `7.278e-11`)이 최적입니다.** 왼쪽(`eps` 큼)은 절단오차, 오른쪽(`eps` 작음)은 반올림오차가 지배합니다.
- **`float32` 최선 `3.74e-05` 는 기준(`1e-7`)의 370배 위입니다.** gradcheck 는 `float64` 로 해야 합니다.
- 15개 모듈 중 가장 큰 `Linear` 도 `2.169e-08` 로 기준 대비 4배 이상 여유가 있습니다.

### ② XOR 초기화 — `figures/fig2_xor_init_comparison.png`

<img src="figures/fig2_xor_init_comparison.png" width="900">

**무엇을 그린 것인가** — 같은 `2-8-1` ReLU 네트워크에서 초기화만 바꾼 Loss 곡선, 설정별 20시드 달성률, 깊이에 따른 기울기 노름을 그린 3패널 그림입니다.

| 축 / 요소 | 의미 |
|---|---|
| **X축 (A)** | Epoch (0~100) |
| **Y축 (A)** | BCE Loss (20시드 평균) |
| **Y축 (B)** | `Loss < 0.1` 달성률 — `h8 lr1.0` `100%` vs `h4 lr0.5` `35%` |
| **Y축 (C)** | 깊이 `L` 에 따른 `‖dW1‖` — std 1.0 은 폭주, Xavier 는 보존 |

**어떻게 읽는가**
- **Zero 는 수평선(`0.6931`)입니다.** 학습이 시작되지 않는 것이 그대로 보입니다.
- 달성률 막대는 **설정 의존**을 숨기지 않습니다. `h4 lr0.5` `35%` 가 그대로 있습니다.
- 깊이 패널은 초기화 순서가 앞인 이유입니다. 분산이 층마다 곱해지기 때문입니다.

### ③ 옵티마이저·활성화 — `figures/fig3_optimizer_and_activations.png`

<img src="figures/fig3_optimizer_and_activations.png" width="640">

**무엇을 그린 것인가** — SGD vs Adam 의 XOR Loss 곡선과 보너스 활성화 함수의 비교입니다.

**어떻게 읽는가**
- Adam `lr=0.10` `0.0054` 가 가장 빠릅니다. `lr=0.01` 은 100 스텝 이동량이 작아 오히려 느립니다.
- "Adam 이 항상 빠르다"는 오해입니다. 작은 문제에서는 학습률 튜닝 부담이 있습니다.

### ④ digits·정규화 — `figures/fig4_digits_training_and_regularization.png`

<img src="figures/fig4_digits_training_and_regularization.png" width="640">

**무엇을 그린 것인가** — 초기화 × 학습률의 1 Epoch 정확도와 Dropout/L2 정규화의 일반화 격차를 그린 그림입니다.

**어떻게 읽는가**
- `lr=0.1` 에서는 He 도 `79.17%` 로 미달입니다. 1 Epoch 기준은 학습률과 함께 성립합니다.
- Dropout+Weight Decay 는 격차 `+1.73%p` -> `+0.69%p`, Test `98.06%` 로 일반화를 개선합니다.

### ⑤ 필수 비교 — `figures/fig5_init_comparison_zero_random_he.png`

<img src="figures/fig5_init_comparison_zero_random_he.png" width="900">

**무엇을 그린 것인가** — 미션 산출물 3이 요구한 Zero vs Random vs He Loss 감소 비교입니다. XOR 20시드 평균, load_digits 첫 에폭, 원본 MNIST 첫 스텝을 그린 3패널 그림입니다.

| 축 / 요소 | 의미 |
|---|---|
| **X축 (A)** | Epoch (0~100) |
| **Y축 (A)** | XOR BCE Loss (20시드 평균) |
| **Y축 (B·C)** | 첫 스텝 Loss — fan-in 이 커질수록 Random 이 폭발 |

**어떻게 읽는가**
- XOR 에서는 Random/He 차이가 작습니다(0.1 아래 도달 에폭 `51` vs `45`). 첫 층 `n_in=2` 라 He 와 Random 이 같습니다.
- fan-in 이 커지면 격차가 폭발합니다. digits 첫 스텝 Random `29.3696` vs He `2.4119`, MNIST `109.9386` vs `2.3896`.
- 분산 1 의 가중치는 사전활성 분산을 $n_{in}$ 배 키워 Softmax 를 포화시킵니다(확신에 찬 오답).

> 발표 자료에도 같은 해설을 슬라이드에 넣었습니다.

<br>

## 검증

| 검사 | 명령 | 결과 |
|---|---|---|
| 게이트 4종 | `python3 scripts/record_gates.py` | **4 / 4 PASS** |
| 미션 원문 항목 | `python3 scripts/check_mission.py` | **8 / 8 PASS** |
| 자체 항목 | 〃 | **15 / 15 PASS** |
| 문서 숫자 대조 | `python3 scripts/cross_check_readme.py` | **PASS** |
| 테스트 | `MISSION_STRICT=1 python3 -m pytest -q` | **26 passed** |

<details>
<summary><b>게이트가 강제하는 것</b></summary>

| 게이트 | 강제 내용 |
|---|---|
| **G1** 무결성 | 15개 모듈 전수 gradcheck `<= 1e-7` |
| **G2** 실패 재현 | Zero Init 50 Epoch 실패 + 대칭성 원인 분리 |
| **G3** 수렴 | He+XOR 100 Epoch `Loss < 0.1` 달성률(설정 명시) |
| **G4** 분류 | 1 Epoch 정확도 `>= 80%` + 학습률 명시 |

</details>

<br>

## 퀵스타트

```bash
pip install -r requirements.txt
python3 scripts/run_all.py     # 전체 재생성 (~30초)
MISSION_STRICT=1 python3 -m pytest -q   # 26 passed
```

데이터는 `load_digits` (sklearn 내장) 를 쓰므로 별도 준비가 필요 없습니다.
원본 MNIST 는 인터넷이 있을 때만 받습니다.

<details>
<summary><b>발표 자료 보기</b></summary>

```bash
python3 -m http.server 8000   # → http://localhost:8000
```

또는 [배포 주소](https://giyeop-cody.github.io/codyssey-A6-1-mission/) · `index.html` 직접 열기.
</details>

<br>

## 환경과 제약

| 항목 | 내용 |
|---|---|
| Python | **3.10 이상** (3.12 · 3.13 확인) |
| 의존성 | numpy · pandas · matplotlib · scikit-learn (+pytest) |
| 사용 안 함 | PyTorch · TensorFlow |
| 데이터 | `load_digits` (sklearn 내장) + 원본 MNIST IDX 직접 파싱 |

**알려진 제약 3건**

- **조건부 충족**: XOR 수렴과 1 Epoch 기준은 설정(폭·학습률)에 달립니다. 달성률과 학습률을 함께 보고합니다. → [상세](docs/06-한계와-제약.md)
- **BLAS 반올림 차이**: `float64` 최선값의 마지막 자릿수가 환경마다 다릅니다. 게이트 판정에는 영향이 없습니다.
- **`backward()` 2회 호출**: 중간 노드 grad 가 누적됩니다. 학습 루프에서는 매 스텝 그래프를 새로 만들므로 영향이 없습니다.

<br>

## 문서

| # | 문서 | 내용 |
|---|---|---|
| 01 | [과제 정의](docs/01-과제-정의.md) | 미션 개요 · 요구사항 대응표 · 데이터 명세 · 평가 관점 |
| 02 | [파이프라인](docs/02-파이프라인.md) | 전체 흐름 · 실행 순서 · 모듈 책임 · 재현 계층 |
| 03 | [엔진 설계](docs/03-엔진-설계.md) | Tensor·gradcheck·레이어·초기화·옵티마이저 설계 결정 |
| 04 | [결과](docs/04-결과.md) | 전체 비교표 · 그림 해설 · 보너스 실험 |
| 05 | [검증](docs/05-검증.md) | 게이트 4종 · 테스트 · 재현성 · 정정 기록 |
| 06 | [한계와 제약](docs/06-한계와-제약.md) | 조건부 충족 · 환경 제약 · 해석상 한계 |
| 07 | [재현 가이드](docs/07-재현-가이드.md) | 클린 클론부터 검증까지 · Seed 설정 · 문제 해결 |
| 08 | [학습 기록](docs/08-학습-기록.md) | 공부 순서 · 구현 순서 · 학습 내용 |
| — | [발표 자료](index.html) | 20장 슬라이드 |

### 학습 기록

구현에 이르는 과정을 정리했습니다. 공부 순서·구현 순서·학습 내용 세 축입니다.

| 문서 | 내용 |
|---|---|
| [학습 기록](docs/08-학습-기록.md) | 공부 순서 · 구현 순서 · 학습 내용 |
| [손유도 노트](docs/hand_derivations.md) | 수식·차원·경계조건 유도 |
| [학습 맵](docs/learning-map.md) | 단계 · 게이트 · 태스크 진행표 |

<br>

## 기여

이 레포는 미션 제출물이라 외부 기여는 받지 않습니다.
다만 **재현이 안 되는 지점**을 발견하시면 이슈로 알려주세요 — 그게 이 레포가 가장 중요하게 여기는 피드백입니다.

<br>

<div align="center">
<sub>숫자는 <a href="reports/experiment_report.md">reports/</a> 에서만 나옵니다 · 문서의 모든 수치는 스크립트가 대조합니다</sub>
</div>
