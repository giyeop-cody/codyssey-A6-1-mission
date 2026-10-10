<!-- codyssey-links:start -->
> **Codyssey A6-1** · [과제 정의서](https://github.com/giyeop-cody/codyssey-taskmap/tree/main/A6-1) · [학습과정 기록](https://github.com/giyeop-cody/codyssey-A6-1-studylog) · [코스 허브](https://github.com/giyeop-cody/codyssey-A-studylog-hub)
<!-- codyssey-links:end -->

# A6-1 — AI의 속 엔진(두뇌)을 내 손으로 직접 만들어보기 (NumPy AutoGrad & Mini DL Framework)

외부 딥러닝 프레임워크(PyTorch, TensorFlow) 없이 **오직 NumPy(`float64`)만으로** 동적 계산 그래프 기반 자동 미분 엔진(`Tensor`), 신경망 레이어(`Linear`, `ReLU`, `Sigmoid`, `Softmax`, `Tanh`, `LeakyReLU`, `ELU`, `Dropout`), 손실 함수(`MSELoss`, `BCELoss`, `CrossEntropyLoss`), 최적화기(`SGD`, `Adam`), 수치 미분 검증기(`gradient_check.py`)를 밑바닥부터 구현하고, **XOR 비선형 분리**와 **MNIST 소형판(`load_digits`) 다중 분류**로 검증한 미션 레포지토리다.

---

## 1. 통과 게이트 요약 (G1–G4) 및 핵심 실측 수치

모든 수치는 `python3 scripts/run_all.py` 실행 시 생성되는 `reports/*.json`, `reports/*.md`, `figures/*.png` 및 `reports/gates.json`의 SHA256 해시와 교차 검증된다(`MISSION_STRICT=1 pytest`).

| 게이트 | 검증 항목 (판정 기준) | 실측 결과 (`reports/*.json`) | 상태 |
| --- | --- | --- | --- |
| **G1** | 수치 미분(`eps=1e-5`, `float64`) vs 역전파 상대오차 `<= 1e-7` + `eps` 스윕 표 + `float64` vs `float32` 비교 | 14개 연산·레이어 전체 최대 상대오차 **`2.169e-08`** (`<= 1e-07`), E1 `eps=1e-05` 상대오차 **`7.278e-11`**, `float64` 최선 **`1.07e-10`** vs `float32` 최선 **`3.74e-05`** | **PASS** |
| **G2** | Zero Initialization 50 Epoch 학습 실패 재현 + 대칭성 원인 증명 | `L@0 = 0.6931` -> `L@50 = 0.6931` -> `L@100 = 0.6931` (`acc = 50.0%`), `‖dW1‖ = 0.00e+00`, 은닉 열 간 차이 `0.00e+00`, 20시드 수렴 **`0/20` (`0%`)** | **PASS** |
| **G3** | He Initialization 기반 XOR 100 Epoch 내 `Loss < 0.1` (또는 정확도 `>= 95%`) 20시드 달성률 보고 | `he+relu h4 lr0.5`: **`35%`** (`mean_L100=0.2102`, `acc=92.5%`), `he+relu h4 lr1.0`: **`75%`** (`mean_L100=0.1335`), `he+relu h8 lr1.0`: **`100%`** (`mean_L100=0.0236`, `acc=100.0%`) | **PASS** |
| **G4** | MNIST 소형판(`load_digits`) 1 Epoch 테스트 정확도 `>= 80%` 달성 및 실험 설정 명시 | `64->64->10`, `batch=32`(45 iters): `zero` **`10.28%`**, `he (lr=0.1)` **`79.17%`** (FAIL) vs `he (lr=0.5)` **`92.50%`** (**PASS**), `he+lr0.5+wd1e-3` (5 Epochs) **`97.22%`** | **PASS** |

---

## 2. 아키텍처 및 디렉터리 구조

```text
codyssey-A6-1-mission/
├── config.py                        # 시드 및 실험 하이퍼파라미터 단일 출처 (시드 리터럴 하드코딩 금지)
├── gradient_check.py                # [산출물 2] 수치 미분 vs 해석적 역전파 전체 레이어 검증 CLI
├── docs/
│   ├── hand_derivations.md          # [P0] 행렬 미분·브로드캐스팅 축소·초기화 분산 보존·수치미분 U-곡선 손유도
│   └── learning-map.md              # 학습기록 레포(codyssey-A6-1-studylog) 동기화 학습 맵
├── src/
│   ├── __init__.py                  # 패키지 통합 공개 API
│   ├── _common.py                   # 결정론적 JSON 직렬화 및 SHA256 유틸리티
│   ├── engine/
│   │   ├── tensor.py                # [요구 4-1] Tensor (data, grad, _backward, backward, unbroadcast)
│   │   └── gradcheck.py             # [요구 4-2] 중앙차분 수치 미분, eps 스윕(E1), dtype 비교(E4), 버그 변이(E0)
│   ├── nn/
│   │   ├── init.py                  # [요구 4-3] Zero, Random N(0,1), He N(0,sqrt(2/n_in)), Xavier N(0,sqrt(2/(n_in+n_out)))
│   │   ├── layers.py                # [요구 4-3, 5-1, 5-2] Linear, ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU, Dropout, MLP
│   │   ├── losses.py                # [요구 4-4] MSELoss, BCELoss, CrossEntropyLoss (log-sum-exp 안정화)
│   │   └── optims.py                # [요구 4-4, 5-1] SGD (+Momentum, +Weight Decay), Adam (+Bias Correction, +Weight Decay)
│   ├── tensor.py                    # 명세 §2-1 호환 별칭 모듈 (Tensor, unbroadcast, topological_sort)
│   ├── autograd.py                  # 명세 §2-1 호환 별칭 모듈 (자동 미분 및 수치 미분 검증기)
│   ├── layer.py                     # 명세 §2-1 호환 별칭 모듈 (레이어·초기화·손실 함수)
│   └── optimizer.py                 # 명세 §2-1 호환 별칭 모듈 (SGD, Adam)
├── examples/
│   ├── xor.py                       # [산출물 5 / G2, G3] XOR 초기화·활성화·옵티마이저·심층 기울기 폭주 실험
│   └── digits.py                    # [산출물 5 / G4, 보너스] load_digits 1에폭 검증 및 Dropout/WeightDecay/활성화 실험
├── figures/                         # [산출물 3] 실험 시각화 그래프 4종
│   ├── fig1_gradcheck_eps_dtype.png
│   ├── fig2_xor_init_comparison.png
│   ├── fig3_optimizer_and_activations.png
│   └── fig4_digits_training_and_regularization.png
├── reports/                         # 정량 실측 JSON, 게이트 해시(gates.json) 및 마크다운 리포트
│   ├── gates.json
│   ├── summary.json
│   ├── gradcheck.json / gradcheck_report.md
│   ├── xor_init.json / xor_report.md
│   ├── digits_metrics.json / digits_report.md
│   └── experiment_report.md
├── report/                          # 명세 §2-1 호환 마크다운 리포트 사본 디렉터리
├── scripts/
│   ├── run_all.py                   # 전체 파이프라인 실행 (검산 -> XOR -> Digits -> 그래프 -> 게이트 기록)
│   ├── record_gates.py              # G1..G4 판정 및 산출물 SHA256 기록
│   ├── check_requirements.py        # 명세서 필수·보너스·체크리스트 전 항목 충족 검사
│   ├── cross_check_readme.py        # README 및 리포트 수치와 JSON 실측치 간 일치 검사
│   └── check_mission.py             # 8단계 종합 자체 검증 스크립트
└── tests/
    ├── conftest.py                  # MISSION_STRICT 게이트 픽스처
    ├── test_gates.py                # G1..G4 게이트 테스트
    ├── test_repo_shape.py           # 레포 구조 및 시드 상수 규칙 테스트
    ├── test_engine_and_layers.py    # Tensor, 브로드캐스팅, 레이어, 손실함수, 옵티마이저 단위 테스트
    ├── test_intentional_bugs.py     # 5대 역전파 구현 버그 주입 시 수치미분 탐지 테스트
    └── test_self_check.py           # 리포트-코드-README 교차 검증 테스트
```

---

## 3. 설치 및 실행 방법 (CLI)

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 전체 실험·시각화·리포트·게이트 일괄 생성
python3 scripts/run_all.py

# 3. 개별 검증 및 학습 스크립트 실행
python3 gradient_check.py        # G1: 수치 미분 vs 해석적 역전파 전체 레이어 검산
python3 examples/xor.py          # G2, G3: XOR 대칭성 실패 재현 및 20시드 수렴 실험
python3 examples/digits.py       # G4, 보너스: load_digits 1에폭 검증 및 정규화·활성화 실험

# 4. 엄격 게이트 테스트 및 종합 자체 검수
MISSION_STRICT=1 pytest -v
python3 scripts/check_mission.py
```

---

## 4. 모듈 사용 예시 (API)

```python
import numpy as np
from src import Tensor, Linear, ReLU, Sigmoid, Sequential, SGD, bce_loss

# 1. 동적 계산 그래프와 브로드캐스팅 자동 미분
x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = Tensor([[0.0], [1.0], [1.0], [0.0]])

rng = np.random.default_rng(2)
model = Sequential([
    Linear(2, 8, init="he", rng=rng),
    ReLU(),
    Linear(8, 1, init="he", rng=rng),
    Sigmoid(),
])
optimizer = SGD(model.parameters(), lr=1.0)

for epoch in range(100):
    optimizer.zero_grad()
    probs = model(x)
    loss = bce_loss(probs, y)
    loss.backward()          # 위상 정렬 역순으로 전체 계산 그래프 자동 역전파
    optimizer.step()
```

---

## 5. 실험 결과 및 핵심 분석

### 5-1. 수치 미분(Gradient Checking) 검증 (G1)

중앙 차분 공식 $\frac{f(x + \varepsilon e_i) - f(x - \varepsilon e_i)}{2\varepsilon}$ (`eps = 1e-5`, `float64`)으로 측정한 해석적 역전파와 수치 미분 간 상대오차는 14개 연산·레이어 전체에서 최대 **`2.169e-08`** 로 미션 기준(`<= 1e-7`)을 여유 있게 통과한다.

![Gradient Check & Precision Analysis](figures/fig1_gradcheck_eps_dtype.png)

- **전체 레이어 검산 (`eps=1e-5`, `float64`)**:
  - `BroadcastAddMulSub`: `8.059e-09` / `MatMul`: `1.390e-09` / `Linear`: `2.169e-08`
  - `ReLU`: `2.024e-11` / `Sigmoid`: `4.829e-10` / `Tanh`: `6.905e-09` / `LeakyReLU`: `1.329e-09` / `ELU`: `4.943e-10`
  - `Softmax`: `5.703e-09` / `Dropout`: `1.894e-10`
  - `MSELoss`: `8.796e-10` / `BCELoss`: `2.493e-10` / `CrossEntropyLoss`: `5.224e-10` / `MLP_EndToEnd`: `6.915e-09`
- **`eps` 스윕 U-곡선 (E1, 절단오차 $O(\varepsilon^2)$ vs 반올림오차 $O(\varepsilon_m/\varepsilon)$)**:
  - `1e-03`: `4.693e-07` (FAIL) -> `1e-04`: `4.692e-09` (PASS) -> **`1e-05`: `7.278e-11` (최적 PASS)** -> `1e-06`: `3.926e-10` -> `1e-07`: `2.488e-09` -> `1e-08`: `3.225e-08`
- **`float64` vs `float32` 정밀도 한계 (E4)**:
  - `float64`는 `eps=1e-05`에서 **`1.07e-10`** 까지 내려가나, `float32`($\varepsilon_m \approx 1.19 \times 10^{-7}$)는 유효숫자 상실(Catastrophic Cancellation)로 최선이 `eps=1e-02`의 **`3.74e-05`** 에 그쳐 어떤 `eps`에서도 `1e-7`을 통과할 수 없다.

### 5-2. 가중치 초기화 비교 및 대칭성 파괴 실험 (G2, G3)

![XOR Initialization & Convergence](figures/fig2_xor_init_comparison.png)

1. **Zero Initialization 50 Epoch 학습 실패 증명 (G2)**:
   - $W_1 = 0, b_1 = 0, W_2 = 0, b_2 = 0$ 일 때 순전파에서 $z_1 = 0 \implies \hat{y} = \sigma(0) = 0.5$ 로 고정되어 초기 손실이 $L_0 = \ln 2 \approx 0.6931$ 이다.
   - 역전파에서 $\delta_1 = \delta_2 W_2^\top \odot \phi'(0) = 0$ 이므로 $\nabla_{W_1} L = X^\top \delta_1 = 0$ 이 항등적으로 성립하며, 출력층 편향 또한 양성 2개·음성 2개 샘플의 기울기가 상쇄되어 $\nabla_{b_2} L = 0$ 이 된다.
   - 실측 결과 50 Epoch 및 100 Epoch 후에도 손실은 **`0.6931`**, 정확도는 **`50.0%`**, `||dW1|| = 0.00e+00`, 20개 시드 수렴률은 **`0%` (`0/20`)** 이다.
2. **XOR 100 Epoch `Loss < 0.1` 20시드 달성률 (G3)**:
   - 은닉 뉴런이 4개인 최소 사양(`he+relu h4 lr0.5`)에서는 초기 시드에 따라 일부 뉴런이 음수 반공간에 빠져 죽는(Dead ReLU) 현상으로 20시드 중 **`35%` (`7/20`, 평균 손실 `0.2102`, 평균 정확도 `92.5%`)** 만 `Loss < 0.1`을 달성한다(`lr=1.0`에서는 **`75%`**).
   - 은닉층 폭을 `h=8`, 학습률을 `lr=1.0`으로 설정한 `he+relu h8 lr1.0`에서는 20개 시드 전부가 수렴하여 **`100%` (`20/20`, 평균 손실 `0.0236`, 평균 정확도 `100.0%`)** 달성률을 기록한다.
   - `he+tanh h8 lr1.0` (**`100%`**, 평균 손실 `0.0286`), `xavier+tanh h8 lr1.0` (**`100%`**, 평균 손실 `0.0366`), `xavier_glorot+tanh h8 lr1.0` (**`95%`**, 평균 손실 `0.0495`, 평균 정확도 `100.0%`) 모두 안정적으로 수렴한다.
3. **심층 선형 네트워크($L = 2, 5, 10, 20$, 폭 $d = 16$) 기울기 폭주 vs 보존 (T9)**:
   - `random (std=1.0)`은 층마다 분산이 $d=16$배씩 증폭되어 $\|\nabla_{W_1} L\|_F$가 `6.17e+01` ($L=2$) -> `3.67e+03` ($L=5$) -> `3.69e+06` ($L=10$) -> **`2.34e+12`** ($L=20$)로 폭주한다.
   - 반면 명세서 정의식 `xavier` ($\sigma = \sqrt{2/(n_{\text{in}}+n_{\text{out}})} = \sqrt{1/d}$)는 `1.54e+01` ($L=2$) -> `1.43e+01` ($L=5$) -> `1.41e+01` ($L=10$) -> **`8.51e+00`** ($L=20$)으로 20층에서도 $O(10^1)$ 스케일을 보존한다(비선형 ReLU 없이 선형층에 `he` $\sqrt{2/d}$를 쓰면 층마다 2배씩 분산이 커져 $L=20$에서 `6.16e+03`이 된다).

### 5-3. 옵티마이저(SGD vs Adam) 및 활성화 함수 비교 (E5, 보너스 5-2)

![Optimizer & Activation Comparison](figures/fig3_optimizer_and_activations.png)

- **XOR 옵티마이저 비교 (E5, `2 -> 8 -> 1`, He+ReLU, 100 Epochs)**:
  - `sgd(lr=0.1)`: `L@50 = 0.6486 -> L@100 = 0.5913` (`acc = 0.75`)
  - `sgd(lr=0.5)`: `L@50 = 0.3422 -> L@100 = 0.1155` (`acc = 1.00`)
  - `adam(lr=0.01)`: `L@50 = 0.5935 -> L@100 = 0.4233` (`acc = 1.00`)
  - `adam(lr=0.05)`: `L@50 = 0.1015 -> L@100 = 0.0198` (`acc = 1.00`)
  - `adam(lr=0.10)`: `L@50 = 0.0210 -> L@100 = 0.0054` (`acc = 1.00`)
  - Adam은 2차 모멘트 정규화($\hat{m}_t / \sqrt{\hat{v}_t}$)로 유효 스텝 크기가 $\pm \text{lr}$로 제한되므로, 기본 소형 학습률(`lr=0.01`)에서는 100스텝 누적 이동량이 작아 `SGD(lr=0.5)`보다 느리지만 `lr=0.05~0.10`에서는 가장 빠른 수렴(`0.0054`)을 보인다.

### 5-4. MNIST 소형판(`load_digits`) 1 Epoch 검증 및 정규화 실험 (G4, 보너스 5-1·5-2)

![Digits 1-Epoch & Regularization](figures/fig4_digits_training_and_regularization.png)

- **1 Epoch (`batch_size=32`, 45 iterations) 테스트 정확도 비교 (G4 / E7)**:
  - `zero`: `lr=0.1` **`10.28%`** / `lr=0.5` **`10.28%`** (대칭성 미파괴로 무작위 추측 `1/10` 수준 고정)
  - `random`: `lr=0.1` **`78.33%`** (`loss 21.1292 -> 1.7339`) / `lr=0.5` **`85.28%`**
  - `xavier` ($\sqrt{1/n_{\text{in}}}$): `lr=0.1` **`73.06%`** (`loss 2.3042 -> 1.4550`) / `lr=0.5` **`91.39%`**
  - `xavier_glorot` ($\sqrt{2/(n_{\text{in}}+n_{\text{out}})}$): `lr=0.1` **`77.50%`** / `lr=0.5` **`91.94%`**
  - `he` ($\sqrt{2/n_{\text{in}}}$): `lr=0.1`에서는 45스텝 누적 이동량 부족으로 **`79.17%`** (`loss 2.4119 -> 1.1119`, 기준 미달)에 머무르나, `lr=0.5`에서 **`92.50%`** (`loss 2.4119 -> 0.3484`)로 1 Epoch `>= 80%` 기준을 통과한다. 5 Epochs + `weight_decay=1e-3`에서는 **`97.22%`** (`loss 2.412 -> 0.119`)에 도달한다.
- **보너스 5-1 (`Inverted Dropout` + `L2 Weight Decay`) 과적합 완화 (10 Epochs)**:
  - `baseline (wd=0, drop=0.0)`: Train `99.23%`, Test `97.50%`, 일반화 격차 **`+1.73%p`**, 가중치 노름 `17.53`
  - `l2_weight_decay (wd=1e-3, drop=0.0)`: Train `99.03%`, Test `97.50%`, 일반화 격차 **`+1.53%p`**, 가중치 노름 `15.19`
  - `inverted_dropout (wd=0, drop=0.2)`: Train `98.96%`, Test `97.78%`, 일반화 격차 **`+1.18%p`**
  - `dropout+weight_decay (wd=1e-3, drop=0.2)`: Train `98.75%`, Test **`98.06%`**, 일반화 격차 **`+0.69%p`**, 가중치 노름 `15.65` (최고 테스트 정확도 및 최소 과적합 격차 달성)
- **보너스 5-2 (`ReLU`, `LeakyReLU`, `ELU`, `Tanh`, `Sigmoid`) 비교 및 Dead ReLU 분석**:
  - `ReLU`는 테스트셋 전체에서 은닉 뉴런의 **`6.2%`** 가 완전 비활성(`0`) 상태인 반면, `LeakyReLU(alpha=0.01)`와 `ELU(alpha=1.0)`는 음수 구간 기울기를 보존하여 완전 죽은 뉴런 비율을 **`0.0%`** 로 제거하면서 1 Epoch **`92.50%`**, 5 Epochs **`96.94%`** / **`96.39%`** 의 높은 정확도를 달성한다.
