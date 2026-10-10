# A6-1 손유도 노트 (P0 · A6-1-T1) — 구현 전 수식·차원(shape)·경계조건 유도

> **원칙**: 코드를 먼저 치면 버그가 생겼을 때 '수식이 틀렸는지 코드가 틀렸는지' 구분할 수 없다.
> 특히 내가 손계산 기댓값을 두 번 틀렸던 경험(`dΣ(AB)/dA` 전치 착각, `dΣσ²/dZ` 에서 `σ` 인자 누락으로 상대오차 0.54 오판) 때문에,
> 모든 연산의 **순전파 수식 · 역전파 편미분 · 입출력 shape**을 이 문서에 먼저 고정한다.

---

## 1. Tensor 필수 속성과 연쇄 법칙 (미션 요구 §4-1)

| 속성/메서드 | 타입 | 역할 | 구현 주의점 |
|---|---|---|---|
| `data` | `np.ndarray (float64)` | 순전파 수치 배열 | `float32` 사용 시 수치미분 반올림 오차 하한이 `~3.74e-05`가 되어 `1e-7` 통과 불가 |
| `grad` | `np.ndarray (float64)` | $\frac{\partial L}{\partial \text{self}}$ 누적 배열 | 다중 경로(다이아몬드 그래프 `x * x`, 잔차 연결 등) 때문에 **반드시 `+=` 누적** (`=` 대입 금지) |
| `_backward` | `Callable[[], None]` | 현재 노드의 `grad`를 부모 노드로 전파하는 클로저 | 리프(leaf) 노드는 `lambda: None` |
| `backward()` | 메서드 | 위상정렬(Topological Sort) 역순으로 `_backward()` 실행 | 시작 노드(`loss`)에만 `self.grad = np.ones_like(self.data)` 부여, `visited` 집합으로 중복 방문 차단 |

---

## 2. 기본 연산 및 활성화 함수 역전파 수식 유도 (미션 요구 §4-1, §4-3, §5-2)

상류 기울기(upstream gradient)를 $G = \frac{\partial L}{\partial Z}$ 라 표기한다.

### 2-1. 사칙연산과 브로드캐스팅 역연산 (`unbroadcast`)

순전파에서 NumPy 브로드캐스팅이 일어나 $X \in \mathbb{R}^{S_X}$ 가 출력 $Z \in \mathbb{R}^{S_Z}$ 로 확장되었다면, $X$의 한 원소가 $Z$의 여러 원소에 동시에 기여한다. 다변수 연쇄 법칙에 의해 그 원소의 기울기는 **확장된 축을 따라 합산(sum)** 된다:

$$\text{unbroadcast}(G, S_X): \quad \text{앞쪽에 추가된 차원}(\text{ndim 차이})\text{을 }\text{axis}=0\text{으로 합산한 뒤, } S_{X,k}=1\text{인 축 }k\text{를 }\text{keepdims=True}\text{로 합산}$$

| 연산 | 순전파 $Z = f(X, Y)$ | $\frac{\partial L}{\partial X}$ | $\frac{\partial L}{\partial Y}$ | 함정·검증 포인트 |
|---|---|---|---|---|
| 덧셈 (`+`) | $X + Y$ | $\text{unbroadcast}(G, S_X)$ | $\text{unbroadcast}(G, S_Y)$ | `(N, D) + (D,)` 에서 bias grad 는 행 합 `G.sum(axis=0)` 과 정확히 일치해야 함 (`(1, D)` 로 남기면 shape 충돌) |
| 뺄셈 (`-`) | $X - Y$ | $\text{unbroadcast}(G, S_X)$ | $\text{unbroadcast}(-G, S_Y)$ | $Y$ 쪽 부호 반전 누락 시 `gradcheck` 상대오차 `1.0` 발생 |
| 곱셈 (`*`) | $X \odot Y$ | $\text{unbroadcast}(G \odot Y, S_X)$ | $\text{unbroadcast}(G \odot X, S_Y)$ | 다이아몬드 케이스 `Z = X * X` 에서 두 경로 합으로 `2X` 가 되는지 검증 |
| 나눗셈 (`/`) | $X / Y$ | $\text{unbroadcast}(G / Y, S_X)$ | $\text{unbroadcast}(-G \odot X / Y^2, S_Y)$ | 분모 $Y$ 미분 부호(`-`) 및 $Y^2$ 제곱 확인 |

### 2-2. 행렬 곱 (`MatMul`, $Z = X W$) 색인 유도

$X \in \mathbb{R}^{N \times D}$, $W \in \mathbb{R}^{D \times M}$ 일 때 $Z \in \mathbb{R}^{N \times M}$ 의 성분은:

$$Z_{ik} = \sum_{j=1}^{D} X_{ij} W_{jk}$$

성분별 편미분을 취하면:

$$\frac{\partial L}{\partial X_{ij}} = \sum_{k=1}^{M} \frac{\partial L}{\partial Z_{ik}} \frac{\partial Z_{ik}}{\partial X_{ij}} = \sum_{k=1}^{M} G_{ik} W_{jk} = \sum_{k=1}^{M} G_{ik} (W^\top)_{kj} = (G W^\top)_{ij} \implies \frac{\partial L}{\partial X} = G W^\top \in \mathbb{R}^{N \times D}$$

$$\frac{\partial L}{\partial W_{jk}} = \sum_{i=1}^{N} \frac{\partial L}{\partial Z_{ik}} \frac{\partial Z_{ik}}{\partial W_{jk}} = \sum_{i=1}^{N} X_{ij} G_{ik} = \sum_{i=1}^{N} (X^\top)_{ji} G_{ik} = (X^\top G)_{jk} \implies \frac{\partial L}{\partial W} = X^\top G \in \mathbb{R}^{D \times M}$$

- **손계산 검산 케이스 (E0 / T2)**:
  $$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \quad B = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}, \quad L = \sum_{i,k} (AB)_{ik} \implies G = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$$
  $$\frac{\partial L}{\partial A} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} 5 & 7 \\ 6 & 8 \end{bmatrix} = \begin{bmatrix} 11 & 15 \\ 11 & 15 \end{bmatrix} \quad (\text{평탄화: } [11, 15, 11, 15])$$
  *(초기 오산 기록: $B^\top$ 대신 $B$의 행/열을 헷갈려 `[[11, 11], [15, 15]]`로 적었으나 위 색인 유도와 수치미분 양쪽으로 `[[11, 15], [11, 15]]`임을 확증)*

### 2-3. 활성화 함수 6종 (필수: ReLU, Sigmoid, Softmax / 보너스: Tanh, LeakyReLU, ELU)

1. **ReLU**: $a = \max(0, z) \implies \frac{\partial L}{\partial z} = G \odot \mathbb{I}(z > 0)$.
   - *수치미분 주의*: $|z| < \epsilon$ 이면 중심차분 구간 $[z-\epsilon, z+\epsilon]$ 이 $0$의 꺾임점(kink)을 가로질러 해석적 기울기(0 또는 1)와 수치 기울기(약 0.5)가 괴리된다.
2. **Sigmoid**: $\sigma(z) = \frac{1}{1 + e^{-z}} \implies \sigma'(z) = \sigma(z)(1 - \sigma(z))$.
   - *손계산 오산 기록*: $L = \sum \sigma(z)^2$ 일 때 $\frac{\partial L}{\partial z} = 2\sigma(z) \cdot \sigma'(z) = 2\sigma(z)^2(1 - \sigma(z))$. 앞의 $\sigma(z)$ 하나를 누락해 $2\sigma(1-\sigma)$ 로 쓰면 상대오차 `0.54`가 발생한다.
3. **Softmax (단독 레이어 야코비안 vs Cross-Entropy 결합)**:
   - 수치 안정성을 위해 $p_i = \frac{e^{z_i - \max_k z_k}}{\sum_j e^{z_j - \max_k z_k}}$.
   - 야코비안(Jacobian) 성분:
     $$\frac{\partial p_j}{\partial z_i} = \begin{cases} p_i(1 - p_i) & (i = j) \\ -p_i p_j & (i \neq j) \end{cases} = p_j(\delta_{ij} - p_i)$$
   - 임의의 상류 기울기 $G_j = \frac{\partial L}{\partial p_j}$ 에 대한 역전파 (단독 `Softmax` 레이어):
     $$\frac{\partial L}{\partial z_i} = \sum_j G_j \frac{\partial p_j}{\partial z_i} = \sum_j G_j p_j (\delta_{ij} - p_i) = p_i G_i - p_i \sum_j G_j p_j = p_i \left(G_i - \sum_j G_j p_j\right)$$
   - 특히 Cross-Entropy $L = -\frac{1}{N}\sum_{n=1}^N \sum_j y_{nj} \ln p_{nj}$ 와 결합되면 $G_{nj} = -\frac{y_{nj}}{N p_{nj}}$ 이고 $\sum_j y_{nj} = 1$ 이므로:
     $$\frac{\partial L}{\partial z_{ni}} = p_{ni}\left(-\frac{y_{ni}}{N p_{ni}} - \sum_j \left(-\frac{y_{nj}}{N p_{nj}}\right) p_{nj}\right) = \frac{p_{ni} - y_{ni}}{N}$$
4. **Tanh (보너스)**: $t = \tanh(z) \implies \frac{\partial L}{\partial z} = G \odot (1 - t^2)$.
5. **LeakyReLU (보너스)**: $f(z) = \max(\alpha z, z) \implies \frac{\partial L}{\partial z} = G \odot (\mathbb{I}(z > 0) + \alpha \mathbb{I}(z \le 0))$.
6. **ELU (보너스)**: $f(z) = z \mathbb{I}(z > 0) + \alpha(e^z - 1)\mathbb{I}(z \le 0) \implies \frac{\partial L}{\partial z} = G \odot (\mathbb{I}(z > 0) + \alpha e^z \mathbb{I}(z \le 0))$.

---

## 3. 수치 미분과 상대 오차 하한 (미션 요구 §4-2)

테일러 전개에 의해 중심차분 공식의 절단오차(Truncation Error)는 $O(\epsilon^2)$ 이고, 부동소수점 반올림 오차(Round-off Error)는 기계 입실론 $u$ 에 대해 $O(u / \epsilon)$ 이다:

$$\text{Total Error}(\epsilon) \approx \frac{|f'''(x)|}{6}\epsilon^2 + \frac{u \cdot |f(x)|}{\epsilon}$$

- **float64** ($u \approx 2.22 \times 10^{-16}$): 최적 $\epsilon^* \approx u^{1/3} \approx 6 \times 10^{-6}$ 부근($\epsilon = 10^{-5}$)에서 상대오차 $\sim 10^{-10} \le 10^{-7}$ (**PASS**).
- **float32** ($u \approx 1.19 \times 10^{-7}$): 최적 $\epsilon^* \approx u^{1/3} \approx 5 \times 10^{-3}$ 에서도 최소 상대오차가 $\sim 3.74 \times 10^{-5} > 10^{-7}$ (**원리적 FAIL**).

상대 오차(Relative Difference) 공식 (분모 0 폭주 방지 규격):

$$\text{RelDiff}(g_{\text{analytic}}, g_{\text{num}}) = \frac{\max_i |g_{\text{analytic}, i} - g_{\text{num}, i}|}{\max\left(\max_i |g_{\text{analytic}, i}|, \max_i |g_{\text{num}, i}|, 10^{-12}\right)}$$

---

## 4. 가중치 초기화의 분산 보존 조건 (미션 요구 §4-3)

선형 변환 $z = \sum_{i=1}^{n_{\text{in}}} w_i x_i$ 에서 $w_i, x_i$ 가 서로 독립이고 평균이 0이면:

$$\text{Var}(z) = n_{\text{in}} \cdot \text{Var}(w) \cdot \text{Var}(x)$$

1. **Zero Initialization** ($W = 0$): 첫 층 출력이 모두 0이고, 2층 가중치도 0이면 은닉 뉴런들의 기울기 $\frac{\partial L}{\partial W_1}$ 행들이 모두 동일해져 **대칭성(Symmetry)이 영구히 깨지지 않는다**. 이진 분류 BCE 손실은 $L = -\ln(0.5) = \ln 2 \approx 0.693147$ 에 고정된다.
2. **Random Initialization** ($W \sim \mathcal{N}(0, 1^2)$): 층마다 분산이 $n_{\text{in}}$ 배씩 증폭되어 $L$층 통과 후 기울기 노름이 $(n_{\text{in}})^{L/2}$ 로 **폭주(Exploding Gradient)** 하거나 Sigmoid 포화 영역에 빠져 **소실(Vanishing Gradient)** 된다.
3. **Xavier Initialization** ($W \sim \mathcal{N}(0, \frac{2}{n_{\text{in}} + n_{\text{out}}})$): 순전파($n_{\text{in}}$)와 역전파($n_{\text{out}}$) 분산 보존의 조화평균. Sigmoid/Tanh 같은 대칭 활성화에 적합.
4. **He Initialization** ($W \sim \mathcal{N}(0, \frac{2}{n_{\text{in}}})$): ReLU가 음수 절반을 0으로 잘라내어 출력 분산이 절반($\frac{1}{2}$)으로 줄어드는 것을 보상하기 위해 분자에 2를 둔다.
