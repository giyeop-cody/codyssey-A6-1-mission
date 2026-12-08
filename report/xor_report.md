# XOR Initialization, Symmetry Breaking & Convergence Report (G2, G3)

## 1. Gate G2: Zero Initialization Symmetry Failure (50 Epochs & 100 Epochs)

When $W_1 = 0, b_1 = 0, W_2 = 0, b_2 = 0$, every hidden neuron computes $z_1 = 0$ and receives $\delta_1 = \delta_2 W_2^\top \odot \phi'(z_1) = 0$ (because $W_2 = 0$; for ReLU also $\phi'(0) = 0$), so $\nabla_{W_1} L = X^\top \delta_1 = 0$. The output layer also stays put: $\nabla_{W_2} L = h^\top \delta_2$ and $\nabla_{b_2} L = \sum_i (\hat y_i - y_i) = 4 \cdot 0.5 - 2 = 0$ because XOR labels are balanced 2:2. Hence the loss is frozen at $\ln 2$.

Zero gradients are the *mechanism* on XOR; the *root cause* the mission asks about is **symmetry**. Section 1-b isolates it.

| Configuration | `L@0` | `L@50` | `L@100` | Accuracy | `max ‖dW1‖` | `max col diff(W1)` | Converged (`<0.1`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `zero+relu h8 lr1.0` | `0.6931` | `0.6931` | `0.6931` | `50.0%` | `0.00e+00` | `0.00e+00` | `0 / 20 (0%)` |
| `zero+sigmoid h4 lr0.5` | `0.6931` | `0.6931` | `0.6931` | `50.0%` | `0.00e+00` | `0.00e+00` | `0 / 20 (0%)` |
| `zero+tanh h4 lr0.5` | `0.6931` | `0.6931` | `0.6931` | `50.0%` | `0.00e+00` | `0.00e+00` | `0 / 20 (0%)` |

## 1-b. Symmetry Isolation: Constant Init (all weights = c, biases = 0), `2 -> 8 -> 1`, `lr=1.0`

Every hidden unit starts with identical incoming and outgoing weights, so each receives the *same* gradient at every step and they move in lockstep. With `tanh`/`sigmoid` the gradients are **not** zero for all 1000 epochs (min `‖dW1‖ > 0`) and the loss does decrease, yet `max col diff(W1)` stays exactly `0` for the whole run: the 8-unit layer behaves like a single unit, which cannot represent XOR (best it can do is 3/4 correct). With `relu` the identical units also die together. So unlike the zero-init table above, the failure here is not 'no gradient' but 'identical gradients'. This is the symmetry problem in its pure form; random/He initialization breaks it by giving each unit a different starting point.

| Init | Hidden act | `L@0` | `L@50` | `L@100` | `L@end` (epochs) | min `‖dW1‖` | max col diff(W1) | Accuracy | Final outputs `p(x)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `constant(0.5)` | `tanh` | `1.0196` | `0.6604` | `0.6075` | `0.4852` (`1000`) | `2.83e-03` | `0.00e+00` | `0.75` | `0.009, 0.663, 0.663, 0.670` |
| `constant(0.5)` | `sigmoid` | `1.3157` | `0.6924` | `0.6922` | `0.5933` (`1000`) | `7.86e-04` | `0.00e+00` | `0.75` | `0.209, 0.583, 0.583, 0.653` |
| `constant(0.5)` | `relu` | `1.2413` | `0.6932` | `0.6931` | `0.6931` (`1000`) | `0.00e+00` | `0.00e+00` | `0.50` | `0.500, 0.500, 0.500, 0.500` |

## 2. Gate G3: 20-Seed XOR 100-Epoch Convergence Table (`Loss < 0.1` & `Acc >= 95%`)

Architecture/learning rate are **not** fixed by the mission text; every configuration below is reported with its own 20-seed success rate (`h4 lr0.5` is just the smallest setting tried, not a mission requirement).

| Configuration | `Loss < 0.1` Rate (20 Seeds) | `Acc >= 95%` Rate | Mean `L@50` | Mean `L@100` | Mean Accuracy |
| --- | --- | --- | --- | --- | --- |
| `he+relu h4 lr0.5 (소형 설정)` | `35%` (`7/20`) | `70%` | `0.3828` | `0.2102` | `92.5%` |
| `he+relu h4 lr1.0` | `75%` (`15/20`) | `75%` | `0.2277` | `0.1335` | `93.8%` |
| `he+relu h8 lr1.0` | `100%` (`20/20`) | `100%` | `0.0773` | `0.0236` | `100.0%` |
| `he+relu h16 lr1.0` | `100%` (`20/20`) | `100%` | `0.0559` | `0.0187` | `100.0%` |
| `he+tanh h8 lr1.0` | `100%` (`20/20`) | `100%` | `0.0937` | `0.0286` | `100.0%` |
| `xavier+tanh h8 lr1.0` | `95%` (`19/20`) | `100%` | `0.2367` | `0.0495` | `100.0%` |
| `lecun_fan_in+tanh h8 lr1.0` | `100%` (`20/20`) | `100%` | `0.1535` | `0.0366` | `100.0%` |
| `he+relu h8 lr1.0 bias=0.5` | `100%` (`20/20`) | `100%` | `0.0534` | `0.0139` | `100.0%` |
| `zero+relu h8 lr1.0 (실패 재현)` | `0%` (`0/20`) | `0%` | `0.6931` | `0.6931` | `50.0%` |
| `random+relu h8 lr1.0` | `95%` (`19/20`) | `95%` | `0.1008` | `0.0556` | `96.2%` |
| `he+leaky_relu h4 lr0.5 (보너스)` | `35%` (`7/20`) | `75%` | `0.3773` | `0.2010` | `92.5%` |
| `he+elu h4 lr0.5 (보너스)` | `35%` (`7/20`) | `95%` | `0.4746` | `0.2094` | `96.2%` |
| `he+leaky_relu h8 lr1.0 (보너스)` | `100%` (`20/20`) | `100%` | `0.0579` | `0.0167` | `100.0%` |
| `he+elu h8 lr1.0 (보너스)` | `100%` (`20/20`) | `100%` | `0.1215` | `0.0188` | `100.0%` |

## 2-b. Required Comparison: Zero vs Random vs He (identical `2 -> 8 -> 1` ReLU, SGD `lr=1.0`, 20 seeds)

| Init | Mean `L@1` | Mean `L@10` | Mean `L@50` | Mean `L@100` | Epochs to mean `L < 0.1` | `Loss < 0.1` Rate | Mean Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `zero` | `0.6931` | `0.6931` | `0.6931` | `0.6931` | `never (100 ep)` | `0%` | `50.0%` |
| `random N(0,1)` | `1.0399` | `0.4565` | `0.1008` | `0.0556` | `51` | `95%` | `96.2%` |
| `he N(0,sqrt(2/n_in))` | `0.8113` | `0.4949` | `0.0773` | `0.0236` | `45` | `100%` | `100.0%` |

## 3. Single-Seed Initialization Comparison (E2, `2 -> 4 -> 1`, 200 Epochs, `lr=0.5`)

| Init | Activation | `L@0` | `L@50` | `L@200` | Accuracy | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `zero` | `sigmoid` | `0.6931` | `0.6931` | `0.6931` | `0.50` | Zero symmetry failure |
| `zero` | `tanh` | `0.6931` | `0.6931` | `0.6931` | `0.50` | Zero symmetry failure |
| `random` | `sigmoid` | `0.7214` | `0.6925` | `0.6591` | `0.50` | Not separated in 200 ep |
| `random` | `tanh` | `0.8887` | `0.4886` | `0.3366` | `1.00` | Separated (acc 100%), loss >= 0.1 |
| `he` | `sigmoid` | `0.7076` | `0.6937` | `0.6777` | `0.50` | Not separated in 200 ep |
| `he` | `tanh` | `0.7984` | `0.5228` | `0.1425` | `1.00` | Separated (acc 100%), loss >= 0.1 |
| `lecun_fan_in` | `sigmoid` | `0.6976` | `0.6939` | `0.6918` | `0.50` | Not separated in 200 ep |
| `lecun_fan_in` | `tanh` | `0.7290` | `0.6126` | `0.1210` | `1.00` | Separated (acc 100%), loss >= 0.1 |

## 4. Optimizer Comparison on XOR (`2 -> 8 -> 1`, He+ReLU, 100 Epochs, E5)

| Optimizer | `L@10` | `L@30` | `L@50` | `L@100` | Accuracy |
| --- | --- | --- | --- | --- | --- |
| `sgd(lr=0.1)` | `0.6892` | `0.6659` | `0.6486` | `0.5913` | `0.75` |
| `sgd(lr=0.5)` | `0.6545` | `0.5170` | `0.3422` | `0.1155` | `1.00` |
| `adam(lr=0.01)` | `0.6899` | `0.6392` | `0.5935` | `0.4233` | `1.00` |
| `adam(lr=0.05)` | `0.6298` | `0.3154` | `0.1015` | `0.0198` | `1.00` |
| `adam(lr=0.10)` | `0.5295` | `0.0894` | `0.0210` | `0.0054` | `1.00` |

## 5. Deep Linear Network Gradient Explosion Audit (`L = 2, 5, 10, 20`, Width `d = 16`)

| Method | `L=2` | `L=5` | `L=10` | `L=20` | Scaling Law |
| --- | --- | --- | --- | --- | --- |
| `random (std=1.0)` | `6.17e+01` | `3.67e+03` | `3.69e+06` | `2.34e+12` | Explodes as $d^{(L-1)/2}$ |
| `xavier (sqrt(2/(d+d)))` | `1.54e+01` | `1.43e+01` | `1.41e+01` | `8.51e+00` | Preserved $O(1)$ across depth |
| `he (sqrt(2/d))` on linear | `2.18e+01` | `5.74e+01` | `3.18e+02` | `6.16e+03` | Grows as $2^{(L-1)/2}$ without ReLU |
