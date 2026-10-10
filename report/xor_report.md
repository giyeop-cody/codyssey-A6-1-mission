# XOR Initialization, Symmetry Breaking & Convergence Report (G2, G3)

## 1. Gate G2: Zero Initialization Symmetry Failure (50 Epochs & 100 Epochs)

When $W_1 = 0, b_1 = 0, W_2 = 0, b_2 = 0$, every hidden neuron computes $z_1 = 0$ and receives $\delta_1 = \delta_2 W_2^\top \odot \sigma'(0) = 0$, so $\nabla_{W_1} L = X^\top \delta_1 = 0$ identically at every epoch.

| Configuration | `L@0` | `L@50` | `L@100` | Accuracy | `max ‖dW1‖` | `max col diff(W1)` | Converged (`<0.1`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `zero+relu h8 lr1.0` | `0.6931` | `0.6931` | `0.6931` | `50.0%` | `0.00e+00` | `0.00e+00` | `0 / 20 (0%)` |
| `zero+sigmoid h4 lr0.5` | `0.6931` | `0.6931` | `0.6931` | `50.0%` | `0.00e+00` | `0.00e+00` | `0 / 20 (0%)` |
| `zero+tanh h4 lr0.5` | `0.6931` | `0.6931` | `0.6931` | `50.0%` | `0.00e+00` | `0.00e+00` | `0 / 20 (0%)` |

## 2. Gate G3: 20-Seed XOR 100-Epoch Convergence Table (`Loss < 0.1` & `Acc >= 95%`)

| Configuration | `Loss < 0.1` Rate (20 Seeds) | `Acc >= 95%` Rate | Mean `L@50` | Mean `L@100` | Mean Accuracy |
| --- | --- | --- | --- | --- | --- |
| `he+relu h4 lr0.5 (미션 최소 사양)` | `35%` (`7/20`) | `70%` | `0.3828` | `0.2102` | `92.5%` |
| `he+relu h4 lr1.0` | `75%` (`15/20`) | `75%` | `0.2277` | `0.1335` | `93.8%` |
| `he+relu h8 lr1.0` | `100%` (`20/20`) | `100%` | `0.0773` | `0.0236` | `100.0%` |
| `he+relu h16 lr1.0` | `100%` (`20/20`) | `100%` | `0.0559` | `0.0187` | `100.0%` |
| `he+tanh h8 lr1.0` | `100%` (`20/20`) | `100%` | `0.0937` | `0.0286` | `100.0%` |
| `xavier+tanh h8 lr1.0` | `100%` (`20/20`) | `100%` | `0.1535` | `0.0366` | `100.0%` |
| `xavier_glorot+tanh h8 lr1.0` | `95%` (`19/20`) | `100%` | `0.2367` | `0.0495` | `100.0%` |
| `he+relu h8 lr1.0 bias=0.5` | `100%` (`20/20`) | `100%` | `0.0534` | `0.0139` | `100.0%` |
| `zero+relu h8 lr1.0 (실패 재현)` | `0%` (`0/20`) | `0%` | `0.6931` | `0.6931` | `50.0%` |
| `random+relu h8 lr1.0` | `95%` (`19/20`) | `95%` | `0.1008` | `0.0556` | `96.2%` |
| `he+leaky_relu h4 lr0.5 (보너스)` | `35%` (`7/20`) | `75%` | `0.3773` | `0.2010` | `92.5%` |
| `he+elu h4 lr0.5 (보너스)` | `35%` (`7/20`) | `95%` | `0.4746` | `0.2094` | `96.2%` |
| `he+leaky_relu h8 lr1.0 (보너스)` | `100%` (`20/20`) | `100%` | `0.0579` | `0.0167` | `100.0%` |
| `he+elu h8 lr1.0 (보너스)` | `100%` (`20/20`) | `100%` | `0.1215` | `0.0188` | `100.0%` |

## 3. Single-Seed Initialization Comparison (E2, `2 -> 4 -> 1`, 200 Epochs, `lr=0.5`)

| Init | Activation | `L@0` | `L@50` | `L@200` | Accuracy | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `zero` | `sigmoid` | `0.6931` | `0.6931` | `0.6931` | `0.50` | Zero symmetry failure |
| `zero` | `tanh` | `0.6931` | `0.6931` | `0.6931` | `0.50` | Zero symmetry failure |
| `random` | `sigmoid` | `0.7214` | `0.6925` | `0.6591` | `0.50` | Slow / Vanishing |
| `random` | `tanh` | `0.8887` | `0.4886` | `0.3366` | `1.00` | Slow / Vanishing |
| `he` | `sigmoid` | `0.7076` | `0.6937` | `0.6777` | `0.50` | Slow / Vanishing |
| `he` | `tanh` | `0.7984` | `0.5228` | `0.1425` | `1.00` | Slow / Vanishing |
| `xavier` | `sigmoid` | `0.6976` | `0.6939` | `0.6918` | `0.50` | Slow / Vanishing |
| `xavier` | `tanh` | `0.7290` | `0.6126` | `0.1210` | `1.00` | Slow / Vanishing |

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
