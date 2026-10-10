# Original MNIST 1-Epoch Report (optional track, complements G4)

G4 is judged on `load_digits` (the mission appendix calls it the small MNIST). This report repeats the same 1-epoch `>= 80%` check on the **original** MNIST so the result does not depend on that interpretation.

- **Dataset**: MNIST (original IDX, LeCun et al.) - `60000` train / `10000` test, `784` features, MD5 verified
- **NumPy conversion**: IDX header parsed -> np.frombuffer uint8 -> float64 / 255 -> (N, 784); labels -> one-hot
- **Model**: `784 -> 128 (ReLU) -> 10 (Softmax + CrossEntropy)`, SGD lr=0.1, batch `64`, `1` epoch (`938` steps), seed `0`

| Init | Loss iter 1 | Loss iter 100 | Loss last iter | Test Loss | 1-Epoch Test Acc | `>= 80%` |
| --- | --- | --- | --- | --- | --- | --- |
| `zero` | `2.3026` | `2.2992` | `2.3279` | `2.3010` | `11.35%` | FAIL |
| `random` | `109.9386` | `6.3447` | `0.2056` | `1.3002` | `88.00%` | **PASS** |
| `he` | `2.3896` | `0.4111` | `0.0861` | `0.2122` | `93.76%` | **PASS** |

- **Verdict**: He init reaches **`93.76%`** after 1 epoch (target `80%`): PASS.
- Zero init stays at a constant prediction (symmetry: all hidden units identical and dead, only the output bias learns the class prior).
- Data files are downloaded to `data/mnist/` (git-ignored); rerun with `python3 examples/mnist.py`.
