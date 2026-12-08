# Numerical Gradient Check Verification Report (G1)

## 1. Summary

- **Finite-Difference Formula**: `df/dx_i ≈ (f(x + eps*e_i) - f(x - eps*e_i)) / (2 * eps)`
- **Step Size (`eps`)**: `1e-05` (`float64`)
- **Pass Threshold (`tol`)**: `rel.err <= 1e-07`
- **Overall Max Relative Error**: `2.169e-08`
- **All 15 Operators / Layers / Losses Passed**: `True`
- **All 6 Intentional Bug Mutations Caught** (B1 by shape contract, others by gradcheck): `True`

## 2. Layer-by-Layer & End-to-End MLP Gradient Check (`eps=1e-5`, `float64`)

| Module / Operation | Checked Inputs | Max Relative Error | Threshold | Status |
| --- | --- | --- | --- | --- |
| `BroadcastAddMulSub` | `x` (4.89e-09), `w` (8.06e-09), `b_1d` (6.10e-10), `c_col` (4.99e-11) | `8.059e-09` | `<= 1e-07` | **PASS** |
| `MatMul` | `A` (1.39e-09), `B` (5.88e-10) | `1.390e-09` | `<= 1e-07` | **PASS** |
| `Linear` | `x` (2.42e-10), `W` (2.17e-08), `b` (5.73e-11) | `2.169e-08` | `<= 1e-07` | **PASS** |
| `ReLU` | `x` (2.02e-11) | `2.024e-11` | `<= 1e-07` | **PASS** |
| `Sigmoid` | `x` (4.83e-10) | `4.829e-10` | `<= 1e-07` | **PASS** |
| `Tanh` | `x` (6.90e-09) | `6.905e-09` | `<= 1e-07` | **PASS** |
| `LeakyReLU` | `x` (1.33e-09) | `1.329e-09` | `<= 1e-07` | **PASS** |
| `ELU` | `x` (4.94e-10) | `4.943e-10` | `<= 1e-07` | **PASS** |
| `Softmax` | `logits` (5.70e-09) | `5.703e-09` | `<= 1e-07` | **PASS** |
| `Dropout` | `x` (1.89e-10) | `1.894e-10` | `<= 1e-07` | **PASS** |
| `MSELoss` | `pred` (8.80e-10) | `8.796e-10` | `<= 1e-07` | **PASS** |
| `BCELoss` | `probs` (2.49e-10) | `2.493e-10` | `<= 1e-07` | **PASS** |
| `CrossEntropyLoss` | `logits` (2.99e-09) | `2.988e-09` | `<= 1e-07` | **PASS** |
| `MLP_EndToEnd` | `X` (8.30e-09), `W1` (2.15e-09), `b1` (2.57e-09), `W2` (4.04e-10), `b2` (2.39e-10) | `8.304e-09` | `<= 1e-07` | **PASS** |
| `Division` | `numerator` (4.44e-10), `denominator_1d` (2.80e-09), `rdiv_col` (2.07e-10) | `2.797e-09` | `<= 1e-07` | **PASS** |

## 3. Step-Size (`eps`) Sweep: Truncation Error vs Round-Off Error (E1)

Centered finite-difference total error follows $E(\varepsilon) \approx \frac{\varepsilon^2}{6}|f^{(3)}(x)| + \frac{\varepsilon_m}{\varepsilon}|f(x)|$ with $\varepsilon^* \sim (\varepsilon_m)^{1/3} \approx 6 \times 10^{-6}$ in `float64`.

| `eps` | `W` Relative Error (Global) | `W` Relative Error (Elementwise) | `x` Relative Error | `<= 1e-7` |
| --- | --- | --- | --- | --- |
| `1e-03` | `4.693e-07` | `4.764e-07` | `2.595e-08` | `FAIL` |
| `1e-04` | `4.692e-09` | `4.764e-09` | `2.587e-10` | `PASS` |
| `1e-05` | `7.278e-11` | `7.278e-11` | `1.009e-10` | `PASS` |
| `1e-06` | `3.926e-10` | `1.122e-09` | `4.976e-10` | `PASS` |
| `1e-07` | `2.488e-09` | `7.486e-09` | `7.073e-09` | `PASS` |
| `1e-08` | `3.225e-08` | `1.348e-07` | `9.777e-08` | `PASS` |

## 4. Precision Comparison: `float64` vs `float32` (E4)

| `eps` | `float64` rel.err | `float32` rel.err (sequential RNG) | `float32` rel.err (identical input) |
| --- | --- | --- | --- |
| `1e-02` | `1.56e-05` | `3.74e-05` | `8.22e-05` |
| `1e-03` | `1.56e-07` | `5.55e-04` | `6.67e-04` |
| `1e-04` | `1.55e-09` | `3.98e-03` | `8.01e-03` |
| `1e-05` | `1.54e-10` | `2.72e-02` | `5.92e-02` |
| `1e-06` | `1.83e-09` | `5.37e-01` | `9.91e-01` |

- **`float64` Best**: `1.54e-10` at `eps=1e-05` (passes `<= 1e-7` at `1e-4 .. 1e-8`).
- **`float32` Best**: `3.74e-05` at `eps=1e-02` (catastrophic cancellation prevents reaching `1e-7` at any `eps`).

## 5. Intentional Backward Bug Mutation Detection (E0)

| Bug ID | Mutation Description | Failure Mode | Measured `rel.err` | Detected |
| --- | --- | --- | --- | --- |
| `B1_bias_keepdims_shape_mismatch` | db = dz.sum(axis=0, keepdims=True) leaves shape (1, 3) instead of (3,) (caught by shape check before any numerical comparison) | `ShapeError: (1, 3) != (3,) (crashes in-place += in Tensor.backward)` | ShapeError | `True` |
| `B2_dW_sign_flipped` | dW backward has flipped sign: -(X.T @ dz) instead of X.T @ dz | `NumericalGradcheckFailure` | `2.00e+00` | `True` |
| `B3_relu_mask_inverted` | ReLU backward uses (z < 0) instead of (z > 0) | `NumericalGradcheckFailure` | `1.69e+00` | `True` |
| `B4_mse_missing_1_over_N` | MSE backward omits division by N=Y.size (off by 12x) | `NumericalGradcheckFailure` | `9.17e-01` | `True` |
| `B5_softmax_diagonal_only` | Softmax backward uses s*(1-s)*g, dropping off-diagonal -s_i*s_j*g_j terms | `NumericalGradcheckFailure` | `6.66e-01` | `True` |
| `B6_grad_overwrite_not_accumulate` | Backward closure uses grad = ... instead of grad += ... for a node used twice (x * x gives x, not 2x) | `NumericalGradcheckFailure` | `5.00e-01` | `True` |
| `REF_correct_linear_relu_mse` | Reference correct dW = X.T @ dz and db = dz.sum(axis=0) | `Pass` | `4.17e-10` | `False` |
