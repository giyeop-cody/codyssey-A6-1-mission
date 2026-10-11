# Verification Report - Numerical vs Analytic Gradient (Deliverable 2, Gate G1)

- **Command**: `python3 gradient_check.py` (also run by `python3 scripts/run_all.py`)
- **Environment**: Python `3.12.13`, NumPy `1.26.4`, dtype `float64`
- **Formula**: `grad ~ [f(x + eps) - f(x - eps)] / (2 * eps)`, `eps = 1e-05` (mission 4-2)
- **Criterion**: relative error `<= 1e-07` for every operator / layer / loss (mission 4-2, success table)
- **Scope**: 15 modules - `+ - *` with broadcasting, `/` (numerator, broadcast denominator, scalar/tensor), `matmul`, `Linear`, `ReLU`, `Sigmoid`, `Softmax`, `Tanh`, `LeakyReLU`, `ELU`, `Dropout`, `MSE`, `BCE`, `CrossEntropy`, 2-layer MLP end-to-end
- **Verdict**: **PASS** - max relative error `2.169e-08`
- **Detailed tables**: [`gradcheck_report.md`](gradcheck_report.md) · raw numbers: `reports/gradcheck.json`
- **Proof as test code**: `tests/test_engine_and_layers.py::test_all_modules_pass_gradcheck` re-runs the suite live (not from JSON) and asserts `<= 1e-7`.

## Script execution log (verbatim stdout)

```text
=== Numerical Gradient Check Suite (eps=1e-05, float64, central difference) ===
    rel_err(i) = |analytic_i - numeric_i| / max(|analytic_i|, |numeric_i|, 1e-12); reported = max over all elements
  [PASS] BroadcastAddMulSub     max_rel_err=8.059e-09  (x=4.89e-09, w=8.06e-09, b_1d=6.10e-10, c_col=4.99e-11)
  [PASS] MatMul                 max_rel_err=1.390e-09  (A=1.39e-09, B=5.88e-10)
  [PASS] Linear                 max_rel_err=2.169e-08  (x=2.42e-10, W=2.17e-08, b=5.73e-11)
  [PASS] ReLU                   max_rel_err=2.024e-11  (x=2.02e-11)
  [PASS] Sigmoid                max_rel_err=4.829e-10  (x=4.83e-10)
  [PASS] Tanh                   max_rel_err=6.905e-09  (x=6.90e-09)
  [PASS] LeakyReLU              max_rel_err=1.329e-09  (x=1.33e-09)
  [PASS] ELU                    max_rel_err=4.943e-10  (x=4.94e-10)
  [PASS] Softmax                max_rel_err=5.703e-09  (logits=5.70e-09)
  [PASS] Dropout                max_rel_err=1.894e-10  (x=1.89e-10)
  [PASS] MSELoss                max_rel_err=8.796e-10  (pred=8.80e-10)
  [PASS] BCELoss                max_rel_err=2.493e-10  (probs=2.49e-10)
  [PASS] CrossEntropyLoss       max_rel_err=2.988e-09  (logits=2.99e-09)
  [PASS] MLP_EndToEnd           max_rel_err=8.304e-09  (X=8.30e-09, W1=2.15e-09, b1=7.35e-10, W2=4.04e-10, b2=6.98e-11)
  [PASS] Division               max_rel_err=2.797e-09  (numerator=4.44e-10, denominator_1d=2.80e-09, rdiv_col=2.07e-10)
Overall max relative error: 2.169e-08 (tol <= 1e-07) -> 15/15 modules PASS

=== E1 eps sweep  L = sum(sigmoid(x @ W)^2), W rel.err (global denominator) ===
  eps=1e-03  rel_err=4.693e-07  FAIL
  eps=1e-04  rel_err=4.692e-09  PASS
  eps=1e-05  rel_err=7.278e-11  PASS
  eps=1e-06  rel_err=3.926e-10  PASS
  eps=1e-07  rel_err=2.488e-09  PASS
  eps=1e-08  rel_err=3.225e-08  PASS

=== E4 dtype comparison (best over eps) ===
  float64 best=1.07e-10 @ eps=1e-05
  float32 best=3.74e-05 @ eps=1e-02  (cannot reach 1e-7)

=== E0 intentional backward bugs (6/6 caught) ===
  [CAUGHT] B1_bias_keepdims_shape_mismatch      rel_err=ShapeError
  [CAUGHT] B2_dW_sign_flipped                   rel_err=2.00e+00
  [CAUGHT] B3_relu_mask_inverted                rel_err=1.69e+00
  [CAUGHT] B4_mse_missing_1_over_N              rel_err=9.17e-01
  [CAUGHT] B5_softmax_diagonal_only             rel_err=6.66e-01
  [CAUGHT] B6_grad_overwrite_not_accumulate     rel_err=5.00e-01
  [REF ] REF_correct_linear_relu_mse          rel_err=4.17e-10
```
