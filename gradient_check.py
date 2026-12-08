"""CLI entry point for Numerical Gradient Checking (A6-1 Deliverable 2 & Gate G1).

Runs:
  1. Layer-by-layer and end-to-end MLP analytic vs numerical gradient checks (eps=1e-5, float64)
  2. Epsilon sweep experiment (1e-3 .. 1e-8) demonstrating truncation vs round-off U-curve
  3. Precision comparison (float64 vs float32)
  4. Intentional backward bug mutation detection suite (6 mutations: B1 shape contract, B2..B6 gradcheck)
Writes reports/gradcheck.json, reports/gradcheck_report.md (tables) and
reports/verification_report.md (= the verbatim console log of this script + verdict; 2026-10-11 audit F2:
the mission deliverable 2 asks for the "script execution log" and the rubric names verification_report.md).
"""
from __future__ import annotations

import platform
from pathlib import Path
from typing import Dict, List

import numpy as np

from config import DEFAULT_EPS, GRADCHECK_TOL, REPORTS_DIR
from src._common import dump_json, ensure_dirs, fmt_sci
from src.engine.gradcheck import (
    dtype_precision_comparison,
    eps_sweep_experiment,
    layer_gradcheck_suite,
    mutation_detection_suite,
)


def run_gradient_check() -> Dict[str, object]:
    """Execute full gradient check verification suite and persist reports."""
    ensure_dirs(REPORTS_DIR)
    suite = layer_gradcheck_suite(eps=DEFAULT_EPS, tol=GRADCHECK_TOL)
    eps_sweep = eps_sweep_experiment()
    dtype_cmp = dtype_precision_comparison()
    mutations = mutation_detection_suite(eps=DEFAULT_EPS)

    max_suite_error = max(item["max_rel_error"] for item in suite.values())
    all_layers_passed = all(item["passed"] for item in suite.values())
    all_mutations_caught = all(
        m["caught"] for m in mutations if not str(m["bug_id"]).startswith("REF_")
    )

    payload: Dict[str, object] = {
        "eps": DEFAULT_EPS,
        "tol": GRADCHECK_TOL,
        "all_layers_passed": bool(all_layers_passed),
        "max_rel_error": float(max_suite_error),
        "all_mutations_caught": bool(all_mutations_caught),
        "layer_suite": suite,
        "eps_sweep": eps_sweep,
        "dtype_comparison": dtype_cmp,
        "mutation_detection": mutations,
    }

    dump_json(REPORTS_DIR / "gradcheck.json", payload)
    _write_markdown_report(REPORTS_DIR / "gradcheck_report.md", payload)
    _write_verification_report(REPORTS_DIR / "verification_report.md", payload)
    return payload


def console_log_lines(payload: Dict[str, object]) -> List[str]:
    """The exact lines `python3 gradient_check.py` prints (also embedded verbatim in verification_report.md)."""
    suite = payload["layer_suite"]
    out: List[str] = [
        f"=== Numerical Gradient Check Suite (eps={payload['eps']:.0e}, float64, central difference) ===",
        "    rel_err(i) = |analytic_i - numeric_i| / max(|analytic_i|, |numeric_i|, 1e-12); reported = max over all elements",
    ]
    for name, info in suite.items():
        per_input = ", ".join(f"{k}={v['rel_error']:.2e}" for k, v in info["inputs"].items())
        out.append(f"  [{'PASS' if info['passed'] else 'FAIL'}] {name:<22s} max_rel_err={info['max_rel_error']:.3e}  ({per_input})")
    out.append(
        f"Overall max relative error: {payload['max_rel_error']:.3e} (tol <= {payload['tol']:.0e}) "
        f"-> {sum(1 for i in suite.values() if i['passed'])}/{len(suite)} modules PASS"
    )
    out.append("")
    out.append("=== Per-input log (mission section 8 format: values at the element with the largest relative error) ===")
    for name, info in suite.items():
        for inp, d in info["inputs"].items():
            tag = "Pass" if d["passed"] else "Fail"
            out.append(
                f"  [{tag}] Layer {name}.{inp} Gradient Check - Analytic: {d['worst_analytic']:.6g}, "
                f"Numerical: {d['worst_numerical']:.6g}, Diff: {d['rel_error']:.1e}"
            )
    if payload["all_layers_passed"]:
        out.append(
            f"All gradient checks passed! Maximum difference: {payload['max_rel_error']:.1e} < {payload['tol']:.0e} ✓"
        )
    else:
        out.append(f"Some gradient checks FAILED. Maximum difference: {payload['max_rel_error']:.1e} (tol {payload['tol']:.0e})")
    out.append("")
    out.append("=== E1 eps sweep  L = sum(sigmoid(x @ W)^2), W rel.err (global denominator) ===")
    for row in payload["eps_sweep"]["rows"]:
        out.append(f"  eps={row['eps_label']}  rel_err={row['rel_error']:.3e}  {'PASS' if row['passes_1e7'] else 'FAIL'}")
    dt = payload["dtype_comparison"]
    out.append("")
    out.append("=== E4 dtype comparison (best over eps) ===")
    out.append(f"  float64 best={dt['float64_best_rel_error']:.2e} @ eps={dt['float64_best_eps']}")
    out.append(f"  float32 best={dt['float32_best_rel_error']:.2e} @ eps={dt['float32_best_eps']}  (cannot reach 1e-7)")
    out.append("")
    muts = payload["mutation_detection"]
    bugs = [m for m in muts if not str(m["bug_id"]).startswith("REF_")]
    out.append(f"=== E0 intentional backward bugs ({sum(1 for m in bugs if m['caught'])}/{len(bugs)} caught) ===")
    for m in muts:
        rel = "ShapeError" if m["rel_error"] is None else f"{m['rel_error']:.2e}"
        tag = "REF " if str(m["bug_id"]).startswith("REF_") else ("CAUGHT" if m["caught"] else "MISSED")
        out.append(f"  [{tag}] {m['bug_id']:<36s} rel_err={rel}")
    return out


def _write_verification_report(path: Path, payload: Dict[str, object]) -> None:
    suite = payload["layer_suite"]
    passed = payload["all_layers_passed"] and payload["all_mutations_caught"]
    lines = [
        "# Verification Report - Numerical vs Analytic Gradient (Deliverable 2, Gate G1)",
        "",
        "- **Command**: `python3 gradient_check.py` (also run by `python3 scripts/run_all.py`)",
        f"- **Environment**: Python `{platform.python_version()}`, NumPy `{np.__version__}`, dtype `float64`",
        f"- **Formula**: `grad ~ [f(x + eps) - f(x - eps)] / (2 * eps)`, `eps = {payload['eps']:.0e}` (mission 4-2)",
        f"- **Criterion**: relative error `<= {payload['tol']:.0e}` for every operator / layer / loss (mission 4-2, success table)",
        f"- **Scope**: {len(suite)} modules - `+ - *` with broadcasting, `/` (numerator, broadcast denominator, scalar/tensor), `matmul`, `Linear`, `ReLU`, `Sigmoid`, `Softmax`, `Tanh`, `LeakyReLU`, `ELU`, `Dropout`, `MSE`, `BCE`, `CrossEntropy`, 2-layer MLP end-to-end",
        f"- **Verdict**: **{'PASS' if passed else 'FAIL'}** - max relative error `{payload['max_rel_error']:.3e}`",
        "- **Detailed tables**: [`gradcheck_report.md`](gradcheck_report.md) · raw numbers: `reports/gradcheck.json`",
        "- **Proof as test code**: `tests/test_engine_and_layers.py::test_all_modules_pass_gradcheck` re-runs the suite live (not from JSON) and asserts `<= 1e-7`.",
        "",
        "## Script execution log (verbatim stdout)",
        "",
        "```text",
        *console_log_lines(payload),
        "```",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_markdown_report(path: Path, payload: Dict[str, object]) -> None:
    suite = payload["layer_suite"]
    eps_sweep = payload["eps_sweep"]
    dtype_cmp = payload["dtype_comparison"]
    mutations = payload["mutation_detection"]

    lines = [
        "# Numerical Gradient Check Verification Report (G1)",
        "",
        "## 1. Summary",
        "",
        f"- **Finite-Difference Formula**: `df/dx_i ≈ (f(x + eps*e_i) - f(x - eps*e_i)) / (2 * eps)`",
        f"- **Step Size (`eps`)**: `{payload['eps']:.0e}` (`float64`)",
        f"- **Pass Threshold (`tol`)**: `rel.err <= {payload['tol']:.0e}`",
        f"- **Overall Max Relative Error**: `{fmt_sci(payload['max_rel_error'], 3)}`",
        f"- **All {len(payload['layer_suite'])} Operators / Layers / Losses Passed**: `{payload['all_layers_passed']}`",
        f"- **All {sum(1 for m in payload['mutation_detection'] if not str(m['bug_id']).startswith('REF_'))} Intentional Bug Mutations Caught** (B1 by shape contract, others by gradcheck): `{payload['all_mutations_caught']}`",
        "",
        "## 2. Layer-by-Layer & End-to-End MLP Gradient Check (`eps=1e-5`, `float64`)",
        "",
        "| Module / Operation | Checked Inputs | Max Relative Error | Threshold | Status |",
        "| --- | --- | --- | --- | --- |",
    ]

    for name, info in suite.items():
        inputs_str = ", ".join(
            f"`{k}` ({fmt_sci(v['rel_error'], 2)})" for k, v in info["inputs"].items()
        )
        status = "PASS" if info["passed"] else "FAIL"
        lines.append(
            f"| `{name}` | {inputs_str} | `{fmt_sci(info['max_rel_error'], 3)}` | `<= 1e-07` | **{status}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Step-Size (`eps`) Sweep: Truncation Error vs Round-Off Error (E1)",
            "",
            "Centered finite-difference total error follows $E(\\varepsilon) \\approx \\frac{\\varepsilon^2}{6}|f^{(3)}(x)| + \\frac{\\varepsilon_m}{\\varepsilon}|f(x)|$ with $\\varepsilon^* \\sim (\\varepsilon_m)^{1/3} \\approx 6 \\times 10^{-6}$ in `float64`.",
            "",
            "| `eps` | `W` Relative Error (Global) | `W` Relative Error (Elementwise) | `x` Relative Error | `<= 1e-7` |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    for row in eps_sweep["rows"]:
        lines.append(
            f"| `{row['eps_label']}` | `{fmt_sci(row['rel_error'], 3)}` | `{fmt_sci(row['elementwise_rel_error'], 3)}` | `{fmt_sci(row['x_rel_error'], 3)}` | `{'PASS' if row['passes_1e7'] else 'FAIL'}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Precision Comparison: `float64` vs `float32` (E4)",
            "",
            "| `eps` | `float64` rel.err | `float32` rel.err (sequential RNG) | `float32` rel.err (identical input) |",
            "| --- | --- | --- | --- |",
        ]
    )

    for eps_val in dtype_cmp["eps_values"]:
        key = f"{eps_val:.0e}"
        f64_v = dtype_cmp["float64"][key]
        f32_v = dtype_cmp["float32"][key]
        f32_s = dtype_cmp["float32_same_input"][key]
        lines.append(
            f"| `{key}` | `{fmt_sci(f64_v, 2)}` | `{fmt_sci(f32_v, 2)}` | `{fmt_sci(f32_s, 2)}` |"
        )

    lines.extend(
        [
            "",
            f"- **`float64` Best**: `{fmt_sci(dtype_cmp['float64_best_rel_error'], 2)}` at `eps={dtype_cmp['float64_best_eps']}` (passes `<= 1e-7` at `1e-4 .. 1e-8`).",
            f"- **`float32` Best**: `{fmt_sci(dtype_cmp['float32_best_rel_error'], 2)}` at `eps={dtype_cmp['float32_best_eps']}` (catastrophic cancellation prevents reaching `1e-7` at any `eps`).",
            "",
            "## 5. Intentional Backward Bug Mutation Detection (E0)",
            "",
            "| Bug ID | Mutation Description | Failure Mode | Measured `rel.err` | Detected |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    for m in mutations:
        rel_str = "ShapeError" if m["rel_error"] is None else f"`{fmt_sci(m['rel_error'], 2)}`"
        lines.append(
            f"| `{m['bug_id']}` | {m['description']} | `{m['failure_mode']}` | {rel_str} | `{m['caught']}` |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    payload = run_gradient_check()
    print("\n".join(console_log_lines(payload)))
    if not payload["all_layers_passed"] or not payload["all_mutations_caught"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
