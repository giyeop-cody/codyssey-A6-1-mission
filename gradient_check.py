"""CLI entry point for Numerical Gradient Checking (A6-1 Deliverable 2 & Gate G1).

Runs:
  1. Layer-by-layer and end-to-end MLP analytic vs numerical gradient checks (eps=1e-5, float64)
  2. Epsilon sweep experiment (1e-3 .. 1e-8) demonstrating truncation vs round-off U-curve
  3. Precision comparison (float64 vs float32)
  4. Intentional backward bug mutation detection suite (5 mutations)
Writes reports/gradcheck.json and reports/gradcheck_report.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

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
    return payload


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
        f"- **All 14 Operators / Layers / Losses Passed**: `{payload['all_layers_passed']}`",
        f"- **All 5 Intentional Bug Mutations Caught**: `{payload['all_mutations_caught']}`",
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
    print("=== Numerical Gradient Check Suite (eps=1e-5, float64) ===")
    for name, info in payload["layer_suite"].items():
        print(f"  [{ 'PASS' if info['passed'] else 'FAIL' }] {name:<22s} max_rel_err={info['max_rel_error']:.3e}")
    print(f"Overall max relative error: {payload['max_rel_error']:.3e} (tol <= {payload['tol']:.0e})")
    if not payload["all_layers_passed"] or not payload["all_mutations_caught"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
