"""Master pipeline: executes gradcheck, XOR, Digits, generates figures, reports, and gates.json."""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import FIGURES_DIR, GRADCHECK_EPS, GRADCHECK_TOL, REPORTS_DIR, REPORT_COMPAT_DIR, XOR_LOSS_TARGET
from examples.digits import run_digits_experiments
from examples.mnist import run_mnist_experiments
from examples.xor import run_xor_experiments
from gradient_check import run_gradient_check
from scripts.record_gates import build_gates_payload
from src._common import dump_json, ensure_dirs, fmt_sci


def _plot_fig1_gradcheck(gradcheck_payload: Dict[str, object], out_path: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)

    # Panel A: E1 eps sweep U-curve
    ax = axes[0]
    rows = gradcheck_payload["eps_sweep"]["rows"]
    eps_vals = [r["eps"] for r in rows]
    rel_errs = [r["rel_error"] for r in rows]
    elem_errs = [r["elementwise_rel_error"] for r in rows]
    ax.loglog(eps_vals, rel_errs, "o-", lw=2.2, color="#1f77b4", label="W Rel.Err (global denom)")
    ax.loglog(eps_vals, elem_errs, "s--", lw=1.6, color="#ff7f0e", label="W Rel.Err (elementwise)")
    ax.axhline(GRADCHECK_TOL, color="#d62728", ls=":", lw=1.8, label="Pass threshold (1e-7)")
    spec_row = next(r for r in rows if abs(r["eps"] - GRADCHECK_EPS) < 1e-20)
    ax.scatter([GRADCHECK_EPS], [spec_row["rel_error"]], s=110, color="#2ca02c", zorder=5, label=f"Spec eps={GRADCHECK_EPS:.0e} ({spec_row['rel_error']:.2e})")
    ax.set_xlabel("Finite-Difference Step Size (eps)")
    ax.set_ylabel("Relative Error")
    ax.set_title("(A) E1 Step-Size Sweep: Truncation vs Round-Off")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: E4 float64 vs float32 comparison
    ax = axes[1]
    dtype_cmp = gradcheck_payload["dtype_comparison"]
    eps_d = dtype_cmp["eps_values"]
    f64_vals = [dtype_cmp["float64"][f"{e:.0e}"] for e in eps_d]
    f32_vals = [dtype_cmp["float32"][f"{e:.0e}"] for e in eps_d]
    f32_same = [dtype_cmp["float32_same_input"][f"{e:.0e}"] for e in eps_d]
    ax.loglog(eps_d, f64_vals, "o-", lw=2.2, color="#2ca02c", label=f"float64 (best {dtype_cmp['float64_best_rel_error']:.2e} @ {dtype_cmp['float64_best_eps']})")
    ax.loglog(eps_d, f32_vals, "^-", lw=2.2, color="#d62728", label=f"float32 seq RNG (best {dtype_cmp['float32_best_rel_error']:.2e})")
    ax.loglog(eps_d, f32_same, "v--", lw=1.6, color="#9467bd", label=f"float32 same input (best {dtype_cmp['float32_same_best_rel_error']:.2e})")
    ax.axhline(GRADCHECK_TOL, color="#333333", ls=":", lw=1.5, label="1e-7 threshold")
    ax.set_xlabel("Step Size (eps)")
    ax.set_ylabel("Relative Error")
    ax.set_title("(B) E4 Precision Limit: float64 vs float32")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    # Panel C: every module / layer / loss in the gradcheck suite
    ax = axes[2]
    suite = gradcheck_payload["layer_suite"]
    names = list(suite.keys())
    vals = [suite[k]["max_rel_error"] for k in names]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color="#1f77b4", alpha=0.85)
    ax.axvline(GRADCHECK_TOL, color="#d62728", ls="--", lw=1.8, label="Threshold 1e-7")
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Max Relative Error (log scale)")
    ax.set_title(f"(C) All {len(names)} Operators & Layers Gradcheck (eps={GRADCHECK_EPS:.0e})")
    ax.grid(True, axis="x", which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_xor_init(xor_payload: Dict[str, object], out_path: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)

    # Panel A: 100-epoch XOR loss curves, identical 2-8-1 ReLU network, only the init differs (20-seed mean ± std/2)
    # (2026-10-11: 이전엔 Xavier 곡선만 Tanh 로 그려 활성화가 다른 조건이 섞였고, 범례 수치가 하드코딩이었다)
    ax = axes[0]
    four = xor_payload["four_init_comparison"]
    styles = [
        ("zero_relu_h8", "Zero", "#d62728", "--"),
        ("random_relu_h8", "Random N(0,1)", "#ff7f0e", "-."),
        ("xavier_relu_h8", "Xavier N(0,sqrt(2/(n_in+n_out)))", "#9467bd", ":"),
        ("he_relu_h8", "He N(0,sqrt(2/n_in))", "#2ca02c", "-"),
    ]
    styles = [(k, f"{lab} ({four[k]['loss_lt_0_1_rate_pct']:.0f}% conv)", c, ls) for k, lab, c, ls in styles]
    epochs_x = np.arange(1, 101)
    for key, label, color, ls in styles:
        curve = np.array(four[key]["mean_curve"])
        std_c = np.array(four[key]["std_curve"])
        ax.plot(epochs_x, curve, ls=ls, lw=2.2, color=color, label=label)
        ax.fill_between(
            epochs_x,
            np.maximum(0.0, curve - 0.5 * std_c),
            curve + 0.5 * std_c,
            color=color,
            alpha=0.12,
        )
    ax.axhline(0.1, color="#333333", ls=":", lw=1.4, label="Target Loss < 0.1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss (20-Seed Mean)")
    ax.set_title("(A) XOR Loss by Init (2-8-1 ReLU, SGD lr=1.0)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: G3 20-seed convergence rate bar chart across E3 configurations
    ax = axes[1]
    e3 = xor_payload["e3_20seed_table"]
    selected_keys = [
        ("zero+relu h8 lr1.0 (실패 재현)", "Zero+ReLU (h8, lr1.0)"),
        ("random+relu h8 lr1.0", "Random+ReLU (h8, lr1.0)"),
        ("he+relu h4 lr0.5 (소형 설정)", "He+ReLU (h4, lr0.5)"),
        ("he+relu h4 lr1.0", "He+ReLU (h4, lr1.0)"),
        ("xavier+tanh h8 lr1.0", "Xavier+Tanh (h8)"),
        ("lecun_fan_in+tanh h8 lr1.0", "LeCun fan_in+Tanh (h8)"),
        ("he+tanh h8 lr1.0", "He+Tanh (h8, lr1.0)"),
        ("he+relu h8 lr1.0 bias=0.5", "He+ReLU (h8, b=0.5)"),
        ("he+relu h8 lr1.0", "He+ReLU (h8, lr1.0)"),
        ("he+relu h16 lr1.0", "He+ReLU (h16, lr1.0)"),
    ]
    labels_b = [short for _, short in selected_keys]
    rates_b = [e3[k]["loss_lt_0_1_rate_pct"] for k, _ in selected_keys]
    colors_b = ["#d62728" if r == 0 else ("#ff7f0e" if r < 90 else "#2ca02c") for r in rates_b]
    y_b = np.arange(len(labels_b))
    bars = ax.barh(y_b, rates_b, color=colors_b, alpha=0.88)
    for bar, rate in zip(bars, rates_b):
        ax.text(rate + 1.8, bar.get_y() + bar.get_height() / 2, f"{rate:.0f}%", va="center", fontsize=8, fontweight="bold")
    ax.set_xlim(0, 116)
    ax.set_yticks(y_b)
    ax.set_yticklabels(labels_b, fontsize=8)
    ax.set_xlabel("20-Seed Convergence Rate (Loss < 0.1 at 100 ep, %)")
    ax.set_title("(B) G3 20-Seed Convergence Rate by Config")
    ax.grid(True, axis="x", alpha=0.3)

    # Panel C: Deep linear network gradient norm explosion (L = 2, 5, 10, 20)
    ax = axes[2]
    deep = xor_payload["deep_linear_grad_audit"]
    depths = deep["depths"]
    gn = deep["mean_grad_norm_w1"]
    ax.semilogy(depths, [gn["random"][str(d)] for d in depths], "o-", lw=2.2, color="#d62728", label="Random std=1.0 (~d^((L-1)/2))")
    ax.semilogy(depths, [gn["he"][str(d)] for d in depths], "s--", lw=2.0, color="#ff7f0e", label="He sqrt(2/d) on Linear (~2^((L-1)/2))")
    ax.semilogy(depths, [gn["xavier"][str(d)] for d in depths], "^-", lw=2.2, color="#2ca02c", label="Xavier sqrt(2/(2d)) (O(1) preserved)")
    ax.set_xlabel("Network Depth L (Linear Layers, Width d=16)")
    ax.set_ylabel("First-Layer Gradient Norm ||dL/dW1||_F")
    ax.set_title("(C) Gradient Explosion vs Preservation Across Depth")
    ax.set_xticks(depths)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_optim_and_act(
    xor_payload: Dict[str, object],
    digits_payload: Dict[str, object],
    out_path: pathlib.Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel A: E5 Optimizer trajectories on XOR
    ax = axes[0]
    e5 = xor_payload["e5_optimizer_comparison"]
    palette = ["#7f7f7f", "#1f77b4", "#9467bd", "#ff7f0e", "#2ca02c"]
    for row, col in zip(e5, palette):
        ax.plot(
            np.arange(1, len(row["losses"]) + 1),
            row["losses"],
            lw=2.2,
            color=col,
            label=f"{row['label']} (L100={row['loss_end']:.4f})",
        )
    ax.axhline(0.1, color="#d62728", ls=":", lw=1.5, label="Loss = 0.1 target")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.set_title("(A) E5 Optimizer Comparison on XOR (2-8-1, He+ReLU)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: Bonus 5-2 Activation comparison on load_digits (1-epoch & 5-epoch Test Accuracy)
    ax = axes[1]
    act1 = digits_payload["activation_comparison_1ep"]
    act5 = digits_payload["activation_comparison_5ep"]
    labels = [r["act"] for r in act1]
    x = np.arange(len(labels))
    w = 0.36
    acc1 = [r["test_acc_pct"] for r in act1]
    acc5 = [r["test_acc_pct"] for r in act5]
    b1 = ax.bar(x - w / 2, acc1, w, label="1 Epoch (lr=0.5)", color="#1f77b4", alpha=0.88)
    b5 = ax.bar(x + w / 2, acc5, w, label="5 Epochs (lr=0.5, wd=1e-3)", color="#2ca02c", alpha=0.88)
    ax.axhline(80.0, color="#d62728", ls="--", lw=1.6, label="80% Target (1 Epoch)")
    for bar in list(b1) + list(b5):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("(B) Bonus 5-2 Activation Comparison on load_digits")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_digits(digits_payload: Dict[str, object], out_path: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel A: G4 1-Epoch Test Accuracy across initializers at lr=0.1 vs lr=0.5
    ax = axes[0]
    keys = ["zero", "random", "he", "xavier", "lecun_fan_in"]
    lr01 = [digits_payload["e7_1epoch_lr01"][k]["test_acc_pct"] for k in keys]
    lr05 = [digits_payload["e7_1epoch_lr05"][k]["test_acc_pct"] for k in keys]
    x = np.arange(len(keys))
    w = 0.36
    bars1 = ax.bar(x - w / 2, lr01, w, label="lr = 0.1 (1 ep, 45 steps)", color="#ff7f0e", alpha=0.88)
    bars2 = ax.bar(x + w / 2, lr05, w, label="lr = 0.5 (1 ep, 45 steps)", color="#2ca02c", alpha=0.88)
    ax.axhline(80.0, color="#d62728", ls="--", lw=1.8, label="Mission Target (80%)")
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        y_txt = h - 6.0 if 75.0 <= h <= 80.0 else h + 1.5
        col_txt = "white" if 75.0 <= h <= 80.0 else "#111111"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_txt,
            f"{h:.1f}%",
            ha="center",
            fontsize=7.5,
            fontweight="bold" if 75.0 <= h <= 80.0 else "normal",
            color=col_txt,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(keys, fontsize=8.5)
    ax.set_ylim(0, 106)
    ax.set_ylabel("1-Epoch Test Accuracy (%)")
    ax.set_title("(A) G4 load_digits 1-Epoch Accuracy: Init x Learning Rate")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel B: Bonus 5-1 Regularization Ablation (Train vs Test Accuracy & Generalization Gap)
    ax = axes[1]
    reg = digits_payload["regularization_ablation"]
    short_labels = ["Baseline\n(wd=0, drop=0)", "L2 Decay\n(wd=1e-3)", "Dropout\n(p=0.2)", "Dropout+L2\n(p=0.2, wd=1e-3)"]
    tr_accs = [r["train_acc_pct"] for r in reg]
    te_accs = [r["test_acc_pct"] for r in reg]
    gaps = [r["gen_gap_acc_pct"] for r in reg]
    xr = np.arange(len(short_labels))
    ax.bar(xr - w / 2, tr_accs, w, label="Train Accuracy (%)", color="#1f77b4", alpha=0.85)
    ax.bar(xr + w / 2, te_accs, w, label="Test Accuracy (%)", color="#2ca02c", alpha=0.85)
    for i, (tr_v, te_v, g_v) in enumerate(zip(tr_accs, te_accs, gaps)):
        ax.text(xr[i], max(tr_v, te_v) + 0.35, f"gap {g_v:+.2f}%p", ha="center", fontsize=8, fontweight="bold", color="#d62728")
    ax.set_xticks(xr)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylim(95.0, 100.5)
    ax.set_ylabel("Accuracy (%) at 10 Epochs")
    ax.set_title("(B) Bonus 5-1 Overfitting Mitigation: Dropout & Weight Decay")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig5_required_init_comparison(
    xor_payload: Dict[str, object],
    digits_payload: Dict[str, object],
    mnist_payload: Optional[Dict[str, object]],
    out_path: pathlib.Path,
) -> None:
    """Mission deliverable 3: Zero vs Random vs He loss decrease, identical architecture per panel."""
    n_panels = 3 if mnist_payload else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.6 * n_panels, 4.6), dpi=160)
    colors = {"zero": "#d62728", "random": "#ff7f0e", "he": "#2ca02c"}
    styles = {"zero": "--", "random": "-.", "he": "-"}

    ax = axes[0]
    four = xor_payload["four_init_comparison"]
    for key, name in (("zero_relu_h8", "zero"), ("random_relu_h8", "random"), ("he_relu_h8", "he")):
        c = np.array(four[key]["mean_curve"])
        sd = np.array(four[key]["std_curve"])
        x = np.arange(1, len(c) + 1)
        ax.plot(x, c, styles[name], lw=2.2, color=colors[name], label=f"{name} ({four[key]['loss_lt_0_1_rate_pct']:.0f}% of 20 seeds < 0.1)")
        ax.fill_between(x, np.maximum(0.0, c - 0.5 * sd), c + 0.5 * sd, color=colors[name], alpha=0.12)
    ax.axhline(XOR_LOSS_TARGET, color="#333333", ls=":", lw=1.3, label="target 0.1")
    ax.set_xlabel("Epoch (full batch, 4 samples)")
    ax.set_ylabel("BCE loss (20-seed mean)")
    ax.set_title("(A) XOR 2-8-1 ReLU, SGD lr=1.0")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for name in ("zero", "random", "he"):
        r = digits_payload["e7_1epoch_lr01"][name]
        y = r["iter_losses"]
        ax.semilogy(np.arange(1, len(y) + 1), y, styles[name], lw=2.0, color=colors[name], label=f"{name} (1-ep test acc {r['test_acc_pct']:.2f}%)")
    ax.set_xlabel("Mini-batch step (1 epoch = 45 steps, batch 32)")
    ax.set_ylabel("Cross-entropy (log scale)")
    ax.set_title("(B) load_digits 64-64-10, SGD lr=0.1")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    if mnist_payload:
        ax = axes[2]
        for name in ("zero", "random", "he"):
            r = mnist_payload["runs"][name]
            y = r["early_iter_losses"]
            ax.semilogy(np.arange(1, len(y) + 1), y, styles[name], lw=1.6, color=colors[name], label=f"{name} (1-ep test acc {r['test_acc_pct']:.2f}%)")
        ax.set_xlabel(f"Mini-batch step (first {len(y)} of {mnist_payload['runs']['he']['num_iters']})")
        ax.set_ylabel("Cross-entropy (log scale)")
        ax.set_title(f"(C) original MNIST {mnist_payload['config']['architecture'].split(' (')[0].replace(' -> ', '-')}-10, SGD lr={mnist_payload['runs']['he']['lr']}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Required comparison: Zero vs Random vs He initialization - early loss decrease", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _write_master_experiment_report(
    path: pathlib.Path,
    gradcheck_payload: Dict[str, object],
    xor_payload: Dict[str, object],
    digits_payload: Dict[str, object],
    mnist_payload: Optional[Dict[str, object]],
    gates_payload: Dict[str, object],
) -> None:
    """Experiment Report (deliverable 3) — every number below is read from the JSON artifacts."""
    g2 = xor_payload["g2_zero_symmetry"]
    sym = xor_payload["g2_symmetry_isolation"]["rows"]
    e3 = xor_payload["e3_20seed_table"]
    four = xor_payload["four_init_comparison"]
    deep = xor_payload["deep_linear_grad_audit"]["mean_grad_norm_w1"]
    g4 = digits_payload["g4_summary"]
    d01 = digits_payload["e7_1epoch_lr01"]
    d05 = digits_payload["e7_1epoch_lr05"]
    dt = gradcheck_payload["dtype_comparison"]
    eps_rows = {r["eps_label"]: r["rel_error"] for r in gradcheck_payload["eps_sweep"]["rows"]}

    def _hit(curve, thr=XOR_LOSS_TARGET):
        return next((i + 1 for i, v in enumerate(curve) if v < thr), None)

    lines = [
        "# A6-1 Experiment Report - Initialization (Zero vs Random vs He) and Training Verification",
        "",
        "Mission deliverable 3: *loss-decrease comparison graph and analysis for Zero vs Random vs He initialization*. The verification report (deliverable 2) is [`verification_report.md`](verification_report.md).",
        "",
        "## 1. Setup (what is held fixed)",
        "",
        "| Item | XOR | load_digits (G4) | original MNIST (optional) |",
        "| --- | --- | --- | --- |",
        "| Network | `2 -> 8 (ReLU) -> 1 (Sigmoid)` | `64 -> 64 (ReLU) -> 10 (Softmax)` | "
        + (f"`{mnist_payload['config']['architecture']}`" if mnist_payload else "not run (offline)")
        + " |",
        "| Loss | BCE | exact log-sum-exp cross-entropy | exact log-sum-exp cross-entropy |",
        "| Optimizer | SGD `lr=1.0`, full batch | SGD `lr=0.1` and `lr=0.5`, batch `32` | "
        + (f"SGD `lr={mnist_payload['runs']['he']['lr']}`, batch `{mnist_payload['config']['batch_size']}`" if mnist_payload else "-")
        + " |",
        "| Seeds | `0..19` (20 runs per init) | `0` | " + (f"`{mnist_payload['config']['seed']}`" if mnist_payload else "-") + " |",
        "| Only difference | weight init: `zero` W=0 · `random` N(0, 1) · `he` N(0, sqrt(2/n_in)) | same | same |",
        "",
        "Biases start at 0 in every run. Seeds and all hyper-parameters live in `config.py`.",
        "",
        "## 2. Graph",
        "",
        "![Zero vs Random vs He](../figures/fig5_init_comparison_zero_random_he.png)",
        "",
        "`figures/fig5_init_comparison_zero_random_he.png` - (A) XOR 20-seed mean loss, (B) load_digits per-step loss in the first epoch"
        + (", (C) original MNIST first steps." if mnist_payload else "."),
        "",
        "## 3. Numbers behind the graph",
        "",
        "### 3-1. XOR (20 seeds, 100 epochs)",
        "",
        "| Init | Mean loss @1 | @10 | @50 | @100 | First epoch with mean loss < 0.1 | Seeds with loss < 0.1 @100 | Mean accuracy |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, name in (("zero_relu_h8", "zero"), ("random_relu_h8", "random"), ("he_relu_h8", "he")):
        c = four[key]["mean_curve"]
        h = _hit(c)
        lines.append(
            f"| `{name}` | `{c[0]:.4f}` | `{c[9]:.4f}` | `{c[49]:.4f}` | `{c[99]:.4f}` | `{h if h else 'never'}` | `{four[key]['loss_lt_0_1_count']}/20` | `{four[key]['mean_acc_pct']:.1f}%` |"
        )
    lines += [
        "",
        "Same runs in the mission's section-8 result-example format (`Epoch k Loss` = 20-seed mean loss of the k-th epoch, `losses[k-1]`):",
        "",
        "| Initialization | Epoch 5 Loss | Epoch 50 Loss | Epoch 100 Loss | Converged? |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, name in (("zero_relu_h8", "Zero Init"), ("random_relu_h8", "Random Init"), ("he_relu_h8", "He Init")):
        c = four[key]["mean_curve"]
        h = _hit(c)
        n_ok = four[key]["loss_lt_0_1_count"]
        if abs(c[49] - c[0]) < 1e-6:
            verdict = f"No (Stuck, {n_ok}/20 seeds < 0.1)"
        else:
            verdict = f"Yes (mean < 0.1 at epoch {h}, {n_ok}/20 seeds)" if h else f"Partly ({n_ok}/20 seeds < 0.1)"
        lines.append(f"| {name} | `{c[4]:.4f}` | `{c[49]:.4f}` | `{c[99]:.4f}` | {verdict} |")
    lines += [
        "",
        "### 3-2. load_digits, 1 epoch (45 steps)",
        "",
        "| Init | Loss step 1 | Loss step 45 | Test acc `lr=0.1` | Test acc `lr=0.5` |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in ("zero", "random", "he"):
        lines.append(
            f"| `{name}` | `{d01[name]['first_iter_loss']:.4f}` | `{d01[name]['last_iter_loss']:.4f}` | `{d01[name]['test_acc_pct']:.2f}%` | `{d05[name]['test_acc_pct']:.2f}%` |"
        )
    if mnist_payload:
        lines += [
            "",
            "### 3-3. Original MNIST, 1 epoch (optional track)",
            "",
            "| Init | Loss step 1 | Loss step 100 | Loss last step | Test acc |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name in ("zero", "random", "he"):
            r = mnist_payload["runs"][name]
            lines.append(
                f"| `{name}` | `{r['first_iter_loss']:.4f}` | `{r['early_iter_losses'][99]:.4f}` | `{r['last_iter_loss']:.4f}` | `{r['test_acc_pct']:.2f}%` |"
            )
    rz, rr, rh = four["zero_relu_h8"], four["random_relu_h8"], four["he_relu_h8"]
    lines += [
        "",
        "## 4. Analysis",
        "",
        f"1. **Zero fails completely - and the reason is symmetry.** XOR loss stays at `ln 2 = {g2['loss_at_50']:.4f}` at epoch 50 and 100, accuracy `{g2['acc_pct']:.1f}%`, `0/20` seeds converge, `‖dW1‖ = {g2['max_grad_norm_w1']:.1e}`. On digits the 1-epoch accuracy is `{d01['zero']['test_acc_pct']:.2f}%` (= predicting one class). With all weights equal, every hidden unit computes the same value and gets the same gradient; on XOR the gradient is even exactly zero (W2 = 0 makes δ1 = 0, ReLU'(0) = 0, balanced labels make ∇b2 = 0). To separate 'symmetry' from 'zero gradient', `xor_report.md` §1-b uses a **constant** init (all weights = 0.5): gradients stay non-zero (tanh: min `‖dW1‖ = {sym[0]['min_grad_norm_w1']:.2e}`) and loss falls to `{sym[0]['loss_end']:.4f}` after {sym[0]['epochs']} epochs, but the hidden columns never differ (`{sym[0]['max_w1_col_symmetry_diff']:.1e}`), so 8 units act as one and accuracy is capped at `{sym[0]['acc']*100:.0f}%`.",
        f"2. **Random N(0,1) learns, but starts badly and is fragile.** On the small XOR net it converges in `{rr['loss_lt_0_1_count']}/20` seeds (He: `{rh['loss_lt_0_1_count']}/20`) and its mean curve crosses 0.1 at epoch `{_hit(rr['mean_curve'])}` vs He `{_hit(rh['mean_curve'])}` - the gap is modest, and for a structural reason: the XOR first layer has n_in = 2, so He's std sqrt(2/2) = 1 is *identical* to Random N(0, 1) (same seed -> same W1); only the output layer differs (He std sqrt(2/8) = 0.5 vs 1). The cost appears as fan-in grows: the first-step digits loss is `{d01['random']['first_iter_loss']:.2f}` vs He `{d01['he']['first_iter_loss']:.2f}`"
        + (f", on MNIST (fan-in 784) `{mnist_payload['runs']['random']['first_iter_loss']:.1f}` vs `{mnist_payload['runs']['he']['first_iter_loss']:.2f}`" if mnist_payload else "")
        + f", because with std 1 the pre-activation variance grows ~ n_in and the softmax saturates (confidently wrong). 1-epoch digits accuracy at `lr=0.1`: random `{d01['random']['test_acc_pct']:.2f}%` vs He `{d01['he']['test_acc_pct']:.2f}%`"
        + (f"; MNIST: `{mnist_payload['runs']['random']['test_acc_pct']:.2f}%` vs `{mnist_payload['runs']['he']['test_acc_pct']:.2f}%`." if mnist_payload else "."),
        f"3. **He keeps the signal scale and is the most reliable.** Var(W) = 2/n_in compensates for ReLU zeroing half of the inputs, so activations keep roughly constant variance layer to layer. He gives the lowest XOR curve (`{rh['mean_loss_end']:.4f}` at epoch 100, `{rh['loss_lt_0_1_count']}/20`), the lowest initial loss on digits"
        + ("/MNIST" if mnist_payload else "")
        + f", and passes G4 (`{g4['he_lr05_acc_pct']:.2f}%` at `lr=0.5`; `{g4['he_lr01_acc_pct']:.2f}%` at `lr=0.1` - 45 steps are not enough at the small rate, so the 1-epoch criterion depends on lr as well as init).",
        f"4. **Depth makes the difference explode** (`xor_report.md` §5, linear layers, width 16, 20 seeds): ‖dL/dW1‖ with std 1.0 grows `{deep['random']['2']:.2e} -> {deep['random']['20']:.2e}` from 2 to 20 layers, while the mission's Xavier keeps `{deep['xavier']['2']:.2e} -> {deep['xavier']['20']:.2e}`. This is the vanishing/exploding-gradient mechanism the mission asks to explain.",
        "",
        "## 5. Training verification summary (gates)",
        "",
        "| Gate | Criterion (mission text) | Measured | Verdict |",
        "| --- | --- | --- | --- |",
        f"| G1 | Gradient check, all layers rel. err `< 1e-7` (`eps=1e-5`) | max `{gradcheck_payload['max_rel_error']:.3e}` over {len(gradcheck_payload['layer_suite'])} modules; eps sweep `1e-05`: `{eps_rows['1e-05']:.3e}`; float64 `{dt['float64_best_rel_error']:.2e}` vs float32 `{dt['float32_best_rel_error']:.2e}` | **{'PASS' if gates_payload['G1']['pass'] else 'FAIL'}** |",
        f"| G2 | Zero init: no loss decrease after 50 epochs | `{g2['loss_at_0']:.4f} -> {g2['loss_at_50']:.4f} -> {g2['loss_at_100']:.4f}`, `0/20` | **{'PASS' if gates_payload['G2']['pass'] else 'FAIL'}** |",
        f"| G3 | He init XOR: loss `< 0.1` or acc `>= 95%` within 100 epochs | `2-8-1` `lr=1.0`: `{e3['he+relu h8 lr1.0']['loss_lt_0_1_count']}/20` seeds, mean `{e3['he+relu h8 lr1.0']['mean_loss_end']:.4f}` (smaller `2-4-1` `lr=0.5`: `{e3['he+relu h4 lr0.5 (소형 설정)']['loss_lt_0_1_count']}/20`) | **{'PASS' if gates_payload['G3']['pass'] else 'FAIL'}** |",
        f"| G4 | MNIST (small) 1 epoch `>= 80%` | load_digits He `lr=0.5`: `{g4['he_lr05_acc_pct']:.2f}%`"
        + (f"; original MNIST He: `{mnist_payload['runs']['he']['test_acc_pct']:.2f}%`" if mnist_payload else "")
        + f" | **{'PASS' if gates_payload['G4']['pass'] else 'FAIL'}** |",
        "",
        "## 6. Other figures and sub-reports",
        "",
        "- `figures/fig1_gradcheck_eps_dtype.png` - eps U-curve, float64 vs float32, per-module gradcheck",
        "- `figures/fig2_xor_init_comparison.png` - XOR 4-init curves (same ReLU net), 20-seed rates, depth audit",
        "- `figures/fig3_optimizer_and_activations.png` - SGD vs Adam, bonus activations",
        "- `figures/fig4_digits_training_and_regularization.png` - digits init x lr, bonus Dropout/L2",
        "- [`verification_report.md`](verification_report.md) · [`gradcheck_report.md`](gradcheck_report.md) · [`xor_report.md`](xor_report.md) · [`digits_report.md`](digits_report.md)"
        + (" · [`mnist_report.md`](mnist_report.md)" if mnist_payload else ""),
        "- Hand derivations: [`docs/hand_derivations.md`](../docs/hand_derivations.md)",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs(REPORTS_DIR, REPORT_COMPAT_DIR, FIGURES_DIR)

    print("[1/6] Running numerical gradient check suite (G1)...")
    gradcheck_payload = run_gradient_check()

    print("[2/6] Running XOR initialization, symmetry, and optimizer experiments (G2, G3)...")
    xor_payload = run_xor_experiments()

    print("[3/6] Running load_digits 1-epoch and bonus regularization/activation experiments (G4)...")
    digits_payload = run_digits_experiments()

    print("[4/6] Original MNIST 1-epoch optional track (downloads to data/mnist/, skipped if offline)...")
    mnist_payload = run_mnist_experiments()
    if mnist_payload is None and (REPORTS_DIR / "mnist_metrics.json").exists():
        mnist_payload = json.loads((REPORTS_DIR / "mnist_metrics.json").read_text(encoding="utf-8"))

    print("[5/6] Generating figures in figures/...")
    _plot_fig1_gradcheck(gradcheck_payload, FIGURES_DIR / "fig1_gradcheck_eps_dtype.png")
    _plot_fig2_xor_init(xor_payload, FIGURES_DIR / "fig2_xor_init_comparison.png")
    _plot_fig3_optim_and_act(
        xor_payload, digits_payload, FIGURES_DIR / "fig3_optimizer_and_activations.png"
    )
    _plot_fig4_digits(digits_payload, FIGURES_DIR / "fig4_digits_training_and_regularization.png")
    _plot_fig5_required_init_comparison(
        xor_payload, digits_payload, mnist_payload, FIGURES_DIR / "fig5_init_comparison_zero_random_he.png"
    )

    print("[6/6] Writing experiment report, recording gates.json and summary reports...")
    # experiment_report.md 는 gates 판정(G1..G4)을 표에 쓰므로, 먼저 gates 를 계산한 뒤 보고서를 쓰고,
    # 보고서 해시까지 넣기 위해 gates 를 한 번 더 기록한다.
    gates_payload = build_gates_payload()
    _write_master_experiment_report(
        REPORTS_DIR / "experiment_report.md",
        gradcheck_payload,
        xor_payload,
        digits_payload,
        mnist_payload,
        gates_payload,
    )
    gates_payload = build_gates_payload()

    summary_payload = {
        "mission": "A6-1",
        "all_gates_passed": gates_payload["all_passed"],
        "gradcheck_max_rel_error": gradcheck_payload["max_rel_error"],
        "eps_1e5_rel_error": gradcheck_payload["eps_sweep"]["best_rel_error"],
        "zero_init_loss_50": xor_payload["g2_zero_symmetry"]["loss_at_50"],
        "xor_he_h8_lr10_rate_pct": xor_payload["e3_20seed_table"]["he+relu h8 lr1.0"]["loss_lt_0_1_rate_pct"],
        "xor_he_h8_lr10_mean_loss": xor_payload["e3_20seed_table"]["he+relu h8 lr1.0"]["mean_loss_end"],
        "digits_he_lr01_acc_pct": digits_payload["g4_summary"]["he_lr01_acc_pct"],
        "digits_he_lr05_acc_pct": digits_payload["g4_summary"]["he_lr05_acc_pct"],
        "digits_he_5ep_wd_acc_pct": digits_payload["g4_summary"]["he_5ep_wd_acc_pct"],
        "gradcheck_num_modules": len(gradcheck_payload["layer_suite"]),
        "mnist_he_1ep_acc_pct": mnist_payload["summary"]["he_1ep_acc_pct"] if mnist_payload else None,
    }
    dump_json(REPORTS_DIR / "summary.json", summary_payload)
    dump_json(REPORTS_DIR / "metrics.json", summary_payload)

    # Mirror markdown reports into report/ directory for spec §2-1 compatibility
    # (report/ 사본에서는 ../figures 상대경로가 그대로 유효하다: report/ 와 reports/ 가 같은 깊이)
    for md_name in (
        "experiment_report.md",
        "verification_report.md",
        "gradcheck_report.md",
        "xor_report.md",
        "digits_report.md",
        "mnist_report.md",
    ):
        if (REPORTS_DIR / md_name).exists():
            shutil.copy2(REPORTS_DIR / md_name, REPORT_COMPAT_DIR / md_name)

    print("All A6-1 experiments, figures, and gate artifacts completed successfully.")


if __name__ == "__main__":
    main()
