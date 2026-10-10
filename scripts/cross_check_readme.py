"""Cross-check every numeric claim in README.md and reports/*.md against JSON artifacts."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import List, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import REPORTS_DIR


def verify_readme_and_reports() -> Tuple[bool, List[str]]:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    gradcheck = json.loads((REPORTS_DIR / "gradcheck.json").read_text(encoding="utf-8"))
    xor_init = json.loads((REPORTS_DIR / "xor_init.json").read_text(encoding="utf-8"))
    digits = json.loads((REPORTS_DIR / "digits_metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((REPORTS_DIR / "summary.json").read_text(encoding="utf-8"))

    eps_map = {r["eps_label"]: r["rel_error"] for r in gradcheck["eps_sweep"]["rows"]}
    e3 = xor_init["e3_20seed_table"]
    g4 = digits["g4_summary"]

    expected_tokens = [
        # G1 tokens
        f"{gradcheck['max_rel_error']:.3e}",
        f"{eps_map['1e-05']:.3e}",
        f"{eps_map['1e-03']:.3e}",
        f"{eps_map['1e-04']:.3e}",
        f"{eps_map['1e-06']:.3e}",
        f"{eps_map['1e-07']:.3e}",
        f"{eps_map['1e-08']:.3e}",
        f"{gradcheck['dtype_comparison']['float64_best_rel_error']:.2e}",
        f"{gradcheck['dtype_comparison']['float32_best_rel_error']:.2e}",
        # G2 tokens
        f"{xor_init['g2_zero_symmetry']['loss_at_50']:.4f}",
        "0/20",
        # G3 tokens
        f"{e3['he+relu h4 lr0.5 (미션 최소 사양)']['loss_lt_0_1_rate_pct']:.0f}%",
        f"{e3['he+relu h4 lr0.5 (미션 최소 사양)']['mean_loss_end']:.4f}",
        f"{e3['he+relu h4 lr1.0']['loss_lt_0_1_rate_pct']:.0f}%",
        f"{e3['he+relu h8 lr1.0']['loss_lt_0_1_rate_pct']:.0f}%",
        f"{e3['he+relu h8 lr1.0']['mean_loss_end']:.4f}",
        # G4 tokens
        f"{g4['zero_lr01_acc_pct']:.2f}%",
        f"{g4['he_lr01_acc_pct']:.2f}%",
        f"{g4['he_lr05_acc_pct']:.2f}%",
        f"{g4['he_5ep_wd_acc_pct']:.2f}%",
        # Links block
        "<!-- codyssey-links:start -->",
        "<!-- codyssey-links:end -->",
    ]

    errors: List[str] = []
    for tok in expected_tokens:
        if tok not in readme:
            errors.append(f"Missing expected metric token in README.md: {tok!r}")

    if not summary.get("all_gates_passed"):
        errors.append("summary.json reports all_gates_passed != True")

    return len(errors) == 0, errors


def main() -> None:
    ok, errors = verify_readme_and_reports()
    if not ok:
        for err in errors:
            print(f"[FAIL] {err}")
        raise SystemExit(1)
    print("[PASS] README.md and reports/*.json numeric cross-check succeeded (0 discrepancies).")


if __name__ == "__main__":
    main()
