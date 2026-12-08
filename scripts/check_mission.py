"""8-Stage Comprehensive Self-Check Script for Codyssey A6-1 Mission Repository."""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import FIGURES_DIR, REPORTS_DIR
from scripts.check_requirements import check_all_requirements
from scripts.cross_check_readme import verify_readme_and_reports
from src._common import sha256_file
from src.engine.gradcheck import mutation_detection_suite

SEED_PAT = re.compile(r"(?:seed\s*=\s*\d+|default_rng\(\s*\d+|RandomState\(\s*\d+|random\.seed\(\s*\d+)")
CJK_PAT = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff]")


def _check_markdown_tables_and_cjk() -> list[str]:
    issues: list[str] = []
    md_files = [ROOT / "README.md", *ROOT.glob("docs/*.md"), *ROOT.glob("reports/*.md")]
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        if CJK_PAT.search(text):
            issues.append(f"CJK/kana characters found in {md.relative_to(ROOT)}")
        lines = text.splitlines()
        in_fence = False
        expected_cols = None
        for idx, line in enumerate(lines, 1):
            s = line.strip()
            if s.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if s.startswith("|") and s.endswith("|"):
                cols = len([c for c in s.split("|")[1:-1]])
                if expected_cols is None:
                    expected_cols = cols
                elif cols != expected_cols:
                    issues.append(
                        f"Table column mismatch in {md.relative_to(ROOT)}:{idx} ({cols} vs {expected_cols})"
                    )
            else:
                expected_cols = None
    return issues


def _check_seed_literals() -> list[str]:
    bad: list[str] = []
    for folder in ("src", "scripts", "examples"):
        for p in (ROOT / folder).rglob("*.py"):
            txt = p.read_text(encoding="utf-8")
            if SEED_PAT.search(txt):
                bad.append(str(p.relative_to(ROOT)))
    return bad


def _check_gates_hashes() -> list[str]:
    issues: list[str] = []
    gates_path = REPORTS_DIR / "gates.json"
    if not gates_path.exists():
        return ["reports/gates.json missing"]
    data = json.loads(gates_path.read_text(encoding="utf-8"))
    if not data.get("all_passed"):
        issues.append("gates.json all_passed is False")
    for gid in ("G1", "G2", "G3", "G4"):
        g = data.get("gates", {}).get(gid, {})
        if not g.get("passed"):
            issues.append(f"{gid} passed is False")
        for rel, expected_sha in g.get("artifact_sha256", {}).items():
            target = ROOT / rel
            if not target.exists():
                issues.append(f"{gid} artifact missing: {rel}")
            elif sha256_file(target) != expected_sha:
                issues.append(f"{gid} artifact SHA256 mismatch: {rel}")
    exp_sha = data.get("experiment_report_sha256")
    exp_path = REPORTS_DIR / "experiment_report.md"
    if not exp_sha or not exp_path.exists() or sha256_file(exp_path) != exp_sha:
        issues.append("experiment_report.md SHA256 missing or mismatch")
    return issues


def main() -> None:
    print("=== A6-1 Mission 8-Stage Comprehensive Self-Check ===")
    failed = False

    # Stage 1: Requirements & checklist
    req_ok, req_list = check_all_requirements()
    print(f"[Stage 1] Specification Requirements ({sum(c['passed'] for c in req_list)}/{len(req_list)}): {'PASS' if req_ok else 'FAIL'}")
    if not req_ok:
        failed = True

    # Stage 2: Gates & Artifact SHA256
    hash_issues = _check_gates_hashes()
    print(f"[Stage 2] Gates G1-G4 & Artifact SHA256 Hashes: {'PASS' if not hash_issues else 'FAIL'}")
    for iss in hash_issues:
        print(f"   - {iss}")
        failed = True

    # Stage 3: README & Reports numeric cross-check
    readme_ok, readme_errs = verify_readme_and_reports()
    print(f"[Stage 3] README.md <-> JSON Numeric Cross-Check: {'PASS' if readme_ok else 'FAIL'}")
    for err in readme_errs:
        print(f"   - {err}")
        failed = True

    # Stage 4: Intentional backward bug mutation detection
    muts = mutation_detection_suite()
    bugs = [m for m in muts if not str(m["bug_id"]).startswith("REF_")]
    muts_ok = len(bugs) >= 6 and all(m["caught"] for m in bugs)
    print(f"[Stage 4] Intentional Bug Mutation Suite ({sum(m['caught'] for m in bugs)}/{len(bugs)} caught): {'PASS' if muts_ok else 'FAIL'}")
    if not muts_ok:
        failed = True

    # Stage 5: Seed literal hygiene
    bad_seeds = _check_seed_literals()
    print(f"[Stage 5] Single-Source Seed Hygiene (config.py): {'PASS' if not bad_seeds else 'FAIL'}")
    if bad_seeds:
        print(f"   - Scattered seed literals in: {bad_seeds}")
        failed = True

    # Stage 6: Markdown tables & CJK check
    md_issues = _check_markdown_tables_and_cjk()
    print(f"[Stage 6] Markdown Table Alignment & Zero CJK Check: {'PASS' if not md_issues else 'FAIL'}")
    for iss in md_issues:
        print(f"   - {iss}")
        failed = True

    # Stage 7: Figures integrity
    figs = sorted(FIGURES_DIR.glob("*.png"))
    figs_ok = len(figs) == 5 and all(f.stat().st_size > 20_000 for f in figs)
    print(f"[Stage 7] Visual Figures Integrity ({len(figs)} PNGs): {'PASS' if figs_ok else 'FAIL'}")
    if not figs_ok:
        failed = True

    # Stage 8: Hand derivations document check
    deriv_path = ROOT / "docs" / "hand_derivations.md"
    deriv_ok = deriv_path.exists() and deriv_path.stat().st_size > 2_000
    print(f"[Stage 8] Hand Derivations Document (P0): {'PASS' if deriv_ok else 'FAIL'}")
    if not deriv_ok:
        failed = True

    if failed:
        raise SystemExit(1)
    print("=== ALL 8 SELF-CHECK STAGES PASSED ===")


if __name__ == "__main__":
    main()
