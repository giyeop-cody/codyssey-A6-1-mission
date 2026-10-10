"""Self-check test suite ensuring README, reports, and specification requirements stay synchronized."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_requirements import check_all_requirements
from scripts.cross_check_readme import verify_readme_and_reports


def test_all_specification_requirements_met():
    ok, checks = check_all_requirements()
    failed = [c for c in checks if not c["passed"]]
    assert ok is True, f"Failed requirements: {failed}"


def test_readme_and_json_reports_consistent():
    ok, errors = verify_readme_and_reports()
    assert ok is True, f"README/Report numeric drift: {errors}"
