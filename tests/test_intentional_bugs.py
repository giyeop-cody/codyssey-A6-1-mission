"""Tests verifying that numerical gradient checking catches all 6 intentional backward mutations."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.gradcheck import mutation_detection_suite


def test_intentional_backward_mutations_caught():
    records = mutation_detection_suite()
    bugs = [r for r in records if not str(r["bug_id"]).startswith("REF_")]
    ref = [r for r in records if str(r["bug_id"]).startswith("REF_")][0]

    assert len(bugs) == 6
    ids = {b['bug_id'] for b in bugs}
    assert 'B6_grad_overwrite_not_accumulate' in ids  # `=` vs `+=` 누적 버그
    for b in bugs:
        assert b["caught"] is True, f"Mutation {b['bug_id']} was not caught!"
    assert ref["rel_error"] <= 1e-7
