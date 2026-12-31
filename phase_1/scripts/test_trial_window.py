#!/usr/bin/env python3
"""
The window computation on real data (#8's acceptance criteria).

- CI: a 10% sample of the trial (fixtures/trial_sample/), checked against figures
  from reference_root_changes.py, a separate script that shares no code with the
  validator.
- Locally: the full trial reproduces the documented figures and the committed
  window record. It needs the trial data (414 MB, not in git), so it's skipped,
  with the reason, where the data isn't present.
"""

import json
import os
from pathlib import Path

import pytest

from determinism_validation import DeterminismValidator, compute_window

pytestmark = pytest.mark.integration

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SAMPLE = HERE / "fixtures" / "trial_sample"
QWEN = "qwen1.5-moe-a2.7b"
RECORD = REPO / "phase_1" / "near_tie_windows" / f"{QWEN}.json"
TRIAL = Path(os.environ.get("MOE_TRIAL_DIR", REPO / "data" / "phase_1_trial_38ef1da"))


def test_the_sample_matches_the_independent_reference():
    """reference_root_changes.py on the sample: 339 root changes, largest gap 0.00027835."""
    record = compute_window(SAMPLE, model=QWEN)  # the trial predates manifests (#134)
    assert record["root_changes"] == 339
    assert record["largest_root_gap"] == pytest.approx(0.00027835, abs=5e-9)
    assert record["window"] == pytest.approx(3 * record["largest_root_gap"])


def test_the_samples_breakdowns_match_the_independent_reference():
    """(changed, root changes) per group, as reference_root_changes.py prints them. Counts only:
    the sample keeps just the rows where some ordering changed, so its shares aren't the model's."""
    result = DeterminismValidator(SAMPLE).check_near_tie()

    def counts(records, key):
        return {r[key]: (r["changed_decisions"], r["root_changes"]) for r in records}

    assert counts(result.by_dataset, "dataset") == {"gsm8k": (2108, 215), "mbpp": (463, 124)}
    assert counts(result.by_position, "position_bucket") == {
        "0": (186, 108), "1-4": (54, 19), "5-16": (563, 114), "17-64": (1570, 98), "65+": (198, 0)}
    assert list(counts(result.by_layer, "layer_index").items()) == list(enumerate([
        (23, 23), (44, 38), (55, 42), (37, 15), (69, 33), (58, 15), (37, 2), (46, 14),
        (92, 30), (89, 29), (67, 13), (81, 14), (86, 16), (56, 2), (93, 7), (82, 1),
        (107, 2), (131, 4), (175, 5), (170, 9), (236, 10), (238, 5), (283, 5), (216, 5)]))
    assert result.root_gaps["exact_ties"] == 286


def test_the_committed_window_record_matches_the_documented_figures():
    """phase_1/docs/determinism_check.md: 3,429 root changes, largest gap 0.00035036, window about 0.00105."""
    record = json.loads(RECORD.read_text())
    assert record["root_changes"] == 3429
    assert record["largest_root_gap"] == pytest.approx(0.00035036, abs=5e-9)
    assert record["window"] == pytest.approx(0.00105, abs=5e-6)
    assert record["comparison"] == "ordering 0 against each other ordering"
    assert (record["target_rate"], record["margin"], record["required_root_changes"]) == (0.01, 3.0, 99)


@pytest.mark.trial_data
@pytest.mark.skipif(not (TRIAL / "determinism").is_dir(),
                    reason=f"needs the full trial data at {TRIAL} (414 MB, not in git); set MOE_TRIAL_DIR")
def test_the_full_trial_reproduces_the_window_record():
    record = json.loads(RECORD.read_text())
    recomputed = compute_window(TRIAL, model=QWEN)
    for field in ("root_changes", "largest_root_gap", "window", "pilot_files", "experts_per_token"):
        assert recomputed[field] == record[field], field
