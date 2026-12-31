#!/usr/bin/env python3
"""
The determinism check as decided in phase_1/docs/determinism_check.md (#128, #8):
root changes, a near-tie window computed from a pilot run, warnings rather
than failures for cross-batch changes, and a same-batch bitwise check.
"""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from run_manifest import write_manifest
from determinism_validation import (
    DeterminismValidator,
    InsufficientPilotError,
    compare_orderings,
    compute_window,
    required_root_changes,
)
from parquet_storage import ROUTING_SCHEMA
from routing_test_helpers import QWEN_TOP_K, routing_row

pytestmark = pytest.mark.integration

# 8 toy experts, top 4. The gap between the 4th and 5th is what the check measures.
CLEAR = [0.40, 0.25, 0.15, 0.10, 0.04, 0.03, 0.02, 0.01]          # gap 0.06
NEAR_TIE = [0.40, 0.25, 0.15, 0.0905, 0.0895, 0.01, 0.005, 0.005]  # gap 0.001
TIE = [0.40, 0.25, 0.15, 0.09, 0.09, 0.01, 0.005, 0.005]          # gap 0: an exact tie
TOP4 = [0, 1, 2, 3]
SWAPPED = [0, 1, 2, 4]  # the 4th expert lost the near-tie to the 5th


def write(path, rows):
    """rows: (sequence_id, position, layer, probs, selected_experts)."""
    records = [
        routing_row(sequence_id=s, token_position=p, layer_index=l, expert_probs=probs,
                    selected_experts=sel, selected_probs=[probs[e] for e in sel])
        for s, p, l, probs, sel in rows
    ]
    pq.write_table(pa.Table.from_pylist(records, schema=ROUTING_SCHEMA), path)


def grid(sequences=("s0",), positions=4, layers=4, probs=CLEAR):
    """Every (sequence, position, layer) with the same routing."""
    return {(s, p, l): (probs, TOP4) for s in sequences for p in range(positions) for l in range(layers)}


def write_grid(path, cells):
    write(path, [(s, p, l, probs, sel) for (s, p, l), (probs, sel) in sorted(cells.items())])


def changes(tmp_path, changed_cells, base=None):
    """Compare a reference run with one where changed_cells route differently."""
    base = base or grid()
    write_grid(tmp_path / "run_0_gsm8k.parquet", base)
    other = dict(base)
    other.update(changed_cells)
    write_grid(tmp_path / "run_1_gsm8k.parquet", other)
    return compare_orderings(tmp_path / "run_0_gsm8k.parquet", tmp_path / "run_1_gsm8k.parquet")


def roots(result):
    rows = result.changes[result.changes.is_root]
    return sorted(zip(rows.sequence_id, rows.token_position, rows.layer_index))


# ---------- which changes are root changes ----------

def test_a_change_with_no_earlier_change_is_a_root(tmp_path):
    result = changes(tmp_path, {("s0", 1, 2): (NEAR_TIE, SWAPPED)})
    assert len(result.changes) == 1 and roots(result) == [("s0", 1, 2)]


def test_a_later_change_on_the_same_token_is_a_knock_on(tmp_path):
    result = changes(tmp_path, {("s0", 1, 0): (NEAR_TIE, SWAPPED), ("s0", 1, 2): (CLEAR, SWAPPED)})
    assert roots(result) == [("s0", 1, 0)]


def test_a_change_after_an_earlier_tokens_lower_layer_change_is_a_knock_on(tmp_path):
    """Waleed's point (#128): attention carries a change to later tokens."""
    result = changes(tmp_path, {("s0", 0, 0): (NEAR_TIE, SWAPPED), ("s0", 3, 1): (CLEAR, SWAPPED)})
    assert roots(result) == [("s0", 0, 0)]


def test_an_earlier_tokens_change_at_a_higher_layer_is_not_a_cause(tmp_path):
    """A change at a higher layer can't reach a lower layer of a later token."""
    result = changes(tmp_path, {("s0", 0, 3): (NEAR_TIE, SWAPPED), ("s0", 2, 1): (NEAR_TIE, SWAPPED)})
    assert roots(result) == [("s0", 0, 3), ("s0", 2, 1)]


def test_a_later_tokens_change_is_not_a_cause(tmp_path):
    """Attention is causal: a later token can't affect an earlier one."""
    result = changes(tmp_path, {("s0", 3, 0): (NEAR_TIE, SWAPPED), ("s0", 1, 2): (NEAR_TIE, SWAPPED)})
    assert roots(result) == [("s0", 1, 2), ("s0", 3, 0)]


def test_sequences_are_independent(tmp_path):
    base = grid(sequences=("s0", "s1"))
    result = changes(tmp_path, {("s0", 0, 0): (NEAR_TIE, SWAPPED), ("s1", 2, 1): (NEAR_TIE, SWAPPED)}, base)
    assert roots(result) == [("s0", 0, 0), ("s1", 2, 1)]


# ---------- what counts as a change, and its gap ----------

def test_a_change_is_read_from_the_routers_choice(tmp_path):
    """Identical probabilities with an exact tie can still route differently; that's a change."""
    base = grid(probs=TIE)
    result = changes(tmp_path, {("s0", 0, 0): (TIE, SWAPPED)}, base)
    assert len(result.changes) == 1
    assert result.changes.gap.iloc[0] == 0.0


def test_the_same_experts_in_a_different_order_are_not_a_change(tmp_path):
    result = changes(tmp_path, {("s0", 0, 0): (CLEAR, list(reversed(TOP4)))})
    assert result.changes.empty and result.compared == 16


def test_the_gap_is_the_smaller_of_the_two_orderings_gaps(tmp_path):
    result = changes(tmp_path, {("s0", 0, 0): (NEAR_TIE, SWAPPED)})  # 0.06 in run 0, 0.001 in run 1
    assert result.changes.gap.iloc[0] == pytest.approx(0.001, abs=1e-6)


def test_missing_and_duplicate_rows_are_problems_not_passes(tmp_path):
    base = grid()
    write_grid(tmp_path / "run_0_gsm8k.parquet", base)
    fewer = dict(base)
    del fewer[("s0", 0, 0)]
    write_grid(tmp_path / "run_1_gsm8k.parquet", fewer)
    result = compare_orderings(tmp_path / "run_0_gsm8k.parquet", tmp_path / "run_1_gsm8k.parquet")
    assert any("not in both" in p for p in result.problems)

    rows = [(s, p, l, probs, sel) for (s, p, l), (probs, sel) in sorted(base.items())]
    write(tmp_path / "run_2_gsm8k.parquet", rows + rows[:1])
    result = compare_orderings(tmp_path / "run_0_gsm8k.parquet", tmp_path / "run_2_gsm8k.parquet")
    assert any("duplicate" in p for p in result.problems)


# ---------- computing the window from a pilot ----------

def test_the_required_count_comes_from_the_target_rate():
    assert required_root_changes(0.01) == 99
    assert required_root_changes(0.05) == 19


def pilot_with_roots(folder, gaps):
    """A pilot whose ordering 1 has one root change per gap, each in its own sequence."""
    folder.mkdir(parents=True, exist_ok=True)
    ref, other = [], []
    for i, g in enumerate(gaps):
        probs = [0.40, 0.25, 0.15, 0.09 + g / 2, 0.09 - g / 2, 0.01, 0.005, 0.005]
        ref.append((f"s{i}", 0, 0, probs, TOP4))
        other.append((f"s{i}", 0, 0, probs, SWAPPED))
    write(folder / "run_0_gsm8k.parquet", ref)
    write(folder / "run_1_gsm8k.parquet", other)


def test_the_window_is_the_margin_times_the_largest_root_gap(tmp_path):
    gaps = [0.0001 * (i % 7) for i in range(99)] + [0.0004]
    pilot_with_roots(tmp_path / "pilot", gaps)

    record = compute_window(tmp_path / "pilot", target_rate=0.01, margin=3.0, model="toy-moe")

    assert record["root_changes"] == 100
    assert record["largest_root_gap"] == pytest.approx(0.0006, abs=1e-6)
    assert record["window"] == pytest.approx(3 * record["largest_root_gap"])
    assert record["required_root_changes"] == 99 and record["margin"] == 3.0
    assert record["comparison"] == "ordering 0 against each other ordering"
    assert record["pilot_files"]  # each pilot file with its fingerprint


def test_a_pilot_with_too_few_root_changes_is_refused(tmp_path):
    pilot_with_roots(tmp_path / "pilot", [0.0001] * 98)
    with pytest.raises(InsufficientPilotError, match="98 root changes; at least 99"):
        compute_window(tmp_path / "pilot", target_rate=0.01, margin=3.0, model="toy-moe")


def test_orderings_are_compared_with_ordering_0_only(tmp_path):
    """Ordering 2 differs from 0 and from 1; only the 0-vs-2 comparison counts."""
    base = grid()
    write_grid(tmp_path / "run_0_gsm8k.parquet", base)
    write_grid(tmp_path / "run_1_gsm8k.parquet", base)
    changed = dict(base)
    changed[("s0", 0, 0)] = (NEAR_TIE, SWAPPED)
    write_grid(tmp_path / "run_2_gsm8k.parquet", changed)

    result = DeterminismValidator(tmp_path, window={"window": 0.01}).check_near_tie()

    assert result.root_changes == 1  # all pairs would count it twice


# ---------- the near-tie check on a collection ----------

def collection(tmp_path, changed_cells):
    base = grid()
    write_grid(tmp_path / "run_0_gsm8k.parquet", base)
    other = dict(base)
    other.update(changed_cells)
    write_grid(tmp_path / "run_1_gsm8k.parquet", other)
    return DeterminismValidator(tmp_path, window={"window": 0.003})


def test_a_root_change_outside_the_window_is_a_warning_not_a_failure(tmp_path):
    result = collection(tmp_path, {("s0", 1, 1): (CLEAR, SWAPPED)}).check_near_tie()  # gap 0.06
    assert result.status == "ran"
    assert result.root_changes == 1 and len(result.outside_window) == 1
    assert result.outside_window[0]["layer_index"] == 1


def test_knock_ons_are_reported_but_never_warned(tmp_path):
    result = collection(tmp_path, {("s0", 0, 0): (NEAR_TIE, SWAPPED),
                                   ("s0", 2, 3): (CLEAR, SWAPPED)}).check_near_tie()
    assert result.root_changes == 1 and result.knock_ons == 1
    assert result.outside_window == []


def test_without_a_window_record_the_check_does_not_run(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_grid(tmp_path / "run_1_gsm8k.parquet", grid())
    result = DeterminismValidator(tmp_path).check_near_tie()
    assert result.status == "not_run" and "window" in result.reason


def test_without_a_window_record_missing_rows_still_fail_the_check(tmp_path):
    """#60 review, point 1: the notebook passes no window, so data problems must
    still be found without one."""
    base = grid()
    write_grid(tmp_path / "run_0_gsm8k.parquet", base)
    fewer = dict(base)
    del fewer[("s0", 0, 0)]
    write_grid(tmp_path / "run_1_gsm8k.parquet", fewer)
    result = DeterminismValidator(tmp_path).check_near_tie()
    assert result.status == "failed"
    assert any("not in both" in p for p in result.problems)


def test_a_failed_check_without_a_window_record_still_writes_a_summary(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_manifest(tmp_path, {"status": "finished", "model": "toy-moe"})  # validate_all needs one (#134)
    report = DeterminismValidator(tmp_path).validate_all()
    assert report.near_tie.status == "failed" and "no window record" in report.summary


def test_without_a_window_record_too_few_orderings_fail_the_check(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    result = DeterminismValidator(tmp_path).check_near_tie()
    assert result.status == "failed"
    assert any("at least 2" in p for p in result.problems)


def test_the_window_can_be_read_from_a_record_file(tmp_path):
    record = tmp_path / "window.json"
    record.write_text(json.dumps({"window": 0.003, "pilot": "trial"}))
    validator = collection(tmp_path, {})
    validator = DeterminismValidator(tmp_path, window=record)
    assert validator.check_near_tie().window == 0.003


# ---------- the same-batch check ----------

def test_an_identical_repeat_passes_the_same_batch_check(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_grid(tmp_path / "run_1_gsm8k.parquet", grid())
    write_grid(tmp_path / "repeat_run_0_gsm8k.parquet", grid())
    assert DeterminismValidator(tmp_path).check_same_batch().status == "passed"


def test_any_difference_in_a_repeat_fails_the_same_batch_check(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    nudged = grid()
    nudged[("s0", 2, 2)] = ([CLEAR[0] - 1e-6, CLEAR[1] + 1e-6] + CLEAR[2:], TOP4)
    write_grid(tmp_path / "repeat_run_0_gsm8k.parquet", nudged)
    result = DeterminismValidator(tmp_path).check_same_batch()
    assert result.status == "failed" and result.differing_rows == 1


def test_without_a_repeat_the_same_batch_check_does_not_run(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_grid(tmp_path / "run_1_gsm8k.parquet", grid())
    result = DeterminismValidator(tmp_path).check_same_batch()
    assert result.status == "not_run" and "repeat" in result.reason


def test_one_repeated_set_is_enough_for_the_same_batch_check(tmp_path):
    """#60 review, point 2: the repeat tests the model and hardware, so it isn't
    needed per dataset (SYSTEM_DESIGN.md, validation step 1)."""
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_grid(tmp_path / "run_0_mbpp.parquet", grid())
    write_grid(tmp_path / "repeat_run_0_gsm8k.parquet", grid())
    assert DeterminismValidator(tmp_path).check_same_batch().status == "passed"


def test_a_missing_named_repeat_set_fails_the_same_batch_check(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_grid(tmp_path / "run_0_mbpp.parquet", grid())
    write_grid(tmp_path / "repeat_run_0_gsm8k.parquet", grid())
    result = DeterminismValidator(tmp_path, repeat_sets=["mbpp"]).check_same_batch()
    assert result.status == "failed"
    assert any("named repeat set is missing" in p for p in result.problems)


def test_a_named_repeat_set_with_no_files_at_all_fails_not_skips(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    result = DeterminismValidator(tmp_path, repeat_sets=["gsm8k"]).check_same_batch()
    assert result.status == "failed"


def test_an_empty_repeat_fails_the_same_batch_check(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_grid(tmp_path / "run_0_mbpp.parquet", grid())
    write_grid(tmp_path / "repeat_run_0_gsm8k.parquet", grid())
    write(tmp_path / "repeat_run_0_mbpp.parquet", [])
    result = DeterminismValidator(tmp_path).check_same_batch()
    assert result.status == "failed" and result.problems


def test_a_check_that_did_not_run_keeps_the_report_from_passing(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_grid(tmp_path / "run_1_gsm8k.parquet", grid())
    write_manifest(tmp_path, {"status": "finished", "model": "toy-moe"})  # validate_all needs one (#134)
    report = DeterminismValidator(tmp_path, window={"model": "toy-moe", "window": 0.003}).validate_all()
    assert report.status == "incomplete" and not report.overall_passed
    assert "same-batch" in report.summary.lower() and "not run" in report.summary.lower()


# ---------- the collection is complete ----------

def full_collection(tmp_path, datasets=("a", "b"), orderings=5):
    (tmp_path / "full").mkdir()
    (tmp_path / "determinism").mkdir()
    for ds in datasets:
        write_grid(tmp_path / "full" / f"{ds}.parquet", grid())
        for i in range(orderings):
            write_grid(tmp_path / "determinism" / f"run_{i}_{ds}.parquet", grid())


def test_a_complete_collection_passes_the_collection_check(tmp_path):
    full_collection(tmp_path)
    result = DeterminismValidator(tmp_path, datasets=["a", "b"], orderings=5).check_collection()
    assert result.status == "passed" and result.problems == []


def test_a_missing_dataset_fails_the_collection_check(tmp_path):
    """#60 review, point 3: a dataset the collection ran must be there."""
    full_collection(tmp_path, datasets=("a",))
    result = DeterminismValidator(tmp_path, datasets=["a", "b"], orderings=5).check_collection()
    assert result.status == "failed"
    assert "full/b.parquet is missing" in result.problems


def test_an_empty_dataset_fails_the_collection_check(tmp_path):
    full_collection(tmp_path)
    write(tmp_path / "full" / "b.parquet", [])
    result = DeterminismValidator(tmp_path, datasets=["a", "b"], orderings=5).check_collection()
    assert result.status == "failed" and "full/b.parquet has no rows" in result.problems


def test_missing_orderings_fail_the_collection_check(tmp_path):
    full_collection(tmp_path, orderings=2)
    result = DeterminismValidator(tmp_path, datasets=["a", "b"], orderings=5).check_collection()
    assert result.status == "failed"
    assert "determinism/run_4_a.parquet is missing" in result.problems


def test_a_missing_full_folder_fails_the_collection_check(tmp_path):
    full_collection(tmp_path)
    for f in (tmp_path / "full").iterdir():
        f.unlink()
    (tmp_path / "full").rmdir()
    result = DeterminismValidator(tmp_path, datasets=["a", "b"], orderings=5).check_collection()
    assert result.status == "failed" and "full/ is missing" in result.problems


def cut_off(path):
    """Truncate a Parquet file to half its bytes, as a copy or write that stopped would."""
    data = path.read_bytes()
    path.write_bytes(data[:len(data) // 2])


def test_a_cut_off_file_fails_the_collection_check(tmp_path):
    """#60 review: a truncated file is reported, not a crash."""
    full_collection(tmp_path)
    cut_off(tmp_path / "full" / "b.parquet")
    result = DeterminismValidator(tmp_path, datasets=["a", "b"], orderings=5).check_collection()
    assert result.status == "failed"
    assert any(p.startswith("full/b.parquet can't be read") for p in result.problems)


def test_without_the_collection_plan_the_report_cannot_pass(tmp_path):
    full_collection(tmp_path)
    result = DeterminismValidator(tmp_path).check_collection()
    assert result.status == "not_run"


# ---------- rows in the full pass ----------

def full_pass(tmp_path, cells=None, extra_rows=()):
    (tmp_path / "full").mkdir()
    cells = grid() if cells is None else cells
    rows = [(s, p, l, probs, sel) for (s, p, l), (probs, sel) in sorted(cells.items())]
    write(tmp_path / "full" / "a.parquet", rows + list(extra_rows))
    return DeterminismValidator(tmp_path).check_data_quality()


def test_a_whole_full_pass_passes_data_quality(tmp_path):
    result = full_pass(tmp_path)
    assert result.passed and result.row_problems == []


def test_a_duplicate_row_in_the_full_pass_fails_data_quality(tmp_path):
    """#60 review, point 4."""
    result = full_pass(tmp_path, extra_rows=[("s0", 1, 1, CLEAR, TOP4)])
    assert not result.passed
    assert any("1 duplicate" in p for p in result.row_problems)


def test_a_token_missing_a_layer_fails_data_quality(tmp_path):
    cells = grid()
    del cells[("s0", 2, 3)]
    result = full_pass(tmp_path, cells)
    assert not result.passed
    assert any("1 tokens are missing" in p for p in result.row_problems)


def test_a_gap_in_token_positions_fails_data_quality(tmp_path):
    cells = {key: value for key, value in grid().items() if key[1] != 2}
    result = full_pass(tmp_path, cells)
    assert not result.passed
    assert any("gaps in their token positions" in p for p in result.row_problems)


# ---------- probability sums ----------

def test_an_all_zero_row_fails_the_sum_check(tmp_path):
    """#60 review, point 5: the router's softmax never gives all zeros."""
    rows = [(s, p, l, probs, sel) for (s, p, l), (probs, sel) in sorted(grid().items())]
    rows[3] = ("s0", 0, 3, [0.0] * 8, TOP4)
    write(tmp_path / "run_0_a.parquet", rows)
    result = DeterminismValidator(tmp_path).check_data_quality()
    assert not result.passed and result.invalid_prob_sums == 1


def test_an_empty_row_fails_the_sum_check(tmp_path):
    rows = [(s, p, l, probs, sel) for (s, p, l), (probs, sel) in sorted(grid().items())]
    rows[3] = ("s0", 0, 3, [], [])
    write(tmp_path / "run_0_a.parquet", rows)
    result = DeterminismValidator(tmp_path).check_data_quality()
    assert not result.passed and result.invalid_prob_sums == 1


def test_a_row_far_from_1_fails_the_sum_check(tmp_path):
    rows = [(s, p, l, probs, sel) for (s, p, l), (probs, sel) in sorted(grid().items())]
    rows[3] = ("s0", 0, 3, [p / 2 for p in CLEAR], TOP4)
    write(tmp_path / "run_0_a.parquet", rows)
    assert DeterminismValidator(tmp_path).check_data_quality().invalid_prob_sums == 1


# ---------- empty orderings ----------

def test_an_empty_ordering_fails_the_near_tie_check_without_crashing(tmp_path):
    """#60 review, point 6: an ordering with no rows used to raise AttributeError."""
    write_grid(tmp_path / "run_0_a.parquet", grid())
    write(tmp_path / "run_1_a.parquet", [])
    result = DeterminismValidator(tmp_path, window={"window": 0.003}).check_near_tie()
    assert result.status == "failed"
    assert "run_1_a.parquet has no rows" in result.problems


def test_an_empty_ordering_0_fails_the_near_tie_check(tmp_path):
    write(tmp_path / "run_0_a.parquet", [])
    write_grid(tmp_path / "run_1_a.parquet", grid())
    result = DeterminismValidator(tmp_path, window={"window": 0.003}).check_near_tie()
    assert result.status == "failed" and "run_0_a.parquet has no rows" in result.problems


def test_a_report_with_an_empty_ordering_is_still_saved(tmp_path):
    write_grid(tmp_path / "run_0_a.parquet", grid())
    write_grid(tmp_path / "run_1_a.parquet", grid())
    write(tmp_path / "run_2_a.parquet", [])
    write_manifest(tmp_path, {"status": "finished", "model": "toy-moe"})  # validate_all needs one (#134)
    validator = DeterminismValidator(tmp_path, window={"model": "toy-moe", "window": 0.003})
    report = validator.validate_all()
    validator.save_report(report, tmp_path / "report.json")
    assert report.status == "failed"
    assert json.loads((tmp_path / "report.json").read_text())["status"] == "failed"


# ---------- which datasets the report covers ----------

def test_the_report_lists_every_dataset_it_was_given(tmp_path):
    """#142: a two-dataset collection is not summarised as its first dataset."""
    full_collection(tmp_path, datasets=("a", "b"))
    write_manifest(tmp_path, {"status": "finished", "model": "toy-moe"})  # validate_all needs one (#134)
    validator = DeterminismValidator(tmp_path, datasets=["a", "b"], orderings=5)
    report = validator.validate_all()
    assert report.datasets == ["a", "b"]
    assert "Datasets: a, b" in report.summary
    validator.save_report(report, tmp_path / "report.json")
    assert json.loads((tmp_path / "report.json").read_text())["datasets"] == ["a", "b"]


def test_the_report_does_not_guess_datasets_from_file_names(tmp_path):
    write_grid(tmp_path / "run_0_gsm8k.parquet", grid())
    write_grid(tmp_path / "run_1_gsm8k.parquet", grid())
    write_manifest(tmp_path, {"status": "finished", "model": "toy-moe"})  # validate_all needs one (#134)
    report = DeterminismValidator(tmp_path).validate_all()
    assert report.datasets == [] and "Datasets: not given" in report.summary


# ---------- the overall report status (#60 review, point 7) ----------

WINDOW = {"model": "toy-moe", "window": 0.003}


def clean_collection(tmp_path):
    """A small collection where every check can pass: one dataset "a" with its
    full pass, 5 orderings and a repeat of ordering 0, from a finished run."""
    full_collection(tmp_path, datasets=("a",), orderings=5)
    write_grid(tmp_path / "determinism" / "repeat_run_0_a.parquet", grid())
    write_manifest(tmp_path, {"status": "finished", "model": "toy-moe"})  # validate_all needs one (#134)


def validator_for(tmp_path, **overrides):
    settings = dict(window=WINDOW, repeat_sets=["a"], datasets=["a"], orderings=5)
    settings.update(overrides)
    return DeterminismValidator(tmp_path, **settings)


def test_a_clean_complete_collection_passes_the_report(tmp_path):
    clean_collection(tmp_path)
    validator = validator_for(tmp_path)
    report = validator.validate_all()
    assert report.status == "passed" and report.overall_passed
    assert "ALL VALIDATION CHECKS PASSED" in report.summary
    validator.save_report(report, tmp_path / "report.json")
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["status"] == "passed" and saved["overall_passed"] is True


def test_one_bad_probability_sum_fails_the_whole_report(tmp_path):
    clean_collection(tmp_path)
    rows = [(s, p, l, probs, sel) for (s, p, l), (probs, sel) in sorted(grid().items())]
    rows[0] = ("s0", 0, 0, [0.0] * 8, TOP4)
    write(tmp_path / "full" / "a.parquet", rows)
    report = validator_for(tmp_path).validate_all()
    assert report.data_quality.invalid_prob_sums == 1
    assert report.status == "failed" and not report.overall_passed


def _missing_ordering(tmp_path):
    (tmp_path / "determinism" / "run_4_a.parquet").unlink()


def _repeat_differs(tmp_path):
    nudged = grid()
    nudged[("s0", 2, 2)] = ([CLEAR[0] - 1e-6, CLEAR[1] + 1e-6] + CLEAR[2:], TOP4)
    write_grid(tmp_path / "determinism" / "repeat_run_0_a.parquet", nudged)


def _missing_rows(tmp_path):
    fewer = grid()
    del fewer[("s0", 1, 1)]
    write_grid(tmp_path / "determinism" / "run_2_a.parquet", fewer)


def _bad_sum(tmp_path):
    rows = [(s, p, l, probs, sel) for (s, p, l), (probs, sel) in sorted(grid().items())]
    rows[5] = ("s0", 1, 1, [p / 2 for p in CLEAR], TOP4)
    write(tmp_path / "determinism" / "run_3_a.parquet", rows)


@pytest.mark.parametrize("break_it", [_missing_ordering, _repeat_differs, _missing_rows, _bad_sum],
                         ids=["missing ordering", "repeat differs", "missing rows", "bad sum"])
def test_any_failed_check_fails_the_report(tmp_path, break_it):
    clean_collection(tmp_path)
    break_it(tmp_path)
    report = validator_for(tmp_path).validate_all()
    assert report.status == "failed" and not report.overall_passed


@pytest.mark.parametrize("overrides", [{"window": None}, {"repeat_sets": None}, {"datasets": None}],
                         ids=["no window", "no repeat", "no dataset list"])
def test_any_skipped_check_makes_the_report_incomplete(tmp_path, overrides):
    clean_collection(tmp_path)
    if "repeat_sets" in overrides:
        (tmp_path / "determinism" / "repeat_run_0_a.parquet").unlink()
    report = validator_for(tmp_path, **overrides).validate_all()
    assert report.status == "incomplete" and not report.overall_passed


def test_a_cut_off_file_fails_the_report_and_it_is_still_saved(tmp_path):
    """#60 review: check_collection() crashed on a truncated file, so no report was saved."""
    clean_collection(tmp_path)
    cut_off(tmp_path / "determinism" / "run_3_a.parquet")
    validator = validator_for(tmp_path)
    report = validator.validate_all()
    assert report.status == "failed" and not report.overall_passed
    validator.save_report(report, tmp_path / "report.json")
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["status"] == "failed"
    assert any("determinism/run_3_a.parquet can't be read" in p for p in saved["collection"]["problems"])


# ---------- breakdowns by dataset, position and layer (#142) ----------

COUNTS = ("compared_decisions", "changed_decisions", "root_changes", "knock_ons")


def two_datasets(tmp_path):
    """Dataset a: 9 tokens at both ends of every position bucket and past 10,000 (where
    batch_variance.py's last bucket ends), 3 orderings. Dataset b: 2 tokens, 2 orderings.
    3 layers each. What changed against ordering 0, as (position, layer):
      a, ordering 1: roots (0, 1) and (4, 0); (16, 1) and (65, 1) are knock-ons of (4, 0)
      a, ordering 2: roots (5, 1) and (17, 0); (10001, 1) is a knock-on of (17, 0)
      b, ordering 1: root (1, 1)
    """
    collection = {"a": ((0, 1, 4, 5, 16, 17, 64, 65, 10_001),
                        [{}, {(0, 1): NEAR_TIE, (4, 0): TIE, (16, 1): CLEAR, (65, 1): CLEAR},
                         {(5, 1): TIE, (17, 0): NEAR_TIE, (10_001, 1): CLEAR}]),
                  "b": ((0, 1), [{}, {(1, 1): NEAR_TIE}])}
    for dataset, (positions, orderings) in collection.items():
        for i, changed in enumerate(orderings):
            write_grid(tmp_path / f"run_{i}_{dataset}.parquet",
                       {("s0", p, l): (changed[p, l], SWAPPED) if (p, l) in changed else (CLEAR, TOP4)
                        for p in positions for l in range(3)})


def report_and_saved_near_tie(tmp_path, window=WINDOW):
    """The report, and near_tie from its saved JSON (NaN isn't valid JSON, so it fails)."""
    write_manifest(tmp_path, {"status": "finished", "model": "toy-moe"})  # validate_all needs one (#134)
    validator = DeterminismValidator(tmp_path, window=window)
    report = validator.validate_all()
    validator.save_report(report, tmp_path / "report.json")
    return report, json.loads((tmp_path / "report.json").read_text(), parse_constant=pytest.fail)["near_tie"]


def table(records, key):
    return [(r[key], *(r[c] for c in COUNTS)) for r in records]


def shares(record):
    return [record[f"{c}_share"] for c in COUNTS[1:]]


def test_the_saved_breakdowns_match_counts_worked_out_by_hand(tmp_path):
    """Compared: a has 9 tokens x 3 layers x 2 comparisons = 54, b has 2 x 3 x 1 = 6."""
    two_datasets(tmp_path)
    _, saved = report_and_saved_near_tie(tmp_path)
    assert [saved[c] for c in COUNTS] == [60, 8, 5, 3]
    assert table(saved["by_dataset"], "dataset") == [("a", 54, 7, 4, 3), ("b", 6, 1, 1, 0)]
    # Each of a's tokens is compared 3 x 2 = 6 times and each of b's 3 x 1 = 3 times
    assert table(saved["by_position"], "position_bucket") == [
        ("0", 9, 1, 1, 0), ("1-4", 15, 2, 2, 0), ("5-16", 12, 2, 1, 1), ("17-64", 12, 1, 1, 0), ("65+", 12, 2, 0, 2)]
    # A layer where nothing changed is still listed
    assert table(saved["by_layer"], "layer_index") == [(0, 20, 2, 2, 0), (1, 20, 6, 3, 3), (2, 20, 0, 0, 0)]
    # Shares are of the decisions compared in the same group, not of all 60
    assert shares(saved["by_dataset"][0]) == [7 / 54, 4 / 54, 3 / 54]
    assert shares(saved["by_layer"][2]) == [0, 0, 0]


def test_the_root_gaps_count_exact_ties_and_give_gaps_that_occurred(tmp_path):
    """10 root changes: 3 exact ties, then 0.0001 to 0.0007. The median is the 5th
    smallest gap, p90 the 9th and p99 the 10th."""
    pilot_with_roots(tmp_path, [0.0] * 3 + [n / 10_000 for n in range(1, 8)])
    gaps = DeterminismValidator(tmp_path, window=WINDOW).check_near_tie().root_gaps
    assert gaps == {"exact_ties": 3, "p50": pytest.approx(0.0002, abs=1e-6),
                    "p90": pytest.approx(0.0006, abs=1e-6), "p99": pytest.approx(0.0007, abs=1e-6)}


@pytest.mark.parametrize("window", [WINDOW, None], ids=["window", "no window"])
def test_the_summary_gives_the_totals_first_then_the_breakdowns(tmp_path, window):
    """The orderings are compared without a window record too, so the statistics are shown."""
    two_datasets(tmp_path)
    report, _ = report_and_saved_near_tie(tmp_path, window)
    checks, statistics = report.summary.split("Where routing changed")
    assert "Near-tie check" in checks and "INCOMPLETE" in checks
    assert "2 of 5 are exact ties; p50 0.001000, p90 0.001000, p99 0.001000, largest 0.001000" in statistics
    assert "NOT RELIABLE" not in statistics
    rows = [line.split() for line in statistics.split("knock-ons\n")[1].splitlines()]
    assert [" ".join(row[:-7]) for row in rows] == [
        "all", "a", "b", "position 0", "position 1-4", "position 5-16", "position 17-64", "position 65+",
        "layer 0", "layer 1", "layer 2"]
    assert rows[0][-7:] == ["60", "8", "13.33%", "5", "8.33%", "3", "5.00%"]
    assert rows[7][-7:] == ["12", "2", "16.67%", "0", "0.00%", "2", "16.67%"]


def test_a_dataset_with_nothing_to_compare_is_listed_without_shares(tmp_path):
    """A pass that fails partway can leave an ordering with no rows. Its dataset must not drop
    out of the breakdown or read as 0% changed, and the report must still be saved."""
    two_datasets(tmp_path)
    write(tmp_path / "run_0_b.parquet", [])
    report, saved = report_and_saved_near_tie(tmp_path)
    assert saved["status"] == "failed" and "run_0_b.parquet has no rows" in saved["problems"]
    assert table(saved["by_dataset"], "dataset") == [("a", 54, 7, 4, 3), ("b", 0, 0, 0, 0)]
    assert shares(saved["by_dataset"][1]) == [None, None, None]
    assert "NOT RELIABLE" in report.summary


def test_with_nothing_compared_the_summary_has_no_breakdowns(tmp_path):
    write_grid(tmp_path / "run_0_a.parquet", grid())
    report, saved = report_and_saved_near_tie(tmp_path)
    assert saved["status"] == "failed" and saved["by_layer"] == [] and saved["root_gaps"] == {}
    assert "Where routing changed" not in report.summary


def test_a_decision_that_fits_no_position_bucket_fails_the_check(tmp_path):
    """A negative position is in the totals but in no bucket, so the breakdown can't add up."""
    for i in range(2):
        write_grid(tmp_path / f"run_{i}_a.parquet", {("s0", p, 0): (CLEAR, TOP4) for p in (-1, 0, 1)})
    result = DeterminismValidator(tmp_path, window=WINDOW).check_near_tie()
    assert result.status == "failed"
    assert result.problems == ["1 compared decisions have no valid token position or layer"]
