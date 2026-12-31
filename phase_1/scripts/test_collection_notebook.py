#!/usr/bin/env python3
"""
The collection notebook's wiring (#133, #134), checked from its source.

The notebook only runs on Colab, so these tests read its code cells: the run
settings come before torch, the window record is passed explicitly, the
manifest replaces provenance.json, and the superseded batch-variance analysis
no longer runs.
"""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NOTEBOOK = REPO / "phase_1" / "notebooks" / "Phase1_Full_Collection_Colab.ipynb"


def code_cells():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def all_code():
    return "\n".join(code_cells())


def test_the_run_settings_are_applied_before_torch_is_imported():
    code = all_code()
    assert "apply_run_settings()" in code
    assert code.index("apply_run_settings()") < code.index("import torch")


def test_the_window_record_is_passed_explicitly_and_exists():
    code = all_code()
    assert "DeterminismValidator(output_dir, window=" in code
    settings = code_cells()[0]
    assert 'WINDOW_RECORD = "phase_1/near_tie_windows/qwen1.5-moe-a2.7b.json"' in settings
    assert (REPO / "phase_1" / "near_tie_windows" / "qwen1.5-moe-a2.7b.json").is_file()


def test_the_collection_is_told_its_ref_and_the_notebook_writes_no_provenance_file():
    code = all_code()
    assert "ref=REF" in code
    assert "provenance.json" not in code


def test_the_official_collection_runs_from_main():
    assert 'REF = "main"' in code_cells()[0]


def test_the_superseded_batch_variance_analysis_no_longer_runs():
    assert "batch_variance" not in all_code()


def test_the_run_is_copied_to_drive_before_it_is_validated():
    """Forced failure: if validation stops the notebook, the copy must already have run (#160 review)."""
    code = all_code()
    copy, validate = code.index("copy_collection(output_dir"), code.index("validator.validate_all()")
    assert copy < validate
    assert code.index("copy_report(output_dir") > validate


def test_a_crashed_collection_is_raised_again_only_after_the_copy():
    code = all_code()
    assert "except Exception as error:\n    collection_error = error" in code
    assert code.index("copy_collection(output_dir") < code.index("raise collection_error") < code.index(
        "validator.validate_all()")


def test_each_attempt_gets_its_own_drive_folder():
    code = all_code()
    assert "RUN_STARTED = run_started()" in code
    assert "copy_collection(output_dir, Path(DRIVE_FOLDER), RUN_STARTED)" in code


def test_the_collection_prints_whether_it_is_valid():
    """The README tells people to look for this line (#157 review)."""
    assert 'print(f"collection valid: {stats.validation_passed}' in all_code()


def test_the_validator_is_told_what_the_collection_ran():
    """Without these a missing dataset, ordering or repeat would pass (#60 review, #160 review item 7)."""
    code = all_code()
    call = code[code.index("DeterminismValidator(output_dir"):code.index("report = validator.validate_all()")]
    for argument in ("datasets=DATASETS", "orderings=NUM_ORDERINGS", "repeat_sets=DATASETS"):
        assert argument in call
