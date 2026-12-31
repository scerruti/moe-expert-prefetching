#!/usr/bin/env python3
"""
Copying a collection to Drive before validation (#134, #160 review).

A finished run is copied whole; anything else keeps only its manifest, in a
"_failed" folder; every attempt gets its own folder; nothing is overwritten.
"""

import json
from pathlib import Path

import pytest

from drive_copy import copy_collection, copy_report, drive_target, run_started
from run_manifest import MANIFEST_NAME

pytestmark = pytest.mark.unit

STARTED = "20261226T0312Z"


def collection(tmp_path, status="finished", manifest_text=None):
    """A small output folder, phase1_abc1234/, with data files and a manifest."""
    out = tmp_path / "local" / "phase1_abc1234"
    (out / "full").mkdir(parents=True)
    (out / "determinism").mkdir()
    (out / "full" / "gsm8k.parquet").write_bytes(b"data" * 100)
    (out / "determinism" / "run_0_gsm8k.parquet").write_bytes(b"data" * 50)
    if manifest_text is None and status is not None:
        manifest_text = json.dumps({"status": status, "model": "toy-moe", "error": "simulated"})
    if manifest_text is not None:
        (out / MANIFEST_NAME).write_text(manifest_text)
    return out


def files(folder):
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file())


def test_a_finished_run_is_copied_whole(tmp_path):
    out = collection(tmp_path)
    target = copy_collection(out, tmp_path / "drive", STARTED)
    assert target == tmp_path / "drive" / f"phase1_abc1234_{STARTED}"
    assert files(target) == files(out)


@pytest.mark.parametrize("status", ["failed", "running"])
def test_a_failed_or_crashed_run_copies_only_its_manifest(tmp_path, status):
    """Forced failure: a failed run keeps the manifest that says what went wrong, not its data."""
    out = collection(tmp_path, status=status)
    target = copy_collection(out, tmp_path / "drive", STARTED)
    assert target.name == f"phase1_abc1234_{STARTED}_failed"
    assert files(target) == [MANIFEST_NAME]
    assert json.loads((target / MANIFEST_NAME).read_text())["error"] == "simulated"


def test_a_cut_off_manifest_is_still_kept_in_a_failed_folder(tmp_path):
    out = collection(tmp_path, manifest_text='{"status": "fini')
    target = copy_collection(out, tmp_path / "drive", STARTED)
    assert target.name.endswith("_failed")
    assert (target / MANIFEST_NAME).read_text() == '{"status": "fini'


def test_a_run_that_failed_before_its_manifest_leaves_an_empty_failed_folder(tmp_path):
    out = collection(tmp_path, status=None)
    target = copy_collection(out, tmp_path / "drive", STARTED)
    assert target.name.endswith("_failed")
    assert files(target) == []


def test_an_existing_drive_folder_is_never_overwritten(tmp_path):
    """Forced failure: a second copy with the same name stops instead of replacing data."""
    out = collection(tmp_path)
    copy_collection(out, tmp_path / "drive", STARTED)
    with pytest.raises(FileExistsError, match="not overwriting"):
        copy_collection(out, tmp_path / "drive", STARTED)


def test_rerunning_a_commit_goes_to_a_new_folder(tmp_path):
    """The start time in the name keeps a rerun from colliding with a failed attempt."""
    failed = copy_collection(collection(tmp_path, status="failed"), tmp_path / "drive", STARTED)
    out = tmp_path / "local" / "phase1_abc1234"
    (out / MANIFEST_NAME).write_text(json.dumps({"status": "finished", "model": "toy-moe"}))
    retried = copy_collection(out, tmp_path / "drive", "20261226T0455Z")
    assert failed != retried
    assert not retried.name.endswith("_failed")


def test_the_report_is_copied_after_validation(tmp_path):
    out = collection(tmp_path)
    target = copy_collection(out, tmp_path / "drive", STARTED)
    assert copy_report(out, target) is None  # validation hasn't written one yet
    (out / "validation_report.json").write_text('{"status": "passed"}')
    assert copy_report(out, target) == target / "validation_report.json"
    assert (target / "validation_report.json").read_text() == '{"status": "passed"}'


def test_folder_names_carry_the_utc_start_time():
    started = run_started()
    assert len(started) == len(STARTED) and started.endswith("Z") and "T" in started
    assert drive_target(Path("phase1_x"), Path("d"), started, finished=True) == Path("d") / f"phase1_x_{started}"
