#!/usr/bin/env python3
"""
Copying a collection to Drive, before it's validated (#134, #160 review).

The notebook copies right after collecting, so a failed or crashed run still
leaves its manifest on Drive, where it says what went wrong. Validation comes
after, and still refuses a failed run.

- A finished run: the whole output folder is copied; the validation report
  follows it once validation has run.
- A failed or crashed run: only manifest.json is copied (a few KB, not the
  data), into a folder whose name ends in "_failed".

Each folder is named by the output folder (which holds the commit) and the
run's UTC start time, so rerunning a commit never collides with an earlier
attempt, and nothing on Drive is ever overwritten.
"""

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from run_manifest import MANIFEST_NAME, read_manifest

REPORT_NAME = "validation_report.json"


def run_started() -> str:
    """The UTC start time used in Drive folder names, e.g. 20261226T0312Z."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")


def drive_target(output_dir: Path, drive_folder: Path, started: str, finished: bool) -> Path:
    """Where on Drive this run goes: <output folder>_<start>, with _failed unless it finished."""
    name = f"{Path(output_dir).name}_{started}" + ("" if finished else "_failed")
    return Path(drive_folder) / name


def copy_collection(output_dir: Path, drive_folder: Path, started: str) -> Path:
    """Copy a collection to Drive before validation, and return where it went.

    A run whose manifest says "finished" is copied whole. Anything else (failed,
    still "running" after a crash, unreadable, or no manifest at all) copies
    only its manifest, if it has one, to a "_failed" folder. Refuses to
    overwrite an existing folder."""
    output_dir = Path(output_dir)
    try:
        manifest = read_manifest(output_dir)
    except ValueError:  # ManifestError: an unreadable manifest is still worth keeping
        manifest = None
    finished = (manifest or {}).get("status") == "finished"
    target = drive_target(output_dir, drive_folder, started, finished)
    if target.exists():
        raise FileExistsError(f"{target} already exists on Drive; not overwriting it")
    if finished:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(output_dir, target)
    else:
        target.mkdir(parents=True)
        source = output_dir / MANIFEST_NAME
        if source.is_file():
            shutil.copy2(source, target / MANIFEST_NAME)
    return target


def copy_report(output_dir: Path, target: Path) -> Optional[Path]:
    """Copy validation_report.json into the run's Drive folder, if validation wrote one."""
    source = Path(output_dir) / REPORT_NAME
    if not source.is_file():
        return None
    return Path(shutil.copy2(source, Path(target) / REPORT_NAME))
