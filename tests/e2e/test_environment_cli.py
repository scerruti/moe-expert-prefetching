import os
import subprocess
import sys
from pathlib import Path

import pytest

from verify_environment import get_required_requirements

pytestmark = pytest.mark.e2e
CLI = Path(__file__).resolve().parents[2] / "phase_1/scripts/verify_environment.py"


@pytest.mark.parametrize("mismatch", [False, True])
def test_environment_command_reports_versions_and_creates_directories(tmp_path, mismatch):
    modules = tmp_path / "modules"
    modules.mkdir()
    for name, version in get_required_requirements():
        value = "0.0" if mismatch and name == "torch" else version
        (modules / (name + ".py")).write_text("")
        # The command reads installed versions from package metadata, as pip does
        info = modules / f"{name}-{value}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {value}\n")
    result = subprocess.run(
        [sys.executable, str(CLI), "--create-dirs"], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(modules)},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == (1 if mismatch else 0), result.stdout + result.stderr
    for name in ["data/README.md", "phase_1/scripts/README.md"]:
        assert (tmp_path / name).is_file()
    expected = "found 0.0" if mismatch else "Environment is ready"
    assert expected in result.stdout
