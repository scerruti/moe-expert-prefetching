"""Run real pytest subprocesses so selecting one file cannot bypass the guard."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import dependency_versions

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_probe(tmp_path, requirement, installed=None, *, nested=False):
    for name in ("conftest.py", "dependency_versions.py", "run_settings.py", "pytest.ini"):
        source = REPO_ROOT / name
        if source.exists():
            shutil.copyfile(source, tmp_path / name)
    (tmp_path / "requirements.txt").write_text(requirement)
    if installed is not None:
        distribution = tmp_path / "moe_pin_probe-1.0.dist-info"
        distribution.mkdir()
        (distribution / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: moe-pin-probe\nVersion: {installed}\n"
        )
    directory = tmp_path / "phase_1" / "scripts" if nested else tmp_path
    directory.mkdir(parents=True, exist_ok=True)
    if nested:
        shutil.copyfile(
            REPO_ROOT / "phase_1/scripts/conftest.py", directory / "conftest.py"
        )
        # If fixture setup imports scientific packages early, it hides the pin diagnostic.
        (directory / "torch.py").write_text(
            "raise RuntimeError('torch imported before pin guard')\n"
        )
        (directory / "model_loader.py").write_text(
            "raise RuntimeError('loader imported before pin guard')\n"
        )
    marker = tmp_path / "collected.txt"
    test = directory / "test_probe.py"
    test.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('collected')\n"
        "import pytest\n@pytest.mark.unit\ndef test_selected_file():\n    assert True\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(test), "-q"],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=30,
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
    )
    return result, marker


@pytest.mark.parametrize("installed", [None, "2.0"])
def test_selected_file_stops_before_collection_for_missing_or_wrong_pin(
    tmp_path, installed
):
    result, marker = run_probe(tmp_path, "moe-pin-probe==1.0\n", installed)
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert "moe-pin-probe==1.0" in result.stdout + result.stderr
    expected = "not installed" if installed is None else "found 2.0"
    assert expected in result.stdout + result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("installed", ["1.0", "1.0+cpu", "1.0+cu126"])
def test_matching_public_version_allows_selected_file(tmp_path, installed):
    result, marker = run_probe(tmp_path, "moe-pin-probe==1.0\n", installed)
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.read_text() == "collected"


def test_nested_target_checks_versions_before_scientific_imports(tmp_path):
    result, marker = run_probe(tmp_path, "moe-pin-probe==1.0\n", "2.0", nested=True)
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, output
    assert "moe-pin-probe==1.0" in output
    assert "imported before pin guard" not in output
    assert not marker.exists()


@pytest.mark.parametrize(
    "requirements", ["# no exact pins\n", "moe-pin-probe==1.0\nmoe-pin-probe==2.0\n"]
)
def test_invalid_requirements_fail_before_collection(tmp_path, requirements):
    result, marker = run_probe(tmp_path, requirements, "1.0")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert not marker.exists()


# Requirement forms (#137). Markers compare against Python 3 so the expected
# result is the same on every supported interpreter.
APPLIES = 'python_version >= "3"'
DOES_NOT_APPLY = 'python_version < "3"'


def read_pins(tmp_path, monkeypatch, text):
    path = tmp_path / "requirements.txt"
    path.write_text(text)
    monkeypatch.setattr(dependency_versions, "REQUIREMENTS_PATH", path)
    return dependency_versions.pinned_requirements()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("# note\n\nalpha==1.0  # why\nbeta>=2.0\ngamma\n", {"alpha": "1.0"}),
        ("alpha[gpu,dev]==1.0\n", {"alpha": "1.0"}),
        (f"alpha==1.0 ; {APPLIES}\n", {"alpha": "1.0"}),
        (f"alpha[gpu]==1.0 ; {APPLIES}\n", {"alpha": "1.0"}),
        (f"alpha==1.0\nbeta==2.0 ; {DOES_NOT_APPLY}\n", {"alpha": "1.0"}),
        (
            f"alpha==1.0 ; {DOES_NOT_APPLY}\nalpha==2.0 ; {APPLIES}\n",
            {"alpha": "2.0"},
        ),
    ],
    ids=[
        "plain",
        "extras",
        "matching-marker",
        "extras-and-matching-marker",
        "non-matching-marker",
        "one-pin-per-environment",
    ],
)
def test_applicable_exact_pins_are_read(tmp_path, monkeypatch, text, expected):
    assert read_pins(tmp_path, monkeypatch, text) == expected


@pytest.mark.parametrize(
    "line",
    [
        "beta===1.0",
        "beta==1.*",
        "beta==1.0,>=0.9",
        "beta==1.0+cpu",
        "beta @ https://example.com/beta-1.0-py3-none-any.whl",
        "-r more-requirements.txt",
        "beta==1.0 --hash=sha256:abc",
        "beta=1.0",
        # Rejected on every machine, not only where the marker applies
        f"beta==1.* ; {DOES_NOT_APPLY}",
    ],
)
def test_unsupported_requirement_is_rejected_by_line(tmp_path, monkeypatch, line):
    with pytest.raises(ValueError) as error:
        read_pins(tmp_path, monkeypatch, f"alpha==1.0\n{line}\n")
    assert "line 2" in str(error.value)
    assert line in str(error.value)


def test_same_package_spelled_two_ways_is_a_duplicate(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="line 2"):
        read_pins(tmp_path, monkeypatch, "moe-pin.probe==1.0\nMoe_Pin_Probe==2.0\n")


def test_no_applicable_pin_is_not_a_pass(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="no exact pins"):
        read_pins(tmp_path, monkeypatch, f"alpha==1.0 ; {DOES_NOT_APPLY}\n")


@pytest.mark.parametrize(
    "installed, found", [(None, "not installed"), ("2.0", "found 2.0")]
)
def test_applicable_pin_with_extras_and_marker_stops_before_collection(
    tmp_path, installed, found
):
    requirement = f"moe-pin-probe[gpu]==1.0 ; {APPLIES}\n"
    result, marker = run_probe(tmp_path, requirement, installed)
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, output
    assert f"moe-pin-probe==1.0: {found}" in output
    assert not marker.exists()


def test_missing_package_for_another_environment_does_not_stop_pytest(tmp_path):
    requirements = f"moe-pin-probe==1.0\nmoe-absent-probe==9.9 ; {DOES_NOT_APPLY}\n"
    result, marker = run_probe(tmp_path, requirements, "1.0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.read_text() == "collected"


def test_unsupported_requirement_stops_before_collection(tmp_path):
    requirements = "moe-pin-probe==1.0\n-r more-requirements.txt\n"
    result, marker = run_probe(tmp_path, requirements, "1.0")
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, output
    assert "line 2" in output
    assert "-r more-requirements.txt" in output
    assert not marker.exists()
