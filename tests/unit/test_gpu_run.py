"""GPU test runs through the wrapper script, on a pretend GPU machine.

Only what a laptop lacks is a stand-in: torch's view of the GPU, pip and
the suite itself. The wrapper, the memory check, git and bash are the real ones.
"""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]

# Name, total GB, free GB
A100_80GB = "NVIDIA A100-SXM4-80GB,85.0,84.5"
A100_80GB_IN_USE = "NVIDIA A100-SXM4-80GB,85.0,54.5"  # a collection run's model is still loaded
A100_80GB_FULL = "NVIDIA A100-SXM4-80GB"  # too full for CUDA to start, so its memory can't be read
A100_40GB = "NVIDIA A100-SXM4-40GB,42.4,41.9"

STAND_INS = {
    "torch.py": """
import os

class cuda:
    is_available = staticmethod(lambda: bool(os.environ["FAKE_GPU"]))
    get_device_name = staticmethod(lambda device: os.environ["FAKE_GPU"].split(",")[0])

    @staticmethod
    def mem_get_info(device):
        if "," not in os.environ["FAKE_GPU"]:
            raise RuntimeError("CUDA error: out of memory")
        total, free = (int(float(gb) * 1e9) for gb in os.environ["FAKE_GPU"].split(",")[1:])
        return free, total
""",
    "pip.py": """
import os
import sys

if sys.argv[1] == "freeze":
    print("torch==2.0")
elif sys.argv[1] == "check" and "FAKE_CONFLICT" in os.environ:
    print(os.environ["FAKE_CONFLICT"])
    raise SystemExit(1)
""",
}

SUITE = """
from pathlib import Path

print("suite started")
for name in ("gpu.xml", "gpu-coverage.xml", ".coverage-gpu"):
    Path("reports", name).write_text("written by this run")
"""


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A clean checkout of the real GPU scripts, on a machine whose GPU each test picks."""
    repo, stand_ins, programs = (tmp_path / name for name in ("repo", "stand_ins", "programs"))
    for folder in (repo / "scripts", stand_ins, programs):
        folder.mkdir(parents=True)
    for name, source in STAND_INS.items():
        (stand_ins / name).write_text(source)
    for name in ("python", "python3"):
        (programs / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (programs / name).chmod(0o755)

    for script in (ROOT / "scripts").glob("*gpu*"):
        shutil.copy(script, repo / "scripts")
    (repo / "scripts/run_tests.py").write_text(SUITE)
    (repo / ".gitignore").write_text("reports/\n")

    (tmp_path / "gitconfig").write_text("""
[user]
    name = Test fixture
    email = fixture@example.invalid
""")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("PYTHONPATH", str(stand_ins))
    monkeypatch.setenv("PATH", str(programs), prepend=":")
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "fixture"]):
        subprocess.run(["git", *command], cwd=repo, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    def run_wrapper(gpu):
        monkeypatch.setenv("FAKE_GPU", gpu)
        return subprocess.run(["bash", "scripts/run_gpu_tests.sh", sha], cwd=repo,
                              capture_output=True, text=True, timeout=30)

    return SimpleNamespace(run_wrapper=run_wrapper, reports=repo / "reports")


def test_suite_runs_when_two_copies_of_the_model_fit(machine):
    result = machine.run_wrapper(A100_80GB)
    assert result.returncode == 0, result.stderr
    assert (machine.reports / "gpu.log").read_text() == "suite started\n"
    assert (machine.reports / "gpu-result.txt").read_text() == "success\n"
    device = (machine.reports / "gpu-device.txt").read_text()
    assert "NVIDIA A100-SXM4-80GB" in device
    assert "85.0 GB" in device
    assert "84.5 GB" in device


@pytest.mark.parametrize("gpu, advice", [
    pytest.param("", "No CUDA GPU", id="no GPU"),
    pytest.param(A100_40GB, "Use an 80 GB A100", id="one copy fits, two don't"),
    pytest.param(A100_80GB_IN_USE, "Restart or disconnect", id="collection model still loaded"),
    pytest.param(A100_80GB_FULL, "Restart or disconnect", id="too full to answer"),
])
def test_suite_never_starts_without_room_for_the_model(machine, gpu, advice):
    result = machine.run_wrapper(gpu)
    assert result.returncode != 0
    assert advice in result.stdout + result.stderr
    assert not (machine.reports / "gpu.log").exists()
    assert not (machine.reports / "gpu-result.txt").exists()
    # The saved report says which GPU it was and why the run stopped
    device = (machine.reports / "gpu-device.txt").read_text()
    assert gpu.split(",")[0] in device
    assert advice in device


def test_refused_run_leaves_nothing_from_an_earlier_run(machine):
    assert machine.run_wrapper(A100_80GB).returncode == 0
    (machine.reports / "audit").mkdir()  # written by the lock audit, not by the wrapper
    assert machine.run_wrapper(A100_40GB).returncode != 0
    assert sorted(path.name for path in machine.reports.iterdir()) == [
        "audit", "gpu-device.txt", "gpu-environment.txt", "gpu-pip-check.txt", "tested-sha.txt"]


def test_package_conflict_stops_the_run_and_is_saved(machine, monkeypatch):
    monkeypatch.setenv("FAKE_CONFLICT", "torch 2 needs numpy 1")
    assert machine.run_wrapper(A100_80GB).returncode != 0
    assert (machine.reports / "gpu-pip-check.txt").read_text() == "torch 2 needs numpy 1\n"
    assert not (machine.reports / "gpu.log").exists()
