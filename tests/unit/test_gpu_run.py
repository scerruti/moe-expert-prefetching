"""GPU test runs, from the wrapper script to the Colab notebook, on a pretend GPU machine.

Only what a laptop lacks is a stand-in: torch's view of the GPU, the package installers
and the suite itself. The wrapper, the memory check, git and bash are the real ones.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "phase_1/notebooks/GPU_Tests_Colab.ipynb"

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
    # "freeze" lists what uv (below) installed. "install" accepts only a pinned, hashed uv,
    # and uv can't be run until then.
    "pip.py": r"""
import os
import sys
from pathlib import Path

if sys.argv[1] == "freeze":
    print(os.environ.get("FAKE_INSTALLED", "Colab's own packages"))
elif sys.argv[1] == "install":
    uv, *hashes = (line.strip(" \\\n") for line in open(sys.argv[-1]))
    assert "--require-hashes" in sys.argv and uv.startswith("uv==") and hashes
    assert all(line.startswith("--hash=sha256:") for line in hashes)
    Path(__file__).with_name("uv_wheel").rename(Path(__file__).with_name("uv.py"))
elif sys.argv[1] == "check" and "FAKE_CONFLICT" in os.environ:
    print(os.environ["FAKE_CONFLICT"])
    raise SystemExit(1)
""",
    "uv_wheel": r"""
import sys
from pathlib import Path

if sys.argv[1] == "venv":
    python = Path(sys.argv[-1], "bin/python")
    python.parent.mkdir(parents=True)
else:
    assert sys.argv[1:3] == ["pip", "install"] and "--require-hashes" in sys.argv
    python = Path(sys.argv[sys.argv.index("--python") + 1])
    locks = " ".join(arg for arg in sys.argv if arg.endswith(".lock"))
    python.write_text(f'#!/bin/sh\nFAKE_INSTALLED="{locks}" exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
""",
}

SUITE = """
import os
from pathlib import Path

print("suite started")
for name in ("gpu.xml", "gpu-coverage.xml", ".coverage-gpu"):
    Path("reports", name).write_text("written by this run")
raise SystemExit(os.environ.get("FAKE_SUITE_FAILURE"))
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
    (repo / "requirements").mkdir()
    shutil.copy(ROOT / "requirements/ci-tools.lock", repo / "requirements")

    # The notebook's GitHub address leads to this checkout
    (tmp_path / "gitconfig").write_text(f"""
[user]
    name = Test fixture
    email = fixture@example.invalid
[url "file://{repo}"]
    insteadOf = https://github.com/scerruti/moe-expert-prefetching.git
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

    content = tmp_path / "content"  # Colab's working folder
    content.mkdir()
    drive = SimpleNamespace(mount=lambda path: Path(path, "My Drive").mkdir(parents=True))
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=drive))
    monkeypatch.setenv("SHA", "")  # the notebook sets this; restored after the test

    def run_notebook(gpu, sha=sha, only=None):
        """Run the notebook's code cells in order, stopping at a failure like "Run all"."""
        monkeypatch.setenv("FAKE_GPU", gpu)
        variables = {}
        cells = [cell for cell in json.loads(NOTEBOOK.read_text())["cells"] if cell["cell_type"] == "code"]
        for cell in cells if only is None else [cells[number] for number in only]:
            source = "".join(cell["source"]).replace("/content", str(content))
            source = source.replace('SHA = ""', f'SHA = "{sha}"')
            if source.startswith("%%bash\n"):
                subprocess.run(["bash"], input=source.split("\n", 1)[1], check=True,
                               capture_output=True, text=True, timeout=30)
            else:
                exec(compile(source, NOTEBOOK.name, "exec"), variables)

    def saved_runs():
        return sorted(path.parent for path in content.glob("drive/My Drive/**/tested-sha.txt"))

    return SimpleNamespace(run_wrapper=run_wrapper, reports=repo / "reports", repo=repo, sha=sha,
                           run_notebook=run_notebook, content=content, saved_runs=saved_runs)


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


def test_notebook_saves_a_passing_run_to_drive(machine):
    machine.run_notebook(A100_80GB)
    [saved] = machine.saved_runs()
    assert (saved / "tested-sha.txt").read_text().strip() == machine.sha
    assert (saved / "gpu-result.txt").read_text() == "success\n"
    assert (saved / "gpu.log").read_text() == "suite started\n"
    # The suite ran on the hashed locks, not on whatever Colab ships
    assert (saved / "gpu-environment.txt").read_text() == (
        "requirements/ci-tools.lock requirements/gpu.lock\n")


def test_notebook_saves_a_failing_run_and_still_fails(machine, monkeypatch):
    monkeypatch.setenv("FAKE_SUITE_FAILURE", "1 failed, 12 passed")
    with pytest.raises(AssertionError, match="did not pass"):
        machine.run_notebook(A100_80GB)
    [saved] = machine.saved_runs()
    assert "1 failed, 12 passed" in (saved / "gpu.log").read_text()
    assert not (saved / "gpu-result.txt").exists()


def test_notebook_checks_the_gpu_before_the_drive_sign_in_and_the_install(machine):
    with pytest.raises(subprocess.CalledProcessError) as failure:
        machine.run_notebook(A100_40GB)
    assert "Use an 80 GB A100" in failure.value.stderr
    assert [path.name for path in machine.content.iterdir()] == ["gpu-tests"]


@pytest.mark.parametrize("sha", ["", "ce49167", "main", "A" * 40])
def test_notebook_refuses_anything_but_a_full_sha(machine, sha):
    with pytest.raises(AssertionError, match="full 40-character"):
        machine.run_notebook(A100_80GB, sha)
    assert not list(machine.content.iterdir())


def test_notebook_says_what_to_do_about_a_commit_without_the_check(machine):
    for command in (["rm", "-q", "scripts/check_gpu.py"], ["commit", "-qm", "older branch"]):
        subprocess.run(["git", *command], cwd=machine.repo, check=True)
    older = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=machine.repo, text=True).strip()
    with pytest.raises(subprocess.CalledProcessError) as failure:
        machine.run_notebook(A100_80GB, older)
    assert "Merge main" in failure.value.stderr


def test_notebook_will_not_start_with_nowhere_to_save_the_evidence(machine):
    with pytest.raises(AssertionError, match="Drive"):
        machine.run_notebook(A100_80GB, only=[0, 1, 3, 4])  # the Drive cell was skipped
    assert not (machine.content / "gpu-tests/reports").exists()


def test_notebook_never_saves_one_commits_results_under_another(machine):
    machine.run_notebook(A100_80GB)
    saved = machine.saved_runs()
    with pytest.raises(AssertionError, match="did not pass"):
        machine.run_notebook(A100_80GB, "b" * 40, only=[0, 4])  # new SHA, old checkout
    assert machine.saved_runs() == saved


def test_notebook_never_tests_a_commit_in_another_commits_environment(machine):
    machine.run_notebook(A100_80GB)
    saved = machine.saved_runs()
    (machine.repo / "requirements/gpu.lock").write_text("changed by this commit\n")
    for command in (["add", "."], ["commit", "-qm", "new lock"]):
        subprocess.run(["git", *command], cwd=machine.repo, check=True)
    newer = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=machine.repo, text=True).strip()
    with pytest.raises(AssertionError, match="install cell"):
        machine.run_notebook(A100_80GB, newer, only=[0, 1, 4])  # the install cell was skipped
    assert machine.saved_runs() == saved


@pytest.mark.parametrize("suite_failure, error", [
    pytest.param("1 failed, 12 passed", AssertionError, id="tests failed, so that comes first"),
    pytest.param("", OSError, id="tests passed, but without evidence"),
])
def test_notebook_fails_when_drive_cannot_be_written(machine, monkeypatch, capsys, suite_failure, error):
    machine.run_notebook(A100_80GB, only=[0, 1, 2, 3])
    (machine.content / "drive/My Drive/moe_gpu_tests").write_text("a file, so no folder can go here")
    if suite_failure:
        monkeypatch.setenv("FAKE_SUITE_FAILURE", suite_failure)
    with pytest.raises(error):
        machine.run_notebook(A100_80GB, only=[0, 4])
    # The only copy is still on the runtime, and the output says where
    assert (machine.content / "gpu-tests/reports/gpu.log").exists()
    assert f"still in {machine.content}/gpu-tests/reports" in capsys.readouterr().out
