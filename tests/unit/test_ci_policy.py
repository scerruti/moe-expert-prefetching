import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import ci_checks, update_locks

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped", "pending", None])
def test_final_gate_rejects_every_non_success_result(result):
    results = {name: {"result": "success"} for name in ci_checks.STAGES}
    results["integration"]["result"] = result
    with pytest.raises(ValueError, match="integration"):
        ci_checks.require_stages(results)


def test_final_gate_requires_all_stages():
    results = {name: {"result": "success"} for name in ci_checks.STAGES}
    ci_checks.require_stages(results)
    del results["security"]
    with pytest.raises(ValueError, match="security"):
        ci_checks.require_stages(results)


@pytest.mark.parametrize("path", ["requirements.txt", "requirements/cpu.lock",
                                  "requirements/gpu.lock", "requirements/ci-tools.in"])
def test_dependency_changes_require_gpu_evidence(path):
    assert ci_checks.dependency_changed(["README.md", path])
    assert not ci_checks.dependency_changed(["README.md", "phase_1/scripts/test_shared_model.py"])


def test_only_latest_trusted_status_at_exact_sha_counts():
    sha = "a" * 40
    status = {"context": "gpu-tests", "state": "success",
              "creator": {"login": "github-actions[bot]"}, "target_url": "https://example.org/log"}
    ci_checks.require_gpu_status([status], sha)
    for replacement in ({"state": "failure"},
                        {"creator": {"login": "untrusted"}}, {"target_url": "http://example.org"}):
        with pytest.raises(ValueError):
            ci_checks.require_gpu_status([{**status, **replacement}], sha)
    with pytest.raises(ValueError):
        ci_checks.require_gpu_status([{**status, "state": "pending"}, status], sha)
    with pytest.raises(ValueError):
        ci_checks.require_gpu_status([], sha)


def test_dependency_gate_queries_current_commit_and_refuses_mismatch(monkeypatch):
    sha = "a" * 40
    event = {"pull_request": {"number": 123, "head": {"sha": sha}}}
    requested = []

    def api(path):
        requested.append(path)
        if path == "/pulls/123":
            return {"head": {"sha": sha}, "changed_files": 1}
        if path.startswith("/pulls/123/files"):
            return [{"filename": "requirements/cpu.lock"}]
        assert path == f"/commits/{sha}/statuses?per_page=100&page=1"
        return []

    monkeypatch.setattr(ci_checks, "github", api)
    with pytest.raises(ValueError, match="GPU attestation"):
        ci_checks.require_dependency_attestation(event)
    assert requested[-1] == f"/commits/{sha}/statuses?per_page=100&page=1"
    monkeypatch.setattr(ci_checks, "github", lambda path: {"head": {"sha": "b" * 40}})
    with pytest.raises(ValueError, match="PR head changed"):
        ci_checks.require_dependency_attestation(event)


def test_stale_lock_or_changed_pin_fails(tmp_path):
    for name in update_locks.INPUTS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    record = tmp_path / "requirements/lock-inputs.json"
    record.write_text(json.dumps({"sha256": update_locks.fingerprints(tmp_path)}))
    update_locks.check(tmp_path)
    for name in ["requirements.txt", "requirements/cpu.lock"]:
        path = tmp_path / name
        path.write_text("changed")
        with pytest.raises(ValueError, match="regenerate"):
            update_locks.check(tmp_path)
        path.write_text("fixture")


def test_cpu_lock_retains_the_index_needed_for_cpu_builds():
    lock = (ROOT / "requirements/cpu.lock").read_text()
    assert "torch==2.15.0+cpu" in lock
    assert "torchvision==0.29.2+cpu" in lock
    header = lock.split("\n\n", 1)[0]
    assert "--find-links https://download.pytorch.org/whl/cpu/torch/" in header
    assert "--find-links https://download.pytorch.org/whl/cpu/torchvision/" in header


def test_workflow_order_and_failure_gate_execute_real_policy():
    workflow = yaml.safe_load((ROOT / ".github/workflows/cpu-tests.yml").read_text())
    assert "pull_request_target" not in workflow["on"]
    assert all(value == "read" for value in workflow["permissions"].values())
    jobs = workflow["jobs"]
    assert "needs" not in jobs["security"]
    for previous, following in zip(ci_checks.STAGES, ci_checks.STAGES[1:]):
        assert jobs[following]["needs"] == previous
    assert jobs["cpu-tests"]["needs"] == list(ci_checks.STAGES)
    assert jobs["cpu-tests"]["if"] == "always()"
    for name in ci_checks.STAGES + ("cpu-tests",):
        assert jobs[name]["timeout-minutes"] > 0
        for step in jobs[name]["steps"]:
            if "uses" in step and not step["uses"].startswith("./"):
                assert len(step["uses"].split("@")[-1]) == 40
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/ci_checks.py"), "--stage-results",
         json.dumps({name: {"result": "skipped"} for name in ci_checks.STAGES})],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1
    assert "security" in result.stderr


def test_security_stage_fails_on_a_silent_except(tmp_path):
    steps = yaml.safe_load((ROOT / ".github/workflows/cpu-tests.yml").read_text())["jobs"]["security"]["steps"]
    commands = [line.split() for step in steps for line in step.get("run", "").splitlines()]
    scan = next(words for words in commands if words[:1] == ["bandit"] and "B110" in words)
    assert "--severity-level" not in scan and "--confidence-level" not in scan
    assert scan[scan.index("B110") - 1] == "-t"
    for target in ("phase_1/scripts", "phase_2", "scripts"):
        assert target in scan

    def run(body):
        source = tmp_path / "module.py"
        source.write_text(body)
        return subprocess.run([sys.executable, "-m", "bandit", "-q", "-t", "B110", str(source)],
                              capture_output=True, text=True, timeout=60)

    silent = run("try:\n    value = 1\nexcept Exception:\n    pass\n")
    assert silent.returncode == 1 and "B110" in silent.stdout
    assert run("try:\n    value = 1\nexcept Exception:\n    raise\n").returncode == 0
