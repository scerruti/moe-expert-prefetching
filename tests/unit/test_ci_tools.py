import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts import run_tests
from scripts.audit_dependencies import audit_input, load_exceptions, unexpected_vulnerabilities

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("report", [None, "<testsuites/>", "not XML",
    "<testsuites><testcase><skipped/></testcase></testsuites>",
    "<testsuites><testcase><failure/></testcase></testsuites>",
    "<testsuites><testcase><error/></testcase></testsuites>",
    '<!DOCTYPE testsuites [<!ENTITY x "unsafe">]><testsuites><testcase name="&x;"/></testsuites>'])
def test_runner_rejects_missing_empty_skipped_or_unsafe_report(tmp_path, monkeypatch, report):
    monkeypatch.setattr(run_tests, "__file__", str(tmp_path / "scripts/run_tests.py"))
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "unit"])
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/unit.xml").write_text("<testsuites><testcase/></testsuites>")

    def invoke(*args, **kwargs):
        if report is not None:
            (tmp_path / "reports/unit.xml").write_text(report)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_tests.subprocess, "run", invoke)
    assert run_tests.main() == 1


def test_runner_preserves_failure_and_accepts_real_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run_tests, "__file__", str(tmp_path / "scripts/run_tests.py"))
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "unit"])
    monkeypatch.setattr(run_tests.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=5))
    assert run_tests.main() == 5

    def invoke(*args, **kwargs):
        (tmp_path / "reports/unit.xml").write_text("<testsuites><testcase/></testsuites>")
        (tmp_path / "reports/unit-coverage.xml").write_text(
            '<coverage><packages><package><classes><class name="example"/></classes></package></packages></coverage>')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_tests.subprocess, "run", invoke)
    assert run_tests.main() == 0


@pytest.mark.parametrize("marker, status", [("trial_data", 0), ("network", 1)])
def test_only_a_test_that_needs_the_trial_data_may_be_left_out(tmp_path, monkeypatch, marker, status):
    source = tmp_path / "phase_1/scripts"
    source.mkdir(parents=True)
    (source / "example.py").write_text("VALUE = 1\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\npythonpath = phase_1/scripts\nmarkers =\n"
                                         "    integration:\n    gpu:\n    network:\n    trial_data:\n")
    (tmp_path / "test_example.py").write_text(f"""import pytest
import example

pytestmark = pytest.mark.integration


def test_runs():
    assert example.VALUE == 1


@pytest.mark.{marker}
@pytest.mark.skip(reason="the data is not here")
def test_skips():
    pass
""")
    monkeypatch.setattr(run_tests, "__file__", str(tmp_path / "scripts/run_tests.py"))
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "integration"])
    assert run_tests.main() == status


def test_audit_exception_never_covers_other_versions_packages_or_new_findings():
    exceptions = [
        {"package": "transformers", "version": "4.45.0", "advisories": {"KNOWN": {"aliases": ["ALIAS"]}}},
        {"package": "pillow", "version": "13.0.0", "advisories": {"IMAGE": {}}},
    ]
    transformers = {"name": "transformers", "version": "4.45.0", "vulns": [{"id": "ALIAS"}]}
    pillow = {"name": "pillow", "version": "13.0.0", "vulns": [{"id": "IMAGE"}]}
    assert unexpected_vulnerabilities([transformers, pillow], exceptions) == ([], ["ALIAS", "IMAGE"])
    for change in ({"name": "other"}, {"name": "pillow"}, {"version": "5.23.0"}, {"version": "13.0.0"},
                   {"vulns": [{"id": "NEW"}]}, {"vulns": [{"id": "IMAGE"}]}):
        unexpected, accepted = unexpected_vulnerabilities([{**transformers, **change}], exceptions)
        assert unexpected
        assert not accepted


def test_each_audit_exception_can_be_removed_without_the_others(tmp_path):
    assert load_exceptions(tmp_path) == []
    for package in ("transformers", "pillow"):
        (tmp_path / f"audit-exception-{package}.json").write_text(json.dumps({"package": package}))
    assert {entry["package"] for entry in load_exceptions(tmp_path)} == {"transformers", "pillow"}
    (tmp_path / "audit-exception-transformers.json").unlink()
    assert load_exceptions(tmp_path) == [{"package": "pillow"}]


def test_audit_cpu_mapping_and_unpinned_failure(tmp_path):
    lock = tmp_path / "cpu.lock"
    lock.write_text("torch==2.15.0+cpu --hash=sha256:" + "0" * 64 + "\n")
    packages, aliases = audit_input(lock)
    assert packages == {"torch": "2.15.0"}
    assert aliases == [{"package": "torch", "installed": "2.15.0+cpu", "advisory": "2.15.0"}]
    for requirement in ["torch>=2", "torch==2.15.0", "torch==2.15.0 --hash=sha256:bad",
                        "other==1.0+private --hash=sha256:" + "0" * 64,
                        "torch==2.15.0 --hash=sha256:" + "0" * 64 + "\nnot a requirement???"]:
        lock.write_text(requirement + "\n")
        with pytest.raises(ValueError):
            audit_input(lock)


def attestation_program():
    workflow = yaml.safe_load((ROOT / ".github/workflows/gpu-attestation.yml").read_text())
    assert workflow["permissions"] == {"pull-requests": "read", "statuses": "write"}
    assert all("uses" not in step for step in workflow["jobs"]["attest"]["steps"])
    step = workflow["jobs"]["attest"]["steps"][0]
    assert step["env"]["ACTOR"] == "${{ github.actor }}"
    code = step["run"]
    code = code.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    namespace = {"__name__": "attestation_test"}
    exec(compile(code, "gpu-attestation.yml", "exec"), namespace)
    return namespace["attest"]


def test_attestation_posts_only_the_exact_current_head_and_preserves_result():
    attest = attestation_program()
    sha = "a" * 40
    env = {"PR": "123", "TESTED_SHA": sha, "RESULT": "success", "EVIDENCE": "https://example.org/log",
           "ACTOR": "octocat"}
    calls = []
    pr_state = "open"

    def api(path, payload=None):
        calls.append((path, payload))
        return {"head": {"sha": sha}, "state": pr_state}

    for result in ("success", "failure", "error"):
        attest({**env, "RESULT": result}, api)
        assert calls[-1] == ("/statuses/" + sha, {
            "context": "gpu-tests", "state": result, "target_url": env["EVIDENCE"],
            "description": f"GPU {result}, recorded by octocat; see evidence"})
    for change in ({"TESTED_SHA": "b" * 40}, {"PR": "123; echo bad"},
                   {"TESTED_SHA": "abc"}, {"RESULT": "pending"},
                   {"EVIDENCE": "http://example.org"}, {"EVIDENCE": "https://user:secret@example.org"}):
        calls.clear()
        with pytest.raises(ValueError):
            attest({**env, **change}, api)
        assert not any(payload for _, payload in calls)

    calls.clear()
    pr_state = "closed"
    with pytest.raises(ValueError, match="open PR"):
        attest(env, api)
    assert not any(payload for _, payload in calls)


def test_gpu_wrapper_refuses_wrong_sha_and_dirty_checkout(tmp_path):
    env = {**os.environ, "GIT_AUTHOR_NAME": "Test fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
           "GIT_COMMITTER_NAME": "Test fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid"}
    for command in (["git", "init", "-q"], ["git", "commit", "--allow-empty", "-qm", "fixture"]):
        subprocess.run(command, cwd=tmp_path, env=env, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    script = ROOT / "scripts/run_gpu_tests.sh"
    for tested, expected in [("b" * 40, "reviewed SHA"), (sha, "modified checkout")]:
        (tmp_path / "sitecustomize.py").write_text("raise RuntimeError('must not execute')\n")
        result = subprocess.run(["bash", str(script), tested], cwd=tmp_path,
                                capture_output=True, text=True, timeout=15)
        assert result.returncode == 1
        assert expected in result.stderr
        assert not (tmp_path / "reports").exists()
