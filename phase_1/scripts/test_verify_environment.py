import os
import subprocess
import sys
import unittest
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dependency_versions
import verify_environment
from verify_environment import get_required_requirements

SCRIPT = Path(verify_environment.__file__)


class VerifyEnvironmentTests(unittest.TestCase):
    def test_get_required_requirements_includes_core_packages(self):
        requirements = get_required_requirements()
        names = {pkg[0] for pkg in requirements}

        self.assertIn("torch", names)
        self.assertIn("transformers", names)
        self.assertIn("datasets", names)
        self.assertIn("pyarrow", names)
        self.assertIn("tqdm", names)


def run_script(folder, **env):
    """Run the script as a user would, from a folder outside the repository."""
    return subprocess.run([sys.executable, str(SCRIPT)], cwd=folder, env={**os.environ, **env},
                          capture_output=True, text=True)


def test_an_environment_that_matches_requirements_is_accepted(tmp_path):
    """Pytest's startup check has already confirmed that this environment matches every pin."""
    result = run_script(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Environment is ready" in result.stdout


@pytest.mark.parametrize("pin, problem", [
    ("torch==0.0.1", "torch==0.0.1: found "),
    ("numpy==0.0.1", "numpy==0.0.1: found "),  # the script's own list left numpy out
    ("no-such-package==1.0", "no-such-package==1.0: not installed"),
])
def test_a_pin_that_does_not_match_is_reported(pin, problem, tmp_path, monkeypatch, capsys):
    """The versions come from requirements.txt, so a changed pin changes the result."""
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(f"{pin}\n")
    monkeypatch.setattr(dependency_versions, "REQUIREMENTS_PATH", requirements)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])

    assert verify_environment.main() == 1
    assert problem in capsys.readouterr().out


@pytest.mark.parametrize("contents", [None, "torch>=2.0\n"], ids=["missing file", "no exact pin"])
def test_requirements_without_a_usable_pin_do_not_pass(contents, tmp_path, monkeypatch, capsys):
    """With no versions to compare, the check must fail and say why, not report a ready environment."""
    requirements = tmp_path / "requirements.txt"
    if contents is not None:
        requirements.write_text(contents)
    monkeypatch.setattr(dependency_versions, "REQUIREMENTS_PATH", requirements)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])

    assert verify_environment.main() == 1
    output = capsys.readouterr().out
    assert "Cannot validate requirements.txt: " in output
    assert "Environment is ready" not in output


def test_a_package_that_cannot_be_imported_is_reported(tmp_path):
    """The right version can still be a broken install. The report must give the real error."""
    (tmp_path / "tqdm.py").write_text('raise ImportError("simulated broken install")\n')

    result = run_script(tmp_path, PYTHONPATH=str(tmp_path))

    assert result.returncode == 1
    assert "tqdm: importing it failed: ImportError: simulated broken install" in result.stdout


if __name__ == "__main__":
    unittest.main()
