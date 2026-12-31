#!/usr/bin/env python3
"""Check the installed packages against requirements.txt, and create the required directories."""

from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path

# The shared pin check is at the repository root, which isn't on the path when this runs as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dependency_versions import pinned_requirements, version_mismatches

# The packages the collection can't run without. Their versions come from requirements.txt.
CORE_PACKAGES = ("torch", "transformers", "datasets", "pyarrow", "tqdm")


def get_required_requirements() -> list[tuple[str, str]]:
    """The (package, version) pairs pinned in requirements.txt."""
    return list(pinned_requirements().items())


def ensure_directory(path: str) -> Path:
    """Create a directory if needed, and give an empty one a placeholder README.md."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    if not any(directory.iterdir()):
        (directory / "README.md").write_text(
            f"# {directory}\n\nThis directory was created for the Phase 1 environment setup issue.\n",
            encoding="utf-8",
        )
    return directory


def check_dependencies() -> list[str]:
    """Describe every pin that doesn't match, or, if they all match, every core package that can't be imported."""
    problems = version_mismatches()
    if problems:
        return problems  # a wrong version can break imports too, so report the versions first
    for package in CORE_PACKAGES:
        try:
            import_module(package)
        except Exception as error:  # a broken install can raise anything, and it is reported here
            problems.append(f"{package}: importing it failed: {type(error).__name__}: {error}")
    return problems


def main() -> int:
    """Run the checks from the command line. Returns 0 if they pass, 1 if not."""
    parser = argparse.ArgumentParser(description="Validate Phase 1 Python environment setup.")
    parser.add_argument("--create-dirs", action="store_true", help="Create the requested directory structure.")
    args = parser.parse_args()

    if args.create_dirs:
        ensure_directory("data")
        ensure_directory("phase_1/scripts")

    try:
        missing = check_dependencies()
    except (OSError, ValueError) as error:  # the same errors stop pytest at startup
        print(f"Cannot validate requirements.txt: {error}")
        return 1
    if missing:
        print("Missing or mismatched dependencies:")
        for item in missing:
            print(f"  - {item}")
        return 1

    print("Environment is ready for Phase 1 data collection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
