"""Read the repository's exact pins without importing scientific packages."""

import re
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REQUIREMENTS_PATH = Path(__file__).resolve().parent / "requirements.txt"


def pinned_requirements():
    """Map each package to the exact version pinned for this environment.

    Extras are ignored: they don't change the package's own version. A pin whose
    marker doesn't match is skipped, as pip skips it. Ranges such as
    ``pytest>=7.4.0`` and bare names aren't exact pins, so they aren't checked.
    Any other line raises ValueError, so no pin goes unchecked silently.
    """
    pins = {}
    for number, line in enumerate(REQUIREMENTS_PATH.read_text().splitlines(), 1):
        # Like pip, a comment starts the line or follows a space
        line = re.split(r"(?:^|\s)#", line, maxsplit=1)[0].strip()
        if not line:
            continue
        try:
            requirement = Requirement(line)
            # Before the marker, so a bad line fails on every machine
            pinned = _exact_version(requirement)
        except ValueError as error:
            raise ValueError(f"line {number}: {line}: {error}") from error
        marker = requirement.marker
        if pinned is None or (marker is not None and not marker.evaluate()):
            continue
        package = canonicalize_name(requirement.name)
        if package in pins:
            raise ValueError(f"line {number}: {line}: duplicate exact pin")
        pins[package] = pinned
    if not pins:
        raise ValueError("no exact pins apply to this environment")
    return pins


def _exact_version(requirement):
    """Return the ``==`` version, or None if the requirement isn't an exact pin."""
    if requirement.url:
        raise ValueError("a URL can't be compared with an installed version")
    specifiers = list(requirement.specifier)
    if not any(s.operator in ("==", "===") for s in specifiers):
        return None
    pinned = specifiers[0].version
    if (
        len(specifiers) > 1
        or specifiers[0].operator == "==="
        or pinned.endswith(".*")
        or "+" in pinned
    ):
        raise ValueError("an exact pin must be one ==version, with no * or +local")
    return pinned


def version_mismatches():
    mismatches = []
    for package, pinned in pinned_requirements().items():
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            mismatches.append(f"{package}=={pinned}: not installed")
            continue
        # CPU and CUDA wheel suffixes identify builds of the same public release.
        if installed is None or installed.split("+", 1)[0] != pinned:
            mismatches.append(
                f"{package}=={pinned}: found {installed or 'unknown version'}"
            )
    return mismatches
