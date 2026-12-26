"""Run a required suite and reject missing or incomplete test evidence."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=["unit", "integration", "e2e", "gpu"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    report = reports / f"{args.level}.xml"
    coverage_report = reports / f"{args.level}-coverage.xml"
    report.unlink(missing_ok=True)
    coverage_report.unlink(missing_ok=True)
    selector = "gpu" if args.level == "gpu" else f"{args.level} and not gpu and not trial_data"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            selector,
            "--junitxml",
            str(report),
            "-v",
            "--tb=short",
            "--cov=phase_1/scripts",
            "--cov-branch",
            f"--cov-report=xml:{coverage_report}",
            "--cov-report=term",
        ],
        cwd=root,
        check=False,
        env={**os.environ, "COVERAGE_FILE": str(reports / f".coverage-{args.level}")},
    )
    if result.returncode:
        return result.returncode
    try:
        cases = list(ET.parse(report).iter("testcase"))
    except (OSError, ET.ParseError, DefusedXmlException) as exc:
        print(f"Invalid test report: {exc}", file=sys.stderr)
        return 1
    if not cases or any(any(case.find(tag) is not None for tag in ("skipped", "failure", "error"))
                        for case in cases):
        print("Required suite is empty or contains skipped, failed or errored tests", file=sys.stderr)
        return 1
    try:
        coverage = ET.parse(reports / f"{args.level}-coverage.xml")
        if coverage.getroot().tag != "coverage" or not coverage.findall(".//class"):
            raise ValueError("Unexpected coverage report format")
    except (OSError, ValueError, ET.ParseError, DefusedXmlException) as exc:
        print(f"Missing or invalid coverage evidence: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
