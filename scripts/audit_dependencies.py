"""Audit complete locks without resolving or installing application packages."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from packaging.utils import canonicalize_name
from packaging.version import Version
from pip_requirements_parser import RequirementsFile


def audit_input(lock):
    packages, aliases = {}, []
    parsed = RequirementsFile.from_file(str(lock))
    if parsed.to_dict()["invalid_lines"]:
        raise ValueError(f"{lock}: invalid requirement lines")
    for entry in parsed.requirements:
        req = entry.req
        pins = list(req.specifier)
        hashes = entry.hash_options
        if (req.url or len(pins) != 1 or pins[0].operator != "==" or not hashes
                or any(not re.fullmatch(r"sha256:[0-9a-f]{64}", value) for value in hashes)):
            raise ValueError(f"{lock}: each package must have an exact version and hashes")
        name = canonicalize_name(req.name)
        if name in packages:
            raise ValueError(f"Duplicate locked package: {name}")
        version = Version(pins[0].version)
        if version.local:
            if name not in {"torch", "torchvision"} or version.local != "cpu":
                raise ValueError(f"No reviewed advisory identity mapping for {name}=={version}")
            aliases.append({"package": name, "installed": str(version), "advisory": version.public})
        packages[name] = version.public
    if not packages:
        raise ValueError("Cannot audit an empty lock")
    return packages, aliases


def unexpected_vulnerabilities(dependencies, exception):
    unexpected = []
    accepted = []
    for dependency in dependencies:
        for finding in dependency.get("vulns", []):
            identities = {finding["id"], *finding.get("aliases", [])}
            allowed = any(identities & {key, *entry.get("aliases", [])}
                          for key, entry in exception["advisories"].items())
            if (canonicalize_name(dependency["name"]) == exception["package"]
                    and dependency["version"] == exception["version"] and allowed):
                accepted.append(finding["id"])
            else:
                unexpected.append((dependency["name"], finding["id"]))
    return unexpected, sorted(set(accepted))


def audit(lock, output, exception):
    packages, aliases = audit_input(lock)
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / f"{lock.stem}.audit-requirements.txt"
    frozen.write_text(
        "\n".join(f"{name}=={version}" for name, version in sorted(packages.items())) + "\n"
    )
    (output / f"{lock.stem}.identity-map.json").write_text(json.dumps(aliases, indent=2))
    report = output / f"{lock.stem}.json"
    report.unlink(missing_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip_audit",
            "--strict",
            "--no-deps",
            "--disable-pip",
            "--progress-spinner",
            "off",
            "--format",
            "json",
            "--output",
            str(report),
            "-r",
            str(frozen),
        ],
        check=False,
        timeout=300,
    )
    if not report.exists():
        return 1
    dependencies = json.loads(report.read_text())["dependencies"]
    skipped = [entry for entry in dependencies if entry.get("skip_reason")]
    reported = {(canonicalize_name(entry["name"]), entry.get("version")) for entry in dependencies}
    if skipped or reported != set(packages.items()) or len(dependencies) != len(packages):
        print(f"{lock}: incomplete advisory coverage", file=sys.stderr)
        return 1
    unexpected, accepted = unexpected_vulnerabilities(dependencies, exception)
    (output / f"{lock.stem}.policy.json").write_text(json.dumps(
        {"accepted": accepted, "unexpected": unexpected, "remove_in": exception["remove_in"]},
        indent=2,
    ) + "\n")
    if result.returncode not in (0, 1) or unexpected or (result.returncode and not accepted):
        print(f"{lock}: audit failed; unexpected findings: {unexpected}", file=sys.stderr)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("locks", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/audit"))
    args = parser.parse_args()
    failed = False
    policy = Path(__file__).resolve().parents[1] / "requirements/audit-exception.json"
    exception = json.loads(policy.read_text()) if policy.exists() else {
        "package": "", "version": "", "advisories": {}, "remove_in": "",
    }
    for lock in args.locks:
        try:
            failed |= audit(lock, args.output, exception) != 0
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
            print(f"Audit failed for {lock}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
