"""Require successful stages and current-head GPU evidence for dependency changes."""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

STAGES = ("security", "unit", "integration", "e2e")


def require_stages(results):
    failed = {name: results.get(name, {}).get("result") for name in STAGES
              if results.get(name, {}).get("result") != "success"}
    if failed:
        raise ValueError(f"Required stages did not pass: {failed}")


def dependency_changed(paths):
    return any(path.startswith("requirements/") or
               (Path(path).name.startswith("requirements") and path.endswith(".txt"))
               for path in paths)


def require_gpu_status(statuses, sha):
    latest = next((s for s in statuses if s.get("context", "").lower() == "gpu-tests"), None)
    if (not latest or latest.get("state") != "success"
            or latest.get("creator", {}).get("login") != "github-actions[bot]"
            or urlsplit(latest.get("target_url") or "").scheme != "https"
            or not urlsplit(latest.get("target_url") or "").hostname):
        raise ValueError(f"Dependency changes require a successful GPU attestation at {sha}")


def github(path):
    request = Request("https://api.github.com/repos/" + os.environ["GITHUB_REPOSITORY"] + path,
                      headers={"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
                               "Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=30) as response:  # nosec B310 # fixed HTTPS GitHub origin
        return json.load(response)


def pages(path):
    for page in range(1, 31):
        batch = github(f"{path}?per_page=100&page={page}")
        if not isinstance(batch, list):
            raise ValueError("Expected a paginated GitHub list")
        yield from batch
        if len(batch) < 100:
            return
    raise ValueError("GitHub pagination limit reached; cannot prove completeness")


def require_dependency_attestation(event):
    if "pull_request" not in event:
        return
    pr = event["pull_request"]
    sha = pr["head"]["sha"]
    current = github(f"/pulls/{pr['number']}")
    if current["head"]["sha"] != sha:
        raise ValueError("PR head changed; rerun CI on the current commit")
    paths = []
    count = 0
    for file in pages(f"/pulls/{pr['number']}/files"):
        count += 1
        paths.append(file["filename"])
        if file.get("previous_filename"):
            paths.append(file["previous_filename"])
    if count != current["changed_files"]:
        raise ValueError("Incomplete changed-file list; cannot determine GPU requirements")
    if dependency_changed(paths):
        require_gpu_status(list(pages(f"/commits/{sha}/statuses")), sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-results", default=os.environ.get("STAGE_RESULTS"))
    args = parser.parse_args()
    try:
        require_stages(json.loads(args.stage_results))
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        require_dependency_attestation(event)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"CI gate failed: {error}", file=sys.stderr)
        return 1
    print("All required CI stages and applicable GPU evidence passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
