# Continuous integration

```mermaid
flowchart LR
    S[Lock check, dependency audit, Bandit] --> U[Unit tests]
    U --> I[CPU integration tests]
    I --> E[Environment command E2E]
    E --> C[cpu-tests gate]
    G[Reviewed Colab GPU run] --> A[Manual GPU attestation]
    A --> P[gpu-tests status on the tested SHA]
    P -. dependency-changing PRs .-> C
```

Every stage must succeed. The final `cpu-tests` job runs even when an earlier job fails,
is cancelled, or is skipped, and rejects each of those results. Tests are discovered
across the repository. Third-party actions are pinned to commit hashes, checkout
credentials are disabled, job timeouts are bounded, and newer runs cancel older ones.
Reports and environment details are retained as artifacts for 14 days.

## Dependency locks and audit

The three hashed locks target Python 3.13 on Linux x86_64. `requirements.txt` retains
the project's existing pins, including transformers 4.45.0. CPU torch wheels use
the official torch and torchvision wheel pages, retained as `--find-links` in
the lock; the GPU lock uses the normal PyPI environment.

```bash
python -m pip install --require-hashes -r requirements/ci-tools.lock
python scripts/update_locks.py --check
python scripts/audit_dependencies.py requirements/ci-tools.lock requirements/cpu.lock requirements/gpu.lock
python -m pip install --require-hashes -r requirements/cpu.lock
python -m pip check
python scripts/run_tests.py unit
python scripts/run_tests.py integration
python scripts/run_tests.py e2e
```

Regenerate locks with `python scripts/update_locks.py`. `--check` validates recorded
SHA-256 hashes of all lock inputs, the compiler script, and the resulting locks
without resolving packages. Changed dependencies or lock contents fail that check.
The audit checks every locked package and rejects missing advisory coverage.
CPU torch and torchvision build suffixes map explicitly to their public versions
for advisory lookup; installation still requires the original wheel hashes.

### Temporary audit exceptions

`requirements/audit-exception.json` records the exact advisories accepted for
**transformers 4.45.0 only**, reviewed on December 12, 2026, with one added on
December 24. Each entry includes its identifiers, severity and source. The current
audit returns 44 records covering 27 unique advisory identifiers, including
high-severity code-execution findings. The one added, CVE-2026-145808, is in the
`transformers serve` command, which nothing here runs.
The exception does not cover other packages, new advisories, or other versions.
The raw audit findings and the exception matches remain in the uploaded reports.
[#124](https://github.com/scerruti/moe-expert-prefetching/issues/124) removes this
exception as part of the separately validated upgrade.

`requirements/audit-exception-pillow.json` accepts CVE-2026-137940 for **Pillow
13.0.0 only**, reviewed on December 24, 2026. A crafted TIFF can crash a program
that divides images with `ImageMath`. No fixed release exists yet: 13.0.0 is the
newest. Pillow is only here because torchvision needs it, and neither torchvision
nor this repository uses `ImageMath`. When a fixed release is out, move the locks
to it and delete the file.

Bandit scans production Python at medium severity and confidence or higher.
A second Bandit pass runs only `B110` (`try/except/pass`) with no severity
filter. Bandit rates that check low, so the first pass alone would let it
through. It is one of the CI enforcements of the failure-behaviour standard
([#131](https://github.com/scerruti/moe-expert-prefetching/issues/131)).
Model and dataset downloads use verified immutable Hub revisions. Both dataset
revisions match the data used for the baseline tests. Each model's weights and
tokenizer use the same revision. The grouping script writes its final JSON in
the working directory instead of a fixed shared temporary path. These eight
source-security fixes moved into #123 so its security gate can pass before #124.

## Test levels

Every test has exactly one level: `unit`, `integration`, or `e2e`. `gpu` and
`network` are additional requirements. `trial_data` marks the one test that needs the
full trial data (414 MB, not in git). The runner leaves it out; with the data in
place, run it with `python -m pytest -m trial_data`. The root conftest classifies the existing
Phase 1 files, including startup checks and shared-model cleanup. New tests must
declare a level. The existing exact dependency-pin startup guard still runs before
collection, including when pytest starts from a nested directory.

Each runner invocation writes a fresh JUnit report and coverage report. A failed
pytest run, empty suite, skipped test, malformed report, or missing coverage fails
the stage. Network failures remain failures. Environment E2E uses controlled
package-version modules to test the existing command's success, mismatch, exit
status and directory creation. It does not certify the scientific environment:
that legacy command still contains version expectations older than requirements.txt.

## GPU evidence

The suite needs an 80 GB A100. The shared model stays loaded while five pipeline
tests each load a copy of their own, which takes about 59 GB. A 40 GB A100 is enough
for data collection, but not for this suite.

On Colab, open [`GPU_Tests_Colab.ipynb`](../phase_1/notebooks/GPU_Tests_Colab.ipynb)
in its own runtime, set the reviewed full commit SHA, and choose **Run all**. It
checks the GPU, installs the hashed locks into a separate environment, runs the
wrapper below on a clean checkout, and saves the evidence to Drive whether the tests
pass or fail. It does not repeat the lock audit, which the security stage runs on the
same commit. Do not use the collection notebook's runtime, because that notebook
keeps its model on the GPU.

Anywhere else, install `requirements/ci-tools.lock` and `requirements/gpu.lock` with
hash checking into an isolated Python 3.13 environment, then use a clean checkout of
the reviewed full commit SHA:

```bash
bash scripts/run_gpu_tests.sh FULL_REVIEWED_COMMIT_SHA
```

The wrapper refuses the wrong SHA or a modified checkout. It checks installed
dependencies, then stops before loading a model if the GPU has less than 60 GB free,
naming the GPU, its memory and what to do about it. Otherwise it runs the whole GPU
suite and saves the device, environment, tested SHA, logs, JUnit, coverage and success
result under `reports/`. Each run first removes the previous run's files. Failed runs
do not leave a success-result file. Publish these files where reviewers can read
them, then dispatch **Record reviewed GPU result** with the PR number, tested SHA,
actual result and HTTPS evidence URL. A link to the PR comment that has the log works.

The attestation workflow checks that the PR is open and still has the tested SHA.
It posts only the supplied result as `gpu-tests` on that SHA, with the username of
whoever recorded it. It executes no checked-out repository code and does not need a
passing `cpu-tests` status.
A reviewer is responsible for checking the linked GPU evidence.

PRs changing requirements or lock inputs require the latest `gpu-tests` status
to be successful, posted by GitHub Actions, and attached to their current head.
After attestation, rerun the failed `cpu-tests` job. This also applies to this
change, because it introduces locks. Push and manual CPU runs validate stages;
the dependency evidence requirement is enforced on PRs. The dispatch workflow
must exist on the default branch before it can be run through the normal UI.

Formatting and lint are deferred to #125. The transformers upgrade and its
router and loader compatibility changes are deferred to #124.
