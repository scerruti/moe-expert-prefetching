#!/usr/bin/env bash
set -euo pipefail

expected_sha="${1:?Pass the full reviewed commit SHA}"
actual_sha="$(git rev-parse HEAD)"
if [[ ! "$expected_sha" =~ ^[0-9a-f]{40}$ || "$actual_sha" != "$expected_sha" ]]; then
  echo "The checkout does not match the reviewed SHA" >&2
  exit 1
fi
if [[ -n "$(git status --porcelain --untracked-files=all)" ]]; then
  echo "Refusing GPU evidence from a modified checkout" >&2
  exit 1
fi
mkdir -p reports
# A run that stops early must not leave an earlier run's results beside its own
rm -f reports/tested-sha.txt reports/gpu-{environment,pip-check,device,result}.txt \
  reports/gpu.log reports/gpu.xml reports/gpu-coverage.xml reports/.coverage-gpu
printf '%s\n' "$actual_sha" > reports/tested-sha.txt
python -m pip freeze > reports/gpu-environment.txt
python -m pip check 2>&1 | tee reports/gpu-pip-check.txt
python scripts/check_gpu.py 2>&1 | tee reports/gpu-device.txt
python scripts/run_tests.py gpu 2>&1 | tee reports/gpu.log
printf '%s\n' success > reports/gpu-result.txt
