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
rm -f reports/gpu-result.txt
printf '%s\n' "$actual_sha" > reports/tested-sha.txt
python -m pip freeze > reports/gpu-environment.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is required"; print(torch.cuda.get_device_name(0))' > reports/gpu-device.txt
python scripts/run_tests.py gpu 2>&1 | tee reports/gpu.log
printf '%s\n' success > reports/gpu-result.txt
