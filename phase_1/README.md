# Phase 1: collect routing traces

Phase 1 sends every GSM8K and MBPP prompt through Qwen1.5-MoE-A2.7B and records which experts the router picks. Each token gets one row per layer, with the probabilities of all 60 experts and the four that were chosen. The model only reads the prompts. It generates no answers.

- [Data schema](docs/DATA_SCHEMA.md): every column, a real row and example queries
- [Model decision](../PHASE_1_MODEL_DECISION.md): why this model, and why fp16
- [Determinism check](docs/determinism_check.md): how much routing may change between orderings, and why
- [Contributing](../CONTRIBUTING.md): test and review rules

## Setup

You need a GPU only to run the model. The code, the CPU tests and the analysis all work on a laptop.

From the repository root, with Python 3.13 (the version CI uses):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install $(grep -E '^(torch|torchvision)==' requirements.txt) --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The third line installs the CPU build of PyTorch, which is much smaller. Skip it on a machine with an NVIDIA GPU.

Check the installed versions against `requirements.txt`, then run the CPU tests. The first run downloads the datasets and the tokenizer from Hugging Face.

```bash
python -m pytest phase_1/scripts/test_pinned_versions.py -q
python -m pytest -m "not gpu" -q
```

## Run a collection

A full collection takes about 6 minutes on a Colab A100, plus setup. Peak GPU memory was 30.4 GB at the default batch size of 32, so a 16 GB T4 is too small.

### In Colab

Open [Phase1_Full_Collection_Colab.ipynb](notebooks/Phase1_Full_Collection_Colab.ipynb).

1. Choose **Runtime → Change runtime type → A100 GPU**.
2. Set `REF = "main"` in the settings cell. The default, `integration/phase-1-validation`, is an older testing branch without `run_settings.py`, so the collection cell stops with an import error.
3. For a quick trial, set `SUBSET_SIZE = 20`. Leave it at `None` to collect every prompt.
4. Run all cells. Look for `collection valid: True` under the collection cell.
5. Check that the files reached Drive, then disconnect the runtime. Colab bills until you do.

### On your own GPU machine

Run this from the repository root:

```python
import logging
import sys

sys.path[:0] = [".", "phase_1/scripts"]
from run_settings import apply_run_settings

apply_run_settings()  # must come before anything that imports torch
from full_pipeline import run_full_pipeline

logging.basicConfig(level=logging.INFO)
stats = run_full_pipeline(subset_size=None)  # None = every prompt; the default is 100 per dataset
if not stats.validation_passed:
    raise RuntimeError(f"The collection is not valid: {stats.errors}")
```

Keep the check at the end. When a pass fails, the pipeline logs the error, adds it to `stats.errors` and moves on to the next pass. It doesn't raise.

## What a collection writes

Files go to `data/phase_1_collection/` under the folder you run from. Running again overwrites them, so pass a different `output_dir` to keep both.

| File | Contents | Rows |
| --- | --- | ---: |
| `full/gsm8k.parquet` | All 8,792 GSM8K questions (train and test), once | 12,638,616 |
| `full/mbpp.parquet` | All 974 MBPP prompts (all four splits), once | 376,872 |
| `determinism/run_<i>_gsm8k.parquet` | The same 200 GSM8K questions, shuffled differently for each `i` from 0 to 4 | 287,400 each |
| `determinism/run_<i>_mbpp.parquet` | The same 200 MBPP prompts, shuffled the same way | 78,240 each |

The row count is the number of prompt tokens times 24 layers. All files together take about 3.3 GB.

Use `full/` for analysis. The `determinism/` prompts are already in `full/`, so adding them would count them twice. They exist to show how much routing changes when different prompts share a batch.

The notebook writes to `/content/phase1_<commit>/` instead. It adds `provenance.json` (commit, GPU, versions, timings and errors), `validation_report.json` (from the determinism check) and `batch_variance.txt`, then copies the folder to Drive.

`validation_passed` means that every pass finished and every file is complete. The pipeline compares the rows in each batch with the tokenizer's token count, rejects NaN and infinite probabilities, and reads each file back to verify its checksums. It doesn't check determinism. [determinism_validation.py](scripts/determinism_validation.py) does that separately, and only the notebook runs it. For a good collection, its report says "incomplete" until [#134](https://github.com/scerruti/moe-expert-prefetching/issues/134) connects it to the collection.

## How it works

[full_pipeline.py](scripts/full_pipeline.py) runs the collection:

1. [dataset_loaders.py](scripts/dataset_loaders.py) loads the prompts, and [tokenizer.py](scripts/tokenizer.py) turns each batch into padded tokens.
2. [model_loader.py](scripts/model_loader.py) loads the model in fp16. [pytorch_forward_hooks.py](scripts/pytorch_forward_hooks.py) attaches a hook to the router in each layer.
3. [forward_pass.py](scripts/forward_pass.py) runs the batch, drops the padding and checks that every layer reported once.
4. [parquet_storage.py](scripts/parquet_storage.py) writes the rows and verifies the finished file.

## Troubleshooting

Text in code formatting in the first column is a message from our code. `…` stands for a value that varies.

| What you see | Why | What to do |
| --- | --- | --- |
| `Refusing to load … without a CUDA GPU` or `No GPU. Runtime → Change runtime type → A100 GPU` | The model needs about 29 GB and is very slow on a CPU, so the loader stops early. | Switch Colab to an A100. In a test, use the `qwen_model` fixture, which skips without a GPU. To load on a CPU anyway, set `MOE_ALLOW_CPU_MODEL_LOAD=1`. |
| `Dependency versions do not match requirements.txt:` | Pytest checks every exact pin before it runs any test, and exits with code 4 on a mismatch. | Activate the right environment, then run `pip install -r requirements.txt`. |
| `Missing or mismatched dependencies:` | `verify_environment.py` still expects torch 2.14.0 and transformers 5.17.0, so it rejects a correct install. | Ignore it. Run `test_pinned_versions.py` as shown in Setup. |
| `The run settings were not applied.` or `… was imported before the run settings were applied` | Triton reads `TRITON_DEFAULT_FP_FUSION` once, when it starts, so it has to be set before torch is imported. | Start a new Python process or restart the session. Call `apply_run_settings()` first, as in the example above. |
| `Code from an earlier run is still loaded` | The notebook kernel kept modules from another `REF`. | Choose **Runtime → Restart session**, then run all cells. |
| `… already has data. Delete it, or collect from a different REF.` | The notebook won't overwrite an earlier collection. | Copy or delete that folder first. |
| The GPU runs out of memory | Another model is still loaded, or the GPU has less than about 32 GB free. | Restart the session. On a smaller GPU, create `FullPipeline` directly with a lower `batch_size`. That changes which prompts share a batch, so a few near-tie decisions can differ. |
| Far fewer prompts than expected | `run_full_pipeline()` collects 100 prompts per dataset by default. | Pass `subset_size=None`. |
| An index error after the fifth ordering | `RUN_SEEDS` holds five seeds, so `num_runs` can't go above 5. | Use 5 or fewer. The files already written are complete. |
| `Phase 1 hooks are locked to Qwen1.5-MoE-A2.7B` | The loaded model doesn't pick four experts per token. | Use `qwen1.5-moe-a2.7b`. Other models are Phase 2 work. |
| `Routing captured for layers …` | A layer reported no routing, or an interrupted batch left old results behind. Nothing from this batch is written. | Create a new pipeline and run again. If it happens every time, the hooks no longer match the model's code. |
| `… routing rows have NaN/inf probabilities` or `Batch at prompt … has … routing rows; expected …` | The batch has bad or missing rows, so the pass fails. Its file holds only the rows written before that. | Don't analyse that file. Fix the cause and collect again. |
| `Schema mismatch in …` or `… has … rows, expected …` | The finished file isn't what the pipeline wrote, or it came from another version of the code. | Collect again. Check for a full disk first. |
| A dataset or tokenizer download fails | Hugging Face may be down. | Check [its status page](https://status.huggingface.co), then try again. |
