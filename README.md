# Speculative Expert Prefetching in Mixture-of-Experts Models

Can we predict which experts a token will use early enough to load their weights before the GPU needs them? We study this during prompt processing (prefill). When the experts don't all fit in GPU memory, fetching their weights from host memory can stall inference.

## Current status

**Phase 1 collection is implemented.** The [official collection and validation](https://github.com/scerruti/moe-expert-prefetching/issues/135) are still pending. The [Phase 2 plan](https://github.com/scerruti/moe-expert-prefetching/issues/112) compares routing on math and programming prompts.

We use **Qwen1.5-MoE-A2.7B** in unquantized fp16 on a Colab A100. At each of 24 layers, the router selects four of 60 routed experts (top-4). A shared expert also runs on every token. Hooks on `layer.mlp.gate` record the distribution over all 60 experts and the four choices.

The collector processes all 8,792 GSM8K questions and 974 MBPP prompts once. It also runs a stratified sample of 200 prompts per dataset in five shuffled orders. Identical batches must reproduce routing bit for bit. Changing the batch can change which expert wins a near-tie.

**For what's in progress, what's blocked and what to do next, see the [Project status](https://github.com/scerruti/moe-expert-prefetching/discussions/141) discussion, the [Phase 1 board](https://github.com/users/scerruti/projects/1) and the [Phase 2 board](https://github.com/users/scerruti/projects/2).**

## Where to start

| Location | Contents |
| --- | --- |
| [Project status](https://github.com/scerruti/moe-expert-prefetching/discussions/141) | Where the project stands, updated weekly |
| [Contributing](CONTRIBUTING.md) | Test, failure handling, CI and review requirements, decisions to keep, and title, assignee and label rules |
| [System design](SYSTEM_DESIGN.md) | Routing, Parquet schema, validation and the five research phases |
| [Phase 1 model decision](PHASE_1_MODEL_DECISION.md) | Why we chose Qwen and switched to fp16 |
| [Phase 1 scripts](phase_1/scripts/README.md) | Collection entry point, hooks, storage and tests |
| [Phase 1 notebooks](phase_1/notebooks/) | [Colab collection notebook](phase_1/notebooks/Phase1_Full_Collection_Colab.ipynb) and hook demo |
| [Phase 1 archive](phase_1/docs/archive/) | Superseded plans and their replacements |
| [Phase 2](phase_2/) | Earlier planning notes and an optional [GSM8K grouping experiment](phase_2/experiments/gsm8k/GROUPING_STRATEGY.md) |
| [Background](docs/) | [Prior work](docs/PRIOR_WORK_McNAIR.md), [discussions](docs/conversations/) and [references](docs/references/) |

## Set up

You need Python 3.13, the version CI uses. The CPU tests run on a laptop. The first run downloads the datasets and the tokenizer from Hugging Face.

```bash
git clone https://github.com/scerruti/moe-expert-prefetching.git
cd moe-expert-prefetching
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt -r requirements/ci-tools.in
```

The second file has the CI tools, which some tests import. Keep the versions in `requirements.txt`. pytest refuses to start if an installed package doesn't match its pin.

## Run the tests

```bash
python -m pytest -m "not gpu and not trial_data"
```

The `trial_data` test needs a 414 MB dataset that isn't in git, so leave it out as CI does.

GPU tests need the real model, so they run on Colab, on an 80 GB A100. Run them at the PR's final commit when it changes GPU code or dependencies. [CI commands and evidence](docs/CI.md#gpu-evidence) has the steps and how to record the result.

## Collect routing data

Collection needs a Colab A100, 40 or 80 GB.

1. Open the [collection notebook](phase_1/notebooks/Phase1_Full_Collection_Colab.ipynb) in Colab and choose an A100 runtime.
2. Set `REF` to the branch or commit to collect from. For a quick trial, set `SUBSET_SIZE` to a small number.
3. Run every cell. The results are copied to your Drive, in a folder named after the commit.
4. Disconnect and delete the runtime to stop GPU billing.

The official collection hasn't run yet. Check [Project status](https://github.com/scerruti/moe-expert-prefetching/discussions/141) before you start one.

## Contribute

1. Check [Project status](https://github.com/scerruti/moe-expert-prefetching/discussions/141), then pick an unassigned issue labelled `Ready`. Assign yourself and move it to In progress on the board, in the same step.
2. Create a branch from `main` named after the issue, such as `fix/121-hook-cleanup`.
3. Make the change, with tests that check values and at least one that forces a failure.
4. Open a PR titled `[I-121] What it does`. Fill in the template, assign yourself, add labels and request a review. The [title and label rules](CONTRIBUTING.md#issues-and-pull-requests) are in CONTRIBUTING.md.

`main` needs at least one approving review and a passing `cpu-tests` check before a merge.

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for the team.
