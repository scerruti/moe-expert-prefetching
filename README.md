# Speculative Expert Prefetching in Mixture-of-Experts Models

Can we predict which experts a token will use early enough to load their weights before the GPU needs them? We study this during prompt processing (prefill). When the experts don't all fit in GPU memory, fetching their weights from host memory can stall inference.

## Current status

**Phase 1 collection is implemented.** The [official collection and validation](https://github.com/scerruti/moe-expert-prefetching/issues/135) are still pending. The [Phase 2 plan](https://github.com/scerruti/moe-expert-prefetching/issues/112) compares routing on math and programming prompts.

We use **Qwen1.5-MoE-A2.7B** in unquantized fp16 on a Colab A100. At each of 24 layers, the router selects four of 60 routed experts (top-4). A shared expert also runs on every token. Hooks on `layer.mlp.gate` record the distribution over all 60 experts and the four choices.

The collector processes all 8,792 GSM8K questions and 974 MBPP prompts once. It also runs a stratified sample of 200 prompts per dataset in five shuffled orders. Identical batches must reproduce routing bit for bit. Changing the batch can change which expert wins a near-tie.

## Where to start

| Location | Contents |
| --- | --- |
| [System design](SYSTEM_DESIGN.md) | Routing, Parquet schema, validation and the five research phases |
| [Phase 1 model decision](PHASE_1_MODEL_DECISION.md) | Why we chose Qwen and switched to fp16 |
| [Phase 1 scripts](phase_1/scripts/README.md) | Collection entry point, hooks, storage and tests |
| [Phase 1 notebooks](phase_1/notebooks/) | [Colab collection notebook](phase_1/notebooks/Phase1_Full_Collection_Colab.ipynb) and hook demo |
| [Phase 1 archive](phase_1/docs/archive/) | Superseded plans and their replacements |
| [Phase 2](phase_2/) | Earlier planning notes and an optional [GSM8K grouping experiment](phase_2/experiments/gsm8k/GROUPING_STRATEGY.md) |
| [Background](docs/) | [Prior work](docs/PRIOR_WORK_McNAIR.md), [discussions](docs/conversations/) and [references](docs/references/) |

See [CONTRIBUTING.md](CONTRIBUTING.md) for test and review requirements and [CONTRIBUTORS.md](CONTRIBUTORS.md) for the team.
