# Phase 1 collection scripts

Start with [`FullPipeline.run_collection()`](full_pipeline.py). It runs Qwen1.5-MoE-A2.7B on GSM8K and MBPP, checks row counts and writes Parquet files.

The [Colab notebook](../notebooks/Phase1_Full_Collection_Colab.ipynb) defaults to the `integration/phase-1-validation` branch. Check `REF` before running it. The notebook passes `subset_size=None` to collect every prompt. Calling `run_full_pipeline()` without arguments limits collection to 100 prompts per dataset.

| Step | Scripts |
| --- | --- |
| Load and batch prompts | [dataset_loaders.py](dataset_loaders.py) reads the splits. [tokenizer.py](tokenizer.py) prepares token IDs and attention masks. |
| Capture routing | [model_loader.py](model_loader.py) loads the fp16 model. [pytorch_forward_hooks.py](pytorch_forward_hooks.py) hooks `layer.mlp.gate` and selects the top four experts. [forward_pass.py](forward_pass.py) excludes padding and checks layer coverage. |
| Write traces | [parquet_storage.py](parquet_storage.py) defines `ROUTING_SCHEMA`, writes row groups and verifies the files. |
| Validate a collection | [determinism_validation.py](determinism_validation.py) checks data quality, repeated batches and near-ties between orderings. |

Use `full/` for analysis and `determinism/` for comparisons across orderings. [batch_variance.py](batch_variance.py) explores batch effects. [determinism_validation.py](determinism_validation.py) runs the official checks, which the [system design](../../SYSTEM_DESIGN.md#validation) describes. [data_collection.py](data_collection.py) is the earlier loop skeleton and skips routing capture by default.

The `test_*.py` files cover the pipeline and individual steps. See [CONTRIBUTING.md](../../CONTRIBUTING.md) for CPU and GPU test commands.
