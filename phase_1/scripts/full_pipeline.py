#!/usr/bin/env python3
"""
Full data collection pipeline integration (Issue #16).

Orchestrates:
- Data collection skeleton (Issue #13) — 5 runs, outer/middle/inner loops
- Tokenization (Issue #14) — Model-specific token preparation
- Forward pass (Issue #15) — Hook-based routing telemetry capture
- Parquet storage (Issue #7) — Disk persistence with checksums

End-to-end Phase 1 data collection with comprehensive error handling and validation.
"""

import logging
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import torch

from dataset_loaders import GSM8KLoader, MBPPLoader
from forward_pass import BatchRouting, ForwardPassCapture
from model_loader import ModelLoader
from parquet_storage import ROUTING_SCHEMA, RoutingParquetWriter, verify_parquet
from run_manifest import code_state, gpu_description, software_versions, utc_now, write_manifest
from run_settings import require_run_settings
from tokenizer import TokenizationPipeline

logger = logging.getLogger(__name__)

# Phase 1 scope (#109): every split of both datasets. Phase 1 records routing;
# it doesn't score the model on these benchmarks, so nothing is held out.
GSM8K_SPLITS = ("train", "test")
MBPP_SPLITS = ("train", "test", "validation", "prompt")

# The datasets collected, in order. The validator is told these rather than
# knowing them itself (#60 review, point 3).
DATASETS = ("gsm8k", "mbpp")

# Determinism check (#109): a stratified sample of each dataset, run in
# num_runs randomized orderings. Phase 2's determinism verification (#29)
# compares these.
DETERMINISM_SUBSET_SIZE = 200
DETERMINISM_SUBSET_SEED = 2026
RUN_SEEDS = [42, 123, 456, 789, 999]


@dataclass(frozen=True)
class Prompt:
    """One prompt to collect routing for, with a stable ID (#104)."""
    sequence_id: str  # "<dataset>-<split>-<example>", e.g. "gsm8k-test-01234"
    text: str


@dataclass
class RunConfig:
    """Configuration for one randomized run."""
    run_id: int
    seed: int
    dataset: str
    model: str
    output_path: Path


@dataclass
class PipelineStats:
    """Aggregate statistics for full pipeline execution."""
    total_prompts_processed: int = 0
    total_tokens_processed: int = 0
    total_routing_events: int = 0
    runs_completed: int = 0  # determinism-subset orderings completed for both datasets
    full_passes_completed: int = 0  # one per dataset (#109)
    repeats_completed: int = 0  # ordering 0 rerun for both datasets, for the same-batch check (#134)
    errors: List[str] = None
    validation_passed: bool = False
    # Seconds per stage, summed over all passes (#106)
    timings: Dict[str, float] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []
        if self.timings is None:
            self.timings = {}


def determinism_subset(
    prompts: List[Prompt],
    size: int = DETERMINISM_SUBSET_SIZE,
    seed: int = DETERMINISM_SUBSET_SEED,
) -> List[Prompt]:
    """
    Stratified random sample for the determinism check (#109).

    Each split (read from "<dataset>-<split>-<example>" IDs) gets a share of
    `size` proportional to its size, using largest remainders so the shares
    add up exactly. The same prompts and seed always give the same subset,
    returned sorted by sequence ID; each ordering run shuffles it.
    """
    if len(prompts) <= size:
        return sorted(prompts, key=lambda p: p.sequence_id)

    by_split = defaultdict(list)
    for p in sorted(prompts, key=lambda p: p.sequence_id):
        by_split[p.sequence_id.split("-")[1]].append(p)

    quotas = {split: size * len(group) / len(prompts) for split, group in by_split.items()}
    counts = {split: int(q) for split, q in quotas.items()}
    by_remainder = sorted(quotas, key=lambda split: quotas[split] - counts[split], reverse=True)
    for split in by_remainder[: size - sum(counts.values())]:
        counts[split] += 1

    rng = random.Random(seed)
    sample = [p for split in sorted(by_split) for p in rng.sample(by_split[split], counts[split])]
    return sorted(sample, key=lambda p: p.sequence_id)


class FullPipeline:
    """Complete Phase 1 data collection pipeline."""

    def __init__(
        self,
        model_name: str = "qwen1.5-moe-a2.7b",
        num_runs: int = 5,
        subset_size: Optional[int] = None,
        output_dir: Path = Path("data/phase_1_collection"),
        device: Optional[str] = None,
        batch_size: int = 32,
        ref: Optional[str] = None,
    ):
        """
        Initialize full pipeline.

        Args:
            model_name: Model to use for collection
            num_runs: Randomized orderings of the determinism subset (default 5).
                The full datasets are collected once (#109).
            subset_size: Limit to N examples per dataset (None = use all)
            output_dir: Directory for parquet files
            device: Device for model (default: cuda if available)
            ref: The branch, tag or commit the collection was started from, recorded
                in the manifest next to the commit (#134)
            batch_size: Prompts per forward pass. 32 fits the A100 in fp16 even for
                the 32 longest prompts (30.4 GB peak) and is about 3x faster than 8,
                because the forward pass cost is mostly per batch (#106)
        """
        self.model_name = model_name
        self.num_runs = num_runs
        self.subset_size = subset_size
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size
        self.ref = ref
        self.manifest: Optional[Dict[str, Any]] = None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = None
        self.tokenizer = None
        self.config = None
        self.capture = None
        self.stats = PipelineStats()
        # (len(expert_probs), len(selected_experts)), fixed by the first valid row
        self._routing_widths: Optional[Tuple[int, int]] = None

    def load_model(self) -> None:
        """Load model and setup forward pass capture."""
        logger.info(f"Loading {self.model_name}...")
        # fp16, not 4-bit: fits the A100 and keeps routing unquantized (#103)
        loader = ModelLoader(self.model_name)
        self.model, self.tokenizer, self.config = loader.load()
        self.model.to(self.device)
        self.model.eval()

        self.capture = ForwardPassCapture(self.model_name, device=self.device)
        self.capture.model = self.model
        self.capture.tokenizer = self.tokenizer
        self.capture.config = self.config
        self.capture.setup_hooks()

        logger.info(f"✅ Model loaded, hooks registered")

    def load_datasets(self) -> Tuple[List[Prompt], List[Prompt]]:
        """
        Load GSM8K and MBPP prompts with stable sequence IDs.

        IDs name the dataset, split and example, so every routing row can be
        traced back to its source, in any session: GSM8K uses the index
        within its split, MBPP its task_id (unique across splits).
        """
        logger.info("Loading datasets...")

        gsm8k_loader = GSM8KLoader()
        mbpp_loader = MBPPLoader()
        gsm8k_prompts = [
            Prompt(f"gsm8k-{split}-{ex['example_id']:05d}", ex["question"])
            for split in GSM8K_SPLITS
            for ex in gsm8k_loader.load(split=split)
        ]
        mbpp_prompts = [
            Prompt(f"mbpp-{split}-{ex['task_id']}", ex["prompt"])
            for split in MBPP_SPLITS
            for ex in mbpp_loader.load(split=split)
        ]

        for name, prompts in (("GSM8K", gsm8k_prompts), ("MBPP", mbpp_prompts)):
            ids = [p.sequence_id for p in prompts]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{name} sequence IDs are not unique")

        if self.subset_size:
            gsm8k_prompts = gsm8k_prompts[:self.subset_size]
            mbpp_prompts = mbpp_prompts[:self.subset_size]

        logger.info(f"✅ Loaded {len(gsm8k_prompts)} GSM8K + {len(mbpp_prompts)} MBPP prompts")
        return gsm8k_prompts, mbpp_prompts

    def run_single_pass(
        self,
        run_id: int,
        seed: int,
        prompts: List[Prompt],
        dataset_name: str,
        output_path: Path,
        label: Optional[str] = None,
    ) -> Tuple[int, int]:
        """
        Execute one randomized collection pass.

        Args:
            run_id: Run number (0-4)
            seed: Random seed for this run
            prompts: List of prompts to process
            dataset_name: Dataset name for metadata
            output_path: Path to write parquet file
            label: Header for this pass in the log (default "Run i/num_runs")

        Returns:
            Tuple of (prompts_processed, total_routing_events)
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"{label or f'Run {run_id + 1}/{self.num_runs}'} (seed={seed})")
        logger.info(f"{'='*60}")

        random.seed(seed)
        torch.manual_seed(seed)

        # Shuffle prompts for this run
        shuffled_prompts = prompts.copy()
        random.shuffle(shuffled_prompts)

        prompts_processed = 0
        routing_events_count = 0
        num_layers = self.capture.model.config.num_hidden_layers
        timing = dict.fromkeys(("tokenize", "forward", "extract", "convert", "write", "verify"), 0.0)
        pass_start = time.perf_counter()

        try:
            # Process in mini-batches: a single forward pass over thousands of
            # padded prompts would exhaust GPU memory, and holding every
            # routing row in RAM before writing would exhaust host memory.
            tokenizer_pipeline = TokenizationPipeline(self.tokenizer, self.model_name)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            total = len(shuffled_prompts)
            logger.info(f"Processing {total} prompts in batches of {self.batch_size}...")

            with RoutingParquetWriter(output_path, flush_every=500) as writer:
                for start in range(0, total, self.batch_size):
                    batch_prompts = shuffled_prompts[start:start + self.batch_size]
                    t0 = time.perf_counter()
                    tokenization_result = tokenizer_pipeline.tokenize_batch(
                        [p.text for p in batch_prompts],
                        sequence_ids=[p.sequence_id for p in batch_prompts],
                    )

                    timing["tokenize"] += time.perf_counter() - t0
                    batch = self.capture.capture_batch(
                        tokenization_result["token_tensors"],
                        tokenization_result["token_ids"],
                    )
                    for stage, seconds in self.capture.last_timing.items():
                        timing[stage] += seconds

                    t0 = time.perf_counter()
                    table = self._routing_table(batch, tokenization_result, dataset_name)
                    # Every real token at every layer, counted from the tokenizer rather
                    # than from the routing rows, so a missing row can't go unnoticed
                    expected_rows = sum(len(ids) for ids in tokenization_result["token_ids"]) * num_layers
                    if table.num_rows != expected_rows:
                        raise ValueError(
                            f"Batch at prompt {start} has {table.num_rows} routing rows; expected "
                            f"{expected_rows} (every real token at all {num_layers} layers)"
                        )
                    t1 = time.perf_counter()
                    writer.write_table(table, num_prompts=len(batch_prompts))
                    timing["convert"] += t1 - t0
                    timing["write"] += time.perf_counter() - t1
                    routing_events_count += table.num_rows

                    prompts_processed += len(batch_prompts)
                    if prompts_processed % (self.batch_size * 50) == 0 or prompts_processed == total:
                        logger.info(f"  {prompts_processed}/{total} prompts, {routing_events_count} routing records")

                t0 = time.perf_counter()  # closing the writer flushes its last row group
            timing["write"] += time.perf_counter() - t0

            # Verify parquet file integrity
            logger.info(f"Verifying parquet file integrity...")
            t0 = time.perf_counter()
            summary = verify_parquet(output_path, expected_rows=routing_events_count)
            timing["verify"] += time.perf_counter() - t0
            logger.info(
                f"✅ Run {run_id + 1} complete: "
                f"{summary['rows']} rows, {summary['row_groups']} row groups, "
                f"compression {summary['compression_ratio']:.2f}:1"
            )

        except Exception as e:
            logger.error(f"❌ Run {run_id + 1} failed: {e}", exc_info=True)
            self.stats.errors.append(f"Run {run_id + 1}: {str(e)}")

        elapsed = time.perf_counter() - pass_start
        timing["other"] = max(0.0, elapsed - sum(timing.values()))
        for stage, seconds in timing.items():
            self.stats.timings[stage] = self.stats.timings.get(stage, 0.0) + seconds
        per_prompt = elapsed / prompts_processed if prompts_processed else 0.0
        logger.info(
            f"Timing: {elapsed:.1f}s for {prompts_processed} prompts ({per_prompt * 1000:.0f} ms/prompt): "
            + ", ".join(f"{stage} {seconds:.1f}s" for stage, seconds in timing.items())
        )

        return prompts_processed, routing_events_count

    def _routing_table(
        self,
        batch: BatchRouting,
        tokenization_result: Dict[str, Any],
        dataset_name: str,
    ) -> pa.Table:
        """
        Parquet rows for one batch, built from arrays rather than row dicts (#106).

        Applies _validate_row's rules to whole arrays. A NaN/inf probability or a
        change in expert or top-k width within a run raises: dropping rows would
        leave a gap in the dataset that nothing downstream could see.
        """
        token_ids_list = tokenization_result["token_ids"]
        token_strs_list = tokenization_result["token_strs"]
        sequence_ids = [str(i) for i in tokenization_result["sequence_ids"]]
        num_rows = len(batch.layer_index)
        if num_rows == 0:
            return pa.Table.from_pylist([], schema=ROUTING_SCHEMA)

        widths = (batch.expert_probs.shape[1], batch.selected_experts.shape[1])
        if self._routing_widths is None:
            self._routing_widths = widths
        elif widths != self._routing_widths:
            raise ValueError(f"Routing widths changed within the run: {self._routing_widths} -> {widths}")

        finite = np.isfinite(batch.expert_probs).all(axis=1) & np.isfinite(batch.selected_probs).all(axis=1)
        if not finite.all():
            first = int(np.flatnonzero(~finite)[0])
            raise ValueError(
                f"{int((~finite).sum())} routing rows have NaN/inf probabilities; first at prompt "
                f"{sequence_ids[int(batch.prompt_index[first])]}, token {int(batch.token_position[first])}, "
                f"layer {int(batch.layer_index[first])}"
            )

        # Rows are ordered by prompt, then token, then layer
        tokens_per_prompt = np.array([len(ids) for ids in token_ids_list])
        rows_per_prompt = tokens_per_prompt * batch.num_layers
        sequence_id = np.repeat(np.array(sequence_ids, dtype=object), rows_per_prompt)
        token_id = np.repeat(np.array([t for ids in token_ids_list for t in ids], dtype=np.int32),
                             batch.num_layers)
        token_str = np.repeat(np.array([t for strs in token_strs_list for t in strs], dtype=object),
                              batch.num_layers)

        def list_column(matrix: np.ndarray, value_type: pa.DataType) -> pa.ListArray:
            rows, width = matrix.shape
            offsets = pa.array(np.arange(rows + 1, dtype=np.int32) * width)
            return pa.ListArray.from_arrays(offsets, pa.array(matrix.reshape(-1), type=value_type))

        return pa.Table.from_arrays(
            [
                pa.array(sequence_id, type=pa.string()),
                pa.array(token_id, type=pa.int32()),
                pa.array(token_str, type=pa.string()),
                pa.array(batch.token_position.astype(np.int32), type=pa.int32()),
                pa.array(batch.layer_index.astype(np.int32), type=pa.int32()),
                list_column(batch.expert_probs.astype(np.float32), pa.float32()),
                list_column(batch.selected_experts.astype(np.int16), pa.int16()),
                list_column(batch.selected_probs.astype(np.float32), pa.float32()),
                pa.array(np.full(num_rows, dataset_name, dtype=object), type=pa.string()),
            ],
            schema=ROUTING_SCHEMA,
        )

    def _convert_to_parquet_rows(
        self,
        routing_data_list: List,
        dataset_name: str,
    ) -> List[Dict[str, Any]]:
        """Convert PromptRoutingData to parquet schema rows."""
        rows = []

        for prompt_data in routing_data_list:
            for token_routing in prompt_data.token_routing:
                for layer_data in token_routing.layer_data:
                    row = {
                        "sequence_id": prompt_data.sequence_id,
                        "token_id": token_routing.token_id,
                        "token_str": token_routing.token_str,
                        "token_position": token_routing.token_position,
                        "layer_index": layer_data.get("layer_index", -1),
                        "expert_probs": layer_data.get("expert_probs", []),
                        "selected_experts": layer_data.get("selected_experts", []),
                        "selected_probs": layer_data.get("selected_probs", []),
                        "dataset_source": dataset_name,
                    }

                    if not self._validate_row(row):
                        raise ValueError(f"Invalid routing row: {row}")
                    rows.append(row)

        return rows

    def _validate_row(self, row: Dict[str, Any]) -> bool:
        """Validate that a parquet row has no NaN/inf and required fields."""
        required_fields = [
            "sequence_id", "token_id", "token_str", "token_position",
            "layer_index", "expert_probs", "selected_experts", "selected_probs",
            "dataset_source"
        ]

        # Check required fields
        if not all(field in row for field in required_fields):
            return False

        # Check for NaN/inf in probabilities
        if row["expert_probs"]:
            if not all(isinstance(p, (int, float)) and not (p != p or p == float('inf') or p == float('-inf')) for p in row["expert_probs"]):
                return False

        if row["selected_probs"]:
            if not all(isinstance(p, (int, float)) and not (p != p or p == float('inf') or p == float('-inf')) for p in row["selected_probs"]):
                return False

        # One probability per selected expert
        if len(row["selected_probs"]) != len(row["selected_experts"]):
            return False

        # Expert count and top-k come from the data, not a model constant, but
        # must not change within a run
        widths = (len(row["expert_probs"]), len(row["selected_experts"]))
        if self._routing_widths is None:
            self._routing_widths = widths
        elif widths != self._routing_widths:
            return False

        return True

    def run_collection(self) -> PipelineStats:
        """
        Execute Phase 1 collection (#109).

        1. One full pass over each dataset, written to output_dir/full/.
        2. A stratified DETERMINISM_SUBSET_SIZE-prompt sample of each dataset,
           run in num_runs randomized orderings, written to
           output_dir/determinism/ for Phase 2's determinism check (#29).
        """
        # Before loading anything: the entry point must have set Triton's settings
        # before torch was imported (#133)
        require_run_settings()

        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1 FULL PIPELINE EXECUTION")
        logger.info("=" * 60)

        # Router hooks are removed whether the collection finishes or fails partway,
        # so a pipeline kept in a notebook never holds hooks on the model (#59 review)
        try:
            self._collect()
        except BaseException as error:
            self._remove_hooks(quietly=True)  # never let a cleanup error hide the original one
            self._close_manifest("failed", error=f"{type(error).__name__}: {error}", quietly=True)
            raise
        # Close the manifest first: if removing the hooks fails, the data is already
        # complete, and the manifest mustn't be left saying "running" (#160 review)
        self._close_manifest("finished" if self.stats.validation_passed else "failed")
        self._remove_hooks()

        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Full passes completed: {self.stats.full_passes_completed}/2")
        logger.info(f"Determinism orderings completed: {self.stats.runs_completed}/{self.num_runs}")
        logger.info(f"Same-batch repeats completed: {self.stats.repeats_completed}/1")
        logger.info(f"Prompts processed: {self.stats.total_prompts_processed}")
        logger.info(f"Routing events captured: {self.stats.total_routing_events}")
        logger.info(f"Errors: {len(self.stats.errors)}")

        if self.stats.errors:
            logger.error("Errors encountered:")
            for error in self.stats.errors:
                logger.error(f"  - {error}")
        else:
            logger.info("✅ All runs completed successfully")

        return self.stats

    def _remove_hooks(self, quietly: bool = False) -> None:
        """Remove the router hooks, if any were attached; with quietly, log a failure instead of raising."""
        if self.capture is None:
            return
        try:
            self.capture.cleanup()
        except Exception:
            if not quietly:
                raise
            logger.error("Removing the router hooks failed", exc_info=True)

    def _start_manifest(self) -> None:
        """Write manifest.json before any data: what this collection runs with (#134)."""
        dtype = getattr(self.model, "dtype", None)
        self.manifest = {
            "manifest_version": 1,
            "status": "running",
            "model": self.model_name,
            "precision": str(dtype).replace("torch.", "") if dtype is not None else None,
            "batch_size": self.batch_size,
            "num_orderings": self.num_runs,
            "prompt_limit": self.subset_size,  # None: every prompt
            "seeds": {"orderings": RUN_SEEDS[:self.num_runs], "determinism_subset": DETERMINISM_SUBSET_SEED},
            "determinism_subset_size": DETERMINISM_SUBSET_SIZE,
            "same_batch_repeat": {"ordering": 0, "seed": RUN_SEEDS[0]},
            "run_settings": require_run_settings(),
            "software": software_versions(),
            "gpu": gpu_description(),
            "code": {**code_state(), "ref": self.ref},
            "started_utc": utc_now(),
        }
        write_manifest(self.output_dir, self.manifest)

    def _close_manifest(self, status: str, error: Optional[str] = None, quietly: bool = False) -> None:
        """Add the results and the final status. With quietly, log a failure instead of raising."""
        if self.manifest is None:
            return  # failed before the manifest was written; there's no data either
        self.manifest.update({
            "status": status,
            "finished_utc": utc_now(),
            "results": {
                "prompt_passes": self.stats.total_prompts_processed,
                "routing_rows": self.stats.total_routing_events,
                "full_passes_completed": self.stats.full_passes_completed,
                "orderings_completed": self.stats.runs_completed,
                "repeats_completed": self.stats.repeats_completed,
                "collection_valid": self.stats.validation_passed,
                "errors": list(self.stats.errors),
                "timings_seconds": {stage: round(s, 1) for stage, s in self.stats.timings.items()},
            },
        })
        if error is not None:
            self.manifest["error"] = error
        try:
            write_manifest(self.output_dir, self.manifest)
        except Exception:
            if not quietly:
                raise
            logger.error("Writing the failed run's manifest failed", exc_info=True)

    def _collect(self) -> None:
        """Load the model and datasets, then run the full passes, the determinism orderings
        and the same-batch repeat."""
        self.load_model()
        self._start_manifest()
        datasets = dict(zip(DATASETS, self.load_datasets()))

        for dataset_name, prompts in datasets.items():
            if self._run_pass(
                run_id=0,
                seed=RUN_SEEDS[0],
                prompts=prompts,
                dataset_name=dataset_name,
                output_path=self.output_dir / "full" / f"{dataset_name}.parquet",
                label=f"Full pass: {dataset_name} ({len(prompts)} prompts)",
            ):
                self.stats.full_passes_completed += 1

        subsets = {name: determinism_subset(prompts) for name, prompts in datasets.items()}
        for run_id in range(self.num_runs):
            succeeded = [
                self._run_pass(
                    run_id=run_id,
                    seed=RUN_SEEDS[run_id],
                    prompts=subset,
                    dataset_name=dataset_name,
                    output_path=self.output_dir / "determinism" / f"run_{run_id}_{dataset_name}.parquet",
                    label=f"Determinism ordering {run_id + 1}/{self.num_runs}: {dataset_name}",
                )
                for dataset_name, subset in subsets.items()
            ]
            if all(succeeded):
                self.stats.runs_completed += 1

        # Same-batch repeat (#134): ordering 0 again, with its seed and prompts, so its
        # batches are identical; the same-batch check requires bitwise-identical routing
        repeated = [
            self._run_pass(
                run_id=0,
                seed=RUN_SEEDS[0],
                prompts=subset,
                dataset_name=dataset_name,
                output_path=self.output_dir / "determinism" / f"repeat_run_0_{dataset_name}.parquet",
                label=f"Same-batch repeat of ordering 1: {dataset_name}",
            )
            for dataset_name, subset in subsets.items()
        ]
        if all(repeated):
            self.stats.repeats_completed += 1

        # Final validation
        self._validate_pipeline_completion()

    def _run_pass(self, **pass_args) -> bool:
        """Run one pass, add its counts to the stats, and report whether it succeeded."""
        errors_before = len(self.stats.errors)
        prompts, events = self.run_single_pass(**pass_args)
        self.stats.total_prompts_processed += prompts
        self.stats.total_routing_events += events

        # Clear GPU cache between passes to prevent OOM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return len(self.stats.errors) == errors_before

    def _validate_pipeline_completion(self) -> bool:
        """Validate that pipeline completed all required tasks."""
        if self.stats.full_passes_completed < 2:
            logger.error(f"Full passes completed: {self.stats.full_passes_completed}/2")
            self.stats.validation_passed = False
            return False

        if self.stats.runs_completed < self.num_runs:
            logger.error(f"Not all runs completed: {self.stats.runs_completed}/{self.num_runs}")
            self.stats.validation_passed = False
            return False

        if self.stats.repeats_completed < 1:
            logger.error("The same-batch repeat of ordering 0 didn't complete")
            self.stats.validation_passed = False
            return False

        if self.stats.total_routing_events == 0:
            logger.error("No routing events captured")
            self.stats.validation_passed = False
            return False

        if len(self.stats.errors) > 0:
            logger.error(f"{len(self.stats.errors)} errors occurred")
            self.stats.validation_passed = False
            return False

        logger.info("✅ Pipeline validation passed")
        self.stats.validation_passed = True
        return True


def run_full_pipeline(
    model_name: str = "qwen1.5-moe-a2.7b",
    num_runs: int = 5,
    subset_size: int = 100,
    output_dir: Path = Path("data/phase_1_collection"),
    ref: Optional[str] = None,
) -> PipelineStats:
    """
    Execute full Phase 1 data collection pipeline.

    Args:
        model_name: Model for collection
        num_runs: Number of randomized runs
        subset_size: Limit prompts per dataset (for testing)
        output_dir: Output directory for parquet files and manifest.json
        ref: The branch, tag or commit collected from, recorded in the manifest

    Returns:
        PipelineStats with execution results
    """
    pipeline = FullPipeline(
        model_name=model_name,
        num_runs=num_runs,
        subset_size=subset_size,
        output_dir=output_dir,
        ref=ref,
    )
    return pipeline.run_collection()
