#!/usr/bin/env python3
"""
Determinism and consistency validation (Issue #8).

Implements the check decided in phase_1/docs/determinism_check.md (#128):

- Same-batch check: an identical batch run twice must give bitwise-identical
  routing. Needs a repeated ordering (repeat_run_0_<dataset>.parquet); without
  one the check reports "not run", never "passed".
- Near-tie check across batch orders: ordering 0 is compared with each other
  ordering. A decision has changed when the router selected a different set of
  experts. A change is a root change when nothing changed at a lower layer on
  the same or an earlier token of the same sequence; every other change is a
  knock-on. Each root change's gap (the k-th minus the (k+1)-th expert's
  probability, the smaller of the two orderings') is compared with the model's
  near-tie window. Root changes outside it are warnings to investigate, not
  failures; knock-ons are reported, never judged. The counts are also split by
  dataset, token position and layer (#142).
- The window is computed from a pilot run (compute_window), never chosen.
- The model comes from the collection's manifest.json (#134). validate_all()
  refuses a collection without one, a run that didn't finish, and a window
  record for a different model.
- Data quality: no NaN/inf, probabilities sum to 1.0, valid indices.
- Expert activation: frequency per layer (from full/ when present).

Runs are compared on (sequence_id, token_position, layer_index) with a
vectorised join; missing or duplicated rows are problems that fail the check.
"""

import json
import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from run_manifest import ManifestError, read_manifest, require_finished_manifest

logger = logging.getLogger(__name__)

KEY_COLUMNS = ["sequence_id", "token_position", "layer_index"]
ORDERING_FILE = re.compile(r"^run_(\d+)_(\w+)\.parquet$")
REPEAT_FILE = re.compile(r"^repeat_run_0_(\w+)\.parquet$")
COMPARISON = "ordering 0 against each other ordering"

# The near-tie breakdowns' position buckets (#142): the ones #114 published, but with
# no upper edge on the last, so late positions are counted.
POSITION_EDGES = [-1, 0, 4, 16, 64, np.inf]
POSITION_BUCKETS = ["0", "1-4", "5-16", "17-64", "65+"]

# Project-wide constants for computing a model's near-tie window
# (phase_1/docs/determinism_check.md): a 1% target rate and a 3x margin.
TARGET_RATE = 0.01
MARGIN = 3.0


class InsufficientPilotError(ValueError):
    """The pilot has too few root changes to compute a window."""


def required_root_changes(target_rate: float) -> int:
    """Root changes a pilot needs so that a new one exceeds the pilot's largest
    with probability about 1/(n+1) <= target_rate: n >= 1/target_rate - 1."""
    return math.ceil(1 / target_rate) - 1


def _json_builtin(value: Any) -> Any:
    """Convert numpy values the json module can't serialise (#63)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_keys(value: Any) -> Any:
    """Recursively make dict keys JSON-safe (numpy integer keys become ints)."""
    if isinstance(value, dict):
        return {(k.item() if isinstance(k, np.generic) else k): _json_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_keys(v) for v in value]
    return value


# ---------- results ----------

@dataclass
class SameBatchCheckResult:
    """An identical batch run twice must give bitwise-identical routing."""
    status: str = "not_run"  # "passed", "failed" or "not_run"
    reason: str = ""
    compared_rows: int = 0
    differing_rows: int = 0
    problems: List[str] = field(default_factory=list)


@dataclass
class NearTieCheckResult:
    """Cross-batch changes, with root changes checked against the near-tie window."""
    status: str = "not_run"  # "ran", "failed" (a data problem) or "not_run"
    reason: str = ""
    window: Optional[float] = None
    comparison: str = COMPARISON
    compared_decisions: int = 0
    changed_decisions: int = 0
    root_changes: int = 0
    knock_ons: int = 0
    largest_root_gap: Optional[float] = None
    outside_window: List[Dict[str, Any]] = field(default_factory=list)  # warnings, not failures
    problems: List[str] = field(default_factory=list)
    # The counts above split three ways (#142), whatever the status: see _breakdown.
    # Empty if no decisions could be compared.
    by_dataset: List[Dict[str, Any]] = field(default_factory=list)
    by_position: List[Dict[str, Any]] = field(default_factory=list)
    by_layer: List[Dict[str, Any]] = field(default_factory=list)
    root_gaps: Dict[str, Any] = field(default_factory=dict)  # exact_ties, p50, p90, p99; {} without roots


@dataclass
class CollectionCheckResult:
    """Every dataset the collection ran has its full pass and all its orderings."""
    status: str = "not_run"  # "passed", "failed" or "not_run"
    reason: str = ""
    datasets: List[str] = field(default_factory=list)
    orderings: Optional[int] = None
    problems: List[str] = field(default_factory=list)


@dataclass
class DataQualityCheckResult:
    """Result of data quality validation."""
    passed: bool = False
    total_rows: int = 0
    nan_count: int = 0
    inf_count: int = 0
    invalid_prob_sums: int = 0
    invalid_indices: int = 0
    row_problems: List[str] = field(default_factory=list)  # missing or duplicate rows in full/
    notes: List[str] = field(default_factory=list)


@dataclass
class ExpertActivationStats:
    """Statistics for expert activation frequency."""
    layer_index: int
    total_activations: int = 0
    per_expert_count: Dict[int, int] = field(default_factory=dict)
    activation_frequency: Dict[int, float] = field(default_factory=dict)
    mean_activation: float = 0.0
    std_activation: float = 0.0


@dataclass
class ValidationReport:
    """Complete validation report."""
    model: str
    datasets: List[str]  # exactly the datasets the caller says were collected (#142)
    collection: CollectionCheckResult = field(default_factory=CollectionCheckResult)
    same_batch: SameBatchCheckResult = field(default_factory=SameBatchCheckResult)
    near_tie: NearTieCheckResult = field(default_factory=NearTieCheckResult)
    data_quality: DataQualityCheckResult = field(default_factory=DataQualityCheckResult)
    expert_stats: List[ExpertActivationStats] = field(default_factory=list)
    status: str = "failed"  # "passed", "incomplete" (a check couldn't run) or "failed"
    overall_passed: bool = False
    summary: str = ""


# ---------- reading runs ----------

def _list_lengths(column: pa.ChunkedArray) -> np.ndarray:
    lengths = pc.fill_null(pc.list_value_length(column), 0)
    return lengths.to_numpy().astype(np.int64)


def _list_values(column: pa.ChunkedArray) -> np.ndarray:
    return column.combine_chunks().flatten().to_numpy(zero_copy_only=False)


def _list_matrix(table: pa.Table, column: str) -> np.ndarray:
    """[rows, width] array from a list column whose rows all have one length."""
    lengths = _list_lengths(table.column(column))
    if len(lengths) and (lengths != lengths[0]).any():
        raise ValueError(f"{column} rows have different lengths")
    width = int(lengths[0]) if len(lengths) else 0
    return _list_values(table.column(column)).reshape(len(lengths), width)


def _topk_boundary_gap(probs: np.ndarray, k: int) -> np.ndarray:
    """Per row: probability of the k-th expert minus the (k+1)-th."""
    if probs.shape[1] <= k:
        return np.full(len(probs), np.inf)
    ranked = -np.sort(-probs, axis=1)
    return ranked[:, k - 1] - ranked[:, k]


def _load_run(path: Path):
    """Keys (with a row number), expert_probs and selected_experts of one run."""
    table = pq.read_table(path, columns=KEY_COLUMNS + ["expert_probs", "selected_experts"])
    keys = table.select(KEY_COLUMNS).to_pandas()
    keys["row"] = np.arange(len(keys))
    return keys, _list_matrix(table, "expert_probs"), _list_matrix(table, "selected_experts")


def _align(path_a: Path, path_b: Path, problems: List[str]):
    """Rows of two runs matched on their keys. Missing or duplicate rows are problems."""
    keys_a, probs_a, sel_a = _load_run(path_a)
    keys_b, probs_b, sel_b = _load_run(path_b)
    for keys, path in ((keys_a, path_a), (keys_b, path_b)):
        if keys.duplicated(KEY_COLUMNS).any():
            problems.append(f"{path.name}: duplicate (sequence_id, position, layer) rows")
    if probs_a.shape[1] != probs_b.shape[1] or sel_a.shape[1] != sel_b.shape[1]:
        problems.append(f"{path_b.name}: row widths differ from {path_a.name}")
        return None
    merged = keys_a.merge(keys_b, on=KEY_COLUMNS, how="outer", suffixes=("_a", "_b"), indicator=True)
    both = merged["_merge"] == "both"
    missing = int((~both).sum())
    if missing:
        problems.append(f"{path_b.name}: {missing} rows not in both {path_a.name} and {path_b.name}")
    merged = merged[both]
    ia = merged["row_a"].to_numpy(dtype=np.int64)
    ib = merged["row_b"].to_numpy(dtype=np.int64)
    keys = merged[KEY_COLUMNS].reset_index(drop=True)
    return keys, probs_a[ia], probs_b[ib], sel_a[ia], sel_b[ib]


def _mark_roots(changes: pd.DataFrame) -> pd.Series:
    """True for root changes: no change at a lower layer on the same or an earlier
    token of the same sequence. Otherwise the change is a knock-on."""
    if changes.empty:
        return pd.Series([], dtype=bool, index=changes.index)
    per_layer = (changes.groupby(["sequence_id", "layer_index"], sort=True)["token_position"]
                 .min().rename("first_position").reset_index())
    # Earliest changed position at any strictly lower layer of the same sequence.
    per_layer["earliest_below"] = (per_layer.groupby("sequence_id")["first_position"]
                                   .transform(lambda s: s.cummin().shift(1)))
    below = changes.merge(per_layer[["sequence_id", "layer_index", "earliest_below"]],
                          on=["sequence_id", "layer_index"], how="left")["earliest_below"].to_numpy()
    positions = changes["token_position"].to_numpy()
    return pd.Series(np.isnan(below) | (positions < below), index=changes.index)


@dataclass
class OrderingComparison:
    """The changed decisions between two orderings, each with its gap and root flag."""
    changes: pd.DataFrame
    compared: int
    k: int
    problems: List[str]
    decisions: pd.DataFrame  # every compared decision's key, with changed and is_root flags


def compare_orderings(path_a: Path, path_b: Path) -> OrderingComparison:
    """Compare two orderings of the same prompts.

    A decision has changed when the router selected a different set of experts
    (from selected_experts, so an exact tie shows which way it went). Its gap is
    the k-th minus the (k+1)-th expert's probability, the smaller of the two
    orderings' gaps, where k is the number of experts selected per token."""
    problems: List[str] = []
    aligned = _align(Path(path_a), Path(path_b), problems)
    if aligned is None:
        # Typed columns, so filtering on is_root still works on no rows (#60 review, point 6)
        empty = pd.DataFrame({"sequence_id": pd.Series(dtype=object),
                              "token_position": pd.Series(dtype=np.int64),
                              "layer_index": pd.Series(dtype=np.int64),
                              "gap": pd.Series(dtype=np.float64),
                              "is_root": pd.Series(dtype=bool)})
        return OrderingComparison(empty, 0, 0, problems, empty.assign(changed=False))
    keys, probs_a, probs_b, sel_a, sel_b = aligned
    k = sel_a.shape[1]
    changed = (np.sort(sel_a, axis=1) != np.sort(sel_b, axis=1)).any(axis=1)
    gap = np.minimum(_topk_boundary_gap(probs_a.astype(np.float64), k),
                     _topk_boundary_gap(probs_b.astype(np.float64), k))
    changes = keys[changed].assign(gap=gap[changed]).reset_index(drop=True)
    changes["is_root"] = _mark_roots(changes)
    decisions = keys.assign(changed=changed, is_root=False)
    decisions.loc[changed, "is_root"] = changes["is_root"].to_numpy()
    return OrderingComparison(changes, len(keys), k, problems, decisions)


def _breakdown(decisions: pd.DataFrame, by: str) -> List[Dict[str, Any]]:
    """One record per group: its counts, and each as a share of the decisions compared
    in that group. A category with nothing compared is listed, with shares of None:
    0 would say nothing changed there."""
    records = []
    for name, rows in decisions.groupby(by, observed=False):
        compared, changed, roots = len(rows), int(rows["changed"].sum()), int(rows["is_root"].sum())
        counts = {"changed_decisions": changed, "root_changes": roots, "knock_ons": changed - roots}
        shares = {f"{count}_share": n / compared if compared else None for count, n in counts.items()}
        records.append({by: name, "compared_decisions": compared, **counts, **shares})
    return records


def _breakdown_lines(nt: NearTieCheckResult) -> List[str]:
    """The change statistics as text: totals first, then each breakdown."""
    lines = ["", f"Where routing changed ({nt.comparison})"]
    if nt.status == "failed":
        lines.append("NOT RELIABLE: the near-tie check failed (see its problems above).")
    if nt.root_gaps:
        gaps = nt.root_gaps
        lines.append(f"Root-change gaps: {gaps['exact_ties']:,} of {nt.root_changes:,} are exact ties; p50 {gaps['p50']:.6f}, "
                     f"p90 {gaps['p90']:.6f}, p99 {gaps['p99']:.6f}, largest {nt.largest_root_gap:.6f}")
    lines += ["Each % is of the decisions compared in that row. A knock-on is a change that an earlier one could",
              "explain, so a change at a later position or deeper layer is less likely to count as a root change.",
              f"{'':<16}{'compared':>10}{'changed':>18}{'root changes':>18}{'knock-ons':>18}"]
    rows = [("all", vars(nt))]  # the totals have the same names as a group's counts
    rows += [(r["dataset"], r) for r in nt.by_dataset]
    rows += [(f"position {r['position_bucket']}", r) for r in nt.by_position]
    rows += [(f"layer {r['layer_index']}", r) for r in nt.by_layer]
    for name, r in rows:
        compared = r["compared_decisions"]
        lines.append(f"{name:<16}{compared:>10,}" + "".join(
            f"{r[count]:>10,}" + (f"{r[count] / compared:>8.2%}" if compared else f"{'n/a':>8}")
            for count in ("changed_decisions", "root_changes", "knock_ons")))
    return lines


def _orderings(folder: Path) -> Dict[str, List[Path]]:
    """Each dataset's ordering files, ordering 0 first. Uses determinism/ if present."""
    folder = Path(folder)
    if (folder / "determinism").is_dir():
        folder = folder / "determinism"
    found: Dict[str, List[tuple]] = {}
    for path in folder.glob("*.parquet"):
        m = ORDERING_FILE.match(path.name)
        if m:
            found.setdefault(m.group(2), []).append((int(m.group(1)), path))
    return {ds: [p for _, p in sorted(runs)] for ds, runs in sorted(found.items())}


def _full_pass_row_problems(path: Path) -> List[str]:
    """Missing or duplicate rows in a full pass (#60 review, point 4): each
    (sequence_id, token_position, layer_index) once, every token at every layer
    the file has, and each sequence's positions running 0, 1, 2 ... with no gap."""
    keys = pq.read_table(path, columns=KEY_COLUMNS).to_pandas()
    where = f"{path.parent.name}/{path.name}"
    problems = []
    duplicates = int(keys.duplicated(KEY_COLUMNS).sum())
    if duplicates:
        problems.append(f"{where}: {duplicates} duplicate (sequence_id, position, layer) rows")
    keys = keys.drop_duplicates(KEY_COLUMNS)
    layers = keys["layer_index"].nunique()
    per_token = keys.groupby(["sequence_id", "token_position"]).size()
    short = int((per_token < layers).sum())
    if short:
        problems.append(f"{where}: {short} tokens are missing at least one of the {layers} layers")
    positions = keys.groupby("sequence_id")["token_position"].agg(["nunique", "min", "max"])
    gaps = int(((positions["min"] != 0) | (positions["max"] + 1 != positions["nunique"])).sum())
    if gaps:
        problems.append(f"{where}: {gaps} sequences have gaps in their token positions")
    return problems


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_window(pilot_dir: Path, target_rate: float = TARGET_RATE, margin: float = MARGIN,
                   model: Optional[str] = None) -> Dict[str, Any]:
    """The near-tie window for a model, from a pilot run with the real collection's settings.

    Window = margin x the largest root-change gap, comparing ordering 0 with each
    other ordering. Refuses a pilot with fewer than required_root_changes(target_rate)
    root changes. Returns the record to save with the model's settings.

    The model comes from the pilot's manifest.json (#134). A pilot from before
    manifests has none, and then the model must be named; it is never assumed."""
    pilot_dir = Path(pilot_dir)
    model = _pilot_model(pilot_dir, model)
    runs = _orderings(pilot_dir)
    if not runs:
        raise InsufficientPilotError(f"{pilot_dir}: no run_<n>_<dataset>.parquet orderings")
    gaps, k, files = [], None, []
    for dataset, paths in runs.items():
        if len(paths) < 2:
            raise InsufficientPilotError(f"{dataset}: {len(paths)} ordering; at least 2 are needed")
        for other in paths[1:]:
            result = compare_orderings(paths[0], other)
            if result.problems:
                raise ValueError(f"pilot data problems: {result.problems}")
            k = result.k
            gaps.extend(result.changes.loc[result.changes.is_root, "gap"].tolist())
        files.extend(paths)
    required = required_root_changes(target_rate)
    if len(gaps) < required:
        raise InsufficientPilotError(
            f"{pilot_dir}: {len(gaps)} root changes; at least {required} are needed for a "
            f"{target_rate:.0%} target rate. Add pilot prompts or orderings.")
    largest = float(max(gaps))
    return {
        "model": model,
        "experts_per_token": k,
        "window": margin * largest,
        "largest_root_gap": largest,
        "root_changes": len(gaps),
        "required_root_changes": required,
        "target_rate": target_rate,
        "margin": margin,
        "comparison": COMPARISON,
        "pilot": pilot_dir.name,
        "pilot_files": [{"file": p.name, "sha256": _fingerprint(p)} for p in files],
    }


def _pilot_model(pilot_dir: Path, model: Optional[str]) -> str:
    """The pilot's model: from its manifest, which a named model must agree with."""
    if read_manifest(pilot_dir) is None:
        if not model:
            raise ManifestError(
                f"{pilot_dir} has no manifest.json, so name the model the pilot ran: "
                "compute_window(pilot_dir, model=...)")
        return model
    recorded = require_finished_manifest(pilot_dir)["model"]
    if model and model != recorded:
        raise ManifestError(f"The pilot's manifest says {recorded!r}, not {model!r}")
    return recorded


# ---------- the validator ----------

class DeterminismValidator:
    """Validate determinism and consistency of routing data."""

    def __init__(self, parquet_dir: Path, window: Union[None, Dict[str, Any], Path, str] = None,
                 repeat_sets: Optional[Sequence[str]] = None,
                 datasets: Optional[Sequence[str]] = None, orderings: Optional[int] = None):
        """
        Args:
            parquet_dir: A collection output directory (with full/ and determinism/
                subdirectories) or a flat directory of run files.
            window: The model's near-tie window record (a dict, or a JSON file
                written from compute_window). Without one, the near-tie check
                reports "not run".
            repeat_sets: The prompt sets the collection repeated for the
                same-batch check (each repeat_run_0_<set>.parquet). The check
                is on the model and hardware, so one small fixed set is enough;
                it is not needed per dataset. Each named set must be present
                and non-empty. Without names, every repeat found is checked.
            datasets, orderings: What the collection ran: the dataset names and
                the number of orderings of each. Each dataset needs a non-empty
                full/<dataset>.parquet and run_0 ... run_<orderings-1> files
                that aren't empty. Without both, the report can't pass.
        """
        self.parquet_dir = Path(parquet_dir)
        self.parquet_files = sorted(self.parquet_dir.rglob("*.parquet"))
        if isinstance(window, (str, Path)):
            window = json.loads(Path(window).read_text())
        self.window = window
        self.manifest: Optional[Dict[str, Any]] = None
        self.repeat_sets = list(repeat_sets) if repeat_sets is not None else None
        self.datasets = list(datasets) if datasets is not None else None
        self.orderings = orderings
        logger.info(f"Found {len(self.parquet_files)} parquet files")

    def _files_in(self, subdir: str) -> List[Path]:
        """Files in the named subdirectory if there are any, else all files."""
        return [f for f in self.parquet_files if f.parent.name == subdir] or self.parquet_files

    def validate_all(self) -> ValidationReport:
        """Run all validation checks on a finished collection.

        Refuses (ManifestError) a collection with no manifest.json, one whose run
        didn't finish, or a window record for a different model than the
        manifest's: the wrong window would make the near-tie check meaningless (#134).
        """
        logger.info("=" * 60)
        logger.info("DETERMINISM & CONSISTENCY VALIDATION")
        logger.info("=" * 60)

        self.manifest = require_finished_manifest(self.parquet_dir)
        model = self.manifest["model"]
        if self.window:
            window_model = self.window.get("model")
            if not window_model:
                raise ManifestError("The window record names no model, so it can't be checked against "
                                    f"the collection's ({model!r})")
            if window_model != model:
                raise ManifestError(f"The window record is for {window_model!r}, but this collection "
                                    f"ran {model!r} (from its manifest.json)")

        report = ValidationReport(model=model, datasets=list(self.datasets or []))
        report.collection = self.check_collection()
        report.data_quality = self.check_data_quality()
        if report.data_quality.passed:
            report.same_batch = self.check_same_batch()
            report.near_tie = self.check_near_tie()
            report.expert_stats = self.analyze_expert_activation()

        checks = (report.collection, report.same_batch, report.near_tie)
        failed = not report.data_quality.passed or any(c.status == "failed" for c in checks)
        not_run = any(c.status == "not_run" for c in checks)
        report.status = "failed" if failed else ("incomplete" if not_run else "passed")
        report.overall_passed = report.status == "passed"
        report.summary = self._generate_summary(report)
        return report

    def check_collection(self) -> CollectionCheckResult:
        """Every named dataset has a non-empty full pass and every ordering (#60 review, point 3).

        Dataset names and the ordering count come from the caller, so nothing
        here is specific to a dataset. Without them the check reports "not run"."""
        result = CollectionCheckResult(datasets=list(self.datasets or []), orderings=self.orderings)
        if not self.datasets or not self.orderings:
            result.reason = "the datasets collected and the number of orderings weren't given"
            logger.warning(f"Collection check NOT RUN: {result.reason}")
            return result
        # The caller's count must match the run's, or deleted orderings could pass (#160 review)
        recorded = (self.manifest or {}).get("num_orderings")
        if recorded is not None and recorded != self.orderings:
            result.problems.append(f"the collection ran {recorded} orderings (manifest.json), "
                                   f"but {self.orderings} were given to check")
        full = self.parquet_dir / "full"
        determinism = self.parquet_dir / "determinism"
        if not full.is_dir():
            result.problems.append("full/ is missing")
        if not determinism.is_dir():
            result.problems.append("determinism/ is missing")
        for dataset in self.datasets:
            expected = [full / f"{dataset}.parquet"] if full.is_dir() else []
            if determinism.is_dir():
                expected += [determinism / f"run_{i}_{dataset}.parquet" for i in range(self.orderings)]
            for path in expected:
                where = f"{path.parent.name}/{path.name}"
                if not path.exists():
                    result.problems.append(f"{where} is missing")
                    continue
                try:
                    rows = pq.ParquetFile(path).metadata.num_rows
                except (pa.ArrowInvalid, OSError) as e:
                    # A cut-off file must fail the report, not crash before one is saved (#134)
                    result.problems.append(f"{where} can't be read: {e}")
                    continue
                if rows == 0:
                    result.problems.append(f"{where} has no rows")
        result.status = "failed" if result.problems else "passed"
        log = logger.info if result.status == "passed" else logger.error
        log(f"Collection check {result.status.upper()}: {result.problems}")
        return result

    def check_data_quality(self) -> DataQualityCheckResult:
        """Validate data quality: no NaN/inf, valid probabilities and indices."""
        logger.info("Checking data quality...")

        result = DataQualityCheckResult()

        for parquet_file in self.parquet_files:
            try:
                table = pq.read_table(parquet_file, columns=["expert_probs", "selected_experts"])
                prob_lengths = _list_lengths(table.column("expert_probs"))
                probs = _list_values(table.column("expert_probs")).astype(np.float64)
                result.total_rows += len(prob_lengths)

                result.nan_count += int(np.isnan(probs).sum())
                result.inf_count += int(np.isinf(probs).sum())

                # Every row's probabilities must sum to 1.0 within 0.01. The router's
                # softmax never gives an empty or all-zero row, so those fail too
                # (#60 review, point 5). Rows with NaN are counted under nan_count.
                nonempty = prob_lengths > 0
                sums = np.zeros(len(prob_lengths))
                if probs.size:
                    offsets = np.concatenate([[0], np.cumsum(prob_lengths)[:-1]])
                    sums[nonempty] = np.add.reduceat(probs, offsets[nonempty])
                with np.errstate(invalid="ignore"):
                    bad_sum = ~np.isnan(sums) & ~((sums >= 0.99) & (sums <= 1.01))
                result.invalid_prob_sums += int(bad_sum.sum())

                # Selected experts must index into that row's expert_probs; a row
                # with no probabilities has no valid index
                selected_lengths = _list_lengths(table.column("selected_experts"))
                selected = _list_values(table.column("selected_experts")).astype(np.int64)
                num_experts = np.repeat(prob_lengths, selected_lengths)
                result.invalid_indices += int(((selected < 0) | (selected >= num_experts)).sum())

                if parquet_file.parent.name == "full":
                    result.row_problems.extend(_full_pass_row_problems(parquet_file))

            except Exception as e:
                logger.error(f"Error reading {parquet_file}: {e}")
                result.notes.append(f"Error reading {parquet_file}: {e}")

        # Determine pass/fail
        result.passed = (
            result.nan_count == 0 and
            result.inf_count == 0 and
            result.invalid_prob_sums == 0 and
            result.invalid_indices == 0 and
            not result.row_problems and
            len(result.notes) == 0
        )

        if result.passed:
            logger.info(f"✅ Data quality check PASSED ({result.total_rows} rows)")
        else:
            logger.error(f"❌ Data quality check FAILED:")
            logger.error(f"   NaN values: {result.nan_count}")
            logger.error(f"   Inf values: {result.inf_count}")
            logger.error(f"   Invalid prob sums: {result.invalid_prob_sums}")
            logger.error(f"   Invalid indices: {result.invalid_indices}")
            logger.error(f"   Row problems: {result.row_problems}")

        return result

    def check_same_batch(self) -> SameBatchCheckResult:
        """Ordering 0 run twice with an identical batch must match bitwise.

        The repeat tests the model and hardware, not a dataset, so it is run on a
        small fixed prompt set (SYSTEM_DESIGN.md, validation step 1). Each named
        repeat set must be present, non-empty and identical (#60 review, point 2)."""
        result = SameBatchCheckResult()
        runs = _orderings(self.parquet_dir)
        folder = self.parquet_dir / "determinism" if (self.parquet_dir / "determinism").is_dir() else self.parquet_dir
        repeats = {REPEAT_FILE.match(p.name).group(1): p for p in folder.glob("*.parquet")
                   if REPEAT_FILE.match(p.name)}
        if self.repeat_sets is not None:
            for name in self.repeat_sets:
                if name not in repeats:
                    result.problems.append(f"repeat_run_0_{name}.parquet: the named repeat set is missing")
            repeats = {name: path for name, path in repeats.items() if name in self.repeat_sets}
            if not self.repeat_sets:
                result.problems.append("repeat_sets names no repeat set")
        if not repeats and not result.problems:
            result.reason = ("no repeated ordering (repeat_run_0_<set>.parquet) in the collection, "
                             "so identical batches couldn't be compared")
            logger.warning(f"Same-batch check NOT RUN: {result.reason}")
            return result
        for dataset, repeat in sorted(repeats.items()):
            if dataset not in runs:
                result.problems.append(f"{repeat.name}: no run_0_{dataset}.parquet to compare with")
                continue
            aligned = _align(runs[dataset][0], repeat, result.problems)
            if aligned is None:
                continue
            _, probs_a, probs_b, sel_a, sel_b = aligned
            if len(probs_a) == 0:
                result.problems.append(f"{repeat.name}: no rows to compare")
                continue
            same = (probs_a == probs_b).all(axis=1) & (sel_a == sel_b).all(axis=1)
            result.compared_rows += len(same)
            result.differing_rows += int((~same).sum())
        ok = not result.problems and result.differing_rows == 0 and result.compared_rows > 0
        result.status = "passed" if ok else "failed"
        log = logger.info if ok else logger.error
        log(f"Same-batch check {result.status.upper()}: {result.differing_rows} of "
            f"{result.compared_rows} rows differ; {result.problems}")
        return result

    def check_near_tie(self) -> NearTieCheckResult:
        """Root changes across batch orders, checked against the model's near-tie window.

        Root changes outside the window are warnings to investigate, not failures.
        Missing or duplicate rows, or too few orderings, fail the check, with or
        without a window record. Without one, only the comparison with the window
        is skipped, and clean data reports "not run" (#60 review, point 1)."""
        result = NearTieCheckResult()
        has_window = bool(self.window) and "window" in self.window
        if has_window:
            result.window = float(self.window["window"])
        runs = _orderings(self.parquet_dir)
        if not runs:
            result.problems.append("no run_<n>_<dataset>.parquet orderings to compare")
        root_gaps, decisions = [], []
        for dataset, paths in runs.items():
            if len(paths) < 2:
                result.problems.append(f"{dataset}: {len(paths)} ordering; at least 2 are needed")
                continue
            # An ordering with no rows is a problem to report, not a crash, so
            # the report is still saved (#60 review, point 6)
            empty = [path for path in paths if pq.ParquetFile(path).metadata.num_rows == 0]
            result.problems.extend(f"{path.name} has no rows" for path in empty)
            if paths[0] in empty:
                continue
            for other in paths[1:]:
                if other in empty:
                    continue
                comparison = compare_orderings(paths[0], other)
                result.problems.extend(comparison.problems)
                changes = comparison.changes
                result.compared_decisions += comparison.compared
                result.changed_decisions += len(changes)
                roots = changes[changes.is_root]
                result.root_changes += len(roots)
                result.knock_ons += len(changes) - len(roots)
                root_gaps.extend(roots.gap.tolist())
                decisions.append(comparison.decisions.assign(dataset=dataset))
                if not has_window:
                    continue
                for row in roots[roots.gap > result.window].itertuples(index=False):
                    result.outside_window.append({
                        "dataset": dataset, "ordering": other.name, "sequence_id": row.sequence_id,
                        "token_position": int(row.token_position), "layer_index": int(row.layer_index),
                        "gap": float(row.gap)})
        result.largest_root_gap = float(max(root_gaps)) if root_gaps else None
        if root_gaps:
            # inverted_cdf gives a gap that occurred, not a value between two
            result.root_gaps = {"exact_ties": root_gaps.count(0.0), **{
                f"p{p}": float(np.percentile(root_gaps, p, method="inverted_cdf")) for p in (50, 90, 99)}}
        if result.compared_decisions:
            table = pd.concat(decisions, ignore_index=True)
            # Categories keep a dataset or bucket with nothing compared in the breakdown
            table["dataset"] = pd.Categorical(table["dataset"], categories=list(runs))
            table["position_bucket"] = pd.cut(table["token_position"], POSITION_EDGES, labels=POSITION_BUCKETS)
            result.by_dataset = _breakdown(table, "dataset")
            result.by_position = _breakdown(table, "position_bucket")
            result.by_layer = _breakdown(table, "layer_index")
            unplaced = int(table[["position_bucket", "layer_index"]].isna().any(axis=1).sum())
            if unplaced:
                result.problems.append(f"{unplaced} compared decisions have no valid token position or layer")
        if result.problems:
            result.status = "failed"
            logger.error(f"Near-tie check FAILED: {result.problems}")
        elif not has_window:
            result.reason = "no near-tie window record for this model (see compute_window)"
            logger.warning(f"Near-tie check NOT RUN: {result.reason}")
        else:
            result.status = "ran"
            logger.info(f"Near-tie check: {result.changed_decisions} of {result.compared_decisions} "
                        f"decisions changed; {result.root_changes} root changes, {result.knock_ons} "
                        f"knock-ons; {len(result.outside_window)} outside the window {result.window:.6f}")
        return result

    def analyze_expert_activation(self) -> List[ExpertActivationStats]:
        """Expert activation frequency per layer, from full/ when present."""
        logger.info("Analyzing expert activation...")

        pair_counts: Dict[Tuple[int, int], int] = {}
        for parquet_file in self._files_in("full"):
            table = pq.read_table(parquet_file, columns=["layer_index", "selected_experts"])
            lengths = _list_lengths(table.column("selected_experts"))
            layers = np.repeat(table.column("layer_index").to_numpy(), lengths).astype(np.int64)
            experts = _list_values(table.column("selected_experts")).astype(np.int64)
            pairs, counts = np.unique(np.stack([layers, experts], axis=1), axis=0, return_counts=True) \
                if len(experts) else (np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64))
            for (layer, expert), count in zip(pairs.tolist(), counts.tolist()):
                pair_counts[(layer, expert)] = pair_counts.get((layer, expert), 0) + count

        layer_stats: Dict[int, Dict[int, int]] = {}
        for (layer, expert), count in pair_counts.items():
            layer_stats.setdefault(layer, {})[expert] = count

        stats_list = []
        for layer_idx in sorted(layer_stats):
            expert_counts = layer_stats[layer_idx]
            total = sum(expert_counts.values())
            stats = ExpertActivationStats(layer_index=layer_idx, total_activations=total)
            stats.per_expert_count = expert_counts
            stats.activation_frequency = {e: c / total for e, c in expert_counts.items()}
            frequencies = list(stats.activation_frequency.values())
            stats.mean_activation = float(np.mean(frequencies))
            stats.std_activation = float(np.std(frequencies))
            stats_list.append(stats)

        logger.info(f"✅ Analyzed {len(stats_list)} layers")
        return stats_list


    def _generate_summary(self, report: ValidationReport) -> str:
        """Generate human-readable summary."""
        lines = [f"Model: {report.model}",
                 f"Datasets: {', '.join(report.datasets) if report.datasets else 'not given'}", ""]
        dq = report.data_quality
        cc = report.collection
        mark = {"passed": "✅", "failed": "❌", "not_run": "⚠️ "}[cc.status]
        detail = cc.reason if cc.status == "not_run" else f"{len(cc.datasets)} datasets, {cc.orderings} orderings"
        lines.append(f"{mark} Collection check: {cc.status.replace('_', ' ').upper()} ({detail})")
        lines.append(f"{'✅' if dq.passed else '❌'} Data quality: {'PASSED' if dq.passed else 'FAILED'} "
                     f"({dq.total_rows} rows)")

        sb = report.same_batch
        mark = {"passed": "✅", "failed": "❌", "not_run": "⚠️ "}[sb.status]
        detail = sb.reason if sb.status == "not_run" else f"{sb.differing_rows} of {sb.compared_rows} rows differ"
        lines.append(f"{mark} Same-batch check: {sb.status.replace('_', ' ').upper()} ({detail})")

        nt = report.near_tie
        if nt.status == "not_run":
            lines.append(f"⚠️  Near-tie check: NOT RUN ({nt.reason})")
        else:
            mark = "❌" if nt.status == "failed" else ("⚠️ " if nt.outside_window else "✅")
            window = f"window {nt.window:.6f}" if nt.window is not None else "no window record"
            lines.append(
                f"{mark} Near-tie check ({nt.comparison}; {window}): "
                f"{nt.changed_decisions} of {nt.compared_decisions} decisions changed; "
                f"{nt.root_changes} root changes, {nt.knock_ons} knock-ons; "
                f"{len(nt.outside_window)} root changes outside the window (warnings to investigate)")
        for problem in cc.problems + sb.problems + nt.problems:
            lines.append(f"   - {problem}")

        lines.append("")
        lines.append({"passed": "🎉 ALL VALIDATION CHECKS PASSED",
                      "incomplete": "⚠️  INCOMPLETE - a check could not run (see above)",
                      "failed": "⚠️  VALIDATION FAILED - Review above results"}[report.status])
        if nt.compared_decisions:
            lines += _breakdown_lines(nt)
        return "\n".join(lines)

    def save_report(self, report: ValidationReport, output_path: Path) -> None:
        """Save validation report to JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report_dict = {
            "model": report.model,
            "datasets": report.datasets,
            "status": report.status,
            "window_record": self.window,
            "manifest": self.manifest,
            "collection": asdict(report.collection),
            "same_batch": asdict(report.same_batch),
            "near_tie": asdict(report.near_tie),
            "data_quality": asdict(report.data_quality),
            "expert_stats": [asdict(s) for s in report.expert_stats],
            "overall_passed": report.overall_passed,
            "summary": report.summary,
        }
        with open(output_path, "w") as f:
            json.dump(_json_keys(report_dict), f, indent=2, default=_json_builtin)
        logger.info(f"✅ Report saved to {output_path}")
