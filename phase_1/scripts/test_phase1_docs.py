"""
The Phase 1 guides must match the code (#10).

phase_1/README.md and phase_1/docs/DATA_SCHEMA.md are read from disk and compared
with the schema, the files a collection writes and the errors the code raises.
Their Python examples run as written, on a toy collection from the real
run_collection() with the toy Qwen2MoE. CPU only.
"""

import ast
import inspect
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import create_autospec

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import full_pipeline
from full_pipeline import PipelineStats, Prompt
from parquet_storage import ROUTING_SCHEMA, RoutingParquetWriter
from run_settings import APPLIED, RUN_SETTINGS
from test_collection_scope import toy_pipeline

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
README = REPO / "phase_1" / "README.md"
SCHEMA_GUIDE = REPO / "phase_1" / "docs" / "DATA_SCHEMA.md"
NOTEBOOK = REPO / "phase_1" / "notebooks" / "Phase1_Full_Collection_Colab.ipynb"
DEFAULT_OUTPUT = inspect.signature(full_pipeline.run_full_pipeline).parameters["output_dir"].default


# Reading the guides. Each helper raises if it finds nothing, so a renamed
# heading or a reformatted table can't turn a check into a silent pass.

def section(text, heading):
    """The text under a "## " heading, up to the next one."""
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not match:
        raise ValueError(f"No section called {heading!r}")
    return match.group(1)


def table_rows(text):
    """Cells of each body row of the first table in text."""
    lines = [line for line in text.splitlines() if line.startswith("|")]
    if len(lines) < 3:
        raise ValueError("No table found")
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def code_blocks(text, language):
    blocks = re.findall(rf"^```{language}\n(.*?)^```", text, re.M | re.S)
    if not blocks:
        raise ValueError(f"No {language} blocks found")
    return blocks


def run_blocks(text):
    """Run a guide's Python blocks in order, as a reader would, and return their variables."""
    variables = {}
    for block in code_blocks(text, "python"):
        exec(compile(block, "<guide>", "exec"), variables)
    return variables


# The schema table

def type_name(arrow_type):
    if pa.types.is_list(arrow_type):
        return f"list<{type_name(arrow_type.value_type)}>"
    return "float32" if arrow_type == pa.float32() else str(arrow_type)


def check_schema_table(text):
    documented = [(row[0].strip("`"), row[1].strip("`")) for row in table_rows(section(text, "Columns"))]
    actual = [(field.name, type_name(field.type)) for field in ROUTING_SCHEMA]
    if documented != actual:
        raise ValueError(f"Documented columns {documented} don't match ROUTING_SCHEMA {actual}")


def test_schema_table_matches_routing_schema():
    check_schema_table(SCHEMA_GUIDE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("pattern, replacement", [
    (r"^\| `token_str` .*\n", ""),
    (r"^\| `layer_index`", "| `layer`"),
    (r"`list<int16>`", "`list<int32>`"),
], ids=["column left out", "column renamed", "type changed"])
def test_a_stale_schema_table_is_rejected(pattern, replacement):
    text = SCHEMA_GUIDE.read_text(encoding="utf-8")
    stale, changes = re.subn(pattern, replacement, text, count=1, flags=re.M)
    assert changes == 1

    with pytest.raises(ValueError, match="don't match ROUTING_SCHEMA"):
        check_schema_table(stale)


def test_example_row_is_a_valid_routing_row():
    [block] = code_blocks(SCHEMA_GUIDE.read_text(encoding="utf-8"), "json")
    row = json.loads(block)

    assert list(row) == ROUTING_SCHEMA.names
    assert pa.Table.from_pylist([row], schema=ROUTING_SCHEMA).num_rows == 1  # every value fits its type
    probs = np.array(row["expert_probs"])
    assert len(probs) == 60 and probs.sum() == pytest.approx(1, abs=60 * 0.00005)  # rounded to 4 places
    assert row["selected_experts"] == np.argsort(-probs)[:4].tolist()
    assert row["selected_probs"] == [row["expert_probs"][e] for e in row["selected_experts"]]


# The example queries

@pytest.fixture(scope="module")
def toy_collection(tmp_path_factory):
    """A collection in the default layout, written by run_collection(). Returns the folder a reader starts from."""
    root = tmp_path_factory.mktemp("reader")
    pipeline = toy_pipeline(output_dir=root / DEFAULT_OUTPUT, batch_size=2)
    gsm8k = [Prompt("gsm8k-test-00007", "What is 2 + 2?"), Prompt("gsm8k-train-00000", "Natalia sold clips."),
             Prompt("gsm8k-train-00001", "How far is it?")]
    mbpp = [Prompt("mbpp-train-601", "Add two numbers."), Prompt("mbpp-prompt-2", "Sort a list.")]
    pipeline.load_model = lambda: None
    pipeline.load_datasets = lambda: (gsm8k, mbpp)
    assert pipeline.run_collection().validation_passed
    return root


@pytest.fixture
def reader(toy_collection, monkeypatch):
    monkeypatch.chdir(toy_collection)
    return toy_collection / DEFAULT_OUTPUT


def write_rows(path, rows):
    with RoutingParquetWriter(path) as writer:
        writer.write_prompt(rows)


@pytest.fixture
def second_ordering(reader):
    """Rewrite ordering 1 from given rows, and put the original file back afterwards."""
    path = reader / "determinism" / "run_1_gsm8k.parquet"
    original = path.read_bytes()
    yield lambda rows: write_rows(path, rows)
    path.write_bytes(original)


def test_example_queries_give_the_right_answers(reader):
    """Compare each query with plain loops over the same rows."""
    rows = pq.read_table(reader / "full" / "gsm8k.parquet").to_pylist()
    chosen, totals, seen, splits = Counter(), defaultdict(float), Counter(), defaultdict(set)
    for row in rows:
        layer = row["layer_index"]
        seen[layer] += 1
        splits[row["sequence_id"].split("-")[1]].add(row["sequence_id"])
        chosen.update((layer, expert) for expert in row["selected_experts"])
        for expert, prob in enumerate(row["expert_probs"]):
            totals[layer, expert] += prob
    shape = (len(seen), len(rows[0]["expert_probs"]))

    results = run_blocks(SCHEMA_GUIDE.read_text(encoding="utf-8"))

    one_prompt = sorted((r["token_position"], r["layer_index"], r["token_str"], tuple(r["selected_experts"]))
                        for r in rows if r["sequence_id"] == "gsm8k-test-00007")
    assert [(r.token_position, r.layer_index, r.token_str, tuple(r.selected_experts))
            for r in results["prompt"].itertuples()] == one_prompt
    assert results["prompts_per_split"].to_dict() == {split: len(ids) for split, ids in splits.items()}
    assert results["counts"].shape == results["mean_distribution"].shape == shape
    for (layer, expert), mean in np.ndenumerate(results["mean_distribution"]):
        assert results["counts"][layer, expert] == chosen[layer, expert]
        assert mean == pytest.approx(totals[layer, expert] / seen[layer], abs=1e-6)


def test_ordering_query_counts_changed_sets_only(reader, second_ordering):
    """One changed set counts once. A new row order, or the same four experts listed differently, doesn't count."""
    rows = pq.read_table(reader / "determinism" / "run_0_gsm8k.parquet").to_pylist()
    unused = next(e for e in range(len(rows[0]["expert_probs"])) if e not in rows[0]["selected_experts"])
    rows[0]["selected_experts"][0] = unused
    rows[1]["selected_experts"].reverse()
    second_ordering(rows[::-1])

    results = run_blocks(SCHEMA_GUIDE.read_text(encoding="utf-8"))

    assert results["changed_share"] == pytest.approx(1 / len(rows))


def test_ordering_query_refuses_a_missing_row(reader, second_ordering):
    rows = pq.read_table(reader / "determinism" / "run_0_gsm8k.parquet").to_pylist()
    second_ordering(rows[1:])

    with pytest.raises(ValueError, match="same rows"):
        run_blocks(SCHEMA_GUIDE.read_text(encoding="utf-8"))


# Running a collection

def test_output_table_lists_the_files_a_collection_writes(reader):
    documented = set()
    for row in table_rows(section(README.read_text(encoding="utf-8"), "What a collection writes")):
        for name in re.findall(r"`([^`]+\.parquet)`", row[0]):
            documented |= {name.replace("<i>", str(i)) for i in range(5)}

    assert documented == {str(path.relative_to(reader)) for path in reader.rglob("*") if path.is_file()}


def run_readme_example(monkeypatch, stats):
    """Run the README's collection example against a stand-in with run_full_pipeline's signature."""
    stand_in = create_autospec(full_pipeline.run_full_pipeline, return_value=stats)
    monkeypatch.setattr(full_pipeline, "run_full_pipeline", stand_in)
    monkeypatch.setattr(sys, "path", list(sys.path))
    run_blocks(section(README.read_text(encoding="utf-8"), "Run a collection"))
    return stand_in


def test_readme_example_collects_every_prompt(monkeypatch):
    """run_full_pipeline() defaults to 100 prompts per dataset, so the example must ask for all of them."""
    stand_in = run_readme_example(monkeypatch, PipelineStats(validation_passed=True))

    stand_in.assert_called_once()
    assert stand_in.call_args.kwargs["subset_size"] is None


def test_readme_example_stops_on_an_invalid_collection(monkeypatch):
    """A failed pass is recorded in the stats, not raised, so the example must check for it."""
    with pytest.raises(RuntimeError, match="simulated failure"):
        run_readme_example(monkeypatch, PipelineStats(errors=["Run 1: simulated failure"]))


def test_readme_example_gets_as_far_as_loading_the_model(tmp_path):
    """Run it for real, in a new process without the run settings that pytest applies (#133).

    With no GPU visible, the model loader is the first thing that should stop it.
    """
    for source in [*REPO.glob("*.py"), REPO / "phase_1"]:
        (tmp_path / source.name).symlink_to(source)
    example = tmp_path / "example.py"
    example.write_text("\n".join(code_blocks(section(README.read_text(encoding="utf-8"), "Run a collection"), "python")))
    cleared = {*RUN_SETTINGS, APPLIED, "MOE_ALLOW_CPU_MODEL_LOAD"}
    env = {name: value for name, value in os.environ.items() if name not in cleared}

    result = subprocess.run([sys.executable, str(example)], cwd=tmp_path, env={**env, "CUDA_VISIBLE_DEVICES": ""},
                            capture_output=True, text=True, timeout=120)

    assert result.returncode != 0
    assert "without a CUDA GPU" in result.stderr.splitlines()[-1], result.stderr


# Troubleshooting

def strings_in(source):
    """Every string in Python source, with each f-string value shown as an ellipsis."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.JoinedStr):
            yield "".join(part.value if isinstance(part, ast.Constant) else "…" for part in node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def messages_in_code():
    scripts = [p for p in (REPO / "phase_1" / "scripts").glob("*.py") if not p.name.startswith("test_")]
    for path in [*scripts, REPO / "conftest.py", REPO / "dependency_versions.py", REPO / "run_settings.py"]:
        yield from strings_in(path.read_text(encoding="utf-8"))
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            # Shell lines ("!pip install") aren't Python; keep the indentation so the cell still parses
            yield from strings_in(re.sub(r"^(\s*)!.*", r"\1pass", "".join(cell["source"]), flags=re.M))


def check_messages_exist(quoted):
    in_code = list(messages_in_code())
    unknown = [message for message in quoted if not any(message in text for text in in_code)]
    if unknown:
        raise ValueError(f"Not in the code: {unknown}")


def test_troubleshooting_quotes_real_messages():
    """In the first column, code formatting marks a message from our own code."""
    rows = table_rows(section(README.read_text(encoding="utf-8"), "Troubleshooting"))
    quoted = [message for row in rows for message in re.findall(r"`([^`]+)`", row[0])]

    assert quoted
    check_messages_exist(quoted)


def test_an_outdated_message_is_rejected():
    with pytest.raises(ValueError, match="Refusing to load … without a TPU"):
        check_messages_exist(["Refusing to load … without a CUDA GPU", "Refusing to load … without a TPU"])


@pytest.mark.parametrize("guide", [README, SCHEMA_GUIDE], ids=lambda path: path.name)
def test_relative_links_resolve(guide):
    links = re.findall(r"\]\((?!https?://|#)([^)#\s]+)", guide.read_text(encoding="utf-8"))

    assert links
    assert [link for link in links if not (guide.parent / link).exists()] == []
