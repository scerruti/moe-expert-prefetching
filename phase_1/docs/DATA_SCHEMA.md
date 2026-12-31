# Phase 1 data schema

Each row records one routing decision: one token at one layer. All the Parquet files share this schema, which is defined as `ROUTING_SCHEMA` in [parquet_storage.py](../scripts/parquet_storage.py). The [Phase 1 README](../README.md) lists the files.

[test_phase1_docs.py](../scripts/test_phase1_docs.py) compares the table below with the code and runs every query on this page. If you change the schema, that test fails until this page is updated.

## Columns

| Column | Type | Meaning |
| --- | --- | --- |
| `sequence_id` | `string` | The prompt, as `<dataset>-<split>-<example>`. GSM8K uses the index within its split (`gsm8k-test-00007`). MBPP uses its task ID (`mbpp-train-601`). |
| `token_id` | `int32` | The token's ID in the Qwen vocabulary |
| `token_str` | `string` | The token as text, including any leading space |
| `token_position` | `int32` | Position in the prompt, starting at 0 and not counting padding |
| `layer_index` | `int32` | Decoder layer, 0 to 23 |
| `expert_probs` | `list<float32>` | The router's probability for each of the 60 experts. The list index is the expert ID. |
| `selected_experts` | `list<int16>` | IDs of the four experts the router chose, most likely first |
| `selected_probs` | `list<float32>` | The probabilities of those four experts, in the same order |
| `dataset_source` | `string` | `gsm8k` or `mbpp` |

No value is ever null. The list lengths come from the model, so another model could have different lengths in the same schema.

## Before you analyse it

- **Match rows by key, not by position.** `sequence_id`, `token_position` and `layer_index` together identify a row within a file. Each file holds its prompts in a shuffled order.
- **`selected_probs` doesn't add up to 1.** Qwen uses the four probabilities as they are, without rescaling them.
- **`selected_experts` is a set in practice.** Two runs can list the same four experts in a different order. Compare them as sets.
- **`full/` already contains the `determinism/` prompts.** Don't add the two together.
- **Split by prompt, never by row.** Rows from one prompt share context, so splitting them between training and test data leaks information.

Two values are left out on purpose ([#108](https://github.com/scerruti/moe-expert-prefetching/issues/108)):

- **Router logits.** `log(expert_probs)` gives them back up to one constant per row, except where a probability has rounded to zero.
- **The shared expert's gate.** The shared expert runs for every token, so there is nothing to predict. Recording its weight would need another hook and a new collection.

## Example row

This is a real row from the [first trial collection](https://github.com/scerruti/moe-expert-prefetching/discussions/114), rounded to four decimal places. It is the first token of a GSM8K question, at layer 11.

```json
{
  "sequence_id": "gsm8k-test-00005",
  "token_id": 42,
  "token_str": "K",
  "token_position": 0,
  "layer_index": 11,
  "expert_probs": [
    0.0024, 0.0045, 0.0079, 0.0127, 0.0074, 0.0024, 0.0274, 0.0098, 0.0016, 0.0307,
    0.0046, 0.0364, 0.0092, 0.027, 0.0358, 0.0064, 0.0217, 0.0342, 0.0057, 0.0319,
    0.004, 0.0016, 0.0346, 0.0167, 0.0065, 0.0137, 0.0165, 0.0001, 0.037, 0.0298,
    0.0067, 0.0062, 0.003, 0.0055, 0.0082, 0.0208, 0.0014, 0.036, 0.0015, 0.0365,
    0.0304, 0.0356, 0.0086, 0.0136, 0.0024, 0.002, 0.0366, 0.0132, 0.0006, 0.0363,
    0.0111, 0.0337, 0.0064, 0.0307, 0.038, 0.0098, 0.0354, 0.0214, 0.0243, 0.004
  ],
  "selected_experts": [54, 28, 46, 39],
  "selected_probs": [0.038, 0.037, 0.0366, 0.0365],
  "dataset_source": "gsm8k"
}
```

Expert 39 took the last place with 0.0365, and expert 11 missed it with 0.0364. In fp16, a gap that small can close when the prompt shares a batch with different prompts. This row's choice did change between orderings in the trial.

## Example queries

Run these from the folder that contains `data/`, in the environment from the [README](../README.md). Each one uses the variables defined above it.

```python
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path("data/phase_1_collection")
GSM8K = DATA / "full" / "gsm8k.parquet"
```

**Look at one prompt.** Leave out `expert_probs` when you don't need it, since it makes up most of the data.

```python
prompt = pq.read_table(
    GSM8K,
    columns=["token_position", "token_str", "layer_index", "selected_experts"],
    filters=[("sequence_id", "==", "gsm8k-test-00007")],
).to_pandas().sort_values(["token_position", "layer_index"])
```

**Count the prompts in each split.** The split is the second part of `sequence_id`.

```python
prompt_ids = pq.read_table(GSM8K, columns=["sequence_id"])["sequence_id"].unique().to_pandas()
prompts_per_split = prompt_ids.str.split("-").str[1].value_counts()
```

**Average the router's probabilities at each layer, and count how often each expert is chosen.** `expert_probs` for GSM8K takes about 3 GB in memory, so this reads it in batches. Expect it to take about a minute. In both results, each row is a layer and each column is an expert.

```python
def as_matrix(column):
    """A list column as a 2D array, one row per routing decision."""
    return column.flatten().to_numpy().reshape(len(column), -1)


COLUMNS = ["layer_index", "expert_probs", "selected_experts"]
sample = next(pq.ParquetFile(GSM8K).iter_batches(columns=COLUMNS))
num_layers = sample["layer_index"].to_numpy().max() + 1  # 24
num_experts = as_matrix(sample["expert_probs"]).shape[1]  # 60

counts = np.zeros((num_layers, num_experts), dtype=np.int64)
mean_distribution = np.zeros((num_layers, num_experts))
rows_per_layer = np.zeros(num_layers, dtype=np.int64)
for batch in pq.ParquetFile(GSM8K).iter_batches(columns=COLUMNS):
    layer = batch["layer_index"].to_numpy()
    np.add.at(counts, (layer[:, None], as_matrix(batch["selected_experts"])), 1)
    np.add.at(mean_distribution, layer, as_matrix(batch["expert_probs"]))
    np.add.at(rows_per_layer, layer, 1)
mean_distribution /= rows_per_layer[:, None]
```

**Measure how often two orderings choose different experts.** The rows are matched by key, and a row found in only one file is an error. In the trial, about 2% of decisions differed.

```python
KEY = ["sequence_id", "token_position", "layer_index"]


def decisions(ordering):
    """The set of chosen experts for every row of one GSM8K ordering."""
    path = DATA / "determinism" / f"run_{ordering}_gsm8k.parquet"
    frame = pq.read_table(path, columns=KEY + ["selected_experts"]).to_pandas()
    frame["chosen"] = frame.pop("selected_experts").map(frozenset)
    return frame


both = decisions(0).merge(decisions(1), on=KEY, how="outer", validate="one_to_one", indicator=True)
if not (both["_merge"] == "both").all():
    raise ValueError("The two orderings don't hold the same rows")
changed_share = (both["chosen_x"] != both["chosen_y"]).mean()
```

[batch_variance.py](../scripts/batch_variance.py) breaks these differences down by dataset, layer and token position.
