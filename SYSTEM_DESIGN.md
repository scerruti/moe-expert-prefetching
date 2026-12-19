# Speculative expert prefetching via lookahead routing

When expert weights live in host memory, the GPU may have to wait for a transfer after the router picks an expert. Can we predict those choices early enough to hide the transfer, and how much extra data would we move?

Phase 1 records routing during prefill. The collector is implemented, and the [official run](https://github.com/scerruti/moe-expert-prefetching/issues/135) is pending. Phases 2 to 5 describe the planned analysis, prediction and evaluation.

## 1. Architectural overview

### 1.1 Router mechanics and top-k selection

At each of its 24 decoder layers, Qwen1.5-MoE-A2.7B selects **four of 60 routed experts** per token. A separate shared expert runs for every token. The prefetcher can keep it resident and predict only the routed experts.

For token representation $x$ at layer $l$, the router computes logits $H(x) = W_g^{(l)} x$ and a distribution over the $E = 60$ routed experts.

$$P(e_i \mid x) = \frac{\exp(H(x)_i)}{\sum_{j=1}^{E} \exp(H(x)_j)}$$

Let $\mathcal{K}(x)$ be the indices of the $k = 4$ highest probabilities. Qwen uses those probabilities without renormalizing them over the four choices. A separate sigmoid gate scales the shared expert's contribution.

$$y = \sum_{i \in \mathcal{K}(x)} P(e_i \mid x) E_i(x) + \sigma(g_s^\top x) E_{\mathrm{shared}}(x)$$

### 1.2 Determinism during prefill

With the same model, software, hardware and settings, repeating an **identical batch** must give bitwise-identical routing. Changing which prompts share a batch can change its padded shape and the order of floating-point operations. With fp16 rounding, a near-tie between the fourth and fifth experts can flip the selection. That change can affect later layers and, through attention, later tokens.

In the [batch-order trial](https://github.com/scerruti/moe-expert-prefetching/discussions/114), about 2% of token-layer decisions changed across orderings. The [root changes](#validation) were consistent with rounding at near-ties. Given the small effect, we use one full pass per dataset to profile the distributions and measure sensitivity to batching separately on a sample.

## 2. Datasets and prompts

Phase 1 records how the model routes each prompt during prefill. It generates no answers and scores no benchmark, so it includes every split ([#109](https://github.com/scerruti/moe-expert-prefetching/issues/109)).

| Dataset | Text sent to the model | Splits | Prompts |
| --- | --- | --- | ---: |
| GSM8K | Math word problem | 7,473 train, 1,319 test | 8,792 |
| MBPP | Programming task description | 374 train, 500 test, 90 validation, 10 prompt | 974 |

The source split stays in `sequence_id` for the Phase 3 hold-out. The [GSM8K grouping experiment](phase_2/experiments/gsm8k/GROUPING_STRATEGY.md) covers the training split only. It plays no part in selecting prompts for collection or validation.

## 3. Five-phase implementation roadmap

### Phase 1. Collect routing traces

[`FullPipeline`](phase_1/scripts/full_pipeline.py) loads the model in evaluation mode and batches up to 32 prompts by default. At every layer, a [PyTorch forward hook](phase_1/scripts/pytorch_forward_hooks.py) reads the logits from `layer.mlp.gate`, computes softmax in float32 and selects the top four experts.

[Extraction](phase_1/scripts/forward_pass.py) excludes padding. The collector checks for one router event per layer and expects **24 rows per real token**. It writes individual observations so later analyses can group them by token, layer or prompt.

#### Output files

Under the default `data/phase_1_collection/` directory, a full collection writes two sets of Parquet files.

| Path | Contents | Use |
| --- | --- | --- |
| `full/gsm8k.parquet`, `full/mbpp.parquet` | One pass over every prompt in each dataset | Estimate routing distributions and train the predictor |
| `determinism/run_{i}_{dataset}.parquet` | The same 200 prompts per dataset, sampled in proportion to split size and shuffled in five orderings (`i` = 0 to 4) | Measure batch effects without counting those prompts again in the domain averages |

#### Parquet schema

Within a file, (`sequence_id`, `token_position`, `layer_index`) identifies a row. [`ROUTING_SCHEMA`](phase_1/scripts/parquet_storage.py) uses variable-length lists. The lengths below apply to Qwen1.5-MoE-A2.7B.

| Column | Arrow type | Meaning |
| --- | --- | --- |
| `sequence_id` | `string` | `<dataset>-<split>-<example>`. GSM8K uses the zero-padded index within its split, e.g. `gsm8k-test-00007`. MBPP uses its task ID. |
| `token_id` | `int32` | Tokenizer vocabulary ID |
| `token_str` | `string` | Decoded token |
| `token_position` | `int32` | Zero-based position in the unpadded prompt |
| `layer_index` | `int32` | Decoder layer, 0 to 23 |
| `expert_probs` | `list<float32>` | Softmax probabilities for all 60 routed experts, in expert ID order |
| `selected_experts` | `list<int16>` | Four expert IDs from the hook's top-k selection |
| `selected_probs` | `list<float32>` | Four values from `expert_probs` at those IDs, in the same order |
| `dataset_source` | `string` | `gsm8k` or `mbpp` |

[Schema decisions (#108)](https://github.com/scerruti/moe-expert-prefetching/issues/108) explain two omissions.

- **Pre-softmax logits.** The hook uses them in memory. For positive probabilities, `log(expert_probs)` recovers the logits up to an additive constant per token and layer, subject to floating-point precision. The planned analyses do not need absolute logits. Storing the full vector would add 60 floats per row and roughly double the payload.
- **Shared-expert gate.** The shared expert always runs, so prefetching needs no prediction for it. Measuring its per-token weight later would require a hook on `mlp.shared_expert_gate`, one additional float per row for the sigmoid weight and a new collection run.

#### Validation

`FullPipeline` checks pass counts and file integrity. Its `validation_passed` flag alone cannot establish determinism. The [determinism decision](https://github.com/scerruti/moe-expert-prefetching/blob/413084d63d96558981a9b1a840213ec743ffe71e/phase_1/docs/determinism_check.md) specifies two further checks for the official run.

1. **Same batch.** Repeat ordering 0 exactly and require bitwise agreement.
2. **Different batches.** Compare ordering 0 with each of the other four orderings using the sets in `selected_experts`. Sorting stored probabilities again could break ties differently.

A *root change* is a change in the selected set with no change at a lower layer on the same token or any earlier token in the prompt. Other changes may follow from an earlier one. Report the total number of changes, the number of root changes and their gaps. For each root change, use the smaller of the two orderings' probability gaps between the fourth and fifth experts.

A separate pilot with matching settings sets the near-tie window at three times the largest gap among at least 99 root changes. A root change outside that window triggers a warning. A small gap alone cannot establish what caused a change. A missing repeat or window leaves validation incomplete.

[PR #60](https://github.com/scerruti/moe-expert-prefetching/pull/60) covers the validator and [#134](https://github.com/scerruti/moe-expert-prefetching/issues/134) tracks the repeat, window and run manifest. The [official collection](https://github.com/scerruti/moe-expert-prefetching/issues/135) requires a new pilot after the [Transformers upgrade](https://github.com/scerruti/moe-expert-prefetching/issues/124).

### Phase 2. Compare routing across domains

Use the validated `full/` files to compare Qwen's routing on GSM8K and MBPP. For the two domain averages $P$ and $Q$, compute Jensen-Shannon divergence (JSD) overall and at each layer, with $M = (P + Q)/2$.

$$D_{\mathrm{JS}}(P,Q) = \tfrac{1}{2}D_{\mathrm{KL}}(P \parallel M) + \tfrac{1}{2}D_{\mathrm{KL}}(Q \parallel M)$$

Compare each layer's divergence with the variation across orderings in `determinism/`. For tokens common to both datasets, compare routing for the same token ID in each domain. This helps distinguish a change in context from a difference in which tokens appear. The [Phase 2 plan](https://github.com/scerruti/moe-expert-prefetching/issues/112) tracks the analysis and report.

### Phase 3. Train a lookahead predictor

Train a lightweight model to predict the four experts needed at a future layer or token position. One proposed architecture is a sliding-window transformer that reads earlier hidden states and assigns a score to each of the 60 routed experts. The Parquet traces supply the labels. Training on hidden states would require a separate forward pass to obtain those inputs.

For a multi-label cross-entropy loss, let $y_i$ indicate whether expert $i$ appears in `selected_experts` and let $\hat{p}_i$ be the predicted probability of selection.

$$\mathcal{L} = -\sum_{i=1}^{E} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]$$

Split **by prompt** using the source splits in `sequence_id` by default. Keep every token and layer of a prompt together to avoid leaking context into the test set. Also test transfer in both directions by training on one domain and evaluating on the other.

### Phase 4. Simulate caching and prefetching

Vary the lookahead horizon $H$ (layers or tokens ahead) and sweep the number of extra candidates $m$, starting with $m = 0$. At each prediction, request the highest-scoring $4 + m$ routed experts. Skip weights already resident or in flight.

Simulate transfer latency and eviction under a fixed memory budget. Keep the shared expert resident and test evicting the least recently predicted expert alongside static caching of frequently used experts. Compare against loading experts on demand under the same conditions.

One routed expert has three weight matrices of 2,048 × 1,408 elements each, about 17.3 MB in fp16. Fetching four, six or eight uncached experts for a token at one layer would move about 69, 104 or 138 MB respectively. Measure the bytes transferred in the simulation, accounting for reuse across tokens.

### Phase 5. Evaluate recall, transfer cost and stalls

For each token and layer, compare the four routed experts $\mathcal{K}$ with the predicted candidate set $\widehat{\mathcal{K}}_{4+m}$.

$$\mathrm{Recall@}(4+m) = \frac{|\mathcal{K} \cap \widehat{\mathcal{K}}_{4+m}|}{4}$$

Report mean **Recall@(4+m)** against bytes transferred for each horizon. At the same $m$, show the [batch-noise reference](https://github.com/scerruti/moe-expert-prefetching/discussions/114#discussioncomment-19335351) alongside predictor recall. In the trial, using one ordering to predict another gave 99.49% Recall@4. That comparison measures batch sensitivity alone. [Choose a recall goal or transfer budget](https://github.com/scerruti/moe-expert-prefetching/issues/110#issuecomment-6561182856) once predictor errors and transfer costs are measured.

A correct prediction can still arrive late. Report the **cache hit rate** (the fraction of required routed experts resident when needed) and **stall reduction** relative to the on-demand baseline.

$$\text{Stall reduction} = \frac{\text{Stall}_{\text{baseline}} - \text{Stall}_{\text{prefetch}}}{\text{Stall}_{\text{baseline}}} \times 100\%$$

## 4. Model and infrastructure

| Phase 1 setting | Value |
| --- | --- |
| Checkpoint | `Qwen/Qwen1.5-MoE-A2.7B-Chat` in [model_loader.py](phase_1/scripts/model_loader.py) |
| Runtime | Colab A100 (40 GB), unquantized fp16, default batch size 32 |
| Router | `layer.mlp.gate` on all 24 decoder layers, top-4 of 60 routed experts plus one separately gated shared expert |
| Software | PyTorch, Transformers, Accelerate and PyArrow. See [requirements.txt](requirements.txt) for the current pins. |

The [model decision](PHASE_1_MODEL_DECISION.md) records why we use fp16. Quantization also changed the gates whose decisions we want to measure, and the fp16 model fits on the A100.

The Phase 2 domain comparison uses Qwen alone. Supporting another model is a separate project. Check the gate path, output format, top-k selection, weight normalization and memory requirements. Record which layers route tokens, use those layers for coverage and row counts, and calibrate a new near-tie window. Counting all decoder layers would reject valid traces from a model with intervening dense layers.

## 5. Analysis goals

- How much does the routing distribution change across domains after accounting for batch effects?
- Which tokens and layers show the strongest differences?
- How much lookahead lets the GPU receive the required weights in time, and how many extra bytes does that cost?

## 6. Milestones and scope

1. Complete the [official collection](https://github.com/scerruti/moe-expert-prefetching/issues/135) with a matching pilot, a manifest and a passing validation report.
2. Compare routing across domains and identify candidates for prediction.
3. Evaluate the predictor on held-out prompts, then simulate the cost and timing of prefetching.

Further work could extend the study to other datasets and compare the simulation with a live inference pipeline.

## 7. Expected artifacts

| Phase | Output |
| --- | --- |
| 1 | Full and sample Parquet files, run manifest and validation report |
| 2 | Domain and layer divergence, shared-token analysis and a report for predictor design |
| 3 | Trained predictor checkpoint and evaluation on held-out prompts |
| 4 and 5 | Recall versus transfer cost, cache hit rates and GPU stall times by lookahead horizon |

## 8. Implementation notes

- Run prefill in evaluation mode. Use the attention mask to map each unpadded token to its router output.
- Join orderings by `sequence_id`, `token_position` and `layer_index`. Row order changes with the shuffle. Check for duplicate or missing keys before comparing results.
- Read only the Parquet columns needed for each analysis. Aggregate repeated tokens downstream so each occurrence retains its context in the original trace.

## 9. References

- [Phase 1 model decision and amendments](PHASE_1_MODEL_DECISION.md)
- [Collection scripts and tests](phase_1/scripts/README.md)
- [Determinism check and pilot procedure (PR #128)](https://github.com/scerruti/moe-expert-prefetching/pull/128)
- [Phase 2 analysis plan](https://github.com/scerruti/moe-expert-prefetching/issues/112)
