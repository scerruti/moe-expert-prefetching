# Determinism check: what it requires and why

**Status:** decided November 2026. Implemented in #60 (`phase_1/scripts/determinism_validation.py`), merged 25 December. Discussion: #114, #105, #128.

## The problem

Phase 1 records which experts the router picks for every token at every layer. On Qwen1.5-MoE-A2.7B, running the same prompts in different batch orders changes about **2% of those choices** (#114). The cause is the GPU's arithmetic: results round slightly differently depending on the shape of each batch. The original check required every probability to match within 0.01 across orderings. It fails on correct data, because once one choice changes, later choices can legitimately differ by up to 0.14.

## Decisions

1. **Accept the batch differences.** Taylor's view: this is a common problem in ML research and not a concern. We document it, and we don't collect an extra run with one prompt at a time.
2. **Same batch, same result.** Running an identical batch twice must give bitwise-identical routing. This is already shown (#114). For the official collection, ordering 0 is run a second time (`repeat_run_0_<dataset>.parquet`). Without that repeat, the check reports "not run", never "passed", and the validation report is "incomplete".
3. **Drop the 0.01 rule.** Real runs break it for legitimate reasons.
4. **Keep a near-tie check across batch orders, as a diagnostic.** For each **root change** (defined below), the gap between the router's kth and (k+1)th experts must be within the model's **near-tie window**, where k is the model's number of experts per token (k = 4 for Qwen1.5). Use the smaller of the two orderings' gaps. A root change outside the window is a **warning** to investigate, not proof of a bug.
5. **The window is computed for each model** by a fixed procedure (below), implemented in #60. Nobody picks the number.
6. **Report the change statistics with every result:** how many decisions changed, how many were root changes, and their gaps.
7. **Compare ordering 0 with each other ordering,** not every pair of orderings (see "Which comparisons" below).
8. **A decision has changed when the router selected a different set of experts,** read from the recorded `selected_experts`, not recomputed from the probabilities (see "Which comparisons" below).

## Root changes

A change is a **root change** if, in the same sequence, nothing changed at a lower layer on the same token or any earlier token. Every other change is a **knock-on**.

Why not just each token's first changed layer, as the first draft said? Waleed pointed out (#128) that a change can travel *between* tokens: the model's attention lets every later token read earlier tokens, so a change at token 3, layer 5 alters the hidden state of token 10 at layer 6 and above. Token 10's first change can then be a knock-on, with a gap far from a near-tie. The trial data confirms it: **76.5%** of first changes per token (11,174 of 14,603) came after an earlier token had already changed at a lower layer.

A root change has no earlier change in selected experts that could explain it. Rounding is the expected cause, but not the only possible one: hidden states can still differ without any earlier change in selected experts (see Limitations), and a bug can produce a small gap too. The near-tie check asks a narrower question: do the root changes' gaps look like the pilot's?

**Credit:** the cross-token mechanism, and the point that small differences grow with depth, are Waleed's (#128).

## Why keep the near-tie check (decision 4)

- **It flags changes that don't look like rounding.** Rounding can only swap two experts whose scores were already nearly equal, so a root change between experts that weren't close needs a closer look: it may have another cause, such as a bug. The check can fail, so it tests the rounding explanation against the data rather than only describing the noise. It would have flagged the wrong-rows bug (#99). A root change inside the window is consistent with the pilot's near-ties, but that doesn't show rounding caused it.
- **It supports a methods-section statement:** "All root changes fell within the window computed from a separate pilot run, so their gaps were consistent with the pilot's near-ties." The statement is backed by a check, not asserted, and it doesn't claim more than the check shows.
- **The evidence supports it.** In the trial, changed decisions sat at tiny gaps, often exact ties, and the differences came in whole fp16 rounding steps (#114).
- **It protects future runs.** New hardware, the transformers upgrade (#124) and other models (#112) could each introduce a bug that looks like noise.
- **It costs almost nothing:** a comparison over data we already collect.

**Why a warning and not a failure:** the check is empirical. It shows whether root-change gaps look consistent with the pilot data; it doesn't show what caused any one change. A rare out-of-window root change could still be noise, for example from rounding inside the attention calculation that the router gap doesn't capture. So it flags the run for a person to look at, and the run's report says how many warnings there were.

**The alternative considered:** check only that identical batches match, and report the cross-batch changes with no pass or fail. That's consistent with Taylor's view too, but it gives no signal at all when a change doesn't look like the pilot's.

## Why root changes only

Knock-on changes come from a changed hidden state, not from rounding at that point, so their gaps can be large. In the trial collection (`38ef1da`):

| Changes counted | Number | Share within 0.001 | Largest gap |
|---|---|---|---|
| Root changes | 3,429 | **100%** | **0.00035** |
| First change per token | 14,603 | 97.85% | 0.00446 |

Checking every change, or every first change, would raise warnings for legitimate reasons. Checking root changes asks a narrower question: do the changes with no earlier explanation sit at near-ties, as the pilot's did? Knock-ons are reported, with no pass or fail.

## How the window is computed, for any model

1. **Pilot run.** A separate run from the real collection, with the same settings: the same software versions, hardware, precision, batch size and batch orderings. It may use the same prompts.
2. **Find the root changes.** Keep adding pilot prompts until there are **at least 99** root changes.
3. **Window = 3 × the largest root-change gap** in the pilot.
4. **Record** the window, the pilot run it came from, and the root-change count.
5. **Apply it to the real collection,** never to the pilot that set it. Root changes outside the window are warnings. Knock-ons are reported.

**Where 99 comes from.** It's a heuristic minimum: every model's window rests on at least 99 root changes, so its largest gap isn't set by a handful of cases. The number comes from a simple argument: if root changes were independent draws from one distribution, the chance a new one exceeds the largest of n is about 1 in (n + 1), so n ≥ 99 puts that chance near 1%. Those assumptions haven't been shown to hold here: root changes share prompts, tokens, layers and a baseline ordering (see "Which comparisons"), and the argument concerns one new observation, not the share of a collection's changes that will exceed the maximum. So 99 is a project-wide minimum, not a guarantee about how often warnings occur. The same rule applies to every model.

**Where 3 comes from.** The pilot's largest gap is the largest of a sample, and the real collection may meet rarer near-ties than the pilot saw, for example where its batches or hardware differ from the pilot's. The 3× margin is a heuristic allowance for that. It hasn't been shown to cover all unseen variation, or to stay below the gaps a bug would produce. It's a project-wide choice, set once and not tuned per model.

**Qwen1.5's window.** The trial collection (`38ef1da`), used as a pilot, gives 3,429 root changes (well above 99) and a largest gap of 0.00035036, so a window of **3 × 0.00035 ≈ 0.00105**. It's recorded in `phase_1/near_tie_windows/qwen1.5-moe-a2.7b.json` with a fingerprint of each pilot file, and #60's validator and a separate reference script both reproduce these figures from the trial data. **It's the old trial's result, not the official window.** The trial predates the `position_ids` fix, which changed routing (#114), so its settings aren't the official collection's (step 1). The official collection is validated only with a window from a new pilot on the corrected pipeline: #124's 5.23 determinism run (decided 27 November), whose record replaces this one.

## Which comparisons

**Ordering 0 against each other ordering.** With five orderings, that's four comparisons per dataset. Comparing every pair would give ten, using all the evidence, but it counts the same rounding event more than once: a decision that flipped in ordering 2 shows up again in the comparisons of ordering 2 with 1, 3 and 4. One reference ordering is simpler to explain, and counts each ordering's differences from the baseline once. It doesn't make the gaps independent: every comparison shares the same baseline, prompts, tokens and layers, and the same change can appear against the baseline in more than one ordering. That's why 99 is a heuristic (see "Where 99 comes from"). The trial figures were computed this way.

**Changes are read from the router's recorded choice,** `selected_experts`, not recomputed by sorting `expert_probs`. On an exact tie, which happens here (#114), sorting picks a winner by expert number, while the recorded choice is what the model actually did. Only the recorded choice says which way a tie went. On the trial data the two give the same figures.

## Limitations

- **Empirical, not proof.** The check shows whether root-change gaps look consistent with the pilot data. A warning means "look at this", not "this is a bug"; a change inside the window isn't shown to be rounding, and a small gap doesn't rule out a bug.
- **Root changes are an approximation.** Calling a change a root change assumes nothing earlier explains it. Attention-layer rounding can still differ between orderings without changing any router choice, so a few root changes may be partly knock-on. This is why the margin exists and why the result is a warning.
- **Noise grows with depth.** Small differences compound through the layers (Waleed, #128), so deeper root changes may sit at somewhat larger gaps. The window is taken over all layers; if warnings cluster in the deepest layers, a per-layer window is the next step.
- **Calibration.** The window comes from a pilot, a separate run. If the real collection repeats the pilot's prompts, orderings and settings, its routing is expected to reproduce the pilot's (decision 2: identical batches give identical routing). Its near-tie check then confirms consistency rather than testing new data. What it catches is a difference between the two runs: in code, software or hardware.
- **Units.** Probability gaps depend on how many experts a model has, so a window doesn't transfer between models. That's why each model computes its own. For other models (#112), measuring the gap in the router's raw scores, or in fp16 rounding steps, may make windows easier to compare.
- **Gap definition matters.** Using one ordering's gap instead of the smaller of the two changes the results. The check must state its definition.
- **Trial data** predates the `position_ids` fix, so its window (0.00105) isn't used for official validation; the new pilot in #124 sets the official one.

## Evidence

- #114: the batch-sensitivity finding, near-tie and rounding-step analysis, and the control run showing identical batches match bitwise.
- #128: Waleed's review, which found the cross-token knock-ons and the depth effect.
- `phase_1/docs/experiments/k_scaling.md` (branch `experiment/k-scaling`): the near-tie table and gap definitions.
- #124: the transformers 5.23 pre-test, where changes across versions match batch-order changes (about 2%).
- The root-change figures above come from `data/phase_1_trial_38ef1da/determinism`, comparing ordering 0 with each other ordering and reading changes from `selected_experts`. An earlier version of this document said "every pair of orderings"; that was wrong, and the figures were always from ordering 0 against the others. #60's validator and its separate reference script reproduce them (`test_trial_window.py`).
