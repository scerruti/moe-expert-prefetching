# GSM8K Grouping Strategy & Research Hypothesis

> **Optional Phase 2 experiment.** These notes describe the original hypothesis.
> Phase 1 collects all prompts without grouping them. The [Phase 2 plan](https://github.com/scerruti/moe-expert-prefetching/issues/112)
> compares domains independently of this experiment.

## Overview

Do problems of similar complexity use the same experts? The [eight groups](gsm8k_groups.json)
cover the 7,473 GSM8K **training** examples. The grouping features come from
reference answers. The model sees only the questions.

To compare groups, join each `sample_indices` entry to `sequence_id` in
`full/gsm8k.parquet`. For example, index 6 maps to `gsm8k-train-00006`.
Test indices start at zero again and have no group assignments.

## How the groups were formed

The script counts reasoning steps in each reference answer. Of the 7,473
answers, 1,961 take two steps, 3,808 take three or four, and 1,704 take five
or more. It then groups answers by the largest number they contain.

| Largest number | Share of training examples |
| --- | ---: |
| Below 10 | 1.8% |
| 10 to below 100 | 44.5% |
| 100 to below 1,000 | 37.5% |
| 1,000 or more | 16.2% |

Three- and four-step solutions account for half the examples. Within that
category the script also counts the numbers in the answer to split large groups.

### Algorithm

**Iteration 4: Refined Hybrid Grouping**
```
For each sample:
  step_category = categorize_steps(reasoning_steps)
  magnitude_category = categorize_magnitude(max_number)
  
  if step_category == "3-4":  # Dominant category
    operand_category = categorize_operands(count)
    group_key = (step_category, magnitude_category, operand_category)
  else:
    group_key = (step_category, magnitude_category)

# Greedy assignment: assign each key to group with smallest size
```

In the original comparison, the largest group had 2.56 times as many
examples as the smallest. Using only steps and magnitude gave a ratio
of 2.61. The [development notes](gsm8k_grouping_process.md) record all five iterations.

## Proposed analysis

Compare how often each expert appears in `selected_experts` at each layer,
both within and across groups. Compare the same token IDs at similar positions
to check whether differences persist after accounting for the wording and
length of the questions.

The original proposal below predates collection. Its overlap thresholds and
likelihood estimates are untested hypotheses. They have no role in deciding
whether a Phase 1 run passes validation.

<details>
<summary>Original research hypothesis and proposed thresholds</summary>

### Primary Question
**Do problem complexity characteristics (steps, magnitude, operands) correlate with MoE expert activation patterns?**

### Hypothesis
Groups with similar complexity characteristics will:
1. **Internally consistent:** Activate similar sets of experts within the group
2. **Between-group divergent:** Activate different expert sets across groups
3. **Measurable partitioning:** Experts will show >80% within-group similarity, <50% between-group similarity

### Theoretical Basis

**Why grouping by complexity should activate different experts:**

1. **Problem structure determines solution strategy**
   - 2-step problems: Direct calculation paths
   - 5+ step problems: Multi-stage reasoning, intermediate steps
   - Different strategies → different token sequences → different expert routing

2. **Magnitude affects token distributions**
   - Small numbers (10-100): Tokens like "five", "hundred", common operations
   - Large numbers (>1000): Tokens like "thousand", more complex operations
   - Token distributions determine router gate attention → expert selection

3. **Operand complexity reflects reasoning depth**
   - Few operands: Simple pairwise operations
   - Many operands: Aggregation, accumulation, repeated operations
   - More complex sequences → activate deeper, more specialized experts

**Why this might NOT work:**

1. **Router learns from token embeddings, not problem semantics**
   - Our grouping is problem-level; router sees token-level patterns
   - Same token might appear in different complexity groups

2. **Expert activation might be driven by other factors**
   - Token position, context length, operation type
   - Not problem magnitude or step count

3. **Overlap could be substantial**
   - Groups might activate 70-80% overlapping expert sets
   - Only 20-30% expert variance between groups

### What to Measure

Compute these summaries from the collected rows for each group.
```
Expert Activation Matrix:
  [group_id, layer, token_position, top_k_experts, activation_scores]

Aggregated Statistics:
  - Expert frequency per group (which experts used how often)
  - Layer-wise expert usage (do different layers show different patterns)
  - Token-to-expert mappings (does same token activate same expert across groups)
  - Within-group expert overlap (consistency)
  - Between-group expert divergence (distinctness)
```

### Success Criteria

**Strong support for hypothesis:**
- Within-group expert overlap: >85% (samples in group activate similar experts)
- Between-group expert overlap: <50% (different groups activate different experts)
- Clear expert specialization by group

**Weak support (results still valuable):**
- Within-group overlap: 70-85%
- Between-group overlap: 50-70%
- Suggests partial expert specialization or other factors driving routing

**No support (research pivot):**
- Within-group overlap: <70%
- Between-group overlap: >70%
- Indicates grouping strategy doesn't correlate with expert activation
- Router might be routing on other features (not problem complexity)

## Expected Outcomes

### Scenario 1: Grouping Validates (High Probability)
- Groups show distinct expert activation patterns
- Step count strongest signal: 5+ step problems activate notably different experts
- Magnitude provides secondary differentiation
- Result: Confirms grouping strategy is effective for Phase 2+ research

### Scenario 2: Partial Validation (Medium Probability)
- Groups show some expert differentiation but not strong
- Suggests other factors (token length, operation type) also matter
- Grouping helps but isn't sufficient alone
- Result: Need additional grouping dimensions for Phase 2

### Scenario 3: Grouping Doesn't Validate (Lower Probability)
- Expert activation largely independent of problem complexity
- Router might be optimizing for other properties (efficiency, load balancing)
- Grouping doesn't correlate with expert specialization
- Result: Research pivot to other grouping approaches (by operation type, domain, etc.)

## Implications

**If validated:** 
- Problem complexity naturally partitions expert specialization
- Can use complexity-based grouping for downstream analysis
- Suggests MoE routers learn meaningful problem semantics

**If partially validated:**
- Complexity is one factor among several
- Need multi-dimensional grouping for future phases
- Router learns hybrid of semantic and distributional features

**If not validated:**
- Current grouping strategy doesn't drive expert activation
- Need different hypothesis about router specialization
- Explore operation-based, domain-based, or empirical clustering

</details>

## Reproducing the assignments

The [experiment script](gsm8k_grouping.py) uses the [GSM8K loader](../../../phase_1/scripts/dataset_loaders.py).
To reproduce the assignments, run `python phase_2/experiments/gsm8k/gsm8k_grouping.py`
from the repository root. Compare `/tmp/gsm8k_groups_final.json` with [gsm8k_groups.json](gsm8k_groups.json).
