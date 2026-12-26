# Handoff

Where the project stands and what to do next, for anyone picking up work here, person or agent. Read this before you start.

**Last updated:** 25 December 2026. GitHub is the source of truth: if this file and an issue disagree, follow the issue and fix this file.

## Where we are

- **Phase 1 (collect routing traces):** the collector and the determinism check are on `main`. The official collection ([#135](https://github.com/scerruti/moe-expert-prefetching/issues/135)) has not run. A full rehearsal passed on 27 November from a development branch, so its data is not the official dataset.
- **Phase 2 (compare routing between math and programming prompts):** planned as seven issues in small slices ([#112](https://github.com/scerruti/moe-expert-prefetching/issues/112)). No code yet.
- **Phases 3 to 5:** not started. See the [system design](SYSTEM_DESIGN.md#3-five-phase-implementation-roadmap).

## Stop: `main` is on hold

[PR #147](https://github.com/scerruti/moe-expert-prefetching/pull/147) is waiting for its GPU run at `cb868bc`. Until it merges, **don't push to its branch or merge anything into `main`**. Either one changes the commit and means another GPU run. The [request on the PR](https://github.com/scerruti/moe-expert-prefetching/pull/147#issuecomment-8080291054) has the steps.

Opening and reviewing other PRs is fine. Remove this section once #147 has merged.

## Order of work

1. **CI gates and hashed locks:** [#123](https://github.com/scerruti/moe-expert-prefetching/issues/123), PR #147. Needs the GPU run, the result recorded, and an approval.
2. **Triton setting, then the run manifest:** [#133](https://github.com/scerruti/moe-expert-prefetching/issues/133) (PR #143), then [#134](https://github.com/scerruti/moe-expert-prefetching/issues/134) (PR #160). PR #160 contains #143, so review #143 first.
3. **Transformers 5.23 upgrade:** [#124](https://github.com/scerruti/moe-expert-prefetching/issues/124). Waits for #123. Also closes #72 and #80.
4. **Data-quality check for probabilities:** [#145](https://github.com/scerruti/moe-expert-prefetching/issues/145). Waits for #134.
5. **Pilot run on transformers 5.23,** which sets Qwen's near-tie window.
6. **Official collection:** #135. Waits for everything above.

Phase 2 starts with slice 28.1 of [#28](https://github.com/scerruti/moe-expert-prefetching/issues/28). It uses synthetic data, so it doesn't wait for the official collection, but it does reuse code from #134 and #145. Its PR opens once both have merged.

## Open pull requests

| PR | Issue | State | Next step |
| --- | --- | --- | --- |
| [#147](https://github.com/scerruti/moe-expert-prefetching/pull/147) | #123 | Draft | GPU run at `cb868bc` |
| [#163](https://github.com/scerruti/moe-expert-prefetching/pull/163) | #161 | Draft | Merge after #147 |
| [#143](https://github.com/scerruti/moe-expert-prefetching/pull/143) | #133 | In review | Review |
| [#160](https://github.com/scerruti/moe-expert-prefetching/pull/160) | #134, #66 | In review | Review after #143 |
| [#150](https://github.com/scerruti/moe-expert-prefetching/pull/150) | #122 | Approved, GPU tests passed | Merge after the hold, then close #122 by hand |
| [#152](https://github.com/scerruti/moe-expert-prefetching/pull/152) | #137 | Approved | Merge after the hold |
| [#158](https://github.com/scerruti/moe-expert-prefetching/pull/158) | #142 | Approved | Merge after the hold |
| [#151](https://github.com/scerruti/moe-expert-prefetching/pull/151) | #110 | Changes made in `32a28f5` | Review again, then merge after the hold |
| [#155](https://github.com/scerruti/moe-expert-prefetching/pull/155) | #153 | Changes requested | Say `Refs #153`, add two failure tests |
| [#156](https://github.com/scerruti/moe-expert-prefetching/pull/156) | #154 | Changes requested | Say `Refs #154`, refuse fewer than two orderings |
| [#157](https://github.com/scerruti/moe-expert-prefetching/pull/157) | #10 | Changes requested | Merge after #155 and #156, and close #153 and #154 from it |
| [#139](https://github.com/scerruti/moe-expert-prefetching/pull/139) | #131 | In review | Review |
| [#144](https://github.com/scerruti/moe-expert-prefetching/pull/144) | none | In review | Review |
| [#132](https://github.com/scerruti/moe-expert-prefetching/pull/132) | none | In review | Review |
| [#71](https://github.com/scerruti/moe-expert-prefetching/pull/71) | none | Out of date | Decide whether to close it: it describes October's status |

**Free to start:** [#121](https://github.com/scerruti/moe-expert-prefetching/issues/121), assigned to `dicelniker`. For the current list, filter issues by the `Ready` label.

## Decisions to keep

- **Model:** Qwen1.5-MoE-A2.7B in unquantized fp16, top-4 of 60 experts. See the [model decision](PHASE_1_MODEL_DECISION.md).
- **Determinism:** identical batches must match bit for bit. Different batches may change near-ties only. See the [determinism decision](https://github.com/scerruti/moe-expert-prefetching/blob/main/phase_1/docs/determinism_check.md).
- **Versions:** exact pins in `requirements.txt`. The official collection runs on transformers 5.23, after #124.
- **Phase 2 scope:** Qwen only, on issues #28 to #38. Issues #40 to #50 are closed duplicates.

## How we work

Tests, failure handling and CI rules are in [CONTRIBUTING.md](CONTRIBUTING.md). Issues and PRs also follow these:

**Titles:** `[I-<issue number>] <what it does>`, in sentence case, starting with a verb. A PR uses its issue's number. With no issue, it uses its own number. Don't repeat the number at the end.

**Assignees:** every issue and PR has one. A PR goes to its author, and an issue goes to whoever is doing the work.

**Labels:**

| Kind | Labels | Rule |
| --- | --- | --- |
| Area | `Phase 1: …`, `Phase 2: …`, `CI`, `Dependencies`, `Developer Tools`, `Performance` | At least one, where one fits |
| Type | `Type: …`, plus `bug` for defects | At least one |
| Priority | `P0` (now) to `P3` (later) | One, on open items |
| Order | `Order NN` | Issues only: position within the priority |
| Status | See below | At least one on open items, none once closed |

| Status | Meaning |
| --- | --- |
| `Ready` | Nothing blocks it |
| `Blocked` | Waiting for another issue or PR |
| `On Hold` | Paused by a project decision |
| `Needs Triage` | Scope or need is unclear |
| `Needs Review` | Has a PR that isn't approved |
| `Needs GPU Validation` | GPU tests must pass at the PR's final commit |
| `Awaiting Merge` | Approved, with its evidence in place |

## Keeping this file current

Update it in the PR that changes the picture: when work merges, gets blocked, or a decision is made. Change the date at the top, and delete what no longer applies.
