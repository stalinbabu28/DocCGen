# Pre-registration: full validation run (the 675 tasks outside the pilot)

Written 2026-12-13, **before any run of this experiment**, including its laptop smoke. Changes after the first run go in a dated "Amendments" section; the text above it is not edited.

## Research question

Does retrieval plus constrained generation (B) improve module selection and argument keys compared with the same small model used directly (raw), on validation tasks that played no part in choosing the prompt?

## Prompts

- **P1 (`no_example`) is the primary prompt.** It was chosen by the selection rule declared in `PRE_REG_PROMPT_AB.md`, on the 150 pilot tasks.
- **P0 (`current`) is a sensitivity analysis**, run because the P1 against P0 differences on those tasks were not significant.
- P2 is not run.

## Tasks

The 825 OOD validation tasks, ordered by SHA-256 of `pilot-1|id`, without the first 150 (the pilot): `task_offset` 150, `n` 675. No test task is used.

## Arms and settings

- Arms: raw, c_oracle, b1_k1, b2_k3, b3_k10, ir_k1, ir_k3, ir_k10, each under P1 and P0 (16 runs).
- Model, revision, 4-bit NF4, CUDA-graph adapter, greedy decoding, 256-token limit, BM25 retrieval, data and documents as in the pilot. Runs differ only in arm, k and prompt.
- Same machine (the Spot L4 VM), one commit for all 16 runs with a clean tree, weights SHA-256 recorded.
- Queues: `vm/full_valid_p1_queue.txt` and `vm/full_valid_p0_queue.txt`.

## Primary analysis (P1 only)

One family of **six tests**, Holm-adjusted together; adjusted p below 0.05 is called significant.

- (a) `module_correct`, b1, b2 and b3 each against raw: paired exact McNemar, two-sided.
- (b) `arg_f1`, b1, b2 and b3 each against raw: paired bootstrap of the mean difference over tasks, **5000 resamples, seed 0**, two-sided p as in `evaluation/ir_report.py`, with the percentile 95% interval.

A failed or unparseable generation counts as wrong (0). `arg_f1` is 0 when the module is wrong, so (b) is not independent of (a).

## Sensitivity analysis (P0)

The same six tests under P0, Holm-adjusted over their own six, labelled sensitivity. They do not change what the primary analysis says.

## Confirmatory: does the prompt choice hold on unseen tasks

P1 against P0, `module_correct`, for b2 and b3: paired exact McNemar, Holm over these **two** tests. b1 is reported beside them and marked **uninformative**: at k = 1 the module is fixed before decoding, so only unparseable output can differ.

## Secondary (descriptive only; no tests)

- IR against B at each k, under each prompt: `arg_f1`, and `key_f1` over the tasks where both decoders selected the gold module, with bootstrap intervals.
- c_oracle is a **diagnostic**. It is given the reference module and is never presented as DocCGen.
- Per run: Ansible Aware, key precision and recall, invented-key rate, duplicate-key rate, `schema_valid`, `yaml_valid`, token-limit rate.
- Latency only as ratios: to raw under the same prompt, and P1 to P0 in the same arm.
- The raw baseline under **both** prompts side by side, with its share of unparseable YAML.

## Exploratory

- For the P0 arms only, the 675 tasks pooled with the 150 pilot tasks (825), from `vm_pab_p0_*` (commit `01721ac`) and `vm_pilot150_ir_*` (commit `70d0e15`, no `prompt` key, which means `current`). Those runs are from other commits, and the pilot tasks were used to choose the prompt. The report pools only if machine, weights, data, documents, adapter and settings match, and otherwise says why it did not.
- Ansible Aware, key precision and recall, invented-key rate and duplicate-key rate were added **post hoc** (after the first pilot had been seen) and are marked exploratory wherever shown. `key_f1` is the same number as `arg_f1`.

## Rates and intervals

Every rate is given with a Wilson 95% interval. The invented-key rate is pooled over keys, so its Wilson interval treats keys as independent; the interval from resampling tasks is given beside it. Means over tasks have bootstrap 95% intervals.

## Known before this run (from the 150 pilot tasks)

- **P1 raw mostly writes unparseable YAML: 126 of 150 pilot outputs.** The primary comparisons are against that baseline, so under P1 the difference between B and raw includes the effect of raw's broken formatting. The P0 sensitivity analysis, where raw parsed in 145 of 150, shows how much of a difference depends on this.
- Raw is never told which modules exist, so B against raw measures retrieval and constraints together. It does not show that constraints improve the model's own choices.

## Laptop smoke

One 8-task run (b2, P1, `task_offset` 150) on the laptop checks task selection only. It generates on 8 of the 675 tasks on another machine. Only task ids are compared; its outputs and scores are not read, and it takes no part in any analysis.

## Analysis

`python -B -m evaluation.full_valid_report` implements this file. It refuses to run if the 16 runs do not match (tasks, arms, commit, hardware, weights hash, data, documents or other settings) or include a pilot or test task, and it never overwrites a report.

## What this cannot show

All metrics are **reference-based proxies** against one documentation-example answer per task; they do not measure whether a task would run or do what was asked. One model, one corpus, one seed. The tasks come from modules held out from the training split (OOD), but this study trains nothing. Results say nothing about the test split.

## Amendments

### Amendment 1, 2026-12-13: overlap with the pilot, and a primary-only report

**Written before any result of this experiment exists.** No `vm_full_*` run had been made or seen. (The 8-task laptop smoke declared above had been run; its outputs and scores have not been read.) The text above is unchanged. Nothing here changes a task, arm, test, family, threshold or resample count.

**1. The held-out check is held out by task, not by module.** Counted from the frozen data alone: 313 of the 675 tasks (46%) have a gold module that is also a gold module of one of the 150 pilot tasks, and 7 have the same query text as a pilot task (lower-cased, spaces collapsed), 3 of those with the same module too. So the confirmatory check of the prompt choice must not be read as holding out modules.

Added, **exploratory and descriptive only** (no p-values, nothing joins a Holm family): the primary comparisons (B against raw under P1) and the confirmatory comparisons (P1 against P0), each on `module_correct` and `arg_f1`, for three subsets:

- (a) tasks whose gold module appears among the pilot's gold modules (313);
- (b) tasks whose gold module does not (362);
- (c) all tasks without the 7 that share a query with a pilot task (668).

P1 against P0 on `arg_f1` exists only here; the confirmatory family stays `module_correct` for b2 and b3.

**2. Primary-only mode** (`--primary-only`), declared now so that a failed P0 queue cannot hold back the primary analysis. It reads only the 8 P1 runs and applies the same checks to them. It gives the primary family, the secondary results for P1, and subsets (a) to (c) for the primary comparisons. The confirmatory and sensitivity sections, the P1 against P0 parts of the subsets and latency ratios, and the pooling of P0 arms are marked **not run**. It writes `full_valid_primary_only.md` and `.json`, so it never takes the place of the full report. The default mode still refuses unless all 16 runs exist. If the P0 runs are completed later, the default report is produced as declared.

**3. Pooled IR numbers** stay exploratory. The pilot's IR runs are from an older commit (`70d0e15`) than its other runs and were not re-run to confirm identical outputs; the report says so beside the pooled numbers.

**Checklist for the report script**

- [ ] Refuses mismatched runs, pilot or test tasks, and uncommitted trees, in both modes.
- [ ] Default mode needs all 16 runs; `--primary-only` needs the 8 P1 runs.
- [ ] Primary family of six and confirmatory family of two are unchanged.
- [ ] Subsets (a) to (c) reported, labelled exploratory, without p-values.
- [ ] Sections that could not be run are printed as "not run".
- [ ] Pooled section labelled exploratory and naming the commits of the pilot's IR and other runs.
- [ ] Never overwrites a report.
