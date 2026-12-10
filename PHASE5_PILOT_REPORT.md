# Phase 5 validation pilot: comparative research report

Pilot date: 2026-12-09. Model: Qwen2.5-Coder-3B-Instruct, revision `488639f1ff808d1d3d0ba301aef8c11461451ec5`, NF4, CUDA-graph adapter in every arm. 150 tasks per arm, the same 150 task IDs in all five arms, drawn from the OOD **validation** part (seed `pilot-1`); the OOD test part was not touched. 750 generations, **0 exceptions**, all five arms exited 0.

All metrics are **reference-based proxies**: a generated task is compared with the one documentation example behind each task. They do not run Ansible and do not measure whether a task does what a requester intended. Arm **C supplies the gold module and is a diagnostic, not a deployable configuration or a competing system.**

## 1. Setup and integrity

| Check | Result |
|---|---|
| Task IDs identical across arms | yes (150 distinct IDs, all in the validation part) |
| Adapter / quantization / revision | `GraphAdapter` / nf4 / 488639f1… in every arm |
| Prompts, retrieval, schemas, decoding rules | unchanged during the pilot (configs differ only in `arm` and `k`) |
| Retrieval identical across B1, B2, B3 | yes (same BM25 top-10 for every task) |
| Exceptions / timeouts | 0 exceptions. No wall-clock timeout exists; each generation is bounded by 256 new tokens, and the slowest task took 10.8 s |
| Incomplete generations | recorded as `budget_exhausted`: A 14, C 8, B1 3, B2 6, B3 9 |
| Code state | commit `11e2bc3` plus uncommitted changes made after it: per-task exception recording in `run_experiment.py`, one line in `score_generation.py`, one test, `pilot_preflight.py`, `pilot_report.py` and the pilot configs. The exact diff and file hashes are in `outputs/pilot/` |
| Hardware condition | AC power, Windows "Best performance" overlay. The GPU ran thermally throttled for the whole pilot (median 88 °C, max 90 °C, SM clock median 1,665 MHz of 2,640 max, software-thermal-slowdown flag in 370 of 394 samples). The state was the same in every arm window (median 1,665 MHz and 88 °C each), so latencies are comparable between arms, but absolute latencies belong to this throttled condition |

The preflight (static and live, 3 tasks per arm) passed before the pilot started.

## 2. Results

### Per-arm quality (n = 150; Wilson 95% intervals)

| Metric | A raw | C oracle (diagnostic) | B1 k=1 | B2 k=3 | B3 k=10 |
|---|---|---|---|---|---|
| YAML valid | 94.7% (142) | 99.3% (149) | 98.7% (148) | 98.0% (147) | 98.0% (147) |
| Schema valid (local validator) | 19.3% (29) [13.8, 26.4] | 98.0% (147) | 98.7% (148) | 96.7% (145) | 96.7% (145) |
| Module correct | **1.3%** (2) [0.4, 4.7] | 99.3% (149) | **28.7%** (43) [22.0, 36.4] | **21.3%** (32) [15.5, 28.6] | **14.7%** (22) [9.9, 21.2] |
| Exact match (module + arguments) | 0.0% (0) [0.0, 2.5] | 1.3% (2) | 0.7% (1) | 0.7% (1) | 0.7% (1) |
| Argument F1, mean % (0 if module wrong) | 0.9 | 63.0 | 20.1 | 15.0 | 10.4 |
| Argument value accuracy, mean % | 0.2 | 23.3 | 9.0 | 6.1 | 4.4 |
| Arg F1 given module correct (tasks) | 70.8 (2) | 63.5 (149) | 70.1 (43) | 70.1 (32) | 71.1 (22) |

Argument metrics are counted as 0 when the module is wrong. The "given module correct" row therefore covers different task subsets in each arm and must not be compared across arms as a quality measure: the B arms' subsets are the tasks BM25 happened to retrieve.

### Retrieval (BM25, same for B1–B3, n = 150)

| Hits@1 | Hits@3 | Hits@5 | Hits@10 | MRR@10 |
|---|---|---|---|---|
| 28.7% (43) [22.0, 36.4] | 42.7% (64) [35.0, 50.7] | 50.0% (75) [42.1, 57.9] | 57.3% (86) [49.3, 65.0] | 0.376 |

### Module selection in the B arms

| Arm | Gold among candidates | Module correct | Correct given gold available | Selection loss (points of 150) |
|---|---|---|---|---|
| B1 k=1 | 43 | 43 | 43/43 = 100% | 0.0 |
| B2 k=3 | 64 | 32 | 32/64 = 50.0% [38.1, 61.9] | 21.3 |
| B3 k=10 | 86 | 22 | 22/86 = 25.6% [17.5, 35.7] | 42.7 |

In B1 there is only one template, so module accuracy equals BM25 Hits@1 by construction. Where BM25's rank-1 candidate was the gold module (43 tasks), the model kept it in 25 tasks with k=3 and in 16 with k=10. When retrieval missed the gold module (64 tasks), every B arm was wrong by construction, while A got none of them either (0/64).

### Latency and tokens (generation time per task, seconds; thermally throttled GPU)

| | A raw | C oracle | B1 | B2 | B3 |
|---|---|---|---|---|---|
| Mean / median / p95 / max | 1.78 / 1.25 / 6.75 / 7.52 | 2.51 / 1.85 / 7.28 / 10.67 | 2.84 / 2.35 / 5.61 / 9.10 | 3.07 / 2.64 / 7.64 / 9.89 | 3.07 / 2.52 / 7.70 / 10.80 |
| Generated tokens, mean / median | 62.2 / 43 | 73.7 / 49 | 79.1 / 60.5 | 84.4 / 69.5 | 82.3 / 67 |
| Total task time | 267 s | 377 s | 426 s | 461 s | 461 s |

Prompt length is identical across arms (mean 110.7 tokens). Peak VRAM 2.25–2.30 GB.

### Failure categories (per task; 0 exceptions in every arm)

| | A raw | C oracle | B1 | B2 | B3 |
|---|---|---|---|---|---|
| wrong module | 78 | 0 | 105 | 115 | 125 |
| module not in corpus / none | 62 | 0 | 0 | 0 | 0 |
| arguments differ (module right, not exact) | 2 | 147 | 42 | 31 | 21 |
| invalid YAML | 8 | 1 | 2 | 3 | 3 |
| exact match (no failure) | 0 | 2 | 1 | 1 | 1 |
| status `budget_exhausted` | 14 | 8 | 3 | 6 | 9 |

### Paired comparisons

**Primary (declared before any result was read):** A against each B arm on module correctness and exact match, exact two-sided McNemar tests, Holm-adjusted over these 6 tests.

| Metric | Comparison | Only B right | Only A right | Difference (points) [paired bootstrap 95%] | Holm-adjusted p |
|---|---|---|---|---|---|
| module_correct | A → B1 | 41 | 0 | +27.3 [20.7, 34.7] | 5.5e-12 |
| module_correct | A → B2 | 30 | 0 | +20.0 [14.0, 26.7] | 9.3e-9 |
| module_correct | A → B3 | 20 | 0 | +13.3 [8.0, 18.7] | 7.6e-6 |
| exact_match | A → B1 / B2 / B3 | 1 / 1 / 1 | 0 | +0.7 [0.0, 2.0] each | 1.0 |

**Exploratory (unadjusted; not confirmatory):**

| Comparison | Metric | Only later arm right | Only earlier arm right | Difference (points) [bootstrap 95%] | Unadjusted p |
|---|---|---|---|---|---|
| A → B1 | schema_valid | 119 | 0 | +79.3 [72.7, 86.0] | < 1e-6 |
| B1 → B2 | module_correct | 7 | 18 | −7.3 [−14.0, −1.3] | 0.043 |
| B2 → B3 | module_correct | 4 | 14 | −6.7 [−12.0, −1.3] | 0.031 |
| B1 → B3 | module_correct | 6 | 27 | −14.0 [−21.3, −7.3] | 0.0003 |
| B1 → B3 | arg_f1 | n/a | n/a | −9.7 [−14.9, −4.8] | n/a |
| A → C | module_correct | 147 | 0 | +98.0 [95.3, 100.0] | diagnostic |

If the three B-versus-B module tests were treated as a family (Bonferroni), only B1 versus B3 (adjusted p ≈ 0.001) would remain below 0.05. The full per-metric list is in `outputs/pilot/pilot_tables.md`.

## 3. What the results show

1. **Against the same raw model, retrieval plus constrained decoding raised module accuracy and structural validity.** Module accuracy rose from 1.3% to 14.7–28.7%, and schema validity from 19.3% to 96.7–98.7%. The paired test on module correctness is overwhelming (Holm p < 1e-5 for every B arm): in no task was the raw model right and a B arm wrong.
2. **The raw baseline fails mainly by inventing modules.** 62 of 150 outputs name modules that do not exist in the documented corpus (for example `ansible.builtin.networkos_security_group_rule`, `ansible.builtin.dns_monitor`), and its two correct modules are the built-ins `unarchive` and `fail`. It also invents arguments: 47 of its outputs contain options the written module does not document (`unknown_option`). The tasks are dominated by vendor-collection modules that a 3B model cannot guess from a one-line request.
3. **The module-accuracy gain is a retrieval effect, not a sign that the model chooses better.** B1 has one template, so its module accuracy equals BM25 Hits@1 exactly (43/150). Beyond that, accuracy fell as k grew (28.7% → 21.3% → 14.7%) even though the gold module was available more often (43 → 64 → 86 tasks). The model picked the gold module in 50% of the 64 tasks with k=3 and 26% of the 86 with k=10.
4. **Schema validity is largely guaranteed by the grammar.** The high B-arm figures (and C's 98%) show the constraint works. They do not show the model got better. The few failures are truncated generations (`budget_exhausted`) missing a required field.
5. **No arm achieves meaningful exact match** (0–1.3%, at most 2 tasks of 150), so exact match cannot separate the arms. Queries are one-line task names while the reference values (hostnames, ids, passwords) come from documentation examples, and the model fills in placeholders or invented values. Even the oracle arm gets 2 of 150 exact and 23% argument-value accuracy.
6. **With the correct module supplied (C), arguments remain the weak point.** Schema validity is 98% and arg F1 is 63%, but value accuracy is 23%: the model chooses plausible option names but not the reference values. This is where a better model, or documentation in the prompt, could matter.
7. **Cost:** DocCGen arms took about 1.4–1.7× the raw arm's time per task (2.5–3.1 s against 1.8 s), partly because they produce longer, complete outputs (62 tokens mean for A, 74–84 for the others). The B3 per-step cost was about 40 ms against 31 ms for raw (a mean over all steps, including each task's prefill).

### Why selection among candidates is weak (diagnosis from the saved traces)
- The first content token is where the module is effectively chosen, and the grammar overrode the model's own first-token preference in 129 of 150 tasks (C), 128 (B1), 122 (B2) and 104 (B3). In B3, the model wanted `ansible` as the first token in 89 of those 104 overrides: its prompt example is `ansible.builtin.package`, and `ansible.builtin` is the most common prefix it knows.
- With `ansible` ruled out, the choice among the remaining first tokens is made at a point where the model has seen nothing that tells the candidates apart: the retrieved documentation is not in the prompt, and greedy decoding commits to a token before the rest of each name is visible. The picks are close to unrelated to BM25 rank (in B3 wrong picks land on rank 10 in 15 tasks and on rank 1 in 8).
- This is a hypothesis consistent with the traces, not a tested mechanism. Untested alternatives include the authors' beam search over template selection, a prompt without the `ansible.builtin` example, a fine-tuned model, and documentation in the prompt.

## 4. What the results do not establish

- **They do not show that DocCGen's decoding improves the model's own module choice.** The only comparison against the raw model is confounded: the B arms were told which module names exist and the raw model was not. Retrieval supplied the names, and the constraint stopped invention. The planned arm with retrieved documentation in the prompt but no constraints (not run, per instruction) is the experiment that could separate retrieval context from constrained decoding.
- **They do not show an improvement in end-to-end task correctness.** Exact match is about 0–1% everywhere, so the pilot cannot tell the arms apart on it.
- **They do not support a claim that more candidates are better.** In this setting k=1 gave the highest module accuracy, but this reflects the current implementation (greedy decoding, zero-shot model, no documentation in the prompt), not the method in general.
- **Statistical caveats.** One model, one sample of 150 development tasks, and one seed. The primary tests are valid for this sample only. The comparison of B arms against each other and everything involving C is exploratory. The p-values use the paired structure but assume tasks are independent, while tasks sharing a module family or vendor are probably correlated, which would make intervals too narrow.
- **They do not generalize beyond this data.** The tasks come from documentation examples (16,485 of 16,493 frozen queries), not real user requests, and 57% have the gold module in BM25's top 10. The paper fine-tunes its models, while this model is used zero-shot. The paper's numbers are not a target here.
- **Schema validity is from the local validator,** not the paper's Schema Correct and not execution.
- **Latencies** were measured on a thermally throttled laptop GPU with the graph adapter and are not portable.

## 5. Recommended next steps (for review, not started)
1. Run the deferred arm with retrieved documentation in the prompt and no constraints, to separate retrieval context from constrained decoding.
2. Investigate module selection, for example the authors' 5-beam template selection or a prompt change, as separate pre-declared experiments on the validation part.
3. Add a metric that does not depend on matching documentation-example values, since exact match is uninformative here.
4. Repeat on the other two models only after the above, and keep the test split locked until the protocol is fixed.

## 6. Files
- Per-arm outputs, token traces, retrieval top-10 and candidates, scores and run metadata: `outputs/experiments/pilot150_{raw,c_oracle,b1_k1,b2_k3,b3_k10}/` (`results.jsonl`, `scores.jsonl`, `summary.json`, `meta.json`).
- Combined tables and paired per-task table: `outputs/pilot/pilot_tables.md`, `pilot_tables.json`, `pilot_paired_tasks.csv`.
- Conditions and audit: `outputs/pilot/manifest.json`, `gpu_telemetry.csv`, `logs/`, `uncommitted_diff.patch`, `uncommitted_files.txt`, `code_sha256.txt`.
- Code: `evaluation/pilot_preflight.py`, `evaluation/pilot_report.py`, `configs/qwen25coder3b_*_pilot150.json`.
