# Pre-declared analysis: the "Base + IR" arm against DocCGen

Written 2026-12-10, **before any IR generation existed**. Commit this file before the IR runs so that its date can be checked. Changes after results are seen must be listed at the end as deviations.

## What is already known

This is not a blind plan on one side: the B arm results (laptop and VM pilots) have been read. No output of the new arm had been produced when this was written.

## The arm

Paper §5.2, "Base + IR": the model must follow the template of one of the k retrieved libraries (library selection, §3.4), and is not held to the schema afterwards. Arm name `ir`; configs `ir_k1`, `ir_k3`, `ir_k10`.

Fixed engineering decisions:

1. Library selection is the B arm's own code and token choice, up to and including the token that writes the colon of the module line. If that token carries further characters, they are judged as in the B arm. The chosen module is therefore the same as B's by construction.
2. After that token, decoding is plain greedy from the same token ids, as in the raw arm. Nothing is masked and there are no rewinds.
3. It stops at an end token, or when selection steps plus free tokens reach `max_new_tokens` (256).
4. The output is post-processed like the raw arm's (a code fence and what follows it are dropped).

Prompt, model, quantization, data, task IDs and scoring are unchanged. The retrieved documentation is not in the prompt.

## Data and conditions

- The 150 pilot validation task IDs (`pilot-1` seed, OOD validation part). The test part is not used.
- IR runs: `outputs/experiments/vm_pilot150_ir_k{1,3,10}`. Comparators: the existing `vm_pilot150_b1_k1`, `b2_k3`, `b3_k10`.
- All six on the same machine (hostname `doccgen-vm`, NVIDIA L4), same model revision, data manifest and documents hash. If the machine is not available, the B arms are re-run with the IR arms on the replacement.
- The B runs were made at commit `e0a7bd9`; the IR runs will be at a later commit. The B arm was checked to be token-identical after the code change (8-task run, on the laptop).
- No task is excluded. An exception counts as a failure on every metric.

## Primary comparisons

B_k against IR_k at each k in {1, 3, 10}, paired by task, two-sided. Two families of three tests, each Holm-adjusted over the three k values:

1. **`schema_valid`**: exact McNemar test on the discordant pairs.
2. **`arg_f1`** (0 when the module is wrong or cannot be read): mean paired difference B − IR with a paired bootstrap 95% interval (5,000 resamples, seed 0, `pilot_report.bootstrap_difference`). For Holm adjustment the two-sided bootstrap p-value is 2 × min(share of resampled means ≤ 0, share ≥ 0), with one added to each count and to the total, capped at 1.

A difference is called significant when its Holm-adjusted p is below 0.05. Counts, differences and intervals are reported whether or not it is.

## Check, not a finding: module choice

- The decoder's chosen module (`module` in `results.jsonl`) should be identical between B_k and IR_k for every task. Any difference is reported as a fault or nondeterminism to explain.
- The scored `module_correct` can still differ: the scorer records no module when the YAML does not parse, and IR's free text may not parse. Such differences are reported with their cause and are not treated as evidence about module selection.

## Exploratory (unadjusted, never called significant)

`yaml_valid`, `required_ok`, `exact_match`, argument value accuracy, violation codes, `budget_exhausted` counts, latency, and IR_k against raw.

## Limits stated in advance

- One model, 150 development tasks drawn from documentation examples, reference-based proxy metrics.
- `schema_valid` is largely guaranteed by the grammar in B, so a gain there shows that the constraint works, not that the model improved.
- The first 8 of the 150 tasks may be generated on the laptop as an engineering smoke run of the new arm. It is used to check mechanics only; no design decision above may change because of its quality.

## Log

- 2026-12-10, after the code and this file were written: the 8-task laptop smoke run of `ir_k3` was done. Library selection matched B2 on 8 of 8 tasks. 4 of the 8 outputs reached the token limit, repeating keys. Nothing above was changed.

## Deviations

None.

---

## AMENDMENT 1: made before any VM run of the IR arm, after seeing the 8-task laptop smoke

Dated 2026-12-10. The text above is left as first written. What had been seen when this was added: the B arm results of both pilots, and the 8-task `ir_k3` smoke run (library selection matched B2 on 8 of 8; 4 of 8 outputs reached the token limit in runaway repetition: one repeated an exact key, the others ever-longer key names or list items). No IR run on the 150 tasks existed. **The secondary metrics below were chosen because of what the smoke run showed**, so they are not blind.

### Module selection

- Module selection is compared using the **module the decoder selected**, which it records from its own state (`module` in `results.jsonl`, together with the selection trace), not the module read from the finished YAML. The check is that B_k and IR_k selected the same module on every task, and that the IR trace equals the start of the B trace.
- The parse-based `module_correct` of the scorer is **reported separately**.

### New secondary metrics

Reported for A, B1, B2, B3, IR1, IR3 and IR10, as counts and percentages of the 150 tasks. **Descriptive only: no hypothesis tests, no intervals on differences, no significance statements.**

1. **Token limit:** the output reached the 256-token limit (`status` is `budget_exhausted`).
2. **Duplicate keys:** some YAML mapping in the output has the same key twice. YAML loaders accept this silently, so it is read from the parse tree. If the whole output does not parse, the longest run of complete lines from the start that does parse is examined.
3. **YAML invalid:** the scorer's `yaml_valid` is false.

### Details of the analysis code (`evaluation/ir_report.py`), fixed with this amendment

- Tasks are paired by ID and resampled in the order of the run's `task_ids`.
- The report is refused unless all seven runs have the same 150 task IDs, part `valid`, model revision, data manifest hash, documents hash, quantization, adapter, hostname and GPU, and each IR config equals its B config apart from `arm` and `notes`.
