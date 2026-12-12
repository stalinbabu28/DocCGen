# Pre-registration: prompt A/B (P0, P1, P2)

Written 2026-12-12, **before any generation with P1 or P2 existed** and before any run of this experiment. Changes after the first run go in a dated "Amendments" section; the text above it is not edited.

## Hypothesis

The worked example in the current prompt (`ansible.builtin.package`) biases the choice of the module's first token, and so which module is chosen.

Evidence so far, all from the 150-task VM pilot with the current prompt:

- The raw arm wrote an `ansible.builtin.*` module in 79 of 150 tasks. The references use one in 2.
- The constrained arms chose `ansible.builtin.*` in 5 (B1), 7 (B2) and 14 (B3) tasks, against the same 2.

That the example causes this has not been tested.

## Variants (config key `prompt`)

| Id | Value | Model input |
|---|---|---|
| P0 | `current` | Today's chat message: instruction plus example; the answer starts with `name: <query>` |
| P1 | `no_example` | Same chat wrapper and instruction, with the example removed |
| P2 | `bare` | The paper's prompt, appendix A.1.5, dictionary form: no chat template and no instruction. The input is the text `name: <query>` and a newline, which the model continues |

## Arms, data and settings

- Arms: raw, c_oracle, b1_k1, b2_k3, b3_k10, each with every variant (15 runs). IR is left out: it selects the same module as B.
- Development set: the 150 pilot tasks (OOD validation, seed `pilot-1`).
- Held-out set: the other 675 OOD validation tasks, positions 151 to 825 in the same seeded order. They are not run or looked at until the prompt is frozen.
- The test part is not used.
- The 15 runs differ only in arm, k and prompt. Same machine (the Spot L4 VM), same commit with a clean tree, same model weights (SHA-256 recorded), data, documents and adapter.
- No stop rule is added for any variant. Decoding ends as it does today: the raw arm on an end token or the 256-token limit; the constrained decoder also when, with all required keys written, the model starts a blank line or a new list item.

## Primary outcome

`module_correct` for B1, B2 and B3 (parsed output; an unparseable or failed generation counts as wrong).

Six paired exact McNemar tests: P1 against P0 and P2 against P0, for each of B1, B2 and B3, two-sided, Holm-adjusted over all six. Adjusted p below 0.05 is called significant.

## Secondary outcomes (descriptive only; no tests)

- Share of `ansible.builtin.*` modules written by the raw arm.
- Ansible Aware (partial credit 0.5).
- `key_f1`, `key_f1` given the module is correct, `key_precision`.
- `schema_valid`, `yaml_valid`.
- Token-limit rate: share of tasks ending with `budget_exhausted`.
- Latency, only as a ratio to P0 in the same arm.

`key_f1`, `key_precision` and Ansible Aware were added **post hoc**, after the pilot had been seen.

## Selection rule (declared before results)

1. For each variant take the mean `module_correct` over B1, B2 and B3 on the development set.
2. If the best variant is within 1 percentage point of P2 (the paper's prompt), choose **P2**.
3. Otherwise choose the best. An exact tie between P1 and P0 goes to P1 (order of preference: P2, P1, P0).

The chosen prompt is frozen for the later 675-task run. The rule uses the means only; it does not depend on the McNemar results. Selection uses development data only, so development numbers for the chosen prompt are optimistic and will not be reported as its performance.

## Determinism check

P0 repeats the settings of the existing `vm_pilot150_*` runs, so on the same machine its outputs are expected to be identical to theirs. Any difference is reported, per arm, whatever its size. It does not change the rules above.

## Analysis

`python -B -m evaluation.prompt_ab_report` implements this file. It refuses to run if the 15 runs do not match (tasks, arms, commit, hardware, weights hash, data, documents or other settings) and never overwrites a report.

## What this cannot show

One model (Qwen2.5-Coder-3B-Instruct, 4-bit), one seed of tasks, reference-based proxy metrics. It does not show that any prompt is better for other models or for real-world use. P2 gives an instruct-tuned model raw text, which differs from the paper's fine-tuned base model.

## Amendments

### 2026-12-12: after the 8-task laptop smoke, before any of the 15 runs

No design, outcome or rule above is changed.

What had been seen when this was added: an 8-task smoke on a laptop (not the machine of the experiment), on the first 8 development tasks, with P0 (B2) and P2 (B2 and raw). P1 had not been run. P2 results have therefore been observed on 8 of the 150 development tasks, including their scores (module correct: P0 B2 1/8, P2 B2 3/8, P2 raw 0/8). These are too few to support any conclusion.

End behaviour seen with P2:

- Raw: 8 of 8 reached the 256-token limit. The outputs were not Ansible tasks (other kinds of YAML, sometimes program code). None started a second task at the top level.
- B2: 7 of 8 ended on an end token and 1 reached the limit. In all 7 the model's preferred token was not an end token: the grammar rejected the higher-ranked tokens and an end token was the next legal one (ranked 43rd to 837th). The model keeps adding parameters until few legal choices remain, so P2 outputs are long. This may lower `key_precision`, `key_f1` and raise latency for P2.

Clarification of "No stop rule": besides a blank line or a new list item, the constrained decoder also treats text outdented past the task as the end of the task. This is existing behaviour for all variants.
