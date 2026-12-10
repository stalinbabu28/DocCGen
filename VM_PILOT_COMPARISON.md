# Phase 5 pilot on a second machine: NVIDIA L4 VM against the laptop

Written 2026-12-10 from the saved runs; no model was run. Laptop runs: `outputs/experiments/pilot150_*`. VM runs: `outputs/experiments/vm_pilot150_*`. Read with `PHASE5_PILOT_REPORT.md`.

This is a **reproducibility check, not a second sample**: same 150 development tasks, same model, different hardware and operating system. It says nothing new about other tasks, and the two sets of p-values must not be pooled or counted as independent evidence. All metrics are reference-based proxies, and arm C is a diagnostic.

## Summary

- Integrity checks pass. Zero exceptions in all 1,500 generations (750 per machine).
- Outputs are identical for 69–75% of tasks in each arm. The decoder chose a different module in 1 task (B2 and B3 only), wrong on both machines.
- Module correct is higher by one task in C, B2 and B3 on the VM. All three are the same task, where the laptop output was cut off at the token limit into invalid YAML; the chosen module was the same.
- The primary conclusions hold. One exploratory result weakens: B1 against B2 on module correct has unadjusted p = 0.076 on the VM (0.043 on the laptop).

## 1. Integrity

| Check | Result |
|---|---|
| Task IDs | same 150 IDs, same order, in all ten runs |
| Configs | identical except `model_path`, `data_dir`, `docs_root` |
| Data manifest hash | `e5260c851539…` in all ten runs |
| Documents hash | VM: `6ea5e1a9d7bd…`, 9,387 files. Laptop pilot did not record one; the laptop folder hashed to the same value on 2026-12-10 |
| Model revision (`meta.model`) | `488639f1ff808d1d3d0ba301aef8c11461451ec5` in all ten runs |
| Retrieval | BM25 top-10 and candidate lists identical across machines for every task |
| VM machine | all five arms: hostname `doccgen-vm`, GPU `NVIDIA L4` (driver 580.196.07) |
| Laptop machine | RTX 4050 Laptop (driver 610.88); hostname was not recorded then |
| Software | same pinned package versions; Python 3.11.9 (laptop), 3.11.18 (VM) |
| Code | laptop `11e2bc3` plus uncommitted changes; VM `e0a7bd9`, clean. `pipeline/` and `score_generation.py` match the hashes saved at the laptop pilot; the runner changed (paths, resume, metadata) |
| Exceptions | 0 in every arm on both machines |

### `"revision": null` in the load log

It does not affect which model ran, and the laptop pilot shows the same. That field comes from Transformers, which fills it only when loading through the Hub cache; both machines load from a plain folder. The recorded revision comes from `DOWNLOAD_INFO.json` inside the model folder.

The limit: that file is a statement of what was downloaded, copied along with the folder. **The weight files themselves were not hashed on either machine.** Running `sha256sum *.safetensors` in both model folders and comparing would close this.

## 2. VM results (same tables as the pilot report)

### Per-arm quality (n = 150; Wilson 95% intervals in brackets)

| Metric | A raw | C oracle (diagnostic) | B1 k=1 | B2 k=3 | B3 k=10 |
|---|---|---|---|---|---|
| YAML valid | 96.7% (145) | 100.0% (150) | 99.3% (149) | 99.3% (149) | 96.7% (145) |
| Schema valid (local validator) | 20.0% (30) [14.4, 27.1] | 97.3% (146) | 99.3% (149) | 98.0% (147) | 95.3% (143) |
| Module correct | 1.3% (2) [0.4, 4.7] | 100.0% (150) | 28.7% (43) [22.0, 36.4] | 22.0% (33) [16.1, 29.3] | 15.3% (23) [10.4, 22.0] |
| Exact match | 0.0% (0) | 1.3% (2) | 0.7% (1) | 0.7% (1) | 0.7% (1) |
| Argument F1, mean % (0 if module wrong) | 0.9 | 62.6 | 20.1 | 15.3 | 10.8 |
| Argument value accuracy, mean % | 0.2 | 22.9 | 8.8 | 5.7 | 4.4 |
| Arg F1 given module correct (tasks) | 70.8 (2) | 62.6 (150) | 70.2 (43) | 69.8 (33) | 70.4 (23) |

Argument metrics are 0 when the module is wrong, so the "given module correct" row covers different tasks in each arm.

### Retrieval (BM25, same for B1–B3)

| Hits@1 | Hits@3 | Hits@5 | Hits@10 | MRR@10 |
|---|---|---|---|---|
| 28.7% (43) | 42.7% (64) | 50.0% (75) | 57.3% (86) | 0.376 |

### Module selection in the B arms

| Arm | Gold among candidates | Module correct | Correct given gold available | Selection loss (points of 150) |
|---|---|---|---|---|
| B1 k=1 | 43 | 43 | 43/43 = 100.0% [91.8, 100.0] | 0.0 |
| B2 k=3 | 64 | 33 | 33/64 = 51.6% [39.58, 63.37] | 20.7 |
| B3 k=10 | 86 | 23 | 23/86 = 26.7% [18.53, 36.95] | 42.0 |

### Latency and tokens

|  | A raw | C oracle (diagnostic) | B1 k=1 | B2 k=3 | B3 k=10 |
|---|---|---|---|---|---|
| Latency mean / median / p95 / max (s) | 1.15 / 0.82 / 4.42 / 4.50 | 1.58 / 1.12 / 4.51 / 6.76 | 1.71 / 1.42 / 3.45 / 4.77 | 1.81 / 1.49 / 4.59 / 5.71 | 1.86 / 1.53 / 4.81 / 6.92 |
| Generated tokens mean / median | 62.4 / 43 | 72.8 / 49 | 76.7 / 60 | 80.4 / 61.5 | 80.0 / 60 |
| Total task time (s) | 172 | 236 | 256 | 272 | 279 |

Mean prompt length 110.7 tokens; peak VRAM 2.25–2.30 GB.

### Failure categories

| Failure | A raw | C oracle (diagnostic) | B1 k=1 | B2 k=3 | B3 k=10 |
|---|---|---|---|---|---|
| wrong_module | 79 | 0 | 106 | 116 | 122 |
| no_known_module | 63 | 0 | 0 | 0 | 0 |
| several_modules | 1 | 0 | 0 | 0 | 0 |
| arguments_differ | 2 | 148 | 42 | 32 | 22 |
| invalid_yaml | 5 | 0 | 1 | 1 | 5 |
| exact match (no failure) | 0 | 2 | 1 | 1 | 1 |
| status `budget_exhausted` | 14 | 7 | 1 | 4 | 9 |
| exceptions | 0 | 0 | 0 | 0 | 0 |

### Paired comparisons

**Primary** (A against each B arm, exact two-sided McNemar, Holm over the 6 tests):

| Metric | Comparison | VM: only B right / only A right | VM difference (points) [boot 95%] | VM Holm p | Laptop: only B / only A | Laptop Holm p |
|---|---|---|---|---|---|---|
| module_correct | A → B1 | 41 / 0 | +27.3 [20.7, 34.7] | 5.5e-12 | 41 / 0 | 5.5e-12 |
| module_correct | A → B2 | 31 / 0 | +20.7 [14.7, 26.7] | 4.7e-09 | 30 / 0 | 9.3e-09 |
| module_correct | A → B3 | 21 / 0 | +14.0 [8.7, 20.0] | 3.8e-06 | 20 / 0 | 7.6e-06 |
| exact_match | A → B1 | 1 / 0 | +0.7 [0.0, 2.0] | 1 | 1 / 0 | 1 |
| exact_match | A → B2 | 1 / 0 | +0.7 [0.0, 2.0] | 1 | 1 / 0 | 1 |
| exact_match | A → B3 | 1 / 0 | +0.7 [0.0, 2.0] | 1 | 1 / 0 | 1 |

**Exploratory (unadjusted, not confirmatory):**

| Comparison | Metric | VM later / earlier only | VM diff | VM p | Laptop later / earlier only | Laptop diff | Laptop p |
|---|---|---|---|---|---|---|---|
| A → B1 | schema_valid | 119 / 0 | +79.3 | 3e-36 | 119 / 0 | +79.3 | 3e-36 |
| B1 → B2 | module_correct | 8 / 18 | -6.7 | 0.076 | 7 / 18 | -7.3 | 0.043 |
| B2 → B3 | module_correct | 4 / 14 | -6.7 | 0.031 | 4 / 14 | -6.7 | 0.031 |
| B1 → B3 | module_correct | 7 / 27 | -13.3 | 0.00082 | 6 / 27 | -14.0 | 0.00032 |
| B1 → B3 | arg_f1 | n/a | -9.3 [-14.7, -4.4] | n/a | n/a | -9.7 [-14.9, -4.8] | n/a |
| A → C | module_correct | 148 / 0 | +98.7 | 5.6e-45 | 147 / 0 | +98.0 | 1.1e-44 |

## 3. Laptop against VM

| Metric (laptop → VM) | A raw | C oracle (diagnostic) | B1 k=1 | B2 k=3 | B3 k=10 |
|---|---|---|---|---|---|
| Module correct % | 1.33 → 1.33 | 99.33 → 100.00 | 28.67 → 28.67 | 21.33 → 22.00 | 14.67 → 15.33 |
| Schema valid % | 19.33 → 20.00 | 98.00 → 97.33 | 98.67 → 99.33 | 96.67 → 98.00 | 96.67 → 95.33 |
| YAML valid % | 94.67 → 96.67 | 99.33 → 100.00 | 98.67 → 99.33 | 98.00 → 99.33 | 98.00 → 96.67 |
| Exact match % | 0.00 → 0.00 | 1.33 → 1.33 | 0.67 → 0.67 | 0.67 → 0.67 | 0.67 → 0.67 |
| Arg F1 % | 0.94 → 0.94 | 63.04 → 62.56 | 20.10 → 20.13 | 14.95 → 15.35 | 10.43 → 10.80 |
| Mean latency s | 1.78 → 1.15 | 2.51 → 1.58 | 2.84 → 1.71 | 3.07 → 1.81 | 3.07 → 1.86 |

Latency was lower on the VM in every arm. This compares two whole setups, one of them a thermally throttled laptop, and is not a hardware benchmark; no GPU telemetry was collected on the VM.

### Per-task agreement

| Arm | Identical output | Differing tasks | Module correct: gained on VM | lost on VM | Decoder chose another module |
|---|---|---|---|---|---|
| A raw | 72.0% (108) | 42 | 0 | 0 | n/a |
| C oracle (diagnostic) | 74.7% (112) | 38 | 1 | 0 | 0 |
| B1 k=1 | 74.0% (111) | 39 | 0 | 0 | 0 |
| B2 k=3 | 72.7% (109) | 41 | 1 | 0 | 1 |
| B3 k=10 | 69.3% (104) | 46 | 1 | 0 | 1 |

- Tasks with identical output also have identical scores.
- Differences mostly start after the first token, and the chosen module is almost always the same, so they are mainly in the generated arguments. YAML or schema validity changed in a few tasks, in both directions.
- The scorer records no module when the YAML does not parse. A change in "module correct" can therefore come from validity alone, which is what happened here.
- **Cause (not tested):** most likely small floating-point differences between the two GPUs flipping near-tied tokens under greedy decoding. As a limited check on repeatability, the VM's 8-task smoke run matched its own B2 pilot run on 8 of 8 outputs and traces, while the laptop matched the VM on 6 of those 8.

## 4. Do the primary conclusions hold on the VM?

| Conclusion | Laptop | VM | Holds? |
|---|---|---|---|
| A → B1/B2/B3 module correct, Holm-adjusted | gains 41/30/20 tasks, p ≤ 7.6e-6 | gains 41/31/21 tasks, p ≤ 3.8e-6 | yes |
| No task where raw was right and a B arm wrong | 0 | 0 | yes |
| Exact match cannot separate the arms | 1 discordant task each, p = 1 | 1 each, p = 1 | yes |
| B1 module accuracy = BM25 Hits@1 | 43 = 43 | 43 = 43 | yes (by construction) |
| Gold picked when available, k = 1 / 3 / 10 | 43/43, 32/64, 22/86 | 43/43, 33/64, 23/86 | yes |
| Gold at BM25 rank 1 kept, k = 3 / 10 | 25/43, 16/43 | 25/43, 16/43 | yes |
| Grammar overrode the first token (C/B1/B2/B3) | 129/128/122/104 | 129/128/122/105 | yes |
| B3 overrides where the model wanted `ansible` | 89 of 104 | 89 of 105 | yes |
| Accuracy falls as k grows | 28.7 → 21.3 → 14.7% | 28.7 → 22.0 → 15.3% | yes (exploratory) |

Statements in the pilot report whose numbers differ slightly on the VM: C module accuracy is 100% (not 99.3%); raw outputs naming no known module are 63 (not 62), with 48 (not 47) using undocumented options; and among B3 wrong picks, 13 (not 15) land on rank 10.

What the pilot could not establish, it still cannot: this repeat does not separate a retrieval effect from a decoding effect, shows nothing about end-to-end correctness, and does not generalize beyond these tasks.
