# Phase 5: real-model integration

State on 2026-12-09. **A real model (Qwen2.5-Coder-3B-Instruct, 4-bit) has completed raw, oracle and DocCGen generation on five tasks each. That is a smoke test of the plumbing, not a result.** No pilot or held-out run has been made, and nothing here supports a claim that DocCGen improves the model.

## Environment (isolated, outside the repository)

|Item|Value|
|---|---|
|Environment|`C:\AI_Envs\doccgen`, Python 3.11.9|
|Weights|`C:\AI_Models\Qwen2.5-Coder-3B-Instruct`, revision `488639f1ff808d1d3d0ba301aef8c11461451ec5`, 5.76 GiB download|
|Packages|`requirements-gpu.txt`: torch 2.11.0+cu128, transformers 5.27.0, accelerate 1.16.0, bitsandbytes 0.50.2|
|GPU|RTX 4050 Laptop, 6141 MiB, driver 610.88, compute capability 8.9|

Stage results: CUDA is visible and a 4096x4096 fp16 matmul runs at 8.7 TFLOPS. A bitsandbytes NF4 layer is 4x smaller than fp16 with 9% relative output error on random weights. The 3B model loads in 27 s, uses 2.1 GB of VRAM after load and peaks near 2.2 GB. The global Python was not modified.

Two environment decisions: `USE_HUB_KERNELS=NO` is set by the adapter, because transformers 5 otherwise tries to fetch kernels from the Hub at load time. Model files are read with `local_files_only=True`.

## What was built

|File|Role|
|---|---|
|`pipeline/model_adapter.py`|Hugging Face model behind the decoder interface: vocabulary text per token, several end ids, KV-cache reuse and crop, load and VRAM figures, greedy free generation for the raw arm.|
|`pipeline/prompts.py`|One chat message for every arm; the answer begins with the `name:` line.|
|`pipeline/generate.py`|One function for the arms `raw`, `doccgen` (k) and `oracle`.|
|`evaluation/score_generation.py`|Reference-based proxy metrics, Wilson intervals, paired bootstrap.|
|`evaluation/run_experiment.py`|Runs and scores one arm; `--rescore` re-scores stored output without a model; the test part is locked behind `--final` and logged.|
|`configs/*.json`|One config per arm, each as a 5-task smoke and a 300-task pilot.|
|`pipeline/constrained_decoder.py`, `pipeline/yaml_state.py`|Speed-up, several end ids, special tokens, two grammar fixes.|

The legacy pipeline, `full_doccgen.py`, `config.py` and all earlier results are unchanged.

## Decoder changes (Phase 4 follow-up)

- The vocabulary scan was replaced by trying tokens in score order. A verification mode runs the old exhaustive scan beside it; 60 random runs agree. At a 152,000-token vocabulary the test bound is 0.25 s of decoder time per token, down from an extrapolated 4 s.
- Tokens with no text (special tokens) are never written, and a token holding half a character is never legal.
- Several end ids are supported (`<|im_end|>` and `<|endoftext|>` for Qwen).
- Found by the new tests: an option named `on` must be written quoted (`'on':`), and quoted Jinja expressions could contain unwritable characters. Both are fixed.
- Found by the first scoring runs: `yaml_valid` was overwritten by a default and reported 0%. Fixed, tested, and the three smoke runs were rescored.

84 tests pass under both the global Python and the new environment.

## Smoke results (5 tasks each, OOD validation part, 4-bit NF4)

Too few tasks for any conclusion; the table only shows the pipeline works.

|Arm|Module correct|Schema valid|Required fields|Exact match|YAML valid|
|---|---:|---:|---:|---:|---:|
|A raw|0/5|2/5|-|0/5|5/5|
|B2 DocCGen k=3|1/5|5/5|5/5|0/5|5/5|
|C oracle module|5/5|5/5|5/5|0/5|5/5|

Observations from real token-level traces:

- Both rewinds happened with a real model: forced required fields (several per task) and an indentation repair. Template competition also happened.
- In B2, BM25 had the correct module in its top 3 for 4 of 5 tasks, yet the model picked it once. For two tasks it chose a lower-ranked candidate. The model chooses between candidates from its own prior over module names, without seeing their documentation.
- In the oracle run the grammar overrode the model's preferred token 124 times over 530 steps, mostly while it spelled option names and the module name. The model has not seen the module's option names, so it guesses and the decoder corrects it.
- Outputs are verbose and use placeholder values such as `<region>`. Whether that matters is a question for the pilot.

## Speed (measured 2026-12-09)

Original problem: on battery a decode step took about 0.27-0.30 s, so one 300-task arm would have taken most of a day.

| Configuration | Forward step (median) | Oracle smoke, mean per task (5 tasks) |
|---|---|---|
| Battery, Balanced | 301 ms | 44.9 s |
| AC, Windows power overlay "Best performance", Lenovo Performance mode | 65.7 ms | 15.0 s (a first AC run gave 13.7 s) |
| Same, CUDA-graph decode step (`pipeline/graph_adapter.py`) | 24-27 ms per pass (all passes, including prefill) | 9.3 s (rerun 10.9 s) |

- "Best performance" on Windows 11 is a power-mode overlay, not a legacy scheme. `powercfg /getactivescheme` keeps reporting Balanced; the overlay GUID is in the registry value `ActiveOverlayAcPowerScheme` under `HKLM\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes`. Which overlay was active during the battery measurement is unknown, so the AC-versus-battery effect is not isolated from the overlay.
- With the GPU limit at 80 W, the GPU drew a median 16.5 W (max 36.5 W) at 27% median utilization during decoding: decoding is launch-bound, not GPU-bound. One sample showed throttle flag 0x24 (software power cap and software thermal slowdown); not investigated.
- **CUDA graphs** (opt-in via `"cuda_graph": true` in the config; the default adapter is unchanged): single-token steps replay one captured graph over a `StaticCache`. Three details matter (see the module docstring): the cache writes at its own `cumulative_length` tensors, not the passed `cache_position`; the mask must be a static tensor updated in place; rewinding is just resetting the position.
  - Verified: graph versus eager static decoding is bit-identical (max logit difference 0.0000, argmax 39/39 steps, also after a rewind). Teacher-forced over 1,110 positions of real constrained outputs, graph versus the dynamic-cache adapter: max logit difference 0.375, argmax disagreement at 10 positions (0.90%), all near-ties (top-1/top-2 gap at most 0.125). Graph runs are repeatable (a rerun gave identical outputs).
  - **Consequence:** graph outputs are not bit-identical to dynamic-cache outputs (3 of 5 oracle smoke outputs differ in free values). All arms of one experiment must therefore use the same adapter.
  - **Remaining cost after graphs alone:** about 54-77 ms per pass outside the model forward (grammar, scoring, Python); see "Decoder profiling" below for what that was and how it was cut.
- **Latent bug fixed in `TransformersAdapter.scores`:** under transformers 5.27.0 `DynamicCache.crop` rejects a positive argument and wants a negative count of tokens to remove. No earlier smoke run cropped, so it never fired; any divergence after tokens had been fed would have crashed. Now `crop(keep - len(ids))`, covered by `tests/test_phase5_graph.py`.
- Not done: llama.cpp in a separate environment (approved as a fallback, not started).
- No system settings were changed.

## Decoder profiling (2026-12-09)

Tool: `evaluation/profile_decoder.py` (unprofiled timing pass, then a cProfile pass; saves outputs and traces to `outputs/profiling/`, git-ignored; `--compare` checks token-for-token equality). Real model, CUDA-graph adapter, 4-bit NF4, Qwen2.5-Coder-3B-Instruct revision 488639f1ff808d1d3d0ba301aef8c11461451ec5, OOD validation part only, first 8 tasks of the fixed ordering per arm. cProfile inflates Python-heavy code (B2: 34.5 s profiled against 24.85 s unprofiled), so shares below come from the profiled pass and times from the unprofiled pass.

**Where the non-forward time went (B2, before):** 35.5% model scores (GPU wait and transfer), 38.8% `choose()` (trying tokens in score order through the grammar), 21.5% inside `Decoder.run` itself, 4.2% other.
1. `np.lexsort` over the whole 152k vocabulary, once per step to find the unconstrained top token: 14.05 ms per step, against 0.033 ms for `argmax` (micro-benchmark). It was invisible as a function because numpy's dispatch functions do not appear in cProfile; it showed up as 7.7 s of `run` self time. The raw baseline's `generate_free` had the same cost, which would have inflated raw-arm latency.
2. `_key_choices`/`_key_prefix`/`spec_of`: rebuilt for every character of every candidate token (286k calls, 1.68M `spec_of` calls, 4,719 `yaml.safe_load` calls for 495 token choices). The answer depends only on the open frame, so it is now cached per frame with a prefix set.
3. About 1,220 tokens are tried per choice on average (heavy tail while spelling option names); selection-phase `static_text` calls and `ranked`'s float64 copy and partition are smaller.

**Optimisations applied (behaviour-preserving):** `pipeline/scoring.py::top_token` (argmax; the lower id wins ties exactly as the old ordering did; NaN falls back to the old ordering), used by the decoder and the raw arm; a per-frame cache of key choices plus a prefix set in `pipeline/yaml_state.py`.

**Measured (8 tasks per arm, unprofiled; non-forward ms per step is time outside the model forward and retrieval):**

| Arm | Non-forward ms/step before to after | Total seconds before to after | Outputs and traces identical |
|---|---|---|---|
| B2 (k=3) | 21.9 to 5.3 | 24.8 to 17.6 | 8 of 8 |
| B3 (k=10) | 39.7 to 6.6 | 45.6 to 21.4 | 8 of 8 |
| C oracle | 79.7 to 5.0 | 86.4 to 24.8 | 8 of 8 |
| A raw | 18.2 to 0.15 | 15.7 to 9.0 | 8 of 8 |

The forward step is now about 22-25 ms per pass, which is 70-95% of generation time. The real runner, oracle smoke, 5 tasks: mean 15.0 s per task (dynamic cache) to 9.3 s (graphs) to 2.8 s (graphs plus these changes); outputs and traces identical to the pre-optimisation graph run (5 of 5). The "before" numbers for B3, oracle and raw come from the same code with the old behaviour patched back in; B2's from the saved pre-change run.

**Possible next steps, not done (each at most a few percent now):** precompute `static_text` per template during template selection (about 6% of B2's profiled time), a first-character prefilter for token trials (the `advance` calls are about 20% of profiled time), avoiding `ranked`'s float64 copy. The remaining large cost is the GPU forward itself.

**Tests:** 94 pass in the GPU environment (84 earlier, plus 3 graph, 7 equivalence); 94 with 3 skipped under the global Python. `tests/test_phase5_optimisations.py` checks `top_token` against the full ordering (ties, infinities, NaN) and the cached key choices and prefix set against recomputation at every character of a nested output.

## Research observations

- **Retrieval finds the module, the model does not necessarily pick it.** In the 5-task B2 (k=3) smoke, the gold module was in BM25's top 3 for 4 of 5 tasks, but the model chose it for only 1. Module selection among retrieved candidates is therefore a bottleneck separate from constrained decoding (an observation on 5 tasks, not a measured effect; the pilot will quantify it using `gold_rank` and `module_correct`).
- **Planned, not built:** a retrieval-with-documentation-context arm without constrained decoding, to separate the contribution of retrieval context from constrained decoding. To be considered after the initial pilot.

## Known limits

- The model has not been shown the module documentation; arms B and C only constrain. A prompt-with-documentation variant is a separate experiment.
- Scores are reference-based proxies. Exact match counts module and arguments only; `exact_match_full` adds task keywords such as `register`.
- Instruct models were not fine-tuned for this task, so results are not comparable with the paper's.
- Only 5 tasks per arm have run, with the first 5 tasks of a fixed ordering of the validation part.
- The `kernels` package stays installed because transformers requires it; it is switched off.

## Run

```text
C:\AI_Envs\doccgen\Scripts\python.exe -B -m evaluation.run_experiment --config configs/qwen25coder3b_raw_smoke.json --output outputs/experiments/<new name>
C:\AI_Envs\doccgen\Scripts\python.exe -B -m evaluation.run_experiment --rescore outputs/experiments/<existing run>
```

Set `HF_HOME=C:\AI_Models\hf_cache`, `HF_HUB_OFFLINE=1`, `PYTHONPATH=.`, `PYTHONIOENCODING=utf-8`. Results go to `outputs/experiments/` (git-ignored).
