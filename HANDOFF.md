# DocCGen (Ansible): handoff

State as of 2026-12-13. Paths are relative to the Git root (the folder `constrained_pipeline/`) unless noted. You have only this document and whatever the owner pastes: **ask for files rather than guessing their contents.**

## 1. Project overview
An independent, research implementation of **DocCGen** (Pimparkhede et al., EMNLP 2024, arXiv 2406.11925) for **Ansible**: turn a one-line request into one Ansible task in YAML, in two stages:
1. **Retrieve** the top-k module documentation pages for the request.
2. **Constrain decoding** with templates and schemas built from those documents, so only legal module names, option names and value types can be generated.

**Research question:** does retrieval plus constrained generation improve quality and reliability compared with using the same small model directly?

**Owner's rules (binding):**
- Implement the method faithfully; matching the paper's numbers is **not** a goal.
- **Changed 2026-12-10:** one Google Cloud VM (Ubuntu, NVIDIA L4, Spot) is approved for full runs and is now the **baseline machine**. The Windows laptop is for development, tests and smoke runs. No Colab or Kaggle.
- All arms of one comparison run on the **same machine**. The one final `--final` test run happens only on the VM.
- Do not modify the global Python environment, the legacy pipeline, `pipeline/full_doccgen.py`, or existing benchmark results. Never overwrite results.
- **Never commit, reset, rebase or switch branches without explicit approval.** The owner commits.
- The **test split is locked**. Pilots and tuning use the validation part only.
- Claim no improvement without measured evidence. Metrics are reference-based proxies and must be labelled so.
- Exclude "preservation of existing configuration" (no edit-task dataset).
- If bitsandbytes breaks, stop and report; do not keep changing the environment.
- Report each stage before starting the next; get approval for new experiments, installs or downloads.

## 2. Tech stack
- Python **3.11.9** in an isolated venv `C:\AI_Envs\doccgen` (global Python 3.13 is CPU-only, leave it alone).
- `torch 2.11.0+cu128`, `transformers 5.27.0`, `bitsandbytes 0.50.2`, `accelerate 1.16.0`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `numpy 2.4.6`, `PyYAML 6.0.4`, `rank-bm25 0.2.2`, `psutil 7.2.2`, `kernels 0.19.1`. Pinned in `requirements-gpu.txt`.
- No database. Data is JSONL. No server, web app or deployment: command-line research code.
- Hardware: baseline VM `doccgen-vm` (NVIDIA L4, 23034 MiB, driver 580.196.07, Ubuntu, Python 3.11.18, `~/envs/doccgen`); laptop RTX 4050, 6141 MiB, driver 610.88, Windows 11. Same pinned packages on both.
- Model: `Qwen/Qwen2.5-Coder-3B-Instruct`, revision `488639f1ff808d1d3d0ba301aef8c11461451ec5`, at `C:\AI_Models\Qwen2.5-Coder-3B-Instruct` (outside Git), 4-bit NF4, about 2.1 GB VRAM after load.
- Planned but **not downloaded**: Qwen2.5-Coder-1.5B-Instruct, Qwen3-4B-Instruct-2507 (the non-thinking variant).
- ColBERT code exists from the legacy work, but `colbert`/`faiss` are not installed.

## 3. How to run it

### Install
```powershell
py -3.11 -m venv C:\AI_Envs\doccgen
C:\AI_Envs\doccgen\Scripts\pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
C:\AI_Envs\doccgen\Scripts\pip install -r requirements-gpu.txt
```
The model weights must be downloaded separately into `C:\AI_Models`, with a `DOWNLOAD_INFO.json` holding `repo` and `revision`.

**Linux VM:** see `SETUP_LINUX.md` (section 9 is the one-command pipeline in `vm/`).

**External dependency:** configs point `docs_root` at `../../../Structured-generation/nl2structure/guidance_pipeline/docs`, a checkout of the paper authors' repository **outside this Git repo** (one JSON documentation file per module). `data_frozen/v1` was built from its `data_with_ft.jsonl`.

### Environment variables (names only)
Machine paths (override the configs; or use the untracked `configs/local.json`): `DOCCGEN_MODEL_PATH`, `DOCCGEN_DOCS_ROOT`. `--final` is refused without `DOCCGEN_ALLOW_FINAL=1`. Used for GPU runs: `HF_HOME`, `HF_HUB_OFFLINE`, `PYTHONPATH`, `PYTHONIOENCODING`. Set by the code: `USE_HUB_KERNELS`. Tests: `DOCCGEN_TEST_MODEL`, `DOCCGEN_TEST_TOKENIZER`. Legacy pipeline only: `DOCCGEN_CONFIG`, `DOCCGEN_<FIELD>`, `MODEL_PATH`, `ANSIBLE_DOCS_DIR`, `ANSIBLE_EMBEDDINGS_FILE`, `RETRIEVER_MODE`, `COLBERT_INDEX_ROOT`, `COLBERT_EXPERIMENT`, `COLBERT_ZERO_INDEX_NAME`, `COLBERT_FT_INDEX_NAME`. No secrets are needed.

### Commands (PowerShell, from the Git root)
```powershell
$env:HF_HOME="C:\AI_Models\hf_cache"; $env:HF_HUB_OFFLINE="1"; $env:PYTHONPATH="."; $env:PYTHONIOENCODING="utf-8"
$py="C:\AI_Envs\doccgen\Scripts\python.exe"

# tests (164 run on 2026-12-12; some skip, GPU tests without CUDA + weights). VM pipeline tests: discover -s vm (104)
& $py -B -m unittest discover -s tests -p "test_phase*.py"

# one experimental arm (output directory must be new)
& $py -B -m evaluation.run_experiment --config configs/qwen25coder3b_b2_k3_smoke.json --output outputs/experiments/<new>
& $py -B -m evaluation.run_experiment --rescore outputs/experiments/<run>   # no model load

# pilot
& $py -B -m evaluation.pilot_preflight --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5
& $py -B -m evaluation.pilot_report        # reads outputs/experiments/pilot150_*
# prompt A/B (PRE_REG_PROMPT_AB.md; queue vm/prompt_ab_queue.txt, VM only)
& $py -B -m evaluation.pilot_preflight --prompt-ab --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5
python -B -m evaluation.prompt_ab_report --docs-root ..\..\Structured-generation\nl2structure\guidance_pipeline\docs   # after all 15 runs; needs outputs/experiments/vm_pab_*
# VM runs: --prefix vm_pilot150_ --out outputs/vm_pilot --name vm_pilot (does not overwrite outputs/pilot)
& $py -B -m scripts.hash_weights --model C:\AI_Models\Qwen2.5-Coder-3B-Instruct   # WEIGHTS_SHA256.json, checked on later calls

# decoder profiling, with token-for-token comparison
& $py -B -m evaluation.profile_decoder --config configs/qwen25coder3b_b2_k3_smoke.json --n 8 --label x --compare outputs/profiling/before_b2.json

# data (already built; refuses to overwrite)
& $py -B -m scripts.freeze_data --source <data_with_ft.jsonl> --output data_frozen/v1
& $py -B -m scripts.check_splits data_frozen/v1
```
Runner flags: `--resume` continues a run; `--final` is required for the test part (**do not use** without approval).

## 4. Architecture
```
pipeline/     NEW stack: ansible_schema, ansible_validate, templates, yaml_state, constrained_decoder,
              scoring, model_adapter, graph_adapter, prompts, generate
              LEGACY stack: full_doccgen, dynamic_decoder, parser_state*, yaml_grammar_builder, llm, ...
retrieval/    legacy BM25 / embedding / ColBERT retrievers
evaluation/   run_experiment, score_generation, retrieval_eval, profile_decoder, pilot_*; many legacy scripts
scripts/      freeze_data, check_splits (new); ColBERT training/indexing (legacy)
configs/      one JSON per experimental arm and size
data_frozen/v1/  examples, corpus, split_id, split_ood, excluded (JSONL) + manifest.json (about 24 MB)
tests/        test_phase1..5_*.py, scripted_model.py (mock model), fixtures/
audit/        Phase 0 audit; 16_PAPER_DISCREPANCIES.md
outputs/      git-ignored: experiments/, pilot/, profiling/
```
**The legacy stack and the new stack are separate. Nothing in `full_doccgen.py` calls the new decoder yet.** All results below come from the new stack.

### Data flow
```
config → run_experiment.run → Catalog (corpus.jsonl, BM25, module schemas)
  for each task: generate.generate(adapter, catalog, task, settings, gold_module)
     prompt = chat message (shared) + assistant prefill "name: <query>\n"
     raw    → adapter.generate_free()                       (plain greedy)
     doccgen/oracle → build_templates() → Decoder.run() → adapter.scores(ids) per token
     ir     → Decoder.run(selection_only=True) → continue_free()  (greedy on the same ids)
  → results.jsonl → score_generation.score → scores.jsonl, summary.json, meta.json
```

### Experimental arms
| Arm | Config stem | Meaning |
|---|---|---|
| A | `raw` | Same model, no retrieval, no constraints |
| B1/B2/B3 | `b1_k1`, `b2_k3`, `b3_k10` | BM25 top 1/3/10 templates compete in the constrained decoder |
| C | `c_oracle` | Gold module's template only. **Diagnostic, never presented as DocCGen** |
| IR | `ir_k1`, `ir_k3`, `ir_k10` | Paper §5.2 "Base + IR": B's library selection, then plain greedy. Arm name `ir` |

The retrieved documentation is **not put in the prompt**; it only defines which templates are legal.

### Core logic
Chosen token = highest-scoring token the grammar accepts (`pipeline/constrained_decoder.py`):
```python
for token in ranked(logits):              # descending score, ties to lower id
    if token in self.eos:
        if can_end: return token          # EOS only when all required fields exist
        continue
    text = vocabulary[token]
    if not text or (locked and text.startswith(" ")): continue
    if grammar.advance(state, text) is not None: return token
```
`yaml_state.feed(state, char)` returns the next immutable `State` or `None`, so any tokenization works. Illegal indentation or an early end triggers `rewind()`: drop the line start, `model.reset()`, insert a legal column (and force missing required keys).

**Model interface:** `vocabulary` (text per token id; `""` special, `U+FFFD` partial character), `eos_ids`, `encode(text)`, `scores(ids)`, `reset()`.

**GraphAdapter** (`"cuda_graph": true`): one captured CUDA graph replays single-token steps over a `StaticCache`; prefill and multi-token steps run eagerly.

## 5. Key files
| File | Role |
|---|---|
| `pipeline/constrained_decoder.py` | `Decoder.run` loop, `choose`, `ranked`, rewinds, `verify=True` exhaustive cross-check |
| `pipeline/yaml_state.py` | Character-level grammar: `State`, `Frame`, `feed`, `advance`, `open_frame_at`, `can_end`, key cache |
| `pipeline/model_adapter.py` | `TransformersAdapter`, `build_vocabulary`, `scores`, `generate_free` |
| `pipeline/graph_adapter.py` | CUDA-graph variant (opt-in) |
| `pipeline/generate.py` | `Catalog`, `Settings`, `generate()` for all arms |
| `pipeline/prompts.py` | Shared instruction (has an `ansible.builtin.package` example), `name:` prefill |
| `pipeline/templates.py` | `build_templates`, `layout`; offers full and short module names |
| `pipeline/ansible_schema.py` | Module docs → recursive schema |
| `pipeline/ansible_validate.py` | Local schema validator (not the paper's Schema Correct) |
| `evaluation/run_experiment.py` | Config, task selection, test lock, exception recording, metadata |
| `evaluation/score_generation.py` | Proxy metrics, Wilson intervals, paired bootstrap |
| `evaluation/pilot_report.py` | Pilot tables, exact McNemar + Holm, integrity checks |
| `scripts/freeze_data.py` | Builds frozen, leakage-checked splits |
| `PHASE5_PILOT_REPORT.md` | Full laptop pilot report. **Read first** |
| `VM_PILOT_COMPARISON.md` | The pilot repeated on the L4: the current baseline. **Read second** |
| `PRE_REG_IR_ARM.md` | Analysis of the IR arm, declared before its results; amendment 1 added before any VM run |
| `evaluation/ir_report.py` | That analysis: primary tests, selection check, descriptive secondary metrics |
| `vm/` | `setup_vm.sh`, `run_queue.sh`, queue files, installed idle guard, laptop PowerShell helpers |
| `SETUP_LINUX.md` | VM setup and run rules |
| `scripts/hash_weights.py` | SHA-256 of the model weights, copied into `meta.json` |
| `PHASE5_MODELS.md`, `PHASE2_DATA.md`, `PHASE3_SCHEMA.md`, `PHASE4_DECODER.md` | Phase records |

## 6. Current state

### Done and working
- **Phases 1–4:** portability, frozen data, schemas, constrained decoder.
- **Phase 5:** real-model integration, CUDA graphs, decoder speed-ups, 150-task validation pilot on the laptop.
- **Two machines:** path overrides, safe `--resume`, portable `--rescore`, docs and machine fields in `meta.json`, one-command VM pipeline.
- **Pilot repeated on the VM** (`outputs/experiments/vm_pilot150_*`, commit `e0a7bd9`): primary conclusions hold. See `VM_PILOT_COMPARISON.md`.
- **IR arm run on the VM** (`vm_pilot150_ir_k*`, commit `70d0e15`): DocCGen beat Base + IR on `schema_valid` and argument F1 at k = 1, 3, 10; the same module was selected on all 150 tasks. See `VM_IR_ARM_REPORT.md` (and its caveats).
- **GitHub "Run on VM" workflow:** has run end to end, including the artifact upload (collect step). See Plan B in section 8.
- **Prompt A/B run on the VM** (`outputs/experiments/vm_pab_*`, commit `01721ac`); report written; prompt chosen by the pre-registered rule: P1 (`no_example`). See section 7.
- **Full validation run** (675 tasks outside the pilot): pre-registered and implemented, **not yet run** on the VM. See section 7.
- Tests: 164 in `tests/`, 104 in `vm/` (laptop, 2026-12-12).

### Data facts
16,493 eligible samples; 9,387 documented modules. OOD split holds out whole modules (13,950 train / 825 valid / 1,718 test). 16,485 of 16,493 queries come from documentation examples, and this is **not the paper's dataset**.

### Baseline results: VM pilot (150 OOD-valid tasks, 0 exceptions)
| | A raw | C oracle | B1 | B2 | B3 |
|---|---|---|---|---|---|
| Module correct % | 1.3 | 100.0 | 28.7 | 22.0 | 15.3 |
| Schema valid % | 20.0 | 97.3 | 99.3 | 98.0 | 95.3 |
| YAML valid % | 96.7 | 100.0 | 99.3 | 99.3 | 96.7 |
| Exact match % | 0.0 | 1.3 | 0.7 | 0.7 | 0.7 |
| Arg F1 % (0 if module wrong) | 0.9 | 62.6 | 20.1 | 15.3 | 10.8 |
| Mean latency s | 1.15 | 1.58 | 1.71 | 1.81 | 1.86 |

BM25 Hits@1/3/5/10: 28.7 / 42.7 / 50.0 / 57.3 %. The laptop pilot differs by at most about 2 points (69–75% of outputs identical).

- **Primary tests** (A vs each B, module correct; exact McNemar, Holm over 6): +27.3, +20.7, +14.0 points; adjusted p ≤ 3.8e-6. Exact match: no difference (p = 1).
- **Interpretation:** the module-accuracy gain is a **retrieval effect**. B1 accuracy equals Hits@1 exactly (43/150). With gold among the candidates, the model picked it in 100% (k=1), 52% (k=3), 27% (k=10) of cases.
- **Not established:** that constraints improve the model's own choices (raw was never told which modules exist); any end-to-end correctness gain; anything beyond this one model and sample.
- Raw arm mostly invents modules (63 of 150 not in the corpus).
- B1 against B2 on module correct was exploratory p = 0.043 on the laptop and 0.076 on the VM: not a finding.
- The laptop GPU was **thermally throttled** (about 88 °C) in its pilot. No telemetry was collected on the VM.

### Partial / not built
- ColBERT Hits@k never run; the old fine-tuned checkpoint **leaks** held-out modules, so retrain on v1 train first.
- New decoder not wired into `full_doccgen.py`.
- Documentation-in-prompt, no-constraint arm: planned, **not approved to start**.
- llama.cpp fallback: approved once, then put **on hold**; not started.

### Known limitations and broken things
- Two legacy tests fail to import (pre-existing, unrelated to new work):
  - `test_colbert_retriever`: `FileNotFoundError: Missing document_manifest: ...\resources\documents.json`
  - `test_embedding_retriever`: `ModuleNotFoundError: No module named 'embedding_retriever'`
- Only about 85–87% of reference tasks satisfy their documented schema; the grammar can express 96.22% of the schema-conforming ones (measured on OOD train, which it was tuned on).
- The grammar cannot write `null`, block scalars or multi-line strings. Docs contain no inter-field dependency rules.
- Exact match is nearly impossible: queries are task names, reference values come from doc examples; models emit placeholders like `<region>`.
- Graph and dynamic-cache outputs are **not bit-identical** (max logit difference 0.375; 10 of 1,110 positions flipped at near-ties). Use one adapter per experiment.
- Graph adapter: batch size 1, sequence limit 2,048.
- Generations are bounded by 256 new tokens. On the VM, `JOB_TIMEOUT_HOURS` (6) and `MAX_UPTIME_HOURS` (24) bound jobs and uptime.
- The raw, C and B VM pilot runs recorded `weights_sha256: null`; the IR runs recorded the hash, so `WEIGHTS_SHA256.json` is in the VM's model folder (it persists with that disk, is re-checked, never overwritten).
- The scorer records no module when YAML does not parse, so `module_correct` partly measures validity.

## 7. Most recent work

### Full validation run: pre-registered and ready, not run
- Design, families and labels: `PRE_REG_FULL_VALID.md` (read it first; changes go under its "Amendments"). P1 is the primary prompt, P0 a sensitivity analysis, P2 is not run.
- **Amendment 1** (before any result): the held-out set shares gold modules and a few queries with the pilot, so the report adds exploratory, untested splits; `--primary-only` reports from the 8 P1 runs alone (own output files, P0-dependent sections marked "not run"); pooled IR numbers are flagged as coming from an older commit.
- New config key `task_offset` (with `n`): positions `offset .. offset+n-1` of the SHA-256 task order. Absent means 0 and is not recorded. `--resume` and `--rescore` honour it.
- 16 configs `*_{p0,p1}_valid675.json`; queues `vm/full_valid_p1_queue.txt` and `vm/full_valid_p0_queue.txt`, each with its own `.pre.sh` (weights hash, then `pilot_preflight --full-valid`); outputs `vm_full_p{0,1}_<arm>`; analysis `python -B -m evaluation.full_valid_report --docs-root <docs>`.
- **To run:** the owner commits and pushes, then **Run on VM** once per queue, **both at the same commit** (do not push in between; the report refuses otherwise). About 2.5 h per queue (estimate from pilot latencies). A run cut off by preemption is resumed by re-running the workflow.
- Laptop 8-task smoke (`smoke8_full_offset150_b2_k3`) checked task selection only (positions 151 to 158); its outputs and scores were not read.

### Prompt A/B: run and reported
- Question: does the worked example in the prompt (`ansible.builtin.package`) bias module choice? Design, outcomes and selection rule: `PRE_REG_PROMPT_AB.md` (read it first; changes go under its "Amendments").
- New config key `prompt`: `current` (default, unchanged), `no_example`, `bare` (paper appendix A.1.5: no chat template, no instruction). See `pipeline/prompts.py`. An absent key behaves as before and is not recorded in `meta.json`.
- 15 configs `qwen25coder3b_{raw,c_oracle,b1_k1,b2_k3,b3_k10}_p{0,1,2}_pilot150.json`; queue `vm/prompt_ab_queue.txt`; output names `vm_pab_p{0,1,2}_<arm>`; analysis `evaluation/prompt_ab_report.py`.
- At the start of that queue, `vm/prompt_ab_queue.pre.sh` (run by `run_queue.sh`; no SSH needed) checks the weights hash and runs the `--prompt-ab` preflight with `--allow-existing`; a failure ends the queue as `preflight_failed` with the reason.
- **The run:** all 15 jobs completed over two workflow runs. The first was interrupted after 10 jobs (probably a Spot preemption); the second resumed, skipped the 10 finished jobs and completed the rest. The 15 folders are fetched to `outputs/experiments/`; `vm_pab_p2_raw` was resumed (it has `resume.jsonl`).
- **Report:** `outputs/prompt_ab/prompt_ab.md` (and `.json`), with `prompt_ab_notes.md` beside it (resume check and checks that were not pre-registered). `outputs/` is git-ignored, so these are local files. Never overwrite them.
- **Prompt: P1 (`no_example`), by the pre-registered selection rule** (owner's decision), with P0 kept as a sensitivity analysis in the full validation run.
- No stop rule was added for the `bare` prompt; do not add one without the owner's go-ahead.

**Decisions and why:**
- 150 rather than 300 tasks: speed under throttling was uncertain.
- CUDA graphs: decoding was bound by CPU kernel launches (forward about 66 ms eager, 22–25 ms graph).
- `top_token` uses `argmax`: a full `lexsort` of 152k logits cost 14 ms per step. Key choices cached per YAML frame. Outputs verified token-identical on 8 tasks per arm.
- Primary comparisons were fixed in code before results were read; C kept out of them.

**Approaches that failed, so do not repeat them:**
- Naive CUDA graph capture gave wrong logits: transformers' `StaticLayer` writes at its own `cumulative_length` and **ignores `cache_position`**. Fix: all layers' counters are views of one buffer.
- `DynamicCache.crop(positive)` raises in transformers 5.27; pass a negative count of tokens to remove (was a latent crash).
- Exhaustive vocabulary scan per token was too slow; try tokens in score order instead.
- `powercfg /getactivescheme` shows "Balanced" even in Windows "Best performance" (that is an overlay, read from the registry).

## 8. Next steps (each needs the owner's go-ahead)
1. **Run the full validation queues and the report** (section 7).
2. **Documentation-context, no-constraints arm** to separate retrieval context from constrained decoding.
3. **Investigate module selection** as separate, pre-declared experiments on validation. Hypothesis: the model wants `ansible` as first token (89 of 105 overrides in B3 on the VM), likely primed by the prompt's `ansible.builtin.package` example. Options: prompt change (the prompt A/B, section 7); the authors' 5-beam template selection.
4. Add a metric not dependent on matching documentation-example values.
5. Repeat with the 1.5B and Qwen3-4B models.
6. ColBERT: install, retrain on v1 train, measure Hits@k.
7. Freeze the protocol, then one final test-split run on the VM (`--final`, `DOCCGEN_ALLOW_FINAL=1`).
8. Later: wire the new decoder into the main pipeline.

### Plan B: GitHub Actions through a job ticket (built and in use)
- **Job ticket:** the workflow leaves a small request (queue, commit) in the bucket and starts the VM; something on the VM picks it up. **No SSH** from GitHub.
- A GitHub **environment that needs approval** guards the cloud login.
- **Progress display** comes from `progress.json` in the bucket.
- The **final test run stays manual**; the workflow has no such option.
- The **idle guard lives in `/opt/doccgen-guard/`**, outside the checkout.
- Phase 1 (done, `vm/` only): shutdown and summary on every error, test and backup time limits, `QUEUE_RUN_ID`, progress file, `stale_complete`, `launch.sh` failing on an existing session, installed idle guard.
- Phase 2 (done, `vm/`, `SETUP_LINUX.md` section 11): ticket format (schema 1) and lifecycle `pending/ -> claimed/ -> done/ | rejected/` under `gs://BUCKET/<hostname>/tickets/`; boot service `doccgen-ticket.service` running `/opt/doccgen-guard/ticket_runner.sh` once per boot; `submit_ticket.ps1`, `ticket_status.ps1`, `ticket_smoke_queue.txt`.
  - Claim: `claimed/<id>.json` is created with `--if-generation-match=0`, then the pending copy is removed.
  - `run_queue.sh` calls `QUEUE_FINISH_HOOK` before shutting down, which moves the ticket to `done/`. A cut-off run stays in `claimed/`; re-run with a **new** ticket.
  - Queues with `--final` are rejected; the test run stays manual.
- Phase 2 tried on the VM (2026-12-11): ticket `20261211T142924Z-f487bb6` ran the smoke queue end to end and ended in `done/`; a duplicate submitted after boot stayed pending and was cancelled to `rejected/`.
- Phase 3 (**run end to end**: the smoke queue passed, then the prompt A/B queue of 15 jobs completed over two runs; the artifact upload works): `.github/workflows/run-on-vm.yml` (manual only, environment `vm-runs` with approval, no `--final`), logic in `vm/gha_watch.py`, setup in `GCP_SETUP_ACTIONS.md`.
  - Least privilege: custom roles; VM control bound on the VM only; bucket access limited to `tickets/`, `progress/`, `logs/` by IAM conditions; no project-level role; no list permission.
  - Sign-in by Workload Identity Federation restricted to the repository ID and the `vm-runs` environment.
  - Cleanup never stops a claimed run that is still working. A cut-off run is resumed by re-running the workflow.
  - **Artifact** (`collect` in `vm/gha_watch.py`, then `actions/upload-artifact`): after every run, whatever its result, the run's four files per output plus its summary and logs are attached as `doccgen-gha-<run>-<attempt>`, kept 30 days. Both steps are `continue-on-error`, so they cannot change the result. Artifacts of a public repo can be downloaded by other signed-in GitHub users, so project, bucket, VM and zone names, `/home/<user>`, addresses and accounts are replaced by `<...>`; the bucket holds the originals, and analysis uses those. Needs read on `<VM_HOST>/experiments/` (`GCP_SETUP_ACTIONS.md` 1d, 6).
- Done by the owner (reported): 12 h Google-side maximum run time; VM service account `doccgen-vm-sa` with only `roles/storage.objectAdmin` on the results bucket.

## 9. Conventions and gotchas
- Style: plain Python, dataclasses, `unittest` (no pytest), short docstrings that cite paper sections. Local choices the paper does not specify are labelled "engineering decision".
- Run modules with `python -B -m package.module` from the Git root.
- Run tests only with `discover -s tests`. A bare `tests` import picks up an unrelated installed package.
- Output directories and frozen data refuse to be overwritten. Keep it that way.
- Task selection is a SHA-256 ordering of `seed|id`, so smaller `n` is a prefix of larger `n`.
- Pilot arms must differ only in `arm` and `k` (prompt A/B: also `prompt`, with `--prompt-ab`); run `pilot_preflight` first.
- `pipeline/*.py` is imported by new processes: **do not edit while an experiment runs**.
- Never call `model.generate()`: the checkpoint's defaults (sampling, repetition penalty 1.05) would then apply. All arms use pure greedy.
- Anything you change in the decoder or grammar must be checked with `Decoder(verify=True)`, `tests/test_phase5_optimisations.py`, and `profile_decoder --compare`.
- PowerShell 5.1 `Set-Content -Encoding utf8` writes a BOM that breaks the JSON config loader.
- `outputs/` is git-ignored. VM results are backed up to a Cloud Storage bucket and fetched with `vm/fetch_results.ps1`; laptop pilot traces exist only on the laptop.
- `*.txt` is git-ignored; a new queue file in `vm/` needs an exception in `vm/.gitignore`.
- Unknown config keys are rejected (`run_experiment.DEFAULTS` is the schema).
- The paper has internal inconsistencies (for example, reported module accuracy above its best Hits@1). Record them in `audit/16_PAPER_DISCREPANCIES.md`; never silently correct them or invent metric formulas.

## 10. Open questions
- Should the first-token selection problem be treated as part of the faithful method, or fixed as a local variation?
- Which prompt, if any, may change, and how to keep it comparable with the pilot?
- What metric should stand in for end-to-end correctness when exact match is near zero?
- Scale the pilot to 300 tasks, or fix selection first?
- Should the frozen data (derived from third-party documentation) stay in the Git repository and its remote?
- Is ColBERT required before the final evaluation, given the paper uses it for retrieval comparisons?
- Latency claims: use VM figures only, and consider collecting GPU telemetry there.
