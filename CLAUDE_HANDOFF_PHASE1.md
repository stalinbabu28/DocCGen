# DocCGen handoff for Claude: Phase 1

> **Corrected 2026-12-08** after checking both paper versions: indentation backtracking is a paper requirement, and "Base+IR" is a constrained module selection, not document prompting. See `audit/16_PAPER_DISCREPANCIES.md`.

> **Phase 2 started 2026-12-08:** frozen data v1, leakage checks and BM25 are done; ColBERT evaluation is not. See `PHASE2_DATA.md`.
> **Phase 3 added 2026-12-08:** new schemas, templates and validator, not yet wired into the pipeline; no dependency data in the docs. See `PHASE3_SCHEMA.md`. Task keywords are allowed after module arguments (owner decision).
> **Phase 4 added 2026-12-08:** constrained decoder built and tested with mock scores only; not wired in. Phase 5 (real model) is next. See `PHASE4_DECODER.md`.
> **Phase 5 started 2026-12-09:** real model (Qwen2.5-Coder-3B, 4-bit) completed raw, oracle and DocCGen smoke runs on 5 tasks each; no pilot yet; speed is the open problem. See `PHASE5_MODELS.md`.

## Project overview

DocCGen generates structured code from natural-language infrastructure requests using library documentation. The paper addresses the difficulty of generating enterprise domain-specific languages whose schemas and syntax are uncommon in language-model pretraining. Its central contribution is a two-stage method: retrieve relevant library documentation, then constrain generation with the retrieved libraries' templates and schemas.

The intended final system is Ansible-only. A request retrieves *k* module documents, initializes their document-derived templates, lets constrained generation choose a module, follows that module's schema as YAML is emitted, enforces required fields before termination, and validates the result. This is a research implementation target, separate from reproducing the paper's experiments.

Source inspection verifies that the interactive path is `pipeline/full_doccgen.py:run_pipeline`. It calls `select_document`, loads one schema, invokes `generate_constrained_yaml`, then parses YAML. This is an existing prototype and does not yet implement the intended paper-faithful architecture.

## Research paper requirements

The primary reference is Pimparkhede et al., arXiv 2406.11925v2, “DocCGen: Document-based Controlled Code Generation.” The paper copy is not in the audited repository. The 16 reports in `audit/` preserve findings from its text. See especially reports 03 and 11 through 15. Check the paper supplied by the project owner before making research claims. Keep ambiguities open rather than filling them with assumptions.

The retriever ranks module descriptions. The paper evaluates BM25, zero-shot ColBERTv2 and fine-tuned ColBERTv2. Fine-tuning uses query/positive/negative tuples, with hard negatives selected using MiniLM similarity. Generation receives the top-*k* documents and their initial templates.

At finite-choice spans, the decoder tokenizes candidate strings and permits only tokens that continue a surviving candidate prefix. It masks all other logits to negative infinity, greedily selects an allowed token, then removes candidates that no longer match. Module/template selection happens during decoding. Static text comes from the template, while variable fields follow the selected schema. The applicable template can change as YAML indentation enters nested structures. Required fields still missing near completion are generated before EOS is allowed.

A faithful Ansible implementation needs tokenizer-aware candidate-prefix filtering, actual next-token logit masking, template competition, dynamic nested-schema transitions, order-independent keys, open values where the schema allows them, and EOS gating until required fields are satisfied. **Paper requirement (Appendix A.1.4):** on an invalid indentation the decoder backtracks, clears the model cache and inserts the closest valid indentation. The paper profile must implement this repair. The paper also forbids duplicate keys at any nesting level. The paper does not specify this repository's Python `ParserState`, field-level checkpoint retries, placeholder synthesis or query-trigger heuristics. Preserve those as separately labelled experiments; the local field retry is not the paper's indentation repair. The paper describes triggers and nested schemas but leaves low-level token boundaries, all YAML edge cases and a complete executable scorer underspecified.

The paper reports over 18,000 Ansible NL/configuration pairs and over 2,500 modules from BigQuery and Ansible Galaxy. Table 5 reports ID train/test counts of 18,574/2,989 and OOD counts of 17,647/2,056. It evaluates GPT-Neo 1.3B and StarCoder2 3B/7B. Appendix A.5 specifies context 2048, Adam, batch size 2, learning rate 4e-5, two epochs and bf16 for fine-tuning. Retrieval uses Hits@k. Generation reports Module Accuracy, Schema Correct and Ansible Aware. Appendix A.1.6 does not provide an executable formula for all partial-credit and nested cases. Results cannot be called reproduced until the data, splits, models, scorer and protocol are matched.

## Repository and Git state

At handoff inspection, the branch was `phase1-portability` and HEAD remained `f8ea038500d0316089f8947fed2998ed939645fc`. Phase 1 work is uncommitted. The working tree contains modified source and diagnostic files, new Phase 1 configuration/manifest/mock files and fixtures, plus untracked `PORTABILITY.md`, `audit/` and `doccgen.zip`. Run `git status --short` before continuing because this state can change.

Phase 0 removed exactly 45 ignored `.pyc` files and two empty 45-byte tar archives inside the repository. `doccgen.zip`, audit reports and research assets were retained. Do not reset, clean, overwrite or discard the current changes. Do not commit, switch branches, rebase or reset without the owner's explicit approval.

Important areas are `pipeline/` for orchestration, selection, schema and generation; `retrieval/` for BM25, embeddings and ColBERT; `evaluation/` for benchmarks and historical results; `colbert_data/`, `colbert_ft/` and `experiments/` for corpus, indexes and model assets; `scripts/` for data/index/training tools; and `tests/` for fixtures and checks. The interactive entry is `python -m pipeline.full_doccgen`.

## Phase 1 implementation

### Configuration and portability

`pipeline/config.py` defines an immutable configuration. `PORTABILITY.md` documents precedence as CLI arguments, `DOCCGEN_*` and supported legacy environment variables, named JSON config, then project defaults. Paths in JSON config resolve relative to that config. Resource caching is scoped to the active run. The settings cover model/backend, tokenizer, device/dtype/context/GPU layers, docs and manifests, retriever/index/checkpoint/embeddings, dataset/output and decoder profile.

### Document and passage identity

`retrieval/documents.py` represents document IDs, module IDs, external passage IDs and ColBERT search IDs separately. It builds manifests from historical maps, checks module identity and content hashes, retains passage text/order/chunk and rejects invalid relative paths. `scripts/bind_passages.py` can create explicit index-to-passage bindings after independent evidence. Active ColBERT consumers use that binding and compare returned passage text.

The Phase 1 report states an offline check matched all 10,070 passages in each of the two historical indexes. TSV slot zero was the header, with documents in slots 1–10,070. The offline verifier was not rerun during this handoff. There is no live ColBERT runtime in the current environment, so the mapping has not been verified by a real search query here. The verifier covers one specific single-shard legacy layout only.

### Local development

`tests/fixtures/portability/` contains real `ansible.builtin.ping` and `ansible.builtin.debug` documents, with deliberately noncontiguous fixture PIDs 91 and 12. `pipeline/local_probe.py` uses a mock retriever and scripted scores and labels results `backend=mock`, `inference=false`. Production inference rejects mock configuration. `pipeline/llm.py` loads `llama_cpp` lazily and requires a configured real GGUF for real inference.

### Test coverage verified here

I reread `tests/test_phase1_portability.py` and reran:

```text
python -B -m unittest discover -s tests -p test_phase1_portability.py
```

Result: **14 tests passed, zero failures and zero errors.** Coverage includes configuration precedence/validation, execution from another working directory, real BM25 over the fixtures, manifest relocation and tamper detection, alias documents, noncontiguous scripted search IDs, bad passage/hash/resource failures, deterministic mock labels, production rejection of mock inference, and exclusive manifest creation. This does not test real inference or live ColBERT.

Previous Phase 1 work also reported fixture-count checks for `test_cases_40` and `test_cases_50`, Python compilation of 86 files and successful `git diff --check`. Those checks were not rerun during this handoff. No source changes were made during handoff inspection. Exact modified/new paths are available from the current `git status --short` and in `PORTABILITY.md`.

### Remaining Phase 1 boundaries

Real llama.cpp inference, GPU execution, CUDA compatibility and live ColBERT are unverified. The environment lacks `llama_cpp` and `colbert`, and no generator GGUF is present. The mock backend tests wiring and grammar construction only; it is not a constrained token decoder. Historical embedding pickles still require trusted local assets and identity resolution. Other index layouts need separate evidence. Several legacy diagnostics still reference removed grammar modules.

## Existing audit findings

The reports remain the detailed source of truth; they are not copied into this handoff. Read all 16 before implementation:

- `AUDIT_MASTER_SUMMARY.md`
- `01_REPOSITORY_OVERVIEW.md`
- `02_FILE_INVENTORY.md`
- `03_PAPER_TO_CODE_MAPPING.md`
- `04_IMPLEMENTATION_STATUS.md`
- `05_TECHNICAL_DEBT.md`
- `06_REDUNDANT_FILES.md`
- `07_ENVIRONMENT_AND_DEPENDENCIES.md`
- `08_TESTING_AND_BENCHMARKS.md`
- `09_COMPLETION_ROADMAP.md`
- `10_CLEANUP_RECOMMENDATION.md`
- `11_ANSIBLE_PAPER_FAITHFULNESS_PLAN.md`
- `12_ANSIBLE_IMPLEMENTATION_GAP_MATRIX.md`
- `13_ANSIBLE_IMPLEMENTATION_ROADMAP.md`
- `14_PORTABILITY_AND_INFRASTRUCTURE_PLAN.md`
- `15_RESEARCH_REPRODUCIBILITY_PLAN.md`

The audit reports summarize the original research-paper review. The paper PDF itself was not found in the repository during this handoff; verify exact algorithm details against the project owner's authoritative copy before making paper-specific implementation decisions.

- Reports `03_PAPER_TO_CODE_MAPPING.md`, `11_ANSIBLE_PAPER_FAITHFULNESS_PLAN.md` and `12_ANSIBLE_IMPLEMENTATION_GAP_MATRIX.md` distinguish the paper method from local extensions. The local chooser selects one module before generation. Query-triggered fields, synthetic hints, piece-level decoding and rollback do not implement paper candidate-prefix competition.
- Reports `05_TECHNICAL_DEBT.md` and `12_ANSIBLE_IMPLEMENTATION_GAP_MATRIX.md` describe shallow extraction of conditional dependencies, constrained nested-list/dictionary forms, possible synthetic values, incomplete required-field scoring, budget exhaustion and distinct interactive/benchmark paths. Recheck each finding against current Phase 1 code before acting.
- Report `08_TESTING_AND_BENCHMARKS.md` treats the saved 500-case scores as historical artifacts. It documents overlap between the repaired evaluation queries and saved retriever training queries, and zero recorded backtracks in the old Phase 4 runs. Do not present those as a fresh reproduction.
- Reports `14_PORTABILITY_AND_INFRASTRUCTURE_PLAN.md` and `15_RESEARCH_REPRODUCIBILITY_PLAN.md` discuss local resources, data provenance, splits and scorer uncertainty. The sibling extracted corpus has 18,659 examples across 6,402 module labels, but is not authenticated as the paper's original split.
- Preserve `benchmark_all.jsonl`, `benchmark_all_repaired.jsonl`, evaluation outputs, embeddings, `colbert_data/`, `colbert_ft/`, `experiments/`, checkpoints/tokenizers, all audit reports and `doccgen.zip`. `audit/10_CLEANUP_RECOMMENDATION.md` records the approved Phase 0 removal.

## Remaining roadmap

|Phase|Objectives and code areas|Dependencies and deliverables|Acceptance criteria|
|---|---|---|---|
|2. Dataset and retrieval verification|Freeze document/query sources and splits. Verify manifest migration, BM25, zero-shot and fine-tuned ColBERT. Areas: `retrieval/documents.py`, `scripts/bind_passages.py`, `retrieval/`, training-data scripts and `evaluation/evaluate_retrievers.py`.|Phase 1 resources. Original split provenance and ColBERT runtime may be external. Deliver versioned manifests and retrieval runs.|Documents resolve by hash. Actual index IDs verified. Leakage checks and Hits@k on frozen data. Historical files preserved.|
|3. Schema and template representation|Complete recursive option schemas, aliases, typed dependencies, nested list element schemas and document-derived templates. Areas: `pipeline/schema_extractor.py`, `pipeline/yaml_grammar_builder.py`, new responsibilities and fixtures.|Frozen docs and IDs. Deliver testable schemas/templates.|Required/optional fields, types, choices, nested structures, dependencies and aliases pass independent checks.|
|4. Paper-faithful decoder|Implement candidate-prefix tracking, tokenization, allowed next-token sets, logit masking, greedy choice, template competition, schema transitions and EOS/required-field gating. Include the paper's indentation backtracking and cache reset. Keep the local parser state, hints and field-level rollback as experiments.|Phase 3 and tokenizer/backend contract. Deliver traceable decoder and scripted adversarial tests.|A lower-ranked candidate can win. Illegal high-logit tokens are masked. Nested transitions, free values and required fields work. EOS is blocked until completion.|
|5. Real model integration|Add paper-equivalent Transformers/Accelerate and logits processor. Optionally retain separately tested GGUF adapter.|Phase 4. Licensed model files, storage, compatible dependencies and suitable compute.|Real weights produce token-level traces. Missing weights fail clearly. Device settings are explicit.|
|6. Shared pipeline integration|Unify CLI and benchmark around retrieval, schema, generation and validation. Areas: `pipeline/full_doccgen.py`, selection and benchmark entry.|Phases 2, 4 and 5. Deliver one request-to-result path.|Same request/config uses same candidates, output and status. Gold data does not enter generation.|
|7. Evaluation and benchmarking|Independent recursive validator, scorer comparison, ID/OOD splits, BM25/ColBERT and Base+IR (constrained module selection only) versus IR+CD controls, model/k ablations.|Frozen data, model and shared pipeline. Scorer details may require research resources.|Per-case outputs reproduce aggregates. Syntax, structure, module, fields, types, nesting and values reported separately. No split contamination.|
|8. Reproducibility and final validation|Fresh-machine setup, run manifests, independent replay and final claim assessment.|Phase 7. GPU/VM remains optional.|Repeatable independent execution. Missing paper resources and protocol deviations documented. No reproduction claim without matched methods/data/scoring.|

## Infrastructure and execution considerations

CPU is sufficient for configuration, schema work and deterministic mock tests. The paper's A100 80 GB hardware is context, not a requirement for local development. A future GPU VM is possible; no provider is selected. Before long runs, pin driver/CUDA/PyTorch/Transformers/llama.cpp/ColBERT compatibility and record hardware. Plan disk for weights, checkpoints, indexes, corpora and run outputs. Model precision, context, tokenizer, GPU layers and available memory affect inference.

Use explicit local resources. Do not download implicitly during imports. Long jobs need unique output directories, resumable checkpoints where supported, persistent logs, run manifests and per-case output. Record revision and dirty diff, model/tokenizer, corpus/splits, index, decoder config, seeds, command, environment and hardware. Test Windows and Linux path handling independently; path normalization does not prove backend compatibility.

## Rules for Claude

1. Read this handoff and all 16 referenced audit reports before implementation.
2. Inspect current source, branch and status rather than assuming this handoff is current.
3. Preserve every existing uncommitted change. Do not discard or overwrite Phase 1 work.
4. Do not delete research assets, checkpoints, indexes, datasets, historical results, audit reports or `doccgen.zip`.
5. Never silently substitute mock output for real inference. Keep mock runs labelled.
6. Do not claim paper faithfulness without demonstrating candidate competition, token-level masking, dynamic schema transitions and required-field EOS enforcement.
7. Keep the paper method separate from hybrid retrieval, hints, placeholders, GGUF-specific behavior and field-level rollback experiments. Indentation backtracking (Appendix A.1.4) belongs to the paper method.
8. Work in incremental, reviewable phases with focused tests. Do not begin a later phase before dependencies and acceptance criteria pass.
9. Do not commit, reset, rebase or switch branches without explicit approval.
10. Where reports, code, paper or artifacts disagree, record evidence and resolve the disagreement before relying on the claim.

## Evidence categories

**Verified during this handoff:** `phase1-portability` branch, baseline commit, uncommitted changes, presence of all 16 reports, Phase 1 source/test inspection, and a rerun with 14 passing tests. No source files were changed by this handoff inspection.

**Reported by earlier Phase 1 work, not rerun here:** full offline alignment check of both 10,070-passage indexes; prior Python compile sweep; fixture-count checks; BM25 and other probes; full inventory hash comparison. Treat these as previous observations.

**Not implemented or tested:** paper-faithful token-prefix decoder; live ColBERT in this environment; real GGUF inference; Transformers backend; GPU/cloud execution; paper-equivalent data splits, scorer and experimental reproduction; independent cross-platform replay.


