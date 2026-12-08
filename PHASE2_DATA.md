# Phase 2: frozen data, leakage checks and retrieval

State on 2026-12-08. **Phase 2 is partly complete: BM25 is done, ColBERT is not.**

## Reproduce

Run from this directory. Both output directories must not already exist.

```text
python -B -m scripts.freeze_data --source ../../Structured-generation/nl2structure/guidance_pipeline/data_with_ft.jsonl --output data_frozen/v1
python -B -m scripts.check_splits data_frozen/v1 --historical benchmark_all_repaired.jsonl colbert_ft/splits/train.jsonl
python -B -m evaluation.retrieval_eval --data data_frozen/v1 --output outputs/phase2_retrieval/bm25_v1
python -B -m unittest discover -s tests -p "test_phase*.py"
```

## Source

`data_with_ft.jsonl` from the authors' repository, unchanged from commit 1a497812756afd3ea80a24124270a504c9bf15d1. SHA-256 `eb26527472cff56368ff637941d6f5f27c8c586b5436211ba3f97aa60dafbb18`.

**This is not the paper's dataset.** 16,485 of 16,493 eligible queries occur verbatim in the documentation examples of their own record. The paper describes a mix of BigQuery files and Galaxy examples. No BigQuery-derived rows or published ID/OOD split files were found.

## Frozen version v1

9,388 module records, 18,659 samples, 16,493 eligible.

|Excluded|Count|
|---|---:|
|Whole play or playbook, not one task|771|
|Invalid YAML|682|
|Exact duplicate|471|
|No known module key|130|
|Fully qualified name with no documentation record|83|
|Multiple modules|14|
|Output not a mapping|13|
|Ambiguous short name, empty query|1 each|

- The gold module is read from the output. It differs from the enclosing record for 682 eligible samples.
- Some invalid YAML begins with a stray fragment such as `is set)` that looks like an extraction artifact. These rows are excluded, not repaired.
- Names that were renamed or moved between collections are excluded, not guessed.
- Retrieval corpus: short plus long description, no examples. `with_examples` holds 5,536 modules that have an eligible sample; `all` holds 9,387 documented modules. The paper's corpus has 2,922.

|Split|Train samples / modules|Valid|Test|
|---|---|---|---|
|ID|13,375 / 5,536|825 / 813|2,293 / 2,239|
|OOD|13,950 / 4,648|825 / 289|1,718 / 599|

Test shares follow the paper's Table 5 ratios. The paper limits samples per module to about 8; no cap is applied here, and `ansible.builtin.debug` has 228.

## Leakage controls

`scripts/check_splits.py` shares no code with the builder and passes with no failures:

- No (module, arguments) or (module, query) pair is shared between train, valid and test.
- OOD train, valid and test share no gold module.
- Every ID valid and test module is in train.

Train rows carry `blank_context` when the preceding-task context repeats a held-out task, uses a held-out OOD module or cannot be parsed. **Any training code must honour this flag**; `examples.jsonl` still holds the raw context.

Limits:

- Matching is exact after normalisation. Near-duplicates are not detected.
- Generic prompts recur across modules: 293 ID and 262 OOD test prompts also occur in train under another module. This is reported, not removed.
- The same module migrated between collections under different descriptions can fall on both sides of OOD.
- **The existing fine-tuned ColBERT checkpoint is not clean for these splits.** Its saved training file covers 43 modules that are in the new OOD test set (155 in ID test). Do not report it on v1; retrain on v1 train.

## BM25 results

`rank_bm25.BM25Okapi` defaults, one document per module, no re-ranking. `plain` was declared the primary tokenizer before the run. Empty results count as misses.

|Test set, corpus|Hits@1|@3|@5|@10|
|---|---:|---:|---:|---:|
|ID, 5,536 modules|33.14|46.66|52.20|57.61|
|OOD, 5,536 modules|31.49|44.06|48.43|54.25|
|ID, 9,387 modules|32.32|45.84|50.81|56.26|
|OOD, 9,387 modules|30.62|41.91|46.68|52.39|
|Paper Table 4, ID (2,922)|20.51|30.11|not given|39.78|
|Paper Table 4, OOD (2,922)|16.20|24.37|not given|33.12|

The paper rows are for context only. Data, corpus, splits and tokenizer all differ, so the higher local numbers are not an improvement. Documentation-example queries are the likely reason, though this was not tested in isolation.

The repository's stopword tokenizer scores lower on every cell (for example ID test Hits@1 27.95 with 5,536 modules) and returns nothing for 73 ID test queries. Per-case rankings and all 16 runs are in `outputs/phase2_retrieval/bm25_v1/` (ignored by Git). Hits@k was recounted from those files with no mismatches.

The existing `retrieval/bm25_retriever.py` indexes a document's `examples` field. Over this data that would place gold answers in the index, so the frozen evaluation does not use it as the corpus builder.

## ColBERT

- Offline alignment re-run for both historical indexes: all 10,070 passages bound, search ID equal to external PID 1-10,070, header in slot 0. Files are in `outputs/phase2_retrieval/index_check/`.
- **Not done:** live search, zero-shot Hits@k, fine-tuned Hits@k. `colbert-ai` and `faiss` are not installed.
- The historical indexes use a chunked passage corpus with extra fields. Paper-style runs need new indexes over `corpus.jsonl`.
- Fine-tuning needs 8 MiniLM hard negatives per v1 train query and suitable compute.

## Before Phase 3

Phase 3 (schema and templates) depends on frozen documents and module IDs, which v1 provides, and not on ColBERT scores. Phase 2 acceptance in the handoff is not fully met until ColBERT is evaluated.

`data_frozen/` (about 25 MB, derived from third-party documentation) is neither committed nor ignored.
