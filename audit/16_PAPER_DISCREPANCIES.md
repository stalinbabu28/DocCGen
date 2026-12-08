# Paper versions and discrepancies

Maintained record. Published numbers are quoted as printed. Nothing here is corrected on the authors' behalf, and no missing formula is filled in. Add entries; close one only with cited evidence.

Created 2026-12-08.

## Versions compared

|Version|Source|SHA-256|
|---|---|---|
|EMNLP 2024 proceedings, pages 18681-18697|`2024.emnlp-main.1040.pdf` in the parent workspace folder|7e123c132276a5b694610b4d6acb99fdb3f91fd37c13dc80c4d61ee042872edb|
|arXiv 2406.11925v2, 3 July 2024|https://arxiv.org/pdf/2406.11925v2, downloaded 2026-12-08|0aa0f615610fe5af6801d1e3a90f143e97a18e522149c563a75c5eac611f7622|

Method: `pdftotext -raw` on both, then a word-level diff and a comparison of all decimal numbers. Similarity ratio 0.991. Figures are images and were not compared.

Differences found, apart from page headers, page numbers and spacing:

1. The code and data footnote changes from a plan to open-source to a link to https://github.com/sameerp30/Structured-generation.
2. The first listed contribution is reworded (EMNLP: two tasks, code generation and code validation).
3. Table 3 in EMNLP prints a `Zhou et al. (2022) 27.59` row that v2's text layer lacks. It is the only decimal number that differs.

Appendix A.1.4, section 5.2 and every other extracted result number match. The two misreadings below are therefore not version differences.

## Audit interpretations corrected

|Topic|Paper text (both versions)|Earlier reading|Corroboration|
|---|---|---|---|
|Backtracking|A.1.4: "If the model generates an invalid indentation, we backtrack, clear the cache of the model, and add the appropriate number of closest indentations in the output."|Rollback is not part of the paper.|Text only. The authors' code clears the guidance cache and rewrites the parse tree; this check did not establish that it implements the sentence exactly.|
|Base+IR|5.2: the model is constrained to follow one of the k retrieved templates, with no schema adherence for further generation. Tables report k=1.|IR-only document prompting.|Authors' `gen_ir_only.py` and `base_ir.py`: constrained `select` of the module, then `generate(num_beams=5)`.|

## Open discrepancies inside the paper

Status of all entries: OPEN.

|ID|Observation|Effect on this project|
|---|---|---|
|P1|GPT Neo Ansible Schema Correct / Ansible Aware are identical in Table 1 (OOD) and Table 2 (ID): 3.11/2.51, 4.23/3.37, 15.37/10.72, 36.58/25.19.|Do not use the GPT Neo cells as reproduction targets without author confirmation.|
|P2|Table 3 Ansible module accuracy with IR is 36.38 (OOD) and 68.45 (ID). The best Hits@1 in Table 4 is 34.58 and 66.54. The paper states module accuracy depends only on IR at k=1.|Retrieval and generation targets cannot both be assumed exact.|
|P3|Section 5.4 states Hits@k for k = {1, 3, 5}; Table 4 and the appendix use 1, 3, 10.|Report 1, 3, 5 and 10.|
|P4|StarCoder2 3B OOD base: Table 1 gives Schema Correct / Ansible Aware 4.41/5.80; Table 7 gives 4.65/5.35.|Ambiguous baseline cell.|
|P5|StarCoder2 3B OOD command accuracy: Table 3 gives 17.13 (base) and 17.02 (pre-trained); Table 7 base is 17.88 and Table 9 pre-trained is 17.13. Bash only.|Bash is out of scope.|
|P6|StarCoder2 3B pre-trained OOD Exact Match / Token F1: Table 1 gives 3.38/35.53; Table 9 gives 4.18/32.78 (the values Table 1 lists for GPT Neo pre-trained). Bash only.|Bash is out of scope.|
|P7|Table 3 ID Ansible module accuracy for StarCoder2 7B without IR (77.95, 77.81) exceeds the value with IR (68.45).|IR does not improve every metric in every cell.|
|P8|A.1.3 says modules with one sample were moved to the ID train split, but Table 5 gives a minimum of 4 train samples per module.|ID split construction rule is unclear.|
|P9|Table 5 ID totals are 18,574 + 2,989 = 21,563 samples; OOD totals are 19,703; the text says "18k".|The size of the underlying pool is unclear.|

## Left unspecified by the paper

|ID|Missing item|Rule for this project|
|---|---|---|
|U1|Executable formulas for Schema Correct and Ansible Aware (A.1.6 is prose). Pujar et al. (2023) is cited as the source.|Give local metrics their own names. Do not call them the paper's.|
|U2|Which retriever feeds generation. Section 3.3.2 says "the best results".|Record the retriever on every run.|
|U3|ID/OOD row identities, split seeds, filters and source snapshot dates.|Local splits are independent benchmarks.|
|U4|The 2,922-module description corpus used for retrieval.|Record the local corpus size and hash.|
|U5|Backtracking details: rewind distance, tie between two closest indentations, behaviour after repeated failure.|Version the chosen rule as an engineering decision.|
|U6|Hard-negative sampling details beyond MiniLM similarity and 8 negatives.|Record sampler and seed.|

## Authors' repository

Local clone at `../../Structured-generation`, commit 1a497812756afd3ea80a24124270a504c9bf15d1. The clone has local modifications and deletions, so verify any file against that commit before treating it as the authors'.

- Tracked: `nl2structure/guidance_pipeline/data_with_ft.jsonl` (module documentation with `ft_samples`), `Colbert_files/`, constrained and IR-only generation scripts.
- Phase 2 check: 16,485 of 16,493 usable queries in `data_with_ft.jsonl` occur in their record's documentation examples, so it does not look like the paper's BigQuery plus Galaxy mix. See `../PHASE2_DATA.md`.
- Not found by filename and script search: Ansible ID/OOD split files, an Ansible Schema Correct or Ansible Aware scorer, or the IR result file that `gen_ir_only.py` reads. `evaluation/evaluation.py` defines Bash token metrics. This was not an exhaustive reading of the repository.

Observations about that code, which are not statements of the paper:

- `guidance/library/_gen.py` forces missing required keys when the model leaves the level-1 key indentation, not only at end of sequence.
- After required keys it allows Ansible task keywords (`when`, `register`, `loop` and others). Reports 11-13 do not cover task keywords; decide this before Phase 4.
