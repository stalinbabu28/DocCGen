# DocCGen audit decision record

**Continue from code-in-server-dynamic/constrained_pipeline at f8ea038.** This is an integrated Ansible research prototype with recoverable input documents and meaningful historical results. Its normal entry and benchmark implement different selection and decoding paths. Independent end-to-end inference, full paper parity and reproduction of the model scores remain unverified.

## Decisions supported by the evidence

1. **There is an actual pipeline.** pipeline/full_doccgen.py:run_pipeline links retrieval, document and schema loading, constrained generation, YAML parsing and argument extraction. A distinct benchmark path calls generate_parser_state_yaml directly. The interactive default instead emits a whole-task grammar, with a different default retriever.
2. **This is a local adaptation of DocCGen.** The paper chooses among document-derived templates during token generation. The local implementation preselects a module, uses query-triggered field plans, sometimes emits placeholder values directly, and adds field-level checkpoint retries. It omits Bash, paper-matched generator training and paper-equivalent end-to-end ID/OOD experiments.
3. **Independent reconstruction is feasible but incomplete.** Git contains 83 tracked files. The pre-audit tree also had 300 ignored files, one untracked ZIP and 179 Git-internal files. The stored passage map uses server paths. All 9,387 unique document basenames exist in the independent sibling corpus; all 500 benchmark document hashes match the corresponding local bytes. Current Python lacks llama_cpp and colbert, and no generator GGUF is present in the repository. No installation was attempted.
4. **Historical accuracy is model- and protocol-specific.** In dynamic500, 496/500 outputs parsed and 117/500 exactly matched. Backtracking500 yielded 497/500 and 79/500 respectively. Both runs record zero actual backtracks on every case. The saved scores verify the arithmetic, not the effects of enabling rollback. The 500-case run includes all 400 saved training queries. Original checkpoint provenance and independent replay are unresolved.
5. **Current failure risks are concrete.** One PID lookup is positional while another is keyed; the map starts at one. Nested grammar labels fall through to generic blocks; the schema scorer can give full credit while ignoring required-key omissions. Missing-module and missing-document errors were reproduced. A real copy-module probe correctly activated src/dest but also inferred a string for the boolean remote_src option.
6. **Testing establishes component behavior only.** All 80 Python files compiled in memory. Across 26 existing-module invocations (including one retry), two fixture modules exited successfully and 24 commands terminated before their intended checks. Separate probes exercised lexical retrieval, real schema/grammar construction, trigger classification and checkpoint restoration. No fresh model output or benchmark score was produced.
7. **Removal candidates are narrow.** 45 ignored bytecode files; two identical empty 45-byte tar archives inside the Git root; and the untracked doccgen.zip, whose 330 regular members all match files present on disk. Preserve the ZIP if it is the independent backup. The larger workspace-root tarball is outside this recommendation. Historical benchmarks, alternate retrievers, baseline corpora and checkpoint sidecars retain research value.
8. **Sequence for the next phase.** Pin provenance, recover a portable reproducible one-case run, establish held-out evaluation and recursive validation, verify selector/decoder equivalence, characterize failures, then reproduce published or explicitly local comparisons. Defer cleanup until recovery is verified and approved.

## Report index

1. [Repository, tree and architecture](01_REPOSITORY_OVERVIEW.md)
2. [Per-file evidence and checklist](02_FILE_INVENTORY.md)
3. [arXiv v2 methodology and paper-to-code mapping](03_PAPER_TO_CODE_MAPPING.md)
4. [Implementation status](04_IMPLEMENTATION_STATUS.md)
5. [Prioritized technical debt](05_TECHNICAL_DEBT.md)
6. [Retention and duplicate evidence](06_REDUNDANT_FILES.md)
7. [Environment and independent assets](07_ENVIRONMENT_AND_DEPENDENCIES.md)
8. [Test commands and saved benchmark analysis](08_TESTING_AND_BENCHMARKS.md)
9. [Completion roadmap](09_COMPLETION_ROADMAP.md)

Scope is the working Git root selected in the earlier workspace review. Sibling projects were used only as paper and corpus references. Every pre-existing physical file was enumerated. Source was analyzed statically; registered imports, path strings and calls are evidence of possible use, not dynamic coverage of every branch. Binary weights were inspected as artifacts without loading models. Git metadata was inventoried without disclosing credentials or contacting a remote.

## Integrity check

Re-enumerated all 563 pre-audit file paths and recomputed their SHA-256 prefixes, including the Git internals. All matched the initial inventory. No pre-existing file disappeared or changed content. Only the ten audit reports were added.
