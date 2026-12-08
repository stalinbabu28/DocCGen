# Implementation status

**Integrated historical prototype, independent inference unverified.** The normal interactive entry and the benchmark both join retrieval, schema loading and generation. The benchmark's saved rows include actual generated text, chosen modules and failure reasons. The default interactive path and the exact current commit cannot be certified by those rows. Two fixture-size assertions passed locally. Twenty-four command attempts (including a retry) stopped before reaching their intended checks, and a separate deterministic probe reached grammar construction.

|Subsystem|Assessment|Boundary|
|---|---|---|
|Interactive orchestration|Integrated|pipeline/full_doccgen.py:run_pipeline returns snippet, document and arguments; handles YAML parse failure but never enforces required keys.|
|Corpus and retriever|Conditional|colbert_data/data/doc_map.json contains 10,070 passages across 9,387 original source paths. Zero of those passage source paths resolve as files on this host. Chunks contain text but are not drop-in option-schema documents.|
|Offline assets|Partial|Working copy retains checkpoints, indexes, embeddings, corpora and historical runs. Fresh Git checkout omits most of these. The external workspace includes some original document JSONs; one was read successfully. Full document and index equivalence unestablished.|
|Selection|Different default execution paths|pipeline/select_module_candidates.py defaults to colbert_zero; evaluation/evaluate_phase3_benchmark.py defaults to hybrid. Interactive choose_module can use the LLM, benchmark selectors usually take a top result.|
|Static decoder|Connected by default|pipeline/extract_params_yaml.py compiles one GBNF and calls Llama; independent inference blocked by missing binding and model.|
|Dynamic decoder|Connected behind flags and in benchmark|pipeline/parser_state_decoder.py aliases earlier phase classes to StagewiseDynamicDecoder. Header/literal fields are deterministic; other fields invoke fresh constrained completions.|
|Validation|Partial|Real YAML parser and reference metrics exist. Recursive option/element validation, required-field completeness and independent semantic acceptance are missing from the principal scorer.|
|Diagnostics|Mixed, several broken|Old JSON-grammar imports and plan_pieces cannot resolve in this implementation. Input-path and package errors recorded in 08.|
|Paper reproduction|Missing experiment parity|No Bash generator or paper-matched model-training and ID/OOD evaluation pipeline in this Git root. Upstream-style artifacts in a sibling tree are outside the audited project.|
|Causal provenance|Unverifiable|Stored scores are evidence of output, not proof of a specific model checksum, retriever mode, decoder flags, code revision, or benefits attributable to backtracking.|

A complete Ansible task snippet is the pipeline output. No code path in run_pipeline builds and validates a whole deployable playbook or executes the result. Those are separate acceptance levels.
