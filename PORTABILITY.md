# Running the Phase 1 foundation

Run module commands from the Git root. From a different directory, put the repository on PYTHONPATH and pass an absolute path to the JSON settings file. The local probe exercises document resolution, schema extraction, grammar construction and scripted logits. Its JSON output declares `backend=mock` and `inference=false`.

```text
python -B -m pipeline.local_probe --config tests/fixtures/portability/mock.json --query "ping the host" --pid 91
python -B -m unittest discover -s tests -p test_phase1_portability.py -v
```

The fixture contains selected, unaltered documentation fields from the workspace corpus at Structured-generation/nl2structure/guidance_pipeline/docs for ansible.builtin.ping and ansible.builtin.debug. Local machine metadata and unrelated fields are omitted. Fixture PIDs 91 and 12 are intentionally non-contiguous. The scripted backend only replays supplied score vectors. The production entry point rejects it.

## Configuration

`python -B -m pipeline.full_doccgen --help` lists the settings. For each setting the order is CLI, DOCCGEN_<UPPERCASE_FIELD> environment, legacy environment alias where supported, JSON config, then project default. Select a file with --config or DOCCGEN_CONFIG. Paths in a JSON config resolve against its directory; relative CLI/environment resources resolve against the project root. A relative --config path is selected from the caller's working directory. Run-specific caches and settings are scoped by pipeline.config.using. Programmatic callers can pass a resolved Config to run_pipeline.

|Purpose|Fields|
|---|---|
|Generator|backend, model_path, tokenizer_path, device, dtype, context_length, gpu_layers, decoder_profile|
|Documentation|docs_root, document_manifest|
|Retrieval|retriever, index_root, experiment, zero_index, ft_index, collection_path, passage_map, checkpoint_path, embeddings_path, encoder_path|
|Evaluation|dataset_path, output_dir|

Supported real generation uses llama_cpp and a local GGUF with its embedded tokenizer and weight precision. Separate tokenizer overrides and explicit dtype overrides are rejected by that backend. CPU is the portable default; select device=gpu explicitly for offload. ColBERT requires its own locally provisioned implementation, tokenizer/checkpoint and index. If checkpoint_path is unset the selected index's project-relative checkpoint reference is used. The existing benchmark defaults to hybrid retrieval and the parser-state decoder, has the legacy --benchmark alias, and requires a fresh output directory. Historical experiments can still be run explicitly; no scores are regenerated during setup.

## Portable documents and passage IDs

Create a **new** manifest from the old map and independently available JSON documents:

```text
python -B -m retrieval.documents --docs-root <local-docs> --legacy-map colbert_data/data/doc_map.json --output <new-manifest.json>
```

The CLI requires an existing destination parent and opens the output exclusively. Historical absolute paths are matched by source filename and validated against the document's declared module. Multiple alias documents may declare one module. For new relative source references the hierarchy is retained. Documents carry a relative identity/path, declared module, version when known, and SHA-256. Passages preserve external PID, chunk number, order, text and digest. The catalog checks the file hashes before exposing local paths. Historical embedding pickles are read only as trusted local artifacts and their legacy source identities are resolved at runtime.

ColBERT's search ID, the external corpus PID, and the module/document ID are separate. Set document_manifest, docs_root, index_root, experiment, collection_path and passage_map in a JSON config. To bind an index built with this repository's single-shard legacy BERT TSV layout, run:

```text
python -B -m scripts.bind_passages --config <settings.json> --index-name phase3_colbert_zero --verify-legacy-tsv
```

The verifier checks shard bounds, **every** tokenizer-derived length against doclens, the external PID on each TSV line, and its passage text against the manifest. This includes the indexed TSV header. The header has no associated Ansible document. Unexpected search hits for unbound IDs fail explicitly. Each binding is keyed by index name and binds the manifest, collection and index metadata digests. For other formats use --evidence <observations.json> containing records with independently observed index_pid, external pid and indexed text. The binding writer creates a new passage_map file exclusively. Use separate configs/files when preparing two indexes. Production search checks the backend's actual passage text on each hit. Any ordering or tokenizer mismatch must be investigated before reusing an existing index.

No migration of original assets is required in place. Deployment still requires the real model and retrieval dependencies appropriate to the selected profile. The mock command cannot supply a paper result or test GPU inference. Historical training and stand-alone diagnostics retain their own task-specific CLI parameters. Phase 1 adds no constrained-decoding algorithm.

## Phase 1 file review

|Files|Reason|
|---|---|
|pipeline/config.py, pipeline/local_probe.py|Resolved configuration, scoped resources and explicit test-only orchestration.|
|pipeline/full_doccgen.py, pipeline/llm.py, pipeline/extract_params_yaml.py, pipeline/dynamic_decoder.py|Configure and validate the real entry point, defer llama.cpp imports and retain the existing decoding profiles.|
|pipeline/schema_extractor.py, pipeline/select_module_candidates.py|Portable schema inspection and catalog-based candidate resolution.|
|retrieval/documents.py, scripts/bind_passages.py, scripts/__init__.py|Document manifest migration, checked search bindings and reliable module CLI imports.|
|retrieval/colbert_retriever.py, retrieval/colbert_search.py, retrieval/bm25_colbert_retriever.py, retrieval/hybrid_colbert_retriever.py|Shared search resources, resolved result IDs, local checkpoint paths and text verification.|
|retrieval/bm25_retriever.py, retrieval/retrieve_topk.py, retrieval/embedding_retriever.py, retrieval/build_embeddings.py|Configurable corpus, explicit missing-resource errors, local-only encoder loading, stable retrieval identities.|
|evaluation/evaluate_phase3_benchmark.py, evaluation/evaluate_retrievers.py|Use configured resources and index bindings for the active benchmark and retrieval comparison.|
|evaluation/evaluate_phase3_benchmark_old.py, evaluation/evaluate_pipeline.py|Prevent implicit encoder downloads or server-specific model loading in historical probes.|
|evaluation/test_dns_grammar.py, evaluation/test_feature_grammars.py, evaluation/test_grammar_pipeline.py, evaluation/test_info_generation.py, evaluation/test_info_grammar.py, evaluation/test_state_grammar.py, evaluation/test_subnet_grammar.py, evaluation/test_yaml_grammar.py|Remove embedded server paths from existing diagnostic scripts. Legacy missing grammar modules remain outside the portability change.|
|scripts/check_missing_training_samples.py, scripts/test_colbert.py, scripts/test_train.py|Portable diagnostics, shared search-ID mapping and project-relative training-test resources. Training procedures are unchanged.|
|tests/demo_constrained_decoding.py, tests/test_real_module.py|Use configured generation resources when executed explicitly.|
|tests/test_phase1_portability.py; tests/fixtures/portability/{mock.json,manifest.json,.gitattributes,docs/ansible.builtin.ping.json,docs/ansible.builtin.debug.json}|Conformance tests, named mock settings, real document fixtures, hashes and stable fixture line endings.|
