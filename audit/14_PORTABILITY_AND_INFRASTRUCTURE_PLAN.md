# Portable resources and infrastructure

## Contract to introduce

Use one resolved, immutable configuration per run. Proposed precedence: explicit CLI option, environment override, named configuration file, then portable project default. Resolve file-relative paths against the configuration file directory; resolve packaged defaults against an explicit project root. Record canonical resource IDs/hashes in the public manifest. Absolute runtime overrides are allowed on a machine. Do not publish private paths, access tokens or environment dumps. Never rewrite serialized evidence in place.

|Proposed field|Legacy interface / affected component|Resolution and preflight|
|---|---|---|
|backend, model_id, model_revision, model_path, tokenizer_revision|MODEL_PATH; pipeline/llm.py:get_llm embeds a server GGUF; generation imports llama_cpp early|Explicit backend selection. Real inference requires compatible weights/tokenizer and checksum. Missing asset produces an actionable error naming the field and expected resource.|
|device, dtype, context_length, gpu_layers|USE_GPU; context and layer count fixed by get_llm|CPU/GPU selectable at execution. gpu_layers applies to GGUF only. Reject unsupported backend combinations; no automatic cloud provisioning.|
|docs_root, manifest_path|ANSIBLE_DOCS_DIR, BM25_DOC_MAP and hardcoded doc_map.json lookup|Map stable doc ID plus version/hash to a validated relative path. Reject duplicate IDs, missing files, escaping paths or hash mismatch.|
|retriever, index_path, index_revision, passage_map, checkpoint_path|RETRIEVER_MODE, COLBERT_INDEX_ROOT, COLBERT_EXPERIMENT, index names and fusion flags|Require all components for selected mode only. Check expected corpus hash, index layout, embedding dimension and PID mapping.|
|embeddings_path|ANSIBLE_EMBEDDINGS_FILE; retrieval/embedding_retriever.py creates model and reads pickle at import|Attach doc IDs and encoder revision. Lazy-load per run; missing database or empty corpus is a named startup error.|
|dataset_path, split_manifest, output_dir, seed|Phase-3 evaluator CLI, sibling-relative benchmark default, hardcoded training paths|Validate record shape, split hashes and writable fresh destination before model load. Use unique run IDs; reject an existing result path.|
|decoder_profile and settings|USE_PHASE3_DECODER, USE_DYNAMIC_DECODER and implicit backtracking defaults|Explicit paper or experimental profile. Record k, EOS policy, budget, tokenizer and precision. Reject heuristic hints in paper profile.|

Keep genuine empty retrieval for an individual valid query distinguishable from missing/unreadable resources. Emit a per-case failure if appropriate. Offline operation must never implicitly fetch weights on import. Store deployment-specific secrets via the host's secret mechanism, outside tracked config and serialized manifests.

## Migrating existing artifacts

1. Inventory and freeze originals with SHA-256. The saved map has 10,070 passages and 9,387 distinct source paths. All 9,387 basenames are available locally. For the 500 historical benchmark rows, the preceding audit matched every stored document hash to sibling document bytes. Basenames are recovery evidence, not globally unique document IDs.
2. Match records by canonical collection/module, collection version when available, document bytes and verified content identity. Quarantine missing, ambiguous or conflicting mappings. A different documentation version must receive a distinct identity. Emit a new manifest with doc ID, source attribution, relative path, SHA-256, schema version, passage ID, chunk ordinal and passage-text hash.
3. The TSV has a header and data rows numbered from one. Verify whether the actual ColBERT index returns positional ordinals or these external values, using first/last and noncontiguous sentinel fixtures. Do not blindly subtract one. Compare stored doclens, index metadata, collection order and hashes. Rebuild from immutable inputs when index provenance/ordering cannot be established.
4. The two historical embedding pickles contain absolute document path strings. Later migrate only trusted artifacts into a new matrix plus explicit row-to-doc-ID manifest; verify dimensions, document/encoder identities and retrieval ranks. If identity is uncertain, regenerate. Review index metadata, training checkpoints, tokenizer sidecars, run roots and experiment configs for captured server paths. A moved binary alone cannot validate its companion corpus.
5. Validate migration on an independent machine or a second temporary project root. No reference may require the previous user's home, CWD, network, old source path, or an implicit model cache. Store rejected rows and migration coverage. Keep historical benchmark configurations readable in a legacy profile.

## Model interface and local tests

A backend must expose tokenizer identity, context-aware encoding/decoding, next-token scores or equivalent verified masking, token advancement and termination status. The controller owns constraints and greedy selection. A Transformers adapter uses an autoregressive model and logits processor; a GGUF adapter may claim equivalent methodology only if it passes the same prefix/EOS tests. Different weights remain separate experiments. Whole-text completion alone is insufficient for the baseline.

Local tests use a tiny real document corpus, a deterministic retriever and an explicitly selected scripted tokenizer/logit backend. Give an illegal token the highest raw score, force shared-prefix choices, cross a nested boundary and attempt early EOS. Assert permitted sets, surviving candidates, YAML shape and validation metadata. Use real BM25 when its existing dependency is available in the future test environment. A fixture ranking is a separate orchestration test. Mark every test output backend=mock and inference=false. A production run without real weights fails; no fallback to mock or placeholders. No GPU, provider, remote server or model download is required to plan or run those future local conformance tests.

Future infrastructure choice follows measured memory, precision, throughput and experiment budget. Paper training used A100 80 GB; that is historical context, not a local development requirement. Reproducible real-model experiments need licensed weights, sufficient storage/compute and a backend-compatible environment. Leave machine/provider selection open.

## Source locations for portability work
File and line references below identify path literals, environment lookups and device/model assumptions in the current source. Paths accepted as explicit CLI inputs are intentional; replace implicit defaults and embedded machine identities.

- `evaluation/compare_static_dynamic.py` L22: env = os.environ.copy()
- `evaluation/evaluate_phase3_benchmark.py` L23: RETRIEVER_MODE = os.getenv("RETRIEVER_MODE", "hybrid").strip().lower() / L766: colbert_fusion_index = os.getenv("COLBERT_FUSION_INDEX_NAME", "phase3_colbert_zero") / L806: parser.add_argument("--benchmark", default="../Structured-generation/nl2structure/guidance_pipeline/benchmark/benchmark_all.jsonl", help="Path to / L839: docs_dir = os.getenv("ANSIBLE_DOCS_DIR") / L844: docs_dir = "PLACEHOLDER_ANSIBLE_DOCS_DIR" / L847: embeddings_file = os.getenv("ANSIBLE_EMBEDDINGS_FILE")
- `evaluation/evaluate_phase3_benchmark_old.py` L605: parser.add_argument("--benchmark", default="../Structured-generation/nl2structure/guidance_pipeline/benchmark/benchmark_all.jsonl", help="Path to / L638: docs_dir = os.getenv("ANSIBLE_DOCS_DIR") / L643: docs_dir = "PLACEHOLDER_ANSIBLE_DOCS_DIR" / L646: embeddings_file = os.getenv("ANSIBLE_EMBEDDINGS_FILE")
- `evaluation/evaluate_pipeline.py` L11: "/home/dao-lab/.lmstudio/models/" / L19: n_ctx=2048, / L20: n_gpu_layers=20,
- `evaluation/evaluate_retrievers.py` L140: run_ctx = Run().context(
- `evaluation/test_dns_grammar.py` L7: "/home/dao-lab/stalin/azure_docs/"
- `evaluation/test_feature_grammars.py` L12: "/home/dao-lab/.lmstudio/models/" / L22: n_ctx=2048, / L23: n_gpu_layers=20,
- `evaluation/test_grammar_pipeline.py` L5: "/home/dao-lab/stalin/azure_docs/"
- `evaluation/test_info_generation.py` L15: "/home/dao-lab/.lmstudio/models/" / L22: n_ctx=2048, / L23: n_gpu_layers=20, / L28: "/home/dao-lab/stalin/azure_docs/"
- `evaluation/test_info_grammar.py` L6: "/home/dao-lab/stalin/azure_docs/"
- `evaluation/test_state_grammar.py` L5: "/home/dao-lab/stalin/azure_docs/"
- `evaluation/test_subnet_grammar.py` L7: "/home/dao-lab/stalin/azure_docs/"
- `evaluation/test_yaml_grammar.py` L9: "/home/dao-lab/stalin/azure_docs/azure.azcollection.azure_rm_virtualnetwork.json"
- `pipeline/extract_params_yaml.py` L26: if os.getenv("USE_PHASE3_DECODER", "0") == "1": / L34: if os.getenv("USE_DYNAMIC_DECODER", "0") == "1":
- `pipeline/llm.py` L9: os.getenv( / L11: "/home/dao-lab/.lmstudio/models/unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-F16.gguf", / L29: use_gpu = os.getenv("USE_GPU", "1") == "1" / L34: n_ctx=4096, / L35: n_gpu_layers=20 if use_gpu else 0,
- `pipeline/schema_extractor.py` L137: schema = extract_schema("/home/dao-lab/stalin/azure_docs/azure.azcollection.azure_rm_virtualnetwork.json")
- `pipeline/select_module_candidates.py` L13: os.getenv("COLBERT_INDEX_ROOT", str(PROJECT_ROOT / "colbert_data")) / L15: COLBERT_EXPERIMENT = os.getenv("COLBERT_EXPERIMENT", "phase3_colbert") / L16: COLBERT_ZERO_INDEX_NAME = os.getenv("COLBERT_ZERO_INDEX_NAME", "phase3_colbert_zero") / L17: COLBERT_FT_INDEX_NAME = os.getenv("COLBERT_FT_INDEX_NAME", "phase3_colbert_ft") / L19: os.getenv("BM25_DOC_MAP", str(PROJECT_ROOT / "colbert_data" / "data" / "doc_map.json")) / L22: RETRIEVER_MODE = os.getenv("RETRIEVER_MODE", "colbert_zero").strip().lower()
- `retrieval/bm25_colbert_retriever.py` L69: or os.getenv("ANSIBLE_DOCS_DIR", str(self.project_root / "docs"))
- `retrieval/build_embeddings.py` L47: parser.add_argument("--docs-dir", default=os.getenv("ANSIBLE_DOCS_DIR", "/home/dao-lab/stalin/docs")) / L48: parser.add_argument("--output", default=os.getenv("ANSIBLE_EMBEDDINGS_FILE", "ansible_embeddings.pkl"))
- `retrieval/embedding_retriever.py` L12: EMBEDDINGS_FILE = os.getenv(
- `retrieval/hybrid_colbert_retriever.py` L83: or os.getenv("ANSIBLE_DOCS_DIR", str(self.project_root / "docs"))
- `retrieval/retrieve_topk.py` L10: DOC_DIR = os.getenv("ANSIBLE_DOCS_DIR", str(Path(__file__).resolve().parent.parent / "docs"))
- `scripts/check_missing_training_samples.py` L5: BENCHMARK = Path("/home/dao-lab/stalin/phase3_trigger_engine/benchmark_all_repaired.jsonl") / L6: DOCMAP = Path("/home/dao-lab/stalin/phase3withcolbert/colbert_data/data/doc_map.json")
- `scripts/index_colbert.py` L112: gpus=1,
- `scripts/test_train.py` L13: os.environ.setdefault("MASTER_ADDR", "127.0.0.1") / L14: os.environ.setdefault("MASTER_PORT", "29501") / L15: os.environ.setdefault("WORLD_SIZE", "1") / L16: os.environ.setdefault("RANK", "0") / L17: os.environ.setdefault("LOCAL_RANK", "0") / L26: root="/home/dao-lab/stalin/phase3withcolbert/experiments", / L43: gpus=max(1, torch.cuda.device_count()), / L48: root="/home/dao-lab/stalin/phase3withcolbert/experiments", / L55: triples="/home/dao-lab/stalin/phase3withcolbert/colbert_ft/data/triples.train.tsv", / L56: queries="/home/dao-lab/stalin/phase3withcolbert/colbert_ft/data/queries.train.tsv", / L57: collection="/home/dao-lab/stalin/phase3withcolbert/colbert_ft/data/collection.tsv",
- `scripts/train_colbert.py` L34: os.environ.setdefault("MASTER_ADDR", "127.0.0.1") / L35: os.environ.setdefault("MASTER_PORT", "29500") / L36: os.environ.setdefault("WORLD_SIZE", "1") / L37: os.environ.setdefault("RANK", "0") / L38: os.environ.setdefault("LOCAL_RANK", "0") / L73: gpus=max(1, torch.cuda.device_count()),
- `scripts/train_colbert_finetune.py` L58: gpus=1,
- `tests/demo_constrained_decoding.py` L4: MODEL_PATH = "/home/dao-lab/.lmstudio/models/unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-F16.gguf" / L8: n_ctx=2048, / L9: n_gpu_layers=20,
- `tests/test_real_module.py` L11: model_path="/home/dao-lab/.lmstudio/models/unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-F16.gguf", / L12: n_ctx=2048, / L13: n_gpu_layers=20,

## Captured paths in structured assets
Paths below contain machine-specific strings in UTF-8 JSON/metadata or environment captures. A per-case historical result remains immutable even when it references an old machine. Review or rebuild runtime assets before independent replay.
- `colbert_data/data/doc_map.json`
- `colbert_ft/experiments/phase3_colbert_ft/scripts.train_colbert/2026-07/09/15.37.22/checkpoints/colbert/config.json`
- `evaluation/benchmark_test10/failures.jsonl`
- `evaluation/benchmark_test100/failures.jsonl`
- `evaluation/benchmark_test100_colbert/failures.jsonl`
- `evaluation/benchmark_test10_colbert/failures.jsonl`
- `evaluation/bm25100/failures.jsonl`
- `evaluation/bm25_colbert100/failures.jsonl`
- `evaluation/colbert_ft100/failures.jsonl`
- `evaluation/colbert_zero100/failures.jsonl`
- `evaluation/generated_meta/test_1.json`
- `evaluation/generated_meta/test_10.json`
- `evaluation/generated_meta/test_11.json`
- `evaluation/generated_meta/test_12.json`
- `evaluation/generated_meta/test_13.json`
- `evaluation/generated_meta/test_14.json`
- `evaluation/generated_meta/test_15.json`
- `evaluation/generated_meta/test_16.json`
- `evaluation/generated_meta/test_17.json`
- `evaluation/generated_meta/test_18.json`
- `evaluation/generated_meta/test_19.json`
- `evaluation/generated_meta/test_2.json`
- `evaluation/generated_meta/test_20.json`
- `evaluation/generated_meta/test_21.json`
- `evaluation/generated_meta/test_22.json`
- `evaluation/generated_meta/test_23.json`
- `evaluation/generated_meta/test_24.json`
- `evaluation/generated_meta/test_25.json`
- `evaluation/generated_meta/test_26.json`
- `evaluation/generated_meta/test_27.json`
- `evaluation/generated_meta/test_28.json`
- `evaluation/generated_meta/test_29.json`
- `evaluation/generated_meta/test_3.json`
- `evaluation/generated_meta/test_30.json`
- `evaluation/generated_meta/test_31.json`
- `evaluation/generated_meta/test_32.json`
- `evaluation/generated_meta/test_33.json`
- `evaluation/generated_meta/test_34.json`
- `evaluation/generated_meta/test_35.json`
- `evaluation/generated_meta/test_36.json`
- `evaluation/generated_meta/test_37.json`
- `evaluation/generated_meta/test_38.json`
- `evaluation/generated_meta/test_39.json`
- `evaluation/generated_meta/test_4.json`
- `evaluation/generated_meta/test_40.json`
- `evaluation/generated_meta/test_41.json`
- `evaluation/generated_meta/test_42.json`
- `evaluation/generated_meta/test_43.json`
- `evaluation/generated_meta/test_44.json`
- `evaluation/generated_meta/test_45.json`
- `evaluation/generated_meta/test_46.json`
- `evaluation/generated_meta/test_47.json`
- `evaluation/generated_meta/test_48.json`
- `evaluation/generated_meta/test_49.json`
- `evaluation/generated_meta/test_5.json`
- `evaluation/generated_meta/test_50.json`
- `evaluation/generated_meta/test_6.json`
- `evaluation/generated_meta/test_7.json`
- `evaluation/generated_meta/test_8.json`
- `evaluation/generated_meta/test_9.json`
- `evaluation/hybrid100/failures.jsonl`
- `evaluation/hybrid_colbert100/failures.jsonl`
- `evaluation/hybrid_colbert5/failures.jsonl`
- `evaluation/phase3_corpus_full/failures.jsonl`
- `evaluation/phase3_corpus_full/summary.jsonl`
- `evaluation/phase3_corpus_sample/summary.jsonl`
- `evaluation/phase4_backtracking10/failures.jsonl`
- `evaluation/phase4_backtracking100/failures.jsonl`
- `evaluation/phase4_backtracking5/failures.jsonl`
- `evaluation/phase4_backtracking500/failures.jsonl`
- `evaluation/phase4_dynamic10/failures.jsonl`
- `evaluation/phase4_dynamic200/failures.jsonl`
- `evaluation/phase4_dynamic500/failures.jsonl`
- `hfdoccgen_environment.yml`
- `output_out.txt`
- `phase1_results.txt`
- `phase2_results.txt`
- `phase3_decoder_time_triggers_output.txt`
- `phase3_results.txt`
