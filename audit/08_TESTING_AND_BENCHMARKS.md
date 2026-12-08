# Testing and benchmarks
Windows CPython 3.13.2. Used -B to disable bytecode writes. No pytest installed. Modules below run as scripts. Counts describe executed fixture assertions or startup errors, not benchmark cases. No runner-reported skips or warnings.
|Command|Exit|Observation|
|---|---:|---|
| `python -B -m evaluation.test_cases_40` | 0 | Fixture size assertion passed; no generation performed. |
| `python -B -m evaluation.test_cases_50` | 0 | Fixture size assertion passed; no generation performed. |
| `python -B -m evaluation.test_yaml_grammar` | 1 | FileNotFoundError: [Errno 2] No such file or directory: '/home/dao-lab/stalin/azure_docs/azure.azcollection.azure_rm_virtualnetwork.json' |
| `python -B -m evaluation.test_subnet_grammar` | 1 | ModuleNotFoundError: No module named 'pipeline.extract_params_grammar' |
| `python -B -m evaluation.test_state_grammar` | 1 | ModuleNotFoundError: No module named 'pipeline.grammar_builder' |
| `python -B -m evaluation.test_phase3_decoder_time_triggers` | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| `python -B tests/test_embedding_retriever.py` | 1 | ModuleNotFoundError: No module named 'embedding_retriever' |
| `python -B tests/test_real_module.py` | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
## Saved runs re-counted from per-case records
Historical artifacts only. Each row recounts exact matches and parseable outputs from the stored cases. A matching summary verifies arithmetic, not model reproducibility.
|Run under evaluation/|Cases|Exact matches|YAML valid|Recorded passes|
|---|---:|---:|---:|---:|
| benchmark_test10 | 10 | 3 | 10 | 3 |
| benchmark_test100 | 100 | 17 | 98 | 17 |
| benchmark_test100_colbert | 100 | 9 | 97 | 9 |
| benchmark_test10_colbert | 10 | 2 | 9 | 2 |
| bm25100 | 100 | 4 | 96 | 4 |
| bm25_colbert100 | 100 | 9 | 97 | 9 |
| colbert_ft100 | 100 | 13 | 97 | 13 |
| colbert_zero100 | 100 | 9 | 97 | 9 |
| debug1 | 1 | 1 | 1 | 1 |
| hybrid100 | 100 | 17 | 98 | 17 |
| hybrid_colbert100 | 100 | 13 | 98 | 13 |
| hybrid_colbert5 | 5 | 0 | 5 | 0 |
| phase4_backtracking10 | 10 | 2 | 10 | 2 |
| phase4_backtracking100 | 100 | 18 | 99 | 18 |
| phase4_backtracking5 | 5 | 0 | 5 | 0 |
| phase4_backtracking500 | 500 | 79 | 497 | 79 |
| phase4_dynamic10 | 10 | 2 | 10 | 2 |
| phase4_dynamic200 | 200 | 47 | 200 | 47 |
| phase4_dynamic500 | 500 | 117 | 496 | 117 |
- Extra state=present: 3/500. Example query: Ensure a line is present in demo-path
- Missing source/destination: 2/500. Example query: Extract archive from demo-src into demo-dest
- Reference has nested dict/list and fails exact match: 33/500. Example query: Create command and responses for expect
- Module mismatch: 150/500. Example query: Ensure service demo-resource is running
## Coverage of each test-like module
All test and demo scripts were statically inspected. Remaining model probes use unavailable runtime assets or can initialize a model cache, training or an index. They were not launched. Zero test outcomes are inferred for an unexecuted module.
- `evaluation/test_cases_40.py` ? exercises TESTS.extend, dict, create_case, delete_case, info_case. Assertions: len(TESTS) == 40.
- `evaluation/test_cases_50.py` ? exercises list, TESTS.extend. Assertions: len(TESTS) == 50.
- `evaluation/test_dns_grammar.py` ? exercises extract_schema, generate_constrained_json. Assertions: none; printed output or startup only.
- `evaluation/test_dynamic_decoder.py` ? exercises select_document, extract_schema, generate_dynamic_yaml. Assertions: none; printed output or startup only.
- `evaluation/test_feature_grammars.py` ? exercises lru_cache, Llama, build_grammar, LlamaGrammar.from_string, f'\nExtract Azure module parameters.\n\nReturn only JSON.\n\nUser request:\n{query}\n\nJSON:\n'.strip, get_llm, llm, response['choices'][0]['text'].strip, run_case, main, json.loads, repr. Assertions: none; printed output or startup only.
- `evaluation/test_grammar_pipeline.py` ? exercises extract_schema, build_grammar, generate_constrained_json. Assertions: none; printed output or startup only.
- `evaluation/test_info_generation.py` ? exercises Llama, extract_schema, build_grammar, LlamaGrammar.from_string, llm. Assertions: none; printed output or startup only.
- `evaluation/test_info_grammar.py` ? exercises extract_schema. Assertions: none; printed output or startup only.
- `evaluation/test_phase1_debug.py` ? exercises doc.get, f'{collection}.{module}'.strip, StagewiseDynamicDecoder, main, select_document, extract_schema, _module_fqn_from_doc, decoder.plan_pieces, generate_dynamic_yaml, json.load, yaml.safe_load, LlamaGrammar.from_string. Assertions: none; printed output or startup only.
- `evaluation/test_phase1_smoke.py` ? exercises doc.get, f'{collection}.{module}'.strip, main, select_document, extract_schema, _module_fqn_from_doc, generate_dynamic_yaml, sys.exit, json.load, out.strip, yaml.safe_load. Assertions: none; printed output or startup only.
- `evaluation/test_phase1_switches.py` ? exercises doc.get, f'{collection}.{module}'.strip, main, select_document, extract_schema, _module_fqn_from_doc, generate_dynamic_yaml, out.strip, yaml.safe_load, json.load. Assertions: meta['switch_count'] >= 1; out.strip(); parsed is not None.
- `evaluation/test_phase2_parser_state.py` ? exercises doc.get, f'{collection}.{module}'.strip, main, select_document, extract_schema, _module_fqn_from_doc, generate_parser_state_yaml, yaml.safe_load, json.load. Assertions: parsed is not None.
- `evaluation/test_phase3_decoder_time_triggers.py` ? exercises doc.get, f'{collection}.{module}'.strip, main, select_document, extract_schema, _module_fqn_from_doc, generate_parser_state_yaml, yaml.safe_load, json.load. Assertions: parsed is not None; meta['trigger_log']; meta['decoder_log']; meta['parser_log']; 'fire:header_emitted' in meta['trigger_log'].
- `evaluation/test_state_grammar.py` ? exercises extract_schema, build_grammar. Assertions: none; printed output or startup only.
- `evaluation/test_subnet_grammar.py` ? exercises extract_schema, generate_constrained_json. Assertions: none; printed output or startup only.
- `evaluation/test_trigger_and_hints.py` ? exercises select_document, extract_schema, infer_active_fields, infer_value_hints, build_yaml_grammar, generate_constrained_yaml. Assertions: none; printed output or startup only.
- `evaluation/test_trigger_grammar.py` ? exercises select_document, extract_schema, select_fields, build_yaml_grammar, generate_constrained_yaml. Assertions: none; printed output or startup only.
- `evaluation/test_trigger_state.py` ? exercises select_document, extract_schema, infer_active_fields, project_schema, build_yaml_grammar, generate_constrained_yaml. Assertions: none; printed output or startup only.
- `evaluation/test_value_hints.py` ? exercises select_document, extract_schema, infer_active_fields, infer_value_hints, build_yaml_grammar, generate_constrained_yaml. Assertions: none; printed output or startup only.
- `evaluation/test_yaml_grammar.py` ? exercises extract_schema, build_yaml_grammar, yaml.safe_load. Assertions: none; printed output or startup only.
- `scripts/test_colbert.py` ? exercises json.loads, isinstance, hasattr, argparse.ArgumentParser, ap.add_argument, ap.parse_args, load_doc_map, main, path.read_text, list, zip, getattr, Path, Run().context, ColBERTConfig, Searcher, RunConfig, extract_rows, int, rows.append, Run, searcher.search, doc. Assertions: none; printed output or startup only.
- `scripts/test_train.py` ? exercises os.environ.setdefault, torch.cuda.is_available, colbert_init, ColBERTConfig, main, torch.cuda.set_device, Run().context, train, max, RunConfig, torch.cuda.device_count, Run. Assertions: none; printed output or startup only.
- `tests/demo_constrained_decoding.py` ? exercises Llama, LlamaGrammar.from_string, llm. Assertions: none; printed output or startup only.
- `tests/test_colbert_retriever.py` ? exercises ColBERTRetriever, retriever.retrieve, Path(__file__).resolve, Path. Assertions: none; printed output or startup only.
- `tests/test_embedding_retriever.py` ? exercises retrieve, round. Assertions: none; printed output or startup only.
- `tests/test_real_module.py` ? exercises LlamaGrammar.from_string, Llama, llm. Assertions: none; printed output or startup only.

## Read-only component probe

CPython -B, project root on sys.path. Called extract_schema on the workspace sibling Structured-generation/nl2structure/guidance_pipeline/docs/ansible.builtin.copy.json, then infer_active_fields, infer_value_hints(include_placeholders=False), and build_yaml_grammar. Input: Copy from demo-src to demo-dest. Fields: ['dest', 'src']. Hints: {'dest': 'demo-dest', 'remote_src': 'demo-src', 'src': 'demo-src'}. Grammar: 276 characters. This exercised real document loading and grammar construction without inference or grammar compilation.

## Required-key cross-check

Reparsed local schema for the generated module, normalized aliases, then checked full-SCM dynamic500 rows for absent required fields. 0 such rows identified. The scorer can still return full credit on incomplete synthetic inputs.

## Interpretation and historical claims

- The three phase text logs report 44/50 exact and 1.0000 YAML validity; their bytes are identical. The separate saved phase4_dynamic200 JSON rows independently establish 200 parseable outputs and 47 exact matches. Neither source constitutes a new inference run.
- No matching completed 1/10 pass summary was established in this checkout. The four saved 10-case summaries report 3, 2, 2 and 2 passes. output_out.txt stops at the progress marker [1/10] Evaluating, without a final score.
- Both 500-case runs contain the same questions in the same order and every record in each supplies meta.backtracks_used. It is zero in all 1,000 records. Their 117 versus 79 exact matches cannot be interpreted as a measured improvement or penalty caused by actually rolling a field back. The historical configurations or code may differ.
- The repaired benchmark exactly matches the 500 dynamic run questions in order. All 400 training queries in colbert_ft/splits/train.jsonl occur in that evaluation. The stored train and test expected-module sets have zero intersection, but the full-corpus score is not a held-out-only score. Checkpoint provenance is unknown.
- Historical missing directional keys, surplus state and module mismatches have concrete saved examples above. The 33 failures with a nested reference establish association, not that nesting caused every failure. In the current component probe, src and dest both activate, but remote_src receives a string hint even though the documented type is bool. _compute_plan incorporates hint keys in addition to triggered fields.
- Syntax uses safe_load and a non-None result. Task shape is only examined downstream by _extract_module_args_from_yaml. SCM checks allowed names and top-level types or choices; missing required fields, nested contents and inter-field constraints lack a full check. Module accuracy is string equality. Field precision/recall/F1 use key sets. Value accuracy normalizes values as strings. AAM averages module, key and value scores; AC averages AAM and SCM. Exact match demands the module and the whole expected field set/values. A parse failure can lower module accuracy without the module_mismatch flag being set.
- Retrieval success and Hits@k compare selected paths/identifiers to gold. That establishes document identity only. No citation-level evidence that generated values come from documentation; no execution-based validation of intended system state. No independent per-nested-node correctness or full Ansible playbook validation.
- Benchmarks were not rerun. They open results and failures for writing, current Python lacks model dependencies, the GGUF was not found in the Git root, and source locations in the passage map do not resolve. No installation, network model fetch, training, inference or result overwrite was attempted. Saved score arithmetic and deterministic pre-generation behavior were reproducible.

## Additional read-only probes

Invoked retrieval.retrieve_topk.retrieve_topk with ANSIBLE_DOCS_DIR set in the audit process to the independent sibling corpus. Query: copy a file from source to destination. First three returned items: [(9.85, 'cisco.nxos.nxos_file_copy.json'), (9.85, 'community.network.ce_file_copy.json'), (8.85, 'f5networks.f5_modules.bigip_file_copy.json')]. Elapsed 6.9 s including corpus scanning. This tests the standalone lexical backend, not the default ColBERT path.

Constructed ParserState, saved a checkpoint with a 25-token budget and piece index 2, mutated output, and restored. Original empty output restored: True; restored budget and index: (25, 2). DecoderTimeTriggerEngine classification for labels: {'scalar-direct': 'SCALAR_EMITTED', 'scalar-grammar': 'BLOCK_EMITTED', 'list-grammar': 'BLOCK_EMITTED', 'dict-grammar': 'BLOCK_EMITTED', 'list-item': 'LIST_ITEM_EMITTED', 'dict-pair': 'DICT_PAIR_EMITTED'}. No model was loaded.

## Remaining safe evaluation-script startup checks
Ran from Git root with bytecode disabled. Each command below stopped at an import before querying a model or writing output. These are startup errors, with no executed test cases or reported skips.

|Command|Exit|Actual last message|
|---|---:|---|
| python -B -m evaluation.test_dns_grammar | 1 | ModuleNotFoundError: No module named 'pipeline.extract_params_grammar' |
| python -B -m evaluation.test_dynamic_decoder | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_feature_grammars | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_grammar_pipeline | 1 | ModuleNotFoundError: No module named 'pipeline.extract_params_grammar' |
| python -B -m evaluation.test_info_generation | 1 | ModuleNotFoundError: No module named 'pipeline.grammar_builder' |
| python -B -m evaluation.test_phase1_debug | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_phase1_smoke | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_phase1_switches | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_phase2_parser_state | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_trigger_and_hints | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_trigger_grammar | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_trigger_state | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| python -B -m evaluation.test_value_hints | 1 | ModuleNotFoundError: No module named 'llama_cpp' |
| `python -B -m evaluation.test_info_grammar` | 1 | FileNotFoundError: [Errno 2] No such file or directory: '/home/dao-lab/stalin/azure_docs/azure.azcollection.azure_rm_virtualnetwork_info.json' |
| `python -B -m scripts.test_colbert --help` | 1 | C:\Program Files\Python313\python.exe: No module named scripts.test_colbert |
| `python -B -c "import runpy; runpy.run_path('tests/test_colbert_retriever.py',run_name='__main__')"` | 1 | ModuleNotFoundError: No module named 'colbert' |
| `python -B tests/demo_constrained_decoding.py` | 1 | ModuleNotFoundError: No module named 'llama_cpp' |

Final audit tally: 25 existing-module invocations, two fixture modules exited successfully, 23 startup errors; zero model-generation assertions executed. The 50-case fixture imports the 40-case fixture, so size assertions overlap. Separate read-only component probes are not test-suite passes. scripts/test_train.py launches distributed training and was deliberately not run.

Direct-path retry after the scripts namespace lookup failed: `python -B scripts/test_colbert.py --help` exited 1 with ModuleNotFoundError: No module named 'colbert'. Including this retry: 26 commands, 2 successful fixture loads, 24 startup errors across 23 distinct failing modules.
