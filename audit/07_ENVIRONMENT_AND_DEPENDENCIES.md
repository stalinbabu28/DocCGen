# Environment and dependencies

## What the checkout declares

No tracked requirements.txt, setup.py, setup.cfg, pyproject.toml, Dockerfile, CI workflow, environment lock, README or installation guide was found. .gitignore explicitly excludes hfdoccgen_environment.yml, *.txt, *.gguf, indexes, datasets and numerous result directories. The working copy contains three ignored environment captures. hfdoccgen_environment.yml is a Linux Conda export with Python 3.11.15, build strings and pip entries. hfdoccgen_explicit.txt captures explicit Conda packages; hfdoccgen_pip.txt captures pip versions. Report 02 distinguishes files actually on disk from files in Git.

## Requirements by workflow

|Workflow|Actual dependencies or resources|Evidence|
|---|---|---|
|Offline schema/grammar construction|Python standard library; modern type syntax, including runtime union annotations in parts of the project. No project-wide minimum tested.|pipeline/schema_extractor.py, pipeline/yaml_grammar_builder.py. Plain text GBNF can be built without a model.|
|Normal inference|llama-cpp-python 0.3.31; PyYAML 6.0.3; compatible GGUF; retrieval backend|pipeline/llm.py:get_llm, pipeline/extract_params_yaml.py. Default gpt-oss-20b-F16.gguf external to repository, context 4096. USE_GPU=1 selects 20 GPU layers; 0 requests CPU. Performance and memory fit unmeasured.|
|Embedding/hybrid|numpy 2.4.6, sentence-transformers 5.5.1, all-MiniLM-L6-v2 weights, embedding database and retrievable source documents|retrieval/embedding_retriever.py:retrieve loads model and pickle at import time. Model cache hit or download required.|
|Sparse|rank-bm25 0.2.2, NumPy, compatible document map and source paths|retrieval/bm25_retriever.py:BM25Retriever.|
|Late-interaction retrieval|colbert-ai 0.2.22, PyTorch, matching indexes, checkpoint/tokenizer and passage map|retrieval/colbert_retriever.py:ColBERTRetriever, colbert_data/.|
|Training/indexing|Torch 1.13.1 captured alongside transformers 5.12.0, triton 3.7.0, ColBERT and GPU-oriented runtime|scripts/train_colbert_finetune.py:main requests gpus=1, amp=True. Index CLI accepts checkpoint, collection, index root and name. These historical pins and platform builds have no validated independent dependency resolution. A conflict is possible; none was established by installing packages.|
|Tests and evaluation|Standard library, YAML, NumPy plus model/backend for most scripts. Fixture lists run with standard Python. No declared pytest requirement.|evaluation/test_cases_40.py, evaluation/evaluate_phase3_benchmark.py and report 08.|

## Runtime contract and portability

- Run from the Git root so package imports and relative inputs resolve. Interactive command: `python -m pipeline.full_doccgen`. Supply MODEL_PATH for an independently obtained compatible model. No verified download script or model digest for the generator.
- RETRIEVER_MODE selects hybrid, bm25, colbert_zero, colbert_ft, bm25_colbert or hybrid_colbert. Controls include ANSIBLE_DOCS_DIR, ANSIBLE_EMBEDDINGS_FILE, BM25_DOC_MAP, COLBERT_INDEX_ROOT, COLBERT_EXPERIMENT, COLBERT_ZERO_INDEX_NAME, COLBERT_FT_INDEX_NAME and COLBERT_FUSION_INDEX_NAME. Support differs by selector. Setting the docs variable alone does not rewrite source paths in serialized artifacts. Some training scripts configure MASTER_ADDR, MASTER_PORT, rank and world size.
- USE_PHASE3_DECODER and USE_DYNAMIC_DECODER enable alternate generation in the interactive wrapper. The multi-collection evaluator calls the parser-state generator directly. The benchmark invocation is `python -m evaluation.evaluate_phase3_benchmark --benchmark benchmark_all_repaired.jsonl --output-dir <new-run-directory>`. It writes outputs, and was not executed.
- CUDA support depends on the installed llama.cpp build, driver and selected training/backend path. No proven universal CUDA version, minimum VRAM, CPU-only ColBERT training path or tested Windows setup. No Ansible binary is used as the main generation or scoring oracle. No credentials are required by the inspected local generation path.
- Current Windows CPython 3.13.2 can import YAML and locate NumPy. Import discovery found sentence_transformers; availability is not a successful model load. No llama_cpp, colbert or pytest was discoverable. No packages installed or upgraded.
- Direct project imports are a lower bound. Torch and Transformers can be needed transitively or for training even when the basic grammar path does not import them. The complete captured distributions below are historical environment evidence, not a recommended installation list. No specific dependency was proven safe to uninstall.

## Independently available document corpus

Every one of the 9,387 distinct source basenames resolves in workspace Structured-generation/nl2structure/guidance_pipeline/docs. All 500 repaired benchmark rows resolve there. SHA-256 matches for the 500 stored doc_hash fields: 500 raw and 0 after CRLF normalization. Basename availability alone is insufficient to validate all index-to-document bindings.

## Historical pip snapshot

- aiohappyeyeballs==2.7.1
- aiohttp==3.14.1
- aiosignal==1.4.0
- annotated-doc==0.0.4
- anyio==4.13.0
- attrs==26.1.0
- bitarray==3.8.2
- blinker==1.9.0
- certifi==2026.5.20
- charset-normalizer==3.4.8
- click==8.4.1
- colbert-ai==0.2.22
- cuda-bindings==13.3.1
- cuda-pathfinder==1.5.5
- cuda-toolkit==13.0.2
- datasets==5.0.0
- dill==0.4.1
- diskcache==5.6.3
- faiss-gpu==1.14.3
- filelock==3.29.3
- Flask==3.1.3
- frozenlist==1.8.0
- fsspec==2026.4.0
- gitdb==4.0.12
- GitPython==3.1.50
- h11==0.16.0
- hf-xet==1.5.1
- httpcore==1.0.9
- httpx==0.28.1
- huggingface_hub==1.19.0
- idna==3.18
- itsdangerous==2.2.0
- Jinja2==3.1.6
- joblib==1.5.3
- llama_cpp_python==0.3.31
- markdown-it-py==4.2.0
- MarkupSafe==3.0.3
- mdurl==0.1.2
- mpmath==1.3.0
- multidict==6.7.1
- multiprocess==0.70.19
- narwhals==2.22.1
- networkx==3.6.1
- ninja==1.13.0
- numpy==2.4.6
- nvidia-cublas==13.1.1.3
- nvidia-cublas-cu11==11.10.3.66
- nvidia-cublas-cu12==12.9.2.10
- nvidia-cuda-cupti==13.0.85
- nvidia-cuda-nvrtc==13.0.88
- nvidia-cuda-nvrtc-cu11==11.7.99
- nvidia-cuda-nvrtc-cu12==12.9.86
- nvidia-cuda-runtime==13.0.96
- nvidia-cuda-runtime-cu11==11.7.99
- nvidia-cuda-runtime-cu12==12.9.79
- nvidia-cudnn-cu11==8.5.0.96
- nvidia-cudnn-cu13==9.20.0.48
- nvidia-cufft==12.0.0.61
- nvidia-cufile==1.15.1.6
- nvidia-curand==10.4.0.35
- nvidia-curand-cu12==10.3.10.19
- nvidia-cusolver==12.0.4.66
- nvidia-cusparse==12.6.3.3
- nvidia-cusparselt-cu13==0.8.1
- nvidia-nccl-cu13==2.29.7
- nvidia-nvjitlink==13.0.88
- nvidia-nvshmem-cu13==3.4.5
- nvidia-nvtx==13.0.85
- packaging==26.0
- pandas==3.0.3
- propcache==0.5.2
- pyarrow==24.0.0
- Pygments==2.20.0
- python-dateutil==2.9.0.post0
- python-dotenv==1.2.2
- PyYAML==6.0.3
- rank-bm25==0.2.2
- regex==2026.5.9
- requests==2.34.2
- rich==15.0.0
- safetensors==0.8.0
- scikit-learn==1.9.0
- scipy==1.17.1
- sentence-transformers==5.5.1
- shellingham==1.5.4
- six==1.17.0
- smmap==5.0.3
- sympy==1.14.0
- threadpoolctl==3.6.0
- tokenizers==0.22.2
- torch==1.13.1
- tqdm==4.68.2
- transformers==5.12.0
- triton==3.7.0
- typer==0.25.1
- typing_extensions==4.15.0
- ujson==5.13.0
- urllib3==2.7.0
- Werkzeug==3.1.8
- xxhash==3.8.1
- yarl==1.24.2
