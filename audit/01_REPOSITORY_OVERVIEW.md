# Repository overview

Root `C:\Users\stali\Documents\stalin\marvell\code-in-server-dynamic\constrained_pipeline`. Pre-audit branch and refs

```
* main                f8ea038 Enhance dynamic decoder and parser state with new triggers and backtracking support
  remotes/origin/main f8ea038 Enhance dynamic decoder and parser state with new triggers and backtracking support
```

Status before audit: ?? doccgen.zip. Counts {'Git internal': 179, 'tracked': 83, 'ignored': 300, 'untracked': 1}. 563 physical files, 201 subdirectories, 2,044,364,146 bytes including Git internals.

History

```
f8ea038 2026-07-14 Enhance dynamic decoder and parser state with new triggers and backtracking support
bb48944 2026-07-13 enhance parser state decoder with backtracking support
dfaa94e 2026-07-13 Add BM25 and Hybrid ColBERT retrievers with corresponding evaluation and selection logic
850f813 2026-07-12 Add scripts for training, indexing, and testing ColBERT models
1fc226d 2026-07-01 implement parser-state template mutation
a04763e 2026-07-01 implement stage-wise dynamic grammar switching with piece-based constrained decoding
95f3348 2026-06-30 add retrieval metrics
7b255a7 2026-06-29 Initial commit
```

## Complete directory tree by parent

```text

./
  .git/
  .gitignore
  ansible_embeddings.pkl
  azure_embeddings.pkl
  benchmark_all.jsonl
  benchmark_all_repaired.jsonl
  colbert_data/
  colbert_ft/
  doccgen.zip
  evaluation/
  experiments/
  hfdoccgen_environment.yml
  hfdoccgen_explicit.txt
  hfdoccgen_pip.txt
  output_out.txt
  output_retrieval.txt
  phase1_results.txt
  phase2_results.txt
  phase3_decoder_time_triggers_output.txt
  phase3_results.txt
  phase3withcolbert.tar.gz
  phase3withcolbert_backup.tar.gz
  pipeline/
  retrieval/
  scripts/
  test.txt
  tests/

.git/
  COMMIT_EDITMSG
  config
  description
  HEAD
  hooks/
  index
  info/
  logs/
  objects/
  refs/

.git/hooks/
  applypatch-msg.sample
  commit-msg.sample
  fsmonitor-watchman.sample
  post-update.sample
  pre-applypatch.sample
  pre-commit.sample
  pre-merge-commit.sample
  pre-push.sample
  pre-rebase.sample
  pre-receive.sample
  prepare-commit-msg.sample
  push-to-checkout.sample
  sendemail-validate.sample
  update.sample

.git/info/
  exclude

.git/logs/
  HEAD
  refs/

.git/logs/refs/
  heads/
  remotes/

.git/logs/refs/heads/
  main

.git/logs/refs/remotes/
  origin/

.git/logs/refs/remotes/origin/
  main

.git/objects/
  02/
  04/
  05/
  07/
  08/
  09/
  0c/
  0d/
  0f/
  12/
  14/
  17/
  19/
  1a/
  1b/
  1c/
  1d/
  1f/
  20/
  23/
  24/
  26/
  28/
  2a/
  2c/
  2d/
  2e/
  31/
  32/
  34/
  35/
  40/
  42/
  43/
  45/
  49/
  4e/
  51/
  52/
  54/
  58/
  59/
  5c/
  5f/
  60/
  62/
  65/
  67/
  68/
  6a/
  6b/
  70/
  74/
  76/
  77/
  78/
  7a/
  7b/
  7c/
  7d/
  80/
  85/
  88/
  89/
  8b/
  8d/
  8e/
  8f/
  90/
  92/
  95/
  96/
  9a/
  9b/
  9f/
  a0/
  a1/
  a2/
  a5/
  a6/
  a7/
  a8/
  a9/
  ab/
  ae/
  af/
  b1/
  b5/
  b7/
  b8/
  bb/
  bf/
  c1/
  c2/
  c3/
  c9/
  ca/
  cb/
  ce/
  cf/
  d0/
  d1/
  de/
  df/
  e0/
  e1/
  e3/
  e4/
  e6/
  e7/
  e9/
  ed/
  ee/
  f3/
  f5/
  f8/
  fa/
  fc/
  ff/
  info/
  pack/

.git/objects/02/
  693901eab020d29eddb3d829a85b1b141f6056

.git/objects/04/
  45a06b9760416e94cd30ad82084e78c94f5ea9
  66ea8a4e7e5d01df34a9917b186dcf1c0f3290

.git/objects/05/
  3ac05fce261061f50126b5a389f057e139de44
  ff53d4d0cd7d4b0abf6dbde1cc29f95cdeb903

.git/objects/07/
  1eaffabb5b0491eb0ccc4bb4bb17738745b473

.git/objects/08/
  cf1df42694c2ee89d7ac0ea4473cb49a56d198
  daf7d71ae4550073763feda17acfc8dd5aa6b8

.git/objects/09/
  a7468ca317d97743d66aaf9e02b025b166c33e

.git/objects/0c/
  8b41ff113a0804b84ca34a159ae51ad7c365c8

.git/objects/0d/
  8e8eb619133e2841864d6ed18f627b3f3c2358

.git/objects/0f/
  09291f240e0c8880da02551464813556c68575
  ff42e9cdc2a5b9bcc3044650c58b19dd9b52d4

.git/objects/12/
  826547980a2748f4b611c1f305632ef4a1ea6e

.git/objects/14/
  faa0f3f43d7a1c36a7fa49ceb973dfbe1d3913

.git/objects/17/
  ed2bdccc0f0706e1fde7aaa5b3d89801e7fab4

.git/objects/19/
  5b5f2cdbcab971c1b9a31cfec9ee9bcd00eb96
  9ad12192aa0a341ec4a9a09701499b32e74839

.git/objects/1a/
  7efb426ed9754de7c030a7994cd69d6a6a2700

.git/objects/1b/
  a80deb697cc2d7e747163834da8d0e501db4ef

.git/objects/1c/
  5a1080e3f6d4d35d7f0252f53d82d16dca36ea

.git/objects/1d/
  19d4f8102eafaea3a8d3ff7ca49e2501255cd6

.git/objects/1f/
  c226dd53a72dbc126de42efa74881b1a169be6

.git/objects/20/
  1f594c6c8a14a04dcd94cc9db383d178402405

.git/objects/23/
  9b32aea97e69f660458210fefafe02928afb2a
  b6c2b4b0d540c555329654a775a563b8fe30d1

.git/objects/24/
  e69b453b7f0815fae70810c356c53caddcff5a

.git/objects/26/
  f0a2f308168118ce7f1da117cd2caa1260fd62

.git/objects/28/
  de3924ea0dce0eae3dc884aafa557494522c4b

.git/objects/2a/
  b8fa28473117913f1157a609f1b9d3ad302aeb

.git/objects/2c/
  05fe3ebd9b63b52bc2ee08a4b8b25b9e1eb1fe

.git/objects/2d/
  ad95408cd014ae9c2df2d7fac8d757fa1b692a

.git/objects/2e/
  efb87249b3e9e36edfec89346daebba43b8e9d

.git/objects/31/
  c0936cb047657dd367b1ededc80f527d4a720b

.git/objects/32/
  a974caa8337d841055575588e240f5fbeb8338

.git/objects/34/
  29033407ae7daf55d894a0dc4a1c00c83e286d

.git/objects/35/
  1c264b70c36a3a0655f0aafbd3c692f11ec7df
  c952b82dc9a823531a12a4badba23d84db7735

.git/objects/40/
  e7cdd52adfff77bf45c31b48ee23075882bcc4

.git/objects/42/
  18333469574340f1a679d9f001199d720e9eac

.git/objects/43/
  7ba9b013fede2c927f1004eef37b35b927bbf6

.git/objects/45/
  32f1f0c97582b5fd0cc56d43ea1e2628d1a78e
  4fca2303aa90db2602167a4668d16d5b20184e

.git/objects/49/
  35a88b7dc03fac15fe28d612a6889ea18e0d2a
  f27bcaebb421e4c09c914d6e3b9161d5b7a5f6

.git/objects/4e/
  840dfcd63fae8386d0865e17d365610f44b3c9

.git/objects/51/
  a80b7c8b9e8f15a175f2ed6d40d1c730b2bc4e

.git/objects/52/
  e77fb57950d9d0dbd77e04c9d15a9cb5d5913d

.git/objects/54/
  0a0bf9e4d0ce85d07afbe2d6636b99b221c75c

.git/objects/58/
  a8389a27be72ab2d7dbd4f260c2574e103b53b

.git/objects/59/
  02a191e576d42f6517d97925083132f0ce7c0c

.git/objects/5c/
  a87c1422738adaadb13813fc8d0a733cafb963

.git/objects/5f/
  e156ade6848cc74c13321958a683ca84c9c7d9

.git/objects/60/
  447290c1418e6ccb787a59fef9359a52aaa3f6

.git/objects/62/
  b6ab8cb10cb025dceee3cf1fccfffa589bf45f

.git/objects/65/
  7723e8b6ac492fff6245eb95fb5fb8e0892373

.git/objects/67/
  5bd2ee980f29b6ba28809f6e52c05f77d61d79

.git/objects/68/
  22c83c51e2c5b26bb78f851bd32f66d92c7bb5

.git/objects/6a/
  88f13076905499a5629ef42f8eb399d876f181

.git/objects/6b/
  2d494f73cd4e5ed6dd9ef3b3c84d1c3614e58b

.git/objects/70/
  198871a1e89cefcebcf0d7da741b5951e118d4

.git/objects/74/
  59738b0d4f413c5d251bde5b227068e499ec1e
  e1990a32808300df8f0deb43c4c584239b0f30

.git/objects/76/
  ebcb7705456a5b0fc0bebc572a41b2c569f680

.git/objects/77/
  259dd9eafb5b884cb5d93f9c5af9b7af583c9b

.git/objects/78/
  be999ef176ee34a39469fb12ee77cf36b1d2bf

.git/objects/7a/
  f5aec4f27f184d33e1fc10f14f08ecb22802d3

.git/objects/7b/
  255a714f32726e5183a7f219b79cf5933f221a

.git/objects/7c/
  07a70e7303545b23e88d8b8787b9284558a9a5
  6eb7d0b9537f2f922580e7b75788fa55f7a5f2

.git/objects/7d/
  569baac06684c634768acfefad7242f3563eb7

.git/objects/80/
  93cd63046cec580961048d71ecf8f4b75c3c23

.git/objects/85/
  0f813ac6da0dd46a57d10107610e8a632bae7a
  eba4e02d59240b9c7d2b487b013cedf6d6f8d8

.git/objects/88/
  988c8482abde92500b89921983f0a618e5de60
  efd914a7e3eb6511664e63f53cb7a66e5428f2

.git/objects/89/
  fc4d6d0a3f28beca81e040fd417136f2b49de7

.git/objects/8b/
  0ada6a9bcf400d7462062954efec881528de74

.git/objects/8d/
  87e89e36488dd697cd7de5768d19ffb8753669
  eaddb8b784a3ec0d3fbd0206c517428cc678b3

.git/objects/8e/
  43eafaf53a270bd3c1a65d9541137b70f45693

.git/objects/8f/
  0f5a1da94ba3f2b1eabb125776c133b6507f3b

.git/objects/90/
  d51d6ee9fa0b20a9b0a04d3ac46080c6a0b678

.git/objects/92/
  2ab854bde943460153380843732896048efdc1

.git/objects/95/
  f3348614b9a50d238a4c7330d4a3d22c4dc805

.git/objects/96/
  59860ec37d5f5e2b15a009cb929bc68043890c

.git/objects/9a/
  8695958fe654c51507642bbf9377ad3343fcca

.git/objects/9b/
  ac63835995d5f2203dabc885f69989247ff5ca

.git/objects/9f/
  018d8c74ba3310a202483dc14a87f02378ceb1

.git/objects/a0/
  4763ef732f38d2f00c3ff9d5ed51b9371c61da

.git/objects/a1/
  26be8f25c1c5793c85818b39a385fef7f7affe

.git/objects/a2/
  1c09e8751ff878b53cb7080ea23e6125e23344
  7dd15be0516acb1cb878441d893a4d49ea3a27
  eb9243d518aee080af28e09f4328540b3156e7

.git/objects/a5/
  878d23bc9b925b6956d42bc4f63ec432d89a3b

.git/objects/a6/
  ef490d154d5c12f1398a31fe7a0ce929e58dc0

.git/objects/a7/
  23a3303a5af99fc1c6502aec13514ddaf662f0
  63de0a3f3734e556c5390956646944394f01c9
  e63623df738f35729f05284f69d7a76f5ebe4d

.git/objects/a8/
  2366d00d8379f25ab6515bbf4cba309323f231

.git/objects/a9/
  c890893ccc3efd9d3896c8f39bc0f96a82d9b4

.git/objects/ab/
  efdb5facb20f6ba1555f6261d7295a85e6b2ba

.git/objects/ae/
  1a6e5c18a3f3fe8cbad5dbfcbc9d51c88d95e7
  493a9fb1617d047f52af745e2b284ea494805c

.git/objects/af/
  f4d47d2d76f203df2631f17af4d7da2e2873d9

.git/objects/b1/
  bc4e14392480b3cce50e22a8361dd54c2671ee

.git/objects/b5/
  7c8006602aae165caf6197b9849c5b9af32244

.git/objects/b7/
  b056157540dc359c9dbc77007d80863fa67162

.git/objects/b8/
  7eb03d72f653669f8ce14662c7bf8f02c10f52
  8b2dfa6ae81194951da8da1eabc701581e97cf
  ee17e7091781e2cc9375a94aba5318215421ef

.git/objects/bb/
  4894402637df406f19546fe3bdd966260cd11b

.git/objects/bf/
  a1d07eb080dffee2443b6c5943b65ae3b649bf

.git/objects/c1/
  dd0a281cf63f8825422b0b13eb0949f6294820

.git/objects/c2/
  2e3e38a3a0e88e611f8524f295372be56339b8
  a2a25d750c8afcaba505db6c4ab9f87f316e5f

.git/objects/c3/
  f1216a971cc0627abfed41d2c69e8a215782fa

.git/objects/c9/
  d7785b35d02beeddabfac2d3191e92345e3475

.git/objects/ca/
  f53e960c6d3d3ba692df3e15526394f3b6b608

.git/objects/cb/
  e6bfa10669517e79f9e0130e2cafa728947581

.git/objects/ce/
  a3bf7488baa9d0185d7cc7d27e00377946fcbd

.git/objects/cf/
  c062d60a9e5394431bdbd23c98a64b0d89e7c9

.git/objects/d0/
  ccb87346a35efab28e0d3b0f0dbe79818bae72

.git/objects/d1/
  8b63de59c68a1a55afb1555c336e4397deda35

.git/objects/de/
  9ea978791ce5a4d2f2747c1fa0c17fa726eb38

.git/objects/df/
  7c5ce55cbe31c79edba4fb6a91e1fc5cd440e4
  aa94ef4f6b876a2364c5f4adaa3cc2180b514a
  da00515279403f4a64e188a57153281c91462e

.git/objects/e0/
  28df17ec14232ec583f55e22af9a0c6b6d53c3

.git/objects/e1/
  997e77ba0b92611761174ebc1c5d9606a87ce9

.git/objects/e3/
  21a83ce4f38471b34fd14bc74692e8e560aa43
  3386f193ab45f6f8f4b36041d38716101a283d

.git/objects/e4/
  8a551eae451ba3718284aac7ae05d1774263dd
  9cd97e388b923eacb92319d4f048850646f204
  c599cdf6ed76fb80dd05f35f9b15a18d3aad21

.git/objects/e6/
  9de29bb2d1d6434b8b29ae775ad8c2e48c5391

.git/objects/e7/
  a9677e101ad16cf90cc7662f047245e6e19612
  ed194eed634f99d18f0df986dd8f610b546676

.git/objects/e9/
  ea6f22a5a7090fc5264f0c6945cdf75a89d694

.git/objects/ed/
  82c84618972c70fec9050046c5e727054715df
  d0298cbbfe2baf5be49435bbca6c8e6a036da1

.git/objects/ee/
  144381ab214c993741c0b995a3b14c6b03830f

.git/objects/f3/
  b44bcac0db6c8fac472118ea551fc923cca3ed
  b658696e321eb480c560efab6170a4bc594e42

.git/objects/f5/
  4e66e8ee68c9252d37168b7aad681b4dd7868b
  733380670593430a16cd5a12c82c12b2a898dd

.git/objects/f8/
  4814b8c4bf575c77555eb4a569777912085d1a
  60a1f3e7b175fed6d520dea1a0579478f93987
  ea038500d0316089f8947fed2998ed939645fc

.git/objects/fa/
  bcdb29781e484f41fc0967a27ec438db161a86

.git/objects/fc/
  c340b5040c7b2ec928e917179f43116806b4f1

.git/objects/ff/
  80642622acd1f8a0699a29c80f32c67e470d47
  a34b54752081e68199e7e2f44643e898f40c81
  fe4334fcb6baebeba17b8e0ad5d9df1a03d709

.git/objects/info/

.git/objects/pack/

.git/refs/
  heads/
  remotes/
  tags/

.git/refs/heads/
  main

.git/refs/remotes/
  origin/

.git/refs/remotes/origin/
  main

.git/refs/tags/

colbert_data/
  checkpoints/
  data/
  experiments/
  indexes/
  phase3_colbert/

colbert_data/checkpoints/
  colbertv2.0/
  colbertv2.0.tar.gz

colbert_data/checkpoints/colbertv2.0/
  artifact.metadata
  config.json
  pytorch_model.bin
  special_tokens_map.json
  tokenizer.json
  tokenizer_config.json
  vocab.txt

colbert_data/data/
  collection.tsv
  doc_map.json

colbert_data/experiments/

colbert_data/indexes/

colbert_data/phase3_colbert/
  indexes/

colbert_data/phase3_colbert/indexes/
  phase3_colbert_ft/
  phase3_colbert_zero/

colbert_data/phase3_colbert/indexes/phase3_colbert_ft/
  0.codes.pt
  0.metadata.json
  0.residuals.pt
  avg_residual.pt
  buckets.pt
  centroids.pt
  doclens.0.json
  ivf.pid.pt
  metadata.json
  plan.json

colbert_data/phase3_colbert/indexes/phase3_colbert_zero/
  0.codes.pt
  0.metadata.json
  0.residuals.pt
  avg_residual.pt
  buckets.pt
  centroids.pt
  doclens.0.json
  ivf.pid.pt
  metadata.json
  plan.json

colbert_ft/
  checkpoints/
  data/
  experiments/
  split/
  splits/

colbert_ft/checkpoints/

colbert_ft/data/
  collection.tsv
  negatives.debug.jsonl
  queries.train.tsv
  triples.train.tsv

colbert_ft/experiments/
  phase3_colbert_ft/

colbert_ft/experiments/phase3_colbert_ft/
  scripts.train_colbert/

colbert_ft/experiments/phase3_colbert_ft/scripts.train_colbert/
  2026-07/

colbert_ft/experiments/phase3_colbert_ft/scripts.train_colbert/2026-07/
  09/

colbert_ft/experiments/phase3_colbert_ft/scripts.train_colbert/2026-07/09/
  15.37.22/

colbert_ft/experiments/phase3_colbert_ft/scripts.train_colbert/2026-07/09/15.37.22/
  checkpoints/

colbert_ft/experiments/phase3_colbert_ft/scripts.train_colbert/2026-07/09/15.37.22/checkpoints/
  colbert/

colbert_ft/experiments/phase3_colbert_ft/scripts.train_colbert/2026-07/09/15.37.22/checkpoints/colbert/
  artifact.metadata
  config.json
  model.safetensors
  special_tokens_map.json
  tokenizer.json
  tokenizer_config.json
  vocab.txt

colbert_ft/split/

colbert_ft/splits/
  split_manifest.json
  test.jsonl
  train.jsonl
  valid.jsonl

evaluation/
  __init__.py
  __pycache__/
  benchmark_test10/
  benchmark_test100/
  benchmark_test100_colbert/
  benchmark_test10_colbert/
  bm25100/
  bm25_colbert100/
  colbert_ft100/
  colbert_zero100/
  compare_static_dynamic.py
  debug1/
  evaluate_end_to_end_real.py
  evaluate_phase3_benchmark.py
  evaluate_phase3_benchmark_old.py
  evaluate_pipeline.py
  evaluate_retrieval.py
  evaluate_retrievers.py
  evaluate_selector.py
  extract_json.py
  generated_meta/
  generated_yaml/
  hybrid100/
  hybrid_colbert100/
  hybrid_colbert5/
  phase3_corpus_full/
  phase3_corpus_sample/
  phase4_backtracking10/
  phase4_backtracking100/
  phase4_backtracking5/
  phase4_backtracking500/
  phase4_dynamic10/
  phase4_dynamic200/
  phase4_dynamic500/
  retrieval_metrics.py
  retrieval_test/
  run_phase3_corpus.py
  stress_test_dynamic.py
  test_cases_40.py
  test_cases_50.py
  test_dns_grammar.py
  test_dynamic_decoder.py
  test_feature_grammars.py
  test_grammar_pipeline.py
  test_info_generation.py
  test_info_grammar.py
  test_phase1_debug.py
  test_phase1_smoke.py
  test_phase1_switches.py
  test_phase2_parser_state.py
  test_phase3_decoder_time_triggers.py
  test_state_grammar.py
  test_subnet_grammar.py
  test_trigger_and_hints.py
  test_trigger_grammar.py
  test_trigger_state.py
  test_value_hints.py
  test_yaml_grammar.py
  validate_dynamic_grammars.py

evaluation/__pycache__/
  __init__.cpython-310.pyc
  __init__.cpython-311.pyc
  evaluate_phase3_benchmark.cpython-310.pyc
  evaluate_phase3_benchmark.cpython-311.pyc
  evaluate_retrieval.cpython-310.pyc
  evaluate_retrievers.cpython-310.pyc
  retrieval_metrics.cpython-310.pyc
  test_cases_40.cpython-310.pyc
  test_cases_50.cpython-310.pyc

evaluation/benchmark_test10/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/benchmark_test100/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/benchmark_test100_colbert/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/benchmark_test10_colbert/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/bm25100/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/bm25_colbert100/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/colbert_ft100/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/colbert_zero100/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/debug1/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/generated_meta/
  test_1.json
  test_10.json
  test_11.json
  test_12.json
  test_13.json
  test_14.json
  test_15.json
  test_16.json
  test_17.json
  test_18.json
  test_19.json
  test_2.json
  test_20.json
  test_21.json
  test_22.json
  test_23.json
  test_24.json
  test_25.json
  test_26.json
  test_27.json
  test_28.json
  test_29.json
  test_3.json
  test_30.json
  test_31.json
  test_32.json
  test_33.json
  test_34.json
  test_35.json
  test_36.json
  test_37.json
  test_38.json
  test_39.json
  test_4.json
  test_40.json
  test_41.json
  test_42.json
  test_43.json
  test_44.json
  test_45.json
  test_46.json
  test_47.json
  test_48.json
  test_49.json
  test_5.json
  test_50.json
  test_6.json
  test_7.json
  test_8.json
  test_9.json

evaluation/generated_yaml/
  test_1.yml
  test_10.yml
  test_11.yml
  test_12.yml
  test_13.yml
  test_14.yml
  test_15.yml
  test_16.yml
  test_17.yml
  test_18.yml
  test_19.yml
  test_2.yml
  test_20.yml
  test_21.yml
  test_22.yml
  test_23.yml
  test_24.yml
  test_25.yml
  test_26.yml
  test_27.yml
  test_28.yml
  test_29.yml
  test_3.yml
  test_30.yml
  test_31.yml
  test_32.yml
  test_33.yml
  test_34.yml
  test_35.yml
  test_36.yml
  test_37.yml
  test_38.yml
  test_39.yml
  test_4.yml
  test_40.yml
  test_41.yml
  test_42.yml
  test_43.yml
  test_44.yml
  test_45.yml
  test_46.yml
  test_47.yml
  test_48.yml
  test_49.yml
  test_5.yml
  test_50.yml
  test_6.yml
  test_7.yml
  test_8.yml
  test_9.yml

evaluation/hybrid100/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/hybrid_colbert100/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/hybrid_colbert5/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/phase3_corpus_full/
  failures.jsonl
  summary.jsonl

evaluation/phase3_corpus_sample/
  failures.jsonl
  summary.jsonl

evaluation/phase4_backtracking10/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/phase4_backtracking100/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/phase4_backtracking5/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/phase4_backtracking500/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/phase4_dynamic10/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/phase4_dynamic200/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/phase4_dynamic500/
  failures.jsonl
  results.csv
  results.jsonl
  summary.json

evaluation/retrieval_test/
  colbert_ft/
  colbert_zero/
  hybrid/

evaluation/retrieval_test/colbert_ft/
  colbert_ft_results.jsonl
  colbert_ft_summary.csv
  colbert_ft_summary.json

evaluation/retrieval_test/colbert_zero/
  colbert_zero_results.jsonl
  colbert_zero_summary.csv
  colbert_zero_summary.json

evaluation/retrieval_test/hybrid/
  hybrid_results.jsonl
  hybrid_summary.csv
  hybrid_summary.json

experiments/
  default/

experiments/default/
  scripts.test_train/

experiments/default/scripts.test_train/
  2026-07/

experiments/default/scripts.test_train/2026-07/
  09/

experiments/default/scripts.test_train/2026-07/09/
  15.32.02/

experiments/default/scripts.test_train/2026-07/09/15.32.02/
  checkpoints/

experiments/default/scripts.test_train/2026-07/09/15.32.02/checkpoints/
  colbert/

experiments/default/scripts.test_train/2026-07/09/15.32.02/checkpoints/colbert/
  artifact.metadata
  config.json
  model.safetensors
  special_tokens_map.json
  tokenizer.json
  tokenizer_config.json
  vocab.txt

pipeline/
  __init__.py
  __pycache__/
  backtracking.py
  choose_module_llama.py
  decoder_time_triggers.py
  dynamic_decoder.py
  extract_params_yaml.py
  full_doccgen.py
  llm.py
  parser_state.py
  parser_state_decoder.py
  schema_extractor.py
  schema_text_utils.py
  select_document.py
  select_module_candidates.py
  trigger_rules.py
  value_hints.py
  yaml_grammar_builder.py

pipeline/__pycache__/
  __init__.cpython-310.pyc
  __init__.cpython-311.pyc
  backtracking.cpython-311.pyc
  decoder_time_triggers.cpython-310.pyc
  decoder_time_triggers.cpython-311.pyc
  dynamic_decoder.cpython-311.pyc
  llm.cpython-310.pyc
  llm.cpython-311.pyc
  parser_state.cpython-310.pyc
  parser_state.cpython-311.pyc
  parser_state_decoder.cpython-310.pyc
  parser_state_decoder.cpython-311.pyc
  schema_extractor.cpython-310.pyc
  schema_extractor.cpython-311.pyc
  schema_text_utils.cpython-310.pyc
  schema_text_utils.cpython-311.pyc
  select_module_candidates.cpython-310.pyc
  trigger_rules.cpython-310.pyc
  trigger_rules.cpython-311.pyc
  value_hints.cpython-310.pyc
  value_hints.cpython-311.pyc
  yaml_grammar_builder.cpython-310.pyc
  yaml_grammar_builder.cpython-311.pyc

retrieval/
  __init__.py
  __pycache__/
  bm25_colbert_retriever.py
  bm25_retriever.py
  build_embeddings.py
  colbert_retriever.py
  colbert_search.py
  embedding_retriever.py
  hybrid_colbert_retriever.py
  hybrid_retriever.py
  intent_classifier.py
  rerank_results.py
  retrieve_topk.py

retrieval/__pycache__/
  __init__.cpython-310.pyc
  __init__.cpython-311.pyc
  bm25_colbert_retriever.cpython-310.pyc
  bm25_retriever.cpython-310.pyc
  colbert_retriever.cpython-310.pyc
  embedding_retriever.cpython-310.pyc
  hybrid_colbert_retriever.cpython-310.pyc
  hybrid_retriever.cpython-310.pyc
  intent_classifier.cpython-310.pyc
  intent_classifier.cpython-311.pyc
  rerank_results.cpython-310.pyc
  rerank_results.cpython-311.pyc
  retrieve_topk.cpython-310.pyc

scripts/
  build_colbert_collection.py
  build_colbert_collection_v2.py
  build_colbert_collection_v3.py
  build_colbert_finetune_data.py
  check_missing_training_samples.py
  create_train_test_split.py
  index_colbert.py
  index_colbert_finetune.py
  repair_benchmark_queries.py
  test_colbert.py
  test_train.py
  train_colbert.py
  train_colbert_finetune.py

tests/
  demo_constrained_decoding.py
  test_colbert_retriever.py
  test_embedding_retriever.py
  test_real_module.py
```

## Execution architecture

```mermaid
flowchart TD
  Q[User query] --> CLI[full_doccgen.run_pipeline]
  CLI --> R[Rank candidates and choose module]
  R --> D[Selected document JSON]
  D --> S[Extract option schema]
  S --> G[generate_constrained_yaml]
  G --> A[Default whole-task GBNF]
  G --> B[Optional stagewise decoder]
  A --> L[llama.cpp]
  B --> H[Field hints or sampled pieces]
  H --> L
  H --> P[Parser state and retries]
  P --> B
  L --> Y[YAML text]
  B --> Y
  Y --> V[safe_load and extract arguments]
  E[Benchmark rows] --> F[Benchmark-specific document selector]
  F --> S2[Extract selected schema]
  S2 --> B
  V2[Benchmark parser and scorer] --> O[Per-case files and summary]
  Y --> V2
```

Interactive entry is python -m pipeline.full_doccgen. select_document requests 20 candidates; choose_module returns one record and falls back on an unparsable choice. Missing candidates raise. run_pipeline opens the selected file, derives the FQN from collection/module, passes schema and query to generation and returns raw YAML, parsed YAML and params. Read/model exceptions propagate; YAML parsing exceptions become None. The argument extractor can accept another mapping key when the requested module is missing. USE_PHASE3_DECODER takes precedence over USE_DYNAMIC_DECODER; both ultimately reach the same decoder. The benchmark constructs its own selector and always calls generate_parser_state_yaml. Per-stage exceptions are captured as failure reasons. Training, indexing, older evaluators and diagnostic probes are separate entry points. See 02 for all symbols and 08 for actual runtime evidence.
