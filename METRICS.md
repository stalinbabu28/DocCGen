# Paper metrics (offline re-scorer)

`evaluation/score_paper_metrics.py` re-reads finished runs and the frozen gold. It loads no model and only adds files.

**All results from it are exploratory.** These metrics were added after the pilot had been seen. The pre-registered results in `VM_IR_ARM_REPORT.md` are unchanged.

All of them compare one generated task with one reference task. None runs Ansible or measures whether the task does what the request meant.

## Running it

```
python -B -m scripts.fetch_lint_schema      # once
python -B -m evaluation.score_paper_metrics --docs-root DOCS --out outputs/paper_metrics --sanity \
    --runs outputs/experiments/vm_pilot150_* \
    --legacy evaluation/phase4_dynamic500 evaluation/phase4_backtracking500
```

- Needs `jsonschema`. The GPU environment does not include it, so run this where it is installed (first run: Python 3.13, jsonschema 4.23.0). Without it the program stops; the two tests that need it are skipped.
- The lint schema is not in the repository (see below). The fetch script downloads it into `evaluation/schemas/cache/`, which git ignores. Without it the program stops with the command to run, and the tests that need it are skipped.
- Each run gets `paper_scores.jsonl` and `paper_summary.json`, or `..._TAG.*` with `--tag TAG`. `--out` gets `report.json` and `report.md`.
- It refuses to start if any of those files exists. For a second pass, give a new `--tag` and `--out`.
- A run is accepted only if it is a validation run with the same frozen data and module documents as recorded in its `meta.json`.

## Metrics

| Name | Meaning |
|---|---|
| `ansible_aware` | Our implementation of Pujar et al. (2023), as cited in DocCGen A.1.6 |
| `schema_correct` | `[task]` satisfies the pinned ansible-lint tasks schema |
| `schema_valid` | Our existing check against the module's documented options. Reported beside `schema_correct`, not replaced |
| `average_correctness` | Footnote only (see Limitations). Mean of `ansible_aware` and `schema_correct` per task. **Our composite**, not the paper's. The legacy code used (AAM + SCM) / 2 with different definitions |
| `module_correct` | Unchanged from `score_generation.py`; not folded into any composite |
| `key_f1` | The existing `arg_f1`: F1 over top-level argument **keys**, values ignored, 0 when the module is wrong |
| `key_f1_ungated` | The same rule applied to whatever module was written |
| `key_precision`, `key_recall` | The two parts of `key_f1`, from the existing scorer; 0 when the module is wrong |
| `key_f1_given_module_correct`, `key_precision_given_module_correct` | Means over the tasks with the right module. The set differs between runs, so compare runs only through the paired tables |
| `invented_key_rate` | Share of written argument keys that the written module does not document (aliases are documented), pooled over all keys of a run |
| `duplicate_keys` | Share of outputs in which a mapping repeats a key, judged on the longest run of whole lines that parses (same rule as `ir_report.py`) |
| `extra_keys_per_task` | Written argument keys that the gold does not have, per task, for whatever module was written; also given the right module |

### Key counts: choices and blind spots

- Only top-level argument keys of the module are counted. A task keyword written **inside** the module arguments (`register`, `name`, ...) counts as invented.
- The text of a free-form command is not a key.
- Modules that accept any key have no invented keys.
- `invented_key_rate` and `extra_keys_per_task` need parseable output with exactly one known module. Other outputs are **left out, not counted as clean**; each summary reports how many were measured. For the raw arm that is only 81 of 150.
- A repeated key is read once by the YAML parser, so repetition shows in `duplicate_keys`, not in the key counts.
- In the constrained arms `invented_key_rate` and `duplicate_keys` are 0 by construction: the grammar cannot write them. That is a property of the decoder, not a measured skill of the model.

## Limitations

- **Ansible Aware ignores extra keys by design**, as in the definition, so it cannot see invented or runaway keys. Read `invented_key_rate`, `duplicate_keys`, `key_precision` and `extra_keys_per_task` beside it.
- **Our Schema Correct checks task structure only and saturates** (94 to 100% on every pilot run, 825 of 825 gold references).
- **12 of 825 OOD validation references use a short name the existing scorer cannot credit even for the gold** (see Sanity checks).
- **`average_correctness` has a floor near 0.5**, because `schema_correct` is almost always 1. It is a footnote, not a headline metric.

## Schema Correct: what it does not check

The schema checks **task structure only**: the types of task keywords (`become`, `when`, `register`, ...) and that the task is not a play or a block. It allows any other key, so **module names and module arguments are not checked at all**. A task calling a module that does not exist passes.

Read `ansible_aware` and `schema_valid` beside it. The paper does not say which schema file or version it used.

Version: `src/ansiblelint/schemas/tasks.json` from ansible-lint `v26.11.1` (commit `b5609548ec49df35aabb89b6cb71de8f398cd195`). ansible-lint is licensed GPL-3.0, so **the file is not stored in this repository**. `scripts/fetch_lint_schema.py` downloads that commit and keeps it only if its SHA-256 matches the one recorded in `evaluation/schemas/ansible_lint_tasks.source.json`; the re-scorer checks the hash again on every run.

## Ansible Aware

Taken from the definition: the score is the mean over the **gold** task's top-level key-value pairs; key order and `name` are ignored; a pair scores the mean of its key score and value score; lists and mappings are scored recursively; a missing key scores 0; extra generated keys cost nothing; short module names are expanded to the full name; near-equivalent modules get partial credit.

Everything below is **not specified** there and is an engineering decision.

| # | Engineering decision |
|---|---|
| E1 | Partial credit is `p` = 0.5 (`--partial-credit`). Near-equivalent groups, `ansible.builtin` only: command/shell, copy/template, package/apt/dnf/yum |
| E2 | Module pair: key score `p`, value score `p` × argument score, so the pair is `p` × (1 + argument score) / 2. `p` is 1 for the right module and 0 otherwise. The arguments of an equivalent module are compared as they are |
| E3 | The top-level pairs are the module and every task keyword of the gold (`register`, `when`, ...). `loop` and `with_items` are not treated as the same key |
| E4 | Lists are aligned **by position**. A missing position scores 0; extra items cost nothing. A single value where the gold has a list is read as a one-item list |
| E5 | An empty gold mapping or list is matched by any mapping or list |
| E6 | Scalars are equal after the existing normalisation (booleans, numbers, whitespace, Jinja braces) |
| E7 | Key aliases are replaced by canonical names at the top level of the arguments only |
| E8 | `args:` is merged into the module arguments on both sides; the module's own arguments win |
| E9 | A string of only `k=v` words becomes a mapping. Otherwise it stays a string, which matches only an equal string |
| E10 | For free-form modules (command, shell, ...), the string is split into `cmd` and the known parameters (`chdir`, `creates`, `removes`, `executable`, `stdin`, `stdin_add_newline`, `strip_empty_ends`, `warn`), so it compares with the mapping form. Other `k=v` words stay in the command |
| E11 | If the output holds several module keys, the one matching the gold counts and the rest are extra keys |
| E12 | A short name shared by several modules is accepted when it is written exactly as the gold writes it |
| E13 | Output that is not one YAML mapping, or a crashed generation, scores 0 |

## Comparisons and intervals

Yes/no metrics have Wilson 95% intervals; means and pooled rates have bootstrap 95% intervals (5,000 resamples, seed 0, resampling tasks). Comparisons are paired by task, with a bootstrap p-value and Holm correction over k within each family of three. With 5,000 resamples the smallest possible p is 0.0004.

| Family | Tasks |
|---|---|
| A (raw) against B_k, `ansible_aware` | All |
| IR_k against B_k, `ansible_aware` | All |
| IR_k against B_k, `key_f1` and `key_precision` | Both decoders **selected** the gold module (`module` in `results.jsonl`). The choice is made before the arms diverge, so conditioning on it does not depend on what either arm did next. An IR output that then fails to parse scores 0 |
| The same, sensitivity check | Both outputs **parse** with the gold module. This drops IR failures, so it conditions on an outcome |

## Sanity checks (`--sanity`, 825 OOD validation references)

Gold against itself; Schema Correct on the gold; and three damaged copies (first argument dropped, first argument value changed, module replaced). In the `corruptions` block, `key_f1_lower` refers to **`key_f1_ungated`**, so a low count for `change_value` and `wrong_module` is expected: that metric ignores values and the module.

12 of the 825 references write `awx.awx.credential` as `credential`, a shared short name. The existing scorer cannot credit that spelling even for the gold itself (`module_correct`, `key_f1` and `key_f1_ungated` are 0); `ansible_aware` can (E12).

## Legacy 500-task outputs

Their `results.jsonl` has a different layout, which the re-scorer converts (`--legacy`). Their references are synthetic and mostly contain placeholder values that also appear in the query. Do not compare them with the pilot.
