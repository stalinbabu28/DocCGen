"""Offline re-scoring with the paper's YAML metrics. Loads no model; only adds files. See METRICS.md.

    python -B -m scripts.fetch_lint_schema      (once; the schema is not kept in the repository)
    python -B -m evaluation.score_paper_metrics --docs-root DOCS --out NEW_DIR
        [--runs RUN_DIR ...] [--legacy LEGACY_DIR ...] [--partial-credit 0.5] [--sanity] [--tag TAG]

Each run directory receives paper_scores[_TAG].jsonl and paper_summary[_TAG].json. NEW_DIR receives the report over
all runs. Nothing is overwritten. These metrics were added after the pilot was seen: exploratory only.

Schema Correct needs the jsonschema package, which is not part of the GPU environment.
"""
import argparse
import hashlib
import json
import re
import statistics
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

from evaluation.ir_report import RESAMPLES, SEED, bootstrap_p, duplicate_keys
from evaluation.pilot_report import bootstrap_difference, holm
from evaluation.retrieval_eval import load, read
from evaluation.run_experiment import docs_fingerprint, manifest_sha256
from evaluation.score_generation import canonical_args, f1, identify, make_modules, normalise, parse_task, score, wilson
from pipeline.ansible_schema import lookup
from pipeline.generate import Catalog

SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
SCHEMA_SOURCE = SCHEMA_DIR / "ansible_lint_tasks.source.json"

# Engineering decisions (METRICS.md).
PARTIAL_CREDIT = 0.5
EQUIVALENT = tuple(frozenset("ansible.builtin." + name for name in group) for group in
                   (("command", "shell"), ("copy", "template"), ("package", "apt", "dnf", "yum")))
FREE_FORM_PARAMS = {"chdir", "creates", "removes", "executable", "stdin", "stdin_add_newline", "strip_empty_ends",
                    "warn"}
WORD = re.compile(r"""(?:\{\{.*?\}\}|\{%.*?%\}|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s"'{]|\{|["'])+""", re.S)
PARAMETER = re.compile(r"([A-Za-z_]\w*)=(.*)\Z", re.S)

BINARY = ("module_correct", "schema_correct", "schema_valid", "duplicate_keys")
CONTINUOUS = ("ansible_aware", "average_correctness", "key_f1", "key_precision", "key_recall", "key_f1_ungated")
A_VS_B = (("raw", "b1_k1", 1), ("raw", "b2_k3", 3), ("raw", "b3_k10", 10))  # (other, B, k)
B_VS_IR = (("ir_k1", "b1_k1", 1), ("ir_k3", "b2_k3", 3), ("ir_k10", "b3_k10", 10))


# --- Ansible Aware -----------------------------------------------------------------------------

def unquote(text):
    return text[1:-1] if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'" else text


def parse_inline(text, free_form):
    """An argument string as a mapping where it can be read as one, otherwise unchanged."""
    words = WORD.findall(text)
    found = [PARAMETER.match(word) for word in words]
    if not free_form:
        if words and all(found):
            return {m.group(1): unquote(m.group(2)) for m in found}
        return text
    result, command = {}, []
    for word, match in zip(words, found):
        if match and match.group(1) in FREE_FORM_PARAMS:
            result[match.group(1)] = unquote(match.group(2))
        else:
            command.append(word)
    if command:
        result["cmd"] = " ".join(command) if result else text.strip()
    return result


def module_arguments(schema, value, extra):
    """One form for both sides: string, mapping and task-level args become one mapping."""
    free_form = bool(schema and schema.free_form)
    if value is None:
        value = {}
    elif isinstance(value, str):
        value = parse_inline(value, free_form)
    if isinstance(extra, dict):
        if value == "" or isinstance(value, dict):
            value = extra | (value or {})
    if not isinstance(value, dict):
        return value
    table = lookup(schema.options) if schema else {}
    result = {}
    for key, item in value.items():
        key = str(key)
        if free_form and key == "_raw_params":
            key = "cmd"
        result[table[key].name if key in table else key] = item
    return result


def compare(gold, generated):
    """Value score in [0, 1]. Only what the gold holds is scored; extra entries are ignored."""
    if isinstance(gold, dict):
        generated = {} if generated is None else generated
        if not isinstance(generated, dict):
            return 0.0
        if not gold:
            return 1.0
        found = {str(k): v for k, v in generated.items()}
        return statistics.fmean((1 + compare(v, found[str(k)])) / 2 if str(k) in found else 0.0
                                for k, v in gold.items())
    if isinstance(gold, list):
        if not gold:
            return float(generated is None or isinstance(generated, list))
        if not isinstance(generated, list):
            generated = [] if generated is None else [generated]  # Ansible reads one value as a list
        return statistics.fmean(compare(v, generated[i]) if i < len(generated) else 0.0 for i, v in enumerate(gold))
    return float(normalise(gold) == normalise(generated))


def credit(gold, generated, partial):
    if gold == generated:
        return 1.0
    return partial if any(gold in group and generated in group for group in EQUIVALENT) else 0.0


def gold_module_key(task, module, record_module, modules):
    return next(k for k in task if modules.resolve(k, record_module)[0] == module)


def ansible_aware(task, example, catalog, modules, partial=PARTIAL_CREDIT):
    """Mean over the gold task's top-level pairs (name ignored) of mean(key score, value score)."""
    if not isinstance(task, dict):
        return 0.0
    gold = parse_task(example["output"])
    module = example["gold_module"]
    spelling = gold_module_key(gold, module, example["record_module"], modules)

    best = None  # (credit, module, key) of the generated key that answers the gold module key
    for key in task:
        fqn = modules.resolve(key, None)[0]
        if fqn is None and key == spelling:
            fqn = module  # an ambiguous short name written exactly as the gold writes it
        if fqn and credit(module, fqn, partial) > (best[0] if best else 0.0):
            best = (credit(module, fqn, partial), fqn, key)

    scores = []
    if best is None:
        scores.append(0.0)
    else:
        reference = module_arguments(catalog.schema(module), gold[spelling], gold.get("args"))
        answer = module_arguments(catalog.schema(best[1]), task[best[2]], task.get("args"))
        scores.append(best[0] * (1 + compare(reference, answer)) / 2)
    for key, value in gold.items():
        if key in ("name", "args", spelling):
            continue
        scores.append((1 + compare(value, task[key])) / 2 if key in task else 0.0)
    return statistics.fmean(scores)


# --- Schema Correct ----------------------------------------------------------------------------

def schema_record(source=SCHEMA_SOURCE):
    """The pinned schema and where it came from; refuses a changed copy."""
    record = json.loads(Path(source).read_text(encoding="utf-8"))
    path = Path(source).parent / record["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Pinned lint schema not found at {path}. "
                                "Fetch it with: python -B -m scripts.fetch_lint_schema")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != record["sha256_lf"]:
        raise ValueError(f"Pinned schema changed: {record['file']}")
    return record, json.loads(data.decode("utf-8"))


def lint_validator():
    try:
        import jsonschema
    except ImportError as error:
        raise SystemExit("Schema Correct needs the jsonschema package; nothing was installed") from error
    try:
        schema = schema_record()[1]
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    jsonschema.Draft7Validator.check_schema(schema)
    return jsonschema.Draft7Validator(schema)


def schema_correct(task, validator):
    """Does [task] satisfy ansible-lint's tasks schema? Structure only, not module arguments."""
    return isinstance(task, dict) and validator.is_valid([task])


# --- key F1 ------------------------------------------------------------------------------------

def key_f1_ungated(task, example, catalog, modules):
    """arg_f1's rule applied to whatever module was written."""
    if not isinstance(task, dict):
        return 0.0
    module, spelling, _ = identify(task, modules)
    if module is None:
        return 0.0
    gold = parse_task(example["output"])
    gold_key = gold_module_key(gold, example["gold_module"], example["record_module"], modules)
    generated = canonical_args(catalog.schema(module), task[spelling])
    reference = canonical_args(catalog.schema(example["gold_module"]), gold[gold_key])
    if not (isinstance(generated, dict) and isinstance(reference, dict)):
        return float(generated == reference)
    hit = len(set(generated) & set(reference))
    precision = hit / len(generated) if generated else float(not reference)
    recall = hit / len(reference) if reference else float(not generated)
    return f1(precision, recall)


# --- argument keys -----------------------------------------------------------------------------

def written_arguments(schema, value, extra):
    """The argument keys the output actually wrote, aliases made canonical.

    The text of a free-form command is not a key, so the "cmd" that module_arguments derives from a
    string is left out.
    """
    free_form = bool(schema and schema.free_form)
    arguments = module_arguments(schema, value, extra)
    if not isinstance(arguments, dict):
        return set()
    keys = set(arguments)
    if free_form and isinstance(value, str):
        given = set(parse_inline(value, True)) - {"cmd"} | set(extra if isinstance(extra, dict) else ())
        keys &= given
    return keys


def key_counts(task, example, catalog, modules):
    """Generated, undocumented and non-gold argument keys of the module that was written.

    All are None where there is nothing to measure: unparseable output or no single known module.
    """
    empty = dict.fromkeys(("generated_keys", "invented_keys", "extra_keys"))
    if not isinstance(task, dict):
        return empty
    module, spelling, _ = identify(task, modules)
    if module is None:
        return empty
    schema = catalog.schema(module)
    keys = written_arguments(schema, task[spelling], task.get("args"))
    gold = parse_task(example["output"])
    gold_key = gold_module_key(gold, example["gold_module"], example["record_module"], modules)
    reference = module_arguments(catalog.schema(example["gold_module"]), gold[gold_key], gold.get("args"))
    reference = set(reference) if isinstance(reference, dict) else set()
    documented = set(lookup(schema.options))  # canonical names and aliases
    return {"generated_keys": len(keys), "invented_keys": 0 if schema.any_keys else len(keys - documented),
            "extra_keys": len(keys - reference)}


# --- one record, one run -----------------------------------------------------------------------

def paper_score(record, example, catalog, modules, validator, partial=PARTIAL_CREDIT):
    existing = score(record, example, catalog, modules)
    crashed = record["status"] == "exception"  # as in score(): every quality metric is zero
    task = None if crashed else parse_task(record["output"])
    aware = ansible_aware(task, example, catalog, modules, partial)
    correct = schema_correct(task, validator)
    return {"id": record["id"], "arm": record["arm"], "gold_module": example["gold_module"],
            "ansible_aware": aware, "schema_correct": correct, "average_correctness": (aware + correct) / 2,
            "key_f1": 0.0 if crashed else existing["arg_f1"],
            "key_precision": 0.0 if crashed else existing["arg_precision"],
            "key_recall": 0.0 if crashed else existing["arg_recall"],
            "duplicate_keys": duplicate_keys(record["output"]),
            "selected_module": record.get("module"),
            **key_counts(task, example, catalog, modules),
            "key_f1_ungated": 0.0 if crashed else key_f1_ungated(task, example, catalog, modules),
            "module_correct": existing["module_correct"], "schema_valid": existing["schema_valid"]}


def mean_interval(values):
    values = np.asarray(values, dtype=float) * 100
    rng = np.random.default_rng(SEED)
    means = values[rng.integers(0, len(values), (RESAMPLES, len(values)))].mean(axis=1)
    return {"mean": round(float(values.mean()), 2),
            "bootstrap95": [round(float(np.percentile(means, p)), 2) for p in (2.5, 97.5)]}


def summarise(rows):
    total = len(rows)
    summary = {"tasks": total}
    for key in BINARY:
        hits = sum(bool(r[key]) for r in rows)
        summary[key] = {"percent": round(100 * hits / total, 2), "count": hits, "wilson95": wilson(hits, total)}
    for key in CONTINUOUS:
        summary[key] = mean_interval([r[key] for r in rows])
    for key in ("key_f1", "key_precision"):
        given = [r[key] for r in rows if r["module_correct"]]
        summary[f"{key}_given_module_correct"] = {"tasks": len(given)} | (mean_interval(given) if given else {})
    measured = [r for r in rows if r["generated_keys"] is not None]
    invented, written = (np.array([r[k] for r in measured], dtype=float) for k in ("invented_keys", "generated_keys"))
    summary["invented_key_rate"] = {"tasks_measured": len(measured), "invented": int(invented.sum()),
                                    "generated_keys": int(written.sum())}
    if written.sum():  # pooled over keys; the interval resamples tasks
        picks = np.random.default_rng(SEED).integers(0, len(measured), (RESAMPLES, len(measured)))
        totals = written[picks].sum(axis=1)
        rates = 100 * invented[picks].sum(axis=1)[totals > 0] / totals[totals > 0]
        summary["invented_key_rate"] |= {
            "percent": round(float(100 * invented.sum() / written.sum()), 2),
            "bootstrap95": [round(float(np.percentile(rates, q)), 2) for q in (2.5, 97.5)]}
    for name, rows_used in (("extra_keys_per_task", measured),
                            ("extra_keys_per_task_given_module_correct", [r for r in measured if r["module_correct"]])):
        entry = {"tasks_measured": len(rows_used)}
        if rows_used:
            interval = mean_interval([r["extra_keys"] for r in rows_used])  # in hundredths
            entry |= {"mean": round(interval["mean"] / 100, 3),
                      "bootstrap95": [round(v / 100, 3) for v in interval["bootstrap95"]]}
        summary[name] = entry
    return summary


def legacy_inputs(directory):
    """Records and gold from a phase-4 results file, which carries its own (synthetic) reference."""
    records, gold = [], {}
    for number, row in enumerate(read(Path(directory) / "results.jsonl")):
        key, module = str(number), row["expected_module"]
        records.append({"id": key, "arm": "legacy", "status": "ok", "output": row["generated_yaml"] or ""})
        gold[key] = {"id": key, "gold_module": module, "record_module": module, "query": row["query"],
                     "output": yaml.safe_dump({module: row["expected_fields"]}, sort_keys=False, allow_unicode=True)}
    return records, gold


def run_inputs(directory, examples, data_dir, docs_sha):
    meta = json.loads((Path(directory) / "meta.json").read_text(encoding="utf-8"))
    if meta["config"].get("part") != "valid":
        raise SystemExit(f"{directory}: only validation runs may be re-scored")
    if meta["data_manifest_sha256"] != manifest_sha256(Path(data_dir) / "manifest.json"):
        raise SystemExit(f"{directory}: run used different frozen data")
    if meta["docs"]["sha256"] != docs_sha:
        raise SystemExit(f"{directory}: run used different module documents")
    records = read(Path(directory) / "results.jsonl")
    if sorted(r["id"] for r in records) != sorted(meta["task_ids"]):
        raise SystemExit(f"{directory}: results do not cover the run's tasks exactly")
    return records, examples, meta


def differs_from_existing(directory, rows):
    """Metrics that disagree with the run's own scores.jsonl; expected to be empty."""
    path = Path(directory) / "scores.jsonl"
    if not path.exists():
        return None
    old = {r["id"]: r for r in read(path)}
    return {name: count for name, other in (("module_correct", "module_correct"), ("schema_valid", "schema_valid"),
                                            ("key_f1", "arg_f1"))
            if (count := sum(abs(float(r[name]) - float(old[r["id"]][other])) > 1e-9 for r in rows))}


# --- comparisons -------------------------------------------------------------------------------

def same_correct_module(row_a, row_b):
    """Both decoders selected the gold module. The choice is made before the two arms diverge."""
    return row_a["selected_module"] == row_b["selected_module"] == row_a["gold_module"]


def both_parsed_correct(row_a, row_b):
    return row_a["module_correct"] and row_b["module_correct"]


def comparisons(runs, families):
    """B minus the other arm. runs: {short name: (meta, {id: row})}. Holm within each family.

    families: {name: (pairs, metric, condition or None)}; a condition keeps the tasks it accepts.
    """
    result = {}
    for family, (pairs, metric, condition) in families.items():
        table = []
        for other, b, k in pairs:
            if other not in runs or b not in runs:
                continue
            (meta_a, a), (meta_b, rows_b) = runs[other], runs[b]
            for name, value in (("task ids", lambda m: sorted(m["task_ids"])),
                                ("model revision", lambda m: (m.get("model") or {}).get("revision")),
                                ("machine", lambda m: (m.get("machine") or {}).get("hostname"))):
                if value(meta_a) != value(meta_b):
                    raise SystemExit(f"{other} and {b} may not be compared: {name} differs")
            ids = sorted(i for i in a if condition is None or condition(a[i], rows_b[i]))
            if not ids:
                continue
            x, y = [a[i][metric] for i in ids], [rows_b[i][metric] for i in ids]
            mean, interval = bootstrap_difference(x, y, RESAMPLES, SEED)
            table.append({"k": k, "other": other, "b": b, "tasks": len(ids),
                          "other_mean": round(100 * statistics.fmean(x), 2), "b_mean": round(100 * statistics.fmean(y), 2),
                          "difference_points": mean, "bootstrap95": interval, "p": bootstrap_p(x, y)})
        for row, adjusted in zip(table, holm([row["p"] for row in table])):
            row["holm_p"] = adjusted
        result[family] = table
    return result


FAMILIES = {"A_vs_B ansible_aware, all tasks": (A_VS_B, "ansible_aware", None),
            "B_vs_IR ansible_aware, all tasks": (B_VS_IR, "ansible_aware", None),
            "B_vs_IR key_f1, same correct module selected": (B_VS_IR, "key_f1", same_correct_module),
            "B_vs_IR key_precision, same correct module selected": (B_VS_IR, "key_precision", same_correct_module),
            "B_vs_IR key_f1, both outputs parse with the correct module": (B_VS_IR, "key_f1", both_parsed_correct),
            "B_vs_IR key_precision, both outputs parse with the correct module":
                (B_VS_IR, "key_precision", both_parsed_correct)}


# --- sanity checks -----------------------------------------------------------------------------

def corrupt(task, spelling, kind):
    """A damaged copy of a gold task, or None where the damage does not apply."""
    copy, arguments = dict(task), task[spelling]
    if kind == "wrong_module":
        other = "ansible.builtin.ping" if spelling.rsplit(".", 1)[-1] == "debug" else "ansible.builtin.debug"
        return {(other if k == spelling else k): v for k, v in task.items()}
    if not isinstance(arguments, dict) or not arguments:
        return None
    first = next(iter(arguments))
    if kind == "drop_key":
        copy[spelling] = {k: v for k, v in arguments.items() if k != first}
    else:
        copy[spelling] = arguments | {first: "corrupted-value-0"}
    return copy


def sanity(examples, catalog, modules, validator, partial):
    """Checks (a) to (c) on gold references. Uses no test row."""
    perfect, passing, failed = 0, 0, []
    damage = {k: {"applicable": 0, "ansible_aware_lower": 0, "ansible_aware_not_lower": 0, "key_f1_lower": 0,
                  "schema_correct_lost": 0} for k in ("drop_key", "change_value", "wrong_module")}
    values = []
    for example in examples:
        record = {"id": example["id"], "arm": "gold", "status": "ok", "output": example["output"]}
        whole = paper_score(record, example, catalog, modules, validator, partial)
        values += [whole[k] for k in CONTINUOUS]
        perfect += abs(whole["ansible_aware"] - 1) < 1e-12
        passing += whole["schema_correct"]
        if not whole["schema_correct"]:
            failed.append(example["id"])
        task = parse_task(example["output"])
        spelling = gold_module_key(task, example["gold_module"], example["record_module"], modules)
        for kind, tally in damage.items():
            bad = corrupt(task, spelling, kind)
            if bad is None:
                continue
            record["output"] = yaml.safe_dump(bad, sort_keys=False, allow_unicode=True)
            got = paper_score(record, example, catalog, modules, validator, partial)
            values += [got[k] for k in CONTINUOUS]
            tally["applicable"] += 1
            tally["ansible_aware_lower"] += got["ansible_aware"] < whole["ansible_aware"] - 1e-12
            tally["ansible_aware_not_lower"] += got["ansible_aware"] >= whole["ansible_aware"] - 1e-12
            tally["key_f1_lower"] += got["key_f1_ungated"] < whole["key_f1_ungated"] - 1e-12
            tally["schema_correct_lost"] += whole["schema_correct"] and not got["schema_correct"]
    return {"tasks": len(examples), "gold_vs_gold_ansible_aware_is_1": perfect, "gold_schema_correct": passing,
            "gold_schema_incorrect_ids": failed, "corruptions": damage, "values_checked": len(values),
            "values_outside_0_1": sum(not 0 <= v <= 1 for v in values)}


# --- report ------------------------------------------------------------------------------------

def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def markdown(report):
    def cell(summary, key):
        entry = summary[key]
        value = entry.get("percent", entry.get("mean"))
        if value is None:
            return "n/a"
        low, high = entry.get("wilson95") or entry["bootstrap95"]
        return f"{value} [{low}, {high}]"

    def rows(columns):
        return table(["run", "tasks"] + list(columns),
                     [[name, s["tasks"]] + [cell(s, c) for c in columns] for name, s in report["runs"].items()])
    parts = ["# Paper metrics, re-scored offline (EXPLORATORY: added after the pilot was seen)",
             f"Partial credit {report['partial_credit']}. Percentages with 95% intervals: Wilson for yes/no "
             "metrics, bootstrap for means. Reference-based proxies.",
             "## Correctness", rows(("ansible_aware", "schema_correct", "schema_valid", "module_correct")),
             "## Argument keys", rows(("key_f1", "key_precision", "key_recall", "key_f1_ungated",
                                       "key_f1_given_module_correct", "key_precision_given_module_correct")),
             "## Keys that should not be there",
             rows(("invented_key_rate", "duplicate_keys", "extra_keys_per_task",
                   "extra_keys_per_task_given_module_correct")),
             table(["run", "tasks with keys measured", "invented / written keys"],
                   [[name, s["invented_key_rate"]["tasks_measured"],
                     f"{s['invented_key_rate']['invented']} / {s['invented_key_rate']['generated_keys']}"]
                    for name, s in report["runs"].items()]),
             "## Footnote: average_correctness (our composite; floor near 50, not a headline metric)",
             rows(("average_correctness",))]
    for family, entries in report["comparisons"].items():
        if entries:
            parts += [f"## {family}: B minus the other arm (paired bootstrap; Holm over k)",
                      table(["k", "other", "B", "n", "other mean", "B mean", "difference (points)", "95% interval", "p",
                             "Holm p"],
                            [[r["k"], r["other"], r["b"], r["tasks"], r["other_mean"], r["b_mean"],
                              r["difference_points"], r["bootstrap95"], f"{r['p']:.3g}", f"{r['holm_p']:.3g}"]
                             for r in entries])]
    if report.get("sanity"):
        parts += ["## Sanity checks on gold references", "```json\n" + json.dumps(
            {k: v for k, v in report["sanity"].items() if k != "gold_schema_incorrect_ids"}, indent=1) + "\n```"]
    return "\n\n".join(parts) + "\n"


def write_new(path, text):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--legacy", nargs="*", default=[])
    parser.add_argument("--data", default="data_frozen/v1")
    parser.add_argument("--docs-root", required=True)
    parser.add_argument("--out", required=True, help="new directory for the report over all runs")
    parser.add_argument("--prefix", default="vm_pilot150_", help="stripped from run names for the comparisons")
    parser.add_argument("--partial-credit", type=float, default=PARTIAL_CREDIT)
    parser.add_argument("--tag", default="", help="suffix for the per-run files, to keep earlier ones")
    parser.add_argument("--sanity", action="store_true", help="check the metrics on OOD validation references")
    args = parser.parse_args(argv)
    if not 0 <= args.partial_credit <= 1:
        raise SystemExit("--partial-credit must lie in [0, 1]")

    out = Path(args.out)
    suffix = f"_{args.tag}" if args.tag else ""
    scores_name, summary_name = f"paper_scores{suffix}.jsonl", f"paper_summary{suffix}.json"
    outputs = [out / "report.json", out / "report.md"]
    for directory in args.runs + args.legacy:
        outputs += [Path(directory) / scores_name, Path(directory) / summary_name]
    present = [str(p) for p in outputs if p.exists()]
    if present:  # checked before any work, so a refusal leaves nothing half written
        raise SystemExit("Refusing to overwrite: " + ", ".join(present))

    validator = lint_validator()
    manifest, examples, corpus = load(args.data)
    examples = {e["id"]: e for e in examples}
    catalog = Catalog(corpus, args.docs_root)
    modules = make_modules(catalog)
    fingerprint = docs_fingerprint(args.docs_root)
    source = schema_record()[0]
    stamp = {"exploratory": "metrics added after the pilot was seen", "partial_credit": args.partial_credit,
             "lint_schema": {k: source[k] for k in ("version", "commit", "sha256_lf")},
             "jsonschema": version("jsonschema"), "data_manifest_sha256": manifest_sha256(Path(args.data) / "manifest.json"),
             "docs_sha256": fingerprint["sha256"]}

    report = dict(stamp, runs={}, differs_from_existing_scores={})
    compared = {}
    for directory, legacy in [(d, False) for d in args.runs] + [(d, True) for d in args.legacy]:
        meta = None
        if legacy:
            records, gold = legacy_inputs(directory)
        else:
            records, gold, meta = run_inputs(directory, examples, args.data, fingerprint["sha256"])
        rows = [paper_score(r, gold[r["id"]], catalog, modules, validator, args.partial_credit) for r in records]
        name = Path(directory).name.removeprefix(args.prefix)
        summary = summarise(rows)
        report["runs"][name] = summary
        if meta:
            compared[name] = (meta, {r["id"]: r for r in rows})
            report["differs_from_existing_scores"][name] = differs_from_existing(directory, rows)
        write_new(Path(directory) / scores_name, "".join(json.dumps(r) + "\n" for r in rows))
        write_new(Path(directory) / summary_name,
                  json.dumps(dict(stamp, reference="synthetic (legacy)" if legacy else "frozen validation",
                                  **summary), indent=1))
    report["comparisons"] = comparisons(compared, FAMILIES)
    if args.sanity:
        wanted = sorted(r["id"] for r in read(Path(args.data) / "split_ood.jsonl") if r["split"] == "valid")
        report["sanity"] = sanity([examples[i] for i in wanted], catalog, modules, validator, args.partial_credit)
    out.mkdir(parents=True, exist_ok=True)
    write_new(out / "report.json", json.dumps(report, indent=1))
    write_new(out / "report.md", markdown(report))
    print("wrote", out / "report.md")


if __name__ == "__main__":
    main()
