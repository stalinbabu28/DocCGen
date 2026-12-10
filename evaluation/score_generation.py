"""Reference-based proxy metrics for generated Ansible tasks.

These compare a generated task with the one reference task of the example. They do not
run Ansible and do not measure whether the task would do what the requester intended.

    yaml_valid        parses as YAML into one task mapping
    module_correct    the generated module is the reference module
    schema_valid      no violation of the generated module's documented schema (local validator,
                      not the paper's Schema Correct)
    required_ok       schema_valid's missing_required check alone
    arg_f1 / arg_value_accuracy / exact_match
                      module arguments against the reference; counted as 0 when the module is wrong
    exact_match_full  exact_match and the task keywords (register, when, ...) also equal

Values are compared after normalising booleans (yes/true/on), numbers, whitespace inside
Jinja braces and key aliases. List order matters; mapping order does not.
"""
import json
import math
import re
import statistics

import numpy as np
import yaml

from pipeline.ansible_schema import lookup
from pipeline.ansible_validate import validate
from scripts.freeze_data import Modules

TRUE, FALSE = {"yes", "true", "on", "y"}, {"no", "false", "off", "n"}
BRACES = re.compile(r"\{\{\s*(.*?)\s*\}\}")
BINARY = ("yaml_valid", "module_correct", "schema_valid", "required_ok", "exact_match", "exact_match_full")
CONTINUOUS = ("arg_precision", "arg_recall", "arg_f1", "arg_value_accuracy")


def normalise(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return format(value, "g") if isinstance(value, float) else str(value)
    if isinstance(value, str):
        text = BRACES.sub(r"{{ \1 }}", " ".join(value.split()))
        low = text.lower()
        if low in TRUE:
            return "true"
        if low in FALSE:
            return "false"
        try:
            return format(float(text), "g") if re.fullmatch(r"-?\d+(\.\d+)?", text) else text
        except ValueError:
            return text
    if isinstance(value, list):
        return [normalise(v) for v in value]
    if isinstance(value, dict):
        return {str(k): normalise(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    return str(value)


def canonical_args(schema, arguments):
    """Arguments with top-level aliases replaced by their canonical names."""
    if not isinstance(arguments, dict):
        return normalise(arguments)
    table = lookup(schema.options) if schema else {}
    return normalise({(table[str(k)].name if str(k) in table else str(k)): v for k, v in arguments.items()})


def parse_task(text):
    try:
        value = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError):
        return None
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value if isinstance(value, dict) else None


def identify(task, modules):
    """(module fqn or None, spelling or None, reason)."""
    found = []
    for key in task:
        fqn, _ = modules.resolve(key, None)
        if fqn:
            found.append((fqn, str(key)))
    if len(found) == 1:
        return found[0] + ("ok",)
    return None, None, "several_modules" if found else "no_known_module"


def f1(precision, recall):
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def score(record, example, catalog, modules):
    """Metrics of one generation record against its example."""
    out = {"id": record["id"], "arm": record["arm"], "status": record["status"],
           "gold_module": example["gold_module"]}
    task = parse_task(record["output"])
    metrics = dict.fromkeys(BINARY, False) | dict.fromkeys(CONTINUOUS, 0.0)
    metrics["yaml_valid"] = task is not None
    out["failure"] = None
    if task is None:
        out["failure"] = "invalid_yaml"
    else:
        module, spelling, reason = identify(task, modules)
        out["generated_module"] = module
        if module is None:
            out["failure"] = reason
        else:
            schema = catalog.schema(module)
            violations = validate(schema, task, spelling)
            metrics["schema_valid"] = not violations
            metrics["required_ok"] = not any(code == "missing_required" for code, _ in violations)
            out["violations"] = sorted({code for code, _ in violations})
            metrics["module_correct"] = module == example["gold_module"]
            if not metrics["module_correct"]:
                out["failure"] = "wrong_module"
            else:
                gold_task = yaml.safe_load(example["output"])
                gold_task = gold_task[0] if isinstance(gold_task, list) else gold_task
                gold_spelling = next(k for k in gold_task if modules.resolve(k, example["record_module"])[0] == module)
                generated = canonical_args(schema, task[spelling])
                reference = canonical_args(schema, gold_task[gold_spelling])
                gen_keys = set(generated) if isinstance(generated, dict) else set()
                ref_keys = set(reference) if isinstance(reference, dict) else set()
                if isinstance(reference, dict) and isinstance(generated, dict):
                    hit = len(gen_keys & ref_keys)
                    metrics["arg_precision"] = hit / len(gen_keys) if gen_keys else float(not ref_keys)
                    metrics["arg_recall"] = hit / len(ref_keys) if ref_keys else float(not gen_keys)
                    metrics["arg_value_accuracy"] = (sum(k in generated and generated[k] == reference[k] for k in ref_keys) / len(ref_keys)
                                                     if ref_keys else float(not gen_keys))
                else:  # free-form string or empty arguments
                    same = float(generated == reference)
                    metrics["arg_precision"] = metrics["arg_recall"] = metrics["arg_value_accuracy"] = same
                metrics["arg_f1"] = f1(metrics["arg_precision"], metrics["arg_recall"])
                metrics["exact_match"] = generated == reference
                keywords = lambda t, s: normalise({k: v for k, v in t.items() if k not in ("name", s)})
                metrics["exact_match_full"] = metrics["exact_match"] and keywords(task, spelling) == keywords(gold_task, gold_spelling)
                if not metrics["exact_match"]:
                    out["failure"] = "arguments_differ"
    if record["status"] == "exception":
        out["failure"] = "exception"  # generation crashed; every quality metric is false for this task
    out.update(metrics)
    for key in ("latency_seconds", "retrieval_seconds", "forward_passes", "tokens_fed", "prompt_tokens",
                "generated_tokens", "steps"):
        out[key] = record.get(key)
    if record["arm"] == "doccgen":
        top = record.get("retrieval_top10") or []
        for k in (1, 3, 5, 10):
            out[f"retrieval_hits@{k}"] = example["gold_module"] in top[:k]
    return out


def wilson(successes, total, z=1.96):
    if total == 0:
        return None
    p = successes / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    denominator = 1 + z * z / total
    return [max(0.0, round(100 * (centre - spread) / denominator, 2)),
            min(100.0, round(100 * (centre + spread) / denominator, 2))]


def summarise(scores):
    total = len(scores)
    summary = {"tasks": total, "status": {}, "failure": {}}
    for row in scores:
        summary["status"][row["status"]] = summary["status"].get(row["status"], 0) + 1
        summary["failure"][str(row["failure"])] = summary["failure"].get(str(row["failure"]), 0) + 1
    for key in BINARY:
        hits = sum(bool(r[key]) for r in scores)
        summary[key] = {"percent": round(100 * hits / total, 2), "count": hits, "wilson95": wilson(hits, total)}
    for key in CONTINUOUS:
        summary[key] = round(100 * statistics.fmean(r[key] for r in scores), 2)
    correct = [r for r in scores if r["module_correct"]]
    summary["given_module_correct"] = {"tasks": len(correct)} | {
        key: round(100 * statistics.fmean(r[key] for r in correct), 2) for key in ("exact_match", "arg_f1", "arg_value_accuracy")
    } if correct else {"tasks": 0}
    for key in ("latency_seconds", "generated_tokens", "forward_passes", "prompt_tokens", "steps"):
        values = [r[key] for r in scores if r.get(key) is not None]
        if values:
            summary[key] = {"mean": round(statistics.fmean(values), 3), "median": round(statistics.median(values), 3),
                            "p95": round(float(np.percentile(values, 95)), 3)}
    for k in (1, 3, 5, 10):
        values = [r[f"retrieval_hits@{k}"] for r in scores if f"retrieval_hits@{k}" in r]
        if values:
            summary[f"retrieval_hits@{k}"] = round(100 * sum(values) / len(values), 2)
    return summary


def paired_difference(scores_a, scores_b, metric, seed=0, resamples=2000):
    """Mean of B minus A over tasks present in both, with a paired bootstrap 95% interval."""
    a, b = {r["id"]: r for r in scores_a}, {r["id"]: r for r in scores_b}
    ids = sorted(set(a) & set(b))
    diff = np.array([float(b[i][metric]) - float(a[i][metric]) for i in ids]) * 100
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(resamples)]
    return {"metric": metric, "tasks": len(ids), "mean_difference_points": round(float(diff.mean()), 2),
            "bootstrap95": [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]}


def make_modules(catalog):
    return Modules(catalog.modules)
