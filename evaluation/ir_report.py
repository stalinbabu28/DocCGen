"""Analysis of the "Base + IR" arm against DocCGen, exactly as declared in PRE_REG_IR_ARM.md.

    python -B -m evaluation.ir_report [--prefix vm_pilot150_] [--out outputs/vm_ir]

Reads finished runs only; loads no model. The primary tests, the check on module selection and the
descriptive secondary metrics (amendment 1) follow that file; change it there first.
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import yaml

from evaluation.pilot_report import bootstrap_difference, holm, mcnemar_exact

PAIRS = (("b1_k1", "ir_k1", 1), ("b2_k3", "ir_k3", 3), ("b3_k10", "ir_k10", 10))
ARMS = ("raw", "b1_k1", "b2_k3", "b3_k10", "ir_k1", "ir_k3", "ir_k10")
LABEL = {"raw": "A raw", "b1_k1": "B1", "b2_k3": "B2", "b3_k10": "B3", "ir_k1": "IR1", "ir_k3": "IR3",
         "ir_k10": "IR10"}
RESAMPLES, SEED = 5000, 0


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_run(directory):
    directory = Path(directory)
    return {"meta": json.loads((directory / "meta.json").read_text(encoding="utf-8")),
            "results": {r["id"]: r for r in read_lines(directory / "results.jsonl")},
            "scores": {r["id"]: r for r in read_lines(directory / "scores.jsonl")}}


def check_runs(runs):
    """Stop unless the runs may be compared; return what they share."""
    problems = []

    def same(name, value_of):
        values = {arm: value_of(run["meta"]) for arm, run in runs.items()}
        first = next(iter(values.values()))
        if first is None or any(v != first for v in values.values()):
            problems.append(f"{name} differs or is missing: {values}")
        return first

    ids = same("task_ids", lambda m: m["task_ids"])
    shared = {
        "tasks": len(ids or []),
        "model_revision": same("model revision", lambda m: (m.get("model") or {}).get("revision")),
        "data_manifest_sha256": same("data manifest hash", lambda m: m.get("data_manifest_sha256")),
        "docs_sha256": same("documents hash", lambda m: (m.get("docs") or {}).get("sha256")),
        "quantization": same("quantization", lambda m: m["config"].get("quantization")),
        "adapter": same("adapter", lambda m: m.get("adapter")),
        "hostname": same("hostname", lambda m: (m.get("machine") or {}).get("hostname")),
        "gpu": same("GPU", lambda m: (m.get("machine") or {}).get("gpu")),
        "part": same("part", lambda m: m["config"].get("part")),
        "split": same("split", lambda m: m["config"].get("split"))}
    if shared["part"] != "valid":
        problems.append("only the validation part may be analysed")
    for arm, run in runs.items():
        if sorted(run["results"]) != sorted(run["meta"]["task_ids"]) or sorted(run["scores"]) != sorted(run["results"]):
            problems.append(f"{arm}: results or scores do not cover its tasks exactly")
    paths = ("model_path", "data_dir", "docs_root", "arm", "notes")
    for b, ir, k in PAIRS:
        if b not in runs or ir not in runs:
            continue
        first, second = runs[b]["meta"]["config"], runs[ir]["meta"]["config"]
        differing = sorted(key for key in set(first) | set(second) if key not in paths and first.get(key) != second.get(key))
        if differing:
            problems.append(f"{b} and {ir}: configs differ in {differing}")
        if (first.get("arm"), second.get("arm"), first.get("k"), second.get("k")) != ("doccgen", "ir", k, k):
            problems.append(f"{b} and {ir}: expected arms doccgen and ir with k={k}")
    if problems:
        raise SystemExit("REFUSING TO REPORT\n  " + "\n  ".join(problems))
    return shared


def bootstrap_p(a, b, resamples=RESAMPLES, seed=SEED):
    """Two-sided bootstrap p-value of mean(b - a), from the same resamples as bootstrap_difference."""
    diff = (np.asarray(b, dtype=float) - np.asarray(a, dtype=float)) * 100
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(resamples)])
    low, high = ((means <= 0).sum() + 1) / (resamples + 1), ((means >= 0).sum() + 1) / (resamples + 1)
    return min(1.0, 2 * float(min(low, high)))


def values(run, ids, key):
    return [run["scores"][i][key] for i in ids]


def primary(runs):
    """The two families of three tests, each Holm-adjusted over k."""
    schema, argf1 = [], []
    for b, ir, k in PAIRS:
        ids = runs[b]["meta"]["task_ids"]
        x, y = values(runs[b], ids, "schema_valid"), values(runs[ir], ids, "schema_valid")
        only_b = sum(bool(i) and not j for i, j in zip(x, y))
        only_ir = sum(bool(j) and not i for i, j in zip(x, y))
        schema.append({"k": k, "b_valid": sum(map(bool, x)), "ir_valid": sum(map(bool, y)), "only_b": only_b,
                       "only_ir": only_ir, "difference_points": round(100 * (only_b - only_ir) / len(ids), 2),
                       "p": mcnemar_exact(only_b, only_ir)})
        x, y = values(runs[b], ids, "arg_f1"), values(runs[ir], ids, "arg_f1")
        mean, interval = bootstrap_difference(y, x, RESAMPLES, SEED)  # B - IR
        argf1.append({"k": k, "b_mean": round(100 * statistics.fmean(x), 2), "ir_mean": round(100 * statistics.fmean(y), 2),
                      "difference_points": mean, "bootstrap95": interval, "p": bootstrap_p(y, x)})
    for family in (schema, argf1):
        for row, adjusted in zip(family, holm([row["p"] for row in family])):
            row["holm_p"] = adjusted
            row["significant"] = adjusted < 0.05
    return {"schema_valid": schema, "arg_f1": argf1}


def selection_check(b, ir):
    """Did both arms select the same module (decoder state and trace, not the YAML)?"""
    ids = b["meta"]["task_ids"]
    different, traces = [], []
    for i in ids:
        first, second = b["results"][i], ir["results"][i]
        if first.get("module") != second.get("module"):
            different.append({"id": i, "b": first.get("module"), "ir": second.get("module"),
                              "b_status": first["status"], "ir_status": second["status"]})
        trace = second.get("trace") or []
        if trace != (first.get("trace") or [])[:len(trace)]:
            traces.append(i)
    gold = {i: b["scores"][i]["gold_module"] for i in ids}
    parsed = []
    for i in ids:
        x, y = b["scores"][i], ir["scores"][i]
        if bool(x["module_correct"]) != bool(y["module_correct"]):
            parsed.append({"id": i, "b": bool(x["module_correct"]), "ir": bool(y["module_correct"]),
                           "same_selected_module": b["results"][i].get("module") == ir["results"][i].get("module"),
                           "b_yaml_valid": bool(x["yaml_valid"]), "ir_yaml_valid": bool(y["yaml_valid"]),
                           "b_failure": x.get("failure"), "ir_failure": y.get("failure")})
    return {"tasks": len(ids), "selected_module_differs": different, "ir_trace_not_a_prefix_of_b": traces,
            "selected_gold": {"b": sum(b["results"][i].get("module") == gold[i] for i in ids),
                              "ir": sum(ir["results"][i].get("module") == gold[i] for i in ids)},
            "parsed_module_correct": {"b": sum(bool(b["scores"][i]["module_correct"]) for i in ids),
                                      "ir": sum(bool(ir["scores"][i]["module_correct"]) for i in ids),
                                      "differences": parsed}}


def _has_duplicate(node, seen):
    if node is None or id(node) in seen:  # aliases can make the tree loop
        return False
    seen.add(id(node))
    if isinstance(node, yaml.MappingNode):
        keys = [(key.tag, key.value) for key, _ in node.value if isinstance(key, yaml.ScalarNode)]
        if len(keys) != len(set(keys)):
            return True
        return any(_has_duplicate(value, seen) for _, value in node.value)
    if isinstance(node, yaml.SequenceNode):
        return any(_has_duplicate(item, seen) for item in node.value)
    return False


def duplicate_keys(text):
    """True if a mapping repeats a key, looking at the longest run of whole lines that parses."""
    lines = text.split("\n")
    for end in range(len(lines), 0, -1):
        try:
            nodes = list(yaml.compose_all("\n".join(lines[:end]), Loader=yaml.SafeLoader))
        except (yaml.YAMLError, ValueError, RecursionError):
            continue
        seen = set()
        return any(_has_duplicate(node, seen) for node in nodes)
    return False


def secondary(run):
    ids = run["meta"]["task_ids"]
    counts = {"token_limit": sum(run["results"][i]["status"] == "budget_exhausted" for i in ids),
              "duplicate_keys": sum(duplicate_keys(run["results"][i]["output"]) for i in ids),
              "yaml_invalid": sum(not run["scores"][i]["yaml_valid"] for i in ids)}
    return {name: {"count": count, "percent": round(100 * count / len(ids), 2)} for name, count in counts.items()}


def exploratory(runs):
    """Unadjusted; never called significant."""
    arms = {}
    for arm, run in runs.items():
        ids = run["meta"]["task_ids"]
        codes = {}
        for i in ids:
            for code in run["scores"][i].get("violations") or []:
                codes[code] = codes.get(code, 0) + 1
        arms[arm] = {key: round(100 * statistics.fmean(values(run, ids, key)), 2)
                     for key in ("yaml_valid", "required_ok", "exact_match", "arg_value_accuracy")}
        arms[arm] |= {"mean_latency_seconds": round(statistics.fmean(run["results"][i]["latency_seconds"] for i in ids), 3),
                      "exceptions": sum(run["results"][i]["status"] == "exception" for i in ids),
                      "violation_codes": dict(sorted(codes.items()))}
    comparisons = []
    for first, second in [(b, ir) for b, ir, _ in PAIRS] + [("raw", ir) for _, ir, _ in PAIRS]:
        ids = runs[first]["meta"]["task_ids"]
        for key in ("schema_valid", "yaml_valid", "required_ok", "exact_match", "arg_f1", "arg_value_accuracy"):
            if first != "raw" and key in ("schema_valid", "arg_f1"):
                continue  # primary
            x, y = values(runs[first], ids, key), values(runs[second], ids, key)
            mean, interval = bootstrap_difference(x, y, RESAMPLES, SEED)
            row = {"a": first, "b": second, "metric": key, "difference_points_b_minus_a": mean, "bootstrap95": interval}
            if not key.startswith("arg_"):
                row["unadjusted_p"] = mcnemar_exact(sum(bool(j) and not i for i, j in zip(x, y)),
                                                    sum(bool(i) and not j for i, j in zip(x, y)))
            comparisons.append(row)
    return {"arms": arms, "comparisons": comparisons}


def analyse(runs):
    shared = check_runs(runs)
    return {"shared": shared,
            "weights_sha256": {arm: run["meta"].get("weights_sha256") for arm, run in runs.items()},
            "git_commit": {arm: run["meta"]["environment"]["git"]["commit"] for arm, run in runs.items()},
            "primary": primary(runs),
            "selection": {f"k{k}": selection_check(runs[b], runs[ir]) for b, ir, k in PAIRS},
            "secondary": {arm: secondary(runs[arm]) for arm in ARMS},
            "exploratory": exploratory(runs)}


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def markdown(report):
    shared, tasks = report["shared"], report["shared"]["tasks"]
    parts = ["# Base + IR against DocCGen (declared in PRE_REG_IR_ARM.md)",
             f"{tasks} validation tasks; {shared['hostname']} ({shared['gpu']}); model revision "
             f"{shared['model_revision']}. Reference-based proxy metrics; not a measure of real-world intent.",
             "## Primary comparisons (two families of three, each Holm-adjusted over k)",
             "### schema_valid (exact McNemar)",
             table(["k", "B valid", "IR valid", "only B", "only IR", "B − IR (points)", "p", "Holm p", "significant"],
                   [[r["k"], r["b_valid"], r["ir_valid"], r["only_b"], r["only_ir"], r["difference_points"],
                     f"{r['p']:.3g}", f"{r['holm_p']:.3g}", "yes" if r["significant"] else "no"]
                    for r in report["primary"]["schema_valid"]]),
             "### arg_f1 (paired bootstrap)",
             table(["k", "B mean", "IR mean", "B − IR (points)", "95% interval", "p", "Holm p", "significant"],
                   [[r["k"], r["b_mean"], r["ir_mean"], r["difference_points"], r["bootstrap95"], f"{r['p']:.3g}",
                     f"{r['holm_p']:.3g}", "yes" if r["significant"] else "no"] for r in report["primary"]["arg_f1"]]),
             "## Check: module selected by the decoder (not from the YAML)",
             table(["k", "selected differs (tasks)", "IR trace not a prefix of B", "selected gold B", "selected gold IR"],
                   [[k[1:], len(c["selected_module_differs"]), len(c["ir_trace_not_a_prefix_of_b"]),
                     c["selected_gold"]["b"], c["selected_gold"]["ir"]] for k, c in report["selection"].items()]),
             "## Parse-based module_correct (reported separately)",
             table(["k", "B", "IR", "tasks that differ", "of which IR YAML invalid", "of which selected module differs"],
                   [[k[1:], c["parsed_module_correct"]["b"], c["parsed_module_correct"]["ir"],
                     len(c["parsed_module_correct"]["differences"]),
                     sum(not d["ir_yaml_valid"] for d in c["parsed_module_correct"]["differences"]),
                     sum(not d["same_selected_module"] for d in c["parsed_module_correct"]["differences"])]
                    for k, c in report["selection"].items()]),
             "## Secondary metrics (amendment 1; descriptive only, no tests)",
             table(["Metric (count, % of tasks)"] + [LABEL[a] for a in ARMS],
                   [[label] + ["{count} ({percent}%)".format(**report["secondary"][a][key]) for a in ARMS]
                    for key, label in (("token_limit", "Hit the 256-token limit"), ("duplicate_keys", "Duplicate keys"),
                                       ("yaml_invalid", "YAML invalid"))]),
             "## Exploratory (unadjusted; never called significant)",
             table(["Arm", "YAML valid %", "required ok %", "exact match %", "arg value acc %", "mean latency s",
                    "exceptions", "violation codes"],
                   [[LABEL[a]] + [report["exploratory"]["arms"][a][key] for key in
                                  ("yaml_valid", "required_ok", "exact_match", "arg_value_accuracy",
                                   "mean_latency_seconds", "exceptions")]
                    + [", ".join(f"{c} {n}" for c, n in report["exploratory"]["arms"][a]["violation_codes"].items()) or "none"]
                    for a in ARMS]),
             table(["a", "b", "metric", "b − a (points)", "95% interval", "unadjusted p"],
                   [[LABEL[r["a"]], LABEL[r["b"]], r["metric"], r["difference_points_b_minus_a"], r["bootstrap95"],
                     f"{r['unadjusted_p']:.3g}" if "unadjusted_p" in r else "n/a"]
                    for r in report["exploratory"]["comparisons"]])]
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", default="outputs/experiments")
    parser.add_argument("--prefix", default="vm_pilot150_")
    parser.add_argument("--out", default="outputs/vm_ir")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if (out / "ir_tables.json").exists() or (out / "ir_tables.md").exists():
        raise SystemExit(f"{out} already holds a report; choose another --out")
    report = analyse({arm: load_run(Path(args.experiments) / f"{args.prefix}{arm}") for arm in ARMS})
    out.mkdir(parents=True, exist_ok=True)
    (out / "ir_tables.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "ir_tables.md").write_text(markdown(report), encoding="utf-8")
    print("wrote", out / "ir_tables.md")


if __name__ == "__main__":
    main()
