"""Analysis of the prompt A/B exactly as declared in PRE_REG_PROMPT_AB.md. Loads no model.

    python -B -m evaluation.prompt_ab_report --docs-root DOCS [--prefix vm_pab_] [--out outputs/prompt_ab]

Reads the 15 finished runs, refuses if they do not match, and never overwrites a report. The tests,
the selection rule and the metric list follow that file; change it there first.
"""
import argparse
import json
import statistics
from pathlib import Path

from evaluation.ir_report import load_run
from evaluation.pilot_preflight import ARMS, EXPECTED, FREE_IN_PROMPT_AB, VARIANTS
from evaluation.pilot_report import holm, mcnemar_exact
from evaluation.retrieval_eval import load
from evaluation.run_experiment import MACHINE_KEYS, docs_fingerprint, manifest_sha256
from evaluation.score_generation import make_modules, parse_task
from evaluation.score_paper_metrics import PARTIAL_CREDIT, ansible_aware
from pipeline.generate import Catalog

TASKS = 150
PRIMARY_ARMS = ("b1_k1", "b2_k3", "b3_k10")
COMPARED = ("p1", "p2")  # each against p0
MARGIN_POINTS = 1  # within this of P2, P2 is chosen
PREFERENCE = ("p2", "p1", "p0")  # order among exact ties
NAMES = {"p0": "P0 current", "p1": "P1 no example", "p2": "P2 bare"}
RUNS = tuple((v, a) for v in VARIANTS for a in ARMS)


def check_runs(runs, tasks=TASKS):
    """Stop unless all 15 runs are there and comparable; return what they share."""
    missing = [f"{v}_{a}" for v, a in RUNS if (v, a) not in runs]
    if missing:
        raise SystemExit("REFUSING TO REPORT\n  missing runs: " + ", ".join(missing))
    problems = []

    def same(name, value_of):
        values = {f"{v}_{a}": value_of(runs[v, a]["meta"]) for v, a in RUNS}
        first = next(iter(values.values()))
        if first is None or any(v != first for v in values.values()):
            different = {k: v for k, v in values.items() if v != first or first is None}
            problems.append(f"{name} differs or is missing: {str(different)[:300]}")
        return first

    ids = same("task ids", lambda m: m.get("task_ids"))
    shared = {
        "tasks": len(ids or []),
        "commit": same("git commit", lambda m: m["environment"]["git"].get("commit")),
        "hostname": same("hostname", lambda m: (m.get("machine") or {}).get("hostname")),
        "gpu": same("GPU", lambda m: (m.get("machine") or {}).get("gpu")),
        "model_revision": same("model revision", lambda m: (m.get("model") or {}).get("revision")),
        "weights_sha256": same("model weights hash", lambda m: m.get("weights_sha256")),
        "data_manifest_sha256": same("data manifest hash", lambda m: m.get("data_manifest_sha256")),
        "docs_sha256": same("documents hash", lambda m: (m.get("docs") or {}).get("sha256")),
        "adapter": same("adapter", lambda m: m.get("adapter")),
        "settings": same("other settings", lambda m: json.dumps(
            {k: v for k, v in m["config"].items() if k not in FREE_IN_PROMPT_AB and k not in MACHINE_KEYS},
            sort_keys=True))}
    if shared["tasks"] != tasks or len(set(ids or [])) != tasks:
        problems.append(f"expected {tasks} distinct tasks, found {shared['tasks']}")
    for variant, name in RUNS:
        run, label = runs[variant, name], f"{variant}_{name}"
        config = run["meta"]["config"]
        arm, k = EXPECTED[name]
        if config["arm"] != arm or (arm == "doccgen" and config["k"] != k):
            problems.append(f"{label}: arm/k is {config['arm']}/{config.get('k')}, expected {arm}/{k}")
        if config.get("prompt", "current") != VARIANTS[variant]:
            problems.append(f"{label}: prompt is {config.get('prompt')!r}, expected {VARIANTS[variant]!r}")
        if config.get("part") != "valid" or config.get("split") != "ood":
            problems.append(f"{label}: only the OOD validation part may be analysed")
        if run["meta"]["environment"]["git"].get("dirty") is not False:
            problems.append(f"{label}: run from a tree with uncommitted changes")
        if ids and (sorted(run["results"]) != sorted(ids) or sorted(run["scores"]) != sorted(ids)):
            problems.append(f"{label}: results or scores do not cover its tasks exactly")
    if problems:
        raise SystemExit("REFUSING TO REPORT\n  " + "\n  ".join(problems))
    del shared["settings"]
    return shared


def percent(flags):
    flags = list(flags)
    return round(100 * sum(map(bool, flags)) / len(flags), 2) if flags else None


def mean_percent(values):
    values = list(values)
    return round(100 * statistics.fmean(values), 2) if values else None


def primary(runs):
    """Six McNemar tests, Holm-adjusted together."""
    rows = []
    for variant in COMPARED:
        for arm in PRIMARY_ARMS:
            base, other = runs["p0", arm]["scores"], runs[variant, arm]["scores"]
            x = [bool(base[i]["module_correct"]) for i in sorted(base)]
            y = [bool(other[i]["module_correct"]) for i in sorted(base)]
            only_other = sum(j and not i for i, j in zip(x, y))
            only_p0 = sum(i and not j for i, j in zip(x, y))
            rows.append({"variant": variant, "arm": arm, "tasks": len(x), "p0": sum(x), "other": sum(y),
                         "only_variant": only_other, "only_p0": only_p0,
                         "difference_points": round(100 * (sum(y) - sum(x)) / len(x), 2),
                         "p": mcnemar_exact(only_p0, only_other)})
    for row, adjusted in zip(rows, holm([row["p"] for row in rows])):
        row["holm_p"] = adjusted
        row["significant"] = adjusted < 0.05
    return rows


def select(correct, total):
    """The declared rule. correct: {variant: correct tasks over B1-B3}; total: tasks over B1-B3.

    Counts, not percentages, so that "within 1 point" has no rounding in it.
    """
    best = max(correct.values())
    if 100 * (best - correct["p2"]) <= MARGIN_POINTS * total:
        return "p2"
    return next(v for v in PREFERENCE if correct[v] == best)


def selection(runs):
    correct, total = {}, 0
    for variant in VARIANTS:
        flags = [bool(s["module_correct"]) for arm in PRIMARY_ARMS for s in runs[variant, arm]["scores"].values()]
        correct[variant], total = sum(flags), len(flags)
    return {"correct_over_b1_b3": correct, "tasks_over_b1_b3": total,
            "mean_module_correct": {v: round(100 * c / total, 2) for v, c in correct.items()},
            "chosen": select(correct, total)}


def secondary(runs, aware):
    """Descriptive only. aware: {(variant, arm): {task id: Ansible Aware}}."""
    table = {}
    for variant, name in RUNS:
        scores = list(runs[variant, name]["scores"].values())
        results = runs[variant, name]["results"]
        correct = [s for s in scores if s["module_correct"]]
        row = {"module_correct": percent(s["module_correct"] for s in scores),
               "ansible_aware": mean_percent(aware[variant, name].values()),
               "key_f1": mean_percent(s["arg_f1"] for s in scores),
               "key_f1_given_module_correct": mean_percent(s["arg_f1"] for s in correct),
               "module_correct_tasks": len(correct),
               "key_precision": mean_percent(s["arg_precision"] for s in scores),
               "schema_valid": percent(s["schema_valid"] for s in scores),
               "yaml_valid": percent(s["yaml_valid"] for s in scores),
               "token_limit_rate": percent(r["status"] == "budget_exhausted" for r in results.values()),
               "exceptions": sum(r["status"] == "exception" for r in results.values())}
        base = statistics.fmean(r["latency_seconds"] for r in runs["p0", name]["results"].values())
        here = statistics.fmean(r["latency_seconds"] for r in results.values())
        row["latency_ratio_to_p0"] = round(here / base, 3) if base else None
        if name == "raw":
            row["builtin_module_share"] = percent(
                str(s.get("generated_module") or "").startswith("ansible.builtin.") for s in scores)
            row["gold_builtin_share"] = percent(s["gold_module"].startswith("ansible.builtin.") for s in scores)
        table[f"{variant}_{name}"] = row
    return table


def determinism(runs, baselines):
    """P0 against the earlier runs with the same settings. baselines: {arm: run or None}."""
    report = {}
    for arm in ARMS:
        old, new = baselines.get(arm), runs["p0", arm]
        if old is None:
            report[arm] = {"checked": False, "reason": "no earlier run found"}
        elif (old["meta"].get("machine") or {}).get("hostname") != new["meta"]["machine"]["hostname"]:
            report[arm] = {"checked": False, "reason": "earlier run is from another machine"}
        else:
            ids = sorted(new["results"])
            different = [i for i in ids if old["results"].get(i, {}).get("output") != new["results"][i]["output"]]
            report[arm] = {"checked": True, "tasks": len(ids), "identical": len(ids) - len(different),
                           "different_ids": different}
    return report


def analyse(runs, aware, baselines, tasks=TASKS):
    shared = check_runs(runs, tasks)
    return {"shared": shared, "partial_credit": PARTIAL_CREDIT, "primary": primary(runs),
            "selection": selection(runs), "secondary": secondary(runs, aware),
            "determinism": determinism(runs, baselines)}


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def markdown(report):
    shared, chosen = report["shared"], report["selection"]
    columns = ("module_correct", "ansible_aware", "key_f1", "key_f1_given_module_correct", "module_correct_tasks",
               "key_precision", "schema_valid", "yaml_valid", "token_limit_rate", "latency_ratio_to_p0", "exceptions")
    parts = [
        "# Prompt A/B (declared in PRE_REG_PROMPT_AB.md)",
        f"{shared['tasks']} development tasks; {shared['hostname']} ({shared['gpu']}); commit {shared['commit']}. "
        "Reference-based proxy metrics. key_f1, key_precision and Ansible Aware were added post hoc.",
        "## Primary: module_correct, variant against P0 (exact McNemar, Holm over 6)",
        table(["variant", "arm", "P0", "variant correct", "only variant", "only P0", "difference (points)", "p",
               "Holm p", "significant"],
              [[NAMES[r["variant"]], r["arm"], r["p0"], r["other"], r["only_variant"], r["only_p0"],
                r["difference_points"], f"{r['p']:.3g}", f"{r['holm_p']:.3g}", "yes" if r["significant"] else "no"]
               for r in report["primary"]]),
        "## Selection rule",
        table(["variant", "mean module_correct over B1-B3 (%)", "correct / tasks"],
              [[NAMES[v], chosen["mean_module_correct"][v],
                f"{chosen['correct_over_b1_b3'][v]} / {chosen['tasks_over_b1_b3']}"] for v in VARIANTS]),
        f"**Chosen by the declared rule: {NAMES[chosen['chosen']]}.** Development data only.",
        "## Secondary (descriptive only; no tests)",
        table(["run"] + list(columns), [[name] + [row[c] for c in columns] for name, row in report["secondary"].items()]),
        "## Raw arm: share of ansible.builtin modules (%)",
        table(["variant", "written", "gold"],
              [[NAMES[v], report["secondary"][f"{v}_raw"]["builtin_module_share"],
                report["secondary"][f"{v}_raw"]["gold_builtin_share"]] for v in VARIANTS]),
        "## Determinism check: P0 against the earlier vm_pilot150 runs",
        table(["arm", "result"],
              [[arm, f"{r['identical']} of {r['tasks']} outputs identical" if r["checked"] else r["reason"]]
               for arm, r in report["determinism"].items()])]
    return "\n\n".join(parts) + "\n"


def aware_scores(runs, data_dir, docs_root):
    manifest, examples, corpus = load(data_dir)
    first = runs["p0", "raw"]["meta"]
    if first["data_manifest_sha256"] != manifest_sha256(Path(data_dir) / "manifest.json"):
        raise SystemExit("REFUSING TO REPORT\n  the runs used different frozen data")
    if first["docs"]["sha256"] != docs_fingerprint(docs_root)["sha256"]:
        raise SystemExit("REFUSING TO REPORT\n  the runs used different module documents")
    examples = {e["id"]: e for e in examples}
    catalog = Catalog(corpus, docs_root)
    modules = make_modules(catalog)
    return {key: {i: 0.0 if r["status"] == "exception" else
                  ansible_aware(parse_task(r["output"]), examples[i], catalog, modules)
                  for i, r in run["results"].items()} for key, run in runs.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", default="outputs/experiments")
    parser.add_argument("--prefix", default="vm_pab_")
    parser.add_argument("--baseline-prefix", default="vm_pilot150_")
    parser.add_argument("--data", default="data_frozen/v1")
    parser.add_argument("--docs-root", required=True)
    parser.add_argument("--out", default="outputs/prompt_ab")
    args = parser.parse_args(argv)
    out, root = Path(args.out), Path(args.experiments)
    if (out / "prompt_ab.json").exists() or (out / "prompt_ab.md").exists():
        raise SystemExit(f"{out} already holds a report; choose another --out")
    runs = {(v, a): load_run(root / f"{args.prefix}{v}_{a}") for v, a in RUNS
            if (root / f"{args.prefix}{v}_{a}" / "scores.jsonl").exists()}
    check_runs(runs)  # before the slower metric work
    baselines = {a: load_run(root / f"{args.baseline_prefix}{a}") for a in ARMS
                 if (root / f"{args.baseline_prefix}{a}" / "scores.jsonl").exists()}
    report = analyse(runs, aware_scores(runs, args.data, args.docs_root), baselines)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "prompt_ab.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=1))
    with (out / "prompt_ab.md").open("x", encoding="utf-8") as handle:
        handle.write(markdown(report))
    print("wrote", out / "prompt_ab.md")


if __name__ == "__main__":
    main()
