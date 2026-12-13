"""The analysis of PRE_REG_FULL_VALID.md: the 675 validation tasks outside the pilot.

    python -B -m evaluation.full_valid_report --docs-root DOCS [--prefix vm_full_] [--out outputs/full_valid]
                                               [--primary-only]

Reads the 16 finished runs (8 arms under P1 and P0); loads no model. It refuses to run if they do not
match, and never overwrites a report. With --primary-only (amendment 1) it needs only the 8 P1 runs,
marks what needs P0 as "not run" and writes full_valid_primary_only.*. Change PRE_REG_FULL_VALID.md
first, then this file.
"""
import argparse
import json
import statistics
from pathlib import Path

from evaluation.ir_report import RESAMPLES, SEED, bootstrap_p, duplicate_keys, load_run
from evaluation.pilot_preflight import (EXPECTED, FULL_ARMS, FULL_PROMPTS, FULL_TASKS, PILOT_TASKS,
                                        full_valid_selection_problems)
from evaluation.pilot_report import bootstrap_difference, holm, mcnemar_exact
from evaluation.retrieval_eval import load
from evaluation.run_experiment import MACHINE_KEYS, docs_fingerprint, manifest_sha256, select_tasks
from evaluation.score_generation import make_modules, parse_task, wilson
from evaluation.score_paper_metrics import ansible_aware, key_counts, mean_interval
from pipeline.generate import Catalog

RUNS = tuple((v, a) for v in FULL_PROMPTS for a in FULL_ARMS)
PRIMARY_RUNS = tuple((v, a) for v, a in RUNS if v == "p1")
NOT_RUN = "not run"
SUBSETS = {"module_in_pilot": "(a) gold module appears in the pilot",
           "module_not_in_pilot": "(b) gold module does not appear in the pilot",
           "without_shared_query": "(c) without the tasks that share a query with a pilot task"}
B_ARMS = ("b1_k1", "b2_k3", "b3_k10")
IR_PAIRS = (("b1_k1", "ir_k1", 1), ("b2_k3", "ir_k3", 3), ("b3_k10", "ir_k10", 10))
NAMES = {"p1": "P1 no_example (primary prompt)", "p0": "P0 current (sensitivity)"}
FREE = ("arm", "k", "prompt", "notes", "_paths")
# Zero for a generation that crashed, as in the run's own scorer.
QUALITY = ("module_correct", "arg_f1", "arg_precision", "arg_recall", "schema_valid", "yaml_valid")


def shared_facts(meta):
    """What every run of one comparison must have in common, apart from tasks and commit."""
    return {"hostname": (meta.get("machine") or {}).get("hostname"), "gpu": (meta.get("machine") or {}).get("gpu"),
            "model_revision": (meta.get("model") or {}).get("revision"), "weights_sha256": meta.get("weights_sha256"),
            "data_manifest_sha256": meta.get("data_manifest_sha256"), "docs_sha256": (meta.get("docs") or {}).get("sha256"),
            "adapter": meta.get("adapter")}


def settings_of(config, *also):
    return json.dumps({k: v for k, v in config.items() if k not in FREE + MACHINE_KEYS + also}, sort_keys=True)


def check_runs(runs, expected_ids, pilot_ids, wanted=RUNS):
    """Stop unless all the wanted runs are there and comparable; return what they share."""
    missing = [f"{v}_{a}" for v, a in wanted if (v, a) not in runs]
    if missing:
        raise SystemExit("REFUSING TO REPORT\n  missing runs: " + ", ".join(missing))
    problems = []

    def same(name, value_of):
        values = {f"{v}_{a}": value_of(runs[v, a]["meta"]) for v, a in wanted}
        first = next(iter(values.values()))
        if first is None or any(v != first for v in values.values()):
            different = {k: v for k, v in values.items() if v != first or first is None}
            problems.append(f"{name} differs or is missing: {str(different)[:300]}")
        return first

    ids = same("task ids", lambda m: m.get("task_ids"))
    shared = {"tasks": len(ids or []), "commit": same("git commit", lambda m: m["environment"]["git"].get("commit"))}
    for key in shared_facts(runs[wanted[0]]["meta"]):
        shared[key] = same(key, lambda m, key=key: shared_facts(m)[key])
    shared["settings"] = same("other settings", lambda m: settings_of(m["config"]))
    if ids != expected_ids:
        problems.append(f"the tasks are not the {len(expected_ids)} that follow the pilot in the declared order")
    if set(ids or []) & set(pilot_ids):
        problems.append("pilot tasks are among the tasks")
    for variant, name in wanted:
        run, label = runs[variant, name], f"{variant}_{name}"
        config = run["meta"]["config"]
        arm, k = EXPECTED[name]
        if config["arm"] != arm or (arm in ("doccgen", "ir") and config["k"] != k):
            problems.append(f"{label}: arm/k is {config['arm']}/{config.get('k')}, expected {arm}/{k}")
        if config.get("prompt", "current") != FULL_PROMPTS[variant]:
            problems.append(f"{label}: prompt is {config.get('prompt')!r}, expected {FULL_PROMPTS[variant]!r}")
        if config.get("part") != "valid" or config.get("split") != "ood":
            problems.append(f"{label}: only the OOD validation part may be analysed")
        if config.get("task_offset") != PILOT_TASKS or config.get("n") != len(expected_ids):
            problems.append(f"{label}: task_offset/n is {config.get('task_offset')}/{config.get('n')}")
        if run["meta"]["environment"]["git"].get("dirty") is not False:
            problems.append(f"{label}: run from a tree with uncommitted changes")
        if ids and (sorted(run["results"]) != sorted(ids) or sorted(run["scores"]) != sorted(ids)):
            problems.append(f"{label}: results or scores do not cover its tasks exactly")
    if problems:
        raise SystemExit("REFUSING TO REPORT\n  " + "\n  ".join(problems))
    return shared


def extras(run, examples, catalog, modules):
    """The metrics that need the documents: Ansible Aware and the argument keys."""
    found = {}
    for i, record in run["results"].items():
        crashed = record["status"] == "exception"
        task = None if crashed else parse_task(record["output"])
        counts = key_counts(task, examples[i], catalog, modules)
        found[i] = {"ansible_aware": ansible_aware(task, examples[i], catalog, modules),
                    "duplicate_keys": duplicate_keys(record["output"]),
                    "generated_keys": counts["generated_keys"], "invented_keys": counts["invented_keys"]}
    return found


def rows_of(run, extra):
    rows = {}
    for i, record in run["results"].items():
        score = run["scores"][i]
        row = {key: float(score[key]) for key in QUALITY}
        row |= extra[i]
        row |= {"token_limit": record["status"] == "budget_exhausted", "exception": record["status"] == "exception",
                "latency": record["latency_seconds"], "selected_module": record.get("module"),
                "gold_module": score["gold_module"]}
        rows[i] = row
    return rows


def column(rows, ids, key):
    return [rows[i][key] for i in ids]


def mcnemar_row(a, b, ids):
    """b against a on module_correct."""
    x, y = column(a, ids, "module_correct"), column(b, ids, "module_correct")
    only_b = sum(bool(j) and not i for i, j in zip(x, y))
    only_a = sum(bool(i) and not j for i, j in zip(x, y))
    return {"metric": "module_correct", "tasks": len(ids), "a": int(sum(x)), "b": int(sum(y)), "only_a": only_a,
            "only_b": only_b, "difference_points": round(100 * (only_b - only_a) / len(ids), 2),
            "p": mcnemar_exact(only_a, only_b)}


def bootstrap_row(a, b, ids):
    """b against a on arg_f1."""
    x, y = column(a, ids, "arg_f1"), column(b, ids, "arg_f1")
    mean, interval = bootstrap_difference(x, y, RESAMPLES, SEED)
    return {"metric": "arg_f1", "tasks": len(ids), "a": round(100 * statistics.fmean(x), 2),
            "b": round(100 * statistics.fmean(y), 2), "difference_points": mean, "bootstrap95": interval,
            "p": bootstrap_p(x, y, RESAMPLES, SEED)}


def adjust(rows):
    for row, adjusted in zip(rows, holm([row["p"] for row in rows])):
        row["holm_p"] = adjusted
        row["significant"] = adjusted < 0.05
    return rows


def against_raw(table, variant, ids):
    """One family of six, Holm-adjusted together: B1-B3 against raw on module_correct and arg_f1."""
    return adjust([{"arm": arm} | make(table[variant, "raw"], table[variant, arm], ids)
                   for make in (mcnemar_row, bootstrap_row) for arm in B_ARMS])


def confirmatory(table, ids):
    family = adjust([{"arm": arm, "informative": True} | mcnemar_row(table["p0", arm], table["p1", arm], ids)
                     for arm in ("b2_k3", "b3_k10")])
    one = {"arm": "b1_k1", "informative": False} | mcnemar_row(table["p0", "b1_k1"], table["p1", "b1_k1"], ids)
    return [one] + family


def rate(hits, total):
    return {"count": int(hits), "of": total, "percent": round(100 * hits / total, 2) if total else None,
            "wilson95": wilson(hits, total)}


def describe(rows, ids):
    total = len(ids)
    summary = {"tasks": total}
    for key in ("module_correct", "schema_valid", "yaml_valid", "token_limit", "duplicate_keys", "exception"):
        summary[key] = rate(sum(map(bool, column(rows, ids, key))), total)
    for key in ("arg_f1", "arg_precision", "arg_recall", "ansible_aware"):
        summary[key] = mean_interval(column(rows, ids, key))
    measured = [rows[i] for i in ids if rows[i]["generated_keys"] is not None]
    invented = sum(r["invented_keys"] for r in measured)
    written = sum(r["generated_keys"] for r in measured)
    summary["invented_key_rate"] = rate(invented, written) | {"tasks_measured": len(measured)}
    if written:  # the same ratio with whole tasks resampled
        summary["invented_key_rate"]["task_bootstrap95"] = ratio_interval(measured)
    return summary


def ratio_interval(measured):
    import numpy as np
    top = np.array([r["invented_keys"] for r in measured], dtype=float)
    bottom = np.array([r["generated_keys"] for r in measured], dtype=float)
    picks = np.random.default_rng(SEED).integers(0, len(measured), (RESAMPLES, len(measured)))
    totals = bottom[picks].sum(axis=1)
    values = 100 * top[picks].sum(axis=1)[totals > 0] / totals[totals > 0]
    return [round(float(np.percentile(values, q)), 2) for q in (2.5, 97.5)]


def latency_ratios(table, ids):
    mean = {key: statistics.fmean(column(rows, ids, "latency")) for key, rows in table.items()}
    ratio = lambda a, b: round(mean[a] / mean[b], 3) if mean[b] else None
    return {f"{v}_{a}": {"to_raw_same_prompt": ratio((v, a), (v, "raw")),
                         "to_p0_same_arm": ratio((v, a), ("p0", a)) if ("p0", a) in mean else NOT_RUN}
            for v, a in table}


def ir_against_b(table, ids):
    found = []
    for variant in FULL_PROMPTS:
        if (variant, "raw") not in table:
            continue
        for b, ir, k in IR_PAIRS:
            first, second = table[variant, ir], table[variant, b]
            same_module = [i for i in ids if first[i]["selected_module"] == second[i]["selected_module"]
                           == first[i]["gold_module"]]
            for scope, chosen in (("all tasks", ids), ("same correct module", same_module)):
                if not chosen:
                    continue
                x, y = column(first, chosen, "arg_f1"), column(second, chosen, "arg_f1")
                mean, interval = bootstrap_difference(x, y, RESAMPLES, SEED)
                found.append({"prompt": variant, "k": k, "metric": "arg_f1" if scope == "all tasks" else "key_f1",
                              "scope": scope, "tasks": len(chosen), "ir": round(100 * statistics.fmean(x), 2),
                              "b": round(100 * statistics.fmean(y), 2), "b_minus_ir": mean, "bootstrap95": interval})
    return found


def shared_query_ids(examples, ids, pilot_ids):
    """Tasks whose query text, lower-cased with spaces collapsed, is also a pilot task's."""
    norm = lambda i: " ".join(examples[i]["query"].lower().split())
    seen = {norm(i) for i in pilot_ids}
    return {i for i in ids if norm(i) in seen}


def descriptive(a, b, ids):
    """The two comparisons on a subset, without p-values."""
    rows = [mcnemar_row(a, b, ids), bootstrap_row(a, b, ids)]
    for row in rows:
        del row["p"]
    return rows


def subsets(table, ids, pilot_modules, shared_query):
    """Exploratory (amendment 1): the primary and confirmatory results on parts of the task set."""
    gold = {i: table["p1", "raw"][i]["gold_module"] for i in ids}
    chosen = {"module_in_pilot": [i for i in ids if gold[i] in pilot_modules],
              "module_not_in_pilot": [i for i in ids if gold[i] not in pilot_modules],
              "without_shared_query": [i for i in ids if i not in shared_query]}
    found = {}
    for name, part in chosen.items():
        entry = {"tasks": len(part), "primary": [], "confirmatory": [] if ("p0", "raw") in table else NOT_RUN}
        if part:
            entry["primary"] = [{"arm": arm} | row for arm in B_ARMS
                                for row in descriptive(table["p1", "raw"], table["p1", arm], part)]
            if ("p0", "raw") in table:
                entry["confirmatory"] = [{"arm": arm, "informative": arm != "b1_k1"} | row for arm in B_ARMS
                                         for row in descriptive(table["p0", arm], table["p1", arm], part)]
        found[name] = entry
    return found


def pooled(table, ids, pilot, pilot_extra, full_meta, pilot_ids):
    """Exploratory: the P0 arms over these tasks and the pilot's, or why they were not pooled."""
    missing = [a for a in FULL_ARMS if a not in pilot]
    if missing:
        return {"available": False, "reason": "pilot runs not found: " + ", ".join(missing)}
    for arm in FULL_ARMS:
        meta, now = pilot[arm]["meta"], full_meta[arm]
        config = meta["config"]
        differing = [k for k, v in shared_facts(meta).items() if v != shared_facts(now)[k]]
        if settings_of(config, "n", "task_offset") != settings_of(now["config"], "n", "task_offset"):
            differing.append("settings")
        if (config["arm"], config.get("prompt", "current")) != (now["config"]["arm"], "current"):
            differing.append("arm or prompt")
        if config["arm"] in ("doccgen", "ir") and config["k"] != now["config"]["k"]:
            differing.append("k")
        if meta["task_ids"] != pilot_ids or sorted(pilot[arm]["results"]) != sorted(pilot_ids):
            differing.append("tasks")
        if differing:
            return {"available": False, "reason": f"pilot run of {arm} differs in: {', '.join(differing)}"}
    everything = {a: table["p0", a] | rows_of(pilot[a], pilot_extra[a]) for a in FULL_ARMS}
    both = ids + pilot_ids
    comparisons = [{"arm": arm} | make(everything["raw"], everything[arm], both)
                   for make in (mcnemar_row, bootstrap_row) for arm in B_ARMS]
    for row in comparisons:
        del row["p"]  # exploratory: no tests
    commits = lambda ir: sorted({pilot[a]["meta"]["environment"]["git"]["commit"] for a in FULL_ARMS
                                 if a.startswith("ir_") is ir})
    return {"available": True, "tasks": len(both), "pilot_ir_commits": commits(True),
            "pilot_other_commits": commits(False),
            "runs": {a: describe(everything[a], both) for a in FULL_ARMS}, "against_raw": comparisons}


def analyse(runs, extra, expected_ids, pilot_ids, pilot_modules, shared_query, pilot=None, pilot_extra=None,
            primary_only=False):
    """pilot_modules: the gold modules of the pilot tasks; shared_query: see shared_query_ids."""
    wanted = PRIMARY_RUNS if primary_only else RUNS
    shared = check_runs(runs, expected_ids, pilot_ids, wanted)
    ids = expected_ids
    table = {key: rows_of(runs[key], extra[key]) for key in wanted}
    if primary_only:
        sensitivity = confirmed = NOT_RUN
        pool = {"available": False, "reason": NOT_RUN + " (primary-only: it needs the P0 runs)"}
    else:
        sensitivity, confirmed = against_raw(table, "p0", ids), confirmatory(table, ids)
        pool = pooled(table, ids, pilot or {}, pilot_extra or {},
                      {a: runs["p0", a]["meta"] for a in FULL_ARMS}, pilot_ids)
    return {"shared": shared, "resamples": RESAMPLES, "seed": SEED, "primary_only": primary_only,
            "primary": against_raw(table, "p1", ids), "sensitivity": sensitivity, "confirmatory": confirmed,
            "runs": {f"{v}_{a}": describe(table[v, a], ids) for v, a in wanted},
            "latency_ratios": latency_ratios(table, ids), "ir_against_b": ir_against_b(table, ids),
            "subsets": subsets(table, ids, pilot_modules, shared_query), "pooled_p0": pool}


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def cell(entry):
    if "percent" in entry:
        return f"{entry['percent']} {entry['wilson95']}"
    return f"{entry['mean']} {entry['bootstrap95']}"


def comparison_table(rows, first, second, tests=True):
    head = ["arm", "metric", "n", first, second, "difference (points)", "95% interval", "only " + first,
            "only " + second] + (["p", "Holm p", "significant"] if tests else [])
    body = []
    for r in rows:
        line = [r["arm"] + ("" if r.get("informative", True) else " (uninformative)"), r["metric"], r["tasks"],
                r["a"], r["b"], r["difference_points"], r.get("bootstrap95", ""), r.get("only_a", ""),
                r.get("only_b", "")]
        if tests:
            line += [f"{r['p']:.3g}", f"{r['holm_p']:.3g}" if "holm_p" in r else "not tested",
                     ("yes" if r["significant"] else "no") if "significant" in r else ""]
        body.append(line)
    return table(head, body)


def runs_table(runs, keys, heads):
    return table(["run"] + heads, [[name] + [cell(entry[k]) for k in keys] for name, entry in runs.items()])


def markdown(report):
    shared, pool = report["shared"], report["pooled_p0"]
    variants = ["p1"] if report["primary_only"] else list(FULL_PROMPTS)
    or_not_run = lambda rows, *heads: NOT_RUN if rows == NOT_RUN else comparison_table(rows, *heads)
    parts = [
        "# Full validation run (declared in PRE_REG_FULL_VALID.md)"
        + (" - PRIMARY ONLY: the P1 queue (amendment 1)" if report["primary_only"] else ""),
        f"{shared['tasks']} validation tasks outside the pilot; {shared['hostname']} ({shared['gpu']}); commit "
        f"{shared['commit']}. All metrics are reference-based proxies. Wilson 95% intervals for rates, bootstrap "
        f"({report['resamples']} resamples, seed {report['seed']}) for means.",
        f"## PRIMARY: B against raw, {NAMES['p1']}; one family of six, Holm",
        comparison_table(report["primary"], "raw", "B"),
        f"## SENSITIVITY: the same six under {NAMES['p0']}; Holm over their own six",
        or_not_run(report["sensitivity"], "raw", "B"),
        "## CONFIRMATORY: P1 against P0, module_correct (Holm over b2 and b3; at k=1 the module is fixed)",
        or_not_run(report["confirmatory"], "P0", "P1"),
        "## Secondary (descriptive only). c_oracle is a diagnostic, not DocCGen",
        runs_table(report["runs"], ("module_correct", "schema_valid", "yaml_valid", "token_limit", "exception"),
                   ["module_correct", "schema_valid", "yaml_valid", "token-limit rate", "exceptions"]),
        "### Argument keys and Ansible Aware (post hoc metrics: EXPLORATORY; key_f1 equals arg_f1)",
        runs_table(report["runs"], ("arg_f1", "arg_precision", "arg_recall", "ansible_aware", "duplicate_keys"),
                   ["key_f1", "key_precision", "key_recall", "Ansible Aware", "duplicate-key rate"]),
        table(["run", "invented-key rate %", "Wilson (keys)", "bootstrap (tasks)", "invented / written", "tasks"],
              [[n, r["invented_key_rate"]["percent"], r["invented_key_rate"]["wilson95"],
                r["invented_key_rate"].get("task_bootstrap95"),
                f"{r['invented_key_rate']['count']} / {r['invented_key_rate']['of']}",
                r["invented_key_rate"]["tasks_measured"]] for n, r in report["runs"].items()]),
        "### Raw baseline under both prompts",
        table(["prompt", "unparseable YAML %", "module_correct %", "arg_f1"],
              [[NAMES[v], round(100 - report["runs"][f"{v}_raw"]["yaml_valid"]["percent"], 2),
                cell(report["runs"][f"{v}_raw"]["module_correct"]), cell(report["runs"][f"{v}_raw"]["arg_f1"])]
               if v in variants else [NAMES[v], NOT_RUN, NOT_RUN, NOT_RUN] for v in FULL_PROMPTS]),
        "### Base + IR against B",
        table(["prompt", "k", "metric", "scope", "n", "IR", "B", "B − IR", "95% interval"],
              [[r["prompt"], r["k"], r["metric"], r["scope"], r["tasks"], r["ir"], r["b"], r["b_minus_ir"],
                r["bootstrap95"]] for r in report["ir_against_b"]]),
        "### Latency ratios",
        table(["run", "to raw, same prompt", "to P0, same arm"],
              [[n, r["to_raw_same_prompt"], r["to_p0_same_arm"]] for n, r in report["latency_ratios"].items()]),
        "## EXPLORATORY: by overlap with the pilot (descriptive; no tests; amendment 1)",
        "The held-out check of the prompt choice is held out by task, not by module."]
    for name, entry in report["subsets"].items():
        parts.append(f"### {SUBSETS[name]}: {entry['tasks']} tasks")
        for label, key, heads in (("B against raw, P1", "primary", ("raw", "B")),
                                  ("P1 against P0", "confirmatory", ("P0", "P1"))):
            rows = entry[key]
            parts += [label, NOT_RUN if rows == NOT_RUN else
                      comparison_table(rows, *heads, tests=False) if rows else "no tasks"]
    parts.append("## EXPLORATORY: P0 pooled with the pilot tasks")
    if pool["available"]:
        parts += [f"{pool['tasks']} tasks. The pilot's IR runs come from an older commit "
                  f"({', '.join(pool['pilot_ir_commits'])}) than its other runs ({', '.join(pool['pilot_other_commits'])}) "
                  "and were not re-run to confirm identical outputs. The pilot tasks were used to choose the prompt. "
                  "No tests.",
                  runs_table(pool["runs"], ("module_correct", "schema_valid", "arg_f1"),
                             ["module_correct", "schema_valid", "arg_f1"]),
                  comparison_table(pool["against_raw"], "raw", "B", tests=False)]
    else:
        parts.append("Not pooled: " + pool["reason"])
    return "\n\n".join(parts) + "\n"


def load_pilot(experiments, prefix, ir_prefix):
    """The pilot runs that exist: prompt A/B P0 for raw, c_oracle and B; the earlier IR runs."""
    found = {}
    for arm in FULL_ARMS:
        directory = experiments / f"{ir_prefix if arm.startswith('ir_') else prefix}{arm}"
        if (directory / "scores.jsonl").is_file():
            found[arm] = load_run(directory)
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", default="outputs/experiments")
    parser.add_argument("--prefix", default="vm_full_")
    parser.add_argument("--pilot-prefix", default="vm_pab_p0_")
    parser.add_argument("--pilot-ir-prefix", default="vm_pilot150_")
    parser.add_argument("--data", default="data_frozen/v1")
    parser.add_argument("--docs-root", required=True)
    parser.add_argument("--out", default="outputs/full_valid")
    parser.add_argument("--primary-only", action="store_true", help="only the P1 queue's 8 runs (amendment 1)")
    args = parser.parse_args(argv)
    out, experiments = Path(args.out), Path(args.experiments)
    stem = "full_valid_primary_only" if args.primary_only else "full_valid"
    if (out / f"{stem}.json").exists() or (out / f"{stem}.md").exists():
        raise SystemExit(f"{out} already holds a report; choose another --out")
    wanted = PRIMARY_RUNS if args.primary_only else RUNS
    missing = [f"{v}_{a}" for v, a in wanted if not (experiments / f"{args.prefix}{v}_{a}" / "scores.jsonl").is_file()]
    if missing:
        raise SystemExit("REFUSING TO REPORT\n  missing runs: " + ", ".join(missing))
    runs = {(v, a): load_run(experiments / f"{args.prefix}{v}_{a}") for v, a in wanted}

    meta = runs["p1", "raw"]["meta"]
    seed = meta["config"]["seed"]
    if meta["data_manifest_sha256"] != manifest_sha256(Path(args.data) / "manifest.json"):
        raise SystemExit("REFUSING TO REPORT\n  the runs used different frozen data")
    if meta["docs"]["sha256"] != docs_fingerprint(args.docs_root)["sha256"]:
        raise SystemExit("REFUSING TO REPORT\n  the runs used different module documents")
    problems = full_valid_selection_problems(args.data, seed)
    if problems:
        raise SystemExit("REFUSING TO REPORT\n  " + "\n  ".join(problems))
    expected = [t["id"] for t in select_tasks(args.data, "ood", "valid", FULL_TASKS, seed, PILOT_TASKS)]
    pilot_ids = [t["id"] for t in select_tasks(args.data, "ood", "valid", PILOT_TASKS, seed)]
    check_runs(runs, expected, pilot_ids, wanted)  # before the slow part

    _, examples, corpus = load(args.data)
    examples = {e["id"]: e for e in examples}
    catalog = Catalog(corpus, args.docs_root)
    modules = make_modules(catalog)
    extra = {key: extras(run, examples, catalog, modules) for key, run in runs.items()}
    pilot = {} if args.primary_only else load_pilot(experiments, args.pilot_prefix, args.pilot_ir_prefix)
    pilot_extra = {arm: extras(run, examples, catalog, modules) for arm, run in pilot.items()}
    report = analyse(runs, extra, expected, pilot_ids, {examples[i]["gold_module"] for i in pilot_ids},
                     shared_query_ids(examples, expected, pilot_ids), pilot, pilot_extra, args.primary_only)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in ((f"{stem}.json", json.dumps(report, indent=1)), (f"{stem}.md", markdown(report))):
        with (out / name).open("x", encoding="utf-8") as handle:
            handle.write(text)
    print("wrote", out / f"{stem}.md")


if __name__ == "__main__":
    main()
