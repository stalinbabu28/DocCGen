"""Tables, paired comparisons and an integrity check for the five-arm validation pilot.

    python -B -m evaluation.pilot_report [--prefix pilot150_] [--out outputs/pilot]

Statistical plan, fixed before any pilot result was read
--------------------------------------------------------
* Unit of analysis: the task. All arms ran the same task ids, so comparisons are paired.
* Primary comparisons: A (raw) against each of B1, B2, B3, on module_correct and on exact_match
  (6 tests). Each is an exact two-sided McNemar test on the discordant pairs, adjusted for the six
  tests together with Holm's method. Nothing else is adjusted.
* Everything else (other metrics, B against B, anything involving C, strata) is exploratory:
  reported with a paired bootstrap 95% interval of the difference and, for binary metrics, an
  unadjusted McNemar p-value that must not be read as confirmatory.
* C (oracle module) is a diagnostic, never a competing system: it is reported, but kept out of the
  primary family and out of any "DocCGen versus raw" statement.
* One model, one sample of 150 development tasks drawn from documentation-derived examples. The
  tests describe this sample; they do not license claims about other models, data or real use.
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

from evaluation.score_generation import wilson

ARMS = ["raw", "c_oracle", "b1_k1", "b2_k3", "b3_k10"]
LABEL = {"raw": "A raw", "c_oracle": "C oracle (diagnostic)", "b1_k1": "B1 k=1", "b2_k3": "B2 k=3", "b3_k10": "B3 k=10"}
BINARY = ["yaml_valid", "schema_valid", "required_ok", "module_correct", "exact_match", "exact_match_full"]
CONTINUOUS = ["arg_precision", "arg_recall", "arg_f1", "arg_value_accuracy"]
PRIMARY_METRICS = ["module_correct", "exact_match"]
PRIMARY_PAIRS = [("raw", "b1_k1"), ("raw", "b2_k3"), ("raw", "b3_k10")]
EXPLORATORY_PAIRS = [("b1_k1", "b2_k3"), ("b2_k3", "b3_k10"), ("b1_k1", "b3_k10"),
                     ("b1_k1", "c_oracle"), ("b2_k3", "c_oracle"), ("b3_k10", "c_oracle"), ("raw", "c_oracle")]
SLOW_SECONDS = 60.0


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def mcnemar_exact(b, c):
    """Two-sided exact p for b vs c discordant pairs (binomial, p = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [None] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def bootstrap_difference(a, b, resamples=5000, seed=0):
    diff = (np.asarray(b, dtype=float) - np.asarray(a, dtype=float)) * 100
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(resamples)]
    return round(float(diff.mean()), 2), [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]


def load(prefix):
    runs = {}
    for arm in ARMS:
        directory = Path("outputs/experiments") / f"{prefix}{arm}"
        runs[arm] = {"meta": json.loads((directory / "meta.json").read_text(encoding="utf-8")),
                     "results": {r["id"]: r for r in read_jsonl(directory / "results.jsonl")},
                     "scores": {r["id"]: r for r in read_jsonl(directory / "scores.jsonl")},
                     "summary": json.loads((directory / "summary.json").read_text(encoding="utf-8")), "dir": directory}
    return runs


def same_machine(runs):
    """The one (hostname, GPU) every arm ran on; stops the report if there is not exactly one.

    Runs recorded before meta.json had a "machine" field give the GPU name only.
    """
    machines = {}
    for arm in ARMS:
        meta = runs[arm]["meta"]
        if "machine" in meta:
            machines[arm] = (meta["machine"].get("hostname"), meta["machine"].get("gpu"))
        else:
            machines[arm] = (None, (meta["environment"].get("gpu") or "").split(",")[0] or None)
    if len(set(machines.values())) != 1 or machines[ARMS[0]][1] is None:
        listed = "\n".join(f"  {arm}: hostname={host!r} gpu={gpu!r}" for arm, (host, gpu) in machines.items())
        raise SystemExit("REFUSING TO REPORT: the arms did not all run on one known machine\n" + listed)
    return {"hostname": machines[ARMS[0]][0], "gpu": machines[ARMS[0]][1]}


def integrity(runs):
    notes, problems = {"machine": same_machine(runs)}, []
    ids = {arm: runs[arm]["meta"]["task_ids"] for arm in ARMS}
    notes["same_task_ids_in_every_arm"] = all(ids[a] == ids["raw"] for a in ARMS)
    notes["tasks_per_arm"] = {a: len(ids[a]) for a in ARMS}
    notes["results_cover_every_task"] = {a: sorted(runs[a]["results"]) == sorted(ids[a]) for a in ARMS}
    notes["adapters"] = sorted({runs[a]["meta"]["adapter"] for a in ARMS})
    notes["quantization"] = sorted({runs[a]["meta"]["config"]["quantization"] for a in ARMS})
    notes["model_revisions"] = sorted({runs[a]["meta"]["model"]["revision"] for a in ARMS})
    notes["parts"] = sorted({runs[a]["meta"]["config"]["split"] + "/" + runs[a]["meta"]["config"]["part"] for a in ARMS})
    notes["git_commit_per_arm"] = {a: runs[a]["meta"]["environment"]["git"] for a in ARMS}
    notes["data_manifest_sha256"] = sorted({runs[a]["meta"]["data_manifest_sha256"] for a in ARMS})
    top = {a: {i: r.get("retrieval_top10") for i, r in runs[a]["results"].items()} for a in ("b1_k1", "b2_k3", "b3_k10")}
    notes["retrieval_identical_across_B_arms"] = top["b1_k1"] == top["b2_k3"] == top["b3_k10"]
    if not (notes["same_task_ids_in_every_arm"] and all(notes["results_cover_every_task"].values())):
        problems.append("task ids or coverage differ between arms")
    if len(notes["adapters"]) != 1 or len(notes["model_revisions"]) != 1 or notes["parts"] != ["ood/valid"]:
        problems.append("adapter, revision or split differs between arms")
    if not notes["retrieval_identical_across_B_arms"]:
        problems.append("retrieval differs between B arms")
    notes["problems"] = problems
    return notes


def arm_table(runs):
    rows = {}
    for arm in ARMS:
        scores = list(runs[arm]["scores"].values())
        results = list(runs[arm]["results"].values())
        n = len(scores)
        row = {"n": n, "status": runs[arm]["summary"]["status"], "failure": runs[arm]["summary"]["failure"]}
        for key in BINARY:
            hits = sum(bool(s[key]) for s in scores)
            row[key] = {"count": hits, "percent": round(100 * hits / n, 2), "wilson95": wilson(hits, n)}
        for key in CONTINUOUS:
            row[key] = round(100 * statistics.fmean(s[key] for s in scores), 2)
        correct = [s for s in scores if s["module_correct"]]
        row["given_module_correct"] = {"tasks": len(correct)} | (
            {k: round(100 * statistics.fmean(s[k] for s in correct), 2) for k in ("exact_match", "arg_f1", "arg_value_accuracy")}
            if correct else {})
        for key in ("latency_seconds", "generated_tokens", "steps", "prompt_tokens", "forward_passes"):
            values = [s[key] for s in scores if s.get(key) is not None]
            if values:
                row[key] = {"mean": round(statistics.fmean(values), 3), "median": round(statistics.median(values), 3),
                            "p95": round(float(np.percentile(values, 95)), 3), "max": round(max(values), 3),
                            "sum": round(sum(values), 3)}
        row["slow_tasks_over_%ds" % SLOW_SECONDS] = sum(s["latency_seconds"] > SLOW_SECONDS for s in scores if s.get("latency_seconds"))
        row["rewinds"] = {"tasks_with_rewind": sum(bool(r.get("rewinds")) for r in results),
                          "total": sum(len(r.get("rewinds") or []) for r in results)}
        row["grammar_overrides"] = {"tasks_with_override": sum(bool(r.get("masked_choices")) for r in results),
                                    "total_tokens_overridden": sum(r.get("masked_choices") or 0 for r in results)}
        row["wall_seconds"] = runs[arm]["summary"].get("wall_seconds")
        row["peak_vram_mib"] = runs[arm]["summary"].get("peak_vram_mib")
        rows[arm] = row
    return rows


def retrieval_table(runs):
    results = runs["b3_k10"]["results"]
    scores = runs["b3_k10"]["scores"]
    n = len(results)
    out = {"n": n, "bm25_hits": {}}
    for k in (1, 3, 5, 10):
        hits = sum(scores[i]["gold_module"] in (results[i].get("retrieval_top10") or [])[:k] for i in results)
        out["bm25_hits"][f"hits@{k}"] = {"count": hits, "percent": round(100 * hits / n, 2), "wilson95": wilson(hits, n)}
    reciprocal = []
    for i in results:
        top = results[i].get("retrieval_top10") or []
        gold = scores[i]["gold_module"]
        reciprocal.append(1 / (top.index(gold) + 1) if gold in top else 0.0)
    out["mrr@10"] = round(statistics.fmean(reciprocal), 4)
    out["selection"] = {}
    for arm, k in (("b1_k1", 1), ("b2_k3", 3), ("b3_k10", 10)):
        res, sc = runs[arm]["results"], runs[arm]["scores"]
        available = [i for i in res if sc[i]["gold_module"] in (res[i].get("candidates") or [])]
        right = [i for i in available if sc[i]["module_correct"]]
        top1 = [i for i in res if (res[i].get("candidates") or [None])[0] == sc[i]["gold_module"]]
        chose_first = [i for i in res if sc[i].get("generated_module") and (res[i].get("candidates") or [None])[0] == sc[i]["generated_module"]]
        out["selection"][arm] = {
            "k": k, "gold_in_candidates": len(available), "module_correct_overall": sum(sc[i]["module_correct"] for i in res),
            "module_correct_given_gold_in_candidates": {
                "count": len(right), "of": len(available),
                "percent": round(100 * len(right) / len(available), 2) if available else None,
                "wilson95": wilson(len(right), len(available))},
            "selection_loss_points": round(100 * (len(available) - sum(sc[i]["module_correct"] for i in res)) / n, 2),
            "picked_the_rank1_candidate": len(chose_first),
            "gold_is_rank1_candidate": len(top1)}
    return out


def strata_table(runs):
    """Module accuracy by whether BM25's top 10 contained the gold module (a property of the task, not the arm)."""
    res, sc = runs["b3_k10"]["results"], runs["b3_k10"]["scores"]
    hit = {i for i in res if sc[i]["gold_module"] in (res[i].get("retrieval_top10") or [])}
    out = {"bm25_top10_hit_tasks": len(hit), "bm25_top10_miss_tasks": len(res) - len(hit), "module_correct": {}}
    for arm in ARMS:
        s = runs[arm]["scores"]
        out["module_correct"][arm] = {
            "top10_hit": f"{sum(s[i]['module_correct'] for i in hit)}/{len(hit)}",
            "top10_miss": f"{sum(s[i]['module_correct'] for i in s if i not in hit)}/{len(s) - len(hit)}"}
    return out


def paired(runs, a, b, metric):
    ids = runs[a]["meta"]["task_ids"]
    x = [float(runs[a]["scores"][i][metric]) for i in ids]
    y = [float(runs[b]["scores"][i][metric]) for i in ids]
    mean, interval = bootstrap_difference(x, y)
    row = {"a": a, "b": b, "metric": metric, "tasks": len(ids), "mean_difference_points_b_minus_a": mean, "bootstrap95": interval}
    if metric in BINARY:
        only_b = sum(1 for p, q in zip(x, y) if q > p)  # b right, a wrong
        only_a = sum(1 for p, q in zip(x, y) if p > q)
        row.update(only_b_correct=only_b, only_a_correct=only_a, both=sum(1 for p, q in zip(x, y) if p and q),
                   neither=sum(1 for p, q in zip(x, y) if not p and not q), mcnemar_exact_p=round(mcnemar_exact(only_b, only_a), 6))
    return row


def comparisons(runs):
    primary = [paired(runs, a, b, m) for m in PRIMARY_METRICS for a, b in PRIMARY_PAIRS]
    for row, adjusted in zip(primary, holm([r["mcnemar_exact_p"] for r in primary])):
        row["holm_adjusted_p_primary_family_of_6"] = round(adjusted, 6)
    exploratory = [paired(runs, a, b, m) for a, b in PRIMARY_PAIRS + EXPLORATORY_PAIRS
                   for m in BINARY + ["arg_f1", "arg_value_accuracy"]]
    return {"primary": primary, "exploratory_unadjusted": exploratory}


def write_task_csv(runs, path):
    ids = runs["raw"]["meta"]["task_ids"]
    top10 = runs["b3_k10"]["results"]
    fields = ["id", "gold_module", "query", "bm25_gold_rank_in_top10"]
    for arm in ARMS:
        fields += [f"{arm}_{c}" for c in ("module", "module_correct", "schema_valid", "yaml_valid", "exact_match", "arg_f1",
                                          "status", "failure", "latency_s", "generated_tokens", "rewinds")]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in ids:
            top = top10[i].get("retrieval_top10") or []
            gold = runs["raw"]["scores"][i]["gold_module"]
            row = {"id": i, "gold_module": gold, "query": " ".join(top10[i]["query"].split()),
                   "bm25_gold_rank_in_top10": top.index(gold) + 1 if gold in top else ""}
            for arm in ARMS:
                s, r = runs[arm]["scores"][i], runs[arm]["results"][i]
                row.update({f"{arm}_module": s.get("generated_module") or "", f"{arm}_module_correct": int(s["module_correct"]),
                            f"{arm}_schema_valid": int(s["schema_valid"]), f"{arm}_yaml_valid": int(s["yaml_valid"]),
                            f"{arm}_exact_match": int(s["exact_match"]), f"{arm}_arg_f1": round(s["arg_f1"], 4),
                            f"{arm}_status": s["status"], f"{arm}_failure": s["failure"],
                            f"{arm}_latency_s": s.get("latency_seconds"), f"{arm}_generated_tokens": s.get("generated_tokens"),
                            f"{arm}_rewinds": len(r.get("rewinds") or [])})
            writer.writerow(row)


def markdown(report):
    arms, table = ARMS, report["arms"]
    lines = ["# Pilot tables (generated by evaluation/pilot_report.py)", "",
             "Metrics are reference-based proxies against the documentation example of each task; they do not measure real-world intent. "
             "Intervals are 95% Wilson (single proportions) or paired-bootstrap (differences). C supplies the gold module: it is a diagnostic, not a system.", ""]
    lines += ["## Integrity", "", "```json", json.dumps(report["integrity"], indent=1), "```", ""]
    lines += ["## Per-arm quality (n = %d tasks each)" % table["raw"]["n"], "",
              "| Metric | " + " | ".join(LABEL[a] for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for key in BINARY:
        lines.append(f"| {key} | " + " | ".join(
            f"{table[a][key]['percent']}% ({table[a][key]['count']}) [{table[a][key]['wilson95'][0]}-{table[a][key]['wilson95'][1]}]" for a in arms) + " |")
    for key in CONTINUOUS:
        lines.append(f"| {key} (mean %, 0 if module wrong) | " + " | ".join(f"{table[a][key]}" for a in arms) + " |")
    lines.append("| given module correct: tasks / exact / arg_f1 / value acc | " + " | ".join(
        "{tasks} / {e} / {f} / {v}".format(tasks=table[a]["given_module_correct"]["tasks"], e=table[a]["given_module_correct"].get("exact_match", "-"),
                                          f=table[a]["given_module_correct"].get("arg_f1", "-"), v=table[a]["given_module_correct"].get("arg_value_accuracy", "-")) for a in arms) + " |")
    lines += ["", "## Latency and token use", "", "| | " + " | ".join(LABEL[a] for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for key in ("latency_seconds", "generated_tokens", "steps", "prompt_tokens"):
        lines.append(f"| {key} mean / median / p95 / max | " + " | ".join(
            "{mean} / {median} / {p95} / {max}".format(**table[a][key]) for a in arms) + " |")
    lines.append("| total task latency (s) | " + " | ".join(str(table[a]["latency_seconds"]["sum"]) for a in arms) + " |")
    lines.append("| run wall seconds | " + " | ".join(str(table[a]["wall_seconds"]) for a in arms) + " |")
    lines.append("| peak VRAM MiB | " + " | ".join(str(table[a]["peak_vram_mib"]) for a in arms) + " |")
    lines.append(f"| tasks over {int(SLOW_SECONDS)} s | " + " | ".join(str(table[a]["slow_tasks_over_%ds" % SLOW_SECONDS]) for a in arms) + " |")
    lines += ["", "## Status and failure categories", ""]
    for a in arms:
        lines.append(f"- **{LABEL[a]}** status {table[a]['status']}; failure {table[a]['failure']}; rewinds {table[a]['rewinds']}; grammar overrides {table[a]['grammar_overrides']}")
    r = report["retrieval"]
    lines += ["", "## Retrieval (BM25, same for B1-B3)", "", "| | count | % | Wilson 95% |", "|---|---|---|---|"]
    for k, v in r["bm25_hits"].items():
        lines.append(f"| {k} | {v['count']}/{r['n']} | {v['percent']} | {v['wilson95'][0]}-{v['wilson95'][1]} |")
    lines.append(f"| MRR@10 | {r['mrr@10']} | | |")
    lines += ["", "## Module selection in the B arms", "", "| Arm | gold among candidates | module correct overall | correct given gold available | selection loss (points) | picked rank-1 candidate |",
              "|---|---|---|---|---|---|"]
    for arm, v in r["selection"].items():
        g = v["module_correct_given_gold_in_candidates"]
        lines.append(f"| {LABEL[arm]} | {v['gold_in_candidates']} | {v['module_correct_overall']} | {g['count']}/{g['of']} = {g['percent']}% [{g['wilson95'][0]}-{g['wilson95'][1]}] | {v['selection_loss_points']} | {v['picked_the_rank1_candidate']} |")
    s = report["strata"]
    lines += ["", f"## Module accuracy by BM25 outcome (top-10 hit tasks: {s['bm25_top10_hit_tasks']}, miss tasks: {s['bm25_top10_miss_tasks']})", "",
              "| Arm | top-10 hit | top-10 miss |", "|---|---|---|"]
    for a in arms:
        lines.append(f"| {LABEL[a]} | {s['module_correct'][a]['top10_hit']} | {s['module_correct'][a]['top10_miss']} |")
    lines += ["", "## Primary paired comparisons (A vs B; exact McNemar, Holm over 6 tests)", "",
              "| Metric | A to B | only B right | only A right | diff (pts) [boot 95%] | McNemar p | Holm p |", "|---|---|---|---|---|---|---|"]
    for c in report["comparisons"]["primary"]:
        lines.append(f"| {c['metric']} | {LABEL[c['a']]} to {LABEL[c['b']]} | {c['only_b_correct']} | {c['only_a_correct']} | "
                     f"{c['mean_difference_points_b_minus_a']} [{c['bootstrap95'][0]}, {c['bootstrap95'][1]}] | {c['mcnemar_exact_p']} | {c['holm_adjusted_p_primary_family_of_6']} |")
    lines += ["", "## Exploratory paired comparisons (unadjusted; not confirmatory)", "",
              "| Metric | A to B | only B right | only A right | diff (pts) [boot 95%] | McNemar p (unadj.) |", "|---|---|---|---|---|---|"]
    for c in report["comparisons"]["exploratory_unadjusted"]:
        if c["metric"] in ("module_correct", "exact_match", "schema_valid", "arg_f1", "arg_value_accuracy"):
            lines.append(f"| {c['metric']} | {LABEL[c['a']]} to {LABEL[c['b']]} | {c.get('only_b_correct', '-')} | {c.get('only_a_correct', '-')} | "
                         f"{c['mean_difference_points_b_minus_a']} [{c['bootstrap95'][0]}, {c['bootstrap95'][1]}] | {c.get('mcnemar_exact_p', '-')} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", default="pilot150_")
    parser.add_argument("--out", default="outputs/pilot")
    parser.add_argument("--name", default="pilot")
    args = parser.parse_args()
    runs = load(args.prefix)
    report = {"integrity": integrity(runs), "arms": arm_table(runs), "retrieval": retrieval_table(runs),
              "strata": strata_table(runs), "comparisons": comparisons(runs)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}_tables.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / f"{args.name}_tables.md").write_text(markdown(report), encoding="utf-8")
    write_task_csv(runs, out / f"{args.name}_paired_tasks.csv")
    print(json.dumps(report["integrity"], indent=1))
    print("wrote", out / f"{args.name}_tables.md")


if __name__ == "__main__":
    main()
