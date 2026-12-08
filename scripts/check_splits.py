"""Independent leakage and integrity checks for a frozen data directory.

Deliberately shares no code with freeze_data.py. Module arguments and queries are
re-derived from the stored raw output, so the builder's group keys are not trusted.
Exit status 1 means a hard check failed.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import yaml


def rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def arguments_of(example):
    """Arguments under the key that names the gold module, found without the builder's resolver."""
    task = yaml.safe_load(example["output"])
    if isinstance(task, list):
        task = task[0]
    gold = example["gold_module"]
    keys = [k for k in task if k == gold] or [k for k in task if k == gold.rsplit(".", 1)[-1]]
    if len(keys) != 1:
        raise ValueError(f"Gold module {gold} not identifiable in {example['id']}")
    return json.dumps(task[keys[0]], sort_keys=True, default=str)


def check(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    failures = []
    for name, expected in manifest["files"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            failures.append(f"hash mismatch: {name}")
    examples = {e["id"]: e for e in rows(directory / "examples.jsonl")}
    corpus = {d["module"] for d in rows(directory / "corpus.jsonl")}
    if len(examples) != manifest["counts"]["eligible"]:
        failures.append("duplicate or missing example IDs")
    if any(e["gold_module"] not in corpus for e in examples.values()):
        failures.append("gold module missing from retrieval corpus")
    keys = {i: {"args": (e["gold_module"], arguments_of(e)),
                "query": (e["gold_module"], " ".join(e["query"].lower().split()))}
            for i, e in examples.items()}
    report = {}
    for split in ("id", "ood"):
        assignment = {r["id"]: r["split"] for r in rows(directory / f"split_{split}.jsonl")}
        if set(assignment) != set(examples):
            failures.append(f"{split}: split does not cover the example set exactly")
            continue
        parts = collections.defaultdict(list)
        for example_id, part in assignment.items():
            parts[part].append(example_id)
        result = {}
        for left, right in (("train", "test"), ("train", "valid"), ("valid", "test")):
            for kind in ("args", "query"):
                overlap = len({keys[i][kind] for i in parts[left]} & {keys[i][kind] for i in parts[right]})
                result[f"{left}/{right} shared module+{kind}"] = overlap
                if overlap:
                    failures.append(f"{split}: {overlap} shared module+{kind} between {left} and {right}")
            a = {examples[i]["gold_module"] for i in parts[left]}
            b = {examples[i]["gold_module"] for i in parts[right]}
            if split == "ood" and a & b:
                failures.append(f"ood: {len(a & b)} modules shared between {left} and {right}")
        if split == "id":
            train_modules = {examples[i]["gold_module"] for i in parts["train"]}
            for part in ("valid", "test"):
                missing = {examples[i]["gold_module"] for i in parts[part]} - train_modules
                if missing:
                    failures.append(f"id: {len(missing)} {part} modules absent from train")
        # Reported, not failed: generic prompts legitimately recur across modules.
        train_queries = {examples[i]["query"].lower() for i in parts["train"]}
        result["test prompts also seen in train under another module"] = sum(
            examples[i]["query"].lower() in train_queries for i in parts["test"])
        report[split] = result
    return failures, report


def historical(directory, benchmark_files):
    """How many frozen test modules and queries appear in earlier training or evaluation files."""
    directory = Path(directory)
    examples = {e["id"]: e for e in rows(directory / "examples.jsonl")}
    report = {}
    for path in map(Path, benchmark_files):
        old = rows(path)
        queries = {" ".join(str(r.get("query", "")).lower().split()) for r in old}
        modules = {r.get("expected_module") or r.get("module") for r in old}
        for split in ("id", "ood"):
            test = [examples[r["id"]] for r in rows(directory / f"split_{split}.jsonl") if r["split"] == "test"]
            report[f"{path.name} vs {split} test"] = {
                "old_rows": len(old),
                "shared_queries": len(queries & {t["query"].lower() for t in test}),
                "test_modules_present": len(modules & {t["gold_module"] for t in test}),
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--historical", nargs="*", default=[], help="older JSONL files to compare")
    args = parser.parse_args()
    failures, report = check(args.directory)
    print(json.dumps({"splits": report, "historical": historical(args.directory, args.historical),
                      "failures": failures}, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
