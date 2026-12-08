"""How many reference tasks satisfy the extracted schemas.

A strictly constrained decoder can only emit outputs the schema admits, so this is
a ceiling on what it can match, and a way to find extraction mistakes. Look at train
rows while changing rules; leave valid and test for evaluation.
"""
import argparse
import collections
import json
from pathlib import Path

import yaml

from pipeline.ansible_schema import load_schema
from pipeline.ansible_validate import validate


def read(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def coverage(data, docs_root, split="ood", part="train"):
    data, docs_root = Path(data), Path(docs_root)
    wanted = {r["id"] for r in read(data / f"split_{split}.jsonl") if r["split"] == part}
    schemas, codes, cases = {}, collections.Counter(), []
    for example in read(data / "examples.jsonl"):
        if example["id"] not in wanted:
            continue
        module = example["gold_module"]
        if module not in schemas:
            doc = json.loads((docs_root / f"{module}.json").read_text(encoding="utf-8"))
            schemas[module] = load_schema(doc, module)
        task = yaml.safe_load(example["output"])
        task = task[0] if isinstance(task, list) else task
        spelling = module if module in task else module.rsplit(".", 1)[-1]
        found = validate(schemas[module], task, spelling)
        codes.update({code for code, _ in found})
        cases.append({"id": example["id"], "module": module, "violations": found})
    valid = sum(not c["violations"] for c in cases)
    return {"split": split, "part": part, "tasks": len(cases), "modules": len(schemas), "conforming": valid,
            "alias_documents": sum(any(n.startswith("document declares") for n in s.notes) for s in schemas.values()),
            "percent": round(100 * valid / len(cases), 2), "tasks_with_code": dict(codes.most_common())}, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--docs-root", required=True)
    parser.add_argument("--split", choices=("id", "ood"), default="ood")
    parser.add_argument("--part", choices=("train", "valid", "test"), default="train")
    parser.add_argument("--output", help="new JSONL file for per-task violations")
    args = parser.parse_args()
    summary, cases = coverage(args.data, args.docs_root, args.split, args.part)
    if args.output:
        with open(args.output, "x", encoding="utf-8") as handle:
            handle.writelines(json.dumps(c) + "\n" for c in cases)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
