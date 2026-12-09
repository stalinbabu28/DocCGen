"""Two model-free checks of the decoder grammar on real schemas.

replay:    can each schema-conforming reference task be written through the grammar?
           References are re-serialised in block style on single lines first, so this
           measures structure, not the original spelling.
soundness: with random scores, does every completed output parse and validate?
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import yaml

from pipeline import yaml_state as grammar
from pipeline.ansible_schema import load_schema
from pipeline.ansible_validate import validate
from pipeline.constrained_decoder import Decoder
from pipeline.templates import build_templates, layout


def read(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def schemas_for(docs_root, modules):
    return {m: load_schema(json.loads((Path(docs_root) / f"{m}.json").read_text(encoding="utf-8")), m)
            for m in modules}


def serialise(task, spelling):
    ordered = {spelling: task[spelling]} | {k: v for k, v in task.items() if k not in (spelling, "name")}
    text = yaml.safe_dump(ordered, sort_keys=False, default_flow_style=False, allow_unicode=True,
                          width=10 ** 9)
    # An empty module or key is written "k: null" by the dumper.
    return text.replace(f"{spelling}: null\n", f"{spelling}:\n", 1)


def rejection(templates, shape, text):
    """None if accepted, else the line at which the grammar stopped."""
    state = grammar.start(templates, shape)
    for position, char in enumerate(text):
        state = grammar.feed(state, char)
        if state is None:
            start = text.rfind("\n", 0, position) + 1
            end = text.find("\n", position)
            return text[start:end if end >= 0 else None]
    return None if grammar.can_end(state) else "<could not end>"


def replay(data, docs_root, split="ood", part="train"):
    data = Path(data)
    wanted = {r["id"] for r in read(data / f"split_{split}.jsonl") if r["split"] == part}
    examples = [e for e in read(data / "examples.jsonl") if e["id"] in wanted]
    schemas = schemas_for(docs_root, {e["gold_module"] for e in examples})
    counts, failures = collections.Counter(), []
    for example in examples:
        schema = schemas[example["gold_module"]]
        task = yaml.safe_load(example["output"])
        task = task[0] if isinstance(task, list) else task
        spelling = schema.module if schema.module in task else schema.module.rsplit(".", 1)[-1]
        counts["tasks"] += 1
        if validate(schema, task, spelling):
            continue
        counts["conforming"] += 1
        templates = [t for t in build_templates([schema]) if t.spelling == spelling]
        if not templates:
            counts["spelling_not_offered"] += 1
            continue
        line = rejection(templates, layout("t"), serialise(task, spelling))
        if line is None:
            counts["accepted"] += 1
        else:
            failures.append({"id": example["id"], "module": schema.module, "line": line})
    counts["percent_of_conforming"] = round(100 * counts["accepted"] / counts["conforming"], 2)
    return dict(counts), failures


def soundness(docs_root, modules, runs, budget=300):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from scripted_model import Random  # test double: backend=mock, inference=false

    schemas = schemas_for(docs_root, modules)
    ordered = sorted(schemas)
    counts, bad = collections.Counter(), []
    for seed in range(runs):
        chosen = [schemas[ordered[(seed * 7 + offset * 131) % len(ordered)]] for offset in range(3)]
        chosen = list({s.module: s for s in chosen}.values())
        result = Decoder(Random(seed, eos_bias=0.35), budget).run(build_templates(chosen), layout("t", seed % 2))
        counts[result.status] += 1
        if result.status != "complete":
            continue
        task = yaml.safe_load(result.text)
        task = task[0] if isinstance(task, list) else task
        found = validate(schemas[result.module], task, result.spelling)
        if found:
            bad.append({"seed": seed, "violations": found, "text": result.text})
    return {"backend": "mock", "inference": False, "runs": runs, "status": dict(counts),
            "complete_but_invalid": len(bad)}, bad


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=("replay", "soundness"))
    parser.add_argument("--data", required=True)
    parser.add_argument("--docs-root", required=True)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--output", help="new JSONL file for failures")
    args = parser.parse_args()
    if args.check == "replay":
        summary, failures = replay(args.data, args.docs_root)
    else:
        modules = [d["module"] for d in read(Path(args.data) / "corpus.jsonl")]
        summary, failures = soundness(args.docs_root, modules[::4], args.runs)
    if args.output:
        with open(args.output, "x", encoding="utf-8") as handle:
            handle.writelines(json.dumps(f) + "\n" for f in failures)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
