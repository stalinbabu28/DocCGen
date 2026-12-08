"""Freeze the Ansible NL/YAML pool, retrieval corpus and ID/OOD splits.

These are independent local splits. The paper's row identities are not published,
so nothing produced here reproduces its partitions.

Rules:
- The gold module comes from the output YAML, not from the record the sample sits in.
- Retrieval text is short description followed by long description. No examples.
- Samples sharing (module, arguments) or (module, query) form one group and never
  straddle splits.
- OOD holds out whole modules; modules with identical descriptions move together.
- ID keeps at least one group of every held-out module in train.
- A train context that repeats a held-out task, or uses a held-out OOD module, is blanked.
Ordering is by SHA-256 of seed and key, so it does not depend on a random library.
"""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import yaml

TASK_KEYWORDS = frozenset("""action any_errors_fatal args async become become_exe become_flags
become_method become_user changed_when check_mode collections connection debugger delay delegate_facts
delegate_to diff environment failed_when ignore_errors ignore_unreachable listen local_action loop
loop_control module_defaults name no_log notify poll port register remote_user retries run_once tags
throttle timeout until vars when block rescue always""".split())
# A mapping with any of these is a play or playbook, not a task. "gather_facts" is also
# a module name, so without this check a play is mislabelled as that module.
PLAY_KEYS = frozenset("hosts tasks pre_tasks post_tasks roles handlers gather_facts import_playbook".split())
# Target test shares follow Table 5: 2,989/21,563 (ID) and 2,056/19,703 (OOD).
DEFAULTS = {"seed": "doccgen-v1", "id_test": 0.139, "ood_test": 0.104, "valid": 0.05}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_of(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(text_of(v) for v in value)
    if isinstance(value, dict):
        return " ".join(f"{k}: {text_of(v)}" for k, v in value.items())
    return str(value)


def clean_query(q):
    q = q.strip()
    if q.startswith("- "):
        q = q[2:].lstrip()
    if q.lower().startswith("name:"):
        q = q[5:].strip()
    if len(q) > 1 and q[0] == q[-1] and q[0] in "\"'":
        q = q[1:-1]
    return " ".join(q.split())


def canonical(value):
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


class Modules:
    def __init__(self, names):
        self.names = set(names)
        self.short = collections.defaultdict(list)
        for name in sorted(self.names):
            self.short[name.rsplit(".", 1)[-1]].append(name)

    def resolve(self, key, label):
        """Return (fqn, None) or (None, reason); (None, None) means not a module key."""
        if not isinstance(key, str):
            return None, None
        if key.count(".") >= 2:
            return (key, None) if key in self.names else (None, "unknown_module")
        if key in TASK_KEYWORDS or key.startswith("with_"):
            return None, None
        if "ansible.builtin." + key in self.names:
            return "ansible.builtin." + key, None
        if label and label.rsplit(".", 1)[-1] == key:
            return label, None
        found = self.short.get(key, [])
        if len(found) == 1:
            return found[0], None
        return (None, "ambiguous_short_name") if found else (None, None)

    def parse_task(self, source, label):
        """Return (gold, arguments, task) or raise ValueError(reason)."""
        try:
            task = yaml.safe_load(source)
        except (yaml.YAMLError, ValueError):
            raise ValueError("invalid_yaml")
        if isinstance(task, list):
            if len(task) != 1:
                raise ValueError("not_one_task")
            task = task[0]
        if not isinstance(task, dict):
            raise ValueError("not_a_mapping")
        # A lone "gather_facts: {...}" is the module; alongside other keys it is a play setting.
        if PLAY_KEYS - {"gather_facts"} & set(task) or ("gather_facts" in task and not (
                task["gather_facts"] is None or isinstance(task["gather_facts"], dict))):
            raise ValueError("play_not_task")
        found, reasons = [], []
        for key in task:
            fqn, reason = self.resolve(key, label)
            if fqn:
                found.append((key, fqn))
            elif reason:
                reasons.append(reason)
        if len(found) > 1:
            raise ValueError("multiple_modules")
        if not found:
            raise ValueError(reasons[0] if reasons else "no_known_module")
        key, fqn = found[0]
        return fqn, task[key], task


def load_pool(path):
    docs, samples = {}, []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            label = record.get("ansible_module")
            if not label:
                continue
            if label in docs:
                raise ValueError(f"Duplicate module record {label}")
            doc = (record.get(label) or {}).get("doc") or {}
            parts = [text_of(doc.get("short_description")), text_of(doc.get("description"))]
            docs[label] = " ".join(" ".join(parts).split())
            for index, sample in enumerate(record.get("ft_samples") or []):
                samples.append((label, line_number, index, sample))
    return docs, samples


def build_examples(docs, samples):
    modules = Modules(docs)
    kept, excluded, seen = [], [], {}
    for label, line, index, sample in samples:
        ref = {"source_line": line, "source_index": index, "record_module": label}
        query = clean_query(sample.get("q") or "")
        try:
            if not query:
                raise ValueError("empty_query")
            gold, arguments, task = modules.parse_task(sample.get("o") or "", label)
            if not docs[gold]:
                raise ValueError("undocumented_module")
        except ValueError as error:
            excluded.append(dict(ref, reason=str(error)))
            continue
        identity = canonical([query.lower(), gold, task if not isinstance(task, dict) else
                              {gold if modules.resolve(k, label)[0] == gold else str(k): v for k, v in task.items()}])
        example_id = sha(identity)[:20]
        if example_id in seen:
            excluded.append(dict(ref, reason="exact_duplicate", kept_id=example_id))
            continue
        seen[example_id] = True
        form = "none" if arguments is None else "mapping" if isinstance(arguments, dict) else "free_form"
        kept.append(dict(ref, id=example_id, query=query, gold_module=gold, argument_form=form,
                         output=sample["o"], context=sample.get("c") or "",
                         args_key=sha(canonical([gold, arguments]))[:20],
                         query_key=sha(canonical([gold, query.lower()]))[:20]))
    return kept, excluded


class Union:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def groups_of(examples):
    union = Union()
    for e in examples:
        union.join(("id", e["id"]), ("args", e["args_key"]))
        union.join(("id", e["id"]), ("query", e["query_key"]))
    groups = collections.defaultdict(list)
    for e in examples:
        groups[union.find(("id", e["id"]))].append(e["id"])
    return [sorted(ids) for ids in groups.values()]


def split_ood(examples, docs, seed, test, valid):
    by_text = collections.defaultdict(list)
    for module in sorted({e["gold_module"] for e in examples}):
        by_text[docs[module].lower()].append(module)
    count = collections.Counter(e["gold_module"] for e in examples)
    clusters = sorted(by_text.values(), key=lambda c: sha(f"{seed}|ood|{c[0]}"))
    assignment, taken = {}, {"test": 0, "valid": 0}
    for cluster in clusters:
        name = next((n for n, share in (("test", test), ("valid", valid))
                     if taken[n] < share * len(examples)), "train")
        if name != "train":
            taken[name] += sum(count[m] for m in cluster)
        assignment.update(dict.fromkeys(cluster, name))
    return {e["id"]: assignment[e["gold_module"]] for e in examples}


def split_id(examples, seed, test, valid):
    module_of = {e["id"]: e["gold_module"] for e in examples}
    remaining = collections.defaultdict(list)
    for group in groups_of(examples):
        remaining[module_of[group[0]]].append(group)
    for groups in remaining.values():
        groups.sort(key=lambda g: sha(f"{seed}|id-group|{g[0]}"))
    result = dict.fromkeys(module_of, "train")
    order = sorted(remaining, key=lambda m: sha(f"{seed}|id-module|{m}"))
    for name, share in (("test", test), ("valid", valid)):
        target, taken, progress = share * len(examples), 0, True
        while taken < target and progress:
            progress = False
            for module in order:
                if taken >= target:
                    break
                if len(remaining[module]) > 1:  # one group always stays in train
                    group = remaining[module].pop()
                    result.update(dict.fromkeys(group, name))
                    taken += len(group)
                    progress = True
    return result


def context_problem(example, modules, held_args, held_modules):
    """Why a train context may reveal held-out supervision, or None."""
    for block in re.split(r"\n\s*\n", example["context"]):
        if not block.strip():
            continue
        for line in block.splitlines():
            match = re.match(r"\s*(?:-\s+)?([A-Za-z0-9_.]+):", line)
            if match and modules.resolve(match.group(1), example["record_module"])[0] in held_modules:
                return "held_out_module"
        try:
            gold, arguments, _ = modules.parse_task(block, example["record_module"])
        except ValueError as error:
            if str(error) in ("invalid_yaml", "not_one_task"):
                return "unverifiable_context"
            continue
        if sha(canonical([gold, arguments]))[:20] in held_args:
            return "held_out_task"
    return None


def freeze(source, output, settings):
    source, output = Path(source), Path(output)
    docs, samples = load_pool(source)
    examples, excluded = build_examples(docs, samples)
    examples.sort(key=lambda e: e["id"])
    seed = settings["seed"]
    splits = {"id": split_id(examples, seed, settings["id_test"], settings["valid"]),
              "ood": split_ood(examples, docs, seed, settings["ood_test"], settings["valid"])}
    modules = Modules(docs)
    blanked = {}
    for name, assignment in splits.items():
        held = [e for e in examples if assignment[e["id"]] != "train"]
        held_args = {e["args_key"] for e in held}
        held_modules = {e["gold_module"] for e in held} if name == "ood" else set()
        reasons = {}
        for e in examples:
            if assignment[e["id"]] == "train" and e["context"].strip():
                reason = context_problem(e, modules, held_args, held_modules)
                if reason:
                    reasons[e["id"]] = reason
        blanked[name] = reasons

    gold = {e["gold_module"] for e in examples}
    corpus = [{"module": m, "text": docs[m], "has_example": m in gold} for m in sorted(docs) if docs[m]]
    output.mkdir(parents=True, exist_ok=False)  # never overwrite a frozen version
    files = {"examples.jsonl": examples, "excluded.jsonl": excluded, "corpus.jsonl": corpus}
    for name, assignment in splits.items():
        files[f"split_{name}.jsonl"] = [
            {"id": e["id"], "split": assignment[e["id"]], "blank_context": blanked[name].get(e["id"])}
            for e in examples]
    hashes = {}
    for filename, rows in files.items():
        data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
        (output / filename).write_bytes(data)
        hashes[filename] = hashlib.sha256(data).hexdigest()
    summary = {
        "format": 1,
        "claim": "independent local splits; not the paper's partitions",
        "source_name": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "yaml_version": yaml.__version__,
        "settings": settings,
        "files": hashes,
        "counts": {
            "source_modules": len(docs), "source_samples": len(samples), "eligible": len(examples),
            "excluded": dict(sorted(collections.Counter(x["reason"] for x in excluded).items())),
            "gold_differs_from_record": sum(e["gold_module"] != e["record_module"] for e in examples),
            "argument_forms": dict(collections.Counter(e["argument_form"] for e in examples)),
            "corpus_all": len(corpus), "corpus_with_examples": len(gold),
        },
        "splits": {
            name: {part: {"samples": sum(v == part for v in assignment.values()),
                          "modules": len({e["gold_module"] for e in examples if assignment[e["id"]] == part})}
                   for part in ("train", "valid", "test")}
                  | {"blanked_train_contexts": dict(collections.Counter(blanked[name].values()))}
            for name, assignment in splits.items()},
    }
    (output / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="data_with_ft.jsonl")
    parser.add_argument("--output", required=True, help="new directory for this frozen version")
    for key, value in DEFAULTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    settings = {key: getattr(args, key) for key in DEFAULTS}
    print(json.dumps(freeze(args.source, args.output, settings), indent=2))


if __name__ == "__main__":
    main()
