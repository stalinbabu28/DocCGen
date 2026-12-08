"""BM25 Hits@k on frozen data, with no generator involved.

One document per module, so the first k results are k distinct modules. Queries with
no scoring document count as misses and stay in the denominator. Tokenizer "plain"
is the primary profile, declared before any run; "project" is the repository's
existing stopword tokenizer, kept for comparison. No heuristic re-ranking.
"""
import argparse
import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

KS = (1, 3, 5, 10)
SCOPES = ("with_examples", "all")


def plain_tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def tokenizer(name):
    if name == "plain":
        return plain_tokens
    from retrieval.bm25_retriever import tokenize
    return tokenize


def read(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load(directory):
    """Read frozen files, refusing any that differ from the manifest."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen file changed: {name}")
    return manifest, read(directory / "examples.jsonl"), read(directory / "corpus.jsonl")


class Index:
    def __init__(self, documents, tokens):
        documents = sorted(documents, key=lambda d: d["module"])  # ties break by module name
        self.modules = [d["module"] for d in documents]
        self.tokens = tokens
        self.bm25 = BM25Okapi([tokens(d["text"]) for d in documents])

    def search(self, query, k):
        words = self.tokens(query)
        if not words:
            return []
        scores = self.bm25.get_scores(words)
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.modules[i] for i in order if scores[i] > 0]


def hits(cases):
    total = len(cases)
    return {f"hits@{k}": round(100 * sum(c["gold"] in c["retrieved"][:k] for c in cases) / total, 2)
            for k in KS} | {"queries": total}


def run(directory, output, parts=("valid", "test"), names=("plain", "project")):
    directory, output = Path(directory), Path(output)
    manifest, examples, corpus = load(directory)
    by_id = {e["id"]: e for e in examples}
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name in names:
        tokens = tokenizer(name)
        for scope in SCOPES:
            documents = [d for d in corpus if scope == "all" or d["has_example"]]
            index = Index(documents, tokens)
            for split in ("id", "ood"):
                assignment = read(directory / f"split_{split}.jsonl")
                for part in parts:
                    cases = [{"id": r["id"], "gold": by_id[r["id"]]["gold_module"],
                              "retrieved": index.search(by_id[r["id"]]["query"], max(KS))}
                             for r in assignment if r["split"] == part]
                    run_name = f"{name}.{scope}.{split}.{part}"
                    (output / f"{run_name}.jsonl").write_text(
                        "".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
                    results[run_name] = hits(cases) | {"documents": len(documents),
                                                       "empty_results": sum(not c["retrieved"] for c in cases)}
                    print(run_name, results[run_name], flush=True)
    summary = {"retriever": "rank_bm25.BM25Okapi defaults", "data_manifest_sha256":
               hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
               "data_claim": manifest["claim"], "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "versions": {"python": platform.python_version(), "rank_bm25": version("rank_bm25"),
                            "numpy": np.__version__}, "results": results}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True, help="new run directory")
    args = parser.parse_args()
    run(args.data, args.output)


if __name__ == "__main__":
    main()
