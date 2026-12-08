"""Explicit test-only orchestration. Outputs are scripted and never real inference."""
import argparse
import json

from pipeline.config import add_arguments, current, from_args, using
from pipeline.schema_extractor import extract_schema
from pipeline.yaml_grammar_builder import build_yaml_grammar
from retrieval.documents import catalog


class MockRetriever:
    def __init__(self, ranked_pids):
        self.ranked_pids = tuple(ranked_pids)

    def retrieve(self, query):
        return [catalog().by_pid[pid] for pid in self.ranked_pids]


class ScriptedBackend:
    """Small test vocabulary; a score vector per step. No language model."""
    def __init__(self, vocabulary, logits):
        self.vocabulary = tuple(vocabulary)
        self.logits = tuple(tuple(step) for step in logits)
        if not self.vocabulary or any(len(step) != len(self.vocabulary) for step in self.logits):
            raise ValueError("Each scripted step needs one score per vocabulary token")

    def encode(self, tokens):
        return [self.vocabulary.index(token) for token in tokens]

    def decode(self, ids):
        return "".join(self.vocabulary[i] for i in ids)

    def tokens(self):
        return [max(range(len(step)), key=step.__getitem__) for step in self.logits]


def probe(query, retriever, backend):
    if current().backend != "mock":
        raise ValueError("Local probe requires explicit backend=mock")
    rows = retriever.retrieve(query)
    schema = extract_schema(rows[0]["source"])
    grammar = build_yaml_grammar(rows[0]["module"], schema, schema["required"] + schema["optional"])
    ids = backend.tokens()
    return {"backend": "mock", "inference": False, "query": query,
            "candidate_pids": [row["pid"] for row in rows], "document": rows[0]["doc_id"],
            "module": rows[0]["module"], "grammar": grammar, "scripted_tokens": ids,
            "scripted_text": backend.decode(ids)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--query", required=True)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    with using(from_args(args)):
        result = probe(args.query, MockRetriever([args.pid]),
                       ScriptedBackend(["fixture", " output"], [[1, 0], [0, 1]]))
        print(json.dumps(result))
