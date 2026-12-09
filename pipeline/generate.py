"""One generation core for every experimental arm.

arm "raw":      no retrieval, no constraints; greedy decoding of the model's own scores.
arm "doccgen":  BM25 retrieves k modules; their templates compete in the constrained decoder.
arm "oracle":   the gold module's template alone, constrained; separates decoding from retrieval.

All arms use the same chat message, the same task-name line and greedy choice over the same
scores. Gold data is read only to build the oracle arm and to record the retrieval rank; it
never reaches the other arms' generation.
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path

from evaluation.retrieval_eval import Index, plain_tokens
from pipeline.ansible_schema import load_schema
from pipeline.constrained_decoder import Decoder
from pipeline.prompts import strip_fences, task_layout, user_message
from pipeline.templates import build_templates, short_name_counts

ARMS = ("raw", "doccgen", "oracle")


class Catalog:
    """Frozen corpus, BM25 index and module schemas for one run."""

    def __init__(self, corpus, docs_root, scope="all"):
        rows = [d for d in corpus if scope == "all" or d["has_example"]]
        self.modules = [d["module"] for d in corpus]
        self.shorts = short_name_counts(self.modules)  # over every documented module
        self.index = Index(rows, plain_tokens)
        self.docs_root = Path(docs_root)
        self._schemas = {}

    def schema(self, module):
        if module not in self._schemas:
            doc = json.loads((self.docs_root / f"{module}.json").read_text(encoding="utf-8"))
            self._schemas[module] = load_schema(doc, module)
        return self._schemas[module]

    def retrieve(self, query, k):
        return self.index.search(query, k)


@dataclass
class Settings:
    arm: str = "raw"
    k: int = 1
    prefill: bool = True  # raw arm: start the answer with the task-name line, like the other arms
    max_new_tokens: int = 256

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"Unknown arm {self.arm}")
        if self.k < 1:
            raise ValueError("k must be at least 1")


def compact_trace(trace, vocabulary):
    """Token-level record: what was written, and what the model preferred where the grammar overrode it."""
    events = []
    for event in trace:
        row = {"kind": event["kind"]}
        if "text" in event:
            row["text"] = event["text"]
        if "masked_choice" in event:
            row["model_preferred"] = vocabulary[event["masked_choice"]]
        for key in ("reason", "column", "removed", "surviving"):
            if key in event:
                row[key] = event[key]
        events.append(row)
    return events


def _snapshot(stats):
    return dict(stats.as_dict())


def _delta(after, before):
    return {key: round(after[key] - before[key], 4) for key in after}


def generate(adapter, catalog, task, settings, gold_module=None):
    """Generate one task. gold_module is used only by the oracle arm and for the retrieval rank."""
    query = task["query"]
    shape = task_layout(query)
    adapter.set_context(adapter.chat_prefix(user_message(query)))
    candidates, retrieval_seconds = [], 0.0
    started = time.perf_counter()
    before = _snapshot(adapter.stats)
    record = {"id": task["id"], "arm": settings.arm, "k": settings.k if settings.arm == "doccgen" else None,
              "query": query}

    if settings.arm == "raw":
        prompt = shape.prompt if settings.prefill else ""
        text, generated, ended = adapter.generate_free(prompt, settings.max_new_tokens)
        output = strip_fences(prompt + text)
        record.update(status="complete" if ended else "budget_exhausted", output=output,
                      steps=len(generated), generated_tokens=len(generated))
    else:
        if settings.arm == "oracle":
            if gold_module is None:
                raise ValueError("The oracle arm needs the gold module")
            candidates = [gold_module]
        else:
            tick = time.perf_counter()
            ranked_modules = catalog.retrieve(query, max(settings.k, 10))
            retrieval_seconds = time.perf_counter() - tick
            candidates = ranked_modules[:settings.k]
            record["retrieval_top10"] = ranked_modules[:10]  # for retrieval quality; not shown to the model
        if not candidates:
            record.update(status="no_candidates", output=shape.prompt, steps=0, generated_tokens=0)
        else:
            templates = build_templates([catalog.schema(m) for m in candidates], catalog.shorts)
            result = Decoder(adapter, settings.max_new_tokens).run(templates, shape)
            record.update(
                status=result.status, output=result.text, module=result.module, spelling=result.spelling,
                steps=result.tokens_used,
                generated_tokens=sum(1 for e in result.trace if e["kind"] in ("token", "indent")),
                rewinds=[{k: e[k] for k in ("reason", "column") if k in e}
                         for e in result.trace if e["kind"] == "rewind"],
                masked_choices=sum(1 for e in result.trace if "masked_choice" in e),
                trace=compact_trace(result.trace, adapter.vocabulary))
    total = time.perf_counter() - started
    used = _delta(_snapshot(adapter.stats), before)
    record.update(candidates=candidates, gold_rank=(candidates.index(gold_module) + 1
                                                    if gold_module in candidates else None),
                  prompt_tokens=len(adapter.encode(shape.prompt if settings.arm != "raw" or settings.prefill else "")),
                  forward_passes=int(used["forward_passes"]), tokens_fed=int(used["tokens_fed"]),
                  forward_seconds=used["forward_seconds"], retrieval_seconds=round(retrieval_seconds, 4),
                  latency_seconds=round(total, 4))
    return record
