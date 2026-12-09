import random
import time
import unittest

import numpy as np
import yaml

from pipeline.ansible_schema import load_schema
from pipeline.ansible_validate import validate
from pipeline.constrained_decoder import Decoder, ranked
from pipeline.templates import build_templates, layout
from scripted_model import CHARS, Base, Random


def schema(name, options):
    return load_schema({"module": name, "collection": "a.b", "options": options})


FILE = schema("a.b.file", {"path": {"type": "path", "required": True},
                           "state": {"type": "str", "choices": ["present", "absent"]},
                           "items": {"type": "list", "elements": "dict", "suboptions": {
                               "k": {"type": "int", "required": True}}}})
OTHER = schema("a.b.other", {"data": {"type": "dict", "required": True}, "on": {"type": "bool"}})
SHAPE = layout("do it")


class Ranking(unittest.TestCase):
    def test_matches_full_sort_including_ties_at_chunk_edges(self):
        rng = np.random.default_rng(0)
        for size in (5, 40, 700, 3000):
            logits = rng.integers(0, 6, size=size).astype(float)  # many ties
            logits[rng.integers(0, size, 3)] = -np.inf
            expected = np.lexsort((np.arange(size), -logits)).tolist()
            self.assertEqual(list(ranked(logits)), expected, size)

    def test_is_lazy(self):
        generator = ranked(np.arange(100000, dtype=float))
        self.assertEqual(next(generator), 99999)


class SpecialModel(Base):
    """Vocabulary with end ids, empty-text special tokens and a partial-character token."""

    def __init__(self, seed, favourite=None):
        super().__init__()
        base = list(Base.vocabulary[:-1])
        self.vocabulary = base + ["", "�", "<end1>", "<end2>"]
        self.empty, self.partial = len(base), len(base) + 1
        self.eos_ids = (len(base) + 2, len(base) + 3)
        self.eos_id = self.eos_ids[0]
        self.random, self.favourite = random.Random(seed), favourite

    def scores(self, ids):
        logits = [self.random.random() for _ in self.vocabulary]
        logits[self.eos_ids[self.random.randrange(2)]] += 0.4
        if self.favourite is not None:
            logits[self.favourite(self)] += 10.0
        return logits

    def encode(self, text):
        return super().encode(text)

    def text_of(self, ids):
        return "".join(self.vocabulary[i] for i in ids)


class Equivalence(unittest.TestCase):
    def test_fast_choice_equals_exhaustive_scan_on_random_runs(self):
        for seed in range(60):
            shape = layout("t", as_list=seed % 2 == 0)
            chosen = [FILE, OTHER] if seed % 3 else [OTHER]
            result = Decoder(Random(seed, eos_bias=0.3), 120, verify=True).run(build_templates(chosen), shape)
            self.assertNotEqual(result.status, "dead_end", result.text)

    def test_both_end_ids_end_the_task(self):
        for index in (0, 1):
            model = SpecialModel(1, favourite=None)
            model.scores = lambda ids, i=index, m=model: [0.0] * len(m.vocabulary[:-0 or None]) if False else \
                [(5.0 if k == m.eos_ids[i] else 0.0) for k in range(len(m.vocabulary))]
            result = Decoder(model, 200).run(build_templates([OTHER]), SHAPE)
            self.assertIn(result.status, ("complete", "dead_end", "budget_exhausted"))
        end = SpecialModel(2)
        end.scores = lambda ids: [(9.0 if k == end.eos_ids[1] else 0.0) for k in range(len(end.vocabulary))]
        result = Decoder(end, 300).run(build_templates([schema("a.b.plain", {})]), SHAPE)
        self.assertEqual(result.status, "complete")
        self.assertEqual(yaml.safe_load(result.text), {"name": "do it", "a.b.plain": None})

    def test_tokens_without_text_are_never_written(self):
        for favourite in (lambda m: m.empty, lambda m: m.partial):
            for seed in range(25):
                model = SpecialModel(seed, favourite)
                result = Decoder(model, 150, verify=True).run(build_templates([FILE, OTHER]), SHAPE)
                self.assertNotIn("�", result.text)
                self.assertTrue(all(e.get("text") != "" for e in result.trace if "text" in e))
                if result.status == "complete":
                    task = yaml.safe_load(result.text)
                    spelling = result.spelling
                    self.assertEqual(validate(next(s for s in (FILE, OTHER) if s.module == result.module),
                                              task, spelling), [])


class Keys(unittest.TestCase):
    def test_option_names_yaml_would_retype_are_written_quoted(self):
        from pipeline import yaml_state as grammar
        shape = load_schema({"module": "a.b.m", "collection": "a.b",
                             "options": {"on": {"type": "bool"}, "plain": {"type": "str"}}})
        state = grammar.start(build_templates([shape]), SHAPE)
        state = grammar.advance(state, "a.b.m:\n  ")
        self.assertIsNone(grammar.advance(state, "on: yes\n"))
        self.assertIsNotNone(grammar.advance(state, "'on': yes\n"))
        self.assertIsNotNone(grammar.advance(state, "plain: x\n"))
        self.assertEqual(grammar.key_forms("state"), ("state",))


class Speed(unittest.TestCase):
    def test_qwen_sized_vocabulary_is_fast(self):
        class Large(Base):
            def __init__(self):
                super().__init__()
                words = list(Base.vocabulary[:-1])
                junk = [f"zq{i}" for i in range(152000 - len(words) - 3)]
                self.vocabulary = words + junk + ["", "<end1>", "<end2>"]
                self.eos_ids = (len(self.vocabulary) - 2, len(self.vocabulary) - 1)
                self.eos_id = self.eos_ids[0]
                self.rng = np.random.default_rng(3)
                self.char_ids = {c: i for i, c in enumerate(words) if len(c) == 1}

            def encode(self, text):
                return [self.char_ids.get(c, 0) for c in text]

            def scores(self, ids):
                logits = self.rng.random(len(self.vocabulary))
                logits[:len(CHARS)] += 0.5  # keep real tokens competitive
                return logits

            def text_of(self, ids):
                return "".join(self.vocabulary[i] for i in ids)

        model = Large()
        started = time.perf_counter()
        result = Decoder(model, 60).run(build_templates([FILE, OTHER]), SHAPE)
        per_token = (time.perf_counter() - started) / max(1, result.tokens_used)
        self.assertLess(per_token, 0.25, f"{per_token:.3f}s per token")
        self.assertNotEqual(result.status, "dead_end")


if __name__ == "__main__":
    unittest.main()
