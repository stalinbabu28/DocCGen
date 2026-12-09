"""The decoder speed-ups must not change what is chosen.

Each optimisation is checked against the straightforward definition it replaced:
  * top_token (argmax) against the full lexsort ordering, including ties, infinities and NaN;
  * the cached key choices and key-prefix set against recomputing them from scratch, at every
    character of a real nested output and across different frames and templates.
"""

import unittest

import numpy as np

from pipeline import yaml_state as grammar
from pipeline.ansible_schema import load_schema
from pipeline.scoring import top_token
from pipeline.templates import build_templates, layout

SHAPE = layout("do it")


def schema(name, options):
    return load_schema({"module": name, "collection": "a.b", "options": options})


FILE = schema("a.b.file", {"path": {"type": "path", "required": True},
                           "state": {"type": "str", "choices": ["present", "absent"]}})
INFO = schema("a.b.file_info", {"filter": {"type": "str"}})
NESTED = schema("a.b.thing", {
    "rules": {"type": "list", "elements": "dict", "required": True, "suboptions": {
        "port": {"type": "int", "required": True},
        "proto": {"type": "str", "choices": ["tcp", "udp"], "aliases": ["protocol"]}}},
    "target": {"type": "dict", "suboptions": {"host": {"type": "str", "required": True},
                                              "src": {"type": "str"}}},
    "name": {"type": "str"}})


def reference_top(logits):
    return int(np.lexsort((np.arange(len(logits)), -logits))[0])


class TopToken(unittest.TestCase):
    def test_matches_the_full_ordering_on_random_scores(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            logits = rng.normal(0, 3, 500).astype(np.float32)
            self.assertEqual(top_token(logits), reference_top(logits.astype(np.float64)))

    def test_ties_go_to_the_lower_id(self):
        logits = np.zeros(50)
        logits[[7, 3, 40]] = 5.0
        self.assertEqual(top_token(logits), 3)
        self.assertEqual(top_token(np.zeros(10)), 0)

    def test_infinities_and_nan(self):
        logits = np.array([1.0, np.inf, 2.0, np.inf])
        self.assertEqual((top_token(logits), reference_top(logits)), (1, 1))
        with_nan = np.array([np.nan, 3.0, 9.0, np.nan])
        self.assertEqual((top_token(with_nan), reference_top(with_nan)), (2, 2))
        only_nan = np.full(4, np.nan)
        self.assertEqual(top_token(only_nan), reference_top(only_nan))


def reference_prefix(state, text):
    """The definition before caching: is text the start of a spelling that may be written now?"""
    return any(name.startswith(text) for name in grammar._compute_key_choices(state))


class KeyCache(unittest.TestCase):
    def walk(self, schemas, text):
        state = grammar.start(build_templates(schemas), SHAPE)
        for char in text:
            state = grammar.feed(state, char)
            self.assertIsNotNone(state, f"grammar rejected {char!r}")
            yield state

    def check(self, state):
        if state.phase not in ("key", "line", "dash") or not state.frames:
            return 0
        cached = grammar._key_choices(state)
        self.assertEqual(cached, grammar._compute_key_choices(state))
        probes = {""} | {name[:i] for name in cached for i in range(1, len(name) + 1)} | {"zz", "pa", "stat", "a b"}
        for text in probes:
            if text:
                self.assertEqual(text in grammar._key_entry(state)[1], reference_prefix(state, text), text)
        return 1

    def test_cache_matches_recomputation_along_a_nested_output(self):
        text = (" " * SHAPE.task_indent + "a.b.thing:\n  rules:\n  - port: 1\n    proto: tcp\n  - protocol: udp\n"
                "    port: 2\n  target:\n    src: s\n    host: h\n  name: n\nwhen: ok\n")
        checked = sum(self.check(state) for state in self.walk([NESTED], text))
        self.assertGreater(checked, 20)

    def test_different_templates_do_not_share_an_entry(self):
        def choices_after_module(first_key_char, spelling):
            text = " " * SHAPE.task_indent + spelling + ":\n  " + first_key_char
            last = None
            for last in self.walk([FILE, INFO], text):
                pass
            return set(grammar._key_choices(last))
        self.assertEqual(choices_after_module("p", "a.b.file"), {"path", "state"})
        self.assertEqual(choices_after_module("f", "a.b.file_info"), {"filter"})
        self.assertEqual(choices_after_module("p", "a.b.file"), {"path", "state"})

    def test_clearing_the_cache_changes_nothing(self):
        text = " " * SHAPE.task_indent + "a.b.thing:\n  rules:\n  - port: 1\n  "
        states = list(self.walk([NESTED], text))
        before = [dict(grammar._key_choices(s)) for s in states if s.phase in ("key", "line")]
        grammar._KEY_CACHE.clear()
        after = [dict(grammar._key_choices(s)) for s in states if s.phase in ("key", "line")]
        self.assertEqual(before, after)

    def test_forced_mode_narrows_keys_and_is_not_confused_with_normal_mode(self):
        from dataclasses import replace
        text = " " * SHAPE.task_indent + "a.b.thing:\n  n"
        state = list(self.walk([NESTED], text))[-1]
        normal = set(grammar._key_choices(state))
        forced = set(grammar._key_choices(replace(state, force=True)))
        self.assertIn("name", normal)
        self.assertEqual(forced, {"rules"})
        self.assertEqual(set(grammar._key_choices(state)), normal)


if __name__ == "__main__":
    unittest.main()
