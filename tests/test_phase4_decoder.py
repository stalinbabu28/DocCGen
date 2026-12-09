import unittest

import yaml

from pipeline import yaml_state as grammar
from pipeline.ansible_schema import load_schema
from pipeline.ansible_validate import validate
from pipeline.constrained_decoder import NEG_INF, Decoder, closest, mask
from pipeline.templates import build_templates, layout
from scripted_model import Fixed, Random, Script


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

SHAPE = layout("do it")


def decode(schemas, wish=None, model=None, shape=SHAPE, budget=400):
    if model is None and wish.startswith("\n") and len(schemas) == 1:
        wish = " " * shape.task_indent + schemas[0].module + ":" + wish  # the static line is copied
    model = model or Script(shape.prompt, wish)
    return Decoder(model, budget).run(build_templates(schemas), shape), model


def parsed(result):
    value = yaml.safe_load(result.text)
    return value[0] if isinstance(value, list) else value


class Selection(unittest.TestCase):
    def test_lower_ranked_candidate_wins(self):
        result, _ = decode([FILE, INFO], "a.b.file_info:\n  filter: x\n")
        self.assertEqual((result.status, result.module), ("complete", "a.b.file_info"))
        self.assertEqual(parsed(result)["a.b.file_info"], {"filter": "x"})

    def test_prefix_name_can_still_win_and_binds_only_its_schema(self):
        result, _ = decode([INFO, FILE], "a.b.file:\n  filter: x\n")
        self.assertEqual(result.module, "a.b.file")
        self.assertNotIn("filter", parsed(result)["a.b.file"])
        self.assertIn("path", parsed(result)["a.b.file"])

    def test_survivors_are_pruned_token_by_token(self):
        result, _ = decode([FILE, INFO], "file_info:\n  filter: x\n")
        pruned = [e["surviving"] for e in result.trace if "surviving" in e]
        self.assertEqual(pruned[-1], ["file_info"])

    def test_unretrieved_module_cannot_be_written(self):
        result, _ = decode([FILE, INFO], "a.b.thing:\n  path: p\n")
        self.assertIn(result.module, ("a.b.file", "a.b.file_info"))


class Masking(unittest.TestCase):
    def test_mask_keeps_allowed_scores_and_removes_others(self):
        self.assertEqual(mask([9.0, 1.0, 2.0], [1, 2]), [NEG_INF, 1.0, 2.0])

    def test_illegal_highest_logit_never_wins(self):
        # At every step the favourite token is illegal and the runner-up is legal.
        steps = {"a.b.file:": ["x", "\n"], "a.b.file:\n": [" "], "a.b.file:\n ": [" "],
                 "a.b.file:\n  ": ["src", "state"], "a.b.file:\n  state": ["x", ": "],
                 "a.b.file:\n  state: ": ["udp", "absent"], "a.b.file:\n  state: absent": ["x", "\n"]}
        model = Fixed(SHAPE.prompt, lambda written: steps.get(written, ["<eos>"]))
        result, _ = decode([FILE], model=model, budget=40)
        self.assertTrue(result.generated.startswith("a.b.file:\n  state: absent\n"), result.generated)
        masked = [e["text"] for e in result.trace if "masked_choice" in e]
        self.assertEqual(masked[masked.index("\n"):][:4], ["\n", "state", ": ", "absent"])

    def test_duplicate_keys_and_aliases_are_blocked(self):
        state = grammar.start(build_templates([NESTED]), SHAPE)
        state = grammar.advance(state, "a.b.thing:\n  rules:\n  - port: 1\n    proto: tcp\n")
        for repeat in ("    port:", "    proto:", "    protocol:", "  name: a\n  name:", "  rules:"):
            self.assertIsNone(grammar.advance(state, repeat), repeat)
        self.assertIsNotNone(grammar.advance(state, "  - port: 2\n    protocol: udp\n"))
        self.assertIsNone(grammar.advance(state, '  - "{{'))  # an item cannot skip its required keys


class FreeValuesAndNesting(unittest.TestCase):
    def test_unseen_value_passes_unchanged(self):
        result, _ = decode([FILE], "\n  path: /srv/Zq 7_x.conf\n")
        self.assertEqual(parsed(result)["a.b.file"], {"path": "/srv/Zq 7_x.conf"})

    def test_quoted_colon_and_jinja_do_not_open_keys(self):
        result, _ = decode([FILE], '\n  path: "a: b # {{ c }}"\nregister: out\n')
        self.assertEqual(parsed(result)["a.b.file"], {"path": "a: b # {{ c }}"})
        self.assertEqual(parsed(result)["register"], "out")

    def test_nested_list_of_maps_dict_and_dedent(self):
        wish = ("\n  rules:\n  - port: 1\n    proto: tcp\n  - protocol: udp\n    port: 2\n"
                "  target:\n    src: s\n    host: h\n  name: n\nwhen: ok\n")
        result, _ = decode([NESTED], wish)
        self.assertEqual(result.generated, "a.b.thing:" + wish)
        self.assertEqual(validate(NESTED, parsed(result), "a.b.thing"), [])

    def test_list_form_prompt(self):
        shape = layout("do it", as_list=True)
        result, _ = decode([FILE], "a.b.file:\n    path: p\n  register: r\n", shape=shape)
        self.assertEqual(result.status, "complete")
        self.assertEqual(parsed(result), {"name": "do it", "a.b.file": {"path": "p"}, "register": "r"})

    def test_token_spanning_newline_and_indent(self):
        result, _ = decode([NESTED], "\n  target:\n    host: h\n    src: s\n  rules:\n  - port: 1\n")
        self.assertTrue(any(e["text"] == "\n    " for e in result.trace if e["kind"] == "token"))
        self.assertEqual(result.status, "complete")


class ValueForms(unittest.TestCase):
    SCHEMA = schema("a.b.v", {"flag": {"type": "bool"}, "count": {"type": "int"},
                              "mode": {"type": "str", "choices": ["on_it"]},
                              "names": {"type": "list", "elements": "str"},
                              "records": {"type": "list"}, "raw": {}})

    def accepts(self, body):
        state = grammar.start(build_templates([self.SCHEMA]), SHAPE)
        state = grammar.advance(state, "a.b.v:\n" + body)
        return state is not None and grammar.can_end(state)

    def test_templated_scalars_and_single_item_lists(self):
        for body in ("  flag: '{{ x }}'\n", '  count: "{{ n }}"\n', "  names: foo\n", "  raw: {}\n"):
            self.assertTrue(self.accepts(body), body)
        for body in ("  flag: maybe\n", "  count: x\n", "  mode: '{{ x }}'\n"):
            self.assertFalse(self.accepts(body), body)

    def test_quoted_numbers_and_untyped_lists_of_mappings(self):
        for body in ("  count: '15'\n", '  flag: "true"\n', "  raw:\n  - type: a\n    more:\n    - x: 1\n"):
            self.assertTrue(self.accepts(body), body)
        for body in ("  count: '1x'\n", "  flag: 'maybe'\n"):
            self.assertFalse(self.accepts(body), body)

    def test_no_number_prefix_is_a_trap(self):
        from pipeline.yaml_state import Spec, match
        for kind in ("int", "float"):
            for text in ("07", "-07", "'07", "'07'", "00"):
                self.assertFalse(match(Spec(kind), text)[0], (kind, text))
            for text in ("-", "'", "'1", "0"):
                self.assertTrue(match(Spec(kind), text)[0], (kind, text))

    def test_undocumented_list_items_may_be_mappings_or_scalars(self):
        self.assertTrue(self.accepts("  records:\n  - Name: a b\n    Other: 2\n  - plain:text\n"))
        self.assertTrue(self.accepts("  records:\n  - key:\n      nested: 1\n"))
        self.assertFalse(self.accepts("  records:\n  - Name: a\n    Name: b\n"))


class RequiredAndEnd(unittest.TestCase):
    def test_early_eos_forces_required_field(self):
        result, model = decode([FILE], "\n  state: present\n")
        self.assertEqual(result.status, "complete")
        self.assertIn("path", parsed(result)["a.b.file"])
        self.assertTrue(any(e.get("reason") == "required_fields_missing" for e in result.trace))

    def test_required_child_forced_at_end_of_sequence(self):
        result, _ = decode([NESTED], "\n  rules:\n  - port: 1\n  target:\n    src: s\n")
        self.assertEqual(result.status, "complete")
        self.assertIn("host", parsed(result)["a.b.thing"]["target"])
        self.assertEqual(validate(NESTED, parsed(result), "a.b.thing"), [])

    def test_dedent_cannot_close_a_scope_missing_a_required_child(self):
        result, _ = decode([NESTED], "\n  target:\n    src: s\n  rules:\n  - port: 1\n", budget=80)
        rewind = next(e for e in result.trace if e["kind"] == "rewind")
        self.assertEqual((rewind["reason"], rewind["column"]), ("invalid_indentation", 4))
        self.assertIn("    src: s\n    host:", result.generated)

    def test_optional_fields_may_be_omitted(self):
        result, _ = decode([INFO], "\n")
        self.assertEqual((result.status, parsed(result)["a.b.file_info"]), ("complete", None))

    def test_budget_exhaustion_is_not_success(self):
        result, _ = decode([FILE], "\n  path: " + "x" * 50, budget=10)
        self.assertEqual(result.status, "budget_exhausted")

    def test_dead_end_is_reported(self):
        model = Script(SHAPE.prompt, "zzz")
        model.vocabulary = ["q", "<eos>"]
        model.eos_id = 1
        model.scores = lambda ids: [1.0, 0.0]
        model.encode = lambda text: []
        self.assertEqual(Decoder(model).run(build_templates([FILE]), SHAPE).status, "dead_end")


class IndentationRepair(unittest.TestCase):
    def run_with_indent(self, bad):
        def choose(written):
            if written == "a.b.file:":
                return ["\n"]
            if written == "a.b.file:\n":
                return [bad] if isinstance(bad, str) else bad
            if written.endswith("\n" + bad):
                return ["p"]
            if written.endswith("  "):
                return ["p"]
            if written.endswith("\n  p"):
                return ["a"]
            for done, following in (("pa", "t"), ("pat", "h"), ("path", ": "), ("path: ", "x"), ("x", "\n")):
                if written.endswith(done):
                    return [following]
            return ["<eos>"]
        model = Fixed(SHAPE.prompt, choose)
        return decode([FILE], model=model)[0], model

    def test_invalid_indentation_rewinds_resets_and_inserts_closest(self):
        result, model = self.run_with_indent(" ")
        rewind = next(e for e in result.trace if e.get("reason") == "invalid_indentation")
        self.assertEqual((rewind["removed"], rewind["column"]), (" ", 2))
        self.assertGreaterEqual(model.resets, 2)  # once at the start, once after the rewind
        self.assertEqual((result.status, parsed(result)["a.b.file"]), ("complete", {"path": "x"}))

    def test_over_indentation_comes_back(self):
        result, _ = self.run_with_indent("    ")
        self.assertEqual(next(e for e in result.trace if e["kind"] == "rewind")["column"], 2)
        self.assertEqual(result.status, "complete")

    def test_closest_prefers_deeper_on_tie(self):
        self.assertEqual((closest((0, 2), 1), closest((0, 4), 1), closest((2, 4), 9)), (2, 0, 4))


class Soundness(unittest.TestCase):
    """Whatever the scores, a complete result parses and satisfies its schema."""

    def test_random_scores(self):
        schemas = [FILE, INFO, NESTED, schema("a.b.open", {"data": {"type": "dict", "required": True},
                                                          "items": {"type": "list", "elements": "int"},
                                                          "any": {}, "on": {"type": "bool"}})]
        complete = 0
        for seed in range(300):
            shape = layout("t", as_list=seed % 2 == 0)
            chosen = [schemas[seed % 4], schemas[(seed + 1) % 4]]
            result = Decoder(Random(seed, eos_bias=0.3), 250).run(build_templates(chosen), shape)
            self.assertNotIn(result.status, ("dead_end",), result.text)
            if result.status != "complete":
                continue
            complete += 1
            found = validate(next(s for s in chosen if s.module == result.module), parsed(result), result.spelling)
            self.assertEqual(found, [], f"seed {seed}\n{result.text}")
        self.assertGreater(complete, 50)

    def test_allowed_set_matches_character_prefix_test(self):
        state = grammar.start(build_templates([FILE, INFO]), SHAPE)
        tree = grammar.trie(["a.b.", "a.b.file", ":", "file_", "zzz", "f"])
        self.assertEqual(grammar.allowed_tokens(state, tree), [0, 1, 3, 5])


if __name__ == "__main__":
    unittest.main()
