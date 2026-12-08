import json
import unittest
from pathlib import Path

import yaml

from pipeline.ansible_schema import load_schema, lookup
from pipeline.ansible_validate import validate
from pipeline.templates import build_templates, layout, short_name_counts

FIXTURES = Path(__file__).parent / "fixtures" / "schema"


def real(name):
    return load_schema(json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8")))


def synthetic(options, module="a.b.thing"):
    return load_schema({"module": module, "collection": "a.b", "options": options})


NESTED = {"rules": {"type": "list", "elements": "dict", "required": True, "suboptions": {
    "port": {"type": "int", "required": True},
    "proto": {"type": "str", "choices": ["tcp", "udp"], "aliases": ["protocol"]},
    "target": {"type": "dict", "suboptions": {"host": {"type": "str", "required": True}}}}}}


def codes(schema, text, spelling=None):
    return sorted(validate(schema, yaml.safe_load(text), spelling or schema.module))


class RealDocuments(unittest.TestCase):
    def test_copy_required_types_aliases(self):
        schema = real("ansible.builtin.copy")
        self.assertEqual([n for n, o in schema.options.items() if o.required], ["dest"])
        self.assertEqual((schema.options["dest"].type, schema.options["mode"].type), ("path", "raw"))
        self.assertEqual(lookup(schema.options)["attr"].name, "attributes")

    def test_autoscaling_nested_choices_and_aliases(self):
        schema = real("amazon.aws.autoscaling_group")
        self.assertEqual(schema.options["state"].choices, ("present", "absent"))
        self.assertIn("launch_template_name", schema.options["launch_template"].children)
        self.assertEqual(lookup(schema.options)["aws_region"].name, "region")

    def test_open_dictionary_accepts_any_key(self):
        schema = real("community.general.make")
        self.assertIsNone(schema.options["params"].children)
        self.assertEqual(codes(schema, "community.general.make:\n  chdir: /x\n  params:\n    ANY: 4\n"), [])

    def test_free_form_command(self):
        schema = real("ansible.builtin.command")
        self.assertTrue(schema.free_form)
        self.assertNotIn("free_form", schema.options)
        self.assertEqual(codes(schema, "command: ls\nargs:\n  chdir: /tmp\nregister: out\n", "command"), [])
        self.assertEqual(codes(schema, "command:\n  cmd: ls\n", "command"), [])

    def test_required_free_form_and_any_key_modules(self):
        meta = real("ansible.builtin.meta")
        self.assertEqual(codes(meta, "meta:\n", "meta"), [("missing_required", "free_form")])
        self.assertEqual(codes(meta, "meta: flush_handlers\n", "meta"), [])
        facts = real("ansible.builtin.set_fact")
        self.assertTrue(facts.any_keys)
        self.assertNotIn("key_value", facts.options)
        self.assertEqual(codes(facts, "set_fact:\n  anything: 1\n", "set_fact"), [])


class Validation(unittest.TestCase):
    def test_every_list_item_has_its_own_obligations(self):
        schema = synthetic(NESTED)
        self.assertEqual(codes(schema, "a.b.thing:\n  rules:\n  - port: 1\n    proto: tcp\n"
                                       "  - port: '2'\n    target: {host: h}\n"), [])
        self.assertEqual(codes(schema, "a.b.thing:\n  rules:\n  - port: 1\n  - proto: icmp\n    target: {}\n"),
                         [("bad_choice", "rules[1].proto"), ("missing_required", "rules[1].port"),
                          ("missing_required", "rules[1].target.host")])

    def test_alias_conflict_unknown_and_missing(self):
        schema = synthetic(NESTED)
        self.assertEqual(codes(schema, "a.b.thing:\n  rules:\n  - {port: 1, proto: tcp, protocol: udp}\n"),
                         [("alias_conflict", "rules[0].proto")])
        self.assertEqual(codes(schema, "a.b.thing:\n  nope: 1\n"),
                         [("missing_required", "rules"), ("unknown_option", "nope")])

    def test_types_templates_and_booleans(self):
        schema = synthetic({"on": {"type": "bool"}, "n": {"type": "int"}, "f": {"type": "bool", "choices": [True]}})
        self.assertEqual(codes(schema, "a.b.thing:\n  'on': 'yes'\n  n: '{{ count }}'\n  f: 'yes'\n"), [])
        self.assertEqual(codes(schema, "a.b.thing:\n  n: true\n"), [("wrong_type", "n")])

    def test_task_keywords_after_arguments(self):
        schema = synthetic({})
        self.assertEqual(codes(schema, "a.b.thing:\nwhen: x\nregister: r\nwith_items: [1]\n"), [])
        self.assertEqual(codes(schema, "a.b.thing:\nbecome: maybe\nstate: present\n"),
                         [("bad_keyword_type", "become"), ("unknown_task_keyword", "state")])

    def test_prose_choices_are_not_enforced(self):
        schema = synthetic({"op": {"type": "str", "choices": ["C(equals) or C(=)"]}})
        self.assertEqual(schema.options["op"].choices, ())
        self.assertTrue(any("prose" in note for note in schema.notes))

    def test_alias_document_keeps_requested_identity(self):
        schema = load_schema({"module": "new", "collection": "a.b"}, "a.b.old")
        self.assertEqual(schema.module, "a.b.old")
        self.assertIn("document declares a.b.new", schema.notes)


class Templates(unittest.TestCase):
    def test_spellings_keep_candidates_distinct(self):
        schemas = [synthetic({}, "x.one.file"), synthetic({}, "x.two.file"), synthetic({}, "x.one.file_info")]
        templates = build_templates(schemas)
        self.assertEqual([t.spelling for t in templates],
                         ["x.one.file", "x.two.file", "x.one.file_info", "file_info"])
        shorts = short_name_counts(["x.one.file_info", "y.z.file_info"])
        self.assertEqual([t.spelling for t in build_templates(schemas[2:], shorts)], ["x.one.file_info"])
        with self.assertRaises(ValueError):
            build_templates([schemas[0], schemas[0]])

    def test_prompt_forms_and_indentation(self):
        template = build_templates([synthetic({})])[0]
        for as_list, indent in ((False, 0), (True, 2)):
            shape = layout("Copy a file: now", as_list)
            self.assertEqual((shape.task_indent, shape.argument_indent), (indent, indent + 2))
            parsed = yaml.safe_load(shape.prompt + template.static_text(shape) + "\n")
            parsed = parsed[0] if as_list else parsed
            self.assertEqual(parsed, {"name": "Copy a file: now", "a.b.thing": None})


if __name__ == "__main__":
    unittest.main()
