"""Hand-made cases for the paper metrics. No model, no frozen data, no module documents."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from evaluation import score_paper_metrics as pm
from pipeline.ansible_schema import load_schema
from scripts import fetch_lint_schema as fetcher
from scripts.freeze_data import Modules

HAS_JSONSCHEMA = importlib.util.find_spec("jsonschema") is not None
RECORD = json.loads(pm.SCHEMA_SOURCE.read_text(encoding="utf-8"))
HAS_SCHEMA = (pm.SCHEMA_DIR / RECORD["file"]).is_file()
NO_SCHEMA = "pinned lint schema absent; run: python -B -m scripts.fetch_lint_schema"
B = "ansible.builtin."


def option(kind="str", **extra):
    return {"type": kind, **extra}


DOCS = {
    B + "command": {"free_form": {}, "cmd": option(), "chdir": option(), "creates": option()},
    B + "shell": {"free_form": {}, "cmd": option(), "chdir": option()},
    B + "copy": {"src": option(), "dest": option(required=True), "mode": option("raw")},
    B + "template": {"src": option(), "dest": option(), "mode": option("raw")},
    B + "apt": {"name": option("list", aliases=["pkg"]), "state": option()},
    B + "dnf": {"name": option("list"), "state": option()},
    B + "debug": {"msg": option()},
    "acme.net.widget": {"spec": option("dict"), "ports": option("list", elements="int")},
    "acme.net.gadget": {"name": option()},
    "other.lib.gadget": {"name": option()},
}


class Catalog:
    def __init__(self):
        self.modules = list(DOCS)

    def schema(self, module):
        return load_schema({"module": module, "options": DOCS[module]}, module)


CATALOG = Catalog()
MODULES = Modules(DOCS)


def example(module, output):
    return {"id": "x", "gold_module": module, "record_module": module, "output": output, "query": "q"}


def aware(gold_module, gold, generated, partial=0.5):
    return pm.ansible_aware(pm.parse_task(generated), example(gold_module, gold), CATALOG, MODULES, partial)


COPY = "ansible.builtin.copy:\n  src: a\n  dest: b\n"


class AnsibleAwareTest(unittest.TestCase):
    def check(self, value, gold_module, gold, generated, **kwargs):
        self.assertAlmostEqual(aware(gold_module, gold, generated, **kwargs), value, places=9)

    def test_identical_reordered_short_and_named(self):
        self.check(1, B + "copy", COPY, COPY)
        self.check(1, B + "copy", COPY, "name: anything\ncopy:\n  dest: b\n  src: a\n")

    def test_missing_key_is_zero_and_extra_key_is_free(self):
        # arguments: src scores 1, dest 0 -> value 0.5; module pair (1 + 0.5) / 2
        self.check(0.75, B + "copy", COPY, "copy:\n  src: a\n")
        self.check(1, B + "copy", COPY, "copy:\n  src: a\n  dest: b\n  mode: '0644'\nbecome: true\n")

    def test_wrong_value_keeps_the_key_half(self):
        # arguments (1 + 0.5) / 2 = 0.75; pair (1 + 0.75) / 2
        self.check(0.875, B + "copy", COPY, "copy:\n  src: a\n  dest: z\n")

    def test_wrong_or_missing_module(self):
        self.check(0, B + "copy", COPY, "debug:\n  msg: a\n")
        self.check(0, B + "copy", COPY, "name: only a name\n")
        self.check(0, B + "copy", COPY, "- [unclosed\n")

    def test_task_keywords_are_pairs_of_their_own(self):
        gold = COPY + "register: out\n"
        self.check(0.5, B + "copy", gold, COPY)
        self.check(1, B + "copy", gold, gold)
        self.check(0.75, B + "copy", gold, COPY + "register: other\n")

    def test_near_equivalent_modules(self):
        template = "template:\n  src: a\n  dest: b\n"
        self.check(0.5, B + "copy", COPY, template)
        self.check(0.2, B + "copy", COPY, template, partial=0.2)
        self.check(0, B + "copy", COPY, template, partial=0)
        self.check(1, B + "copy", COPY, template, partial=1)
        self.check(0.5, B + "apt", "apt:\n  name: [x]\n", "dnf:\n  name: [x]\n")
        self.check(0.5, B + "command", "command: ls -l\n", "shell: ls -l\n")
        self.check(1, B + "copy", COPY, template + "copy:\n  src: a\n  dest: b\n")  # the exact one wins

    def test_key_value_strings(self):
        self.check(1, B + "copy", COPY, "copy: src=a dest=b\n")
        self.check(1, B + "copy", "copy: src=a dest='{{ d }}'\n", "copy:\n  src: a\n  dest: '{{d}}'\n")
        self.check(0.5, B + "copy", COPY, "copy: just some words\n")

    def test_free_form_command_against_mapping(self):
        gold = "command: ls -l chdir=/tmp\n"
        self.check(1, B + "command", gold, "command:\n  cmd: ls -l\n  chdir: /tmp\n")
        self.check(1, B + "command", gold, "command: ls -l\nargs:\n  chdir: /tmp\n")
        self.check(1, B + "command", "command: make A=1\n", "command:\n  _raw_params: make A=1\n")  # not a parameter
        self.check(0.75, B + "command", gold, "command: ls -l\n")

    def test_nested_dicts_and_lists(self):
        gold = "acme.net.widget:\n  spec:\n    a: 1\n    b: {c: x}\n  ports: [80, 443]\n"
        self.check(1, "acme.net.widget", gold, gold)
        # spec: a right (1), b holds nothing right -> (1 + 0)/2; spec value 0.75, pair 0.875.
        # ports: second missing -> 0.5, pair 0.75. arguments 0.8125; module pair 0.90625.
        self.check(0.90625, "acme.net.widget", gold,
                   "acme.net.widget:\n  spec:\n    a: 1\n    b: {d: x}\n  ports: [80]\n")
        self.check(1, "acme.net.widget", "acme.net.widget:\n  ports: [80]\n", "acme.net.widget:\n  ports: 80\n")

    def test_list_alignment_is_by_position(self):
        self.assertEqual(pm.compare([1, 2], [2, 1]), 0)
        self.assertEqual(pm.compare([1, 2], [1, 2, 3]), 1)
        self.assertEqual(pm.compare([{"a": 1}], [{"a": 2}]), 0.5)
        self.assertEqual(pm.compare("yes", True), 1)

    def test_alias_and_ambiguous_short_name(self):
        self.check(1, B + "apt", "apt:\n  name: x\n", "apt:\n  pkg: x\n")
        self.check(1, "acme.net.gadget", "gadget:\n  name: x\n", "gadget:\n  name: x\n")
        self.check(0, "acme.net.gadget", "acme.net.gadget:\n  name: x\n", "gadget:\n  name: x\n")


class KeyF1Test(unittest.TestCase):
    def test_ungated_ignores_the_module_but_not_the_keys(self):
        gold = example(B + "copy", COPY)
        value = lambda text: pm.key_f1_ungated(pm.parse_task(text), gold, CATALOG, MODULES)
        self.assertEqual(value("template:\n  src: z\n  dest: z\n"), 1)
        self.assertAlmostEqual(value("copy:\n  src: a\n"), 2 / 3)
        self.assertAlmostEqual(value("copy:\n  src: a\n  dest: b\n  mode: x\n"), 0.8)
        self.assertEqual(value("name: nothing\n"), 0)


class KeyCountTest(unittest.TestCase):
    def count(self, gold_module, gold, text):
        counts = pm.key_counts(pm.parse_task(text), example(gold_module, gold), CATALOG, MODULES)
        return tuple(counts[k] for k in ("generated_keys", "invented_keys", "extra_keys"))

    def test_invented_and_extra_keys(self):
        self.assertEqual(self.count(B + "copy", COPY, "copy:\n  src: a\n  mode: x\n  bogus: 1\n"), (3, 1, 2))
        self.assertEqual(self.count(B + "apt", "apt:\n  name: x\n", "apt:\n  pkg: x\n"), (1, 0, 0))  # alias
        self.assertEqual(self.count(B + "copy", COPY, "debug:\n  msg: a\n"), (1, 0, 1))  # the module written

    def test_command_text_is_not_a_key(self):
        self.assertEqual(self.count(B + "command", "command: ls\n", "command: rm -rf x chdir=/t\n"), (1, 0, 1))
        self.assertEqual(self.count(B + "command", "command: ls\n", "command:\n  cmd: ls\n  zz: 1\n"), (2, 1, 1))

    def test_nothing_to_measure(self):
        for text in ("- [unclosed\n", "name: only\n"):
            self.assertEqual(self.count(B + "copy", COPY, text), (None, None, None))


class SchemaTest(unittest.TestCase):
    @unittest.skipUnless(HAS_SCHEMA, NO_SCHEMA)
    def test_pinned_copy_is_unchanged(self):
        record, schema = pm.schema_record()
        self.assertEqual(len(record["commit"]), 40)
        self.assertIn("task", schema["$defs"])

    def test_changed_copy_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "s.json").write_text("{}", encoding="utf-8")
            source = Path(directory) / "source.json"
            source.write_text(json.dumps({"file": "s.json", "sha256_lf": "0" * 64}), encoding="utf-8")
            with self.assertRaises(ValueError):
                pm.schema_record(source)

    def test_missing_copy_names_the_fetch_script(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.json"
            source.write_text(json.dumps({"file": "cache/s.json", "sha256_lf": "0" * 64}), encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "scripts.fetch_lint_schema"):
                pm.schema_record(source)

    def test_fetch_keeps_only_the_recorded_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.json"
            record = {"file": "cache/s.json", "url": "u", "sha256_lf": hashlib.sha256(b"{}\n").hexdigest()}
            source.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                fetcher.fetch(source, lambda url: b"other")
            self.assertFalse((Path(directory) / "cache").exists())
            target = fetcher.fetch(source, lambda url: b"{}\n")
            self.assertEqual(fetcher.fetch(source, lambda url: self.fail("downloaded again")), target)
            target.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                fetcher.fetch(source, lambda url: b"{}\n")
            self.assertEqual(target.read_bytes(), b"changed")

    @unittest.skipUnless(HAS_SCHEMA, NO_SCHEMA)
    @unittest.skipUnless(HAS_JSONSCHEMA, "jsonschema is not installed here")
    def test_structure_only(self):
        validator = pm.lint_validator()
        good = lambda text: pm.schema_correct(pm.parse_task(text), validator)
        self.assertTrue(good("name: n\ncopy:\n  src: a\nbecome: true\n"))
        self.assertTrue(good("name: n\nno.such.module:\n  nonsense: 1\n"))  # arguments are not checked
        self.assertFalse(good("name: n\ncopy: {}\nhosts: all\n"))
        self.assertFalse(good("name: n\ncopy: {}\nbecome: [1]\n"))
        self.assertFalse(good("- [unclosed\n"))

    @unittest.skipUnless(HAS_SCHEMA, NO_SCHEMA)
    @unittest.skipUnless(HAS_JSONSCHEMA, "jsonschema is not installed here")
    def test_record_and_sanity(self):
        validator = pm.lint_validator()
        gold = [example(B + "copy", COPY), example(B + "command", "command: ls\n")]
        record = {"id": "x", "arm": "doccgen", "status": "complete", "output": "name: n\n" + COPY}
        row = pm.paper_score(record, gold[0], CATALOG, MODULES, validator)
        self.assertEqual((row["ansible_aware"], row["schema_correct"], row["average_correctness"], row["key_f1"]),
                         (1, True, 1, 1))
        crashed = pm.paper_score(dict(record, status="exception"), gold[0], CATALOG, MODULES, validator)
        self.assertEqual([crashed[k] for k in pm.CONTINUOUS], [0] * len(pm.CONTINUOUS))

        result = pm.sanity(gold, CATALOG, MODULES, validator, 0.5)
        self.assertEqual(result["gold_vs_gold_ansible_aware_is_1"], 2)
        self.assertEqual(result["values_outside_0_1"], 0)
        for kind, tally in result["corruptions"].items():
            self.assertEqual(tally["ansible_aware_not_lower"], 0, kind)
        self.assertEqual(result["corruptions"]["drop_key"]["applicable"], 1)
        self.assertEqual(result["corruptions"]["change_value"]["key_f1_lower"], 0)
        empty = pm.paper_score(dict(record, status="exception", output=""), gold[0], CATALOG, MODULES, validator)
        summary = pm.summarise([row, empty])
        self.assertEqual(summary["ansible_aware"]["mean"], 50)
        self.assertEqual(summary["key_f1_given_module_correct"]["tasks"], 1)


class ReportTest(unittest.TestCase):
    def test_comparisons_are_paired_and_holm_adjusted(self):
        meta = {"task_ids": ["1", "2", "3", "4"], "model": {"revision": "r"}, "machine": {"hostname": "h"}}
        rows = lambda value: (meta, {i: {"ansible_aware": value} for i in meta["task_ids"]})
        families = {"a": (pm.A_VS_B, "ansible_aware", None), "ir": (pm.B_VS_IR, "ansible_aware", None)}
        result = pm.comparisons({"raw": rows(0.0), "b1_k1": rows(1.0), "ir_k1": rows(0.5)}, families)
        first = result["a"][0]
        self.assertEqual((first["difference_points"], first["other"], first["b"]), (100.0, "raw", "b1_k1"))
        self.assertEqual(result["ir"][0]["difference_points"], 50.0)
        self.assertGreaterEqual(first["holm_p"], first["p"])
        other = (dict(meta, machine={"hostname": "elsewhere"}), rows(0.0)[1])
        with self.assertRaises(SystemExit):
            pm.comparisons({"raw": other, "b1_k1": rows(1.0)}, families)

    def test_conditions_keep_only_the_shared_correct_module(self):
        meta = {"task_ids": ["1", "2", "3"], "model": {}, "machine": {}}
        row = lambda selected, parsed, value: {"gold_module": "g", "selected_module": selected,
                                               "module_correct": parsed, "key_f1": value}
        b = {"1": row("g", True, 1.0), "2": row("g", True, 1.0), "3": row("other", False, 0.0)}
        ir = {"1": row("g", True, 0.5), "2": row("g", False, 0.0), "3": row("other", False, 0.0)}
        families = {"selected": (pm.B_VS_IR, "key_f1", pm.same_correct_module),
                    "parsed": (pm.B_VS_IR, "key_f1", pm.both_parsed_correct)}
        result = pm.comparisons({"b1_k1": (meta, b), "ir_k1": (meta, ir)}, families)
        self.assertEqual((result["selected"][0]["tasks"], result["selected"][0]["difference_points"]), (2, 75.0))
        self.assertEqual((result["parsed"][0]["tasks"], result["parsed"][0]["difference_points"]), (1, 50.0))

    def test_existing_files_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper_summary.json"
            path.write_text("old", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                pm.write_new(path, "new")
            with self.assertRaises(SystemExit):
                pm.main(["--docs-root", directory, "--out", directory + "/out", "--runs", directory])
            self.assertEqual(path.read_text(encoding="utf-8"), "old")


if __name__ == "__main__":
    unittest.main()
