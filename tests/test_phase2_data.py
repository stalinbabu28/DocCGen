import json
import tempfile
import unittest
from pathlib import Path

from evaluation import retrieval_eval
from scripts import check_splits, freeze_data

SETTINGS = dict(freeze_data.DEFAULTS, id_test=0.2, ood_test=0.2, valid=0.1)


def record(name, description, samples):
    return {"ansible_module": name, name: {"doc": {"short_description": description, "examples": "SECRET"}},
            "ft_samples": [{"q": f"name: {q}", "o": o, "c": c} for q, o, c in samples]}


def pool():
    rows = [record(f"acme.net.item{i}", f"Manage widget{i} resources",
                   [(f"set widget{i} case {j}", f"acme.net.item{i}:\n  size: {j}\n", "") for j in range(4)])
            for i in range(20)]
    rows.append(record("ansible.builtin.gather_facts", "Gather facts", []))
    return rows


class Phase2(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def freeze(self, rows, name="v"):
        source = self.root / f"{name}.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return freeze_data.freeze(source, self.root / name, SETTINGS)

    def test_gold_comes_from_output_not_record(self):
        modules = freeze_data.Modules(["a.b.one", "a.b.two"])
        self.assertEqual(modules.parse_task("a.b.two:\n  x: 1\nregister: r\n", "a.b.one")[0], "a.b.two")
        self.assertEqual(modules.parse_task("two: {}\n", "a.b.one")[0], "a.b.two")

    def test_play_is_not_the_gather_facts_module(self):
        modules = freeze_data.Modules(["ansible.builtin.gather_facts", "a.b.one"])
        with self.assertRaisesRegex(ValueError, "play_not_task"):
            modules.parse_task("hosts: all\ngather_facts: false\ntasks: []\n", "a.b.one")
        self.assertEqual(modules.parse_task("gather_facts:\n", "a.b.one")[0], "ansible.builtin.gather_facts")

    def test_rejections_are_named(self):
        modules = freeze_data.Modules(["a.b.one", "a.b.two"])
        for source, reason in (("a: [", "invalid_yaml"), ("a.b.gone: {}", "unknown_module"),
                               ("one: {}\ntwo: {}", "multiple_modules"), ("just text", "not_a_mapping")):
            with self.assertRaisesRegex(ValueError, reason):
                modules.parse_task(source, None)

    def test_clean_splits_pass_and_are_deterministic(self):
        first, second = self.freeze(pool(), "a"), self.freeze(pool(), "b")
        self.assertEqual(first["files"], second["files"])
        self.assertEqual(check_splits.check(self.root / "a")[0], [])
        for split in ("id", "ood"):
            self.assertGreater(first["splits"][split]["test"]["samples"], 0)
        self.assertNotIn("SECRET", (self.root / "a" / "corpus.jsonl").read_text(encoding="utf-8"))

    def test_existing_version_is_not_overwritten(self):
        self.freeze(pool())
        with self.assertRaises(FileExistsError):
            self.freeze(pool())

    def test_checker_detects_injected_leak_and_tampering(self):
        self.freeze(pool())
        path = self.root / "v" / "split_ood.jsonl"
        rows = check_splits.rows(path)
        next(r for r in rows if r["split"] == "test")["split"] = "train"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        failures = check_splits.check(self.root / "v")[0]
        self.assertTrue(any("hash mismatch" in f for f in failures))
        self.assertTrue(any("modules shared" in f for f in failures))
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            retrieval_eval.load(self.root / "v")

    def test_train_context_repeating_held_out_task_is_flagged(self):
        modules = freeze_data.Modules(["a.b.one"])
        held = {freeze_data.sha(freeze_data.canonical(["a.b.one", {"x": 1}]))[:20]}
        example = {"record_module": "a.b.one", "context": "\na.b.one:\n  x: 1\nname: earlier\n"}
        self.assertEqual(freeze_data.context_problem(example, modules, held, set()), "held_out_task")
        self.assertEqual(freeze_data.context_problem(example, modules, set(), {"a.b.one"}), "held_out_module")
        self.assertIsNone(freeze_data.context_problem(example, modules, set(), set()))

    def test_hits_count_misses_in_denominator(self):
        cases = [{"gold": "a", "retrieved": ["b", "a"]}, {"gold": "a", "retrieved": []}]
        result = retrieval_eval.hits(cases)
        self.assertEqual((result["hits@1"], result["hits@3"], result["queries"]), (0.0, 50.0, 2))

    def test_bm25_ranks_matching_description_first(self):
        index = retrieval_eval.Index([{"module": f"a.b.{w}", "text": f"manage {w} resources"}
                                      for w in ("cat", "dog", "owl")], retrieval_eval.plain_tokens)
        self.assertEqual(index.search("dog", 3), ["a.b.dog"])
        self.assertEqual(index.search("zebra", 3), [])


if __name__ == "__main__":
    unittest.main()
