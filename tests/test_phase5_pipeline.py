import json
import tempfile
import unittest
from pathlib import Path

from evaluation import run_experiment
from evaluation.score_generation import canonical_args, normalise, paired_difference, parse_task, summarise, wilson
from pipeline.model_adapter import Stats
from scripts import freeze_data
from scripted_model import Base, Random

SETTINGS = dict(freeze_data.DEFAULTS, id_test=0.2, ood_test=0.2, valid=0.2)
OPTIONS = {"size": {"type": "int", "required": True}, "mode": {"type": "str", "choices": ["fast", "slow"]}}


class StubAdapter(Base):
    """Stands in for a language model: backend=mock, inference=false."""

    def __init__(self, raw_text="a.b.item0:\n  size: 1\n"):
        super().__init__()
        self.stats, self.raw_text, self.context, self.calls = Stats(), raw_text, "", 0
        self.random = Random(7, eos_bias=0.3)
        self.loaded = None

    def chat_prefix(self, user):
        return "<chat>" + user

    def set_context(self, prefix):
        self.context = prefix
        self.reset()

    def encode(self, text):
        return super().encode(text)

    def scores(self, ids):
        self.stats.forward_passes += 1
        return self.random.scores(ids)

    def generate_free(self, prompt, limit):
        self.stats.forward_passes += 1
        return self.raw_text, [1] * 5, True

    def peak_vram_mib(self):
        return 0.0


def build(root):
    docs, rows = root / "docs", []
    docs.mkdir()
    for i in range(12):
        name = f"a.b.item{i}"
        doc = {"module": name, "collection": "a.b", "short_description": f"Manage widget{i}", "options": OPTIONS}
        (docs / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
        samples = [{"q": f"name: set widget{i} case {j}", "o": f"{name}:\n  size: {j}\n  mode: fast\nregister: r\n", "c": ""}
                   for j in range(4)]
        rows.append({"ansible_module": name, name: {"doc": {"short_description": f"Manage widget{i}",
                                                           "description": [f"Widget number {i}"]}},
                     "ft_samples": samples})
    source = root / "pool.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    freeze_data.freeze(source, root / "data", SETTINGS)
    return docs


def config(root, docs, **extra):
    base = {"model_path": str(root), "data_dir": str(root / "data"), "docs_root": str(docs), "n": 4,
            "split": "ood", "part": "valid", "seed": "t"}
    return run_experiment.DEFAULTS | base | extra


class Scoring(unittest.TestCase):
    def test_normalisation(self):
        self.assertEqual(normalise({"a": "Yes", "b": "{{x}}", "c": 1.0, "d": [True, "no"]}),
                         {"a": "true", "b": "{{ x }}", "c": "1", "d": ["true", "false"]})
        self.assertEqual(normalise({"b": 1, "a": 2}), normalise({"a": 2, "b": 1}))
        self.assertNotEqual(normalise(["a", "b"]), normalise(["b", "a"]))

    def test_confidence_and_paired_difference(self):
        low, high = wilson(50, 100)
        self.assertTrue(low < 50 < high)
        a = [{"id": i, "m": i % 2 == 0} for i in range(40)]
        b = [{"id": i, "m": True} for i in range(40)]
        result = paired_difference(a, b, "m")
        self.assertEqual((result["tasks"], result["mean_difference_points"]), (40, 50.0))
        self.assertGreater(result["bootstrap95"][0], 0)

    def test_parse_task(self):
        self.assertEqual(parse_task("- name: x\n  a.b.c: {}\n"), {"name": "x", "a.b.c": {}})
        self.assertIsNone(parse_task("a: [\n"))
        self.assertIsNone(parse_task("just text"))


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.docs = build(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def run_arm(self, name, **extra):
        return run_experiment.run(config(self.root, self.docs, **extra), self.root / name, StubAdapter(),
                                  log=lambda *_: None)

    def test_all_three_arms_write_complete_records(self):
        for arm, extra in (("raw", {}), ("doccgen", {"k": 3}), ("oracle", {})):
            summary = self.run_arm(arm, arm=arm, **extra)
            self.assertEqual(summary["tasks"], 4)
            if arm == "raw":  # the stub's text is valid YAML, so every output must count as valid
                self.assertEqual(summary["yaml_valid"]["count"], 4)
            self.assertGreaterEqual(summary["yaml_valid"]["wilson95"][0], 0.0)
            if arm != "raw":
                records = [json.loads(l) for l in (self.root / arm / "results.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertTrue(all(r["trace"] and r["trace"][0]["kind"] for r in records if r["steps"]))
            records = [json.loads(l) for l in (self.root / arm / "results.jsonl").open(encoding="utf-8")]
            scores = [json.loads(l) for l in (self.root / arm / "scores.jsonl").open(encoding="utf-8")]
            self.assertEqual([r["id"] for r in records], [s["id"] for s in scores])
            self.assertTrue(all(r["latency_seconds"] >= 0 and "prompt_tokens" in r for r in records))
            meta = json.loads((self.root / arm / "meta.json").read_text(encoding="utf-8"))
            self.assertIn("proxy", meta["label"])
            self.assertEqual(len(meta["task_ids"]), 4)
        oracle = [json.loads(l) for l in (self.root / "oracle" / "results.jsonl").open(encoding="utf-8")]
        self.assertTrue(all(r["gold_rank"] == 1 and len(r["candidates"]) == 1 for r in oracle))
        retrieval = [json.loads(l) for l in (self.root / "doccgen" / "results.jsonl").open(encoding="utf-8")]
        self.assertTrue(all(len(r["candidates"]) <= 3 and "retrieval_top10" in r for r in retrieval))
        self.assertTrue(all("retrieval_top10" not in r for r in oracle))
        self.assertIn("retrieval_hits@10", json.loads((self.root / "doccgen" / "summary.json").read_text(encoding="utf-8")))

    def test_gold_module_never_reaches_the_raw_or_retrieval_arms(self):
        seen = []
        original = run_experiment.generate

        def spy(adapter, catalog, task, settings, gold_module=None):
            record = original(adapter, catalog, task, settings, gold_module)
            seen.append((settings.arm, record["candidates"]))
            return record
        run_experiment.generate = spy
        try:
            self.run_arm("raw", arm="raw")
        finally:
            run_experiment.generate = original
        self.assertTrue(all(arm == "raw" and cands == [] for arm, cands in seen))

    def test_scores_use_the_reference(self):
        wrong = StubAdapter(raw_text="a.b.item99:\n  size: 1\n")
        summary = run_experiment.run(config(self.root, self.docs, arm="raw"), self.root / "wrong", wrong,
                                     log=lambda *_: None)
        self.assertEqual(summary["module_correct"]["count"], 0)
        self.assertEqual(summary["failure"].get("no_known_module", 0), 4)

    def test_a_crash_is_recorded_as_a_failed_task_and_the_run_continues(self):
        class Crashing(StubAdapter):
            def generate_free(self, prompt, limit):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("simulated CUDA failure")
                return super().generate_free(prompt, limit)
        summary = run_experiment.run(config(self.root, self.docs, arm="raw"), self.root / "crash", Crashing(),
                                     log=lambda *_: None)
        records = [json.loads(l) for l in (self.root / "crash" / "results.jsonl").open(encoding="utf-8")]
        self.assertEqual(len(records), 4)  # nothing is dropped
        crashed = [r for r in records if r["status"] == "exception"]
        self.assertEqual(len(crashed), 1)
        self.assertIn("simulated CUDA failure", crashed[0]["error"])
        self.assertIn("Traceback", crashed[0]["traceback"])
        self.assertEqual(summary["status"]["exception"], 1)
        self.assertEqual(summary["failure"]["exception"], 1)
        self.assertEqual(summary["tasks"], 4)  # the denominator still counts the crashed task

    def test_selection_is_deterministic_and_nested(self):
        small = run_experiment.select_tasks(self.root / "data", "ood", "valid", 2, "s")
        large = run_experiment.select_tasks(self.root / "data", "ood", "valid", 5, "s")
        self.assertEqual([t["id"] for t in small], [t["id"] for t in large][:len(small)])

    def test_test_split_is_locked_and_audited(self):
        with self.assertRaises(PermissionError):
            run_experiment.run(config(self.root, self.docs, part="test"), self.root / "locked", StubAdapter(),
                               log=lambda *_: None)
        self.assertFalse((self.root / "locked").exists())

    def test_output_directory_is_never_reused_but_can_resume(self):
        self.run_arm("once", arm="raw")
        with self.assertRaises(FileExistsError):
            self.run_arm("once", arm="raw")
        again = run_experiment.run(config(self.root, self.docs, arm="raw"), self.root / "once", StubAdapter(),
                                   resume=True, log=lambda *_: None)
        self.assertEqual(again["tasks"], 4)
        self.assertEqual(len((self.root / "once" / "results.jsonl").read_text(encoding="utf-8").splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
