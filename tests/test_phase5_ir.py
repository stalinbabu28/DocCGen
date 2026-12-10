"""The "ir" arm (paper 5.2, Base + IR): constrained library selection, then plain greedy."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluation import run_experiment
from pipeline.constrained_decoder import Decoder
from pipeline.generate import Catalog, Settings, continue_free, generate
from pipeline.model_adapter import Stats
from pipeline.scoring import top_token
from pipeline.templates import build_templates, layout
from scripted_model import Random, Script
from scripts import hash_weights
from test_phase5_pipeline import StubAdapter, build, config

ROOT = Path(__file__).resolve().parents[1]


class Seeded(StubAdapter):
    """Random scores that depend only on the context, so two arms see the same model."""

    def __init__(self, seed, eos_bias=0.3):
        super().__init__()
        self.seed, self.eos_bias, self.seen = seed, eos_bias, []

    def reset(self):
        self.resets += 1

    def scores(self, ids):
        self.stats.forward_passes += 1
        self.seen.append(tuple(ids))
        return Random(f"{self.seed}:{self.context}:{ids}", self.eos_bias).scores(ids)


class Arm(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.docs = build(self.root)
        corpus = [json.loads(line) for line in (self.root / "data" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
        self.catalog = Catalog(corpus, self.docs)
        self.task = {"id": "t", "query": "set widget3 case 1"}

    def run_arm(self, adapter, arm, k=3, limit=40):
        return generate(adapter, self.catalog, self.task, Settings(arm, k, True, limit), gold_module="a.b.item3")

    def test_selection_is_the_doccgen_selection_token_for_token(self):
        chosen = set()
        for seed in range(40):
            k = (1, 3, 10)[seed % 3]
            ir_model, full_model = Seeded(seed), Seeded(seed)
            ir, full = self.run_arm(ir_model, "ir", k), self.run_arm(full_model, "doccgen", k)
            self.assertEqual((ir["module"], ir["spelling"], ir["candidates"]),
                             (full["module"], full["spelling"], full["candidates"]), seed)
            steps = ir["selection_steps"]
            self.assertEqual(ir["trace"], full["trace"][:len(ir["trace"])], seed)
            self.assertEqual(ir_model.seen[:steps], full_model.seen[:steps], seed)
            chosen.add(ir["module"])
        self.assertGreater(len(chosen), 1)  # the test did exercise a choice

    def test_after_the_module_line_nothing_is_constrained(self):
        shape = layout("do it")
        schemas = [self.catalog.schema("a.b.item0"), self.catalog.schema("a.b.item1")]
        wish = "a.b.item1:\n  nonsense: ???\nother: -\n"  # breaks the schema after the module line
        templates = build_templates(schemas, self.catalog.shorts)
        model = Script(shape.prompt, wish)
        selected = Decoder(model, 200).run(templates, shape, selection_only=True)
        self.assertEqual((selected.status, selected.module), ("selected", "a.b.item1"))
        self.assertTrue(selected.text.startswith(shape.prompt + "a.b.item1:"))
        text, count, ended = continue_free(model, selected.ids, 200)
        self.assertTrue(ended)
        self.assertEqual(selected.text + text, shape.prompt + wish)
        full = Decoder(Script(shape.prompt, wish), 200).run(templates, shape)
        self.assertNotIn("nonsense", full.text)  # the same model is stopped by the schema in doccgen

    def test_the_free_part_is_plain_greedy_on_the_same_context(self):
        model = Seeded(5, eos_bias=0.0)
        record = self.run_arm(model, "ir", limit=30)
        free = model.seen[record["selection_steps"]:]
        self.assertEqual(len(free), record["free_tokens"] + (record["status"] == "complete"))
        replay = Seeded(5, eos_bias=0.0)
        replay.context = model.context
        for before, after in zip(free, free[1:]):
            self.assertEqual(list(after), list(before) + [top_token(replay.scores(list(before)))])

    def test_selection_and_free_tokens_share_one_budget(self):
        for seed in range(20):
            record = self.run_arm(Seeded(seed, eos_bias=-5.0), "ir", limit=12)
            self.assertEqual(record["status"], "budget_exhausted", seed)
            self.assertEqual(record["steps"], 12, seed)

    def test_a_budget_that_ends_during_selection_is_reported(self):
        shape = layout("do it")
        templates = build_templates([self.catalog.schema("a.b.item0"), self.catalog.schema("a.b.item1")],
                                    self.catalog.shorts)
        result = Decoder(Script(shape.prompt, "a.b.item1:"), 2).run(templates, shape, selection_only=True)
        self.assertEqual((result.status, result.tokens_used), ("budget_exhausted", 2))

    def test_runs_end_to_end_and_is_scored(self):
        summary = run_experiment.run(config(self.root, self.docs, arm="ir", k=3), self.root / "run", StubAdapter(),
                                     log=lambda *_: None)
        records = [json.loads(line) for line in (self.root / "run" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(summary["tasks"], 4)
        self.assertTrue(all(r["arm"] == "ir" and r["k"] == 3 and "retrieval_top10" in r for r in records))
        self.assertNotIn("exception", summary["status"])


class Configs(unittest.TestCase):
    def test_ir_configs_differ_from_their_b_config_only_in_arm_and_note(self):
        for b, ir in (("b1_k1", "ir_k1"), ("b2_k3", "ir_k3"), ("b3_k10", "ir_k10")):
            first, second = (json.loads((ROOT / "configs" / f"qwen25coder3b_{n}_pilot150.json").read_text(encoding="utf-8"))
                             for n in (b, ir))
            self.assertEqual({key for key in first | second if first.get(key) != second.get(key)}, {"arm", "notes"})
            self.assertEqual((second["arm"], second["part"]), ("ir", "valid"))


class Weights(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_hashes_are_written_once_then_verified(self):
        (self.root / "b.safetensors").write_bytes(b"two")
        (self.root / "a.safetensors").write_bytes(b"one")
        (self.root / "DOWNLOAD_INFO.json").write_text('{"revision": "r"}', encoding="utf-8")
        status, hashes = hash_weights.record(self.root)
        self.assertEqual(status, "written")
        self.assertEqual(hashes, {"a.safetensors": hashlib.sha256(b"one").hexdigest(),
                                  "b.safetensors": hashlib.sha256(b"two").hexdigest()})
        self.assertEqual((self.root / "DOWNLOAD_INFO.json").read_text(encoding="utf-8"), '{"revision": "r"}')
        self.assertEqual(hash_weights.record(self.root)[0], "verified")
        (self.root / "a.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "does not match"):
            hash_weights.record(self.root)

    def test_meta_records_the_hashes_when_present(self):
        docs = build(self.root)
        for name, expected in (("without", None), ("with", {"m.safetensors": "abc"})):
            if expected:
                (self.root / "WEIGHTS_SHA256.json").write_text(json.dumps(expected), encoding="utf-8")
            run_experiment.run(config(self.root, docs, arm="raw"), self.root / name, StubAdapter(), log=lambda *_: None)
            meta = json.loads((self.root / name / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["weights_sha256"], expected)


if __name__ == "__main__":
    unittest.main()
