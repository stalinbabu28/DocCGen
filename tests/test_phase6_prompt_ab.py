"""Prompt variants, their configs and the pre-registered report, on synthetic runs. No model."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evaluation import pilot_preflight as preflight
from evaluation import prompt_ab_report as ab
from evaluation.run_experiment import ROOT, load_config
from pipeline import prompts
from pipeline.generate import Settings


class Adapter:
    def chat_prefix(self, user):
        return f"<chat>{user}</chat>"


class PromptTest(unittest.TestCase):
    def test_current_is_unchanged_and_the_default(self):
        self.assertEqual(prompts.user_message("Copy   a file"),
                         "Write one Ansible task for the request below.\n"
                         "Answer with the task as YAML only: no explanation and no code fences. Write the task name "
                         "first, then the module key with its arguments, for example:\n\n"
                         "name: Install the nginx package\nansible.builtin.package:\n  name: nginx\n"
                         "  state: present\n\nRequest: Copy a file")
        self.assertEqual(prompts.model_context(Adapter(), "q"), f"<chat>{prompts.user_message('q')}</chat>")
        self.assertEqual(Settings().prompt, "current")

    def test_no_example_removes_only_the_example(self):
        text = prompts.user_message("q", "no_example")
        for word in ("nginx", "ansible.builtin", "for example", "state: present"):
            self.assertNotIn(word, text)
        current = prompts.user_message("q")
        head = current[:current.index(", for example:")]
        self.assertEqual(text, head + ".\n\nRequest: q")

    def test_bare_has_no_chat_context(self):
        self.assertEqual(prompts.model_context(Adapter(), "q", "bare"), "")
        self.assertEqual(prompts.task_layout("Copy a file").prompt, "name: Copy a file\n")

    def test_bad_settings(self):
        with self.assertRaises(ValueError):
            Settings(prompt="other")
        with self.assertRaises(ValueError):
            Settings(prompt="bare", prefill=False)


class ConfigTest(unittest.TestCase):
    def test_earlier_configs_gain_no_key(self):
        self.assertNotIn("prompt", load_config(ROOT / "configs" / "qwen25coder3b_b2_k3_pilot150.json"))

    def test_the_fifteen_configs_differ_only_in_arm_k_and_prompt(self):
        configs = {(v, a): load_config(ROOT / "configs" / f"qwen25coder3b_{a}_{v}_pilot150.json") for v, a in ab.RUNS}
        self.assertEqual(preflight.prompt_ab_problems(configs), [])
        configs["p1", "raw"] = configs["p1", "raw"] | {"seed": "other"}
        configs["p2", "raw"] = configs["p2", "raw"] | {"prompt": "current"}
        found = " ".join(preflight.prompt_ab_problems(configs))
        self.assertIn("seed differs", found)
        self.assertIn("expected 'bare'", found)

    def test_the_queue_names_match_the_report(self):
        lines = [l.split() for l in (ROOT / "vm" / "prompt_ab_queue.txt").read_text(encoding="utf-8").splitlines()
                 if l and not l.startswith("#")]
        self.assertEqual([name for _, name in lines], [f"vm_pab_{v}_{a}" for v, a in ab.RUNS])
        for config, name in lines:
            variant, arm = name.removeprefix("vm_pab_").split("_", 1)
            self.assertEqual(config, f"configs/qwen25coder3b_{arm}_{variant}_pilot150.json")


IDS = [f"t{i}" for i in range(10)]


def fake_run(variant, arm, correct=0, **meta):
    kind, k = preflight.EXPECTED[arm]
    config = {"arm": kind, "prompt": preflight.VARIANTS[variant], "part": "valid", "split": "ood", "seed": "s",
              "model_path": f"/{variant}"} | ({"k": k} if kind == "doccgen" else {})
    base = {"task_ids": IDS, "config": config, "environment": {"git": {"commit": "c", "dirty": False}},
            "machine": {"hostname": "h", "gpu": "g"}, "model": {"revision": "r"}, "weights_sha256": {"w": "1"},
            "data_manifest_sha256": "d", "docs": {"sha256": "x"}, "adapter": "GraphAdapter"}
    scores = {i: {"module_correct": n < correct, "arg_f1": 1.0 if n < correct else 0.0,
                  "arg_precision": 1.0 if n < correct else 0.0, "schema_valid": True, "yaml_valid": True,
                  "generated_module": "ansible.builtin.copy" if n < 4 else "a.b.c", "gold_module": "a.b.c"}
              for n, i in enumerate(IDS)}
    results = {i: {"output": f"{arm}-{i}", "status": "budget_exhausted" if n == 0 else "complete",
                   "latency_seconds": 1.0 if variant == "p0" else 2.0} for n, i in enumerate(IDS)}
    return {"meta": base | meta, "scores": scores, "results": results}


def fake_runs(correct):
    return {(v, a): fake_run(v, a, correct[v]) for v, a in ab.RUNS}


def analyse(runs, baselines=None):
    aware = {key: {i: 0.5 for i in IDS} for key in runs}
    return ab.analyse(runs, aware, baselines or {}, tasks=len(IDS))


class ResumeTest(unittest.TestCase):
    """--allow-existing: a queue re-run may continue only into its own outputs."""

    def test_existing_outputs(self):
        config = load_config(ROOT / "configs" / "qwen25coder3b_raw_p0_pilot150.json")
        recorded = {k: v for k, v in config.items() if k != "_paths"}
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(preflight, "ROOT", Path(directory)):
            folder = Path(directory) / "outputs" / "experiments" / "o"
            folder.mkdir(parents=True)
            self.assertIsNone(preflight.existing_output_problem("o", config, "abc"))  # no meta.json yet
            for meta, head, expected in (
                    ({"config": recorded, "environment": {"git": {"commit": "abc"}}}, "abc", None),
                    ({"config": recorded, "environment": {"git": {"commit": "old"}}}, "abc", "commit old"),
                    ({"config": recorded | {"n": 8}, "environment": {"git": {"commit": "abc"}}}, "abc",
                     "different config"),
                    ({"config": recorded}, "abc", "commit unknown")):
                (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                found = preflight.existing_output_problem("o", config, head)
                if expected is None:
                    self.assertIsNone(found)
                else:
                    self.assertIn(expected, found)


class ReportTest(unittest.TestCase):
    def test_primary_secondary_and_selection(self):
        report = analyse(fake_runs({"p0": 1, "p1": 9, "p2": 2}))
        self.assertEqual(len(report["primary"]), 6)
        first = report["primary"][0]
        self.assertEqual((first["variant"], first["arm"], first["p0"], first["other"], first["only_variant"],
                          first["only_p0"], first["difference_points"]), ("p1", "b1_k1", 1, 9, 8, 0, 80.0))
        self.assertAlmostEqual(first["p"], 2 / 256)
        self.assertAlmostEqual(first["holm_p"], 6 * 2 / 256)
        self.assertEqual(report["selection"]["chosen"], "p1")
        raw = report["secondary"]["p1_raw"]
        self.assertEqual((raw["builtin_module_share"], raw["gold_builtin_share"], raw["token_limit_rate"],
                          raw["latency_ratio_to_p0"], raw["ansible_aware"]), (40.0, 0.0, 10.0, 2.0, 50.0))
        self.assertEqual(report["secondary"]["p0_b1_k1"]["key_f1_given_module_correct"], 100.0)
        self.assertIn("Chosen by the declared rule: P1 no example", ab.markdown(report))

    def test_selection_rule(self):
        total = 450  # 1 point is 4.5 tasks
        self.assertEqual(ab.select({"p0": 104, "p1": 90, "p2": 100}, total), "p2")  # best within 1 point of P2
        self.assertEqual(ab.select({"p0": 105, "p1": 90, "p2": 100}, total), "p0")  # 5 tasks is more than 1 point
        self.assertEqual(ab.select({"p0": 130, "p1": 130, "p2": 100}, total), "p1")  # tie: P1 before P0
        self.assertEqual(ab.select({"p0": 100, "p1": 100, "p2": 100}, total), "p2")
        self.assertEqual(ab.select({"p0": 1, "p1": 1, "p2": 90}, total), "p2")

    def test_refusals(self):
        changes = [("git commit", {"environment": {"git": {"commit": "other", "dirty": False}}}),
                   ("uncommitted", {"environment": {"git": {"commit": "c", "dirty": True}}}),
                   ("hostname", {"machine": {"hostname": "laptop", "gpu": "g"}}),
                   ("GPU", {"machine": {"hostname": "h", "gpu": "other"}}),
                   ("weights", {"weights_sha256": {"w": "2"}}), ("weights", {"weights_sha256": None}),
                   ("documents", {"docs": {"sha256": "y"}}), ("task ids", {"task_ids": IDS[:-1]})]
        for message, change in changes:
            runs = fake_runs({"p0": 1, "p1": 1, "p2": 1})
            runs["p2", "b1_k1"]["meta"] |= change
            with self.assertRaisesRegex(SystemExit, message):
                analyse(runs)
        for message, key, value in (("expected doccgen/10", "k", 3), ("prompt is", "prompt", "current"),
                                    ("other settings", "seed", "t")):
            runs = fake_runs({"p0": 1, "p1": 1, "p2": 1})
            runs["p2", "b3_k10"]["meta"]["config"][key] = value
            with self.assertRaisesRegex(SystemExit, message):
                analyse(runs)
        runs = fake_runs({"p0": 1, "p1": 1, "p2": 1})
        del runs["p1", "raw"]
        with self.assertRaisesRegex(SystemExit, "missing runs: p1_raw"):
            analyse(runs)

    def test_determinism_check(self):
        runs = fake_runs({"p0": 1, "p1": 1, "p2": 1})
        old = fake_run("p0", "raw", 1)
        old["results"] = {i: dict(r) for i, r in old["results"].items()}
        old["results"]["t3"]["output"] = "changed"
        elsewhere = fake_run("p0", "b1_k1", 1, machine={"hostname": "laptop"})
        report = analyse(runs, {"raw": old, "b1_k1": elsewhere})["determinism"]
        self.assertEqual((report["raw"]["identical"], report["raw"]["different_ids"]), (9, ["t3"]))
        self.assertFalse(report["b1_k1"]["checked"])
        self.assertFalse(report["b2_k3"]["checked"])

    def test_an_existing_report_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompt_ab.md"
            path.write_text("old", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "already holds"):
                ab.main(["--docs-root", directory, "--out", directory])
            self.assertEqual(path.read_text(encoding="utf-8"), "old")

    def test_reads_run_folders_and_refuses_when_one_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            run = fake_run("p0", "raw", 1)
            folder = Path(directory) / "vm_pab_p0_raw"
            folder.mkdir()
            (folder / "meta.json").write_text(json.dumps(run["meta"]), encoding="utf-8")
            for name in ("results", "scores"):
                (folder / f"{name}.jsonl").write_text(
                    "".join(json.dumps({"id": i} | row) + "\n" for i, row in run[name].items()), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "missing runs: p0_c_oracle"):
                ab.main(["--docs-root", directory, "--experiments", directory, "--out", directory + "/out"])
            self.assertFalse((Path(directory) / "out").exists())


if __name__ == "__main__":
    unittest.main()
