"""evaluation/ir_report.py on synthetic runs: stub and seeded adapters, no model."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from evaluation import ir_report, run_experiment
from evaluation.pilot_report import bootstrap_difference
from test_phase5_ir import Seeded
from test_phase5_pipeline import build, config

SETTINGS = {"raw": ("raw", 1), "b1_k1": ("doccgen", 1), "b2_k3": ("doccgen", 3), "b3_k10": ("doccgen", 10),
            "ir_k1": ("ir", 1), "ir_k3": ("ir", 3), "ir_k10": ("ir", 10)}


class Pieces(unittest.TestCase):
    def test_duplicate_keys(self):
        for text in ("a: 1\na: 2\n", "m:\n  s: 1\n  s: 2\n", "- x:\n    k: 1\n    k: 1\n",
                     "m:\n  a: 1\n  a: 2\n  b: 'cut off"):  # truncated output: the parseable lines count
            self.assertTrue(ir_report.duplicate_keys(text), text)
        for text in ("a: 1\nb: 2\n", "- k: 1\n- k: 2\n", "a:\n  k: 1\nb:\n  k: 1\n", "x: &x\n  self: *x\n", "", "a: [",
                     "a: 1\n---\na: 2\n"):
            self.assertFalse(ir_report.duplicate_keys(text), text)

    def test_bootstrap_p_agrees_with_the_interval(self):
        zeros = [0.0] * 30
        self.assertEqual(ir_report.bootstrap_p(zeros, zeros), 1.0)
        ones = [1.0] * 30
        self.assertAlmostEqual(ir_report.bootstrap_p(zeros, ones), 2 / 5001)
        self.assertAlmostEqual(ir_report.bootstrap_p(ones, zeros), 2 / 5001)
        mixed = [1.0] * 12 + [-1.0] * 5 + [0.0] * 13
        p = ir_report.bootstrap_p(zeros, mixed)
        _, (low, high) = bootstrap_difference(zeros, mixed)
        self.assertEqual(p < 0.05, low > 0 or high < 0)
        self.assertTrue(0 < p <= 1)


class Report(unittest.TestCase):
    """All seven arms on the synthetic corpus; the fields a CPU test machine lacks are filled in."""

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        docs = build(cls.root)
        for name, (arm, k) in SETTINGS.items():
            directory = cls.root / f"x_{name}"
            run_experiment.run(config(cls.root, docs, arm=arm, k=k, n=8, max_new_tokens=24), directory, Seeded(3),
                               log=lambda *_: None)
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            meta["model"] = {"revision": "r"}
            meta["machine"] = {"hostname": "h", "gpu": "g"}
            (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def runs(self):
        return {name: ir_report.load_run(self.root / f"x_{name}") for name in ir_report.ARMS}

    def main(self, out):
        with contextlib.redirect_stdout(io.StringIO()):
            ir_report.main(["--experiments", str(self.root), "--prefix", "x_", "--out", str(self.root / out)])

    def test_writes_every_declared_table_once(self):
        self.main("report")
        report = json.loads((self.root / "report" / "ir_tables.json").read_text(encoding="utf-8"))
        self.assertEqual(report["shared"]["tasks"], 8)
        for family in ("schema_valid", "arg_f1"):
            self.assertEqual([row["k"] for row in report["primary"][family]], [1, 3, 10])
            self.assertTrue(all(row["holm_p"] >= row["p"] for row in report["primary"][family]))
        for check in report["selection"].values():
            self.assertEqual((check["selected_module_differs"], check["ir_trace_not_a_prefix_of_b"]), ([], []))
            self.assertEqual(check["selected_gold"]["b"], check["selected_gold"]["ir"])
        self.assertEqual(sorted(report["secondary"]), sorted(ir_report.ARMS))
        self.assertTrue(all(set(v) == {"token_limit", "duplicate_keys", "yaml_invalid"} for v in report["secondary"].values()))
        self.assertTrue(all(r["metric"] not in ("schema_valid", "arg_f1") or r["a"] == "raw"
                            for r in report["exploratory"]["comparisons"]))
        text = (self.root / "report" / "ir_tables.md").read_text(encoding="utf-8")
        for heading in ("## Primary", "## Check", "## Parse-based", "## Secondary", "## Exploratory"):
            self.assertIn(heading, text)
        with self.assertRaisesRegex(SystemExit, "already holds a report"):
            self.main("report")

    def test_primary_counts_are_paired_by_task(self):
        runs = self.runs()
        ids = runs["b1_k1"]["meta"]["task_ids"]
        for n, i in enumerate(ids):
            runs["b1_k1"]["scores"][i].update(schema_valid=True, arg_f1=1.0)
            runs["ir_k1"]["scores"][i].update(schema_valid=n >= 6, arg_f1=0.0 if n < 6 else 1.0)
        result = ir_report.primary(runs)
        schema, argf1 = result["schema_valid"][0], result["arg_f1"][0]
        self.assertEqual((schema["only_b"], schema["only_ir"], schema["difference_points"]), (6, 0, 75.0))
        self.assertAlmostEqual(schema["p"], 2 / 64)
        self.assertEqual((argf1["b_mean"], argf1["ir_mean"], argf1["difference_points"]), (100.0, 25.0, 75.0))

    def test_a_different_selection_is_listed(self):
        runs = self.runs()
        first = runs["b2_k3"]["meta"]["task_ids"][0]
        runs["ir_k3"]["results"][first]["module"] = "other"
        check = ir_report.selection_check(runs["b2_k3"], runs["ir_k3"])
        self.assertEqual([d["id"] for d in check["selected_module_differs"]], [first])

    def test_runs_that_may_not_be_compared_are_refused(self):
        for change in (lambda m: m["machine"].update(hostname="elsewhere"),
                       lambda m: m["machine"].update(gpu=None),
                       lambda m: m["config"].update(max_new_tokens=99),
                       lambda m: m["config"].update(k=99),
                       lambda m: m["model"].update(revision="other"),
                       lambda m: m.update(data_manifest_sha256="other"),
                       lambda m: m["docs"].update(sha256="other"),
                       lambda m: m["task_ids"].pop()):
            runs = self.runs()
            change(runs["ir_k3"]["meta"])
            with self.assertRaisesRegex(SystemExit, "REFUSING TO REPORT"):
                ir_report.analyse(runs)


if __name__ == "__main__":
    unittest.main()
