"""The full validation run: task offset, its preflight, configs, resume and report. No model."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from evaluation import full_valid_report as report
from evaluation import pilot_preflight as preflight
from evaluation import run_experiment
from evaluation.run_experiment import ROOT, load_config, select_tasks
from test_phase5_machines import Temporary
from test_phase5_pipeline import StubAdapter, build, config

DATA = ROOT / "data_frozen" / "v1"
quiet = lambda *_: None


def ids(tasks):
    return [t["id"] for t in tasks]


class RealSelection(unittest.TestCase):
    """On the frozen data: the 675 are the validation tasks the pilot did not use."""

    def test_disjoint_from_the_pilot_and_together_all_825(self):
        pilot = ids(select_tasks(DATA, "ood", "valid", 150, "pilot-1"))
        rest = ids(select_tasks(DATA, "ood", "valid", 675, "pilot-1", 150))
        everything = ids(select_tasks(DATA, "ood", "valid", 825, "pilot-1"))
        parts = {r["id"]: r["split"] for r in map(json.loads, (DATA / "split_ood.jsonl").read_text(
            encoding="utf-8").splitlines())}
        self.assertEqual((len(pilot), len(rest), len(set(rest))), (150, 675, 675))
        self.assertFalse(set(pilot) & set(rest))
        self.assertEqual(pilot + rest, everything)
        self.assertEqual(set(everything), {i for i, part in parts.items() if part == "valid"})
        self.assertEqual({parts[i] for i in rest}, {"valid"})
        self.assertEqual(preflight.full_valid_selection_problems(DATA, "pilot-1"), [])


class Overlap(unittest.TestCase):
    def test_the_counts_stated_in_amendment_1(self):
        examples = {e["id"]: e for e in map(json.loads, (DATA / "examples.jsonl").read_text(
            encoding="utf-8").splitlines())}
        pilot = ids(select_tasks(DATA, "ood", "valid", 150, "pilot-1"))
        rest = ids(select_tasks(DATA, "ood", "valid", 675, "pilot-1", 150))
        modules = {examples[i]["gold_module"] for i in pilot}
        shared = report.shared_query_ids(examples, rest, pilot)
        same_both = [i for i in shared if any(
            " ".join(examples[i]["query"].lower().split()) == " ".join(examples[p]["query"].lower().split())
            and examples[i]["gold_module"] == examples[p]["gold_module"] for p in pilot)]
        self.assertEqual((sum(examples[i]["gold_module"] in modules for i in rest), len(shared), len(same_both)),
                         (313, 7, 3))


class Configs(unittest.TestCase):
    def test_the_sixteen_differ_from_the_pilot_only_as_declared(self):
        configs = {(v, a): load_config(ROOT / "configs" / f"qwen25coder3b_{a}_{v}_valid675.json")
                   for v in preflight.FULL_PROMPTS for a in preflight.FULL_ARMS}
        self.assertEqual(preflight.prompt_ab_problems(configs, preflight.FULL_PROMPTS), [])
        for (variant, arm), found in configs.items():
            pilot = load_config(ROOT / "configs" / f"qwen25coder3b_{arm}_pilot150.json")
            changed = {k for k in set(found) | set(pilot) if found.get(k) != pilot.get(k)} - {"notes", "_paths"}
            self.assertEqual(changed, {"n", "task_offset", "prompt"}, (variant, arm))
            self.assertEqual((found["n"], found["task_offset"]), (675, 150))

    def test_earlier_configs_gain_no_key(self):
        self.assertNotIn("task_offset", load_config(ROOT / "configs" / "qwen25coder3b_b2_k3_pilot150.json"))

    def test_each_queue_has_its_eight_jobs_and_its_own_hook(self):
        for variant in preflight.FULL_PROMPTS:
            queue = ROOT / "vm" / f"full_valid_{variant}_queue.txt"
            jobs = [l.split() for l in queue.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
            self.assertEqual(jobs, [[f"configs/qwen25coder3b_{a}_{variant}_valid675.json", f"vm_full_{variant}_{a}"]
                                    for a in preflight.FULL_ARMS])
            hook = queue.with_suffix(".pre.sh").read_text(encoding="utf-8")
            self.assertIn("scripts.hash_weights", hook)
            self.assertIn("--full-valid --allow-existing", hook)
            self.assertNotIn("--final", hook)


class Offset(Temporary):
    def setUp(self):
        super().setUp()
        self.docs = build(self.root)

    def test_offset_takes_the_following_tasks_and_zero_is_the_old_behaviour(self):
        data = self.root / "data"
        everything = ids(select_tasks(data, "ood", "valid", 4, "s"))
        self.assertEqual(ids(select_tasks(data, "ood", "valid", 2, "s", 2)), everything[2:])
        self.assertEqual(ids(select_tasks(data, "ood", "valid", 4, "s", 0)), everything)
        for bad in (-1, 1.5, "2", True):
            path = self.root / "bad.json"
            path.write_text(json.dumps({"model_path": "m", "docs_root": "d", "task_offset": bad}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "task_offset"):
                load_config(path)

    def run_once(self, offset=2, resume=False):
        return run_experiment.run(config(self.root, self.docs, arm="raw", n=2, task_offset=offset), self.root / "run",
                                  StubAdapter(), resume=resume, log=quiet)

    def test_a_preempted_run_resumes_with_the_same_tasks(self):
        self.run_once()
        results = self.root / "run" / "results.jsonl"
        meta = json.loads((self.root / "run" / "meta.json").read_text(encoding="utf-8"))
        wanted = meta["task_ids"]
        self.assertEqual(meta["config"]["task_offset"], 2)
        lines = results.read_bytes().splitlines(keepends=True)
        results.write_bytes(lines[0] + lines[1][:20])  # cut off in the middle of the second task
        summary = self.run_once(resume=True)
        self.assertEqual([json.loads(l)["id"] for l in results.read_bytes().splitlines()], wanted)
        self.assertEqual((summary["tasks"], summary["resumes"]), (2, 1))
        self.assertEqual(run_experiment.rescore(self.root / "run")["tasks"], 2)  # rescoring honours the offset

    def test_a_resume_with_another_offset_is_refused(self):
        self.run_once()
        with self.assertRaisesRegex(ValueError, "task_offset"):
            self.run_once(offset=1, resume=True)


IDS = [f"t{i}" for i in range(12)]
PILOT = [f"p{i}" for i in range(4)]
GOLD = "a.b.c"


def fake_run(variant, arm, correct, tasks=IDS, offset=150, commit="c"):
    kind, k = preflight.EXPECTED[arm]
    settings = {"arm": kind, "k": k, "part": "valid", "split": "ood", "seed": "s", "n": len(tasks),
                "model_path": f"/{variant}"}
    if offset:
        settings |= {"prompt": preflight.FULL_PROMPTS[variant], "task_offset": offset}
    meta = {"task_ids": list(tasks), "config": settings, "environment": {"git": {"commit": commit, "dirty": False}},
            "machine": {"hostname": "h", "gpu": "g"}, "model": {"revision": "r"}, "weights_sha256": {"w": "1"},
            "data_manifest_sha256": "d", "docs": {"sha256": "x"}, "adapter": "GraphAdapter"}
    scores = {i: {"module_correct": n < correct, "arg_f1": float(n < correct), "arg_precision": float(n < correct),
                  "arg_recall": float(n < correct), "schema_valid": True, "yaml_valid": True, "gold_module": GOLD}
              for n, i in enumerate(tasks)}
    results = {i: {"output": i, "status": "budget_exhausted" if n == 0 else "complete",
                   "latency_seconds": 2.0 if variant == "p1" else 1.0, "module": GOLD if n < correct else "z.z.z"}
               for n, i in enumerate(tasks)}
    return {"meta": meta, "scores": scores, "results": results}


def extra(tasks=IDS):
    return {i: {"ansible_aware": 0.5, "duplicate_keys": False, "generated_keys": 4, "invented_keys": 1} for i in tasks}


def fake_runs(correct=None):
    correct = correct or {}
    return {(v, a): fake_run(v, a, correct.get((v, a), 0 if a == "raw" else 9)) for v, a in report.RUNS}


def analyse(runs, pilot=None, **options):
    # The gold module is in the "pilot" for every third task; two tasks share a query with it.
    for run in runs.values():
        for n, i in enumerate(run["scores"]):
            gold = GOLD if n % 3 == 0 else "new.module.x"
            run["scores"][i]["gold_module"] = gold
            run["results"][i]["module"] = gold if run["scores"][i]["module_correct"] else "z.z.z"
    return report.analyse(runs, {key: extra() for key in runs}, IDS, PILOT, {GOLD}, {IDS[0], IDS[11]}, pilot,
                          {arm: extra(PILOT) for arm in pilot or {}}, **options)


class Report(unittest.TestCase):
    def test_families_and_their_adjustment(self):
        found = analyse(fake_runs({("p1", "b2_k3"): 11, ("p0", "b2_k3"): 3}))
        for family in ("primary", "sensitivity"):
            self.assertEqual([(r["metric"], r["arm"]) for r in found[family]],
                             [(m, a) for m in ("module_correct", "arg_f1") for a in report.B_ARMS])
            self.assertTrue(all(r["holm_p"] >= r["p"] for r in found[family]))
        first = found["primary"][0]
        self.assertEqual((first["a"], first["b"], first["only_b"], first["only_a"]), (0, 9, 9, 0))
        self.assertAlmostEqual(first["p"], 2 / 2 ** 9)
        self.assertGreaterEqual(min(r["holm_p"] for r in found["primary"]), 6 * min(r["p"] for r in found["primary"]))

    def test_the_confirmatory_family_is_b2_and_b3_only(self):
        rows = analyse(fake_runs({("p1", "b2_k3"): 11, ("p0", "b2_k3"): 3}))["confirmatory"]
        self.assertEqual([(r["arm"], r["informative"], "holm_p" in r) for r in rows],
                         [("b1_k1", False, False), ("b2_k3", True, True), ("b3_k10", True, True)])
        self.assertEqual((rows[1]["a"], rows[1]["b"]), (3, 11))  # P0 then P1
        self.assertEqual(rows[1]["holm_p"], min(1, 2 * rows[1]["p"]))

    def test_secondary_rates_have_wilson_intervals_and_latency_is_a_ratio(self):
        found = analyse(fake_runs())
        run = found["runs"]["p1_b1_k1"]
        for key in ("module_correct", "schema_valid", "yaml_valid", "token_limit", "duplicate_keys",
                    "invented_key_rate"):
            self.assertEqual(len(run[key]["wilson95"]), 2, key)
        self.assertEqual((run["invented_key_rate"]["count"], run["invented_key_rate"]["of"]), (12, 48))
        self.assertEqual(found["latency_ratios"]["p1_b1_k1"], {"to_raw_same_prompt": 1.0, "to_p0_same_arm": 2.0})
        scoped = [r for r in found["ir_against_b"] if r["scope"] == "same correct module"]
        self.assertEqual({(r["metric"], r["tasks"]) for r in scoped}, {("key_f1", 9)})

    def test_refusals(self):
        def changed(key, value):
            runs = fake_runs()
            runs["p0", "ir_k3"]["meta"][key] = value
            return runs

        other_git = {"git": {"commit": "d", "dirty": False}}
        for message, runs in (("git commit", changed("environment", other_git)),
                              ("weights_sha256", changed("weights_sha256", {"w": "2"})),
                              ("hostname", changed("machine", {"hostname": "other", "gpu": "g"})),
                              ("task ids", changed("task_ids", IDS[::-1]))):
            with self.assertRaisesRegex(SystemExit, message):
                analyse(runs)
        missing = fake_runs()
        del missing["p1", "raw"]
        with self.assertRaisesRegex(SystemExit, "missing runs: p1_raw"):
            analyse(missing)
        wrong = fake_runs()
        wrong["p1", "ir_k10"]["meta"]["config"]["k"] = 3
        with self.assertRaisesRegex(SystemExit, "arm/k"):
            analyse(wrong)
        with self.assertRaisesRegex(SystemExit, "pilot tasks are among"):
            report.check_runs(fake_runs(), IDS, IDS[:1])

    def test_pooling_is_exploratory_and_only_when_the_pilot_matches(self):
        pilot = {a: fake_run("p0", a, 2, PILOT, 0, "old") for a in preflight.FULL_ARMS}
        found = analyse(fake_runs(), pilot)["pooled_p0"]
        self.assertEqual((found["available"], found["tasks"]), (True, 16))
        self.assertEqual((found["pilot_ir_commits"], found["pilot_other_commits"]), (["old"], ["old"]))
        for arm in ("ir_k1", "ir_k3", "ir_k10"):
            pilot[arm]["meta"]["environment"]["git"]["commit"] = "older"
        whole = analyse(fake_runs(), pilot)
        self.assertEqual((whole["pooled_p0"]["pilot_ir_commits"], whole["pooled_p0"]["pilot_other_commits"]),
                         (["older"], ["old"]))
        self.assertIn("IR runs come from an older commit (older) than its other runs (old)", report.markdown(whole))
        self.assertTrue(all("p" not in row for row in found["against_raw"]))
        self.assertIn("not found", analyse(fake_runs())["pooled_p0"]["reason"])
        pilot["b2_k3"]["meta"]["weights_sha256"] = {"w": "other"}
        self.assertIn("weights_sha256", analyse(fake_runs(), pilot)["pooled_p0"]["reason"])

    def test_subsets_split_by_pilot_module_and_shared_query_without_tests(self):
        found = analyse(fake_runs({("p1", "b2_k3"): 11, ("p0", "b2_k3"): 3}))
        parts = found["subsets"]
        self.assertEqual({k: v["tasks"] for k, v in parts.items()},
                         {"module_in_pilot": 4, "module_not_in_pilot": 8, "without_shared_query": 10})
        for entry in parts.values():
            for key in ("primary", "confirmatory"):
                self.assertEqual([(r["arm"], r["metric"]) for r in entry[key]],
                                 [(a, m) for a in report.B_ARMS for m in ("module_correct", "arg_f1")])
                self.assertFalse(any({"p", "holm_p", "significant"} & set(r) for r in entry[key]))
        pick = lambda name: next(r for r in parts[name]["confirmatory"]
                                 if (r["arm"], r["metric"]) == ("b2_k3", "module_correct"))
        # Correct tasks are the first 3 (P0) and 11 (P1); every third task has a pilot module.
        self.assertEqual((pick("module_in_pilot")["a"], pick("module_in_pilot")["b"]), (1, 4))
        self.assertEqual((pick("module_not_in_pilot")["a"], pick("module_not_in_pilot")["b"]), (2, 7))
        self.assertEqual((pick("without_shared_query")["a"], pick("without_shared_query")["b"]), (2, 10))
        self.assertEqual((len(found["primary"]), len(found["confirmatory"])), (6, 3))

    def test_primary_only_with_the_p0_runs_missing(self):
        runs = {key: run for key, run in fake_runs().items() if key[0] == "p1"}
        with self.assertRaisesRegex(SystemExit, "missing runs: p0_raw"):
            analyse(runs)
        found = analyse(runs, primary_only=True)
        full = analyse(fake_runs())
        self.assertEqual(found["primary"], full["primary"])  # same test, same numbers
        self.assertEqual((found["sensitivity"], found["confirmatory"]), ("not run", "not run"))
        self.assertFalse(found["pooled_p0"]["available"])
        self.assertEqual(sorted(found["runs"]), sorted(f"p1_{a}" for a in preflight.FULL_ARMS))
        self.assertEqual({r["prompt"] for r in found["ir_against_b"]}, {"p1"})
        self.assertEqual(found["latency_ratios"]["p1_b1_k1"]["to_p0_same_arm"], "not run")
        for name, entry in found["subsets"].items():
            self.assertEqual(entry["confirmatory"], "not run")
            self.assertEqual(entry["primary"], full["subsets"][name]["primary"])
        text = report.markdown(found)
        self.assertIn("PRIMARY ONLY", text)
        for heading in ("## SENSITIVITY", "## CONFIRMATORY"):
            self.assertEqual(text.split(heading)[1].split("\n\n")[1], "not run")
        changed = dict(runs)
        changed["p1", "ir_k3"]["meta"]["weights_sha256"] = {"w": "2"}
        with self.assertRaisesRegex(SystemExit, "weights_sha256"):
            analyse(changed, primary_only=True)
        del changed["p1", "b1_k1"]
        with self.assertRaisesRegex(SystemExit, "missing runs: p1_b1_k1"):
            analyse(changed, primary_only=True)

    def test_each_mode_writes_its_own_file_and_needs_its_own_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            full = Path(directory) / "full_valid.md"
            full.write_text("kept", encoding="utf-8")
            arguments = ["--docs-root", directory, "--experiments", directory, "--out", directory, "--primary-only"]
            with self.assertRaisesRegex(SystemExit, "missing runs: p1_raw") as raised:
                report.main(arguments)
            self.assertNotIn("p0_", str(raised.exception))
            (Path(directory) / "full_valid_primary_only.md").write_text("kept", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "already holds a report"):
                report.main(arguments)
            self.assertEqual(full.read_text(encoding="utf-8"), "kept")

    def test_the_report_text_and_the_refusal_to_overwrite(self):
        pilot = {a: fake_run("p0", a, 2, PILOT, 0, "old") for a in preflight.FULL_ARMS}
        for found in (analyse(fake_runs()), analyse(fake_runs(), pilot)):
            text = report.markdown(found)
            for wanted in ("PRIMARY", "SENSITIVITY", "CONFIRMATORY", "EXPLORATORY", "uninformative", "diagnostic"):
                self.assertIn(wanted, text)
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "full_valid.md"
            existing.write_text("kept", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "already holds a report"):
                report.main(["--docs-root", directory, "--out", directory])
            self.assertEqual(existing.read_text(encoding="utf-8"), "kept")
            with self.assertRaisesRegex(SystemExit, "missing runs"):
                report.main(["--docs-root", directory, "--experiments", directory, "--out", directory + "/new"])


if __name__ == "__main__":
    unittest.main()
