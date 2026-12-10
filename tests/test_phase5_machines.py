"""Running the same code and configs on more than one machine, and resuming safely."""
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evaluation import pilot_report, run_experiment
from test_phase5_pipeline import StubAdapter, build, config

ROOT = Path(__file__).resolve().parents[1]
WRITTEN = {"model_path": "models/a", "data_dir": "data", "docs_root": "docs"}


def quiet(*_):
    pass


def clean_environment():
    return mock.patch.dict(os.environ, {k: "" for k in run_experiment.PATH_ENV.values()})


class Temporary(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        # No test may depend on this machine's environment or configs/local.json.
        for patch in (clean_environment(), mock.patch.object(run_experiment, "LOCAL_CONFIG", self.root / "local.json")):
            patch.start()
            self.addCleanup(patch.stop)


class Paths(Temporary):
    def setUp(self):
        super().setUp()
        self.config = self.root / "run.json"
        self.config.write_text(json.dumps(WRITTEN), encoding="utf-8")

    def local(self, values):
        (self.root / "local.json").write_text(json.dumps(values), encoding="utf-8")

    def test_environment_beats_local_file_beats_config(self):
        loaded = run_experiment.load_config(self.config)
        self.assertEqual(loaded["model_path"], str(self.root / "models" / "a"))
        self.assertEqual(loaded["_paths"]["model_path"]["source"], "config")

        self.local({"model_path": "models/b", "docs_root": "other"})
        loaded = run_experiment.load_config(self.config)
        self.assertEqual((loaded["model_path"], loaded["docs_root"]),
                         (str(self.root / "models" / "b"), str(self.root / "other")))

        with mock.patch.dict(os.environ, {"DOCCGEN_MODEL_PATH": str(self.root / "c")}):
            loaded = run_experiment.load_config(self.config)
        self.assertEqual(loaded["model_path"], str(self.root / "c"))
        self.assertEqual(loaded["docs_root"], str(self.root / "other"))  # still from local.json
        self.assertEqual(loaded["_paths"]["model_path"],
                         {"config": "models/a", "base": str(self.root), "resolved": str(self.root / "c"),
                          "source": "env"})
        self.assertEqual(loaded["data_dir"], str(self.root / "data"))  # not overridable

    def test_unknown_keys_in_local_file_are_rejected(self):
        for values in ({"arm": "raw"}, {"data_dir": "x"}, ["model_path"]):
            self.local(values)
            with self.assertRaisesRegex(ValueError, "Unknown keys in local.json"):
                run_experiment.load_config(self.config)


class Hashes(Temporary):
    def write(self, folder, newline):
        (self.root / folder).mkdir()
        for name in ("b.json", "a.json"):
            (self.root / folder / name).write_bytes(b'{' + newline + b'"x": 1' + newline + b'}' + newline)
        return self.root / folder

    def test_docs_hash_ignores_line_endings_but_not_content_or_names(self):
        lf, crlf = self.write("lf", b"\n"), self.write("crlf", b"\r\n")
        first = run_experiment.docs_fingerprint(lf)
        self.assertEqual(first, run_experiment.docs_fingerprint(crlf))
        self.assertEqual(first["files"], 2)
        (crlf / "a.json").write_bytes(b'{"x": 2}')
        self.assertNotEqual(first, run_experiment.docs_fingerprint(crlf))
        (lf / "a.json").rename(lf / "c.json")
        self.assertNotEqual(first, run_experiment.docs_fingerprint(lf))

    def test_manifest_hash_is_the_same_for_both_line_endings(self):
        (self.root / "lf").write_bytes(b'{\n "a": 1\n}')
        (self.root / "crlf").write_bytes(b'{\r\n "a": 1\r\n}')
        self.assertEqual(run_experiment.manifest_sha256(self.root / "lf"),
                         run_experiment.manifest_sha256(self.root / "crlf"))
        self.assertEqual(run_experiment.manifest_sha256(self.root / "lf"),
                         hashlib.sha256(b'{\r\n "a": 1\r\n}').hexdigest())

    def test_the_pilot_manifest_hash_is_reproduced(self):
        self.assertTrue(run_experiment.manifest_sha256(ROOT / "data_frozen" / "v1" / "manifest.json")
                        .startswith("e5260c851539"))


class Resume(Temporary):
    def setUp(self):
        super().setUp()
        self.docs = build(self.root)
        self.output = self.root / "run"
        self.run_once()
        self.complete = (self.output / "results.jsonl").read_bytes()
        self.meta = (self.output / "meta.json").read_bytes()

    def run_once(self, resume=False, **extra):
        return run_experiment.run(config(self.root, self.docs, arm="raw", **extra), self.output, StubAdapter(),
                                  resume=resume, log=quiet)

    def ids(self):
        return [json.loads(line)["id"] for line in (self.output / "results.jsonl").read_bytes().splitlines()]

    def test_a_truncated_last_line_is_set_aside_and_its_task_rerun(self):
        expected = self.ids()
        lines = self.complete.splitlines(keepends=True)
        fragment = lines[-1][:25]
        (self.output / "results.jsonl").write_bytes(b"".join(lines[:-1]) + fragment)
        summary = self.run_once(resume=True)
        self.assertEqual(self.ids(), expected)
        self.assertEqual((summary["tasks"], summary["resumes"]), (4, 1))
        saved = list(self.output.glob("results.partial-*.txt"))
        self.assertEqual([p.read_bytes() for p in saved], [fragment])
        self.assertEqual((self.output / "meta.json").read_bytes(), self.meta)  # original kept
        record = json.loads((self.output / "resume.jsonl").read_text(encoding="utf-8"))
        self.assertEqual((record["tasks_already_done"], record["partial_line_saved_as"]), (3, saved[0].name))

    def test_a_complete_last_line_without_newline_is_kept(self):
        (self.output / "results.jsonl").write_bytes(self.complete.rstrip(b"\r\n"))
        self.run_once(resume=True)
        self.assertEqual(len(self.ids()), 4)
        self.assertEqual(list(self.output.glob("results.partial-*")), [])

    def test_corruption_before_the_last_line_is_refused(self):
        lines = self.complete.splitlines(keepends=True)
        broken = lines[0] + b"{broken\n" + b"".join(lines[2:])
        (self.output / "results.jsonl").write_bytes(broken)
        with self.assertRaisesRegex(ValueError, "line 2 is corrupt"):
            self.run_once(resume=True)
        self.assertEqual((self.output / "results.jsonl").read_bytes(), broken)

    def refused(self, message, **extra):
        truncated = self.complete[:-20]
        (self.output / "results.jsonl").write_bytes(truncated)
        with self.assertRaisesRegex(ValueError, message):
            self.run_once(resume=True, **extra)
        self.assertEqual((self.output / "results.jsonl").read_bytes(), truncated)  # nothing touched
        self.assertEqual((self.output / "meta.json").read_bytes(), self.meta)
        self.assertFalse((self.output / "resume.jsonl").exists())

    def test_a_changed_config_is_refused_and_named(self):
        self.refused("config.max_new_tokens: original 256, now 99", max_new_tokens=99)

    def test_a_changed_commit_revision_or_documents_are_refused(self):
        state = {"commit": "different", "dirty": False}
        with mock.patch.object(run_experiment, "git_state", lambda: state):
            self.refused("git commit")
        (self.root / "DOWNLOAD_INFO.json").write_text('{"revision": "new"}', encoding="utf-8")
        self.refused("model revision")
        (self.root / "DOWNLOAD_INFO.json").unlink()
        path = next(self.docs.glob("*.json"))
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.refused("docs content")

    def test_another_machine_is_refused(self):
        with mock.patch.object(run_experiment.platform, "node", lambda: "another-vm"):
            self.refused("machine hostname")

    def test_rescore_finds_files_when_recorded_paths_are_from_another_machine(self):
        scores = (self.output / "scores.jsonl").read_bytes()
        meta = json.loads(self.meta)
        meta["config"]["docs_root"] = "Z:\\elsewhere\\docs"
        (self.output / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaises(FileNotFoundError):  # data_dir exists, documents do not
            run_experiment.rescore(self.output)
        moved = self.root / "moved_docs"
        shutil.copytree(self.docs, moved)
        shutil.rmtree(self.docs)
        with mock.patch.dict(os.environ, {"DOCCGEN_DOCS_ROOT": str(moved)}):
            run_experiment.rescore(self.output)
        self.assertEqual((self.output / "scores.jsonl").read_bytes(), scores)


class FinalGate(Temporary):
    def attempt(self):
        docs = build(self.root)
        return run_experiment.run(config(self.root, docs, arm="raw"), self.root / "final", StubAdapter(),
                                  final=True, log=quiet)

    def test_final_is_blocked_without_the_variable(self):
        for value in ("", "0", "true"):
            with mock.patch.dict(os.environ, {"DOCCGEN_ALLOW_FINAL": value}):
                with self.assertRaisesRegex(PermissionError, "DOCCGEN_ALLOW_FINAL"):
                    run_experiment.check_final_allowed(True)
        with mock.patch.dict(os.environ, {"DOCCGEN_ALLOW_FINAL": ""}):
            with self.assertRaises(PermissionError):
                self.attempt()
        self.assertFalse((self.root / "final").exists())

    def test_the_variable_allows_it_and_other_runs_do_not_need_it(self):
        run_experiment.check_final_allowed(False)
        with mock.patch.dict(os.environ, {"DOCCGEN_ALLOW_FINAL": "1"}):
            run_experiment.check_final_allowed(True)


class OneMachine(unittest.TestCase):
    def runs(self, **different):
        base = {"machine": {"hostname": "vm", "gpu": "L4"}, "environment": {"gpu": "L4, 1, 2"}}
        return {arm: {"meta": different.get(arm, base)} for arm in pilot_report.ARMS}

    def test_one_machine_is_accepted_including_older_runs_without_the_field(self):
        self.assertEqual(pilot_report.same_machine(self.runs()), {"hostname": "vm", "gpu": "L4"})
        old = {arm: {"meta": {"environment": {"gpu": "RTX 4050, 610.88, 6141 MiB"}}} for arm in pilot_report.ARMS}
        self.assertEqual(pilot_report.same_machine(old), {"hostname": None, "gpu": "RTX 4050"})

    def test_a_different_host_gpu_or_missing_record_stops_the_report(self):
        for other in ({"machine": {"hostname": "vm2", "gpu": "L4"}, "environment": {}},
                      {"machine": {"hostname": "vm", "gpu": "T4"}, "environment": {}},
                      {"environment": {"gpu": "L4, 1, 2"}}):
            with self.assertRaisesRegex(SystemExit, "REFUSING"):
                pilot_report.same_machine(self.runs(raw=other))


if __name__ == "__main__":
    unittest.main()
