"""Tests for the VM pipeline. No GPU, no cloud: gcloud, sudo, nvidia-smi and the model run are fakes.

    python -B -m unittest discover -s vm
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

VM = Path(__file__).resolve().parent
REPO = VM.parent
sys.path[:0] = [str(VM), str(REPO)]
import queue_logic  # noqa: E402

PILOT = ("raw", "c_oracle", "b1_k1", "b2_k3", "b3_k10")
CONFIG = {"model_path": "model", "data_dir": "data", "docs_root": "docs", "split": "ood", "part": "valid",
          "arm": "raw", "n": 2}


def find_bash():
    """Git Bash on Windows (not the WSL launcher in System32)."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    for parent in Path(git).resolve().parents if git else []:
        if (parent / "bin" / "bash.exe").is_file():
            return str(parent / "bin" / "bash.exe")
    return None


BASH = find_bash()
POWERSHELL = shutil.which("powershell") if os.name == "nt" else None


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def git(root, *args):
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(command, cwd=root, capture_output=True, text=True, check=True).stdout.strip()


class Sandbox(unittest.TestCase):
    """A throwaway repository with a copy of vm/ and fake commands."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        shutil.copytree(VM, self.root / "vm", ignore=shutil.ignore_patterns("__pycache__", "vm.env", "env_lock_*"))
        self.bin = self.root / "bin"
        self.calls = self.root / "calls.txt"
        for name, part in (("a", "valid"), ("b", "valid"), ("locked", "test")):
            write(self.root / "configs" / f"{name}.json", json.dumps(CONFIG | {"part": part}))
        write(self.root / "model" / "DOWNLOAD_INFO.json", "{}")
        (self.root / "docs").mkdir()
        git(self.root, "init", "-q")
        git(self.root, "commit", "-q", "--allow-empty", "-m", "sandbox")
        self.head = git(self.root, "rev-parse", "HEAD")

    def output(self, name, config=None, done=("t1", "t2"), summary=True, tail="", commit=None):
        from evaluation.run_experiment import load_config
        folder = self.root / "outputs" / "experiments" / name
        folder.mkdir(parents=True, exist_ok=True)
        loaded = config or load_config(self.root / "configs" / "a.json")
        loaded.pop("_paths", None)
        write(folder / "meta.json", json.dumps({"config": loaded, "task_ids": ["t1", "t2"],
                                                "environment": {"git": {"commit": commit or self.head}}}))
        write(folder / "results.jsonl", "".join(json.dumps({"id": i}) + "\n" for i in done) + tail)
        if summary:
            write(folder / "summary.json", json.dumps({"tasks": 2, "status": {}}))
        return folder

    def decide(self, name, config="configs/a.json", final=False, allow=False):
        return queue_logic.decide(config, name, final, allow, root=self.root)


class Queue(Sandbox):
    def parse(self, text):
        return queue_logic.parse_queue(write(self.root / "q.txt", text), root=self.root)

    def test_comments_blanks_crlf_and_bom(self):
        jobs = self.parse("\ufeff# header\r\n\r\nconfigs/a.json  one   # note\r\nconfigs/locked.json two --final\r\n")
        self.assertEqual(jobs, [("configs/a.json", "one", False), ("configs/locked.json", "two", True)])

    def test_bad_lines_are_all_reported(self):
        for text, message in (("configs/a.json", "expected"), ("configs/a.json x --resume", "expected"),
                              ("configs/none.json x", "no such config"), ("configs/a.json ../x", "plain directory"),
                              ("configs/a.json x\nconfigs/b.json x", "used twice"), ("# only a comment", "no jobs")):
            with self.assertRaisesRegex(ValueError, message):
                self.parse(text)

    def test_example_queue_is_the_five_pilot_arms_in_order(self):
        jobs = queue_logic.parse_queue(VM / "example_queue.txt", root=REPO)
        self.assertEqual(jobs, [(f"configs/qwen25coder3b_{a}_pilot150.json", f"vm_pilot150_{a}", False) for a in PILOT])

    def test_ir_queue_is_the_three_ablation_arms(self):
        jobs = queue_logic.parse_queue(VM / "ir_queue.txt", root=REPO)
        self.assertEqual(jobs, [(f"configs/qwen25coder3b_ir_k{k}_pilot150.json", f"vm_pilot150_ir_k{k}", False)
                                for k in (1, 3, 10)])


class Decide(Sandbox):
    def test_fresh_resume_and_skip(self):
        self.assertEqual(self.decide("new"), "fresh")
        (self.root / "outputs" / "experiments" / "empty").mkdir(parents=True)
        self.assertEqual(self.decide("empty"), "resume")
        self.output("done")
        self.assertEqual(self.decide("done"), "skip")
        self.output("half", done=("t1",), summary=False, tail='{"id": "t2", "outp')
        self.assertEqual(self.decide("half"), "resume")
        self.output("unscored", summary=False)
        self.assertEqual(self.decide("unscored"), "resume")

    def test_a_meta_file_cut_off_before_any_result_is_set_aside(self):
        folder = self.root / "outputs" / "experiments" / "cut"
        write(folder / "meta.json", '{"config": ')
        self.assertEqual(self.decide("cut"), "resume")
        self.assertTrue((folder / "meta.json.broken").exists())
        self.assertFalse((folder / "meta.json").exists())

    def test_an_output_holding_a_different_run_is_not_skipped(self):
        self.output("other")
        write(self.root / "configs" / "b.json", json.dumps(CONFIG | {"n": 3}))
        self.assertIn("different config", self.decide("other", "configs/b.json"))

    def test_complete_results_of_another_commit_are_stale_not_skipped(self):
        folder = self.output("old", commit="0" * 40)
        before = (folder / "meta.json").read_bytes()
        answer = self.decide("old")
        self.assertTrue(answer.startswith("stale_complete:"), answer)
        self.assertIn("0" * 40, answer)
        self.assertIn(self.head, answer)
        self.assertIn("new output name", answer)
        self.assertEqual((folder / "meta.json").read_bytes(), before)
        write(folder / "meta.json", json.dumps(json.loads(before) | {"environment": {}}))  # commit unknown
        self.assertTrue(self.decide("old").startswith("stale_complete:"))
        self.output("half_old", done=("t1",), summary=False, commit="0" * 40)
        self.assertEqual(self.decide("half_old"), "resume")  # run_experiment itself refuses this resume

    def test_final_and_test_split_are_refused(self):
        for config, final in (("configs/a.json", True), ("configs/locked.json", False), ("configs/locked.json", True)):
            self.assertTrue(self.decide("x", config, final).startswith("refuse:"))
        self.assertEqual(self.decide("x", "configs/locked.json", True, allow=True), "fresh")
        self.assertIn("needs --final", self.decide("x", "configs/locked.json", False, allow=True))


FAKE_PYTHON = """#!/usr/bin/env bash
case "$*" in
  *"-m unittest"*) echo "tests" >> "$CALLS"; [ -n "${FAKE_TEST_HANG:-}" ] && exec sleep 60
      exit "${FAKE_TEST_RC:-0}" ;;
  *"-m evaluation.pilot_preflight"*) echo "preflight $*" >> "$CALLS"
      [ "${FAKE_PREFLIGHT_RC:-0}" = 0 ] || echo "preflight problems: p2 raw: model revision is wrong" >&2
      exit "${FAKE_PREFLIGHT_RC:-0}" ;;
  *"-m evaluation.run_experiment"*)
      echo "run $* ALLOW=${DOCCGEN_ALLOW_FINAL:-unset}" >> "$CALLS"
      case "$*" in *"experiments/${FAKE_HANG:-none}"*) exec sleep 60 ;; esac
      exec "$REAL_PYTHON" -B "$FAKE_RUN" "$@" ;;
esac
PYTHONPATH="$REAL_REPO" exec "$REAL_PYTHON" "$@"
"""

FAKE_RUN = """import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.environ["REAL_REPO"])
from evaluation.run_experiment import load_config
args = sys.argv
config = load_config(args[args.index("--config") + 1])
config.pop("_paths")
if config["arm"] == "oracle":
    sys.exit(1)
out = Path(args[args.index("--output") + 1])
out.mkdir(parents=True, exist_ok=True)
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
(out / "meta.json").write_text(json.dumps({"config": config, "task_ids": ["t1", "t2"],
                                           "environment": {"git": {"commit": commit}}}), encoding="utf-8")
(out / "results.jsonl").write_text('{"id": "t1"}\\n{"id": "t2"}\\n', encoding="utf-8")
(out / "summary.json").write_text(json.dumps({"tasks": 2, "status": {}}), encoding="utf-8")
"""


class PromptQueue(unittest.TestCase):
    def test_prompt_ab_queue_is_the_15_pilot_jobs_in_order(self):
        jobs = queue_logic.parse_queue(VM / "prompt_ab_queue.txt", root=REPO)
        self.assertEqual(jobs, [(f"configs/qwen25coder3b_{a}_p{v}_pilot150.json", f"vm_pab_p{v}_{a}", False)
                                for v in (0, 1, 2) for a in PILOT])
        self.assertFalse(any("smoke" in config for config, _, _ in jobs))


class FullValidQueues(unittest.TestCase):
    def test_eight_jobs_per_prompt_in_order(self):
        arms = (*PILOT, "ir_k1", "ir_k3", "ir_k10")
        for prompt in ("p1", "p0"):
            jobs = queue_logic.parse_queue(VM / f"full_valid_{prompt}_queue.txt", root=REPO)
            self.assertEqual(jobs, [(f"configs/qwen25coder3b_{a}_{prompt}_valid675.json", f"vm_full_{prompt}_{a}",
                                     False) for a in arms])


@unittest.skipUnless(BASH, "needs bash")
class Shell(Sandbox):
    def setUp(self):
        super().setUp()
        gcloud = ('echo "gcloud $*" >> "$CALLS"; cat > /dev/null\n'
                  'if [ -n "${FAKE_GCLOUD_HANG:-}" ]; then case "$*" in *"$FAKE_GCLOUD_HANG"*) sleep 60 ;; esac; fi\n'
                  'if [ -n "${FAKE_GCLOUD_FAIL:-}" ]; then case "$*" in *"$FAKE_GCLOUD_FAIL"*) exit 1 ;; esac; fi')
        for name, body in (("gcloud", gcloud),
                           ("sudo", 'echo "sudo $*" >> "$CALLS"'),
                           ("nvidia-smi", 'echo "${FAKE_GPU:-0}"'),
                           ("pgrep", 'exit "${FAKE_PGREP_RC:-1}"'),
                           ("flock", 'exit "${FAKE_FLOCK_RC:-0}"'),
                           ("fakepython", None)):
            text = FAKE_PYTHON if body is None else f"#!/usr/bin/env bash\n{body}\n"
            write(self.bin / name, text).chmod(0o755)
        write(self.root / "fake_run.py", FAKE_RUN)
        write(self.root / "just_booted", "600.00 1.00\n")  # not this computer's real uptime
        write(self.root / "vm" / "vm.env",
              'BUCKET="gs://bkt/"\r\nDOCCGEN_MODEL_PATH="{0}/model"\r\nDOCCGEN_DOCS_ROOT="{0}/docs"\r\n'
              'HF_HOME="{0}/hf"\r\nALLOW_FINAL=1\r\n'.format(self.root.as_posix()))

    def bash(self, script, *args, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DOCCGEN_", "ALLOW_", "NO_SHUT", "QUEUE_", "GIT_"))}
        env |= {"CALLS": self.calls.as_posix(), "REAL_PYTHON": Path(sys.executable).as_posix(),
                "REAL_REPO": str(REPO), "FAKE_RUN": (self.root / "fake_run.py").as_posix(),
                "VM_PYTHON": (self.bin / "fakepython").as_posix(), "IDLE_SAMPLE_SECONDS": "0",
                "IDLE_STATE": (self.root / "idle").as_posix(),
                "UPTIME_FILE": (self.root / "just_booted").as_posix()} | extra
        self.calls.write_bytes(b"")
        launcher = 'd="$1"; command -v cygpath >/dev/null && d="$(cygpath -u "$d")"; export PATH="$d:$PATH"; shift; exec bash "$@"'
        done = subprocess.run([BASH, "-c", launcher, "_", self.bin.as_posix(), (self.root / script).as_posix(), *args],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120,
                              stdin=subprocess.DEVNULL)
        return done, self.calls.read_text(encoding="utf-8").splitlines()

    def queue(self, text, **extra):
        write(self.root / "q.txt", text)
        return self.bash("vm/run_queue.sh", "q.txt", **extra)

    def prompt_queue(self, weights=b"weights", **extra):
        """The real prompt_ab_queue.pre.sh and hash_weights, with one sandbox job."""
        if weights is not None:
            (self.root / "model" / "model.safetensors").write_bytes(weights)
        queue = write(self.root / "vm" / "prompt_ab_queue.txt", "configs/a.json one\n")
        return self.bash("vm/run_queue.sh", queue.as_posix(), **extra)

    def stopped_before_any_job(self, done, calls, why):
        self.assertNotEqual(done.returncode, 0, done.stdout)
        summary = next((self.root / "outputs" / "logs").glob("queue_*.summary.txt")).read_text(encoding="utf-8")
        self.assertIn("state: preflight_failed", summary)
        self.assertIn("reason: the queue preflight failed:", summary)
        self.assertIn(why, summary)
        self.assertIn("tests: not run; no job was run", summary)
        self.assertFalse(any(c == "tests" or c.startswith("run ") for c in calls))
        self.assertTrue(any("rsync --recursive outputs gs://bkt/" in c for c in calls))
        self.assertEqual(calls[-1], "sudo shutdown -h now")

    def test_a_missing_weights_hash_is_written_before_the_first_job(self):
        record = self.root / "model" / "WEIGHTS_SHA256.json"
        done, calls = self.prompt_queue(NO_SHUTDOWN="1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(list(json.loads(record.read_text(encoding="utf-8"))), ["model.safetensors"])
        self.assertIn("written:", done.stdout)
        order = [c.split()[0] for c in calls if c.split()[0] in ("preflight", "tests", "run")]
        self.assertEqual(order, ["preflight", "tests", "run"])
        self.assertIn("--prompt-ab --allow-existing", next(c for c in calls if c.startswith("preflight ")))
        before = record.read_bytes()
        done, _ = self.prompt_queue(NO_SHUTDOWN="1")  # the next boot
        self.assertIn("verified:", done.stdout)
        self.assertEqual(record.read_bytes(), before)

    def test_a_weights_hash_mismatch_stops_the_queue_and_keeps_the_record(self):
        record = write(self.root / "model" / "WEIGHTS_SHA256.json", '{"model.safetensors": "0"}')
        done, calls = self.prompt_queue()
        self.stopped_before_any_job(done, calls, "does not match the files")
        self.assertEqual(record.read_text(encoding="utf-8"), '{"model.safetensors": "0"}')
        self.assertFalse(any(c.startswith("preflight ") for c in calls))

    def test_weights_that_cannot_be_hashed_stop_the_queue(self):
        done, calls = self.prompt_queue(weights=None)
        self.stopped_before_any_job(done, calls, "No .safetensors files")

    def test_a_failing_preflight_stops_the_queue_and_says_why(self):
        done, calls = self.prompt_queue(FAKE_PREFLIGHT_RC="1")
        self.stopped_before_any_job(done, calls, "model revision is wrong")

    def test_every_queue_runs_its_own_hook_and_no_other(self):
        (self.root / "model" / "model.safetensors").write_bytes(b"weights")
        wanted = {"prompt_ab_queue": "--prompt-ab", "full_valid_p1_queue": "--full-valid",
                  "full_valid_p0_queue": "--full-valid", "example_queue": None}
        for name, flag in wanted.items():
            # Each hook is marked, so that running another queue's hook would show.
            hook = self.root / "vm" / f"{name}.pre.sh"
            if hook.exists():
                marked = f'echo "hook {name}" >> "$CALLS"\n' + hook.read_text(encoding="utf-8")
                write(hook, marked)
        for name, flag in wanted.items():
            queue = write(self.root / "vm" / f"{name}.txt", f"configs/a.json {name}\n")
            done, calls = self.bash("vm/run_queue.sh", queue.as_posix(), NO_SHUTDOWN="1",
                                    QUEUE_RUN_ID=name.replace("_", "-"))
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertEqual([c for c in calls if c.startswith("hook ")], [f"hook {name}"] if flag else [])
            checks = [c for c in calls if c.startswith("preflight ")]
            self.assertEqual(len(checks), 1 if flag else 0)
            if flag:
                self.assertIn(f"{flag} --allow-existing", checks[0])

    def test_runs_backs_up_shuts_down_and_skips_when_repeated(self):
        done, calls = self.queue("configs/a.json one\nconfigs/b.json two\n")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("done (2): one two", done.stdout)
        self.assertEqual(calls.index("tests"), 1)  # after the bucket write check, before any job
        self.assertEqual(len([c for c in calls if c.startswith("run ")]), 2)
        self.assertTrue(any("rsync --recursive outputs/experiments/one gs://bkt/" in c for c in calls))
        self.assertTrue(any("rsync --recursive outputs gs://bkt/" in c for c in calls))
        self.assertFalse(any("--delete" in c for c in calls))
        self.assertEqual(calls[-1], "sudo shutdown -h now")
        self.assertTrue(list((self.root / "outputs" / "logs").glob("queue_*.log")))

        done, calls = self.queue("configs/a.json one\nconfigs/b.json two\n", NO_SHUTDOWN="1")
        self.assertIn("skipped, already complete (2): one two", done.stdout)
        self.assertFalse(any(c.startswith(("run ", "sudo")) for c in calls))

    def test_a_partial_job_is_resumed(self):
        self.output("one", done=("t1",), summary=False)
        done, calls = self.queue("configs/a.json one\n", NO_SHUTDOWN="1")
        self.assertIn("--resume", next(c for c in calls if c.startswith("run ")), done.stdout)

    def test_failing_tests_abort_the_queue_but_still_back_up_and_shut_down(self):
        done, calls = self.queue("configs/a.json one\n", FAKE_TEST_RC="1")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("FAILED; no job was run", done.stdout)
        self.assertFalse(any(c.startswith("run ") for c in calls))
        self.assertEqual(calls[-1], "sudo shutdown -h now")

    def test_a_failed_job_does_not_stop_the_queue(self):
        write(self.root / "configs" / "b.json", json.dumps(CONFIG | {"arm": "oracle"}))
        done, calls = self.queue("configs/b.json bad\nconfigs/a.json good\n", NO_SHUTDOWN="1")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("done (1): good", done.stdout)
        self.assertIn("failed or refused (1): bad", done.stdout)

    def test_final_needs_allow_final_on_the_command_line(self):
        text = "configs/locked.json final --final\nconfigs/a.json one\n"
        done, calls = self.queue(text, NO_SHUTDOWN="1")  # vm.env says ALLOW_FINAL=1: ignored
        self.assertIn("failed or refused (1): final", done.stdout)
        self.assertEqual([c for c in calls if "--final" in c], [])
        shutil.rmtree(self.root / "outputs" / "experiments")
        done, calls = self.queue(text, NO_SHUTDOWN="1", ALLOW_FINAL="1")
        runs = [c for c in calls if c.startswith("run ")]
        self.assertEqual(len(runs), 2, done.stdout)
        self.assertIn("--final ALLOW=1", runs[0])
        self.assertIn("ALLOW=unset", runs[1])  # the permission does not carry over to other jobs

    def logs(self):
        return self.root / "outputs" / "logs"

    def summary(self, run_id="*"):
        found = sorted(self.logs().glob(f"queue_{run_id}.summary.txt"))
        self.assertEqual(len(found), 1, found)
        return found[0].read_text(encoding="utf-8")

    def assert_setup_error(self, done, calls, reason, backed_up=True):
        self.assertEqual(done.returncode, 2, done.stdout)
        text = self.summary()
        self.assertIn("state: setup_error", text)
        self.assertRegex(text, reason)
        log = next(self.logs().glob("queue_*Z.log")).read_text(encoding="utf-8")
        self.assertRegex(log, reason)
        self.assertEqual(any("rsync --recursive outputs gs://bkt/" in c for c in calls), backed_up, calls)
        self.assertEqual(calls[-1], "sudo shutdown -h now")
        self.assertFalse(any(c.startswith(("run ", "tests")) for c in calls))

    def reset_logs(self):
        shutil.rmtree(self.logs(), ignore_errors=True)

    def test_every_early_error_writes_a_summary_backs_up_and_shuts_down(self):
        self.assert_setup_error(*self.queue("configs/none.json x\n"), "no such config")
        self.reset_logs()
        self.assert_setup_error(*self.bash("vm/run_queue.sh", "missing.txt"), "no such queue file: missing.txt")
        for broken, reason in (("model/DOWNLOAD_INFO.json", "no DOWNLOAD_INFO.json"), ("docs", "no docs directory")):
            self.reset_logs()
            path = self.root / broken
            path.rename(path.with_name("away"))
            self.assert_setup_error(*self.queue("configs/a.json one\n"), reason)
            path.with_name("away").rename(path)
        self.reset_logs()
        self.assert_setup_error(*self.queue("configs/a.json one\n", FAKE_GCLOUD_FAIL="write_check"), "cannot write to gs://bkt")

    def test_an_unusable_vm_env_still_gets_a_summary_and_a_shutdown(self):
        env = self.root / "vm" / "vm.env"
        for text, reason in ((None, "missing .*vm.env"), ('BUCKET="gs://bkt\n', "cannot read .*vm.env"),
                             ("X=$NOT_SET_ANYWHERE\n", "error while reading")):
            self.reset_logs()
            if text is None:
                env.rename(env.with_name("away"))
            else:
                write(env, text)
            self.assert_setup_error(*self.queue("configs/a.json one\n"), reason, backed_up=False)

    def test_no_shutdown_is_honoured_after_an_early_error(self):
        done, calls = self.queue("configs/none.json x\n", NO_SHUTDOWN="1")
        self.assertEqual(done.returncode, 2)
        self.assertIn("state: setup_error", self.summary())
        self.assertFalse(any(c.startswith("sudo") for c in calls))

    def test_a_second_queue_is_refused_while_one_holds_the_lock(self):
        done, calls = self.queue("configs/a.json one\n", FAKE_FLOCK_RC="1")
        self.assertEqual((done.returncode, calls), (2, []))  # above all: the first queue's VM is not shut down
        self.assertIn("already running", done.stderr)
        self.assertTrue(list((self.root / "outputs" / "logs").glob("queue_refused_*.log")))

    def test_idle_stop_matches_the_queue_shell_only(self):
        script = (VM / "idle_stop.sh").read_text(encoding="utf-8")
        pattern = re.search(r"^QUEUE_PROCESS='(.*)'$", script, re.M).group(1)
        for running in ("bash vm/run_queue.sh vm/q.txt", "/usr/bin/bash /home/u/doccgen/repo/vm/run_queue.sh q"):
            self.assertRegex(running, pattern)
        for other in ("tmux new-session -d -s doccgen env NO_SHUTDOWN=0 bash vm/run_queue.sh 'q'",
                      "vim vm/run_queue.sh", "bash vm/idle_stop.sh"):
            self.assertIsNone(re.search(pattern, other), other)

    def setting(self, line):
        with (self.root / "vm" / "vm.env").open("ab") as handle:
            handle.write(f"{line}\r\n".encode("utf-8"))

    def test_a_job_over_the_time_limit_fails_is_backed_up_and_the_queue_goes_on(self):
        self.setting("JOB_TIMEOUT_HOURS=0.001")  # 3.6 seconds
        (self.root / "outputs" / "experiments" / "slow").mkdir(parents=True)  # something to back up
        started = time.monotonic()
        done, calls = self.queue("configs/a.json slow\nconfigs/b.json quick\n", NO_SHUTDOWN="1", FAKE_HANG="slow")
        self.assertLess(time.monotonic() - started, 45, done.stdout)  # the job would sleep for 60
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("timed out after 0.001 h", done.stdout)
        self.assertIn("failed or refused (1): slow[timeout]", done.stdout)
        self.assertIn("done (1): quick", done.stdout)
        self.assertTrue(any("rsync --recursive outputs/experiments/slow gs://bkt/" in c for c in calls))

    def test_the_time_limit_must_be_a_number(self):
        self.setting("JOB_TIMEOUT_HOURS=6h")
        self.assert_setup_error(*self.queue("configs/a.json one\n"), "JOB_TIMEOUT_HOURS must be a number")

    def test_a_test_suite_over_the_time_limit_counts_as_failed(self):
        self.setting("TESTS_TIMEOUT_MINUTES=0.05")  # 3 seconds
        started = time.monotonic()
        done, calls = self.queue("configs/a.json one\n", FAKE_TEST_HANG="1")
        self.assertLess(time.monotonic() - started, 45, done.stdout)
        self.assertEqual(done.returncode, 1)
        text = self.summary()
        self.assertIn("state: tests_failed", text)
        self.assertIn("timed out after 0.05 min", text)
        self.assertFalse(any(c.startswith("run ") for c in calls))
        self.assertEqual(calls[-1], "sudo shutdown -h now")

    def test_zero_means_no_limit(self):
        self.setting("TESTS_TIMEOUT_MINUTES=0")
        self.setting("BACKUP_TIMEOUT_MINUTES=0")
        done, _ = self.queue("configs/a.json one\n", NO_SHUTDOWN="1")
        self.assertEqual(done.returncode, 0, done.stdout)

    def test_new_time_limits_must_be_numbers(self):
        self.setting("BACKUP_TIMEOUT_MINUTES=ten")
        done, calls = self.queue("configs/a.json one\n")
        self.assert_setup_error(done, calls, "BACKUP_TIMEOUT_MINUTES must be a number")

    def test_a_hung_backup_is_logged_and_the_queue_goes_on(self):
        self.setting("BACKUP_TIMEOUT_MINUTES=0.03")  # about 2 seconds
        started = time.monotonic()
        done, calls = self.queue("configs/a.json one\nconfigs/b.json two\n", FAKE_GCLOUD_HANG="experiments/one")
        self.assertLess(time.monotonic() - started, 45, done.stdout)
        self.assertIn("backup of outputs/experiments/one timed out after 0.03 min", done.stdout)
        self.assertIn("done (2): one two", done.stdout)
        self.assertEqual(calls[-1], "sudo shutdown -h now")

    def test_run_id_names_the_files_and_the_summary_records_the_run(self):
        done, _ = self.queue("configs/a.json one\n", NO_SHUTDOWN="1", QUEUE_RUN_ID="job-7_a")
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertTrue((self.logs() / "queue_job-7_a.log").is_file())
        text = self.summary("job-7_a")
        for line in ("state: completed", "run_id: job-7_a", f"git: {self.head}", "tests: passed"):
            self.assertIn(line, text)
        self.assertRegex(text, r"queue: .*/q\.txt")
        self.assertRegex(text, r"started: \d{4}-\d\d-\d\dT[\d:]{8}Z")
        self.assertRegex(text, r"ended: \d{4}-\d\d-\d\dT[\d:]{8}Z")
        self.queue("configs/a.json one\n", NO_SHUTDOWN="1", QUEUE_RUN_ID="job-7_a")
        self.assertEqual(len(list(self.logs().glob("queue_job-7_a.summary.txt.previous-*"))), 1)

    def test_a_bad_run_id_is_a_setup_error(self):
        for bad in ("../x", "a b", "x" * 65):
            self.reset_logs()
            done, calls = self.queue("configs/a.json one\n", QUEUE_RUN_ID=bad)
            self.assert_setup_error(done, calls, "QUEUE_RUN_ID must be")

    def progress(self, run_id):
        return json.loads((self.logs() / "progress.json").read_text(encoding="utf-8"))

    def test_progress_is_written_and_uploaded_and_upload_failures_are_harmless(self):
        write(self.root / "configs" / "b.json", json.dumps(CONFIG | {"arm": "oracle"}))
        done, calls = self.queue("configs/b.json bad\nconfigs/a.json good\n", NO_SHUTDOWN="1", QUEUE_RUN_ID="p1",
                                 FAKE_GCLOUD_FAIL="/progress/")
        self.assertIn("done (1): good", done.stdout)
        self.assertIn("progress upload failed", done.stdout)
        uploads = [c for c in calls if "/progress/p1.json" in c]
        self.assertEqual(len(uploads), 4, calls)  # after the tests, after each of two jobs, at the end
        self.assertLess(calls.index("tests"), calls.index(uploads[0]))
        final = self.progress("p1")
        self.assertEqual({k: final[k] for k in ("run_id", "total_jobs", "done", "skipped", "failed", "current_job", "state")},
                         {"run_id": "p1", "total_jobs": 2, "done": ["good"], "skipped": [], "failed": ["bad"],
                          "current_job": None, "state": "completed"})
        self.assertRegex(final["updated_at"], r"Z$")

    def test_progress_names_the_job_that_is_next(self):
        self.setting("JOB_TIMEOUT_HOURS=0.001")
        keep = 'case "$*" in *progress*) cat outputs/logs/progress.json >> "$CALLS.progress" ;; esac\n'
        gcloud = self.bin / "gcloud"
        write(gcloud, gcloud.read_text(encoding="utf-8").replace("cat > /dev/null\n", "cat > /dev/null\n" + keep))
        self.queue("configs/a.json one\nconfigs/b.json two\n", NO_SHUTDOWN="1")
        seen = [json.loads(line) for line in Path(f"{self.calls}.progress").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(p["current_job"], p["state"]) for p in seen],
                         [("one", "running"), ("two", "running"), (None, "running"), (None, "completed")])

    def test_a_stale_complete_job_fails_and_is_left_alone(self):
        folder = self.output("old", commit="0" * 40)
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        done, calls = self.queue("configs/a.json old\n", NO_SHUTDOWN="1")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("stale_complete:", done.stdout)
        self.assertIn("failed or refused (1): old[stale_complete]", done.stdout)
        self.assertIn("state: completed", done.stdout)
        self.assertFalse(any(c.startswith("run ") for c in calls))
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)

    def test_launch_fails_when_a_session_already_exists(self):
        for has, code in (("0", 1), ("1", 0)):
            write(self.bin / "tmux", f'#!/usr/bin/env bash\necho "tmux $*" >> "$CALLS"\n[ "$1" = has-session ] && exit {has}\nexit 0\n').chmod(0o755)
            write(self.root / "q.txt", "configs/a.json one\n")
            done, calls = self.bash("vm/launch.sh", "q.txt")
            self.assertEqual(done.returncode, code, done.stderr)
            self.assertEqual(any("new-session" in c for c in calls), code == 0)
        self.assertNotIn("NOT started", done.stderr)

    def install(self, **extra):
        # A stand-in for sudo that does the file operations as the current user.
        write(self.bin / "sudo", '#!/usr/bin/env bash\necho "sudo $*" >> "$CALLS"\n'
              'case "$1" in\n  install) shift; args=(); while [ $# -gt 0 ]; do case "$1" in -o|-g) shift 2 ;; '
              '*) args+=("$1"); shift ;; esac; done; exec install "${args[@]}" ;;\n  tee) shift; exec tee "$@" ;;\nesac\n').chmod(0o755)
        (self.root / "units").mkdir(exist_ok=True)
        return self.bash("vm/install_idle_stop.sh", GUARD_DIR=(self.root / "guard").as_posix(),
                         UNIT_DIR=(self.root / "units").as_posix(), **extra)

    def test_the_idle_guard_is_installed_outside_the_checkout(self):
        self.setting("IDLE_MINUTES=7")
        done, calls = self.install()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        guard = self.root / "guard"
        self.assertEqual(sorted(p.name for p in guard.iterdir()), ["VERSION", "guard.env", "idle_stop.sh"])
        self.assertEqual((guard / "idle_stop.sh").read_bytes(), (VM / "idle_stop.sh").read_bytes().replace(b"\r\n", b"\n"))
        settings = (guard / "guard.env").read_text(encoding="utf-8")
        for line in ("DOCCGEN_REPO=", "BUCKET=gs://bkt/", "IDLE_MINUTES=7"):
            self.assertIn(line, settings)
        self.assertNotIn("DOCCGEN_MODEL_PATH", settings)
        for name in ("idle_stop.sh", "guard.env", "VERSION"):
            self.assertTrue(any(f"-o root -g root" in c and c.endswith(f"/guard/{name}") for c in calls), calls)
        unit = (self.root / "units" / "doccgen-idle.service").read_text(encoding="utf-8")
        self.assertIn("/guard/idle_stop.sh", unit)
        self.assertNotIn("vm/idle_stop.sh", unit)
        version = re.search(r"installed idle guard version ([0-9a-f]{12})", done.stdout).group(1)
        self.assertIn(version, (guard / "VERSION").read_text(encoding="utf-8"))
        self.assertIn("sudo systemctl enable --now doccgen-idle.timer", calls)

    def test_the_installed_guard_works_without_the_repository(self):
        self.setting("MAX_UPTIME_HOURS=2")
        self.assertEqual(self.install()[0].returncode, 0)
        write(self.root / "outputs" / "x", "result")
        write(self.root / "uptime", f"{3 * 3600} 1\n")
        uptime = (self.root / "uptime").as_posix()
        shutil.rmtree(self.root / "vm")  # a checkout of a branch without vm/
        write(self.bin / "sudo", '#!/usr/bin/env bash\necho "sudo $*" >> "$CALLS"\n')
        done, calls = self.bash("guard/idle_stop.sh", UPTIME_FILE=uptime)
        self.assertIn("up for more than 2 h", done.stdout, done.stderr)
        self.assertIn("/outputs gs://bkt/", calls[0])
        self.assertEqual(calls[-1], "sudo -n shutdown -h now")
        shutil.rmtree(self.root / "outputs")  # the repository is gone altogether
        done, calls = self.bash("guard/idle_stop.sh", UPTIME_FILE=uptime)
        self.assertEqual(calls, ["sudo -n shutdown -h now"], done.stderr)
        done, _ = self.bash("guard/idle_stop.sh", FAKE_PGREP_RC="0")
        self.assertIn("busy", done.stdout, done.stderr)

    def test_the_installer_needs_a_bucket(self):
        write(self.root / "vm" / "vm.env", "IDLE_MINUTES=5\n")
        done, calls = self.install()
        self.assertEqual(done.returncode, 1)
        self.assertIn("BUCKET is not set", done.stderr)
        self.assertEqual(calls, [])

    def up(self, hours, **extra):
        write(self.root / "uptime", f"{hours * 3600:.2f} 1.00\n")
        (self.root / "outputs").mkdir(exist_ok=True)
        return self.bash("vm/idle_stop.sh", UPTIME_FILE=(self.root / "uptime").as_posix(), **extra)

    def test_maximum_uptime_backs_up_and_shuts_down_even_when_busy(self):
        done, calls = self.up(25, FAKE_PGREP_RC="0", FAKE_GPU="90")
        self.assertIn("up for more than 24 h", done.stdout, done.stderr)
        self.assertTrue(calls[0].startswith("gcloud storage rsync --recursive"), calls)
        self.assertEqual(calls[-1], "sudo -n shutdown -h now")
        done, calls = self.up(23, FAKE_PGREP_RC="0")
        self.assertIn("busy", done.stdout)
        self.assertEqual(calls, [])

    def test_maximum_uptime_is_configurable(self):
        self.setting("MAX_UPTIME_HOURS=2")
        self.assertEqual(self.up(3, FAKE_PGREP_RC="0")[1][-1], "sudo -n shutdown -h now")
        self.setting("MAX_UPTIME_HOURS=0")  # no limit
        self.assertEqual(self.up(1000, FAKE_PGREP_RC="0")[1], [])
        self.setting("MAX_UPTIME_HOURS=soon")  # falls back to 24
        self.assertEqual(self.up(23, FAKE_PGREP_RC="0")[1], [])
        self.assertIn("using 24", self.up(25)[0].stdout)

    def test_idle_stop(self):
        self.assertIn("busy", self.bash("vm/idle_stop.sh", FAKE_PGREP_RC="0")[0].stdout)
        self.assertIn("busy", self.bash("vm/idle_stop.sh", FAKE_GPU="35")[0].stdout)
        done, calls = self.bash("vm/idle_stop.sh")
        self.assertIn("idle for 0 of 30", done.stdout)
        self.assertEqual(calls, [])
        done, calls = self.bash("vm/idle_stop.sh", IDLE_MINUTES="0")  # vm.env sets no threshold here
        self.assertEqual(calls[-1], "sudo -n shutdown -h now", done.stdout + done.stderr)


FAKE_GCLOUD = r"""import json, os, shutil, sys
from pathlib import Path
args, bucket = sys.argv[1:], Path(os.environ["FAKE_BUCKET"])
with open(os.environ["CALLS"], "a", encoding="utf-8") as log:
    log.write(" ".join(args) + "\n")
local = lambda url: bucket / url.split("/", 3)[3]
if args[:3] == ["compute", "instances", "list"]:
    print(json.dumps([{"name": "vm1", "zone": "https://x/projects/p/zones/asia-east1-b"}]))
elif args[:2] == ["storage", "ls"]:
    for child in sorted(local(args[2]).iterdir()):
        print(args[2].rstrip("/") + "/" + child.name + ("/" if child.is_dir() else ""))
elif args[:2] == ["storage", "cp"]:
    source = local(args[-2]); shutil.copytree(source, Path(args[-1]) / source.name)
"""


@unittest.skipUnless(POWERSHELL, "needs Windows PowerShell")
class Laptop(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        write(self.root / "bin" / "fake_gcloud.py", FAKE_GCLOUD)
        write(self.root / "bin" / "gcloud.cmd", f'@"{sys.executable}" "%~dp0fake_gcloud.py" %*\r\n')

    def powershell(self, script, *args):
        env = os.environ | {"PATH": str(self.root / "bin") + os.pathsep + os.environ["PATH"],
                            "CALLS": str(self.root / "calls.txt"), "FAKE_BUCKET": str(self.root / "bucket")}
        done = subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(VM / script), *args],
                              capture_output=True, text=True, errors="replace", env=env, timeout=120,
                              stdin=subprocess.DEVNULL)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return (self.root / "calls.txt").read_text(encoding="utf-8")

    def test_fetch_never_overwrites_a_local_run(self):
        runs = self.root / "bucket" / "host1" / "experiments"
        write(runs / "new" / "meta.json", "remote")
        write(runs / "mine" / "meta.json", "remote")
        write(self.root / "bucket" / "host1" / "logs" / "q.log", "log")
        local = self.root / "out"
        write(local / "experiments" / "mine" / "meta.json", "local")
        self.powershell("fetch_results.ps1", "-Bucket", "gs://bkt", "-Destination", str(local))
        self.assertEqual((local / "experiments" / "new" / "meta.json").read_text(), "remote")
        self.assertEqual((local / "experiments" / "mine" / "meta.json").read_text(), "local")

    def test_start_reads_the_zone_and_launches_in_tmux(self):
        calls = self.powershell("start_and_run.ps1", "-Instance", "vm1", "-NoShutdown")
        self.assertIn("compute instances start vm1 --zone asia-east1-b", calls)
        self.assertIn("compute ssh vm1 --zone asia-east1-b --command bash doccgen/repo/vm/launch.sh "
                      "vm/example_queue.txt no-shutdown", calls)


if __name__ == "__main__":
    unittest.main()
