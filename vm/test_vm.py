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

    def output(self, name, config=None, done=("t1", "t2"), summary=True, tail=""):
        from evaluation.run_experiment import load_config
        folder = self.root / "outputs" / "experiments" / name
        folder.mkdir(parents=True, exist_ok=True)
        loaded = config or load_config(self.root / "configs" / "a.json")
        loaded.pop("_paths", None)
        write(folder / "meta.json", json.dumps({"config": loaded, "task_ids": ["t1", "t2"]}))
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

    def test_final_and_test_split_are_refused(self):
        for config, final in (("configs/a.json", True), ("configs/locked.json", False), ("configs/locked.json", True)):
            self.assertTrue(self.decide("x", config, final).startswith("refuse:"))
        self.assertEqual(self.decide("x", "configs/locked.json", True, allow=True), "fresh")
        self.assertIn("needs --final", self.decide("x", "configs/locked.json", False, allow=True))


FAKE_PYTHON = """#!/usr/bin/env bash
case "$*" in
  *"-m unittest"*) echo "tests" >> "$CALLS"; exit "${FAKE_TEST_RC:-0}" ;;
  *"-m evaluation.run_experiment"*)
      echo "run $* ALLOW=${DOCCGEN_ALLOW_FINAL:-unset}" >> "$CALLS"
      case "$*" in *"experiments/${FAKE_HANG:-none}"*) exec sleep 60 ;; esac
      exec "$REAL_PYTHON" -B "$FAKE_RUN" "$@" ;;
esac
PYTHONPATH="$REAL_REPO" exec "$REAL_PYTHON" "$@"
"""

FAKE_RUN = """import json, os, sys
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
(out / "meta.json").write_text(json.dumps({"config": config, "task_ids": ["t1", "t2"]}), encoding="utf-8")
(out / "results.jsonl").write_text('{"id": "t1"}\\n{"id": "t2"}\\n', encoding="utf-8")
(out / "summary.json").write_text(json.dumps({"tasks": 2, "status": {}}), encoding="utf-8")
"""


@unittest.skipUnless(BASH, "needs bash")
class Shell(Sandbox):
    def setUp(self):
        super().setUp()
        for name, body in (("gcloud", 'echo "gcloud $*" >> "$CALLS"; cat > /dev/null'),
                           ("sudo", 'echo "sudo $*" >> "$CALLS"'),
                           ("nvidia-smi", 'echo "${FAKE_GPU:-0}"'),
                           ("pgrep", 'exit "${FAKE_PGREP_RC:-1}"'),
                           ("flock", 'exit "${FAKE_FLOCK_RC:-0}"'),
                           ("fakepython", None)):
            text = FAKE_PYTHON if body is None else f"#!/usr/bin/env bash\n{body}\n"
            write(self.bin / name, text).chmod(0o755)
        write(self.root / "fake_run.py", FAKE_RUN)
        write(self.root / "vm" / "vm.env",
              'BUCKET="gs://bkt/"\r\nDOCCGEN_MODEL_PATH="{0}/model"\r\nDOCCGEN_DOCS_ROOT="{0}/docs"\r\n'
              'HF_HOME="{0}/hf"\r\nALLOW_FINAL=1\r\n'.format(self.root.as_posix()))

    def bash(self, script, *args, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DOCCGEN_", "ALLOW_", "NO_SHUT"))}
        env |= {"CALLS": self.calls.as_posix(), "REAL_PYTHON": Path(sys.executable).as_posix(),
                "REAL_REPO": str(REPO), "FAKE_RUN": (self.root / "fake_run.py").as_posix(),
                "VM_PYTHON": (self.bin / "fakepython").as_posix(), "IDLE_SAMPLE_SECONDS": "0",
                "IDLE_STATE": (self.root / "idle").as_posix()} | extra
        self.calls.write_bytes(b"")
        launcher = 'd="$1"; command -v cygpath >/dev/null && d="$(cygpath -u "$d")"; export PATH="$d:$PATH"; shift; exec bash "$@"'
        done = subprocess.run([BASH, "-c", launcher, "_", self.bin.as_posix(), (self.root / script).as_posix(), *args],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120,
                              stdin=subprocess.DEVNULL)
        return done, self.calls.read_text(encoding="utf-8").splitlines()

    def queue(self, text, **extra):
        write(self.root / "q.txt", text)
        return self.bash("vm/run_queue.sh", "q.txt", **extra)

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

    def test_a_bad_queue_stops_before_anything_and_keeps_the_vm_up(self):
        done, calls = self.queue("configs/none.json x\n")
        self.assertEqual((done.returncode, calls), (2, []))

    def test_a_second_queue_is_refused_while_one_holds_the_lock(self):
        done, calls = self.queue("configs/a.json one\n", FAKE_FLOCK_RC="1")
        self.assertEqual((done.returncode, calls), (2, []))
        self.assertIn("already running", done.stderr)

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
        done, calls = self.queue("configs/a.json one\n")
        self.assertEqual((done.returncode, calls), (2, []))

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
