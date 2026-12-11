"""Job tickets: the runner, its installer and the laptop scripts, with a fake bucket, tmux and sudo.

    python -B -m unittest discover -s vm
"""
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import ticket
from test_vm import BASH, CONFIG, FAKE_PYTHON, FAKE_RUN, POWERSHELL, REPO, VM, Sandbox, git, write

# A bucket in a folder. Live objects only; "generation" counts every write.
FAKE_GCLOUD = r'''import json, os, shutil, sys
from pathlib import Path
args, bucket = sys.argv[1:], Path(os.environ["FAKE_BUCKET"])
with open(os.environ["CALLS"], "a", encoding="utf-8") as log:
    log.write("gcloud " + " ".join(args) + "\n")
index = bucket / ".index.json"
state = json.loads(index.read_text()) if index.exists() else {"count": 0, "objects": {}}
fail = os.environ.get("FAKE_GCLOUD_FAIL")
if fail and fail in " ".join(args):
    sys.exit("ERROR: injected failure")
if args[:2] == ["compute", "instances"]:
    if args[2] == "list":
        print(json.dumps([{"name": "doccgen-vm", "zone": "https://x/zones/asia-east1-b",
                           "status": os.environ.get("FAKE_VM_STATUS", "TERMINATED")}]))
    sys.exit(0)
words = [a for a in args[1:] if not a.startswith("--") and a != "-l"]
match = next((a.split("=", 1)[1] for a in args if a.startswith("--if-generation-match=")), None)
key = lambda url: url.split("/", 3)[3]
where = lambda url: bucket / key(url)
def missing():
    sys.exit("ERROR: (gcloud.storage) One or more URLs matched no objects.")
def put(url, data):
    if match == "0" and where(url).exists():
        sys.exit("ERROR: HTTPError 412: precondition failed")
    where(url).parent.mkdir(parents=True, exist_ok=True)
    where(url).write_bytes(data)
    state["count"] += 1
    state["objects"][key(url)] = state["count"]
verb = words[0]
if verb == "ls":
    url = words[1]
    found = sorted(where(url).glob("*")) if url.endswith("/") else [where(url)] * where(url).is_file()
    found = [p for p in found if p.is_file()]
    if not found:
        missing()
    for path in found:
        full = url + path.name if url.endswith("/") else url
        number = state["objects"].get(key(full), 0)
        print(f"{path.stat().st_size:>10}  2026-01-01T00:{number // 60:02d}:{number % 60:02d}Z  {full}" if "-l" in args else full)
    if "-l" in args:
        print(f"TOTAL: {len(found)} objects")
elif words[:2] == ["objects", "describe"]:
    if not where(words[2]).is_file():
        missing()
    print(state["objects"].get(key(words[2]), 0))
elif verb == "cat":
    if not where(words[1]).is_file():
        missing()
    sys.stdout.write(where(words[1]).read_text(encoding="utf-8"))
elif verb == "cp":
    source, target = words[1], words[2]
    if source.startswith("gs://") and not where(source).is_file():
        missing()
    data = sys.stdin.buffer.read() if source == "-" else (where(source) if source.startswith("gs://") else Path(source)).read_bytes()
    if target.startswith("gs://"):
        put(target, data)
    else:
        Path(target).write_bytes(data)
elif verb == "rm":
    if not where(words[1]).is_file() or (match and match != str(state["objects"].get(key(words[1]), 0))):
        sys.exit("ERROR: precondition failed or no object")
    where(words[1]).unlink()
elif verb == "rsync":
    source, target = Path(words[1]), words[2]
    for path in source.rglob("*"):
        if path.is_file() and path.name != "queue.lock":
            put(target.rstrip("/") + "/" + path.relative_to(source).as_posix(), path.read_bytes())
index.parent.mkdir(parents=True, exist_ok=True)
index.write_text(json.dumps(state))
'''

FAKE_TMUX = r'''#!/usr/bin/env bash
if [ "$1" = new-session ]; then echo "tmux new-session $4" >> "$CALLS"; else echo "tmux $1 ${3:-}" >> "$CALLS"; fi
case "$1" in
  has-session) exit "${FAKE_TMUX_HAS:-1}" ;;
  new-session)
      echo "tmux command: ${@: -1}" >> "$CALLS"
      shift; dir=.
      while [ $# -gt 1 ]; do case "$1" in -d) shift ;; -s) shift 2 ;; -c) dir="$2"; shift 2 ;; esac; done
      [ -n "${FAKE_NO_QUEUE:-}" ] || ( cd "$dir" && sh -c "$1" ) > /dev/null 2>&1 < /dev/null
      exit 0 ;;
esac
'''

HOST = subprocess.run([BASH, "-c", "hostname"], capture_output=True, text=True).stdout.strip() if BASH else "host"


class Pieces(unittest.TestCase):
    GOOD = {"schema_version": 1, "run_id": "r1", "queue": "vm/a.txt", "sha": "0" * 40, "ref": "main",
            "requested_at": "2026-01-31T12:00:00Z", "requested_by": "me"}

    def check(self, value, name="r1"):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            return ticket.check(write(Path(folder) / "t.json", value if isinstance(value, str) else json.dumps(value)), name)

    def test_a_good_ticket_also_with_a_bom(self):
        self.assertEqual(self.check("﻿" + json.dumps(self.GOOD)), ("r1", "vm/a.txt", "0" * 40, "main"))

    def test_bad_tickets(self):
        for change in ({"schema_version": 2}, {"schema_version": True}, {"run_id": "a/b"}, {"run_id": "x" * 65},
                       {"queue": "vm/../a.txt"}, {"queue": "configs/a.txt"}, {"queue": "vm/a.sh"}, {"queue": "vm/a.txt'; x"},
                       {"sha": "abc"}, {"sha": "G" * 40}, {"ref": 3}, {"ref": "a\nb"}, {"requested_at": "yesterday"},
                       {"requested_by": ""}, {"extra": 1}):
            with self.assertRaises(ValueError, msg=change):
                self.check(self.GOOD | change)
        for broken in ("{", "[]", json.dumps({k: v for k, v in self.GOOD.items() if k != "sha"})):
            with self.assertRaises(ValueError):
                self.check(broken)
        with self.assertRaisesRegex(ValueError, "file name"):
            self.check(self.GOOD, name="other")

    def test_final_lines(self):
        self.assertEqual(ticket.final_lines("﻿a b\r\nc d --final\r\n# --final\r\ne f # --final\r\ng h --final=1"), [2, 5])

    def test_the_smoke_queue_is_valid_and_not_final(self):
        import queue_logic
        jobs = queue_logic.parse_queue(VM / "ticket_smoke_queue.txt", root=REPO)
        ((config, name, final),) = jobs  # the output name changes between tests
        self.assertEqual((config, final), ("configs/qwen25coder3b_b2_k3_smoke8_graph.json", False))
        self.assertTrue(name.startswith("ticket_smoke8_b2"), name)


class Repository(Sandbox):
    """A repository with an origin in self.root/repo; fakes, model and bucket beside it."""

    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        self.bucket = self.root / "bucket"
        origin = self.root / "origin.git"
        subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True, capture_output=True)
        shutil.copytree(self.root / "vm", self.repo / "vm")
        shutil.copytree(self.root / "configs", self.repo / "configs")
        write(self.repo / ".gitignore", "outputs/\n__pycache__/\nvm/vm.env\n")
        write(self.repo / "vm" / "good.txt", "configs/a.json one\n")
        write(self.repo / "vm" / "final.txt", "configs/a.json one\nconfigs/locked.json two --final\n")
        git(self.repo, "init", "-q")
        git(self.repo, "config", "core.autocrlf", "false")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "work")
        git(self.repo, "remote", "add", "origin", str(origin))
        git(self.repo, "push", "-q", "origin", "HEAD:refs/heads/main")
        git(self.repo, "fetch", "-q", "origin")
        self.sha = git(self.repo, "rev-parse", "HEAD")
        write(self.root / "fake_gcloud.py", FAKE_GCLOUD)

    def object(self, name):
        path = self.bucket / HOST / name
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def objects(self, folder):
        return sorted(p.name for p in (self.bucket / HOST / folder).glob("*") if p.is_file())


@unittest.skipUnless(BASH, "needs bash")
class Runner(Repository):
    def setUp(self):
        super().setUp()
        python = Path(sys.executable).as_posix()
        gcloud = f"#!/usr/bin/env bash\nMSYS2_ARG_CONV_EXCL='gs://' exec '{python}' -B '{(self.root / 'fake_gcloud.py').as_posix()}' \"$@\"\n"
        sudo = ('#!/usr/bin/env bash\necho "sudo $*" >> "$CALLS"\n'
                'case "$1" in\n  install) shift; args=(); while [ $# -gt 0 ]; do case "$1" in -o|-g) shift 2 ;; '
                '*) args+=("$1"); shift ;; esac; done; exec install "${args[@]}" ;;\n  tee) shift; exec tee "$@" ;;\nesac\n')
        for name, text in (("gcloud", gcloud), ("sudo", sudo), ("tmux", FAKE_TMUX), ("fakepython", FAKE_PYTHON),
                           ("flock", '#!/usr/bin/env bash\nexit "${FAKE_FLOCK_RC:-0}"\n'),
                           ("systemctl", '#!/usr/bin/env bash\necho "systemctl $*" >> "$CALLS"\n'
                                         '[ "$1" = is-system-running ] && echo "${FAKE_SYSTEM:-running}"\nexit 0\n')):
            write(self.bin / name, text).chmod(0o755)
        write(self.root / "fake_run.py", FAKE_RUN)
        write(self.repo / "vm" / "vm.env",
              'BUCKET="bkt"\nDOCCGEN_MODEL_PATH="{0}/model"\nDOCCGEN_DOCS_ROOT="{0}/docs"\nHF_HOME="{0}/hf"\n'.format(
                  self.root.as_posix()))
        self.guard = self.root / "guard"
        (self.root / "units").mkdir()
        done, self.install_calls = self.bash("repo/vm/install_ticket_service.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.install_output = done.stdout

    def bash(self, script, *args, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DOCCGEN_", "ALLOW_", "NO_SHUT", "QUEUE_", "GIT_"))}
        env |= {"CALLS": self.calls.as_posix(), "REAL_PYTHON": Path(sys.executable).as_posix(), "REAL_REPO": str(REPO),
                "FAKE_RUN": (self.root / "fake_run.py").as_posix(), "VM_PYTHON": (self.bin / "fakepython").as_posix(),
                "TICKET_PYTHON": Path(sys.executable).as_posix(), "TICKET_POLL_SECONDS": "0",
                "FAKE_BUCKET": str(self.bucket), "GUARD_DIR": self.guard.as_posix(),
                "UNIT_DIR": (self.root / "units").as_posix()} | extra
        self.calls.write_bytes(b"")
        launcher = 'd="$1"; command -v cygpath >/dev/null && d="$(cygpath -u "$d")"; export PATH="$d:$PATH"; shift; exec bash "$@"'
        done = subprocess.run([BASH, "-c", launcher, "_", self.bin.as_posix(), (self.root / script).as_posix(), *args],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600,
                              stdin=subprocess.DEVNULL)
        return done, self.calls.read_text(encoding="utf-8", errors="replace").splitlines()

    def submit(self, run_id, **fields):
        value = {"schema_version": 1, "run_id": run_id, "queue": "vm/good.txt", "sha": self.sha, "ref": "main",
                 "requested_at": "2026-01-31T12:00:00Z", "requested_by": "me"} | fields
        path = write(self.root / "upload.json", json.dumps(value))
        env = os.environ | {"CALLS": str(self.root / "submit.log"), "FAKE_BUCKET": str(self.bucket)}
        subprocess.run([sys.executable, str(self.root / "fake_gcloud.py"), "storage", "cp", str(path),
                        f"gs://bkt/{HOST}/tickets/pending/{run_id}.json"], env=env, check=True)

    def run_runner(self, **extra):
        return self.bash("guard/ticket_runner.sh", **extra)

    def assert_rejected(self, run_id, reason, **extra):
        done, calls = self.run_runner(**extra)
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        record = json.loads(self.object(f"tickets/rejected/{run_id}.json"))
        self.assertRegex(record["reason"], reason)
        self.assertEqual(record["state"], "rejected")
        summary = self.object(f"logs/queue_{run_id}.summary.txt")
        self.assertIn("state: rejected", summary)
        self.assertEqual((self.objects("tickets/pending"), self.objects("tickets/claimed")), ([], []))
        self.assertFalse(any(c.startswith("tmux new-session") for c in calls), calls)
        self.assertEqual(calls[-1], "sudo -n shutdown -h now", done.stdout)
        self.assertIn("REJECTED", self.object(f"logs/ticket_{run_id}.log"))
        return done, calls

    def test_the_installer_copies_outside_the_repository_and_enables_without_starting(self):
        self.assertEqual(sorted(p.name for p in self.guard.iterdir()),
                         ["TICKET_VERSION", "ticket.env", "ticket.py", "ticket_runner.sh"])
        self.assertIn("BUCKET=bkt", (self.guard / "ticket.env").read_text(encoding="utf-8"))
        unit = (self.root / "units" / "doccgen-ticket.service").read_text(encoding="utf-8")
        for line in ("Type=oneshot", "After=network-online.target", "WantedBy=multi-user.target", "/guard/ticket_runner.sh"):
            self.assertIn(line, unit)
        self.assertIn("sudo systemctl enable doccgen-ticket.service", self.install_calls)
        self.assertFalse(any("--now" in c or "systemctl start" in c for c in self.install_calls))
        self.assertRegex(self.install_output, r"installed ticket runner version [0-9a-f]{12}")

    def test_no_pending_ticket_does_nothing(self):
        done, calls = self.run_runner()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(calls), 1, calls)  # the listing, nothing else
        self.assertFalse((self.repo / "outputs").exists())
        done, calls = self.run_runner(FAKE_GCLOUD_FAIL="ls -l")
        self.assertEqual(done.returncode, 1)
        self.assertFalse(any(c.startswith("sudo") for c in calls))

    def test_a_good_ticket_runs_at_its_commit_and_ends_in_done(self):
        # the commit asked for is not the one checked out, and the runner does not depend on the checkout
        write(self.repo / "vm" / "later.txt", "configs/a.json one\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "later")
        self.submit("r1")
        done, calls = self.run_runner(NO_SHUTDOWN="1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), self.sha)
        command = next(c for c in calls if c.startswith("tmux command:"))
        for part in ("env -u NO_SHUTDOWN -u DOCCGEN_ALLOW_FINAL ALLOW_FINAL=0", "QUEUE_RUN_ID=r1",
                     "bash vm/run_queue.sh 'vm/good.txt'"):
            self.assertIn(part, command)
        self.assertIn("tmux new-session ticket-r1", calls)
        record = json.loads(self.object("tickets/done/r1.json"))
        self.assertEqual((record["state"], record["sha"]), ("completed", self.sha))
        self.assertEqual((self.objects("tickets/pending"), self.objects("tickets/claimed")), ([], []))
        self.assertIn("state: completed", self.object("logs/queue_r1.summary.txt"))
        self.assertIn("moved to done/", self.object("logs/ticket_r1.log"))
        claim = next(c for c in calls if "cp" in c and c.split()[-2].endswith("/claimed/r1.json"))
        self.assertIn("--if-generation-match=0", claim)
        # run_queue.sh itself was told to shut down (NO_SHUTDOWN was removed for it), before which the ticket moved
        moved = next(i for i, c in enumerate(calls) if c.split()[:3] == ["gcloud", "storage", "cp"] and "/done/r1.json" in c)
        self.assertLess(moved, calls.index("sudo shutdown -h now"))

    def test_the_oldest_of_several_is_taken(self):
        self.submit("zzz-first")
        self.submit("aaa-second")
        done, _ = self.run_runner(FAKE_NO_QUEUE="1", FAKE_SYSTEM="stopping")
        self.assertIn("2 tickets pending", done.stdout)
        self.assertEqual(self.objects("tickets/claimed"), ["zzz-first.json"])
        self.assertEqual(self.objects("tickets/pending"), ["aaa-second.json"])

    def test_a_preempted_run_leaves_the_ticket_claimed(self):
        self.submit("r1")
        done, calls = self.run_runner(FAKE_NO_QUEUE="1", FAKE_SYSTEM="stopping")
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(self.objects("tickets/claimed"), ["r1.json"])
        self.assertEqual((self.objects("tickets/done"), self.objects("tickets/rejected")), ([], []))
        self.assertFalse(any(c.startswith("sudo") for c in calls))

    def test_an_interrupted_summary_leaves_the_ticket_claimed(self):
        write(self.bucket / HOST / "tickets" / "claimed" / "r1.json", "{}")
        summary = write(self.repo / "outputs" / "logs" / "queue_r1.summary.txt", "state: interrupted\n")
        done, _ = self.bash("guard/ticket_runner.sh", "complete", "r1", summary.as_posix())
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(self.objects("tickets/claimed"), ["r1.json"])

    def test_a_queue_that_leaves_no_summary_is_rejected(self):
        self.submit("r1")
        done, calls = self.run_runner(FAKE_NO_QUEUE="1")
        self.assertEqual(done.returncode, 3, done.stdout)
        self.assertIn("without writing a summary", self.object("tickets/rejected/r1.json"))
        self.assertEqual(calls[-1], "sudo -n shutdown -h now")

    def test_rejected_final_lines(self):
        self.submit("r1", queue="vm/final.txt")
        self.assert_rejected("r1", "--final on line 2")
        self.assertEqual(git(self.repo, "rev-parse", "--abbrev-ref", "HEAD") != "HEAD", True)  # never checked out

    def test_rejected_bad_ticket(self):
        self.submit("r1", sha="abc")
        self.assert_rejected("r1", "sha has the wrong form")

    def test_rejected_unknown_commit_and_missing_queue(self):
        self.submit("r1", sha="1" * 40)
        self.assert_rejected("r1", "not in the repository")
        self.submit("r2", queue="vm/none.txt")
        self.assert_rejected("r2", "does not exist at")

    def test_rejected_dirty_tree_but_ignored_files_are_fine(self):
        write(self.repo / "stray.py", "x")
        self.submit("r1")
        self.assert_rejected("r1", "dirty: .*stray.py")

    def test_rejected_commit_without_ticket_support(self):
        script = self.repo / "vm" / "run_queue.sh"
        script.write_bytes(script.read_bytes().replace(b"QUEUE_FINISH_HOOK", b"NOTHING"))
        git(self.repo, "commit", "-q", "-a", "-m", "old")
        self.submit("r1", sha=git(self.repo, "rev-parse", "HEAD"))
        self.assert_rejected("r1", "too old for job tickets")

    def test_rejected_existing_session(self):
        self.submit("r1")
        self.assert_rejected("r1", "tmux session ticket-r1 already exists", FAKE_TMUX_HAS="0")

    def test_a_used_run_id_is_rejected_and_nothing_is_overwritten(self):
        write(self.bucket / HOST / "logs" / "queue_r1.summary.txt", "state: completed\n")
        self.submit("r1")
        done, calls = self.run_runner()
        self.assertEqual(done.returncode, 3, done.stdout)
        self.assertEqual(self.object("logs/queue_r1.summary.txt"), "state: completed\n")
        self.assertEqual(len([n for n in self.objects("logs") if n.startswith("ticket_rejected_r1_")]), 1)
        self.assertIn("used before", self.object("tickets/rejected/r1.json"))

    def test_a_ticket_already_claimed_cannot_be_claimed_again(self):
        write(self.bucket / HOST / "tickets" / "claimed" / "r1.json", "first")
        self.submit("r1")
        done, calls = self.run_runner()
        self.assertEqual(done.returncode, 3, done.stdout)
        self.assertEqual(self.object("tickets/claimed/r1.json"), "first")  # the other run's ticket is left alone
        self.assertEqual(self.objects("tickets/pending"), [])
        self.assertIn("already been claimed", self.object("tickets/rejected/r1.json"))
        self.assertFalse(any(c.startswith("tmux new-session") for c in calls))

    def test_a_running_queue_is_not_disturbed(self):
        write(self.repo / "outputs" / "logs" / "queue.lock", "")
        self.submit("r1")
        done, calls = self.run_runner(FAKE_FLOCK_RC="1")
        self.assertEqual(done.returncode, 0)
        self.assertEqual(self.objects("tickets/pending"), ["r1.json"])
        self.assertFalse(any(c.startswith(("sudo", "tmux")) for c in calls))


@unittest.skipUnless(POWERSHELL, "needs Windows PowerShell")
class Laptop(Repository):
    def setUp(self):
        super().setUp()
        for name in ("submit_ticket.ps1", "ticket_status.ps1"):
            self.assertTrue((self.repo / "vm" / name).is_file())
        write(self.bin / "gcloud.cmd", f'@"{sys.executable}" -B "{self.root / "fake_gcloud.py"}" %*\r\n')

    def powershell(self, script, *args, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "DOCCGEN_"))}
        env |= {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"], "CALLS": str(self.calls),
                "FAKE_BUCKET": str(self.bucket), "USERNAME": "tester"} | extra
        self.calls.write_bytes(b"")
        done = subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                               str(self.repo / "vm" / script), *args], capture_output=True, text=True,
                              errors="replace", env=env, timeout=120, stdin=subprocess.DEVNULL)
        return done, self.calls.read_text(encoding="utf-8").splitlines()

    def pending(self):
        return sorted((self.bucket / "doccgen-vm" / "tickets" / "pending").glob("*.json"))

    def submit(self, *args, **extra):
        return self.powershell("submit_ticket.ps1", "-Queue", "vm/good.txt", "-Bucket", "bkt", *args, **extra)

    def test_submit_writes_a_ticket_the_runner_accepts_and_starts_the_vm_when_asked(self):
        done, calls = self.submit("-RunId", "r1", "-Start")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        (path,) = self.pending()
        self.assertNotEqual(path.read_bytes()[:3], b"\xef\xbb\xbf")
        self.assertEqual(ticket.check(path, "r1")[:3], ("r1", "vm/good.txt", self.sha))
        self.assertTrue(any("compute instances start doccgen-vm --zone asia-east1-b" in c for c in calls), calls)
        self.assertTrue(any("--if-generation-match=0" in c for c in calls))
        done, calls = self.submit("-RunId", "r1")  # the same id again
        self.assertEqual(done.returncode, 1)
        done, calls = self.submit("-RunId", "r2", "-Start", FAKE_VM_STATUS="RUNNING")
        self.assertIn("already running", done.stdout + done.stderr)
        self.assertFalse(any("instances start" in c for c in calls))

    def test_submit_refuses_a_dirty_tree_an_unpushed_commit_and_final(self):
        for args, message in ((("-Queue", "vm/final.txt", "-Bucket", "bkt"), "--final"),
                              (("-Queue", "vm/none.txt", "-Bucket", "bkt"), "does not exist"),
                              (("-Queue", "configs/a.json", "-Bucket", "bkt"), "must look like")):
            done, _ = self.powershell("submit_ticket.ps1", *args)
            self.assertEqual(done.returncode, 1, done.stdout)
            self.assertIn(message, done.stdout)
        write(self.repo / "stray.txt", "x")
        done, _ = self.submit()
        self.assertIn("dirty", done.stdout)
        (self.repo / "stray.txt").unlink()
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "local only")
        done, _ = self.submit()
        self.assertIn("not pushed", done.stdout)
        self.assertEqual(self.pending(), [])

    def test_status_shows_state_progress_and_summary(self):
        base = self.bucket / "doccgen-vm"
        write(base / "tickets" / "done" / "r1.json", '{"state": "completed"}')
        write(base / "progress" / "r1.json", '{"current_job": null}')
        write(base / "logs" / "queue_r1.summary.txt", "state: completed\n")
        done, _ = self.powershell("ticket_status.ps1", "-RunId", "r1", "-Bucket", "bkt")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for text in ("ticket: done", "current_job", "state: completed"):
            self.assertIn(text, done.stdout)
        done, _ = self.powershell("ticket_status.ps1", "-RunId", "r9", "-Bucket", "bkt")
        self.assertIn("not found", done.stdout)


if __name__ == "__main__":
    unittest.main()
