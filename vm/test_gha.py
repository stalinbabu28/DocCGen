"""The GitHub workflow and its script, with a fake cloud. No network, no gcloud.

    python -B -m unittest discover -s vm
"""
import contextlib
import io
import json
import re
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path

import yaml

import gha_watch
import ticket
from gha_watch import Cloud, Problem, Settings
from test_vm import REPO, VM, git, write

SHA = "a" * 40
SECRETS = {"GCP_PROJECT": "secret-project", "GCP_WIF_PROVIDER": "projects/1/locations/global/x",
           "GCP_SERVICE_ACCOUNT": "gha@secret-project.iam.gserviceaccount.com", "VM_NAME": "secret-vm",
           "VM_ZONE": "zone-x1-b", "BUCKET": "secret-bucket", "VM_HOST": "secret-host"}
SUMMARY = ("== queue summary (s, host secret-host)\nstate: completed\nrun_id: gha-7-1\n"
           "queue: /home/someone/repo/vm/q.txt\ngit: " + SHA + "\ntests: passed\ndone (2): one two\n"
           "skipped, already complete (0): \nfailed or refused (0): \n")


class Time:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeCloud:
    """The bucket and the VM. `script` holds actions to apply before each status reading."""

    def __init__(self, status="TERMINATED"):
        self.objects, self.status, self.calls, self.script, self.count = {}, status, [], [], 0
        self.start_effects, self.stop_fails = [], 0

    def put(self, name, value):
        self.count += 1
        self.objects[name] = (value if isinstance(value, str) else json.dumps(value), self.count)

    def move(self, run_id, source, target, **fields):
        text, _ = self.objects.pop(f"tickets/{source}/{run_id}.json")
        self.put(f"tickets/{target}/{run_id}.json", json.loads(text) | fields)

    def vm_status(self):
        if self.script:
            step = self.script.pop(0)
            if step:
                step(self)
        return self.status

    def vm_start(self):
        self.calls.append("start")
        effect = self.start_effects.pop(0) if self.start_effects else "RUNNING"
        if isinstance(effect, Exception):
            raise effect
        self.status = effect

    def vm_stop(self):
        self.calls.append("stop")
        if self.stop_fails:
            self.stop_fails -= 1
            raise Problem("gcloud failed")
        self.status = "TERMINATED"

    def read(self, name):
        return self.objects.get(name)

    def create(self, name, text):
        self.calls.append(f"create {name}")
        if name in self.objects:
            return False
        self.put(name, text)
        return True

    def delete(self, name, generation):
        self.calls.append(f"delete {name}")
        if name not in self.objects or self.objects[name][1] != generation:
            return False
        del self.objects[name]
        return True


class Base(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        env = SECRETS | {"GITHUB_RUN_ID": "7", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SHA": SHA, "GITHUB_REF_NAME": "main",
                         "GITHUB_ACTOR": "someone", "QUEUE": "vm/q.txt", "RUNNER_TEMP": str(self.root),
                         "GITHUB_STEP_SUMMARY": str(self.root / "summary.md")}
        self.settings, self.cloud, self.time, self.said = Settings(env), FakeCloud(), Time(), []

    def kwargs(self, **extra):
        return {"sleep": self.time.sleep, "say": self.said.append} | extra

    def watch(self):
        return gha_watch.watch(self.settings, self.cloud, clock=self.time.clock, wall=lambda: 0, **self.kwargs())

    def report(self):
        return (self.root / "summary.md").read_text(encoding="utf-8")

    def progress(self, **values):
        base = {"total_jobs": 2, "done": [], "skipped": [], "failed": [], "state": "running"}
        return lambda cloud: cloud.put("progress/gha-7-1.json", base | values)

    def submitted(self, status="RUNNING"):
        gha_watch.submit(self.settings, self.cloud, say=self.said.append)
        self.settings.remember(start_requested=True, jobs=2, started_at=0)
        self.cloud.status = status
        self.cloud.calls.clear()

    def finish(self, state="completed", summary=SUMMARY, target="done"):
        def apply(cloud):
            cloud.move("gha-7-1", "claimed", target, state=state)
            cloud.put("logs/queue_gha-7-1.summary.txt", summary)
        return apply

    def claim(self, cloud):
        cloud.move("gha-7-1", "pending", "claimed")

    def stop_vm(self, cloud):
        cloud.status = "TERMINATED"

    def assert_nothing_secret(self, text):
        for value in list(SECRETS.values()) + ["/home/"]:
            self.assertNotIn(value, text)


class Repo(Base):
    """A repository with a few queues, checked out as the runner would have it."""

    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        write(self.repo / "configs" / "a.json", "{}")
        for name, text in (("q", "configs/a.json one\n"), ("final", "configs/a.json one\nconfigs/a.json two --final\n"),
                           ("bad", "configs/none.json one\n")):
            write(self.repo / "vm" / f"{name}.txt", text)
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "q")
        self.settings.env["GITHUB_SHA"] = git(self.repo, "rev-parse", "HEAD")


class Validate(Repo):
    def validate(self, queue):
        self.settings.env["QUEUE"] = queue
        gha_watch.validate(self.settings, root=self.repo, say=self.said.append)

    def test_a_good_queue(self):
        self.validate("vm/q.txt")
        self.assertEqual(self.settings.state()["jobs"], 1)

    def test_bad_queues_are_refused(self):
        write(self.repo / "vm" / "uncommitted.txt", "configs/a.json x\n")
        for queue, message in (("vm/final.txt", "--final on line 2"), ("vm/bad.txt", "no such config"),
                               ("vm/uncommitted.txt", "does not exist at this commit"), ("vm/../q.txt", "must look like"),
                               ("vm/q.txt; echo", "must look like"), ("configs/a.json", "must look like")):
            with self.assertRaisesRegex(Problem, message):
                self.validate(queue)


class Collect(Repo):
    def setUp(self):
        super().setUp()
        write(self.repo / "vm" / "two.txt", "configs/a.json first\nconfigs/a.json second\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "two")
        self.settings.env |= {"GITHUB_SHA": git(self.repo, "rev-parse", "HEAD"), "QUEUE": "vm/two.txt",
                              "ARTIFACT_DIR": str(self.root / "artifact")}
        self.target = self.root / "artifact" / "gha-7-1"

    def collect(self, **kwargs):
        return gha_watch.collect(self.settings, self.cloud, root=self.repo, clock=self.time.clock, say=self.said.append)

    def test_collects_the_four_files_of_each_output_and_the_run_files(self):
        for name in ("first", "second"):
            for file in gha_watch.OUTPUT_FILES:
                self.cloud.put(f"experiments/{name}/{file}", f"{name} {file}\n")
        for name in ("logs/queue_gha-7-1.summary.txt", "logs/queue_gha-7-1.log", "logs/ticket_gha-7-1.log",
                     "progress/gha-7-1.json"):
            self.cloud.put(name, "x\n")
        self.cloud.put("experiments/other/meta.json", "not in the queue")
        self.assertTrue(self.collect())
        found = sorted(p.relative_to(self.target).as_posix() for p in self.target.rglob("*") if p.is_file())
        self.assertEqual(len(found), 8 + 4 + 1)
        self.assertIn("experiments/second/scores.jsonl", found)
        self.assertNotIn("experiments/other/meta.json", found)
        self.assertEqual((self.target / "experiments" / "first" / "results.jsonl").read_text(encoding="utf-8"),
                         "first results.jsonl\n")
        self.assertEqual(self.said[0], "collected 12 file(s); 0 not available")
        self.assertEqual((self.target / "COLLECTED.txt").read_text(encoding="utf-8").count("missing"), 0)

    def test_missing_files_are_noted_and_nothing_fails(self):
        self.cloud.put("experiments/first/meta.json", "{}")
        self.cloud.put("logs/queue_gha-7-1.summary.txt", "state: setup_error\n")
        self.assertTrue(self.collect())
        notes = (self.target / "COLLECTED.txt").read_text(encoding="utf-8")
        for missing in ("experiments/first/results.jsonl", "experiments/second/meta.json", "logs/queue_gha-7-1.log"):
            self.assertIn(f"missing: {missing}", notes)
        self.assertNotIn("missing: experiments/first/meta.json", notes)
        self.assertEqual(sorted(p.name for p in self.target.rglob("*") if p.is_file()),
                         ["COLLECTED.txt", "meta.json", "queue_gha-7-1.summary.txt"])
        self.assertIn("collected 2 file(s); 10 not available", self.said[0])

    def test_nothing_in_the_bucket_leaves_nothing_to_upload(self):
        self.assertTrue(self.collect())
        self.assertTrue((self.target / "COLLECTED.txt").exists())
        self.assertEqual(self.said[0], "collected 0 file(s); 12 not available")

    def test_a_storage_error_is_noted_and_the_rest_is_still_collected(self):
        self.cloud.put("experiments/second/meta.json", "{}")
        real = self.cloud.read

        def read(name):
            if name == "experiments/first/meta.json":
                raise Problem("Cloud Storage answered 403 to GET")
            return real(name)
        self.cloud.read = read
        self.collect()
        self.assertTrue((self.target / "experiments" / "second" / "meta.json").exists())
        self.assertIn("could not read: experiments/first/meta.json (Cloud Storage answered 403", (self.target / "COLLECTED.txt").read_text(encoding="utf-8"))

    def test_names_that_identify_the_project_are_replaced(self):
        text = ("Copying to gs://secret-bucket/secret-host/x from /home/someone/doccgen/repo on secret-vm "
                "(10.138.0.2) as gha@secret-project.iam.gserviceaccount.com in zone-x1-b\n")
        self.cloud.put("logs/queue_gha-7-1.log", text)
        self.cloud.put("experiments/first/meta.json", json.dumps({"machine": {"hostname": "secret-host"},
                                                                  "paths": {"model": "/home/someone/m"}}))
        self.collect()
        log = (self.target / "logs" / "queue_gha-7-1.log").read_text(encoding="utf-8")
        self.assertIn("/home/<user>/doccgen/repo", log)
        for value in list(SECRETS.values()) + ["someone", "10.138", "secret-vm"]:
            self.assertNotIn(value, log)
        meta = json.loads((self.target / "experiments" / "first" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["machine"]["hostname"], "<vm_host>")  # still valid JSON

    def test_a_bad_queue_still_collects_the_run_files(self):
        self.settings.env["QUEUE"] = "vm/none.txt"
        self.cloud.put("logs/queue_gha-7-1.summary.txt", "state: rejected\n")
        self.collect()
        self.assertIn("cannot be read at this commit", "\n".join(self.said))
        self.assertTrue((self.target / "logs" / "queue_gha-7-1.summary.txt").exists())

    def test_the_command_never_fails_the_step(self):
        class Broken:
            def read(self, name):
                raise RuntimeError("boom at /home/someone/x")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gha_watch.Cloud = lambda settings: Broken()
            try:
                code = gha_watch.main(["collect"], env=self.settings.env)
            finally:
                gha_watch.Cloud = Cloud
        self.assertEqual(code, 0)
        self.assertIn("::warning::", out.getvalue())
        self.assertNotIn("someone", out.getvalue())


class Before(Base):
    def wait(self):
        gha_watch.wait_vm(self.settings, self.cloud, clock=self.time.clock, **self.kwargs())

    def test_waits_for_a_stopping_vm_and_refuses_a_running_one(self):
        self.cloud.status = "STOPPING"
        self.cloud.script = [None, None, self.stop_vm]
        self.wait()
        self.cloud.status = "RUNNING"
        with self.assertRaisesRegex(Problem, "VM is in use; stop it or wait"):
            self.wait()
        self.cloud.status, self.time.now = "STOPPING", 0
        with self.assertRaisesRegex(Problem, "not stopped"):
            self.wait()
        self.assertGreaterEqual(self.time.now, 180)
        self.assertEqual(self.cloud.calls, [])

    def test_the_ticket_passes_the_vm_side_check_and_is_never_overwritten(self):
        gha_watch.submit(self.settings, self.cloud, say=self.said.append)
        text = self.cloud.objects["tickets/pending/gha-7-1.json"][0]
        path = write(self.root / "t.json", text)
        self.assertEqual(ticket.check(path, "gha-7-1")[:3], ("gha-7-1", "vm/q.txt", SHA))
        self.assertEqual(json.loads(text)["requested_by"], "someone")
        with self.assertRaisesRegex(Problem, "already exists"):
            gha_watch.submit(self.settings, self.cloud, say=self.said.append)

    def start(self):
        gha_watch.start(self.settings, self.cloud, clock=self.time.clock, **self.kwargs())

    def test_start_retries_errors_and_a_vm_that_stays_stopped(self):
        self.cloud.start_effects = [Problem("gcloud failed: resource not ready"), "TERMINATED", "PROVISIONING"]
        self.start()
        self.assertEqual(self.cloud.calls, ["start"] * 3)
        self.assertTrue(self.settings.state()["start_requested"])

    def test_start_gives_up_after_five_tries_or_at_once_without_permission(self):
        self.cloud.start_effects = ["TERMINATED"] * 5
        with self.assertRaisesRegex(Problem, "after 5 tries"):
            self.start()
        self.assertEqual(len(self.cloud.calls), 5)
        self.cloud.calls.clear()
        self.cloud.start_effects = [Problem("gcloud failed: Required 'compute.instances.start' permission")]
        with self.assertRaisesRegex(Problem, "permission"):
            self.start()
        self.assertEqual(len(self.cloud.calls), 1)


class Watch(Base):
    def test_a_good_run_passes_and_prints_each_change_once(self):
        self.submitted()
        self.cloud.script = [None, self.claim, None, self.progress(), None,
                             self.progress(done=["one"]), self.progress(done=["one", "two"]), self.finish(), self.stop_vm]
        self.assertTrue(self.watch())
        self.assertEqual([s for s in self.said if s.startswith(("job", "tests", "VM"))],
                         ["VM running", "tests passed", "job 1/2 done (one)", "job 2/2 done (two)", "VM stopped"])
        self.assertEqual(self.said.count("ticket claimed"), 1)
        self.assertNotIn("stop", self.cloud.calls)
        report = self.report()
        for text in ("✅", "gha-7-1", SHA, "jobs done (2) | one, two", "jobs failed (0) | none"):
            self.assertIn(text, report)
        self.assert_nothing_secret(report + "\n".join(self.said))

    def test_failed_jobs_failed_tests_and_other_states_do_not_pass(self):
        for state, change, reason in (
                ("completed", ("failed or refused (0): ", "failed or refused (1): two"), "1 job(s) failed"),
                ("tests_failed", ("state: completed", "state: tests_failed"), "ended with state tests_failed"),
                ("completed", ("tests: passed", "tests: FAILED; no job was run"), "test suite did not pass"),
                ("setup_error", ("state: completed", "state: setup_error"), "ended with state setup_error")):
            self.setUp()
            self.submitted()
            self.cloud.script = [self.claim, self.finish(state, SUMMARY.replace(*change)), self.stop_vm]
            self.assertFalse(self.watch())
            self.assertIn(reason, self.said[-1])
            self.assertIn("❌", self.report())

    def test_a_rejected_ticket_shows_its_reason_without_paths(self):
        self.submitted()

        def reject(cloud):
            cloud.move("gha-7-1", "pending", "rejected",
                       reason="no repository at /home/someone/doccgen/repo for gs://secret-bucket/x on secret-vm")
            cloud.status = "TERMINATED"
        self.cloud.script = [reject]
        self.assertFalse(self.watch())
        self.assertIn("rejected: no repository at <path>", self.said[-1])
        self.assert_nothing_secret(self.report() + "\n".join(self.said))

    def test_a_vm_that_stops_with_a_claimed_ticket_was_interrupted(self):
        self.submitted()
        self.cloud.script = [self.claim, self.progress(done=["one"]), self.stop_vm]
        self.assertFalse(self.watch())
        self.assertIn("interrupted (probably preempted); re-run the workflow to resume", self.said[-1])

    def test_a_finished_ticket_with_a_running_vm_is_stopped_after_ten_minutes(self):
        self.submitted()
        self.cloud.script = [self.claim, self.finish()]
        self.assertTrue(self.watch())
        self.assertEqual(self.cloud.calls.count("stop"), 1)
        self.assertGreaterEqual(self.time.now, 600)

    def test_a_ticket_nobody_takes_and_a_run_past_the_time_limit_end_the_watch(self):
        self.submitted()
        self.assertFalse(self.watch())
        self.assertIn("did not take the ticket", self.said[-1])
        self.assertLess(self.time.now, 1100)
        self.setUp()
        self.submitted()
        self.cloud.script = [self.claim]
        self.assertFalse(self.watch())
        self.assertIn("time limit", self.said[-1])
        self.assertAlmostEqual(self.time.now, 330 * 60, delta=120)

    def test_temporary_errors_are_survived(self):
        self.submitted()

        def fail(cloud):
            raise Problem("gcloud failed: 503 at https://example")
        self.cloud.script = [self.claim, fail, fail, self.finish(), self.stop_vm]
        self.assertTrue(self.watch())
        self.assertEqual(sum(s.startswith("temporary problem") for s in self.said), 2)

    def test_the_reason_of_a_stopped_queue_is_shown(self):
        record = {"state": "preflight_failed"}
        summary = {"state": "preflight_failed", "reason": "the queue preflight failed: x", "failed": []}
        self.assertEqual(gha_watch.verdict("done", record, summary, None),
                         (False, "the run ended with state preflight_failed: the queue preflight failed: x"))


class Cleanup(Base):
    def clean(self):
        return gha_watch.cleanup(self.settings, self.cloud, **self.kwargs())

    def test_nothing_was_started(self):
        self.assertTrue(self.clean())
        self.assertEqual(self.cloud.calls, [])

    def test_an_unclaimed_ticket_is_cancelled_and_the_vm_stopped(self):
        self.submitted()
        self.assertTrue(self.clean())
        self.assertEqual(self.cloud.calls, ["create tickets/rejected/gha-7-1.json",
                                            "delete tickets/pending/gha-7-1.json", "stop"])
        record = json.loads(self.cloud.objects["tickets/rejected/gha-7-1.json"][0])
        self.assertEqual(record["reason"], "workflow ended before VM picked it up")
        self.assertIn("❌", self.report())

    def test_an_unclaimed_ticket_is_cancelled_even_if_the_vm_never_started(self):
        gha_watch.submit(self.settings, self.cloud, say=self.said.append)
        self.cloud.calls.clear()
        self.clean()
        self.assertIn("tickets/rejected/gha-7-1.json", self.cloud.objects)
        self.assertNotIn("stop", self.cloud.calls)

    def test_a_working_run_is_never_stopped(self):
        for step in (None, self.progress()):  # claimed and testing; claimed and running jobs
            self.setUp()
            self.submitted()
            self.claim(self.cloud)
            if step:
                step(self.cloud)
            self.assertTrue(self.clean())
            self.assertNotIn("stop", self.cloud.calls)
            self.assertEqual(self.cloud.status, "RUNNING")

    def test_a_claimed_run_that_is_over_and_a_finished_ticket_are_stopped(self):
        self.submitted()
        self.claim(self.cloud)
        self.progress(state="completed")(self.cloud)
        self.clean()
        self.assertIn("stop", self.cloud.calls)
        self.setUp()
        self.submitted()
        self.claim(self.cloud)
        self.finish()(self.cloud)
        self.clean()
        self.assertIn("stop", self.cloud.calls)

    def test_a_vm_that_cannot_be_stopped_fails_the_step(self):
        self.submitted()
        self.cloud.stop_fails = 3
        self.assertFalse(self.clean())
        self.assertIn("stop it by hand", self.said[-1])

    def test_a_vm_we_did_not_start_is_left_alone(self):
        gha_watch.submit(self.settings, self.cloud, say=self.said.append)
        self.cloud.status = "RUNNING"
        self.cloud.calls.clear()
        self.clean()
        self.assertNotIn("stop", self.cloud.calls)


class Response(io.BytesIO):
    def __init__(self, status, body=b"", headers=None):
        super().__init__(body)
        self.status, self.headers = status, headers or {}


class RealCloud(Base):
    def cloud_with(self, *answers):
        self.commands, self.requests, answers = [], [], list(answers)

        def run(command, **_):
            self.commands.append(command)
            return subprocess.CompletedProcess(command, 0, "TOKEN\n" if "print-access-token" in command else "RUNNING\n", "")

        def opener(request, timeout):
            self.requests.append((request.get_method(), request.full_url))
            answer = answers.pop(0)
            if answer.status >= 400:
                raise urllib.error.HTTPError(request.full_url, answer.status, "no", {}, None)
            return answer
        return Cloud(self.settings, run=run, opener=opener)

    def test_vm_commands_do_not_wait_on_operations(self):
        cloud = self.cloud_with()
        self.assertEqual(cloud.vm_status(), "RUNNING")
        cloud.vm_start()
        cloud.vm_stop()
        for command, action in zip(self.commands[1:], ("start", "stop")):
            self.assertEqual(command[3], action)
            self.assertIn("--async", command)

    def test_objects_are_addressed_exactly_with_preconditions_and_never_listed(self):
        cloud = self.cloud_with(Response(200, b"{}", {"x-goog-generation": "5"}), Response(404), Response(200),
                                Response(412), Response(204))
        self.assertEqual(cloud.read("tickets/done/r.json"), ("{}", "5"))
        self.assertIsNone(cloud.read("tickets/done/r.json"))
        self.assertTrue(cloud.create("tickets/pending/r.json", "{}"))
        self.assertFalse(cloud.create("tickets/pending/r.json", "{}"))
        self.assertTrue(cloud.delete("tickets/pending/r.json", "5"))
        urls = [url for _, url in self.requests]
        self.assertIn("/o/secret-host%2Ftickets%2Fdone%2Fr.json?alt=media", urls[0])
        self.assertIn("ifGenerationMatch=0", urls[2])
        self.assertIn("ifGenerationMatch=5", urls[4])
        self.assertTrue(all("prefix=" not in url for url in urls))

    def test_a_refusal_from_storage_is_a_problem_without_names(self):
        with self.assertRaisesRegex(Problem, "403"):
            self.cloud_with(Response(403)).read("x")

    def test_errors_are_printed_without_secrets(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = gha_watch.main(["validate"], env=self.settings.env | {"QUEUE": "secret-bucket"})
        self.assertEqual(code, 1)
        self.assert_nothing_secret(out.getvalue())


class Workflow(unittest.TestCase):
    def setUp(self):
        self.text = (REPO / ".github" / "workflows" / "run-on-vm.yml").read_text(encoding="utf-8")
        self.flow = yaml.safe_load(self.text)
        self.job = self.flow["jobs"]["run"]

    def test_trigger_permissions_environment_and_limits(self):
        on = self.flow[True]  # YAML 1.1 reads the key "on" as true
        self.assertEqual(list(on), ["workflow_dispatch"])
        self.assertEqual(list(on["workflow_dispatch"]["inputs"]), ["queue"])
        self.assertEqual(self.flow["permissions"], {"contents": "read", "id-token": "write"})
        self.assertEqual(self.flow["concurrency"], {"group": "run-on-vm", "cancel-in-progress": False})
        self.assertEqual((self.job["environment"], self.job["timeout-minutes"]), ("vm-runs", 345))
        self.assertNotIn("permissions", self.job)

    def test_actions_are_pinned_and_scripts_take_no_expressions(self):
        uses = re.findall(r"uses: (\S+)(.*)", self.text)
        self.assertEqual(len(uses), 4)
        for action, comment in uses:
            self.assertRegex(action, r"@[0-9a-f]{40}$")
            self.assertRegex(comment, r"# v\d")
        for step in self.job["steps"]:
            self.assertNotIn("${{", step.get("run", ""))

    def test_the_outputs_are_attached_whatever_happened_and_cannot_change_the_result(self):
        steps = self.job["steps"]
        names = [s["name"] for s in steps]
        collect, attach = steps[names.index("Collect the outputs")], steps[names.index("Attach the outputs")]
        self.assertLess(names.index("Watch the run"), names.index("Collect the outputs"))
        self.assertLess(names.index("Attach the outputs"), names.index("Clean up"))
        for step in (collect, attach):
            self.assertEqual((step["if"], step["continue-on-error"]), ("always()", True))
        self.assertRegex(attach["uses"], r"^actions/upload-artifact@[0-9a-f]{40}$")
        self.assertEqual(attach["with"], {"name": "doccgen-gha-${{ github.run_id }}-${{ github.run_attempt }}",
                                          "path": "artifact", "retention-days": 30, "if-no-files-found": "warn"})

    def test_the_queue_is_checked_before_signing_in_and_cleanup_always_runs(self):
        order = [step.get("run", step.get("uses", "")) for step in self.job["steps"]]
        validate = next(i for i, s in enumerate(order) if s.endswith("validate"))
        signin = next(i for i, s in enumerate(order) if "auth@" in s)
        self.assertLess(validate, signin)
        self.assertEqual((self.job["steps"][-1]["if"], order[-1].split()[-1]), ("always()", "cleanup"))

    def test_no_project_bucket_or_vm_name_is_written_in_the_new_files(self):
        for path in (REPO / ".github" / "workflows" / "run-on-vm.yml", VM / "gha_watch.py", REPO / "GCP_SETUP_ACTIONS.md"):
            text = path.read_text(encoding="utf-8")
            for name in ("focus-storm", "doccgen-results", "doccgen-vm "):
                self.assertNotIn(name, text, path.name)


if __name__ == "__main__":
    unittest.main()
