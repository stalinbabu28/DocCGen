"""The steps of .github/workflows/run-on-vm.yml: check the queue, submit a job ticket, start the VM,
watch it, and clean up. Standard library only, so it runs on a plain GitHub runner.

    python3 -B vm/gha_watch.py validate | wait-vm | submit | start | watch | collect | cleanup

Settings come from environment variables (see Settings). The repository and its logs are public:
nothing printed here may contain paths, addresses, or the project, bucket or VM names.

Only these cloud calls are made, so the service account needs no list or project-wide permission:
the VM's status, start and stop (without waiting on the operation), and reading, creating and
removing single objects by their exact name (collect only reads).
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import queue_logic
import ticket

ROOT = Path(__file__).resolve().parents[1]
TRANSITIONAL = ("PROVISIONING", "STAGING", "STOPPING", "SUSPENDING", "REPAIRING")
UP = ("PROVISIONING", "STAGING", "RUNNING")
POLL_SECONDS = 60
SETTLE_SECONDS = 180      # wait this long for a VM that is on its way up or down
START_TRIES = 5
BOOT_SECONDS = 180        # after a start request, the VM must leave TERMINATED within this
LINGER_SECONDS = 600      # a finished ticket's VM is stopped if it is still running after this
PICKUP_SECONDS = 900      # a running VM must claim the ticket within this
OVERALL_SECONDS = 330 * 60
ERRORS_ALLOWED = 20       # consecutive failed polls


class Problem(Exception):
    """A reason to fail the step, already safe to print."""


class Settings:
    def __init__(self, env):
        self.env = env
        self.state_file = Path(env.get("STATE_FILE") or Path(env.get("RUNNER_TEMP", ".")) / "gha_state.json")

    def get(self, name):
        value = self.env.get(name, "").strip()
        if not value:
            raise Problem(f"the setting {name} is missing (repository variable or secret)")
        return value

    @property
    def run_id(self):
        return f"gha-{self.get('GITHUB_RUN_ID')}-{self.get('GITHUB_RUN_ATTEMPT')}"

    def state(self):
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def remember(self, **values):
        self.state_file.write_text(json.dumps(self.state() | values), encoding="utf-8")


def clean(text, settings=None):
    """Remove what must not appear in a public log."""
    text = " ".join(str(text).split())
    if settings:
        for name in ("GCP_PROJECT", "GCP_WIF_PROVIDER", "GCP_SERVICE_ACCOUNT", "BUCKET", "VM_NAME", "VM_HOST", "VM_ZONE"):
            value = settings.env.get(name, "").strip()
            if value:
                text = text.replace(value, f"<{name.lower()}>")
    text = re.sub(r"(gs|https?)://\S+", "<url>", text)
    text = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<account>", text)
    text = re.sub(r"\b(\d{1,3}\.){3}\d{1,3}\b", "<address>", text)
    text = re.sub(r"(?<![\w<])(/[\w.~+-]+){2,}/?", "<path>", text)
    return text[:300]


# ---- the cloud ---------------------------------------------------------------------------------
class Cloud:
    """gcloud for the VM; the Storage JSON API for single objects under <VM_HOST>/."""

    def __init__(self, settings, run=subprocess.run, opener=urllib.request.urlopen, clock=time.monotonic):
        self.settings, self.run, self.opener, self.clock = settings, run, opener, clock
        self.token, self.token_time = None, 0.0

    def _gcloud(self, *args):
        try:
            done = self.run(["gcloud", *args], capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.SubprocessError) as error:
            raise Problem(f"gcloud could not be run: {type(error).__name__}")
        if done.returncode != 0:
            raise Problem("gcloud failed: " + clean(done.stderr.strip()[-600:], self.settings))
        return done.stdout.strip()

    def _vm(self, action, *extra):
        s = self.settings
        return self._gcloud("compute", "instances", action, s.get("VM_NAME"), "--zone", s.get("VM_ZONE"),
                            "--project", s.get("GCP_PROJECT"), *extra)

    def vm_status(self):
        return self._vm("describe", "--format=value(status)")

    def vm_start(self):
        self._vm("start", "--async")

    def vm_stop(self):
        self._vm("stop", "--async")

    def _request(self, method, url, data=None):
        """(status, body, headers); retries what is worth retrying."""
        for attempt in range(4):
            if not self.token or self.clock() - self.token_time > 300:
                self.token, self.token_time = self._gcloud("auth", "print-access-token"), self.clock()
            request = urllib.request.Request(url, data=data, method=method)
            request.add_header("Authorization", f"Bearer {self.token}")
            if data is not None:
                request.add_header("Content-Type", "application/json")
            try:
                with self.opener(request, timeout=60) as response:
                    return response.status, response.read(), response.headers
            except urllib.error.HTTPError as error:
                if error.code in (404, 412):
                    return error.code, b"", {}
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                    raise Problem(f"Cloud Storage answered {error.code} to {method}")
            except (urllib.error.URLError, OSError):
                if attempt == 3:
                    raise Problem("Cloud Storage cannot be reached")
            time.sleep(2 ** attempt)

    def _object(self, name, query=""):
        s = self.settings
        path = urllib.parse.quote(f"{s.get('VM_HOST')}/{name}", safe="")
        bucket = urllib.parse.quote(s.get("BUCKET").removeprefix("gs://").strip("/"), safe="")
        return f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{path}{query}"

    def read(self, name):
        """(text, generation) of an object, or None if there is none."""
        status, body, headers = self._request("GET", self._object(name, "?alt=media"))
        if status == 404:
            return None
        return body.decode("utf-8", errors="replace"), headers.get("x-goog-generation")

    def create(self, name, text):
        """Write a new object; False if it already exists."""
        s = self.settings
        query = urllib.parse.urlencode({"uploadType": "media", "name": f"{s.get('VM_HOST')}/{name}",
                                        "ifGenerationMatch": "0"})
        bucket = urllib.parse.quote(s.get("BUCKET").removeprefix("gs://").strip("/"), safe="")
        status, _, _ = self._request("POST", f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{query}",
                                     text.encode("utf-8"))
        return status != 412

    def delete(self, name, generation):
        """Remove the live object (the bucket keeps the old version); False if it changed or is gone."""
        query = f"?ifGenerationMatch={generation}" if generation else ""
        status, _, _ = self._request("DELETE", self._object(name, query))
        return status not in (404, 412)


# ---- the steps ---------------------------------------------------------------------------------
def validate(settings, root=ROOT, say=print):
    """Before any cloud login: the queue must be a safe, committed, non-final queue at this commit."""
    queue, sha = settings.get("QUEUE"), settings.get("GITHUB_SHA")
    if not ticket.QUEUE.match(queue):
        raise Problem("the queue input must look like vm/name.txt")
    if not ticket.SHA.match(sha):
        raise Problem("GITHUB_SHA is not a commit id")
    shown = subprocess.run(["git", "show", f"{sha}:{queue}"], cwd=root, capture_output=True, text=True, encoding="utf-8")
    if shown.returncode != 0:
        raise Problem(f"{queue} does not exist at this commit")
    found = ticket.final_lines(shown.stdout)
    if found:
        raise Problem(f"{queue} has --final on line {', '.join(map(str, found))}; the test run is manual only")
    try:
        jobs = queue_logic.parse_queue(Path(root) / queue, root=root)
    except (OSError, ValueError) as error:
        raise Problem(f"the queue is not valid: {clean(error)}")
    settings.remember(started_at=time.time(), jobs=len(jobs))
    say(f"queue {queue} is valid: {len(jobs)} job(s)")


def wait_vm(settings, cloud, sleep=time.sleep, clock=time.monotonic, say=print):
    deadline = clock() + SETTLE_SECONDS
    status = cloud.vm_status()
    while status in TRANSITIONAL and clock() < deadline:
        say(f"the VM is {status.lower()}; waiting")
        sleep(10)
        status = cloud.vm_status()
    if status == "RUNNING":
        raise Problem("VM is in use; stop it or wait. Nothing was submitted.")
    if status != "TERMINATED":
        raise Problem(f"the VM is {clean(status) or 'in an unknown state'}, not stopped. Nothing was submitted.")
    say("the VM is stopped")


def submit(settings, cloud, say=print):
    run_id = settings.run_id
    record = {"schema_version": 1, "run_id": run_id, "queue": settings.get("QUEUE"), "sha": settings.get("GITHUB_SHA"),
              "ref": settings.get("GITHUB_REF_NAME"), "requested_by": settings.get("GITHUB_ACTOR"),
              "requested_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    text = json.dumps(record, indent=2)
    check = settings.state_file.with_name("ticket.json")
    check.write_text(text, encoding="utf-8")
    try:
        ticket.check(check, run_id)  # the same rules the VM applies
    except ValueError as error:
        raise Problem(f"the ticket would be rejected: {error}")
    settings.remember(submitted=True)
    if not cloud.create(f"tickets/pending/{run_id}.json", text):
        raise Problem(f"a ticket {run_id} already exists")
    say(f"submitted ticket {run_id}")


def start(settings, cloud, sleep=time.sleep, clock=time.monotonic, say=print):
    """Ask for a start without waiting on the operation, then watch the status."""
    settings.remember(start_requested=True)  # first, so that cleanup covers a half-done start
    problem = "the VM stayed stopped (no Spot capacity?)"
    for attempt in range(1, START_TRIES + 1):
        try:
            cloud.vm_start()
        except Problem as error:
            problem = str(error)
            if re.search(r"permission|forbidden|\b403\b|was not found", problem, re.I):
                raise
        deadline = clock() + BOOT_SECONDS
        while True:
            try:
                if cloud.vm_status() in UP:
                    say("the VM is starting")
                    return
            except Problem as error:
                problem = str(error)
            if clock() >= deadline:
                break
            sleep(10)
        if attempt < START_TRIES:
            say(f"the VM did not start (try {attempt} of {START_TRIES}); trying again")
            sleep(30 * attempt)
    raise Problem(f"the VM did not start after {START_TRIES} tries: {problem}")


def ticket_state(cloud, run_id):
    """(state, record). Final states first: a claimed copy can be left behind."""
    for state in ("done", "rejected", "claimed", "pending"):
        found = cloud.read(f"tickets/{state}/{run_id}.json")
        if found:
            try:
                return state, json.loads(found[0])
            except ValueError:
                return state, {}
    return "missing", {}


def read_progress(cloud, run_id):
    found = cloud.read(f"progress/{run_id}.json")
    try:
        value = json.loads(found[0]) if found else None
    except ValueError:
        return None  # being written
    return value if isinstance(value, dict) else None


def progress_lines(old, new, total):
    """What changed between two progress.json readings, in a few words."""
    if new is None:
        return []
    lines = []
    old = old or {}
    if not old and (new.get("state") == "running" or new.get("done") or new.get("skipped") or new.get("failed")):
        lines.append("tests passed")
    finished = sum(len(new.get(key) or []) for key in ("done", "skipped", "failed"))
    for key, word in (("done", "done"), ("skipped", "already complete"), ("failed", "FAILED")):
        for name in new.get(key) or []:
            if name not in (old.get(key) or []):
                lines.append(f"job {finished}/{new.get('total_jobs', total)} {word} ({clean(name)})")
    if new.get("state") not in (None, "running", old.get("state")):
        lines.append(f"queue state: {clean(new['state'])}")
    return lines


def parse_summary(text):
    """The fields of a queue summary that may be shown."""
    fields = {"done": [], "skipped": [], "failed": []}
    for line in (text or "").splitlines():
        key, _, value = line.partition(":")
        if key in ("state", "reason", "tests", "git"):
            fields[key] = value.strip()
        for prefix, name in (("done (", "done"), ("skipped, already complete (", "skipped"), ("failed or refused (", "failed")):
            if line.startswith(prefix):
                fields[name] = value.split()
    return fields


def verdict(state, record, summary, outcome):
    """(passed, reason). Passing needs everything: done, completed, tests passed, nothing failed."""
    if outcome:
        return False, outcome
    if state == "rejected":
        return False, "the ticket was rejected: " + str(record.get("reason", "no reason given"))
    if state != "done":
        return False, f"the ticket is {state}, not done"
    if record.get("state") != "completed":
        why = (summary or {}).get("reason")
        return False, f"the run ended with state {record.get('state', 'unknown')}" + (f": {why}" if why else "")
    if summary is None:
        return False, "the run's summary was not found in the bucket"
    if summary.get("state") != "completed":
        return False, f"the summary state is {summary.get('state', 'unknown')}"
    if summary.get("tests") != "passed":
        return False, "the test suite did not pass"
    if summary["failed"]:
        return False, f"{len(summary['failed'])} job(s) failed"
    return True, "completed, tests passed, no failed jobs"


def write_summary(settings, passed, reason, state, summary):
    summary = summary or {"done": [], "skipped": [], "failed": []}
    lines = [f"## {'✅' if passed else '❌'} {clean(reason, settings)}", "",
             "| | |", "|---|---|",
             f"| run id | `{settings.run_id}` |",
             f"| commit | `{clean(settings.env.get('GITHUB_SHA', ''))}` |",
             f"| ticket | {state} |",
             f"| queue state | {clean(summary.get('state', 'unknown'))} |",
             f"| tests | {clean(summary.get('tests', 'unknown'))} |"]
    for key, label in (("done", "jobs done"), ("skipped", "jobs already complete"), ("failed", "jobs failed")):
        names = ", ".join(clean(n) for n in summary[key]) or "none"
        lines.append(f"| {label} ({len(summary[key])}) | {names} |")
    if any("task_exceptions" in name for name in summary["done"]):
        lines += ["", "Warning: some tasks raised exceptions; see the job names above."]
    if summary["skipped"] and not summary["done"]:
        lines += ["", "Note: nothing was run; every job was already complete at this commit."]
    target = settings.env.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    settings.remember(reported=True)


def watch(settings, cloud, sleep=time.sleep, clock=time.monotonic, wall=time.time, say=print):
    """Poll until the ticket is finished and the VM stopped, printing only changes."""
    run_id, total = settings.run_id, settings.state().get("jobs", "?")
    spent = wall() - settings.state().get("started_at", wall())
    deadline = clock() + max(0, OVERALL_SECONDS - spent)
    seen_state = seen_vm = progress = None
    record, state, outcome = {}, "pending", None
    finished_since = running_since = None
    stopped_with_pending = errors = 0
    while True:
        try:
            vm = cloud.vm_status()  # before the ticket: a stopped VM cannot change it afterwards
            state, record = ticket_state(cloud, run_id)
            current = read_progress(cloud, run_id)
            errors = 0
        except Problem as error:
            errors += 1
            say(f"temporary problem: {clean(error, settings)}")
            if errors >= ERRORS_ALLOWED or clock() >= deadline:
                outcome = "the run could not be watched any longer; check the VM and the ticket"
                break
            sleep(POLL_SECONDS)
            continue
        if vm != seen_vm:
            say({"TERMINATED": "VM stopped", "RUNNING": "VM running"}.get(vm, f"VM {vm.lower()}"))
            seen_vm = vm
        if state != seen_state:
            say(f"ticket {state}")
            seen_state = state
        for line in progress_lines(progress, current, total):
            say(line)
        progress = current or progress
        final = state in ("done", "rejected")
        if final and vm == "TERMINATED":
            break
        if final:
            finished_since = finished_since if finished_since is not None else clock()
            if vm == "RUNNING" and clock() - finished_since >= LINGER_SECONDS:
                say("the ticket is finished but the VM is still running; stopping it")
                try:
                    cloud.vm_stop()
                except Problem as error:
                    say(clean(error, settings))
                finished_since = clock()
        elif vm == "TERMINATED":
            if state == "claimed":
                outcome = "interrupted (probably preempted); re-run the workflow to resume"
                break
            stopped_with_pending += 1
            if stopped_with_pending >= 3:
                outcome = ("the VM stopped without taking the ticket (preempted at boot, the boot service is not "
                           "installed, or an older ticket was pending)")
                break
        elif state == "pending" and vm == "RUNNING":
            running_since = running_since if running_since is not None else clock()
            if clock() - running_since >= PICKUP_SECONDS:
                outcome = "the VM did not take the ticket (boot service not installed, or an older ticket was pending)"
                break
        if clock() >= deadline:
            outcome = "the workflow's time limit was reached; the run may still be going on the VM"
            break
        sleep(POLL_SECONDS)
    summary = None
    try:
        found = cloud.read(f"logs/queue_{run_id}.summary.txt")
        summary = parse_summary(found[0]) if found else None
    except Problem as error:
        say(clean(error, settings))
    passed, reason = verdict(state, record, summary, outcome)
    write_summary(settings, passed, reason, state, summary)
    say(("PASSED: " if passed else "FAILED: ") + clean(reason, settings))
    return passed


def cleanup(settings, cloud, sleep=time.sleep, say=print):
    """Runs whatever happened. Never stops a run that has claimed its ticket and is still working."""
    remembered = settings.state()
    if not (remembered.get("submitted") or remembered.get("start_requested")):
        say("nothing to clean up")
        return True
    run_id, ok = settings.run_id, True
    state, record = ticket_state(cloud, run_id)
    if state == "pending":  # first, so that a VM still booting cannot take it
        name = f"tickets/pending/{run_id}.json"
        found = cloud.read(name)
        if found:
            moved = record | {"state": "rejected", "reason": "workflow ended before VM picked it up",
                              "rejected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
            cloud.create(f"tickets/rejected/{run_id}.json", json.dumps(moved, indent=2))
            if cloud.delete(name, found[1]):
                say("the unclaimed ticket was moved to rejected")
            else:
                say("the ticket changed while being cancelled")
        state, record = ticket_state(cloud, run_id)
        if cloud.read(f"tickets/claimed/{run_id}.json"):
            state = "claimed"
    if remembered.get("start_requested"):
        working = False
        if state == "claimed":
            progress = read_progress(cloud, run_id)
            working = progress is None or progress.get("state") == "running"
        status = cloud.vm_status()
        if status == "TERMINATED":
            say("the VM is stopped")
        elif working:
            say("the run is still working, so the VM is left on; it stops itself when the queue ends")
        else:
            for attempt in range(3):
                try:
                    cloud.vm_stop()
                    say("asked the VM to stop")
                    break
                except Problem as error:
                    say(clean(error, settings))
                    sleep(10)
            else:
                say("COULD NOT STOP THE VM: stop it by hand now")
                ok = False
    if not remembered.get("reported"):
        write_summary(settings, False, "the workflow ended before the run could be judged", state, None)
    return ok


OUTPUT_FILES = ("meta.json", "results.jsonl", "scores.jsonl", "summary.json")
COLLECT_SECONDS = 240


def redact(text, settings):
    """Hide what identifies the project, because artifacts of a public repository can be downloaded."""
    for name in ("GCP_WIF_PROVIDER", "GCP_SERVICE_ACCOUNT", "GCP_PROJECT", "BUCKET", "VM_HOST", "VM_NAME", "VM_ZONE"):
        value = settings.env.get(name, "").strip().removeprefix("gs://").strip("/")
        if len(value) >= 4:
            text = text.replace(value, f"<{name.lower()}>")
    text = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<account>", text)
    text = re.sub(r"\b(\d{1,3}\.){3}\d{1,3}\b", "<address>", text)
    return re.sub(r"/home/[^/\s\"']+", "/home/<user>", text)


def output_names(settings, root):
    """The output names of the queue file at this commit."""
    queue, sha = settings.get("QUEUE"), settings.get("GITHUB_SHA")
    shown = subprocess.run(["git", "show", f"{sha}:{queue}"], cwd=root, capture_output=True, text=True, encoding="utf-8")
    if shown.returncode != 0:
        raise Problem(f"{queue} cannot be read at this commit")
    copy = settings.state_file.with_name("collect_queue.txt")
    copy.write_text(shown.stdout, encoding="utf-8", newline="\n")
    try:
        return [name for _, name, _ in queue_logic.parse_queue(copy, root=root)]
    except (OSError, ValueError) as error:
        raise Problem(f"the queue is not valid: {clean(error)}")


def collect(settings, cloud, root=ROOT, clock=time.monotonic, say=print):
    """Copy what the run produced into artifact/<run id>/. Whatever is missing is noted, never fatal."""
    run_id = settings.run_id
    target = Path(settings.env.get("ARTIFACT_DIR") or "artifact") / run_id
    try:
        names = output_names(settings, root)
    except Problem as error:
        say(f"::warning::{clean(error, settings)}")
        names = []
    wanted = [f"experiments/{name}/{file}" for name in names for file in OUTPUT_FILES]
    wanted += [f"logs/queue_{run_id}.summary.txt", f"logs/queue_{run_id}.log", f"logs/ticket_{run_id}.log",
               f"progress/{run_id}.json"]
    deadline = clock() + COLLECT_SECONDS
    saved, notes = 0, []
    for name in wanted:
        if clock() > deadline:
            notes.append(f"not fetched (time limit): {name}")
            continue
        try:
            found = cloud.read(name)
        except Problem as error:
            notes.append(f"could not read: {name} ({clean(error, settings)})")
            continue
        if found is None:
            notes.append(f"missing: {name}")
            continue
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(redact(found[0], settings).encode("utf-8"))
        saved += 1
    if notes or saved:
        target.mkdir(parents=True, exist_ok=True)
        header = ("Copied from the results bucket by the workflow. Project, bucket, VM names, home folders, addresses and "
                  "accounts are replaced by <...>; the originals in the bucket are unchanged.\n")
        (target / "COLLECTED.txt").write_text(header + "\n".join(notes) + ("\n" if notes else ""), encoding="utf-8")
    say(f"collected {saved} file(s); {len(notes)} not available")
    for note in notes[:12]:
        say("  " + redact(note, settings))
    return True


def main(argv, env=os.environ):
    settings = Settings(env)
    command = argv[0] if len(argv) == 1 else None
    try:
        if command == "validate":
            validate(settings)
            return 0
        steps = {"wait-vm": wait_vm, "submit": submit, "start": start, "watch": watch, "cleanup": cleanup,
                 "collect": collect}
        if command not in steps:
            print(__doc__, file=sys.stderr)
            return 2
        if command == "collect":  # a help for the reader, never a reason to fail the run
            try:
                steps[command](settings, Cloud(settings))
            except Exception as error:
                print(f"::warning::collecting the outputs failed: {clean(error, settings)}")
            return 0
        result = steps[command](settings, Cloud(settings))
        return 1 if result is False else 0
    except Problem as error:
        print(f"::error::{clean(error, settings)}")
        return 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", line_buffering=True)
    sys.exit(main(sys.argv[1:]))
