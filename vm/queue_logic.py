"""Decisions for run_queue.sh: read a queue file and say what to do with each job. Loads no model.

    python vm/queue_logic.py list <queue>                  # "config<TAB>name<TAB>--final or -"
    python vm/queue_logic.py decide <config> <name> <flag> # fresh | resume | skip | stale_complete: .. | refuse: .. | error: ..
    python vm/queue_logic.py exceptions <name>             # tasks recorded as exceptions
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def parse_queue(path, root=ROOT):
    """[(config, name, final)]; raises ValueError listing every bad line."""
    jobs, problems, names = [], [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        if len(words) not in (2, 3) or (len(words) == 3 and words[2] != "--final"):
            problems.append(f"line {number}: expected '<config> <output name> [--final]'")
            continue
        config, name = words[:2]
        if not (Path(root) / config).is_file():
            problems.append(f"line {number}: no such config: {config}")
        if not NAME.match(name):
            problems.append(f"line {number}: output name must be a plain directory name: {name}")
        if name in names:
            problems.append(f"line {number}: output name used twice: {name}")
        names.add(name)
        jobs.append((config, name, len(words) == 3))
    if not jobs and not problems:
        problems.append("no jobs")
    if problems:
        raise ValueError("; ".join(problems))
    return jobs


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def result_ids(path):
    """Ids of the complete lines; a line cut off by a preemption is ignored here."""
    ids = set()
    if path.exists():
        for line in path.read_bytes().splitlines():
            try:
                ids.add(json.loads(line.decode("utf-8"))["id"])
            except (ValueError, KeyError, TypeError):
                pass
    return ids


def head_commit(root):
    """The checkout's current commit, or None if it cannot be read."""
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return (done.stdout.strip() or None) if done.returncode == 0 else None


def decide(config_path, name, final, allow_final, root=ROOT):
    from evaluation.run_experiment import MACHINE_KEYS, load_config

    try:
        config = load_config(Path(root) / config_path)
    except (OSError, ValueError) as error:
        return f"error: config cannot be loaded: {error}"
    if (final or config["part"] == "test") and not allow_final:
        return "refuse: uses --final or the test split; set ALLOW_FINAL=1 on the command line to allow it"
    if config["part"] == "test" and not final:
        return "error: a test-split job needs --final on its queue line"

    output = Path(root) / "outputs" / "experiments" / name
    results, meta_path = output / "results.jsonl", output / "meta.json"
    if not output.exists():
        return "fresh"
    if not meta_path.exists():
        # Stopped between creating the directory and writing meta.json: --resume starts it cleanly.
        return "error: results.jsonl without meta.json" if results.exists() else "resume"
    meta = read_json(meta_path)
    if meta is None:
        if results.exists():
            return "error: meta.json is unreadable but there are results"
        meta_path.replace(output / "meta.json.broken")
        return "resume"

    def settings(values):
        return {k: v for k, v in values.items() if k not in MACHINE_KEYS and k != "_paths"}

    if settings(meta["config"]) != settings(config):
        return "error: this output name holds a run with a different config"
    summary = read_json(output / "summary.json")
    wanted = set(meta["task_ids"])
    if summary and summary.get("tasks") == len(wanted) and wanted <= result_ids(results):
        # Complete results are only "already done" for the code that is checked out now.
        recorded = ((meta.get("environment") or {}).get("git") or {}).get("commit")
        current = head_commit(root)
        if recorded and recorded == current:
            return "skip"
        return (f"stale_complete: outputs/experiments/{name} was completed at commit {recorded or 'unknown'}, "
                f"the checkout is at {current or 'unknown'}. It was not re-run or overwritten; "
                "pick a new output name in the queue file.")
    return "resume"


def exceptions(name, root=ROOT):
    summary = read_json(Path(root) / "outputs" / "experiments" / name / "summary.json") or {}
    return summary.get("status", {}).get("exception", 0)


def main(argv):
    command, args = argv[0], argv[1:]
    if command == "list":
        try:
            jobs = parse_queue(args[0])
        except (OSError, ValueError) as error:
            print(f"queue error: {error}", file=sys.stderr)
            return 2
        sys.stdout.write("".join(f"{c}\t{n}\t{'--final' if f else '-'}\n" for c, n, f in jobs))
    elif command == "decide":
        print(decide(args[0], args[1], args[2] == "--final", os.environ.get("ALLOW_FINAL") == "1"))
    elif command == "exceptions":
        print(exceptions(args[0]))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(newline="\n")  # bash reads these lines, also under Git Bash
    sys.exit(main(sys.argv[1:]))
