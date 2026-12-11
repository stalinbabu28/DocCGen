"""Reading and writing job tickets for ticket_runner.sh. Standard library only.

    python3 -I ticket.py check <ticket.json> <run id from the file name>  # run_id<TAB>queue<TAB>sha<TAB>ref
    python3 -I ticket.py final <queue file>                              # fails if any line has --final
    python3 -I ticket.py annotate <in.json> <out.json> key=value...
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

FIELDS = ("schema_version", "run_id", "queue", "sha", "ref", "requested_at", "requested_by")
RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
QUEUE = re.compile(r"vm/[A-Za-z0-9_\-]+\.txt\Z")
SHA = re.compile(r"[0-9a-f]{40}\Z")


def check(path, name):
    """The ticket's (run_id, queue, sha, ref); ValueError says what is wrong."""
    try:
        ticket = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise ValueError("the ticket is not readable JSON")
    if not isinstance(ticket, dict) or set(ticket) != set(FIELDS):
        raise ValueError("the ticket must have exactly these fields: " + ", ".join(FIELDS))
    if type(ticket["schema_version"]) is not int or ticket["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    for key in FIELDS[1:]:
        if not isinstance(ticket[key], str) or any(ord(c) < 32 for c in ticket[key]):
            raise ValueError(f"{key} must be a one-line string")
    for key, pattern in (("run_id", RUN_ID), ("queue", QUEUE), ("sha", SHA)):
        if not pattern.match(ticket[key]):
            raise ValueError(f"{key} has the wrong form")
    if ticket["run_id"] != name:
        raise ValueError("run_id differs from the ticket's file name")
    try:
        datetime.strptime(ticket["requested_at"], "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError("requested_at must be UTC, like 2026-01-31T12:00:00Z")
    if not ticket["requested_by"]:
        raise ValueError("requested_by is empty")
    return ticket["run_id"], ticket["queue"], ticket["sha"], ticket["ref"]


def final_lines(text):
    """Numbers of the queue lines that ask for the locked test run."""
    return [number for number, line in enumerate(text.lstrip("﻿").splitlines(), 1)
            if any(word.startswith("--final") for word in line.split("#", 1)[0].split())]


def annotate(source, target, pairs):
    """Copy a ticket with extra fields; an unreadable one is kept as text."""
    try:
        text = Path(source).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        text = ""
    try:
        ticket = json.loads(text)
        if not isinstance(ticket, dict):
            raise ValueError
    except ValueError:
        ticket = {"unreadable_ticket": text[:2000]}
    ticket.update(pair.split("=", 1) for pair in pairs)
    Path(target).write_text(json.dumps(ticket, indent=2), encoding="utf-8")


def main(argv):
    command, args = argv[0], argv[1:]
    if command == "check":
        try:
            print("\t".join(check(*args)))
        except ValueError as error:
            print(error)
            return 1
    elif command == "final":
        found = final_lines(Path(args[0]).read_text(encoding="utf-8", errors="replace"))
        if found:
            print("the queue has --final on line " + ", ".join(map(str, found)) + "; the test run is manual only")
            return 1
    elif command == "annotate":
        annotate(args[0], args[1], args[2:])
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(newline="\n")  # bash reads these lines, also under Git Bash
    sys.exit(main(sys.argv[1:]))
