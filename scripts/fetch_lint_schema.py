"""Download the pinned ansible-lint tasks schema into an untracked folder.

    python -B -m scripts.fetch_lint_schema

ansible-lint is licensed GPL-3.0, so the file is not stored in this repository. The version, commit and
SHA-256 are recorded in evaluation/schemas/ansible_lint_tasks.source.json; anything else is refused.
"""
import hashlib
import json
import urllib.request
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "evaluation" / "schemas" / "ansible_lint_tasks.source.json"


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "schema-fetch"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def matches(data, record):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == record["sha256_lf"]


def fetch(source=SOURCE, get=download):
    """Path of the verified copy, downloading it if absent. Never replaces an existing file."""
    record = json.loads(Path(source).read_text(encoding="utf-8"))
    target = Path(source).parent / record["file"]
    if target.exists():
        if not matches(target.read_bytes(), record):
            raise ValueError(f"{target} is not the pinned file; delete it and run again")
        return target
    data = get(record["url"])
    if not matches(data, record):
        raise ValueError(f"Download from {record['url']} does not match the recorded SHA-256; nothing was written")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


if __name__ == "__main__":
    print("pinned schema verified at", fetch())
