"""Portable Ansible documents and independently attested search-index bindings."""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

from pipeline.config import ROOT, current, required, resource_cache


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(doc):
    module = doc["module"]
    return module if "." in module else f"{doc['collection']}.{module}"


def build_manifest(root, legacy_rows):
    """Match source basename, then verify identity. Retain original order and external IDs."""
    documents = {}
    passages = []
    seen = set()
    sources = {}
    for row in legacy_rows:
        key = row["module"]
        pid = int(row["pid"])
        if pid in seen:
            raise ValueError(f"Duplicate external PID {pid}")
        seen.add(pid)
        source = PureWindowsPath(row["source"])
        # Historical absolute paths used a flat corpus. Relative paths retain their hierarchy.
        relative = source.name if source.root else source.as_posix()
        doc_id = Path(relative).with_suffix("").as_posix()
        provenance = source.as_posix()
        if doc_id in sources and sources[doc_id] != provenance:
            raise ValueError(f"Ambiguous legacy source paths for {doc_id}")
        sources[doc_id] = provenance
        if doc_id not in documents:
            path = checked_path(root, relative)
            raw = path.read_bytes()
            doc = json.loads(raw)
            if identity(doc) != key:
                raise ValueError(f"Document identity mismatch for {key}: {path}")
            documents[doc_id] = {"module": key, "path": relative, "sha256": digest(raw),
                              "version": doc.get("collection_version"), "version_added": doc.get("version_added"),
                                 "source_name": relative}
        if documents[doc_id]["module"] != key or documents[doc_id]["path"] != relative:
            raise ValueError(f"Conflicting source for {key}")
        passages.append({"pid": pid, "doc_id": doc_id, "module": key, "chunk": row["chunk"], "text": row["text"],
                         "sha256": digest(row["text"].encode())})
    if not passages:
        raise ValueError("Empty passage corpus")
    return {"format": 1, "documents": documents, "passages": passages}


def checked_path(root, relative):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid relative document path: {relative}")
    return required(path, "document")


class Documents:
    def __init__(self, manifest, root):
        raw = required(manifest, "document_manifest").read_bytes()
        self.sha256 = digest(raw)
        data = json.loads(raw)
        if data["format"] != 1:
            raise ValueError("Unknown manifest format")
        self.paths = {}
        for key, doc in data["documents"].items():
            path = checked_path(root, doc["path"])
            content = path.read_bytes()
            if digest(content) != doc["sha256"] or identity(json.loads(content)) != doc["module"]:
                raise ValueError(f"Document identity/hash mismatch: {key}")
            self.paths[key] = str(path)
        self.by_pid = {}
        for passage in data["passages"]:
            pid = passage["pid"]
            if passage["module"] != data["documents"][passage["doc_id"]]["module"]:
                raise ValueError(f"Passage module mismatch: {pid}")
            if pid in self.by_pid or digest(passage["text"].encode()) != passage["sha256"]:
                raise ValueError(f"Duplicate PID or invalid passage hash: {pid}")
            self.by_pid[pid] = dict(passage, source=self.paths[passage["doc_id"]])
        if not self.by_pid:
            raise ValueError("Empty document manifest")


@resource_cache
def catalog():
    cfg = current()
    return Documents(cfg.document_manifest, cfg.docs_root)


def checkpoint_for_index(cfg, index_name):
    if cfg.checkpoint_path is not None:
        return required(cfg.checkpoint_path, "checkpoint_path", directory=True)
    metadata = cfg.index_root / cfg.experiment / "indexes" / index_name / "metadata.json"
    reference = json.loads(required(metadata, "index metadata").read_text())["config"].get("checkpoint")
    if not reference or PureWindowsPath(reference).anchor:
        raise ValueError("Set checkpoint_path to the local checkpoint used for this index")
    path = (ROOT / reference).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Checkpoint reference escapes project root: {reference}")
    return required(path, "checkpoint_path", directory=True)


@resource_cache
def index_rows(index_name):
    """Keys are actual Searcher result IDs, values refer to external manifest PIDs."""
    cfg = current()
    docs = catalog()
    path = required(cfg.passage_map, "passage_map (verified index bindings)")
    binding = json.loads(path.read_text(encoding="utf8")).get(index_name)
    if not binding:
        raise ValueError(f"No verified PID binding for {index_name} in {path}")
    collection = required(cfg.collection_path, "collection_path")
    if binding["collection_sha256"] != digest(collection.read_bytes()):
        raise ValueError(f"Index collection hash mismatch: {index_name}")
    metadata = required(cfg.index_root / cfg.experiment / "indexes" / index_name / "metadata.json", "index metadata")
    if binding["manifest_sha256"] != docs.sha256 or binding["metadata_sha256"] != digest(metadata.read_bytes()):
        raise ValueError(f"Index/manifest binding mismatch: {index_name}")
    rows = {}
    for index_id, pid in binding["bindings"]:
        if index_id in rows or pid not in docs.by_pid:
            raise ValueError(f"Invalid binding {index_id} -> {pid}")
        rows[index_id] = docs.by_pid[pid]
    if len(rows) != len(docs.by_pid) or {r["pid"] for r in rows.values()} != set(docs.by_pid):
        raise ValueError("Incomplete index bindings")
    return rows


def resolve_hit(rows, searcher, index_name, pid):
    """Check the binding against the passage the backend exposes for this search ID."""
    if pid not in rows:
        raise ValueError(f"Unmapped search PID {pid} in index {index_name}")
    row = rows[pid]
    observed = searcher.collection[pid]
    expected = row["text"].translate(str.maketrans({"\t": " ", "\r": " ", "\n": " "}))
    if observed != expected:
        raise ValueError(f"Searcher passage content mismatch for {index_name}, PID {pid}")
    return row


def main():
    parser = argparse.ArgumentParser(description="Create a new manifest from a historical doc_map.json")
    for flag in ("docs-root", "legacy-map", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    data = build_manifest(args.docs_root, json.loads(args.legacy_map.read_text(encoding="utf8")))
    with args.output.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
