"""Create a new binding using an independently verified search-ID export for one index.

The JSON evidence is a list of {index_pid, pid, text} records. Index IDs and text
must come from the indexed collection used by the backend, not row enumeration
of the old module map. No model is loaded by this tool.
"""
import argparse
import json
from pathlib import Path

from pipeline.config import add_arguments, from_args, required, using
from retrieval.documents import catalog, checkpoint_for_index, digest


def build_binding(cfg, index_name, evidence):
    with using(cfg):
        docs = catalog()
    rows = {}
    for entry in evidence:
        key, pid = entry["index_pid"], entry["pid"]
        if type(key) is not int or key < 0 or key in rows or pid not in docs.by_pid:
            raise ValueError(f"Invalid search ID or external PID: {entry}")
        rows[key] = docs.by_pid[pid]
        if entry["text"] != rows[key]["text"].translate(str.maketrans({"\t": " ", "\r": " ", "\n": " "})):
            raise ValueError(f"Passage evidence mismatch for search ID {key}")
    if len(rows) != len(docs.by_pid) or {r["pid"] for r in rows.values()} != set(docs.by_pid):
        raise ValueError("Incomplete index evidence")
    metadata = required(cfg.index_root / cfg.experiment / "indexes" / index_name / "metadata.json", "index metadata")
    return {"manifest_sha256": docs.sha256, "metadata_sha256": digest(metadata.read_bytes()),
            "collection_sha256": digest(required(cfg.collection_path, "collection_path").read_bytes()),
            "bindings": [[key, row["pid"]] for key, row in rows.items()]}


def verify_legacy_index(cfg, index_name):
    """Check this project's single-shard, BERT/ColBERT v3-builder layout offline."""
    import string
    from tokenizers import Tokenizer

    with using(cfg):
        docs = catalog()
    index = cfg.index_root / cfg.experiment / "indexes" / index_name
    meta = json.loads((index / "metadata.json").read_text(encoding="utf-8"))["config"]
    shard = json.loads((index / "0.metadata.json").read_text(encoding="utf-8"))
    lengths = json.loads((index / "doclens.0.json").read_text(encoding="utf-8"))
    if list(index.glob("doclens.*.json")) != [index / "doclens.0.json"]:
        raise ValueError("Legacy verification supports a single shard")
    if shard["passage_offset"] != 0 or shard["num_passages"] != len(lengths):
        raise ValueError("Index passage count or offset mismatch")
    tokenizer = Tokenizer.from_file(str(required(checkpoint_for_index(cfg, index_name) / "tokenizer.json", "tokenizer")))
    punctuation = {tokenizer.encode(c, add_special_tokens=False).ids[0] for c in string.punctuation}
    tokenizer.enable_truncation(max_length=meta["doc_maxlen"])
    evidence = []
    with cfg.collection_path.open(encoding="utf8") as collection:
        for index_id, (line, length) in enumerate(zip(collection, lengths, strict=True)):
            external, text = line.rstrip("\r\n").split("\t", 1)
            ids = tokenizer.encode(". " + text).ids
            ids[1] = tokenizer.token_to_id("[unused1]")
            count = sum(token not in punctuation for token in ids) if meta["mask_punctuation"] else len(ids)
            if count != length:
                raise ValueError(f"Stored index length disagrees with TSV row {index_id}")
            if index_id == 0 and (external, text) == ("id", "text"):
                continue  # verified header occupies a real index slot, has no document
            pid = int(external)
            if pid not in docs.by_pid:
                raise ValueError(f"Unknown TSV passage ID {pid}")
            evidence.append({"index_pid": index_id, "pid": pid, "text": text})
    return build_binding(cfg, index_name, evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--index-name", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evidence", type=Path)
    mode.add_argument("--verify-legacy-tsv", action="store_true")
    args = parser.parse_args()
    cfg = from_args(args)
    if args.verify_legacy_tsv:
        binding = verify_legacy_index(cfg, args.index_name)
    else:
        binding = build_binding(cfg, args.index_name, json.loads(args.evidence.read_text(encoding="utf8")))
    with cfg.passage_map.open("x", encoding="utf8") as output:
        json.dump({args.index_name: binding}, output, indent=2)
