"""Run one experimental arm over frozen held-out tasks and score it.

    python -B -m evaluation.run_experiment --config configs/qwen25coder3b_raw.json --output outputs/experiments/<new>

Development and the pilot use the "valid" part. The "test" part is refused unless --final is
given, and every final run is appended to a ledger so test access can be audited later.
Outputs never overwrite an earlier run: the directory must be new (or --resume continues one).

Machine paths: DOCCGEN_MODEL_PATH and DOCCGEN_DOCS_ROOT, or the untracked configs/local.json,
override model_path and docs_root from the config (environment first, then local.json).
--final is refused on every machine unless DOCCGEN_ALLOW_FINAL=1 is set.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from evaluation.retrieval_eval import read
from evaluation.score_generation import make_modules, score, summarise
from pipeline.generate import Catalog, Settings, generate

DEFAULTS = {
    "model_path": None, "quantization": "nf4", "arm": "raw", "k": 1, "prefill": True,
    "data_dir": "data_frozen/v1", "docs_root": None, "split": "ood", "part": "valid", "n": 300,
    "seed": "pilot-1", "max_new_tokens": 256, "max_context": 4096, "corpus_scope": "all", "notes": "",
    "cuda_graph": False,
}
OPTIONAL = {"prompt", "task_offset"}  # absent means the default, and then it is not recorded: earlier configs are unchanged
ROOT = Path(__file__).resolve().parents[1]
LOCAL_CONFIG = ROOT / "configs" / "local.json"
PATH_ENV = {"model_path": "DOCCGEN_MODEL_PATH", "docs_root": "DOCCGEN_DOCS_ROOT"}
MACHINE_KEYS = ("model_path", "data_dir", "docs_root")  # where files live, not what the run does


def local_overrides():
    if not LOCAL_CONFIG.exists():
        return {}
    local = json.loads(LOCAL_CONFIG.read_text(encoding="utf-8-sig"))
    if not isinstance(local, dict) or set(local) - set(PATH_ENV):
        unknown = sorted(set(local) - set(PATH_ENV)) if isinstance(local, dict) else "not an object"
        raise ValueError(f"Unknown keys in {LOCAL_CONFIG.name}: {unknown}")
    return local


def override(key):
    """(path, source) set for this machine, or None. Environment wins over local.json."""
    local = local_overrides()
    if key not in PATH_ENV:
        return None
    if os.environ.get(PATH_ENV[key]):
        return str(Path(os.environ[PATH_ENV[key]]).expanduser().resolve()), "env"
    if local.get(key):
        return str((LOCAL_CONFIG.parent / Path(local[key]).expanduser()).resolve()), "local"
    return None


def load_config(path):
    path = Path(path).resolve()
    config = DEFAULTS | json.loads(path.read_text(encoding="utf-8"))
    unknown = set(config) - set(DEFAULTS) - OPTIONAL
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    base = path.parent.relative_to(ROOT).as_posix() if path.parent.is_relative_to(ROOT) else str(path.parent)
    paths = {}
    for key in MACHINE_KEYS:
        written, found = config[key], override(key)
        if found:
            config[key], source = found
        elif written is None:
            raise ValueError(f"Config needs {key}")
        else:
            source = "config"
            config[key] = str((path.parent / written).resolve()) if not Path(written).is_absolute() else written
        paths[key] = {"config": written, "base": base, "resolved": config[key], "source": source}
    config["_paths"] = paths  # moved to meta["paths"] by run()
    if config["part"] not in ("valid", "test") or config["split"] not in ("id", "ood"):
        raise ValueError("split must be id or ood and part valid or test")
    offset = config.get("task_offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("task_offset must be a whole number, 0 or more")
    return config


def select_tasks(data_dir, split, part, n, seed, offset=0):
    """Deterministic sample whose first m tasks do not change when n grows.

    The tasks of the part are ordered by SHA-256 of "seed|id" and positions offset .. offset+n-1 are
    taken (config keys "task_offset" and "n"). So offset=150 gives the tasks that follow the
    150-task pilot with the same seed, none of them in it. An offset of 0 is the earlier behaviour.
    """
    examples = {e["id"]: e for e in read(Path(data_dir) / "examples.jsonl")}
    assignment = [r["id"] for r in read(Path(data_dir) / f"split_{split}.jsonl") if r["split"] == part]
    ordered = sorted(assignment, key=lambda i: hashlib.sha256(f"{seed}|{i}".encode()).hexdigest())
    return [examples[i] for i in ordered[offset:offset + n]]


def git_state():
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def manifest_sha256(path):
    """Hash of manifest.json that does not depend on the checkout's line endings.

    Line endings are normalised to CRLF because the runs recorded before this function existed
    hashed a CRLF checkout, so their recorded value is still reproduced.
    """
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest()


def docs_fingerprint(docs_root):
    """Content hash of every module document: sorted names and bytes, line endings normalised."""
    digest = hashlib.sha256()
    files = sorted(Path(docs_root).glob("*.json"), key=lambda p: p.name)
    for path in files:
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.name.encode("utf-8") + b"\0" + len(data).to_bytes(8, "big") + data)
    return {"sha256": digest.hexdigest(), "files": len(files)}


def resume_differences(original, current):
    """What differs between the run being resumed and this one; empty means it is safe."""
    found = []

    def compare(name, old, new):
        if old != new:
            found.append(f"{name}: original {old!r}, now {new!r}")

    old, new = original["config"], current["config"]
    for key in sorted((set(old) | set(new)) - set(MACHINE_KEYS)):
        compare(f"config.{key}", old.get(key), new.get(key))
    compare("model revision", (original.get("model") or {}).get("revision"), (current.get("model") or {}).get("revision"))
    compare("git commit", original["environment"]["git"]["commit"], current["environment"]["git"]["commit"])
    compare("data manifest", original["data_manifest_sha256"], current["data_manifest_sha256"])
    if original["task_ids"] != current["task_ids"]:  # too long to print in full
        found.append(f"task ids: original {len(original['task_ids'])}, now {len(current['task_ids'])}, not identical")
    if "docs" in original:
        compare("docs content", original["docs"]["sha256"], current["docs"]["sha256"])
    if "machine" in original:  # arms of one comparison must come from one machine
        for key in ("hostname", "gpu"):
            compare(f"machine {key}", original["machine"][key], current["machine"][key])
    return found


def repair_results(output):
    """Make results.jsonl safe to append to and return (finished ids, file holding a cut-off line).

    Only the final line may be incomplete. It is copied to its own file before being removed.
    """
    path = Path(output) / "results.jsonl"
    if not path.exists():
        return set(), None
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    done, saved = set(), None
    for number, line in enumerate(lines, 1):
        try:
            done.add(json.loads(line.decode("utf-8"))["id"])
        except (ValueError, KeyError, TypeError) as error:
            if number != len(lines):
                raise ValueError(f"{path} line {number} is corrupt and is not the final line") from error
            saved = path.with_name(f"results.partial-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.txt")
            with saved.open("xb") as handle:
                handle.write(line)
            lines = lines[:-1]
    kept = b"".join(lines)
    if kept and not kept.endswith(b"\n"):
        kept += b"\n"
    if kept != data:
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(kept)
        temporary.replace(path)
    return done, saved


def environment(adapter):
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    for name in ("torch", "transformers", "bitsandbytes", "accelerate", "numpy", "PyYAML", "rank-bm25", "tokenizers"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    gpu = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {"python": platform.python_version(), "platform": platform.platform(), "versions": versions,
            "gpu": gpu, "git": git_state()}


def check_final_allowed(final):
    if final and os.environ.get("DOCCGEN_ALLOW_FINAL") != "1":
        raise PermissionError("--final is blocked; set DOCCGEN_ALLOW_FINAL=1 for the one deliberate final run")


def run(config, output, adapter, final=False, resume=False, log=print):
    check_final_allowed(final)
    if config["part"] == "test" and not final:
        raise PermissionError("The test part is locked; pass --final to use it")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    paths = config.get("_paths")
    config = {k: v for k, v in config.items() if k != "_paths"}
    data_dir = Path(config["data_dir"])
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    corpus = read(data_dir / "corpus.jsonl")
    catalog = Catalog(corpus, config["docs_root"], config["corpus_scope"])
    modules = make_modules(catalog)
    tasks = select_tasks(data_dir, config["split"], config["part"], config["n"], config["seed"],
                         config.get("task_offset", 0))
    settings = Settings(config["arm"], config["k"], config["prefill"], config["max_new_tokens"],
                        config.get("prompt", "current"))
    info_path = Path(config["model_path"]) / "DOWNLOAD_INFO.json"
    weights_path = Path(config["model_path"]) / "WEIGHTS_SHA256.json"  # written by scripts.hash_weights
    meta = {"config": config, "data_manifest_sha256": manifest_sha256(data_dir / "manifest.json"),
            "data_claim": manifest["claim"], "task_ids": [t["id"] for t in tasks],
            "model": json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else None,
            "paths": paths or {k: {"config": None, "base": None, "resolved": config[k], "source": "direct"}
                               for k in MACHINE_KEYS},
            "docs": docs_fingerprint(config["docs_root"]),
            "weights_sha256": json.loads(weights_path.read_text(encoding="utf-8")) if weights_path.exists() else None,
            "loaded": getattr(getattr(adapter, "loaded", None), "__dict__", None),
            "adapter": type(adapter).__name__,
            "started": datetime.now(timezone.utc).isoformat(), "environment": environment(adapter),
            "label": "reference-based proxy metrics; not a measure of real-world intent"}
    meta["machine"] = {"hostname": platform.node(), "gpu": (meta["environment"]["gpu"] or "").split(",")[0] or None}
    results_path, meta_path = output / "results.jsonl", output / "meta.json"
    done, saved, resuming = set(), None, False
    if resume and meta_path.exists():  # every check comes before anything in the run is changed
        differences = resume_differences(json.loads(meta_path.read_text(encoding="utf-8")), meta)
        if differences:
            raise ValueError("Refusing to resume " + str(output) + ":\n  " + "\n  ".join(differences))
        resuming = True
        done, saved = repair_results(output)
        if saved:
            log(f"WARNING: removed an incomplete final line from results.jsonl; kept in {saved.name}")
    elif resume and results_path.exists():
        raise ValueError(f"Refusing to resume {output}: it has results.jsonl but no meta.json")
    if config["part"] == "test":
        ledger = ROOT / "outputs" / "experiments" / "test_access.log"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(f"{meta['started']} {output.name} {config['arm']} {config['split']} n={len(tasks)} {meta['environment']['git']}\n")
    if resuming:  # the original meta.json is kept as written
        record = {k: meta[k] for k in ("started", "environment", "machine", "paths")}
        record |= {"tasks_already_done": len(done), "partial_line_saved_as": saved.name if saved else None}
        with (output / "resume.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    else:
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # One untimed call so CUDA start-up cost is not charged to the first task.
    adapter.set_context("warm-up")
    adapter.scores(adapter.encode("warm-up"))
    adapter.stats.__init__()
    started = time.perf_counter()
    with results_path.open("a", encoding="utf-8") as handle:
        for position, task in enumerate(tasks, 1):
            if task["id"] in done:
                continue
            tick = time.perf_counter()
            try:
                record = generate(adapter, catalog, task, settings, gold_module=task["gold_module"])
            except Exception as error:  # recorded, never dropped: the task stays in the results as a failure
                record = {"id": task["id"], "arm": settings.arm, "k": settings.k if settings.arm in ("doccgen", "ir") else None,
                          "query": task["query"], "status": "exception", "output": "", "steps": 0, "generated_tokens": 0,
                          "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
                          "candidates": [], "gold_rank": None, "latency_seconds": round(time.perf_counter() - tick, 4)}
                log(f"EXCEPTION on {task['id']}: {record['error']}")
                try:
                    adapter.reset()  # the cache may be half-updated
                except Exception:
                    pass
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if position % 10 == 0 or position == len(tasks):
                log(f"{position}/{len(tasks)}  {record['latency_seconds']:.1f}s last  {time.perf_counter() - started:.0f}s total")

    facts = {"peak_vram_mib": getattr(adapter, "peak_vram_mib", lambda: None)(),
             "adapter_stats": adapter.stats.as_dict(), "wall_seconds": round(time.perf_counter() - started, 1)}
    if resuming:  # the three values above then cover the last segment only
        facts["resumes"] = len((output / "resume.jsonl").read_text(encoding="utf-8").splitlines())
    return score_run(output, catalog, modules, tasks, facts)


def score_run(output, catalog, modules, tasks, run_facts):
    """Score results.jsonl against the references and write scores.jsonl and summary.json."""
    output = Path(output)
    by_id = {t["id"]: t for t in tasks}
    records = [json.loads(line) for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    scores = [score(r, by_id[r["id"]], catalog, modules) for r in records]
    with (output / "scores.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in scores)
    summary = summarise(scores) | run_facts
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def relocate_data_dir(meta):
    """The frozen data directory on this machine for a finished run."""
    recorded, info = meta["config"]["data_dir"], (meta.get("paths") or {}).get("data_dir") or {}
    candidates = []
    if info.get("source") == "config":
        candidates.append(ROOT / info["base"] / info["config"])
    candidates.append(Path(recorded))
    parts = re.split(r"[\\/]+", recorded)  # runs from before paths were recorded: find it in this checkout
    if "data_frozen" in parts:
        candidates.append(ROOT.joinpath(*parts[parts.index("data_frozen"):]))
    for path in candidates:
        if (path / "manifest.json").is_file() and manifest_sha256(path / "manifest.json") == meta["data_manifest_sha256"]:
            return str(path.resolve())
    raise FileNotFoundError(f"No frozen data matching this run's manifest hash (recorded at {recorded})")


def relocate_docs_root(meta):
    """The documents directory on this machine for a finished run."""
    recorded, info = meta["config"]["docs_root"], (meta.get("paths") or {}).get("docs_root") or {}
    found = override("docs_root")
    candidates = [Path(found[0])] if found else []
    if not found:
        if info.get("source") == "config":
            candidates.append(ROOT / info["base"] / info["config"])
        candidates.append(Path(recorded))
    wanted = (meta.get("docs") or {}).get("sha256")  # absent in older runs
    for path in candidates:
        if path.is_dir() and (wanted is None or docs_fingerprint(path)["sha256"] == wanted):
            return str(path.resolve())
    why = "with the same content " if wanted else ""
    raise FileNotFoundError(f"No documents directory {why}found; set DOCCGEN_DOCS_ROOT (recorded at {recorded})")


def rescore(output):
    """Recompute scores from stored generations with the current scorer; no model needed."""
    output = Path(output)
    meta = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    config = meta["config"] | {"data_dir": relocate_data_dir(meta), "docs_root": relocate_docs_root(meta)}
    catalog = Catalog(read(Path(config["data_dir"]) / "corpus.jsonl"), config["docs_root"], config["corpus_scope"])
    wanted = set(meta["task_ids"])
    tasks = [t for t in select_tasks(config["data_dir"], config["split"], config["part"], config["n"], config["seed"],
                                     config.get("task_offset", 0))
             if t["id"] in wanted]
    old = json.loads((output / "summary.json").read_text(encoding="utf-8")) if (output / "summary.json").exists() else {}
    facts = {k: old[k] for k in ("peak_vram_mib", "adapter_stats", "wall_seconds", "resumes") if k in old}
    facts["rescored"] = datetime.now(timezone.utc).isoformat()
    return score_run(output, catalog, make_modules(catalog), tasks, facts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--output")
    parser.add_argument("--final", action="store_true", help="allow the locked test part")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rescore", metavar="RUN_DIR", help="rescore a finished run; loads no model")
    args = parser.parse_args()
    if args.rescore:
        print(json.dumps(rescore(args.rescore)["yaml_valid"]))
        return
    if not (args.config and args.output):
        parser.error("--config and --output are required")
    check_final_allowed(args.final)  # before the model is loaded
    config = load_config(args.config)
    if config["cuda_graph"]:
        from pipeline.graph_adapter import GraphAdapter as Adapter
    else:
        from pipeline.model_adapter import TransformersAdapter as Adapter
    adapter = Adapter(config["model_path"], quantization=config["quantization"],
                      max_context=config["max_context"])
    print(json.dumps(adapter.loaded.__dict__), flush=True)
    summary = run(config, args.output, adapter, args.final, args.resume)
    print(json.dumps({k: summary[k] for k in ("tasks", "yaml_valid", "module_correct", "schema_valid", "exact_match")}, indent=2))


if __name__ == "__main__":
    main()
