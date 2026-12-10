"""Run one experimental arm over frozen held-out tasks and score it.

    python -B -m evaluation.run_experiment --config configs/qwen25coder3b_raw.json --output outputs/experiments/<new>

Development and the pilot use the "valid" part. The "test" part is refused unless --final is
given, and every final run is appended to a ledger so test access can be audited later.
Outputs never overwrite an earlier run: the directory must be new (or --resume continues one).
"""
import argparse
import hashlib
import json
import platform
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
ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    path = Path(path).resolve()
    config = DEFAULTS | json.loads(path.read_text(encoding="utf-8"))
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for key in ("model_path", "data_dir", "docs_root"):
        if config[key] is None:
            raise ValueError(f"Config needs {key}")
        config[key] = str((path.parent / config[key]).resolve()) if not Path(config[key]).is_absolute() else config[key]
    if config["part"] not in ("valid", "test") or config["split"] not in ("id", "ood"):
        raise ValueError("split must be id or ood and part valid or test")
    return config


def select_tasks(data_dir, split, part, n, seed):
    """Deterministic sample whose first m tasks do not change when n grows."""
    examples = {e["id"]: e for e in read(Path(data_dir) / "examples.jsonl")}
    assignment = [r["id"] for r in read(Path(data_dir) / f"split_{split}.jsonl") if r["split"] == part]
    ordered = sorted(assignment, key=lambda i: hashlib.sha256(f"{seed}|{i}".encode()).hexdigest())
    return [examples[i] for i in ordered[:n]]


def git_state():
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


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


def run(config, output, adapter, final=False, resume=False, log=print):
    if config["part"] == "test" and not final:
        raise PermissionError("The test part is locked; pass --final to use it")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    data_dir = Path(config["data_dir"])
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    corpus = read(data_dir / "corpus.jsonl")
    catalog = Catalog(corpus, config["docs_root"], config["corpus_scope"])
    modules = make_modules(catalog)
    tasks = select_tasks(data_dir, config["split"], config["part"], config["n"], config["seed"])
    settings = Settings(config["arm"], config["k"], config["prefill"], config["max_new_tokens"])
    info_path = Path(config["model_path"]) / "DOWNLOAD_INFO.json"
    meta = {"config": config, "data_manifest_sha256": hashlib.sha256((data_dir / "manifest.json").read_bytes()).hexdigest(),
            "data_claim": manifest["claim"], "task_ids": [t["id"] for t in tasks],
            "model": json.loads(info_path.read_text()) if info_path.exists() else None,
            "loaded": getattr(getattr(adapter, "loaded", None), "__dict__", None),
            "adapter": type(adapter).__name__,
            "started": datetime.now(timezone.utc).isoformat(), "environment": environment(adapter),
            "label": "reference-based proxy metrics; not a measure of real-world intent"}
    results_path = output / "results.jsonl"
    done = {json.loads(line)["id"] for line in results_path.read_text(encoding="utf-8").splitlines()} if resume and results_path.exists() else set()
    if config["part"] == "test":
        ledger = ROOT / "outputs" / "experiments" / "test_access.log"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(f"{meta['started']} {output.name} {config['arm']} {config['split']} n={len(tasks)} {meta['environment']['git']}\n")
    (output / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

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
                record = {"id": task["id"], "arm": settings.arm, "k": settings.k if settings.arm == "doccgen" else None,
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

    return score_run(output, catalog, modules, tasks,
                     {"peak_vram_mib": getattr(adapter, "peak_vram_mib", lambda: None)(),
                      "adapter_stats": adapter.stats.as_dict(), "wall_seconds": round(time.perf_counter() - started, 1)})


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


def rescore(output):
    """Recompute scores from stored generations with the current scorer; no model needed."""
    output = Path(output)
    meta = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    config = meta["config"]
    catalog = Catalog(read(Path(config["data_dir"]) / "corpus.jsonl"), config["docs_root"], config["corpus_scope"])
    wanted = set(meta["task_ids"])
    tasks = [t for t in select_tasks(config["data_dir"], config["split"], config["part"], config["n"], config["seed"])
             if t["id"] in wanted]
    old = json.loads((output / "summary.json").read_text(encoding="utf-8")) if (output / "summary.json").exists() else {}
    facts = {k: old[k] for k in ("peak_vram_mib", "adapter_stats", "wall_seconds") if k in old}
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
