"""Profile DocCGen generation on a real model: where does the time go outside the model forward?

Two passes over the same tasks:
  1. an unprofiled timing pass (wall time; forward time from the adapter's own counters);
  2. a cProfile pass over generate(), reported by cumulative time and by self time.
The generated outputs and token traces are saved so that a later run (after an optimisation) can be
compared token for token with `--compare`.

    python -m evaluation.profile_decoder --config configs/qwen25coder3b_b2_k3_smoke.json --n 8 --label before
    python -m evaluation.profile_decoder --config ... --n 8 --label after --compare outputs/profiling/before.json

Uses the development (valid) part only. Nothing here touches existing experiment outputs.
"""

import argparse
import cProfile
import io
import json
import pstats
import time
from pathlib import Path

from evaluation.retrieval_eval import read
from evaluation.run_experiment import load_config, select_tasks
from evaluation.score_generation import make_modules  # noqa: F401  (imported to fail early if the scorer breaks)
from pipeline.generate import Catalog, Settings, generate

ROOT = Path(__file__).resolve().parents[1]


def signature(record):
    """What must not change under a pure optimisation: the text and the chosen tokens, in order."""
    return {"id": record["id"], "status": record["status"], "output": record["output"],
            "module": record.get("module"), "trace": record.get("trace"), "rewinds": record.get("rewinds"),
            "steps": record["steps"]}


def run_tasks(adapter, catalog, tasks, settings):
    adapter.stats.__init__()
    adapter.stats.graph_replays = 0
    records, started = [], time.perf_counter()
    for task in tasks:
        records.append(generate(adapter, catalog, task, settings, gold_module=task["gold_module"]))
    return records, time.perf_counter() - started


def timing_summary(records, wall, adapter):
    forward = sum(r["forward_seconds"] for r in records)
    passes = sum(r["forward_passes"] for r in records)
    retrieval = sum(r["retrieval_seconds"] for r in records)
    latency = sum(r["latency_seconds"] for r in records)
    steps = sum(r["steps"] for r in records)
    return {"tasks": len(records), "wall_seconds": round(wall, 3), "sum_task_latency": round(latency, 3),
            "forward_seconds": round(forward, 3), "retrieval_seconds": round(retrieval, 3),
            "other_seconds": round(latency - forward - retrieval, 3), "forward_passes": passes, "decoder_steps": steps,
            "forward_ms_per_pass": round(1000 * forward / max(passes, 1), 2),
            "other_ms_per_step": round(1000 * (latency - forward - retrieval) / max(steps, 1), 2),
            "mean_task_seconds": round(latency / len(records), 3),
            "graph_replays": getattr(adapter.stats, "graph_replays", None)}


def table(stats, key, limit):
    out = io.StringIO()
    stats.stream = out
    stats.sort_stats(key).print_stats(limit)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--label", required=True)
    parser.add_argument("--compare", help="signature file from an earlier run to compare against")
    parser.add_argument("--no-profile", action="store_true", help="timing pass only")
    parser.add_argument("--no-graph", action="store_true", help="use the dynamic-cache adapter instead")
    args = parser.parse_args()

    config = load_config(args.config)
    if config["part"] != "valid":
        raise PermissionError("Profiling uses the development (valid) part only")
    if args.no_graph:
        from pipeline.model_adapter import TransformersAdapter as Adapter
    else:
        from pipeline.graph_adapter import GraphAdapter as Adapter
    adapter = Adapter(config["model_path"], quantization=config["quantization"], max_context=config["max_context"])
    data_dir = Path(config["data_dir"])
    catalog = Catalog(read(data_dir / "corpus.jsonl"), config["docs_root"], config["corpus_scope"])
    tasks = select_tasks(data_dir, config["split"], config["part"], args.n, config["seed"])
    settings = Settings(config["arm"], config["k"], config["prefill"], config["max_new_tokens"])

    adapter.set_context("warm-up")  # untimed: CUDA start-up and graph capture are not charged to a task
    adapter.scores(adapter.encode("warm-up"))
    adapter.scores(adapter.encode("warm-up") + [adapter.encode("warm-up")[0]])

    records, wall = run_tasks(adapter, catalog, tasks, settings)
    info_path = Path(config["model_path"]) / "DOWNLOAD_INFO.json"
    config["cuda_graph"] = not args.no_graph  # this script picks the adapter; the config key is not used here
    report = {"label": args.label, "adapter": type(adapter).__name__, "config": config,
              "model": adapter.loaded.__dict__,
              "model_download": json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else None,
              "timing": timing_summary(records, wall, adapter)}
    outdir = ROOT / "outputs" / "profiling"
    outdir.mkdir(parents=True, exist_ok=True)
    signatures = [signature(r) for r in records]
    (outdir / f"{args.label}.json").write_text(json.dumps({"report": report, "signatures": signatures}, indent=1), encoding="utf-8")
    print("TIMING", json.dumps(report["timing"]))

    if args.compare:
        before = json.loads(Path(args.compare).read_text(encoding="utf-8"))["signatures"]
        same = [a == b for a, b in zip(before, signatures)]
        print("COMPARE identical outputs and traces: %d of %d tasks" % (sum(same), len(same)))
        for a, b, ok in zip(before, signatures, same):
            if not ok:
                print("  DIFFERENT:", a["id"][:24], "steps", a["steps"], "->", b["steps"])

    if not args.no_profile:
        profiler = cProfile.Profile()
        profiler.enable()
        run_tasks(adapter, catalog, tasks, settings)
        profiler.disable()
        stats = pstats.Stats(profiler)
        stats.dump_stats(str(outdir / f"{args.label}.pstats"))
        text = "== by cumulative time ==\n" + table(stats, "cumulative", 40) + "\n== by self time ==\n" + table(stats, "tottime", 40)
        (outdir / f"{args.label}_profile.txt").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
