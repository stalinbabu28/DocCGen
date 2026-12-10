"""Static preflight for the five-arm validation pilot (loads no model).

Checks that the pilot configs differ only in the arm, that they all select the same task IDs from
the development (valid) part, that the model checkpoint is the expected revision and that nothing
would overwrite an earlier run.

    python -B -m evaluation.pilot_preflight --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5
"""
import argparse
import json
import sys
from pathlib import Path

from evaluation.run_experiment import ROOT, load_config, select_tasks

ARMS = ("raw", "c_oracle", "b1_k1", "b2_k3", "b3_k10")
EXPECTED = {"raw": ("raw", 1), "c_oracle": ("oracle", 1), "b1_k1": ("doccgen", 1), "b2_k3": ("doccgen", 3),
            "b3_k10": ("doccgen", 10), "ir_k1": ("ir", 1), "ir_k3": ("ir", 3), "ir_k10": ("ir", 10)}
SHARED = ("model_path", "quantization", "cuda_graph", "data_dir", "docs_root", "split", "part", "seed",
          "max_new_tokens", "max_context", "corpus_scope", "n", "prefill")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--prefix", default="pilot150_")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(EXPECTED),
                        help="arms to check (default: the five pilot arms)")
    args = parser.parse_args()
    problems, configs = [], {}
    for name in args.arms:
        path = ROOT / "configs" / f"qwen25coder3b_{name}_pilot150.json"
        configs[name] = load_config(path)
    first = configs[args.arms[0]]
    for name, config in configs.items():
        arm, k = EXPECTED[name]
        if config["arm"] != arm or (arm == "doccgen" and config["k"] != k):
            problems.append(f"{name}: arm/k is {config['arm']}/{config['k']}, expected {arm}/{k}")
        for key in SHARED:
            if config[key] != first[key]:
                problems.append(f"{name}: {key} differs from {args.arms[0]}: {config[key]!r} vs {first[key]!r}")
        if config["part"] != "valid" or config["split"] != "ood":
            problems.append(f"{name}: must use the OOD validation part, not {config['split']}/{config['part']}")
        if not config["cuda_graph"] or config["quantization"] != "nf4":
            problems.append(f"{name}: needs cuda_graph=true and nf4")
        if (ROOT / "outputs" / "experiments" / f"{args.prefix}{name}").exists():
            problems.append(f"{name}: output directory already exists")
    info = Path(first["model_path"]) / "DOWNLOAD_INFO.json"
    revision = json.loads(info.read_text(encoding="utf-8"))["revision"] if info.exists() else None
    if revision != args.revision:
        problems.append(f"model revision is {revision}, expected {args.revision}")
    if not Path(first["docs_root"]).is_dir():
        problems.append(f"docs_root missing: {first['docs_root']}")
    id_sets = {name: [t["id"] for t in select_tasks(c["data_dir"], c["split"], c["part"], c["n"], c["seed"])]
               for name, c in configs.items()}
    reference = id_sets[args.arms[0]]
    if len(reference) != first["n"] or len(set(reference)) != len(reference):
        problems.append(f"expected {first['n']} distinct task ids, got {len(reference)}/{len(set(reference))}")
    for name, ids in id_sets.items():
        if ids != reference:
            problems.append(f"{name}: task ids differ from {args.arms[0]}")
    splits = {r["id"]: r["split"] for r in map(json.loads, Path(first["data_dir"], f"split_{first['split']}.jsonl").read_text(
        encoding="utf-8").splitlines())}
    if any(splits[i] != "valid" for i in reference):
        problems.append("some selected tasks are not in the validation part")
    print(json.dumps({"arms": {n: [c["arm"], c["k"]] for n, c in configs.items()}, "tasks": len(reference),
                      "first_ids": reference[:3], "model_revision": revision, "all_in_valid_part": True,
                      "problems": problems}, indent=1))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
