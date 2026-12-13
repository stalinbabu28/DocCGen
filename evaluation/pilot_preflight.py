"""Static preflight for the five-arm validation pilot (loads no model).

Checks that the pilot configs differ only in the arm, that they all select the same task IDs from
the development (valid) part, that the model checkpoint is the expected revision and that nothing
would overwrite an earlier run.

    python -B -m evaluation.pilot_preflight --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5

With --full-valid it checks the 16 configs of PRE_REG_FULL_VALID.md: the 675 OOD validation tasks
after the pilot's 150, every arm under P1 and P0, differing only in arm, k and prompt.

With --prompt-ab it checks the 15 configs of PRE_REG_PROMPT_AB.md instead: every arm with every
prompt, differing only in arm, k and prompt.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from evaluation.run_experiment import MACHINE_KEYS, ROOT, load_config, select_tasks

ARMS = ("raw", "c_oracle", "b1_k1", "b2_k3", "b3_k10")
EXPECTED = {"raw": ("raw", 1), "c_oracle": ("oracle", 1), "b1_k1": ("doccgen", 1), "b2_k3": ("doccgen", 3),
            "b3_k10": ("doccgen", 10), "ir_k1": ("ir", 1), "ir_k3": ("ir", 3), "ir_k10": ("ir", 10)}
SHARED = ("model_path", "quantization", "cuda_graph", "data_dir", "docs_root", "split", "part", "seed",
          "max_new_tokens", "max_context", "corpus_scope", "n", "prefill")
VARIANTS = {"p0": "current", "p1": "no_example", "p2": "bare"}
FREE_IN_PROMPT_AB = ("arm", "k", "prompt", "notes", "_paths")
FULL_PROMPTS = {"p1": "no_example", "p0": "current"}
FULL_ARMS = ("raw", "c_oracle", "b1_k1", "b2_k3", "b3_k10", "ir_k1", "ir_k3", "ir_k10")
PILOT_TASKS, FULL_TASKS, VALID_TASKS = 150, 675, 825


def prompt_ab_problems(configs, prompts=VARIANTS):
    """configs: {(variant, arm name): loaded config}."""
    problems = []
    first_name, first = next(iter(configs.items()))
    for (variant, name), config in configs.items():
        label = f"{variant} {name}"
        arm, k = EXPECTED[name]
        if config["arm"] != arm or (arm == "doccgen" and config["k"] != k):
            problems.append(f"{label}: arm/k is {config['arm']}/{config['k']}, expected {arm}/{k}")
        if config.get("prompt") != prompts[variant]:
            problems.append(f"{label}: prompt is {config.get('prompt')!r}, expected {prompts[variant]!r}")
        for key in sorted((set(config) | set(first)) - set(FREE_IN_PROMPT_AB)):
            if config.get(key) != first.get(key):
                problems.append(f"{label}: {key} differs from {' '.join(first_name)}: "
                                f"{config.get(key)!r} vs {first.get(key)!r}")
    return problems


def existing_output_problem(name, config, head):
    """Why the queue could not continue into this existing output folder, or None."""
    meta_path = ROOT / "outputs" / "experiments" / name / "meta.json"
    if not meta_path.exists():
        return None  # stopped before meta.json was written; --resume starts it cleanly
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "output folder has an unreadable meta.json"

    def settings(values):
        return {k: v for k, v in values.items() if k not in MACHINE_KEYS and k != "_paths"}

    if settings(meta["config"]) != settings(config):
        return "output folder holds a run with a different config"
    recorded = ((meta.get("environment") or {}).get("git") or {}).get("commit")
    if not head or recorded != head:
        return f"output folder was made at commit {recorded or 'unknown'}, the checkout is at {head or 'unknown'}"
    return None


def head_commit():
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return (done.stdout.strip() or None) if done.returncode == 0 else None


def check_prompt_ab(revision, allow_existing=False):
    configs = {(v, a): load_config(ROOT / "configs" / f"qwen25coder3b_{a}_{v}_pilot150.json")
               for v in VARIANTS for a in ARMS}
    problems = prompt_ab_problems(configs)
    first = configs["p0", ARMS[0]]
    for (variant, name), config in configs.items():
        if config["part"] != "valid" or config["split"] != "ood" or config["n"] != 150:
            problems.append(f"{variant} {name}: must use the 150 OOD validation pilot tasks")
        if not config["cuda_graph"] or config["quantization"] != "nf4":
            problems.append(f"{variant} {name}: needs cuda_graph=true and nf4")
        output = f"vm_pab_{variant}_{name}"
        if (ROOT / "outputs" / "experiments" / output).exists():
            problem = (existing_output_problem(output, config, head_commit()) if allow_existing
                       else "output directory already exists")
            if problem:
                problems.append(f"{variant} {name}: {problem}")
    model = Path(first["model_path"])
    info = model / "DOWNLOAD_INFO.json"
    found = json.loads(info.read_text(encoding="utf-8"))["revision"] if info.exists() else None
    if found != revision:
        problems.append(f"model revision is {found}, expected {revision}")
    if not (model / "WEIGHTS_SHA256.json").is_file():
        problems.append("no WEIGHTS_SHA256.json: run python -B -m scripts.hash_weights (the report requires it)")
    if not Path(first["docs_root"]).is_dir():
        problems.append(f"docs_root missing: {first['docs_root']}")
    ids = [t["id"] for t in select_tasks(first["data_dir"], first["split"], first["part"], first["n"], first["seed"])]
    splits = {r["id"]: r["split"] for r in map(json.loads, Path(first["data_dir"], "split_ood.jsonl").read_text(
        encoding="utf-8").splitlines())}
    if len(set(ids)) != 150 or any(splits[i] != "valid" for i in ids):
        problems.append("the selection is not 150 distinct validation tasks")
    print(json.dumps({"configs": len(configs), "tasks": len(ids), "first_ids": ids[:3], "model_revision": found,
                      "problems": problems}, indent=1), flush=True)
    if problems:  # one line, last, for the queue summary
        print("preflight problems: " + "; ".join(problems), file=sys.stderr, flush=True)
    return 1 if problems else 0


def full_valid_selection_problems(data_dir, seed):
    """Are the 675 the validation tasks the pilot did not use, and no test task among them?"""
    pilot = [t["id"] for t in select_tasks(data_dir, "ood", "valid", PILOT_TASKS, seed)]
    rest = [t["id"] for t in select_tasks(data_dir, "ood", "valid", FULL_TASKS, seed, PILOT_TASKS)]
    parts = {r["id"]: r["split"] for r in map(json.loads, Path(data_dir, "split_ood.jsonl").read_text(
        encoding="utf-8").splitlines())}
    valid = {i for i, part in parts.items() if part == "valid"}
    problems = []
    if len(pilot) != PILOT_TASKS or len(rest) != FULL_TASKS or len(set(rest)) != len(rest):
        problems.append(f"expected {PILOT_TASKS} pilot and {FULL_TASKS} distinct new tasks, got "
                        f"{len(pilot)} and {len(set(rest))}")
    if set(pilot) & set(rest):
        problems.append(f"{len(set(pilot) & set(rest))} of the new tasks are pilot tasks")
    if len(valid) != VALID_TASKS or set(pilot) | set(rest) != valid:
        problems.append(f"pilot and new tasks are not exactly the {VALID_TASKS} validation tasks ({len(valid)} found)")
    if any(parts[i] == "test" for i in pilot + rest):
        problems.append("a test-split task is selected")
    return problems


def check_full_valid(revision, allow_existing=False):
    configs = {(v, a): load_config(ROOT / "configs" / f"qwen25coder3b_{a}_{v}_valid675.json")
               for v in FULL_PROMPTS for a in FULL_ARMS}
    problems = prompt_ab_problems(configs, FULL_PROMPTS)
    first = configs["p1", FULL_ARMS[0]]
    head = head_commit()
    for (variant, name), config in configs.items():
        if config["part"] != "valid" or config["split"] != "ood":
            problems.append(f"{variant} {name}: must use the OOD validation part")
        if config["n"] != FULL_TASKS or config.get("task_offset") != PILOT_TASKS:
            problems.append(f"{variant} {name}: needs task_offset={PILOT_TASKS} and n={FULL_TASKS}")
        if not config["cuda_graph"] or config["quantization"] != "nf4":
            problems.append(f"{variant} {name}: needs cuda_graph=true and nf4")
        output = f"vm_full_{variant}_{name}"
        if (ROOT / "outputs" / "experiments" / output).exists():
            # All 16 are looked at from either queue: the report needs one commit for all of them.
            problem = (existing_output_problem(output, config, head) if allow_existing
                       else "output directory already exists")
            if problem:
                problems.append(f"{variant} {name}: {problem}")
    model = Path(first["model_path"])
    info = model / "DOWNLOAD_INFO.json"
    found = json.loads(info.read_text(encoding="utf-8"))["revision"] if info.exists() else None
    if found != revision:
        problems.append(f"model revision is {found}, expected {revision}")
    if not (model / "WEIGHTS_SHA256.json").is_file():
        problems.append("no WEIGHTS_SHA256.json: run python -B -m scripts.hash_weights (the report requires it)")
    if not Path(first["docs_root"]).is_dir():
        problems.append(f"docs_root missing: {first['docs_root']}")
    problems += full_valid_selection_problems(first["data_dir"], first["seed"])
    print(json.dumps({"configs": len(configs), "tasks": FULL_TASKS, "task_offset": PILOT_TASKS,
                      "model_revision": found, "problems": problems}, indent=1), flush=True)
    if problems:  # one line, last, for the queue summary
        print("preflight problems: " + "; ".join(problems), file=sys.stderr, flush=True)
    return 1 if problems else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--prefix", default="pilot150_")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(EXPECTED),
                        help="arms to check (default: the five pilot arms)")
    parser.add_argument("--prompt-ab", action="store_true", help="check the prompt A/B configs")
    parser.add_argument("--full-valid", action="store_true", help="check the full validation run configs")
    parser.add_argument("--allow-existing", action="store_true",
                        help="with --prompt-ab or --full-valid: accept outputs of the same config and commit")
    args = parser.parse_args()
    if args.full_valid:
        sys.exit(check_full_valid(args.revision, args.allow_existing))
    if args.prompt_ab:
        sys.exit(check_prompt_ab(args.revision, args.allow_existing))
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
