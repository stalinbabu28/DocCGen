# Running DocCGen on a Linux GPU VM

Target: Ubuntu, one NVIDIA L4, Python 3.11. These steps have **not** been run on a Linux machine yet.

Layout used below:

```
~/doccgen/repo                              this repository (branch phase1-portability)
~/doccgen/venv                              Python environment
~/doccgen/models/Qwen2.5-Coder-3B-Instruct  model folder
~/doccgen/docs                              9,387 module JSON files
```

## 1. Code and Python environment

Check the driver first. `nvidia-smi` must report CUDA 12.8 or newer. The PyTorch wheel bundles its own CUDA runtime, so no CUDA toolkit is needed.

You need `python3.11` with the `venv` module, plus `git`, `tmux` and `unzip`. Many Ubuntu images do not ship Python 3.11.

```bash
mkdir -p ~/doccgen/models
git clone <repository URL> ~/doccgen/repo
cd ~/doccgen/repo
git checkout phase1-portability

python3.11 -m venv ~/doccgen/venv
source ~/doccgen/venv/bin/activate
pip install --upgrade pip
# torch first, from the CUDA 12.8 index. The default PyPI wheel is built for CUDA 13.
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-gpu.txt
python -c "import torch, bitsandbytes; print(torch.__version__, torch.cuda.get_device_name(0))"
```

## 2. Files that are not in Git

| What | Size | Where it goes |
|---|---|---|
| Model folder, **including `DOWNLOAD_INFO.json`** | 6.2 GB | `~/doccgen/models/` |
| `docs.zip` from `Structured-generation/nl2structure/guidance_pipeline/` | 16 MB | unpack to `~/doccgen/docs` |

`DOWNLOAD_INFO.json` records the model revision (`488639f1ff808d1d3d0ba301aef8c11461451ec5`). Without it, preflight and the pilot report fail and resume cannot check the revision. Cloning `Structured-generation` is not enough: its `.gitignore` excludes the documents.

From the laptop (PowerShell), with your own VM name and zone:

```powershell
gcloud compute scp --recurse C:\AI_Models\Qwen2.5-Coder-3B-Instruct VM_NAME:~/doccgen/models/ --zone=ZONE
gcloud compute scp C:\Users\<you>\...\guidance_pipeline\docs.zip VM_NAME:~/doccgen/ --zone=ZONE
```

Then on the VM (the zip already contains a `docs/` folder):

```bash
unzip -q ~/doccgen/docs.zip -d ~/doccgen/
ls ~/doccgen/docs/*.json | wc -l      # 9387
```

## 3. Environment variables

Save these in `~/doccgen/env.sh` and `source` it in every new shell, including inside tmux:

```bash
source ~/doccgen/venv/bin/activate
export DOCCGEN_MODEL_PATH="$HOME/doccgen/models/Qwen2.5-Coder-3B-Instruct"
export DOCCGEN_DOCS_ROOT="$HOME/doccgen/docs"
export DOCCGEN_TEST_MODEL="$HOME/doccgen/models/Qwen2.5-Coder-3B-Instruct"
```

`DOCCGEN_TEST_MODEL` also serves the tokenizer test. Without it, the GPU tests are skipped.

Instead of the first two variables you can create the untracked file `configs/local.json`. Only these two keys are accepted, and an environment variable wins over the file:

```json
{"model_path": "/home/you/doccgen/models/Qwen2.5-Coder-3B-Instruct", "docs_root": "/home/you/doccgen/docs"}
```

The legacy code in `pipeline/config.py` reads the same two variable names, so legacy tools in this shell will pick them up too.

## 4. Test suite

```bash
cd ~/doccgen/repo
python -B -m unittest discover -s tests -p "test_phase*.py"
```

On the laptop this runs 107 tests with none skipped. `test_phase5_graph.py` allows a logit difference of 0.6, a tolerance set on an RTX 4050; if it fails on the L4, record the numbers before changing anything.

## 5. Eight-task smoke run

```bash
tmux new -s doccgen          # detach: Ctrl-b then d; return: tmux attach -t doccgen
source ~/doccgen/env.sh
cd ~/doccgen/repo
python -B -m evaluation.run_experiment \
  --config configs/qwen25coder3b_b2_k3_smoke8_graph.json \
  --output outputs/experiments/vm_smoke8_b2_k3 2>&1 | tee ~/doccgen/vm_smoke8.log
pip freeze > outputs/pip_freeze_vm.txt
```

It uses development (validation) tasks only. In `outputs/experiments/vm_smoke8_b2_k3/meta.json` check that:

- `docs.sha256` starts with `6ea5e1a9d7bd` and `docs.files` is 9387 (same documents as the laptop);
- `data_manifest_sha256` starts with `e5260c851539` (same frozen data);
- `machine.gpu` is the L4.

These 8 tasks are also the first 8 of the laptop pilot. Outputs may differ slightly between GPUs.

## 6. Resuming an interrupted run

Repeat the same command with `--resume` added. It refuses, and lists the differences, if the config, model revision, Git commit, data, documents, hostname or GPU differ from the original run. So do not `git pull` or recreate the VM under another name while a run is unfinished.

A cut-off last line in `results.jsonl` is moved to `results.partial-*.txt` and that task is run again. `meta.json` stays as first written; each resume adds a line to `resume.jsonl`. After a resume, `wall_seconds`, `peak_vram_mib` and `adapter_stats` in `summary.json` cover only the last segment (`resumes` shows how many there were). Per-task latencies are unaffected.

## 7. Rules for full runs

- Run every arm of one comparison on the same machine. Do not compare latency between the laptop and the VM.
- Run the final `--final` test evaluation only on the VM. Each one is logged in `outputs/experiments/test_access.log` on that machine.
- There are no full-size run configs yet. The existing ones stop at 150 tasks.

## 8. Back up `outputs/` after every run

`outputs/` is not in Git, and a deleted VM takes it with it.

```bash
tar czf ~/doccgen/outputs-$(date +%Y%m%d-%H%M).tar.gz -C ~/doccgen/repo outputs
```

Then copy the archive to the laptop with `gcloud compute scp`. Unpack it into a separate folder so it cannot overwrite the laptop's own `outputs/`. Stop the VM when it is idle.
