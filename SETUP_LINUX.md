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

## 9. One-command pipeline (`vm/`)

For the Deep Learning VM image on Ubuntu 22.04 with a Spot L4. This **replaces** the manual environment in section 1 (the environment is `~/envs/doccgen`, built with `uv`) and automates sections 5, 6 and 8. Sections 2 (files to copy) and 7 (rules) still apply. Not yet run on a real VM.

### Once

Cloud side, before the first run:

- Create the VM with the `cloud-platform` access scope (the default scopes cannot write to Cloud Storage), and Spot termination action **Stop**, so the disk survives a preemption.
- Create the bucket in `asia-east1` and turn on object versioning: backups never delete remote files, but a later run with the same output name overwrites them.

```bash
gcloud storage buckets create gs://BUCKET --location=asia-east1
gcloud storage buckets update gs://BUCKET --versioning
```

On the VM, with the repository at `~/doccgen/repo` and the model and documents copied as in section 2:

```bash
cd ~/doccgen/repo
bash vm/setup_vm.sh              # Python 3.11 env, packages, GPU and 4-bit checks
cp vm/vm.env.example vm/vm.env   # then set BUCKET and check the paths
bash vm/install_idle_stop.sh     # idle guard in /opt/doccgen-guard: shut down after 30 idle minutes
```

`setup_vm.sh` writes the package list to `vm/env_lock_<date>.txt`; `pip` is not installed in this environment.

### Every run

On the VM, this is the tmux command:

```bash
cd ~/doccgen/repo
tmux new-session -d -s doccgen 'bash vm/run_queue.sh vm/example_queue.txt'
tmux attach -t doccgen           # detach with Ctrl-b then d
```

Or from the laptop (needs the gcloud CLI, signed in, with the project set):

```powershell
.\vm\start_and_run.ps1 -Instance VM_NAME           # add -NoShutdown to keep the VM up
.\vm\fetch_results.ps1 -Bucket BUCKET              # later; skips runs already in outputs\
```

Run `gcloud compute ssh VM_NAME` by hand once first, so that the SSH key and host prompts are out of the way. The user name that command logs in as must be the one whose home holds `~/doccgen`.

What `run_queue.sh` does: checks the bucket is writable, runs the test suite (no job runs if it fails), then for each queue line starts, resumes or skips the job, backs it up to `gs://BUCKET/<hostname>/`, and finally shuts the VM down. It writes `outputs/logs/queue_<id>.log`, `queue_<id>.summary.txt` and `progress.json` (also uploaded to `gs://BUCKET/<hostname>/progress/<id>.json`). `<id>` is the start time, or `QUEUE_RUN_ID` (letters, digits, `_`, `-`; at most 64) if set. Add `NO_SHUTDOWN=1` in front of the command to keep it running.

- **First run on a new VM:** use `NO_SHUTDOWN=1`. The test suite has never run on Linux or on an L4, and a failure would otherwise shut the VM down before you can read it.
- **After a preemption:** start the VM and run the same command again. Do not `git pull` while a job is half done; the resume check would refuse it.
- **Shutdown:** every ending shuts the VM down, **including setup errors** (missing or broken `vm.env`, unwritable bucket, bad queue, missing model or documents). `NO_SHUTDOWN=1` keeps it up. Ctrl-C and other signals also leave it running; the idle guard stops it later. A second queue refused because one is running changes nothing.
- **Summary state:** `completed` (the queue ran to its end; check the failed list), `tests_failed`, `setup_error` or `interrupted`.
- **Same output name, new code:** a finished job recorded at another Git commit is reported as `stale_complete` and counted as failed. It is not re-run or overwritten; use a new output name. This applies to the existing `vm_pilot150_*` queues once the VM is on a newer commit.
- **Time limits:** `TESTS_TIMEOUT_MINUTES` (default 20; a timeout counts as failed tests) and `BACKUP_TIMEOUT_MINUTES` (default 10 per upload; the queue goes on). 0 = no limit.
- **Second queue:** `vm/launch.sh` now fails if the `doccgen` tmux session already exists.
- **Job limit:** `JOB_TIMEOUT_HOURS` in `vm.env` (default 6, 0 = off) stops a longer job, counts it as failed and continues the queue.
- **Uptime limit:** `MAX_UPTIME_HOURS` in `vm.env` (default 24, 0 = off) makes the idle timer back up and shut the VM down, even while busy.
- **Idle guard:** `install_idle_stop.sh` copies `idle_stop.sh` and the settings `BUCKET`, `IDLE_MINUTES`, `MAX_UPTIME_HOURS` into `/opt/doccgen-guard/`, owned by root. Checking out another branch cannot change it. **Run the installer again** after changing the script or those settings; it prints the version hash. It protects against checkouts and mistakes, not against someone with `sudo`. It also applies while you work on the VM without using the GPU; pause it with `sudo systemctl stop doccgen-idle.timer`.
- **Final test run:** `--final` is now blocked on every machine unless `DOCCGEN_ALLOW_FINAL=1`. In a queue, add `--final` after the output name and start with `ALLOW_FINAL=1 bash vm/run_queue.sh <queue>`; setting it in `vm.env` has no effect.
- **Report:** `python -B -m evaluation.pilot_report --prefix vm_pilot150_ --out outputs/vm_pilot --name vm_pilot`. Keep `--out` different from `outputs/pilot` so the laptop pilot report is not overwritten. It stops if the arms did not all run on one hostname and GPU.

Tests for the pipeline itself (no GPU or cloud needed): `python -B -m unittest discover -s vm`.

## 10. Two manual changes in Google Cloud (VM stopped)

Do these yourself. In the commands, set these first (Cloud Shell, or Git Bash with the gcloud CLI):

```bash
PROJECT=your-project-id
BUCKET=your-bucket-name
ZONE=asia-east1-b
VM=doccgen-vm
gcloud config set project "$PROJECT"
gcloud compute instances stop "$VM" --zone="$ZONE"
gcloud compute instances describe "$VM" --zone="$ZONE" --format="value(status)"   # must say TERMINATED
```

### 10a. A maximum run time that Google enforces

This stops the VM even if everything inside it has hung.

**Can it be set on an existing VM? Yes, while the VM is stopped**, according to Google's "Limit the run time of a VM" page (read 2026-12-11). That page does not say specifically that the update path works for Spot VMs, so check the result below.

Console: **Compute Engine > VM instances**, click `doccgen-vm`, **Stop** if running, **Edit**, find **Availability policies**, tick **Set a time limit for the VM**, enter 12 hours, set the termination action to **Stop** (never **Delete**), **Save**.

Command:

```bash
gcloud compute instances set-scheduling "$VM" --zone="$ZONE" \
    --max-run-duration=12h --instance-termination-action=STOP
gcloud compute instances describe "$VM" --zone="$ZONE" --format="yaml(scheduling)"
```

The last command should show `maxRunDuration` (43200 seconds), `instanceTerminationAction: STOP` and `provisioningModel: SPOT`. If the VM has a local SSD, the command also needs `--discard-local-ssds-at-termination-timestamp=true`; local SSD data is lost at the stop.

- The 12 hours start again at every start. A reboot does not reset them.
- A queue still running at 12 hours is cut off. Run the same command again on the same commit to resume.

**If Google refuses the update:** keep the boot disk and recreate the VM around it under the same name. Take a snapshot of the disk first. Then note the machine type, disk name and network settings (`describe`), run `gcloud compute instances set-disk-auto-delete "$VM" --zone="$ZONE" --disk=DISK_NAME --no-auto-delete`, delete the VM, and create it again with `--disk=name=DISK_NAME,boot=yes`, the same machine type, `--provisioning-model=SPOT`, `--instance-termination-action=STOP` and `--max-run-duration=12h`. Deleting is hard to undo: check that the snapshot and `--no-auto-delete` are in place before it.

### 10b. A service account that can only use the results bucket

See what the VM has now:

```bash
gcloud compute instances describe "$VM" --zone="$ZONE" --format="yaml(serviceAccounts)"
OLD=the-email-shown-above
gcloud projects get-iam-policy "$PROJECT" --flatten="bindings[].members" \
    --filter="bindings.members:serviceAccount:$OLD" --format="table(bindings.role)"
gcloud storage buckets get-iam-policy "gs://$BUCKET"
```

Console: the account and scopes are on the VM's details page under **API and identity management**; its project roles are under **IAM & Admin > IAM**; bucket roles are under **Cloud Storage > Buckets > (bucket) > Permissions**. An address ending in `-compute@developer.gserviceaccount.com` is the default account, which often has the broad **Editor** role.

Create the new account and give it the bucket only:

```bash
SA="doccgen-vm-sa@$PROJECT.iam.gserviceaccount.com"
gcloud iam service-accounts create doccgen-vm-sa --display-name="DocCGen VM"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
    --member="serviceAccount:$SA" --role=roles/storage.objectAdmin
# Optional, only if you want the VM's logs in Cloud Logging:
gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" --role=roles/logging.logWriter
gcloud compute instances set-service-account "$VM" --zone="$ZONE" --service-account="$SA" --scopes=cloud-platform
```

Console: **IAM & Admin > Service Accounts > Create service account**, name `doccgen-vm-sa`, skip the project roles. Then on the bucket: **Permissions > Grant access**, add that address with **Storage Object Admin**. Then on the stopped VM: **Edit**, choose it under **Service account**, **Save**. The `cloud-platform` scope is the normal choice for your own service account: its IAM roles are what limit it.

Do not remove roles from the old default account here; other things in the project may use it.

Check it before relying on it:

```bash
gcloud compute instances start "$VM" --zone="$ZONE"
gcloud compute ssh "$VM" --zone="$ZONE"
# on the VM (BUCKET as in vm/vm.env):
gcloud auth list                                     # the active account is doccgen-vm-sa
echo ok | gcloud storage cp - "gs://BUCKET/$(hostname)/write_check.txt"
cd ~/doccgen/repo && gcloud storage rsync --recursive outputs/logs "gs://BUCKET/$(hostname)/logs"
```

If a storage command fails asking for `storage.buckets.get`, also grant `roles/storage.legacyBucketReader` on the bucket. This has not been tested here.

## 11. Job tickets

A ticket is a small JSON file in the bucket that says which queue to run at which commit. The VM reads it at boot, so nothing has to SSH in. Code: `vm/ticket_runner.sh`, `vm/ticket.py`.

`gs://BUCKET/<vm-hostname>/tickets/` has `pending/`, `claimed/`, `done/` and `rejected/`. Fields: `schema_version` (1), `run_id`, `queue` (`vm/name.txt`), `sha`, `ref` (information only), `requested_at` (UTC), `requested_by`.

At each boot the runner takes the **oldest** pending ticket (others wait for later boots), claims it, checks it, checks out the commit (detached) and runs the queue in tmux session `ticket-<run_id>`. With no pending ticket it does nothing, so a manual boot behaves as before.

It **rejects** a ticket, and shuts the VM down, if: a field is wrong; the `run_id` was used before; the working tree is dirty (ignored files are fine); the commit or queue file does not exist; the queue has any `--final` line; the commit is older than ticket support; or the tmux session already exists. The `--final` check guards against accidents. It does not restrain code on the branch, which runs on the VM as written.

### Install (on the VM, once, and again after the runner changes)

```bash
cd ~/doccgen/repo
bash vm/install_ticket_service.sh      # copies to /opt/doccgen-guard, enables doccgen-ticket.service
cat /opt/doccgen-guard/TICKET_VERSION
```

The installed copy is what runs; checking out another branch does not change it. Turn it off with `sudo systemctl disable doccgen-ticket.service`.

### Manual test (from the laptop, PowerShell)

Needs the gcloud CLI, signed in, with the project set. Commit and push first.

1. Make sure the VM is stopped.
2. Submit the eight-task smoke queue and start the VM:
   ```powershell
   $env:DOCCGEN_BUCKET = "your-bucket-name"
   .\vm\submit_ticket.ps1 -Queue vm/ticket_smoke_queue.txt -Start
   ```
   The script refuses a dirty tree, a commit that is not on `origin`, and `--final` lines. `-Sha` and `-Ref` pick another commit.
3. Watch with the run id it printed:
   ```powershell
   .\vm\ticket_status.ps1 -RunId <run_id>
   ```
4. Expected: `claimed` with progress, then `done` with `"state": "completed"`, and the VM stops by itself.
5. Check: `gcloud compute instances describe doccgen-vm --zone=asia-east1-b --format="value(status)"` shows `TERMINATED`.

The smoke output is called `ticket_smoke8_b2`. At the same commit a second ticket skips it; at a newer commit it is reported `stale_complete`, so change the name in the queue file.

`NO_SHUTDOWN=1 bash /opt/doccgen-guard/ticket_runner.sh` runs the runner by hand and keeps the VM up after a rejection. An accepted queue still shuts the VM down when it ends.

### Reading tickets and problems

```powershell
.\vm\ticket_status.ps1 -RunId <run_id>          # state, reason, progress, summary
gcloud storage ls "gs://BUCKET/doccgen-vm/tickets/rejected/"
gcloud storage cat "gs://BUCKET/doccgen-vm/tickets/rejected/<run_id>.json"
```

A rejected ticket has a `reason` field. The runner's log is `logs/ticket_<run_id>.log` in the bucket (also `journalctl -u doccgen-ticket` on the VM). If a `run_id` was already used, the original summary is kept and the new one is `logs/ticket_rejected_<run_id>_<time>.summary.txt`.

- **`pending` and the VM is running:** tickets are read only at boot. Stop and start the VM.
- **`claimed` and the VM is stopped:** the run was cut off (preemption, the 12-hour limit, or a signal). Submit a **new** ticket for the same queue and commit (`-Sha <sha>`). Partial jobs resume; finished jobs are skipped. The old ticket stays in `claimed/`.

### Using the VM by hand after a ticket

A ticket leaves the repository at a detached commit, where `git pull` fails. Return to the branch with:

```bash
cd ~/doccgen/repo
git checkout phase1-portability && git pull
```

The ticket runner does not need this: it fetches and checks out the ticket's commit itself.
