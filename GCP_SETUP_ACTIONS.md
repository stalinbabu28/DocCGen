# Running a queue from GitHub Actions: one-time setup

The workflow **Run on VM** (`.github/workflows/run-on-vm.yml`) checks the queue file, writes a job ticket to the bucket, starts the VM, follows the run and reports the result. It never connects to the VM. Job tickets must already work by hand (`SETUP_LINUX.md` section 11).

Do the parts **in this order**. In particular, create the GitHub environment (part 3) **before** the workflow file reaches GitHub: if a run names an environment that does not exist, GitHub creates it with no approval rule.

## 0. Names used below

| Placeholder | Meaning |
|---|---|
| `<PROJECT_ID>` | your Google Cloud project ID |
| `<PROJECT_NUMBER>` | its number: `gcloud projects describe <PROJECT_ID> --format="value(projectNumber)"` |
| `<BUCKET>` | the results bucket, without `gs://` |
| `<VM_NAME>`, `<VM_ZONE>` | the VM and its zone |
| `<VM_HOST>` | the VM's hostname: the first folder in the bucket (normally the VM name) |
| `<REPO_ID>` | the repository's numeric ID (below) |

Find `<REPO_ID>`: open `https://api.github.com/repos/stalinbabu28/DocCGen` in a browser and take the **first** `"id"` (not the one inside `"owner"`). Or `gh api repos/stalinbabu28/DocCGen --jq .id`.

Run the commands in **Cloud Shell** (console, top right) so that quoting works as written. Set these once:

```bash
PROJECT=<PROJECT_ID>
NUMBER=<PROJECT_NUMBER>
BUCKET=<BUCKET>
VM=<VM_NAME>
ZONE=<VM_ZONE>
HOST=<VM_HOST>
REPO_ID=<REPO_ID>
gcloud config set project "$PROJECT"
gcloud services enable compute.googleapis.com iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com storage.googleapis.com
```

## 1. Service account for GitHub, with the least it needs

### 1a. Create it

```bash
gcloud iam service-accounts create gha-doccgen --display-name="GitHub Actions: run on VM"
SA="gha-doccgen@$PROJECT.iam.gserviceaccount.com"
```

Console: **IAM & Admin > Service Accounts > Create service account**, name `gha-doccgen`. Skip both optional steps: **give it no project roles**.

### 1b. Three small custom roles

A custom role is only defined in the project; it grants nothing until bound, and each is bound to one resource below.

```bash
gcloud iam roles create ghaVmControl --project="$PROJECT" --title="GHA VM control" \
    --permissions=compute.instances.get,compute.instances.start,compute.instances.stop
gcloud iam roles create ghaObjectRead --project="$PROJECT" --title="GHA object read" \
    --permissions=storage.objects.get
gcloud iam roles create ghaTicketWrite --project="$PROJECT" --title="GHA ticket write" \
    --permissions=storage.objects.create,storage.objects.delete
```

Console: **IAM & Admin > Roles > Create role**, add exactly the permissions listed.

| Permission | Why it cannot be avoided |
|---|---|
| `compute.instances.get` | read the VM's status |
| `compute.instances.start`, `.stop` | start it; stop it if something went wrong |
| `storage.objects.get` | read the ticket, progress, summary, and the run's outputs (`experiments/`) for the artifact |
| `storage.objects.create` | write the ticket |
| `storage.objects.delete` | remove an unclaimed ticket from `pending/` when cancelling it (the bucket keeps the old version). It also allows deleting old versions **under `tickets/`** |

Not granted: `compute.zoneOperations.get` (the workflow does not wait on operations) and `storage.objects.list` (it cannot be limited to a folder; the workflow reads exact names).

### 1c. Bind VM control to this one VM

```bash
gcloud compute instances add-iam-policy-binding "$VM" --zone="$ZONE" \
    --member="serviceAccount:$SA" --role="projects/$PROJECT/roles/ghaVmControl"
```

Console: **Compute Engine > VM instances**, tick the VM, open the **Permissions** panel (or **Show info panel**), **Add principal**, paste the account, choose **GHA VM control**.

### 1d. Bind bucket access to four folders

Conditions on object names need **uniform bucket-level access**. Check, and turn it on if it is off (this removes per-object ACLs; the VM's access is by IAM and is unaffected):

```bash
gcloud storage buckets describe "gs://$BUCKET" --format="value(uniform_bucket_level_access)"
gcloud storage buckets update "gs://$BUCKET" --uniform-bucket-level-access
```

```bash
P="projects/_/buckets/$BUCKET/objects/$HOST"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
    --member="serviceAccount:$SA" --role="projects/$PROJECT/roles/ghaObjectRead" \
    --condition="title=gha-read,expression=resource.name.startsWith('$P/tickets/') || resource.name.startsWith('$P/progress/') || resource.name.startsWith('$P/logs/')"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
    --member="serviceAccount:$SA" --role="projects/$PROJECT/roles/ghaTicketWrite" \
    --condition="title=gha-tickets,expression=resource.name.startsWith('$P/tickets/')"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
    --member="serviceAccount:$SA" --role="projects/$PROJECT/roles/ghaObjectRead" \
    --condition="title=gha-read-experiments,expression=resource.name.startsWith('$P/experiments/')"
```

The last command lets the workflow attach the run's outputs (part 6). **If you set this up before the artifact feature existed, run only that last command** (with `PROJECT`, `BUCKET`, `HOST`, `SA` set as in parts 0 and 1, and `P="projects/_/buckets/$BUCKET/objects/$HOST"`). It adds a second, separate condition, so nothing already set up changes. Console: **Cloud Storage > Buckets > (bucket) > Permissions > Grant access**, role **GHA object read**, condition `resource.name.startsWith('projects/_/buckets/<BUCKET>/objects/<VM_HOST>/experiments/')`.

Console: **Cloud Storage > Buckets > (bucket) > Permissions > Grant access**; choose the role, then **Add IAM condition > Condition editor**, and paste the expression with your real names.

Reading `logs/` includes the full run logs, and reading `experiments/` includes every output. The workflow reads only this run's files, by exact name.

## 2. Let GitHub sign in without a key (Workload Identity Federation)

```bash
gcloud iam workload-identity-pools create github --location=global --display-name="GitHub"
gcloud iam workload-identity-pools providers create-oidc doccgen \
    --location=global --workload-identity-pool=github --display-name="DocCGen repo" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository_id=assertion.repository_id,attribute.environment=assertion.environment" \
    --attribute-condition="assertion.repository_id == '$REPO_ID' && assertion.environment == 'vm-runs'"
gcloud iam service-accounts add-iam-policy-binding "$SA" --role=roles/iam.workloadIdentityUser \
    --member="principalSet://iam.googleapis.com/projects/$NUMBER/locations/global/workloadIdentityPools/github/attribute.repository_id/$REPO_ID"
```

Console: **IAM & Admin > Workload Identity Federation > Create pool** (`github`), provider type **OpenID Connect (OIDC)**, name `doccgen`, issuer as above, audience default; enter the three mappings and the condition. Then on the pool: **Grant access > using service account impersonation**, choose `gha-doccgen`, and select principals by `repository_id` = your ID.

Print the provider's full name (you need it in part 3):

```bash
gcloud iam workload-identity-pools providers describe doccgen --location=global \
    --workload-identity-pool=github --format="value(name)"
```

The condition means: only this repository, and only a job that has passed the `vm-runs` approval. A workflow on another branch cannot get the login without your click, because it cannot do so without naming that environment.

## 3. GitHub settings

### 3a. The environment

Repository **Settings > Environments > New environment**, name exactly `vm-runs`.

- Tick **Required reviewers** and add yourself.
- Leave **Prevent self-review** **off**, or you cannot approve your own runs.
- Recommended: **Deployment branches and tags > Selected branches**, and add only the branches you run from (for example `main`, `phase1-portability`).

**Before approving a run, check which branch it is from.** Approval lets that branch's version of the workflow use the login.

### 3b. The settings the workflow reads

**Settings > Secrets and variables > Actions.** Add these as **secrets** (recommended: they are hidden in the public run log). Variables of the same names also work, but GitHub prints variables in the log.

| Name | Value | Where to find it |
|---|---|---|
| `GCP_PROJECT` | `<PROJECT_ID>` | console, project picker |
| `GCP_WIF_PROVIDER` | `projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/github/providers/doccgen` | the command at the end of part 2 |
| `GCP_SERVICE_ACCOUNT` | `gha-doccgen@<PROJECT_ID>.iam.gserviceaccount.com` | part 1a |
| `VM_NAME` | `<VM_NAME>` | Compute Engine > VM instances |
| `VM_ZONE` | `<VM_ZONE>` | same page, Zone column |
| `BUCKET` | `<BUCKET>` (no `gs://`) | Cloud Storage > Buckets |
| `VM_HOST` | `<VM_HOST>` | the top folder inside the bucket |

### 3c. Put the workflow on the default branch

GitHub shows the **Run workflow** button only for workflows on the default branch (`main`). Merge your work into `main`. When running, you can then pick any branch that also contains the workflow.

## 4. First test

The VM already holds an output called `ticket_smoke8_b2`, so running the smoke queue unchanged would skip it (same commit) or fail as `stale_complete` (newer commit). Give it a new name:

1. In `vm/ticket_smoke_queue.txt` change `ticket_smoke8_b2` to `ticket_smoke8_b2_gha1`, commit and push.
2. Check the VM is **stopped** and no ticket is waiting:
   `gcloud storage ls "gs://<BUCKET>/<VM_HOST>/tickets/pending/"` should report no matches.
3. GitHub: **Actions > Run on VM > Run workflow**, pick the branch, queue `vm/ticket_smoke_queue.txt`.
4. The run waits for approval: **Review deployments > vm-runs > Approve**.

**Success also leaves an artifact** (part 6) at the bottom of the run page, named `doccgen-gha-<number>-<attempt>`.

**Success looks like:** lines such as `the VM is starting`, `ticket claimed`, `tests passed`, `job 1/1 done (ticket_smoke8_b2_gha1)`, `ticket done`, `VM stopped`, `PASSED`, a green run with a ✅ summary table, and the VM stopped.

For the next test use a new name again (`..._gha2`), unless you run the same commit and are happy to see it skipped.

## 5. If it shows ❌

**First check that the VM is stopped** (Compute Engine > VM instances). Then read the last lines of the log.

| Message | Meaning and fix |
|---|---|
| `the setting ... is missing` | add it (3b) |
| sign-in step fails | provider name, repository ID or environment name differs (2, 3a); a new binding can take a few minutes |
| `gcloud failed ... permission` | a binding in part 1 is missing. If it mentions `actAs` or "service account user", grant `roles/iam.serviceAccountUser` **on the VM's own service account only**: `gcloud iam service-accounts add-iam-policy-binding <VM_SERVICE_ACCOUNT> --member="serviceAccount:$SA" --role=roles/iam.serviceAccountUser` |
| `Cloud Storage answered 403` | the bucket conditions in 1d, usually `<VM_HOST>` or the bucket name |
| `VM is in use` | stop it, or wait for the current run |
| `did not start after 5 tries` | no Spot capacity; try later |
| `did not take the ticket` / `stopped without taking the ticket` | boot service not installed, or an older ticket was pending (check `pending/`) |
| `the ticket was rejected: ...` | the reason says why; `vm\ticket_status.ps1 -RunId gha-<number>-<attempt>` shows more |
| `interrupted (probably preempted)` | use **Re-run all jobs**: same commit, new ticket, partial jobs resume |
| `time limit was reached` | the queue is longer than 5.5 hours. The VM keeps running and stops itself; check with `ticket_status.ps1` |

**Cancelling a run** removes an unclaimed ticket and stops the VM. Once the VM has claimed the ticket, cancelling does **not** stop it: the queue finishes and the VM shuts itself down. To stop it at once, stop the VM yourself.

## 6. The outputs as a GitHub artifact

After the run, the workflow copies the run's results from the bucket and attaches them to the run page, **whatever the result was** (steps *Collect the outputs* and *Attach the outputs*). They cannot change a pass or a fail: if they break, the run only shows a warning.

- **What is in it**, under `gha-<number>-<attempt>/`: for each output named in the queue file, `meta.json`, `results.jsonl`, `scores.jsonl` and `summary.json` (under `experiments/<name>/`); this run's queue summary and log, the ticket runner's log, `progress.json`; and `COLLECTED.txt`, which lists anything that was not there (for example a run that stopped early).
- **Name and expiry:** `doccgen-gha-<number>-<attempt>`, kept **30 days**, then deleted by GitHub. The bucket keeps the originals.
- **Download:** run page > **Artifacts** > the name.
- **Who can download it: on a public repository, other signed-in GitHub users can, not only you.** The workflow therefore replaces the project, bucket, VM and zone names, `/home/<name>` folders, IP addresses and account addresses with `<...>`. So `meta.json` in the artifact is **not** the original: use the bucket copy (`vm\fetch_results.ps1`) for analysis. The text of the model's outputs and the task queries are in `results.jsonl` and are visible too. Look at the first artifact yourself before relying on this: a name the workflow does not know about (for example your user name used somewhere other than in a home path) is not replaced.
- **Permission:** read on `experiments/`, the command at the end of part 1d.
