# Start the VM from the laptop and launch a queue on it inside tmux.
#   .\vm\start_and_run.ps1 -Instance <vm-name> [-Queue vm/example_queue.txt] [-NoShutdown]
param(
    [Parameter(Mandatory = $true)][string]$Instance,
    [string]$Queue = 'vm/example_queue.txt',
    [string]$RepoDir = 'doccgen/repo',
    [string]$Project,
    [switch]$NoShutdown,
    [int]$SshTimeoutSeconds = 300
)
$ErrorActionPreference = 'Stop'
foreach ($value in $Queue, $RepoDir, $Instance) {
    if ($value -notmatch '^[A-Za-z0-9_./~-]+$') { throw "Unsupported characters in '$value'" }
}
$projectArgs = @()
if ($Project) { $projectArgs = @('--project', $Project) }

# The zone is whatever Google chose; ask rather than assume.
$json = & gcloud compute instances list "--filter=name=$Instance" '--format=json' @projectArgs | Out-String
if ($LASTEXITCODE -ne 0) { throw 'gcloud could not list instances' }
$found = @(($json | ConvertFrom-Json) | ForEach-Object { $_ })
if ($found.Count -ne 1) { throw "Expected one instance named '$Instance', found $($found.Count)" }
$zone = ($found[0].zone -split '/')[-1]
if ($zone -notlike 'asia-east1-*') { Write-Warning "Instance is in $zone, not asia-east1" }

Write-Host "Starting $Instance in $zone"
& gcloud compute instances start $Instance --zone $zone @projectArgs
if ($LASTEXITCODE -ne 0) { throw 'The instance did not start (a Spot VM can be out of capacity)' }

Write-Host 'Waiting for SSH'
$deadline = (Get-Date).AddSeconds($SshTimeoutSeconds)
$ErrorActionPreference = 'Continue'
while ($true) {
    & gcloud compute ssh $Instance --zone $zone @projectArgs --command true 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { break }
    if ((Get-Date) -gt $deadline) { throw "No SSH after $SshTimeoutSeconds seconds" }
    Start-Sleep -Seconds 10
}

$remote = "bash $RepoDir/vm/launch.sh $Queue"
if ($NoShutdown) { $remote += ' no-shutdown' }
& gcloud compute ssh $Instance --zone $zone @projectArgs --command $remote
if ($LASTEXITCODE -ne 0) { throw 'The queue was not started' }
Write-Host "Watch it: gcloud compute ssh $Instance --zone $zone, then: tmux attach -t doccgen"
