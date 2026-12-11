# Submit a job ticket from the laptop.
#   .\vm\submit_ticket.ps1 -Queue vm/ticket_smoke_queue.txt -Bucket <name> [-Start]
# The bucket can also be set once with $env:DOCCGEN_BUCKET.
param(
    [Parameter(Mandatory = $true)][string]$Queue,
    [string]$Ref,
    [string]$Sha,
    [string]$Bucket = $env:DOCCGEN_BUCKET,
    [string]$Instance = 'doccgen-vm',
    [string]$RunId,
    [string]$Project,
    [switch]$Start
)
# Native commands write to stderr even when they succeed; their exit codes are checked instead.
$ErrorActionPreference = 'Continue'
function Stop-Submit($message) { Write-Host "NOT SUBMITTED: $message"; exit 1 }

if (-not $Bucket) { Stop-Submit 'give -Bucket or set $env:DOCCGEN_BUCKET' }
$Bucket = ($Bucket -replace '^gs://', '').TrimEnd('/')
$Queue = $Queue -replace '\\', '/'
if ($Queue -cnotmatch '^vm/[A-Za-z0-9_\-]+\.txt$') { Stop-Submit "-Queue must look like vm/name.txt, not '$Queue'" }
$root = Split-Path -Parent $PSScriptRoot

$changes = & git -C $root status --porcelain
if ($LASTEXITCODE -ne 0) { Stop-Submit 'git status failed' }
if ($changes) { Stop-Submit "the local tree is dirty; commit or remove: $($changes -join '; ')" }
if (-not $Sha) { $Sha = 'HEAD' }
$full = & git -C $root rev-parse --verify "$Sha^{commit}"
if ($LASTEXITCODE -ne 0) { Stop-Submit "unknown commit '$Sha'" }
$Sha = "$full".Trim()
& git -C $root fetch --quiet origin
if ($LASTEXITCODE -ne 0) { Stop-Submit 'git fetch origin failed' }
if (-not (& git -C $root branch -r --contains $Sha)) { Stop-Submit "commit $Sha is not pushed to origin" }
if (-not $Ref) { $Ref = "$(& git -C $root rev-parse --abbrev-ref HEAD)".Trim() }

$lines = & git -C $root show "${Sha}:$Queue"
if ($LASTEXITCODE -ne 0) { Stop-Submit "$Queue does not exist at $Sha" }
if ($lines | Where-Object { ($_ -replace '#.*$', '') -match '(^|\s)--final' }) {
    Stop-Submit 'the queue has --final lines; the test run is manual only'
}

if (-not $RunId) { $RunId = "$([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))-$($Sha.Substring(0, 7))" }
if ($RunId -cnotmatch '^[A-Za-z0-9_-]{1,64}$') { Stop-Submit "bad run id '$RunId'" }
$ticket = [ordered]@{
    schema_version = 1; run_id = $RunId; queue = $Queue; sha = $Sha; ref = $Ref
    requested_at = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ"); requested_by = "$env:USERNAME"
}
$file = Join-Path ([IO.Path]::GetTempPath()) "$RunId.json"
[IO.File]::WriteAllText($file, ($ticket | ConvertTo-Json), (New-Object Text.UTF8Encoding $false))

$projectArgs = @()
if ($Project) { $projectArgs = @('--project', $Project) }
$url = "gs://$Bucket/$Instance/tickets/pending/$RunId.json"
& gcloud storage cp $file $url --if-generation-match=0 @projectArgs
$code = $LASTEXITCODE
Remove-Item -LiteralPath $file -Force
if ($code -ne 0) { Stop-Submit "could not write $url (does it already exist?)" }
Write-Host "submitted $RunId  ($Queue at $Sha)"
Write-Host "status: .\vm\ticket_status.ps1 -RunId $RunId"

$json = & gcloud compute instances list "--filter=name=$Instance" '--format=json' @projectArgs | Out-String
$found = @(($json | ConvertFrom-Json) | ForEach-Object { $_ })
if ($found.Count -ne 1) { Write-Warning "no single instance named '$Instance'; the ticket stays pending"; exit 1 }
if ($found[0].status -eq 'RUNNING') {
    Write-Warning 'the VM is already running: tickets are read once per boot, so this one waits for the next boot'
} elseif ($Start) {
    $zone = ($found[0].zone -split '/')[-1]
    & gcloud compute instances start $Instance --zone $zone @projectArgs
    if ($LASTEXITCODE -ne 0) { Write-Warning 'the VM did not start; the ticket stays pending'; exit 1 }
} else {
    Write-Host 'the VM was not started (use -Start, or start it yourself)'
}
exit 0
