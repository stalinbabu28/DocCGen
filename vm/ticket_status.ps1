# Show a ticket's state, progress and summary.
#   .\vm\ticket_status.ps1 -RunId <id> -Bucket <name>
param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$Bucket = $env:DOCCGEN_BUCKET,
    [string]$Instance = 'doccgen-vm',
    [string]$Project
)
$ErrorActionPreference = 'Continue'
if (-not $Bucket) { Write-Host 'give -Bucket or set $env:DOCCGEN_BUCKET'; exit 1 }
if ($RunId -cnotmatch '^[A-Za-z0-9_-]{1,64}$') { Write-Host "bad run id '$RunId'"; exit 1 }
$base = "gs://$(($Bucket -replace '^gs://', '').TrimEnd('/'))/$Instance"
$projectArgs = @()
if ($Project) { $projectArgs = @('--project', $Project) }

function Get-Text($url) {
    $text = & gcloud storage cat $url @projectArgs 2>$null
    if ($LASTEXITCODE -eq 0) { $text -join "`n" }
}

# rejected and done first: a claimed copy can be left behind
$state = $null
foreach ($name in 'rejected', 'done', 'claimed', 'pending') {
    $body = Get-Text "$base/tickets/$name/$RunId.json"
    if ($body) { $state = $name; break }
}
if ($state) { Write-Host "ticket: $state"; Write-Host $body } else { Write-Host 'ticket: not found (or no access)' }
$progress = Get-Text "$base/progress/$RunId.json"
Write-Host '--- progress'
if ($progress) { Write-Host $progress } else { Write-Host 'none yet' }
$summary = Get-Text "$base/logs/queue_$RunId.summary.txt"
Write-Host '--- summary'
if ($summary) { Write-Host $summary } else { Write-Host 'none yet' }
exit 0
