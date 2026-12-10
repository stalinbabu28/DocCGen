# Copy run results from the bucket into outputs\ on the laptop. Existing local folders are left alone.
#   .\vm\fetch_results.ps1 -Bucket <bucket-name>
param(
    [Parameter(Mandatory = $true)][string]$Bucket,
    [string]$Destination
)
if (-not $Destination) { $Destination = Join-Path (Split-Path -Parent $PSScriptRoot) 'outputs' }
$Bucket = ($Bucket -replace '^gs://', '').TrimEnd('/')
$experiments = Join-Path $Destination 'experiments'
$incoming = Join-Path $experiments '.incoming'
New-Item -ItemType Directory -Force $experiments | Out-Null

function Get-Folders($url) {
    @(& gcloud storage ls $url 2>$null) | Where-Object { "$_".EndsWith('/') } |
        ForEach-Object { ("$_".TrimEnd('/') -split '/')[-1] } | Where-Object { $_ -match '^[A-Za-z0-9_][A-Za-z0-9_.-]*$' }
}

$machines = @(Get-Folders "gs://$Bucket/")
if ($machines.Count -eq 0) { Write-Error "Nothing found in gs://$Bucket (bucket name or access?)"; exit 1 }
$failed = 0
foreach ($machine in $machines) {
    foreach ($run in @(Get-Folders "gs://$Bucket/$machine/experiments/")) {
        $target = Join-Path $experiments $run
        if (Test-Path -LiteralPath $target) { Write-Host "skip $machine/$run (already in outputs)"; continue }
        # Download aside and move, so an interrupted download is not mistaken for a finished one.
        $partial = Join-Path $incoming $run
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Recurse -Force }
        New-Item -ItemType Directory -Force $incoming | Out-Null
        & gcloud storage cp --recursive "gs://$Bucket/$machine/experiments/$run" $incoming
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $partial)) {
            Move-Item -LiteralPath $partial -Destination $target
            Write-Host "fetched $machine/$run"
        } else {
            Write-Warning "download of $machine/$run failed"; $failed++
        }
    }
    $logs = Join-Path $Destination "vm_logs\$machine"
    New-Item -ItemType Directory -Force $logs | Out-Null
    & gcloud storage rsync --recursive "gs://$Bucket/$machine/logs" $logs
    if ($LASTEXITCODE -ne 0) { Write-Warning "no logs copied for $machine" }
}
exit [int]($failed -gt 0)
