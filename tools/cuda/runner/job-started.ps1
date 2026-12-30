# The runner calls this before anything of a job runs. start.ps1 copies it out of the checkout, so a
# pull request cannot change it. Only this repository's own branches may use the PC, never a fork's.
$repo = 'gregorycarnegie/face-crop-studio'
$trusted = $false
try {
    $payload = Get-Content -LiteralPath $env:GITHUB_EVENT_PATH -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    $trusted = $env:GITHUB_REPOSITORY -ceq $repo -and (
        $env:GITHUB_EVENT_NAME -cin 'push', 'workflow_dispatch' -or
        ($env:GITHUB_EVENT_NAME -ceq 'pull_request' -and $payload.pull_request.head.repo.full_name -ceq $repo))
} catch {
    Write-Host $_
}
if ($trusted) { exit 0 }

Write-Host "::error::This runner only takes jobs from $repo's own branches."
# Failing is not enough: steps with `if: always()` would still run. Without its worker the job is over.
Get-Process Runner.Worker -ErrorAction Ignore |
    Where-Object Path -Like (Join-Path $PSScriptRoot '*') | Stop-Process -Force
exit 1
