#requires -Version 7.3
# Runs one CUDA job from GitHub Actions on this Windows PC, then exits. Needs `gh` signed in as the
# maintainer, and what tools/README.md lists. Jobs run as you, with your access: approve accordingly.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = 'gregorycarnegie/face-crop-studio'
$runner = Join-Path $env:LOCALAPPDATA 'fcs-cuda-runner'

if ((gh api "repos/$repo/actions/permissions/fork-pr-contributor-approval" --jq .approval_policy) -ne 'all_external_contributors') {
    throw 'Set Settings > Actions > General > Approval for running fork pull request workflows to "all external contributors" first.'
}

if (!(Test-Path "$runner/run.cmd")) {
    $asset = gh api repos/actions/runner/releases/latest --jq '.assets[] | select(.name | test("^actions-runner-win-x64-[0-9.]+zip$")) | {url: .browser_download_url, digest}' | ConvertFrom-Json
    $zip = New-TemporaryFile
    try {
        Invoke-WebRequest $asset.url -OutFile $zip
        if ("sha256:$((Get-FileHash $zip).Hash)" -ne $asset.digest) { throw 'The runner does not match its checksum' }
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $runner)
    } finally {
        Remove-Item -LiteralPath $zip
    }
}

Copy-Item "$PSScriptRoot/job-started.ps1" $runner -Force
$env:ACTIONS_RUNNER_HOOK_JOB_STARTED = "$runner\job-started.ps1"
# Left behind when the last start was stopped before a job came.
Remove-Item "$runner/.runner", "$runner/.credentials", "$runner/.credentials_rsaparams" -Force -ErrorAction Ignore
$token = gh api --method POST "repos/$repo/actions/runners/registration-token" --jq .token
& "$runner/config.cmd" --unattended --ephemeral --replace --url "https://github.com/$repo" --token $token --name "$env:COMPUTERNAME-cuda" --labels fcs-cuda
& "$runner/run.cmd"
