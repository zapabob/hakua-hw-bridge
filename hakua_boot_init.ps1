# Hakua Hardware Bridge SDK boot health verifier (non-privileged, user-scope)
$ErrorActionPreference = 'Stop'
$root = 'H:\Strata\hakua-hw-bridge'
$exe = Join-Path $root 'hakua_hw_bridge_test.exe'
$log = Join-Path $root 'boot_health.log'
$ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
if (-not (Test-Path $exe)) {
    Add-Content -Path $log -Value "[$ts] WARN: $exe not found" -Encoding UTF8
    exit 0
}
$out = & $exe --boot-check 2>&1 | Out-String
$rc = $LASTEXITCODE
Add-Content -Path $log -Value "[$ts] RC=$rc`n$out" -Encoding UTF8
exit $rc
