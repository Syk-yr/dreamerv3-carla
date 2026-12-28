# Download a tools/archive_dinodrift.py snapshot with OpenSSH and verify every included file.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Stage,
    [string]$Remote = 'root@connect.westd.seetacloud.com',
    [int]$Port = 46611,
    [string]$Destination = 'E:\code\HR_discorl_results',
    [string]$RemoteRoot = '/root/autodl-fs/HR-discorl-dinodrift'
)
$ErrorActionPreference = 'Stop'
$backup = Join-Path $Destination 'backups'
New-Item -Path $backup -ItemType Directory -Force | Out-Null
$target = Join-Path $backup "$Stage.tgz"
$source = "$RemoteRoot/sync/$Stage"
# Authentication comes from the OpenSSH configuration, agent or interactive prompt.
$opts = @('-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=30')
scp @opts -O -P $Port "${Remote}:$source.sha256" "$target.sha256"
if ($LASTEXITCODE) { throw "Failed to download checksum for $Stage" }
$expected = ((Get-Content "$target.sha256" -Raw) -split '\s+')[0]
if ($expected -notmatch '^[0-9a-fA-F]{64}$') { throw 'Invalid archive hash' }
if (!(Test-Path -LiteralPath $target) -or (Get-FileHash -LiteralPath $target).Hash -ne $expected) {
    scp @opts -O -P $Port "${Remote}:$source.tgz" "$target.part"
    if ($LASTEXITCODE) { throw "Failed to download $Stage" }
    if ((Get-FileHash -LiteralPath "$target.part").Hash -ne $expected) { throw 'Archive hash differs' }
    Move-Item -LiteralPath "$target.part" -Destination $target -Force
}
$paths = tar -tzf $target
if ($LASTEXITCODE -or ($paths | Where-Object { $_ -match '(^[\\/]|(^|[\\/])\.\.([\\/]|$)|:)' })) {
    throw 'Invalid archive path'
}
tar -xzf $target -C $Destination
if ($LASTEXITCODE) { throw "Failed to extract $Stage" }
$manifestPath = Join-Path $Destination "reports\integrity\$Stage.json"
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($manifest.stage -ne $Stage) { throw 'Snapshot name differs' }
$verified = 0
foreach ($item in $manifest.files.PSObject.Properties) {
    if ($item.Name -match '(^[\\/]|(^|[\\/])\.\.([\\/]|$)|:)') { throw 'Invalid manifest path' }
    $file = Join-Path $Destination $item.Name
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file. Restore $($manifest.previous) first." }
    if ((Get-Item -LiteralPath $file).Length -ne $item.Value.size -or
        (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $item.Value.sha256) {
        throw "Checksum mismatch $file"
    }
    $verified++
}
Write-Output "Verified $verified files for $Stage at $($manifest.commit), archive $expected"
