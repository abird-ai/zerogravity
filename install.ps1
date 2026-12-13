param(
    [string]$Version = $env:ZEROGRAVITY_VERSION,
    [string]$InstallDir = $env:ZEROGRAVITY_INSTALL_DIR,
    [string]$Repository = $env:ZEROGRAVITY_REPO,
    [string]$ReleaseBaseUrl = $env:ZEROGRAVITY_RELEASE_BASE_URL,
    [string]$Channel = $(if ($env:ZEROGRAVITY_CHANNEL) { $env:ZEROGRAVITY_CHANNEL } else { 'dev' })
)

$ErrorActionPreference = "Stop"

if (-not $InstallDir) {
    if (-not $HOME) { throw "HOME is unavailable; provide -InstallDir." }
    $InstallDir = Join-Path $HOME ".local\bin"
}

$Arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
switch ($Arch.ToString()) {
    "X64"   { $Asset = "zerogravity-windows-x86_64.exe" }
    "Arm64" { $Asset = "zerogravity-windows-aarch64.exe" }
    default { throw "Unsupported Windows architecture: $Arch (supported: x86_64, ARM64)" }
}

if (-not $Repository) { $Repository = 'abird-ai/zerogravity' }
if ($Channel -cnotin 'dev', 'main') { throw 'Channel must be dev or main.' }
function Get-ReleaseManifest([string]$Url) {
    try {
        Invoke-RestMethod -Uri "$Url/release-manifest.json"
    } catch {
        if ([int]$_.Exception.Response.StatusCode -ne 404) { throw }
        return $null
    }
}

$Selection = if ($Version) { $Version } else { $Channel }
$Requested = $null
$Releases = "https://github.com/$Repository/releases"
if ($Selection -match '\A[0-9a-f]{7,40}\z') {
    $Commit = $Selection.ToLowerInvariant()
    if ($ReleaseBaseUrl) {
        $Manifest = Get-ReleaseManifest $ReleaseBaseUrl.TrimEnd('/')
    } else {
        if ($Commit.Length -lt 40) {
            $Resolved = (Invoke-RestMethod -Uri "https://api.github.com/repos/$Repository/commits/$Commit" `
                -Headers @{ Accept = 'application/vnd.github.sha' }).Trim()
            if ($Resolved -cnotmatch '\A[0-9a-f]{40}\z' -or -not $Resolved.StartsWith($Commit)) {
                throw "Invalid commit response for $Commit."
            }
            $Commit = $Resolved
        }
        $Selection = "dev-$Commit"
        $ReleaseBaseUrl = "$Releases/download/$Selection"
        $Manifest = Get-ReleaseManifest $ReleaseBaseUrl
        if ($null -eq $Manifest) {
            # A version tag may be the only release. Confirm its commit below.
            $Project = Invoke-RestMethod -Uri "https://raw.githubusercontent.com/$Repository/$Commit/Cargo.toml"
            if ($Project -cnotmatch '(?m)^\[workspace\.package\]\s+version *= *"([0-9][0-9a-zA-Z.+-]*)"') {
                throw "No release version for $Commit."
            }
            $Selection = "v$($Matches[1])"
            $ReleaseBaseUrl = "$Releases/download/$Selection"
            $Manifest = Get-ReleaseManifest $ReleaseBaseUrl
        }
    }
    if ($null -eq $Manifest) { throw "No release for $Commit." }
    if ($Manifest.git_commit -cnotmatch '\A[0-9a-f]{40}\z' -or -not $Manifest.git_commit.StartsWith($Commit)) {
        throw "No matching release for $Commit."
    }
    $Requested = $Manifest.version
    if ($Requested -cnotmatch '\A[0-9][0-9a-zA-Z.+-]*\z' -or ($Selection.StartsWith('v') -and $Selection -cne "v$Requested")) {
        throw 'Invalid release version.'
    }
} elseif ($Selection -cmatch '^v?([0-9][0-9a-zA-Z.+-]*)$') {
    $Requested = $Matches[1]
} elseif ($Selection -cnotin 'dev', 'main', 'latest' -and $Selection -cnotmatch '^dev-[0-9a-f]{40}$') {
    throw 'Expected dev, main, a release version or a commit.'
}

function Get-ReleaseVersion([string]$Url) {
    # GitHub can serve VERSION as application/octet-stream.
    $Body = (Invoke-WebRequest -UseBasicParsing -Uri "$Url/VERSION").Content
    if ($Body -is [byte[]]) { $Body = [Text.Encoding]::UTF8.GetString($Body) }
    return $Body.Trim()
}

if (-not $ReleaseBaseUrl) {
    if ($Selection -ceq 'dev') {
        $Published = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repository/releases"
        $Selection = $Published.tag_name | Where-Object { $_ -cmatch '^dev-[0-9a-f]{40}$' } | Select-Object -First 1
        if (-not $Selection) { throw 'No published dev build found.' }
    } elseif ($Selection -cin 'main', 'latest') {
        try {
            $Requested = Get-ReleaseVersion "$Releases/latest/download"
        } catch {
            throw 'Stable release unavailable; try the dev channel.'
        }
    }
    if ($Selection.StartsWith('dev-')) {
        $Requested = Get-ReleaseVersion "$Releases/download/$Selection"
    } else {
        $Selection = "v$Requested"
    }
    if ($Requested -cnotmatch '^[0-9][0-9a-zA-Z.+-]*$') { throw 'Invalid release version.' }
    $ReleaseBaseUrl = "$Releases/download/$Selection"
}

$WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("zerogravity-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $WorkDir | Out-Null

try {
    $File = Join-Path $WorkDir $Asset
    $Sidecar = "$File.sha256"
    Write-Host "Downloading $Asset ($Selection)..."
    Invoke-WebRequest -UseBasicParsing -Uri "$($ReleaseBaseUrl.TrimEnd('/'))/$Asset" -OutFile $File
    Invoke-WebRequest -UseBasicParsing -Uri "$($ReleaseBaseUrl.TrimEnd('/'))/$Asset.sha256" -OutFile $Sidecar

    $Record = '\A[ \t]*([0-9a-fA-F]{64})[ \t]+' + [regex]::Escape($Asset) + '[ \t]*\r?\n?\z'
    if ([IO.File]::ReadAllText($Sidecar) -cnotmatch $Record) { throw "Invalid SHA-256 sidecar." }
    $Expected = $Matches[1].ToLowerInvariant()
    $Actual = (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Expected -ne $Actual) { throw "SHA-256 mismatch; refusing to install." }

    # Stopping the pipeline after its first line can leave $LASTEXITCODE stale.
    $Line = & $File --version
    if ($LASTEXITCODE -ne 0) { throw "Downloaded binary failed --version (exit $LASTEXITCODE)." }
    if ($Line -isnot [string] -or $Line -cnotmatch '^zerogravity v(.+)$') {
        throw "Downloaded binary does not identify itself as zerogravity."
    }
    $ReportedVersion = $Matches[1].Trim()
    if ($Requested -and $Requested -cne $ReportedVersion) {
        throw "Downloaded binary version differs from requested version."
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $Destination = Join-Path $InstallDir "zerogravity.exe"
    $ExistingMatches = (Test-Path -LiteralPath $Destination) -and
        ((Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant() -eq $Expected)

    if ($ExistingMatches) {
        Write-Host "zerogravity v$ReportedVersion is already installed at $Destination"
    } else {
        $TempDestination = Join-Path $InstallDir (".zerogravity.exe.tmp." + [guid]::NewGuid().ToString("N"))
        $BackupDestination = Join-Path $InstallDir (".zerogravity.exe.backup." + [guid]::NewGuid().ToString("N"))
        try {
            Copy-Item -LiteralPath $File -Destination $TempDestination
            if (Test-Path -LiteralPath $Destination) {
                [System.IO.File]::Replace($TempDestination, $Destination, $BackupDestination)
            } else {
                [System.IO.File]::Move($TempDestination, $Destination)
            }
        } finally {
            Remove-Item -LiteralPath $TempDestination -Force -ErrorAction SilentlyContinue
            Remove-Item -LiteralPath $BackupDestination -Force -ErrorAction SilentlyContinue
        }
        Write-Host "Installed zerogravity v$ReportedVersion at $Destination."
    }

    if (-not (($env:PATH -split ';') -contains $InstallDir)) {
        Write-Host "Add $InstallDir to PATH to run zerogravity."
    }
} finally {
    Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
}
