# List unsigned native files in the stage. Sign them only when a mode is selected.
param(
    [ValidateSet("off", "pfx", "artifact")]
    [string]$Mode = $(if ($env:VOTIONSPLAT_SIGN_MODE) { $env:VOTIONSPLAT_SIGN_MODE } else { "off" })
)
$ErrorActionPreference = "Stop"
$Stage = "D:\VotionSplat_build\stage"
if (-not (Test-Path -LiteralPath $Stage)) {
    throw "stage is missing: $Stage"
}

function Find-SignTool {
    $found = Get-ChildItem -Path "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -First 1
    if (-not $found) {
        throw "signtool.exe was not found under Windows Kits"
    }
    $found.FullName
}

function Get-NativeFiles {
    Get-ChildItem -LiteralPath $Stage -Recurse -File | Where-Object { $_.Extension -match '^\.(dll|pyd|exe)$' }
}

function Get-Unsigned([array]$Files) {
    $items = New-Object System.Collections.Generic.List[System.IO.FileInfo]
    $index = 0
    foreach ($file in $Files) {
        $index += 1
        if (($index % 200) -eq 0) {
            Write-Host "signature scan $index"
        }
        $status = (Get-AuthenticodeSignature -LiteralPath $file.FullName).Status
        if ($status -ne "Valid") {
            $items.Add($file)
        }
    }
    $items
}

function Write-Report([array]$All, [System.Collections.Generic.List[System.IO.FileInfo]]$Unsigned) {
    $groups = @($Unsigned | Where-Object { $_ -is [System.IO.FileInfo] }) | ForEach-Object {
        $rel = $_.FullName.Substring($Stage.Length).TrimStart("\")
        $parts = $rel -split "\\"
        if ($parts.Length -ge 2) { "$($parts[0])\$($parts[1])" } else { $parts[0] }
    } | Group-Object | Sort-Object Count -Descending
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("unsigned $($Unsigned.Count) of $($All.Count)")
    foreach ($group in $groups) {
        $lines.Add("$($group.Count) $($group.Name)")
    }
    $path = "D:\VotionSplat_build\unsigned_report.txt"
    [IO.File]::WriteAllLines($path, $lines, [Text.UTF8Encoding]::new($false))
    $lines | ForEach-Object { $_ }
    "report: $path"
}

$all = @(Get-NativeFiles)
$unsigned = Get-Unsigned $all
Write-Report $all $unsigned
if ($Mode -eq "off") {
    "signing is off"
    exit 0
}
if ($unsigned.Count -eq 0) {
    "nothing to sign"
    exit 0
}

$signtool = Find-SignTool
$batchSize = 50
for ($offset = 0; $offset -lt $unsigned.Count; $offset += $batchSize) {
    $end = [Math]::Min($offset + $batchSize - 1, $unsigned.Count - 1)
    $batch = @($unsigned[$offset..$end] | ForEach-Object { $_.FullName })
    "signing $($offset + 1)-$($end + 1) of $($unsigned.Count)"
    if ($Mode -eq "pfx") {
        if (-not $env:VOTIONSPLAT_PFX -or -not $env:VOTIONSPLAT_PFX_PASSWORD) {
            throw "pfx mode needs VOTIONSPLAT_PFX and VOTIONSPLAT_PFX_PASSWORD"
        }
        & $signtool sign /fd sha256 /tr http://timestamp.digicert.com /td sha256 /f $env:VOTIONSPLAT_PFX /p $env:VOTIONSPLAT_PFX_PASSWORD @batch
    } else {
        if (-not $env:VOTIONSPLAT_SIGN_DLIB -or -not $env:VOTIONSPLAT_SIGN_METADATA) {
            throw "artifact mode needs VOTIONSPLAT_SIGN_DLIB and VOTIONSPLAT_SIGN_METADATA"
        }
        & $signtool sign /fd SHA256 /tr http://timestamp.acs.microsoft.com /td SHA256 /dlib $env:VOTIONSPLAT_SIGN_DLIB /dmdf $env:VOTIONSPLAT_SIGN_METADATA @batch
    }
    if ($LASTEXITCODE -ne 0) {
        throw "signtool failed with exit $LASTEXITCODE"
    }
}

$left = @(Get-Unsigned @(Get-NativeFiles))
if ($left.Count -ne 0) {
    throw "$($left.Count) files are still unsigned"
}
"signed $($unsigned.Count) files"
exit 0
