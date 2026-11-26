# Stage the app and compile VotionSplat-<version>-Setup.
param(
    [switch]$Quick
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "D:\Votion3DGS"
$python = "D:\Votion3DGS\.venv\Scripts\python.exe"

function Invoke-Checked([string]$Label, [scriptblock]$Action) {
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit $LASTEXITCODE"
    }
}

Invoke-Checked "check_locks.py" { & $python tools\installer\check_locks.py }
Invoke-Checked "make_brand_assets.py" { & $python tools\make_brand_assets.py }
Invoke-Checked "stage.ps1" { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools\installer\stage.ps1 }
Invoke-Checked "sign_stage.ps1" { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools\installer\sign_stage.ps1 }
Invoke-Checked "doctor.py baseline" { & $python tools\installer\doctor.py --write-baseline --app-dir D:\VotionSplat_build\stage }
Invoke-Checked "write_manifest.py" { & $python tools\installer\write_manifest.py }

$versionText = Get-Content -LiteralPath "D:\Votion3DGS\app\version.py" -Raw
if ($versionText -notmatch 'APP_VERSION\s*=\s*"([^"]+)"') {
    throw "APP_VERSION was not found in app\version.py"
}
$version = $Matches[1]

$iscc = @(
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $iscc) {
    throw "Inno Setup is not installed. Run: winget install --id JRSoftware.InnoSetup -e"
}

$isccArgs = @("tools\installer\VotionSplat.iss", "/DAppVersion=$version")
if ($Quick) {
    $isccArgs += "/DQUICK"
}
$signMode = if ($env:VOTIONSPLAT_SIGN_MODE) { $env:VOTIONSPLAT_SIGN_MODE } else { "off" }
if ($signMode -ne "off") {
    $signtool = Get-ChildItem -Path "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -First 1
    if (-not $signtool) {
        throw "signtool.exe was not found under Windows Kits"
    }
    if ($signMode -eq "pfx") {
        if (-not $env:VOTIONSPLAT_PFX -or -not $env:VOTIONSPLAT_PFX_PASSWORD) {
            throw "pfx mode needs VOTIONSPLAT_PFX and VOTIONSPLAT_PFX_PASSWORD"
        }
        $signCmd = "`"$($signtool.FullName)`" sign /fd sha256 /tr http://timestamp.digicert.com /td sha256 /f `"$env:VOTIONSPLAT_PFX`" /p `"$env:VOTIONSPLAT_PFX_PASSWORD`" `$f"
    } else {
        if (-not $env:VOTIONSPLAT_SIGN_DLIB -or -not $env:VOTIONSPLAT_SIGN_METADATA) {
            throw "artifact mode needs VOTIONSPLAT_SIGN_DLIB and VOTIONSPLAT_SIGN_METADATA"
        }
        $signCmd = "`"$($signtool.FullName)`" sign /fd SHA256 /tr http://timestamp.acs.microsoft.com /td SHA256 /dlib `"$env:VOTIONSPLAT_SIGN_DLIB`" /dmdf `"$env:VOTIONSPLAT_SIGN_METADATA`" `$f"
    }
    $isccArgs += "/DSIGN"
    $isccArgs += "/Svotion=$signCmd"
}

& $iscc @isccArgs
if ($LASTEXITCODE -ne 0) {
    throw "ISCC failed with exit $LASTEXITCODE"
}

$outDir = if ($Quick) { "D:\VotionSplat_build\OutputQuick" } else { "D:\VotionSplat_build\Output" }
$setupName = "VotionSplat-$version-Setup"
$pieces = @()
$exe = Get-Item -LiteralPath (Join-Path $outDir "$setupName.exe")
$pieces += $exe
$bins = @(Get-ChildItem -LiteralPath $outDir -Filter "$setupName-*.bin" | Sort-Object Name)
$pieces += $bins
$sumLines = foreach ($piece in $pieces) {
    $hash = (Get-FileHash -LiteralPath $piece.FullName -Algorithm SHA256).Hash
    "{0}  {1}" -f $hash.ToLower(), $piece.Name
}
$sumPath = Join-Path $outDir "$setupName-SHA256SUMS.txt"
[IO.File]::WriteAllLines($sumPath, $sumLines, [Text.UTF8Encoding]::new($false))

if ($bins.Count -gt 1) {
    $rounded = [int64]$exe.Length
    if (($rounded % 512) -ne 0) {
        $rounded += 512 - ($rounded % 512)
    }
    $expectedFirst = [int64]2000000000 - $rounded
    $bad = New-Object System.Collections.Generic.List[string]
    if ($bins[0].Length -ne $expectedFirst) {
        $bad.Add("$($bins[0].Name) $($bins[0].Length) expected $expectedFirst")
    }
    if ($bins.Count -gt 2) {
        foreach ($middle in $bins[1..($bins.Count - 2)]) {
            if ($middle.Length -ne 2000000000) {
                $bad.Add("$($middle.Name) $($middle.Length) expected 2000000000")
            }
        }
    }
    if ($bad.Count -gt 0) {
        "WARNING: a slice size does not match DiskSliceSize. The SliceProblem check must change."
        $bad | ForEach-Object { $_ }
        exit 1
    }
}
"Installer written to $outDir"
exit 0
