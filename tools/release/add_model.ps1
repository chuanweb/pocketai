# PocketAI: put a language model onto the USB stick. Copies only; never formats or deletes. -Target <folder> = plain folder (testing).
param([string]$Target = "", [string]$OllamaDir = "", [switch]$Gemma, [string]$TestUrl = "", [string]$TestSha = "", [string]$TestName = "")
$ErrorActionPreference = "Stop"
$FAT32_MAX = 4294967295L

function Pick-Root {
    if ($Target) { return $Target }
    $vols = @(Get-Volume | Where-Object { $_.DriveLetter -and $_.DriveType -eq "Removable" })
    if (-not $vols) { Write-Host "No removable USB drive found. Plug in the USB that you installed PocketAI on." -ForegroundColor Red; exit 1 }
    foreach ($x in $vols) { Write-Host ("{0}:  {1,-16} {2,-8} {3,6:N1} GB free" -f $x.DriveLetter, $x.FileSystemLabel, $x.FileSystem, ($x.SizeRemaining/1GB)) }   # Write-Host: must not leak into the return value
    $l = (Read-Host "`nDrive letter of the PocketAI USB (for example E)").Trim().TrimEnd(":").ToUpper()
    $v = $vols | Where-Object { $_.DriveLetter -eq $l }
    if (-not $v) { Write-Host "$l is not in the list. Stopped." -ForegroundColor Red; exit 1 }
    if (-not (Test-Path "${l}:\POCKETAI")) { Write-Host "No POCKETAI folder on ${l}:. Run INSTALL_TO_USB.bat first." -ForegroundColor Red; exit 1 }
    return "${l}:\"
}

function Add-Model($src, $name, $root) {
    $len = (Get-Item $src).Length
    if ($len -gt $FAT32_MAX) { Write-Host "This file is $([math]::Round($len/1GB,2)) GB. A FAT32 USB cannot hold files of 4 GB or more; PocketAI cannot use it from FAT32." -ForegroundColor Red; return }
    $dir = Join-Path $root "POCKETAI\MODELS"; New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $dst = Join-Path $dir $name
    if (-not $Target) {
        $free = (Get-Volume -DriveLetter $root.Substring(0,1)).SizeRemaining
        $need = $len - $(if (Test-Path $dst) { (Get-Item $dst).Length } else { 0 })
        if ($need -gt $free) { Write-Host "Not enough free space on the USB ($([math]::Round($free/1GB,2)) GB free, need $([math]::Round($need/1GB,2)) GB)." -ForegroundColor Red; return }
    }
    Write-Host "Copying $name ($([math]::Round($len/1MB)) MB)... please wait"
    Copy-Item $src $dst -Force
    $h = (Get-FileHash $dst -Algorithm SHA256).Hash.ToLower()
    $sums = Join-Path $dir "SHA256SUMS.TXT"
    $lines = @(); if (Test-Path $sums) { $lines = @(Get-Content $sums | Where-Object { $_ -notmatch ("  " + [regex]::Escape($name) + "$") }) }
    if (-not $lines) { $lines = @("# sha256sum format; checked by PocketAI before a model is loaded") }
    $lines += "$h  $name"
    [IO.File]::WriteAllText($sums, (($lines -join "`n") + "`n"))
    Write-Host "Done: $name copied and its SHA-256 recorded." -ForegroundColor Green
}


function Record-Sum($dir, $name, $h) {
    $sums = Join-Path $dir "SHA256SUMS.TXT"
    $lines = @(); if (Test-Path $sums) { $lines = @(Get-Content $sums | Where-Object { $_ -notmatch ("  " + [regex]::Escape($name) + "$") }) }
    if (-not $lines) { $lines = @("# sha256sum format; checked by PocketAI before a model is loaded") }
    $lines += "$h  $name"
    [IO.File]::WriteAllText($sums, (($lines -join "`n") + "`n"))
}

# Direct download of the tested Gemma 4 E2B file from the public Ollama registry (no Ollama install needed). Resumes if interrupted.
$GEMMA_SHA = "6dd7ac24fe13a238898e16e253ebc7a72fa27fb83f2658c2f6c241df3af5937d"
$GEMMA_SIZE = 3502493472L
function Download-Gemma($root) {
    $url = "https://registry.ollama.ai/v2/library/gemma4/blobs/sha256:$GEMMA_SHA"; $name = "gemma4-e2b-Q4_K_M.gguf"; $sha = $GEMMA_SHA; $size = $GEMMA_SIZE
    if ($TestUrl) { $url = $TestUrl; $name = $TestName; $sha = $TestSha; $size = 0 }
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if (-not $curl) { Write-Host "curl.exe not found (needs Windows 10 version 1803 or newer). Use ADD_MODEL.bat option 1 with a file you downloaded." -ForegroundColor Red; return }
    $dir = Join-Path $root "POCKETAI\MODELS"; New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $dst = Join-Path $dir $name; $part = "$dst.part"
    if (-not $Target) {
        $free = (Get-Volume -DriveLetter $root.Substring(0,1)).SizeRemaining
        $have = if (Test-Path $part) { (Get-Item $part).Length } else { 0 }
        if ($size -gt 0 -and ($size - $have) -gt $free) { Write-Host "Not enough free space on the USB ($([math]::Round($free/1GB,2)) GB free, need $([math]::Round($size/1GB,2)) GB)." -ForegroundColor Red; return }
    }
    Write-Host "`nThis downloads Gemma 4 E2B (about 3.5 GB) from registry.ollama.ai straight onto the USB." -ForegroundColor Yellow
    Write-Host "It is Google's Gemma model and is covered by the Gemma terms of use: https://ai.google.dev/gemma/terms"
    if ((Read-Host "Download now? Type YES to agree and continue") -ne "YES") { Write-Host "Cancelled."; return }
    & curl.exe -L --fail --retry 5 --retry-delay 3 -C - -o $part $url
    if ($LASTEXITCODE -ne 0) { Write-Host "Download did not finish (error $LASTEXITCODE). Run this again: it continues where it stopped." -ForegroundColor Red; return }
    Write-Host "Checking SHA-256..."
    $h = (Get-FileHash $part -Algorithm SHA256).Hash.ToLower()
    if ($sha -and $h -ne $sha) { Write-Host "SHA-256 mismatch. The partial file was kept as $part; delete it and try again." -ForegroundColor Red; return }
    Move-Item $part $dst -Force
    Record-Sum $dir $name $h
    Write-Host "Done: $name is on the USB and verified." -ForegroundColor Green
}

function Find-Ollama {
    $dirs = @($OllamaDir, $env:OLLAMA_MODELS, (Join-Path $env:USERPROFILE ".ollama\models")) | Where-Object { $_ -and (Test-Path $_) }
    foreach ($d in $dirs) { if (Test-Path (Join-Path $d "manifests")) { return $d } }
    return $null
}
function Ollama-Blob($dir, $repo, $tag) {
    $m = Join-Path $dir "manifests\registry.ollama.ai\library\$repo\$tag"
    if (-not (Test-Path $m)) { return $null }
    $layer = (Get-Content $m -Raw | ConvertFrom-Json).layers | Where-Object { $_.mediaType -eq "application/vnd.ollama.image.model" } | Select-Object -First 1
    if (-not $layer) { return $null }
    $b = Join-Path $dir ("blobs\" + ($layer.digest -replace ":", "-")); if (Test-Path $b) { return $b } else { return $null }
}

if (-not $Gemma) {
Write-Host "`n=== PocketAI: add a model to the USB ===" -ForegroundColor Cyan
Write-Host "  1) I already have a .gguf file (drag it into this window to paste its path)"
Write-Host "  2) Download Gemma 4 E2B (3.5 GB, needs a PC with 8 GB RAM or more) straight onto the USB"
Write-Host "  3) Copy Gemma 4 E2B that Ollama already has on this PC (runs ollama pull if needed)"
Write-Host "  0) Cancel"
}
$c = if ($Gemma) { "2" } else { Read-Host "Choose" }
if ($c -eq "1") {
    $p = (Read-Host "Path of the .gguf file").Trim().Trim('"')
    if (-not (Test-Path $p -PathType Leaf) -or $p -notlike "*.gguf") { Write-Host "That is not a .gguf file." -ForegroundColor Red; exit 1 }
    Add-Model $p (Split-Path $p -Leaf) (Pick-Root)
}
elseif ($c -eq "2") { Download-Gemma (Pick-Root) }
elseif ($c -eq "3") {
    $d = Find-Ollama; $blob = if ($d) { Ollama-Blob $d "gemma4" "e2b" } else { $null }
    if (-not $blob) {
        $ol = Get-Command ollama -ErrorAction SilentlyContinue
        if (-not $ol) { Write-Host "Ollama is not installed. Install it from https://ollama.com/download, then run this again. (Or choose 1 with a .gguf you downloaded.)" -ForegroundColor Yellow; exit 1 }
        if ((Read-Host "Download gemma4:e2b now with Ollama (about 3.5 GB from the internet)? Type YES") -ne "YES") { exit 0 }
        & ollama pull gemma4:e2b; if ($LASTEXITCODE -ne 0) { Write-Host "ollama pull failed." -ForegroundColor Red; exit 1 }
        $d = Find-Ollama; $blob = if ($d) { Ollama-Blob $d "gemma4" "e2b" } else { $null }
        if (-not $blob) { Write-Host "Could not find the downloaded model in Ollama's folder. If you moved it (OLLAMA_MODELS), set that variable and retry." -ForegroundColor Red; exit 1 }
    }
    Add-Model $blob "gemma4-e2b-Q4_K_M.gguf" (Pick-Root)
}
else { Write-Host "Cancelled." }
