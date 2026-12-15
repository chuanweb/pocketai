# PocketAI USB installer. NON-DESTRUCTIVE: it never formats, repartitions or deletes anything. It only copies the boot files onto a
# removable FAT32 drive you pick. -Target <folder> copies into a plain folder instead (used for testing).
param([string]$Target = "")
$ErrorActionPreference = "Stop"
$payload = Join-Path $PSScriptRoot "payload"
if (-not (Test-Path (Join-Path $payload "EFI\BOOT\BOOTX64.EFI"))) { Write-Host "Missing payload folder next to this script." -ForegroundColor Red; exit 1 }

function Copy-Payload($root) {
    $efiDir = Join-Path $root "EFI\BOOT"; $efi = Join-Path $efiDir "BOOTX64.EFI"
    New-Item -ItemType Directory -Force -Path $efiDir | Out-Null
    if (Test-Path $efi) {
        $same = (Get-FileHash $efi).Hash -eq (Get-FileHash (Join-Path $payload "EFI\BOOT\BOOTX64.EFI")).Hash
        if (-not $same) { Copy-Item $efi "$efi.bak" -Force; Write-Host "  An existing BOOTX64.EFI was kept as BOOTX64.EFI.bak" -ForegroundColor Yellow }
    }
    Copy-Item (Join-Path $payload "EFI\BOOT\BOOTX64.EFI") $efi -Force
    $pk = Join-Path $root "POCKETAI"
    foreach ($d in "MODELS", "CONFIG", "LOGS", "SYSTEM") { New-Item -ItemType Directory -Force -Path (Join-Path $pk $d) | Out-Null }
    Get-ChildItem (Join-Path $payload "POCKETAI") -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring((Join-Path $payload "POCKETAI").Length).TrimStart("\")
        $dst = Join-Path $pk $rel
        if ((Test-Path $dst) -and ($rel -like "CONFIG\*")) { return }      # keep the customer's own settings
        New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
        Copy-Item $_.FullName $dst -Force
    }
}

if ($Target) { Copy-Payload $Target; Write-Host "Copied to $Target"; exit 0 }

Write-Host "`n=== PocketAI USB installer ===" -ForegroundColor Cyan
Write-Host "Only copies files. Nothing is formatted or deleted.`n"
$vols = @(Get-Volume | Where-Object { $_.DriveLetter -and $_.DriveType -eq "Removable" })
if (-not $vols) { Write-Host "No USB drive with a drive letter found. Plug one in and run again. If it is brand new or unformatted, use SETUP_NEW_USB.bat instead." -ForegroundColor Red; exit 1 }
$vols | ForEach-Object { "{0}:  {1,-16} {2,-8} {3,6:N1} GB total, {4,6:N1} GB free" -f $_.DriveLetter, $_.FileSystemLabel, $_.FileSystem, ($_.Size/1GB), ($_.SizeRemaining/1GB) }
$letter = (Read-Host "`nType the drive letter to install to (for example E)").Trim().TrimEnd(":").ToUpper()
$v = $vols | Where-Object { $_.DriveLetter -eq $letter }
if (-not $v) { Write-Host "$letter is not one of the removable drives listed above. Stopped." -ForegroundColor Red; exit 1 }
if ($v.FileSystem -ne "FAT32") {
    Write-Host "Drive ${letter}: is $($v.FileSystem). Most PC firmware only boots from FAT32." -ForegroundColor Red
    Write-Host "To erase it and set it up automatically, close this window and double-click SETUP_NEW_USB.bat (it asks you to type ERASE first)."
    exit 1
}
$ans = Read-Host "Copy PocketAI onto ${letter}: ($($v.FileSystemLabel))? Existing files stay. Type YES to continue"
if ($ans -ne "YES") { Write-Host "Cancelled."; exit 0 }
Copy-Payload "${letter}:\"
Write-Host "`nDone." -ForegroundColor Green
Write-Host "Next: copy your model file (.gguf) into ${letter}:\POCKETAI\MODELS"
Write-Host "Then boot the PC from this USB (boot menu key: F12 / F10 / Esc / F8 depending on the maker; Secure Boot must be off)."
