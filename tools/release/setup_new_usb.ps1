# PocketAI: set up a NEW or WRONGLY-FORMATTED USB stick from scratch (erase -> FAT32 -> install -> optional Gemma 4). A to Z.
# DESTRUCTIVE: erases the USB stick you pick. Safety: only USB-bus disks, never the Windows disk, max 128 GB, you must type the disk
# number and ERASE. -DryRun lists what it would do and changes nothing.
param([switch]$DryRun)
$ErrorActionPreference = "Stop"
$MAX_GB = 128; $PART_GB = 30     # Windows only formats FAT32 up to 32 GB, so a bigger stick gets a 30 GB FAT32 partition

function Get-UnsafeReason($d) {              # $null = safe to offer, otherwise why the disk is refused
    if ($d.Number -eq 0) { return "disk 0 (normally the Windows disk)" }
    if ($d.IsBoot -or $d.IsSystem) { return "Windows boot/system disk" }
    if ($d.BusType -ne "USB") { return "not a USB disk (bus: $($d.BusType))" }
    if ($d.Size -gt ($MAX_GB * 1GB)) { return "larger than $MAX_GB GB (looks like an external data drive)" }
    if ($d.Size -lt 1GB) { return "smaller than 1 GB" }
    return $null
}

function Test-Admin { ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) }

if ($MyInvocation.InvocationName -eq ".") { return }     # dot-sourced by tests: functions only

if (-not $DryRun -and -not (Test-Admin)) {
    Write-Host "Administrator rights are needed to prepare a disk. Click Yes on the next Windows prompt..." -ForegroundColor Yellow
    Start-Process powershell -Verb RunAs -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    exit
}

Write-Host "`n=== PocketAI: set up a new USB stick (A to Z) ===" -ForegroundColor Cyan
Write-Host "This ERASES the USB stick you choose, formats it FAT32, installs PocketAI, and can download Gemma 4.`n" -ForegroundColor Yellow
$cands = @(Get-Disk | Where-Object { -not (Get-UnsafeReason $_) })
if (-not $cands) { Write-Host "No suitable USB stick found. Plug it in (only USB disks up to $MAX_GB GB are offered) and run again." -ForegroundColor Red; exit 1 }
foreach ($d in $cands) {
    Write-Host ("Disk {0}: {1}  {2:N1} GB  ({3})" -f $d.Number, $d.FriendlyName, ($d.Size/1GB), $d.PartitionStyle) -ForegroundColor White
    $parts = @(Get-Partition -DiskNumber $d.Number -ErrorAction SilentlyContinue)
    if (-not $parts) { Write-Host "    (empty or not formatted)" }
    foreach ($p in $parts) {
        $v = $p | Get-Volume -ErrorAction SilentlyContinue
        $used = if ($v) { "{0:N1} GB used, {1}, label '{2}'" -f (($v.Size - $v.SizeRemaining)/1GB), $v.FileSystem, $v.FileSystemLabel } else { "no readable file system" }
        Write-Host ("    partition {0} {1} ({2:N1} GB): {3}" -f $p.PartitionNumber, $(if ($p.DriveLetter) { "[$($p.DriveLetter):]" } else { "" }), ($p.Size/1GB), $used)
    }
}
$n = Read-Host "`nType the NUMBER of the disk to ERASE (or press Enter to cancel)"
$disk = $cands | Where-Object { "$($_.Number)" -eq $n.Trim() }
if (-not $disk) { Write-Host "Cancelled. Nothing was changed."; exit 0 }
Write-Host ("`nALL DATA ON DISK {0} ({1}, {2:N1} GB) WILL BE ERASED and cannot be recovered." -f $disk.Number, $disk.FriendlyName, ($disk.Size/1GB)) -ForegroundColor Red
if ((Read-Host "Type ERASE to continue") -ne "ERASE") { Write-Host "Cancelled. Nothing was changed."; exit 0 }
$disk = Get-Disk -Number $disk.Number
$why = Get-UnsafeReason $disk; if ($why) { Write-Host "Refused: $why" -ForegroundColor Red; exit 1 }   # re-check right before acting

$partSize = if ($disk.Size -gt ($PART_GB * 1GB + 1GB)) { $PART_GB * 1GB } else { 0 }
if ($DryRun) {
    Write-Host "`n[dry run] would: Clear-Disk $($disk.Number); Initialize GPT; one FAT32 partition labelled POCKETAI ($(if ($partSize) { "$PART_GB GB" } else { 'whole disk' })); install PocketAI; offer Gemma 4."; exit 0
}
Write-Host "`nErasing and formatting..."
if ($disk.PartitionStyle -ne "RAW") { Clear-Disk -Number $disk.Number -RemoveData -RemoveOEM -Confirm:$false }
$disk = Get-Disk -Number $disk.Number
if ($disk.PartitionStyle -eq "RAW") { Initialize-Disk -Number $disk.Number -PartitionStyle GPT }
$part = if ($partSize) { New-Partition -DiskNumber $disk.Number -Size $partSize -AssignDriveLetter } else { New-Partition -DiskNumber $disk.Number -UseMaximumSize -AssignDriveLetter }
Format-Volume -Partition $part -FileSystem FAT32 -NewFileSystemLabel "POCKETAI" -Confirm:$false | Out-Null
Start-Sleep -Seconds 2
$letter = (Get-Partition -DiskNumber $disk.Number | Where-Object { $_.DriveLetter } | Select-Object -First 1).DriveLetter
if (-not $letter) { Write-Host "Formatted, but Windows gave no drive letter. Unplug and re-plug the USB, then run INSTALL_TO_USB.bat." -ForegroundColor Yellow; exit 1 }
$root = "${letter}:\"
Write-Host "Formatted as ${letter}: (FAT32). Installing PocketAI..." -ForegroundColor Green
& (Join-Path $PSScriptRoot "install_usb.ps1") -Target $root
if ((Read-Host "`nDownload Gemma 4 E2B (3.5 GB) onto the USB now? (Y/N)") -match "^[Yy]") { & (Join-Path $PSScriptRoot "add_model.ps1") -Gemma -Target $root }
else { Write-Host "Later: double-click ADD_GEMMA4.bat or ADD_MODEL.bat to add a model." }
Write-Host "`nAll done. Boot the PC from this USB (boot-menu key F12/F10/Esc/F8, Secure Boot off)." -ForegroundColor Green
