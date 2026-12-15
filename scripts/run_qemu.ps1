# Boot PocketAI in QEMU + EDK2 (OVMF). Usage: powershell scripts\run_qemu.ps1 [-Headless]
# -Headless: serial console on stdout (used for automated tests; POCKETAI/AUTORUN.TXT, if present, is executed).
# -MemMB <n>: guest RAM (Gemma 4 E2B needs >= 6144). -Accel whpx: hardware acceleration (needs Windows Hypervisor Platform).
# -Image <file.img>: boot a disk image built by tools/packaging/make_disk_image.py (opened with snapshot=on, so the file is never modified).
param([switch]$Headless, [string]$Image = "", [int]$MemMB = 1024, [string]$Accel = "", [string]$Cpu = "max")
$q = "C:\Program Files\qemu"; $root = Split-Path $PSScriptRoot
$code = Join-Path $q "share\edk2-x86_64-code.fd"
$vars = Join-Path $root "build\OVMF_VARS.fd"
if (-not (Test-Path $vars)) { Copy-Item (Join-Path $q "share\edk2-i386-vars.fd") $vars }
$args = @("-machine","q35","-m","$MemMB","-cpu",$Cpu,
  "-drive","if=pflash,format=raw,unit=0,readonly=on,file=$code",
  "-drive","if=pflash,format=raw,unit=1,file=$vars",
  "-net","none")
if ($Image) { $args += @("-drive","format=raw,if=none,id=usb0,snapshot=on,file=$Image","-device","qemu-xhci","-device","usb-storage,drive=usb0") }
else { $args += @("-drive","format=raw,file=fat:rw:$root\build\esp") }
if ($Accel) { $args += @("-accel",$Accel) }
if ($Headless) { $args += @("-display","none","-serial","stdio") }
& (Join-Path $q "qemu-system-x86_64.exe") @args
