# Boot
USB layout (FAT32, GPT/ESP or plain FAT): `EFI/BOOT/BOOTX64.EFI` (= pocketai.efi), `POCKETAI/{MODELS,CONFIG,LOGS,SYSTEM}`.
`build/esp` is exactly this tree. **No script here writes to physical disks.** To make a USB: format it yourself as FAT32 and copy the contents of `build/esp`; disable Secure Boot (binary is unsigned). Real-hardware boot is untested.
PocketAI keeps UEFI Boot Services active (no ExitBootServices) and disables the firmware watchdog on start. `exit` returns to firmware.
AUTORUN: if `\POCKETAI\AUTORUN.TXT` exists its lines are executed as commands (`#` = comment) — used for QEMU tests.
