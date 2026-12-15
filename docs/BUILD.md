# Build & run (Windows dev machine)
Requires: clang + ld.lld (tested: llvm-mingw 20260616, clang 22.1.8), Python 3, QEMU (tested 11.1.0, `winget install SoftwareFreedomConservancy.QEMU`).
```
python tools/testing/run_tests.py          # hosted unit tests
python tools/build/build.py                # -> build/pocketai.efi
python tools/packaging/make_esp_dir.py     # -> build/esp (EFI/BOOT/BOOTX64.EFI + POCKETAI/)
powershell -File scripts/run_qemu.ps1              # graphical window, interactive
powershell -File scripts/run_qemu.ps1 -Headless    # serial on stdout; runs POCKETAI/AUTORUN.TXT
```
Build command used (per file): `clang -target x86_64-w64-mingw32 -std=c17 -ffreestanding -fno-builtin -fshort-wchar -mno-red-zone -fno-stack-protector -mno-stack-arg-probe -O2 -c`; link: `ld.lld -m i386pep --subsystem efi_application -e efi_main`.
No gnu-efi/EDK II is used: `boot/uefi/uefi.h` holds hand-written UEFI definitions.
Delete `image/POCKETAI/AUTORUN.TXT` (or its copy in `build/esp`) to get an interactive prompt instead of the scripted run.
