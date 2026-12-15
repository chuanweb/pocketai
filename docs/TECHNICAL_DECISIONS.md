# Technical decisions
1. C17 freestanding + clang/ld.lld, own `uefi.h` — no gnu-efi/EDK II dependency, builds on this machine without extra installs. Cost: only the protocols we need are defined; must be extended by hand.
2. Target `x86_64-w64-mingw32` (PE32+, MS ABI = UEFI ABI), linked with `ld.lld -m i386pep --subsystem efi_application`. Harmless warning: "/align specified without /driver".
3. Keep Boot Services alive in MVP (file I/O, console, memory map come from firmware). ExitBootServices only after own memory/hardware management exists.
4. Heap: first-fit with coalescing over one 16 MiB `AllocatePages` block (falls back to smaller).
5. Console UI is ASCII only (UEFI fonts).
6. Python only on the dev machine.
