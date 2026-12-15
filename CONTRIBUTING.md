# Contributing to PocketAI

PocketAI is a freestanding C UEFI app that runs LLMs from a USB stick. Contributions are welcome.

## Build and test
- `python tools/build/build.py` builds `build/pocketai.efi` (clang, `x86_64-w64-mingw32` + ld.lld).
- `python tools/testing/run_tests.py` runs the host unit tests.
- `tools/testing/qemu_keys.py` boots an image in QEMU and sends real key presses / screenshots; see `docs/TESTING.md`.

## Ground rules
- Real, working code; every claim in docs carries a status label: Implemented / Compiled / Unit tested / QEMU tested / Real hardware / Not verified.
- Never claim real-hardware results you did not observe. Reports of boots on real PCs (model, firmware, result) are very valuable: add them to `docs/HARDWARE_COMPATIBILITY.md`.
- Keep the code freestanding (no libc in the EFI build) and never add tooling that formats or erases a user's drive.
- Model weights are not stored in the repo and keep their own licences.

## Good first areas
Real-hardware testing, more models/architectures, multi-core and AVX-512 kernels, faster prefill, more input methods (VNI), more languages in the font.
