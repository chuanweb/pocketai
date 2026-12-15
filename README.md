

## Vietnamese typing and font (2026-12-15)
A framebuffer console with an embedded font (all Vietnamese letters) and a Telex input method (typing `tieengs Vieetj` gives Vietnamese text with tone marks; `/telex on|off`) are built into `talk`. Telex: 36 unit checks pass; typing, backspace and Vietnamese output tested in QEMU with real scancodes and screenshots (`tools/testing/qemu_keys.py`). **Real screen/keyboard not verified.** See `docs/TESTING.md`, `docs/HARDWARE_COMPATIBILITY.md`, `docs/LICENSES.md`.
