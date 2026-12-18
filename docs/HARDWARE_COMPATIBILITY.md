# Hardware compatibility
| Platform | Result |
|---|---|
| QEMU 11.1 q35 + EDK2 x86_64 (TCG) | Boots, all commands OK |
| Fujitsu desktop, i7-13700T, 32 GB RAM, UEFI, Secure Boot off, USB 3.8 GB GPT + FAT32 | **Boots.** Menu, Vietnamese display and Telex OK. Gemma 4 E2B Q4_K_M (3340 MiB loaded) chats in Vietnamese at about 2.1 tok/s, context 512 |
Observed: under QEMU the firmware leaves XCR0 AVX bits off, so PocketAI correctly reports "best SIMD: SSE4.2" despite CPUID advertising AVX/AVX2. Kernels must check `os_avx` before using AVX — real firmware may differ.
GPU: only PCI discovery (class 0x03 + vendor). No GPU init/compute.

## USB image (TASK 005)
Layout GPT + FAT32 ESP with `\EFI\BOOT\BOOTX64.EFI`: works in QEMU/EDK2 (USB mass storage). First real machine: works (see table above). **A USB with an MBR partition table did not show up as a UEFI boot entry; converting the stick to GPT + FAT32 fixed it** (`SETUP_NEW_USB.bat` does this). The BIOS lists the stick by its hardware name; the volume label is not shown there. Requirements: x86-64 UEFI firmware, Secure Boot off (binary unsigned), enough RAM for model + ~100 MiB. Report results here once tried.

## Gemma 4 E2B (Q4_K_M, 3.5 GB)
- RAM: the model file (3.3 GiB) is loaded as one contiguous block plus ~0.1 GiB heap/KV: plan for >= 8 GB RAM (QEMU needed `-m 8192`; 6144 failed with largest free block 3071 MiB).
- USB: >= 4 GB partition for the model alone (image built was 3.5 GiB with a second small model).
- CPU: AVX2+FMA+F16C strongly recommended (`avx=on`); scalar kernels run at ~0.15 tok/s. Verified only in QEMU/WHPX on an i7-13700T host (1.4-1.8 tok/s virtualised). **No real-hardware result yet.**

## Display and Vietnamese input
- Console: GOP linear framebuffer (8-bit RGB or BGR pixel format, capped to 1280x800 at the top-left) drawn with an embedded Liberation Mono font (all Vietnamese letters). Other pixel formats / no GOP: falls back to the firmware text console, where Vietnamese letters will not render. Output is also mirrored to COM1.
- Input: Telex typed on an ordinary ASCII keyboard (`/telex on|off`, config `telex`). Characters >= 0x80 delivered by firmware are passed through as UTF-8 (untested).
- Verified only in QEMU q35 + EDK2 (GOP 1280x800, keys sent as scancodes through the monitor). **Real screen and keyboard: not verified.**
