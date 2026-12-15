# Building and using a PocketAI USB image

PocketAI is a UEFI application. A bootable stick needs a **GPT disk with a FAT32 EFI System Partition** that contains
`\EFI\BOOT\BOOTX64.EFI` (the firmware's fallback boot path) plus the `\POCKETAI` tree. These tools build that as an
**image file**; nothing here ever writes to a physical drive.

## 1. Build the image

```
python tools/build/build.py                                   # -> build/pocketai.efi
python tools/packaging/make_esp_dir.py --with-models          # -> build/esp  (+ MODELS/SHA256SUMS.TXT, computed here)
python tools/packaging/make_disk_image.py --force             # -> build/pocketai.img (size = content + 64 MiB)
python tools/testing/verify_image.py build/pocketai.img       # independent read-back: GPT CRCs, FAT copies, every file's bytes
```

`make_disk_image.py` is pure Python, writes only the `.img` file, refuses device paths (`\\.\PhysicalDriveN`, `/dev/*`)
and refuses to overwrite an existing file without `--force`.

Layout on the stick:

```
\EFI\BOOT\BOOTX64.EFI
\POCKETAI\CONFIG\POCKETAI.CFG        settings (see below)
\POCKETAI\MODELS\*.gguf              models (llama architecture; Q4_0 / Q8_0 / F16 / F32 tensors)
\POCKETAI\MODELS\SHA256SUMS.TXT      "<sha256>  <file>" lines, same format as `sha256sum`
\POCKETAI\LOGS\  \POCKETAI\SYSTEM\   reserved
```

## 2. Test it without hardware

```
powershell scripts\run_qemu.ps1 -Image build\pocketai.img          # window; -Headless = serial console
```
The image is opened with `snapshot=on`, so QEMU never modifies the file. `make_esp_dir.py --autorun <script>` installs a
scripted session (see `tests/qemu/`); product images must NOT contain `AUTORUN.TXT` because it replaces the menu.

## 3. Put it on a USB stick (you do this step; the tools will not)

This overwrites the whole stick. Double-check the disk number: writing to the wrong disk destroys its data.

* Windows: Rufus ("DD Image" mode) or balenaEtcher can write `build/pocketai.img` to a stick.
* Linux: `sudo dd if=build/pocketai.img of=/dev/sdX bs=4M conv=fsync status=progress` (`sdX` = the stick, check with `lsblk`).
* Alternative that avoids writing an image: format a stick FAT32 yourself and copy the contents of `build/esp`
  (needs GPT + ESP type for some firmwares; the image method already has that).

Then boot the machine, open the firmware boot menu (F12/F10/Esc/F8 depending on vendor), pick the USB entry (UEFI, not
"Legacy"). Secure Boot must be off: `BOOTX64.EFI` is not signed. **Not yet verified on any real machine.**

## 4. Using it

On boot PocketAI detects the hardware, reads the config and (with `autostart=menu`) shows a numbered list of the models
on the stick. Pick one (Enter = default) to start a chat; `/reset` clears the conversation, `/exit` leaves chat. Choose
`0` for the shell. Shell commands: `help info memory storage pci models verify config avx talk menu gen chat ...`.

### `\POCKETAI\CONFIG\POCKETAI.CFG`
`key = value`, `#` comments, keys case-insensitive, unknown keys ignored, numbers clamped to a safe range.

| key | default | meaning |
|---|---|---|
| `model` | first `.gguf` | file name in `\POCKETAI\MODELS` (or a full path) shown as menu default |
| `autostart` | `menu` | `menu` or `shell` |
| `tokens` | 128 | max tokens per reply (1-4096) |
| `ctx` | 512 | context length / KV-cache size (64-4096); memory grows with it |
| `avx` | `off` | `on` = use the AVX2 kernel; if firmware left YMM state off PocketAI enables it (ring 0) |
| `verify` | `on` | SHA-256 the model against `SHA256SUMS.TXT` before loading; a **mismatch refuses to load**; a missing entry only warns |
| `temp_pct` / `top_k` | 0 / 0 | sampling (0 = greedy, deterministic) |
| `system` | SmolLM default | system prompt for the ChatML template |

Limits: only the ChatML template of SmolLM2-style models is built in; other chat formats need code. Models must fit in
RAM (the file is read fully into memory) and the loader supports only the `llama` architecture and the tensor types above.

## One-click USB for customers (tools/release)
`python tools/build/build.py && python tools/release/make_release.py` builds `dist/PocketAI-USB.zip` (about 80 KB, no models). The customer unzips it, double-clicks `INSTALL_TO_USB.bat`, picks the USB letter and types YES; the script only copies `EFI\BOOT\BOOTX64.EFI` and `POCKETAI\` onto a removable FAT32 drive (never formats or deletes; an existing `BOOTX64.EFI` is kept as `.bak`; an existing `CONFIG` is kept). The customer then copies a `.gguf` into `POCKETAI\MODELS` and boots from the USB. Models without a `SHA256SUMS.TXT` entry load normally (a wrong hash is refused).
- **Tested**: copy logic into a plain folder (twice: config preserved), then QEMU boot of that tree with a model added: menu lists the model, AVX2 auto-enabled.
- **Not tested**: the drive-picker on a real USB stick, real PC boot.

`ADD_MODEL.bat` (`tools/release/add_model.ps1`) puts a model on the stick: (1) copy a chosen `.gguf`, or (2) `ollama pull gemma4:e2b` (asks YES first) and copy the Ollama blob as `gemma4-e2b-Q4_K_M.gguf`. It checks free space and the FAT32 4 GB limit and writes the SHA-256 into `SHA256SUMS.TXT`. Tested into a plain folder: SmolLM2 and Gemma 4 (hash 6dd7ac24...5937d, 3,502,493,472 bytes) copied and recorded; real USB and the `ollama pull` branch (network) not tested. Third-party Hugging Face GGUF builds of Gemma 4 are untested with PocketAI.

`ADD_GEMMA4.bat` (`add_model.ps1 -Gemma`, also menu option 2) downloads the tested Gemma 4 E2B file directly from `registry.ollama.ai/v2/library/gemma4/blobs/sha256:6dd7ac24...` with `curl.exe` (resumable), after a YES prompt that points to the Gemma terms, then verifies SHA-256 and records it. Endpoint checked: manifest lists the 3,502,493,472-byte model layer, range request returns GGUF magic. Download logic tested with a local file (good hash, wrong hash keeps a .part and records nothing, declined = nothing written). The full 3.5 GB download from the registry was not run here.

`SETUP_NEW_USB.bat` (`setup_new_usb.ps1`) is the A-to-Z path for a new/unformatted/non-FAT32 stick: self-elevates, lists only USB-bus disks <= 128 GB that are not disk 0 / boot / system, shows each disk's partitions and used space, requires typing the disk number and `ERASE`, re-checks safety, then Clear-Disk, GPT, one FAT32 partition `POCKETAI` (30 GB max, Windows' FAT32 limit), runs the installer, offers the Gemma 4 download. `-DryRun` changes nothing. **Tested**: safety rules on 10 fake disks (system/non-USB/too large/too small refused), dry run on this PC. **Not tested**: the actual erase + format on a real USB stick, and booting a stick made this way (GPT + FAT32 'basic data' partition; the QEMU-tested images used a GPT ESP).
