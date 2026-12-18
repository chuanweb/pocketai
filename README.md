# PocketAI: a portable, bare-metal AI runtime

**Plug in a USB stick, boot a PC from it, and chat with a local language model. No Windows, no Linux, no install, no internet.**

PocketAI is a UEFI application written in freestanding C (no libc, no OS). It loads a GGUF model from the USB stick and runs the whole transformer forward pass itself, with AVX2 kernels, a built-in tokenizer, a framebuffer console and a Vietnamese (Telex) input method.

> English | [Tiếng Việt](README.vi.md)

**Status: experimental. Verified on one real PC (boots from USB, shows Vietnamese, chats with Gemma 4 E2B at about 2 tok/s); everything else was tested in QEMU. More real-hardware reports are what is needed most (see below).**

## What works

| Area | Status |
|---|---|
| UEFI app: shell, system info, FAT file access, config file, model menu, SHA-256 model check | Implemented, QEMU tested |
| Llama-architecture models (F32/F16/Q8_0/Q4_0, GQA, RoPE, KV cache) with GPT-2 BPE tokenizer: **SmolLM2-135M-Instruct (Q8_0)** | Host unit tested (logits match PyTorch), QEMU tested |
| **Gemma 4 E2B** (Q4_K_M: Q4_K/Q6_K/BF16, sliding + global attention, shared KV, per-layer embeddings, SPM tokenizer) | Forward pass matches PyTorch on 16/16 positions, tokenizer verified, multi-turn chat in QEMU (ctx 1024, Vietnamese) |
| AVX2+FMA+F16C kernels (Q8_0, Q4_K, Q6_K), enabled only if the CPU supports them | Host tested: SmolLM2 about 95 tok/s on one P-core of an i7-13700T (4.8x scalar); Gemma 4 about 1.4-1.9 tok/s in QEMU+WHPX, about 2.1 tok/s on a real i7-13700T desktop |
| Framebuffer console with embedded font (all Vietnamese letters) and live **Telex** typing (`tieengs Vieetj`) | Unit tested (36 checks) + QEMU tested with real key scancodes |
| One-click USB installer (`INSTALL_TO_USB.bat`) and model adder (`ADD_MODEL.bat`) | Folder-copy tested; real USB not tested |
| **Real hardware** (boot, display, keyboard, speed) | **Verified on 1 PC** (Fujitsu desktop, i7-13700T, 32 GB RAM, Secure Boot off): boots from a GPT + FAT32 USB, Vietnamese display and Telex OK, Gemma 4 E2B about 2.1 tok/s with a 512-token context. Other machines: not verified |
| Vision / audio, GPU, multi-core, AVX-512, other architectures | Not implemented |

It runs real pretrained models; it is not a toy. It is also slow compared with llama.cpp: single-threaded, no batching.

## Try it (no build needed)

1. Download `PocketAI-USB.zip` from the [Releases page](https://github.com/chuanweb/pocketai/releases).
   **Brand-new or unformatted stick? Double-click `SETUP_NEW_USB.bat`: it erases the stick you pick (you must type `ERASE`), formats FAT32, installs PocketAI and offers the Gemma 4 download. Then go to step 4.**
2. Otherwise plug in a **FAT32** USB stick. Unzip and double-click `INSTALL_TO_USB.bat`, pick the drive letter, type `YES`. It only copies files; it never formats or deletes anything.
3. Double-click `ADD_GEMMA4.bat` to download Gemma 4 E2B straight onto the USB (asks YES first, resumable, SHA-256 checked, no Ollama needed), or `ADD_MODEL.bat` to copy your own `.gguf`. Models are not included and keep their own licences. Each file must be under 4 GB (FAT32).
4. Boot the PC from the USB (boot-menu key F12/F10/Esc/F8). Needs UEFI x86-64 and **Secure Boot off**. Gemma 4 needs 8 GB RAM or more; SmolLM2 needs about 1 GB.
5. Choose the model from the menu, or type `talk`. Commands: `help`, `info`, `models`, `verify`, `config`, `/reset`, `/exit`, `/telex on|off`.

Settings live in `\POCKETAI\CONFIG\POCKETAI.CFG` (model, tokens per reply, context length, AVX, Telex, ...).

Models tested: SmolLM2-135M-Instruct Q8_0, and Gemma 4 E2B Q4_K_M **as pulled by Ollama** (SHA-256 `6dd7ac24fe13a238898e16e253ebc7a72fa27fb83f2658c2f6c241df3af5937d`). Other GGUF builds of the same models may work but are untested.

## Help wanted: test on real hardware

Boot it on a real PC and [open a hardware report](../../issues/new?template=hardware_report.md): machine, CPU, RAM, whether it boots, whether the screen and Telex typing look right, and the `tok/s` line printed after a reply. Results go into `docs/HARDWARE_COMPATIBILITY.md`.

## Build from source (Windows)

Needs clang + ld.lld (tested: llvm-mingw / clang 22), Python 3, and QEMU for emulation.

```
python tools/testing/run_tests.py     # host unit tests
python tools/build/build.py           # -> build/pocketai.efi
python tools/release/make_release.py  # -> dist/PocketAI-USB.zip
powershell -File scripts/run_qemu.ps1 # run in QEMU
```

See `docs/BUILD.md` and `docs/TESTING.md`. QEMU with WHPX needs `-cpu "host,-vmx,-smx,-lmce"`; Gemma 4 needs `-m 8192`. `tools/testing/qemu_keys.py` drives a QEMU session with real key presses and screenshots.

## Layout

| Path | What |
|---|---|
| `boot/` | UEFI entry (`boot/entry/main.c`) and hand-written UEFI definitions (no gnu-efi / EDK II) |
| `core/` | freestanding runtime: heap, config, SHA-256, logging, CPU features, Telex (`core/lib/telex.c`), framebuffer console (`core/console/`) |
| `runtime/` | tensors, GGUF parser, quantised kernels (`operators/quant.c`), Llama (`inference/llama.c`) and Gemma 4 (`inference/gemma4.c`) forward passes, tokenizers, sampler |
| `tools/` | build, USB image / installer packaging, font generator, reference implementations in PyTorch, QEMU test driver |
| `tests/` | host unit tests and QEMU autorun scripts |
| `docs/` | architecture, build, testing, USB, benchmarks, hardware compatibility, licences |

## Contributing

Read `CONTRIBUTING.md`. Good first areas: real-hardware reports, multi-core and AVX-512 kernels, faster prompt processing (batched prefill), more model architectures and quant types, more input methods (VNI) and fonts, vision/audio for Gemma 4. Every claim in the docs carries a status label (Implemented / Compiled / Unit tested / QEMU tested / Real hardware / Not verified); please keep that honesty.

## Licence

MIT (`LICENSE`). The embedded font is Liberation Mono (SIL OFL 1.1, see `docs/LICENSES.md`). Model weights are not part of this repository and keep their own licences (Gemma: Google's Gemma terms; SmolLM2: its own licence).
