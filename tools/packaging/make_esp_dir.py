#!/usr/bin/env python3
"""Assemble an ESP directory tree (build/esp) from build/pocketai.efi + image/.
  --with-models        copy ../models/*.gguf into POCKETAI/MODELS and write MODELS/SHA256SUMS.TXT (hashes computed here)
  --with-toys          also copy the tiny test fixtures (tests/qemu/models/*.gguf); NOT for product images
  --autorun <file>     install a test script as POCKETAI/AUTORUN.TXT (product images have none; it would replace the menu)
  --config k=v ...     append keys to CONFIG/POCKETAI.CFG (later values win)
Pretrained models are NOT stored in the repo tree."""
import os, shutil, sys, glob, hashlib
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
esp = os.path.join(R, "build", "esp"); shutil.rmtree(esp, ignore_errors=True)
os.makedirs(os.path.join(esp, "EFI", "BOOT"))
shutil.copy(os.path.join(R, "build", "pocketai.efi"), os.path.join(esp, "EFI", "BOOT", "BOOTX64.EFI"))
shutil.copytree(os.path.join(R, "image", "POCKETAI"), os.path.join(esp, "POCKETAI"))
for d in ("MODELS", "CONFIG", "LOGS", "SYSTEM"): os.makedirs(os.path.join(esp, "POCKETAI", d), exist_ok=True)
args = sys.argv[1:]
mdir = os.path.join(esp, "POCKETAI", "MODELS")
if "--with-toys" in args:
    for g in glob.glob(os.path.join(R, "tests", "qemu", "models", "*.gguf")): shutil.copy(g, mdir)
if "--with-models" in args:
    for g in sorted(glob.glob(os.path.join(R, "..", "models", "*.gguf"))):
        shutil.copy(g, os.path.join(mdir, os.path.basename(g)))
sums = []
for g in sorted(glob.glob(os.path.join(mdir, "*.gguf"))):
    h = hashlib.sha256()
    with open(g, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""): h.update(blk)
    sums.append("%s  %s" % (h.hexdigest(), os.path.basename(g))); print("model:", os.path.basename(g), h.hexdigest())
if sums:
    with open(os.path.join(mdir, "SHA256SUMS.TXT"), "w", newline="\n") as f:
        f.write("# sha256sum format; checked by PocketAI before a model is loaded\n" + "\n".join(sums) + "\n")
if "--autorun" in args:
    shutil.copy(args[args.index("--autorun") + 1], os.path.join(esp, "POCKETAI", "AUTORUN.TXT"))
if "--config" in args:
    with open(os.path.join(esp, "POCKETAI", "CONFIG", "POCKETAI.CFG"), "a", newline="\n") as c:
        for kv in args[args.index("--config") + 1:]:
            if kv.startswith("--"): break
            c.write(kv + "\n")
print("ESP tree at", esp)
