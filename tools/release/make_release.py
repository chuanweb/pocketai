#!/usr/bin/env python3
"""Builds dist/PocketAI-USB/ (+ .zip): payload (EFI + POCKETAI tree, NO models), installer script and README. Run tools/build/build.py first."""
import os, shutil, zipfile
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
out = os.path.join(R, "dist", "PocketAI-USB"); shutil.rmtree(out, ignore_errors=True)
pl = os.path.join(out, "payload"); os.makedirs(os.path.join(pl, "EFI", "BOOT"))
efi = os.path.join(R, "build", "pocketai.efi")
if not os.path.exists(efi): raise SystemExit("build/pocketai.efi missing: run tools/build/build.py")
shutil.copy(efi, os.path.join(pl, "EFI", "BOOT", "BOOTX64.EFI"))
shutil.copytree(os.path.join(R, "image", "POCKETAI"), os.path.join(pl, "POCKETAI"))
for d in ("MODELS", "CONFIG", "LOGS", "SYSTEM"): os.makedirs(os.path.join(pl, "POCKETAI", d), exist_ok=True)
for f in os.listdir(os.path.join(pl, "POCKETAI", "MODELS")): os.remove(os.path.join(pl, "POCKETAI", "MODELS", f))
open(os.path.join(pl, "POCKETAI", "MODELS", "PUT_YOUR_MODEL_HERE.txt"), "w").write("Copy your .gguf model file into this folder.\n")
t = os.path.join(R, "tools", "release")
for f in ("install_usb.ps1", "INSTALL_TO_USB.bat", "add_model.ps1", "ADD_MODEL.bat", "ADD_GEMMA4.bat", "setup_new_usb.ps1", "SETUP_NEW_USB.bat", "README_USB.txt"): shutil.copy(os.path.join(t, f), out)
z = out + ".zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(out):
        for f in files: p = os.path.join(root, f); zf.write(p, os.path.relpath(p, os.path.dirname(out)))
print("built", out, "and", z, os.path.getsize(z), "bytes")
