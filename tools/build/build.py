#!/usr/bin/env python3
"""PocketAI build (dev-machine only; Python is NOT a target dependency).
Usage: python tools/build/build.py [--out build]
Needs: clang + ld.lld (e.g. llvm-mingw). Produces build/pocketai.efi (PE32+, EFI application, x86-64)."""
import argparse, os, shutil, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SOURCES = ["boot/entry/main.c", "core/lib/fmt.c", "core/lib/string_rt.c", "core/memory/heap.c",
           "core/hardware/cpu.c", "core/logging/log.c", "core/lib/sha256.c", "core/lib/config.c", "core/lib/telex.c", "core/console/fbcon.c", "core/console/font_data.c", "runtime/inference/chat.c",
           "runtime/tensor/tensor.c", "runtime/model/gguf.c", "runtime/operators/quant.c",
           "runtime/inference/llama.c", "runtime/inference/gemma4.c", "runtime/inference/sampler.c", "runtime/tokenizer/tokenizer.c"]
CFLAGS = ["-target", "x86_64-w64-mingw32", "-std=c17", "-ffreestanding", "-fno-builtin", "-fshort-wchar",
          "-mno-red-zone", "-fno-stack-protector", "-fno-stack-check", "-mno-stack-arg-probe",
          "-fno-asynchronous-unwind-tables", "-fno-unwind-tables", "-Wall", "-Wextra", "-O2", "-fno-pic", "-fno-pie"]

def run(cmd):
    print(os.path.basename(cmd[-1]) if cmd[0].endswith(("clang","clang.EXE")) else "link"); r = subprocess.call(cmd)
    if r: sys.exit(r)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="build"); a = ap.parse_args()
    out = os.path.join(ROOT, a.out); os.makedirs(out, exist_ok=True)
    clang, lld = shutil.which("clang"), shutil.which("ld.lld")
    if not clang or not lld: sys.exit("clang and ld.lld are required in PATH")
    objs = []
    for src in SOURCES:
        o = os.path.join(out, os.path.basename(src) + ".o"); objs.append(o)
        run([clang, *CFLAGS, "-c", os.path.join(ROOT, src), "-o", o])
    efi = os.path.join(out, "pocketai.efi")
    run([lld, "-m", "i386pep", "--subsystem", "efi_application", "-e", "efi_main", "--image-base", "0x140000000",
         "--file-alignment", "512", "--section-alignment", "4096", "--no-dynamicbase", "-o", efi, *objs])
    print("built", efi, os.path.getsize(efi), "bytes")

if __name__ == "__main__": main()
