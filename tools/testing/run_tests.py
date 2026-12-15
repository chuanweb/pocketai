#!/usr/bin/env python3
"""Build and run hosted unit tests (host clang). Usage: python tools/testing/run_tests.py  (env SAN=1 adds ASan+UBSan if supported)"""
import os, shutil, subprocess, sys
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
out = os.path.join(R, "build"); os.makedirs(out, exist_ok=True)
ext = ".exe" if os.name == "nt" else ""
SUITES = {
 "test_core": ["tests/test_core.c", "core/lib/fmt.c", "core/memory/heap.c", "core/hardware/cpu.c", "core/logging/log.c", "core/lib/sha256.c", "core/lib/config.c"],
 "test_telex": ["tests/test_telex.c", "core/lib/telex.c"],
 "test_runtime": ["tests/test_runtime.c", "runtime/tensor/tensor.c", "runtime/model/gguf.c", "runtime/inference/chat.c"],
 "test_infer": ["tests/test_infer.c", "runtime/tensor/tensor.c", "runtime/model/gguf.c", "runtime/operators/quant.c", "runtime/inference/llama.c",
                "runtime/inference/sampler.c", "runtime/tokenizer/tokenizer.c", "core/memory/heap.c", "core/lib/fmt.c", "core/hardware/cpu.c"],
}
subprocess.check_call([sys.executable, os.path.join(R, "tools", "testing", "make_toy_model.py"), out])
subprocess.check_call([sys.executable, os.path.join(R, "tools", "testing", "make_kquant_ref.py"), out])
cc = shutil.which("clang") or shutil.which("gcc") or sys.exit("no C compiler")
san = ["-fsanitize=undefined"] if os.environ.get("SAN") else ["-O1"]
rc = 0
for name, srcs in SUITES.items():
    exe = os.path.join(out, name + ext)
    subprocess.check_call([cc, "-std=c17", "-Wall", "-Wextra", "-g", *san, *[os.path.join(R, s) for s in srcs], "-o", exe] + ([] if os.name == "nt" else ["-lm"]))
    print("==", name); rc |= subprocess.call([exe])
# optional real-model suite (needs ../models/SmolLM2-135M-Instruct-Q8_0.gguf and the python `tokenizers` package)
model = os.path.join(R, "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
if os.path.exists(model):
    cases = os.path.join(out, "tok_cases.bin"); env = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.check_call([sys.executable, os.path.join(R, "tools", "testing", "ref_tokenize.py"), model, cases], env=env)
    exe = os.path.join(out, "test_model" + ext)
    srcs = ["tests/test_model.c", "runtime/tensor/tensor.c", "runtime/model/gguf.c", "runtime/operators/quant.c", "runtime/inference/llama.c", "runtime/inference/sampler.c", "runtime/tokenizer/tokenizer.c", "core/memory/heap.c", "core/lib/fmt.c"]
    subprocess.check_call([cc, "-std=c17", "-Wall", "-Wextra", "-O2", *[os.path.join(R, x) for x in srcs], "-o", exe] + ([] if os.name == "nt" else ["-lm"]))
    print("== test_model (real pretrained model)"); rc |= subprocess.call([exe, model, cases, "40"])
else: print("(skipping real-model test: model file not found)")
sys.exit(rc)
