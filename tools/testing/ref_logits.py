#!/usr/bin/env python3
"""Compares PocketAI logits (dump_logits output) with PyTorch/transformers running the same GGUF (dequantised to fp32).
Usage: ref_logits.py model.gguf pocketai_logits.bin"""
import sys, os, struct, numpy as np, torch
from transformers import AutoModelForCausalLM
path = os.path.abspath(sys.argv[1]); d, fn = os.path.dirname(path), os.path.basename(path)
raw = open(sys.argv[2], "rb").read(); n, = struct.unpack_from("<I", raw, 0); ids = list(struct.unpack_from("<%di" % n, raw, 4))
ours = np.frombuffer(raw, "<f4", offset=4 + 4 * n).reshape(n, -1)
model = AutoModelForCausalLM.from_pretrained(d, gguf_file=fn, torch_dtype=torch.float32).eval()
with torch.no_grad(): ref = model(torch.tensor([ids])).logits[0].numpy()
diff = np.abs(ours - ref); top_ok = int((ours.argmax(1) == ref.argmax(1)).sum())
cos = float(np.mean([np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) for a, b in zip(ours, ref)]))
print("positions %d  vocab %d" % ours.shape)
print("max |diff| %.3e  mean |diff| %.3e  (logit range %.1f..%.1f)" % (diff.max(), diff.mean(), ref.min(), ref.max()))
print("argmax agree %d/%d  mean cosine %.8f" % (top_ok, n, cos))
t5 = sum(set(np.argsort(-a)[:5]) == set(np.argsort(-b)[:5]) for a, b in zip(ours, ref)); print("top-5 set identical %d/%d" % (t5, n))
