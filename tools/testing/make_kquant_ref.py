#!/usr/bin/env python3
"""Generates build/kq_ref.bin: random Q4_K / Q6_K / BF16 rows + reference dequantisation from the `gguf` pip package
(independent implementation of ggml's formats) + reference dot products with a random vector."""
import sys, os, struct, numpy as np
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as Q
out = sys.argv[1] if len(sys.argv) > 1 else "build"
rng = np.random.default_rng(7)
ROWS, COLS = 4, 512
def f16(v): return np.float16(v).tobytes()
def blocks(kind):
    rows = []
    for _ in range(ROWS):
        row = b""
        for _ in range(COLS // 256):
            if kind == Q.Q4_K:
                row += f16(rng.uniform(0.001, 0.05)) + f16(rng.uniform(0.001, 0.05)) + rng.integers(0, 256, 140, dtype=np.uint8).tobytes()
            else:
                row += rng.integers(0, 256, 192, dtype=np.uint8).tobytes() + rng.integers(-40, 40, 16, dtype=np.int8).tobytes() + f16(rng.uniform(0.001, 0.05))
        rows.append(row)
    return rows
x = rng.uniform(-2, 2, COLS).astype(np.float32)
with open(os.path.join(out, "kq_ref.bin"), "wb") as f:
    f.write(struct.pack("<III", 3, ROWS, COLS)); f.write(x.tobytes())
    for kind, tid in ((Q.Q4_K, 12), (Q.Q6_K, 14), (Q.BF16, 30)):
        if kind == Q.BF16:
            vals = rng.uniform(-3, 3, (ROWS, COLS)).astype(np.float32)
            rows = [(v.view(np.uint32) >> 16).astype("<u2").tobytes() for v in vals]
        else:
            rows = blocks(kind)
        ref = np.stack([dequantize(np.frombuffer(r, dtype=np.uint8), kind).astype(np.float32) for r in rows])
        f.write(struct.pack("<II", tid, len(rows[0])))
        for r in rows: f.write(r)
        f.write(ref.astype("<f4").tobytes()); f.write((ref.astype(np.float64) @ x.astype(np.float64)).astype("<f8").tobytes())
print("wrote kq_ref.bin")
