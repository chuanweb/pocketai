#!/usr/bin/env python3
"""Writes a tiny, valid GGUF v3 test file (synthetic, NOT a trained model) to image/POCKETAI/MODELS/TINY.GGUF."""
import struct, os
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = s("general.architecture") + struct.pack("<I", 8) + s("toy") + s("general.name") + struct.pack("<I", 8) + s("tiny-synthetic") \
   + s("toy.block_count") + struct.pack("<I", 4) + struct.pack("<I", 1)
W = [float(i + 1) for i in range(12)]            # 3 rows x 4 cols, row-major: rows sum to 10, 26, 42
ti = s("w") + struct.pack("<I", 2) + struct.pack("<QQ", 4, 3) + struct.pack("<I", 0) + struct.pack("<Q", 0)
head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 1, 3) + kv + ti
head += b"\0" * (-len(head) % 32)
data = head + struct.pack("<12f", *W)
p = os.path.join(R, "image", "POCKETAI", "MODELS"); os.makedirs(p, exist_ok=True)
open(os.path.join(p, "TINY.GGUF"), "wb").write(data); print("wrote", len(data), "bytes")
