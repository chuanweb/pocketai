#!/usr/bin/env python3
"""Independent GGUF metadata dumper (for cross-checking PocketAI's C parser). Usage: gguf_dump.py file.gguf"""
import struct, sys
f = open(sys.argv[1], "rb"); rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
def rstr(): n, = rd("Q"); return f.read(n).decode("utf8", "replace")
def val(t):
    if t == 8: return rstr()
    if t == 9:
        et, n = rd("IQ"); return [val(et) for _ in range(n)]
    return rd({0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t])[0]
assert f.read(4) == b"GGUF"; ver, nt, nkv = rd("IQQ"); print("version", ver, "tensors", nt, "kv", nkv)
for _ in range(nkv):
    k = rstr(); t, = rd("I"); v = val(t)
    print(k, "=", ("[array of %d, first: %r]" % (len(v), v[:6])) if isinstance(v, list) else v)
types = {}
for _ in range(nt):
    name = rstr(); nd, = rd("I"); dims = rd("%dQ" % nd); ty, off = rd("IQ"); types[ty] = types.get(ty, 0) + 1
    if "blk." not in name or name.startswith("blk.0."): print(" ", name, dims, ty)
print("tensor types:", types)
