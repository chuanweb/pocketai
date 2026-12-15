#!/usr/bin/env python3
"""Independent read-back check of a PocketAI disk image: parses GPT, validates header/entry CRCs, walks the FAT32 volume
(boot sector, both FAT copies, directories with VFAT long names, cluster chains) and compares every file with --src.
Usage: verify_image.py build/pocketai.img [--src build/esp]"""
import sys, os, struct, zlib, hashlib
img = sys.argv[1]; src = sys.argv[sys.argv.index("--src") + 1] if "--src" in sys.argv else os.path.join(os.path.dirname(img), "esp")
f = open(img, "rb"); S = 512
def rd(off, n): f.seek(off); return f.read(n)
assert rd(510, 2) == b"\x55\xaa" and rd(446 + 4, 1) == b"\xee", "protective MBR"
def gpt(lba):
    h = rd(lba * S, 92); assert h[:8] == b"EFI PART"
    crc = struct.unpack_from("<I", h, 16)[0]; hh = bytearray(h); hh[16:20] = b"\0\0\0\0"; assert zlib.crc32(bytes(hh)) & 0xffffffff == crc, "header crc"
    ent_lba, n, es, ecrc = struct.unpack_from("<QIII", h, 72); ents = rd(ent_lba * S, n * es); assert zlib.crc32(ents) & 0xffffffff == ecrc, "entries crc"
    return ents
e1 = gpt(1); total = os.path.getsize(img) // S; e2 = gpt(total - 1); assert e1 == e2, "backup GPT differs"
tg, _, first, last = struct.unpack_from("<16s16sQQ", e1, 0); assert tg == bytes.fromhex("28732ac11ff8d211ba4b00a0c93ec93b"), "not an ESP type"
base = first * S
bs = rd(base, 512); assert bs[510:512] == b"\x55\xaa" and bs[82:90] == b"FAT32   "
bps, spc, rsv, nf = struct.unpack_from("<HBHB", bs, 11); fsz = struct.unpack_from("<I", bs, 36)[0]; rootc = struct.unpack_from("<I", bs, 44)[0]
assert bps == 512 and nf == 2
fats = [rd(base + (rsv + i * fsz) * S, fsz * S) for i in range(2)]; assert fats[0] == fats[1], "FAT copies differ"
fat = lambda c: struct.unpack_from("<I", fats[0], c * 4)[0] & 0x0FFFFFFF
d0 = base + (rsv + 2 * fsz) * S; cs = spc * S
def chain(c):
    out = []
    while 2 <= c < 0x0FFFFFF8: out.append(c); c = fat(c); assert len(out) < 10**7
    return out
def data(c, size=None):
    b = b"".join(rd(d0 + (x - 2) * cs, cs) for x in chain(c)); return b if size is None else b[:size]
def walk(c, path):
    raw = data(c); lfn = []; res = {}
    for i in range(0, len(raw), 32):
        e = raw[i:i + 32]
        if e[0] == 0: break
        if e[0] == 0xE5: lfn = []; continue
        if e[11] == 0x0F:
            lfn.append(e); continue
        short = e[:11]; name = None
        if lfn:
            chk = 0
            for b in short: chk = (((chk & 1) << 7) + (chk >> 1) + b) & 0xFF
            assert all(x[13] == chk for x in lfn), "LFN checksum"
            u = b"".join(x[1:11] + x[14:26] + x[28:32] for x in reversed(lfn)); name = u.decode("utf-16-le").split("\0")[0]
        else:
            b, x = short[:8].decode().rstrip(), short[8:].decode().rstrip(); name = b + ("." + x if x else "")
        lfn = []
        if name in (".", ".."): continue
        cl = (struct.unpack_from("<H", e, 20)[0] << 16) | struct.unpack_from("<H", e, 26)[0]; size = struct.unpack_from("<I", e, 28)[0]
        if e[11] & 0x10: res.update(walk(cl, path + name + "/"))
        else: res[path + name] = (cl, size)
    return res
files = walk(rootc, ""); bad = 0; n = 0
for dp, _, fs in os.walk(src):
    for fn in fs:
        rel = os.path.relpath(os.path.join(dp, fn), src).replace("\\", "/")
        if rel not in files: print("MISSING", rel); bad += 1; continue
        cl, size = files[rel]; h1 = hashlib.sha256(); h2 = hashlib.sha256()
        with open(os.path.join(dp, fn), "rb") as g:
            for blk in iter(lambda: g.read(1 << 22), b""): h1.update(blk)
        got = data(cl, size) if size else b""; h2.update(got); n += 1
        ok = h1.digest() == h2.digest() and size == os.path.getsize(os.path.join(dp, fn))
        if not ok: print("DIFF", rel); bad += 1
extra = set(files) - {os.path.relpath(os.path.join(dp, fn), src).replace("\\", "/") for dp, _, fs in os.walk(src) for fn in fs}
print("%d file(s) compared, %d bad, %d unexpected; GPT CRCs ok, FAT copies identical" % (n, bad, len(extra)))
sys.exit(1 if bad or extra else 0)
