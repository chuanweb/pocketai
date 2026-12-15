#!/usr/bin/env python3
"""Builds a bootable UEFI disk IMAGE FILE (GPT + one FAT32 EFI System Partition) from a directory tree such as
build/esp. Pure Python, no external tools. It only ever writes the output .img file:

  * it REFUSES device paths (\\\\.\\PhysicalDriveN, /dev/*) - it can never format or overwrite a real drive;
  * it refuses to overwrite an existing file unless --force is given.

Copying the image to a USB stick is a manual step you do yourself (see docs/USB.md).
Long file names (VFAT LFN) are written so mixed-case names like SmolLM2-135M-Instruct-Q8_0.gguf survive.

Usage: make_disk_image.py [--src build/esp] [--out build/pocketai.img] [--size-mb N] [--force]
"""
import argparse, os, struct, sys, uuid, zlib

SECTOR = 512
ESP_TYPE = uuid.UUID("C12A7328-F81F-11D2-BA4B-00A0C93EC93B")
DATE = ((2026 - 1980) << 9) | (12 << 5) | 14          # fixed timestamp => reproducible images
TIME = (12 << 11)


def refuse_device(path):
    p = os.path.abspath(path).replace("/", "\\").lower()
    if p.startswith("\\\\.\\") or p.startswith("\\\\?\\") or os.path.abspath(path).startswith("/dev/"):
        sys.exit("refusing to write to a device path: this tool only creates image files")


def lfn_checksum(short11):
    s = 0
    for b in short11:
        s = (((s & 1) << 7) + (s >> 1) + b) & 0xFF
    return s


def valid_short(name):
    base, dot, ext = name.partition(".")
    ok = lambda t, n: len(t) <= n and all(c.isupper() or c.isdigit() or c in "_-$~!#%&'()@^{}" for c in t) and t != ""
    return name == name.upper() and "." not in ext and ok(base, 8) and (not dot or ok(ext, 3)) and name.count(".") <= 1


def make_short(name, taken):
    """Return (11-byte short name, needs_lfn)."""
    if valid_short(name):
        b, _, e = name.partition(".")
        s = (b.ljust(8) + e.ljust(3)).encode("ascii")
        if s not in taken:
            return s, False
    base, _, ext = name.rpartition(".") if "." in name else (name, "", "")
    clean = lambda t: "".join(c for c in t.upper() if c.isalnum() or c in "_-$!#%&'()@^{}")
    base, ext = clean(base) or "FILE", clean(ext)[:3]
    for n in range(1, 1000000):
        tail = "~%d" % n
        s = (base[: 8 - len(tail)] + tail).ljust(8) + ext.ljust(3)
        if s.encode("ascii") not in taken:
            return s.encode("ascii"), True
    raise RuntimeError("cannot generate short name")


class Node:
    def __init__(self, name, path, is_dir):
        self.name, self.path, self.is_dir = name, path, is_dir
        self.size = 0 if is_dir else os.path.getsize(path)
        self.children, self.cluster, self.nclusters, self.entries = [], 0, 0, []
        self.short, self.lfn = None, False


def scan(path, name=""):
    n = Node(name, path, True)
    for e in sorted(os.listdir(path), key=str.lower):
        p = os.path.join(path, e)
        n.children.append(scan(p, e) if os.path.isdir(p) else Node(e, p, False))
    return n


def lfn_entries(name, chk):
    u = name.encode("utf-16-le")
    chars = [struct.unpack_from("<H", u, i)[0] for i in range(0, len(u), 2)]
    chars.append(0)
    while len(chars) % 13:
        chars.append(0xFFFF)
    chunks = [chars[i:i + 13] for i in range(0, len(chars), 13)]
    out = []
    for i, c in reversed(list(enumerate(chunks))):
        seq = (i + 1) | (0x40 if i == len(chunks) - 1 else 0)
        out.append(struct.pack("<B10sBBB12sH4s", seq, struct.pack("<5H", *c[0:5]), 0x0F, 0, chk, struct.pack("<6H", *c[5:11]), 0, struct.pack("<2H", *c[11:13])))
    return out


def build(src, out, size_mb, force):
    refuse_device(out)
    if os.path.exists(out) and not force:
        sys.exit("%s exists (use --force to overwrite)" % out)
    root = scan(src)
    # ---- geometry ----
    part_start = 2048
    total_sectors = size_mb * 1024 * 1024 // SECTOR
    part_sectors = total_sectors - part_start - 34
    spc = 8                                                   # 4 KiB clusters, shrunk until FAT32 has >= 65600 clusters
    while spc > 1 and (part_sectors // spc) < 65600:
        spc //= 2
    csize = spc * SECTOR
    reserved = 32
    fat_sectors = ((part_sectors // spc + 2) * 4 + SECTOR - 1) // SECTOR + 1
    data_sectors = part_sectors - reserved - 2 * fat_sectors
    ncl = data_sectors // spc
    if ncl < 65525:
        sys.exit("volume too small for FAT32 (%d clusters)" % ncl)

    # ---- directory entries & sizes ----
    def prep(d):
        taken = set()
        d.entries = []
        for c in d.children:
            c.short, c.lfn = make_short(c.name, taken)
            taken.add(c.short)
            if c.is_dir:
                prep(c)
        n = 0 if d is root else 2
        for c in d.children:
            n += 1 + (((len(c.name) + 1) + 12) // 13 if c.lfn else 0)
        d.nclusters = max(1, (n * 32 + csize - 1) // csize)
    prep(root)
    nxt = [2]
    fat = {}

    def alloc(node):
        if not node.is_dir and node.size == 0:
            node.cluster = 0
            return
        node.nclusters = node.nclusters if node.is_dir else (node.size + csize - 1) // csize
        node.cluster = nxt[0]
        for i in range(node.nclusters):
            fat[nxt[0] + i] = nxt[0] + i + 1 if i < node.nclusters - 1 else 0x0FFFFFFF
        nxt[0] += node.nclusters
        if node.is_dir:
            for c in node.children:
                alloc(c)
    alloc(root)
    used = nxt[0] - 2
    if used > ncl:
        sys.exit("content (%d clusters) does not fit in %d MiB; raise --size-mb" % (used, size_mb))

    def short_entry(n):
        attr = 0x10 if n.is_dir else 0x20
        return struct.pack("<11sBBBHHHHHHHI", n.short, attr, 0, 0, TIME, DATE, DATE, n.cluster >> 16, TIME, DATE, n.cluster & 0xFFFF, 0 if n.is_dir else n.size)

    def dir_bytes(d, parent):
        ents = []
        if d is not root:
            dot = Node(".", "", True); dot.short = b".          "; dot.cluster = d.cluster
            dd = Node("..", "", True); dd.short = b"..         "; dd.cluster = 0 if parent is root else parent.cluster
            ents += [short_entry(dot), short_entry(dd)]
        for c in d.children:
            if c.lfn:
                ents += lfn_entries(c.name, lfn_checksum(c.short))
            ents.append(short_entry(c))
        buf = b"".join(ents)
        return buf.ljust(d.nclusters * csize, b"\0")

    # ---- write image ----
    with open(out, "wb") as f:
        f.truncate(total_sectors * SECTOR)
        # protective MBR
        mbr = bytearray(SECTOR)
        mbr[446:462] = struct.pack("<B3sB3sII", 0, b"\x00\x02\x00", 0xEE, b"\xff\xff\xff", 1, min(total_sectors - 1, 0xFFFFFFFF))
        mbr[510:512] = b"\x55\xaa"
        f.seek(0); f.write(mbr)
        # GPT
        disk_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "pocketai.disk")
        part_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "pocketai.esp")
        ent = struct.pack("<16s16sQQQ72s", ESP_TYPE.bytes_le, part_guid.bytes_le, part_start, part_start + part_sectors - 1, 0, "EFI System".encode("utf-16-le"))
        ents = ent.ljust(128 * 128, b"\0")
        ecrc = zlib.crc32(ents) & 0xFFFFFFFF
        last = total_sectors - 1

        def hdr(cur, bak, first_ent_lba):
            h = struct.pack("<8sIIIIQQQQ16sQIII", b"EFI PART", 0x00010000, 92, 0, 0, cur, bak, part_start, last - 33, disk_guid.bytes_le, first_ent_lba, 128, 128, ecrc)
            crc = zlib.crc32(h) & 0xFFFFFFFF
            return (h[:16] + struct.pack("<I", crc) + h[20:]).ljust(SECTOR, b"\0")
        f.seek(SECTOR); f.write(hdr(1, last, 2)); f.write(ents)
        f.seek((last - 32) * SECTOR); f.write(ents); f.write(hdr(last, 1, last - 32))
        # FAT32 volume
        base = part_start * SECTOR
        bs = bytearray(SECTOR)
        bs[0:3] = b"\xeb\x58\x90"; bs[3:11] = b"POCKETAI"
        struct.pack_into("<HBHBHHBHHHII", bs, 11, SECTOR, spc, reserved, 2, 0, 0, 0xF8, 0, 32, 64, part_start, part_sectors)
        struct.pack_into("<IHHIHH12sBBBI11s8s", bs, 36, fat_sectors, 0, 0, 2, 1, 6, b"", 0x80, 0, 0x29, 0x504B4149, b"POCKETAI   ", b"FAT32   ")
        bs[510:512] = b"\x55\xaa"
        fsi = bytearray(SECTOR)
        struct.pack_into("<I", fsi, 0, 0x41615252); struct.pack_into("<I", fsi, 484, 0x61417272)
        struct.pack_into("<II", fsi, 488, ncl - used - 0, nxt[0]); struct.pack_into("<I", fsi, 508, 0xAA550000)
        for off, data in ((0, bs), (1, fsi), (6, bs), (7, fsi)):
            f.seek(base + off * SECTOR); f.write(data)
        # FATs
        fatb = bytearray(fat_sectors * SECTOR)
        struct.pack_into("<III", fatb, 0, 0x0FFFFFF8, 0x0FFFFFFF, 0x0FFFFFFF)       # media, EOC, root cluster 2 chain handled below
        for k, v in fat.items():
            struct.pack_into("<I", fatb, k * 4, v)
        for i in range(2):
            f.seek(base + (reserved + i * fat_sectors) * SECTOR); f.write(fatb)
        data0 = base + (reserved + 2 * fat_sectors) * SECTOR

        def at(cl):
            return data0 + (cl - 2) * csize

        def emit(d, parent):
            f.seek(at(d.cluster)); f.write(dir_bytes(d, parent))
            for c in d.children:
                if c.is_dir:
                    emit(c, d)
                elif c.size:
                    f.seek(at(c.cluster))
                    with open(c.path, "rb") as g:
                        while True:
                            b = g.read(1 << 22)
                            if not b:
                                break
                            f.write(b)
        emit(root, None)
    print("wrote %s: %d MiB, GPT + FAT32 ESP (%d-byte clusters, %d/%d used)" % (out, size_mb, csize, used, ncl))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(root, "build", "esp"))
    ap.add_argument("--out", default=os.path.join(root, "build", "pocketai.img"))
    ap.add_argument("--size-mb", type=int, default=0, help="image size; default = content + 64 MiB (min 128)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir(a.src):
        sys.exit("source directory %s missing (run make_esp_dir.py first)" % a.src)
    size = a.size_mb
    if not size:
        tot = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.src) for f in fs)
        size = max(128, (tot >> 20) + 64)
    build(a.src, a.out, size, a.force)


if __name__ == "__main__":
    main()
