#!/usr/bin/env python3
"""Writes a TOY llama-architecture GGUF (random weights, NOT a trained model) plus reference logits computed
independently with numpy. Used to verify PocketAI's transformer math, dequantisation and tokenizer.
Outputs: <out>/toy.gguf, <out>/toy_expected.bin (see test_infer.c for layout)."""
import os, struct, sys
import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "build")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1234)

DIM, HID, NH, NKV, NL, CTX = 64, 128, 4, 2, 2, 64
HD = DIM // NH; KVD = NKV * HD
EXTRA = ["th", "he", " t", "in", "er", " the", "ing", "an", "re", "on", " a", "en", "at", "es", "or", "te", "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le"]
TOKENS = [chr(i) if 32 <= i < 127 else "<0x%02X>" % i for i in range(256)] + EXTRA
VOCAB = len(TOKENS)

# ---- quantisation (ggml block formats) ----
def f16(x): return np.float16(x)

def q8_0(w):
    w = w.reshape(-1, 32); amax = np.abs(w).max(1); d = amax / 127.0
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
    q = np.rint(w * inv[:, None]).astype(np.int8); d16 = d.astype(np.float16)
    raw = b"".join(d16[i].tobytes() + q[i].tobytes() for i in range(len(d16)))
    deq = (q.astype(np.float32) * d16.astype(np.float32)[:, None])
    return raw, deq.reshape(-1)

def q4_0(w):
    w = w.reshape(-1, 32); out = []; deq = np.zeros_like(w)
    for i, b in enumerate(w):
        mx = b[np.abs(b).argmax()]; d = np.float32(mx / -8.0)
        inv = 1.0 / d if d != 0 else 0.0
        q = np.clip((b * inv + 8.5).astype(np.int32), 0, 15).astype(np.uint8)
        d16 = np.float16(d)
        packed = (q[:16] | (q[16:] << 4)).astype(np.uint8)
        out.append(d16.tobytes() + packed.tobytes())
        deq[i] = (q.astype(np.float32) - 8.0) * np.float32(d16)
    return b"".join(out), deq.reshape(-1)

def enc(kind, w):
    """returns (ggml type id, raw bytes, dequantised float32 array same shape)"""
    if kind == "f32": return 0, w.astype("<f4").tobytes(), w.astype(np.float32)
    if kind == "f16": h = w.astype(np.float16); return 1, h.tobytes(), h.astype(np.float32)
    if kind == "q8_0": raw, d = q8_0(w); return 8, raw, d.reshape(w.shape)
    if kind == "q4_0": raw, d = q4_0(w); return 2, raw, d.reshape(w.shape)
    raise ValueError(kind)

tensors = []   # (name, dims(gguf order), type, raw)
W = {}         # name -> dequantised reference

def add(name, shape, kind, scale=0.12):
    w = (rng.standard_normal(shape) * scale).astype(np.float32)
    t, raw, deq = enc(kind, w)
    tensors.append((name, list(reversed(shape)), t, raw)); W[name] = deq

def add_norm(name, n):
    w = (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    tensors.append((name, [n], 0, w.astype("<f4").tobytes())); W[name] = w

add("token_embd.weight", (VOCAB, DIM), "f16", 0.5)
kinds = [dict(q="q8_0", k="q8_0", v="q8_0", o="q8_0", g="q4_0", u="q4_0", d="q4_0"),
         dict(q="f32", k="f32", v="q8_0", o="q8_0", g="f16", u="f16", d="q4_0")]
for l in range(NL):
    k = kinds[l]; p = "blk.%d." % l
    add_norm(p + "attn_norm.weight", DIM)
    add(p + "attn_q.weight", (DIM, DIM), k["q"]); add(p + "attn_k.weight", (KVD, DIM), k["k"])
    add(p + "attn_v.weight", (KVD, DIM), k["v"]); add(p + "attn_output.weight", (DIM, DIM), k["o"])
    add_norm(p + "ffn_norm.weight", DIM)
    add(p + "ffn_gate.weight", (HID, DIM), k["g"]); add(p + "ffn_up.weight", (HID, DIM), k["u"]); add(p + "ffn_down.weight", (DIM, HID), k["d"])
add_norm("output_norm.weight", DIM)

# ---- GGUF writer ----
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def kv_str(k, v): return s(k) + struct.pack("<I", 8) + s(v)
def kv_u32(k, v): return s(k) + struct.pack("<I", 4) + struct.pack("<I", v)
def kv_f32(k, v): return s(k) + struct.pack("<I", 6) + struct.pack("<f", v)
kvs = [kv_str("general.architecture", "llama"), kv_str("general.name", "pocketai-toy"), kv_u32("llama.context_length", CTX),
       kv_u32("llama.embedding_length", DIM), kv_u32("llama.block_count", NL), kv_u32("llama.feed_forward_length", HID),
       kv_u32("llama.attention.head_count", NH), kv_u32("llama.attention.head_count_kv", NKV),
       kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5), kv_f32("llama.rope.freq_base", 10000.0),
       s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", VOCAB) + b"".join(s(t) for t in TOKENS)]
head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kvs)) + b"".join(kvs)
off = 0; infos = b""; offs = []
for name, dims, t, raw in tensors:
    infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<I", t) + struct.pack("<Q", off)
    offs.append(off); off += (len(raw) + 31) // 32 * 32
head += infos; head += b"\0" * (-len(head) % 32)
body = b"".join(raw + b"\0" * (-len(raw) % 32) for _, _, _, raw in tensors)
open(os.path.join(OUT, "toy.gguf"), "wb").write(head + body)

# ---- numpy reference forward (independent of the C code) ----
def rms(x, w, eps=1e-5): return (x / np.sqrt((x * x).mean() + eps)) * w
def rope(v, pos, nheads):
    v = v.reshape(nheads, HD).copy()
    for i in range(HD // 2):
        f = 10000.0 ** (-2.0 * i / HD); a = pos * f; c, sn = np.cos(a), np.sin(a)
        x0, x1 = v[:, 2 * i].copy(), v[:, 2 * i + 1].copy()
        v[:, 2 * i] = x0 * c - x1 * sn; v[:, 2 * i + 1] = x0 * sn + x1 * c
    return v.reshape(-1)

kc = [[] for _ in range(NL)]; vc = [[] for _ in range(NL)]
def forward(tok, pos):
    x = W["token_embd.weight"][tok].copy()
    for l in range(NL):
        p = "blk.%d." % l
        xb = rms(x, W[p + "attn_norm.weight"])
        q = W[p + "attn_q.weight"] @ xb; k = W[p + "attn_k.weight"] @ xb; v = W[p + "attn_v.weight"] @ xb
        q = rope(q, pos, NH); k = rope(k, pos, NKV)
        kc[l].append(k); vc[l].append(v)
        out = np.zeros(DIM, np.float32)
        for h in range(NH):
            kvh = h // (NH // NKV); qh = q[h * HD:(h + 1) * HD]
            sc = np.array([qh @ kk[kvh * HD:(kvh + 1) * HD] for kk in kc[l]], np.float32) / np.sqrt(np.float32(HD))
            sc = np.exp(sc - sc.max()); sc /= sc.sum()
            out[h * HD:(h + 1) * HD] = sum(sc[t] * vc[l][t][kvh * HD:(kvh + 1) * HD] for t in range(len(sc)))
        x = x + W[p + "attn_output.weight"] @ out
        xb = rms(x, W[p + "ffn_norm.weight"])
        g = W[p + "ffn_gate.weight"] @ xb; u = W[p + "ffn_up.weight"] @ xb
        g = g / (1.0 + np.exp(-g)) * u
        x = x + W[p + "ffn_down.weight"] @ g
    return W["token_embd.weight"] @ rms(x, W["output_norm.weight"])

SEQ = [72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 33]       # "Hello world!"
logits = np.stack([forward(t, i) for i, t in enumerate(SEQ)]).astype("<f4")
with open(os.path.join(OUT, "toy_expected.bin"), "wb") as f:
    f.write(struct.pack("<II", len(SEQ), VOCAB)); f.write(struct.pack("<%di" % len(SEQ), *SEQ)); f.write(logits.tobytes())
print("toy model: %d tensors, vocab %d, logit range [%.2f, %.2f]" % (len(tensors), VOCAB, logits.min(), logits.max()))

# greedy continuation of "Hello world" (greedy longest-match tokenisation), for cross-checking the UEFI `gen` command
def encode(text):
    out = []; i = 0; mx = max(len(t) for t in TOKENS)
    while i < len(text):
        for l in range(min(mx, len(text) - i), 0, -1):
            if text[i:i + l] in TOKENS: out.append(TOKENS.index(text[i:i + l])); i += l; break
    return out
kc = [[] for _ in range(NL)]; vc = [[] for _ in range(NL)]
ids = encode("Hello world"); lg = None
for pos, t in enumerate(ids): lg = forward(t, pos)
gen = []
for _ in range(6):
    nxt = int(np.argmax(lg)); gen.append(nxt); lg = forward(nxt, len(ids) + len(gen) - 1)
print("reference prompt ids:", ids, "greedy ids:", gen)
