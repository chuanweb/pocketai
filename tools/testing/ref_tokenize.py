#!/usr/bin/env python3
"""Builds a reference BPE tokenizer with the HuggingFace `tokenizers` library from a GGUF's vocab+merges
(byte-level, digits split individually) and writes expected token ids for a test corpus to <out> (binary, read by test_model.c).
Usage: ref_tokenize.py model.gguf out.bin"""
import struct, sys
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, AddedToken

f = open(sys.argv[1], "rb"); rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
def rstr(): n, = rd("Q"); return f.read(n).decode("utf8")
def val(t):
    if t == 8: return rstr()
    if t == 9:
        et, n = rd("IQ"); return [val(et) for _ in range(n)]
    return rd({0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t])[0]
assert f.read(4) == b"GGUF"; ver, nt, nkv = rd("IQQ"); kv = {}
for _ in range(nkv): k = rstr(); t, = rd("I"); kv[k] = val(t)
tokens, merges = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.merges"]
types = kv["tokenizer.ggml.token_type"]
tok = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(tokens)}, merges=[tuple(m.split(" ", 1)) for m in merges]))
tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
tok.add_special_tokens([AddedToken(t, special=True) for t, ty in zip(tokens, types) if ty == 3])

CASES = ["Hello, world!", "The quick brown fox jumps over the lazy dog.", "I'm sure they'll say we've done it; she'd agree, it's fine.",
         "In 2024, pi is about 3.14159 and 1000000 is big.", "  leading spaces, trailing spaces   ", "line one\nline two\n\n\nline five\r\nend\ttab",
         "def f(x):\n    return x**2 + 1  # square\n", "foo_bar(baz)[0] = {'k': \"v\"}; // comment", "!!! ??? ... --- ===", "a", " ", "", "  ", "\n\n",
         "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
         "café naïve über 日本語 text", "x" * 300, "word " * 60, "UPPER lower MiXeD 123abc abc123", "Tokenization of 'quoted' text, (parenthesised) and e-mail@example.com http://x.y/z?q=1&r=2"]
with open(sys.argv[2], "wb") as o:
    o.write(struct.pack("<I", len(CASES)))
    for c in CASES:
        ids = tok.encode(c).ids; b = c.encode("utf8")
        o.write(struct.pack("<I", len(b)) + b + struct.pack("<I", len(ids)) + struct.pack("<%di" % len(ids), *ids))
print("wrote", len(CASES), "cases; sample:", tok.encode("Hello, world!").ids)
