#!/usr/bin/env python3
"""Reference logits for gemma4 from transformers, built manually (transformers 5.17 cannot parse this GGUF: per-layer
intermediate_size list). Config comes from the GGUF metadata, weights are dequantised with the independent `gguf` package
in row chunks straight into bf16 tensors (fp32 would not fit in RAM).
Usage: ref_gemma4.py model.gguf outprefix ["message"]  -> outprefix.ids.bin (int32), outprefix.logits.bin (f32 [n][vocab]), outprefix.npz (hidden states)"""
import sys, os, re, time, numpy as np, torch
from gguf import GGUFReader
from gguf.quants import dequantize
from tokenizers import Tokenizer, models, normalizers, decoders
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
t0 = time.time(); path, pre = sys.argv[1], sys.argv[2]
msg = sys.argv[3] if len(sys.argv) > 3 else "What is the capital of France?"
r = GGUFReader(path)
def kv(k): return r.fields[k].contents()
def strs(k):
    f = r.fields[k]; return [bytes(f.parts[i]).decode("utf8") for i in f.data]
# ---- tokenizer (BPE over '▁'-normalised text, byte fallback, special tokens matched first) ----
tokens, merges = strs("tokenizer.ggml.tokens"), strs("tokenizer.ggml.merges")
vocab = {t: i for i, t in enumerate(tokens)}
bpe = models.BPE(vocab=vocab, merges=[tuple(m.split(" ", 1)) for m in merges], byte_fallback=True, unk_token="<unk>", fuse_unk=False)
tk = Tokenizer(bpe); tk.normalizer = normalizers.Replace(" ", "▁")
text = "<bos><|turn>user\n%s<turn|>\n<|turn>model\n" % msg
specials = ["<bos>", "<|turn>", "<turn|>"]
ids = []
pos = 0
for m in re.finditer("|".join(re.escape(s) for s in specials), text):
    if m.start() > pos: ids += tk.encode(text[pos:m.start()]).ids
    ids.append(vocab[m.group()]); pos = m.end()
if pos < len(text): ids += tk.encode(text[pos:]).ids
print("ids", ids, "n", len(ids), flush=True)
np.array(ids, dtype="<i4").tofile(pre + ".ids.bin")
# ---- config ----
nl = kv("gemma4.block_count"); pat = kv("gemma4.attention.sliding_window_pattern")
cfg = Gemma4TextConfig(
    vocab_size=len(tokens), hidden_size=kv("gemma4.embedding_length"), intermediate_size=int(kv("gemma4.feed_forward_length")[0]), num_hidden_layers=nl,
    num_attention_heads=kv("gemma4.attention.head_count"), num_key_value_heads=kv("gemma4.attention.head_count_kv"),
    head_dim=kv("gemma4.attention.key_length_swa"), global_head_dim=kv("gemma4.attention.key_length"), rms_norm_eps=float(kv("gemma4.attention.layer_norm_rms_epsilon")),
    sliding_window=kv("gemma4.attention.sliding_window"), num_kv_shared_layers=kv("gemma4.attention.shared_kv_layers"),
    hidden_size_per_layer_input=kv("gemma4.embedding_length_per_layer_input"), vocab_size_per_layer_input=len(tokens),
    final_logit_softcapping=float(kv("gemma4.final_logit_softcapping")), use_double_wide_mlp=True, max_position_embeddings=4096,
    layer_types=["sliding_attention" if p else "full_attention" for p in pat], tie_word_embeddings=True,
    rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": float(kv("gemma4.rope.freq_base_swa"))},
                     "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": float(kv("gemma4.rope.freq_base"))}},
    pad_token_id=0, bos_token_id=2, eos_token_id=1)
print("config ok", time.time() - t0, flush=True)
torch.set_default_dtype(torch.bfloat16)
torch.set_grad_enabled(False)
class LazyScaledEmbed(torch.nn.Module):
    """Row gather straight from the GGUF (Q6_K): the 262144x8960 per-layer table would need 4.7 GB of bf16."""
    def __init__(self, tensor, scale):
        super().__init__(); self.t, self.scale = tensor, scale
    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        rows = np.stack([np.asarray(dequantize(self.t.data[i:i + 1], self.t.tensor_type), dtype=np.float32)[0] for i in flat])
        return (torch.from_numpy(rows).to(torch.bfloat16) * torch.tensor(self.scale, dtype=torch.bfloat16)).reshape(*ids.shape, -1)
with torch.device("meta"): model = Gemma4ForCausalLM(cfg)
ple_t = [t for t in r.tensors if t.name == "per_layer_token_embd.weight"][0]
model.model.embed_tokens_per_layer = LazyScaledEmbed(ple_t, cfg.hidden_size_per_layer_input ** 0.5)
model = model.to_empty(device="cpu").eval()
NAMES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
         "attn_k_norm": "self_attn.k_norm", "attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm", "ffn_norm": "pre_feedforward_layernorm",
         "post_ffw_norm": "post_feedforward_layernorm", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj", "inp_gate": "per_layer_input_gate",
         "proj": "per_layer_projection", "post_norm": "post_per_layer_input_norm", "layer_output_scale": "layer_scalar"}
GLOB = {"token_embd": "model.embed_tokens.weight", "per_layer_token_embd": "model.embed_tokens_per_layer.weight", "per_layer_model_proj": "model.per_layer_model_projection.weight",
        "per_layer_proj_norm": "model.per_layer_projection_norm.weight", "output_norm": "model.norm.weight"}
sd = dict(model.named_parameters()); sd.update(dict(model.named_buffers())); done = set()
for t in r.tensors:
    m = re.match(r"blk\.(\d+)\.(\w+)\.(weight)$", t.name)
    if m: hf = "model.layers.%s.%s" % (m.group(1), NAMES[m.group(2)]) + ("" if m.group(2) == "layer_output_scale" else ".weight")
    elif t.name.endswith(".weight") and t.name[:-7] in GLOB: hf = GLOB[t.name[:-7]]
    else: continue
    if hf == "model.embed_tokens_per_layer.weight": done.add(hf); continue
    if hf not in sd: print("skip (no HF param):", t.name, hf); continue
    dst = sd[hf]; data = t.data
    if dst.numel() == 1: dst.copy_(torch.tensor(np.asarray(dequantize(data, t.tensor_type), dtype=np.float32)).reshape(dst.shape)); done.add(hf); continue
    rows = data.shape[0] if data.ndim > 1 else 1
    if data.ndim == 1:
        dst.copy_(torch.tensor(np.asarray(dequantize(data, t.tensor_type), dtype=np.float32)).reshape(dst.shape))
    else:
        flat = dst.view(rows, -1)
        for s in range(0, rows, 8192):
            e = min(rows, s + 8192); flat[s:e] = torch.from_numpy(np.ascontiguousarray(dequantize(data[s:e], t.tensor_type), dtype=np.float32)).reshape(e - s, -1).to(torch.bfloat16)
    done.add(hf)
missing = [k for k in sd if k not in done]
print("loaded %d tensors; HF params without GGUF source: %s" % (len(done), missing[:12]), "%.0fs" % (time.time() - t0), flush=True)
# buffers that are not in the GGUF were left uninitialised by to_empty: rebuild them
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
model.model.embed_tokens.embed_scale.fill_(cfg.hidden_size ** 0.5)
model.model.rotary_emb = Gemma4TextRotaryEmbedding(cfg)
model.lm_head.weight = model.model.embed_tokens.weight
with torch.no_grad(): out = model(torch.tensor([ids]), output_hidden_states=True)
lg = out.logits[0].float().numpy(); lg.astype("<f4").tofile(pre + ".logits.bin")
np.savez(pre + ".npz", hs=np.stack([h[0].float().numpy() for h in out.hidden_states]))
top = np.argsort(-lg[-1])[:8]; print("top8 last:", [(int(i), tokens[i]) for i in top], "%.0fs" % (time.time() - t0))
