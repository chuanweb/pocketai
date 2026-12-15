# Gemma 4 E2B support: findings and plan (2026-12-14)

> **STATUS (2026-12-15): IMPLEMENTED and QEMU-tested.** `runtime/inference/gemma4.c` runs `gemma4:e2b` (Q4_K_M, 3.5 GB) in the UEFI app.
> Verified against an independent PyTorch/transformers 5.17 model built from the same GGUF: argmax token identical at all 16 positions, logit correlation >= 0.998
> (bf16 reference noise). Tokenizer matches the `tokenizers` BPE on 6/6 test strings (English, Vietnamese, emoji, CJK, special tokens). QEMU+WHPX: two-turn chat answered correctly
> ("The capital of France is **Paris**." ...), 1.4-1.8 tok/s with AVX2 (virtualised, NOT real hardware). Not verified: real hardware, long contexts (tested ctx 256), thinking channel (`<|channel>`), image/audio inputs (not implemented).
> Details: `docs/TESTING.md` section "Gemma 4 E2B". The text below is the original plan/spec the implementation followed.

Target: `gemma4:e2b` from the local Ollama store (`D:\Ollama\blobs\sha256-6dd7ac24…`, 3.50 GB, Q4_K_M mix).
Facts below were read from the GGUF header with the `gguf` package and from `transformers` 5.17 (`models/gemma4`), the only reference available offline.

## What the file is
- `general.architecture = gemma4`, 35 blocks, hidden 1536, 8 q-heads, 1 kv-head, vocab 262144, ctx 131072, GGUF v3, 601 tensors.
- Types: Q4_K (158), Q6_K (159), F32 (283), BF16 (1). Largest items: `per_layer_token_embd` Q6_K [8960 x 262144] ~1.9 GB, `token_embd` Q6_K [1536 x 262144] ~0.33 GB.
- Tokenizer `gemma4`: 262144 tokens, 514906 merges, "▁" space marker, `add_bos_token=true`, BOS=2, EOS=1; chat turns use `<|turn>` / `<turn|>` (`<|turn>user\n…<turn|>\n<|turn>model\n`).

## Architecture (differs from llama in all of these)
1. Embedding scaled by sqrt(1536); output tied to `token_embd`; final logit soft-cap `30*tanh(x/30)`.
2. Per-layer attention: layer types follow `sliding_window_pattern` (4 sliding, 1 global, repeating; last layer global). Sliding: head_dim 256, window 512 (dist < 512), rope base 1e4 full rotation. Global: head_dim 512, rope base 1e6, **proportional** rope (only 25% of dims rotate: 64 frequencies, rest angle 0; matches GGUF `rope_freqs`: 1.0 x64 then 1e30).
3. RoPE is the rotate-half (NeoX) layout, not llama's adjacent pairs.
4. q-norm and k-norm (RMS with learned scale) per head, v-norm RMS **without** scale, attention scale = **1.0** (not 1/sqrt(d)). GQA 8:1.
5. **Shared KV**: the last 20 layers (15-34) do not compute K/V; they reuse the K/V of the last non-shared layer of the same type (sliding -> layer 13, global -> layer 14). The GGUF still contains their k/v weights (unused).
6. Four norms per block (pre/post attention, pre/post FFN); GELU(tanh) gated MLP; FFN width 6144 for layers 0-14, 12288 for 15-34.
7. **Per-Layer Embeddings (PLE)**: `per_layer_token_embd[token]` (scaled by sqrt(256)) plus a projection of the token embedding (`per_layer_model_proj`, scaled 1/sqrt(1536), RMS-normed per layer slice), summed and multiplied by 2^-0.5, feeds a gated residual in every block (`inp_gate`, `proj`, `post_norm`). Every block ends with `x *= layer_output_scale`.
8. Mapping GGUF -> HF: attn_norm=input_layernorm, post_attention_norm, ffn_norm=pre_feedforward_layernorm, post_ffw_norm, inp_gate=per_layer_input_gate, proj=per_layer_projection, post_norm=post_per_layer_input_norm, layer_output_scale=layer_scalar.

## Status
| Stage | State |
|---|---|
| Q4_K, Q6_K, BF16 kernels (dequant + dot) | **Done, tested**: dequantised values bit-identical to the `gguf` package, dot products within 1.8e-6 relative (`tests/test_infer.c`, `tools/testing/make_kquant_ref.py`) |
| Architecture spec | Done (above) |
| `gemma4` forward pass (new `runtime/inference/gemma4.c`) | Not started |
| gemma4 tokenizer (514k-merge BPE, "▁" handling, special tokens) | Not started |
| Logit check vs transformers (it can load this GGUF directly; bf16 ~9 GB RAM, host has 12.5 GB free) | Not started |
| UEFI run | Not started; needs QEMU `-m` >= 6 GB, FAT32 file < 4 GiB is fine (3.5 GB) |

## Risks
- RAM: the file is read whole into memory (3.5 GB) plus activations; machines need >= ~5 GB free. A 1 GiB QEMU guest is far too small.
- Speed: K-quant kernels are scalar (dequantise a 256-block then dot); expect a few tok/s on the host before AVX2 work, much less in QEMU.
- Reference semantics were taken from transformers source, not from the model card; the logit comparison is what will confirm or refute each assumption.
