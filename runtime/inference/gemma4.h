/* PocketAI runtime: Gemma 4 (text decoder) - per-layer head sizes, sliding/global attention with shared KV layers,
 * QK/V norms, proportional RoPE, Per-Layer Embeddings, logit soft-cap. Single sequence, f32 KV cache.
 * Weights are used in place from the GGUF file image (Q4_K / Q6_K / BF16 / F32). */
#ifndef POCKETAI_GEMMA4_H
#define POCKETAI_GEMMA4_H
#include "llama.h"          /* wmat_t, gguf types */

typedef struct {
    int sliding, hd, hidden, kv_src;                         /* kv_src: layer whose K/V cache this layer reads */
    float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm, *q_norm, *k_norm, *post_ple_norm;
    float out_scale;
    wmat_t wq, wk, wv, wo, gate, up, down, ple_gate, ple_proj;
    float *kc, *vc;                                           /* [ctx][hd] (NULL for layers that share) */
} g4_layer_t;

typedef struct {
    int dim, n_layers, n_heads, vocab, ctx, ple_dim, window, first_shared;
    float eps, softcap, base_global, base_swa;
    wmat_t embd, ple_embd, ple_proj;                          /* token_embd (also the output), per-layer embd, per_layer_model_proj */
    float *out_norm, *ple_norm;
    g4_layer_t *layers;
    float *x, *xb, *xb2, *q, *hb, *hb2, *att, *logits, *ple, *tmp;
} g4_t;

int  g4_load(g4_t *m, const uint8_t *file, size_t len, const gguf_info_t *info, const gguf_tensor_t *t, size_t nt, int max_ctx);
const char *g4_error(void);
float *g4_forward(g4_t *m, int token, int pos);              /* logits[vocab], valid until next call */
void g4_free(g4_t *m);
#endif
