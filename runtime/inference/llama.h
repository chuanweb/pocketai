/* PocketAI runtime: llama-architecture decoder (RMSNorm, RoPE adjacent-pair, GQA attention, SwiGLU, tied/untied output).
 * Weights are used in place from the loaded GGUF file image (F32/F16/Q8_0/Q4_0). Single-sequence, KV cache in f32. */
#ifndef POCKETAI_LLAMA_H
#define POCKETAI_LLAMA_H
#include <stdint.h>
#include <stddef.h>
#include "../model/gguf.h"

typedef struct { const uint8_t *data; uint32_t type; int rows, cols; size_t row_bytes; } wmat_t;
typedef struct { float *attn_norm, *ffn_norm; wmat_t wq, wk, wv, wo, gate, up, down; } llama_layer_t;

typedef struct {
    int dim, hidden, n_layers, n_heads, n_kv_heads, head_dim, vocab, ctx;
    float eps, rope_base;
    wmat_t embd, out;                 /* out == embd when tied */
    float *out_norm;
    llama_layer_t *layers;
    float *kc, *vc;                   /* [layer][ctx][kv_dim] */
    float *x, *xb, *xb2, *q, *hb, *hb2, *att, *logits;
    int tied;
} llama_t;

/* max_ctx caps the KV cache (0 = model context). Returns 0 or a negative error; llama_error() describes the last failure. */
int  llama_load(llama_t *m, const uint8_t *file, size_t len, const gguf_info_t *info, const gguf_tensor_t *t, size_t nt, int max_ctx);
const char *llama_error(void);
float *llama_forward(llama_t *m, int token, int pos);   /* returns logits[vocab], valid until next call */
size_t llama_mem_estimate(const gguf_info_t *info, int max_ctx);
void llama_free(llama_t *m);
#endif
