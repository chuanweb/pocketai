#include "llama.h"
#include "../operators/quant.h"
#include "../tensor/tensor.h"
#include "../../core/memory/heap.h"
#include "../../core/lib/fmt.h"

static char g_err[96];
const char *llama_error(void) { return g_err; }
static int fail(const char *fmt, const char *a) { pk_snprintf(g_err, sizeof g_err, fmt, a); return -1; }

static int streq(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }

static const gguf_tensor_t *find(const gguf_tensor_t *t, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++) if (streq(t[i].name, name)) return &t[i];
    return 0;
}

static int bind(wmat_t *w, const uint8_t *file, size_t len, const gguf_info_t *info, const gguf_tensor_t *ts, size_t nt, const char *name, int rows, int cols) {
    const gguf_tensor_t *t = find(ts, nt, name);
    if (!t) return fail("missing tensor %s", name);
    if (t->n_dims != 2 || t->dims[0] != (uint64_t)cols || t->dims[1] != (uint64_t)rows) return fail("bad shape: %s", name);
    if (!quant_supported(t->type)) return fail("unsupported quant type in %s", name);
    size_t rb = quant_row_bytes(t->type, (size_t)cols);
    if (!rb) return fail("row not block-aligned: %s", name);
    uint64_t at = info->data_offset + t->offset, nb = (uint64_t)rb * (uint64_t)rows;
    if (at > len || nb > len - at) return fail("tensor outside file: %s", name);
    w->data = file + at; w->type = t->type; w->rows = rows; w->cols = cols; w->row_bytes = rb;
    return 0;
}

static float *load_f32(const uint8_t *file, size_t len, const gguf_info_t *info, const gguf_tensor_t *ts, size_t nt, const char *name, int n) {
    const gguf_tensor_t *t = find(ts, nt, name);
    if (!t) { fail("missing tensor %s", name); return 0; }
    if (t->type != QT_F32 || t->n_dims != 1 || t->dims[0] != (uint64_t)n) { fail("bad norm tensor %s", name); return 0; }
    uint64_t at = info->data_offset + t->offset;
    if (at > len || (uint64_t)n * 4 > len - at) { fail("tensor outside file: %s", name); return 0; }
    float *o = heap_alloc((size_t)n * 4); if (!o) { fail("out of memory (%s)", name); return 0; }
    for (int i = 0; i < n; i++) __builtin_memcpy(&o[i], file + at + 4 * (size_t)i, 4);
    return o;
}

size_t llama_mem_estimate(const gguf_info_t *info, int max_ctx) {
    uint64_t dim = gguf_get_u(info, "llama.embedding_length", 0), nl = gguf_get_u(info, "llama.block_count", 0);
    uint64_t nh = gguf_get_u(info, "llama.attention.head_count", 1), nkv = gguf_get_u(info, "llama.attention.head_count_kv", nh);
    uint64_t ctx = gguf_get_u(info, "llama.context_length", 0); if (max_ctx > 0 && (uint64_t)max_ctx < ctx) ctx = (uint64_t)max_ctx;
    uint64_t kvd = dim / nh * nkv;
    return (size_t)(2 * nl * ctx * kvd * 4 + 1024 * 1024 + dim * 64);
}

int llama_load(llama_t *m, const uint8_t *file, size_t len, const gguf_info_t *info, const gguf_tensor_t *ts, size_t nt, int max_ctx) {
    for (size_t i = 0; i < sizeof *m; i++) ((uint8_t *)m)[i] = 0;
    if (!streq(info->arch, "llama")) return fail("unsupported architecture '%s' (only llama)", info->arch);
    m->dim = (int)gguf_get_u(info, "llama.embedding_length", 0); m->hidden = (int)gguf_get_u(info, "llama.feed_forward_length", 0);
    m->n_layers = (int)gguf_get_u(info, "llama.block_count", 0); m->n_heads = (int)gguf_get_u(info, "llama.attention.head_count", 0);
    m->n_kv_heads = (int)gguf_get_u(info, "llama.attention.head_count_kv", (uint64_t)m->n_heads);
    m->ctx = (int)gguf_get_u(info, "llama.context_length", 0);
    m->eps = (float)gguf_get_f(info, "llama.attention.layer_norm_rms_epsilon", 1e-5); m->rope_base = (float)gguf_get_f(info, "llama.rope.freq_base", 10000.0);
    if (m->dim <= 0 || m->hidden <= 0 || m->n_layers <= 0 || m->n_heads <= 0 || m->n_kv_heads <= 0 || m->ctx <= 0) return fail("%s", "missing/zero hyper-parameters");
    if (m->dim % m->n_heads || m->n_heads % m->n_kv_heads) return fail("%s", "inconsistent head configuration");
    if (gguf_get_u(info, "llama.rope.dimension_count", (uint64_t)(m->dim / m->n_heads)) != (uint64_t)(m->dim / m->n_heads)) return fail("%s", "partial RoPE not supported");
    if (max_ctx > 0 && max_ctx < m->ctx) m->ctx = max_ctx;
    m->head_dim = m->dim / m->n_heads;
    if (m->head_dim % 2 || m->head_dim > 256) return fail("%s", "unsupported head_dim");
    int kvd = m->n_kv_heads * m->head_dim;
    const gguf_tensor_t *te = find(ts, nt, "token_embd.weight");
    if (!te || te->n_dims != 2) return fail("%s", "missing token_embd.weight");
    m->vocab = (int)te->dims[1];
    if (bind(&m->embd, file, len, info, ts, nt, "token_embd.weight", m->vocab, m->dim)) return -1;
    if (find(ts, nt, "output.weight")) { if (bind(&m->out, file, len, info, ts, nt, "output.weight", m->vocab, m->dim)) return -1; }
    else { m->out = m->embd; m->tied = 1; }
    if (!(m->out_norm = load_f32(file, len, info, ts, nt, "output_norm.weight", m->dim))) return -1;
    m->layers = heap_calloc((size_t)m->n_layers * sizeof(llama_layer_t));
    if (!m->layers) return fail("%s", "out of memory (layers)");
    for (int l = 0; l < m->n_layers; l++) {
        char n[48]; llama_layer_t *L = &m->layers[l];
#define NM(s) (pk_snprintf(n, sizeof n, "blk.%d." s, l), n)
        if (!(L->attn_norm = load_f32(file, len, info, ts, nt, NM("attn_norm.weight"), m->dim))) return -1;
        if (!(L->ffn_norm = load_f32(file, len, info, ts, nt, NM("ffn_norm.weight"), m->dim))) return -1;
        if (bind(&L->wq, file, len, info, ts, nt, NM("attn_q.weight"), m->dim, m->dim)) return -1;
        if (bind(&L->wk, file, len, info, ts, nt, NM("attn_k.weight"), kvd, m->dim)) return -1;
        if (bind(&L->wv, file, len, info, ts, nt, NM("attn_v.weight"), kvd, m->dim)) return -1;
        if (bind(&L->wo, file, len, info, ts, nt, NM("attn_output.weight"), m->dim, m->dim)) return -1;
        if (bind(&L->gate, file, len, info, ts, nt, NM("ffn_gate.weight"), m->hidden, m->dim)) return -1;
        if (bind(&L->up, file, len, info, ts, nt, NM("ffn_up.weight"), m->hidden, m->dim)) return -1;
        if (bind(&L->down, file, len, info, ts, nt, NM("ffn_down.weight"), m->dim, m->hidden)) return -1;
#undef NM
    }
    size_t kvn = (size_t)m->n_layers * (size_t)m->ctx * (size_t)kvd;
    m->kc = heap_alloc(kvn * 4); m->vc = heap_alloc(kvn * 4);
    int mx = m->dim > m->hidden ? m->dim : m->hidden;
    m->x = heap_alloc((size_t)mx * 4); m->xb = heap_alloc((size_t)mx * 4); m->xb2 = heap_alloc((size_t)mx * 4); m->q = heap_alloc((size_t)m->dim * 4);
    m->hb = heap_alloc((size_t)m->hidden * 4); m->hb2 = heap_alloc((size_t)m->hidden * 4);
    m->att = heap_alloc((size_t)m->n_heads * (size_t)m->ctx * 4); m->logits = heap_alloc((size_t)m->vocab * 4);
    if (!m->kc || !m->vc || !m->x || !m->xb || !m->xb2 || !m->q || !m->hb || !m->hb2 || !m->att || !m->logits) return fail("%s", "out of memory (KV cache / buffers): lower context or enlarge heap");
    return 0;
}

static void matvec(float *out, const wmat_t *w, const float *x) {
    quant_matvec(w->type, w->data, w->row_bytes, w->rows, (size_t)w->cols, x, out);
}

float *llama_forward(llama_t *m, int token, int pos) {
    const int D = m->dim, HD = m->head_dim, NH = m->n_heads, NKV = m->n_kv_heads, KVD = NKV * HD, group = NH / NKV;
    if (token < 0 || token >= m->vocab || pos < 0 || pos >= m->ctx) return 0;
    quant_dequant_row(m->embd.type, m->embd.data + (size_t)token * m->embd.row_bytes, m->x, (size_t)D);
    float inv_sqrt = 1.0f / pk_sqrtf((float)HD);
    float rcos[128], rsin[128]; float lnb = pk_logf(m->rope_base);          /* HD/2 <= 128 enforced at load */
    for (int i = 0; i < HD / 2; i++) { float freq = pk_expf(-2.0f * (float)i / (float)HD * lnb); pk_sincosf((double)pos * (double)freq, &rsin[i], &rcos[i]); }
    for (int l = 0; l < m->n_layers; l++) {
        llama_layer_t *L = &m->layers[l];
        float *kcache = m->kc + ((size_t)l * (size_t)m->ctx) * (size_t)KVD, *vcache = m->vc + ((size_t)l * (size_t)m->ctx) * (size_t)KVD;
        float *k = kcache + (size_t)pos * (size_t)KVD, *v = vcache + (size_t)pos * (size_t)KVD;
        rmsnorm(m->xb, m->x, L->attn_norm, (size_t)D, m->eps);
        matvec(m->q, &L->wq, m->xb); matvec(k, &L->wk, m->xb); matvec(v, &L->wv, m->xb);
        for (int h = 0; h < NH + NKV; h++) {                       /* RoPE on q heads then k heads (sin/cos table shared) */
            float *vec = h < NH ? m->q + h * HD : k + (h - NH) * HD;
            for (int i = 0; i < HD / 2; i++) {
                float a = vec[2 * i], b = vec[2 * i + 1]; vec[2 * i] = a * rcos[i] - b * rsin[i]; vec[2 * i + 1] = a * rsin[i] + b * rcos[i];
            }
        }
        for (int h = 0; h < NH; h++) {
            float *qh = m->q + h * HD, *at = m->att + (size_t)h * (size_t)m->ctx; int kvh = h / group;
            for (int t = 0; t <= pos; t++) at[t] = vec_dot(qh, kcache + (size_t)t * (size_t)KVD + kvh * HD, (size_t)HD) * inv_sqrt;
            softmax(at, (size_t)pos + 1);
            float *o = m->xb + h * HD; for (int i = 0; i < HD; i++) o[i] = 0;
            for (int t = 0; t <= pos; t++) { float a = at[t]; const float *vv = vcache + (size_t)t * (size_t)KVD + kvh * HD; for (int i = 0; i < HD; i++) o[i] += a * vv[i]; }
        }
        matvec(m->xb2, &L->wo, m->xb); vec_add(m->x, m->x, m->xb2, (size_t)D);
        rmsnorm(m->xb, m->x, L->ffn_norm, (size_t)D, m->eps);
        matvec(m->hb, &L->gate, m->xb); matvec(m->hb2, &L->up, m->xb);
        silu(m->hb, (size_t)m->hidden); for (int i = 0; i < m->hidden; i++) m->hb[i] *= m->hb2[i];
        matvec(m->xb2, &L->down, m->hb); vec_add(m->x, m->x, m->xb2, (size_t)D);
    }
    rmsnorm(m->xb, m->x, m->out_norm, (size_t)D, m->eps);
    matvec(m->logits, &m->out, m->xb);
    return m->logits;
}

void llama_free(llama_t *m) {
    if (m->layers) for (int l = 0; l < m->n_layers; l++) { heap_free(m->layers[l].attn_norm); heap_free(m->layers[l].ffn_norm); }
    heap_free(m->layers); heap_free(m->out_norm); heap_free(m->kc); heap_free(m->vc); heap_free(m->x); heap_free(m->xb); heap_free(m->xb2);
    heap_free(m->q); heap_free(m->hb); heap_free(m->hb2); heap_free(m->att); heap_free(m->logits);
    for (size_t i = 0; i < sizeof *m; i++) ((uint8_t *)m)[i] = 0;
}
