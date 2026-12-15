#include "gemma4.h"
#include "../operators/quant.h"
#include "../tensor/tensor.h"
#include "../../core/memory/heap.h"
#include "../../core/lib/fmt.h"

static char g_err[96];
const char *g4_error(void) { return g_err; }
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
    if (t->type != QT_F32 || t->dims[0] != (uint64_t)n) { fail("bad norm tensor %s", name); return 0; }
    uint64_t at = info->data_offset + t->offset;
    if (at > len || (uint64_t)n * 4 > len - at) { fail("tensor outside file: %s", name); return 0; }
    float *o = heap_alloc((size_t)n * 4); if (!o) { fail("out of memory (%s)", name); return 0; }
    for (int i = 0; i < n; i++) __builtin_memcpy(&o[i], file + at + 4 * (size_t)i, 4);
    return o;
}

int g4_load(g4_t *m, const uint8_t *file, size_t len, const gguf_info_t *info, const gguf_tensor_t *ts, size_t nt, int max_ctx) {
    for (size_t i = 0; i < sizeof *m; i++) ((uint8_t *)m)[i] = 0;
    if (!streq(info->arch, "gemma4")) return fail("not a gemma4 model ('%s')", info->arch);
    m->dim = (int)gguf_get_u(info, "gemma4.embedding_length", 0); m->n_layers = (int)gguf_get_u(info, "gemma4.block_count", 0);
    m->n_heads = (int)gguf_get_u(info, "gemma4.attention.head_count", 0); m->ctx = (int)gguf_get_u(info, "gemma4.context_length", 0);
    m->ple_dim = (int)gguf_get_u(info, "gemma4.embedding_length_per_layer_input", 0); m->window = (int)gguf_get_u(info, "gemma4.attention.sliding_window", 0);
    m->first_shared = m->n_layers - (int)gguf_get_u(info, "gemma4.attention.shared_kv_layers", 0);
    m->eps = (float)gguf_get_f(info, "gemma4.attention.layer_norm_rms_epsilon", 1e-6); m->softcap = (float)gguf_get_f(info, "gemma4.final_logit_softcapping", 0);
    m->base_global = (float)gguf_get_f(info, "gemma4.rope.freq_base", 1e6); m->base_swa = (float)gguf_get_f(info, "gemma4.rope.freq_base_swa", 1e4);
    int hd_g = (int)gguf_get_u(info, "gemma4.attention.key_length", 0), hd_s = (int)gguf_get_u(info, "gemma4.attention.key_length_swa", 0);
    if (m->dim <= 0 || m->n_layers <= 0 || m->n_heads <= 0 || m->ctx <= 0 || m->ple_dim <= 0 || m->window <= 0 || hd_g <= 0 || hd_s <= 0 || m->first_shared <= 0 || m->first_shared > m->n_layers)
        return fail("%s", "missing/zero gemma4 hyper-parameters");
    if (max_ctx > 0 && max_ctx < m->ctx) m->ctx = max_ctx;
    const gguf_tensor_t *te = find(ts, nt, "token_embd.weight");
    if (!te || te->n_dims != 2) return fail("%s", "missing token_embd.weight");
    m->vocab = (int)te->dims[1];
    if (bind(&m->embd, file, len, info, ts, nt, "token_embd.weight", m->vocab, m->dim)) return -1;
    int pl = m->n_layers * m->ple_dim;
    if (bind(&m->ple_embd, file, len, info, ts, nt, "per_layer_token_embd.weight", m->vocab, pl)) return -1;
    if (bind(&m->ple_proj, file, len, info, ts, nt, "per_layer_model_proj.weight", pl, m->dim)) return -1;
    if (!(m->out_norm = load_f32(file, len, info, ts, nt, "output_norm.weight", m->dim))) return -1;
    if (!(m->ple_norm = load_f32(file, len, info, ts, nt, "per_layer_proj_norm.weight", m->ple_dim))) return -1;
    m->layers = heap_calloc((size_t)m->n_layers * sizeof(g4_layer_t));
    if (!m->layers) return fail("%s", "out of memory (layers)");
    int maxhid = 0, maxq = 0;
    for (int l = 0; l < m->n_layers; l++) {
        char n[48]; g4_layer_t *L = &m->layers[l];
#define NM(s) (pk_snprintf(n, sizeof n, "blk.%d." s, l), n)
        const gguf_tensor_t *kn = find(ts, nt, NM("attn_k_norm.weight")), *gt = find(ts, nt, NM("ffn_gate.weight"));
        if (!kn || !gt || gt->n_dims != 2) return fail("%s", "missing layer tensors");
        L->hd = (int)kn->dims[0]; L->sliding = L->hd == hd_s; L->hidden = (int)gt->dims[1];
        if (L->hd != hd_s && L->hd != hd_g) return fail("%s", "unexpected head size");
        int qd = m->n_heads * L->hd; if (qd > maxq) maxq = qd; if (L->hidden > maxhid) maxhid = L->hidden;
        if (!(L->attn_norm = load_f32(file, len, info, ts, nt, NM("attn_norm.weight"), m->dim))) return -1;
        if (!(L->post_attn_norm = load_f32(file, len, info, ts, nt, NM("post_attention_norm.weight"), m->dim))) return -1;
        if (!(L->ffn_norm = load_f32(file, len, info, ts, nt, NM("ffn_norm.weight"), m->dim))) return -1;
        if (!(L->post_ffw_norm = load_f32(file, len, info, ts, nt, NM("post_ffw_norm.weight"), m->dim))) return -1;
        if (!(L->q_norm = load_f32(file, len, info, ts, nt, NM("attn_q_norm.weight"), L->hd))) return -1;
        if (!(L->post_ple_norm = load_f32(file, len, info, ts, nt, NM("post_norm.weight"), m->dim))) return -1;
        float *sc = load_f32(file, len, info, ts, nt, NM("layer_output_scale.weight"), 1); if (!sc) return -1; L->out_scale = sc[0]; heap_free(sc);
        if (bind(&L->wq, file, len, info, ts, nt, NM("attn_q.weight"), qd, m->dim)) return -1;
        if (bind(&L->wo, file, len, info, ts, nt, NM("attn_output.weight"), m->dim, qd)) return -1;
        if (bind(&L->gate, file, len, info, ts, nt, NM("ffn_gate.weight"), L->hidden, m->dim)) return -1;
        if (bind(&L->up, file, len, info, ts, nt, NM("ffn_up.weight"), L->hidden, m->dim)) return -1;
        if (bind(&L->down, file, len, info, ts, nt, NM("ffn_down.weight"), m->dim, L->hidden)) return -1;
        if (bind(&L->ple_gate, file, len, info, ts, nt, NM("inp_gate.weight"), m->ple_dim, m->dim)) return -1;
        if (bind(&L->ple_proj, file, len, info, ts, nt, NM("proj.weight"), m->dim, m->ple_dim)) return -1;
        if (l < m->first_shared) {
            if (!(L->k_norm = load_f32(file, len, info, ts, nt, NM("attn_k_norm.weight"), L->hd))) return -1;
            if (bind(&L->wk, file, len, info, ts, nt, NM("attn_k.weight"), L->hd, m->dim)) return -1;
            if (bind(&L->wv, file, len, info, ts, nt, NM("attn_v.weight"), L->hd, m->dim)) return -1;
            L->kv_src = l;
            L->kc = heap_alloc((size_t)m->ctx * (size_t)L->hd * 4); L->vc = heap_alloc((size_t)m->ctx * (size_t)L->hd * 4);
            if (!L->kc || !L->vc) return fail("%s", "out of memory (KV cache): lower context or enlarge heap");
        } else {                                   /* shares K/V of the last non-shared layer with the same attention type */
            int src = -1; for (int j = 0; j < m->first_shared; j++) if (m->layers[j].sliding == L->sliding) src = j;
            if (src < 0) return fail("%s", "no K/V source layer"); L->kv_src = src;
        }
#undef NM
    }
    int mx = m->dim > maxhid ? m->dim : maxhid; if (maxq > mx) mx = maxq;
    m->x = heap_alloc((size_t)m->dim * 4); m->xb = heap_alloc((size_t)mx * 4); m->xb2 = heap_alloc((size_t)mx * 4); m->q = heap_alloc((size_t)maxq * 4);
    m->hb = heap_alloc((size_t)maxhid * 4); m->hb2 = heap_alloc((size_t)maxhid * 4); m->att = heap_alloc((size_t)m->ctx * 4);
    m->logits = heap_alloc((size_t)m->vocab * 4); m->ple = heap_alloc((size_t)pl * 4); m->tmp = heap_alloc((size_t)pl * 4);
    if (!m->x || !m->xb || !m->xb2 || !m->q || !m->hb || !m->hb2 || !m->att || !m->logits || !m->ple || !m->tmp) return fail("%s", "out of memory (buffers)");
    return 0;
}

static void matvec(float *out, const wmat_t *w, const float *x) { quant_matvec(w->type, w->data, w->row_bytes, w->rows, (size_t)w->cols, x, out); }

static float tanh_(float x) { if (x > 20.0f) return 1.0f; if (x < -20.0f) return -1.0f; float e = pk_expf(2.0f * x); return (e - 1.0f) / (e + 1.0f); }
static float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanh_(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

static void rms_noscale(float *x, size_t n, float eps) {
    float s = 0; for (size_t i = 0; i < n; i++) s += x[i] * x[i];
    float r = 1.0f / pk_sqrtf(s / (float)n + eps); for (size_t i = 0; i < n; i++) x[i] *= r;
}
static void rms_scaled(float *x, const float *w, size_t n, float eps) {          /* in place: x * rsqrt(mean(x^2)+eps) * w */
    float s = 0; for (size_t i = 0; i < n; i++) s += x[i] * x[i];
    float r = 1.0f / pk_sqrtf(s / (float)n + eps); for (size_t i = 0; i < n; i++) x[i] = x[i] * r * w[i];
}

/* rotate-half RoPE; only the first `rot` frequencies have non-zero angle (proportional RoPE leaves the rest untouched). */
static void rope(float *v, int hd, int rot, float base, int pos) {
    int half = hd / 2; float lnb = pk_logf(base);
    for (int i = 0; i < rot; i++) {
        float f = pk_expf(-2.0f * (float)i / (float)hd * lnb), s, c; pk_sincosf((double)pos * (double)f, &s, &c);
        float a = v[i], b = v[i + half]; v[i] = a * c - b * s; v[i + half] = b * c + a * s;
    }
}

float *g4_forward(g4_t *m, int token, int pos) {
    const int D = m->dim, PD = m->ple_dim, NL = m->n_layers, NH = m->n_heads;
    if (token < 0 || token >= m->vocab || pos < 0 || pos >= m->ctx) return 0;
    quant_dequant_row(m->embd.type, m->embd.data + (size_t)token * m->embd.row_bytes, m->x, (size_t)D);
    float es = pk_sqrtf((float)D); for (int i = 0; i < D; i++) m->x[i] *= es;
    /* Per-Layer Embeddings: ple[l] = (rmsnorm(proj(x)/sqrt(D)) + token_ple * sqrt(PD)) / sqrt(2) */
    matvec(m->tmp, &m->ple_proj, m->x);
    quant_dequant_row(m->ple_embd.type, m->ple_embd.data + (size_t)token * m->ple_embd.row_bytes, m->ple, (size_t)NL * (size_t)PD);
    float ps = 1.0f / pk_sqrtf((float)D), pe = pk_sqrtf((float)PD), inv2 = 0.7071067811865476f;
    for (int l = 0; l < NL; l++) {
        float *pj = m->tmp + (size_t)l * PD, *pi = m->ple + (size_t)l * PD;
        for (int i = 0; i < PD; i++) pj[i] *= ps;
        rms_scaled(pj, m->ple_norm, (size_t)PD, m->eps);
        for (int i = 0; i < PD; i++) pi[i] = (pj[i] + pi[i] * pe) * inv2;
    }
    for (int l = 0; l < NL; l++) {
        g4_layer_t *L = &m->layers[l], *S = &m->layers[L->kv_src];
        const int HD = L->hd, rot = L->sliding ? HD / 2 : HD / 8; float base = L->sliding ? m->base_swa : m->base_global;
        for (int i = 0; i < D; i++) m->xb[i] = m->x[i];
        rms_scaled(m->xb, L->attn_norm, (size_t)D, m->eps);
        matvec(m->q, &L->wq, m->xb);
        for (int h = 0; h < NH; h++) { float *qh = m->q + h * HD; rms_scaled(qh, L->q_norm, (size_t)HD, m->eps); rope(qh, HD, rot, base, pos); }
        if (l < m->first_shared) {
            float *k = L->kc + (size_t)pos * HD, *v = L->vc + (size_t)pos * HD;
            matvec(k, &L->wk, m->xb); matvec(v, &L->wv, m->xb);
            rms_scaled(k, L->k_norm, (size_t)HD, m->eps); rope(k, HD, rot, base, pos); rms_noscale(v, (size_t)HD, m->eps);
        }
        int t0 = L->sliding && pos - m->window + 1 > 0 ? pos - m->window + 1 : 0;
        for (int h = 0; h < NH; h++) {
            float *qh = m->q + h * HD, *o = m->xb2 + h * HD;
            for (int t = t0; t <= pos; t++) m->att[t] = vec_dot(qh, S->kc + (size_t)t * HD, (size_t)HD);       /* attention scale is 1.0 */
            softmax(m->att + t0, (size_t)(pos - t0 + 1));
            for (int i = 0; i < HD; i++) o[i] = 0;
            for (int t = t0; t <= pos; t++) { float a = m->att[t]; const float *vv = S->vc + (size_t)t * HD; for (int i = 0; i < HD; i++) o[i] += a * vv[i]; }
        }
        matvec(m->xb, &L->wo, m->xb2);
        rms_scaled(m->xb, L->post_attn_norm, (size_t)D, m->eps); vec_add(m->x, m->x, m->xb, (size_t)D);
        for (int i = 0; i < D; i++) m->xb[i] = m->x[i];
        rms_scaled(m->xb, L->ffn_norm, (size_t)D, m->eps);
        matvec(m->hb, &L->gate, m->xb); matvec(m->hb2, &L->up, m->xb);
        for (int i = 0; i < L->hidden; i++) m->hb[i] = gelu_tanh(m->hb[i]) * m->hb2[i];
        matvec(m->xb, &L->down, m->hb);
        rms_scaled(m->xb, L->post_ffw_norm, (size_t)D, m->eps); vec_add(m->x, m->x, m->xb, (size_t)D);
        /* PLE residual */
        matvec(m->xb2, &L->ple_gate, m->x);
        for (int i = 0; i < PD; i++) m->xb2[i] = gelu_tanh(m->xb2[i]) * m->ple[(size_t)l * PD + i];
        matvec(m->xb, &L->ple_proj, m->xb2);
        rms_scaled(m->xb, L->post_ple_norm, (size_t)D, m->eps); vec_add(m->x, m->x, m->xb, (size_t)D);
        for (int i = 0; i < D; i++) m->x[i] *= L->out_scale;
    }
    for (int i = 0; i < D; i++) m->xb[i] = m->x[i];
    rms_scaled(m->xb, m->out_norm, (size_t)D, m->eps);
    matvec(m->logits, &m->embd, m->xb);
    if (m->softcap > 0) for (int i = 0; i < m->vocab; i++) m->logits[i] = m->softcap * tanh_(m->logits[i] / m->softcap);
    return m->logits;
}

void g4_free(g4_t *m) {
    if (m->layers) for (int l = 0; l < m->n_layers; l++) {
        g4_layer_t *L = &m->layers[l];
        heap_free(L->attn_norm); heap_free(L->post_attn_norm); heap_free(L->ffn_norm); heap_free(L->post_ffw_norm); heap_free(L->q_norm); heap_free(L->k_norm); heap_free(L->post_ple_norm);
        heap_free(L->kc); heap_free(L->vc);
    }
    heap_free(m->layers); heap_free(m->out_norm); heap_free(m->ple_norm); heap_free(m->x); heap_free(m->xb); heap_free(m->xb2); heap_free(m->q); heap_free(m->hb); heap_free(m->hb2);
    heap_free(m->att); heap_free(m->logits); heap_free(m->ple); heap_free(m->tmp);
    for (size_t i = 0; i < sizeof *m; i++) ((uint8_t *)m)[i] = 0;
}
