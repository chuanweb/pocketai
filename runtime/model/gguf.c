#include "gguf.h"

typedef struct { const uint8_t *b; size_t len, pos; int err; } rd_t;

static int need(rd_t *r, uint64_t n) { if (r->err) return 0; if (n > r->len - r->pos) { r->err = GGUF_E_TRUNC; return 0; } return 1; }
static uint64_t rdn(rd_t *r, int n) { if (!need(r, (uint64_t)n)) return 0; uint64_t v = 0; for (int i = n - 1; i >= 0; i--) v = (v << 8) | r->b[r->pos + (size_t)i]; r->pos += (size_t)n; return v; }
#define U32(r) ((uint32_t)rdn(r, 4))
#define U64(r) rdn(r, 8)

/* Reads a string: copies up to cap-1 bytes into dst (may be NULL), always advances past the whole string. */
static void rd_str(rd_t *r, char *dst, size_t cap) {
    uint64_t n = U64(r);
    if (!need(r, n)) return;
    if (dst && cap) { size_t c = n < cap - 1 ? (size_t)n : cap - 1; for (size_t i = 0; i < c; i++) dst[i] = (char)r->b[r->pos + i]; dst[c] = 0; }
    r->pos += (size_t)n;
}

static const uint8_t SZ[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

static void skip_value(rd_t *r, uint32_t t, int depth) {
    if (r->err) return;
    if (t > 12 || depth > 2) { r->err = GGUF_E_FORMAT; return; }
    if (t == 8) { rd_str(r, 0, 0); return; }
    if (t == 9) {
        uint32_t et = U32(r); uint64_t n = U64(r);
        if (r->err) return;
        if (et != 8 && et != 9 && et <= 12) { uint64_t tot = n * SZ[et]; if (SZ[et] && n > (UINT64_MAX / SZ[et])) { r->err = GGUF_E_FORMAT; return; } if (need(r, tot)) r->pos += (size_t)tot; return; }
        for (uint64_t i = 0; i < n && !r->err; i++) skip_value(r, et, depth + 1);
        return;
    }
    if (need(r, SZ[t])) r->pos += SZ[t];
}

static int streq(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }

int gguf_parse(const uint8_t *buf, size_t len, gguf_info_t *o, gguf_tensor_t *tensors, size_t cap) {
    rd_t r = { buf, len, 0, 0 };
    for (size_t i = 0; i < sizeof *o; i++) ((uint8_t *)o)[i] = 0;
    if (len < 4) return GGUF_E_TRUNC;
    if (!(buf[0] == 'G' && buf[1] == 'G' && buf[2] == 'U' && buf[3] == 'F')) return GGUF_E_MAGIC;
    r.pos = 4;
    o->version = U32(&r);
    if (r.err) return r.err;
    if (o->version < 2 || o->version > 3) return GGUF_E_VERSION;
    o->tensor_count = U64(&r); o->kv_count = U64(&r);
    if (r.err) return r.err;
    if (o->tensor_count > (1u << 20) || o->kv_count > (1u << 20)) return GGUF_E_LIMIT;
    o->alignment = 32;
    for (uint64_t i = 0; i < o->kv_count && !r.err; i++) {
        char key[64]; rd_str(&r, key, sizeof key);
        uint32_t t = U32(&r);
        if (r.err) break;
        if (t == 8 && streq(key, "general.architecture")) rd_str(&r, o->arch, sizeof o->arch);
        else if (t == 8 && streq(key, "general.name")) rd_str(&r, o->name, sizeof o->name);
        else if (t == 8 && streq(key, "tokenizer.ggml.model")) rd_str(&r, o->tok_model, sizeof o->tok_model);
        else if (t == 8 && streq(key, "tokenizer.ggml.pre")) rd_str(&r, o->tok_pre, sizeof o->tok_pre);
        else if (t == 4 && streq(key, "general.alignment")) { o->alignment = U32(&r); if (o->alignment == 0 || (o->alignment & (o->alignment - 1))) return GGUF_E_FORMAT; }
        else if (t == 9 && (streq(key, "tokenizer.ggml.tokens") || streq(key, "tokenizer.ggml.scores") || streq(key, "tokenizer.ggml.merges"))) {
            gguf_array_t *a = key[15] == 't' ? &o->tokens : key[15] == 's' ? &o->scores : &o->merges;
            a->elem_type = U32(&r); a->count = U64(&r); a->off = r.pos;
            if (r.err) break;
            if (a->elem_type == 8) { for (uint64_t k = 0; k < a->count && !r.err; k++) rd_str(&r, 0, 0); }
            else if (a->elem_type == 6 && a->count <= (len - r.pos) / 4) r.pos += (size_t)a->count * 4;
            else r.err = GGUF_E_FORMAT;
        }
        else if (t <= 7 || (t >= 10 && t <= 12)) {
            if (o->n_kv < GGUF_MAX_KV) {
                gguf_kv_t *k = &o->kv[o->n_kv++]; uint32_t c = 0; for (; key[c] && c < 63; c++) k->key[c] = key[c]; k->key[c] = 0; k->type = t;
                uint64_t raw = rdn(&r, SZ[t]); k->u = raw;
                if (t == 6) { union { uint32_t u; float f; } c32; c32.u = (uint32_t)raw; k->f = c32.f; }
                else if (t == 12) { union { uint64_t u; double d; } c64; c64.u = raw; k->f = c64.d; }
                else k->f = (double)(t == 1 ? (int8_t)raw : t == 3 ? (int16_t)raw : t == 5 ? (int32_t)raw : t == 11 ? (int64_t)raw : (int64_t)raw);
            } else skip_value(&r, t, 0);
        }
        else skip_value(&r, t, 0);
    }
    for (uint64_t i = 0; i < o->tensor_count && !r.err; i++) {
        gguf_tensor_t tmp, *t = (tensors && i < cap) ? &tensors[i] : &tmp;
        rd_str(&r, t->name, GGUF_NAME_MAX);
        t->n_dims = U32(&r);
        if (r.err) break;
        if (t->n_dims == 0 || t->n_dims > GGUF_MAX_DIMS) return GGUF_E_FORMAT;
        for (uint32_t d = 0; d < t->n_dims; d++) t->dims[d] = U64(&r);
        t->type = U32(&r); t->offset = U64(&r);
        if (!r.err && tensors && i < cap) o->n_tensors_stored++;
    }
    if (r.err) return r.err;
    o->data_offset = ((uint64_t)r.pos + o->alignment - 1) & ~(o->alignment - 1);
    if (o->data_offset > len) return GGUF_E_TRUNC;
    return GGUF_OK;
}

/* type id -> name, elements per block, bytes per block (ggml). */
static const struct { const char *n; uint32_t blk, bytes; } TY[] = {
    {"F32",1,4},{"F16",1,2},{"Q4_0",32,18},{"Q4_1",32,20},{0,0,0},{0,0,0},{"Q5_0",32,22},{"Q5_1",32,24},{"Q8_0",32,34},{"Q8_1",32,40},
    {"Q2_K",256,84},{"Q3_K",256,110},{"Q4_K",256,144},{"Q5_K",256,176},{"Q6_K",256,210},{"Q8_K",256,292} };

const char *gguf_type_name(uint32_t t) { if (t == 30) return "BF16"; return (t < 16 && TY[t].n) ? TY[t].n : "?"; }

uint64_t gguf_tensor_bytes(const gguf_tensor_t *t) {
    uint64_t n = 1; for (uint32_t d = 0; d < t->n_dims; d++) { if (t->dims[d] && n > UINT64_MAX / t->dims[d]) return 0; n *= t->dims[d]; }
    if (t->type == 30) return n * 2;
    if (t->type >= 16 || !TY[t->type].n) return 0;
    if (n % TY[t->type].blk) return 0;
    return n / TY[t->type].blk * TY[t->type].bytes;
}

const char *gguf_strerror(int e) {
    switch (e) { case GGUF_OK: return "ok"; case GGUF_E_MAGIC: return "bad magic (not GGUF)"; case GGUF_E_VERSION: return "unsupported version";
                 case GGUF_E_TRUNC: return "truncated file"; case GGUF_E_FORMAT: return "malformed data"; case GGUF_E_LIMIT: return "count limit exceeded"; }
    return "error";
}

static const gguf_kv_t *find_kv(const gguf_info_t *i, const char *key) {
    for (uint32_t k = 0; k < i->n_kv; k++) if (streq(i->kv[k].key, key)) return &i->kv[k];
    return 0;
}
uint64_t gguf_get_u(const gguf_info_t *i, const char *key, uint64_t def) { const gguf_kv_t *k = find_kv(i, key); return (k && k->type != 6 && k->type != 12) ? k->u : def; }
double gguf_get_f(const gguf_info_t *i, const char *key, double def) { const gguf_kv_t *k = find_kv(i, key); return k ? k->f : def; }
