#include "tokenizer.h"
#include "../../core/memory/heap.h"

static uint32_t hash(const uint8_t *s, uint32_t n) { uint32_t h = 2166136261u; while (n--) { h ^= *s++; h *= 16777619u; } return h; }
static int streq(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }

/* Reads `count` length-prefixed strings starting at file offset `off` into freshly allocated arrays + hash table. */
static int build_table(const uint8_t *file, size_t len, uint64_t off, uint32_t count, const uint8_t ***str, uint32_t **slen, int32_t **table, uint32_t *tsize, uint32_t *maxl) {
    *str = heap_alloc(count * sizeof **str); *slen = heap_alloc(count * 4);
    uint32_t ts = 1; while (ts < count * 2) ts <<= 1;
    *table = heap_alloc(ts * 4); *tsize = ts;
    if (!*str || !*slen || !*table) return -1;
    for (uint32_t i = 0; i < ts; i++) (*table)[i] = -1;
    size_t pos = (size_t)off; *maxl = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (pos + 8 > len) return -1;
        uint64_t l = 0; for (int b = 7; b >= 0; b--) l = (l << 8) | file[pos + (size_t)b];
        pos += 8; if (l > len - pos || l > 1024) return -1;
        (*str)[i] = file + pos; (*slen)[i] = (uint32_t)l; pos += (size_t)l; if (l > *maxl) *maxl = (uint32_t)l;
        if (!l) continue;
        uint32_t h = hash((*str)[i], (uint32_t)l) & (ts - 1); int dup = 0;
        while ((*table)[h] >= 0) { int j = (*table)[h]; if ((*slen)[j] == l) { uint32_t k = 0; while (k < l && (*str)[j][k] == (*str)[i][k]) k++; if (k == l) { dup = 1; break; } } h = (h + 1) & (ts - 1); }
        if (!dup) (*table)[h] = (int32_t)i;
    }
    return 0;
}

static int find_in(const uint8_t *const *str, const uint32_t *slen, const int32_t *table, uint32_t tsize, const uint8_t *s, uint32_t n) {
    uint32_t h = hash(s, n) & (tsize - 1);
    while (table[h] >= 0) { int j = table[h]; if (slen[j] == n) { uint32_t k = 0; while (k < n && str[j][k] == s[k]) k++; if (k == n) return j; } h = (h + 1) & (tsize - 1); }
    return -1;
}

void tok_free(tokenizer_t *t) {
    heap_free(t->str); heap_free(t->len); heap_free(t->table); heap_free(t->mstr); heap_free(t->mlen); heap_free(t->mtable);
    t->str = 0; t->len = 0; t->table = 0; t->mstr = 0; t->mlen = 0; t->mtable = 0;
}

int tok_init(tokenizer_t *t, const uint8_t *file, size_t len, const gguf_info_t *info) {
    for (size_t i = 0; i < sizeof *t; i++) ((uint8_t *)t)[i] = 0;
    if (!info->tokens.count || info->tokens.elem_type != 8 || info->tokens.count > (1u << 22)) return -1;
    t->n = (uint32_t)info->tokens.count; t->bos = (int)gguf_get_u(info, "tokenizer.ggml.bos_token_id", (uint64_t)-1); t->eos = (int)gguf_get_u(info, "tokenizer.ggml.eos_token_id", (uint64_t)-1);
    t->bpe = streq(info->tok_model, "gpt2") && info->merges.count > 0 && info->merges.elem_type == 8 && info->merges.count <= (1u << 22);
    t->spm = streq(info->tok_model, "gemma4") && info->merges.count > 0 && info->merges.elem_type == 8 && info->merges.count <= (1u << 22);
    t->add_bos = (int)gguf_get_u(info, "tokenizer.ggml.add_bos_token", t->bpe ? 0 : 1);
    if (build_table(file, len, info->tokens.off, t->n, &t->str, &t->len, &t->table, &t->table_size, &t->max_len)) { tok_free(t); return -1; }
    if (t->bpe || t->spm) {
        uint32_t ml; t->n_merges = (uint32_t)info->merges.count;
        if (build_table(file, len, info->merges.off, t->n_merges, &t->mstr, &t->mlen, &t->mtable, &t->mtable_size, &ml)) { tok_free(t); return -1; }
        if (t->bpe) {
        for (int i = 0; i < 340; i++) t->cp2byte[i] = -1;                    /* GPT-2 bytes_to_unicode */
        int n = 0;
        for (int b = 0; b < 256; b++) {
            int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            int cp = printable ? b : 256 + n++;
            t->byte2cp[b] = (uint16_t)cp; t->cp2byte[cp] = (int16_t)b;
        }
        }
    }
    return 0;
}

int tok_lookup(const tokenizer_t *t, const char *s, size_t n) { return n ? find_in(t->str, t->len, t->table, t->table_size, (const uint8_t *)s, (uint32_t)n) : -1; }

/* ---------- greedy longest-match (toy vocab) ---------- */
static int encode_greedy(const tokenizer_t *t, const uint8_t *s, size_t n, int *out, int cap, int cnt) {
    size_t i = 0;
    while (i < n) {
        uint32_t l = t->max_len < n - i ? t->max_len : (uint32_t)(n - i); int id = -1;
        for (; l >= 1; l--) { id = find_in(t->str, t->len, t->table, t->table_size, s + i, l); if (id >= 0) break; }
        if (id < 0) {
            static const char hx[] = "0123456789ABCDEF"; uint8_t b = s[i]; uint8_t nm[6] = { '<', '0', 'x', (uint8_t)hx[b >> 4], (uint8_t)hx[b & 15], '>' };
            id = find_in(t->str, t->len, t->table, t->table_size, nm, 6); l = 1; if (id < 0) return -1;
        }
        if (cnt >= cap) return -1;
        out[cnt++] = id; i += l;
    }
    return cnt;
}

/* ---------- byte-level BPE ---------- */
typedef struct { const tokenizer_t *t; int *out; int cap, cnt, err; } enc_t;

static void emit_piece(enc_t *e, const uint8_t *p, size_t n) {
    if (e->err || n == 0) return;
    const tokenizer_t *t = e->t;
    uint8_t *buf = heap_alloc(n * 2 + 1); size_t *st = heap_alloc((n + 1) * sizeof *st), *sl = heap_alloc((n + 1) * sizeof *sl); uint8_t *key = heap_alloc(n * 4 + 2);
    if (!buf || !st || !sl || !key) { e->err = 1; goto out; }
    size_t bl = 0, m = 0;
    for (size_t i = 0; i < n; i++) {                                 /* map bytes to GPT-2 unicode (UTF-8) */
        uint16_t cp = t->byte2cp[p[i]]; st[m] = bl;
        if (cp < 0x80) buf[bl++] = (uint8_t)cp; else { buf[bl++] = (uint8_t)(0xC0 | (cp >> 6)); buf[bl++] = (uint8_t)(0x80 | (cp & 0x3F)); }
        sl[m] = bl - st[m]; m++;
    }
    for (;;) {
        int best = -1; size_t bi = 0;
        for (size_t i = 0; i + 1 < m; i++) {
            size_t k = 0; for (size_t q = 0; q < sl[i]; q++) key[k++] = buf[st[i] + q];
            key[k++] = ' '; for (size_t q = 0; q < sl[i + 1]; q++) key[k++] = buf[st[i + 1] + q];
            int r = find_in(t->mstr, t->mlen, t->mtable, t->mtable_size, key, (uint32_t)k);
            if (r >= 0 && (best < 0 || r < best)) { best = r; bi = i; }
        }
        if (best < 0) break;
        sl[bi] += sl[bi + 1]; for (size_t i = bi + 1; i + 1 < m; i++) { st[i] = st[i + 1]; sl[i] = sl[i + 1]; } m--;
    }
    for (size_t i = 0; i < m && !e->err; i++) {
        int id = find_in(t->str, t->len, t->table, t->table_size, buf + st[i], (uint32_t)sl[i]);
        if (id < 0 || e->cnt >= e->cap) { e->err = 1; break; }
        e->out[e->cnt++] = id;
    }
out:
    heap_free(buf); heap_free(st); heap_free(sl); heap_free(key);
}

static int is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static int is_space(uint8_t c) { return c == ' ' || (c >= 9 && c <= 13); }
static int is_letter(uint8_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; }

static void pretokenize(enc_t *e, const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i < n && !e->err) {
        if (is_digit(s[i])) { emit_piece(e, s + i, 1); i++; continue; }
        size_t end = i; while (end < n && !is_digit(s[end])) end++;
        while (i < end && !e->err) {
            if (s[i] == '\'' && i + 1 < end) {                                      /* contractions */
                size_t k = 0; uint8_t c = s[i + 1];
                if (c == 's' || c == 't' || c == 'm' || c == 'd') k = 2;
                else if (i + 2 < end && ((c == 'r' && s[i + 2] == 'e') || (c == 'v' && s[i + 2] == 'e') || (c == 'l' && s[i + 2] == 'l'))) k = 3;
                if (k) { emit_piece(e, s + i, k); i += k; continue; }
            }
            size_t j = (s[i] == ' ' && i + 1 < end) ? i + 1 : i, k;
            if (is_letter(s[j])) { k = j; while (k < end && is_letter(s[k])) k++; emit_piece(e, s + i, k - i); i = k; continue; }
            if (!is_space(s[j])) { k = j; while (k < end && !is_space(s[k]) && !is_letter(s[k])) k++; emit_piece(e, s + i, k - i); i = k; continue; }
            k = i; while (k < end && is_space(s[k])) k++;
            if (k < end && k - i > 1) k--;                                          /* \s+(?!\S) leaves the last space for the next piece */
            emit_piece(e, s + i, k - i); i = k;
        }
    }
}

static int encode_bpe(const tokenizer_t *t, const uint8_t *s, size_t n, int *out, int cap, int cnt) {
    enc_t e = { t, out, cap, cnt, 0 }; size_t seg = 0, i = 0;
    while (i < n) {
        if (s[i] == '<' && i + 1 < n && s[i + 1] == '|') {                           /* special tokens like <|im_start|> */
            size_t k = i + 2; while (k + 1 < n && k - i < 40 && !(s[k] == '|' && s[k + 1] == '>')) k++;
            if (k + 1 < n && s[k] == '|' && s[k + 1] == '>') {
                int id = find_in(t->str, t->len, t->table, t->table_size, s + i, (uint32_t)(k + 2 - i));
                if (id >= 0) {
                    pretokenize(&e, s + seg, i - seg);
                    if (e.err || e.cnt >= e.cap) return -1;
                    e.out[e.cnt++] = id; i = k + 2; seg = i; continue;
                }
            }
        }
        i++;
    }
    pretokenize(&e, s + seg, n - seg);
    return e.err ? -1 : e.cnt;
}


/* ---------- gemma4-style BPE: text with ' ' -> U+2581, UTF-8 characters merged by rank, unknown pieces -> <0xXX> ---------- */
static void emit_spm(enc_t *e, const uint8_t *p, size_t n) {
    if (e->err || n == 0) return;
    const tokenizer_t *t = e->t;
    uint8_t *buf = heap_alloc(n * 3 + 1); size_t *st = heap_alloc((n + 1) * sizeof *st), *sl = heap_alloc((n + 1) * sizeof *sl); uint8_t *key = heap_alloc(n * 6 + 2);
    if (!buf || !st || !sl || !key) { e->err = 1; goto out; }
    size_t bl = 0, m = 0;
    for (size_t i = 0; i < n;) {
        if (p[i] == ' ') { st[m] = bl; buf[bl++] = 0xE2; buf[bl++] = 0x96; buf[bl++] = 0x81; sl[m++] = 3; i++; continue; }
        size_t cl = p[i] >= 0xF0 ? 4 : p[i] >= 0xE0 ? 3 : p[i] >= 0xC0 ? 2 : 1; if (cl > n - i) cl = n - i;
        st[m] = bl; for (size_t q = 0; q < cl; q++) buf[bl++] = p[i + q]; sl[m++] = cl; i += cl;
    }
    for (;;) {
        int best = -1; size_t bi = 0;
        for (size_t i = 0; i + 1 < m; i++) {
            size_t k = 0; for (size_t q = 0; q < sl[i]; q++) key[k++] = buf[st[i] + q];
            key[k++] = ' '; for (size_t q = 0; q < sl[i + 1]; q++) key[k++] = buf[st[i + 1] + q];
            int r = find_in(t->mstr, t->mlen, t->mtable, t->mtable_size, key, (uint32_t)k);
            if (r >= 0 && (best < 0 || r < best)) { best = r; bi = i; }
        }
        if (best < 0) break;
        sl[bi] += sl[bi + 1]; for (size_t i = bi + 1; i + 1 < m; i++) { st[i] = st[i + 1]; sl[i] = sl[i + 1]; } m--;
    }
    for (size_t i = 0; i < m && !e->err; i++) {
        int id = find_in(t->str, t->len, t->table, t->table_size, buf + st[i], (uint32_t)sl[i]);
        if (id >= 0) { if (e->cnt >= e->cap) { e->err = 1; break; } e->out[e->cnt++] = id; continue; }
        for (size_t q = 0; q < sl[i]; q++) {                                  /* byte fallback */
            static const char hx[] = "0123456789ABCDEF"; uint8_t b = buf[st[i] + q];
            uint8_t nm[6] = { '<', '0', 'x', (uint8_t)hx[b >> 4], (uint8_t)hx[b & 15], '>' };
            int bid = find_in(t->str, t->len, t->table, t->table_size, nm, 6);
            if (bid < 0 || e->cnt >= e->cap) { e->err = 1; break; }
            e->out[e->cnt++] = bid;
        }
    }
out:
    heap_free(buf); heap_free(st); heap_free(sl); heap_free(key);
}

/* control tokens written in the text: <bos> <eos> <pad> <unk> <mask> and anything shaped <|...> / <...|> (e.g. <|turn>, <turn|>) */
static int spm_special_len(const tokenizer_t *t, const uint8_t *s, size_t n, int *id) {
    if (s[0] != '<') return 0;
    size_t k = 1; while (k < n && k < 40 && s[k] != '>' && s[k] != ' ' && s[k] != '\n' && s[k] != '<') k++;
    if (k >= n || s[k] != '>') return 0;
    size_t L = k + 1; int ok = 0;
    if (s[1] == '|' || s[k - 1] == '|') ok = 1;
    else if (L == 5 && s[1] == 'b' && s[2] == 'o' && s[3] == 's') ok = 1;
    else if (L == 5 && s[1] == 'e' && s[2] == 'o' && s[3] == 's') ok = 1;
    else if (L == 5 && s[1] == 'p' && s[2] == 'a' && s[3] == 'd') ok = 1;
    else if (L == 5 && s[1] == 'u' && s[2] == 'n' && s[3] == 'k') ok = 1;
    else if (L == 6 && s[1] == 'm' && s[2] == 'a' && s[3] == 's' && s[4] == 'k') ok = 1;
    if (!ok) return 0;
    *id = find_in(t->str, t->len, t->table, t->table_size, s, (uint32_t)L);
    return *id >= 0 ? (int)L : 0;
}

static int encode_spm(const tokenizer_t *t, const uint8_t *s, size_t n, int *out, int cap, int cnt) {
    enc_t e = { t, out, cap, cnt, 0 }; size_t seg = 0, i = 0;
    while (i < n) {
        int id, L = spm_special_len(t, s + i, n - i, &id);
        if (L) {
            emit_spm(&e, s + seg, i - seg);
            if (e.err || e.cnt >= e.cap) return -1;
            e.out[e.cnt++] = id; i += (size_t)L; seg = i; continue;
        }
        i++;
    }
    emit_spm(&e, s + seg, n - seg);
    return e.err ? -1 : e.cnt;
}

int tok_encode(const tokenizer_t *t, const char *text, size_t n, int *out, int cap) {
    if (t->spm) return encode_spm(t, (const uint8_t *)text, n, out, cap, 0);
    return t->bpe ? encode_bpe(t, (const uint8_t *)text, n, out, cap, 0) : encode_greedy(t, (const uint8_t *)text, n, out, cap, 0);
}

int tok_decode(const tokenizer_t *t, int id, char *out, int cap) {
    if (id < 0 || (uint32_t)id >= t->n || cap < 1) return 0;
    const uint8_t *s = t->str[id]; uint32_t l = t->len[id]; int n = 0;
    if (t->bpe) {
        for (uint32_t i = 0; i < l && n < cap - 1;) {
            uint32_t cp = s[i];
            if (cp >= 0xC0 && i + 1 < l) { cp = ((cp & 0x1F) << 6) | (s[i + 1] & 0x3F); i += 2; } else i++;
            if (cp < 340 && t->cp2byte[cp] >= 0) out[n++] = (char)t->cp2byte[cp];
        }
    } else if (l == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
        int hi = s[3] <= '9' ? s[3] - '0' : s[3] - 'A' + 10, lo = s[4] <= '9' ? s[4] - '0' : s[4] - 'A' + 10;
        out[n++] = (char)(hi * 16 + lo);
    } else for (uint32_t i = 0; i < l && n < cap - 1; i++) {
        if (l - i >= 3 && s[i] == 0xE2 && s[i + 1] == 0x96 && s[i + 2] == 0x81) { out[n++] = ' '; i += 2; }
        else out[n++] = (char)s[i];
    }
    if (n < cap) out[n] = 0;
    return n;
}
