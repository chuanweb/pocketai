#include "chat.h"

static char lc(char c) { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c; }
static int is_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

static int put(char *out, size_t n, size_t *w, const char *s) {
    while (*s) { if (*w + 1 >= n) return -1; out[(*w)++] = *s++; }
    return 0;
}

int chat_format_turn(char *out, size_t n, const char *system, const char *user) {
    size_t w = 0; if (n == 0) return -1;
    if (system && (put(out, n, &w, "<|im_start|>system\n") || put(out, n, &w, system) || put(out, n, &w, "<|im_end|>\n"))) return -1;
    if (put(out, n, &w, "<|im_start|>user\n") || put(out, n, &w, user) || put(out, n, &w, "<|im_end|>\n<|im_start|>assistant\n")) return -1;
    out[w] = 0; return (int)w;
}

int chat_format_turn_gemma(char *out, size_t n, const char *user) {
    size_t w = 0; if (n == 0) return -1;
    if (put(out, n, &w, "<|turn>user\n") || put(out, n, &w, user) || put(out, n, &w, "<turn|>\n<|turn>model\n")) return -1;
    out[w] = 0; return (int)w;
}

const char *path_basename(const char *p) {
    const char *b = p; for (; *p; p++) if (*p == '/' || *p == '\\') b = p + 1;
    return b;
}

static int name_eq(const char *a, const char *b) { while (*a && lc(*a) == lc(*b)) { a++; b++; } return *a == *b; }

int manifest_lookup(const char *t, size_t len, const char *name, char hex[65]) {
    const char *want = path_basename(name); size_t i = 0;
    while (i < len) {
        size_t s = i; while (i < len && t[i] != '\n') i++;
        size_t e = i; if (i < len) i++;
        while (e > s && (t[e - 1] == '\r' || t[e - 1] == ' ' || t[e - 1] == '\t')) e--;
        if (e - s < 66 || t[s] == '#') continue;
        int ok = 1; for (size_t k = 0; k < 64; k++) if (!is_hex(t[s + k])) { ok = 0; break; }
        if (!ok) continue;
        size_t p = s + 64; if (t[p] != ' ' && t[p] != '\t') continue;
        while (p < e && (t[p] == ' ' || t[p] == '\t' || t[p] == '*')) p++;
        char nm[160]; size_t k = 0; while (p < e && k + 1 < sizeof nm) nm[k++] = t[p++]; nm[k] = 0;
        if (name_eq(path_basename(nm), want)) { for (size_t j = 0; j < 64; j++) hex[j] = lc(t[s + j]); hex[64] = 0; return 1; }
    }
    return 0;
}

int hex_equal(const char *a, const char *b) {
    for (int i = 0; i < 64; i++) if (!a[i] || lc(a[i]) != lc(b[i])) return 0;
    return 1;
}
