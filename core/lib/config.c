#include "config.h"

static char lower(char c) { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c; }
static int keq(const char *a, const char *b) { while (*a && lower(*a) == lower(*b)) { a++; b++; } return *a == *b; }
static int is_ws(char c) { return c == ' ' || c == '\t' || c == '\r'; }

void config_parse(config_t *c, const char *t, size_t n) {
    c->n = 0; c->dropped = 0;
    size_t i = 0;
    while (i < n) {
        size_t s = i; while (i < n && t[i] != '\n') i++;
        size_t e = i; if (i < n) i++;
        while (s < e && is_ws(t[s])) s++;
        while (e > s && is_ws(t[e - 1])) e--;
        if (s >= e || t[s] == '#') continue;
        size_t eq = s; while (eq < e && t[eq] != '=') eq++;
        if (eq >= e) continue;
        size_t ke = eq; while (ke > s && is_ws(t[ke - 1])) ke--;
        size_t vs = eq + 1; while (vs < e && is_ws(t[vs])) vs++;
        for (size_t j = vs; j < e; j++) if (j > s && t[j] == '#' && is_ws(t[j - 1])) { e = j; break; }   /* inline comment: whitespace then '#' */
        while (e > vs && is_ws(t[e - 1])) e--;
        if (ke == s || ke - s >= sizeof c->e[0].key) { c->dropped++; continue; }
        char key[32]; size_t k = 0; for (size_t j = s; j < ke; j++) key[k++] = lower(t[j]); key[k] = 0;
        cfg_entry_t *slot = 0;
        for (int j = 0; j < c->n; j++) if (keq(c->e[j].key, key)) slot = &c->e[j];
        if (!slot) { if (c->n >= CFG_MAX) { c->dropped++; continue; } slot = &c->e[c->n++]; for (size_t j = 0; j <= k; j++) slot->key[j] = key[j]; }
        size_t v = 0; for (size_t j = vs; j < e && v + 1 < sizeof slot->val; j++) slot->val[v++] = t[j]; slot->val[v] = 0;
    }
}

const char *config_get(const config_t *c, const char *key, const char *def) {
    for (int i = 0; i < c->n; i++) if (keq(c->e[i].key, key)) return c->e[i].val;
    return def;
}

long config_get_int(const config_t *c, const char *key, long def, long lo, long hi) {
    const char *v = config_get(c, key, 0); if (!v || !*v) return def;
    long r = 0; int neg = 0; const char *p = v; if (*p == '-') { neg = 1; p++; }
    if (!*p) return def;
    for (; *p; p++) { if (*p < '0' || *p > '9') return def; r = r * 10 + (*p - '0'); if (r > 1000000000L) return def; }
    if (neg) r = -r;
    return r < lo ? lo : r > hi ? hi : r;
}
