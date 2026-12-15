#include "telex.h"
#include <stdint.h>

/* rows: a, a-breve, a-circ, e, e-circ, i, o, o-circ, o-horn, u, u-horn, y; columns: none, sac, huyen, hoi, nga, nang */
static const uint16_t VT[12][6] = {
    {0x0061, 0x00E1, 0x00E0, 0x1EA3, 0x00E3, 0x1EA1},
    {0x0103, 0x1EAF, 0x1EB1, 0x1EB3, 0x1EB5, 0x1EB7},
    {0x00E2, 0x1EA5, 0x1EA7, 0x1EA9, 0x1EAB, 0x1EAD},
    {0x0065, 0x00E9, 0x00E8, 0x1EBB, 0x1EBD, 0x1EB9},
    {0x00EA, 0x1EBF, 0x1EC1, 0x1EC3, 0x1EC5, 0x1EC7},
    {0x0069, 0x00ED, 0x00EC, 0x1EC9, 0x0129, 0x1ECB},
    {0x006F, 0x00F3, 0x00F2, 0x1ECF, 0x00F5, 0x1ECD},
    {0x00F4, 0x1ED1, 0x1ED3, 0x1ED5, 0x1ED7, 0x1ED9},
    {0x01A1, 0x1EDB, 0x1EDD, 0x1EDF, 0x1EE1, 0x1EE3},
    {0x0075, 0x00FA, 0x00F9, 0x1EE7, 0x0169, 0x1EE5},
    {0x01B0, 0x1EE9, 0x1EEB, 0x1EED, 0x1EEF, 0x1EF1},
    {0x0079, 0x00FD, 0x1EF3, 0x1EF7, 0x1EF9, 0x1EF5},
};

typedef struct { char ch; uint8_t up, mod; } cell_t;     /* ch: lower-case ASCII letter; mod: 0 none, 1 circumflex, 2 breve/horn, 3 stroke (d only) */
#define MAXW 40
typedef struct { cell_t c[MAXW]; int n, tone; } word_t;  /* tone: 0 none, 1 sac, 2 huyen, 3 hoi, 4 nga, 5 nang */

static int is_vowel_ch(char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y'; }
static int is_letter(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

/* qu and gi: the u / i is part of the consonant when another vowel follows */
static int is_glide(const word_t *w, int i) {
    if (i == 0) return 0;
    char p = w->c[i - 1].ch, c = w->c[i].ch;
    if (!((p == 'q' && c == 'u') || (p == 'g' && c == 'i'))) return 0;
    return i + 1 < w->n && is_vowel_ch(w->c[i + 1].ch);
}
static int is_vowel_cell(const word_t *w, int i) { return is_vowel_ch(w->c[i].ch) && !is_glide(w, i); }

static int row_of(const cell_t *c) {
    switch (c->ch) {
    case 'a': return c->mod == 2 ? 1 : c->mod == 1 ? 2 : 0;
    case 'e': return c->mod == 1 ? 4 : 3;
    case 'i': return 5;
    case 'o': return c->mod == 1 ? 7 : c->mod == 2 ? 8 : 6;
    case 'u': return c->mod == 2 ? 10 : 9;
    default: return 11;
    }
}

/* index of the vowel that carries the tone mark, or -1 */
static int tone_target(const word_t *w) {
    int v[MAXW], m = 0, last_mod = -1;
    for (int i = 0; i < w->n; i++) if (is_vowel_cell(w, i)) { v[m++] = i; if (w->c[i].mod) last_mod = i; }
    if (!m) return -1;
    if (last_mod >= 0) return last_mod;
    if (m == 1) return v[0];
    if (m == 2) {
        if (v[1] + 1 < w->n) return v[1];                                    /* closed syllable: toan -> toan with the mark on 'a' */
        return v[0];                                                        /* open syllable, classic style: hoa -> ho+a with the mark on the first vowel, thuy -> thu+y */
    }
    return v[1];
}

static uint32_t upper_of(uint32_t cp) {
    if (cp >= 0xE0 && cp <= 0xFE) return cp - 0x20;
    if (cp >= 'a' && cp <= 'z') return cp - 32;
    if (cp == 0x1B0) return 0x1AF;
    if (cp >= 0x100 && (cp & 1)) return cp - 1;
    return cp;
}

static void put_cp(char *out, size_t cap, size_t *w, uint32_t cp) {
    unsigned char b[4]; int n;
    if (cp < 0x80) { b[0] = (unsigned char)cp; n = 1; }
    else if (cp < 0x800) { b[0] = (unsigned char)(0xC0 | (cp >> 6)); b[1] = (unsigned char)(0x80 | (cp & 0x3F)); n = 2; }
    else { b[0] = (unsigned char)(0xE0 | (cp >> 12)); b[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F)); b[2] = (unsigned char)(0x80 | (cp & 0x3F)); n = 3; }
    if (*w + (size_t)n + 1 > cap) return;                                    /* never cut a character in half */
    for (int i = 0; i < n; i++) out[(*w)++] = (char)b[i];
}

static void flush_word(word_t *w, char *out, size_t cap, size_t *o) {
    int tgt = w->tone ? tone_target(w) : -1;
    for (int i = 0; i < w->n; i++) {
        const cell_t *c = &w->c[i]; uint32_t cp;
        if (c->ch == 'd' && c->mod == 3) cp = c->up ? 0x0110 : 0x0111;
        else if (is_vowel_ch(c->ch)) { cp = VT[row_of(c)][i == tgt ? w->tone : 0]; if (c->up) cp = upper_of(cp); }
        else cp = (uint32_t)(unsigned char)(c->up ? c->ch - 32 : c->ch);
        put_cp(out, cap, o, cp);
    }
    w->n = 0; w->tone = 0;
}

static void add_cell(word_t *w, char lower, int up) { if (w->n < MAXW) { w->c[w->n].ch = lower; w->c[w->n].up = (uint8_t)up; w->c[w->n].mod = 0; w->n++; } }

static int last_vowel(const word_t *w) { for (int i = w->n - 1; i >= 0; i--) if (is_vowel_cell(w, i)) return i; return -1; }

static void key(word_t *w, unsigned char ch, char *out, size_t cap, size_t *o) {
    char lc = (char)(ch | 32); int up = ch < 'a';
    if (w->n >= MAXW - 1) flush_word(w, out, cap, o);
    int tone = lc == 's' ? 1 : lc == 'f' ? 2 : lc == 'r' ? 3 : lc == 'x' ? 4 : lc == 'j' ? 5 : lc == 'z' ? -1 : 0;
    if (tone) {                                                              /* tone keys */
        if (last_vowel(w) >= 0) {
            if (tone < 0) { if (w->tone) { w->tone = 0; return; } }
            else if (w->tone == tone) { w->tone = 0; add_cell(w, lc, up); return; }   /* pressed twice: undo, keep the letter */
            else { w->tone = tone; return; }
        }
        add_cell(w, lc, up); return;
    }
    if (lc == 'a' || lc == 'e' || lc == 'o') {                               /* aa ee oo -> circumflex */
        int k = last_vowel(w);
        if (k >= 0 && w->c[k].ch == lc) {
            if (w->c[k].mod == 0) { w->c[k].mod = 1; return; }
            if (w->c[k].mod == 1) { w->c[k].mod = 0; add_cell(w, lc, up); return; }
        }
        add_cell(w, lc, up); return;
    }
    if (lc == 'w') {                                                         /* aw -> a-breve, ow -> o-horn, uw -> u-horn, uow -> u-horn o-horn */
        int k = last_vowel(w);
        if (k < 0) { add_cell(w, 'u', up); w->c[w->n - 1].mod = 2; return; }    /* bare w -> u-horn */
        char c = w->c[k].ch;
        if (c == 'o' && k > 0 && w->c[k - 1].ch == 'u' && w->c[k].mod == 0 && w->c[k - 1].mod == 0) { w->c[k].mod = 2; w->c[k - 1].mod = 2; return; }
        if ((c == 'a' || c == 'o' || c == 'u') && (w->c[k].mod == 0 || w->c[k].mod == 2)) {
            if (w->c[k].mod == 2) { w->c[k].mod = 0; add_cell(w, 'w', up); return; }       /* undo */
            w->c[k].mod = 2; return;
        }
        add_cell(w, 'w', up); return;
    }
    if (lc == 'd' && w->n && w->c[w->n - 1].ch == 'd') {                     /* dd -> d-bar */
        if (w->c[w->n - 1].mod == 0) { w->c[w->n - 1].mod = 3; return; }
        w->c[w->n - 1].mod = 0; add_cell(w, 'd', up); return;
    }
    add_cell(w, lc, up);
}

size_t telex_convert(const char *in, size_t n, char *out, size_t cap) {
    word_t w; w.n = 0; w.tone = 0; size_t o = 0;
    if (cap == 0) return 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)in[i];
        if (is_letter(c)) { key(&w, c, out, cap, &o); continue; }
        flush_word(&w, out, cap, &o);
        if (o + 1 < cap) out[o++] = (char)c;
    }
    flush_word(&w, out, cap, &o);
    out[o] = 0; return o;
}

size_t utf8_count(const char *s) { size_t n = 0; for (; *s; s++) if (((unsigned char)*s & 0xC0) != 0x80) n++; return n; }
