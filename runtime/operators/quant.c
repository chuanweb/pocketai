#include "quant.h"
#if defined(__x86_64__)
#include <immintrin.h>
#define PK_HAVE_AVX2 1
#endif

static int g_avx2;
int quant_set_avx2(int on) { int old = g_avx2; g_avx2 = on; return old; }
int quant_avx2_enabled(void) { return g_avx2; }

float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; u = s | (e << 23) | (m << 13); }   /* subnormal */
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    union { uint32_t u; float f; } c; c.u = u; return c.f;
}

#ifdef PK_HAVE_AVX2
/* Q8_0 row . f32 vector: int8 -> int32 -> f32, FMA against x, per-block scale applied with a vector FMA (no per-block horizontal sum). */
__attribute__((target("avx2,fma,f16c")))
static float q8_dot_avx2(const uint8_t *r, const float *x, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < n / 32; b++, r += 34, x += 32) {
        __m256 d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(r[0] | (r[1] << 8))));
        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r + 2)))), _mm256_loadu_ps(x));
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r + 10)))), _mm256_loadu_ps(x + 8), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r + 18)))), _mm256_loadu_ps(x + 16), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r + 26)))), _mm256_loadu_ps(x + 24), s);
        acc = _mm256_fmadd_ps(d, s, acc);
    }
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo)); lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    _mm256_zeroupper();
    return _mm_cvtss_f32(lo);
}

#endif

void quant_matvec(uint32_t type, const uint8_t *data, size_t rb, int rows, size_t cols, const float *x, float *out) {
    int r = 0;

    for (; r < rows; r++) out[r] = quant_dot(type, data + (size_t)r * rb, x, cols);
}

static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

int quant_supported(uint32_t t) { return t == QT_F32 || t == QT_F16 || t == QT_Q4_0 || t == QT_Q8_0 || t == QT_Q4_K || t == QT_Q6_K || t == QT_BF16; }

static float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }

/* ggml K-quants: 256-value super-blocks. Q4_K = 144 B (d, dmin, 12 B packed 6-bit scales/mins, 128 B nibbles);
 * Q6_K = 210 B (128 B low nibbles, 64 B high 2-bit pairs, 16 int8 scales, f16 d at the end). */
static void scale_min_k4(int j, const uint8_t *q, int *d, int *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void dq_q4k(const uint8_t *b, float *y) {
    float d = f16_to_f32(rd16(b)), mn = f16_to_f32(rd16(b + 2)); const uint8_t *sc = b + 4, *q = b + 16; int is = 0;
    for (int j = 0; j < 256; j += 64) {
        int s1, m1, s2, m2; scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
        float d1 = d * (float)s1, o1 = mn * (float)m1, d2 = d * (float)s2, o2 = mn * (float)m2;
        for (int l = 0; l < 32; l++) y[l] = d1 * (float)(q[l] & 15) - o1;
        for (int l = 0; l < 32; l++) y[l + 32] = d2 * (float)(q[l] >> 4) - o2;
        y += 64; q += 32; is += 2;
    }
}
static void dq_q6k(const uint8_t *b, float *y) {
    const uint8_t *ql = b, *qh = b + 128; const int8_t *sc = (const int8_t *)(b + 192); float d = f16_to_f32(rd16(b + 208));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = ((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32, q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32, q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * (float)sc[is] * (float)q1; y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3; y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

#ifdef PK_HAVE_AVX2
/* 32 unsigned bytes (values 0..255) -> four vectors of 8 floats */
#define U8x32_TO_F4(v, f0, f1, f2, f3) do { __m128i _a = _mm256_castsi256_si128(v), _b = _mm256_extracti128_si256(v, 1);     f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_a)); f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_a, 8)));     f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_b)); f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_b, 8))); } while (0)

__attribute__((target("avx2,fma,f16c"))) static inline float hsum256(__m256 acc) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo)); lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1)); return _mm_cvtss_f32(lo);
}

/* Q4_K row . f32: sum_blocks sum_groups (d*s * sum(q*x) - dmin*m * sum(x)) with vector accumulators. */
__attribute__((target("avx2,fma,f16c")))
static float q4k_dot_avx2(const uint8_t *r, const float *x, size_t n) {
    __m256 acc = _mm256_setzero_ps(); const __m256i m15 = _mm256_set1_epi8(15);
    for (size_t b = 0; b < n / 256; b++, r += 144, x += 256) {
        float d = f16_to_f32(rd16(r)), mn = f16_to_f32(rd16(r + 2)); const uint8_t *sc = r + 4, *q = r + 16; int is = 0;
        for (int j = 0; j < 4; j++, q += 32, is += 2) {
            const float *xg = x + 64 * j; int s1, m1, s2, m2; scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
            __m256i raw = _mm256_loadu_si256((const __m256i *)q);
            __m256i lo = _mm256_and_si256(raw, m15), hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m15);
            __m256 f0, f1, f2, f3, x0 = _mm256_loadu_ps(xg), x1 = _mm256_loadu_ps(xg + 8), x2 = _mm256_loadu_ps(xg + 16), x3 = _mm256_loadu_ps(xg + 24);
            U8x32_TO_F4(lo, f0, f1, f2, f3);
            __m256 t = _mm256_mul_ps(f0, x0); t = _mm256_fmadd_ps(f1, x1, t); t = _mm256_fmadd_ps(f2, x2, t); t = _mm256_fmadd_ps(f3, x3, t);
            __m256 xs = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (float)s1), t, acc); acc = _mm256_fnmadd_ps(_mm256_set1_ps(mn * (float)m1), xs, acc);
            __m256 y0 = _mm256_loadu_ps(xg + 32), y1 = _mm256_loadu_ps(xg + 40), y2 = _mm256_loadu_ps(xg + 48), y3 = _mm256_loadu_ps(xg + 56);
            U8x32_TO_F4(hi, f0, f1, f2, f3);
            t = _mm256_mul_ps(f0, y0); t = _mm256_fmadd_ps(f1, y1, t); t = _mm256_fmadd_ps(f2, y2, t); t = _mm256_fmadd_ps(f3, y3, t);
            xs = _mm256_add_ps(_mm256_add_ps(y0, y1), _mm256_add_ps(y2, y3));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (float)s2), t, acc); acc = _mm256_fnmadd_ps(_mm256_set1_ps(mn * (float)m2), xs, acc);
        }
    }
    float res = hsum256(acc); _mm256_zeroupper(); return res;
}

/* Q6_K row . f32: 6-bit values rebuilt from low nibbles + 2-bit pairs, (q-32) * per-16 scale. */
__attribute__((target("avx2,fma,f16c")))
static float q6k_dot_avx2(const uint8_t *r, const float *x, size_t n) {
    __m256 acc = _mm256_setzero_ps(); const __m256i m15 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3), c32 = _mm256_set1_ps(32.0f);
    for (size_t b = 0; b < n / 256; b++, r += 210, x += 256) {
        const uint8_t *ql = r, *qh = r + 128; const int8_t *sc = (const int8_t *)(r + 192); float d = f16_to_f32(rd16(r + 208));
        for (int h = 0; h < 2; h++, ql += 64, qh += 32, sc += 8) {
            const float *xg = x + 128 * h;
            __m256i l0 = _mm256_loadu_si256((const __m256i *)ql), l1 = _mm256_loadu_si256((const __m256i *)(ql + 32)), hh = _mm256_loadu_si256((const __m256i *)qh);
            __m256i q[4];
            q[0] = _mm256_or_si256(_mm256_and_si256(l0, m15), _mm256_slli_epi16(_mm256_and_si256(hh, m3), 4));
            q[1] = _mm256_or_si256(_mm256_and_si256(l1, m15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 2), m3), 4));
            q[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 4), m3), 4));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 6), m3), 4));
            for (int k = 0; k < 4; k++) {
                __m256 f0, f1, f2, f3; U8x32_TO_F4(q[k], f0, f1, f2, f3);
                const float *xk = xg + 32 * k;
                __m256 ta = _mm256_mul_ps(_mm256_sub_ps(f0, c32), _mm256_loadu_ps(xk)); ta = _mm256_fmadd_ps(_mm256_sub_ps(f1, c32), _mm256_loadu_ps(xk + 8), ta);
                __m256 tb = _mm256_mul_ps(_mm256_sub_ps(f2, c32), _mm256_loadu_ps(xk + 16)); tb = _mm256_fmadd_ps(_mm256_sub_ps(f3, c32), _mm256_loadu_ps(xk + 24), tb);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (float)sc[2 * k]), ta, acc); acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (float)sc[2 * k + 1]), tb, acc);
            }
        }
    }
    float res = hsum256(acc); _mm256_zeroupper(); return res;
}
#endif

size_t quant_row_bytes(uint32_t t, size_t n) {
    switch (t) {
    case QT_F32: return n * 4;
    case QT_F16: return n * 2;
    case QT_Q4_0: return (n % 32) ? 0 : n / 32 * 18;
    case QT_Q8_0: return (n % 32) ? 0 : n / 32 * 34;
    case QT_Q4_K: return (n % 256) ? 0 : n / 256 * 144;
    case QT_Q6_K: return (n % 256) ? 0 : n / 256 * 210;
    case QT_BF16: return n * 2;
    }
    return 0;
}

float quant_dot(uint32_t t, const uint8_t *r, const float *x, size_t n) {
    float acc = 0;
    switch (t) {
    case QT_F32: for (size_t i = 0; i < n; i++) { float w; __builtin_memcpy(&w, r + 4 * i, 4); acc += w * x[i]; } break;
    case QT_F16: for (size_t i = 0; i < n; i++) acc += f16_to_f32(rd16(r + 2 * i)) * x[i]; break;
    case QT_Q8_0:
#ifdef PK_HAVE_AVX2
        if (g_avx2) return q8_dot_avx2(r, x, n);
#endif
        for (size_t b = 0; b < n / 32; b++, r += 34, x += 32) {
            float d = f16_to_f32(rd16(r)), s = 0;
            for (int j = 0; j < 32; j++) s += (float)(int8_t)r[2 + j] * x[j];
            acc += d * s;
        }
        break;
    case QT_BF16: for (size_t i = 0; i < n; i++) acc += bf16_to_f32(rd16(r + 2 * i)) * x[i]; break;
    case QT_Q4_K: case QT_Q6_K: {
#ifdef PK_HAVE_AVX2
        if (g_avx2) return t == QT_Q4_K ? q4k_dot_avx2(r, x, n) : q6k_dot_avx2(r, x, n);
#endif
        float t256[256]; size_t bb = t == QT_Q4_K ? 144 : 210;
        for (size_t b = 0; b < n / 256; b++, r += bb, x += 256) {
            if (t == QT_Q4_K) dq_q4k(r, t256); else dq_q6k(r, t256);
            float s = 0; for (int j = 0; j < 256; j++) s += t256[j] * x[j];
            acc += s;
        }
        break;
    }
    case QT_Q4_0:
        for (size_t b = 0; b < n / 32; b++, r += 18, x += 32) {
            float d = f16_to_f32(rd16(r)), s = 0;
            for (int j = 0; j < 16; j++) { int q = r[2 + j]; s += (float)((q & 15) - 8) * x[j] + (float)((q >> 4) - 8) * x[j + 16]; }
            acc += d * s;
        }
        break;
    }
    return acc;
}

void quant_dequant_row(uint32_t t, const uint8_t *r, float *o, size_t n) {
    switch (t) {
    case QT_F32: for (size_t i = 0; i < n; i++) __builtin_memcpy(&o[i], r + 4 * i, 4); break;
    case QT_F16: for (size_t i = 0; i < n; i++) o[i] = f16_to_f32(rd16(r + 2 * i)); break;
    case QT_Q8_0: for (size_t b = 0; b < n / 32; b++, r += 34, o += 32) { float d = f16_to_f32(rd16(r)); for (int j = 0; j < 32; j++) o[j] = d * (float)(int8_t)r[2 + j]; } break;
    case QT_BF16: for (size_t i = 0; i < n; i++) o[i] = bf16_to_f32(rd16(r + 2 * i)); break;
    case QT_Q4_K: for (size_t b = 0; b < n / 256; b++, r += 144, o += 256) dq_q4k(r, o); break;
    case QT_Q6_K: for (size_t b = 0; b < n / 256; b++, r += 210, o += 256) dq_q6k(r, o); break;
    case QT_Q4_0: for (size_t b = 0; b < n / 32; b++, r += 18, o += 32) { float d = f16_to_f32(rd16(r)); for (int j = 0; j < 16; j++) { int q = r[2 + j]; o[j] = d * (float)((q & 15) - 8); o[j + 16] = d * (float)((q >> 4) - 8); } } break;
    }
}
