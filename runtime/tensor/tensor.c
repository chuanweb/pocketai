#include "tensor.h"
#include <stdint.h>

float pk_sqrtf(float x) { __asm__("sqrtss %1, %0" : "=x"(x) : "x"(x)); return x; }

float pk_expf(float x) {
    if (x > 88.0f) x = 88.0f;
    if (x < -87.0f) return 0.0f;
    /* exp(x) = 2^k * exp(r), r in [-ln2/2, ln2/2] */
    float t = x * 1.44269504f;
    int k = (int)(t < 0 ? t - 0.5f : t + 0.5f);
    float r = x - (float)k * 0.693145751953125f - (float)k * 1.4286068203094172e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    union { float f; uint32_t u; } s; s.u = (uint32_t)(k + 127) << 23;
    return p * s.f;
}

void vec_add(float *o, const float *a, const float *b, size_t n) { for (size_t i = 0; i < n; i++) o[i] = a[i] + b[i]; }

float vec_dot(const float *a, const float *b, size_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0; size_t i = 0;
    for (; i + 4 <= n; i += 4) { s0 += a[i] * b[i]; s1 += a[i+1] * b[i+1]; s2 += a[i+2] * b[i+2]; s3 += a[i+3] * b[i+3]; }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

void mat_vec(float *out, const mat_t *w, const float *x) {
    for (int r = 0; r < w->rows; r++) out[r] = vec_dot(w->data + (size_t)r * (size_t)w->cols, x, (size_t)w->cols);
}

void mat_mul(mat_t *o, const mat_t *a, const mat_t *b) {
    for (int i = 0; i < a->rows; i++) {
        float *orow = o->data + (size_t)i * (size_t)b->cols;
        for (int j = 0; j < b->cols; j++) orow[j] = 0;
        for (int k = 0; k < a->cols; k++) {
            float av = a->data[(size_t)i * (size_t)a->cols + (size_t)k];
            const float *brow = b->data + (size_t)k * (size_t)b->cols;
            for (int j = 0; j < b->cols; j++) orow[j] += av * brow[j];
        }
    }
}

void softmax(float *x, size_t n) {
    if (!n) return;
    float m = x[0]; for (size_t i = 1; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0; for (size_t i = 0; i < n; i++) { x[i] = pk_expf(x[i] - m); s += x[i]; }
    for (size_t i = 0; i < n; i++) x[i] /= s;
}

void rmsnorm(float *o, const float *x, const float *w, size_t n, float eps) {
    float ss = 0; for (size_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / pk_sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; i++) o[i] = x[i] * inv * w[i];
}

void silu(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = x[i] / (1.0f + pk_expf(-x[i])); }

float pk_logf(float x) {
    union { float f; uint32_t u; } v; v.f = x;
    int e = (int)((v.u >> 23) & 0xff) - 127; v.u = (v.u & 0x7fffffu) | 0x3f800000u;          /* m in [1,2) */
    float m = v.f; if (m > 1.41421356f) { m *= 0.5f; e++; }
    float s = (m - 1.0f) / (m + 1.0f), s2 = s * s;
    float l = 2.0f * s * (1.0f + s2 * (0.33333333f + s2 * (0.2f + s2 * (0.14285715f + s2 * 0.11111111f))));
    return l + (float)e * 0.69314718f;
}

float pk_powf(float x, float y) { return pk_expf(y * pk_logf(x)); }

void pk_sincosf(double a, float *sn, float *cs) {
    const double PIO2 = 1.5707963267948966;
    double kd = a / PIO2; long k = (long)(kd < 0 ? kd - 0.5 : kd + 0.5);
    double r = a - (double)k * PIO2, r2 = r * r;
    double sr = r * (1 + r2 * (-1.0/6 + r2 * (1.0/120 + r2 * (-1.0/5040 + r2 * (1.0/362880 + r2 * (-1.0/39916800 + r2 * (1.0/6227020800.0)))))));
    double cr = 1 + r2 * (-0.5 + r2 * (1.0/24 + r2 * (-1.0/720 + r2 * (1.0/40320 + r2 * (-1.0/3628800 + r2 * (1.0/479001600.0))))));
    switch (((k % 4) + 4) % 4) {
    case 0: *sn = (float)sr;  *cs = (float)cr;  break;
    case 1: *sn = (float)cr;  *cs = (float)-sr; break;
    case 2: *sn = (float)-sr; *cs = (float)-cr; break;
    default: *sn = (float)-cr; *cs = (float)sr; break;
    }
}
