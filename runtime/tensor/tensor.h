/* PocketAI runtime: minimal f32 tensor ops, no libc/libm (freestanding). */
#ifndef POCKETAI_TENSOR_H
#define POCKETAI_TENSOR_H
#include <stddef.h>

typedef struct { int rows, cols; float *data; } mat_t;   /* row-major */

float pk_expf(float x);                                        /* max rel. error ~1e-6 on [-80,80] */
float pk_sqrtf(float x);
float pk_logf(float x);                                        /* x > 0 */
float pk_powf(float x, float y);                               /* x > 0 */
void  pk_sincosf(double a, float *s, float *c);                /* accurate for |a| up to ~1e6 */
void  vec_add(float *o, const float *a, const float *b, size_t n);
float vec_dot(const float *a, const float *b, size_t n);
void  mat_vec(float *out, const mat_t *w, const float *x);     /* out[r] = sum_c w[r][c]*x[c] */
void  mat_mul(mat_t *out, const mat_t *a, const mat_t *b);     /* out = a(MxK) * b(KxN); out preallocated MxN */
void  softmax(float *x, size_t n);                             /* in place, numerically stable */
void  rmsnorm(float *o, const float *x, const float *w, size_t n, float eps);
void  silu(float *x, size_t n);                                /* x*sigmoid(x) in place */
#endif
