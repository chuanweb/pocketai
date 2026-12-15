/* PocketAI runtime: weight storage formats (ggml-compatible) and row kernels. Scalar C baseline. */
#ifndef POCKETAI_QUANT_H
#define POCKETAI_QUANT_H
#include <stdint.h>
#include <stddef.h>
enum { QT_F32 = 0, QT_F16 = 1, QT_Q4_0 = 2, QT_Q8_0 = 8, QT_Q4_K = 12, QT_Q6_K = 14, QT_BF16 = 30 };
float  f16_to_f32(uint16_t h);
int    quant_supported(uint32_t type);
size_t quant_row_bytes(uint32_t type, size_t n);                  /* 0 if unsupported or n not block aligned */
/* Enables the AVX2+FMA+F16C Q8_0 kernel (f32 activations, numerically ~identical to scalar). 0 = scalar.
 * (An int8-activation maddubs variant was tried and was slower on the test CPU, so it was removed.) The CALLER must have verified CPUID (avx2, fma, f16c) and XCR0 (YMM state enabled).
 * Returns the previous setting. Default: off (scalar). */
int    quant_set_avx2(int on);
int    quant_avx2_enabled(void);
/* out[r] = dot(row r, x) for rows laid out contiguously (row_bytes apart). Uses 4-row AVX2 blocking for Q8_0 when enabled. */
void   quant_matvec(uint32_t type, const uint8_t *data, size_t row_bytes, int rows, size_t cols, const float *x, float *out);
float  quant_dot(uint32_t type, const uint8_t *row, const float *x, size_t n);
void   quant_dequant_row(uint32_t type, const uint8_t *row, float *out, size_t n);
#endif
