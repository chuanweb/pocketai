/* Hosted end-to-end test: toy llama GGUF (random weights; F32/F16/Q8_0/Q4_0) vs an independent numpy reference. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/memory/heap.h"
#include "../runtime/tensor/tensor.h"
#include "../runtime/operators/quant.h"
#include "../runtime/model/gguf.h"
#include "../runtime/inference/llama.h"
#include "../runtime/inference/sampler.h"
#include "../runtime/tokenizer/tokenizer.h"
#include "../core/hardware/cpu.h"

static int fails, checks;
#define CHECK(c) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)

static uint8_t *slurp(const char *p, size_t *n) { FILE *f = fopen(p, "rb"); if (!f) return NULL; fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET); uint8_t *b = malloc(*n); if (fread(b, 1, *n, f) != *n) { fclose(f); return NULL; } fclose(f); return b; }

static void test_math(void) {
    float worst = 0;
    for (float x = 0.001f; x < 1e6f; x *= 1.37f) { float e = logf(x), g = pk_logf(x); float err = fabsf(g - e) / fmaxf(1.0f, fabsf(e)); if (err > worst) worst = err; }
    CHECK(worst < 3e-6f); printf("  logf worst err %g\n", worst);
    double wa = 0; for (double a = -2000; a < 2000; a += 0.731) { float s, c; pk_sincosf(a, &s, &c); wa = fmax(wa, fmax(fabs(s - sin(a)), fabs(c - cos(a)))); } CHECK(wa < 2e-6); printf("  sincos worst err %g\n", wa);
    CHECK(fabsf(pk_powf(10000.0f, 0.25f) - 10.0f) < 1e-4f);
    CHECK(f16_to_f32(0x3c00) == 1.0f && f16_to_f32(0xc000) == -2.0f && f16_to_f32(0x0001) > 5.9e-8f && f16_to_f32(0x0001) < 6.0e-8f && f16_to_f32(0) == 0.0f);
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build";
    char path[512]; test_math();
    {   /* K-quants + BF16 vs the independent `gguf` package (build/kq_ref.bin) */
        char kp[512]; snprintf(kp, sizeof kp, "%s/kq_ref.bin", dir); FILE *kf = fopen(kp, "rb");
        if (kf) {
            uint32_t nt, rows, cols; if (fread(&nt, 4, 1, kf) != 1 || fread(&rows, 4, 1, kf) != 1 || fread(&cols, 4, 1, kf) != 1) return 2;
            float *x = malloc(cols * 4), *dq = malloc(cols * 4); if (fread(x, 4, cols, kf) != cols) return 2;
            for (uint32_t t = 0; t < nt; t++) {
                uint32_t type, rb; if (fread(&type, 4, 1, kf) != 1 || fread(&rb, 4, 1, kf) != 1) return 2;
                uint8_t *raw = malloc((size_t)rb * rows); float *ref = malloc((size_t)rows * cols * 4); double *dots = malloc(rows * 8);
                if (fread(raw, rb, rows, kf) != rows || fread(ref, 4, (size_t)rows * cols, kf) != (size_t)rows * cols || fread(dots, 8, rows, kf) != rows) return 2;
                CHECK(quant_supported(type) && quant_row_bytes(type, cols) == rb);
                double wd = 0, wdot = 0;
                for (uint32_t r = 0; r < rows; r++) {
                    quant_dequant_row(type, raw + (size_t)r * rb, dq, cols);
                    for (uint32_t i = 0; i < cols; i++) { double d = fabs(dq[i] - ref[(size_t)r * cols + i]); if (d > wd) wd = d; }
                    double e = fabs(quant_dot(type, raw + (size_t)r * rb, x, cols) - dots[r]) / (1.0 + fabs(dots[r])); if (e > wdot) wdot = e;
                }
                printf("  type %u: dequant max abs diff %g, dot worst rel diff %g\n", type, wd, wdot); CHECK(wd == 0.0 && wdot < 1e-5);
                free(raw); free(ref); free(dots);
            }
            free(x); free(dq); fclose(kf);
        } else printf("  (kq_ref.bin missing)\n");
    }
    {   /* AVX2 Q8_0 kernel vs scalar on random data (skipped if this CPU/OS lacks AVX2+FMA+F16C) */
        cpu_info_t c; cpu_detect(&c);
        if (c.avx2 && c.fma && c.f16c && c.os_avx) {
            srand(5); double worst = 0; int rows = 37; size_t cols = 1024; size_t rb = quant_row_bytes(QT_Q8_0, cols);
            uint8_t *w = malloc(rb * (size_t)rows); float *x = malloc(cols * 4), *o0 = malloc(rows * 4), *o1 = malloc(rows * 4);
            for (int r = 0; r < rows; r++) for (size_t b = 0; b < cols / 32; b++) { uint8_t *q = w + (size_t)r * rb + b * 34; q[0] = 0x66; q[1] = 0x2e; /* f16 ~0.1 */ for (int j = 0; j < 32; j++) q[2 + j] = (uint8_t)(rand() & 255); }
            for (size_t i = 0; i < cols; i++) x[i] = (float)(rand() % 2001 - 1000) / 500.0f;
            quant_set_avx2(0); quant_matvec(QT_Q8_0, w, rb, rows, cols, x, o0); quant_set_avx2(1); quant_matvec(QT_Q8_0, w, rb, rows, cols, x, o1); quant_set_avx2(0);
            for (int r = 0; r < rows; r++) { double d = fabs(o0[r] - o1[r]) / (1.0 + fabs(o0[r])); if (d > worst) worst = d; }
            printf("  AVX2 vs scalar Q8_0 matvec: worst rel diff %g\n", worst); CHECK(worst < 5e-5);
            free(w); free(x); free(o0); free(o1);
        } else printf("  (AVX2 kernel test skipped: unsupported)\n");
    }
    {   /* AVX2 Q4_K / Q6_K kernels vs scalar on random super-blocks */
        cpu_info_t c; cpu_detect(&c);
        if (c.avx2 && c.fma && c.f16c && c.os_avx) {
            static const struct { uint32_t t; size_t bb; size_t doff; const char *n; } K[2] = { { QT_Q4_K, 144, 0, "Q4_K" }, { QT_Q6_K, 210, 208, "Q6_K" } };
            for (int k = 0; k < 2; k++) {
                srand(11 + k); double worst = 0; int rows = 29; size_t cols = 2048, rb = quant_row_bytes(K[k].t, cols);
                uint8_t *w = malloc(rb * (size_t)rows); float *x = malloc(cols * 4), *o0 = malloc(rows * 4), *o1 = malloc(rows * 4);
                for (size_t i = 0; i < rb * (size_t)rows; i++) w[i] = (uint8_t)(rand() & 255);
                for (int r = 0; r < rows; r++) for (size_t b = 0; b < cols / 256; b++) { uint8_t *q = w + (size_t)r * rb + b * K[k].bb + K[k].doff; q[0] = 0x66; q[1] = 0x2e; if (K[k].t == QT_Q4_K) { q[2] = 0x66; q[3] = 0x2c; } }
                for (size_t i = 0; i < cols; i++) x[i] = (float)(rand() % 2001 - 1000) / 500.0f;
                quant_set_avx2(0); quant_matvec(K[k].t, w, rb, rows, cols, x, o0); quant_set_avx2(1); quant_matvec(K[k].t, w, rb, rows, cols, x, o1); quant_set_avx2(0);
                for (int r = 0; r < rows; r++) { double d = fabs(o0[r] - o1[r]) / (1.0 + fabs(o0[r])); if (d > worst) worst = d; }
                printf("  AVX2 vs scalar %s matvec: worst rel diff %g\n", K[k].n, worst); CHECK(worst < 5e-5);
                free(w); free(x); free(o0); free(o1);
            }
        } else printf("  (AVX2 K-quant test skipped: unsupported)\n");
    }
    size_t heap_sz = 64u << 20; heap_init(malloc(heap_sz), heap_sz);
    snprintf(path, sizeof path, "%s/toy.gguf", dir); size_t len; uint8_t *file = slurp(path, &len);
    snprintf(path, sizeof path, "%s/toy_expected.bin", dir); size_t elen; uint8_t *exp = slurp(path, &elen);
    if (!file || !exp) { printf("missing toy files in %s (run tools/testing/make_toy_model.py)\n", dir); return 2; }
    gguf_info_t info; gguf_tensor_t ts[64];
    CHECK(gguf_parse(file, len, &info, ts, 64) == GGUF_OK); CHECK(info.n_tensors_stored == 20 && !strcmp(info.arch, "llama"));
    CHECK(gguf_get_u(&info, "llama.block_count", 0) == 2); CHECK(fabs(gguf_get_f(&info, "llama.rope.freq_base", 0) - 10000.0) < 1e-6);
    llama_t m; int rc = llama_load(&m, file, len, &info, ts, info.n_tensors_stored, 0); if (rc) printf("load: %s\n", llama_error()); CHECK(rc == 0);
    uint32_t nseq = ((uint32_t *)exp)[0], vocab = ((uint32_t *)exp)[1]; int32_t *seq = (int32_t *)(exp + 8); const float *ref = (const float *)(exp + 8 + 4 * nseq);
    CHECK((int)vocab == m.vocab);
    float worst = 0; int argmax_ok = 0;
    for (uint32_t i = 0; i < nseq; i++) {
        float *lg = llama_forward(&m, seq[i], (int)i); CHECK(lg != NULL); if (!lg) break;
        int ba = 0, br = 0; for (uint32_t v = 0; v < vocab; v++) { float d = fabsf(lg[v] - ref[i * vocab + v]); if (d > worst) worst = d; if (lg[v] > lg[ba]) ba = (int)v; if (ref[i * vocab + v] > ref[i * vocab + (uint32_t)br]) br = (int)v; }
        argmax_ok += ba == br;
    }
    printf("  toy model: max |logit diff| vs numpy = %g, argmax agree %d/%u\n", worst, argmax_ok, nseq);
    CHECK(worst < 2e-3f); CHECK((uint32_t)argmax_ok == nseq);
    CHECK(llama_forward(&m, 0, m.ctx) == NULL && llama_forward(&m, (int)vocab, 0) == NULL);      /* out-of-range guards */
    { sampler_t s; sampler_init(&s, 0, 0, 1); float *lg = llama_forward(&m, 72, 0); int a = sampler_pick(&s, lg, m.vocab); CHECK(a >= 0 && a < m.vocab);
      sampler_init(&s, 0.8f, 10, 42); int seen[288] = {0}; for (int i = 0; i < 200; i++) { float cp[288]; memcpy(cp, lg, sizeof cp); int p = sampler_pick(&s, cp, m.vocab); CHECK(p >= 0 && p < 288); seen[p]++; } int distinct = 0; for (int i = 0; i < 288; i++) distinct += seen[i] > 0; CHECK(distinct > 1 && distinct <= 10); }
    tokenizer_t tk; CHECK(tok_init(&tk, file, len, &info) == 0 && tk.n == 288);
    int ids[64]; const char *txt = "the thing in there"; int n = tok_encode(&tk, txt, strlen(txt), ids, 64);
    CHECK(n > 0 && n < (int)strlen(txt)); char out[128]; int o = 0; for (int i = 0; i < n; i++) o += tok_decode(&tk, ids[i], out + o, (int)sizeof out - o); out[o] = 0; CHECK(!strcmp(out, txt));
    const char *bin = "caf\xc3\xa9\n"; n = tok_encode(&tk, bin, strlen(bin), ids, 64); o = 0; for (int i = 0; i < n; i++) o += tok_decode(&tk, ids[i], out + o, (int)sizeof out - o); out[o] = 0; CHECK(n > 0 && !strcmp(out, bin));   /* byte fallback */
    CHECK(tok_encode(&tk, txt, strlen(txt), ids, 2) == -1);
    heap_stats_t hs; heap_stats(&hs); CHECK(heap_check() == 0);
    tok_free(&tk); llama_free(&m); heap_stats(&hs); CHECK(hs.used == 0); CHECK(heap_check() == 0);
    printf("%d checks, %d failures\n", checks, fails); return fails ? 1 : 0;
}
