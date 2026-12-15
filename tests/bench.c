/* Host benchmark: scalar vs AVX2 Q8_0 kernels on a real model. Usage: bench model.gguf [gen_tokens=64] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../core/memory/heap.h"
#include "../core/hardware/cpu.h"
#include "../runtime/model/gguf.h"
#include "../runtime/inference/llama.h"
#include "../runtime/inference/sampler.h"
#include "../runtime/operators/quant.h"
#include "../runtime/tokenizer/tokenizer.h"
#include <windows.h>
static double now(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
static uint64_t rdtsc(void) { uint32_t lo, hi; __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi)); return ((uint64_t)hi << 32) | lo; }

int main(int argc, char **argv) {
    int ngen = argc > 2 ? atoi(argv[2]) : 64, core = argc > 3 ? atoi(argv[3]) : 0;   /* hybrid CPUs: pin to a P-core (E-cores run ~2.5x slower) */
    SetThreadAffinityMask(GetCurrentThread(), 1ull << core); SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); size_t len = (size_t)ftell(f); fseek(f, 0, SEEK_SET); uint8_t *file = malloc(len); if (fread(file, 1, len, f) != len) return 2; fclose(f);
    size_t hs = 128u << 20; heap_init(malloc(hs), hs);
    gguf_info_t *info = malloc(sizeof *info); gguf_tensor_t *ts = malloc(400 * sizeof *ts); if (gguf_parse(file, len, info, ts, 400)) return 1;
    tokenizer_t tk; tok_init(&tk, file, len, info);
    llama_t m; if (llama_load(&m, file, len, info, ts, info->n_tensors_stored, 512)) return 1;
    cpu_info_t cpu; cpu_detect(&cpu); double t0 = now(); uint64_t c0 = rdtsc(); Sleep(200); double tsc_ghz = (double)(rdtsc() - c0) / (now() - t0) / 1e9;
    heap_stats_t hst; heap_stats(&hst);
    printf("pinned to logical CPU %d | CPU: %s | best SIMD %s | TSC %.2f GHz | model %s %.1f MiB | heap used %.1f MiB | ctx cap %d | temperature: not measured\n", core, cpu.brand, cpu_best_simd(&cpu), tsc_ghz, info->name, (double)len / 1048576.0, (double)hst.used / 1048576.0, m.ctx);
    const char *prompt = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nExplain in detail how a transformer language model generates text.<|im_end|>\n<|im_start|>assistant\n";
    int ids[512]; int np = tok_encode(&tk, prompt, strlen(prompt), ids, 400);
    int long_ids[512]; for (int i = 0; i < 480; i++) long_ids[i] = ids[i % np];
    printf("| kernel | prompt tok | prefill tok/s | gen tok/s | long prefill (480 tok) tok/s | first 8 gen ids |\n|---|---|---|---|---|---|\n");
    for (int avx = 0; avx <= 1; avx++) {
        if (avx && !(cpu.avx2 && cpu.fma && cpu.os_avx)) { printf("| AVX2 | - | CPU/OS does not support | | | |\n"); break; }
        quant_set_avx2(avx); sampler_t sp; sampler_init(&sp, 0, 0, 1);
        double a = now(); float *lg = NULL; int pos = 0; for (; pos < np; pos++) lg = llama_forward(&m, ids[pos], pos); double pre = now() - a;
        int g[8] = {0}; a = now(); int gen = 0;
        for (; gen < ngen && pos < m.ctx; gen++) { int nx = sampler_pick(&sp, lg, m.vocab); if (gen < 8) g[gen] = nx; lg = llama_forward(&m, nx, pos++); }
        double gt = now() - a;
        a = now(); for (int i = 0; i < 480; i++) llama_forward(&m, long_ids[i], i); double lt = now() - a;
        printf("| %s | %d | %.1f | %.1f | %.1f | %d %d %d %d %d %d %d %d |\n", avx ? "AVX2+FMA+F16C" : "scalar C", np, np / pre, gen / gt, 480 / lt, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
    }
    return 0;
}
