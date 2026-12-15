/* PocketAI core: x86-64 CPU feature detection (CPUID/XGETBV). Environment independent. */
#ifndef POCKETAI_CPU_H
#define POCKETAI_CPU_H
#include <stdint.h>

typedef struct {
    char vendor[13];
    char brand[49];
    uint32_t family, model, stepping;
    uint32_t max_leaf, max_ext_leaf;
    uint8_t sse2, sse41, sse42, avx, avx2, fma, avx512f, avx512bw, avx512vl, avx512_vnni;
    uint8_t f16c, bmi2, popcnt;
    uint8_t os_avx;       /* OS/firmware enabled YMM state in XCR0 (required before using AVX/AVX2) */
    uint8_t os_avx512;    /* OS/firmware enabled opmask+ZMM state in XCR0 */
    uint8_t hypervisor;
} cpu_info_t;

void cpu_detect(cpu_info_t *out);

/* Highest SIMD tier that is both reported by CPUID and enabled in XCR0. */
const char *cpu_best_simd(const cpu_info_t *c);

/* RING 0 ONLY (e.g. inside a UEFI app): if the CPU has AVX but firmware left XCR0/CR4.OSXSAVE off, sets CR4.OSXSAVE and
 * enables x87|SSE|AVX state via XSETBV, then re-detects. Returns 1 if YMM state is usable afterwards. NEVER call from a hosted OS process. */
int cpu_enable_avx_ring0(cpu_info_t *c);

#endif
