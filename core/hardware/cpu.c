#include "cpu.h"
#include <stddef.h>

static void cpuid(uint32_t leaf, uint32_t sub, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    __asm__ volatile("cpuid" : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d) : "a"(leaf), "c"(sub));
}

static uint64_t xgetbv0(void) {
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
}

static void put32(char *dst, uint32_t v) { for (int i = 0; i < 4; i++) dst[i] = (char)(v >> (8 * i)); }

void cpu_detect(cpu_info_t *o) {
    uint32_t a, b, c, d;
    for (size_t i = 0; i < sizeof *o; i++) ((uint8_t *)o)[i] = 0;

    cpuid(0, 0, &a, &b, &c, &d);
    o->max_leaf = a;
    put32(o->vendor, b); put32(o->vendor + 4, d); put32(o->vendor + 8, c);

    cpuid(0x80000000u, 0, &a, &b, &c, &d);
    o->max_ext_leaf = a;
    if (o->max_ext_leaf >= 0x80000004u) {
        for (uint32_t i = 0; i < 3; i++) {
            cpuid(0x80000002u + i, 0, &a, &b, &c, &d);
            put32(o->brand + 16 * i, a); put32(o->brand + 16 * i + 4, b);
            put32(o->brand + 16 * i + 8, c); put32(o->brand + 16 * i + 12, d);
        }
        const char *s = o->brand; while (*s == ' ') s++;           /* trim leading spaces */
        if (s != o->brand) { char *w = o->brand; while ((*w++ = *s++)) {} }
    }

    uint32_t ecx1 = 0, edx1 = 0;
    if (o->max_leaf >= 1) {
        cpuid(1, 0, &a, &b, &ecx1, &edx1);
        o->stepping = a & 0xf;
        uint32_t fam = (a >> 8) & 0xf, mod = (a >> 4) & 0xf;
        if (fam == 0xf) fam += (a >> 20) & 0xff;
        if (fam == 0x6 || fam == 0xf) mod |= ((a >> 16) & 0xf) << 4;
        o->family = fam; o->model = mod;
        o->sse2 = (edx1 >> 26) & 1; o->sse41 = (ecx1 >> 19) & 1; o->sse42 = (ecx1 >> 20) & 1;
        o->popcnt = (ecx1 >> 23) & 1; o->fma = (ecx1 >> 12) & 1; o->f16c = (ecx1 >> 29) & 1;
        o->avx = (ecx1 >> 28) & 1; o->hypervisor = (ecx1 >> 31) & 1;
    }

    int osxsave = (ecx1 >> 27) & 1;
    uint64_t xcr0 = osxsave ? xgetbv0() : 0;
    o->os_avx    = osxsave && ((xcr0 & 0x6) == 0x6);
    o->os_avx512 = o->os_avx && ((xcr0 & 0xE0) == 0xE0);

    if (o->max_leaf >= 7) {
        uint32_t ebx7, ecx7;
        cpuid(7, 0, &a, &ebx7, &ecx7, &d);
        o->avx2 = (ebx7 >> 5) & 1; o->bmi2 = (ebx7 >> 8) & 1;
        o->avx512f = (ebx7 >> 16) & 1; o->avx512bw = (ebx7 >> 30) & 1; o->avx512vl = (ebx7 >> 31) & 1;
        o->avx512_vnni = (ecx7 >> 11) & 1;
    }
}

const char *cpu_best_simd(const cpu_info_t *c) {
    if (c->avx512f && c->os_avx512) return "AVX-512";
    if (c->avx2 && c->os_avx)       return "AVX2";
    if (c->avx && c->os_avx)        return "AVX";
    if (c->sse42)                   return "SSE4.2";
    if (c->sse2)                    return "SSE2";
    return "scalar";
}

int cpu_enable_avx_ring0(cpu_info_t *c) {
    uint32_t a, b, ecx, d;
    if (c->os_avx) return 1;
    cpuid(1, 0, &a, &b, &ecx, &d);
    if (!((ecx >> 26) & 1) || !((ecx >> 28) & 1)) return 0;               /* needs XSAVE and AVX */
    uint64_t cr4; __asm__ volatile("mov %%cr4, %0" : "=r"(cr4));
    if (!(cr4 & (1ull << 18))) { cr4 |= 1ull << 18; __asm__ volatile("mov %0, %%cr4" : : "r"(cr4) : "memory"); }
    uint64_t x = xgetbv0() | 7;                                            /* x87 | SSE | AVX */
    __asm__ volatile("xsetbv" : : "a"((uint32_t)x), "d"((uint32_t)(x >> 32)), "c"(0) : "memory");
    cpu_detect(c);
    return c->os_avx;
}
