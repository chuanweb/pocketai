/* Hosted unit tests for environment-independent core modules. Build/run: python tools/testing/run_tests.py */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/lib/fmt.h"
#include "../core/memory/heap.h"
#include "../core/hardware/cpu.h"
#include "../core/logging/log.h"
#include "../core/lib/sha256.h"
#include "../core/lib/config.h"

static int fails, checks;
#define CHECK(c) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)

static void test_fmt(void) {
    char b[64];
    pk_snprintf(b, sizeof b, "%s|%d|%u|%x|%04X|%c|%%", "hi", -42, 7u, 255u, 0xabu, 'z'); CHECK(!strcmp(b, "hi|-42|7|ff|00AB|z|%"));
    pk_snprintf(b, sizeof b, "%llu", 18446744073709551615ULL); CHECK(!strcmp(b, "18446744073709551615"));
    pk_snprintf(b, sizeof b, "%5d|%-3s", 42, "x"); CHECK(!strcmp(b, "   42|x  "));
    int n = pk_snprintf(b, 5, "%s", "truncated"); CHECK(n == 4 && !strcmp(b, "trun"));
    pk_snprintf(b, sizeof b, "%s", (char *)0); CHECK(!strcmp(b, "(null)"));
    pk_snprintf(b, sizeof b, "%lld", -9000000000LL); CHECK(!strcmp(b, "-9000000000"));
}

static void test_heap(void) {
    size_t sz = 1 << 20; void *arena = malloc(sz); CHECK(heap_init(arena, sz) == 0);
    void *p[200]; srand(1);
    for (int round = 0; round < 20; round++) {
        for (int i = 0; i < 200; i++) { size_t s = 1 + (size_t)(rand() % 3000); p[i] = heap_alloc(s); CHECK(p[i] != NULL); CHECK(((uintptr_t)p[i] & 15) == 0); memset(p[i], i, s); }
        CHECK(heap_check() == 0);
        for (int i = 0; i < 200; i += 3) heap_free(p[i]);
        for (int i = 1; i < 200; i += 3) heap_free(p[i]);
        for (int i = 2; i < 200; i += 3) heap_free(p[i]);
        CHECK(heap_check() == 0);
    }
    heap_stats_t st; heap_stats(&st);
    CHECK(st.used == 0 && st.blocks_free == 1);          /* full coalescing back to one block */
    CHECK(heap_alloc(sz) == NULL);                        /* bigger than arena */
    void *big = heap_alloc(sz - 64); CHECK(big != NULL); heap_free(big); heap_free(big); /* double free is ignored */
    CHECK(heap_check() == 0);
    uint8_t *z = heap_calloc(100); int allz = 1; for (int i = 0; i < 100; i++) if (z[i]) allz = 0; CHECK(allz);
    free(arena);
}

static void test_cpu(void) {
    cpu_info_t c; cpu_detect(&c);
    printf("  host CPU: %s | %s | best SIMD %s\n", c.vendor, c.brand, cpu_best_simd(&c));
    CHECK(strlen(c.vendor) == 12); CHECK(c.sse2 == 1);   /* mandatory on x86-64 */
    CHECK(c.avx2 ? c.avx : 1);
}

static char last[256];
static void sink(log_level_t l, const char *s) { (void)l; strncpy(last, s, sizeof last - 1); }
static void test_log(void) {
    log_set_sink(sink); LOGI("value=%d", 5); CHECK(!strcmp(last, "[INF] value=5"));
    char out[128]; log_ring_read(out, sizeof out); CHECK(strstr(out, "value=5") != NULL);
}

static void sha_of(const void *d, size_t n, size_t chunk, char hex[65]) {
    sha256_t c; uint8_t o[32]; sha256_init(&c);
    for (size_t i = 0; i < n; i += chunk) sha256_update(&c, (const uint8_t *)d + i, n - i < chunk ? n - i : chunk);
    sha256_final(&c, o); sha256_hex(o, hex);
}
static void test_sha_cfg(void) {
    char h[65];
    sha_of("", 0, 1, h); CHECK(!strcmp(h, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    sha_of("abc", 3, 3, h); CHECK(!strcmp(h, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    const char *two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    sha_of(two, strlen(two), 7, h); CHECK(!strcmp(h, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
    char *mil = malloc(1000000); memset(mil, 'a', 1000000);
    sha_of(mil, 1000000, 4096, h); CHECK(!strcmp(h, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    sha_of(mil, 1000000, 63, h); CHECK(!strcmp(h, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    free(mil);
    config_t c; const char *t = "# comment\r\nModel = A.GGUF \r\nmax_tokens=200\nbad line\nTEMP=-5\nmodel=B.GGUF\n  x = \n=nokey\nn=12abc";
    config_parse(&c, t, strlen(t));
    CHECK(!strcmp(config_get(&c, "MODEL", ""), "B.GGUF"));
    CHECK(config_get_int(&c, "max_tokens", 1, 1, 100) == 100);
    CHECK(config_get_int(&c, "temp", 7, -3, 3) == -3);
    CHECK(config_get_int(&c, "n", 9, 0, 99) == 9);
    CHECK(config_get_int(&c, "missing", 5, 0, 9) == 5);
    CHECK(!strcmp(config_get(&c, "x", "d"), ""));
    CHECK(!strcmp(config_get(&c, "zzz", "dflt"), "dflt"));
    config_parse(&c, "a = on   # why\nb=x#y\nc = # only comment\n", 42); CHECK(!strcmp(config_get(&c, "a", ""), "on") && !strcmp(config_get(&c, "b", ""), "x#y") && !strcmp(config_get(&c, "c", "d"), ""));
    config_parse(&c, "", 0); CHECK(c.n == 0);
}

int main(void) {
    test_sha_cfg(); test_fmt(); test_heap(); test_cpu(); test_log();
    printf("%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
