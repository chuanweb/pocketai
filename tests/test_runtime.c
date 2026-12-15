/* Hosted tests for runtime/ (tensor ops, GGUF parser). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../runtime/tensor/tensor.h"
#include "../runtime/model/gguf.h"
#include "../runtime/inference/chat.h"

static int fails, checks;
#define CHECK(c) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)

static void test_tensor(void) {
    float worst = 0;
    for (float x = -80; x <= 80; x += 0.37f) { float e = (float)exp((double)x), g = pk_expf(x); float rel = fabsf(g - e) / e; if (rel > worst) worst = rel; }
    printf("  pk_expf worst rel error: %g\n", worst); CHECK(worst < 2e-6f);
    float a[6] = {1,2,3,4,5,6}, b[6] = {7,8,9,10,11,12}, c[4];
    mat_t A = {2,3,a}, B = {3,2,b}, C = {2,2,c}; mat_mul(&C, &A, &B);
    CHECK(c[0]==58 && c[1]==64 && c[2]==139 && c[3]==154);
    float v[3] = {1,0,-1}, o[2]; mat_vec(o, &A, v); CHECK(o[0]==-2 && o[1]==-2);
    float s[5] = {1000, 1001, 1002, 999, 1000}; softmax(s, 5); float sum = 0; for (int i = 0; i < 5; i++) { sum += s[i]; CHECK(s[i] >= 0 && s[i] == s[i]); } CHECK(fabsf(sum - 1) < 1e-5f); CHECK(s[2] > s[1] && s[1] > s[0]);
    float x[4] = {1,2,3,4}, w[4] = {1,1,1,1}, r[4]; rmsnorm(r, x, w, 4, 0); float ms = 0; for (int i = 0; i < 4; i++) ms += r[i]*r[i]; CHECK(fabsf(ms/4 - 1) < 1e-5f);
    float z[3] = {0, 10, -10}; silu(z, 3); CHECK(fabsf(z[0]) < 1e-6f && fabsf(z[1] - 10) < 1e-3f && fabsf(z[2]) < 1e-3f);
    float big[1000], d1 = 0; for (int i = 0; i < 1000; i++) big[i] = (float)(i % 7); for (int i = 0; i < 1000; i++) d1 += big[i]*big[i]; CHECK(fabsf(vec_dot(big, big, 1000) - d1) < 1.0f);
}

static size_t put_str(uint8_t *p, const char *s) { uint64_t n = strlen(s); memcpy(p, &n, 8); memcpy(p + 8, s, n); return 8 + n; }
static size_t build_gguf(uint8_t *p) {
    size_t o = 0; uint32_t v; uint64_t q;
    memcpy(p, "GGUF", 4); o = 4; v = 3; memcpy(p+o, &v, 4); o += 4;
    q = 2; memcpy(p+o, &q, 8); o += 8;          /* tensors */
    q = 4; memcpy(p+o, &q, 8); o += 8;          /* kv */
    o += put_str(p+o, "general.architecture"); v = 8; memcpy(p+o,&v,4); o += 4; o += put_str(p+o, "llama");
    o += put_str(p+o, "general.name");         v = 8; memcpy(p+o,&v,4); o += 4; o += put_str(p+o, "tiny");
    o += put_str(p+o, "tokenizer.ggml.tokens"); v = 9; memcpy(p+o,&v,4); o += 4; v = 8; memcpy(p+o,&v,4); o += 4; q = 2; memcpy(p+o,&q,8); o += 8; o += put_str(p+o,"a"); o += put_str(p+o,"bb");
    o += put_str(p+o, "llama.block_count");   v = 4; memcpy(p+o,&v,4); o += 4; v = 2; memcpy(p+o,&v,4); o += 4;
    o += put_str(p+o, "token_embd.weight"); v = 2; memcpy(p+o,&v,4); o += 4; q = 8; memcpy(p+o,&q,8); o += 8; q = 4; memcpy(p+o,&q,8); o += 8; v = 0; memcpy(p+o,&v,4); o += 4; q = 0; memcpy(p+o,&q,8); o += 8;
    o += put_str(p+o, "blk.0.attn_q.weight"); v = 1; memcpy(p+o,&v,4); o += 4; q = 64; memcpy(p+o,&q,8); o += 8; v = 12; memcpy(p+o,&v,4); o += 4; q = 128; memcpy(p+o,&q,8); o += 8;
    while (o % 32) p[o++] = 0; memset(p + o, 0, 512); return o + 512;
}

static void test_gguf(void) {
    uint8_t buf[2048]; size_t n = build_gguf(buf); gguf_info_t in; gguf_tensor_t t[4];
    CHECK(gguf_parse(buf, n, &in, t, 4) == GGUF_OK);
    CHECK(in.version == 3 && in.tensor_count == 2 && in.kv_count == 4 && !strcmp(in.arch, "llama") && !strcmp(in.name, "tiny") && in.n_tensors_stored == 2);
    CHECK(!strcmp(t[0].name, "token_embd.weight") && t[0].n_dims == 2 && t[0].dims[0] == 8 && t[0].dims[1] == 4 && t[0].type == 0 && gguf_tensor_bytes(&t[0]) == 128);
    CHECK(t[1].type == 12 && !strcmp(gguf_type_name(12), "Q4_K") && gguf_tensor_bytes(&t[1]) == 0 /* 64 elems not multiple of 256 */);
    CHECK(in.data_offset % 32 == 0 && in.data_offset <= n);
    CHECK(gguf_parse(buf, n, &in, NULL, 0) == GGUF_OK && in.n_tensors_stored == 0);
    /* every truncation must fail cleanly */
    size_t full_header = in.data_offset; int bad = 0;
    for (size_t l = 0; l < full_header; l++) if (gguf_parse(buf, l, &in, t, 4) == GGUF_OK) bad++;
    CHECK(bad == 0);
    uint8_t m[64]; memcpy(m, buf, 64); m[0] = 'X'; CHECK(gguf_parse(m, 64, &in, t, 4) == GGUF_E_MAGIC);
    memcpy(m, buf, 64); m[4] = 9; CHECK(gguf_parse(m, 64, &in, t, 4) == GGUF_E_VERSION);
    /* huge counts */
    uint8_t h[64]; memcpy(h, buf, 24); memset(h + 8, 0xff, 8); CHECK(gguf_parse(h, 24, &in, t, 4) == GGUF_E_LIMIT);
    /* fuzz: random corruption of the valid file must never crash / read out of bounds (run under ASan/UBSan) */
    srand(7);
    for (int it = 0; it < 20000; it++) { uint8_t f[2048]; memcpy(f, buf, n); int k = 1 + rand() % 6; while (k--) f[rand() % (int)full_header] = (uint8_t)rand(); gguf_parse(f, (size_t)(rand() % (int)n), &in, t, 4); gguf_parse(f, n, &in, t, 4); }
    CHECK(1);
}

static void test_chat(void) {
    char b[256];
    int n = chat_format_turn(b, sizeof b, "SYS", "hi");
    CHECK(n > 0 && !strcmp(b, "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"));
    n = chat_format_turn(b, sizeof b, NULL, "again"); CHECK(n > 0 && !strncmp(b, "<|im_start|>user\nagain", 22));
    CHECK(chat_format_turn(b, 20, "SYS", "hi") == -1);
    CHECK(chat_format_turn(b, 0, NULL, "x") == -1);
    char h[65]; const char *H1 = "ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789", *H2 = "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83";
    char man[512]; snprintf(man, sizeof man, "# models\r\n%s  Tiny.GGUF\r\n%s *SmolLM2-135M-Instruct-Q8_0.gguf\r\nshort  line\n", H1, H2);
    CHECK(manifest_lookup(man, strlen(man), "\\POCKETAI\\MODELS\\SMOLLM2-135M-INSTRUCT-Q8_0.GGUF", h) && !strcmp(h, H2));
    CHECK(manifest_lookup(man, strlen(man), "tiny.gguf", h) && hex_equal(h, H1) && h[0] == 'a');
    CHECK(!manifest_lookup(man, strlen(man), "absent.gguf", h));
    CHECK(!manifest_lookup("", 0, "x", h));
    CHECK(!strcmp(path_basename("a/b\\c.gguf"), "c.gguf") && !strcmp(path_basename("plain"), "plain"));
    CHECK(hex_equal(H1, H1) && !hex_equal(H1, H2));
}

int main(void) { test_tensor(); test_gguf(); test_chat(); printf("%d checks, %d failures\n", checks, fails); return fails ? 1 : 0; }
