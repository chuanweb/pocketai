/* Hosted: real pretrained model (SmolLM2-135M-Instruct Q8_0). Usage: test_model <model.gguf> <tok_cases.bin> [max_new_tokens] ["user message"]
 * Verifies the BPE tokenizer against HuggingFace `tokenizers` output, then runs chat generation with the freestanding runtime. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../core/memory/heap.h"
#include "../runtime/model/gguf.h"
#include "../runtime/inference/llama.h"
#include "../runtime/inference/sampler.h"
#include "../runtime/tokenizer/tokenizer.h"

static int fails, checks;
#define CHECK(c) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)
static uint8_t *slurp(const char *p, size_t *n) { FILE *f = fopen(p, "rb"); if (!f) return NULL; fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET); uint8_t *b = malloc(*n); if (fread(b, 1, *n, f) != *n) return NULL; fclose(f); return b; }

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: test_model model.gguf tok_cases.bin [n] [message]\n"); return 2; }
    int nnew = argc > 3 ? atoi(argv[3]) : 30; const char *msg = argc > 4 ? argv[4] : "What is the capital of France?";
    size_t len, clen; uint8_t *file = slurp(argv[1], &len), *cases = slurp(argv[2], &clen);
    if (!file || !cases) { printf("cannot read inputs\n"); return 2; }
    size_t hs = 128u << 20; heap_init(malloc(hs), hs);
    gguf_info_t *info = malloc(sizeof *info); gguf_tensor_t *ts = malloc(400 * sizeof *ts);
    int rc = gguf_parse(file, len, info, ts, 400); CHECK(rc == GGUF_OK); if (rc) { printf("gguf: %s\n", gguf_strerror(rc)); return 1; }
    printf("model '%s' arch=%s tok=%s/%s tensors=%u\n", info->name, info->arch, info->tok_model, info->tok_pre, (unsigned)info->tensor_count);
    tokenizer_t tk; CHECK(tok_init(&tk, file, len, info) == 0); CHECK(tk.bpe == 1 && tk.n == 49152 && tk.n_merges == 48900);
    /* --- tokenizer vs HF reference --- */
    uint32_t nc = *(uint32_t *)cases; const uint8_t *p = cases + 4; int bad = 0;
    for (uint32_t c = 0; c < nc; c++) {
        uint32_t tl = *(uint32_t *)p; const char *text = (const char *)p + 4; p += 4 + tl; uint32_t ni = *(uint32_t *)p; const int32_t *ref = (const int32_t *)(p + 4); p += 4 + 4 * ni;
        int *ids = malloc((ni + 8) * sizeof(int) + 4096 * 4); int n = tok_encode(&tk, text, tl, ids, (int)ni + 1000);
        int ok = (n == (int)ni) && !memcmp(ids, ref, ni * 4);
        if (!ok) { bad++; printf("  tokenizer MISMATCH case %u (%.40s): got %d ids, ref %u\n", c, text, n, ni); for (int i = 0; i < n && i < 12; i++) printf(" %d", ids[i]); printf(" | ref:"); for (uint32_t i = 0; i < ni && i < 12; i++) printf(" %d", ref[i]); printf("\n"); }
        else { char out[8192]; int o = 0; for (int i = 0; i < n; i++) o += tok_decode(&tk, ids[i], out + o, (int)sizeof out - o); out[o] = 0; if (o != (int)tl || memcmp(out, text, tl)) { bad++; printf("  decode round-trip mismatch case %u\n", c); } }
        free(ids);
    }
    printf("  tokenizer: %u/%u cases identical to HuggingFace tokenizers (+ decode round-trip)\n", nc - (uint32_t)bad, nc); CHECK(bad == 0);
    /* --- model --- */
    llama_t m; rc = llama_load(&m, file, len, info, ts, info->n_tensors_stored, 512); if (rc) printf("load: %s\n", llama_error()); CHECK(rc == 0); if (rc) return 1;
    printf("  dim %d layers %d heads %d/%d vocab %d ctx(cap) %d tied=%d\n", m.dim, m.n_layers, m.n_heads, m.n_kv_heads, m.vocab, m.ctx, m.tied);
    char prompt[1024]; snprintf(prompt, sizeof prompt, "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", msg);
    int ids[512]; int np = 0; if (tk.add_bos && tk.bos >= 0) ids[np++] = tk.bos; int n = tok_encode(&tk, prompt, strlen(prompt), ids + np, 400); CHECK(n > 0); np += n;
    clock_t t0 = clock(); float *lg = NULL; int pos = 0; for (; pos < np; pos++) lg = llama_forward(&m, ids[pos], pos);
    double tp = (double)(clock() - t0) / CLOCKS_PER_SEC; sampler_t sp; sampler_init(&sp, 0, 0, 1);
    printf("  prompt %d tokens in %.2fs. assistant: ", np, tp); clock_t g0 = clock(); int gen = 0, finite = 1; char piece[64];
    while (gen < nnew && pos < m.ctx) {
        for (int i = 0; i < m.vocab; i++) if (!isfinite(lg[i])) finite = 0;
        int next = sampler_pick(&sp, lg, m.vocab); if (next == tk.eos) break;
        tok_decode(&tk, next, piece, sizeof piece); fputs(piece, stdout); fflush(stdout); gen++; lg = llama_forward(&m, next, pos++);
    }
    double tg = (double)(clock() - g0) / CLOCKS_PER_SEC; printf("\n  generated %d tokens in %.2fs (%.1f tok/s, scalar C, host)\n", gen, tg, gen / (tg > 0 ? tg : 1)); CHECK(finite); CHECK(gen > 0);
    printf("%d checks, %d failures\n", checks, fails); return fails ? 1 : 0;
}
