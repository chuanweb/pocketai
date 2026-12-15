/* Dev tool: tokenizes a chat prompt, runs every position through PocketAI, writes ids + logits for comparison with PyTorch.
 * Usage: dump_logits model.gguf out.bin ["message"] [avx2:0|1]   out.bin = u32 n, i32 ids[n], f32 logits[n][vocab] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/memory/heap.h"
#include "../runtime/model/gguf.h"
#include "../runtime/inference/llama.h"
#include "../runtime/operators/quant.h"
#include "../runtime/tokenizer/tokenizer.h"
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *msg = argc > 3 ? argv[3] : "What is the capital of France?"; if (argc > 4) quant_set_avx2(atoi(argv[4]));
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); size_t len = (size_t)ftell(f); fseek(f, 0, SEEK_SET); uint8_t *file = malloc(len); if (fread(file, 1, len, f) != len) return 2; fclose(f);
    size_t hs = 128u << 20; heap_init(malloc(hs), hs);
    gguf_info_t *info = malloc(sizeof *info); gguf_tensor_t *ts = malloc(400 * sizeof *ts);
    if (gguf_parse(file, len, info, ts, 400)) return 1;
    tokenizer_t tk; if (tok_init(&tk, file, len, info)) return 1;
    llama_t m; if (llama_load(&m, file, len, info, ts, info->n_tensors_stored, 512)) { printf("%s\n", llama_error()); return 1; }
    char prompt[1024]; snprintf(prompt, sizeof prompt, "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", msg);
    int ids[512]; int n = tok_encode(&tk, prompt, strlen(prompt), ids, 512);
    FILE *o = fopen(argv[2], "wb"); uint32_t un = (uint32_t)n; fwrite(&un, 4, 1, o); fwrite(ids, 4, (size_t)n, o);
    for (int i = 0; i < n; i++) { float *lg = llama_forward(&m, ids[i], i); fwrite(lg, 4, (size_t)m.vocab, o); }
    fclose(o); printf("wrote %d positions\n", n); return 0;
}
