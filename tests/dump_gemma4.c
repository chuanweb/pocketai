/* Dev tool: runs token ids (binary i32 file) through the gemma4 runtime and writes logits (f32 [n][vocab]).
 * Usage: dump_gemma4 model.gguf ids.bin out.bin [avx2:0|1] [heap_mb] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/memory/heap.h"
#include "../runtime/model/gguf.h"
#include "../runtime/inference/gemma4.h"
#include "../runtime/operators/quant.h"
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    FILE *f = fopen(argv[1], "rb"); _fseeki64(f, 0, SEEK_END); size_t len = (size_t)_ftelli64(f); _fseeki64(f, 0, SEEK_SET);   /* long is 32-bit on Windows */
    uint8_t *file = malloc(len); if (!file || fread(file, 1, len, f) != len) { puts("read failed"); return 2; } fclose(f);
    FILE *fi = fopen(argv[2], "rb"); int ids[4096]; int n = (int)fread(ids, 4, 4096, fi); fclose(fi);
    if (argc > 4) quant_set_avx2(atoi(argv[4]));
    size_t hs = (size_t)(argc > 5 ? atoi(argv[5]) : 256) << 20; heap_init(malloc(hs), hs);
    gguf_info_t *info = malloc(sizeof *info); gguf_tensor_t *ts = malloc(700 * sizeof *ts);
    int rc = gguf_parse(file, len, info, ts, 700); if (rc) { printf("gguf %s\n", gguf_strerror(rc)); return 1; }
    g4_t m; if (g4_load(&m, file, len, info, ts, info->n_tensors_stored, 256)) { printf("load: %s\n", g4_error()); return 1; }
    printf("loaded: %d layers, vocab %d, first_shared %d\n", m.n_layers, m.vocab, m.first_shared);
    FILE *o = fopen(argv[3], "wb");
    for (int i = 0; i < n; i++) { float *lg = g4_forward(&m, ids[i], i); if (!lg) { puts("forward failed"); return 1; } fwrite(lg, 4, (size_t)m.vocab, o); printf("pos %d done\n", i); fflush(stdout); }
    fclose(o); return 0;
}
