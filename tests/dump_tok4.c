/* Dev tool: encodes each line of a UTF-8 text file with the gemma4 tokenizer; prints ids per line.
 * Usage: dump_tok4 model.gguf lines.txt   (only the first 96 MB of the model are read: header + vocab) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/memory/heap.h"
#include "../runtime/tokenizer/tokenizer.h"
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); size_t len = 96u << 20; uint8_t *file = malloc(len); len = fread(file, 1, len, f); fclose(f);
    size_t hs = 512u << 20; heap_init(malloc(hs), hs);
    gguf_info_t *info = calloc(1, sizeof *info); gguf_tensor_t *ts = malloc(700 * sizeof *ts);
    int rc = gguf_parse(file, len, info, ts, 700); if (rc) { printf("gguf %s\n", gguf_strerror(rc)); return 1; }
    tokenizer_t t; if (tok_init(&t, file, len, info)) { puts("tok_init failed"); return 1; }
    fprintf(stderr, "spm=%d bpe=%d tokens=%u merges=%u bos=%d\n", t.spm, t.bpe, t.n, t.n_merges, t.bos);
    FILE *in = fopen(argv[2], "rb"); char line[8192];
    while (fgets(line, sizeof line, in)) {
        size_t n = strlen(line); while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) n--;
        /* a literal backslash-n in the file stands for a newline */
        char buf[8192]; size_t m = 0; for (size_t i = 0; i < n; i++) { if (line[i] == '\\' && i + 1 < n && line[i + 1] == 'n') { buf[m++] = '\n'; i++; } else buf[m++] = line[i]; }
        int ids[2048]; int c = tok_encode(&t, buf, m, ids, 2048);
        printf("%d", c); for (int i = 0; i < c; i++) printf(" %d", ids[i]); printf("\n");
    }
    return 0;
}
