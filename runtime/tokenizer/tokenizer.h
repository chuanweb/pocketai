/* PocketAI runtime: tokenizer interface.
 * Two implementations selected from GGUF metadata:
 *  - GPT-2 style byte-level BPE (tokenizer.ggml.model == "gpt2", uses tokenizer.ggml.merges). Pre-tokenisation follows the
 *    GPT-2 regex with digits split individually (SmolLM). Non-ASCII UTF-8 bytes are treated as letters (no Unicode tables).
 *  - greedy longest-match over the vocab (only meant for the toy model). */
#ifndef POCKETAI_TOKENIZER_H
#define POCKETAI_TOKENIZER_H
#include <stdint.h>
#include <stddef.h>
#include "../model/gguf.h"

typedef struct {
    uint32_t n; const uint8_t **str; uint32_t *len; int32_t *table; uint32_t table_size, max_len;
    int bos, eos, add_bos;
    int bpe, spm;                    /* bpe: GPT-2 byte-level; spm: gemma4-style (space -> U+2581, byte fallback <0xXX>) */
    uint32_t n_merges, mtable_size; const uint8_t **mstr; uint32_t *mlen; int32_t *mtable;
    uint16_t byte2cp[256]; int16_t cp2byte[340];
} tokenizer_t;

int  tok_init(tokenizer_t *t, const uint8_t *file, size_t len, const gguf_info_t *info);   /* 0 ok */
int  tok_encode(const tokenizer_t *t, const char *text, size_t n, int *out, int cap);         /* count, or -1 if cap too small / unencodable */
int  tok_decode(const tokenizer_t *t, int id, char *out, int cap);                             /* bytes written (NUL added if room) */
int  tok_lookup(const tokenizer_t *t, const char *s, size_t n);                                /* exact vocab entry -> id or -1 */
void tok_free(tokenizer_t *t);
#endif
