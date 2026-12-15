/* PocketAI runtime: GGUF (v2/v3) header + tensor-table parser. Operates on a memory buffer, fully bounds-checked.
 * Does NOT dequantise or run anything. Metadata values are skipped except a few strings/ints. */
#ifndef POCKETAI_GGUF_H
#define POCKETAI_GGUF_H
#include <stdint.h>
#include <stddef.h>

#define GGUF_MAX_DIMS 4
#define GGUF_NAME_MAX 64

typedef struct { char name[GGUF_NAME_MAX]; uint32_t n_dims; uint64_t dims[GGUF_MAX_DIMS]; uint32_t type; uint64_t offset; } gguf_tensor_t;

#define GGUF_MAX_KV 48
typedef struct { char key[64]; uint32_t type; uint64_t u; double f; } gguf_kv_t;   /* numeric/bool metadata only */
typedef struct { uint64_t off, count; uint32_t elem_type; } gguf_array_t;           /* off = byte offset of first element in file */

typedef struct {
    uint32_t version; uint64_t kv_count, tensor_count, alignment, data_offset;
    char arch[32], name[64], tok_model[16], tok_pre[16];   /* tokenizer.ggml.model / .pre */
               /* general.architecture / general.name (empty if absent) */
    gguf_kv_t kv[GGUF_MAX_KV]; uint32_t n_kv;
    gguf_array_t tokens, scores, merges;  /* tokenizer.ggml.tokens / .scores / .merges (count 0 if absent) */
    uint32_t n_tensors_stored;          /* number of entries written to the caller's array */
} gguf_info_t;

enum { GGUF_OK = 0, GGUF_E_MAGIC = -1, GGUF_E_VERSION = -2, GGUF_E_TRUNC = -3, GGUF_E_FORMAT = -4, GGUF_E_LIMIT = -5 };

/* tensors may be NULL (cap 0): then only counts are returned. */
int gguf_parse(const uint8_t *buf, size_t len, gguf_info_t *info, gguf_tensor_t *tensors, size_t cap);
uint64_t gguf_get_u(const gguf_info_t *i, const char *key, uint64_t def);   /* integer/bool kv */
double   gguf_get_f(const gguf_info_t *i, const char *key, double def);     /* float kv (ints convert) */
const char *gguf_type_name(uint32_t t);
/* Bytes of tensor data for a known type, 0 if unknown. */
uint64_t gguf_tensor_bytes(const gguf_tensor_t *t);
const char *gguf_strerror(int e);
#endif
