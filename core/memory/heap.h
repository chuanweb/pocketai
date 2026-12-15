/* PocketAI core: first-fit heap with coalescing. Environment independent (UEFI or hosted). */
#ifndef POCKETAI_HEAP_H
#define POCKETAI_HEAP_H
#include <stddef.h>
#include <stdint.h>

typedef struct { size_t total, used, peak, blocks_free; } heap_stats_t;

/* Takes ownership of [base, base+size). base should be 16-byte aligned. Returns 0 on success. */
int   heap_init(void *base, size_t size);
void *heap_alloc(size_t size);            /* 16-byte aligned, NULL on failure */
void *heap_calloc(size_t size);
void  heap_free(void *p);
int   heap_check(void);                   /* walks all blocks; 0 = consistent */
void  heap_stats(heap_stats_t *out);

#endif
