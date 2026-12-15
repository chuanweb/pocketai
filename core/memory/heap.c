#include "heap.h"

/* Block header (32 bytes keeps payload 16-byte aligned). Blocks are contiguous: next = this + 1 header + size. */
#define MAGIC_USED 0x5041434bU  /* "PACK" */
#define MAGIC_FREE 0x46524545U  /* "FREE" */
typedef struct blk { uint32_t magic; uint32_t pad; size_t size; size_t prev_size; size_t pad2; } blk_t;

static uint8_t *g_base;
static size_t   g_total, g_used, g_peak;

static blk_t *next_of(blk_t *b) {
    uint8_t *n = (uint8_t *)(b + 1) + b->size;
    return (n >= g_base + g_total) ? NULL : (blk_t *)n;
}

int heap_init(void *base, size_t size) {
    uintptr_t a = ((uintptr_t)base + 15) & ~(uintptr_t)15;
    size -= (size_t)(a - (uintptr_t)base);
    size &= ~(size_t)15;
    if (size < sizeof(blk_t) + 16) return -1;
    g_base = (uint8_t *)a; g_total = size; g_used = g_peak = 0;
    blk_t *b = (blk_t *)g_base;
    b->magic = MAGIC_FREE; b->size = size - sizeof(blk_t); b->prev_size = 0;
    return 0;
}

void *heap_alloc(size_t size) {
    if (!g_base || size == 0) return NULL;
    size = (size + 15) & ~(size_t)15;
    for (blk_t *b = (blk_t *)g_base; b; b = next_of(b)) {
        if (b->magic != MAGIC_FREE || b->size < size) continue;
        if (b->size >= size + sizeof(blk_t) + 16) {            /* split */
            blk_t *r = (blk_t *)((uint8_t *)(b + 1) + size);
            r->magic = MAGIC_FREE; r->size = b->size - size - sizeof(blk_t); r->prev_size = size;
            blk_t *after = next_of(r);
            if (after) after->prev_size = r->size;
            b->size = size;
        }
        b->magic = MAGIC_USED;
        g_used += b->size;
        if (g_used > g_peak) g_peak = g_used;
        return b + 1;
    }
    return NULL;
}

void *heap_calloc(size_t size) {
    uint8_t *p = heap_alloc(size);
    if (p) { size_t n = (size + 15) & ~(size_t)15; for (size_t i = 0; i < n; i++) p[i] = 0; }
    return p;
}

void heap_free(void *p) {
    if (!p) return;
    blk_t *b = (blk_t *)p - 1;
    if (b->magic != MAGIC_USED) return;                         /* double free / corruption: ignore */
    b->magic = MAGIC_FREE; g_used -= b->size;
    blk_t *n = next_of(b);
    if (n && n->magic == MAGIC_FREE) {                          /* merge with next */
        b->size += sizeof(blk_t) + n->size;
        blk_t *nn = next_of(b); if (nn) nn->prev_size = b->size;
    }
    if (b->prev_size && (uint8_t *)b > g_base) {                /* merge with previous */
        blk_t *pv = (blk_t *)((uint8_t *)b - sizeof(blk_t) - b->prev_size);
        if (pv->magic == MAGIC_FREE) {
            pv->size += sizeof(blk_t) + b->size;
            blk_t *nn = next_of(pv); if (nn) nn->prev_size = pv->size;
        }
    }
}

int heap_check(void) {
    size_t seen = 0, prev = 0;
    for (blk_t *b = (blk_t *)g_base; b; b = next_of(b)) {
        if (b->magic != MAGIC_USED && b->magic != MAGIC_FREE) return -1;
        if (b->prev_size != prev) return -2;
        seen += sizeof(blk_t) + b->size; prev = b->size;
    }
    return seen == g_total ? 0 : -3;
}

void heap_stats(heap_stats_t *o) {
    o->total = g_total; o->used = g_used; o->peak = g_peak; o->blocks_free = 0;
    for (blk_t *b = (blk_t *)g_base; b; b = next_of(b)) if (b->magic == MAGIC_FREE) o->blocks_free++;
}
