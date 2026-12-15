/* PocketAI core: file access abstraction. UEFI, hosted tests, and future drivers each provide one fs_ops_t. */
#ifndef POCKETAI_FS_H
#define POCKETAI_FS_H
#include <stddef.h>
typedef struct {
    /* Reads whole file into memory obtained from heap_alloc (caller heap_free()s). Returns NULL on failure. */
    unsigned char *(*read_file)(const char *path, size_t *len);
} fs_ops_t;
#endif
