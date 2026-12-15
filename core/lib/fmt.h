/* PocketAI core: tiny freestanding formatter (no libc). Hosted-testable. */
#ifndef POCKETAI_FMT_H
#define POCKETAI_FMT_H
#include <stddef.h>
#include <stdarg.h>

/* Supports: %s %c %d %u %x %X with optional 0/width and l/ll modifiers, %p, %%.
 * Always NUL-terminates when n > 0. Returns number of chars written (excluding NUL, truncated). */
int pk_vsnprintf(char *buf, size_t n, const char *fmt, va_list ap);
int pk_snprintf(char *buf, size_t n, const char *fmt, ...);

#endif
