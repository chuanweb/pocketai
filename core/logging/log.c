#include "log.h"
#include "../lib/fmt.h"
#include <stdarg.h>

#define RING 4096
static char g_ring[RING]; static size_t g_head, g_count;   /* circular byte buffer */
static log_sink_t g_sink; static log_level_t g_min = LOG_INFO;

void log_set_sink(log_sink_t s) { g_sink = s; }
void log_set_min_level(log_level_t l) { g_min = l; }

static void ring_put(const char *s) {
    for (; *s; s++) { g_ring[g_head] = *s; g_head = (g_head + 1) % RING; if (g_count < RING) g_count++; }
}

void log_write(log_level_t lvl, const char *fmt, ...) {
    if (lvl < g_min) return;
    static const char *tag[] = { "DBG", "INF", "WRN", "ERR" };
    char line[256];
    int n = pk_snprintf(line, sizeof line, "[%s] ", tag[lvl]);
    va_list ap; va_start(ap, fmt);
    pk_vsnprintf(line + n, sizeof line - (size_t)n - 2, fmt, ap);
    va_end(ap);
    ring_put(line); ring_put("\n");
    if (g_sink) g_sink(lvl, line);
}

size_t log_ring_read(char *out, size_t n) {
    if (n == 0) return 0;
    size_t cnt = g_count < n - 1 ? g_count : n - 1;
    size_t start = (g_head + RING - cnt) % RING;
    for (size_t i = 0; i < cnt; i++) out[i] = g_ring[(start + i) % RING];
    out[cnt] = 0;
    return cnt;
}
