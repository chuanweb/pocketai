/* PocketAI core: logging with a pluggable sink + in-memory ring buffer (for later save to LOGS/). */
#ifndef POCKETAI_LOG_H
#define POCKETAI_LOG_H
#include <stddef.h>

typedef enum { LOG_DEBUG, LOG_INFO, LOG_WARN, LOG_ERROR } log_level_t;
typedef void (*log_sink_t)(log_level_t lvl, const char *line);

void log_set_sink(log_sink_t sink);
void log_set_min_level(log_level_t lvl);
void log_write(log_level_t lvl, const char *fmt, ...);
size_t log_ring_read(char *out, size_t n);   /* copies the retained log text, NUL-terminated */

#define LOGI(...) log_write(LOG_INFO,  __VA_ARGS__)
#define LOGW(...) log_write(LOG_WARN,  __VA_ARGS__)
#define LOGE(...) log_write(LOG_ERROR, __VA_ARGS__)

#endif
