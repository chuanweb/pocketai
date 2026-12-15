/* PocketAI runtime: chat-template + model-manifest helpers (pure, freestanding, host-testable). */
#ifndef POCKETAI_CHAT_H
#define POCKETAI_CHAT_H
#include <stddef.h>

/* ChatML turn as used by SmolLM2-Instruct. `system` is NULL for follow-up turns (the KV cache already holds it).
 * Writes "[<|im_start|>system\nS<|im_end|>\n]<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n".
 * Returns length, or -1 if it does not fit in `n` (nothing useful written). */
int chat_format_turn(char *out, size_t n, const char *system, const char *user);

/* Gemma 4 turn: "<|turn>user\nU<turn|>\n<|turn>model\n" (BOS is added by the caller on the first turn). Returns length or -1. */
int chat_format_turn_gemma(char *out, size_t n, const char *user);

/* Looks `name` up in a sha256sum-style manifest ("<64 hex>  name" or "<64 hex> *name", '#' comments, CRLF ok,
 * name compared case-insensitively, any leading path ignored). On success copies 64 lowercase hex chars + NUL to hex. */
int manifest_lookup(const char *text, size_t len, const char *name, char hex[65]);

/* Case-insensitive compare of two 64-char hex digests. */
int hex_equal(const char *a, const char *b);

/* Returns pointer to the last path component (after '/' or '\\'). */
const char *path_basename(const char *p);
#endif
