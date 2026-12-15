/* PocketAI core: tiny key=value config parser (CONFIG/POCKETAI.CFG). '#' starts a comment line. Keys are case-insensitive. */
#ifndef POCKETAI_CONFIG_H
#define POCKETAI_CONFIG_H
#include <stddef.h>
#define CFG_MAX 32
typedef struct { char key[32]; char val[160]; } cfg_entry_t;
typedef struct { cfg_entry_t e[CFG_MAX]; int n; int dropped; } config_t;

void        config_parse(config_t *c, const char *text, size_t len);   /* later duplicates override earlier */
const char *config_get(const config_t *c, const char *key, const char *def);
long        config_get_int(const config_t *c, const char *key, long def, long lo, long hi);   /* clamps; def if absent/invalid */
#endif
