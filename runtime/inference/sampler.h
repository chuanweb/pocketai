#ifndef POCKETAI_SAMPLER_H
#define POCKETAI_SAMPLER_H
#include <stdint.h>
typedef struct { float temperature; int top_k; uint64_t rng; } sampler_t;
void sampler_init(sampler_t *s, float temperature, int top_k, uint64_t seed);
int  sampler_pick(sampler_t *s, float *logits, int n);      /* temperature<=0 -> argmax. Modifies logits. */
#endif
