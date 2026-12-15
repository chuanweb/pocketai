#include "sampler.h"
#include "../tensor/tensor.h"
#include "../../core/memory/heap.h"

void sampler_init(sampler_t *s, float t, int k, uint64_t seed) { s->temperature = t; s->top_k = k; s->rng = seed ? seed : 0x9E3779B97F4A7C15ull; }
static float rnd(sampler_t *s) { s->rng ^= s->rng << 13; s->rng ^= s->rng >> 7; s->rng ^= s->rng << 17; return (float)(s->rng >> 40) / 16777216.0f; }

int sampler_pick(sampler_t *s, float *lg, int n) {
    int best = 0; for (int i = 1; i < n; i++) if (lg[i] > lg[best]) best = i;
    if (s->temperature <= 0.0f) return best;
    int k = (s->top_k > 0 && s->top_k < n) ? s->top_k : n;
    int *idx = heap_alloc((size_t)k * sizeof(int)); if (!idx) return best;
    float *pr = heap_alloc((size_t)k * sizeof(float)); if (!pr) { heap_free(idx); return best; }
    int cnt = 0;                                            /* keep k largest (simple insertion into sorted prefix) */
    for (int i = 0; i < n; i++) {
        if (cnt == k && lg[i] <= lg[idx[k - 1]]) continue;
        int p = cnt < k ? cnt++ : k - 1;
        while (p > 0 && lg[idx[p - 1]] < lg[i]) { idx[p] = idx[p - 1]; p--; }
        idx[p] = i;
    }
    for (int i = 0; i < cnt; i++) pr[i] = lg[idx[i]] / s->temperature;
    softmax(pr, (size_t)cnt);
    float r = rnd(s), acc = 0; int pick = idx[cnt - 1];
    for (int i = 0; i < cnt; i++) { acc += pr[i]; if (r < acc) { pick = idx[i]; break; } }
    heap_free(idx); heap_free(pr); return pick;
}
