/* libxpv4: a C API (init / query / free) around the portable XPv4 engine.
   The engine is included from its single source file with main renamed, so
   there is no copy of the code and no change to xp_v4_portable.c. */
#define main xp_v4_portable_main
#include "xp_v4_portable.c"
#undef main

#include "libxpv4.h"

struct Xpv4Handle { XPv4 xp; };

Xpv4Handle *xpv4_init(const float *K, const float *V, int T, int use_int4) {
    if (!K || !V || T <= 0 || (T % PAGE_SZ) != 0) return NULL;
    VanillaKV vk; vk.T = T; vk.K = (float *)K; vk.V = (float *)V;
    Xpv4Handle *h = (Xpv4Handle *)malloc(sizeof(*h));
    if (!h) return NULL;
    h->xp = build_xpv4(&vk, use_int4);
    return h;
}

void xpv4_query(Xpv4Handle *h, const float *q, float delta_cut,
                float *out, float *out_max, int *out_arg, int *out_ck) {
    if (!h) return;
    xpv4_decode(&h->xp, q, delta_cut, out, out_max, out_arg, out_ck);
}

/* Same query, also returns ln Z (the log-partition of the kernel weights). */
void xpv4_query_lnz(Xpv4Handle *h, const float *q, float delta_cut,
                    float *out, float *out_max, int *out_arg, int *out_ck,
                    float *out_lnz) {
    if (!h) return;
    xpv4_decode_core(&h->xp, q, delta_cut, out, out_max, out_arg, out_ck, out_lnz);
}

void xpv4_query_batch(Xpv4Handle *h, int B, const float *Qs, float delta_cut,
                      float *out_V, float *out_max, int *out_arg, int *out_ck) {
    if (!h || B <= 0 || B > 16) return;
    xpv4_batch_decode(&h->xp, B, Qs, delta_cut, out_V, out_max, out_arg, out_ck);
}

void xpv4_destroy(Xpv4Handle *h) {
    if (!h) return;
    free_xpv4(&h->xp);
    free(h);
}

int xpv4_dim(void) { return D_DIM; }
