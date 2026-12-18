#ifndef LIBXPV4_H
#define LIBXPV4_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define XP_EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define XP_EXPORT __attribute__((visibility("default")))
#else
#define XP_EXPORT
#endif

typedef struct Xpv4Handle Xpv4Handle;

/* K, V: T*64 row-major float32. T must be a positive multiple of 256.
   use_int4: 0 = INT8 Tier-0, 1 = INT4 Tier-0. Returns NULL on bad input. */
XP_EXPORT Xpv4Handle *xpv4_init(const float *K, const float *V, int T, int use_int4);

/* Single query. out: float[64], out_max/out_arg/out_ck optional. */
XP_EXPORT void xpv4_query(Xpv4Handle *h, const float *q, float delta_cut,
                          float *out, float *out_max, int *out_arg, int *out_ck);

/* Same query, also returns ln Z (log-partition of the kernel weights). */
XP_EXPORT void xpv4_query_lnz(Xpv4Handle *h, const float *q, float delta_cut,
                             float *out, float *out_max, int *out_arg, int *out_ck,
                             float *out_lnz);

/* Batch of B <= 16 queries. Qs: B*64 floats. out_V: B*64, out_max/out_arg: B. */
XP_EXPORT void xpv4_query_batch(Xpv4Handle *h, int B, const float *Qs, float delta_cut,
                                float *out_V, float *out_max, int *out_arg, int *out_ck);

XP_EXPORT void xpv4_destroy(Xpv4Handle *h);

/* Key dimension exposed by this build (64). */
XP_EXPORT int xpv4_dim(void);

#ifdef __cplusplus
}
#endif

#endif
