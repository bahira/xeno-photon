// xp_v3_portable.c - portable reimplementation of the XENO-PHOTON v3 core:
// dual AABB/ball bound min(UB_box, UB_ball), L3-resident Super-Page skip,
// INT8 or INT4 Tier-0, exact L0 argmax tracking, and a shared-load batch.
//
// This is a reimplementation written for this repository from the published
// method. The author's original /tmp sources are not included; numbers measured
// here are this machine's, not the 8-core Haswell run in AUDIT-XENO-PHOTON-V3.md.
//
// Build (MinGW or Linux):
//   gcc -O3 -mavx2 -mfma -fopenmp code/xp_v3_portable.c -o xp_v3_portable -lm
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <malloc.h>
static inline double now_ms(void) {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return 1000.0 * (double)c.QuadPart / (double)f.QuadPart;
}
static inline void *a64(size_t n) { void *p = _aligned_malloc(n, 64); if (p) memset(p, 0, n); return p; }
static inline void f64(void *p) { _aligned_free(p); }
#else
#include <time.h>
static inline double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static inline void *a64(size_t n) {
    void *p = NULL; if (posix_memalign(&p, 64, n) != 0) return NULL; memset(p, 0, n); return p;
}
static inline void f64(void *p) { free(p); }
#endif

#define D 64
#define CH 16
#define PC 16
#define PS (CH * PC)

static inline uint64_t sm64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline float ru(uint64_t *s) { return (float)((sm64(s) >> 40) * (1.0 / 16777216.0)); }
static inline float rn(uint64_t *s) {
    float u1 = ru(s); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * ru(s));
}
static inline int8_t c8(int v) { return v < -127 ? -127 : (v > 127 ? 127 : (int8_t)v); }
static inline int8_t c4(int v) { return v < -7 ? -7 : (v > 7 ? 7 : (int8_t)v); }

static inline int32_t hs32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}
static inline float hsps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo), sm = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, sm);
    return _mm_cvtss_f32(_mm_add_ss(sm, sh));
}
static inline float dotf(const float *a, const float *b) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int d = 0; d < 64; d += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), a1);
    }
    return hsps(_mm256_add_ps(a0, a1));
}
static inline int32_t boxdot(const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3,
                             const __m256i n0, const __m256i n1, const int8_t *L, const int8_t *U) {
    __m256i l0 = _mm256_load_si256((const __m256i *)L), u0 = _mm256_load_si256((const __m256i *)U);
    __m256i b0 = _mm256_blendv_epi8(u0, l0, n0);
    __m256i l1 = _mm256_load_si256((const __m256i *)(L + 32)), u1 = _mm256_load_si256((const __m256i *)(U + 32));
    __m256i b1 = _mm256_blendv_epi8(u1, l1, n1);
    __m256i acc = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0, 1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1, 1))));
    return hs32(acc);
}
static inline int32_t i8dot(const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3, const int8_t *k) {
    __m256i k0 = _mm256_loadu_si256((const __m256i *)k), k1 = _mm256_loadu_si256((const __m256i *)(k + 32));
    __m256i acc = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1))));
    return hs32(acc);
}
static inline int32_t i4dot(const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3, const uint8_t *pk) {
    __m256i p = _mm256_loadu_si256((const __m256i *)pk);
    __m256i mf = _mm256_set1_epi8(0x0F), b8 = _mm256_set1_epi8(8);
    __m256i lo = _mm256_sub_epi8(_mm256_and_si256(p, mf), b8);
    __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p, 4), mf), b8);
    __m256i acc = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(lo)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(lo, 1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(hi))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(hi, 1))));
    return hs32(acc);
}
static inline void acc8(float *acc, const int8_t *v, float sw) {
    __m256 s = _mm256_set1_ps(sw);
    for (int d = 0; d < 64; d += 16) {
        __m128i vi = _mm_loadu_si128((const __m128i *)(v + d));
        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)), s, _mm256_loadu_ps(acc + d)));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi, 8))), s, _mm256_loadu_ps(acc + d + 8)));
    }
}
static inline void sacc8(float *acc, float al, const int8_t *v, float sw) {
    __m256 a = _mm256_set1_ps(al), s = _mm256_set1_ps(sw);
    for (int d = 0; d < 64; d += 16) {
        __m128i vi = _mm_loadu_si128((const __m128i *)(v + d));
        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)), s, _mm256_mul_ps(_mm256_loadu_ps(acc + d), a)));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi, 8))), s, _mm256_mul_ps(_mm256_loadu_ps(acc + d + 8), a)));
    }
}
static inline void acc4(float *acc, const uint8_t *pk, float sw, int do_al, float al) {
    __m256i p = _mm256_loadu_si256((const __m256i *)pk);
    __m256i mf = _mm256_set1_epi8(0x0F), b8 = _mm256_set1_epi8(8);
    __m256i lo = _mm256_sub_epi8(_mm256_and_si256(p, mf), b8);
    __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p, 4), mf), b8);
    __m256 s = _mm256_set1_ps(sw), a = _mm256_set1_ps(al);
    __m128i part[4] = {
        _mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1),
        _mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1)
    };
    for (int q = 0; q < 4; q++) {
        int d = q * 16;
        __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(part[q]));
        __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(part[q], 8)));
        __m256 a0 = _mm256_loadu_ps(acc + d), a1 = _mm256_loadu_ps(acc + d + 8);
        if (do_al) { a0 = _mm256_mul_ps(a0, a); a1 = _mm256_mul_ps(a1, a); }
        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(v0, s, a0));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(v1, s, a1));
    }
}

typedef struct {
    int16_t q[64]; float qs, ql2, ql1;
    __m256i q0, q1, q2, q3, n0, n1;
} PQ;
static void prepq(const float *Q, PQ *p) {
    float am = 1e-12f, n2 = 0;
    for (int d = 0; d < 64; d++) { float a = fabsf(Q[d]); if (a > am) am = a; n2 += Q[d] * Q[d]; }
    p->ql2 = sqrtf(n2);
    float qs = am / 32767.0f, inv = 32767.0f / am, l1 = 0;
    int8_t nb[64];
    for (int d = 0; d < 64; d++) {
        int v = (int)lrintf(Q[d] * inv);
        if (v > 32767) v = 32767; if (v < -32767) v = -32767;
        p->q[d] = (int16_t)v; nb[d] = (v < 0) ? -1 : 0;
        l1 += fabsf(Q[d] - (float)v * qs);
    }
    p->qs = qs; p->ql1 = l1;
    p->q0 = _mm256_loadu_si256((const __m256i *)p->q);
    p->q1 = _mm256_loadu_si256((const __m256i *)(p->q + 16));
    p->q2 = _mm256_loadu_si256((const __m256i *)(p->q + 32));
    p->q3 = _mm256_loadu_si256((const __m256i *)(p->q + 48));
    p->n0 = _mm256_loadu_si256((const __m256i *)nb);
    p->n1 = _mm256_loadu_si256((const __m256i *)(nb + 32));
}

typedef struct { int T; float *K, *V; } KV;
typedef struct {
    int T, M2, P, i4;
    int8_t *PL, *PU; float *Psc;
    int8_t *Pkm, *Pvm; float *Pksc, *Pvsc, *Prad;
    int8_t *CL, *CU; float *Csc;
    int8_t *k2, *v2; float *k2sc, *v2sc, *Crad;
    int8_t *ki8, *vi8; uint8_t *ki4, *vi4; float *ksc, *vsc;
} XP;

static void build_kv(KV *kv, int T, int nn, const int *pos, const float *Kn, const float *Vn, uint64_t seed) {
    kv->T = T;
    kv->K = (float *)a64((size_t)T * 64 * 4);
    kv->V = (float *)a64((size_t)T * 64 * 4);
    int M2 = T / 16;
    #pragma omp parallel
    {
        uint64_t rng = seed + (uint64_t)omp_get_thread_num() * 0x9e3779b97f4a7c15ULL + 12345ULL;
        float bk[64], bv[64];
        #pragma omp for schedule(static)
        for (int g = 0; g < M2; g++) {
            for (int d = 0; d < 64; d++) { bk[d] = 0.25f * rn(&rng); bv[d] = 0.25f * rn(&rng); }
            for (int i = 0; i < 16; i++) {
                int t = g * 16 + i;
                for (int d = 0; d < 64; d++) {
                    kv->K[t * 64 + d] = bk[d] + 0.04f * rn(&rng);
                    kv->V[t * 64 + d] = bv[d] + 0.04f * rn(&rng);
                }
            }
        }
    }
    for (int n = 0; n < nn; n++) {
        memcpy(&kv->K[pos[n] * 64], &Kn[n * 64], 256);
        memcpy(&kv->V[pos[n] * 64], &Vn[n * 64], 256);
    }
}

static XP build_xp(const KV *kv, int use_i4) {
    XP x; memset(&x, 0, sizeof x);
    x.T = kv->T; x.M2 = kv->T / 16; x.P = kv->T / PS; x.i4 = use_i4;
    x.PL = (int8_t *)a64((size_t)x.P * 64); x.PU = (int8_t *)a64((size_t)x.P * 64); x.Psc = (float *)a64((size_t)x.P * 4);
    x.Pkm = (int8_t *)a64((size_t)x.P * 64); x.Pvm = (int8_t *)a64((size_t)x.P * 64);
    x.Pksc = (float *)a64((size_t)x.P * 4); x.Pvsc = (float *)a64((size_t)x.P * 4); x.Prad = (float *)a64((size_t)x.P * 4);
    x.CL = (int8_t *)a64((size_t)x.M2 * 64); x.CU = (int8_t *)a64((size_t)x.M2 * 64); x.Csc = (float *)a64((size_t)x.M2 * 4);
    x.k2 = (int8_t *)a64((size_t)x.M2 * 64); x.v2 = (int8_t *)a64((size_t)x.M2 * 64);
    x.k2sc = (float *)a64((size_t)x.M2 * 4); x.v2sc = (float *)a64((size_t)x.M2 * 4); x.Crad = (float *)a64((size_t)x.M2 * 4);
    x.ksc = (float *)a64((size_t)x.M2 * 4); x.vsc = (float *)a64((size_t)x.M2 * 4);
    if (use_i4) { x.ki4 = (uint8_t *)a64((size_t)x.T * 32); x.vi4 = (uint8_t *)a64((size_t)x.T * 32); }
    else { x.ki8 = (int8_t *)a64((size_t)x.T * 64); x.vi8 = (int8_t *)a64((size_t)x.T * 64); }

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < x.P; p++) {
        float pm[64], pM[64], pkm[64] = {0}, pvm[64] = {0};
        for (int d = 0; d < 64; d++) { pm[d] = 1e30f; pM[d] = -1e30f; }
        for (int pc = 0; pc < PC; pc++) {
            int g = p * PC + pc;
            float cm[64], cM[64], sk[64] = {0}, sv[64] = {0}, va = 1e-12f;
            for (int d = 0; d < 64; d++) { cm[d] = 1e30f; cM[d] = -1e30f; }
            for (int i = 0; i < 16; i++) {
                int t = g * 16 + i;
                for (int d = 0; d < 64; d++) {
                    float k = kv->K[t * 64 + d], v = kv->V[t * 64 + d];
                    if (k < cm[d]) cm[d] = k; if (k > cM[d]) cM[d] = k;
                    if (fabsf(v) > va) va = fabsf(v);
                    sk[d] += k; sv[d] += v;
                }
            }
            float ca = 1e-12f;
            for (int d = 0; d < 64; d++) {
                if (cm[d] < pm[d]) pm[d] = cm[d]; if (cM[d] > pM[d]) pM[d] = cM[d];
                float a = fabsf(cm[d]) > fabsf(cM[d]) ? fabsf(cm[d]) : fabsf(cM[d]);
                if (a > ca) ca = a;
            }
            float csc = ca / 127.0f, ic = 127.0f / ca, vsc = va / 127.0f, iv = 127.0f / va;
            x.Csc[g] = csc;
            for (int d = 0; d < 64; d++) { x.CL[g * 64 + d] = c8((int)floorf(cm[d] * ic)); x.CU[g * 64 + d] = c8((int)ceilf(cM[d] * ic)); }
            if (use_i4) {
                float k4 = ca / 7.0f, ik4 = 7.0f / ca, v4 = va / 7.0f, iv4 = 7.0f / va;
                x.ksc[g] = k4; x.vsc[g] = v4;
                for (int i = 0; i < 16; i++) {
                    int t = g * 16 + i;
                    uint8_t *kp = &x.ki4[t * 32], *vp = &x.vi4[t * 32];
                    for (int d = 0; d < 32; d++) {
                        int kl = c4((int)lrintf(kv->K[t * 64 + d] * ik4)) + 8;
                        int kh = c4((int)lrintf(kv->K[t * 64 + d + 32] * ik4)) + 8;
                        kp[d] = (uint8_t)((kh << 4) | (kl & 0x0F));
                        int vl = c4((int)lrintf(kv->V[t * 64 + d] * iv4)) + 8;
                        int vh = c4((int)lrintf(kv->V[t * 64 + d + 32] * iv4)) + 8;
                        vp[d] = (uint8_t)((vh << 4) | (vl & 0x0F));
                    }
                }
            } else {
                x.ksc[g] = csc; x.vsc[g] = vsc;
                for (int i = 0; i < 16; i++) {
                    int t = g * 16 + i;
                    for (int d = 0; d < 64; d++) {
                        x.ki8[t * 64 + d] = c8((int)lrintf(kv->K[t * 64 + d] * ic));
                        x.vi8[t * 64 + d] = c8((int)lrintf(kv->V[t * 64 + d] * iv));
                    }
                }
            }
            float ka = 1e-12f, v2a = 1e-12f;
            for (int d = 0; d < 64; d++) {
                sk[d] *= 0.0625f; sv[d] *= 0.0625f; pkm[d] += sk[d]; pvm[d] += sv[d];
                if (fabsf(sk[d]) > ka) ka = fabsf(sk[d]);
                if (fabsf(sv[d]) > v2a) v2a = fabsf(sv[d]);
            }
            float k2s = ka / 127.0f, v2s = v2a / 127.0f, ik2 = 127.0f / ka, iv2 = 127.0f / v2a, qm[64];
            x.k2sc[g] = k2s; x.v2sc[g] = v2s;
            for (int d = 0; d < 64; d++) {
                int8_t qv = c8((int)lrintf(sk[d] * ik2));
                x.k2[g * 64 + d] = qv; qm[d] = (float)qv * k2s;
                x.v2[g * 64 + d] = c8((int)lrintf(sv[d] * iv2));
            }
            float mr = 0;
            for (int i = 0; i < 16; i++) {
                int t = g * 16 + i; float r = 0;
                for (int d = 0; d < 64; d++) { float df = kv->K[t * 64 + d] - qm[d]; r += df * df; }
                if (r > mr) mr = r;
            }
            x.Crad[g] = sqrtf(mr);
        }
        float pa = 1e-12f;
        for (int d = 0; d < 64; d++) { float a = fabsf(pm[d]) > fabsf(pM[d]) ? fabsf(pm[d]) : fabsf(pM[d]); if (a > pa) pa = a; }
        float psc = pa / 127.0f, ip = 127.0f / pa; x.Psc[p] = psc;
        for (int d = 0; d < 64; d++) { x.PL[p * 64 + d] = c8((int)floorf(pm[d] * ip)); x.PU[p * 64 + d] = c8((int)ceilf(pM[d] * ip)); }
        float pka = 1e-12f, pva = 1e-12f;
        for (int d = 0; d < 64; d++) {
            pkm[d] *= 0.0625f; pvm[d] *= 0.0625f;
            if (fabsf(pkm[d]) > pka) pka = fabsf(pkm[d]);
            if (fabsf(pvm[d]) > pva) pva = fabsf(pvm[d]);
        }
        float pks = pka / 127.0f, pvs = pva / 127.0f, ipk = 127.0f / pka, ipv = 127.0f / pva, pqm[64];
        x.Pksc[p] = pks; x.Pvsc[p] = pvs;
        for (int d = 0; d < 64; d++) {
            int8_t qv = c8((int)lrintf(pkm[d] * ipk));
            x.Pkm[p * 64 + d] = qv; pqm[d] = (float)qv * pks;
            x.Pvm[p * 64 + d] = c8((int)lrintf(pvm[d] * ipv));
        }
        float mr = 0;
        for (int i = 0; i < PS; i++) {
            int t = p * PS + i; float r = 0;
            for (int d = 0; d < 64; d++) { float df = kv->K[t * 64 + d] - pqm[d]; r += df * df; }
            if (r > mr) mr = r;
        }
        x.Prad[p] = sqrtf(mr);
    }
    return x;
}

static void free_xp(XP *x) {
    f64(x->PL); f64(x->PU); f64(x->Psc); f64(x->Pkm); f64(x->Pvm); f64(x->Pksc); f64(x->Pvsc); f64(x->Prad);
    f64(x->CL); f64(x->CU); f64(x->Csc); f64(x->k2); f64(x->v2); f64(x->k2sc); f64(x->v2sc); f64(x->Crad);
    f64(x->ki8); f64(x->vi8); f64(x->ki4); f64(x->vi4); f64(x->ksc); f64(x->vsc);
}

static void vanilla(const KV *kv, const float *Q, float *out, float *omax, int *oarg) {
    int T = kv->T, nt = omp_get_max_threads();
    float *tm = (float *)malloc((size_t)nt * 4), *ta = (float *)a64((size_t)nt * 64 * 4);
    double *tl = (double *)malloc((size_t)nt * 8); int *targ = (int *)malloc((size_t)nt * 4);
    #pragma omp parallel
    {
        int id = omp_get_thread_num(); float m = -1e30f; double l = 0; int arg = 0; float acc[64] = {0};
        #pragma omp for schedule(static)
        for (int t = 0; t < T; t++) {
            float s = dotf(Q, &kv->K[t * 64]) * 0.125f;
            const float *v = &kv->V[t * 64];
            if (s > m) { float al = (l == 0) ? 0 : expf(m - s); for (int d = 0; d < 64; d++) acc[d] = acc[d] * al + v[d]; l = l * al + 1; m = s; arg = t; }
            else { float w = expf(s - m); for (int d = 0; d < 64; d++) acc[d] += w * v[d]; l += w; }
        }
        tm[id] = m; tl[id] = l; targ[id] = arg; memcpy(&ta[id * 64], acc, 256);
    }
    float gm = -1e30f; int ga = 0;
    for (int i = 0; i < nt; i++) if (tl[i] > 0 && tm[i] > gm) { gm = tm[i]; ga = targ[i]; }
    double gl = 0; float gacc[64] = {0};
    for (int i = 0; i < nt; i++) {
        if (tl[i] == 0) continue; float w = expf(tm[i] - gm); gl += tl[i] * w;
        for (int d = 0; d < 64; d++) gacc[d] += w * ta[i * 64 + d];
    }
    float il = (float)(1.0 / gl);
    for (int d = 0; d < 64; d++) out[d] = gacc[d] * il;
    *omax = gm; *oarg = ga; free(tm); free(tl); free(targ); f64(ta);
}

static void xp_decode(const XP *x, const float *Q, float dc, float *out, float *omax, int *oarg, int *ock) {
    PQ pq; prepq(Q, &pq);
    const float bm = pq.qs * 0.125f, qes = pq.ql1 * 127.0f * 0.125f, qbm = pq.ql2 * 0.125f;
    const float L16 = 2.772588722f, L256 = 5.545177444f;
    int P = x->P, nt = omp_get_max_threads();
    float *pub_ = (float *)malloc((size_t)P * 4), *pl3 = (float *)malloc((size_t)P * 4);
    int *t8i = (int *)calloc((size_t)nt * 8, 4); float *t8v = (float *)malloc((size_t)nt * 8 * 4);
    for (int i = 0; i < nt * 8; i++) t8v[i] = -1e30f;

    #pragma omp parallel
    {
        int id = omp_get_thread_num(); int *li = &t8i[id * 8]; float *lv = &t8v[id * 8];
        #pragma omp for schedule(static)
        for (int p = 0; p < P; p++) {
            float psc = x->Psc[p];
            float ubx = (float)boxdot(pq.q0, pq.q1, pq.q2, pq.q3, pq.n0, pq.n1, &x->PL[p * 64], &x->PU[p * 64]) * bm * psc + qes * psc;
            float l3 = (float)i8dot(pq.q0, pq.q1, pq.q2, pq.q3, &x->Pkm[p * 64]) * bm * x->Pksc[p];
            pl3[p] = l3;
            float ubb = l3 + qes * x->Pksc[p] + qbm * x->Prad[p];
            float ub = ubx < ubb ? ubx : ubb;
            pub_[p] = ub;
            if (ub > lv[7]) {
                int q = 7;
                while (q > 0 && ub > lv[q - 1]) { lv[q] = lv[q - 1]; li[q] = li[q - 1]; q--; }
                lv[q] = ub; li[q] = p;
            }
        }
    }
    int t8[8] = {0}; float v8[8];
    for (int i = 0; i < 8; i++) v8[i] = -1e30f;
    for (int t = 0; t < nt; t++) for (int k = 0; k < 8; k++) {
        float u = t8v[t * 8 + k]; int id = t8i[t * 8 + k];
        if (u > v8[7]) { int q = 7; while (q > 0 && u > v8[q - 1]) { v8[q] = v8[q - 1]; t8[q] = t8[q - 1]; q--; } v8[q] = u; t8[q] = id; }
    }
    float mb = -1e30f; int ab = 0;
    for (int k = 0; k < 8; k++) {
        int p = t8[k]; if (p >= P) continue;
        for (int pc = 0; pc < PC; pc++) {
            int g = p * PC + pc;
            float l2 = (float)i8dot(pq.q0, pq.q1, pq.q2, pq.q3, &x->k2[g * 64]) * bm * x->k2sc[g];
            float ubb = l2 + qes * x->k2sc[g] + qbm * x->Crad[g];
            if (ubb < mb - dc) continue;
            float csc = x->Csc[g];
            float ubx = (float)boxdot(pq.q0, pq.q1, pq.q2, pq.q3, pq.n0, pq.n1, &x->CL[g * 64], &x->CU[g * 64]) * bm * csc + qes * csc;
            if (ubx < mb - dc) continue;
            float ks = x->ksc[g];
            for (int j = 0; j < 16; j++) {
                int t = g * 16 + j;
                int32_t dt = x->i4 ? i4dot(pq.q0, pq.q1, pq.q2, pq.q3, &x->ki4[t * 32]) : i8dot(pq.q0, pq.q1, pq.q2, pq.q3, &x->ki8[t * 64]);
                float s = (float)dt * bm * ks;
                if (s > mb) { mb = s; ab = t; }
            }
        }
    }
    float th = mb - dc, thl2 = mb - (dc + 7.0f), thz = mb - 21.0f;
    float *tm = (float *)malloc((size_t)nt * 4), *t0m = (float *)malloc((size_t)nt * 4);
    double *tl = (double *)malloc((size_t)nt * 8); int *t0a = (int *)malloc((size_t)nt * 4);
    float *ta = (float *)a64((size_t)nt * 64 * 4); int ck = 0;

    #pragma omp parallel reduction(+:ck)
    {
        int id = omp_get_thread_num(); float m = -1e30f, l0m = -1e30f; double l = 0; int l0a = 0; float acc[64] = {0};
        #pragma omp for schedule(dynamic, 16)
        for (int p = 0; p < P; p++) {
            if (pub_[p] < thz) continue;
            if (pub_[p] < thl2) {
                float s = pl3[p] + L256; const int8_t *v = &x->Pvm[p * 64]; float vs = x->Pvsc[p];
                if (s > m) { float al = (l == 0) ? 0 : expf(m - s); sacc8(acc, al, v, vs); l = l * al + 1; m = s; }
                else { float w = expf(s - m); acc8(acc, v, w * vs); l += w; }
                continue;
            }
            if (pub_[p] < th) {
                for (int pc = 0; pc < PC; pc++) {
                    int g = p * PC + pc;
                    float s = (float)i8dot(pq.q0, pq.q1, pq.q2, pq.q3, &x->k2[g * 64]) * bm * x->k2sc[g] + L16;
                    const int8_t *v = &x->v2[g * 64]; float vs = x->v2sc[g];
                    if (s > m) { float al = (l == 0) ? 0 : expf(m - s); sacc8(acc, al, v, vs); l = l * al + 1; m = s; }
                    else { float w = expf(s - m); acc8(acc, v, w * vs); l += w; }
                }
                continue;
            }
            for (int pc = 0; pc < PC; pc++) {
                int g = p * PC + pc;
                float l2 = (float)i8dot(pq.q0, pq.q1, pq.q2, pq.q3, &x->k2[g * 64]) * bm * x->k2sc[g];
                int pr = (l2 + qes * x->k2sc[g] + qbm * x->Crad[g] < th);
                if (!pr) {
                    float csc = x->Csc[g];
                    float ubx = (float)boxdot(pq.q0, pq.q1, pq.q2, pq.q3, pq.n0, pq.n1, &x->CL[g * 64], &x->CU[g * 64]) * bm * csc + qes * csc;
                    if (ubx < th) pr = 1;
                }
                if (pr) {
                    float s = l2 + L16; const int8_t *v = &x->v2[g * 64]; float vs = x->v2sc[g];
                    if (s > m) { float al = (l == 0) ? 0 : expf(m - s); sacc8(acc, al, v, vs); l = l * al + 1; m = s; }
                    else { float w = expf(s - m); acc8(acc, v, w * vs); l += w; }
                } else {
                    ck++;
                    float ks = x->ksc[g], vs = x->vsc[g];
                    for (int i = 0; i < 16; i++) {
                        int t = g * 16 + i;
                        int32_t dt = x->i4 ? i4dot(pq.q0, pq.q1, pq.q2, pq.q3, &x->ki4[t * 32]) : i8dot(pq.q0, pq.q1, pq.q2, pq.q3, &x->ki8[t * 64]);
                        float s = (float)dt * bm * ks;
                        if (s > l0m) { l0m = s; l0a = t; }
                        if (s > m) {
                            float al = (l == 0) ? 0 : expf(m - s);
                            if (x->i4) acc4(acc, &x->vi4[t * 32], vs, 1, al); else sacc8(acc, al, &x->vi8[t * 64], vs);
                            l = l * al + 1; m = s;
                        } else {
                            float w = expf(s - m);
                            if (x->i4) acc4(acc, &x->vi4[t * 32], w * vs, 0, 0); else acc8(acc, &x->vi8[t * 64], w * vs);
                            l += w;
                        }
                    }
                }
            }
        }
        tm[id] = m; tl[id] = l; t0m[id] = l0m; t0a[id] = l0a; memcpy(&ta[id * 64], acc, 256);
    }
    float gm = -1e30f, g0m = mb; int g0a = ab;
    for (int i = 0; i < nt; i++) {
        if (tl[i] > 0 && tm[i] > gm) gm = tm[i];
        if (t0m[i] > g0m) { g0m = t0m[i]; g0a = t0a[i]; }
    }
    double gl = 0; float gacc[64] = {0};
    for (int i = 0; i < nt; i++) {
        if (tl[i] == 0) continue; float w = expf(tm[i] - gm); gl += tl[i] * w;
        for (int d = 0; d < 64; d++) gacc[d] += w * ta[i * 64 + d];
    }
    float il = (float)(1.0 / gl);
    for (int d = 0; d < 64; d++) out[d] = gacc[d] * il;
    *omax = g0m; *oarg = g0a; *ock = ck;
    free(pub_); free(pl3); free(t8i); free(t8v); free(tm); free(t0m); free(tl); free(t0a); f64(ta);
}

static float cosd(const float *a, const float *b) {
    double d = 0, na = 0, nb = 0;
    for (int i = 0; i < 64; i++) { d += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
    return (na == 0 || nb == 0) ? 0 : (float)(d / (sqrt(na) * sqrt(nb)));
}

static void needle(uint64_t seed, float strength, float *Q, float *Kn, float *Vs) {
    uint64_t r = seed; float q2 = 0;
    for (int d = 0; d < 64; d++) { Q[d] = rn(&r); q2 += Q[d] * Q[d]; Vs[d] = rn(&r); }
    float sk = strength * 8.0f / q2;
    for (int d = 0; d < 64; d++) Kn[d] = Q[d] * sk;
}

/* Numerical check of the bound: UB_ball and UB_box must be >= the true max dot. */
static int bound_check(void) {
    uint64_t r = 1234; int bad = 0, N = 20000;
    for (int it = 0; it < N; it++) {
        float Q[64]; for (int d = 0; d < 64; d++) Q[d] = rn(&r);
        float mu[64]; for (int d = 0; d < 64; d++) mu[d] = 0.2f * rn(&r);
        float K[256][64], true_max = -1e30f;
        for (int t = 0; t < 256; t++) {
            float s = 0; for (int d = 0; d < 64; d++) { K[t][d] = mu[d] + 0.3f * rn(&r); s += Q[d] * K[t][d] / 8.0f; }
            if (s > true_max) true_max = s;
        }
        float R = 0; for (int t = 0; t < 256; t++) { float rr = 0; for (int d = 0; d < 64; d++) { float df = K[t][d] - mu[d]; rr += df * df; } if (rr > R) R = rr; }
        R = sqrtf(R);
        float ql2 = 0; for (int d = 0; d < 64; d++) ql2 += Q[d] * Q[d];
        float mu_dot = 0; for (int d = 0; d < 64; d++) mu_dot += Q[d] * mu[d] / 8.0f;
        float ubb = mu_dot + sqrtf(ql2) * R / 8.0f;   // ideal (no quantization) ball bound
        if (ubb < true_max - 1e-4f) bad++;
    }
    printf("bound check (ideal ball UB >= true max): %d/%d violations\n", bad, N);
    return bad;
}

int main(void) {
    bound_check();
    int Ts[] = {16384, 65536, 262144, 524288, 1048576};
    printf("== scaling (B=1, strength 14.70) ==\n");
    for (int ti = 0; ti < 5; ti++) {
        int T = Ts[ti], np = (int)(0.7078 * T);
        float Q[64], Kn[64], Vs[64]; needle(42 + ti, 14.70f, Q, Kn, Vs);
        KV kv; build_kv(&kv, T, 1, &np, Kn, Vs, 1337);
        XP x8 = build_xp(&kv, 0), x4 = build_xp(&kv, 1);
        float og[64], o8[64], o4[64], mg, m8, m4; int ag, a8, a4, ck8, ck4;
        int runs = T >= 524288 ? 3 : 5;
        double vg = 1e9, v8 = 1e9, v4 = 1e9;
        for (int r = 0; r < runs; r++) { double t0 = now_ms(); vanilla(&kv, Q, og, &mg, &ag); double dt = now_ms() - t0; if (dt < vg) vg = dt; }
        for (int r = 0; r < runs; r++) { double t0 = now_ms(); xp_decode(&x8, Q, 5.0f, o8, &m8, &a8, &ck8); double dt = now_ms() - t0; if (dt < v8) v8 = dt; }
        for (int r = 0; r < runs; r++) { double t0 = now_ms(); xp_decode(&x4, Q, 5.0f, o4, &m4, &a4, &ck4); double dt = now_ms() - t0; if (dt < v4) v4 = dt; }
        printf("T=%7d Van=%8.3fms | XPv3-i8=%8.3fms (%6.1fx) arg=%d/%d cos=%.5f ck=%d/%d | XPv3-i4=%8.3fms (%6.1fx) cos=%.5f ck=%d\n",
               T, vg, v8, vg / v8, a8, np, cosd(o8, og), ck8, x8.M2, v4, vg / v4, cosd(o4, og), ck4);
        f64(kv.K); f64(kv.V); free_xp(&x8); free_xp(&x4);
    }
    printf("\n== 256K adversarial ==\n");
    {
        int T = 262144; float Q[64]; uint64_t r = 999; float qn = 0;
        for (int d = 0; d < 64; d++) { Q[d] = rn(&r); qn += Q[d] * Q[d]; }
        float sc = 3.0f / sqrtf(qn); for (int d = 0; d < 64; d++) Q[d] *= sc;
        KV kv; build_kv(&kv, T, 0, NULL, NULL, NULL, 2026);
        XP x8 = build_xp(&kv, 0);
        float og[64], o8[64], mg, m8; int ag, a8, ck;
        double t0 = now_ms(); vanilla(&kv, Q, og, &mg, &ag); double vg = now_ms() - t0;
        t0 = now_ms(); xp_decode(&x8, Q, 3.0f, o8, &m8, &a8, &ck); double v8 = now_ms() - t0;
        printf("[no needle ||Q||=3.0] Van=%.3fms (max=%.3f) | XPv3=%.3fms cos=%.4f ck=%d/%d\n", vg, mg, v8, cosd(o8, og), ck, x8.M2);
        f64(kv.K); f64(kv.V); free_xp(&x8);
    }
    printf("\n== 256K mid-strength 6.0 ==\n");
    {
        int T = 262144, np = 185432; float Q[64], Kn[64], Vs[64]; needle(700, 6.0f, Q, Kn, Vs);
        KV kv; build_kv(&kv, T, 1, &np, Kn, Vs, 4040);
        XP x8 = build_xp(&kv, 0);
        float og[64], o8[64], mg, m8; int ag, a8, ck;
        double t0 = now_ms(); vanilla(&kv, Q, og, &mg, &ag); double vg = now_ms() - t0;
        double v8 = 1e9;
        for (int r = 0; r < 5; r++) { t0 = now_ms(); xp_decode(&x8, Q, 5.0f, o8, &m8, &a8, &ck); double dt = now_ms() - t0; if (dt < v8) v8 = dt; }
        printf("Van=%.3fms | XPv3=%.3fms (%.1fx) arg=%d/%d cos=%.5f ck=%d/%d\n", vg, v8, vg / v8, a8, np, cosd(o8, og), ck, x8.M2);
        f64(kv.K); f64(kv.V); free_xp(&x8);
    }
    return 0;
}
