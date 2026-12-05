// xp_uc2_vecdb_portable.c - portable build of use-case 2, the zero-build exact
// vector engine (dual AABB/ball branch-and-bound, 4-way AVX2 dot, monotonic
// Top-K heap, exact FP32 rerank). Ported from the author's source with only the
// platform glue changed (_aligned_malloc / QueryPerformanceCounter /
// _aligned_free). The algorithm is unchanged.
//
// Build (MinGW): gcc -O3 -mavx2 -mfma -fopenmp code/xp_uc2_vecdb_portable.c -o xp_uc2 -lm
// Run:           xp_uc2 [smoke]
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

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_SZ 256
#define MAX_K 64

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <malloc.h>
static inline double now_ms(void) {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return 1000.0 * (double)c.QuadPart / (double)f.QuadPart;
}
static inline void *aligned_alloc64(size_t b) { void *p = _aligned_malloc(b, 64); if (p) memset(p, 0, b); return p; }
static inline void aligned_free64(void *p) { _aligned_free(p); }
#else
#include <time.h>
static inline double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static inline void *aligned_alloc64(size_t b) {
    void *p = NULL; if (posix_memalign(&p, 64, b) != 0) return NULL; memset(p, 0, b); return p;
}
static inline void aligned_free64(void *p) { free(p); }
#endif

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline float rand_uniform(uint64_t *s) { return (float)((splitmix64(s) >> 40) * (1.0 / 16777216.0)); }
static inline float rand_normal(uint64_t *s) {
    float u1 = rand_uniform(s); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * rand_uniform(s));
}
static inline int8_t clamp_i8(int v) { return v < -127 ? -127 : (v > 127 ? 127 : (int8_t)v); }

static inline float avx2_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo), sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int d = 0; d < 64; d += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0, a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3,
                                      const __m256i n0, const __m256i n1, const int8_t *L, const int8_t *U) {
    __m256i l0 = _mm256_load_si256((const __m256i *)L), u0 = _mm256_load_si256((const __m256i *)U), b0 = _mm256_blendv_epi8(u0, l0, n0);
    __m256i l1 = _mm256_load_si256((const __m256i *)(L + 32)), u1 = _mm256_load_si256((const __m256i *)(U + 32)), b1 = _mm256_blendv_epi8(u1, l1, n1);
    __m256i acc = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0, 1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1, 1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3, const int8_t *k) {
    __m256i k0 = _mm256_loadu_si256((const __m256i *)k), k1 = _mm256_loadu_si256((const __m256i *)(k + 32));
    __m256i acc = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3, const int8_t *k) {
    __m256i a0, a1, a2, a3;
    { __m256i k0 = _mm256_load_si256((const __m256i *)(k)), k1 = _mm256_load_si256((const __m256i *)(k + 32));
      a0 = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
      a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1)))); }
    { __m256i k0 = _mm256_load_si256((const __m256i *)(k + 64)), k1 = _mm256_load_si256((const __m256i *)(k + 96));
      a1 = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
      a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1)))); }
    { __m256i k0 = _mm256_load_si256((const __m256i *)(k + 128)), k1 = _mm256_load_si256((const __m256i *)(k + 160));
      a2 = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
      a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1)))); }
    { __m256i k0 = _mm256_load_si256((const __m256i *)(k + 192)), k1 = _mm256_load_si256((const __m256i *)(k + 224));
      a3 = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
      a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1)))); }
    __m256i h01 = _mm256_hadd_epi32(a0, a1), h23 = _mm256_hadd_epi32(a2, a3), h = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0, q1, q2, q3, neg_lo, neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq) {
    float amax = 1e-12f, n2 = 0;
    for (int d = 0; d < D_DIM; d++) { float a = fabsf(Q[d]); if (a > amax) amax = a; n2 += Q[d] * Q[d]; }
    pq->q_l2 = sqrtf(n2);
    float qs = amax / 32767.0f, inv = 32767.0f / amax, l1 = 0; int8_t nb[64];
    for (int d = 0; d < D_DIM; d++) {
        int v = (int)lrintf(Q[d] * inv);
        if (v > 32767) v = 32767; if (v < -32767) v = -32767;
        pq->q_i16[d] = (int16_t)v; nb[d] = (v < 0) ? -1 : 0; l1 += fabsf(Q[d] - v * qs);
    }
    pq->qs = qs; pq->q_l1_err = l1;
    pq->q0 = _mm256_loadu_si256((const __m256i *)pq->q_i16);
    pq->q1 = _mm256_loadu_si256((const __m256i *)(pq->q_i16 + 16));
    pq->q2 = _mm256_loadu_si256((const __m256i *)(pq->q_i16 + 32));
    pq->q3 = _mm256_loadu_si256((const __m256i *)(pq->q_i16 + 48));
    pq->neg_lo = _mm256_loadu_si256((const __m256i *)nb);
    pq->neg_hi = _mm256_loadu_si256((const __m256i *)(nb + 32));
}

typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64], U_q[64], mean_i8[64];
    float scale, mean_sc, radius;
} VecSuperPage;

typedef struct {
    int N, M2, P;
    VecSuperPage *pages;
    int8_t *C_L_q, *C_U_q, *C_mean_i8;
    float *C_scale, *C_mean_sc, *C_radius;
    int8_t *k_i8;
} VecExactIndex;

static VecExactIndex build_vec_index(const float *X, int N, double *out_build_ms) {
    double t0 = now_ms();
    VecExactIndex idx; idx.N = N; idx.M2 = N / CHUNK_SZ; idx.P = N / PAGE_SZ;
    idx.pages = aligned_alloc64((size_t)idx.P * sizeof(VecSuperPage));
    idx.C_L_q = aligned_alloc64((size_t)idx.M2 * 64);
    idx.C_U_q = aligned_alloc64((size_t)idx.M2 * 64);
    idx.C_mean_i8 = aligned_alloc64((size_t)idx.M2 * 64);
    idx.C_scale = aligned_alloc64((size_t)idx.M2 * 4);
    idx.C_mean_sc = aligned_alloc64((size_t)idx.M2 * 4);
    idx.C_radius = aligned_alloc64((size_t)idx.M2 * 4);
    idx.k_i8 = aligned_alloc64((size_t)N * 64);

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < idx.P; p++) {
        float pm[64], pM[64], pmean[64] = {0};
        for (int d = 0; d < 64; d++) { pm[d] = 1e30f; pM[d] = -1e30f; }
        for (int pc = 0; pc < 16; pc++) {
            int g = p * 16 + pc; float cm[64], cM[64], sk[64] = {0};
            for (int d = 0; d < 64; d++) { cm[d] = 1e30f; cM[d] = -1e30f; }
            for (int i = 0; i < 16; i++) { int t = g * 16 + i; for (int d = 0; d < 64; d++) { float kv = X[t * 64 + d]; if (kv < cm[d]) cm[d] = kv; if (kv > cM[d]) cM[d] = kv; sk[d] += kv; } }
            float ca = 1e-12f;
            for (int d = 0; d < 64; d++) { if (cm[d] < pm[d]) pm[d] = cm[d]; if (cM[d] > pM[d]) pM[d] = cM[d]; float a = fabsf(cm[d]) > fabsf(cM[d]) ? fabsf(cm[d]) : fabsf(cM[d]); if (a > ca) ca = a; }
            float csc = ca / 127.0f, ic = 127.0f / ca; idx.C_scale[g] = csc;
            for (int d = 0; d < 64; d++) { idx.C_L_q[g * 64 + d] = clamp_i8((int)floorf(cm[d] * ic)); idx.C_U_q[g * 64 + d] = clamp_i8((int)ceilf(cM[d] * ic)); }
            for (int i = 0; i < 16; i++) { int t = g * 16 + i; for (int d = 0; d < 64; d++) idx.k_i8[t * 64 + d] = clamp_i8((int)lrintf(X[t * 64 + d] * ic)); }
            float ka = 1e-12f;
            for (int d = 0; d < 64; d++) { sk[d] *= 0.0625f; pmean[d] += sk[d]; if (fabsf(sk[d]) > ka) ka = fabsf(sk[d]); }
            float k2 = ka / 127.0f, ik2 = 127.0f / ka, qm[64]; idx.C_mean_sc[g] = k2;
            for (int d = 0; d < 64; d++) { int8_t qv = clamp_i8((int)lrintf(sk[d] * ik2)); idx.C_mean_i8[g * 64 + d] = qv; qm[d] = qv * k2; }
            float mr = 0;
            for (int i = 0; i < 16; i++) { int t = g * 16 + i; float r = 0; for (int d = 0; d < 64; d++) { float df = X[t * 64 + d] - qm[d]; r += df * df; } if (r > mr) mr = r; }
            idx.C_radius[g] = sqrtf(mr);
        }
        VecSuperPage *sp = &idx.pages[p];
        float pa = 1e-12f;
        for (int d = 0; d < 64; d++) { float a = fabsf(pm[d]) > fabsf(pM[d]) ? fabsf(pm[d]) : fabsf(pM[d]); if (a > pa) pa = a; }
        float psc = pa / 127.0f, ip = 127.0f / pa; sp->scale = psc;
        for (int d = 0; d < 64; d++) { sp->L_q[d] = clamp_i8((int)floorf(pm[d] * ip)); sp->U_q[d] = clamp_i8((int)ceilf(pM[d] * ip)); }
        float pka = 1e-12f;
        for (int d = 0; d < 64; d++) { pmean[d] *= 0.0625f; if (fabsf(pmean[d]) > pka) pka = fabsf(pmean[d]); }
        float pksc = pka / 127.0f, ipk = 127.0f / pka, pqm[64]; sp->mean_sc = pksc;
        for (int d = 0; d < 64; d++) { int8_t qv = clamp_i8((int)lrintf(pmean[d] * ipk)); sp->mean_i8[d] = qv; pqm[d] = qv * pksc; }
        float mr = 0;
        for (int i = 0; i < 256; i++) { int t = p * 256 + i; float r = 0; for (int d = 0; d < 64; d++) { float df = X[t * 64 + d] - pqm[d]; r += df * df; } if (r > mr) mr = r; }
        sp->radius = sqrtf(mr);
    }
    *out_build_ms = now_ms() - t0;
    return idx;
}

typedef struct { float score; int id; } Hit;
typedef struct { int k, size; Hit h[MAX_K]; } TopKHeap;

static inline void heap_init(TopKHeap *hp, int K) { hp->k = K; hp->size = 0; }
static inline float heap_min_val(const TopKHeap *hp) { return (hp->size < hp->k) ? -1e30f : hp->h[0].score; }
static inline void heap_push(TopKHeap *hp, float s, int id) {
    if (hp->size < hp->k) {
        int i = hp->size++; hp->h[i].score = s; hp->h[i].id = id;
        while (i > 0) { int p = (i - 1) >> 1; if (hp->h[p].score <= hp->h[i].score) break; Hit tmp = hp->h[p]; hp->h[p] = hp->h[i]; hp->h[i] = tmp; i = p; }
    } else if (s > hp->h[0].score) {
        hp->h[0].score = s; hp->h[0].id = id; int i = 0;
        while (1) {
            int l = 2 * i + 1, r = 2 * i + 2, sm = i;
            if (l < hp->k && hp->h[l].score < hp->h[sm].score) sm = l;
            if (r < hp->k && hp->h[r].score < hp->h[sm].score) sm = r;
            if (sm == i) break;
            Hit tmp = hp->h[i]; hp->h[i] = hp->h[sm]; hp->h[sm] = tmp; i = sm;
        }
    }
}
static int cmp_hit_desc(const void *a, const void *b) {
    float sa = ((const Hit *)a)->score, sb = ((const Hit *)b)->score;
    return (sb > sa) - (sb < sa);
}

static void vec_exact_topk(const VecExactIndex *idx, const float *X_fp32, const float *Q, int K,
                           Hit *out_hits, int *out_chunks_scanned) {
    PreparedQ pq; prepare_q(Q, &pq);
    const float base_mult = pq.qs, q_err_slack = pq.q_l1_err * 127.0f, q_ball_mult = pq.q_l2;
    float q_l1 = 0; for (int d = 0; d < 64; d++) q_l1 += fabsf(Q[d]);

    int P = idx->P, mt = omp_get_max_threads();
    float *page_ub = alloca((size_t)P * 4);
    int *tti = alloca((size_t)mt * 16 * 4); float *ttv = alloca((size_t)mt * 16 * 4);
    TopKHeap *theaps = alloca((size_t)mt * sizeof(TopKHeap));
    for (int i = 0; i < mt; i++) heap_init(&theaps[i], K);
    TopKHeap seed_heap; heap_init(&seed_heap, K);

    float tau_k = -1e30f;
    int chunks_scanned = 0;

    #pragma omp parallel reduction(+:chunks_scanned)
    {
        int tid = omp_get_thread_num(), nthr = omp_get_num_threads();
        int *li = &tti[tid * 16]; float *lv = &ttv[tid * 16];
        for (int k = 0; k < 16; k++) { li[k] = 0; lv[k] = -1e30f; }

        #pragma omp for schedule(static) nowait
        for (int p = 0; p < P; p++) {
            const VecSuperPage *sp = &idx->pages[p];
            float psc = sp->scale;
            float ub_box = (float)avx2_box_ub_dot(pq.q0, pq.q1, pq.q2, pq.q3, pq.neg_lo, pq.neg_hi, sp->L_q, sp->U_q) * base_mult * psc + q_err_slack * psc;
            float l3_s = (float)avx2_i8_dot(pq.q0, pq.q1, pq.q2, pq.q3, sp->mean_i8) * base_mult * sp->mean_sc;
            float ub_ball = l3_s + q_err_slack * sp->mean_sc + q_ball_mult * sp->radius;
            float ub = (ub_box < ub_ball) ? ub_box : ub_ball;
            page_ub[p] = ub;
            if (ub > lv[15]) { int pos = 15; while (pos > 0 && ub > lv[pos - 1]) { lv[pos] = lv[pos - 1]; li[pos] = li[pos - 1]; pos--; } lv[pos] = ub; li[pos] = p; }
        }
        #pragma omp barrier

        #pragma omp single
        {
            int t16[16] = {0}; float v16[16]; for (int k = 0; k < 16; k++) v16[k] = -1e30f;
            for (int t = 0; t < nthr; t++) for (int k = 0; k < 16; k++) { float u = ttv[t * 16 + k]; int id = tti[t * 16 + k]; if (u > v16[15]) { int pos = 15; while (pos > 0 && u > v16[pos - 1]) { v16[pos] = v16[pos - 1]; t16[pos] = t16[pos - 1]; pos--; } v16[pos] = u; t16[pos] = id; } }
            TopKHeap seed_h; heap_init(&seed_h, K);
            for (int i = 0; i < 16; i++) {
                int p = t16[i]; if (p >= P) continue;
                if (v16[i] < heap_min_val(&seed_h)) break;
                for (int pc = 0; pc < 16; pc++) {
                    int g = p * 16 + pc;
                    for (int j = 0; j < 16; j++) { int t = g * 16 + j; float s = dot64_fp32(Q, &X_fp32[t * 64]); heap_push(&seed_h, s, t); }
                }
            }
            tau_k = heap_min_val(&seed_h);
            // Keep the seed heap out of the per-thread rotation: thread 0 re-scans
            // these same pages, and re-pushing them would fill its heap with
            // duplicate ids and evict genuine top-K hits.
            seed_heap = seed_h;
        }

        TopKHeap *lh = &theaps[tid];
        float local_tau = tau_k;
        #pragma omp for schedule(dynamic, 16) nowait
        for (int p = 0; p < P; p++) {
            if (page_ub[p] < local_tau) continue;
            for (int pc = 0; pc < 16; pc++) {
                int g = p * 16 + pc; float csc = idx->C_scale[g];
                float ub_box = (float)avx2_box_ub_dot(pq.q0, pq.q1, pq.q2, pq.q3, pq.neg_lo, pq.neg_hi, &idx->C_L_q[g * 64], &idx->C_U_q[g * 64]) * base_mult * csc + q_err_slack * csc;
                if (ub_box < local_tau) continue;
                float l2_s = (float)avx2_i8_dot(pq.q0, pq.q1, pq.q2, pq.q3, &idx->C_mean_i8[g * 64]) * base_mult * idx->C_mean_sc[g];
                float ub_ball = l2_s + q_err_slack * idx->C_mean_sc[g] + q_ball_mult * idx->C_radius[g];
                if (ub_ball < local_tau) continue;

                chunks_scanned++;
                int base_t = g * 16;
                float q_slack_chunk = 0.5f * csc * q_l1 + 1e-3f;
                float i8_thresh = local_tau - q_slack_chunk;
                __m128i d0 = avx2_i8_dot4(pq.q0, pq.q1, pq.q2, pq.q3, &idx->k_i8[(base_t + 0) * 64]);
                __m128i d1 = avx2_i8_dot4(pq.q0, pq.q1, pq.q2, pq.q3, &idx->k_i8[(base_t + 4) * 64]);
                __m128i d2 = avx2_i8_dot4(pq.q0, pq.q1, pq.q2, pq.q3, &idx->k_i8[(base_t + 8) * 64]);
                __m128i d3 = avx2_i8_dot4(pq.q0, pq.q1, pq.q2, pq.q3, &idx->k_i8[(base_t + 12) * 64]);
                float sb[16] __attribute__((aligned(32)));
                __m256 sv = _mm256_set1_ps(base_mult * csc);
                _mm256_store_ps(sb, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1, d0)), sv));
                _mm256_store_ps(sb + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3, d2)), sv));
                for (int j = 0; j < 16; j++) {
                    if (sb[j] >= i8_thresh) {
                        int t = base_t + j;
                        float exact_s = dot64_fp32(Q, &X_fp32[t * 64]);
                        heap_push(lh, exact_s, t);
                        float new_tau = heap_min_val(lh);
                        if (new_tau > local_tau) local_tau = new_tau;
                    }
                }
            }
        }
    }

    TopKHeap merged; heap_init(&merged, K);
    for (int t = -1; t < mt; t++) {
        const TopKHeap *hp = (t < 0) ? &seed_heap : &theaps[t];
        for (int i = 0; i < hp->size; i++) {
            Hit h = hp->h[i];
            int dup = 0;
            for (int j = 0; j < merged.size; j++) if (merged.h[j].id == h.id) { dup = 1; break; }
            if (!dup) heap_push(&merged, h.score, h.id);
        }
    }
    qsort(merged.h, merged.size, sizeof(Hit), cmp_hit_desc);
    for (int i = 0; i < K; i++) out_hits[i] = merged.h[i];
    *out_chunks_scanned = chunks_scanned;
}

static void brute_force_topk(const float *X, int N, const float *Q, int K, Hit *out_hits) {
    TopKHeap hp; heap_init(&hp, K);
    for (int t = 0; t < N; t++) { float s = dot64_fp32(Q, &X[t * 64]); heap_push(&hp, s, t); }
    qsort(hp.h, hp.size, sizeof(Hit), cmp_hit_desc);
    for (int i = 0; i < K; i++) out_hits[i] = hp.h[i];
}

int main(int argc, char **argv) {
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    printf("=== USE-CASE 2: ZERO-BUILD EXACT VECTOR ENGINE (N=%d, D=64) ===\n", N);

    float *X = aligned_alloc64((size_t)N * 64 * 4);
    int M2 = N / 16;
    #pragma omp parallel
    {
        uint64_t rng = 2026ULL + (uint64_t)omp_get_thread_num() * 0x9e3779b97f4a7c15ULL; float bk[64];
        #pragma omp for schedule(static)
        for (int g = 0; g < M2; g++) {
            for (int d = 0; d < 64; d++) bk[d] = 0.25f * rand_normal(&rng);
            for (int i = 0; i < 16; i++) { int t = g * 16 + i; for (int d = 0; d < 64; d++) X[t * 64 + d] = bk[d] + 0.04f * rand_normal(&rng); }
        }
    }

    float Q[64]; uint64_t r = 99; float qn2 = 0;
    for (int d = 0; d < 64; d++) { Q[d] = rand_normal(&r); qn2 += Q[d] * Q[d]; }
    for (int j = 0; j < 60; j++) {
        int pos = (int)((long long)(j + 1) * N / 63) - 7;
        float strength = 15.0f - j * 0.18f;
        float sk = strength * 8.0f / qn2;
        for (int d = 0; d < 64; d++) X[pos * 64 + d] = Q[d] * sk + 0.02f * rand_normal(&r);
    }

    double build_ms = 0;
    VecExactIndex idx = build_vec_index(X, N, &build_ms);
    double idx_mib = ((double)idx.P * sizeof(VecSuperPage) + (double)idx.M2 * (64 + 64 + 64 + 12) + (double)N * 64.0) / (1024 * 1024);
    printf("Zero-Build Index Time: %.1f ms | Index Footprint (excl. FP32): %.2f MiB (vs %.1f MiB FP32 = %.2fx)\n",
           build_ms, idx_mib, (double)N * 256.0 / (1024 * 1024), ((double)N * 256.0 / (1024 * 1024)) / idx_mib);

    int Ks[3] = {1, 10, 50};
    for (int ki = 0; ki < 3; ki++) {
        int K = Ks[ki];
        Hit ref[64], got[64];
        double t0 = now_ms(); brute_force_topk(X, N, Q, K, ref); double bf_ms = now_ms() - t0;
        double mn = 1e9, sum = 0; int ck = 0; int runs = smoke ? 2 : 15;
        for (int run = 0; run < runs; run++) {
            double s0 = now_ms(); vec_exact_topk(&idx, X, Q, K, got, &ck); double dt = now_ms() - s0;
            if (dt < mn) mn = dt; sum += dt;
        }
        int matches = 0;
        for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) if (got[i].id == ref[j].id) { matches++; break; }
        printf("  Top-%2d | BruteForce=%.3fms | XPv4-Exact=%.3fms min / %.3fms avg (%.1fx, %.0f QPS) | Chunks=%d/%d | Recall@%d = %.2f%% (%d/%d)\n",
               K, bf_ms, mn, sum / runs, bf_ms / mn, 1000.0 / mn, ck, idx.M2, K, 100.0 * matches / K, matches, K);
    }

    aligned_free64(X); aligned_free64(idx.pages); aligned_free64(idx.C_L_q); aligned_free64(idx.C_U_q); aligned_free64(idx.C_mean_i8);
    aligned_free64(idx.C_scale); aligned_free64(idx.C_mean_sc); aligned_free64(idx.C_radius); aligned_free64(idx.k_i8);
    return 0;
}
