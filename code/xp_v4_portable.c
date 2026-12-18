// xp_v4_portable.c - portable build of the XENO-PHOTON v4 (HYPERION-X) source
// provided by the author, with only the platform glue changed:
//   - _aligned_malloc / QueryPerformanceCounter on Windows
//   - GetProcessMemoryInfo instead of /proc/self/status for the peak RSS
//   - _aligned_free instead of free() on every aligned allocation
// The algorithm (packed SuperPage struct, single OpenMP region, 4-way AVX2 dot,
// fast_exp256 chunk softmax, INT8/INT4 Tier-0, exact L0 argmax) is unchanged.
//
// Build (MinGW):  gcc -O3 -mavx2 -mfma -fopenmp code/xp_v4_portable.c -o xp_v4_portable -lm -lpsapi
// Build (Linux):  gcc -O3 -march=native -ffp-contract=off -fopenmp code/xp_v4_portable.c -o xp_v4_portable -lm
// Run:            xp_v4_portable [smoke]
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
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <malloc.h>
#include <psapi.h>
static inline double now_ms(void) {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return 1000.0 * (double)c.QuadPart / (double)f.QuadPart;
}
static inline void *aligned_alloc64(size_t bytes) {
    void *p = _aligned_malloc(bytes, 64); if (p) memset(p, 0, bytes); return p;
}
static inline void aligned_free64(void *p) { _aligned_free(p); }
static size_t get_vmhwm_kb(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (size_t)(pmc.PeakWorkingSetSize / 1024);
    return 0;
}
#else
#include <time.h>
static inline double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static inline void *aligned_alloc64(size_t bytes) {
    void *p = NULL; if (posix_memalign(&p, 64, bytes) != 0) return NULL; memset(p, 0, bytes); return p;
}
static inline void aligned_free64(void *p) { free(p); }
static size_t get_vmhwm_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256]; size_t val = 0;
    while (fgets(line, sizeof(line), f)) { if (sscanf(line, "VmHWM: %zu kB", &val) == 1) break; }
    fclose(f);
    return val;
}
#endif

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline float rand_uniform(uint64_t *s) {
    return (float)((splitmix64(s) >> 40) * (1.0 / 16777216.0));
}
static inline float rand_normal(uint64_t *s) {
    float u1 = rand_uniform(s);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * rand_uniform(s));
}
static inline int8_t clamp_i8(int v) { return v < -127 ? -127 : (v > 127 ? 127 : (int8_t)v); }
static inline int8_t clamp_i4(int v) { return v < -7 ? -7 : (v > 7 ? 7 : (int8_t)v); }

/* ==================== AVX2 KERNELS ==================== */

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
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int d = 0; d < 64; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), acc1);
    }
    return avx2_hsum_ps(_mm256_add_ps(acc0, acc1));
}
/* AVX-512 VNNI variants, compiled via target attributes so the rest of the
   file stays AVX2. vpdpwssd is a signed 16x16 dot-accumulate into int32: the
   same integer sum as the AVX2 vpmaddwd path, so results are bit-identical. */
static int g_avx512 = -1;
static inline int use_avx512(void) {
    if (g_avx512 < 0)
        g_avx512 = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                    __builtin_cpu_supports("avx512vnni")) ? 1 : 0;
    return g_avx512;
}
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static int32_t avx512_box_ub_dot(
    const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3,
    const __m256i neg_lo, const __m256i neg_hi, const int8_t *L_q, const int8_t *U_q)
{
    __m512i qlo = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    __m512i qhi = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
    __m256i b0 = _mm256_blendv_epi8(_mm256_load_si256((const __m256i *)(U_q)),
                                   _mm256_load_si256((const __m256i *)(L_q)), neg_lo);
    __m256i b1 = _mm256_blendv_epi8(_mm256_load_si256((const __m256i *)(U_q + 32)),
                                   _mm256_load_si256((const __m256i *)(L_q + 32)), neg_hi);
    __m512i acc = _mm512_dpwssd_epi32(_mm512_setzero_si512(), qlo, _mm512_cvtepi8_epi16(b0));
    acc = _mm512_dpwssd_epi32(acc, qhi, _mm512_cvtepi8_epi16(b1));
    return _mm512_reduce_add_epi32(acc);
}
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static int32_t avx512_i8_dot(
    const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3, const int8_t *k)
{
    __m512i qlo = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    __m512i qhi = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
    __m512i acc = _mm512_dpwssd_epi32(_mm512_setzero_si512(), qlo,
                                     _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(k))));
    acc = _mm512_dpwssd_epi32(acc, qhi,
                             _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(k + 32))));
    return _mm512_reduce_add_epi32(acc);
}

static inline int32_t avx2_box_ub_dot(
    const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3,
    const __m256i neg_lo, const __m256i neg_hi, const int8_t *L_q, const int8_t *U_q)
{
    if (use_avx512()) return avx512_box_ub_dot(q0, q1, q2, q3, neg_lo, neg_hi, L_q, U_q);
    __m256i l0 = _mm256_load_si256((const __m256i *)(L_q));
    __m256i u0 = _mm256_load_si256((const __m256i *)(U_q));
    __m256i b0 = _mm256_blendv_epi8(u0, l0, neg_lo);
    __m256i l1 = _mm256_load_si256((const __m256i *)(L_q + 32));
    __m256i u1 = _mm256_load_si256((const __m256i *)(U_q + 32));
    __m256i b1 = _mm256_blendv_epi8(u1, l1, neg_hi);
    __m256i acc = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0, 1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1, 1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(
    const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3, const int8_t *k)
{
    if (use_avx512()) return avx512_i8_dot(q0, q1, q2, q3, k);
    __m256i k0 = _mm256_loadu_si256((const __m256i *)(k));
    __m256i k1 = _mm256_loadu_si256((const __m256i *)(k + 32));
    __m256i acc = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1))));
    return avx2_hsum_epi32(acc);
}

/* 4-way horizontal AVX2 INT8 dot product: evaluates 4 consecutive 64-dim tokens simultaneously! */
static inline __m128i avx2_i8_dot4(
    const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3, const int8_t *k)
{
    __m256i a0, a1, a2, a3;
    {
        __m256i k0 = _mm256_load_si256((const __m256i *)(k));
        __m256i k1 = _mm256_load_si256((const __m256i *)(k + 32));
        a0 = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1))));
    }
    {
        __m256i k0 = _mm256_load_si256((const __m256i *)(k + 64));
        __m256i k1 = _mm256_load_si256((const __m256i *)(k + 96));
        a1 = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1))));
    }
    {
        __m256i k0 = _mm256_load_si256((const __m256i *)(k + 128));
        __m256i k1 = _mm256_load_si256((const __m256i *)(k + 160));
        a2 = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1))));
    }
    {
        __m256i k0 = _mm256_load_si256((const __m256i *)(k + 192));
        __m256i k1 = _mm256_load_si256((const __m256i *)(k + 224));
        a3 = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0, 1))));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1, 1))));
    }
    __m256i h01 = _mm256_hadd_epi32(a0, a1);
    __m256i h23 = _mm256_hadd_epi32(a2, a3);
    __m256i h   = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

static inline int32_t avx2_i4_dot(
    const __m256i q0, const __m256i q1, const __m256i q2, const __m256i q3, const uint8_t *k_packed)
{
    __m256i pk = _mm256_loadu_si256((const __m256i *)k_packed);
    __m256i mask0f = _mm256_set1_epi8(0x0F), bias8 = _mm256_set1_epi8(8);
    __m256i lo = _mm256_sub_epi8(_mm256_and_si256(pk, mask0f), bias8);
    __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f), bias8);
    __m256i acc = _mm256_madd_epi16(q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(lo)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(lo, 1))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(hi))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(hi, 1))));
    return avx2_hsum_epi32(acc);
}

static inline __m256 fast_exp256_ps(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 tmp = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, tmp);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

static inline void avx2_accum_i8(float *acc, const int8_t *v, float scale_w) {
    __m256 sw = _mm256_set1_ps(scale_w);
    for (int d = 0; d < 64; d += 16) {
        __m128i vi = _mm_loadu_si128((const __m128i *)(v + d));
        _mm256_storeu_ps(acc + d,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)), sw, _mm256_loadu_ps(acc + d)));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi, 8))), sw, _mm256_loadu_ps(acc + d + 8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc, float alpha, const int8_t *v, float scale_w) {
    __m256 al = _mm256_set1_ps(alpha), sw = _mm256_set1_ps(scale_w);
    for (int d = 0; d < 64; d += 16) {
        __m128i vi = _mm_loadu_si128((const __m128i *)(v + d));
        _mm256_storeu_ps(acc + d,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)), sw, _mm256_mul_ps(_mm256_loadu_ps(acc + d), al)));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi, 8))), sw, _mm256_mul_ps(_mm256_loadu_ps(acc + d + 8), al)));
    }
}
static inline void avx2_accum_i4(float *acc, const uint8_t *v_packed, float scale_w, int do_alpha, float alpha) {
    __m256i pk = _mm256_loadu_si256((const __m256i *)v_packed);
    __m256i mask0f = _mm256_set1_epi8(0x0F), bias8 = _mm256_set1_epi8(8);
    __m256i lo = _mm256_sub_epi8(_mm256_and_si256(pk, mask0f), bias8);
    __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f), bias8);
    __m256 sw = _mm256_set1_ps(scale_w), al = _mm256_set1_ps(alpha);
    __m128i parts[4] = {
        _mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1),
        _mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1)
    };
    for (int p = 0; p < 4; p++) {
        int d = p * 16;
        __m256 vf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[p]));
        __m256 vf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(parts[p], 8)));
        __m256 a0 = _mm256_loadu_ps(acc + d), a1 = _mm256_loadu_ps(acc + d + 8);
        if (do_alpha) { a0 = _mm256_mul_ps(a0, al); a1 = _mm256_mul_ps(a1, al); }
        _mm256_storeu_ps(acc + d,     _mm256_fmadd_ps(vf0, sw, a0));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(vf1, sw, a1));
    }
}

/* ==================== QUERY PREP ==================== */

typedef struct {
    int16_t q_i16[D_DIM];
    float qs, q_l2, q_l1_err;
    __m256i q0, q1, q2, q3, neg_lo, neg_hi;
} PreparedQ;

static void prepare_q(const float *Q, PreparedQ *pq) {
    float amax = 1e-12f, norm2 = 0.0f;
    for (int d = 0; d < D_DIM; d++) { float a = fabsf(Q[d]); if (a > amax) amax = a; norm2 += Q[d]*Q[d]; }
    pq->q_l2 = sqrtf(norm2);
    float qs = amax / 32767.0f, inv_qs = 32767.0f / amax, l1_err = 0.0f;
    int8_t neg_bytes[64];
    for (int d = 0; d < D_DIM; d++) {
        int v = (int)lrintf(Q[d] * inv_qs);
        if (v > 32767) v = 32767; if (v < -32767) v = -32767;
        pq->q_i16[d] = (int16_t)v;
        neg_bytes[d] = (v < 0) ? (int8_t)-1 : (int8_t)0;
        l1_err += fabsf(Q[d] - (float)v * qs);
    }
    pq->qs = qs; pq->q_l1_err = l1_err;
    pq->q0 = _mm256_loadu_si256((const __m256i *)(pq->q_i16));
    pq->q1 = _mm256_loadu_si256((const __m256i *)(pq->q_i16 + 16));
    pq->q2 = _mm256_loadu_si256((const __m256i *)(pq->q_i16 + 32));
    pq->q3 = _mm256_loadu_si256((const __m256i *)(pq->q_i16 + 48));
    pq->neg_lo = _mm256_loadu_si256((const __m256i *)(neg_bytes));
    pq->neg_hi = _mm256_loadu_si256((const __m256i *)(neg_bytes + 32));
}

/* ==================== MODELS ==================== */

typedef struct { int T; float *K, *V; } VanillaKV;
typedef struct { int M2; float *K_l2, *V_l2; } PhotonKV;

/* XPv2 faithful baseline */
typedef struct {
    int T, M2, P;
    int8_t *P_L_q, *P_U_q; float *P_scale;
    int8_t *C_L_q, *C_U_q; float *C_scale;
    int8_t *k_l2_i8, *v_l2_i8; float *k_l2_sc, *v_l2_sc;
    int8_t *k_i8, *v_i8; float *k_sc, *v_sc;
} XPv2;

typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64];
    int8_t U_q[64];
    int8_t k_mean_i8[64];
    int8_t v_mean_i8[64];
    float  scale;
    float  k_sc;
    float  v_sc;
    float  radius;
} XPv4SuperPage;

typedef struct {
    int T, M2, P, use_int4;
    XPv4SuperPage *pages;
    int8_t *C_L_q, *C_U_q; float *C_scale;
    int8_t *k_l2_i8, *v_l2_i8; float *k_l2_sc, *v_l2_sc, *C_radius;
    int8_t *k_i8, *v_i8;
    uint8_t *k_i4, *v_i4;
    float *k_sc, *v_sc;
} XPv4;

static void build_synthetic_kv(VanillaKV *vk, int T, int n_needles, const int *needle_pos,
                               const float *needle_K, const float *needle_V, uint64_t seed)
{
    vk->T = T;
    vk->K = (float *)aligned_alloc64((size_t)T * D_DIM * sizeof(float));
    vk->V = (float *)aligned_alloc64((size_t)T * D_DIM * sizeof(float));
    int M2 = T / CHUNK_SZ;
    #pragma omp parallel
    {
        uint64_t rng = seed + (uint64_t)omp_get_thread_num() * 0x9e3779b97f4a7c15ULL + 12345ULL;
        float bk[D_DIM], bv[D_DIM];
        #pragma omp for schedule(static)
        for (int g = 0; g < M2; g++) {
            for (int d = 0; d < D_DIM; d++) { bk[d] = 0.25f * rand_normal(&rng); bv[d] = 0.25f * rand_normal(&rng); }
            for (int i = 0; i < CHUNK_SZ; i++) {
                int t = g * CHUNK_SZ + i;
                for (int d = 0; d < D_DIM; d++) {
                    vk->K[t * D_DIM + d] = bk[d] + 0.04f * rand_normal(&rng);
                    vk->V[t * D_DIM + d] = bv[d] + 0.04f * rand_normal(&rng);
                }
            }
        }
    }
    for (int n = 0; n < n_needles; n++) {
        memcpy(&vk->K[needle_pos[n] * D_DIM], &needle_K[n * D_DIM], D_DIM * sizeof(float));
        memcpy(&vk->V[needle_pos[n] * D_DIM], &needle_V[n * D_DIM], D_DIM * sizeof(float));
    }
}

static PhotonKV build_photon(const VanillaKV *vk) {
    PhotonKV pk; pk.M2 = vk->T / CHUNK_SZ;
    pk.K_l2 = (float *)aligned_alloc64((size_t)pk.M2 * D_DIM * sizeof(float));
    pk.V_l2 = (float *)aligned_alloc64((size_t)pk.M2 * D_DIM * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < pk.M2; g++) {
        float sk[D_DIM] = {0}, sv[D_DIM] = {0};
        for (int i = 0; i < CHUNK_SZ; i++) {
            const float *kp = &vk->K[(g*16+i)*64], *vp = &vk->V[(g*16+i)*64];
            for (int d = 0; d < 64; d++) { sk[d] += kp[d]; sv[d] += vp[d]; }
        }
        for (int d = 0; d < 64; d++) { pk.K_l2[g*64+d] = sk[d] * 0.0625f; pk.V_l2[g*64+d] = sv[d] * 0.0625f; }
    }
    return pk;
}

static XPv2 build_xpv2(const VanillaKV *vk) {
    XPv2 xp; xp.T = vk->T; xp.M2 = vk->T / CHUNK_SZ; xp.P = vk->T / PAGE_SZ;
    xp.P_L_q = aligned_alloc64((size_t)xp.P*64); xp.P_U_q = aligned_alloc64((size_t)xp.P*64); xp.P_scale = aligned_alloc64((size_t)xp.P*4);
    xp.C_L_q = aligned_alloc64((size_t)xp.M2*64); xp.C_U_q = aligned_alloc64((size_t)xp.M2*64); xp.C_scale = aligned_alloc64((size_t)xp.M2*4);
    xp.k_l2_i8 = aligned_alloc64((size_t)xp.M2*64); xp.v_l2_i8 = aligned_alloc64((size_t)xp.M2*64);
    xp.k_l2_sc = aligned_alloc64((size_t)xp.M2*4); xp.v_l2_sc = aligned_alloc64((size_t)xp.M2*4);
    xp.k_i8 = aligned_alloc64((size_t)xp.T*64); xp.v_i8 = aligned_alloc64((size_t)xp.T*64);
    xp.k_sc = aligned_alloc64((size_t)xp.M2*4); xp.v_sc = aligned_alloc64((size_t)xp.M2*4);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < xp.P; p++) {
        float pm[64], pM[64]; for (int d=0;d<64;d++){pm[d]=1e30f;pM[d]=-1e30f;}
        for (int pc=0;pc<16;pc++){
            int g=p*16+pc; float cm[64],cM[64],sk[64]={0},sv[64]={0},va=1e-12f;
            for(int d=0;d<64;d++){cm[d]=1e30f;cM[d]=-1e30f;}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){float kv=vk->K[t*64+d],vv=vk->V[t*64+d];if(kv<cm[d])cm[d]=kv;if(kv>cM[d])cM[d]=kv;if(fabsf(vv)>va)va=fabsf(vv);sk[d]+=kv;sv[d]+=vv;}}
            float ca=1e-12f;for(int d=0;d<64;d++){if(cm[d]<pm[d])pm[d]=cm[d];if(cM[d]>pM[d])pM[d]=cM[d];float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]);if(a>ca)ca=a;}
            float csc=ca/127.0f,ic=127.0f/ca,vsc=va/127.0f,iv=127.0f/va;
            xp.C_scale[g]=csc;xp.k_sc[g]=csc;xp.v_sc[g]=vsc;
            for(int d=0;d<64;d++){xp.C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic));xp.C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){xp.k_i8[t*64+d]=clamp_i8((int)lrintf(vk->K[t*64+d]*ic));xp.v_i8[t*64+d]=clamp_i8((int)lrintf(vk->V[t*64+d]*iv));}}
            float ka=1e-12f,va2=1e-12f;for(int d=0;d<64;d++){sk[d]*=0.0625f;sv[d]*=0.0625f;if(fabsf(sk[d])>ka)ka=fabsf(sk[d]);if(fabsf(sv[d])>va2)va2=fabsf(sv[d]);}
            xp.k_l2_sc[g]=ka/127.0f;xp.v_l2_sc[g]=va2/127.0f;float ik2=127.0f/ka,iv2=127.0f/va2;
            for(int d=0;d<64;d++){xp.k_l2_i8[g*64+d]=clamp_i8((int)lrintf(sk[d]*ik2));xp.v_l2_i8[g*64+d]=clamp_i8((int)lrintf(sv[d]*iv2));}
        }
        float pa=1e-12f;for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]);if(a>pa)pa=a;}
        float psc=pa/127.0f,ip=127.0f/pa;xp.P_scale[p]=psc;
        for(int d=0;d<64;d++){xp.P_L_q[p*64+d]=clamp_i8((int)floorf(pm[d]*ip));xp.P_U_q[p*64+d]=clamp_i8((int)ceilf(pM[d]*ip));}
    }
    return xp;
}
static void free_xpv2(XPv2 *xp) {
    aligned_free64(xp->P_L_q); aligned_free64(xp->P_U_q); aligned_free64(xp->P_scale);
    aligned_free64(xp->C_L_q); aligned_free64(xp->C_U_q); aligned_free64(xp->C_scale);
    aligned_free64(xp->k_l2_i8); aligned_free64(xp->v_l2_i8); aligned_free64(xp->k_l2_sc); aligned_free64(xp->v_l2_sc);
    aligned_free64(xp->k_i8); aligned_free64(xp->v_i8); aligned_free64(xp->k_sc); aligned_free64(xp->v_sc);
}

static XPv4 build_xpv4(const VanillaKV *vk, int use_int4) {
    XPv4 xp; memset(&xp, 0, sizeof(xp));
    xp.T = vk->T; xp.M2 = vk->T / CHUNK_SZ; xp.P = vk->T / PAGE_SZ; xp.use_int4 = use_int4;
    xp.pages = (XPv4SuperPage *)aligned_alloc64((size_t)xp.P * sizeof(XPv4SuperPage));
    xp.C_L_q = aligned_alloc64((size_t)xp.M2*64); xp.C_U_q = aligned_alloc64((size_t)xp.M2*64); xp.C_scale = aligned_alloc64((size_t)xp.M2*4);
    xp.k_l2_i8 = aligned_alloc64((size_t)xp.M2*64); xp.v_l2_i8 = aligned_alloc64((size_t)xp.M2*64);
    xp.k_l2_sc = aligned_alloc64((size_t)xp.M2*4); xp.v_l2_sc = aligned_alloc64((size_t)xp.M2*4); xp.C_radius = aligned_alloc64((size_t)xp.M2*4);
    xp.k_sc = aligned_alloc64((size_t)xp.M2*4); xp.v_sc = aligned_alloc64((size_t)xp.M2*4);
    if (use_int4) {
        xp.k_i4 = aligned_alloc64((size_t)xp.T*32); xp.v_i4 = aligned_alloc64((size_t)xp.T*32);
    } else {
        xp.k_i8 = aligned_alloc64((size_t)xp.T*64); xp.v_i8 = aligned_alloc64((size_t)xp.T*64);
    }

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < xp.P; p++) {
        float pm[64], pM[64], pkm[64]={0}, pvm[64]={0};
        for (int d=0;d<64;d++){pm[d]=1e30f;pM[d]=-1e30f;}
        for (int pc=0;pc<16;pc++){
            int g=p*16+pc; float cm[64],cM[64],sk[64]={0},sv[64]={0},va=1e-12f;
            for(int d=0;d<64;d++){cm[d]=1e30f;cM[d]=-1e30f;}
            for(int i=0;i<16;i++){
                int t=g*16+i;
                for(int d=0;d<64;d++){
                    float kv=vk->K[t*64+d],vv=vk->V[t*64+d];
                    if(kv<cm[d])cm[d]=kv; if(kv>cM[d])cM[d]=kv;
                    if(fabsf(vv)>va)va=fabsf(vv); sk[d]+=kv; sv[d]+=vv;
                }
            }
            float ca=1e-12f;
            for(int d=0;d<64;d++){
                if(cm[d]<pm[d])pm[d]=cm[d]; if(cM[d]>pM[d])pM[d]=cM[d];
                float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]); if(a>ca)ca=a;
            }
            float csc=ca/127.0f, ic=127.0f/ca;
            xp.C_scale[g]=csc;
            for(int d=0;d<64;d++){xp.C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic)); xp.C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
            if (use_int4) {
                float k4=ca/7.0f, ik4=7.0f/ca, v4=va/7.0f, iv4=7.0f/va;
                xp.k_sc[g]=k4; xp.v_sc[g]=v4;
                for(int i=0;i<16;i++){
                    int t=g*16+i; uint8_t *kp=&xp.k_i4[t*32], *vp=&xp.v_i4[t*32];
                    for(int d=0;d<32;d++){
                        kp[d]=(uint8_t)(((clamp_i4((int)lrintf(vk->K[t*64+d+32]*ik4))+8)<<4)|(clamp_i4((int)lrintf(vk->K[t*64+d]*ik4))+8));
                        vp[d]=(uint8_t)(((clamp_i4((int)lrintf(vk->V[t*64+d+32]*iv4))+8)<<4)|(clamp_i4((int)lrintf(vk->V[t*64+d]*iv4))+8));
                    }
                }
            } else {
                float vsc=va/127.0f, iv=127.0f/va;
                xp.k_sc[g]=csc; xp.v_sc[g]=vsc;
                for(int i=0;i<16;i++){
                    int t=g*16+i;
                    for(int d=0;d<64;d++){
                        xp.k_i8[t*64+d]=clamp_i8((int)lrintf(vk->K[t*64+d]*ic));
                        xp.v_i8[t*64+d]=clamp_i8((int)lrintf(vk->V[t*64+d]*iv));
                    }
                }
            }
            float ka=1e-12f, va2=1e-12f;
            for(int d=0;d<64;d++){sk[d]*=0.0625f;sv[d]*=0.0625f;pkm[d]+=sk[d];pvm[d]+=sv[d]; if(fabsf(sk[d])>ka)ka=fabsf(sk[d]); if(fabsf(sv[d])>va2)va2=fabsf(sv[d]);}
            float k2=ka/127.0f, v2=va2/127.0f, ik2=127.0f/ka, iv2=127.0f/va2, qm[64];
            xp.k_l2_sc[g]=k2; xp.v_l2_sc[g]=v2;
            for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2)); xp.k_l2_i8[g*64+d]=qv; qm[d]=qv*k2; xp.v_l2_i8[g*64+d]=clamp_i8((int)lrintf(sv[d]*iv2));}
            float mr=0; for(int i=0;i<16;i++){int t=g*16+i; float r=0; for(int d=0;d<64;d++){float df=vk->K[t*64+d]-qm[d]; r+=df*df;} if(r>mr)mr=r;}
            xp.C_radius[g]=sqrtf(mr);
        }
        XPv4SuperPage *sp = &xp.pages[p];
        float pa=1e-12f; for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]); if(a>pa)pa=a;}
        float psc=pa/127.0f, ip=127.0f/pa; sp->scale=psc;
        for(int d=0;d<64;d++){sp->L_q[d]=clamp_i8((int)floorf(pm[d]*ip)); sp->U_q[d]=clamp_i8((int)ceilf(pM[d]*ip));}
        float pka=1e-12f, pva=1e-12f;
        for(int d=0;d<64;d++){pkm[d]*=0.0625f; pvm[d]*=0.0625f; if(fabsf(pkm[d])>pka)pka=fabsf(pkm[d]); if(fabsf(pvm[d])>pva)pva=fabsf(pvm[d]);}
        float pksc=pka/127.0f, pvsc=pva/127.0f, ipk=127.0f/pka, ipv=127.0f/pva, pqm[64];
        sp->k_sc=pksc; sp->v_sc=pvsc;
        for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pkm[d]*ipk)); sp->k_mean_i8[d]=qv; pqm[d]=qv*pksc; sp->v_mean_i8[d]=clamp_i8((int)lrintf(pvm[d]*ipv));}
        float mr=0; for(int i=0;i<256;i++){int t=p*256+i; float r=0; for(int d=0;d<64;d++){float df=vk->K[t*64+d]-pqm[d]; r+=df*df;} if(r>mr)mr=r;}
        sp->radius=sqrtf(mr);
    }
    return xp;
}
static void free_xpv4(XPv4 *xp) {
    aligned_free64(xp->pages);
    aligned_free64(xp->C_L_q); aligned_free64(xp->C_U_q); aligned_free64(xp->C_scale);
    aligned_free64(xp->k_l2_i8); aligned_free64(xp->v_l2_i8); aligned_free64(xp->k_l2_sc); aligned_free64(xp->v_l2_sc); aligned_free64(xp->C_radius);
    aligned_free64(xp->k_i8); aligned_free64(xp->v_i8); aligned_free64(xp->k_i4); aligned_free64(xp->v_i4);
    aligned_free64(xp->k_sc); aligned_free64(xp->v_sc);
}

/* ==================== BASELINE DECODERS ==================== */

static void vanilla_decode(const VanillaKV *vk, const float *Q, float *out, float *out_max, int *out_arg) {
    int T = vk->T; float inv_sqrt_d = 0.125f;
    int max_thr = omp_get_max_threads();
    float *t_m = alloca(max_thr*4); double *t_l = alloca(max_thr*8); int *t_arg = alloca(max_thr*4);
    float *t_acc = aligned_alloc64((size_t)max_thr*64*4);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num(); float m=-1e30f; double l=0; int arg=0; float acc[64]={0};
        #pragma omp for schedule(static)
        for (int t = 0; t < T; t++) {
            float s = dot64_fp32(Q, &vk->K[t*64]) * inv_sqrt_d;
            const float *vp = &vk->V[t*64];
            if (s > m) { float al = (l==0)?0:expf(m-s); for(int d=0;d<64;d++)acc[d]=acc[d]*al+vp[d]; l=l*(double)al+1.0; m=s; arg=t; }
            else { float w = expf(s-m); for(int d=0;d<64;d++)acc[d]+=w*vp[d]; l+=(double)w; }
        }
        t_m[tid]=m; t_l[tid]=l; t_arg[tid]=arg; memcpy(&t_acc[tid*64], acc, 256);
    }
    int nt = omp_get_max_threads(); float gm=-1e30f; int garg=0;
    for(int i=0;i<nt;i++) if(t_l[i]>0 && t_m[i]>gm){gm=t_m[i]; garg=t_arg[i];}
    double gl=0; float gacc[64]={0};
    for(int i=0;i<nt;i++){if(t_l[i]==0)continue; float w=expf(t_m[i]-gm); gl+=t_l[i]*w; for(int d=0;d<64;d++)gacc[d]+=w*t_acc[i*64+d];}
    float il=(float)(1.0/gl); for(int d=0;d<64;d++) out[d]=gacc[d]*il; *out_max=gm; *out_arg=garg; aligned_free64(t_acc);
}

static void photon_decode(const PhotonKV *pk, const float *Q, float *out, float *out_max, int *out_chunk) {
    int M2 = pk->M2; float m=-1e30f; double l=0; int arg=0; float acc[64]={0};
    for (int g = 0; g < M2; g++) {
        float s = dot64_fp32(Q, &pk->K_l2[g*64]) * 0.125f;
        const float *vp = &pk->V_l2[g*64];
        if (s > m) { float al=(l==0)?0:expf(m-s); for(int d=0;d<64;d++)acc[d]=acc[d]*al+vp[d]; l=l*(double)al+1; m=s; arg=g; }
        else { float w=expf(s-m); for(int d=0;d<64;d++)acc[d]+=w*vp[d]; l+=w; }
    }
    float il=(float)(1.0/l); for(int d=0;d<64;d++) out[d]=acc[d]*il; *out_max=m; *out_chunk=arg;
}

static void xpv2_decode(const XPv2 *xp, const float *Q, float delta_cut,
                        float *out, float *out_max, int *out_arg, int *out_ck)
{
    int16_t qi[64]; float amax=1e-12f; for(int d=0;d<64;d++)if(fabsf(Q[d])>amax)amax=fabsf(Q[d]);
    float qs=amax/16383.0f, iq=16383.0f/amax; int8_t nb[64];
    for(int d=0;d<64;d++){int v=(int)lrintf(Q[d]*iq); if(v>16383)v=16383; if(v<-16383)v=-16383; qi[d]=(int16_t)v; nb[d]=(v<0)?-1:0;}
    __m256i q0=_mm256_loadu_si256((const __m256i*)qi), q1=_mm256_loadu_si256((const __m256i*)(qi+16));
    __m256i q2=_mm256_loadu_si256((const __m256i*)(qi+32)), q3=_mm256_loadu_si256((const __m256i*)(qi+48));
    __m256i n0=_mm256_loadu_si256((const __m256i*)nb), n1=_mm256_loadu_si256((const __m256i*)(nb+32));
    float bm=qs*0.125f, qes=0.5f*qs*127.0f*64.0f*0.125f;
    int P=xp->P; float *pub=alloca(P*4); int t8[8]={0}; float v8[8]; for(int i=0;i<8;i++)v8[i]=-1e30f;
    for(int p=0;p<P;p++){
        float psc=xp->P_scale[p], u=(float)avx2_box_ub_dot(q0,q1,q2,q3,n0,n1,&xp->P_L_q[p*64],&xp->P_U_q[p*64])*bm*psc+qes*psc;
        pub[p]=u;
        if(u>v8[7]){int pos=7;while(pos>0&&u>v8[pos-1]){v8[pos]=v8[pos-1];t8[pos]=t8[pos-1];pos--;}v8[pos]=u;t8[pos]=p;}
    }
    float mb=-1e30f; int ab=0;
    for(int i=0;i<8;i++){int p=t8[i];if(p>=P)continue;for(int t=p*256;t<(p+1)*256;t++){float s=(float)avx2_i8_dot(q0,q1,q2,q3,&xp->k_i8[t*64])*bm*xp->k_sc[t>>4];if(s>mb){mb=s;ab=t;}}}
    float th=mb-delta_cut;
    int mt=omp_get_max_threads(); float *tm=alloca(mt*4); double *tl=alloca(mt*8); float *ta=aligned_alloc64((size_t)mt*256); int ck=0;
    #pragma omp parallel reduction(+:ck)
    {
        int tid=omp_get_thread_num(); float m=-1e30f; double l=0; float acc[64]={0};
        #pragma omp for schedule(dynamic,16)
        for(int p=0;p<P;p++){
            if(pub[p]<th){
                for(int pc=0;pc<16;pc++){int g=p*16+pc;float s=(float)avx2_i8_dot(q0,q1,q2,q3,&xp->k_l2_i8[g*64])*bm*xp->k_l2_sc[g]+2.772588722f;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&xp->v_l2_i8[g*64],xp->v_l2_sc[g]);l=l*(double)al+1;m=s;}
                    else{avx2_accum_i8(acc,&xp->v_l2_i8[g*64],expf(s-m)*xp->v_l2_sc[g]);l+=(double)expf(s-m);}}
            }else{
                for(int pc=0;pc<16;pc++){int g=p*16+pc;float csc=xp->C_scale[g],cub=(float)avx2_box_ub_dot(q0,q1,q2,q3,n0,n1,&xp->C_L_q[g*64],&xp->C_U_q[g*64])*bm*csc+qes*csc;
                    if(cub<th){float s=(float)avx2_i8_dot(q0,q1,q2,q3,&xp->k_l2_i8[g*64])*bm*xp->k_l2_sc[g]+2.772588722f;
                        if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&xp->v_l2_i8[g*64],xp->v_l2_sc[g]);l=l*(double)al+1;m=s;}
                        else{avx2_accum_i8(acc,&xp->v_l2_i8[g*64],expf(s-m)*xp->v_l2_sc[g]);l+=(double)expf(s-m);}
                    }else{ck++;float ks=xp->k_sc[g],vs=xp->v_sc[g];
                        for(int i=0;i<16;i++){int t=g*16+i;float s=(float)avx2_i8_dot(q0,q1,q2,q3,&xp->k_i8[t*64])*bm*ks;
                            if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&xp->v_i8[t*64],vs);l=l*(double)al+1;m=s;}
                            else{avx2_accum_i8(acc,&xp->v_i8[t*64],expf(s-m)*vs);l+=(double)expf(s-m);}}}
                }
            }
        }
        tm[tid]=m;tl[tid]=l;memcpy(&ta[tid*64],acc,256);
    }
    int nt=omp_get_max_threads(); float gm=-1e30f; for(int i=0;i<nt;i++)if(tl[i]>0&&tm[i]>gm)gm=tm[i];
    double gl=0; float gacc[64]={0};
    for(int i=0;i<nt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;for(int d=0;d<64;d++)gacc[d]+=w*ta[i*64+d];}
    float il=(float)(1.0/gl); for(int d=0;d<64;d++)out[d]=gacc[d]*il; *out_max=mb; *out_arg=ab; *out_ck=ck; aligned_free64(ta);
}

/* ==================== XPv4 HYPERION-X SINGLE DECODE ==================== */
static void xpv4_decode_core(const XPv4 *xp, const float *Q, float delta_cut,
                        float *out, float *out_max, int *out_arg, int *out_ck,
                        float *out_lnz)
{
    PreparedQ pq; prepare_q(Q, &pq);
    const float base_mult = pq.qs * 0.125f;
    const float q_err_slack = pq.q_l1_err * 127.0f * 0.125f;
    const float q_ball_mult = pq.q_l2 * 0.125f;
    const float ln16 = 2.772588722f, ln256 = 5.545177444f;

    int P = xp->P;
    int max_thr = omp_get_max_threads();
    float *page_ub = alloca((size_t)P * 4);
    float *page_l3 = alloca((size_t)P * 4);
    int   *thr_top_idx = alloca((size_t)max_thr * 8 * 4);
    float *thr_top_val = alloca((size_t)max_thr * 8 * 4);
    float *t_m = alloca((size_t)max_thr * 4);
    double *t_l = alloca((size_t)max_thr * 8);
    float *t_l0_max = alloca((size_t)max_thr * 4);
    int   *t_l0_arg = alloca((size_t)max_thr * 4);
    float *t_acc = aligned_alloc64((size_t)max_thr * 64 * 4);

    float m_best = -1e30f; int arg_best = 0;
    float thresh = 0, thresh_l2 = 0, thresh_zero = 0;
    int chunks_kept = 0;

    #pragma omp parallel reduction(+:chunks_kept)
    {
        int tid = omp_get_thread_num();
        int nthr = omp_get_num_threads();
        int *l_idx = &thr_top_idx[tid * 8];
        float *l_val = &thr_top_val[tid * 8];
        for (int k = 0; k < 8; k++) { l_idx[k] = 0; l_val[k] = -1e30f; }

        /* Phase 1: Packed Super-Page Scan */
        #pragma omp for schedule(static) nowait
        for (int p = 0; p < P; p++) {
            const XPv4SuperPage *sp = &xp->pages[p];
            float psc = sp->scale;
            float ub_box = (float)avx2_box_ub_dot(pq.q0, pq.q1, pq.q2, pq.q3, pq.neg_lo, pq.neg_hi,
                                                  sp->L_q, sp->U_q) * base_mult * psc + q_err_slack * psc;
            float l3_s = (float)avx2_i8_dot(pq.q0, pq.q1, pq.q2, pq.q3, sp->k_mean_i8) * base_mult * sp->k_sc;
            page_l3[p] = l3_s;
            float ub_ball = l3_s + q_err_slack * sp->k_sc + q_ball_mult * sp->radius;
            float ub = (ub_box < ub_ball) ? ub_box : ub_ball;
            page_ub[p] = ub;
            if (ub > l_val[7]) {
                int pos = 7;
                while (pos > 0 && ub > l_val[pos - 1]) { l_val[pos] = l_val[pos - 1]; l_idx[pos] = l_idx[pos - 1]; pos--; }
                l_val[pos] = ub; l_idx[pos] = p;
            }
        }
        #pragma omp barrier

        /* Phase 2: Single-thread Top-8 merge & probe */
        #pragma omp single
        {
            int top8_idx[8] = {0}; float top8_val[8];
            for (int k = 0; k < 8; k++) top8_val[k] = -1e30f;
            for (int t = 0; t < nthr; t++) {
                for (int k = 0; k < 8; k++) {
                    float ub = thr_top_val[t * 8 + k]; int idx = thr_top_idx[t * 8 + k];
                    if (ub > top8_val[7]) {
                        int pos = 7;
                        while (pos > 0 && ub > top8_val[pos - 1]) { top8_val[pos] = top8_val[pos - 1]; top8_idx[pos] = top8_idx[pos - 1]; pos--; }
                        top8_val[pos] = ub; top8_idx[pos] = idx;
                    }
                }
            }
            for (int i = 0; i < 8; i++) {
                int p = top8_idx[i];
                if (p >= P) continue;
                for (int pc = 0; pc < PAGE_CHUNKS; pc++) {
                    int g = p * PAGE_CHUNKS + pc;
                    float csc = xp->C_scale[g];
                    float ub_box = (float)avx2_box_ub_dot(pq.q0, pq.q1, pq.q2, pq.q3, pq.neg_lo, pq.neg_hi,
                                                          &xp->C_L_q[g*64], &xp->C_U_q[g*64]) * base_mult * csc + q_err_slack * csc;
                    float l2_s = (float)avx2_i8_dot(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_l2_i8[g*64]) * base_mult * xp->k_l2_sc[g];
                    float ub_ball = l2_s + q_err_slack * xp->k_l2_sc[g] + q_ball_mult * xp->C_radius[g];
                    float cub = (ub_box < ub_ball) ? ub_box : ub_ball;
                    if (cub < m_best - delta_cut) continue;
                    float ksc = xp->k_sc[g];
                    for (int j = 0; j < CHUNK_SZ; j++) {
                        int t = g * CHUNK_SZ + j;
                        int32_t dot = xp->use_int4
                            ? avx2_i4_dot(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_i4[t * 32])
                            : avx2_i8_dot(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_i8[t * 64]);
                        float s = (float)dot * base_mult * ksc;
                        if (s > m_best) { m_best = s; arg_best = t; }
                    }
                }
            }
            thresh      = m_best - delta_cut;
            thresh_l2   = m_best - (delta_cut + 7.0f);
            thresh_zero = m_best - 21.0f;
        } /* implicit barrier */

        /* Phase 3: L3-Skip + L2 Fallback + Vectorized Chunk L0 Softmax */
        float m = -1e30f; double l = 0.0; float acc[64] = {0};
        float l0_max = -1e30f; int l0_arg = 0;

        #pragma omp for schedule(dynamic, 32) nowait
        for (int p = 0; p < P; p++) {
            float pub = page_ub[p];
            if (pub < thresh_zero) continue;
            if (pub < thresh_l2) {
                const XPv4SuperPage *sp = &xp->pages[p];
                float s = page_l3[p] + ln256;
                if (s > m) { float al = (l==0)?0:expf(m-s); avx2_scale_accum_i8(acc, al, sp->v_mean_i8, sp->v_sc); l = l*(double)al+1.0; m = s; }
                else { float w = expf(s-m); avx2_accum_i8(acc, sp->v_mean_i8, w * sp->v_sc); l += (double)w; }
                continue;
            }
            if (pub < thresh) {
                for (int pc = 0; pc < 16; pc++) {
                    int g = p * 16 + pc;
                    float s = (float)avx2_i8_dot(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_l2_i8[g*64]) * base_mult * xp->k_l2_sc[g] + ln16;
                    if (s > m) { float al=(l==0)?0:expf(m-s); avx2_scale_accum_i8(acc, al, &xp->v_l2_i8[g*64], xp->v_l2_sc[g]); l=l*(double)al+1; m=s; }
                    else { float w=expf(s-m); avx2_accum_i8(acc, &xp->v_l2_i8[g*64], w * xp->v_l2_sc[g]); l+=w; }
                }
                continue;
            }
            for (int pc = 0; pc < 16; pc++) {
                int g = p * 16 + pc;
                float csc = xp->C_scale[g];
                float ub_box = (float)avx2_box_ub_dot(pq.q0, pq.q1, pq.q2, pq.q3, pq.neg_lo, pq.neg_hi,
                                                      &xp->C_L_q[g*64], &xp->C_U_q[g*64]) * base_mult * csc + q_err_slack * csc;
                float l2_s = (float)avx2_i8_dot(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_l2_i8[g*64]) * base_mult * xp->k_l2_sc[g];
                float ub_ball = l2_s + q_err_slack * xp->k_l2_sc[g] + q_ball_mult * xp->C_radius[g];
                float cub = (ub_box < ub_ball) ? ub_box : ub_ball;
                if (cub < thresh) {
                    float s = l2_s + ln16;
                    if (s > m) { float al=(l==0)?0:expf(m-s); avx2_scale_accum_i8(acc, al, &xp->v_l2_i8[g*64], xp->v_l2_sc[g]); l=l*(double)al+1; m=s; }
                    else { float w=expf(s-m); avx2_accum_i8(acc, &xp->v_l2_i8[g*64], w * xp->v_l2_sc[g]); l+=w; }
                } else {
                    chunks_kept++;
                    float ksc = xp->k_sc[g], vsc = xp->v_sc[g];
                    if (!xp->use_int4) {
                        float sc_buf[16] __attribute__((aligned(32)));
                        __m256 scale_v = _mm256_set1_ps(base_mult * ksc);
                        int base_t = g * 16;
                        __m128i d0 = avx2_i8_dot4(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_i8[(base_t + 0) * 64]);
                        __m128i d1 = avx2_i8_dot4(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_i8[(base_t + 4) * 64]);
                        __m128i d2 = avx2_i8_dot4(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_i8[(base_t + 8) * 64]);
                        __m128i d3 = avx2_i8_dot4(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_i8[(base_t + 12) * 64]);
                        __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1, d0)), scale_v);
                        __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3, d2)), scale_v);
                        _mm256_store_ps(sc_buf, s0);
                        _mm256_store_ps(sc_buf + 8, s1);

                        float cmax = -1e30f; int carg = base_t;
                        for (int i = 0; i < 16; i++) {
                            if (sc_buf[i] > cmax) { cmax = sc_buf[i]; carg = base_t + i; }
                        }
                        if (cmax > l0_max) { l0_max = cmax; l0_arg = carg; }

                        float new_m = (cmax > m) ? cmax : m;
                        __m256 vm = _mm256_set1_ps(new_m);
                        __m256 w0 = fast_exp256_ps(_mm256_sub_ps(s0, vm));
                        __m256 w1 = fast_exp256_ps(_mm256_sub_ps(s1, vm));
                        float w_buf[16] __attribute__((aligned(32)));
                        _mm256_store_ps(w_buf, w0);
                        _mm256_store_ps(w_buf + 8, w1);

                        if (cmax > m && l > 0.0) {
                            float al = expf(m - new_m);
                            __m256 val = _mm256_set1_ps(al);
                            for (int d = 0; d < 64; d += 8) _mm256_storeu_ps(acc + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), val));
                            l *= (double)al;
                        }
                        m = new_m;
                        float wsum = avx2_hsum_ps(_mm256_add_ps(w0, w1));
                        l += (double)wsum;
                        for (int i = 0; i < 16; i++) {
                            avx2_accum_i8(acc, &xp->v_i8[(base_t + i) * 64], w_buf[i] * vsc);
                        }
                    } else {
                        for (int i = 0; i < 16; i++) {
                            int t = g * 16 + i;
                            float s = (float)avx2_i4_dot(pq.q0, pq.q1, pq.q2, pq.q3, &xp->k_i4[t*32]) * base_mult * ksc;
                            if (s > l0_max) { l0_max = s; l0_arg = t; }
                            if (s > m) { float al=(l==0)?0:expf(m-s); avx2_accum_i4(acc, &xp->v_i4[t*32], vsc, 1, al); l=l*(double)al+1; m=s; }
                            else { float w=expf(s-m); avx2_accum_i4(acc, &xp->v_i4[t*32], w*vsc, 0, 0); l+=w; }
                        }
                    }
                }
            }
        }
        t_m[tid] = m; t_l[tid] = l; t_l0_max[tid] = l0_max; t_l0_arg[tid] = l0_arg;
        memcpy(&t_acc[tid * 64], acc, 256);
    }

    int nt = omp_get_max_threads();
    float gm = -1e30f, gl0_max = m_best; int gl0_arg = arg_best;
    for (int i = 0; i < nt; i++) {
        if (t_l[i] > 0.0 && t_m[i] > gm) gm = t_m[i];
        if (t_l0_max[i] > gl0_max) { gl0_max = t_l0_max[i]; gl0_arg = t_l0_arg[i]; }
    }
    double gl = 0.0; float gacc[64] = {0};
    for (int i = 0; i < nt; i++) {
        if (t_l[i] == 0.0) continue;
        float w = expf(t_m[i] - gm); gl += t_l[i] * (double)w;
        for (int d = 0; d < 64; d++) gacc[d] += w * t_acc[i * 64 + d];
    }
    float il = (float)(1.0 / gl);
    for (int d = 0; d < 64; d++) out[d] = gacc[d] * il;
    *out_max = gl0_max; *out_arg = gl0_arg; *out_ck = chunks_kept;
    if (out_lnz) *out_lnz = gm + (float)log((double)gl);
    aligned_free64(t_acc);
}

/* Backwards-compatible wrapper: same behaviour, no log-partition. */
static void xpv4_decode(const XPv4 *xp, const float *Q, float delta_cut,
                        float *out, float *out_max, int *out_arg, int *out_ck)
{
    xpv4_decode_core(xp, Q, delta_cut, out, out_max, out_arg, out_ck, NULL);
}

/* ==================== XPv4 HYPERION-X MULTI-AGENT BATCH (B <= 16) ==================== */
static void xpv4_batch_decode(const XPv4 *xp, int B, const float *Qs, float delta_cut,
                              float *outs, float *out_maxs, int *out_args, int *out_ck)
{
    PreparedQ pq[16];
    float bm[16], qes[16], qbm[16];
    for (int b = 0; b < B; b++) {
        prepare_q(&Qs[b * 64], &pq[b]);
        bm[b] = pq[b].qs * 0.125f;
        qes[b] = pq[b].q_l1_err * 127.0f * 0.125f;
        qbm[b] = pq[b].q_l2 * 0.125f;
    }
    const float ln16 = 2.772588722f, ln256 = 5.545177444f;
    int P = xp->P;
    int max_thr = omp_get_max_threads();
    float *page_ub = aligned_alloc64((size_t)P * B * 4);
    float *page_l3 = aligned_alloc64((size_t)P * B * 4);
    int   *tti = alloca((size_t)max_thr * B * 8 * 4);
    float *ttv = alloca((size_t)max_thr * B * 8 * 4);
    float *tm = alloca((size_t)max_thr * B * 4);
    double *tl = alloca((size_t)max_thr * B * 8);
    float *tl0m = alloca((size_t)max_thr * B * 4);
    int   *tl0a = alloca((size_t)max_thr * B * 4);
    float *tacc = aligned_alloc64((size_t)max_thr * B * 64 * 4);

    float mb[16], th[16], th_l2[16], th_z[16];
    int ab[16];
    int ck = 0;

    #pragma omp parallel reduction(+:ck)
    {
        int tid = omp_get_thread_num();
        int nthr = omp_get_num_threads();
        for (int i = 0; i < B * 8; i++) { tti[(tid*B)*8 + i] = 0; ttv[(tid*B)*8 + i] = -1e30f; }

        #pragma omp for schedule(static) nowait
        for (int p = 0; p < P; p++) {
            const XPv4SuperPage *sp = &xp->pages[p];
            float psc = sp->scale, pksc = sp->k_sc, prad = sp->radius;
            __m256i l0 = _mm256_load_si256((const __m256i *)sp->L_q);
            __m256i u0 = _mm256_load_si256((const __m256i *)sp->U_q);
            __m256i l1 = _mm256_load_si256((const __m256i *)(sp->L_q + 32));
            __m256i u1 = _mm256_load_si256((const __m256i *)(sp->U_q + 32));
            __m256i m0 = _mm256_load_si256((const __m256i *)sp->k_mean_i8);
            __m256i m1 = _mm256_load_si256((const __m256i *)(sp->k_mean_i8 + 32));
            __m256i m0l = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(m0)), m0h = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(m0, 1));
            __m256i m1l = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(m1)), m1h = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(m1, 1));

            for (int b = 0; b < B; b++) {
                __m256i b0 = _mm256_blendv_epi8(u0, l0, pq[b].neg_lo);
                __m256i b1 = _mm256_blendv_epi8(u1, l1, pq[b].neg_hi);
                __m256i ba = _mm256_madd_epi16(pq[b].q0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
                ba = _mm256_add_epi32(ba, _mm256_madd_epi16(pq[b].q1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0, 1))));
                ba = _mm256_add_epi32(ba, _mm256_madd_epi16(pq[b].q2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
                ba = _mm256_add_epi32(ba, _mm256_madd_epi16(pq[b].q3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1, 1))));
                float ub_box = (float)avx2_hsum_epi32(ba) * bm[b] * psc + qes[b] * psc;

                __m256i ma = _mm256_madd_epi16(pq[b].q0, m0l);
                ma = _mm256_add_epi32(ma, _mm256_madd_epi16(pq[b].q1, m0h));
                ma = _mm256_add_epi32(ma, _mm256_madd_epi16(pq[b].q2, m1l));
                ma = _mm256_add_epi32(ma, _mm256_madd_epi16(pq[b].q3, m1h));
                float l3s = (float)avx2_hsum_epi32(ma) * bm[b] * pksc;
                page_l3[p*B+b] = l3s;
                float ub_ball = l3s + qes[b] * pksc + qbm[b] * prad;
                float ub = (ub_box < ub_ball) ? ub_box : ub_ball;
                page_ub[p*B+b] = ub;

                int *li = &tti[(tid*B+b)*8]; float *lv = &ttv[(tid*B+b)*8];
                if (ub > lv[7]) { int pos=7; while(pos>0 && ub>lv[pos-1]){lv[pos]=lv[pos-1];li[pos]=li[pos-1];pos--;} lv[pos]=ub; li[pos]=p; }
            }
        }
        #pragma omp barrier

        #pragma omp for schedule(static)
        for (int b = 0; b < B; b++) {
            int t8[8] = {0}; float v8[8]; for (int k=0;k<8;k++) v8[k]=-1e30f;
            for (int t=0;t<nthr;t++) for (int k=0;k<8;k++) {
                float u=ttv[(t*B+b)*8+k]; int id=tti[(t*B+b)*8+k];
                if (u>v8[7]){int pos=7;while(pos>0&&u>v8[pos-1]){v8[pos]=v8[pos-1];t8[pos]=t8[pos-1];pos--;}v8[pos]=u;t8[pos]=id;}
            }
            mb[b]=-1e30f; ab[b]=0;
            for (int k=0;k<8;k++) {
                int p=t8[k]; if(p>=P)continue;
                for (int pc=0;pc<16;pc++) {
                    int g=p*16+pc;
                    float csc=xp->C_scale[g];
                    float ub_box=(float)avx2_box_ub_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,pq[b].neg_lo,pq[b].neg_hi,&xp->C_L_q[g*64],&xp->C_U_q[g*64])*bm[b]*csc+qes[b]*csc;
                    float l2s=(float)avx2_i8_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&xp->k_l2_i8[g*64])*bm[b]*xp->k_l2_sc[g];
                    float ub_ball=l2s+qes[b]*xp->k_l2_sc[g]+qbm[b]*xp->C_radius[g];
                    if ((ub_box < ub_ball ? ub_box : ub_ball) < mb[b] - delta_cut) continue;
                    float ks=xp->k_sc[g];
                    for (int j=0;j<16;j++) {
                        int t=g*16+j;
                        int32_t dot = xp->use_int4 ? avx2_i4_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&xp->k_i4[t*32])
                                                   : avx2_i8_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&xp->k_i8[t*64]);
                        float s = (float)dot * bm[b] * ks;
                        if (s > mb[b]) { mb[b]=s; ab[b]=t; }
                    }
                }
            }
            th[b]=mb[b]-delta_cut; th_l2[b]=mb[b]-(delta_cut+7.0f); th_z[b]=mb[b]-21.0f;
        }

        float m[16], l0m[16], acc[16][64]; double l[16]; int l0a[16];
        for (int b=0;b<B;b++){m[b]=-1e30f;l[b]=0;l0m[b]=-1e30f;l0a[b]=0;memset(acc[b],0,256);}

        #pragma omp for schedule(dynamic, 16) nowait
        for (int p = 0; p < P; p++) {
            uint32_t ma=0, ml2=0, ml3=0;
            for (int b=0;b<B;b++) {
                float u=page_ub[p*B+b];
                if (u >= th[b]) ma |= (1u<<b);
                else if (u >= th_l2[b]) ml2 |= (1u<<b);
                else if (u >= th_z[b]) ml3 |= (1u<<b);
            }
            if ((ma|ml2|ml3) == 0u) continue;
            if (ml3) {
                const XPv4SuperPage *sp = &xp->pages[p];
                uint32_t mk = ml3;
                while (mk) {
                    int b = __builtin_ctz(mk); mk &= mk - 1;
                    float s = page_l3[p*B+b] + ln256;
                    if (s>m[b]){float al=(l[b]==0)?0:expf(m[b]-s);avx2_scale_accum_i8(acc[b],al,sp->v_mean_i8,sp->v_sc);l[b]=l[b]*(double)al+1;m[b]=s;}
                    else{float w=expf(s-m[b]);avx2_accum_i8(acc[b],sp->v_mean_i8,w*sp->v_sc);l[b]+=w;}
                }
            }
            if (ml2) {
                for (int pc=0;pc<16;pc++) {
                    int g=p*16+pc; const int8_t *kp=&xp->k_l2_i8[g*64], *vp=&xp->v_l2_i8[g*64];
                    float k2=xp->k_l2_sc[g], v2=xp->v_l2_sc[g]; uint32_t mk=ml2;
                    while (mk) {
                        int b = __builtin_ctz(mk); mk &= mk - 1;
                        float s=(float)avx2_i8_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,kp)*bm[b]*k2+ln16;
                        if (s>m[b]){float al=(l[b]==0)?0:expf(m[b]-s);avx2_scale_accum_i8(acc[b],al,vp,v2);l[b]=l[b]*(double)al+1;m[b]=s;}
                        else{float w=expf(s-m[b]);avx2_accum_i8(acc[b],vp,w*v2);l[b]+=w;}
                    }
                }
            }
            if (ma) {
                for (int pc=0;pc<16;pc++) {
                    int g=p*16+pc; float csc=xp->C_scale[g], k2=xp->k_l2_sc[g], v2=xp->v_l2_sc[g], cr=xp->C_radius[g];
                    uint32_t mk=ma;
                    while (mk) {
                        int b = __builtin_ctz(mk); mk &= mk - 1;
                        float ub_box=(float)avx2_box_ub_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,pq[b].neg_lo,pq[b].neg_hi,&xp->C_L_q[g*64],&xp->C_U_q[g*64])*bm[b]*csc+qes[b]*csc;
                        float l2s=(float)avx2_i8_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&xp->k_l2_i8[g*64])*bm[b]*k2;
                        float ub_ball=l2s+qes[b]*k2+qbm[b]*cr;
                        if ((ub_box < ub_ball ? ub_box : ub_ball) < th[b]) {
                            float s=l2s+ln16; const int8_t *vp=&xp->v_l2_i8[g*64];
                            if(s>m[b]){float al=(l[b]==0)?0:expf(m[b]-s);avx2_scale_accum_i8(acc[b],al,vp,v2);l[b]=l[b]*(double)al+1;m[b]=s;}
                            else{float w=expf(s-m[b]);avx2_accum_i8(acc[b],vp,w*v2);l[b]+=w;}
                        } else {
                            ck++; float ks=xp->k_sc[g], vs=xp->v_sc[g];
                            for (int i=0;i<16;i++) {
                                int t=g*16+i;
                                int32_t dot = xp->use_int4 ? avx2_i4_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&xp->k_i4[t*32])
                                                           : avx2_i8_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&xp->k_i8[t*64]);
                                float s=(float)dot*bm[b]*ks;
                                if(s>l0m[b]){l0m[b]=s;l0a[b]=t;}
                                if(s>m[b]){float al=(l[b]==0)?0:expf(m[b]-s);if(xp->use_int4)avx2_accum_i4(acc[b],&xp->v_i4[t*32],vs,1,al);else avx2_scale_accum_i8(acc[b],al,&xp->v_i8[t*64],vs);l[b]=l[b]*(double)al+1;m[b]=s;}
                                else{float w=expf(s-m[b]);if(xp->use_int4)avx2_accum_i4(acc[b],&xp->v_i4[t*32],w*vs,0,0);else avx2_accum_i8(acc[b],&xp->v_i8[t*64],w*vs);l[b]+=w;}
                            }
                        }
                    }
                }
            }
        }
        for (int b=0;b<B;b++){tm[tid*B+b]=m[b];tl[tid*B+b]=l[b];tl0m[tid*B+b]=l0m[b];tl0a[tid*B+b]=l0a[b];memcpy(&tacc[(tid*B+b)*64],acc[b],256);}
    }

    int nt = omp_get_max_threads();
    for (int b=0;b<B;b++) {
        float gm=-1e30f, g0m=mb[b]; int g0a=ab[b];
        for (int i=0;i<nt;i++){if(tl[i*B+b]>0&&tm[i*B+b]>gm)gm=tm[i*B+b];if(tl0m[i*B+b]>g0m){g0m=tl0m[i*B+b];g0a=tl0a[i*B+b];}}
        double gl=0; float gacc[64]={0};
        for (int i=0;i<nt;i++){if(tl[i*B+b]==0)continue;float w=expf(tm[i*B+b]-gm);gl+=tl[i*B+b]*w;for(int d=0;d<64;d++)gacc[d]+=w*tacc[(i*B+b)*64+d];}
        float il=(float)(1.0/gl); for(int d=0;d<64;d++)outs[b*64+d]=gacc[d]*il;
        out_maxs[b]=g0m; out_args[b]=g0a;
    }
    *out_ck = ck;
    aligned_free64(tacc); aligned_free64(page_ub); aligned_free64(page_l3);
}

static float cosine_sim(const float *a, const float *b, int D) {
    double dot = 0, na = 0, nb = 0;
    for (int d=0;d<D;d++){dot+=(double)a[d]*b[d];na+=(double)a[d]*a[d];nb+=(double)b[d]*b[d];}
    return (na==0||nb==0)?0.0f:(float)(dot/(sqrt(na)*sqrt(nb)));
}
static void make_needle(uint64_t seed, float strength, float *Q, float *Kn, float *Vs) {
    uint64_t rng = seed; float qn2 = 0.0f;
    for (int d=0;d<64;d++){Q[d]=rand_normal(&rng);qn2+=Q[d]*Q[d];Vs[d]=rand_normal(&rng);}
    float sk = strength * 8.0f / qn2;
    for (int d=0;d<64;d++) Kn[d] = Q[d] * sk;
}

int main(int argc, char **argv) {
    int smoke_mode = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    if (smoke_mode) {
        int T = 8192, npos = 5123;
        float Q[64], Kn[64], Vs[64]; make_needle(42, 14.70f, Q, Kn, Vs);
        VanillaKV vk; build_synthetic_kv(&vk, T, 1, &npos, Kn, Vs, 1337);
        XPv2 xp2 = build_xpv2(&vk);
        XPv4 xp4_8 = build_xpv4(&vk, 0), xp4_4 = build_xpv4(&vk, 1);
        float o0[64], o2[64], o48[64], o44[64], m0, m2, m48, m44;
        int a0, a2, a48, a44, ck2, ck48, ck44;
        vanilla_decode(&vk, Q, o0, &m0, &a0);
        xpv2_decode(&xp2, Q, 5.0f, o2, &m2, &a2, &ck2);
        xpv4_decode(&xp4_8, Q, 5.0f, o48, &m48, &a48, &ck48);
        xpv4_decode(&xp4_4, Q, 5.0f, o44, &m44, &a44, &ck44);
        printf("SMOKE B=1: arg=(gt=%d v2=%d v4i8=%d v4i4=%d) cos=(v2=%.5f v4i8=%.5f v4i4=%.5f) ck=(%d,%d,%d)\n",
               a0, a2, a48, a44, cosine_sim(o2,o0,64), cosine_sim(o48,o0,64), cosine_sim(o44,o0,64), ck2, ck48, ck44);
        int B=8, pos[8]; float Qs[8*64], Kn8[8*64], Vs8[8*64], ob[8*64], mb[8]; int ab[8], ckb=0;
        for(int b=0;b<8;b++){pos[b]=200+b*900; make_needle(100+b, 14.70f, &Qs[b*64], &Kn8[b*64], &Vs8[b*64]);}
        aligned_free64(vk.K); aligned_free64(vk.V); free_xpv2(&xp2); free_xpv4(&xp4_8); free_xpv4(&xp4_4);
        build_synthetic_kv(&vk, T, 8, pos, Kn8, Vs8, 7777);
        xp4_8 = build_xpv4(&vk, 0);
        xpv4_batch_decode(&xp4_8, B, Qs, 5.0f, ob, mb, ab, &ckb);
        int hits=0; for(int b=0;b<8;b++) if(ab[b]==pos[b]) hits++;
        printf("SMOKE B=8: hits=%d/8 ck=%d\n", hits, ckb);
        aligned_free64(vk.K); aligned_free64(vk.V); free_xpv4(&xp4_8);
        return 0;
    }

    printf("==========================================================================\n");
    printf("1) VERIFICATION CODEX v4.0 (T=1M, D=64): Moderate(0.825) & Strong(14.70)\n");
    printf("==========================================================================\n");
    {
        int T = 1048576, npos = 742193;
        float strengths[2] = {0.8250f, 14.70f};
        for (int si = 0; si < 2; si++) {
            float Q[64], Kn[64], Vs[64]; make_needle(42, strengths[si], Q, Kn, Vs);
            VanillaKV vk; build_synthetic_kv(&vk, T, 1, &npos, Kn, Vs, 1337);
            PhotonKV pk = build_photon(&vk);
            XPv2 xp2 = build_xpv2(&vk);
            XPv4 xp4 = build_xpv4(&vk, 0);
            float og[64], op[64], o2[64], o4[64], mg, mp, m2, m4;
            int ag, ap, a2, a4, ck2, ck4;
            double tg=1e9, tp=1e9, t2=1e9, t4=1e9;
            for(int r=0;r<4;r++){double t0=now_ms();vanilla_decode(&vk,Q,og,&mg,&ag);double dt=now_ms()-t0;if(dt<tg)tg=dt;}
            for(int r=0;r<4;r++){double t0=now_ms();photon_decode(&pk,Q,op,&mp,&ap);double dt=now_ms()-t0;if(dt<tp)tp=dt;}
            for(int r=0;r<5;r++){double t0=now_ms();xpv2_decode(&xp2,Q,5.0f,o2,&m2,&a2,&ck2);double dt=now_ms()-t0;if(dt<t2)t2=dt;}
            for(int r=0;r<15;r++){double t0=now_ms();xpv4_decode(&xp4,Q,5.0f,o4,&m4,&a4,&ck4);double dt=now_ms()-t0;if(dt<t4)t4=dt;}
            printf("[Strength=%.4f] Van=%.3fms (max=%.4f arg=%d)\n", strengths[si], tg, mg, ag);
            printf("  PHOTON RecG : %.3fms (%.2fx) max=%.4f chunk=%d cos_GT=%.4f\n", tp, tg/tp, mp, ap, cosine_sim(op,og,64));
            printf("  XPv2 (Codex): %.3fms (%.2fx) max=%.4f arg=%d cos_GT=%.5f ck=%d/65536\n", t2, tg/t2, m2, a2, cosine_sim(o2,og,64), ck2);
            printf("  XPv4-i8     : %.3fms (%.2fx vs Van, %.2fx vs v2) max=%.4f arg=%d cos_GT=%.5f ck=%d/65536\n",
                   t4, tg/t4, t2/t4, m4, a4, cosine_sim(o4,og,64), ck4);
            aligned_free64(vk.K); aligned_free64(vk.V); aligned_free64(pk.K_l2); aligned_free64(pk.V_l2); free_xpv2(&xp2); free_xpv4(&xp4);
        }
    }

    printf("\n==========================================================================\n");
    printf("2) CONTEXT SCALING SWEEP (16K -> 1M) & INT4 COMPRESSION (XPv2 vs XPv4)\n");
    printf("==========================================================================\n");
    int Ts[] = {16384, 65536, 262144, 524288, 1048576};
    for (int ti = 0; ti < 5; ti++) {
        int T = Ts[ti], npos = (int)(0.7078 * T);
        float Q[64], Kn[64], Vs[64]; make_needle(42 + ti, 14.70f, Q, Kn, Vs);
        VanillaKV vk; build_synthetic_kv(&vk, T, 1, &npos, Kn, Vs, 1337);
        XPv2 xp2 = build_xpv2(&vk);
        XPv4 xp4_8 = build_xpv4(&vk, 0);
        XPv4 xp4_4 = build_xpv4(&vk, 1);
        float og[64], o2[64], o48[64], o44[64], mg, m2, m48, m44;
        int ag, a2, a48, a44, ck2, ck48, ck44;
        double tg=1e9, t2=1e9, t48=1e9, t44=1e9;
        int runs = (T >= 524288) ? 5 : 10;
        for(int r=0;r<runs;r++){double t0=now_ms();vanilla_decode(&vk,Q,og,&mg,&ag);double dt=now_ms()-t0;if(dt<tg)tg=dt;}
        for(int r=0;r<runs;r++){double t0=now_ms();xpv2_decode(&xp2,Q,5.0f,o2,&m2,&a2,&ck2);double dt=now_ms()-t0;if(dt<t2)t2=dt;}
        for(int r=0;r<20;r++){double t0=now_ms();xpv4_decode(&xp4_8,Q,5.0f,o48,&m48,&a48,&ck48);double dt=now_ms()-t0;if(dt<t48)t48=dt;}
        for(int r=0;r<20;r++){double t0=now_ms();xpv4_decode(&xp4_4,Q,5.0f,o44,&m44,&a44,&ck44);double dt=now_ms()-t0;if(dt<t44)t44=dt;}
        printf("T=%7d | Van=%7.3fms | XPv2=%6.3fms (%5.1fx) | XPv4-i8=%5.3fms (%6.1fx vs Van, %4.2fx vs v2) cos=%.5f ck=%d | XPv4-i4=%5.3fms (%6.1fx) cos=%.5f\n",
               T, tg, t2, tg/t2, t48, tg/t48, t2/t48, cosine_sim(o48,og,64), ck48, t44, tg/t44, cosine_sim(o44,og,64));
        aligned_free64(vk.K); aligned_free64(vk.V); free_xpv2(&xp2); free_xpv4(&xp4_8); free_xpv4(&xp4_4);
    }

    printf("\n==========================================================================\n");
    printf("3) 1M-TOKEN MULTI-AGENT SHARED-KV BATCH (B=8 & B=16)\n");
    printf("==========================================================================\n");
    {
        int T = 1048576, Bmax = 16, pos[16];
        float Qs[16*64], Kn[16*64], Vs[16*64];
        for (int b=0;b<Bmax;b++){pos[b]=50000+b*61000; make_needle(1000+b, 14.70f, &Qs[b*64], &Kn[b*64], &Vs[b*64]);}
        VanillaKV vk; build_synthetic_kv(&vk, T, Bmax, pos, Kn, Vs, 7777);
        XPv4 xp4_8 = build_xpv4(&vk, 0);
        XPv4 xp4_4 = build_xpv4(&vk, 1);

        int Bs[2] = {8, 16};
        for (int bi=0;bi<2;bi++) {
            int B = Bs[bi];
            float og[16*64], o48[16*64], o44[16*64], mg[16], m48[16], m44[16];
            int ag[16], a48[16], a44[16], ck48=0, ck44=0;
            double tg=1e9, t48=1e9, t44=1e9;
            for(int r=0;r<2;r++){double t0=now_ms();for(int b=0;b<B;b++)vanilla_decode(&vk,&Qs[b*64],&og[b*64],&mg[b],&ag[b]);double dt=now_ms()-t0;if(dt<tg)tg=dt;}
            for(int r=0;r<15;r++){double t0=now_ms();xpv4_batch_decode(&xp4_8,B,Qs,5.0f,o48,m48,a48,&ck48);double dt=now_ms()-t0;if(dt<t48)t48=dt;}
            for(int r=0;r<15;r++){double t0=now_ms();xpv4_batch_decode(&xp4_4,B,Qs,5.0f,o44,m44,a44,&ck44);double dt=now_ms()-t0;if(dt<t44)t44=dt;}

            int h48=0, h44=0; double c48=0, c44=0;
            for(int b=0;b<B;b++){if(a48[b]==pos[b])h48++;if(a44[b]==pos[b])h44++;c48+=cosine_sim(&o48[b*64],&og[b*64],64);c44+=cosine_sim(&o44[b*64],&og[b*64],64);}
            double m_van=512.0;
            double m_48=(4096.0*sizeof(XPv4SuperPage)+65536.0*(128+4+128+12)+T*128.0)/(1024*1024);
            double m_44=(4096.0*sizeof(XPv4SuperPage)+65536.0*(128+4+128+12)+T*64.0)/(1024*1024);
            printf("B=%2d | Van=%.3fms (%.1f q/s, 512 MiB)\n", B, tg, B*1000.0/tg);
            printf("     | XPv4-i8=%.3fms (%.1fx, %.1f q/s, %.1f MiB, TPM=%.1fx) hits=%d/%d cos=%.5f ck=%d\n",
                   t48, tg/t48, B*1000.0/t48, m_48, (tg/t48)*(m_van/m_48), h48, B, c48/B, ck48);
            printf("     | XPv4-i4=%.3fms (%.1fx, %.1f q/s, %.1f MiB, TPM=%.1fx) hits=%d/%d cos=%.5f ck=%d\n",
                   t44, tg/t44, B*1000.0/t44, m_44, (tg/t44)*(m_van/m_44), h44, B, c44/B, ck44);
        }
        aligned_free64(vk.K); aligned_free64(vk.V); free_xpv4(&xp4_8); free_xpv4(&xp4_4);
    }

    printf("\n==========================================================================\n");
    printf("4) COMPLETED ADVERSARIAL & DIFFUSE REGIMES (T=262,144 = 256K)\n");
    printf("==========================================================================\n");
    {
        int T = 262144;
        float Q[64]; uint64_t rng=999; float qn=0;
        for(int d=0;d<64;d++){Q[d]=rand_normal(&rng);qn+=Q[d]*Q[d];}
        float sc=3.0f/sqrtf(qn); for(int d=0;d<64;d++)Q[d]*=sc;
        VanillaKV vk; build_synthetic_kv(&vk, T, 0, NULL, NULL, NULL, 2026);
        XPv2 xp2=build_xpv2(&vk); XPv4 xp4=build_xpv4(&vk, 0);
        float og[64], o2[64], o4[64], mg, m2, m4; int ag, a2, a4, ck2, ck4;
        double tg=1e9, t2=1e9, t4=1e9;
        for(int r=0;r<5;r++){double t0=now_ms();vanilla_decode(&vk,Q,og,&mg,&ag);double dt=now_ms()-t0;if(dt<tg)tg=dt;}
        for(int r=0;r<5;r++){double t0=now_ms();xpv2_decode(&xp2,Q,3.0f,o2,&m2,&a2,&ck2);double dt=now_ms()-t0;if(dt<t2)t2=dt;}
        for(int r=0;r<10;r++){double t0=now_ms();xpv4_decode(&xp4,Q,3.0f,o4,&m4,&a4,&ck4);double dt=now_ms()-t0;if(dt<t4)t4=dt;}
        printf("[Adv1: No-Needle ||Q||=3, dc=3] Van=%.3fms | XPv2=%.3fms (%.2fx) cos=%.5f ck=%d | XPv4-i8=%.3fms (%.2fx vs Van, %.2fx vs v2) cos=%.5f ck=%d\n",
               tg, t2, tg/t2, cosine_sim(o2,og,64), ck2, t4, tg/t4, t2/t4, cosine_sim(o4,og,64), ck4);
        aligned_free64(vk.K); aligned_free64(vk.V); free_xpv2(&xp2); free_xpv4(&xp4);

        int npos[4]={15231, 88412, 172999, 241007}; float str[4]={14.5f, 13.0f, 11.5f, 10.0f};
        float Kn4[4*64], Vs4[4*64]; uint64_t r2=555; float qn2=0;
        for(int d=0;d<64;d++){Q[d]=rand_normal(&r2);qn2+=Q[d]*Q[d];}
        for(int n=0;n<4;n++){float sk=str[n]*8.0f/qn2;for(int d=0;d<64;d++){Kn4[n*64+d]=Q[d]*sk;Vs4[n*64+d]=rand_normal(&r2);}}
        build_synthetic_kv(&vk, T, 4, npos, Kn4, Vs4, 3030);
        xp2=build_xpv2(&vk); xp4=build_xpv4(&vk, 0);
        tg=1e9; t2=1e9; t4=1e9;
        for(int r=0;r<5;r++){double t0=now_ms();vanilla_decode(&vk,Q,og,&mg,&ag);double dt=now_ms()-t0;if(dt<tg)tg=dt;}
        for(int r=0;r<5;r++){double t0=now_ms();xpv2_decode(&xp2,Q,5.0f,o2,&m2,&a2,&ck2);double dt=now_ms()-t0;if(dt<t2)t2=dt;}
        for(int r=0;r<15;r++){double t0=now_ms();xpv4_decode(&xp4,Q,5.0f,o4,&m4,&a4,&ck4);double dt=now_ms()-t0;if(dt<t4)t4=dt;}
        printf("[Adv2: 4x Decaying Needles] Van=%.3fms arg=%d | XPv2=%.3fms cos=%.5f ck=%d | XPv4-i8=%.3fms (%.1fx vs Van, %.2fx vs v2) arg=%d cos=%.5f ck=%d\n",
               tg, ag, t2, cosine_sim(o2,og,64), ck2, t4, tg/t4, t2/t4, a4, cosine_sim(o4,og,64), ck4);
        aligned_free64(vk.K); aligned_free64(vk.V); free_xpv2(&xp2); free_xpv4(&xp4);

        float mids[4] = {6.0f, 8.0f, 10.0f, 12.0f};
        for (int mi=0;mi<4;mi++) {
            int np = 185432; float Qm[64], Km[64], Vm[64];
            make_needle(700+mi, mids[mi], Qm, Km, Vm);
            build_synthetic_kv(&vk, T, 1, &np, Km, Vm, 4040);
            xp2=build_xpv2(&vk); xp4=build_xpv4(&vk, 0);
            tg=1e9; t2=1e9; t4=1e9;
            for(int r=0;r<5;r++){double t0=now_ms();vanilla_decode(&vk,Qm,og,&mg,&ag);double dt=now_ms()-t0;if(dt<tg)tg=dt;}
            for(int r=0;r<5;r++){double t0=now_ms();xpv2_decode(&xp2,Qm,5.0f,o2,&m2,&a2,&ck2);double dt=now_ms()-t0;if(dt<t2)t2=dt;}
            for(int r=0;r<15;r++){double t0=now_ms();xpv4_decode(&xp4,Qm,5.0f,o4,&m4,&a4,&ck4);double dt=now_ms()-t0;if(dt<t4)t4=dt;}
            printf("[Adv3: Strength=%4.1f] Van=%.3fms | XPv2=%.3fms ck=%4d | XPv4-i8=%.3fms (%5.1fx vs Van, %4.2fx vs v2) arg=%d/%d cos=%.5f ck=%d\n",
                   mids[mi], tg, t2, ck2, t4, tg/t4, t2/t4, a4, np, cosine_sim(o4,og,64), ck4);
            aligned_free64(vk.K); aligned_free64(vk.V); free_xpv2(&xp2); free_xpv4(&xp4);
        }
    }

    printf("\nPeak Process Memory (VmHWM): %.1f MiB (Container Limit: 2048.0 MiB)\n", get_vmhwm_kb() / 1024.0);
    return 0;
}
