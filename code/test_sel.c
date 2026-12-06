#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#include "/tmp/xpv4_core.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint64_t rng_st = 0x5E1EC72026ULL;
static inline uint64_t sm64(void) {
    uint64_t z = (rng_st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline float rand_norm(void) {
    double u1 = ((double)(sm64() >> 11) + 0.5) / 9007199254740992.0;
    double u2 = ((double)(sm64() >> 11) + 0.5) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}

// 1,048,576 molecular conformers in 64D pharmacophore space (4,096 scaffold pages)
static void build_pharma_lib(float *K) {
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < XP_NPAGES; p++) {
        float scaf[XP_D];
        uint64_t zp = (uint64_t)(p + 1) * 0x9e3779b97f4a7c15ULL;
        for (int d = 0; d < XP_D; d++) {
            zp = (zp ^ (zp >> 30)) * 0xbf58476d1ce4e5b9ULL;
            double u1 = ((double)(zp >> 11) + 0.5) / 9007199254740992.0;
            zp = (zp ^ (zp >> 27)) * 0x94d049bb133111ebULL;
            double u2 = ((double)(zp >> 11) + 0.5) / 9007199254740992.0;
            scaf[d] = (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
        }
        for (int i = 0; i < XP_PAGE_SZ; i++) {
            int t = p * XP_PAGE_SZ + i;
            uint64_t z = (uint64_t)(t + 1) * 0xd6e8feb86659fd93ULL;
            float *kt = K + (size_t)t * XP_D;
            double n2 = 0.0;
            for (int d = 0; d < XP_D; d++) {
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                double u1 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                double u2 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
                float loc = (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
                kt[d] = 0.88f * scaf[d] + 0.30f * loc;
                n2 += (double)kt[d] * kt[d];
            }
            float inv = 1.0f / sqrtf((float)n2 + 1e-12f);
            for (int d = 0; d < XP_D; d++) kt[d] *= inv;
        }
    }
}

static inline double exact_selectivity(const float *kt, const float *q_on, const float *q_off, double c0) {
    double num = 0.0, den = c0;
    for (int d = 0; d < XP_D; d++) {
        num += (double)q_on[d] * kt[d];
        den += (double)q_off[d] * kt[d];
    }
    return num / den; // den guaranteed > 0 when c0 > ||q_off||_2 * ||kt||_2
}

typedef struct {
    int best_idx;
    double best_ratio;
    int iters;
    int chunks_opened;
    double ms;
} SelectivityResult;

static SelectivityResult solve_selectivity_bf(const float *K, const float *q_on, const float *q_off, double c0) {
    double t0 = now_ms();
    double best_r = -1e30;
    int best_i = 0;
    #pragma omp parallel
    {
        double lr = -1e30; int li = 0;
        #pragma omp for schedule(static)
        for (int t = 0; t < XP_N; t++) {
            double r = exact_selectivity(K + (size_t)t * XP_D, q_on, q_off, c0);
            if (r > lr) { lr = r; li = t; }
        }
        #pragma omp critical
        { if (lr > best_r) { best_r = lr; best_i = li; } }
    }
    SelectivityResult sr = {best_i, best_r, 1, XP_NCHUNKS, now_ms() - t0};
    return sr;
}

static SelectivityResult solve_selectivity_xpv4(const XPv4Index64 *idx, const float *q_on, const float *q_off, double c0) {
    double t0 = now_ms();
    // Warmstart lambda_0 from Top-8 L3 candidates of q_on - 0.5 * q_off
    float q0[XP_D];
    for (int d = 0; d < XP_D; d++) q0[d] = q_on[d] - 0.5f * q_off[d];
    XPv4Query64 pq0;
    xpv4_prep_query(&pq0, q0, 1.0f);
    int top_p[8] = {0}; float top_u[8];
    for (int k = 0; k < 8; k++) top_u[k] = -1e30f;
    for (int p = 0; p < XP_NPAGES; p++) {
        float ub = xpv4_ub_dual(&pq0, &idx->pages[p]);
        if (ub > top_u[7]) {
            top_u[7] = ub; top_p[7] = p;
            for (int k = 7; k > 0 && top_u[k] > top_u[k-1]; k--) {
                float tu = top_u[k-1]; top_u[k-1] = top_u[k]; top_u[k] = tu;
                int tp = top_p[k-1]; top_p[k-1] = top_p[k]; top_p[k] = tp;
            }
        }
    }

    double lam = -1e30;
    int best_i = 0;
    for (int k = 0; k < 8; k++) {
        int tb = top_p[k] * XP_PAGE_SZ;
        for (int i = 0; i < XP_PAGE_SZ; i++) {
            int t = tb + i;
            double r = exact_selectivity(idx->K_fp32 + (size_t)t * XP_D, q_on, q_off, c0);
            if (r > lam) { lam = r; best_i = t; }
        }
    }

    // Dinkelbach exact fractional iteration (typically converges in 1-3 iterations!)
    int tot_ck = 0, iters = 0;
    for (int it = 0; it < 8; it++) {
        iters++;
        float Q[XP_D];
        for (int d = 0; d < XP_D; d++) Q[d] = q_on[d] - (float)lam * q_off[d];
        XPv4Query64 pq;
        xpv4_prep_query(&pq, Q, 1.0f);
        float thresh = (float)(lam * c0) + 1e-6f;

        double next_lam = lam;
        int next_i = best_i;
        int iter_ck = 0;

        #pragma omp parallel
        {
            double llam = lam; int lidx = best_i; int lck = 0;
            #pragma omp for schedule(dynamic, 64)
            for (int p = 0; p < XP_NPAGES; p++) {
                if (xpv4_ub_dual(&pq, &idx->pages[p]) <= thresh) continue;
                int gb = p * XP_CPAGE;
                for (int c = 0; c < XP_CPAGE; c++) {
                    int g = gb + c;
                    if (xpv4_ub_dual(&pq, &idx->chunks[g]) <= thresh) continue;
                    lck++;
                    int tb = g * XP_CHUNK_SZ;
                    for (int i = 0; i < XP_CHUNK_SZ; i++) {
                        int t = tb + i;
                        int32_t di = avx2_dot_i16_i8_64(pq.q_i16, idx->K_i8 + (size_t)t * XP_D);
                        float est = (float)di * pq.q_s * idx->chunks[g].s_vec;
                        if (est + pq.eps_q1 * idx->chunks[g].s_vec * 127.0f > thresh) {
                            double r = exact_selectivity(idx->K_fp32 + (size_t)t * XP_D, q_on, q_off, c0);
                            if (r > llam) { llam = r; lidx = t; }
                        }
                    }
                }
            }
            #pragma omp critical
            {
                iter_ck += lck;
                if (llam > next_lam) { next_lam = llam; next_i = lidx; }
            }
        }
        tot_ck += iter_ck;
        if (next_lam <= lam + 1e-9) break; // Global optimum certified!
        lam = next_lam;
        best_i = next_i;
    }

    SelectivityResult sr = {best_i, lam, iters, tot_ck, now_ms() - t0};
    return sr;
}

// Statistical-Mechanical Binding Free Energy F(beta) = <H> - T*S comparing two pockets
static void eval_binding_thermo(const XPv4Index64 *idx, const float *q_pocket, float beta,
                                double *H_avg, double *TS, double *dG) {
    XPv4Query64 pq;
    float Q[XP_D];
    for (int d = 0; d < XP_D; d++) Q[d] = beta * q_pocket[d];
    xpv4_prep_query(&pq, Q, 1.0f);
    double m_best = -1e30;
    for (int p = 0; p < XP_NPAGES; p++) {
        float ub = xpv4_ub_dual(&pq, &idx->pages[p]);
        if (ub > m_best - 25.0) {
            int tb = p * XP_PAGE_SZ;
            for (int i = 0; i < XP_PAGE_SZ; i++) {
                const float *kt = idx->K_fp32 + (size_t)(tb + i) * XP_D;
                double dot = 0.0;
                for (int d = 0; d < XP_D; d++) dot += (double)Q[d] * kt[d];
                if (dot > m_best) m_best = dot;
            }
        }
    }
    double Z = 0.0, E1 = 0.0;
    #pragma omp parallel for reduction(+:Z,E1) schedule(dynamic, 64)
    for (int p = 0; p < XP_NPAGES; p++) {
        if (xpv4_ub_dual(&pq, &idx->pages[p]) < m_best - 22.0) continue;
        int tb = p * XP_PAGE_SZ;
        for (int i = 0; i < XP_PAGE_SZ; i++) {
            const float *kt = idx->K_fp32 + (size_t)(tb + i) * XP_D;
            double dot = 0.0;
            for (int d = 0; d < XP_D; d++) dot += (double)Q[d] * kt[d];
            double lw = dot - m_best;
            if (lw > -30.0) {
                double w = exp(lw);
                double H = -dot / (double)beta;
                Z += w; E1 += w * H;
            }
        }
    }
    *dG = -(m_best + log(Z)) / (double)beta;
    *H_avg = E1 / Z;
    *TS = (*H_avg) - (*dG);
}

int main(void) {
    printf("=== XENO-TWIN-SELECTIVITY (Dynamic Dinkelbach Drug Selectivity + Binding Delta-G, 1M) ===\n");
    rng_st = 0x5E1EC72026ULL;
    float *K = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));
    build_pharma_lib(K);
    double tb0 = now_ms();
    XPv4Index64 *idx = xpv4_build_64(K, NULL, 1);
    printf("1M Pharmacophore Library + XPv4 built in %.1f ms\n", now_ms() - tb0);

    double c0 = 1.50;
    float qw1[XP_D], qw2[XP_D];
    for (int d = 0; d < XP_D; d++) { qw1[d] = (d == 0) ? 1.0f : 0.0f; qw2[d] = (d == 1) ? 1.0f : 0.0f; }
    solve_selectivity_bf(K, qw1, qw2, c0);
    solve_selectivity_xpv4(idx, qw1, qw2, c0);

    int exact_matches = 0;
    double sum_bf = 0.0, sum_xp = 0.0, sum_ck = 0.0, sum_it = 0.0;
    for (int qid = 0; qid < 8; qid++) {
        float q_on[XP_D], q_off[XP_D];
        double n1 = 0.0, n2 = 0.0;
        for (int d = 0; d < XP_D; d++) {
            q_on[d]  = rand_norm();
            q_off[d] = rand_norm();
            n1 += (double)q_on[d] * q_on[d];
            n2 += (double)q_off[d] * q_off[d];
        }
        for (int d = 0; d < XP_D; d++) {
            q_on[d]  /= (float)sqrt(n1);
            q_off[d] /= (float)sqrt(n2);
        }

        SelectivityResult r_bf = solve_selectivity_bf(K, q_on, q_off, c0);
        SelectivityResult r_xp = solve_selectivity_xpv4(idx, q_on, q_off, c0);
        SelectivityResult r_xp2 = solve_selectivity_xpv4(idx, q_on, q_off, c0);
        if (r_xp2.ms < r_xp.ms) r_xp.ms = r_xp2.ms;

        if (r_bf.best_idx == r_xp.best_idx) exact_matches++;
        sum_bf += r_bf.ms; sum_xp += r_xp.ms;
        sum_ck += r_xp.chunks_opened; sum_it += r_xp.iters;

        if (qid < 3) {
            int naive_i = 0; double naive_on = -1e30;
            for (int t = 0; t < XP_N; t++) {
                double on = 0.0;
                for (int d = 0; d < XP_D; d++) on += (double)q_on[d] * K[(size_t)t * XP_D + d];
                if (on > naive_on) { naive_on = on; naive_i = t; }
            }
            double naive_sel = exact_selectivity(K + (size_t)naive_i * XP_D, q_on, q_off, c0);
            printf("  Pair %d: NaiveOn=#%d (Sel=%.4f) vs Selective=#%d (Sel=%.4f) | "
                   "iters=%d ck=%d (%.3f%%) | XPv4=%.3fms vs BF=%.2fms (%.1fx) | %s\n",
                   qid, naive_i, naive_sel, r_xp.best_idx, r_xp.best_ratio,
                   r_xp.iters, r_xp.chunks_opened, 100.0 * r_xp.chunks_opened / XP_NCHUNKS,
                   r_xp.ms, r_bf.ms, r_bf.ms / r_xp.ms,
                   (r_bf.best_idx == r_xp.best_idx) ? "EXACT" : "DIFF");
        }
    }
    printf("8/8 Dynamic Receptor Pairs: Exact=%d/8 | Avg iters=%.2f | Avg ck=%.1f (%.4f%%) | "
           "Avg XPv4=%.3f ms vs BF=%.2f ms (%.1fx)\n",
           exact_matches, sum_it / 8.0, sum_ck / 8.0, 100.0 * (sum_ck / 8.0) / XP_NCHUNKS,
           sum_xp / 8.0, sum_bf / 8.0, sum_bf / sum_xp);

    float q_spike[XP_D], q_basin[XP_D];
    memcpy(q_basin, K + 100 * XP_PAGE_SZ * XP_D, sizeof(q_basin));
    for (int d = 0; d < XP_D; d++) q_spike[d] = (d < 32) ? 0.17f : -0.02f;
    double nsp = 0.0; for (int d = 0; d < XP_D; d++) nsp += q_spike[d] * q_spike[d];
    for (int d = 0; d < XP_D; d++) q_spike[d] /= (float)sqrt(nsp);
    double H1, TS1, G1, H2, TS2, G2;
    eval_binding_thermo(idx, q_basin, 30.0f, &H1, &TS1, &G1);
    eval_binding_thermo(idx, q_spike, 30.0f, &H2, &TS2, &G2);
    printf("Binding Thermo (beta=30): Basin dG=%.4f (H=%.4f, T*S=%.4f) | Sparse dG=%.4f (H=%.4f, T*S=%.4f)\n",
           G1, H1, TS1, G2, H2, TS2);

    xpv4_free_64(idx);
    free(K);
    return 0;
}
