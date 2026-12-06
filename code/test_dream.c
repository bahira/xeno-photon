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

static uint64_t rng_st = 0xD4EA112026ULL;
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

static double cosine_64(const float *a, const float *b) {
    double ab = 0, aa = 0, bb = 0;
    for (int d = 0; d < XP_D; d++) {
        ab += (double)a[d] * b[d];
        aa += (double)a[d] * a[d];
        bb += (double)b[d] * b[d];
    }
    return ab / (sqrt(aa * bb) + 1e-12);
}

static void gen_orthogonal(double *Q, int D) {
    for (int i = 0; i < D * D; i++) Q[i] = (double)rand_norm();
    for (int j = 0; j < D; j++) {
        for (int k = 0; k < j; k++) {
            double dot = 0.0;
            for (int i = 0; i < D; i++) dot += Q[i * D + j] * Q[i * D + k];
            for (int i = 0; i < D; i++) Q[i * D + j] -= dot * Q[i * D + k];
        }
        double nrm = 0.0;
        for (int i = 0; i < D; i++) nrm += Q[i * D + j] * Q[i * D + j];
        nrm = 1.0 / sqrt(nrm + 1e-18);
        for (int i = 0; i < D; i++) Q[i * D + j] *= nrm;
    }
}

static void jacobi_procrustes_64(const double *C_in, double *R_out) {
    const int D = XP_D;
    double A[XP_D * XP_D], V[XP_D * XP_D];
    memcpy(A, C_in, sizeof(A));
    memset(V, 0, sizeof(V));
    for (int i = 0; i < D; i++) V[i * D + i] = 1.0;
    for (int sweep = 0; sweep < 14; sweep++) {
        double max_off = 0.0;
        for (int p = 0; p < D - 1; p++) {
            for (int q = p + 1; q < D; q++) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int i = 0; i < D; i++) {
                    double x = A[i * D + p], y = A[i * D + q];
                    app += x * x; aqq += y * y; apq += x * y;
                }
                if (fabs(apq) > max_off) max_off = fabs(apq);
                if (fabs(apq) <= 1e-14 * sqrt(app * aqq + 1e-30)) continue;
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                for (int i = 0; i < D; i++) {
                    double xp = A[i * D + p], xq = A[i * D + q];
                    A[i * D + p] = c * xp - s * xq; A[i * D + q] = s * xp + c * xq;
                    double vp = V[i * D + p], vq = V[i * D + q];
                    V[i * D + p] = c * vp - s * vq; V[i * D + q] = s * vp + c * vq;
                }
            }
        }
        if (max_off < 1e-12) break;
    }
    double U[XP_D * XP_D];
    for (int j = 0; j < D; j++) {
        double nrm = 0.0;
        for (int i = 0; i < D; i++) nrm += A[i * D + j] * A[i * D + j];
        nrm = sqrt(nrm);
        double inv = (nrm > 1e-15) ? (1.0 / nrm) : 0.0;
        for (int i = 0; i < D; i++) U[i * D + j] = A[i * D + j] * inv;
    }
    for (int i = 0; i < D; i++) {
        for (int j = 0; j < D; j++) {
            double s = 0.0;
            for (int k = 0; k < D; k++) s += V[i * D + k] * U[j * D + k];
            R_out[i * D + j] = s;
        }
    }
}

static void fit_plato(const float *X, const float *Y, int M, double *R_out, double *s_out) {
    const int D = XP_D;
    double C[XP_D * XP_D] = {0};
    for (int m = 0; m < M; m++) {
        for (int i = 0; i < D; i++) {
            for (int j = 0; j < D; j++) C[i * D + j] += (double)X[m * D + i] * (double)Y[m * D + j];
        }
    }
    jacobi_procrustes_64(C, R_out);
    double num = 0.0, den = 0.0;
    for (int m = 0; m < M; m++) {
        for (int i = 0; i < D; i++) {
            double rx = 0.0;
            for (int j = 0; j < D; j++) rx += R_out[i * D + j] * (double)X[m * D + j];
            num += rx * (double)Y[m * D + i];
            den += (double)X[m * D + i] * (double)X[m * D + i];
        }
    }
    *s_out = num / (den + 1e-18);
}

static void xpv4_read_batch(const XPv4Index64 *idx, const float Q_batch[][XP_D], int B,
                            float beta, float V_out[][XP_D], int *best_ids, int *ck_open_out) {
    XPv4Query64 pq[4];
    float Q_sc[4][XP_D];
    float inv_sd = 1.0f / sqrtf((float)XP_D);
    for (int b = 0; b < B; b++) {
        for (int d = 0; d < XP_D; d++) Q_sc[b][d] = beta * Q_batch[b][d];
        xpv4_prep_query(&pq[b], Q_sc[b], inv_sd);
    }
    float page_ub[4][XP_NPAGES];
    int top_p[4][8]; float top_u[4][8];
    for (int b = 0; b < B; b++) for (int k = 0; k < 8; k++) { top_p[b][k] = 0; top_u[b][k] = -1e30f; }
    for (int p = 0; p < XP_NPAGES; p++) {
        for (int b = 0; b < B; b++) {
            float ub = xpv4_ub_dual(&pq[b], &idx->pages[p]);
            page_ub[b][p] = ub;
            if (ub > top_u[b][7]) {
                top_u[b][7] = ub; top_p[b][7] = p;
                for (int k = 7; k > 0 && top_u[b][k] > top_u[b][k-1]; k--) {
                    float tu = top_u[b][k-1]; top_u[b][k-1] = top_u[b][k]; top_u[b][k] = tu;
                    int tp = top_p[b][k-1]; top_p[b][k-1] = top_p[b][k]; top_p[b][k] = tp;
                }
            }
        }
    }
    float m_best[4]; int b_id[4] = {0};
    for (int b = 0; b < B; b++) {
        float mb = -1e30f;
        for (int k = 0; k < 8; k++) {
            int tb = top_p[b][k] * XP_PAGE_SZ;
            for (int i = 0; i < XP_PAGE_SZ; i++) {
                float sk = idx->chunks[(tb + i) / XP_CHUNK_SZ].s_vec;
                int32_t di = avx2_dot_i16_i8_64(pq[b].q_i16, idx->K_i8 + (size_t)(tb + i) * XP_D);
                float sc = (float)di * pq[b].q_s * sk * inv_sd;
                if (sc > mb) { mb = sc; b_id[b] = tb + i; }
            }
        }
        m_best[b] = mb;
    }

    double v_acc[4][XP_D] = {{0}}, z_acc[4] = {0};
    float m_true[4]; int true_id[4];
    for (int b = 0; b < B; b++) { m_true[b] = m_best[b]; true_id[b] = b_id[b]; }
    int ck_open = 0;

    #pragma omp parallel
    {
        double lv[4][XP_D] = {{0}}, lz[4] = {0};
        float lm[4]; int lid[4];
        for (int b = 0; b < B; b++) { lm[b] = m_best[b]; lid[b] = b_id[b]; }
        int lck = 0;
        #pragma omp for schedule(dynamic, 32)
        for (int p = 0; p < XP_NPAGES; p++) {
            uint8_t pm = 0;
            for (int b = 0; b < B; b++) if (page_ub[b][p] >= m_best[b] - 21.0f) pm |= (uint8_t)(1U << b);
            if (!pm) continue;
            int gb = p * XP_CPAGE;
            for (int c = 0; c < XP_CPAGE; c++) {
                int g = gb + c;
                uint8_t cm = 0;
                for (int b = 0; b < B; b++) {
                    if ((pm & (1U << b)) && xpv4_ub_dual(&pq[b], &idx->chunks[g]) >= m_best[b] - 21.0f)
                        cm |= (uint8_t)(1U << b);
                }
                if (!cm) continue;
                lck++;
                float sk = idx->chunks[g].s_vec, sv = idx->v_scale[g];
                int tb = g * XP_CHUNK_SZ;
                for (int b = 0; b < B; b++) {
                    if (!(cm & (1U << b))) continue;
                    float mb = m_best[b];
                    for (int i = 0; i < XP_CHUNK_SZ; i++) {
                        int t = tb + i;
                        int32_t di = avx2_dot_i16_i8_64(pq[b].q_i16, idx->K_i8 + (size_t)t * XP_D);
                        float sc = (float)di * pq[b].q_s * sk * inv_sd;
                        if (sc > lm[b]) { lm[b] = sc; lid[b] = t; }
                        float lw = sc - mb;
                        if (lw > -24.0f) {
                            double w = exp((double)lw);
                            lz[b] += w;
                            const int8_t *vt = idx->V_i8 + (size_t)t * XP_D;
                            double wsv = w * (double)sv;
                            for (int d = 0; d < XP_D; d++) lv[b][d] += wsv * (double)vt[d];
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            ck_open += lck;
            for (int b = 0; b < B; b++) {
                z_acc[b] += lz[b];
                for (int d = 0; d < XP_D; d++) v_acc[b][d] += lv[b][d];
                if (lm[b] > m_true[b]) { m_true[b] = lm[b]; true_id[b] = lid[b]; }
            }
        }
    }
    for (int b = 0; b < B; b++) {
        double iz = 1.0 / (z_acc[b] + 1e-30);
        for (int d = 0; d < XP_D; d++) V_out[b][d] = (float)(v_acc[b][d] * iz);
        best_ids[b] = true_id[b];
    }
    *ck_open_out = ck_open;
}

int main(void) {
    printf("=== XENO-PLATO-DREAM (Counterfactual Repulsive Latent Interference, 1M Dark Memories) ===\n");
    rng_st = 0xD4EA112026ULL;

    // 1. Donor M_0 1M Episodic Memory organized into 4,096 concept pages
    float *K0 = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));
    float *V0 = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < XP_NPAGES; p++) {
        float pc[XP_D];
        uint64_t zp = (uint64_t)(p + 1) * 0x9e3779b97f4a7c15ULL;
        for (int d = 0; d < XP_D; d++) {
            zp = (zp ^ (zp >> 30)) * 0xbf58476d1ce4e5b9ULL;
            double u1 = ((double)(zp >> 11) + 0.5) / 9007199254740992.0;
            zp = (zp ^ (zp >> 27)) * 0x94d049bb133111ebULL;
            double u2 = ((double)(zp >> 11) + 0.5) / 9007199254740992.0;
            pc[d] = (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
        }
        for (int i = 0; i < XP_PAGE_SZ; i++) {
            int t = p * XP_PAGE_SZ + i;
            uint64_t z = (uint64_t)(t + 1) * 0xd6e8feb86659fd93ULL;
            float *kt = K0 + (size_t)t * XP_D, *vt = V0 + (size_t)t * XP_D;
            double kn2 = 0.0, vn2 = 0.0;
            for (int d = 0; d < XP_D; d++) {
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                double u1 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                double u2 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
                float loc = (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
                kt[d] = 0.85f * pc[d] + 0.30f * loc;
                vt[d] = kt[d];
                kn2 += kt[d] * kt[d]; vn2 += vt[d] * vt[d];
            }
            float sk = sqrtf((float)XP_D) / sqrtf((float)kn2 + 1e-8f);
            float sv = sqrtf((float)XP_D) / sqrtf((float)vn2 + 1e-8f);
            for (int d = 0; d < XP_D; d++) { kt[d] *= sk; vt[d] *= sv; }
        }
    }
    XPv4Index64 *idx0 = xpv4_build_64(K0, V0, 0);

    // 2. Two Frozen Heterogeneous Models A (Goal Cue) and B (Counterfactual Exclusion)
    double O_A[XP_D * XP_D], O_B[XP_D * XP_D];
    double s_A = 1.65, s_B = 0.80;
    gen_orthogonal(O_A, XP_D);
    gen_orthogonal(O_B, XP_D);

    const int M_ANC = 512;
    float *ax = (float*)malloc((size_t)M_ANC * XP_D * sizeof(float));
    float *aya = (float*)malloc((size_t)M_ANC * XP_D * sizeof(float));
    float *ayb = (float*)malloc((size_t)M_ANC * XP_D * sizeof(float));
    for (int m = 0; m < M_ANC; m++) {
        for (int d = 0; d < XP_D; d++) ax[m * XP_D + d] = rand_norm();
        for (int i = 0; i < XP_D; i++) {
            double va = 0.0, vb = 0.0;
            for (int j = 0; j < XP_D; j++) {
                va += s_A * O_A[i * XP_D + j] * ax[m * XP_D + j];
                vb += s_B * O_B[i * XP_D + j] * ax[m * XP_D + j];
            }
            aya[m * XP_D + i] = (float)va; ayb[m * XP_D + i] = (float)vb;
        }
    }
    double R_A[XP_D * XP_D], R_B[XP_D * XP_D], est_sA, est_sB;
    fit_plato(ax, aya, M_ANC, R_A, &est_sA);
    fit_plato(ax, ayb, M_ANC, R_B, &est_sB);
    free(ax); free(aya); free(ayb);

    // Warmup
    float wq[2][XP_D] = {{0}}, wv[2][XP_D]; int wids[2], wck;
    wq[0][0] = 1.0f; wq[1][1] = 1.0f;
    xpv4_read_batch(idx0, wq, 2, 8.0f, wv, wids, &wck);

    // 3. 8 Deceptive Attractor Puzzles:
    // Each puzzle has a True Memory t_true and a Trap Memory t_trap.
    // Model A sees an ambiguous blend: q_A_donor = 0.78 * k_trap + 0.62 * k_true (closer to Trap!).
    // Model B holds the Counterfactual Negation cue: "NOT Trap" -> q_B_donor = k_trap + noise.
    int solo_trapped = 0, dream_ok = 0, dream_trapped = 0;
    double sum_solo_cos = 0.0, sum_dream_cos = 0.0, sum_ms = 0.0, sum_ck = 0.0;

    for (int ep = 0; ep < 8; ep++) {
        int p_true = (int)(sm64() % XP_NPAGES);
        int p_trap = (p_true + 137 + ep * 19) % XP_NPAGES;
        int t_true = p_true * XP_PAGE_SZ + (int)(sm64() % XP_PAGE_SZ);
        int t_trap = p_trap * XP_PAGE_SZ + (int)(sm64() % XP_PAGE_SZ);
        const float *k_true = K0 + (size_t)t_true * XP_D;
        const float *k_trap = K0 + (size_t)t_trap * XP_D;
        const float *v_true = V0 + (size_t)t_true * XP_D;

        float qA_native[XP_D], qB_native[XP_D];
        for (int i = 0; i < XP_D; i++) {
            double va = 0.0, vb = 0.0;
            for (int j = 0; j < XP_D; j++) {
                double qAd = 0.78 * k_trap[j] + 0.62 * k_true[j];
                double qBd = k_trap[j] + 0.15 * rand_norm();
                va += s_A * O_A[i * XP_D + j] * qAd;
                vb += s_B * O_B[i * XP_D + j] * qBd;
            }
            qA_native[i] = (float)va; qB_native[i] = (float)vb;
        }

        // Adjoint projection to Donor M_0 space
        float qA_adj[XP_D], qB_adj[XP_D];
        for (int j = 0; j < XP_D; j++) {
            double va = 0.0, vb = 0.0;
            for (int i = 0; i < XP_D; i++) {
                va += R_A[i * XP_D + j] * qA_native[i];
                vb += R_B[i * XP_D + j] * qB_native[i];
            }
            qA_adj[j] = (float)(va / est_sA);
            qB_adj[j] = (float)(vb / est_sB);
        }

        // Solo Model A baseline (falls straight into the deceptive trap!)
        float q_solo[1][XP_D], v_solo[1][XP_D]; int id_solo[1], ck_solo;
        memcpy(q_solo[0], qA_adj, sizeof(qA_adj));
        xpv4_read_batch(idx0, q_solo, 1, 18.0f, v_solo, id_solo, &ck_solo);
        if (id_solo[0] / XP_PAGE_SZ == p_trap) solo_trapped++;
        sum_solo_cos += cosine_64(v_solo[0], v_true);

        // Counterfactual Dream-Logic Loop (4 iterations, B=2 Shared-KV batch, 0 KV rebuilds!)
        double t0 = now_ms();
        float betas[4] = {6.0f, 12.0f, 20.0f, 28.0f};
        float gammas[4] = {0.85f, 1.05f, 1.15f, 1.20f};
        float q_dream[XP_D];
        memcpy(q_dream, qA_adj, sizeof(qA_adj));
        float v_trap_est[XP_D];
        memcpy(v_trap_est, qB_adj, sizeof(qB_adj));
        float v_ans[XP_D] = {0};
        int final_id = 0, ep_ck = 0;

        for (int loop = 0; loop < 4; loop++) {
            // Orthogonalize / subtract counterfactual trap subspace retrieved by Model B
            double dot_tb = 0.0, n2_b = 0.0;
            for (int d = 0; d < XP_D; d++) {
                dot_tb += (double)qA_adj[d] * v_trap_est[d];
                n2_b   += (double)v_trap_est[d] * v_trap_est[d];
            }
            double proj = dot_tb / (n2_b + 1e-12);
            for (int d = 0; d < XP_D; d++) {
                float clean = qA_adj[d] - gammas[loop] * (float)proj * v_trap_est[d];
                q_dream[d] = (loop == 0) ? clean : (0.55f * clean + 0.45f * v_ans[d]);
            }

            float Qb[2][XP_D], Vb[2][XP_D]; int ids[2], lck = 0;
            memcpy(Qb[0], q_dream, sizeof(q_dream));
            memcpy(Qb[1], qB_adj,  sizeof(qB_adj));
            xpv4_read_batch(idx0, Qb, 2, betas[loop], Vb, ids, &lck);
            ep_ck += lck;
            memcpy(v_ans, Vb[0], sizeof(v_ans));
            memcpy(v_trap_est, Vb[1], sizeof(v_trap_est));
            final_id = ids[0];
        }
        double ep_ms = now_ms() - t0;

        // Re-project Dream output back into Model A's native space and compare to v_true_A!
        double c_dream = cosine_64(v_ans, v_true);
        if (final_id / XP_PAGE_SZ == p_true) dream_ok++;
        if (final_id / XP_PAGE_SZ == p_trap) dream_trapped++;
        sum_dream_cos += c_dream;
        sum_ms += ep_ms;
        sum_ck += ep_ck;
        printf("  Ep %d: SoloA Cos=%.4f (Page=%4d Trap=%4d) | Dream(A-B) Cos=%.6f (Page=%4d True=%4d) | %.2f ms (ck=%d)\n",
               ep, cosine_64(v_solo[0], v_true), id_solo[0] / XP_PAGE_SZ, p_trap,
               c_dream, final_id / XP_PAGE_SZ, p_true, ep_ms, ep_ck);
    }

    printf("Summary (8 Deceptive Attractor Puzzles, 0 KV Rebuilds, 0 Text):\n");
    printf("  Solo Model A: Trapped=%d/8 | Avg Cos=%.4f\n", solo_trapped, sum_solo_cos / 8.0);
    printf("  Dream-Logic (A - B): TrueBasin=%d/8 | Trapped=%d/8 | Avg Cos=%.6f | Avg 4-Loop=%.2f ms (ck=%.1f)\n",
           dream_ok, dream_trapped, sum_dream_cos / 8.0, sum_ms / 8.0, sum_ck / 8.0);

    xpv4_free_64(idx0);
    free(K0); free(V0);
    return 0;
}
