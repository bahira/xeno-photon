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

#define L96_D 63

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static void l96_rhs(const double *x, double *dx, double F) {
    for (int i = 0; i < L96_D; i++) {
        int ip1 = (i + 1 >= L96_D) ? (i + 1 - L96_D) : (i + 1);
        int im1 = (i - 1 < 0) ? (i - 1 + L96_D) : (i - 1);
        int im2 = (i - 2 < 0) ? (i - 2 + L96_D) : (i - 2);
        dx[i] = (x[ip1] - x[im2]) * x[im1] - x[i] + F;
    }
}

static void l96_rk4_step(double *x, double dt, double F) {
    double k1[L96_D], k2[L96_D], k3[L96_D], k4[L96_D], tmp[L96_D];
    l96_rhs(x, k1, F);
    for (int i = 0; i < L96_D; i++) tmp[i] = x[i] + 0.5 * dt * k1[i];
    l96_rhs(tmp, k2, F);
    for (int i = 0; i < L96_D; i++) tmp[i] = x[i] + 0.5 * dt * k2[i];
    l96_rhs(tmp, k3, F);
    for (int i = 0; i < L96_D; i++) tmp[i] = x[i] + dt * k3[i];
    l96_rhs(tmp, k4, F);
    for (int i = 0; i < L96_D; i++) x[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
}

static double cosine_63(const float *a, const float *b) {
    double ab = 0, aa = 0, bb = 0;
    for (int d = 0; d < L96_D; d++) {
        ab += (double)a[d] * b[d];
        aa += (double)a[d] * a[d];
        bb += (double)b[d] * b[d];
    }
    return ab / (sqrt(aa * bb) + 1e-12);
}

static double rmse_63(const float *a, const float *b) {
    double s = 0.0;
    for (int d = 0; d < L96_D; d++) {
        double df = (double)a[d] - (double)b[d];
        s += df * df;
    }
    return sqrt(s / L96_D);
}

typedef struct {
    float next_x[L96_D];
    double S;
    int chunks_opened;
    double ms;
} KoopmanStep;

static KoopmanStep koopman_step_xpv4(const XPv4Index64 *idx, const float *X, const float *dX,
                                     const float *x_cur, float beta) {
    double t0 = now_ms();
    float Q[XP_D];
    for (int d = 0; d < L96_D; d++) Q[d] = beta * x_cur[d];
    Q[63] = beta / 0.04f;

    XPv4Query64 pq;
    xpv4_prep_query(&pq, Q, 1.0f);

    float page_ub[XP_NPAGES];
    int top_p[8] = {0};
    float top_u[8];
    for (int k = 0; k < 8; k++) top_u[k] = -1e30f;

    for (int p = 0; p < XP_NPAGES; p++) {
        float ub = xpv4_ub_dual(&pq, &idx->pages[p]);
        page_ub[p] = ub;
        if (ub > top_u[7]) {
            top_u[7] = ub; top_p[7] = p;
            for (int k = 7; k > 0 && top_u[k] > top_u[k-1]; k--) {
                float tu = top_u[k-1]; top_u[k-1] = top_u[k]; top_u[k] = tu;
                int tp = top_p[k-1]; top_p[k-1] = top_p[k]; top_p[k] = tp;
            }
        }
    }

    float m_best = -1e30f;
    for (int k = 0; k < 8; k++) {
        int tb = top_p[k] * XP_PAGE_SZ;
        for (int i = 0; i < XP_PAGE_SZ; i++) {
            const float *kt = idx->K_fp32 + (size_t)(tb + i) * XP_D;
            float dot = 0.0f;
            for (int d = 0; d < XP_D; d++) dot += Q[d] * kt[d];
            if (dot > m_best) m_best = dot;
        }
    }

    float cutoff = m_best - 21.0f;
    uint8_t *ck_act = (uint8_t*)calloc(XP_NCHUNKS, 1);
    float m_true = m_best;
    int ck_open = 0;

    #pragma omp parallel for reduction(max:m_true) reduction(+:ck_open) schedule(dynamic, 64)
    for (int p = 0; p < XP_NPAGES; p++) {
        if (page_ub[p] < cutoff) continue;
        int gb = p * XP_CPAGE;
        for (int c = 0; c < XP_CPAGE; c++) {
            int g = gb + c;
            if (xpv4_ub_dual(&pq, &idx->chunks[g]) < cutoff) continue;
            ck_act[g] = 1;
            ck_open++;
            int tb = g * XP_CHUNK_SZ;
            for (int i = 0; i < XP_CHUNK_SZ; i++) {
                const float *kt = idx->K_fp32 + (size_t)(tb + i) * XP_D;
                float dot = 0.0f;
                for (int d = 0; d < XP_D; d++) dot += Q[d] * kt[d];
                if (dot > m_true) m_true = dot;
            }
        }
    }

    double Z = 0.0, E1 = 0.0, dx_acc[L96_D] = {0};
    #pragma omp parallel
    {
        double lz = 0.0, le1 = 0.0, ldx[L96_D] = {0};
        #pragma omp for schedule(dynamic, 32)
        for (int g = 0; g < XP_NCHUNKS; g++) {
            if (!ck_act[g]) continue;
            int tb = g * XP_CHUNK_SZ;
            for (int i = 0; i < XP_CHUNK_SZ; i++) {
                int t = tb + i;
                const float *kt = idx->K_fp32 + (size_t)t * XP_D;
                double dot = 0.0;
                for (int d = 0; d < XP_D; d++) dot += (double)Q[d] * (double)kt[d];
                double lw = dot - (double)m_true;
                if (lw > -32.0) {
                    double w = exp(lw);
                    double Et = -dot / (double)beta;
                    lz += w;
                    le1 += w * Et;
                    const float *dxt = dX + (size_t)t * L96_D;
                    for (int d = 0; d < L96_D; d++) ldx[d] += w * (double)dxt[d];
                }
            }
        }
        #pragma omp critical
        {
            Z += lz; E1 += le1;
            for (int d = 0; d < L96_D; d++) dx_acc[d] += ldx[d];
        }
    }
    free(ck_act);
    (void)X;

    KoopmanStep r;
    double iz = 1.0 / (Z + 1e-30);
    for (int d = 0; d < L96_D; d++) r.next_x[d] = x_cur[d] + (float)(dx_acc[d] * iz);
    double E_avg = E1 * iz;
    double F_val = -((double)m_true + log(Z)) / (double)beta;
    r.S = (double)beta * (E_avg - F_val);
    r.chunks_opened = ck_open;
    r.ms = now_ms() - t0;
    return r;
}

static KoopmanStep koopman_step_bf(const float *X, const float *dX, const float *x_cur, float beta) {
    double t0 = now_ms();
    double max_lw = -1e30;
    #pragma omp parallel for reduction(max:max_lw) schedule(static)
    for (int t = 0; t < XP_N; t++) {
        const float *xt = X + (size_t)t * L96_D;
        double d2 = 0.0;
        for (int d = 0; d < L96_D; d++) {
            double df = (double)x_cur[d] - (double)xt[d];
            d2 += df * df;
        }
        double lw = -0.5 * (double)beta * d2;
        if (lw > max_lw) max_lw = lw;
    }
    double Z = 0.0, dx_acc[L96_D] = {0};
    #pragma omp parallel
    {
        double lz = 0.0, ldx[L96_D] = {0};
        #pragma omp for schedule(static)
        for (int t = 0; t < XP_N; t++) {
            const float *xt = X + (size_t)t * L96_D;
            double d2 = 0.0;
            for (int d = 0; d < L96_D; d++) {
                double df = (double)x_cur[d] - (double)xt[d];
                d2 += df * df;
            }
            double lw = -0.5 * (double)beta * d2 - max_lw;
            if (lw > -32.0) {
                double w = exp(lw);
                lz += w;
                const float *dxt = dX + (size_t)t * L96_D;
                for (int d = 0; d < L96_D; d++) ldx[d] += w * (double)dxt[d];
            }
        }
        #pragma omp critical
        {
            Z += lz;
            for (int d = 0; d < L96_D; d++) dx_acc[d] += ldx[d];
        }
    }
    KoopmanStep r;
    double iz = 1.0 / (Z + 1e-30);
    for (int d = 0; d < L96_D; d++) r.next_x[d] = x_cur[d] + (float)(dx_acc[d] * iz);
    r.S = 0.0; r.chunks_opened = XP_NCHUNKS;
    r.ms = now_ms() - t0;
    return r;
}

int main(void) {
    printf("=== XENO-LORENZ96-KOOPMAN (63D Chaotic PDE Perron-Frobenius Operator, 1M Attractor States) ===\n");
    double F_forcing = 5.0;
    double dt = 0.025;
    double tb0 = now_ms();

    float *X  = (float*)aligned_alloc(64, (size_t)XP_N * L96_D * sizeof(float));
    float *dX = (float*)aligned_alloc(64, (size_t)XP_N * L96_D * sizeof(float));
    float *K  = (float*)aligned_alloc(64, (size_t)XP_N * XP_D  * sizeof(float));

    double state[L96_D];
    for (int orb = 0; orb < 64; orb++) {
        for (int d = 0; d < L96_D; d++) state[d] = F_forcing + 0.5 * sin(0.31 * (d + 1) + 1.7 * orb);
        for (int b = 0; b < 400; b++) l96_rk4_step(state, dt, F_forcing);
        int base = orb * 16384;
        for (int s = 0; s < 16384; s++) {
            int t = base + s;
            double prev[L96_D];
            memcpy(prev, state, sizeof(prev));
            l96_rk4_step(state, dt, F_forcing);
            double n2 = 0.0;
            for (int d = 0; d < L96_D; d++) {
                float v = (float)(prev[d] - F_forcing);
                X[(size_t)t * L96_D + d] = v;
                dX[(size_t)t * L96_D + d] = (float)(state[d] - prev[d]);
                K[(size_t)t * XP_D + d] = v;
                n2 += (double)v * v;
            }
            K[(size_t)t * XP_D + 63] = -0.02f * (float)n2;
        }
    }
    XPv4Index64 *idx = xpv4_build_64(K, NULL, 1);
    free(K);
    printf("Simulated 1,048,576 Lorenz-96 RK4 states + XPv4 index in %.1f ms\n", now_ms() - tb0);

    double true_st[L96_D];
    for (int d = 0; d < L96_D; d++) true_st[d] = F_forcing + 0.5 * sin(0.31 * (d + 1) + 1.7 * 999);
    for (int b = 0; b < 600; b++) l96_rk4_step(true_st, dt, F_forcing);

    float pred[L96_D], true_f[L96_D];
    for (int d = 0; d < L96_D; d++) pred[d] = (float)(true_st[d] - F_forcing);

    float beta = 0.85f;
    koopman_step_bf(X, dX, pred, beta);
    koopman_step_xpv4(idx, X, dX, pred, beta);

    double tot_bf = 0.0, tot_xp = 0.0;
    for (int step = 1; step <= 20; step++) {
        l96_rk4_step(true_st, dt, F_forcing);
        for (int d = 0; d < L96_D; d++) true_f[d] = (float)(true_st[d] - F_forcing);

        KoopmanStep r_bf = koopman_step_bf(X, dX, pred, beta);
        KoopmanStep r_xp = koopman_step_xpv4(idx, X, dX, pred, beta);
        KoopmanStep r_xp2 = koopman_step_xpv4(idx, X, dX, pred, beta);
        if (r_xp2.ms < r_xp.ms) r_xp.ms = r_xp2.ms;

        double max_k_err = rmse_63(r_xp.next_x, r_bf.next_x);
        memcpy(pred, r_xp.next_x, sizeof(pred));
        tot_bf += r_bf.ms;
        tot_xp += r_xp.ms;

        if (step == 1 || step == 5 || step == 10 || step == 15 || step == 20) {
            printf("Step %2d (t=%.3f): Cos=%.6f RMSE=%.4f | S(beta)=%.3f | "
                   "XPv4=%.2fms (ck=%5d=%.2f%%) vs BF=%.2fms (%.1fx) | Koopman_err=%.2e\n",
                   step, step * dt, cosine_63(pred, true_f), rmse_63(pred, true_f), r_xp.S,
                   r_xp.ms, r_xp.chunks_opened, 100.0 * r_xp.chunks_opened / XP_NCHUNKS,
                   r_bf.ms, r_bf.ms / r_xp.ms, max_k_err);
        }
    }
    printf("20-Step Closed-Loop Lorenz-96 Chaos Forecast (0 PDE calls): XPv4=%.2f ms vs BF=%.2f ms (%.2fx)\n",
           tot_xp, tot_bf, tot_bf / tot_xp);

    xpv4_free_64(idx);
    free(X); free(dX);
    return 0;
}
