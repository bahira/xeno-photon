/* Small Ising chain: exhaustive oracle vs exact transfer and thermal window.
 * gcc -O2 -std=c11 -Wall -Wextra -pedantic code/test_spin_chain.c -lm -o /tmp/spin-chain
 * /tmp/spin-chain
 * Deterministic open chain, score = sum h_i s_i + sum J_i s_i s_{i+1}.
 * This is a toy experiment, not the paper's 320Q implementation.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 16
#define STATES (1u << N)

static double field(int i) { return 0.11 * ((i * 7 % 9) - 4); }
static double coupling(int i) { return 0.21 + 0.07 * (i % 4); }
static int spin(unsigned x, int i) { return (x & (1u << i)) ? 1 : -1; }
static double score(unsigned x) {
    double s = 0;
    for (int i = 0; i < N; i++) {
        s += field(i) * spin(x, i);
        if (i) s += coupling(i-1) * spin(x, i-1) * spin(x, i);
    }
    return s;
}
/* Positive weights normalized after every layer. Alongside weight, propagate
 * the weighted sum of scores; keep the log of each normalization factor. */
static void transfer(double beta, double *logz, double *mean) {
    double w[2], a[2];
    for (int k = 0; k < 2; k++) {
        double s = k ? 1.0 : -1.0;
        w[k] = exp(beta * field(0) * s);
        a[k] = w[k] * field(0) * s;
    }
    double scale = w[0] + w[1];
    *logz = log(scale);
    for (int k = 0; k < 2; k++) { w[k] /= scale; a[k] /= scale; }
    for (int i = 1; i < N; i++) {
        double nw[2] = {0}, na[2] = {0};
        for (int prev = 0; prev < 2; prev++) for (int cur = 0; cur < 2; cur++) {
            double p = prev ? 1.0 : -1.0, c = cur ? 1.0 : -1.0;
            double inc = field(i) * c + coupling(i-1) * p * c;
            double f = exp(beta * inc);
            nw[cur] += w[prev] * f;
            na[cur] += (a[prev] + w[prev] * inc) * f;
        }
        scale = nw[0] + nw[1]; *logz += log(scale);
        for (int k = 0; k < 2; k++) { w[k] = nw[k] / scale; a[k] = na[k] / scale; }
    }
    *mean = a[0] + a[1];
}
int main(void) {
    const double betas[] = {0.1, 1.0, 4.0, 12.0};
    const double taus[] = {4.0, 8.0};
    double scores[STATES], maxs = -INFINITY;
    for (unsigned x = 0; x < STATES; x++) {
        scores[x] = score(x);
        if (scores[x] > maxs) maxs = scores[x];
    }
    printf("16-spin open chain, %u states; max score %.9f\n", STATES, maxs);
    printf("beta | logZ brute | |logZ transfer-brute| | |mean transfer-brute| | entropy brute\n");
    int fail = 0;
    for (unsigned b = 0; b < sizeof(betas)/sizeof(*betas); b++) {
        double beta = betas[b], z = 0, weighted = 0;
        for (unsigned x = 0; x < STATES; x++) {
            double w = exp(beta * (scores[x] - maxs)); z += w; weighted += w * scores[x];
        }
        double logz = beta * maxs + log(z), mean = weighted / z, tlogz, tmean;
        transfer(beta, &tlogz, &tmean);
        double e1 = fabs(tlogz-logz), e2 = fabs(tmean-mean);
        printf("%4.1f | %11.7f | %22.3g | %21.3g | %13.7f\n", beta, logz, e1, e2, logz-beta*mean);
        if (e1 > 1e-9 || e2 > 1e-9 || !isfinite(tlogz) || !isfinite(tmean)) fail = 1;
        for (unsigned t = 0; t < sizeof(taus)/sizeof(*taus); t++) {
            double tau = taus[t], zw = 0, sw = 0; unsigned kept = 0;
            for (unsigned x = 0; x < STATES; x++) {
                if (beta * (maxs - scores[x]) <= tau) {
                    double w = exp(beta * (scores[x]-maxs)); zw += w; sw += w*scores[x]; kept++;
                }
            }
            double mass = zw/z, logzw = beta*maxs + log(zw);
            printf("  tau=%g: kept=%u/%u retained_mass=%.9f omitted_mass=%.9f |logZ_window-logZ|=%.6g |mean diff|=%.6g\n",
                   tau, kept, STATES, mass, 1-mass, fabs(logzw-logz), fabs(sw/zw-mean));
            if (mass > 1.0 + 1e-10 || mass <= 0 || kept == 0) fail = 1;
        }
    }
    printf("RESULT: %s (transfer vs brute; window is intentionally approximate)\n", fail ? "FAIL" : "PASS");
    return fail ? EXIT_FAILURE : EXIT_SUCCESS;
}
