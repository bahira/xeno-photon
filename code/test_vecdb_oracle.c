/* Independent adversarial regression for the portable vector engine.
 * gcc -O2 -march=native -fopenmp code/test_vecdb_oracle.c -o /tmp/test_vecdb_oracle -lm
 * OMP_NUM_THREADS=2 /tmp/test_vecdb_oracle
 * The oracle sorts all FP32 dot scores; tied results are accepted at the kth
 * score. No synthetic needle is inserted. */
#define main vecdb_benchmark_main
#include "xp_uc2_vecdb_portable.c"
#undef main

static void free_vec_index(VecExactIndex *idx) {
    aligned_free64(idx->pages); aligned_free64(idx->C_L_q); aligned_free64(idx->C_U_q);
    aligned_free64(idx->C_mean_i8); aligned_free64(idx->C_scale);
    aligned_free64(idx->C_mean_sc); aligned_free64(idx->C_radius); aligned_free64(idx->k_i8);
}

static int check_case(int n, int kind, int k, uint64_t seed) {
    float *x = aligned_alloc64((size_t)n * D_DIM * sizeof(float));
    float q[D_DIM];
    if (!x) return 1;
    uint64_t state = seed;
    for (int d = 0; d < D_DIM; d++) q[d] = rand_normal(&state);
    for (int i = 0; i < n; i++) {
        for (int d = 0; d < D_DIM; d++) {
            float v = rand_normal(&state);
            if (kind == 1) v = 0.03f * v + ((i / 16) % 2 ? 0.3f : -0.3f);
            if (kind == 2) v = (float)((i + d) % 4) * 0.25f; /* exact ties */
            x[(size_t)i * D_DIM + d] = v;
        }
    }
    double build_ms;
    VecExactIndex idx = build_vec_index(x, n, &build_ms);
    Hit got[MAX_K];
    Hit *all = malloc((size_t)n * sizeof(*all));
    if (!all) { free_vec_index(&idx); aligned_free64(x); return 1; }
    for (int i = 0; i < n; i++) { all[i].id = i; all[i].score = dot64_fp32(q, &x[(size_t)i * D_DIM]); }
    qsort(all, n, sizeof(*all), cmp_hit_desc);
    int chunks = 0, errors = 0;
    vec_exact_topk(&idx, x, q, k, got, &chunks);
    for (int i = 0; i < k; i++) {
        int id = got[i].id;
        if (id < 0 || id >= n) { errors++; continue; }
        for (int j = 0; j < i; j++) if (got[j].id == id) { errors++; break; }
        float s = dot64_fp32(q, &x[(size_t)id * D_DIM]);
        if (s < all[k-1].score || got[i].score != s) errors++;
    }
    printf("N=%d type=%d k=%d seed=%llu chunks=%d/%d %s errors=%d\n", n, kind, k, (unsigned long long)seed, chunks, n/16, errors ? "FAIL" : "PASS", errors);
    free(all); free_vec_index(&idx); aligned_free64(x);
    return errors != 0;
}

int main(void) {
    int ns[] = {256, 512, 4096, 8192};
    int ks[] = {1, 10, 50};
    int failed = 0, total = 0;
    for (int n = 0; n < 4; n++)
        for (int kind = 0; kind < 3; kind++)
            for (int k = 0; k < 3; k++)
                for (int seed = 1; seed <= 3; seed++) {
                    failed += check_case(ns[n], kind, ks[k], (uint64_t)seed);
                    total++;
                }
    printf("SUMMARY: %d/%d failed\n", failed, total);
    return failed ? 1 : 0;
}
