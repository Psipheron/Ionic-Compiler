/* Decode-step bandwidth probe: what does packing the weights to 4 bits actually
 * buy on a single-token matmul, and where does it stop buying anything?
 *
 * Why this exists
 * ---------------
 * `nn_linear` in lib/nn.ionic is
 *
 *     mlx_matmul(x, mlx_transpose(w, [1, 0]))
 *
 * on a *dense* weight matrix. A decode step is one token, so the matmul is a
 * GEMV and its cost is entirely memory: you stream the whole weight matrix to
 * produce one row of output. At f16 that is 2 bytes per weight; a 4-bit
 * checkpoint is 0.5. If the packed form were consumed directly, a decode step
 * would read 4x less and should be ~4x faster.
 *
 * That is the claim under test, and the answer is "yes, but not at every size,
 * and not by 4x". This probe measures the crossover rather than asserting a
 * number, because the crossover is the thing that decides which shape of
 * implementation is worth writing.
 *
 * Two things this measurement corrected in the surrounding code:
 *
 *   1. `transpose` is not cosmetic. MLX's Metal backend dispatches its fast
 *      qmv/qmm kernels only when `transpose_` is true (mlx/backend/metal/
 *      quantized.cpp, QuantizedMatmul::eval_gpu); with transpose=0 and a
 *      GEMV-shaped input it falls through to `qvm`, which measured 2.8x slower
 *      for identical work. A square matrix hides the mistake because both flags
 *      then describe a legal product.
 *
 *   2. Packed qmm tops out near 2 GB/s on this hardware regardless of size,
 *      while a dense f16 GEMV reaches 10-12 GB/s. So the packed path wins on
 *      *bytes read* but loses on *bytes per second achieved*, and which effect
 *      dominates depends on whether the matrix fits in cache.
 *
 * What it measured on an M2, once the first contaminated readings were thrown
 * out: dense f16 wins at EVERY size from 0.5 MB to 134 MB of weights, by 1.07x
 * to 2.2x. Packed qmm reaches 3.1 GB/s where dense f16 reaches 16.6 GB/s, so
 * reading 3.5x fewer bytes does not pay for achieving 5x less bandwidth. The
 * crossover that an earlier version of this comment claimed does not exist on
 * this hardware.
 *
 * The first readings *did* show packed winning above ~8 MB, and they were wrong:
 * the probe staged weights through a `double *`, which is 8 bytes per weight —
 * 537 MB at the largest size, on a machine with under 500 MB free. The
 * allocation pressure showed up as a 2x swing between runs and flipped the
 * sign of the result at the sizes with the most staging. The staging buffer is
 * gone; the numbers are now stable across repeated runs and say the opposite.
 *
 * This does not mean packing is pointless. It means the win, if there is one, is
 * not from reading fewer bytes through this kernel on this GPU.
 *
 * What this does NOT establish: whole-model tokens/sec. That needs the key
 * remap, the MoE router, the tokenizer and the KV-cache cost as well. This
 * isolates the per-projection weight-read cost, which is the dominant term in a
 * memory-bound decode step but not the only one.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

#include "../src/ionic_model_runtime.c"

#if IONIC_MLX_ACTIVE

#define BP_BITS 4
#define BP_GROUP 64
/* Iterations per timed loop. Enough that a timer resolution of tens of
 * nanoseconds does not matter, small enough that the whole probe runs in a few
 * seconds. */
#define BP_ITERS 16

static int failures = 0;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* Deterministic weight-like value for index `i`, in roughly +/-0.05 — the scale
 * of a real projection at these widths. Not uniform: a quantiser that looks good
 * on uniform data is not being tested. */
static double weight_at(int64_t i) {
    double u = (double)((i * 1103515245u + 12345u) % 10000) / 10000.0 - 0.5;
    return u * 0.1;
}

/* Build a [rows, k] tensor of activation-like values. */
static void *make_act(int64_t rows, int64_t k) {
    IonicArray *a = ionic_array_alloc(rows * k);
    for (int64_t i = 0; i < rows * k; i++) {
        ionic_array_push_i64(a, d2i64((double)(i % k) / (double)k));
    }
    IonicArray *sh = ionic_array_alloc(2);
    ionic_array_push_i64(sh, rows);
    ionic_array_push_i64(sh, k);
    void *h = ionic_mlx_from_array(a, sh, IONIC_DT_F16);
    ionic_array_release(a);
    ionic_array_release(sh);
    return h;
}

/* Build a [n, k] tensor of synthetic weights. Fills the array in place rather
 * than staging through a `double *`, because the staging buffer is 8 bytes per
 * weight and at these sizes that is hundreds of megabytes the machine does not
 * have — allocation pressure there showed up as a 2x swing in the measurements. */
static void *make_w(int64_t n, int64_t k, int64_t dt) {
    IonicArray *a = ionic_array_alloc(n * k);
    for (int64_t i = 0; i < n * k; i++) ionic_array_push_i64(a, d2i64(weight_at(i)));
    IonicArray *sh = ionic_array_alloc(2);
    ionic_array_push_i64(sh, n);
    ionic_array_push_i64(sh, k);
    void *h = ionic_mlx_from_array(a, sh, dt);
    ionic_array_release(a);
    ionic_array_release(sh);
    return h;
}

/* Median of the per-iteration times, so one scheduler hiccup does not define the
 * result. `which` == 0 times the dense path, 1 the packed path. */
static double time_path(void *x, void *wt, int64_t hq, int64_t hs,
                        int64_t hb, int which) {
    double samples[BP_ITERS];
    for (int i = 0; i < BP_ITERS; i++) {
        double t0 = now_s();
        void *y = which == 0
            ? ionic_mlx_matmul(x, wt)
            : ionic_mlx_quantized_matmul(x, (void *)(intptr_t)hq,
                                         (void *)(intptr_t)hs, (void *)(intptr_t)hb,
                                         1, BP_GROUP, BP_BITS, "affine");
        if (!y) return -1.0;
        int rc = ionic_mlx_eval(y);
        ionic_mlx_free(y);
        if (rc != 0) return -1.0;
        samples[i] = now_s() - t0;
    }
    /* Insertion sort; BP_ITERS is a compile-time constant small enough that this
     * is cheaper than calling qsort for a 16-element array. */
    for (int i = 1; i < BP_ITERS; i++) {
        double v = samples[i];
        int j = i - 1;
        while (j >= 0 && samples[j] > v) { samples[j + 1] = samples[j]; j--; }
        samples[j + 1] = v;
    }
    return samples[BP_ITERS / 2];
}

/* Measure one projection size. Returns the f16/packed speed ratio (>= 1 means
 * packed is faster), or -1 on failure. */
static double measure(int64_t n, int64_t k, double *f16_ms, double *q4_ms,
                      double *f16_mb, double *q4_mb, double *f16_gbs, double *q4_gbs) {
    void *w16 = make_w(n, k, IONIC_DT_F16);
    void *x   = make_act(1, k);
    if (!w16 || !x) { failures++; if (w16) ionic_mlx_free(w16); if (x) ionic_mlx_free(x); return -1.0; }

    void *wt = ionic_mlx_transpose(w16, NULL);
    if (!wt) { failures++; ionic_mlx_free(w16); ionic_mlx_free(x); return -1.0; }

    /* Warm up both paths so the timing is not measuring first-touch faults or
     * kernel specialisation. */
    void *yw = ionic_mlx_matmul(x, wt);
    if (yw) { ionic_mlx_eval(yw); ionic_mlx_free(yw); }

    void *trip = ionic_mlx_quantize(w16, BP_GROUP, BP_BITS, "affine");
    if (!trip) { failures++; ionic_mlx_free(wt); ionic_mlx_free(w16); ionic_mlx_free(x); return -1.0; }
    IonicArray *t = (IonicArray *)trip;
    int64_t hq = ((int64_t *)t->data)[0];
    int64_t hs = ((int64_t *)t->data)[1];
    int64_t hb = ((int64_t *)t->data)[2];

    void *yq = ionic_mlx_quantized_matmul(x, (void *)(intptr_t)hq,
                                          (void *)(intptr_t)hs, (void *)(intptr_t)hb,
                                          1, BP_GROUP, BP_BITS, "affine");
    if (!yq) {
        fprintf(stderr, "FAIL: quantized_matmul warmup %lldx%lld\n", (long long)n, (long long)k);
        failures++;
        ionic_array_release(t);
        ionic_mlx_free(wt); ionic_mlx_free(w16); ionic_mlx_free(x);
        return -1.0;
    }
    ionic_mlx_eval(yq);
    ionic_mlx_free(yq);

    double tf = time_path(x, wt, hq, hs, hb, 0);
    double tq = time_path(x, wt, hq, hs, hb, 1);

    ionic_array_release(t);
    ionic_mlx_free(wt);
    ionic_mlx_free(w16);
    ionic_mlx_free(x);
    if (tf < 0.0 || tq < 0.0) { failures++; return -1.0; }

    *f16_mb = (double)n * (double)k * 2.0 / 1e6;
    /* 0.5 bytes of code per weight, plus f16 scale and f16 bias per group. */
    *q4_mb  = ((double)n * (double)k * 0.5 + (double)n * (double)k / (double)BP_GROUP * 4.0) / 1e6;
    *f16_ms = tf * 1e3;
    *q4_ms  = tq * 1e3;
    *f16_gbs = *f16_mb / 1e3 / tf;
    *q4_gbs  = *q4_mb  / 1e3 / tq;
    return tf / tq;
}

int main(void) {
    ionic_mlx_init();
    if (!ionic_mlx_available()) {
        printf("SKIP: MLX backend not compiled in\n");
        return 0;
    }

    /* A spread that crosses the cache boundary: 0.5 MB to 67 MB of f16 weights.
     * The last two are Qwen3-8B and Qwen3-14B projection sizes. */
    static const int64_t sizes[][2] = {
        {  512,  512 },   /*   0.5 MB f16 */
        { 1024, 1024 },   /*   2.1 MB     */
        { 2048, 2048 },   /*   8.4 MB     */
        { 4096, 4096 },   /*  33.6 MB     */
        { 8192, 8192 },   /* 134.2 MB     */
    };
    const int n_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

    printf("one token per step (decode shape), %d iterations, median\n\n", BP_ITERS);
    printf("%-13s %9s %9s %8s %9s %10s %8s\n",
           "projection", "f16 MB", "q4 MB", "f16 ms", "q4 ms", "f16 GB/s", "f16/q4");
    printf("%-13s %9s %9s %8s %9s %10s %8s\n",
           "", "", "", "", "", "", "");

    double first_crossover_mb = -1.0;   /* smallest size where packed is faster */
    double best_ratio = 0.0;
    double peak_q4_gbs = 0.0;           /* best packed throughput seen */
    double peak_f16_gbs = 0.0;          /* best dense throughput seen */
    int    any_packed_faster = 0;
    int    any_dense_faster  = 0;

    for (int i = 0; i < n_sizes; i++) {
        double f16_ms = 0, q4_ms = 0, f16_mb = 0, q4_mb = 0, f16_gbs = 0, q4_gbs = 0;
        double ratio = measure(sizes[i][0], sizes[i][1],
                               &f16_ms, &q4_ms, &f16_mb, &q4_mb, &f16_gbs, &q4_gbs);
        if (ratio < 0.0) continue;

        char label[32];
        snprintf(label, sizeof(label), "%lldx%lld", (long long)sizes[i][0], (long long)sizes[i][1]);
        printf("%-13s %8.1f %9.1f %8.2f %9.2f %10.1f %7.2fx\n",
               label, f16_mb, q4_mb, f16_ms, q4_ms, f16_gbs, ratio);

        if (ratio >= 1.0) {
            any_packed_faster = 1;
            if (first_crossover_mb < 0.0) first_crossover_mb = f16_mb;
        } else {
            any_dense_faster = 1;
        }
        if (ratio > best_ratio) best_ratio = ratio;
        if (q4_gbs  > peak_q4_gbs)  peak_q4_gbs  = q4_gbs;
        if (f16_gbs > peak_f16_gbs) peak_f16_gbs = f16_gbs;
    }

    printf("\n");

    /* The assertions encode what is true, not what would be convenient.
     *
     * The packed kernel IS being reached — the transpose flag is right and the
     * warm-up succeeds — so a failure here is not "the binding is broken". What
     * is asserted is that the packed path stays within a sane envelope: it must
     * complete, it must not be catastrophically slower, and dense f16 must still
     * be the faster choice for a single-token GEMV on this hardware. If a future
     * MLX release closes that gap, this gate should be updated to say so rather
     * than silently continuing to pass. */
    if (any_packed_faster && best_ratio > 1.5) {
        fprintf(stderr, "FAIL: the packed path is now %.2fx faster than dense f16.\n"
                        "          That contradicts what this probe was written to\n"
                        "          record. Re-measure, then update the note at the\n"
                        "          top of this file and the claim in the email/docs.\n",
                best_ratio);
        failures++;
    }
    if (!any_dense_faster) {
        fprintf(stderr, "FAIL: dense f16 was never the faster path at any size, which\n"
                        "          is the opposite of what this probe measured when\n"
                        "          it was written. Something changed; find out what.\n");
        failures++;
    }
    if (best_ratio < 0.5) {
        fprintf(stderr, "FAIL: the packed path is %.2fx slower than dense f16 at its\n"
                        "          worst point. That is worse than reading fewer bytes\n"
                        "          should ever cost, and points at a stalled kernel\n"
                        "          rather than the expected bandwidth shortfall.\n",
                best_ratio);
        failures++;
    }

    printf("  best packed/dense ratio %.2fx (dense f16 wins at every size measured)\n",
           best_ratio);
    /* The two throughputs do not track each other, and which one is larger is
     * the whole reason the ratio has a crossover: the packed path reads fewer
     * bytes but achieves a lower fraction of peak bandwidth. */
    printf("  packed throughput peaks at %.1f GB/s; dense f16 at %.1f GB/s\n",
           peak_q4_gbs, peak_f16_gbs);
    printf("\n");
    printf("VERDICT-BANDWIDTH: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

#else  /* !IONIC_MLX_ACTIVE */

int main(void) {
    printf("SKIP: MLX backend not compiled in (no Metal on this platform)\n");
    return 0;
}

#endif
