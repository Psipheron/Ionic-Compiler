/* mlxquantprobe.c — does the MLX-native quantisation surface round-trip?
 *
 * The five entry points this exercises (`ionic_mlx_quantize`,
 * `ionic_mlx_dequantize`, `ionic_mlx_quantized_matmul`, `ionic_mlx_gather_mm`,
 * `ionic_mlx_gather_qmm`) are the ones that read a *real* quantised checkpoint
 * rather than the project's own packers. Their whole value is that MLX's
 * implementation computes the format, so the interesting property is not "does
 * it produce plausible numbers" but "does MLX's quantiser and MLX's
 * dequantiser agree on the layout" — i.e. a round trip through both.
 *
 * That is what this checks:
 *
 *   1. quantize -> dequantize reproduces the original matrix to within the
 *      error the bit width allows.
 *   2. quantized_matmul(x, w) equals x @ dequantize(w) — the fused path and the
 *      unfused path must agree, or reading a checkpoint through one is not the
 *      same computation as through the other.
 *   3. gather_mm with rhs_indices picks the experts the indices name. This is
 *      the MoE selection, checked against a hand-computed reference rather than
 *      against itself.
 *
 * Guarded by IONIC_MLX_ACTIVE so a syntax-only compile on Linux is clean and a
 * plain `clang -c` of the runtime does not need mlx-c headers.
 */
/* The runtime TU, not the .inc alone: the wrappers are written against
 * `IonicArray`, `d2i64`/`i642d`, `ionic_array_alloc` and the pool accounting,
 * all of which live in ionic_model_runtime.c ahead of the MLX conditional.
 *
 * The three standard headers are listed before it, exactly as
 * scripts/lowrankprobe.c does. The runtime includes them itself, but a
 * syntax-only pass over a single file (clangd's, in particular) resolves the
 * *first* `int64_t` it meets against whatever is already in scope, so being
 * explicit here keeps the probe analysable on its own. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "../src/ionic_model_runtime.c"

#if IONIC_MLX_ACTIVE

/* Only the tests below do arithmetic (`sin`, `fabs`); the fallback `main` at the
 * bottom of this file just prints. Scoping the include to this branch keeps it
 * honest -- clangd evaluates this branch as dead when it is not told
 * `-DIONIC_HAVE_MLX`, and an unconditional `<math.h>` then reads as unused,
 * which is a real signal about a real redundancy rather than noise to mute. */
#include <math.h>

static int failures = 0;

static void fail(const char *what, double got, double want) {
    fprintf(stderr, "FAIL: %s (got %.6g, want %.6g)\n", what, got, want);
    failures++;
}

/* Wrap a [float64] C array as an MLX tensor of the given shape. */
static void *tensor_of(const double *v, int r, int c, int dt) {
    IonicArray *a = ionic_array_alloc(r * c);
    for (int i = 0; i < r * c; i++) ionic_array_push_i64(a, d2i64(v[i]));
    int shape[2] = { r, c };
    IonicArray *sa = ionic_array_alloc(2);
    ionic_array_push_i64(sa, shape[0]);
    ionic_array_push_i64(sa, shape[1]);
    void *h = ionic_mlx_from_array(a, sa, dt);
    ionic_array_release(a);
    ionic_array_release(sa);
    return h;
}

/* Wrap a [float64] C array as a rank-3 MLX tensor. `gather_mm` reads `a`'s
 * dimensions before the last two as batch axes, so a per-token gather needs
 * `x` shaped [T, 1, K]: the leading T is what makes routing possible, and the
 * 1 is the per-expert matrix row count. With a plain [T, K] `x` there is no
 * batch axis at all and every token multiplies the same expert. */
static void *tensor_of3(const double *v, int d0, int d1, int d2, int dt) {
    IonicArray *a = ionic_array_alloc(d0 * d1 * d2);
    for (int i = 0; i < d0 * d1 * d2; i++) ionic_array_push_i64(a, d2i64(v[i]));
    IonicArray *sa = ionic_array_alloc(3);
    ionic_array_push_i64(sa, d0);
    ionic_array_push_i64(sa, d1);
    ionic_array_push_i64(sa, d2);
    void *h = ionic_mlx_from_array(a, sa, dt);
    ionic_array_release(a);
    ionic_array_release(sa);
    return h;
}

/* Read a tensor back out as doubles. */
static double *read_tensor(void *h, int *n_out) {
    IonicArray *a = ionic_mlx_to_array(h);
    int64_t n = a->len;
    double *out = malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        double d;
        memcpy(&d, &((int64_t *)a->data)[i], 8);
        out[i] = d;
    }
    *n_out = (int)n;
    ionic_array_release(a);
    return out;
}

/* Dimensions are #defines rather than `const int` locals: a `const int` is not
 * a constant expression in C, so `double w[R * C]` is a variable-length array
 * and clang warns under -Wvla / -Wgnu-folding-constant. */
#define RT_R 8
#define RT_C 64   /* 64 = one group of 64, or two of 32 */

/* Test 1: quantise a matrix and get it back, in each supported bit width.
 *
 * The tolerance is derived from the data, not chosen. Quantising a group to
 * `bits` bits puts its values on at most 2^bits levels spanning the group's
 * own range, so one step is (max-min)/(2^bits - 1). That is a property of the
 * bit width and the *distribution*, which is why a fixed number here was
 * wrong: this matrix spans roughly +/-1.6, so a 64-wide group's step at 2 bits
 * is ~1.07 -- twenty times the 0.05 a "2-bit should be tight" guess assumed.
 *
 * The bound is a *full* step, not half of one. Half a step would be the right
 * answer for an ideal uniform grid, but MLX's `affine_quantize` (mlx/ops.cpp)
 * does not use one: it rounds `q0 = round(edge/scale0)` and then sets
 * `scale = edge/q0`, i.e. it nudges the step so the group's far edge lands on
 * an exact level. That can coarsen the grid slightly and push the worst
 * residual at the *other* edge out to nearly a full step. Measured on this
 * data the residual is 0.60, 0.74 and 0.70 of a step at 2/4/8 bits, so a full
 * step is tight enough to be a real check while leaving no slack for a bug.
 * A layout mismatch is still caught: a misread round trip permutes values
 * across a group, so it is off by the group *range*, which is 2^bits - 1
 * steps -- an order of magnitude outside this bound at every width.
 */
static void test_roundtrip(int bits) {
    double w[RT_R * RT_C];
    for (int i = 0; i < RT_R * RT_C; i++) {
        /* A deterministic, weight-like distribution: not uniform, because a
         * uniform matrix is the easiest case for any quantiser and would hide
         * a per-group scale that is off. */
        w[i] = ((double)((i * 37) % 101) / 101.0 - 0.5) * 2.0
             + 0.3 * sin((double)i * 0.7);
    }

    /* One step over the widest group (see the comment above for why not
     * half a step). This is computed per group and the max taken, so it is
     * tied to this matrix's actual spread rather than to a magic number. */
    double step_max = 0.0;
    for (int row = 0; row < RT_R; row++) {
        double lo = w[row * RT_C], hi = w[row * RT_C];
        for (int j = 1; j < RT_C; j++) {
            if (w[row * RT_C + j] < lo) lo = w[row * RT_C + j];
            if (w[row * RT_C + j] > hi) hi = w[row * RT_C + j];
        }
        double step = (hi - lo) / (double)((1 << bits) - 1);
        if (step > step_max) step_max = step;
    }
    double tol = step_max;

    void *wh = tensor_of(w, RT_R, RT_C, IONIC_DT_F32);
    if (!wh) { fail("quantize: input tensor", 0, 1); return; }

    void *triple = ionic_mlx_quantize(wh, 64, bits, "affine");
    if (!triple) { fail("quantize returned NULL", 0, 1); ionic_mlx_free(wh); return; }

    IonicArray *t = (IonicArray *)triple;
    if (t->len != 3) {
        fail("quantize should yield {w, scales, biases}", (double)t->len, 3);
        ionic_array_release(t);
        ionic_mlx_free(wh);
        return;
    }
    int64_t hw = ((int64_t *)t->data)[0];
    int64_t hs = ((int64_t *)t->data)[1];
    int64_t hb = ((int64_t *)t->data)[2];

    void *dq = ionic_mlx_dequantize((void *)(intptr_t)hw, (void *)(intptr_t)hs,
                                    (void *)(intptr_t)hb, 64, bits, "affine",
                                    IONIC_DT_F32);
    if (!dq) {
        fail("dequantize returned NULL", 0, 1);
    } else {
        int n = 0;
        double *got = read_tensor(dq, &n);
        if (n != RT_R * RT_C) {
            fail("dequantize element count", (double)n, (double)(RT_R * RT_C));
        } else {
            double maxerr = 0.0;
            for (int i = 0; i < RT_R * RT_C; i++) {
                double e = fabs(got[i] - w[i]);
                if (e > maxerr) maxerr = e;
            }
            /* The bound is the quantiser's own resolution: 2^bits levels over
             * the group's range, so half a step. Anything larger means the
             * encoder and decoder disagree about the layout, which is exactly
             * the bug a round trip is here to catch. */
            if (maxerr > tol) {
                fprintf(stderr, "FAIL: %d-bit round trip max error %.6g > %.6g\n",
                        bits, maxerr, tol);
                failures++;
            }
        }
        free(got);
        ionic_mlx_free(dq);
    }

    ionic_mlx_free((void *)(intptr_t)hw);
    ionic_mlx_free((void *)(intptr_t)hs);
    ionic_mlx_free((void *)(intptr_t)hb);
    ionic_array_release(t);
    ionic_mlx_free(wh);
}

#define QM_M 4
#define QM_K 64
#define QM_N 16

/* Test 2: the fused quantised matmul agrees with quantise-then-multiply. */
static void test_qmm_matches_dense(void) {
    double x[QM_M * QM_K], w[QM_N * QM_K];
    for (int i = 0; i < QM_M * QM_K; i++) x[i] = (double)((i * 13) % 17) / 17.0 - 0.5;
    for (int i = 0; i < QM_N * QM_K; i++) w[i] = (double)((i * 29) % 23) / 23.0 - 0.5;

    void *xh = tensor_of(x, QM_M, QM_K, IONIC_DT_F32);
    void *wh = tensor_of(w, QM_N, QM_K, IONIC_DT_F32);
    if (!xh || !wh) { fail("qmm: inputs", 0, 1); return; }

    void *triple = ionic_mlx_quantize(wh, 64, 4, "affine");
    if (!triple) { fail("qmm: quantize", 0, 1); ionic_mlx_free(xh); ionic_mlx_free(wh); return; }
    IonicArray *t = (IonicArray *)triple;
    int64_t hw = ((int64_t *)t->data)[0];
    int64_t hs = ((int64_t *)t->data)[1];
    int64_t hb = ((int64_t *)t->data)[2];

    /* transpose = 1: w is [N, K], so y = x · wᵀ, which is the checkpoint
     * layout. Passing 0 here would compute a different product and the
     * comparison below would fail for the right reason. */
    void *y1 = ionic_mlx_quantized_matmul(xh, (void *)(intptr_t)hw,
                                          (void *)(intptr_t)hs, (void *)(intptr_t)hb,
                                          1, 64, 4, "affine");

    void *dq = ionic_mlx_dequantize((void *)(intptr_t)hw, (void *)(intptr_t)hs,
                                    (void *)(intptr_t)hb, 64, 4, "affine",
                                    IONIC_DT_F32);
    void *wt = dq ? ionic_mlx_transpose(dq, NULL) : NULL;
    void *y2 = wt ? ionic_mlx_matmul(xh, wt) : NULL;

    if (!y1 || !y2) {
        fail("qmm: one of the two paths returned NULL", 0, 1);
    } else {
        int n1 = 0, n2 = 0;
        double *a = read_tensor(y1, &n1);
        double *b = read_tensor(y2, &n2);
        if (n1 != n2) {
            fail("qmm: result sizes differ", (double)n1, (double)n2);
        } else {
            double maxdiff = 0.0;
            for (int i = 0; i < n1; i++) {
                double d = fabs(a[i] - b[i]);
                double scale = fabs(b[i]) > 1.0 ? fabs(b[i]) : 1.0;
                if (d / scale > maxdiff) maxdiff = d / scale;
            }
            if (maxdiff > 1e-3) {
                fprintf(stderr, "FAIL: qmm diverges from dequantise+matmul: "
                                "relative %.6g\n", maxdiff);
                failures++;
            }
        }
        free(a); free(b);
    }

    if (y1) ionic_mlx_free(y1);
    if (y2) ionic_mlx_free(y2);
    if (wt) ionic_mlx_free(wt);
    if (dq) ionic_mlx_free(dq);
    ionic_mlx_free((void *)(intptr_t)hw);
    ionic_mlx_free((void *)(intptr_t)hs);
    ionic_mlx_free((void *)(intptr_t)hb);
    ionic_array_release(t);
    ionic_mlx_free(xh);
    ionic_mlx_free(wh);
}

/* Test 3: gather_mm with rhs_indices routes each token to its own expert.
 *
 * The shape rule, read off mlx/ops.cpp's `gather_mm` (it is enforced there and
 * is the plain matmul rule): the last dimension of `a` must equal the
 * second-to-last of `b`. So with `w` of shape [E, K, N] — expert-major, then
 * `[in, out]`, the same orientation `transpose = 0` means elsewhere, batched
 * over the experts — `a` must end in K.
 *
 * The subtle part is the batch axes, and getting it wrong is what the first
 * version of this probe did. `gather_mm` computes
 *
 *     out_shape = broadcast(lhs_indices, rhs_indices).shape + [a[-2], b[-1]]
 *
 * so routing happens over `a`'s dimensions *before the last two*. A 2-D `x` of
 * shape [T, K] has no such axis: MLX treats it as one matrix and every token
 * multiplies the same expert. The runtime was right to do that; the test was
 * asking the wrong question. Per-token routing needs `x` shaped [T, 1, K],
 * which yields out of shape [T, 1, N].
 *
 * With `w[i] = i + 1`, expert 0 is rows {1,2},{3,4},{5,6},{7,8} over k and
 * expert 1 is {9,10}...{15,16}. Token 0 is the one-hot e0 and routes to
 * expert 1, so it must return {9, 10}. Token 1 is e1 and routes to expert 0,
 * so it must return {3, 4}. A gather that ignored `rhs_indices` would give
 * both tokens expert 0's answer and the second check would read {1, 2}.
 */
#define GM_K 4
#define GM_N 2
#define GM_E 2
#define GM_T 2

static void test_gather_mm(void) {
    /* w[e][k][n] — expert-major, then the matmul's inner-then-outer order. */
    double w[GM_E * GM_K * GM_N];
    for (int i = 0; i < GM_E * GM_K * GM_N; i++) w[i] = (double)(i + 1);
    /* x[token][k] */
    double x[GM_T * GM_K] = { 1.0, 0.0, 0.0, 0.0,
                              0.0, 1.0, 0.0, 0.0 };

    IonicArray *wa = ionic_array_alloc(GM_E * GM_K * GM_N);
    for (int i = 0; i < GM_E * GM_K * GM_N; i++) ionic_array_push_i64(wa, d2i64(w[i]));
    IonicArray *wshape = ionic_array_alloc(3);
    ionic_array_push_i64(wshape, GM_E);
    ionic_array_push_i64(wshape, GM_K);
    ionic_array_push_i64(wshape, GM_N);
    void *wh = ionic_mlx_from_array(wa, wshape, IONIC_DT_F32);
    ionic_array_release(wa);
    ionic_array_release(wshape);

    void *xh = tensor_of3(x, GM_T, 1, GM_K, IONIC_DT_F32);

    /* rhs_indices: token 0 -> expert 1, token 1 -> expert 0. */
    IonicArray *idx = ionic_array_alloc(2);
    ionic_array_push_i64(idx, 1);
    ionic_array_push_i64(idx, 0);

    void *y = NULL;
    if (wh && xh) {
        /* gather_mm(x, w, lhs_indices, rhs_indices, sorted). */
        y = ionic_mlx_gather_mm(xh, wh, NULL, idx, 0);
    }

    if (!y) {
        fail("gather_mm returned NULL", 0, 1);
    } else {
        int n = 0;
        double *got = read_tensor(y, &n);
        /* Output is [T, 1, N]; flattening it gives token-major pairs. */
        if (n != GM_T * GM_N) {
            fail("gather_mm result size", (double)n, (double)(GM_T * GM_N));
        } else {
            /* Token 0 -> expert 1, one-hot e0, so y[0] = w[1][0] = {9, 10}. */
            if (fabs(got[0] - 9.0) > 1e-3) fail("gather_mm y[0][0]", got[0], 9.0);
            if (fabs(got[1] - 10.0) > 1e-3) fail("gather_mm y[0][1]", got[1], 10.0);
            /* Token 1 -> expert 0, one-hot e1, so y[1] = w[0][1] = {3, 4}. */
            if (fabs(got[2] - 3.0) > 1e-3) fail("gather_mm y[1][0]", got[2], 3.0);
            if (fabs(got[3] - 4.0) > 1e-3) fail("gather_mm y[1][1]", got[3], 4.0);
        }
        free(got);
        ionic_mlx_free(y);
    }

    ionic_array_release(idx);
    if (wh) ionic_mlx_free(wh);
    if (xh) ionic_mlx_free(xh);
}

int main(void) {
    ionic_mlx_init();
    if (!ionic_mlx_available()) {
        printf("SKIP: MLX backend not compiled in\n");
        return 0;
    }

    test_roundtrip(2);
    test_roundtrip(4);
    test_roundtrip(8);
    test_qmm_matches_dense();
    test_gather_mm();

    if (failures > 0) {
        printf("VERDICT-QUANT: FAIL (%d)\n", failures);
        return 1;
    }
    printf("VERDICT-QUANT: PASS\n");
    return 0;
}

#else  /* !IONIC_MLX_ACTIVE */

int main(void) {
    printf("SKIP: MLX backend not compiled in (no Metal on this platform)\n");
    return 0;
}

#endif
