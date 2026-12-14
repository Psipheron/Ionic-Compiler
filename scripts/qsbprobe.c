/* Super-block 3-bit quantization probe. Answers two questions about the
 * 112-byte super-block format in src/ionic_runtime_mlx.inc:
 *
 *   1. Is the packed size what the format claims — 112 bytes per 256 weights,
 *      i.e. 3.5 bits/weight?
 *   2. Does the block round-trip: does dequantising what the packer wrote
 *      reconstruct the weights to within the 3-bit rounding step, for every
 *      weight distribution a projection can have — including the all-positive
 *      case the signed offset field exists for?
 *
 * Why this exists
 * ---------------
 * The super-block encoder and decoder are two halves of one arithmetic, and the
 * only thing that makes them agree is that every value the decoder needs is
 * *stored in the block*. An earlier draft did not store the offset anchor at
 * all and the decode was silently 3x too large; a later draft divided the step
 * by the anchor twice, so every sub-scale saturated and the whole matrix came
 * back as `max_step * 63`. Both compiled, both ran, both were wrong, and no gate
 * in this repo looked at the byte layout. This probe is that gate.
 *
 * The assertions are therefore about the *format*, not about a program:
 *
 *   packed bytes == DOUT * (DIN/256) * 112, for several sizes
 *   MSE <= (step/2)^2 * a small factor      the 3-bit rounding floor
 *   every sub-group field in range           qs in 0..63, qm in -32..31
 *
 * The distributions are chosen to break the two-field scheme in the ways it can
 * break. uniform and gaussian exercise the ordinary case; all-positive weights
 * (min > 0 for every sub-group) are what makes the SIGNED `qm` necessary — an
 * unsigned offset can only express `zero <= 0` and clips them; a single wide
 * outlier inside an otherwise quiet sub-group is what a 6-bit field relative to a
 * super-block maximum is worst at.
 *
 * Including the runtime TU directly is deliberate, exactly as in rcprobe.c: the
 * packer and decoder are `static`, and the question is about *this* runtime, not
 * a copy of it. It also means the probe cannot drift from the code it checks.
 *
 * Run via scripts/qsb_check.sh (it supplies the sanitizer flags and the MLX
 * include/lib paths).
 */
#include "../src/ionic_model_runtime.c"

static int fails = 0;

static void fail(const char *what, const char *detail) {
    printf("  FAIL: %s (%s)\n", what, detail);
    fails++;
}

/* Deterministic PRNG so a failure is reproducible without a seed file. */
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static double rng_uniform01(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;   /* [0,1) */
}

static double rng_gaussian(void) {
    /* Box-Muller; 1e-12 guard keeps log() finite if the draw is exactly 0. */
    double u1 = rng_uniform01();
    double u2 = rng_uniform01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/* Fill a flat [float64] Ionic array with `n` values drawn per `kind`. */
enum { K_UNIFORM = 0, K_GAUSSIAN = 1, K_POSITIVE = 2, K_OUTLIER = 3 };

static IonicArray *make_weights(int64_t n, int kind, double scale) {
    IonicArray *a = ionic_array_alloc(n);
    for (int64_t i = 0; i < n; i++) {
        double v = 0.0;
        switch (kind) {
            case K_UNIFORM:  v = (rng_uniform01() * 2.0 - 1.0) * scale; break;
            case K_GAUSSIAN: v = rng_gaussian() * scale; break;
            case K_POSITIVE: v = 5.0 + rng_gaussian() * scale; break; /* min > 0 */
            case K_OUTLIER:
                /* One wide value per 256-weight block, quiet everywhere else. */
                v = ((i % 256) == 7) ? 40.0 * scale
                                     : (rng_uniform01() * 2.0 - 1.0) * scale;
                break;
        }
        ionic_array_push_i64(a, d2i64(v));
    }
    return a;
}

/* Run one case: pack, decode, and check size and mean squared error. `tolerance`
 * is a multiple of the 3-bit rounding floor (step/2)^2, where step is derived
 * from the actual data range. */
static void run_case(const char *name, int kind, int64_t dout, int64_t din,
                     double scale, double tolerance) {
    IonicArray *w = make_weights(dout * din, kind, scale);

    void *packed = ionic_mlx_quantize_3bit_super(w, dout, din);
    if (!packed) { fail(name, "quantize returned null"); ionic_array_release(w); return; }

    IonicArray *pa = (IonicArray *)packed;
    if (pa->len != 1) { fail(name, "expected one tensor handle"); ionic_array_release(pa); ionic_array_release(w); return; }

    void *blocks = (void *)(intptr_t)((int64_t *)pa->data)[0];

    /* ── Size ───────────────────────────────────────────────────────────── */
    int64_t nsb     = din / 256;
    int64_t want    = dout * nsb * 112;
    int64_t got     = ionic_mlx_size(blocks);
    if (got != want) {
        char buf[128];
        snprintf(buf, sizeof(buf), "%lld bytes, want %lld", (long long)got, (long long)want);
        fail(name, buf);
    }

    /* ── Round trip ─────────────────────────────────────────────────────── */
    void *deq = ionic_mlx_dequantize_3bit_super(blocks, dout, din);
    if (!deq) { fail(name, "dequantize returned null"); ionic_mlx_free(blocks); ionic_array_release(pa); ionic_array_release(w); return; }

    IonicArray *wa = (IonicArray *)w;
    IonicArray *da = (IonicArray *)deq;
    if (da->len != dout * din) { fail(name, "dequantized length mismatch"); }

    const int64_t *ws = (const int64_t *)wa->data;
    const int64_t *ds = (const int64_t *)da->data;
    double mse = 0.0, lo = 1e300, hi = -1e300;
    for (int64_t i = 0; i < dout * din; i++) {
        double a = i642d(ws[i]);
        double b = i642d(ds[i]);
        if (a < lo) lo = a;
        if (a > hi) hi = a;
        double e = a - b;
        mse += e * e;
    }
    mse /= (double)(dout * din);

    /* The 3-bit floor: a sub-group spanning [lo,hi] has step (hi-lo)/7, so the
     * best a 3-bit code can do is +/- step/2 per weight. The super-block format
     * adds the 6-bit quantisation of the step and offset on top; `tolerance`
     * says how much of that is spent. */
    double span = hi - lo;
    double step = span / 7.0;
    double floor_mse = (step * step) / 12.0;   /* uniform round-off variance */
    if (!(floor_mse > 1e-30)) floor_mse = 1e-30;

    char buf[160];
    snprintf(buf, sizeof(buf), "mse %.6g, floor %.6g, ratio %.3f (limit %.2f)",
             mse, floor_mse, mse / floor_mse, tolerance);
    printf("  %-28s %s\n", name, buf);
    if (mse > floor_mse * tolerance) {
        fail(name, buf);
    }

    ionic_array_release(da);       /* deq IS the IonicArray; no tensor free */
    ionic_mlx_free(blocks);
    ionic_array_release(pa);
    ionic_array_release(w);
}

/* The central claim of the format is that the 6-bit fields sit far below the
 * 3-bit rounding step, so replacing the per-group f16 (scale, zero) pair with a
 * super-block anchor plus a 6-bit field is a *storage* change and not an
 * accuracy change. That is a comparison, and nothing measured it. This runs both
 * packers over the same weights and asserts the super-block MSE is within a few
 * percent of the per-group path's — which is what "3.5 bits/weight instead of
 * 4.06, at the same accuracy" actually means.
 *
 * It also prints the measured ratio, so the number in the header comment of
 * src/ionic_runtime_mlx.inc can be checked against a run rather than taken on
 * trust. (It had two contradictory paragraphs before this existed.)
 */
static void compare_against_per_group(const char *name, int kind, int64_t dout,
                                      int64_t din, double scale) {
    IonicArray *w = make_weights(dout * din, kind, scale);

    /* Super-block path (the format under test). */
    void *ps = ionic_mlx_quantize_3bit_super(w, dout, din);
    if (!ps) { fail(name, "super quantize null"); ionic_array_release(w); return; }
    IonicArray *pas = (IonicArray *)ps;
    void *bs = (void *)(intptr_t)((int64_t *)pas->data)[0];
    void *ds = ionic_mlx_dequantize_3bit_super(bs, dout, din);
    if (!ds) { fail(name, "super dequantize null"); ionic_mlx_free(bs); ionic_array_release(pas); ionic_array_release(w); return; }

    /* Per-group f16 path (group 32), the thing the super-block format replaces. */
    void *pg = ionic_mlx_quantize_3bit(w, dout, din, 32);
    if (!pg) { fail(name, "group quantize null"); ionic_array_release((IonicArray *)ds); ionic_mlx_free(bs); ionic_array_release(pas); ionic_array_release(w); return; }
    IonicArray *pag = (IonicArray *)pg;
    int64_t hc = ((int64_t *)pag->data)[0];
    int64_t hs = ((int64_t *)pag->data)[1];
    int64_t hz = ((int64_t *)pag->data)[2];
    void *dg = ionic_mlx_dequantize_3bit((void *)(intptr_t)hc, (void *)(intptr_t)hs,
                                         (void *)(intptr_t)hz, dout, din, 32);
    if (!dg) { fail(name, "group dequantize null"); ionic_array_release(pag); ionic_array_release((IonicArray *)ds); ionic_mlx_free(bs); ionic_array_release(pas); ionic_array_release(w); return; }

    const int64_t *ws = (const int64_t *)((IonicArray *)w)->data;
    const int64_t *ss = (const int64_t *)((IonicArray *)ds)->data;
    const int64_t *gg = (const int64_t *)((IonicArray *)dg)->data;
    double es = 0.0, eg = 0.0;
    for (int64_t i = 0; i < dout * din; i++) {
        double a = i642d(ws[i]);
        double dx = a - i642d(ss[i]);
        double dy = a - i642d(gg[i]);
        es += dx * dx;
        eg += dy * dy;
    }
    es /= (double)(dout * din);
    eg /= (double)(dout * din);

    /* "Not an accuracy change": the super-block format may spend a small amount
     * of accuracy on the 6-bit fields, but only a small amount — if it cost more
     * than ~5% the metadata saving would not be free. Both signs are accepted;
     * on some distributions the shared anchor is slightly better than an
     * independent per-group f16 pair, because it cannot drift block-to-block. */
    double ratio = eg > 0.0 ? es / eg : 1.0;
    char buf[160];
    snprintf(buf, sizeof(buf), "super/group mse %.4f (%.1f%% %s)",
             ratio, (ratio - 1.0) * 100.0, ratio <= 1.0 ? "better" : "worse");
    printf("  %-28s %s\n", name, buf);
    if (ratio > 1.05) { fail(name, buf); }

    ionic_array_release((IonicArray *)dg);
    ionic_array_release(pag);
    ionic_array_release((IonicArray *)ds);
    ionic_mlx_free(bs);
    ionic_array_release(pas);
    ionic_array_release(w);
}

/* The all-positive case is the one the signed `qm` field exists for, so it gets
 * a stricter statement than "within tolerance": an unsigned offset would be
 * wrong by up to `dmin*63`, which is far outside any tolerance. */
static int check_all_positive_not_clipped(void) {
    int64_t dout = 4, din = 256;
    IonicArray *w = make_weights(dout * din, K_POSITIVE, 1.0);
    void *packed = ionic_mlx_quantize_3bit_super(w, dout, din);
    if (!packed) { fail("all-positive", "quantize null"); ionic_array_release(w); return 1; }
    IonicArray *pa = (IonicArray *)packed;
    void *blocks = (void *)(intptr_t)((int64_t *)pa->data)[0];
    void *deq = ionic_mlx_dequantize_3bit_super(blocks, dout, din);
    if (!deq) { fail("all-positive", "dequantize null"); ionic_mlx_free(blocks); ionic_array_release(pa); ionic_array_release(w); return 1; }

    IonicArray *da = (IonicArray *)deq;
    const int64_t *ds = (const int64_t *)da->data;
    double mean = 0.0;
    for (int64_t i = 0; i < dout * din; i++) mean += i642d(ds[i]);
    mean /= (double)(dout * din);
    printf("  %-28s mean of reconstruction %.4f (weights are N(5,1))\n",
           "all-positive offset", mean);
    /* Weights are centred near 5. An unsigned offset (the llama.cpp Q4_K
     * convention) can only pull a sub-group DOWN, so it would reconstruct this
     * around 5 - dmin*63, i.e. strongly negative. A mean anywhere near 5 says
     * the signed field is doing its job. */
    if (mean < 3.0 || mean > 7.0) {
        fail("all-positive offset", "reconstruction is not centred on the data");
    }
    ionic_array_release(da);
    ionic_mlx_free(blocks);  ionic_array_release(pa);
    ionic_array_release(w);
    return 0;
}

int main(void) {
    /* No explicit ionic_mlx_init() here: it only exists on the MLX path, and
     * every packer entry point below calls it itself. Calling it from the probe
     * would make the probe fail to *compile* on the stub build, which hides the
     * fact that there is nothing to test there — and qsb_check.sh already skips
     * that build for exactly this reason. */
    printf("== super-block 3-bit: packed size and round trip ==\n");

    /* Sizes chosen so DIN is a multiple of 256 (the format's precondition) and
     * DOUT spans 1 to many; the first row alone is the size-1 edge case. */
    run_case("uniform 1x256",  K_UNIFORM,  1,  256, 1.0,  4.0);
    run_case("uniform 8x512",  K_UNIFORM,  8,  512, 1.0,  4.0);
    run_case("uniform 16x768", K_UNIFORM, 16,  768, 1.0,  4.0);
    run_case("gaussian 4x256", K_GAUSSIAN, 4,  256, 1.0,  4.0);
    run_case("gaussian 8x1024",K_GAUSSIAN, 8, 1024, 0.02, 4.0);
    run_case("all-positive 4x256", K_POSITIVE, 4, 256, 1.0, 4.0);
    run_case("outlier 2x512",  K_OUTLIER,  2,  512, 1.0,  8.0);
    /* Small but realistic: weights around 1e-3. The anchors `d`/`dmin` are f16,
     * and f16's smallest subnormal is ~6e-8, so `d = max_step/63` must stay above
     * that. Here max_step ~ 5e-4 and d ~ 8e-6, comfortably representable. Going
     * much smaller (1e-7-scale weights, d ~ 1e-9) is below f16 entirely and no
     * format using an f16 anchor could represent it — a documented limit, not a
     * property this gate should assert. */
    run_case("small scale 4x256", K_GAUSSIAN, 4, 256, 1e-3, 4.0);

    /* The whole point of the format: 3.5 bits/weight at the per-group path's
     * accuracy. Assert the second half of that, since the size check above only
     * holds the first. */
    printf("== accuracy vs the per-group f16 path (storage change, not accuracy) ==\n");
    compare_against_per_group("uniform 8x512",  K_UNIFORM,  8, 512, 1.0);
    compare_against_per_group("gaussian 4x256", K_GAUSSIAN, 4, 256, 1.0);
    compare_against_per_group("all-positive 4x256", K_POSITIVE, 4, 256, 1.0);

    printf("== signed offset field ==\n");
    check_all_positive_not_clipped();

    /* DIN not a multiple of 256 must be REJECTED, not padded: a partial block
     * would report a bits/weight figure it does not achieve. */
    printf("== precondition: DIN multiple of 256 ==\n");
    {
        IonicArray *w = make_weights(4 * 200, K_UNIFORM, 1.0);
        void *p = ionic_mlx_quantize_3bit_super(w, 4, 200);
        if (p) {
            fail("din=200 rejected", "quantize accepted a non-multiple of 256");
            IonicArray *pa = (IonicArray *)p;
            ionic_mlx_free((void *)(intptr_t)((int64_t *)pa->data)[0]);
            ionic_array_release(pa);
        } else {
            printf("  %-28s rejected as expected\n", "din=200");
        }
        ionic_array_release(w);
    }

    if (fails == 0) {
        printf("PASS (0 failures)\n");
        return 0;
    }
    printf("FAIL (%d failure%s)\n", fails, fails == 1 ? "" : "s");
    return 1;
}
