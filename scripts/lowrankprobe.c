/* Low-rank residual fit probe. Answers one question about `lowrank_fit` in
 * src/ionic_runtime_mlx.inc: does the rank-r factorisation it returns actually
 * approximate the matrix it was handed?
 *
 * Why this exists
 * ---------------
 * `lowrank_fit` takes a slice of `mlx_linalg_eigh`'s eigenvector matrix and
 * copies it out. That slice is a STRIDED VIEW, and `mlx_array_data_float32`
 * returns the array's *storage* order rather than its logical element order.
 * The copy therefore walked the parent matrix's layout, and every factor came
 * back as an interleaving of the wrong columns.
 *
 * Nothing about that fails loudly. The shapes are right, so dimension checks
 * pass. The error magnitude stays in a plausible range, so a tolerance check
 * passes. The shipped example's own PASS line passed, because it compares the
 * fused kernel against a reference built from the *same* broken U and V —
 * both sides were wrong in the same way and agreed with each other.
 *
 * What it did do is measurable: the correction came out orthogonal to the
 * residual it exists to approximate. cos(resid, U V^T) was -0.0006, and adding
 * the "correction" made the weight-space Frobenius error slightly worse
 * (202.6 -> 203.3). A truncated SVD is the *optimal* rank-r approximation, so
 * it can never do that. That is the signal this probe asserts on.
 *
 * What is checked
 * ---------------
 * Properties that hold for any correct truncated SVD, need no numpy, and fail
 * for a misread one. Each is checked on every shape and reported once,
 * aggregated:
 *
 *   1. ORTHONORMALITY. Exactly one of U, V holds the orthonormal singular
 *      directions — V when DOUT >= DIN (the G = A^T A branch), U when DOUT < DIN
 *      (G = A A^T) — and the other carries the singular values. Whichever it is,
 *      its columns must have unit norm. A strided misread breaks this
 *      immediately (measured: 0.868 / 1.108 / 1.010 where 1.0 was expected) and
 *      it needs no reference implementation to check.
 *
 *      This probe originally checked V in both branches, which reported the
 *      DOUT < DIN path as broken when it was fine. The branch test is therefore
 *      part of what is verified here, not an assumption.
 *
 *   2. CORRELATION. cos(A, U V^T) must equal ||UV^T|| / ||A||, because U V^T is
 *      an orthogonal projection of A. Near zero means the factorisation is
 *      describing a different matrix than the one passed in.
 *
 *   3. FROBENIUS. Adding the correction must not increase the error it is meant
 *      to reduce. Checked directly, because it is the number that was wrong.
 *
 *   4. RANK FLOOR. A rank-r fit must be at least as good as a rank-(r-1) fit.
 *      This is the monotonicity that a correct SVD guarantees and that a broken
 *      indexing scheme breaks: before the fix, rank 32 was worse than rank 0.
 *
 * Three shapes are run — DOUT > DIN, DOUT < DIN, and DOUT == DIN — because the
 * first two are separate code paths in `lowrank_fit` and the square case is the
 * boundary between them.
 *
 * Including the runtime TU directly is deliberate, exactly as in qsbprobe.c:
 * `lowrank_fit` is `static`, and the question is about *this* implementation,
 * not about a model of it. Any future edit to the fit is therefore covered by
 * this probe the moment it compiles.
 *
 * Build (see scripts/lowrank_check.sh):
 *   clang -I/opt/homebrew/include -Isrc -DIONIC_HAVE_MLX \
 *       -o /tmp/lowrank_probe scripts/lowrankprobe.c -lmlxc
 */

/* math.h is used for sqrt/fabs below. It is included *before* the runtime TU so
 * those declarations are visible regardless of what the runtime pulls in; the
 * include is not redundant even though the calls appear later in this file. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "../src/ionic_model_runtime.c"

/* Everything below reaches into the MLX backend for `lowrank_fit`, which is
 * `static` and only compiles where the backend does. Guarding the whole body on
 * the same condition — rather than asserting it — means this file parses in
 * *both* configurations: a plain `clang -fsyntax-only` (what an editor runs)
 * sees the fallback `main` below and no undefined calls, while the real build
 * uses -DIONIC_HAVE_MLX and gets the probe.
 *
 * scripts/lowrank_check.sh passes the define and skips loudly when mlx-c is not
 * installed. The fallback exists so a stray compile fails with an explanation
 * instead of "undeclared function lowrank_fit", which reads like a typo. */
#if IONIC_MLX_ACTIVE

static int fails = 0;

/* ── Deterministic data ──────────────────────────────────────────────────────
 * A reproducible pseudo-random matrix, so a failure is reproducible without a
 * seed file. Not the same generator as the example's: the probe should not
 * depend on the example's data being the shape that happens to trip a bug. */
static uint64_t rng_state = 0x243F6A8885A308D3ull;

static double rng_unit(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;   /* [0,1) */
}

/* A matrix with structure, not white noise. A truncated SVD of white noise has
 * a flat spectrum, so rank r and rank r+1 are nearly the same and a wrong
 * subspace still scores well. Low-rank-plus-noise is what a quantisation
 * residual actually looks like, and it is where a broken fit shows up. */
static void make_residual(double *a, int64_t rows, int64_t cols) {
    int64_t span = rows < cols ? rows : cols;
    int64_t rank = span / 4 > 1 ? span / 4 : 1;

    /* A few planted directions, decaying. */
    double *u = (double *)calloc((size_t)(rows * rank), sizeof(double));
    double *v = (double *)calloc((size_t)(cols * rank), sizeof(double));
    if (!u || !v) { free(u); free(v); return; }
    for (int64_t k = 0; k < rank; k++) {
        for (int64_t i = 0; i < rows; i++) u[i * rank + k] = rng_unit() * 2.0 - 1.0;
        for (int64_t j = 0; j < cols; j++) v[j * rank + k] = rng_unit() * 2.0 - 1.0;
    }

    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            double acc = 0.0;
            for (int64_t k = 0; k < rank; k++) {
                double decay = 1.0 / (double)(k + 1);
                acc += decay * u[i * rank + k] * v[j * rank + k];
            }
            /* 2% white noise, so the tail spectrum is non-degenerate and the
             * "top r" directions are distinguishable from the rest. */
            acc += 0.02 * (rng_unit() * 2.0 - 1.0);
            a[i * cols + j] = acc;
        }
    }
    free(u); free(v);
}

static double frobenius(const double *a, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) acc += a[i] * a[i];
    return sqrt(acc);
}

/* ||A - U V^T||_F, and the inner product <A, U V^T> in the same pass. */
static double reconstruct_error(const double *a,
                                const double *u, const double *v,
                                int64_t rows, int64_t cols, int64_t r,
                                double *out_correction_norm,
                                double *out_inner) {
    double err2 = 0.0, corr2 = 0.0, inner = 0.0;
    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            double c = 0.0;
            for (int64_t k = 0; k < r; k++) c += u[i * r + k] * v[j * r + k];
            double d = a[i * cols + j] - c;
            err2 += d * d;
            corr2 += c * c;
            inner += a[i * cols + j] * c;
        }
    }
    if (out_correction_norm) *out_correction_norm = sqrt(corr2);
    if (out_inner)           *out_inner = inner;
    return sqrt(err2);
}

/* Per-property tallies.
 *
 * The probe runs several matrix shapes (see run_shape) and each one checks four
 * properties, but scripts/lowrank_check.sh greps for exactly one
 * `VERDICT-<name>: PASS` line per property. So the properties are counted here
 * and reported once, at the end, rather than printed per shape. A property that
 * fails on any shape fails overall — which is the point: the dout < din branch
 * is a separate code path and must be held to the same standard. */
enum { P_ORTHONORMAL, P_RESIDUAL, P_FROBENIUS, P_RANKFLOOR, P_COUNT };
static int prop_seen[P_COUNT];
static int prop_failed[P_COUNT];

static void check_quiet_for(int prop, int ok) {
    prop_seen[prop] += 1;
    if (!ok) {
        prop_failed[prop] += 1;
        fails++;
    }
}

/* Print one verdict line for a property, FAILing if any shape failed it or if
 * it was never exercised at all (an unrun check must not read as a pass). */
static void verdict(const char *name, int prop, const char *detail) {
    int ok = prop_seen[prop] > 0 && prop_failed[prop] == 0;
    printf("%s: %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) {
        if (prop_seen[prop] == 0) printf("    never exercised\n");
        else printf("    %s (%d of %d shapes)\n", detail,
                    prop_failed[prop], prop_seen[prop]);
    }
}

/* Run every assertion against one matrix shape. Called twice: once with
 * DOUT > DIN (the G = A^T A branch) and once with DOUT < DIN (the G = A A^T
 * branch), because they are separate code paths in `lowrank_fit` and only one
 * of them was covered when this probe was first written.
 *
 * Verdict lines are emitted per case and aggregated by the caller, so the shell
 * contract — exactly one PASS/FAIL line per property — is preserved. */
static void run_shape(const char *label, int64_t DOUT, int64_t DIN, int64_t R) {
    printf("\n=== %s: %lld x %lld, rank %lld ===\n",
           label, (long long)DOUT, (long long)DIN, (long long)R);

    double *a = (double *)calloc((size_t)(DOUT * DIN), sizeof(double));
    double *u = (double *)calloc((size_t)(DOUT * R),   sizeof(double));
    double *v = (double *)calloc((size_t)(DIN  * R),   sizeof(double));
    if (!a || !u || !v) { printf("out of memory\n"); free(a); free(u); free(v); return; }

    make_residual(a, DOUT, DIN);
    double norm_a = frobenius(a, DOUT * DIN);

    if (lowrank_fit(a, DOUT, DIN, R, u, v) != 0) {
        printf("    lowrank_fit returned an error\n");
        fails++;
        free(a); free(u); free(v);
        return;
    }

    /* ── 1. One factor must be orthonormal ─────────────────────────────────
     * Which one depends on the branch, and getting this wrong is a mistake this
     * probe actually made: the first version checked V in both cases and
     * reported the dout < din branch as broken when it was fine.
     *
     *   DOUT >= DIN:  G = A^T A, Q = top-r RIGHT singular vectors, V = Q, so V
     *                 is orthonormal and ||U column k|| is sigma_k.
     *
     *   DOUT <  DIN:  G = A A^T, Q = top-r LEFT singular vectors, U = Q, so U is
     *                 orthonormal and ||V column k|| is sigma_k.
     *
     * Either way exactly one factor holds orthonormal directions. A strided
     * misread destroys that for whichever one it touches. */
    const double *q      = (DOUT >= DIN) ? v : u;
    const int64_t q_cols = (DOUT >= DIN) ? DIN : DOUT;
    const char   *q_name = (DOUT >= DIN) ? "V" : "U";

    printf("  %s column norms (must be 1.0):", q_name);
    double worst = 0.0;
    for (int64_t k = 0; k < R; k++) {
        double acc = 0.0;
        for (int64_t j = 0; j < q_cols; j++) acc += q[j * R + k] * q[j * R + k];
        double n = sqrt(acc);
        printf(" %.4f", n);
        if (fabs(n - 1.0) > worst) worst = fabs(n - 1.0);
    }
    printf("\n");

    double worst_dot = 0.0;
    for (int64_t a1 = 0; a1 < R; a1++) {
        for (int64_t b1 = a1 + 1; b1 < R; b1++) {
            double acc = 0.0;
            for (int64_t j = 0; j < q_cols; j++) acc += q[j * R + a1] * q[j * R + b1];
            if (fabs(acc) > worst_dot) worst_dot = fabs(acc);
        }
    }
    printf("  %s norm error %.3e, worst off-diagonal dot %.3e\n",
           q_name, worst, worst_dot);
    check_quiet_for(P_ORTHONORMAL, worst < 1e-3 && worst_dot < 1e-2);

    /* ── 2. The correction must lie along A ────────────────────────────────
     * U V^T is an orthogonal projection of A, so
     *     cos(A, U V^T) == ||UV^T|| / ||A||
     * exactly. Near zero means the factors describe a different matrix. */
    double corr_norm = 0.0, inner = 0.0;
    double err_r = reconstruct_error(a, u, v, DOUT, DIN, R, &corr_norm, &inner);
    double cos_measured = (norm_a > 0.0 && corr_norm > 0.0)
                        ? inner / (norm_a * corr_norm) : 0.0;
    double cos_expected = (norm_a > 0.0) ? corr_norm / norm_a : 0.0;
    printf("  ||A|| %.6f  ||U V^T|| %.6f  ||A - U V^T|| %.6f\n",
           norm_a, corr_norm, err_r);
    printf("  cos(A, U V^T) measured %.6f, expected %.6f\n",
           cos_measured, cos_expected);
    check_quiet_for(P_RESIDUAL, fabs(cos_measured - cos_expected) < 1e-3);

    /* ── 3. Frobenius error must drop ───────────────────────────────────────
     * A truncated SVD is the optimal rank-r approximation, so it cannot be
     * worse than doing nothing. */
    printf("  Frobenius: rank 0 %.6f -> rank %lld %.6f\n",
           norm_a, (long long)R, err_r);
    check_quiet_for(P_FROBENIUS, err_r < norm_a * 0.999);

    /* ── 4. Monotonicity in rank ───────────────────────────────────────────
     * Rank r must never be worse than rank r-1. Before the fix this inverted:
     * rank 32 was worse than rank 0. A ladder makes an indexing error visible
     * instead of leaving "some error value that looks fine". */
    printf("  rank ladder (must be non-increasing):\n");
    double prev = norm_a;
    int mono = 1;
    for (int64_t r = 1; r <= R; r++) {
        double *ur = (double *)calloc((size_t)(DOUT * r), sizeof(double));
        double *vr = (double *)calloc((size_t)(DIN  * r), sizeof(double));
        if (!ur || !vr) { free(ur); free(vr); mono = 0; break; }
        double e = 0.0;
        if (lowrank_fit(a, DOUT, DIN, r, ur, vr) != 0) {
            printf("    rank %lld: fit failed\n", (long long)r);
            mono = 0;
        } else {
            e = reconstruct_error(a, ur, vr, DOUT, DIN, r, NULL, NULL);
            printf("    rank %lld: %.6f%s\n", (long long)r, e,
                   e > prev + 1e-6 ? "   <-- WORSE than the rank below" : "");
            if (e > prev + 1e-6) mono = 0;
        }
        prev = e > 0.0 ? e : prev;
        free(ur); free(vr);
    }
    check_quiet_for(P_RANKFLOOR, mono);

    free(a); free(u); free(v);
}

int main(void) {
    /* `lowrank_fit` reads `g_mlx_cpu_stream` directly rather than taking a
     * stream, so the process-wide init has to have run. Its real caller,
     * `ionic_mlx_quantize_awq_lowrank`, calls `ionic_mlx_init()` first; the
     * probe has to do the same. Safe here because the probe is only built with
     * -DIONIC_HAVE_MLX (scripts/lowrank_check.sh skips otherwise).
     * qsbprobe.c avoids it for the opposite reason: that probe is also built
     * against the stub. */
    ionic_mlx_init();

    /* Both branches of the `dout >= din` test in `lowrank_fit`, in that order.
     * The second is not padding: it is a different Gram matrix, a different
     * factor assignment, and a different thing that can be read out of a
     * strided view by mistake. */
    run_shape("dout > din (G = A^T A)", 96, 40, 6);
    run_shape("dout < din (G = A A^T)", 24, 80, 5);
    run_shape("dout = din (square)",    40, 40, 6);

    /* One verdict line per property, aggregated over every shape. The shell
     * gate greps for `VERDICT-<name>: PASS`, so there is exactly one of each.
     * A property that failed on any shape reports FAIL here. */
    verdict("VERDICT-ORTHONORMAL", P_ORTHONORMAL,
            "the returned singular vectors are not orthonormal: the eigenvector "
            "slice was read in storage order instead of logical order.");
    verdict("VERDICT-RESIDUAL", P_RESIDUAL,
            "the correction is not an orthogonal projection of the input "
            "matrix, so it was computed from the wrong numbers.");
    verdict("VERDICT-FROBENIUS", P_FROBENIUS,
            "the rank-r fit did not reduce the Frobenius error at all.");
    verdict("VERDICT-RANKFLOOR", P_RANKFLOOR,
            "a higher rank produced a worse approximation, which a correct "
            "truncated SVD cannot do.");

    printf("\n%s\n", fails == 0 ? "ALL CHECKS PASSED" : "CHECKS FAILED");
    return fails == 0 ? 0 : 1;
}

#else  /* !IONIC_MLX_ACTIVE */

/* Parsed but not usable without the backend. Reporting it at runtime rather
 * than with #error keeps the file valid under a plain syntax check, so an
 * editor sees no phantom "undeclared function" for code that is simply compiled
 * out. */
#include <stdio.h>

int main(void) {
    printf("lowrankprobe: the MLX backend is not compiled in.\n"
           "              Rebuild with -DIONIC_HAVE_MLX, or use\n"
           "              scripts/lowrank_check.sh, which locates mlx-c and\n"
           "              skips when it is absent.\n");
    return 1;
}

#endif /* IONIC_MLX_ACTIVE */
