#!/usr/bin/env bash
# The low-rank correction must actually approximate the residual.
#
# ── Why an exit status cannot catch this ──────────────────────────────────────
#
# `lowrank_fit` in src/ionic_runtime_mlx.inc truncates the Gram matrix, slices
# out the top-r singular vectors, and copies them home. The slice is a STRIDED
# VIEW, and `mlx_array_data_float32` returns the underlying *storage* order, not
# the logical element order. So the copy walked the parent matrix's layout and
# returned a transposed-and-interleaved mess. Measured before the fix: the
# slice's columns had norms 0.868 / 1.108 / 1.010 instead of 1.0 / 1.0 / 1.0.
#
# The failure mode is the worst kind for a test:
#
#   - nothing errors; no MLX warning, no non-zero exit
#   - the correction is still the right *shape*, so every dimension check passes
#   - examples/fused_gemv_3bit.ionic still printed its PASS line, because that
#     gate compares the kernel against the *same* broken U and V, so both sides
#     were wrong together and agreed
#   - and the correction came out orthogonal to the thing it approximated:
#     cos(resid, U V^T) = -0.0006, so the rank-32 term added noise and the
#     weight-space Frobenius error ROSE (202.6 -> 203.3 for dq, 39.4 -> 41.4
#     scaled). A truncated SVD cannot increase the residual norm. Only a
#     misread one can.
#
# No exit code distinguishes that from correct. Only a number does, and the
# number has to be one that is wrong in a way exit codes cannot see.
#
# ── What is asserted ──────────────────────────────────────────────────────────
#
# The probe below recomputes the fit through the public API and then checks two
# properties that hold for ANY correct truncated SVD and fail for the bug:
#
#   1. ORTHONORMALITY. The returned V must have unit-norm columns. A strided
#      misread breaks this immediately (0.868, 1.108, 1.010 above) and it needs
#      no reference implementation to check.
#
#   2. PYTHAGORAS. For the optimal rank-r projection of a matrix A, the residual
#      A - U V^T is orthogonal to U V^T, so
#          ||A||^2 == ||UV^T||^2 + ||A - UV^T||^2
#      and cos(A, U V^T) == ||UV^T|| / ||A||.
#      The bug makes the correction orthogonal to *A*, i.e. cos ~ 0, which
#      violates this identity while still producing a plausible-looking error.
#
# The measured quantity is cos(residual, correction), which must be large and
# positive (it equals ||correction|| / ||residual|| for a correct fit and was
# ~0 before the fix). The probe reports the raw numbers so a failure is
# diagnosable rather than just red.
#
# ── Why it builds a C probe instead of running the Ionic example ────────────
#
# `mlx_linalg_eigh` is not exposed to Ionic (only the runtime calls it), so an
# Ionic-level test cannot reach the code under test without also reimplementing
# the SVD. scripts/lowrankprobe.c includes the runtime TU directly, so it links
# against the *actual* `lowrank_fit` and cannot drift from it — the same
# approach scripts/qsbprobe.c takes for the super-block format.
#
# Skips loudly (exit 0 with a banner) when mlx-c is absent, rather than passing a
# stub in which every case returns NULL.

set -uo pipefail

cd "$(dirname "$0")/.."

# ── Locate mlx-c headers, exactly as the compiler does ────────────────────────
MLX_INC=""
for cand in "${IONIC_MLX_INCLUDE:-}" /opt/homebrew/include /usr/local/include; do
    if [ -n "$cand" ] && [ -f "$cand/mlx/c/mlx.h" ]; then MLX_INC="$cand"; break; fi
done

if [ -z "$MLX_INC" ]; then
    cat <<'EOF'
==> SKIP: mlx-c headers not found
    scripts/lowrank_check.sh needs a real MLX backend to exercise lowrank_fit.
    Install it with `brew install mlx-c`, or point IONIC_MLX_INCLUDE at a prefix
    containing mlx/c/mlx.h.

    Not passing against a stub: without a backend every call returns NULL and
    the assertions below would be vacuous.
EOF
    exit 0
fi

MLX_LIB="${IONIC_MLX_LIB:-}"
if [ -z "$MLX_LIB" ]; then
    for cand in /opt/homebrew/lib /usr/local/lib; do
        if [ -f "$cand/libmlxc.dylib" ] || [ -f "$cand/libmlxc.so" ]; then
            MLX_LIB="$cand"; break
        fi
    done
fi

echo "==> Compiling the low-rank fit probe against the runtime"
if ! clang -O1 -g -fsanitize=address,undefined \
        -I"$MLX_INC" -Isrc \
        -DIONIC_HAVE_MLX \
        -o /tmp/lowrank_probe scripts/lowrankprobe.c \
        -L"$MLX_LIB" -lmlxc 2>/tmp/lowrank_probe_build.log; then
    echo "    FAIL: probe did not compile"
    sed 's/^/    /' /tmp/lowrank_probe_build.log | head -30
    exit 1
fi

echo "==> Running"
OUT="$(/tmp/lowrank_probe 2>&1)"
RC=$?
echo "$OUT" | sed 's/^/    /'

if [ $RC -ne 0 ]; then
    echo "    FAIL: probe exited $RC"
    exit 1
fi

# The probe prints one machine-readable verdict per property. Asserting on those
# rather than on the human text keeps the check honest if the prose changes.
if ! echo "$OUT" | grep -q '^VERDICT-ORTHONORMAL: PASS$'; then
    echo "    FAIL: the returned singular vectors are not orthonormal."
    echo "          This is the strided-view misread: mlx_array_data_* returns"
    echo "          storage order, so a slice of eigh's output must be"
    echo "          materialised with mlx_contiguous before it is copied."
    exit 1
fi

if ! echo "$OUT" | grep -q '^VERDICT-RESIDUAL: PASS$'; then
    echo "    FAIL: the correction is not correlated with the residual it should"
    echo "          approximate. cos(resid, U V^T) should be positive and close to"
    echo "          ||UV^T|| / ||resid||; near zero means the SVD was read wrong."
    exit 1
fi

if ! echo "$OUT" | grep -q '^VERDICT-FROBENIUS: PASS$'; then
    echo "    FAIL: adding the correction did not reduce the Frobenius error."
    echo "          A correct truncated SVD cannot do that, at any rank."
    exit 1
fi

# The end-to-end example must still print the numbers this depends on, so the
# gate above cannot silently stop describing the shipped program.
echo "==> Checking examples/fused_gemv_3bit.ionic still reports the correction"
if ! ./ionic_new examples/fused_gemv_3bit.ionic -o /tmp/fgemv3_lr \
        >/tmp/lowrank_ex_build.log 2>&1; then
    echo "    FAIL: examples/fused_gemv_3bit.ionic did not compile"
    sed 's/^/    /' /tmp/lowrank_ex_build.log | head -20
    exit 1
fi
EX="$(/tmp/fgemv3_lr 2>&1)"
if ! echo "$EX" | grep -q 'low-rank correction: codes only'; then
    echo "    FAIL: the example no longer prints the low-rank comparison."
    echo "          The header claims the correction is measured; keep it measured."
    exit 1
fi

echo ""
echo "    PASS: the low-rank fit is orthonormal, correlated with its residual,"
echo "          and reduces the error it exists to reduce."
