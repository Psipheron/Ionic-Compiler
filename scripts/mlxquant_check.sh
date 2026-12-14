#!/usr/bin/env bash
# The five MLX-native quantisation builtins must be wired to the real functions.
#
# ── What this gate exists for ─────────────────────────────────────────────────
#
# `quantize`, `dequantize`, `quantized_matmul`, `gather_mm` and `gather_qmm` are
# thin wrappers over mlx-c. Thin wrappers fail in ways an exit status cannot see:
#
#   - an argument passed in the wrong position still compiles and still returns
#     a correctly-shaped array, just of the wrong quantity;
#   - `transpose = 0` where the layout expects 1 computes a different product
#     without complaint;
#   - a dropped `sorted_indices` parameter shifts every later argument along by
#     one, and the C compiler is happy because the types happen to line up.
#
# None of those throw. All of them return the right shape. So the only thing that
# catches them is comparing *numbers* against an independently computed answer.
#
# ── What is asserted ──────────────────────────────────────────────────────────
#
#   VERDICT-ROUNDTRIP   quantise -> dequantise returns the input to within the
#                       quantiser's own resolution, at 2, 4 and 8 bits. The
#                       tolerance is derived per group from that group's actual
#                       value range (one step of (max-min)/(2^bits - 1)), not a
#                       constant, because a fixed number was wrong by 20x here:
#                       this matrix spans +/-1.6, so a 2-bit step is ~1.07.
#
#   VERDICT-QMM         `quantized_matmul` agrees with quantise-then-dequantise-
#                       then-`matmul`, relative to 1e-3. Two independent paths
#                       to the same product; a transposed or misplaced argument
#                       makes them disagree immediately.
#
#   VERDICT-GATHER      `gather_mm` routes each token to the expert its index
#                       names. `x` is [T, 1, K] because gather_mm routes over the
#                       dimensions *before* the last two — a 2-D `x` has no batch
#                       axis and every token silently multiplies one expert.
#
# ── Why a C probe ─────────────────────────────────────────────────────────────
#
# scripts/mlxquantprobe.c includes the runtime TU directly (like qsbprobe.c and
# lowrankprobe.c), so it links against the shipped wrappers and cannot drift from
# the code it checks. An Ionic-level test could not tell a swapped argument from
# a correct call without reimplementing the reference.
#
# Skips loudly (exit 0 with a banner) when mlx-c is absent, rather than passing
# vacuously against a stub in which every call returns NULL.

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
    scripts/mlxquant_check.sh needs a real MLX backend to exercise the
    quantisation wrappers. Install it with `brew install mlx-c`, or point
    IONIC_MLX_INCLUDE at a prefix containing mlx/c/mlx.h.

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

echo "==> Compiling the quantisation probe against the runtime"
if ! clang -O1 -g -fsanitize=address,undefined \
        -I"$MLX_INC" -Isrc \
        -DIONIC_HAVE_MLX \
        -o /tmp/mlxquant_probe scripts/mlxquantprobe.c \
        -L"$MLX_LIB" -lmlxc 2>/tmp/mlxquant_probe_build.log; then
    echo "    FAIL: probe did not compile"
    sed 's/^/    /' /tmp/mlxquant_probe_build.log | head -30
    exit 1
fi

echo "==> Running"
OUT="$(/tmp/mlxquant_probe 2>&1)"
RC=$?
echo "$OUT" | sed 's/^/    /'

if [ $RC -ne 0 ]; then
    echo "    FAIL: probe exited $RC"
    exit 1
fi

# Assert on the machine-readable verdict, not the prose, so the check survives
# rewording of the messages above it.
if ! echo "$OUT" | grep -q '^VERDICT-QUANT: PASS$'; then
    echo "    FAIL: the quantisation probe did not pass."
    echo "          A round-trip error larger than one quantisation step means the"
    echo "          encoder and decoder disagree about the layout. A qmm/dense"
    echo "          mismatch means an argument is in the wrong position. Both."
    echo "          compile cleanly and return correctly-shaped arrays."
    exit 1
fi

echo ""
echo "    PASS: quantise round-trips within a step at 2/4/8 bits, the fused"
echo "          quantised matmul matches its unfused equivalent, and gather_mm"
echo "          routes each token to the expert its index names."
