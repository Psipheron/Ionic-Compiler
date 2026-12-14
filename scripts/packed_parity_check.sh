#!/usr/bin/env bash
# The packed-weight forward pass must compute the same function as the dense one.
#
# ── What this gate is for ─────────────────────────────────────────────────────
#
# `lib/nn.ionic` carries two forward passes: `nn_forward` over dense weights and
# `nn_forward_q` over MLX-packed ones. Until `nn_forward_q` existed, every
# quantisation builtin in this repo was gated but *unused* — `nn_linear` did a
# dense matmul, so a checkpoint's 4-bit weights were expanded to 16 and thrown
# away on every decode step. Wiring the packed path in is what makes the
# quantisation work reachable from a model, and this gate is what keeps it wired.
#
# A packing bug is silent. It returns a correctly-shaped tensor of plausible
# numbers. `examples/packed_parity.ionic` therefore compares the two forward
# passes' logits at 4 and 8 bits and asserts two different things:
#
#   * an absolute bound at 8 bits, where the true figure is ~1%, and
#   * that 4-bit is much worse than 8-bit (measured 10-19x).
#
# The second is the one that catches wiring. Quantisation error falls steeply
# with precision; a mis-plumbed projection does not. Verified by swapping the
# scales and biases in `nn_linear_q`: the ratio collapsed to 1.16x and the gate
# failed, which is exactly the signal it exists to produce.
#
# ── Why this runs an Ionic example rather than a C probe ─────────────────────
#
# The other MLX gates (qsb, lowrank, mlxquant) include the runtime TU and test a
# primitive. The bug this gate guards is one level up — in `lib/nn.ionic`, which
# is Ionic source. A C probe cannot see it. So this compiles the example with the
# real compiler and reads its verdict.
#
# Needs a real MLX backend; skips loudly without one.

set -uo pipefail

cd "$(dirname "$0")/.."

if [ ! -f /opt/homebrew/include/mlx/c/mlx.h ] \
   && [ ! -f "${IONIC_MLX_INCLUDE:-/nonexistent}/mlx/c/mlx.h" ]; then
    cat <<'EOF'
==> SKIP: mlx-c headers not found
    scripts/packed_parity_check.sh needs a real MLX backend: the dense and
    packed forward passes both allocate real tensors on the GPU.
    Install it with `brew install mlx-c`, or set IONIC_MLX_INCLUDE.

    Not passing without one: `mlx_available()` returns 0 and the example would
    print SKIP, which is not the same thing as agreeing.
EOF
    exit 0
fi

echo "==> Compiling examples/packed_parity.ionic"
if ! ./ionic_new examples/packed_parity.ionic -o /tmp/packed_parity \
        >/tmp/packed_parity_build.log 2>&1; then
    echo "    FAIL: example did not compile"
    sed 's/^/    /' /tmp/packed_parity_build.log | head -30
    exit 1
fi

echo "==> Running"
OUT="$(/tmp/packed_parity 2>&1)"
RC=$?
echo "$OUT" | sed 's/^/    /'

if [ $RC -ne 0 ]; then
    echo "    FAIL: example exited $RC"
    exit 1
fi

if echo "$OUT" | grep -q '^SKIP'; then
    echo "    FAIL: the example reported SKIP; this gate requires a backend"
    exit 1
fi

if ! echo "$OUT" | grep -q '^VERDICT-PACKED-PARITY: PASS$'; then
    echo "    FAIL: the packed forward pass does not agree with the dense one."
    echo "          A large 8-bit error, or a 4-bit/8-bit ratio near 1, means the"
    echo "          packed weights are being read wrong — not that quantisation is"
    echo "          noisy. Check the argument order in nn_linear_q: the op takes"
    echo "          (x, w, scales, biases, transpose, group, bits, mode)."
    exit 1
fi

echo ""
echo "    PASS: the packed forward pass matches the dense one, and the residual"
echo "          difference scales with bit width the way quantisation does."
