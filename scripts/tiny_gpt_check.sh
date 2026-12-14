#!/bin/sh
# End-to-end transformer gate: does a real forward pass compute what an
# independent implementation says it should?
#
# What this covers that nothing else does
# ---------------------------------------
# Every other gate checks a *primitive*: `rc_check.sh` the string counts,
# `arr_rc_check.sh` the array counts, `qsb_check.sh` the 3-bit packer, and
# `examples_check.sh` only that the examples compile and exit with the right
# status. None of them would notice if `mlx_sdpa` were fed its operands in the
# wrong order, or if RoPE used the half-split layout when the reference uses the
# interleaved one, or if the head/timestep axes were transposed. Those are all
# wrong answers that compile, link, and exit 0.
#
# So this gate compares *numbers*. scripts/gen_tiny_gpt.py implements a
# decoder-only transformer in numpy — independently of lib/nn.ionic, from the
# same equations — and writes three files into testdata/tiny_gpt/:
#
#     weights.safetensors   2 layers, 2 heads, d=16, vocab=32, tied LM head
#     config.json           hyper-parameters
#     expected.txt          the 32 logits at the last prompt position, and the
#                           greedy continuation
#
# examples/tiny_gpt.ionic runs the Ionic implementation over the same weights
# and prints the generated token ids. This script runs both and asserts:
#
#   1. the generated sequence matches expected.txt exactly (greedy decode is
#      deterministic, so an exact match is the right bar)
#   2. every one of the 32 logits agrees within TOL
#
# The logit comparison is the real assertion. Greedy decode of untrained
# weights collapses to one token — 13 is a fixed point of this particular
# random matrix — so a broken forward pass that happened to pick the same token
# would still produce a matching *sequence*. The logit vector would not match,
# which is why both are checked and why the tolerance is tight rather than
# "same argmax".
#
# Why 1e-4 and not smaller
# ------------------------
# MLX computes the forward pass in float32; the numpy reference computes in
# float64 and the fixture stores float64. The gap is therefore the accumulated
# float32 rounding of 2 blocks, not a difference in the equations. Measured on
# this machine: 5e-6 maximum absolute difference across all 32 logits. The
# tolerance is set an order of magnitude above that so a different BLAS or
# vector width does not fail the gate, while a genuine axis/layout error — which
# shifts logits by O(1) — cannot slip through.
#
# Usage:
#   scripts/tiny_gpt_check.sh            # regenerate nothing, just compare
#   scripts/tiny_gpt_check.sh --regen    # rebuild the fixture first
#
# Requires mlx-c (the forward pass is MLX-only). Skips, loudly, without it.

set -eu

cd "$(dirname "$0")/.."

TOL=1e-4
FIX=testdata/tiny_gpt

MLX_PREFIX="${MLX_PREFIX:-/opt/homebrew}"
if [ ! -f "$MLX_PREFIX/include/mlx/c/mlx.h" ] && [ ! -f /usr/local/include/mlx/c/mlx.h ]; then
    echo "SKIP: mlx-c headers not found; the transformer forward pass is UNVERIFIED."
    echo "      install mlx-c (brew install mlx-c) to enable this gate."
    exit 0
fi

if [ "${1:-}" = "--regen" ]; then
    echo "==> Regenerating $FIX"
    python3 scripts/gen_tiny_gpt.py
fi

for f in "$FIX/weights.safetensors" "$FIX/expected.txt" examples/tiny_gpt.ionic; do
    if [ ! -f "$f" ]; then
        echo "tiny_gpt_check: missing $f (run with --regen, or check the tree)" >&2
        exit 2
    fi
done

echo "==> Building examples/tiny_gpt.ionic"
BIN="${TMPDIR:-/tmp}/ionic_tiny_gpt"
if ! ./ionic_new examples/tiny_gpt.ionic -o "$BIN" >/dev/null 2>&1; then
    echo "    ✗ FAIL: examples/tiny_gpt.ionic did not build"
    exit 1
fi

echo "==> Running the forward pass"
GOT="$("$BIN" 2>/dev/null | grep '^generated:')"
WANT="$(grep '^generated ' "$FIX/expected.txt" | sed 's/^generated /generated: /')"

if [ "$GOT" != "$WANT" ]; then
    echo "    ✗ FAIL: greedy decode disagrees with the reference"
    echo "      got:  $GOT"
    echo "      want: $WANT"
    exit 1
fi
echo "    ✓ greedy decode matches ($GOT)"

# The logit vector. examples/tiny_gpt.ionic prints only the token ids, so the
# numbers come from a second, throwaway program that imports the same module
# and dumps the last prompt position's logits. Keeping it here rather than in
# the example means the example stays readable and this gate owns its own
# instrument.
echo "==> Checking all 32 logits against the numpy reference"
DUMP="${TMPDIR:-/tmp}/ionic_tiny_gpt_logits.ionic"
cat > "$DUMP" <<'IONIC'
import "../lib/nn.ionic";
fn main() -> int64 {
    let w = mlx_load_safetensors("testdata/tiny_gpt/weights.safetensors");
    let cfg = NnConfig {
        n_layer: 2, n_head: 2, n_embd: 16, n_ff: 64,
        vocab: 32, eps: 0.00001, rope_base: 10000.0,
        n_kv_head: 0, head_dim: 0, tie_embeddings: 1, rope_traditional: 1,
    };
    let m = nn_load(w, cfg);
    let caches = nn_kv_init(cfg);
    let prompt: [int64] = [1, 5, 9, 14];
    let row = nn_last_logits(nn_forward(m, caches, prompt, 0), len(prompt));
    mut i = 0;
    while (i < len(row)) { println(float64_to_str(row[i])); i = i + 1; }
    return 0;
}
IONIC

# The dump program lives in the repo root's sibling namespace, so it is
# compiled from examples/ where `../lib/nn.ionic` resolves the same way.
cp "$DUMP" examples/_tiny_gpt_logits.ionic
trap 'rm -f examples/_tiny_gpt_logits.ionic' EXIT INT TERM
if ! ./ionic_new examples/_tiny_gpt_logits.ionic -o "$BIN.logits" >/dev/null 2>&1; then
    echo "    ✗ FAIL: logit dump did not build"
    exit 1
fi

"$BIN.logits" 2>/dev/null > /tmp/ionic_tiny_gpt_got.txt
# expected.txt carries `logits_step0 32` then one float per line.
awk '/^logits_step0/{n=$2; for(i=0;i<n;i++){ getline; print }}' \
    "$FIX/expected.txt" > /tmp/ionic_tiny_gpt_want.txt

python3 - "$TOL" <<'PY'
import sys
tol = float(sys.argv[1])
got  = [float(x) for x in open('/tmp/ionic_tiny_gpt_got.txt')]
want = [float(x) for x in open('/tmp/ionic_tiny_gpt_want.txt')]
if len(got) != len(want) or not want:
    print(f"    x FAIL: got {len(got)} logits, reference has {len(want)}")
    sys.exit(1)
errs = [(abs(g - w), i) for i, (g, w) in enumerate(zip(got, want))]
worst, idx = max(errs)
if worst > tol:
    print(f"    x FAIL: logits disagree by {worst:.3g} at index {idx} (tolerance {tol:g})")
    print(f"            got {got[idx]!r}, reference {want[idx]!r}")
    print( "            every equation has to match: RoPE layout, head/timestep")
    print( "            axes, causal alignment, and the LM-head transpose.")
    sys.exit(1)
print(f"    PASS: {len(got)} logits agree to {worst:.3g} (tolerance {tol:g})")
PY

exit 0
