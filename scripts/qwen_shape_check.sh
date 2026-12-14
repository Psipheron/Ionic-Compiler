#!/usr/bin/env bash
# A Qwen-shaped checkpoint must produce the same logits as an independent numpy
# reference.
#
# ── What this gate is for ─────────────────────────────────────────────────────
#
# `lib/nn.ionic` grew up on a toy model: plain multi-head attention,
# head_dim == n_embd / n_head, a tied output head, and interleaved RoPE. Every
# one of those is a way the toy is easier than a real checkpoint, and a runner
# that handles only them looks correct while being wrong on every modern model.
#
# This gate pins the four differences, each of which was a separate code change:
#
#   1. GROUPED-QUERY ATTENTION — 4 query heads against 2 KV heads. The k and v
#      projections are [n_kv_head*head_dim, n_embd], so a runner reshaping them
#      by n_head reads past the end of the matrix. Silent: the shapes still line
#      up enough to run.
#
#   2. head_dim != n_embd / n_head — 32 vs 24 here. Deriving it from the two is
#      right for most Llama-family checkpoints and wrong for Qwen3. Silent: the
#      arithmetic is well-formed either way.
#
#   3. UNTIED OUTPUT HEAD — a separate `lm_head`, as Qwen2.5 ships
#      (`tie_word_embeddings: false`). A runner that assumes tying produces
#      confidently wrong logits from correct hidden states.
#
#   4. HALF-SPLIT RoPE — `traditional = 0` in MLX's naming, where the toy uses
#      the interleaved form. Hardcoding either one passes one fixture and fails
#      the other, which is exactly why two fixtures exist.
#
# All four failure modes share a property: nothing throws. The tensors have the
# right shape and the numbers are plausible. Only a numeric comparison catches
# them, so this compares every logit of the first step, not just the argmax —
# and also the greedy continuation, because a sequence check alone can pass with
# a transposed attention layout.
#
# ── Why the fixture is generated rather than committed ────────────────────────
#
# It is. `testdata/qwen_shape/` holds the checkpoint, config and reference;
# `scripts/gen_qwen_shape.py` regenerates them deterministically. The comparison
# lives here rather than in the example because Ionic has no multi-character
# string split, and reimplementing one to parse the reference would add a second
# thing that could be wrong.
#
# Needs a real MLX backend; skips loudly without one.

set -uo pipefail

cd "$(dirname "$0")/.."

if [ ! -f /opt/homebrew/include/mlx/c/mlx.h ] \
   && [ ! -f "${IONIC_MLX_INCLUDE:-/nonexistent}/mlx/c/mlx.h" ]; then
    cat <<'EOF'
==> SKIP: mlx-c headers not found
    scripts/qwen_shape_check.sh needs a real MLX backend: the forward pass
    allocates real tensors on the GPU.
    Install it with `brew install mlx-c`, or set IONIC_MLX_INCLUDE.

    Not passing without one: mlx_available() returns 0 and the example prints
    SKIP, which is not the same thing as agreeing.
EOF
    exit 0
fi

FIX="testdata/qwen_shape"
TOL=0.0001

for f in "$FIX/weights.safetensors" "$FIX/expected.txt" examples/qwen_shape.ionic; do
    if [ ! -f "$f" ]; then
        echo "==> FAIL: missing $f (run python3 scripts/gen_qwen_shape.py)"
        exit 1
    fi
done

echo "==> Compiling examples/qwen_shape.ionic"
if ! ./ionic_new examples/qwen_shape.ionic -o /tmp/qwen_shape \
        >/tmp/qwen_shape_build.log 2>&1; then
    echo "    FAIL: example did not compile"
    sed 's/^/    /' /tmp/qwen_shape_build.log | head -30
    exit 1
fi

echo "==> Running"
/tmp/qwen_shape > /tmp/qwen_shape.out 2>/tmp/qwen_shape.err
RC=$?
if [ $RC -ne 0 ]; then
    echo "    FAIL: example exited $RC"
    # Show both streams: a shape mismatch reports on stderr while the program's
    # own partial output goes to stdout, and which one explains the failure
    # depends on the bug. A bare exit code is not actionable.
    echo "    --- stderr ---"
    sed 's/^/    /' /tmp/qwen_shape.err | head -10
    echo "    --- stdout ---"
    sed 's/^/    /' /tmp/qwen_shape.out | head -10
    exit 1
fi

if grep -q '^SKIP' /tmp/qwen_shape.out; then
    echo "    FAIL: the example reported SKIP; this gate requires a backend"
    sed 's/^/    /' /tmp/qwen_shape.out
    exit 1
fi

# ── 1. the greedy continuation ───────────────────────────────────────────────
#
# Checked, but NOT allowed to short-circuit the logit comparison below. The token
# sequence is the weak signal: untrained weights collapse onto a few tokens, so a
# wrong attention layout can still emit the same ids. The logits are what
# identifies the defect, so both run and both are reported.
FAIL=0
GOT_IDS="$(grep '^generated:' /tmp/qwen_shape.out || true)"
WANT_IDS="$(grep '^generated ' "$FIX/expected.txt" | sed 's/^generated /generated: /')"
echo "    got  $GOT_IDS"
echo "    want $WANT_IDS"
if [ "$GOT_IDS" != "$WANT_IDS" ]; then
    echo "    x token sequence diverged (weak signal; see the logits below)"
    FAIL=1
fi

# ── 2. every logit of the first step ──────────────────────────────────────────
awk '/^LOGITS$/{f=1; next} f&&NF{print}' /tmp/qwen_shape.out > /tmp/qwen_got.txt
awk '/^logits_step0/{n=$2; for(i=0;i<n;i++){ getline; print }}' \
    "$FIX/expected.txt" > /tmp/qwen_want.txt

python3 - "$TOL" <<'PY'
import sys
tol = float(sys.argv[1])
got  = [float(x) for x in open('/tmp/qwen_got.txt')]
want = [float(x) for x in open('/tmp/qwen_want.txt')]
if len(got) != len(want) or not want:
    print(f"    x FAIL: got {len(got)} logits, reference has {len(want)}")
    sys.exit(1)
errs = [(abs(g - w), i) for i, (g, w) in enumerate(zip(got, want))]
worst, idx = max(errs)
if worst > tol:
    print(f"    x FAIL: logits disagree by {worst:.3g} at index {idx} (tolerance {tol:g})")
    print(f"            got {got[idx]!r}, reference {want[idx]!r}")
    print( "          All four Qwen-shape features are candidates: GQA head split,")
    print( "          head_dim, untied lm_head, half-split RoPE. Check them in that")
    print( "          order — the RoPE one is the only one that is a single flag.")
    sys.exit(1)
print(f"    ✓ {len(want)} logits agree to {worst:.1e} (tolerance {tol:g})")
PY
PYRC=$?
if [ $PYRC -ne 0 ]; then
    FAIL=1
fi

if [ "$FAIL" -ne 0 ]; then
    echo ""
    echo "    FAIL: the Qwen-shaped model does not reproduce its reference."
    exit 1
fi

echo ""
echo "    PASS: grouped-query attention, a head_dim that is not n_embd/n_head, an"
echo "          untied lm_head and half-split RoPE all reproduce the numpy"
echo "          reference — on every logit, not just the argmax."
