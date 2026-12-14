#!/usr/bin/env bash
# A sparse mixture-of-experts block must produce the same logits as an independent
# numpy reference, and route every token to the same set of experts.
#
# ── What this gate is for ─────────────────────────────────────────────────────
#
# The dense gates (`tiny_gpt`, `qwen_shape`) check attention and the SwiGLU FFN.
# Neither exercises routing, and a router has a failure mode they cannot see: it
# can pick the *wrong experts* and still produce plausible numbers, because a
# mixture of four experts times two is a weighted average either way. So a
# logit-only comparison is not enough here.
#
# Two checks, and both are necessary:
#
#   1. LOGITS — every logit of the last prompt position, against numpy.
#   2. ROUTING — the expert ids each token chose, sorted within each row.
#
# The fixture's inputs are chosen so different tokens route to different experts
# ({0,3} {2,1} {0,3} {2,1} {0,2}). That is what makes check 2 bite: a router that
# collapsed to always picking the same pair would pass check 1 on a fixture whose
# experts were similar and fail check 2 regardless.
#
# ── Why the routing rows are sorted here and not in the library ───────────────
#
# `mlx_argpartition` is a *partial* sort: it promises the top-k are in the last k
# slots and promises nothing about their order. Measured, it returned `[2,3]`
# where numpy's descending argsort gives `[3,2]` — the same set. The library
# therefore treats a row as a set (the scatter-add is a sum, so order cannot
# matter), and this script sorts before comparing. Making the library sort would
# add a pass over every token to produce an order nothing consumes, and would
# hide the fact that the order is unspecified.
#
# ── Why the fixture is generated rather than committed ───────────────────────
#
# It is. `testdata/moe_shape/` holds the outputs, and `scripts/gen_moe_shape.py`
# regenerates them deterministically. The comparison lives here rather than in the
# example because Ionic has no multi-character string split, and reimplementing
# one to parse the reference would add a second thing that could be wrong.
#
# Needs a real MLX backend; skips loudly without one.

set -uo pipefail

cd "$(dirname "$0")/.."

if [ ! -f /opt/homebrew/include/mlx/c/mlx.h ] \
   && [ ! -f "${IONIC_MLX_INCLUDE:-/nonexistent}/mlx/c/mlx.h" ]; then
    cat <<'EOF'
==> SKIP: mlx-c headers not found
    scripts/moe_shape_check.sh needs a real MLX backend: the forward pass
    allocates real tensors on the GPU.
    Install it with `brew install mlx-c`, or set IONIC_MLX_INCLUDE.

    Not passing without one: mlx_available() returns 0 and the example prints
    SKIP, which is not the same thing as agreeing.
EOF
    exit 0
fi

FIX="testdata/moe_shape"
TOL=1e-3          # logits: f32 path against an f64 reference
WTOL=1e-3         # renormalised routing weights

for f in "$FIX/weights.safetensors" "$FIX/expected.txt" examples/moe_shape.ionic; do
    if [ ! -f "$f" ]; then
        echo "==> FAIL: missing $f (run python3 scripts/gen_moe_shape.py)"
        exit 1
    fi
done

echo "==> Compiling examples/moe_shape.ionic"
if ! ./ionic_new examples/moe_shape.ionic -o /tmp/moe_shape \
        >/tmp/moe_shape_build.log 2>&1; then
    echo "    FAIL: example did not compile"
    sed 's/^/    /' /tmp/moe_shape_build.log | head -30
    exit 1
fi

echo "==> Running"
/tmp/moe_shape > /tmp/moe_shape.out 2>/tmp/moe_shape.err
RC=$?
if [ $RC -ne 0 ]; then
    echo "    FAIL: example exited $RC"
    echo "    --- stderr ---"
    sed 's/^/    /' /tmp/moe_shape.err | head -10
    echo "    --- stdout ---"
    sed 's/^/    /' /tmp/moe_shape.out | head -10
    exit 1
fi

if grep -q '^SKIP' /tmp/moe_shape.out; then
    echo "    FAIL: no MLX backend at run time (the example printed SKIP)"
    exit 1
fi

# ── Expected values, read out of expected.txt ────────────────────────────────
#
# The file is comment-delimited blocks: logits first, then the chosen ids, then
# the weights. awk tracks which block it is in rather than assuming a line count,
# so adding a field to the fixture cannot silently shift the comparison.
awk '
    /^# logits/            { blk = "logits";   next }
    /^# chosen expert ids/ { blk = "ids";      next }
    /^# renormalised/      { blk = "weights";  next }
    blk != "" && NF > 0    { print blk, $0 }
' "$FIX/expected.txt" > /tmp/moe_ref.txt

# The example emits `TAG value` on every line, so the tag is already the block
# label and the comparison file is the program's own output. Lowercased to match
# the reference file's blocks, which expected.txt spells in prose.
awk '
    $1 == "LOGITS"  { print "logits "  $2; next }
    $1 == "IDS"     { print "ids "     $2; next }
    $1 == "WEIGHTS" { print "weights " $2; next }
' /tmp/moe_shape.out > /tmp/moe_got.txt
if [ ! -s /tmp/moe_got.txt ]; then
    echo "    FAIL: no tagged lines in the example's output"
    sed 's/^/    /' /tmp/moe_shape.out | head -10
    exit 1
fi

# Value counts, not line counts: expected.txt writes one *row* per line (two
# expert ids per token), while the example writes one value per line. Comparing
# lines would report a mismatch on files that hold exactly the same numbers.
for blk in logits ids weights; do
    n_ref=$(awk -v b="$blk" '$1 == b { n += NF - 1 } END { print n + 0 }' /tmp/moe_ref.txt)
    n_got=$(awk -v b="$blk" '$1 == b { n += NF - 1 } END { print n + 0 }' /tmp/moe_got.txt)
    if [ "$n_ref" != "$n_got" ]; then
        echo "    FAIL: $blk has $n_ref values in the reference, $n_got computed"
        # A short count almost always means the program died mid-output on a
        # runtime error, which lands on stderr while the values that did print
        # land on stdout. Show both, or the failure reads as "wrong number of
        # numbers" with no cause.
        if grep -q '^\[ionic' /tmp/moe_shape.err; then
            echo "    --- runtime diagnostics ---"
            grep '^\[ionic' /tmp/moe_shape.err | head -5 | sed 's/^/    /'
        fi
        exit 1
    fi
done

# ── Check 1: logits, elementwise ─────────────────────────────────────────────
python3 - "$TOL" <<'PY'
import sys

tol = float(sys.argv[1])

def load(path, blk):
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and p[0] == blk:
                out.extend(float(x) for x in p[1:])
    return out

ref = load('/tmp/moe_ref.txt', 'logits')
got = load('/tmp/moe_got.txt', 'logits')

worst = 0.0
worst_i = -1
for i, (r, g) in enumerate(zip(ref, got)):
    d = abs(r - g)
    if d > worst:
        worst, worst_i = d, i

print(f"    logits: {len(ref)} values, max abs error {worst:.3e}", end="")
if worst_i >= 0:
    print(f" (index {worst_i}: reference {ref[worst_i]:.6f}, got {got[worst_i]:.6f})")
else:
    print()

if worst > tol:
    print(f"    FAIL: logits disagree beyond {tol:.0e}")
    sys.exit(1)
PY
if [ $? -ne 0 ]; then exit 1; fi

# ── Check 2: routing — ids as sets, then the weights against those ids ───────
python3 - "$WTOL" <<'PY'
import sys

tol = float(sys.argv[1])
K = 2   # top_k of the fixture

def load_pairs(path):
    """Return (ids, weights) as a list of per-token rows of width K.

    Values are collected across *all* tagged lines and then chunked, rather than
    chunked per line: the example emits one value per line and expected.txt emits
    one token per line, so a per-line chunk would give the example width-1 rows.
    """
    ids, wts = [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            if p[0] == 'ids':
                ids.extend(int(x) for x in p[1:])
            elif p[0] == 'weights':
                wts.extend(float(x) for x in p[1:])
    # Rows keep their internal order, so each weight stays next to the id it was
    # computed for. The id comparison sorts separately; the weight comparison pairs
    # by id.
    idr = [ids[i:i + K] for i in range(0, len(ids), K)]
    wtr = [wts[i:i + K] for i in range(0, len(wts), K)]
    return idr, wtr

ref_ids, ref_w = load_pairs('/tmp/moe_ref.txt')
got_ids, got_w = load_pairs('/tmp/moe_got.txt')

if len(ref_ids) != len(got_ids):
    print(f"    FAIL: {len(ref_ids)} reference tokens vs {len(got_ids)} computed")
    sys.exit(1)

bad = [i for i, (r, g) in enumerate(zip(ref_ids, got_ids)) if sorted(r) != sorted(g)]
if bad:
    print(f"    FAIL: routing differs on {len(bad)} of {len(ref_ids)} tokens")
    for i in bad[:5]:
        print(f"      token {i}: reference experts {sorted(ref_ids[i])}, got {sorted(got_ids[i])}")
    sys.exit(1)
print(f"    routing: all {len(ref_ids)} tokens chose the same expert sets")

# Weights are compared *paired with their expert id*, not as a multiset.
#
# Sorting each row first would make the comparison order-independent, which sounds
# right and is not: swapping the two weights of a token leaves the multiset
# identical while attaching the larger weight to the less probable expert. That is
# a real bug — it changes the mixture — and measured, it moves the logits by 3.5.
# Keying on the id detects it without depending on the order the ids came out in,
# which is what `argpartition` declines to fix.
worst = 0.0
for i, (ri, rw, gi, gw) in enumerate(zip(ref_ids, ref_w, got_ids, got_w)):
    if len(rw) != len(gw):
        print(f"    FAIL: token {i} weight width differs ({len(rw)} vs {len(gw)})")
        sys.exit(1)
    # ref_ids/got_ids are already sorted, so pair each weight with its id and sort
    # those pairs; the id keys are equal by the check above, making the comparison a
    # straight elementwise one.
    a = sorted(zip(ri, rw))
    b = sorted(zip(gi, gw))
    assert [x for x, _ in a] == [x for x, _ in b]
    for (ia, wa), (ib, wb) in zip(a, b):
        worst = max(worst, abs(wa - wb))

print(f"    routing weights: max abs error {worst:.3e}")
if worst > tol:
    print(f"    FAIL: routing weights disagree beyond {tol:.0e}")
    sys.exit(1)
PY
if [ $? -ne 0 ]; then exit 1; fi

echo "==> PASS: logits and routing agree with the numpy reference"
