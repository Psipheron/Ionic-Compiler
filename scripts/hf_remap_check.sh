#!/usr/bin/env bash
# The HF checkpoint remap must be lossless and must reject checkpoints it cannot
# represent faithfully.
#
# ── What this gate is for ─────────────────────────────────────────────────────
#
# `lib/nn.ionic` reads a flat dict (`wte`, `lm_head`, `l<i>.attn_q`, ...). A
# published checkpoint uses Hugging Face module names
# (`model.layers.0.self_attn.q_proj.weight`), so `scripts/hf_remap.py` is the step
# between "a model exists" and "the runner can load it". Nothing else in the tree
# exercised it, and a remap is exactly the kind of code that is wrong in a way
# nobody notices: a dropped key yields a null tensor that fails at the first
# matmul (loud), but a *mis-ordered* or *mis-shaped* key yields plausible garbage
# (silent).
#
# ── What is asserted ──────────────────────────────────────────────────────────
#
#   1. ROUND TRIP IS LOSSLESS. The Qwen-shaped fixture is rewritten into HF key
#      names, run through the remap, and the forward pass is compared against the
#      one over the original file. The logits must be identical, not merely close:
#      a remap moves bytes and changes no arithmetic, so any difference is a bug.
#
#   2. CONFIG TRANSLATION. `num_key_value_heads` -> `n_kv_head`,
#      `head_dim` passthrough, `tie_word_embeddings` -> `tie_embeddings`,
#      `rms_norm_eps`/`rope_theta`/`intermediate_size` carried across.
#
#   3. UNKNOWN TENSORS ARE REJECTED. A checkpoint with an `lm_head` bias or a
#      rotary table is one the runner does not implement; the remap must say so
#      rather than drop the tensor and let the runner produce wrong numbers.
#
#   4. A TIED CHECKPOINT WITH NO `lm_head` IS ACCEPTED, and a missing
#      `lm_head` on an *untied* config is refused.
#
# No model download: the fixture is 21 small tensors already in testdata/.
#
# Needs a real MLX backend for step 1; steps 2-4 are pure Python and always run.

set -uo pipefail

cd "$(dirname "$0")/.."

SRC="testdata/qwen_shape"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

FAIL=0
fail() { echo "    x FAIL: $*"; FAIL=1; }

# ── 2-4. pure-Python cases, no backend needed ────────────────────────────────
echo "==> Config translation and refusal cases"

python3 - "$SRC" "$WORK" <<'PY'
import json, os, struct, sys

src, work = sys.argv[1], sys.argv[2]

def read_st(p):
    with open(p, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(n)); blob = f.read()
    out = {}
    for k, v in h.items():
        if k == '__metadata__':
            continue
        s, e = v['data_offsets']
        out[k] = (v['dtype'], v['shape'], blob[s:e])
    return out

def write_st(p, tensors):
    hdr = {}; blobs = []; off = 0
    for name, (dt, shape, data) in tensors.items():
        hdr[name] = {'dtype': dt, 'shape': list(shape),
                     'data_offsets': [off, off + len(data)]}
        blobs.append(data); off += len(data)
    hj = json.dumps(hdr, separators=(',', ':')).encode()
    with open(p, 'wb') as f:
        f.write(struct.pack('<Q', len(hj))); f.write(hj)
        for b in blobs:
            f.write(b)

# runner -> HF naming
LAYER = {
    'attn_norm': 'input_layernorm.weight',
    'attn_q': 'self_attn.q_proj.weight',
    'attn_k': 'self_attn.k_proj.weight',
    'attn_v': 'self_attn.v_proj.weight',
    'attn_o': 'self_attn.o_proj.weight',
    'mlp_norm': 'post_attention_layernorm.weight',
    'mlp_gate': 'mlp.gate_proj.weight',
    'mlp_up': 'mlp.up_proj.weight',
    'mlp_down': 'mlp.down_proj.weight',
}

def to_hf(k):
    if k == 'wte':        return 'model.embed_tokens.weight'
    if k == 'final_norm': return 'model.norm.weight'
    if k == 'lm_head':    return 'lm_head.weight'
    if k.startswith('l'):
        i, rest = k[1:].split('.', 1)
        return f'model.layers.{i}.{LAYER[rest]}'
    return k

w = read_st(os.path.join(src, 'weights.safetensors'))
cfg = json.load(open(os.path.join(src, 'config.json')))

def base_cfg(**over):
    c = {
        'architectures': ['Qwen2ForCausalLM'], 'model_type': 'qwen2',
        'hidden_size': cfg['n_embd'], 'num_attention_heads': cfg['n_head'],
        'num_key_value_heads': cfg['n_kv_head'], 'head_dim': cfg['head_dim'],
        'intermediate_size': cfg['n_ff'], 'num_hidden_layers': cfg['n_layer'],
        'rms_norm_eps': cfg['eps'], 'rope_theta': cfg['rope_base'],
        'tie_word_embeddings': bool(cfg['tie_embeddings']),
        'vocab_size': cfg['vocab'],
    }
    c.update(over)
    return c

def make_case(name, tensors, config):
    d = os.path.join(work, name)
    os.makedirs(d, exist_ok=True)
    write_st(os.path.join(d, 'weights.safetensors'), tensors)
    json.dump(config, open(os.path.join(d, 'config.json'), 'w'), indent=2)
    return d

# ── case A: the happy path, untied ───────────────────────────────────────────
hf = {to_hf(k): v for k, v in w.items()}
case_a = make_case('a_untied', hf, base_cfg())

# ── case B: tied, and the checkpoint still ships an lm_head (should be dropped)
case_b = make_case('b_tied_with_head', hf, base_cfg(tie_word_embeddings=True))

# ── case C: tied, no lm_head at all (the normal tied shape)
hf_no_head = {k: v for k, v in hf.items() if k != 'lm_head.weight'}
case_c = make_case('c_tied_no_head', hf_no_head, base_cfg(tie_word_embeddings=True))

# ── case D: untied config but lm_head missing -> must be refused
case_d = make_case('d_untied_no_head', hf_no_head, base_cfg(tie_word_embeddings=False))

# ── case E: an extra tensor the runner does not implement -> must be refused
extra = dict(hf_no_head)
extra['model.layers.0.self_attn.q_proj.bias'] = ('F32', [128], b'\0' * (128 * 4))
case_e = make_case('e_unmapped', extra, base_cfg(tie_word_embeddings=True))

# Emit nothing: the case directories are named, so the shell can find them without
# a temp file in between. One python block, no state threaded through JSON.
PY

CASE_A="$WORK/a_untied"
CASE_B="$WORK/b_tied_with_head"
CASE_C="$WORK/c_tied_no_head"
CASE_D="$WORK/d_untied_no_head"
CASE_E="$WORK/e_unmapped"

run_remap() { python3 scripts/hf_remap.py "$@" >"$WORK/log" 2>&1; echo $?; }

if [ "$(run_remap "$CASE_A" "$WORK/out_a")" != "0" ]; then
    fail "untied checkpoint was rejected"; sed 's/^/        /' "$WORK/log"
fi
RC_B="$(run_remap "$CASE_B" "$WORK/out_b")"
if [ "$RC_B" != "0" ]; then
    fail "tied checkpoint with an lm_head was rejected"; sed 's/^/        /' "$WORK/log"
elif ! grep -q "dropping lm_head" "$WORK/log"; then
    fail "tied checkpoint kept its lm_head without saying so"
fi
if [ "$(run_remap "$CASE_C" "$WORK/out_c")" != "0" ]; then
    fail "tied checkpoint without an lm_head was rejected"; sed 's/^/        /' "$WORK/log"
fi
if [ "$(run_remap "$CASE_D" "$WORK/out_d")" = "0" ]; then
    fail "untied config with no lm_head was ACCEPTED (would null-deref at the head)"
fi
if [ "$(run_remap "$CASE_E" "$WORK/out_e")" = "0" ]; then
    fail "a checkpoint with an unimplemented tensor was ACCEPTED silently"
fi

# Config translation.
python3 - "$WORK/out_a/config.json" "$SRC/config.json" <<'PY' || FAIL=1
import json, sys
got = json.load(open(sys.argv[1]))
src = json.load(open(sys.argv[2]))
want = {
    'n_layer': src['n_layer'], 'n_head': src['n_head'],
    'n_kv_head': src['n_kv_head'], 'n_embd': src['n_embd'],
    'head_dim': src['head_dim'], 'n_ff': src['n_ff'],
    'vocab': src['vocab'], 'eps': src['eps'], 'rope_base': src['rope_base'],
    'tie_embeddings': src['tie_embeddings'],
    'rope_traditional': src['rope_traditional'],
}
for k, v in want.items():
    if got.get(k) != v:
        print(f"    x FAIL: remapped config {k} = {got.get(k)!r}, expected {v!r}")
        sys.exit(1)
print("    ✓ config translated: " + " ".join(f"{k}={v}" for k, v in want.items()))
PY

# ── 1. the round trip, which needs a backend ─────────────────────────────────
if [ ! -f /opt/homebrew/include/mlx/c/mlx.h ] \
   && [ ! -f "${IONIC_MLX_INCLUDE:-/nonexistent}/mlx/c/mlx.h" ]; then
    echo "==> SKIP: mlx-c not found; round trip needs the GPU forward pass"
else
    echo "==> Round trip: fixture -> HF names -> remap -> forward pass"
    if [ -d "$WORK/out_a" ]; then
        # The example hardcodes the fixture path, so compile a variant that reads
        # the remapped file. Kept in examples/ because the import is relative.
        sed "s|testdata/qwen_shape/weights.safetensors|$WORK/out_a/weights.safetensors|" \
            examples/qwen_shape.ionic > examples/_remap_rt.ionic
        trap 'rm -f examples/_remap_rt.ionic; rm -rf "$WORK"' EXIT INT TERM
        if ! ./ionic_new examples/_remap_rt.ionic -o "$WORK/rt" >"$WORK/build" 2>&1; then
            fail "round-trip program did not compile"; sed 's/^/        /' "$WORK/build" | head
        else
            "$WORK/rt" >"$WORK/rt.out" 2>/dev/null
            ./ionic_new examples/qwen_shape.ionic -o "$WORK/orig" >/dev/null 2>&1
            "$WORK/orig" >"$WORK/orig.out" 2>/dev/null
            python3 - "$WORK/rt.out" "$WORK/orig.out" <<'PY' || FAIL=1
import sys
def logits(p):
    out = []; grab = False
    for line in open(p):
        if line.strip() == 'LOGITS':
            grab = True; continue
        if grab and line.strip():
            out.append(float(line))
    return out
a = logits(sys.argv[1]); b = logits(sys.argv[2])
if not a or len(a) != len(b):
    print(f"    x FAIL: got {len(a)} and {len(b)} logits from the two paths")
    sys.exit(1)
worst = max(abs(x - y) for x, y in zip(a, b))
if worst != 0.0:
    print(f"    x FAIL: the remap changed the numbers by {worst:g}. It moves bytes;")
    print( "            it must not alter arithmetic.")
    sys.exit(1)
print(f"    ✓ round trip is bit-identical across {len(a)} logits")
PY
        fi
    fi
fi

if [ "$FAIL" -ne 0 ]; then
    echo ""
    echo "    FAIL: the checkpoint remap is not trustworthy."
    exit 1
fi

echo ""
echo "    PASS: the remap translates keys and config losslessly, accepts a tied or"
echo "          untied checkpoint, and refuses one carrying tensors the runner"
echo "          cannot use."
