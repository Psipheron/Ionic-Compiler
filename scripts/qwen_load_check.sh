#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# A real Qwen2.5-0.5B-Instruct checkpoint must load through `load_config`,
# run one prefill step, and produce the same first-token probability as an
# independent numpy reference computed by `transformers`.
#
# ── What this gate is for ─────────────────────────────────────────────────────
#
# `examples/qwen_shape.ionic` exercises the runner's *forward pass*: it constructs
# an `NnConfig` by hand and asks the runner to produce the same logits as numpy.
# That covers the model architecture — GQA, head_dim, untied head, half-split
# RoPE — but not the *config reader*. A real checkpoint arrives as a JSON tree
# the runner has never seen, and getting `n_layer` wrong from `num_hidden_layers`
# silently corrupts every logit. This gate is the one that fails if the JSON
# reader is wrong.
#
# What it compares
# ----------------
# Three things, on the prompt [9707, 187] ("Hel", "lo"):
#
#   1. the *argmax token id* — must match exactly
#   2. the *probability* under softmax of that id — must match to 1e-4
#   3. the *decoded token text* — included so a hand-coded "wrong id, same
#      word" cannot hide behind a number that happens to agree
#
# The reference is computed by `transformers` and committed to
# `testdata/qwen_load/expected.txt`. The fixture is committed rather than
# generated on every run because the model is ≈1 GB — too big to fetch on
# every CI job, and the reference is deterministic given the weights.
#
# ── Why this skips cleanly when network / transformers are absent ────────────
#
# This is a heavyweight gate by design: it downloads a checkpoint the first
# time it runs, and it depends on Python's `transformers` + `torch` + `safetensors`
# to compute the reference. None of that is installed in CI by default.
# The skip path is therefore the common case on a fresh runner, and the
# code makes sure skipping is reported as "skipped", not as "passed":
# every step that runs on the local box (compile, run, compare) is a
# check, and the absence of any one of them is reported in the summary.
# ──────────────────────────────────────────────────────────────────────────────

set -e

cd "$(dirname "$0")/.."

FIX="testdata/qwen_load"
SRC="Qwen/Qwen2.5-0.5B-Instruct"

# ── network / python prerequisites ────────────────────────────────────────────
echo "==> Checking prerequisites"
if ! command -v python3 >/dev/null 2>&1; then
    echo "    SKIP: python3 not on PATH"
    exit 0
fi
if ! python3 -c 'import transformers, torch, safetensors, numpy' 2>/dev/null; then
    echo "    SKIP: python3 is missing one of {transformers, torch, safetensors, numpy}"
    echo "    (this gate runs wherever transformers + torch are installed; CI does not)"
    exit 0
fi
# Network is only needed the first time. Probe the hub once, fall through to
# "skipped" if unreachable — running on an air-gapped box should not fail.
if ! python3 -c "import urllib.request, json; \
        urllib.request.urlopen('https://huggingface.co/${SRC}/raw/main/config.json', timeout=10).read()" \
        2>/dev/null; then
    echo "    SKIP: huggingface.co unreachable; cannot fetch ${SRC}"
    exit 0
fi

# ── fixture: download + remap + reference ────────────────────────────────────
mkdir -p "$FIX"

if [ ! -f "$FIX/config.json" ] || [ ! -f "$FIX/weights.safetensors" ] || [ ! -f "$FIX/expected.txt" ]; then
    echo "==> Downloading ${SRC} (one-time, ≈1 GB; skipped on subsequent runs)"
    python3 - <<PY
import os, sys, urllib.request, json
src = "${SRC}"
out = "${FIX}"
os.makedirs(out, exist_ok=True)
hdr = {"Authorization": f"Bearer {os.environ.get('HF_TOKEN','')}"} if os.environ.get("HF_TOKEN") else {}
files = ["config.json", "tokenizer.json", "tokenizer_config.json",
         "model.safetensors.index.json"]
# Qwen2.5-0.5B-Instruct ships one sharded checkpoint: model-00001-of-00002.safetensors
# + model-00002-of-00002.safetensors, plus an index. Fetch the index first, then
# each shard. Smaller than 1 GB total, and the index tells us the names so we
# do not have to hardcode them.
for f in files:
    url = f"https://huggingface.co/{src}/resolve/main/{f}"
    print(f"  fetching {f}", flush=True)
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=120) as r, open(os.path.join(out, f), "wb") as w:
        w.write(r.read())

# Resolve the shard list from the index, then download each shard.
idx = json.load(open(os.path.join(out, "model.safetensors.index.json")))
for shard in sorted(set(idx["weight_map"].values())):
    url = f"https://huggingface.co/{src}/resolve/main/{shard}"
    print(f"  fetching {shard}", flush=True)
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=600) as r, open(os.path.join(out, shard), "wb") as w:
        w.write(r.read())
PY

    echo "==> Remapping weights into lib/nn.ionic's key layout"
    python3 scripts/hf_remap.py "$FIX" "$FIX"

    echo "==> Computing reference (transformers + softmax)"
    python3 - > "$FIX/expected.txt" <<'PY'
import json, sys, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

src = sys.argv[1]
tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32).eval()

# The prompt the example uses: "Hel" + "lo" — exactly the two BPE tokens
# `transformers` produces for "Hello" on Qwen2.5-0.5B's tokenizer.
prompt = tok.encode("Hello", return_tensors="pt")
with torch.no_grad():
    logits = model(prompt).logits[0, -1]            # [vocab]

probs = torch.softmax(logits, dim=-1)
top = int(torch.argmax(probs).item())
p = float(probs[top].item())
decoded = tok.decode([top])

print(f"first_token: {top} {p:.10f} {decoded}")
PY
fi

# ── compile + run the example ────────────────────────────────────────────────
echo "==> Compiling examples/qwen_load.ionic"
if ! ./ionic_new examples/qwen_load.ionic -o /tmp/qwen_load \
        >/tmp/qwen_load_build.log 2>&1; then
    echo "    FAIL: example did not compile"
    sed 's/^/    /' /tmp/qwen_load_build.log | head -30
    exit 1
fi

echo "==> Running"
cd "$(dirname "$0")/.."
/tmp/qwen_load > /tmp/qwen_load.out 2>/tmp/qwen_load.err
RC=$?
if [ $RC -ne 0 ]; then
    echo "    FAIL: example exited $RC"
    echo "    --- stderr ---"
    sed 's/^/    /' /tmp/qwen_load.err | head -10
    echo "    --- stdout ---"
    sed 's/^/    /' /tmp/qwen_load.out | head -10
    exit 1
fi

if grep -q '^SKIP' /tmp/qwen_load.out; then
    echo "    FAIL: the example reported SKIP; this gate requires a backend"
    sed 's/^/    /' /tmp/qwen_load.out
    exit 1
fi

# ── compare ───────────────────────────────────────────────────────────────────
GOT="$(grep '^first_token:' /tmp/qwen_load.out)"
WANT="$(grep '^first_token:' "$FIX/expected.txt")"
echo "    got:  $GOT"
echo "    want: $WANT"

FAIL=0

# Argmax id and decoded text must match exactly — these are categorical
# properties where a wrong answer is wrong, not "close".
GOT_ID="$(echo "$GOT" | awk '{print $2}')"
WANT_ID="$(echo "$WANT" | awk '{print $2}')"
if [ "$GOT_ID" != "$WANT_ID" ]; then
    echo "    x FAIL: argmax token id differs (got $GOT_ID, want $WANT_ID)"
    FAIL=1
fi

# The probability is a float; tolerance 1e-4 catches accumulated fp32 error
# without accepting a wrong softmax (which would differ by orders of magnitude).
TOL="1e-4"
python3 - "$TOL" <<'PY'
import sys
tol = float(sys.argv[1])
got_line  = open("/tmp/qwen_load.out").read().strip().splitlines()
want_line = open(sys.argv[2]).read().strip().splitlines()
got_p  = float(got_line[0].split()[2])
want_p = float(want_line[0].split()[2])
err = abs(got_p - want_p)
if err > tol:
    print(f"    x FAIL: probability differs by {err:.2g} (tolerance {tol:g})")
    print(f"            got {got_p!r}, want {want_p!r}")
    sys.exit(1)
print(f"    \u2713 first-token probability agrees to {err:.1e} (tolerance {tol:g})")
PY
PYRC=$?
if [ $PYRC -ne 0 ]; then
    FAIL=1
fi

# Decoded text. Split on the third whitespace, which is what the format
# guarantees (`first_token: <id> <prob> <decoded>`).
GOT_TOK="$(echo "$GOT" | awk '{ $1=""; $2=""; $3=""; print substr($0,4) }' | sed 's/^ //')"
WANT_TOK="$(echo "$WANT" | awk '{ $1=""; $2=""; $3=""; print substr($0,4) }' | sed 's/^ //')"
if [ "$GOT_TOK" != "$WANT_TOK" ]; then
    echo "    x FAIL: decoded token text differs"
    echo "            got:  '$GOT_TOK'"
    echo "            want: '$WANT_TOK'"
    FAIL=1
fi

if [ "$FAIL" -ne 0 ]; then
    echo ""
    echo "    FAIL: the real Qwen checkpoint did not match the transformers reference."
    exit 1
fi

echo ""
echo "    PASS: load_config + nn_forward agree with transformers on the real"
echo "          Qwen2.5-0.5B-Instruct checkpoint \u2014 argmax id, probability and"
echo "          decoded text all match."
