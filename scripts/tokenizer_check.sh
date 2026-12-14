#!/usr/bin/env bash
# The tokenizer must produce the same ids as Hugging Face's `tokenizers`.
#
# ── What this gate is for ─────────────────────────────────────────────────────
#
# Every real checkpoint in this tree needs a tokenizer that the runtime did not
# have. `ionic_bpe_encode` was SentencePiece-only: it applies the U+2581 word
# marker and greedily matches vocab entries directly. Qwen's tokenizer is the
# GPT-2 byte-level family instead — NFC, a split regex, a byte->codepoint map,
# then BPE over those images — and the two produce different ids for the same
# text. Measured before the fix:
#
#     bpe_encode("Hello world") on Qwen's tokenizer.json
#       -> 128244 128244 128244 9707 128244 128244 128244 14615
#
# 128244 is <unk>. The model would have received a sequence of unknown tokens
# and produced confident garbage, with no error anywhere. That is the failure
# this gate exists to make impossible.
#
# ── Why the reference is a Python file ───────────────────────────────────────
#
# There is no C or shell spelling of "what Qwen's tokenizer does" that is worth
# trusting; the authority is the library that reads `tokenizer.json`. So the
# comparison runs `tokenizers` (already used by the fixture generators) and
# diffs its ids against the runtime's. A dependency on Python at *test* time is
# fine — it is already needed to generate every fixture in this repository.
#
# ── What is asserted ─────────────────────────────────────────────────────────
#
#   1. MODE DETECTION. A Qwen-style tokenizer is reported as byte-level and the
#      SentencePiece fixture as SentencePiece. Checked before the ids, because a
#      wrong mode that still produced right ids would mean the two paths had
#      accidentally converged.
#
#   2. IDS MATCH, on a corpus that includes the cases the two pipelines treat
#      differently: runs of spaces, indentation, newlines, tabs, contractions,
#      digits one-at-a-time, CJK, Cyrillic, emoji, and decomposed vs precomposed
#      accents (which only agree if NFC runs).
#
#   3. DECODE ROUND-TRIPS. Encoding correctly and decoding to something else is
#      still a broken tokenizer, and the decode path is separate code.
#
#   4. THE SENTENCEPIECE PATH IS UNCHANGED. The existing fixture's ids must be
#      what they were, since that path still backs anything using a
#      SentencePiece vocab.
#
# ── Fixture ──────────────────────────────────────────────────────────────────
#
# The Qwen tokenizer is 7 MB and does not belong in the repository. It is
# downloaded on first use into testdata/qwen_tokenizer/ and reused; when the
# download fails the byte-level half is *skipped with a message*, not failed,
# so an offline checkout still runs everything else. The SentencePiece half
# always runs, because its fixture is checked in.
set -u

cd "$(dirname "$0")/.."

PASS=0
FAIL=0
SKIP=0
note() { printf '    %s\n' "$*"; }
ok()   { printf '    ok: %s\n' "$*"; PASS=$((PASS+1)); }
bad()  { printf '    FAIL: %s\n' "$*"; FAIL=$((FAIL+1)); }

echo "==> Tokenizer: ids must match Hugging Face's reference"

# ── build the probe ──────────────────────────────────────────────────────────
PROBE=/tmp/ionic_tok_probe
if ! ./ionic_new examples/tok_probe.ionic -o "$PROBE" 2>/tmp/tok_probe_build.log; then
    echo "    FAIL: examples/tok_probe.ionic did not compile"
    sed 's/^/    /' /tmp/tok_probe_build.log | head -20
    exit 1
fi

# ── 4. SentencePiece fixture, unchanged ──────────────────────────────────────
echo "  SentencePiece fixture (testdata/tokenizer_mini.json)"
# add_bos=1 here, because that is what the pre-existing CI check asserts and the
# BOS path is part of the SentencePiece behaviour worth pinning.
OUT="$("$PROBE" testdata/tokenizer_mini.json "hello world" 1 2>/dev/null)"
MODE="$(printf '%s\n' "$OUT" | sed -n 's/^mode=//p')"
IDS="$(printf '%s\n' "$OUT" | sed -n 's/^ids=//p')"
DEC="$(printf '%s\n' "$OUT" | sed -n 's/^decoded=//p')"

if [ "$MODE" = "0" ]; then
    ok "detected as SentencePiece (mode 0)"
else
    bad "expected mode 0 for the SentencePiece fixture, got '$MODE'"
fi

# The ids this fixture has always produced. Recorded so a change to the SP path
# is visible here rather than only in whatever consumes it.
if [ "$IDS" = "1 355 356" ]; then
    ok "ids unchanged: $IDS"
else
    bad "ids changed: expected '1 355 356', got '$IDS'"
fi
if [ "$DEC" = " hello world" ]; then
    ok "decodes back to the input"
else
    bad "decode: expected ' hello world', got '$DEC'"
fi

# ── 1-3. Qwen, against the reference ─────────────────────────────────────────
QDIR=testdata/qwen_tokenizer
QTOK="$QDIR/tokenizer.json"
if [ ! -f "$QTOK" ]; then
    mkdir -p "$QDIR"
    echo "    fetching the Qwen tokenizer into $QDIR (7 MB, once)"
    if ! curl -sL --max-time 120 \
        "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json" \
        -o "$QTOK" || [ ! -s "$QTOK" ]; then
        note "could not download the Qwen tokenizer; skipping the byte-level half"
        note "(the SentencePiece half above still covers the SP path)"
        rm -f "$QTOK"
        SKIP=$((SKIP+1))
    fi
fi

# The reference is the `tokenizers` package. Without it there is nothing to
# compare against, and reporting that as a *failure* would make a machine with
# no Python wheels look like a broken tokenizer. Skip it, like the download.
if ! python3 -c "import tokenizers" 2>/dev/null; then
    note "python 'tokenizers' not installed; skipping the byte-level comparison"
    note "(pip install tokenizers, or the SentencePiece half still runs)"
    SKIP=$((SKIP+1))
    QTOK=""
fi

if [ -f "$QTOK" ]; then
    echo "  Qwen tokenizer (byte-level), against tokenizers"
    MODE="$("$PROBE" "$QTOK" "x" 2>/dev/null | sed -n 's/^mode=//p')"
    if [ "$MODE" = "1" ]; then
        ok "detected as byte-level (mode 1)"
    else
        bad "expected mode 1 for a Qwen tokenizer, got '$MODE'"
    fi

    # Compare ids and decode for every corpus line. The Python side writes the
    # reference, the Ionic probe writes what the runtime produces, and a diff
    # decides. Corpus strings are passed as separate argv entries, so no
    # shell quoting of newlines or unicode is needed beyond the NUL-free rule
    # (none of these contain a NUL).
    if ! python3 scripts/tokenizer_compare.py "$QTOK" "$PROBE" > /tmp/tok_cmp.out 2>/tmp/tok_cmp.err; then
        bad "comparison script failed"
        sed 's/^/    /' /tmp/tok_cmp.err | head -20
    else
        # tokenizer_compare.py prints "OK <n>" or "DIFF <n> <detail>" lines.
        N_OK="$(grep -c '^OK ' /tmp/tok_cmp.out || true)"
        N_DIFF="$(grep -c '^DIFF ' /tmp/tok_cmp.out || true)"
        if [ "$N_DIFF" -eq 0 ] && [ "$N_OK" -gt 0 ]; then
            ok "$N_OK/$N_OK corpus strings match HF (ids and decode)"
        else
            bad "$N_DIFF of $((N_OK+N_DIFF)) corpus strings differ from HF"
            grep '^DIFF ' /tmp/tok_cmp.out | head -8 | sed 's/^/      /'
        fi
    fi
fi

echo
if [ "$FAIL" -ne 0 ]; then
    echo "==> FAIL: $FAIL check(s) failed"
    exit 1
fi
if [ "$SKIP" -ne 0 ]; then
    echo "==> PASS: $PASS checks passed, $SKIP section(s) skipped (see the notes above)"
else
    echo "==> PASS: the tokenizer matches Hugging Face's reference"
fi
exit 0
