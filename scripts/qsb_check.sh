#!/bin/sh
# Super-block 3-bit probe gate.
#
# The 112-byte super-block format (src/ionic_runtime_mlx.inc) replaced an f16
# (scale, zero) pair per 32 weights with one f16 anchor pair per 256 weights plus
# a 6-bit integer per sub-group. That is 3.5 bits/weight instead of 4.06, and the
# whole claim is "the 6-bit fields sit far below the 3-bit rounding step, so this
# is a storage change and not an accuracy change".
#
# Nothing in this repo could check that claim. The packer and decoder are two
# halves of one arithmetic and nothing compared them: an earlier draft did not
# store the offset anchor at all, and a later one divided the step by the anchor
# twice. Both compiled, both ran, both decoded the entire matrix wrong. This gate
# exists so the third one cannot.
#
# What it asserts (all in scripts/qsbprobe.c, which #includes the runtime TU so
# it cannot drift from the code it checks):
#
#   packed bytes == DOUT * (DIN/256) * 112   the format's advertised size
#   MSE <= the 3-bit rounding floor * tol   the round trip reconstructs
#   all-positive weights reconstruct centred on their data
#                                           the signed `qm` field is doing its job
#   DIN not a multiple of 256 is rejected   the format's precondition
#
# This gate needs a real MLX backend (Apple silicon + mlx-c), because the probe
# calls the *functional* packer/decoder, not stubs. Where MLX is absent it skips
# loudly rather than passing silently — the format is unverified in that case and
# pretending otherwise would be the same class of mistake the probe guards.
#
# Usage:
#   scripts/qsb_check.sh
#   CC=clang MLX_PREFIX=/opt/homebrew scripts/qsb_check.sh
set -u
case "$0" in
  */*) cd "$(dirname "$0")/.." || exit 1 ;;
  *)   cd . || exit 1 ;;
esac

CC="${CC:-clang}"
MLX_PREFIX="${MLX_PREFIX:-/opt/homebrew}"
RUNTIME=src/ionic_model_runtime.c
PROBE=scripts/qsbprobe.c
BIN="${TMPDIR:-/tmp}/ionic_qsbprobe"

for f in "$RUNTIME" "$PROBE"; do
    if [ ! -f "$f" ]; then
        echo "qsb_check: missing $f" >&2
        exit 2
    fi
done

if ! command -v "$CC" >/dev/null 2>&1; then
    echo "qsb_check: no C compiler ('$CC'); set CC= to override" >&2
    exit 2
fi

# The probe includes the runtime, which only compiles the MLX half when
# IONIC_HAVE_MLX is defined on Apple. Detect rather than assume: the header
# must be reachable, or the probe would fall through to the stubs and every
# case would "pass" by returning NULL.
if [ ! -f "$MLX_PREFIX/include/mlx/c/mlx.h" ]; then
    echo "SKIP: no MLX headers at $MLX_PREFIX/include/mlx/c/mlx.h"
    echo "      the 112-byte super-block format is UNVERIFIED on this machine."
    echo "      install mlx-c (brew install mlx-c) to enable this gate."
    exit 0
fi

echo "==> Super-block 3-bit probe (ASan + UBSan)"
# Leak detection is off: the packer returns handles the probe frees explicitly,
# and a handful of process-lifetime interned strings live in the runtime. A leak
# report here is noise about a decision, not a bug in the format.
if ! ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
     "$CC" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
     -Wall -Wextra -Wno-unused-parameter \
     -DIONIC_HAVE_MLX -I"$MLX_PREFIX/include" \
     "$PROBE" -o "$BIN" -L"$MLX_PREFIX/lib" -lmlxc; then
    echo "    ✗ FAIL: probe did not compile (did the packer signature change?)"
    exit 1
fi

if ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 "$BIN"; then
    echo "    ✓ PASS: packed size and round trip match the super-block format."
else
    echo "    ✗ FAIL: the super-block format does not round-trip."
    exit 1
fi
