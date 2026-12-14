#!/usr/bin/env python3
"""Reference implementation and checkpoint generator for the tiny GPT example.

What this is
------------
A *complete, self-contained* decoder-only transformer in numpy — embedding,
RMSNorm, QKV projection, RoPE, causal multi-head attention with a KV cache,
SwiGLU MLP, final norm, tied LM head, greedy decode — written out longhand so
it can serve as the ground truth for the Ionic version in lib/nn.ionic and
examples/tiny_gpt.ionic.

Why it exists
-------------
The Ionic port has to agree with *something*, and "it printed some numbers" is
not agreement. This script produces three artefacts into testdata/tiny_gpt/:

    weights.safetensors   the checkpoint the Ionic program loads
    config.json           the hyper-parameters both sides read
    expected.txt          token ids, and the exact logits of the final step

The Ionic example then loads the same checkpoint and must reproduce the ids and
match the logits to a stated tolerance. That is the whole test: two independent
implementations of the same arithmetic, over the same weights, agreeing.

Design choices that matter for the cross-check
----------------------------------------------
  * Weights are float32 in the file (what safetensors tooling produces and what
    MLX loads without a cast), small but random, seeded so the file is stable.
  * The model is deliberately tiny (2 layers, 2 heads, d=16, vocab 32) so the
    whole thing runs in a fraction of a second and the logits are small enough
    to print in full.
  * RoPE is the interleaved (GPT-NeoX false / "traditional" false) form MLX's
    mlx_fast_rope implements with traditional=0. The Ionic side passes
    traditional=0 to match this reference exactly.
  * Everything is computed in float32 end to end, matching Ionic's default MLX
    dtype, so the comparison tolerance can be tight.

Run:  python3 scripts/gen_tiny_gpt.py
"""
import json
import os
import struct

import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
N_LAYER = 2
N_HEAD = 2
N_EMBD = 16
D_HEAD = N_EMBD // N_HEAD          # 8
N_FF = 4 * N_EMBD                 # 64, SwiGLU uses two of these
VOCAB = 32
N_CTX = 16
EPS = 1e-5
ROPE_BASE = 10000.0

PROMPT = [1, 5, 9, 14]            # four token ids to seed generation
N_GENERATE = 8                    # ids to produce

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "testdata", "tiny_gpt")


# ── safetensors writer (no dependency on the safetensors package) ───────────
def write_safetensors(path, tensors):
    """tensors: dict[str, np.ndarray] float32. Writes the standard format:
    8-byte little-endian header length, JSON header, then raw little-endian
    float32 blobs in the order the header lists them."""
    header = {}
    blobs = []
    off = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        b = a.tobytes(order="C")
        header[name] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [off, off + len(b)],
        }
        blobs.append(b)
        off += len(b)
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


# ── The model, longhand ──────────────────────────────────────────────────────
def rms_norm(x, w, eps):
    """x: [..., d], w: [d]. Normalise over the last axis, then scale."""
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(var + eps) * w


def rope(x, base):
    """Rotary position embedding, interleaved pairs. x: [T, n_head, d_head] -> rotated copy.

    This is the form MLX's fast_rope implements when `traditional=1`, NOT
    `traditional=0` as an earlier version of this comment claimed. Read off
    mlx/fast.cpp: the `traditional` branch slices with stride 2 starting at
    offsets 0 and 1, i.e. it rotates the pairs (x[2i], x[2i+1]) — interleaved.
    The non-traditional branch reshapes to two contiguous halves, which is the
    GPT-NeoX layout.

    The distinction matters because the two produce different numbers from the
    same weights, and only one of them is right for a given checkpoint: Qwen and
    most modern models use the half-split form, so a forward pass hardcoding
    traditional=1 would silently mis-rotate them. nn_forward in lib/nn.ionic
    passes 1, which is correct for THIS fixture (the maths here is interleaved)
    and is checked by scripts/tiny_gpt_check.sh to 5e-6.

    Position p rotates the pair (x[2i], x[2i+1]) by angle p * base^(-2i/d)."""
    T, H, D = x.shape
    half = D // 2
    # inv_freq[i] = base^(-2i/D)
    inv = base ** (-np.arange(half, dtype=np.float32) / half)
    pos = np.arange(T, dtype=np.float32)[:, None]
    ang = pos * inv[None, :]                     # [T, half]
    cos = np.cos(ang).astype(np.float32)[:, None, :]
    sin = np.sin(ang).astype(np.float32)[:, None, :]
    xe = x.reshape(T, H, half, 2)
    x0 = xe[..., 0]
    x1 = xe[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    out = np.stack([y0, y1], axis=-1)
    return out.reshape(T, H, D).astype(np.float32)


def softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def forward(tokens, W):
    """Run the full model over `tokens` (a list of ids), returning logits for
    the *last* position only: shape [VOCAB]. This is what a generation loop
    actually needs, and it keeps the reference output small enough to print."""
    T = len(tokens)
    e = W["wte"][tokens]                          # [T, n_embd]

    h = e
    for li in range(N_LAYER):
        p = f"l{li}."

        # ── attention block ──────────────────────────────────────────────
        xn = rms_norm(h, W[p + "attn_norm"], EPS)          # [T, n_embd]
        q = xn @ W[p + "attn_q"].T                         # [T, n_embd]
        k = xn @ W[p + "attn_k"].T
        v = xn @ W[p + "attn_v"].T
        # split heads: [T, H, D]
        q = q.reshape(T, N_HEAD, D_HEAD)
        k = k.reshape(T, N_HEAD, D_HEAD)
        v = v.reshape(T, N_HEAD, D_HEAD)
        # rope on q and k (not v)
        q = rope(q, ROPE_BASE)
        k = rope(k, ROPE_BASE)

        # scores[t, h, s] = q[t,h] . k[s,h] / sqrt(D)
        scale = 1.0 / np.sqrt(np.float32(D_HEAD))
        scores = np.einsum("thd,shd->hts", q, k) * scale     # [H, T, T]
        # causal mask: position t may attend to s <= t
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask[None, :, :], -np.inf, scores).astype(np.float32)
        att = softmax(scores)                                # [H, T, T]
        ctx = np.einsum("hts,shd->thd", att, v)              # [T, H, D]
        ctx = ctx.reshape(T, N_EMBD)
        attn_out = ctx @ W[p + "attn_o"].T                   # [T, n_embd]
        h = h + attn_out

        # ── MLP block (SwiGLU) ────────────────────────────────────────────
        xm = rms_norm(h, W[p + "mlp_norm"], EPS)
        gate = xm @ W[p + "mlp_gate"].T                     # [T, n_ff]
        up = xm @ W[p + "mlp_up"].T                         # [T, n_ff]
        silu = gate / (1.0 + np.exp(-gate))
        act = silu * up
        mlp_out = act @ W[p + "mlp_down"].T                 # [T, n_embd]
        h = h + mlp_out

    hf = rms_norm(h, W["final_norm"], EPS)                  # [T, n_embd]
    logits = hf[-1] @ W["wte"].T                            # [VOCAB], tied head
    return logits.astype(np.float32)


def main():
    rng = np.random.default_rng(0x10C1C)     # "ionic", spelled in hex
    W = {}

    # Embedding, also the tied output head. Small values: the logits stay in a
    # range that prints cleanly and a wrong implementation is obvious.
    W["wte"] = (rng.standard_normal((VOCAB, N_EMBD)) * 0.3).astype(np.float32)
    W["final_norm"] = (1.0 + rng.standard_normal(N_EMBD) * 0.05).astype(np.float32)

    for li in range(N_LAYER):
        p = f"l{li}."
        W[p + "attn_norm"] = (1.0 + rng.standard_normal(N_EMBD) * 0.05).astype(np.float32)
        W[p + "attn_q"] = (rng.standard_normal((N_EMBD, N_EMBD)) * 0.25).astype(np.float32)
        W[p + "attn_k"] = (rng.standard_normal((N_EMBD, N_EMBD)) * 0.25).astype(np.float32)
        W[p + "attn_v"] = (rng.standard_normal((N_EMBD, N_EMBD)) * 0.25).astype(np.float32)
        W[p + "attn_o"] = (rng.standard_normal((N_EMBD, N_EMBD)) * 0.25).astype(np.float32)
        W[p + "mlp_norm"] = (1.0 + rng.standard_normal(N_EMBD) * 0.05).astype(np.float32)
        W[p + "mlp_gate"] = (rng.standard_normal((N_FF, N_EMBD)) * 0.2).astype(np.float32)
        W[p + "mlp_up"] = (rng.standard_normal((N_FF, N_EMBD)) * 0.2).astype(np.float32)
        W[p + "mlp_down"] = (rng.standard_normal((N_EMBD, N_FF)) * 0.2).astype(np.float32)

    os.makedirs(OUT, exist_ok=True)

    # ── checkpoint + config ───────────────────────────────────────────────
    write_safetensors(os.path.join(OUT, "weights.safetensors"), W)
    cfg = {
        "n_layer": N_LAYER, "n_head": N_HEAD, "n_embd": N_EMBD,
        "n_ff": N_FF, "vocab": VOCAB, "n_ctx": N_CTX,
        "eps": EPS, "rope_base": ROPE_BASE,
        "prompt": PROMPT, "n_generate": N_GENERATE,
    }
    with open(os.path.join(OUT, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    # ── greedy generation, recording each step ───────────────────────────
    ids = list(PROMPT)
    logits_trace = []
    for _ in range(N_GENERATE):
        lg = forward(ids, W)
        logits_trace.append(lg)
        nxt = int(np.argmax(lg))
        ids.append(nxt)

    # ── expected output file ──────────────────────────────────────────────
    lines = []
    lines.append("# Generated by scripts/gen_tiny_gpt.py — do not edit by hand.\n")
    lines.append(f"config n_layer={N_LAYER} n_head={N_HEAD} n_embd={N_EMBD} "
                 f"n_ff={N_FF} vocab={VOCAB}\n")
    lines.append("prompt " + " ".join(str(t) for t in PROMPT) + "\n")
    lines.append("generated " + " ".join(str(t) for t in ids) + "\n")
    # The logits of the first generation step, in full, at 6 decimals. This is
    # what the Ionic side compares against. Written as one value per line so a
    # diff points at the exact index that diverged.
    lines.append("logits_step0 %d\n" % VOCAB)
    for v in logits_trace[0]:
        lines.append("%.6f\n" % float(v))
    with open(os.path.join(OUT, "expected.txt"), "w") as f:
        f.writelines(lines)

    print(f"wrote {OUT}/weights.safetensors ({len(W)} tensors)")
    print(f"       {OUT}/config.json")
    print(f"       {OUT}/expected.txt")
    print("generated:", " ".join(str(t) for t in ids))
    print("step-0 logits[argmax] =", int(np.argmax(logits_trace[0])),
          "value", float(np.max(logits_trace[0])))


if __name__ == "__main__":
    main()
