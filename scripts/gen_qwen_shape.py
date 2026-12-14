#!/usr/bin/env python3
"""Reference implementation and checkpoint generator for a Qwen-shaped model.

What this is
------------
A second numpy reference, structurally like `gen_tiny_gpt.py` but shaped the way
a real published checkpoint is, so that `lib/nn.ionic` is tested against the
architecture it will actually be pointed at rather than only against the toy one
it grew up on.

What differs from tiny_gpt, and why each difference is here
----------------------------------------------------------
Every one of these is a way the toy model is *unrepresentatively easy*. A runner
that only ever met the toy shape would look correct and be wrong on a real
checkpoint, so each is pinned by its own fixture:

  1. GROUPED-QUERY ATTENTION.  4 query heads, 2 key/value heads. The k and v
     projections are [n_kv_head * d_head, n_embd], not [n_embd, n_embd], and the
     attention op broadcasts the smaller KV axis up to the query count. A runner
     that reshapes k/v by n_head silently reads past the end of those matrices.

  2. HEAD_DIM != n_embd / n_head.  n_embd is 96 with 4 heads, so the naive
     division gives 24, while the model actually uses head_dim = 32. Real
     examples: Qwen3-4B has n_embd 2560 and 32 heads (division says 80) but
     head_dim 128. Deriving head_dim from the two is right for most Llama-family
     checkpoints and wrong for these.

  3. UNTIED OUTPUT HEAD.  A separate `lm_head` matrix, `tie_word_embeddings:
     false` — which is what Qwen2.5 does by default. A runner that assumes the
     embedding doubles as the head produces confidently wrong logits.

  4. HALF-SPLIT (GPT-NeoX) ROPE.  `traditional = 0` in MLX's naming. The toy
     fixture uses the interleaved form, so a runner hardcoding either one passes
     one fixture and fails the other — which is the point.

Everything is float32 end to end, matching Ionic's default MLX dtype, so the
comparison tolerance can be tight. All tensors are small and seeded so the file
is byte-stable.

The output layout is the one `lib/nn.ionic` reads: `l<i>.<name>`, plus `wte`,
`lm_head`, `final_norm`. `scripts/hf_remap.py` is what turns a real HF
checkpoint into this layout.

Run:  python3 scripts/gen_qwen_shape.py
"""
import json
import os
import struct

import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
N_LAYER = 2
N_HEAD = 4                 # query heads
N_KV_HEAD = 2              # key/value heads  -> GQA
N_EMBD = 96
HEAD_DIM = 32              # NOT N_EMBD / N_HEAD (= 24). That mismatch is the test.
N_FF = 128                 # SwiGLU hidden
VOCAB = 48
N_CTX = 16
EPS = 1e-5
ROPE_BASE = 10000.0
TIE_EMBEDDINGS = False     # separate lm_head
ROPE_TRADITIONAL = False   # half-split (GPT-NeoX) form

PROMPT = [3, 11, 7, 29]
N_GENERATE = 6

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "testdata", "qwen_shape")


# ── safetensors writer (identical to gen_tiny_gpt.py's) ─────────────────────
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
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(var + eps) * w


def rope_halfsplit(x, base):
    """RoPE in the half-split (GPT-NeoX) layout. x: [T, H, D] -> rotated.

    The first and second halves of the head vector are the pair that rotates:
    (x[i], x[i + D/2]). That is what MLX's fast_rope does with traditional=0 —
    it reshapes the last axis to [2, D/2] and rotates the two contiguous halves.

    Contrast gen_tiny_gpt.py's rope(), which pairs (x[2i], x[2i+1]). The two
    produce different numbers from identical weights, and only one is right for
    a given checkpoint, so both fixtures exist.
    """
    T, H, D = x.shape
    half = D // 2
    inv = base ** (-np.arange(half, dtype=np.float32) / half)
    pos = np.arange(T, dtype=np.float32)[:, None]
    ang = pos * inv[None, :]                              # [T, half]
    cos = np.cos(ang).astype(np.float32)[:, None, :]
    sin = np.sin(ang).astype(np.float32)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return np.concatenate([y1, y2], axis=-1).astype(np.float32)


def softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def forward(tokens, W):
    """Full forward pass over `tokens`, returning the logits of the LAST
    position as a [VOCAB] float32 vector."""
    T = len(tokens)
    h = W["wte"][tokens]                                 # [T, n_embd]

    for li in range(N_LAYER):
        p = f"l{li}."

        # ── attention ────────────────────────────────────────────────────
        xn = rms_norm(h, W[p + "attn_norm"], EPS)
        q = xn @ W[p + "attn_q"].T                       # [T, n_head*head_dim]
        k = xn @ W[p + "attn_k"].T                       # [T, n_kv_head*head_dim]
        v = xn @ W[p + "attn_v"].T

        q = q.reshape(T, N_HEAD, HEAD_DIM)
        k = k.reshape(T, N_KV_HEAD, HEAD_DIM)
        v = v.reshape(T, N_KV_HEAD, HEAD_DIM)

        if ROPE_TRADITIONAL:
            raise AssertionError("this fixture is the half-split form")
        q = rope_halfsplit(q, ROPE_BASE)
        k = rope_halfsplit(k, ROPE_BASE)

        # GQA: each KV head is shared by a contiguous group of query heads.
        # repeat_interleave is the mapping MLX's broadcast implements.
        rep = N_HEAD // N_KV_HEAD
        k = np.repeat(k, rep, axis=1)                    # [T, n_head, D]
        v = np.repeat(v, rep, axis=1)

        scale = 1.0 / np.sqrt(np.float32(HEAD_DIM))
        scores = np.einsum("thd,shd->hts", q, k) * scale   # [H, T, T]
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask[None, :, :], -np.inf, scores).astype(np.float32)
        att = softmax(scores)
        ctx = np.einsum("hts,shd->thd", att, v)           # [T, H, D]
        ctx = ctx.reshape(T, N_HEAD * HEAD_DIM)
        h = h + ctx @ W[p + "attn_o"].T

        # ── MLP ───────────────────────────────────────────────────────────
        xm = rms_norm(h, W[p + "mlp_norm"], EPS)
        gate = xm @ W[p + "mlp_gate"].T
        up = xm @ W[p + "mlp_up"].T
        silu = gate / (1.0 + np.exp(-gate))
        h = h + (silu * up) @ W[p + "mlp_down"].T

    hf = rms_norm(h, W["final_norm"], EPS)
    if TIE_EMBEDDINGS:
        logits = hf[-1] @ W["wte"].T
    else:
        logits = hf[-1] @ W["lm_head"].T
    return logits.astype(np.float32)


def main():
    rng = np.random.default_rng(0x5150)      # arbitrary but fixed
    W = {}

    q_dim = N_HEAD * HEAD_DIM                # 128
    kv_dim = N_KV_HEAD * HEAD_DIM            # 64

    W["wte"] = (rng.standard_normal((VOCAB, N_EMBD)) * 0.3).astype(np.float32)
    W["final_norm"] = (1.0 + rng.standard_normal(N_EMBD) * 0.05).astype(np.float32)
    if not TIE_EMBEDDINGS:
        W["lm_head"] = (rng.standard_normal((VOCAB, N_EMBD)) * 0.3).astype(np.float32)

    for li in range(N_LAYER):
        p = f"l{li}."
        W[p + "attn_norm"] = (1.0 + rng.standard_normal(N_EMBD) * 0.05).astype(np.float32)
        # q projects to n_head*head_dim; k and v to n_kv_head*head_dim. Note that
        # q_dim != N_EMBD here (128 vs 96): that is legal and is exactly the
        # shape a runner deriving sizes from n_embd would get wrong.
        W[p + "attn_q"] = (rng.standard_normal((q_dim, N_EMBD)) * 0.25).astype(np.float32)
        W[p + "attn_k"] = (rng.standard_normal((kv_dim, N_EMBD)) * 0.25).astype(np.float32)
        W[p + "attn_v"] = (rng.standard_normal((kv_dim, N_EMBD)) * 0.25).astype(np.float32)
        W[p + "attn_o"] = (rng.standard_normal((N_EMBD, q_dim)) * 0.25).astype(np.float32)
        W[p + "mlp_norm"] = (1.0 + rng.standard_normal(N_EMBD) * 0.05).astype(np.float32)
        W[p + "mlp_gate"] = (rng.standard_normal((N_FF, N_EMBD)) * 0.2).astype(np.float32)
        W[p + "mlp_up"] = (rng.standard_normal((N_FF, N_EMBD)) * 0.2).astype(np.float32)
        W[p + "mlp_down"] = (rng.standard_normal((N_EMBD, N_FF)) * 0.2).astype(np.float32)

    os.makedirs(OUT, exist_ok=True)
    write_safetensors(os.path.join(OUT, "weights.safetensors"), W)

    cfg = {
        "n_layer": N_LAYER, "n_head": N_HEAD, "n_kv_head": N_KV_HEAD,
        "n_embd": N_EMBD, "head_dim": HEAD_DIM, "n_ff": N_FF,
        "vocab": VOCAB, "n_ctx": N_CTX, "eps": EPS, "rope_base": ROPE_BASE,
        "tie_embeddings": TIE_EMBEDDINGS, "rope_traditional": ROPE_TRADITIONAL,
        "prompt": PROMPT, "n_generate": N_GENERATE,
    }
    with open(os.path.join(OUT, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    # Greedy decode, recording the first step's logits in full.
    ids = list(PROMPT)
    first_logits = None
    for _ in range(N_GENERATE):
        lg = forward(ids, W)
        if first_logits is None:
            first_logits = lg
        ids.append(int(np.argmax(lg)))

    lines = []
    lines.append("# Generated by scripts/gen_qwen_shape.py — do not edit by hand.\n")
    lines.append(
        f"config n_layer={N_LAYER} n_head={N_HEAD} n_kv_head={N_KV_HEAD} "
        f"n_embd={N_EMBD} head_dim={HEAD_DIM} n_ff={N_FF} vocab={VOCAB} "
        f"tie_embeddings={int(TIE_EMBEDDINGS)} rope_traditional={int(ROPE_TRADITIONAL)}\n"
    )
    lines.append("prompt " + " ".join(str(t) for t in PROMPT) + "\n")
    lines.append("generated " + " ".join(str(t) for t in ids) + "\n")
    lines.append(f"logits_step0 {VOCAB}\n")
    for v in first_logits:
        lines.append(f"{float(v):.6f}\n")

    with open(os.path.join(OUT, "expected.txt"), "w") as f:
        f.writelines(lines)

    print(f"wrote {OUT}/weights.safetensors ({len(W)} tensors)")
    print(f"wrote {OUT}/config.json")
    print(f"wrote {OUT}/expected.txt")
    print("generated:", " ".join(str(t) for t in ids))
    print(f"step-0 logits[argmax] = {int(np.argmax(first_logits))} "
          f"value {first_logits[int(np.argmax(first_logits))]:.6f}")


if __name__ == "__main__":
    main()
