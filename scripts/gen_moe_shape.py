#!/usr/bin/env python3
"""Generate a tiny mixture-of-experts fixture and its numpy reference.

Why a separate fixture from `gen_tiny_gpt.py`: the interesting thing here is
not the transformer, it is the *routing*. A dense dense-vs-sparse comparison
would still pass if the router picked the same expert for every token, so the
inputs are chosen to send different tokens to different experts.

Shape
-----
    n_embd    d       = 16
    n_ff              = 32
    n_expert  E       = 4
    top_k     k       = 2
    vocab             = 24
    n_layer           = 1

Keys written (all f32, `[out, in]` where a projection is 2-D):

    wte                  [vocab, d]
    final_norm           [d]
    l<i>.attn_norm       [d]
    l<i>.attn_q/k/v/o    [d, d]
    l<i>.mlp_norm        [d]
    l<i>.router           [E, d]
    l<i>.expert_gate     [E, n_ff, d]
    l<i>.expert_up       [E, n_ff, d]
    l<i>.expert_down     [E, d, n_ff]

The expert tensors are *stacked* — one 3-D tensor per projection rather than
one key per expert — because that is the layout `mlx_gather_mm` indexes:
`b` is `[E, K, N]`, so `K` is the input width and `N` the output width. Note
that is the transpose of the per-expert `[out, in]` a checkpoint ships, so the
stacking step has to transpose each expert on the way in. `mlx_transpose`
with `[0, 2, 1]` does it as a view.

`expected.txt` holds the logits and the chosen expert ids for the prompt, so
the gate can check both the *values* and the *routing decision*. A gate that
only checked logits would accept a router that picked the wrong experts
whenever the mixture still summed to something close.
"""

import json
import struct
import sys

import numpy as np

D = 16
N_FF = 32
E = 4
K = 2
VOCAB = 24
N_LAYER = 1
EPS = 1e-5
ROPE_BASE = 10000.0

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "testdata/moe_shape"


def rng(seed):
    return np.random.default_rng(seed)


def write_safetensors(path, tensors):
    """Minimal safetensors writer: 8-byte header length, JSON header, data."""
    header = {}
    offset = 0
    blobs = []
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        blobs.append(arr.tobytes())
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + arr.nbytes],
        }
        offset += arr.nbytes
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)


def rms_norm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)

    g = rng(7)
    t = {}

    def mat(*shape, scale=0.3):
        return (g.standard_normal(shape) * scale).astype(np.float32)

    t["wte"] = mat(VOCAB, D, scale=0.5)
    t["final_norm"] = (1.0 + mat(D, scale=0.05)).astype(np.float32)

    for i in range(N_LAYER):
        p = f"l{i}."
        t[p + "attn_norm"] = (1.0 + mat(D, scale=0.05)).astype(np.float32)
        t[p + "attn_q"] = mat(D, D)
        t[p + "attn_k"] = mat(D, D)
        t[p + "attn_v"] = mat(D, D)
        t[p + "attn_o"] = mat(D, D)
        t[p + "mlp_norm"] = (1.0 + mat(D, scale=0.05)).astype(np.float32)
        # Router: deliberately non-uniform so different tokens win different
        # experts. A zero-mean router of this width would send most tokens to
        # the same two experts and the gate would not exercise the sparse path.
        t[p + "router"] = mat(E, D, scale=1.0)
        t[p + "expert_gate"] = mat(E, N_FF, D)
        t[p + "expert_up"] = mat(E, N_FF, D)
        t[p + "expert_down"] = mat(E, D, N_FF)

    write_safetensors(os.path.join(OUT_DIR, "weights.safetensors"), t)

    # ── numpy reference ────────────────────────────────────────────────────
    prompt = [3, 1, 4, 1, 5]
    T = len(prompt)

    x = t["wte"][prompt].copy()
    x = x.astype(np.float64)

    # The reference forward runs attention as well as the sparse FFN, because a
    # gate that skipped one would not catch a sparse path that broke the
    # residual stream. It is 1 head of full width over the whole prefix with a
    # causal mask, which is what n_head=1 / head_dim=D degenerate to.
    def rope(x, base, offset, d):
        # half-split (GPT-NeoX), matching rope_traditional=0
        out = np.empty_like(x)
        half = d // 2
        pos = np.arange(offset, offset + x.shape[0])[:, None]
        freqs = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
        ang = pos * freqs[None, :]
        cos = np.cos(ang)
        sin = np.sin(ang)
        a = x[:, :half]
        b = x[:, half:]
        out[:, :half] = a * cos - b * sin
        out[:, half:] = a * sin + b * cos
        return out

    def attn(x, ly, eps, base):
        T = x.shape[0]
        xn = rms_norm(x, ly["attn_norm"], eps)
        q = xn @ ly["attn_q"].T
        k = xn @ ly["attn_k"].T
        v = xn @ ly["attn_v"].T
        q = rope(q, base, 0, D)
        k = rope(k, base, 0, D)
        # 1 head, full width, so [T,D] -> [1,1,T,D]
        qb = q[None, None, :, :]
        kb = k[None, None, :, :]
        vb = v[None, None, :, :]
        scores = qb @ np.swapaxes(kb, -1, -2) / np.sqrt(D)
        mask = np.triu(np.full((T, T), -np.inf), k=1)
        scores = scores + mask
        w = softmax(scores)
        ctx = (w @ vb)[0, 0]
        return ctx @ ly["attn_o"].T

    def moe(x, ly, eps, k):
        """Sparse SwiGLU. Returns (out, chosen_ids, normalised_weights)."""
        T = x.shape[0]
        hn = rms_norm(x, ly["mlp_norm"], eps)
        logits = hn @ ly["router"].T                      # [T,E]
        probs = softmax(logits)
        # top-k by value, descending. argsort is enough for a reference.
        order = np.argsort(-probs, axis=1)[:, :k]         # [T,k]
        wts = np.take_along_axis(probs, order, axis=1)    # [T,k]
        wts = wts / np.sum(wts, axis=1, keepdims=True)    # renormalise
        out = np.zeros_like(x)
        for ti in range(T):
            for j in range(k):
                e = order[ti, j]
                hn_t = hn[ti]
                gate = silu(hn_t @ ly["expert_gate"][e].T)
                up = hn_t @ ly["expert_up"][e].T
                y = (gate * up) @ ly["expert_down"][e].T
                out[ti] += wts[ti, j] * y
        return out, order, wts

    out, chosen, wts = None, None, None
    for i in range(N_LAYER):
        p = f"l{i}."
        ly = {kk[len(p):]: vv for kk, vv in t.items() if kk.startswith(p)}
        ly = {kk: vv.astype(np.float64) for kk, vv in ly.items()}
        x = x + attn(x, ly, EPS, ROPE_BASE)
        moe_out, chosen, wts = moe(x, ly, EPS, K)
        x = x + moe_out

    xf = rms_norm(x, t["final_norm"].astype(np.float64), EPS)
    logits = xf @ t["wte"].T.astype(np.float64)

    with open(os.path.join(OUT_DIR, "expected.txt"), "w") as f:
        f.write(f"# prompt {' '.join(str(p) for p in prompt)}\n")
        f.write(f"# top_k {K}\n")
        f.write("# logits (last row)\n")
        for v in logits[-1]:
            f.write(f"{v:.9e}\n")
        f.write("# chosen expert ids, one row per token\n")
        for row in chosen:
            f.write(" ".join(str(int(e)) for e in row) + "\n")
        f.write("# renormalised weights, one row per token\n")
        for row in wts:
            f.write(" ".join(f"{v:.9e}" for v in row) + "\n")

    print(f"wrote {OUT_DIR}/weights.safetensors ({len(t)} tensors)")
    print(f"wrote {OUT_DIR}/expected.txt")
    print(f"chosen experts: {chosen.tolist()}")


if __name__ == "__main__":
    main()
