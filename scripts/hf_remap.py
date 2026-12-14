#!/usr/bin/env python3
"""Rewrite a Hugging Face Qwen checkpoint into the key layout lib/nn.ionic reads.

What problem this solves
------------------------
`lib/nn.ionic` reads a flat dict with keys `wte`, `final_norm`, `lm_head` and
`l<i>.attn_q` etc. A published checkpoint uses the Hugging Face module names —
`model.layers.0.self_attn.q_proj.weight` — so pointing the runner at one does not
work, and no amount of forward-pass correctness helps. This is that missing step.

What it does
------------
Reads `config.json` and the (possibly sharded) `*.safetensors` files from an input
directory and writes one `weights.safetensors` plus a `config.json` in the layout
the runner expects, into an output directory.

The key map, for the Qwen2/Qwen3 family:

    model.embed_tokens.weight                    -> wte
    model.norm.weight                            -> final_norm
    lm_head.weight                               -> lm_head   (only if untied)
    model.layers.<i>.input_layernorm.weight      -> l<i>.attn_norm
    model.layers.<i>.self_attn.q_proj.weight     -> l<i>.attn_q
    model.layers.<i>.self_attn.k_proj.weight     -> l<i>.attn_k
    model.layers.<i>.self_attn.v_proj.weight     -> l<i>.attn_v
    model.layers.<i>.self_attn.o_proj.weight     -> l<i>.attn_o
    model.layers.<i>.post_attention_layernorm.weight -> l<i>.mlp_norm
    model.layers.<i>.mlp.gate_proj.weight        -> l<i>.mlp_gate
    model.layers.<i>.mlp.up_proj.weight          -> l<i>.mlp_up
    model.layers.<i>.mlp.down_proj.weight        -> l<i>.mlp_down

Anything else is reported and dropped rather than silently ignored: a checkpoint
carrying extra tensors (a rotary embedding table, an attention bias) is telling
you the runner does not implement that model, and finding out here is cheaper
than finding out from wrong logits.

The four config fields that trip people up
------------------------------------------
Three of the four are read straight from config.json; the fourth is a judgement
this script makes and records so it is reviewable:

  * `num_key_value_heads` -> `n_kv_head`. This is the GQA field. Qwen2.5-7B has 28
    query heads and 4 KV heads.
  * `head_dim` -> `head_dim`. Absent on Qwen2.5 (where it really is
    hidden_size/heads), present and DIFFERENT on Qwen3 (2560/32 = 80, but 128).
    Written as 0 when absent so the runner derives it.
  * `tie_word_embeddings` -> `tie_embeddings`. Note this is per-checkpoint, not
    per-family: Qwen2.5-1.5B and Qwen3-4B tie, Qwen2.5-7B does not.
  * `rope_traditional` -> 0 for this family. Qwen uses the half-split (GPT-NeoX)
    rotation, which MLX calls traditional=0. That is an inference from the
    architecture, not a config key — HF does not store it — so it is written
    explicitly and can be overridden with --rope-traditional.

Usage
-----
    python3 scripts/hf_remap.py <hf-model-dir> <out-dir> [--rope-traditional 0]

    # e.g.
    python3 scripts/hf_remap.py ~/models/Qwen2.5-1.5B-Instruct testdata/qwen25_1.5b

Then point a program at <out-dir>/weights.safetensors with an NnConfig built from
<out-dir>/config.json.

No third-party dependency: safetensors is read and written directly, since a
remap is a copy and `pip install safetensors` for a byte shuffle is not worth it.
"""
import argparse
import json
import os
import struct
import sys


# ── safetensors I/O ──────────────────────────────────────────────────────────
DTYPE_SIZE = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1,
}


def read_safetensors(path):
    """Return (header, raw_bytes). Tensors are (dtype, shape, start, end) offsets
    into the raw byte blob; nothing is decoded here, because a remap only needs
    to move bytes."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    return header, blob


def write_safetensors(path, tensors):
    """tensors: list of (name, dtype, shape, bytes). Written in the given order so
    the output is byte-stable for a given input."""
    header = {}
    blobs = []
    off = 0
    for name, dtype, shape, data in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [off, off + len(data)],
        }
        blobs.append(data)
        off += len(data)
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


# ── Key mapping ─────────────────────────────────────────────────────────────
def remap_key(name):
    """HF tensor name -> runner name, or None if this script does not know it.

    Ordering matters only for readability; each branch is an exact prefix match on
    `model.layers.` so nothing is ambiguous.
    """
    if name == "model.embed_tokens.weight":
        return "wte"
    if name == "model.norm.weight":
        return "final_norm"
    if name == "lm_head.weight":
        return "lm_head"

    prefix = "model.layers."
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix):]
    dot = rest.find(".")
    if dot < 0:
        return None
    try:
        layer = int(rest[:dot])
    except ValueError:
        return None
    tail = rest[dot + 1:]

    tail_map = {
        "input_layernorm.weight": "attn_norm",
        "self_attn.q_proj.weight": "attn_q",
        "self_attn.k_proj.weight": "attn_k",
        "self_attn.v_proj.weight": "attn_v",
        "self_attn.o_proj.weight": "attn_o",
        "post_attention_layernorm.weight": "mlp_norm",
        "mlp.gate_proj.weight": "mlp_gate",
        "mlp.up_proj.weight": "mlp_up",
        "mlp.down_proj.weight": "mlp_down",
    }
    if tail in tail_map:
        return f"l{layer}.{tail_map[tail]}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", help="Hugging Face model directory (config.json + *.safetensors)")
    ap.add_argument("dst", help="output directory for the remapped checkpoint")
    ap.add_argument("--rope-traditional", default="0",
                    help="1 = interleaved rotation, 0 = half-split/GPT-NeoX. "
                         "Qwen uses 0; the value is recorded in the output config.")
    ap.add_argument("--keep-unmapped", action="store_true",
                    help="copy tensors this script does not recognise instead of "
                         "failing. Use only if you know the runner ignores them.")
    args = ap.parse_args()

    cfg_path = os.path.join(args.src, "config.json")
    if not os.path.isfile(cfg_path):
        print(f"error: no config.json in {args.src}", file=sys.stderr)
        return 1
    with open(cfg_path) as f:
        hf = json.load(f)

    shards = sorted(
        os.path.join(args.src, n)
        for n in os.listdir(args.src)
        if n.endswith(".safetensors")
    )
    if not shards:
        print(f"error: no *.safetensors in {args.src}", file=sys.stderr)
        return 1

    # ── collect every tensor, shard by shard ─────────────────────────────────
    #
    # Shards are concatenated in name order, which puts model-00001 before
    # model-00002 and so on. A single-file checkpoint is the one-element case.
    out = {}          # runner name -> (dtype, shape, bytes)
    unmapped = []
    for shard in shards:
        header, blob = read_safetensors(shard)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dst_name = remap_key(name)
            start, end = info["data_offsets"]
            data = blob[start:end]
            if dst_name is None:
                unmapped.append((name, info["dtype"], info["shape"], data, shard))
                continue
            if dst_name in out:
                print(f"error: duplicate output key {dst_name} "
                      f"(from {name} in {shard})", file=sys.stderr)
                return 1
            out[dst_name] = (info["dtype"], info["shape"], data)

    if unmapped:
        names = ", ".join(n for n, *_ in unmapped[:6])
        more = "" if len(unmapped) <= 6 else f" (+{len(unmapped) - 6} more)"
        if not args.keep_unmapped:
            print(f"error: {len(unmapped)} tensor(s) this runner does not use: "
                  f"{names}{more}", file=sys.stderr)
            print("       The runner would silently drop them, which usually means "
                  "the model needs something it does not implement (an attention "
                  "bias, a rotary table, a different architecture). Pass "
                  "--keep-unmapped to copy them anyway.", file=sys.stderr)
            return 1
        for name, dtype, shape, data, shard in unmapped:
            out[name] = (dtype, shape, data)

    # ── sanity: the shapes the runner will rely on ───────────────────────────
    n_layer = hf["num_hidden_layers"]
    n_head = hf["num_attention_heads"]
    n_kv = hf.get("num_key_value_heads", n_head)
    hidden = hf["hidden_size"]
    head_dim = hf.get("head_dim", 0)
    tie = 1 if hf.get("tie_word_embeddings", False) else 0

    missing = []
    for i in range(n_layer):
        for k in ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_o",
                  "mlp_norm", "mlp_gate", "mlp_up", "mlp_down"):
            if f"l{i}.{k}" not in out:
                missing.append(f"l{i}.{k}")
    for k in ("wte", "final_norm"):
        if k not in out:
            missing.append(k)
    if missing:
        print(f"error: {len(missing)} expected tensor(s) missing, e.g. "
              f"{', '.join(missing[:5])}", file=sys.stderr)
        return 1

    # If the checkpoint is untied the runner needs an lm_head; if it is tied there
    # should be none, and wte doubles as the head.
    if tie == 0 and "lm_head" not in out:
        print("error: config says tie_word_embeddings=false but no lm_head.weight "
              "is present", file=sys.stderr)
        return 1
    if tie == 1 and "lm_head" in out:
        # Some tied checkpoints still ship an lm_head identical to wte. Keeping it
        # is harmless (the runner ignores it when tied) but it doubles 300+ MB, so
        # drop it and say so.
        print("note: checkpoint is tied; dropping lm_head.weight (wte doubles as "
              "the head)")
        del out["lm_head"]

    eff_head = head_dim if head_dim else hidden // n_head
    if eff_head * n_kv > hidden and eff_head * n_kv != hidden:
        print(f"warning: n_kv_head*head_dim = {n_kv * eff_head}, which is not "
              f"hidden_size = {hidden}. That is legal for GQA but unusual; check "
              f"the config.", file=sys.stderr)

    # ── write ────────────────────────────────────────────────────────────────
    os.makedirs(args.dst, exist_ok=True)
    tensors = [(name, dt, sh, data) for name, (dt, sh, data) in out.items()]
    write_safetensors(os.path.join(args.dst, "weights.safetensors"), tensors)

    runner_cfg = {
        "n_layer": n_layer,
        "n_head": n_head,
        "n_kv_head": n_kv,
        "n_embd": hidden,
        "head_dim": head_dim,          # 0 means "derive as n_embd / n_head"
        "n_ff": hf["intermediate_size"],
        "vocab": hf["vocab_size"],
        "eps": hf["rms_norm_eps"],
        "rope_base": float(hf.get("rope_theta", 10000.0)),
        "tie_embeddings": tie,
        "rope_traditional": int(args.rope_traditional),
        "source": os.path.abspath(args.src),
    }
    with open(os.path.join(args.dst, "config.json"), "w") as f:
        json.dump(runner_cfg, f, indent=2)
        f.write("\n")

    print(f"wrote {args.dst}/weights.safetensors ({len(tensors)} tensors)")
    print(f"wrote {args.dst}/config.json")
    print(f"  n_layer={n_layer} n_head={n_head} n_kv_head={n_kv} "
          f"head_dim={eff_head}{' (derived)' if not head_dim else ''} "
          f"tied={bool(tie)} rope_traditional={args.rope_traditional}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
