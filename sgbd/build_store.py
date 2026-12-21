"""Build the on-SSD expert store: one heap file + an index, like a table with a clustered layout.

- Layout: inside each layer, experts are ordered along the co-activation graph (greedy chain:
  start from the most used expert, then always append its strongest unplaced neighbour), so
  experts used together sit side by side and can be read in one request.
- Multi-version storage: every expert is stored twice, at 4 bits (original) and at a lower
  precision. The planner picks the version per token, like a DBMS choosing between a full
  table and a compressed summary.

Writes data/store/experts.bin and data/store/index.json.
"""
import argparse
import json
import zlib

import mlx.core as mx
import numpy as np

from common import DATA, load_model

PROJ = ("gate_proj", "up_proj", "down_proj")
PARTS = ("weight", "scales", "biases")


def chain_order(coact, freq):
    E = len(freq)
    order, left = [int(np.argmax(freq))], set(range(E))
    left.discard(order[0])
    while left:
        last = order[-1]
        nxt = max(left, key=lambda e: (coact[last, e], freq[e]))
        order.append(nxt); left.discard(nxt)
    return order


def expert_arrays(switch, e, bits, gs):
    """The three projections of expert e, quantized at `bits` (requantized from 4-bit)."""
    out = {}
    for p in PROJ:
        lin = getattr(switch, p)
        w, s, b = lin.weight[e], lin.scales[e], lin.biases[e]
        if bits != lin.bits:
            full = mx.dequantize(w, s, b, group_size=gs, bits=lin.bits)
            w, s, b = mx.quantize(full, group_size=gs, bits=bits)
        out[p] = (w, s, b)
    return out


def rel_error(switch, e, bits, gs, x):
    """Relative error of the expert's output when stored at `bits` instead of 4."""
    def run(a):
        q = lambda p, v: mx.quantized_matmul(v, *a[p], transpose=True, group_size=gs, bits=bits_of[p])
        g, u = q("gate_proj", x), q("up_proj", x)
        return q("down_proj", mx.sigmoid(g) * g * u)
    bits_of = {p: 4 for p in PROJ}
    ref = run(expert_arrays(switch, e, 4, gs))
    bits_of = {p: bits for p in PROJ}
    low = run(expert_arrays(switch, e, bits, gs))
    return float(mx.linalg.norm(low - ref) / mx.linalg.norm(ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low-bits", type=int, default=3)
    ap.add_argument("--layout", default="graph", choices=["graph", "natural"])
    ap.add_argument("--no-low", action="store_true", help="store only the 4-bit version")
    args = ap.parse_args()

    model, _ = load_model(lazy=True)
    layers = model.model.layers
    gs = layers[0].mlp.switch_mlp.gate_proj.group_size
    if args.layout == "graph":
        prof = np.load(DATA / "profile.npz")
    if not args.no_low:
        mx.random.seed(0)
        x = mx.random.normal((32, model.args.hidden_size)) * 0.5
        for bits in (2, 3):
            err = np.mean([rel_error(layers[l].mlp.switch_mlp, e, bits, gs, x) for l in (0, 8, 15) for e in (0, 21, 42)])
            print(f"{bits}-bit expert output error vs 4-bit: {err*100:.1f}%")

    store = DATA / "store"; store.mkdir(exist_ok=True)
    low = None if args.no_low else args.low_bits
    index = {"group_size": gs, "low_bits": low, "layout": args.layout, "experts": {}}
    raw = comp = 0
    with open(store / "experts.bin", "wb") as f:
        for l, layer in enumerate(layers):
            sw = layer.mlp.switch_mlp
            order = (chain_order(prof["coact"][l], prof["freq"][l]) if args.layout == "graph"
                     else list(range(layer.mlp.num_experts)))
            for bits in (4,) if low is None else (4, low):  # each version clustered on its own
                for e in order:
                    arrs = expert_arrays(sw, e, bits, gs)
                    entry = {"offset": f.tell(), "parts": []}
                    for p in PROJ:
                        for name, a in zip(PARTS, arrs[p]):
                            raw_a = a.view(mx.uint16) if a.dtype == mx.bfloat16 else a  # numpy has no bf16
                            buf = np.array(raw_a).tobytes()
                            entry["parts"].append([p, name, list(a.shape), str(a.dtype).split(".")[-1], len(buf)])
                            f.write(buf)
                            if l == 0 and bits == 4 and e == order[0]:
                                raw += len(buf); comp += len(zlib.compress(buf, 1))
                    entry["nbytes"] = f.tell() - entry["offset"]
                    index["experts"][f"{l}/{e}/{bits}"] = entry
            layer.mlp.switch_mlp = None  # free this layer's experts before the next one
            mx.clear_cache()
            print(f"layer {l:2d} written", flush=True)
    json.dump(index, open(store / "index.json", "w"))
    size = (store / "experts.bin").stat().st_size
    e4 = index["experts"]["0/0/4"]["nbytes"]
    print(f"\nstore: {size/1e9:.2f} GB, expert 4-bit {e4/1e6:.2f} MB")
    print(f"zlib on 4-bit weights saves {(1-comp/raw)*100:.1f}% (entropy coding)")


if __name__ == "__main__":
    main()
