"""Cache-aware expert planner for MoE inference: simulation on OLMoE-1B-7B (MLX).

Idea: each MoE layer keeps a small LFU cache of experts "in RAM"; every expert not in
the cache must be read from SSD. Instead of always running the router's top-8, the
planner always uses the experts already cached, and reads a cold expert from SSD only
when its routing weight is large enough (>= tau). The baseline it must beat is the
cache-oblivious reduction: always run the top-k (k < 8), whatever is cached.

Quality is measured against the unmodified model (k=8) on the same tokens:
KL(full || variant), agreement of the argmax token, and perplexity of the text.
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models import olmoe

MODEL = "models/olmoe-mlx"


class Policy:
    """Decides, token by token, which of the router's top-k experts to run."""

    def __init__(self, n_layers, n_experts, kind="full", cap=16, k=8, tau=0.0, min_k=1, renorm=True):
        self.n_layers, self.n_experts = n_layers, n_experts
        self.kind, self.cap, self.k, self.tau, self.min_k, self.renorm = kind, cap, k, tau, min_k, renorm
        self.reset()

    def reset(self):
        self.cache = [set() for _ in range(self.n_layers)]
        self.freq = np.zeros((self.n_layers, self.n_experts), dtype=np.int64)
        self.loads = 0  # experts read from SSD (counted tokens only)
        self.used = 0   # experts actually run (counted tokens only)
        self.tokens = 0  # counted (token, layer) pairs / n_layers
        self.count_from = 0  # positions before this index are the prompt: not counted

    def _evict_insert(self, layer, e, protect):
        cache = self.cache[layer]
        if len(cache) >= self.cap:
            candidates = [c for c in cache if c not in protect] or list(cache)
            victim = min(candidates, key=lambda c: self.freq[layer, c])
            cache.discard(victim)
        cache.add(e)

    def decide(self, layer, idx, sc):
        """idx, sc: (N, k) experts sorted by routing weight, and their weights."""
        N, K = idx.shape
        mask = np.zeros((N, K), dtype=np.float32)
        cache = self.cache[layer]
        for t in range(N):
            row = idx[t]
            self.freq[layer, row] += 1  # demand, whether or not we run it
            if self.kind == "full":
                use = list(range(K))
            elif self.kind == "topk":
                use = list(range(self.k))
            elif self.kind == "planner":
                use = [j for j in range(K)
                       if j < self.min_k or row[j] in cache or sc[t, j] >= self.tau]
            else:
                raise ValueError(self.kind)
            counted = t >= self.count_from
            chosen = {int(row[j]) for j in use}
            for j in use:
                e = int(row[j])
                if e not in cache:
                    if counted:
                        self.loads += 1
                    self._evict_insert(layer, e, chosen)
            mask[t, use] = 1.0
            if counted:
                self.used += len(use)
                if layer == 0:
                    self.tokens += 1
        return mask


POLICY: Policy = None


def moe_call(self, x):
    B, L, D = x.shape
    x_flat = x.reshape(-1, D)
    w = mx.softmax(self.gate(x_flat), axis=1, precise=True)
    k = self.top_k
    idx = mx.argsort(-w, axis=-1)[..., :k]  # sorted, strongest first
    sc = mx.take_along_axis(w, idx, axis=-1)
    mask = mx.array(POLICY.decide(self.layer_id, np.array(idx), np.array(sc)))
    kept = sc * mask
    if POLICY.renorm:  # give the kept experts the total weight of the full top-k
        kept = kept * (sc.sum(-1, keepdims=True) / kept.sum(-1, keepdims=True))
    y = self.switch_mlp(x_flat, idx)
    y = (y * kept[..., None]).sum(axis=-2)
    return y.reshape(B, L, D)


olmoe.OlmoeSparseMoeBlock.__call__ = moe_call


def expert_bytes(model):
    mlp = model.model.layers[0].mlp.switch_mlp
    total = 0
    for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        for name in ("weight", "scales", "biases"):
            a = getattr(proj, name, None)
            if a is not None:
                total += a.nbytes
    return total / model.model.layers[0].mlp.num_experts


def run(model, samples, policy):
    """Teacher-forced pass over every sample; returns logprobs of response positions."""
    global POLICY
    POLICY = policy
    policy.reset()
    outs = []
    for s in samples:
        policy.count_from = len(s["prompt_ids"]) - 1
        ids = mx.array(s["prompt_ids"] + s["text_ids"])[None]
        logits = model(ids[:, :-1])[0, policy.count_from:]
        outs.append(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
        mx.eval(outs[-1])
    return outs


def compare(ref, var, samples):
    kl, agree, nll, n = 0.0, 0, 0.0, 0
    for r, v, s in zip(ref, var, samples):
        kl += float((mx.exp(r) * (r - v)).sum())
        agree += int((r.argmax(-1) == v.argmax(-1)).sum())
        tgt = mx.array(s["text_ids"])
        nll += float(-mx.take_along_axis(v, tgt[:, None], axis=-1).sum())
        n += r.shape[0]
    return {"kl": kl / n, "agree": agree / n, "ppl": float(np.exp(nll / n))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="16,32", help="experts cached per layer (of 64)")
    ap.add_argument("--out", default="data/results.json")
    args = ap.parse_args()

    model, tok = load(MODEL)
    layers = model.model.layers
    for i, layer in enumerate(layers):
        layer.mlp.layer_id = i
    n_layers, n_exp = len(layers), layers[0].mlp.num_experts
    eb = expert_bytes(model)
    print(f"{n_layers} layers x {n_exp} experts, {eb/1e6:.2f} MB per expert (4-bit)")

    corpus = json.load(open("data/corpus.json"))
    samples = [{"domain": c["domain"],
                "prompt_ids": tok.encode(c["prompt"], add_special_tokens=False),
                "text_ids": tok.encode(c["text"], add_special_tokens=False)} for c in corpus]

    ref = run(model, samples, Policy(n_layers, n_exp, "full", cap=n_exp))
    results = []
    for cap in [int(c) for c in args.caps.split(",")]:
        configs = [("full", dict(kind="full"))]
        configs += [(f"top-{k}", dict(kind="topk", k=k)) for k in (6, 4, 3, 2)]
        configs += [(f"plan τ={t}", dict(kind="planner", tau=t)) for t in (0.02, 0.05, 0.08, 0.12, 0.2)]
        configs += [(f"plan τ={t} min2", dict(kind="planner", tau=t, min_k=2)) for t in (0.08, 0.2)]
        for name, cfg in configs:
            t0 = time.time()
            p = Policy(n_layers, n_exp, cap=cap, **cfg)
            q = compare(ref, run(model, samples, p), samples)
            per_tok = p.loads / p.tokens
            r = {"cap": cap, "name": name, **cfg, **q,
                 "loads_per_tok": per_tok, "mb_per_tok": per_tok * eb / 1e6,
                 "experts_per_tok": p.used / p.tokens}
            results.append(r)
            print(f"cap={cap:2d} {name:16s} loads/tok={per_tok:6.1f} ({r['mb_per_tok']:6.1f} MB)"
                  f"  experts/tok={r['experts_per_tok']:6.1f}  KL={q['kl']:.4f}"
                  f"  agree={q['agree']*100:5.1f}%  ppl={q['ppl']:.3f}  [{time.time()-t0:.0f}s]")
    json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
