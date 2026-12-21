"""Benchmark on a model larger than what fits comfortably in RAM (run with SGBD_MODEL=qwen3).

The full model can't be run in RAM, so the reference is the engine itself with tau=0:
every expert the router asks for, at 4 bits, which is mathematically the original model.
"""
import argparse
import json

import mlx.core as mx

from bench import quality, session
from common import DATA, corpus, load_model
from engine import Engine, Store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-mb", type=int, default=5000)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--policy", default=None, help="run exact + planner configs with this cache policy only")
    args = ap.parse_args()

    mx.set_cache_limit(256 * 1024 * 1024)
    model, tok = load_model(lazy=True)
    ev = corpus(tok, "eval")
    for s in ev:
        s["text_ids"] = s["text_ids"][: args.tokens + 1]
    store = Store()
    P = args.pool_mb
    configs = [
        ("exact: LFU + parallel reads, τ=0", dict(policy="lfu", parallel=4)),
        ("naive: LRU, read on demand, τ=0", dict(policy="lru")),
        ("planner τ=0.04", dict(policy="lfu", parallel=4, tau=0.04)),
        ("planner τ=0.06", dict(policy="lfu", parallel=4, tau=0.06)),
    ]
    if args.policy:
        pol = args.policy
        configs = [(f"exact: {pol.upper()} + parallel reads, τ=0", dict(policy=pol, parallel=4)),
                   (f"{pol.upper()} planner τ=0.04", dict(policy=pol, parallel=4, tau=0.04)),
                   (f"{pol.upper()} planner τ=0.06", dict(policy=pol, parallel=4, tau=0.06))]
    out_name = f"bench_big_{args.policy}.json" if args.policy else "bench_big.json"
    results, refs = [], None
    for name, cfg in configs:
        eng = Engine(model, store, pool_mb=P, prefetch=False, **cfg)
        outs, st = session(eng, ev)
        if refs is None:
            refs = outs
        q = quality(refs, outs, ev)
        n = st["steps"]
        r = {"name": name, **cfg, "tok_s": n / st["time"], "mb_tok": st["bytes"] / n / 1e6,
             "ios_tok": st["ios"] / n, "stall_ms_tok": st["stall_ms"] / n,
             "experts_tok": st["experts_run"] / n, **q}
        results.append(r)
        print(f"{name:40s} {r['tok_s']:5.1f} tok/s  {r['mb_tok']:6.1f} MB/tok  stall {r['stall_ms_tok']:6.1f} ms/tok"
              f"  experts {r['experts_tok']:5.1f}  KL {q['kl']:.4f}  agree {q['agree']*100:5.1f}%", flush=True)
        del eng
        mx.clear_cache()
    json.dump({"pool_mb": P, "results": results}, open(DATA / out_name, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
