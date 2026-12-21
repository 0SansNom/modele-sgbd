"""Benchmark: add the DBMS mechanisms one by one and measure real speed and quality.

Quality is measured against the unmodified model (all experts, 4-bit, in RAM) on the held-out
split: KL(full || engine), agreement of the most likely token, perplexity of the text.
Speed is real: experts are read from SSD with the page cache bypassed.
"""
import argparse
import json
import time
from collections import defaultdict

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

from common import DATA, corpus, load_model
from engine import Engine, Store


def reference(model, samples):
    """Log-probs of the stock model, and its decode speed with everything in RAM."""
    refs, dt, steps = [], 0.0, 0
    for s in samples:
        ids = mx.array(s["prompt_ids"] + s["text_ids"])[None]
        lg = model(ids[:, :-1])[0, len(s["prompt_ids"]) - 1:]
        refs.append(lg - mx.logsumexp(lg, axis=-1, keepdims=True))
        cache = make_prompt_cache(model)
        mx.eval(model(mx.array(s["prompt_ids"])[None], cache))
        for tok in s["text_ids"][:-1]:
            t0 = time.perf_counter()
            mx.eval(model(mx.array([[tok]]), cache))
            dt += time.perf_counter() - t0
            steps += 1
    mx.eval(refs)
    return refs, steps / dt


def quality(refs, outs, samples):
    kl = agree = nll = n = 0.0
    for r, v, s in zip(refs, outs, samples):
        kl += float((mx.exp(r) * (r - v)).sum())
        agree += int((r.argmax(-1) == v.argmax(-1)).sum())
        nll += float(-mx.take_along_axis(v, mx.array(s["text_ids"])[:, None], axis=-1).sum())
        n += r.shape[0]
    return {"kl": kl / n, "agree": agree / n, "ppl": float(np.exp(nll / n))}


def session(engine, samples):
    outs, tot = [], defaultdict(float)
    for s in samples:
        lp, st = engine.teacher_force(s["prompt_ids"], s["text_ids"])
        mx.eval(lp)
        outs.append(lp)
        for k, v in st.items():
            tot[k] += v
    return outs, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-mb", type=int, default=1200)
    ap.add_argument("--tau", type=float, default=0.04)
    ap.add_argument("--out", default=str(DATA / "bench.json"))
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--skip-learn", action="store_true")
    args = ap.parse_args()

    mx.set_cache_limit(256 * 1024 * 1024)
    model, tok = load_model()
    ev, prof = corpus(tok, "eval"), corpus(tok, "profile")
    refs, ram_tps = reference(model, ev)
    print(f"stock mlx-lm, all 3.6 GB of experts in RAM: {ram_tps:.1f} tok/s")
    store = Store()
    P = args.pool_mb

    if not args.skip_learn:  # learn this user's usage on the profile split, as a past session
        learn = Engine(model, store, pool_mb=P, policy="lfu", prefetch=False)
        session(learn, prof)
        learn.save_usage()

    tau = args.tau
    base = dict(policy="lfu", prefetch=False, parallel=4)
    round2 = [
        ("2 LFU cache (baseline)", dict(policy="lfu", prefetch=False), False),
        ("A LFU + parallel reads", dict(base), False),
        ("B A + planner τ=0.04", dict(base, tau=0.04), False),
        ("C B + 4/3-bit versions", dict(base, tau=0.04, multiversion=True), False),
        ("D C + cautious prefetch", dict(base, tau=0.04, multiversion=True, prefetch=True,
                                              prefetch_m=4, prefetch_min_p=0.15), False),
        ("E C + promotion + prewarm", dict(base, tau=0.04, multiversion=True, promote=True), True),
        ("F C with τ=0.06", dict(base, tau=0.06, multiversion=True), False),
        ("G C with τ=0.08", dict(base, tau=0.08, multiversion=True), False),
    ]
    configs = [
        ("engine, all experts in RAM", dict(pool_mb=8000, prefetch=False), True),
        ("1 naive: LRU cache, read on demand", dict(policy="lru", prefetch=False), False),
        ("2 + LFU cache with aging", dict(policy="lfu", prefetch=False), False),
        ("3 + lookahead prefetch", dict(policy="lfu", prefetch=True), False),
        (f"4 + cost-based planner τ={tau}", dict(policy="lfu", prefetch=True, tau=tau), False),
        ("5 + multiple versions 4/3-bit", dict(policy="lfu", prefetch=True, tau=tau, multiversion=True), False),
        ("6 + hot expert promotion", dict(policy="lfu", prefetch=True, tau=tau, multiversion=True, promote=True), False),
        ("7 + usage-based prewarm", dict(policy="lfu", prefetch=True, tau=tau, multiversion=True, promote=True), True),
    ]
    round3 = [
        ("C planner τ=0.04 (baseline)", dict(base, tau=0.04, multiversion=True), False),
        ("H C + prewarm (scaled-down prior)", dict(base, tau=0.04, multiversion=True), True),
        ("I H + promotion", dict(base, tau=0.04, multiversion=True, promote=True), True),
        ("J H + cautious prefetch", dict(base, tau=0.04, multiversion=True, prefetch=True,
                                             prefetch_m=4, prefetch_min_p=0.15), True),
    ]
    if args.round == 2:
        configs = round2
    if args.round == 3:
        configs = round3
    results = []
    for name, cfg, warm in configs:
        cfg = {"pool_mb": P, **cfg}
        eng = Engine(model, store, **cfg)
        warm_info = eng.prewarm() if warm else (0, 0.0)
        eng.reset_stats()
        outs, st = session(eng, ev)
        q = quality(refs, outs, ev)
        steps = st["steps"]
        r = {"name": name, **{k: v for k, v in cfg.items()}, "prewarm": warm,
             "prewarm_experts": warm_info[0], "prewarm_s": warm_info[1],
             "tok_s": steps / st["time"], "mb_tok": st["bytes"] / steps / 1e6,
             "ios_tok": st["ios"] / steps, "stall_ms_tok": st["stall_ms"] / steps,
             "experts_tok": st["experts_run"] / steps, "lowbit_share": st["lowbit_run"] / max(st["experts_run"], 1),
             "prefetch_issued_tok": st["prefetch_issued"] / steps,
             "prefetch_useful": st["prefetch_used"] / max(st["prefetch_issued"], 1),
             "promotions": st["promotions"], **q}
        results.append(r)
        print(f"{name:42s} {r['tok_s']:6.1f} tok/s  {r['mb_tok']:6.1f} MB/tok  {r['ios_tok']:5.1f} IO/tok"
              f"  stall {r['stall_ms_tok']:5.1f} ms/tok  experts {r['experts_tok']:5.1f}"
              f"  3-bit {r['lowbit_share']*100:4.1f}%  useful prefetch {r['prefetch_useful']*100:4.0f}%"
              f"  KL {q['kl']:.4f}  agree {q['agree']*100:5.1f}%", flush=True)
    json.dump({"ram_tps": ram_tps, "pool_mb": P, "results": results}, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
