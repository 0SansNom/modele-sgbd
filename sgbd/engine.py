"""Modèle-SGBD: an MoE inference engine that manages expert weights like a DBMS manages pages.

RAM holds only the "core" (attention, norms, routers, embeddings). Experts live on SSD in
the store built by build_store.py and go through:

- Store        heap file + index, reads with the OS page cache bypassed (F_NOCACHE), adjacent
               experts coalesced into one read (clustered layout from the co-activation graph).
- BufferPool   global budget in bytes, LRU or LFU with aging; a small staging ring for
               read-ahead so prefetched pages don't evict hot ones (as PostgreSQL's ring buffers).
- Prefetcher   while layer l runs, reads the experts layer l+1 will likely want, predicted
               by applying layer l+1's router to the current residual stream (lookahead).
- Planner      cost-based, per token and expert: run the 4-bit version, run the low-bit
               version, or skip, minimising  quality_loss + lambda * io_cost(state of the page).
- Usage stats  persisted between sessions; a new session pre-warms the pool with this user's
               hot experts (as pg_prewarm), and hot experts first served in low-bit are
               promoted to 4-bit in the background.
"""
import fcntl
import json
import os
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache

from common import DATA, lookahead, route

F_NOCACHE = 48  # macOS fcntl: do not keep this file's data in the page cache
NP = {"uint32": np.uint32, "float16": np.float16, "bfloat16": np.uint16}  # bf16 kept as raw bits


class Store:
    def __init__(self, path=DATA / "store"):
        meta = json.load(open(path / "index.json"))
        self.gs, self.low_bits, self.ix = meta["group_size"], meta["low_bits"], meta["experts"]
        self.fd = os.open(path / "experts.bin", os.O_RDONLY)
        fcntl.fcntl(self.fd, F_NOCACHE, 1)
        self.lock = threading.Lock()
        self.bytes_read = self.ios = 0

    def nbytes(self, key):
        return self.ix["%d/%d/%d" % key]["nbytes"]

    def read(self, keys):
        """Read several experts, merging those that are adjacent on disk into one request."""
        ents = sorted(((self.ix["%d/%d/%d" % k], k) for k in keys), key=lambda x: x[0]["offset"])
        out, i = {}, 0
        while i < len(ents):
            j, start = i, ents[i][0]["offset"]
            end = start + ents[i][0]["nbytes"]
            while j + 1 < len(ents) and ents[j + 1][0]["offset"] == end:
                j += 1
                end += ents[j][0]["nbytes"]
            buf = os.pread(self.fd, end - start, start)
            for ent, k in ents[i : j + 1]:
                o = ent["offset"] - start
                out[k] = buf[o : o + ent["nbytes"]]
            with self.lock:
                self.ios += 1
                self.bytes_read += end - start
            i = j + 1
        return out

    def read_parallel(self, keys, executor):
        """Split keys into runs that are contiguous on disk and read the runs concurrently."""
        ents = sorted(keys, key=lambda k: self.ix["%d/%d/%d" % k]["offset"])
        runs, cur = [], []
        for k in ents:
            if cur:
                prev = self.ix["%d/%d/%d" % cur[-1]]
                if self.ix["%d/%d/%d" % k]["offset"] != prev["offset"] + prev["nbytes"]:
                    runs.append(cur); cur = []
            cur.append(k)
        if cur:
            runs.append(cur)
        if len(runs) == 1:
            return self.read(runs[0])
        out = {}
        for f in [executor.submit(self.read, r) for r in runs]:
            out.update(f.result())
        return out

    def decode(self, key, buf):
        arrs, off, ent = {}, 0, self.ix["%d/%d/%d" % key]
        for proj, name, shape, dt, n in ent["parts"]:
            a = np.frombuffer(buf, dtype=NP[dt], count=n // np.dtype(NP[dt]).itemsize, offset=off)
            m = mx.array(a.reshape(shape))
            arrs.setdefault(proj, {})[name] = m.view(mx.bfloat16) if dt == "bfloat16" else m
            off += n
        return arrs


class BufferPool:
    def __init__(self, capacity, policy="lfu", staging=24, aging=1.01):
        self.capacity, self.policy, self.staging_cap = capacity, policy, staging
        self.main = OrderedDict()  # key -> (arrays, nbytes); order = recency
        self.staging = OrderedDict()
        self.used = 0
        self.freq = defaultdict(float)  # (layer, expert) -> aged request count
        self.inc, self.aging = 1.0, aging  # increment grows each token = exponential aging

    def tick(self):
        self.inc *= self.aging

    def request(self, l, e):
        self.freq[(l, e)] += self.inc

    def score(self, key):
        s = self.freq[(key[0], key[1])]
        return s if key[2] == 4 else s * 0.5

    def has(self, key):
        return key in self.main or key in self.staging

    def get(self, key):
        if key in self.main:
            self.main.move_to_end(key)
            return self.main[key][0]
        if key in self.staging:
            arrs, n = self.staging.pop(key)
            self.admit(key, arrs, n)
            return arrs
        return None

    def admit(self, key, arrs, n, pinned=(), only_if_better=False):
        if only_if_better and self.used + n > self.capacity:
            victim = self._victim(pinned)
            if victim is None or self.score(victim) >= self.score(key):
                return False
        while self.used + n > self.capacity and self.main:
            victim = self._victim(pinned)
            if victim is None:
                break
            self.used -= self.main.pop(victim)[1]
        self.main[key] = (arrs, n)
        self.used += n
        if key[2] == 4:  # a 4-bit copy makes any low-bit copy of the same expert redundant
            for k in [k for k in self.main if k[:2] == key[:2] and k[2] != 4]:
                self.used -= self.main.pop(k)[1]
        return True

    def stage(self, key, arrs, n):
        self.staging[key] = (arrs, n)
        while len(self.staging) > self.staging_cap:
            self.staging.popitem(last=False)

    def _victim(self, pinned):
        cands = [k for k in self.main if k not in pinned]
        if not cands:
            return None
        if self.policy == "lru":
            return cands[0]
        return min(cands, key=self.score)


class Engine:
    def __init__(self, model, store, pool_mb=1200, policy="lfu", prefetch=True, prefetch_m=12,
                 tau=0.0, multiversion=False, low_err=0.36, min_k=1, promote=False, bw_gbs=4.5,
                 parallel=0, prefetch_min_p=0.0):
        self.model, self.store = model, store
        self.layers = model.model.layers
        if self.layers[0].mlp.switch_mlp is not None:  # keep only the core in RAM
            for layer in self.layers:
                layer.mlp.switch_mlp = None
            mx.eval(model.parameters())  # load the core only (with lazy loading, experts never were)
            mx.clear_cache()
        self.pool = BufferPool(pool_mb * 1e6, policy)
        self.prefetch_on, self.prefetch_m = prefetch, prefetch_m
        self.tau, self.multiversion, self.low_err, self.min_k = tau, multiversion, low_err, min_k
        self.promote = promote
        self.io = ThreadPoolExecutor(max_workers=2)
        self.parallel = ThreadPoolExecutor(max_workers=parallel) if parallel else None
        self.prefetch_min_p = prefetch_min_p
        self.inflight = {}  # key -> future of {key: bytes}
        self.promoting, self.s_prefetched = set(), set()
        n4 = store.nbytes((0, 0, 4))
        self.t = {4: n4 / (bw_gbs * 1e9) * 1e3 + 0.05}  # ms to read one expert
        if store.low_bits:
            self.t[store.low_bits] = store.nbytes((0, 0, store.low_bits)) / (bw_gbs * 1e9) * 1e3 + 0.05
        self.multiversion = self.multiversion and bool(store.low_bits)
        self.lam = tau / self.t[4] if tau > 0 else 0.0  # weight units per ms of I/O
        self.reset_stats()

    def reset_stats(self):
        self.s = defaultdict(float)
        self.store.bytes_read = self.store.ios = 0

    # ---------- pages ----------
    def _harvest(self):
        for k, fut in list(self.inflight.items()):
            if fut.done():
                bufs = fut.result()
                for kk in [kk for kk in bufs if kk in self.inflight]:
                    del self.inflight[kk]
                    if not self.pool.has(kk):
                        arrs = self.store.decode(kk, bufs[kk])
                        if kk in self.promoting:
                            self.promoting.discard(kk)
                            self.pool.admit(kk, arrs, len(bufs[kk]), only_if_better=True)
                        else:
                            self.pool.stage(kk, arrs, len(bufs[kk]))

    def state(self, key):
        if self.pool.has(key):
            return 0.0
        if key in self.inflight:
            return 0.5
        return 1.0

    def fetch(self, keys):
        """Make the given experts resident; read what's missing synchronously (a stall)."""
        out, missing, pinned = {}, [], set(keys)
        for k in keys:
            a = self.pool.get(k)
            if a is not None:
                out[k] = a
                self.s["hits"] += 1
                if k in self.s_prefetched:
                    self.s["prefetch_used"] += 1
                    self.s_prefetched.discard(k)
            else:
                missing.append(k)
        if missing:
            t0 = time.perf_counter()
            bufs = {}
            for k in [k for k in missing if k in self.inflight]:
                bufs.update(self.inflight[k].result())
                self.s["prefetch_used"] += 1
                self.s_prefetched.discard(k)
            rest = [k for k in missing if k not in bufs]
            if rest:
                bufs.update(self.store.read_parallel(rest, self.parallel) if self.parallel
                            else self.store.read(rest))
                self.s["misses"] += len(rest)
            for k in missing:
                self.inflight.pop(k, None)
                arrs = self.store.decode(k, bufs[k])
                self.pool.admit(k, arrs, len(bufs[k]), pinned)
                out[k] = arrs
            self.s["stall_ms"] += (time.perf_counter() - t0) * 1e3
        return out

    def prefetch(self, l, probs):
        p = probs.max(axis=0)  # over tokens in this step
        floor = max(self.tau * 0.5, self.prefetch_min_p)
        want = [int(e) for e in np.argsort(-p)[: self.prefetch_m] if p[e] >= floor]
        keys = [(l, e, 4) for e in want if not self.pool.has((l, e, 4)) and (l, e, 4) not in self.inflight]
        if keys:
            fut = self.io.submit(self.store.read, keys)
            for k in keys:
                self.inflight[k] = fut
                self.s_prefetched.add(k)
            self.s["prefetch_issued"] += len(keys)

    # ---------- planner ----------
    def plan(self, l, row, w):
        """Choose, for each of the router's top-k experts, 4-bit / low-bit / skip."""
        out = []
        for j, (e, wj) in enumerate(zip(row, w)):
            e = int(e)
            self.pool.request(l, e)
            opts = [(self.lam * self.t[4] * self.state((l, e, 4)), 4)]
            if self.multiversion:
                lb = self.store.low_bits
                opts.append((wj * self.low_err + self.lam * self.t[lb] * self.state((l, e, lb)), lb))
            if j >= self.min_k:
                opts.append((wj, None))
            cost, bits = min(opts, key=lambda o: o[0])
            if bits is not None:
                out.append((e, bits, float(wj)))
                if bits != 4 and self.promote and self.pool.score((l, e, 4)) > self._promote_bar():
                    self._schedule_promotion((l, e, 4))
        return out

    def _promote_bar(self):
        if not self.pool.main:
            return 0
        return np.median([self.pool.score(k) for k in self.pool.main])

    def _schedule_promotion(self, key):
        if key not in self.inflight and not self.pool.has(key):
            self.inflight[key] = self.io.submit(self.store.read, [key])
            self.promoting.add(key)
            self.s["promotions"] += 1

    # ---------- forward ----------
    def expert(self, arrs, x, bits):
        gs = self.store.gs
        q = lambda p, v: mx.quantized_matmul(v, arrs[p]["weight"], arrs[p]["scales"], arrs[p]["biases"],
                                             transpose=True, group_size=gs, bits=bits)
        g, u = q("gate_proj", x), q("up_proj", x)
        return q("down_proj", mx.sigmoid(g) * g * u)

    def moe(self, l, xf, idx, sc):
        idx, sc = np.array(idx), np.array(sc)
        groups = defaultdict(list)
        for t in range(xf.shape[0]):
            dec = self.plan(l, idx[t], sc[t])
            target = 1.0 if getattr(self.layers[l].mlp, "norm_topk_prob", False) else sc[t].sum()
            f = target / sum(d[2] for d in dec)  # kept experts share the full weight
            for e, bits, w in dec:
                groups[(e, bits)].append((t, w * f))
                self.s["experts_run"] += 1
                self.s["lowbit_run"] += bits != 4
        arrs = self.fetch([(l, e, b) for e, b in groups])
        y = mx.zeros_like(xf)
        for (e, b), lst in groups.items():
            ts = mx.array([t for t, _ in lst])
            ws = mx.array([float(w) for _, w in lst], dtype=xf.dtype)[:, None]
            y = y.at[ts].add(self.expert(arrs[(l, e, b)], xf[ts], b) * ws)
        return y

    def forward(self, ids, cache):
        m = self.model
        h = m.model.embed_tokens(ids)
        mask = create_attention_mask(h, cache[0])
        for l, layer in enumerate(self.layers):
            self._harvest()
            h = h + layer.self_attn(layer.input_layernorm(h), mask, cache[l])
            x = layer.post_attention_layernorm(h)
            xf = x.reshape(-1, x.shape[-1])
            idx, sc, _ = route(layer.mlp, xf)
            if self.prefetch_on and l + 1 < len(self.layers):
                look = lookahead(m, l, h)
                mx.eval(idx, sc, look)
                self.prefetch(l + 1, np.array(look))
            else:
                mx.eval(idx, sc)
            h = h + self.moe(l, xf, idx, sc).reshape(h.shape)
        self.pool.tick()
        return m.lm_head(m.model.norm(h))

    # ---------- sessions ----------
    def teacher_force(self, prompt_ids, text_ids):
        """Prefill the prompt, then feed the text one token at a time (= decoding steps).
        Returns log-probs predicting each text token, and statistics of the decoding steps."""
        cache = make_prompt_cache(self.model)
        logits = self.forward(mx.array(prompt_ids)[None], cache)[0, -1:]
        mx.eval(logits)
        snap = (dict(self.s), self.store.bytes_read, self.store.ios)
        outs, dt = [logits], 0.0
        for tok in text_ids[:-1]:
            t0 = time.perf_counter()
            lg = self.forward(mx.array([[tok]]), cache)[0]
            mx.eval(lg)
            dt += time.perf_counter() - t0
            outs.append(lg)
        lg = mx.concatenate(outs)
        dec = {k: v - snap[0].get(k, 0) for k, v in self.s.items()}
        dec["bytes"] = self.store.bytes_read - snap[1]
        dec["ios"] = self.store.ios - snap[2]
        dec["steps"] = len(text_ids) - 1
        dec["time"] = dt
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True), dec

    def save_usage(self, path=DATA / "usage.json"):
        json.dump({"%d/%d" % k: v / self.pool.inc for k, v in self.pool.freq.items()}, open(path, "w"))

    def prewarm(self, path=DATA / "usage.json", fill=0.9, prior=0.05):
        """Load this user's hot experts before the first token (as pg_prewarm)."""
        usage = json.load(open(path))
        ranked = sorted(usage.items(), key=lambda kv: -kv[1])
        keys, total = [], 0
        for k, v in ranked:
            l, e = map(int, k.split("/"))
            n = self.store.nbytes((l, e, 4))
            if total + n > self.pool.capacity * fill:
                break
            keys.append((l, e, 4)); total += n
            self.pool.freq[(l, e)] = v * prior  # a prior, so fresh usage can overrule it
        t0 = time.perf_counter()
        bufs = self.store.read(keys)
        for k in keys:
            self.pool.admit(k, self.store.decode(k, bufs[k]), len(bufs[k]))
        return len(keys), time.perf_counter() - t0
