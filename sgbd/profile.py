"""Profile expert usage on the 'profile' split: frequency, co-activation and precedence graphs.

Writes data/profile.npz:
  freq[l, e]        how often expert e of layer l is in the top-k
  coact[l, a, b]    how often a and b are chosen for the same token in layer l
  trans[l, a, b]    how often a in layer l is followed by b in layer l+1 (precedence graph)
Also measures how well two predictors guess layer l+1's experts while layer l runs:
  graph:     experts of layer l -> most likely successors in the precedence graph
  lookahead: layer l+1's router applied to the current residual stream
"""
import mlx.core as mx
import numpy as np

from common import DATA, corpus, load_model, lookahead, route
from mlx_lm.models.base import create_attention_mask


def trace(model, samples):
    """Teacher-forced pass, layer by layer. Returns per-layer top-k ids and lookahead probs."""
    layers = model.model.layers
    ids_all, look_all = [[] for _ in layers], [[] for _ in layers]
    for s in samples:
        ids = mx.array(s["prompt_ids"] + s["text_ids"])[None]
        h = model.model.embed_tokens(ids)
        mask = create_attention_mask(h, None)
        for l, layer in enumerate(layers):
            h = h + layer.self_attn(layer.input_layernorm(h), mask, None)
            x = layer.post_attention_layernorm(h)
            idx, _, _ = route(layer.mlp, x.reshape(-1, x.shape[-1]))
            if l + 1 < len(layers):
                look_all[l].append(np.array(lookahead(model, l, h)))
            h = h + layer.mlp(x)
            ids_all[l].append(np.array(idx))
    return [np.concatenate(a) for a in ids_all], [np.concatenate(a) for a in look_all[:-1]]


def recall(pred_scores, truth, m):
    """Share of true next-layer experts found in the m best predicted ones."""
    top = np.argsort(-pred_scores, axis=-1)[:, :m]
    hit = sum(len(set(t) & set(p)) for t, p in zip(truth, top))
    return hit / truth.size


def main():
    model, tok = load_model()
    L, E = len(model.model.layers), model.model.layers[0].mlp.num_experts
    ids, look = trace(model, corpus(tok, "profile"))
    N = ids[0].shape[0]
    freq = np.zeros((L, E)); coact = np.zeros((L, E, E)); trans = np.zeros((L, E, E))
    for l in range(L):
        for t in range(N):
            row = ids[l][t]
            freq[l, row] += 1
            coact[l][np.ix_(row, row)] += 1
            if l + 1 < L:
                trans[l][np.ix_(row, ids[l + 1][t])] += 1
    np.savez(DATA / "profile.npz", freq=freq, coact=coact, trans=trans)

    # Predictor quality, on the held-out split (statistics come from the profile split).
    ev_ids, ev_look = trace(model, corpus(tok, "eval"))
    print(f"profiled {N} tokens, {L} layers x {E} experts")
    share = np.sort(freq, axis=1)[:, ::-1]
    print(f"top 25% experts get {share[:, :E//4].sum()/share.sum()*100:.0f}% of requests (uniform: 25%)")
    for m in (8, 12, 16):
        g = l_ = c = 0.0
        for l in range(L - 1):
            truth = ev_ids[l + 1]
            gscore = trans[l][ev_ids[l]].sum(axis=1)  # sum of successor counts of chosen experts
            gscore = gscore / gscore.sum(axis=1, keepdims=True)
            g += recall(gscore, truth, m)
            l_ += recall(ev_look[l], truth, m)
            c += recall(0.5 * ev_look[l] + 0.5 * gscore, truth, m)
        n = L - 1
        print(f"prefetch {m:2d} experts: recall graph={g/n*100:5.1f}%  lookahead={l_/n*100:5.1f}%  hybrid={c/n*100:5.1f}%")


if __name__ == "__main__":
    main()
